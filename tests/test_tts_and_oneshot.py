"""Unit & CPU integration tests for HSVC One-Shot real-time streaming and HSVC-TTS (HSTTS)."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from hsvc import (
    HSTTS,
    HSTTSPipeline,
    HSVCConfig,
    HSVCGenerator,
    HSVCReferenceEncoder,
    HSVCStreamer,
    HSVCTTS,
    HSVCTTSPipeline,
    MultilingualTextFrontend,
    default_tts_model_path,
    download_tts_base,
    get_tts_options,
    inject_style_lora,
    load_tts_config,
)
from hsvc.cli import build_parser
from hsvc.tts import (
    SUPPORTED_LANGUAGES,
    extract_style_lora_state,
    load_style_lora_state,
    monotonic_alignment_search,
    pack_hsvc_targets,
    style_lora_parameters,
)


class TestOneShotRealtimeAndTTS(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_cli_subcommands_present(self) -> None:
        parser = build_parser()
        args_os = parser.parse_args(
            ["oneshot", "--ref-encoder", "ref.pth", "-r", "voice.wav", "-i", "in.wav", "-o", "out.wav", "--streaming"]
        )
        self.assertEqual(args_os.command, "oneshot")
        self.assertTrue(args_os.streaming)

        args_tts = parser.parse_args(
            ["tts", "--tts-model", "test.pth", "-t", "Hola mundo", "-l", "es", "-o", "out.wav", "--steps", "8", "--cfg", "1.5"]
        )
        self.assertEqual(args_tts.command, "tts")
        self.assertEqual(args_tts.lang, "es")
        self.assertEqual(args_tts.steps, 8)
        self.assertTrue(parser.parse_args(["tts", "--tts-model", "test.pth", "--list-speakers"]).list_speakers)

    def test_tts_options_discover_base_voices_and_a_finetune_without_model_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("hsvc.tts.catalog.resolve_model_path", side_effect=AssertionError),
                patch("hsvc.tts.catalog.download_tts_base", side_effect=AssertionError),
            ):
                options = get_tts_options(cache_dir=directory)
                self.assertIsNone(options["tts_model"])
                self.assertEqual(options["hsvc_decoder"], "v5")
                self.assertEqual(set(options["languages"]), {"ar", "en", "es", "hi", "pt", "ru", "ta", "tr", "vi"})
                self.assertGreater(len(options["speakers"]), 500)

            base = default_tts_model_path(directory)
            base.parent.mkdir()
            torch.save({
                "architecture": "hsvc_tts",
                "metadata": {
                    "hsvc_variant": "v5",
                    "languages": ["en", "es"],
                    "speaker_presets": {"en": {"speaker": "hifi_6097"}},
                },
            }, base)
            options = get_tts_options(base, cache_dir=directory)
            self.assertEqual(options["tts_model"], str(base))
            self.assertEqual(options["languages"], ["en", "es"])
            self.assertEqual(options["default_speakers"]["en"], "hifi_6097")
            voice = next(v for v in options["speakers"] if v["name"] == "hifi_6097")
            self.assertIn("en", voice["languages"])

            finetune = Path(directory) / "finetune.pth"
            torch.save({
                "architecture": "hsvc",
                "config": {"num_speakers": 661},
                "speaker_map": {"my_voice": 9},
            }, finetune)
            options = get_tts_options(base, hsvc_checkpoint=finetune, cache_dir=directory)
            self.assertEqual(options["speakers"], [{"name": "my_voice", "id": 9, "languages": []}])
            self.assertEqual(options["default_speakers"], {"en": 9, "es": 9})

    def test_tts_base_download_verifies_checksum_and_reuses_cache(self) -> None:
        content = b"official checkpoint"
        digest = hashlib.sha256(content).hexdigest()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("hsvc.hub.BASE_TTS_SHA256", digest),
            patch("hsvc.hub.urllib.request.urlopen", side_effect=[io.BytesIO(content), io.BytesIO(b"corrupt")]) as fetch,
        ):
            model = default_tts_model_path(directory)
            self.assertEqual(download_tts_base(directory), model)
            self.assertEqual(model.read_bytes(), content)
            self.assertEqual(download_tts_base(directory), model)
            self.assertEqual(fetch.call_count, 1)

            model.write_bytes(b"damaged cache")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                download_tts_base(directory)
            self.assertEqual(list(model.parent.iterdir()), [model])

    def test_incremental_realtime_stream_chunk_fixed_and_oneshot(self) -> None:
        """Verify HSVCStreamer.stream_chunk works for both fixed-speaker and one-shot real-time streaming."""
        cfg = HSVCConfig(
            sample_rate=24000,
            ref_sample_rate=24000,
            hop_in=240,
            hop_dec=120,
            win_dec=480,
            n_fft_dec=1024,
            n_erb_bands=64,
            erb_2d_bins=32,
            num_speakers=8,
            content_dim=32,
            bottleneck_dim=16,
            hidden_dim=32,
            spk_dim=16,
            num_protos=4,
            n_enc_layers=2,
            n_dec_1d_layers=1,
            n_spec_2d_layers=1,
            spec_2d_channels=16,
        )
        model = HSVCGenerator(cfg).eval()
        streamer = HSVCStreamer(model, context_frames=16, lookahead_frames=2, crossfade_samples=120, device="cpu")

        T_total = 40
        chunk = 8
        c = np.random.randn(T_total, 32).astype(np.float32) * 0.2
        f0 = np.full(T_total, 200.0, dtype=np.float32)
        vuv = np.ones(T_total, dtype=np.float32)
        e_db = np.full(T_total, -18.0, dtype=np.float32)
        hf_db = np.full(T_total, -28.0, dtype=np.float32)

        # 1. Fixed-speaker incremental streaming
        streamer.reset()
        outs_fixed = []
        for pos in range(0, T_total, chunk):
            seg = streamer.stream_chunk(
                c[pos : pos + chunk],
                f0[pos : pos + chunk],
                vuv[pos : pos + chunk],
                e_db[pos : pos + chunk],
                hf_db[pos : pos + chunk],
                sid=1,
            )
            self.assertEqual(len(seg), chunk * cfg.hop_in)
            outs_fixed.append(seg)
        wav_fixed = np.concatenate(outs_fixed)
        self.assertEqual(len(wav_fixed), T_total * cfg.hop_in)
        self.assertTrue(np.isfinite(wav_fixed).all())

        # 2. One-shot incremental streaming (using ref_timbre AND injected zero-overhead timbre)
        ref_timbre = (torch.randn(1, 16) * 0.05, torch.randn(1, 4, 16) * 0.03)
        streamer.reset()
        outs_os = [
            streamer.stream_chunk(
                c[pos : pos + chunk],
                f0[pos : pos + chunk],
                vuv[pos : pos + chunk],
                e_db[pos : pos + chunk],
                hf_db[pos : pos + chunk],
                sid=0,
                ref_timbre=ref_timbre,
            )
            for pos in range(0, T_total, chunk)
        ]
        wav_os = np.concatenate(outs_os)
        self.assertEqual(len(wav_os), T_total * cfg.hop_in)
        self.assertTrue(np.isfinite(wav_os).all())

        # Zero-overhead injected one-shot must run cleanly via sid=0 without passing ref_timbre
        model.inject_reference_timbre(ref_timbre[0], ref_timbre[1], sid=0)
        streamer.reset()
        seg_inj = streamer.stream_chunk(c[:chunk], f0[:chunk], vuv[:chunk], e_db[:chunk], hf_db[:chunk], sid=0)
        self.assertEqual(len(seg_inj), chunk * cfg.hop_in)
        self.assertTrue(np.isfinite(seg_inj).all())

    def test_hstts_multilingual_mas_and_style_lora(self) -> None:
        self.assertIs(HSTTS, HSVCTTS)
        self.assertIs(HSTTSPipeline, HSVCTTSPipeline)

        fe = MultilingualTextFrontend(use_phonemizer=False)
        for lang in SUPPORTED_LANGUAGES:
            toks, lid = fe.encode("Hello, world! Test?", lang=lang)
            self.assertGreater(len(toks), 4)
            self.assertGreaterEqual(lid, 0)

        # Exact MAS recovery
        true_durs = [3, 4, 2, 5]
        mu_x = torch.randn(1, 4, 16) * 3.0
        target_y = torch.cat([mu_x[:, i : i + 1, :].repeat(1, d, 1) for i, d in enumerate(true_durs)], dim=1)
        attn, durs = monotonic_alignment_search(mu_x, target_y, torch.tensor([4]), torch.tensor([sum(true_durs)]))
        self.assertTrue(torch.allclose(durs[0], torch.tensor(true_durs, dtype=torch.float32)))

        # Style LoRA freezes text encoder and keeps adapter compact
        model = HSTTS(load_tts_config("small")).train()
        n_rep = inject_style_lora(model, rank=8, alpha=16.0)
        self.assertGreater(n_rep, 10)
        for p in model.text_encoder.parameters():
            self.assertFalse(p.requires_grad)
        sd = extract_style_lora_state(model)
        size_mb = sum(t.numel() * t.element_size() for t in sd.values()) / (1024 * 1024)
        self.assertLess(size_mb, 1.0)
        tokens = torch.randint(8, 200, (2, 12))
        losses = model.compute_loss(tokens, torch.tensor([12, 10]), torch.tensor([0, 1]), torch.randn(2, 32, 260) * 0.2, torch.tensor([32, 28]))
        losses["total"].backward()
        self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in style_lora_parameters(model) if p.grad is not None), 0.0)
        load_style_lora_state(model, sd)

    def test_tts_cli_pcm_rounds_quiet_samples_to_silence(self) -> None:
        from hsvc.cli import main

        audio = np.array([-1e-8, 1e-8, -0.5, 0.5], dtype=np.float32)
        metadata = {"duration_sec": len(audio) / 48000, "lang": "en", "one_shot_timbre": False}
        with tempfile.TemporaryDirectory() as temp_dir:
            output = str(Path(temp_dir) / "tts.wav")
            with patch("hsvc.tts.HSVCTTSPipeline") as pipeline:
                pipeline.return_value.synthesize.return_value = (audio, 48000, metadata)
                main(["tts", "--tts-model", "test.pth", "--text", "Hello", "-o", output])
            written, sample_rate = sf.read(output, dtype="int16")
        self.assertEqual(sample_rate, 48000)
        np.testing.assert_array_equal(written, [0, 0, -16384, 16384])

    def test_tts_package_selects_training_checkpoint_and_frontend(self) -> None:
        tts = HSTTS(load_tts_config("small")).eval()
        generator = HSVCGenerator(HSVCConfig())
        with tempfile.TemporaryDirectory() as temp_dir:
            package = Path(temp_dir) / "tts.pth"
            for metadata, variant in ((None, "v5"), ({"hsvc_variant": "v5", "phonemizer_active": False}, "v5")):
                with self.subTest(variant=variant):
                    tts.export_package(package, metadata=metadata)
                    with (
                        patch("hsvc.tts.pipeline.resolve_model_path", return_value="hs.pth") as resolve,
                        patch("hsvc.tts.pipeline.HSVCGenerator.from_package", return_value=(generator, {})),
                    ):
                        pipe = HSTTSPipeline(package, device="cpu")
                    resolve.assert_called_once_with(variant, cache_dir=None)
                    if metadata is not None:
                        self.assertFalse(pipe.frontend.use_phonemizer)

    def test_tts_preview_selects_language_voice_and_rejects_mismatches(self) -> None:
        tts = HSTTS(load_tts_config("small")).eval()
        tts.package_metadata = {
            "hsvc_variant": "v5",
            "languages": ["en", "es"],
            "speaker_presets": {"es": {"speaker": "spanish", "target_f0_hz": 195}},
        }
        generator = HSVCGenerator(HSVCConfig())
        with (
            patch("hsvc.tts.pipeline.resolve_model_path", return_value="hs.pth") as resolve,
            patch("hsvc.tts.pipeline.HSVCGenerator.from_package", return_value=(generator, {"spanish": 1})),
        ):
            with self.assertRaisesRegex(ValueError, "expects HSVC v5"):
                HSTTSPipeline(tts, hsvc_checkpoint="v5-disc", device="cpu")
            resolve.assert_not_called()
            pipe = HSTTSPipeline(tts, hsvc_checkpoint="v5-fp16", device="cpu", use_phonemizer=False)
        tts.package_metadata["phonemizer_active"] = True
        with self.assertRaisesRegex(ValueError, "expects eSpeak IPA"):
            HSTTSPipeline(tts, hsvc_checkpoint="v5", device="cpu", use_phonemizer=False)
        with self.assertRaisesRegex(ValueError, "supports en, es"):
            pipe.synthesize("Bonjour", lang="fr")
        with self.assertRaisesRegex(ValueError, "outside"):
            pipe.resolve_speaker("-1")
        with patch.object(generator, "decode_from_content", return_value=(torch.zeros(1, 1, 480), None)) as decode:
            _, _, meta = pipe.synthesize("Hola", lang="es", n_steps=1)
            _, _, by_id = pipe.synthesize("Hola", lang="es", speaker="1", n_steps=1)
        self.assertEqual(decode.call_args.args[5].item(), 1)
        self.assertEqual(meta["target_f0_hz"], 195.0)
        self.assertEqual(by_id["target_f0_hz"], meta["target_f0_hz"])

        tts.package_metadata["length_scale_by_language"] = {"es": 1.1}
        with (
            patch.object(tts, "synthesize_latents", wraps=tts.synthesize_latents) as synthesize,
            patch.object(generator, "decode_from_content", return_value=(torch.zeros(1, 1, 480), None)),
        ):
            pipe.synthesize("Hola", lang="es", n_steps=1, length_scale=1.25)
            self.assertAlmostEqual(synthesize.call_args.kwargs["length_scale"], 1.375)
            pipe.synthesize("Hello", lang="en", n_steps=1)
            self.assertEqual(synthesize.call_args.kwargs["length_scale"], 1.0)

    def test_text_normalizer_numbers_symbols_and_units(self) -> None:
        from hsvc.tts import normalize_for_tts

        en = normalize_for_tts("Dr. Smith paid $12.50 at 10:30 for 48 kHz audio (50% off, 3.14 & 2026)!", lang="en")
        self.assertIn("Doctor Smith", en)
        self.assertIn("twelve dollars and fifty cents", en)
        self.assertIn("ten thirty", en)
        self.assertIn("forty eight kilohertz", en)
        self.assertIn("fifty percent", en)
        self.assertIn("three point one four", en)
        self.assertIn("twenty twenty six", en)
        self.assertNotIn("$", en)
        self.assertNotIn("%", en)
        self.assertNotIn("&", en)

        es = normalize_for_tts("El Sr. García pagó 15€ a las 10:30 por audio a 48 kHz (-20 dB, 25°C, 50%).", lang="es")
        self.assertIn("Señor García", es)
        self.assertIn("quince euros", es)
        self.assertIn("diez y treinta", es)
        self.assertIn("cuarenta y ocho kilohercios", es)
        self.assertIn("menos veinte decibelios", es)
        self.assertIn("veinticinco grados Celsius", es)
        self.assertIn("cincuenta por ciento", es)

    def test_subpackage_layout_and_legacy_aliases(self) -> None:
        import hsvc
        import hsvc.losses
        import hsvc.model
        import hsvc.pipeline
        import hsvc.source
        import hsvc.streaming
        import hsvc.tts
        import hsvc.vc
        import hsvc.vocoder

        self.assertIs(hsvc.model.HSVCGenerator, hsvc.vc.HSVCGenerator)
        self.assertIs(hsvc.pipeline.HSVCPipeline, hsvc.vc.HSVCPipeline)
        self.assertIs(hsvc.streaming.HSVCStreamer, hsvc.vc.HSVCStreamer)
        self.assertIs(hsvc.source.BandlimitedSourceGenerator, hsvc.vocoder.BandlimitedSourceGenerator)
        self.assertIs(hsvc.losses.HSVCLoss, hsvc.vocoder.HSVCLoss)
        self.assertIs(hsvc.HSTTS, hsvc.tts.HSTTS)

    def test_hstts_end_to_end_with_local_v5_checkpoint(self) -> None:
        from hsvc.hub import get_cache_dir

        v5_ckpt = get_cache_dir() / "pretrained" / "HSVC-Base-48k_v5_21M.pth"
        if not v5_ckpt.is_file():
            self.skipTest("Local HSVC V5 checkpoint not present")

        tts = HSTTS(load_tts_config("small")).eval()
        pipe = HSTTSPipeline(tts, hsvc_checkpoint=v5_ckpt, device="cpu", use_phonemizer=False)
        wav, sr, meta = pipe.synthesize(
            "Testing unified HSVC and HSTTS synthesis at forty eight kilohertz.",
            lang="en",
            speaker="exp_ex01",
            n_steps=6,
            cfg_scale=1.5,
            seed=42,
        )
        self.assertEqual(sr, 48000)
        self.assertTrue(np.isfinite(wav).all())
        tail_rms = float(np.sqrt(np.mean(wav[-int(0.08 * sr) :] ** 2) + 1e-12))
        self.assertLess(20.0 * np.log10(max(tail_rms, 1e-12)), -60.0)

    def test_v5_ref_encoder_training_and_tts_auto_embedder(self) -> None:
        """End-to-end CPU smoke test: train HSVCReferenceEncoder (Phase A+B) on a V5-style spin-v2 frozen G,
        verify it plugs into both VC One-Shot and TTS One-Shot, and verify TTS embedder guards."""
        import json
        from hsvc.vc.train_ref_encoder import build_argparser as build_ref_parser, train_ref_encoder
        from hsvc.tts.train import build_argparser as build_tts_parser, train as train_tts

        cfg = HSVCConfig(
            sample_rate=24000,
            ref_sample_rate=24000,
            hop_in=240,
            hop_dec=120,
            win_dec=480,
            n_fft_dec=1024,
            n_erb_bands=64,
            erb_2d_bins=32,
            num_speakers=4,
            content_dim=32,
            bottleneck_dim=16,
            hidden_dim=32,
            spk_dim=16,
            num_protos=4,
            n_enc_layers=2,
            n_dec_1d_layers=1,
            n_spec_2d_layers=1,
            spec_2d_channels=16,
            use_soft_limiter=True,
            spec_2d_causal_norm=True,
            embedder_model="spin-v2",
        )
        gen = HSVCGenerator(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            gen_path = tdp / "v5_tiny.pth"
            gen.export_package(str(gen_path), speaker_map={"spk_a": 0, "spk_b": 1})

            # Create tiny 2-speaker 24 kHz audio + spin-v2 feature dataset
            feat_dir = tdp / "feats"
            feat_dir.mkdir()
            train_items = []
            tx_lines = []
            for idx, (cid, sid) in enumerate([("c0", 0), ("c1", 0), ("c2", 1), ("c3", 1)]):
                wav_p = tdp / f"{cid}.wav"
                t_arr = np.linspace(0, 2.5, 24000 * 2 + 12000, dtype=np.float32)
                w = (0.25 * np.sin(2 * np.pi * (180 + 40 * sid) * t_arr)).astype(np.float32)
                sf.write(wav_p, w, 24000)
                c50 = np.random.randn(125, 32).astype(np.float32) * 0.2
                np.savez(
                    feat_dir / f"{cid}.npz",
                    content_50hz=c50,
                    f0_100hz=np.full(250, 180.0 + 40.0 * sid, dtype=np.float32),
                    vuv_conf=np.ones(250, dtype=np.float32),
                    energy_db=np.full(250, -18.0, dtype=np.float32),
                    hf_energy_db=np.full(250, -30.0, dtype=np.float32),
                )
                train_items.append(
                    {"id": cid, "sid": sid, "speaker": f"spk_{sid}", "path": str(wav_p), "duration": 2.5, "lang": "en"}
                )
                tx_lines.append(json.dumps({"id": cid, "text": "hello world test phrase", "lang": "en"}))

            manifest_p = tdp / "manifest.json"
            manifest_p.write_text(json.dumps({"embedder": "spin-v2", "num_speakers": 4, "train": train_items}))
            tx_p = tdp / "transcripts.jsonl"
            tx_p.write_text("\n".join(tx_lines) + "\n")

            # 1. Train HSVCReferenceEncoder standalone (Phase A + Phase B) + resume check
            ref_out = tdp / "ref_out"
            ref_args = build_ref_parser().parse_args([
                "--manifest", str(manifest_p),
                "--feat-dir", str(feat_dir),
                "--hsvc-ckpt", str(gen_path),
                "--output-dir", str(ref_out),
                "--channels", "32",
                "--phase-a-steps", "2",
                "--phase-b-steps", "2",
                "--batch-size-a", "2",
                "--batch-size-b", "2",
                "--src-frames", "40",
                "--ref-sec", "1.0",
                "--num-workers", "0",
                "--precision", "fp32",
                "--save-every", "2",
                "--log-every", "2",
                "--device", "cpu",
            ])
            ref_pkg = train_ref_encoder(ref_args)
            self.assertTrue(ref_pkg.is_file())
            ref_fp16 = ref_out / "hsvc_ref_encoder_fp16.pth"
            self.assertTrue(ref_fp16.is_file())

            loaded_ref = HSVCReferenceEncoder.from_package(str(ref_fp16), device="cpu")
            self.assertEqual(loaded_ref.package_metadata.get("embedder_model"), "spin-v2")
            self.assertTrue(loaded_ref.package_metadata.get("hsvc_sha256"))

            # Verify one-shot reference feeds cleanly into both HSVCGenerator and HSVCTTSPipeline
            wav_ref, sr_ref = sf.read(tdp / "c0.wav", dtype="float32")
            g_emb, p_emb = loaded_ref.encode_audio(wav_ref, sr_ref)
            self.assertEqual(tuple(g_emb.shape), (1, 16))
            self.assertEqual(tuple(p_emb.shape), (1, 4, 16))

            # 2. Verify HSVCTTSPipeline auto-resolves embedder='spin-v2' from V5 checkpoint & accepts ref_encoder
            tts_cfg = load_tts_config("small")
            tts_cfg.content_dim = 16
            tts_model = HSTTS(tts_cfg).eval()
            tts_pipe = HSTTSPipeline(
                tts_model,
                hsvc_checkpoint=gen_path,
                ref_encoder_path=ref_fp16,
                device="cpu",
                use_phonemizer=False,
            )
            self.assertEqual(tts_pipe._embedder_name, "spin-v2")
            wav_tts, sr_tts, meta_tts = tts_pipe.synthesize(
                "Hello world.", lang="en", ref_timbre=(g_emb, p_emb), n_steps=2, seed=7
            )
            self.assertEqual(sr_tts, 24000)
            self.assertTrue(meta_tts["one_shot_timbre"])
            self.assertTrue(np.isfinite(wav_tts).all())

            # 3. Verify hsvc.tts.train rejects mismatched embedder features (contentvec vs spin-v2)
            bad_manifest = tdp / "bad_manifest.json"
            bad_manifest.write_text(json.dumps({"embedder": "contentvec", "num_speakers": 4, "train": train_items}))
            bad_args = build_tts_parser().parse_args([
                "--manifest", str(bad_manifest),
                "--feat-dir", str(feat_dir),
                "--transcripts", str(tx_p),
                "--hsvc-ckpt", str(gen_path),
                "--output-dir", str(tdp / "tts_bad"),
                "--steps", "1",
                "--no-phonemizer",
                "--device", "cpu",
            ])
            with self.assertRaisesRegex(ValueError, "expects 'spin-v2'"):
                train_tts(bad_args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
