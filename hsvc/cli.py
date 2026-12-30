"""Unified command-line interface for standalone HSVC."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional


def _cmd_infer(args: argparse.Namespace) -> None:
    from hsvc.vc.pipeline import HSVCPipeline

    pipe = HSVCPipeline(
        model_path=args.model,
        device=args.device,
        embedder_name=args.embedder,
        rmvpe_path=args.rmvpe_path,
        hspe_path=args.hspe_path,
        f0_method=args.f0_method,
        index_path=args.index or None,
        target_sr=args.target_sr,
        ref_encoder_path=args.ref_encoder or None,
        cache_dir=args.cache_dir,
    )
    if args.list_speakers:
        speakers = pipe.list_speakers()
        print(f"Speakers ({len(speakers)}):")
        for name, sid in speakers[: args.limit]:
            print(f"  [{sid:4d}] {name}")
        if len(speakers) > args.limit:
            print(f"  ... ({len(speakers) - args.limit} more; pass --limit to show more)")
        return

    if not args.input or not args.output:
        raise SystemExit("Both --input and --output are required unless --list-speakers is set.")

    convert_kwargs = dict(
        speaker_id=args.speaker,
        pitch_shift=args.pitch,
        index_rate=args.index_rate,
        adaptive_index=args.adaptive_index,
        auto_pitch=args.auto_pitch,
        noise_scale=args.noise_scale,
        reduce_artifacts=args.reduce_artifacts,
        broadband_noise_guard=args.broadband_noise_guard,
        streaming=args.streaming,
        chunk_frames=args.chunk_frames,
        ref_audio=args.ref_audio or None,
        cleanup_mode=args.cleanup_mode,
        cleanup_strength=args.cleanup_strength,
        cleanup_stage=args.cleanup_stage,
        noise_gate_db=args.noise_gate_db,
        tta2x=args.tta2x,
        match_loudness=args.match_loudness,
        min_loudness_lufs=args.min_loudness_lufs,
    )

    if os.path.isdir(args.input):
        outs = pipe.convert_directory(args.input, args.output, **convert_kwargs)
        print(f"[HSVC] Converted {len(outs)} file(s) -> {os.path.abspath(args.output)}")
    else:
        out = pipe.convert_file(args.input, args.output, **convert_kwargs)
        print(f"[HSVC] Converted ({pipe.sr} Hz) -> {os.path.abspath(out)}")


def _cmd_oneshot(args: argparse.Namespace) -> None:
    from hsvc.vc.pipeline import HSVCPipeline

    pipe = HSVCPipeline(
        model_path=args.model,
        device=args.device,
        embedder_name=args.embedder,
        rmvpe_path=args.rmvpe_path,
        hspe_path=args.hspe_path,
        f0_method=args.f0_method,
        target_sr=args.target_sr,
        ref_encoder_path=args.ref_encoder,
        cache_dir=args.cache_dir,
    )
    pipe.set_oneshot_reference(
        args.ref_audio,
        inject_sid=(0 if args.streaming else None),
        adapt_steps=args.adapt_steps,
        use_film_lora=args.adapt_film_lora,
        lora_rank=args.adapt_lora_rank,
    )
    kwargs = dict(
        ref_audio=None,
        pitch_shift=args.pitch,
        auto_pitch=args.auto_pitch,
        noise_scale=args.noise_scale,
        reduce_artifacts=args.reduce_artifacts,
        broadband_noise_guard=args.broadband_noise_guard,
        streaming=args.streaming,
        chunk_frames=args.chunk_frames,
        cleanup_mode=args.cleanup_mode,
        cleanup_strength=args.cleanup_strength,
        cleanup_stage=args.cleanup_stage,
        noise_gate_db=args.noise_gate_db,
    )
    if os.path.isdir(args.input):
        outs = pipe.convert_directory(args.input, args.output, speaker_id="oneshot", **kwargs)
        print(f"[HSVC One-Shot] Converted {len(outs)} file(s) -> {os.path.abspath(args.output)}")
    else:
        out = pipe.convert_oneshot_file(args.input, args.output, **kwargs)
        mode = "streaming" if args.streaming else "offline"
        print(f"[HSVC One-Shot] Converted ({mode}, {pipe.sr} Hz) -> {os.path.abspath(out)}")


def _cmd_tts(args: argparse.Namespace) -> None:
    import numpy as np
    import soundfile as sf

    from hsvc.tts import HSVCTTSPipeline, get_tts_options

    if not args.list_speakers and (not args.text or not args.text.strip() or not args.output):
        raise SystemExit("Pass --text and --output to synthesize, or use --list-speakers.")

    try:
        if args.list_speakers:
            options = get_tts_options(args.tts_model, args.hsvc_model, cache_dir=args.cache_dir)
            if options["languages"]:
                print("TTS languages: " + ", ".join(options["languages"]))
            for lang, speaker in sorted(options["default_speakers"].items()):
                print(f"{lang} default: {speaker}")
            for voice in options["speakers"]:
                languages = ", ".join(voice["languages"])
                suffix = f" ({languages})" if languages else ""
                print(f"{voice['id']:4d}  {voice['name']}{suffix}")
            return
        pipe = HSVCTTSPipeline(
            tts_model=args.tts_model,
            hsvc_checkpoint=args.hsvc_model,
            device=args.device,
            target_sr=args.target_sr,
            use_phonemizer=False if args.no_phonemizer else None,
            ref_encoder_path=args.ref_encoder or None,
            rmvpe_path=args.rmvpe_path,
            embedder_name=args.embedder,
            cache_dir=args.cache_dir,
        )
        if args.style_lora:
            pipe.load_style_lora(args.style_lora)

        wav, sr, meta = pipe.synthesize(
            text=args.text,
            lang=args.lang,
            speaker=args.speaker,
            ref_audio=args.ref_audio or None,
            target_f0_hz=args.target_f0,
            pitch_shift=args.pitch,
            n_steps=args.steps,
            cfg_scale=args.cfg,
            length_scale=args.length_scale,
            temperature=args.temperature,
            noise_scale=args.noise_scale,
            voiced_hf_trim_db=args.voiced_hf_trim_db,
            reduce_artifacts=args.reduce_artifacts,
            sway_coef=args.sway_coef,
            solver=args.solver,
            seed=args.seed,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"hsvc tts: {error}") from None
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if os.path.splitext(args.output)[1].lower() == ".wav":
        # Round before writing PCM16 so quiet negative samples quantize to zero too.
        pcm = np.clip(np.rint(wav * 32768.0), -32768, 32767).astype(np.int16)
        sf.write(args.output, pcm, sr, subtype="PCM_16")
    else:
        sf.write(args.output, wav, sr)
    print(
        f"[HSVC-TTS] Synthesized {meta['duration_sec']:.2f}s ({sr} Hz, lang={meta['lang']}, "
        f"one_shot={meta['one_shot_timbre']}) -> {os.path.abspath(args.output)}"
    )


def _cmd_convert_sr(args: argparse.Namespace) -> None:
    from hsvc.vc.convert import batch_convert_hsvc_checkpoint, convert_hsvc_checkpoint

    if args.out_dir:
        batch_convert_hsvc_checkpoint(
            args.input,
            args.out_dir,
            rates=args.rates,
            prefix=args.prefix,
            fp16=args.fp16,
            cache_dir=args.cache_dir,
        )
    else:
        if not args.output:
            raise SystemExit("Provide either --output (single-rate) or --out-dir (batch multi-rate).")
        saved = convert_hsvc_checkpoint(
            args.input,
            args.output,
            target_sr=args.target_sr,
            fp16=args.fp16,
            cache_dir=args.cache_dir,
        )
        size_mb = os.path.getsize(saved) / 1e6
        print(f"[HSVC Convert] Saved {args.target_sr} Hz ({'FP16' if args.fp16 else 'FP32'}, {size_mb:.1f} MB) -> {saved}")


def _cmd_download(args: argparse.Namespace) -> None:
    from hsvc.hub import download_hspe, download_pretrained, download_rmvpe, load_embedder

    if args.model:
        for variant in args.model:
            p = download_pretrained(variant, cache_dir=args.cache_dir, force=args.force)
            print(f"[HSVC] Pretrained ({variant}) -> {p}")
    if args.rmvpe or args.all:
        p = download_rmvpe(cache_dir=args.cache_dir, force=args.force)
        print(f"[HSVC] RMVPE -> {p}")
    if args.hspe or args.all:
        for variant in ("offline", "fast"):
            p = download_hspe(variant=variant, cache_dir=args.cache_dir, force=args.force)
            print(f"[HSVC] HSPE ({variant}) -> {p}")
    if args.embedder or args.all:
        emb = args.embedder or "spin-v2"
        load_embedder(emb, cache_dir=args.cache_dir)
        print(f"[HSVC] Embedder ({emb}) cached and verified.")
    if not (args.model or args.rmvpe or args.hspe or args.embedder or args.all):
        p = download_pretrained("v5", cache_dir=args.cache_dir, force=args.force)
        print(f"[HSVC] Pretrained (v5) -> {p}")


def _cmd_embed_index(args: argparse.Namespace) -> None:
    from hsvc.vc.index import embed_index_into_checkpoint

    dest, summary = embed_index_into_checkpoint(
        args.model,
        output_path=args.output or None,
        index_path=args.index or None,
        feat_dir=args.feat_dir or None,
        max_vectors=args.max_vectors,
        quant=args.quant,
        iters=args.iters,
        device=args.device,
    )
    print(
        f"[HSVC Index] Embedded {summary['num_vectors']:,} {summary['quant'].upper()} centroids "
        f"({summary['size_mb']:.2f} MB from {summary['num_source_frames']:,} frames) -> {dest}"
    )


def _cmd_info(args: argparse.Namespace) -> None:
    from hsvc.vc.convert import inspect_checkpoint

    info = inspect_checkpoint(args.checkpoint, cache_dir=args.cache_dir)
    if args.json:
        print(json.dumps(info, indent=2))
        return
    print(f"HSVC Checkpoint: {info['path']}")
    print(f"  Architecture : {info['architecture']} ({info['version']})")
    print(f"  Sample Rate  : {info['sample_rate']} Hz (ref: {info['ref_sample_rate']} Hz, label: {info['sr_label']})")
    print(f"  Parameters   : {info['params_m']:.2f}M ({info['num_params']:,}) · {', '.join(info['dtypes'])} · {info['size_mb']:.2f} MB")
    print(f"  Embedder     : {info['embedder_model']} · use_spec_res={info['use_spec_res']}")
    print(f"  Speakers     : {info['num_named_speakers']} named / {info['num_speaker_slots']} slots")
    if info["speakers_preview"]:
        preview = ", ".join(info["speakers_preview"][:12])
        suffix = f" ... (+{info['num_named_speakers'] - 12})" if info["num_named_speakers"] > 12 else ""
        print(f"  Sample Spks  : {preview}{suffix}")
    for key in ("model_name", "epoch", "step", "dataset_length", "creation_date", "author", "info"):
        if key in info:
            print(f"  {key:12s} : {info[key]}")
    if "embedded_index" in info:
        ei = info["embedded_index"]
        print(
            f"  Embedded Idx : {ei['num_vectors']:,} {ei['quant'].upper()} centroids "
            f"({ei['size_mb']:.2f} MB, dim={ei['dim']}, src_frames={ei['num_source_frames']:,})"
        )


def build_parser() -> argparse.ArgumentParser:
    from hsvc import __version__

    parser = argparse.ArgumentParser(
        prog="hsvc",
        description="HSVC — Standalone 48 kHz Harmonic-Spectral Voice Conversion CLI",
    )
    parser.add_argument("--version", action="version", version=f"hsvc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # infer
    p_inf = sub.add_parser("infer", help="Convert an audio file or directory of files.")
    p_inf.add_argument("--model", default="v5", help="Local .pth path or pretrained variant ('v5', 'v5-fp16').")
    p_inf.add_argument("--input", "-i", default="", help="Input audio file or directory.")
    p_inf.add_argument("--output", "-o", default="", help="Output WAV file or directory.")
    p_inf.add_argument("--speaker", "-s", default="0", help="Target speaker ID or speaker name.")
    p_inf.add_argument("--pitch", "-p", type=float, default=0.0, help="Pitch shift in semitones.")
    p_inf.add_argument("--target-sr", type=int, default=None, help="Zero-shot target sample rate (24000/32000/40000/44100/48000).")
    p_inf.add_argument("--streaming", action="store_true", help="Use bounded-context phase-continuous streaming.")
    p_inf.add_argument("--chunk-frames", type=int, default=8, help="Streaming chunk size in 10 ms frames (default: 8 = 80 ms).")
    p_inf.add_argument("--noise-scale", type=float, default=1.0, help="Aperiodic/breath noise multiplier.")
    p_inf.add_argument("--reduce-artifacts", action=argparse.BooleanOptionalAction, default=True, help="Control buzz, rumble, and high-frequency synthesis transients (default: enabled).")
    p_inf.add_argument("--index", default="", help="Optional external FAISS .index path (overrides embedded checkpoint index).")
    p_inf.add_argument("--index-rate", type=float, default=0.0, help="Feature retrieval blend ratio [0..1] (uses external .index or built-in embedded checkpoint index).")
    p_inf.add_argument("--adaptive-index", action=argparse.BooleanOptionalAction, default=True, help="Use cosine + norm-preserving + voiced-gated retrieval to protect cross-lingual intelligibility (default: enabled).")
    p_inf.add_argument("--tta2x", action="store_true", help="Run 2x half-stride (10 ms) embedder TTA in offline mode for sharper articulation and lower WER.")
    p_inf.add_argument("--match-loudness", action="store_true", help="Match output integrated LUFS loudness to input audio (with min-loudness floor and peak guard).")
    p_inf.add_argument("--min-loudness-lufs", type=float, default=-18.0, help="Minimum target loudness floor in LUFS when --match-loudness is enabled (default: -18.0).")
    p_inf.add_argument("--auto-pitch", type=float, default=0.0, help="Speech register auto-pitch matching strength [0..1] when ref-audio is supplied (0 disables; keep 0 for singing).")
    p_inf.add_argument("--broadband-noise-guard", action=argparse.BooleanOptionalAction, default=True, help="Suppress narrowband formant resonances on broadband pink/room noise (default: enabled).")
    p_inf.add_argument("--ref-audio", default="", help="Optional one-shot reference audio clip.")
    p_inf.add_argument("--ref-encoder", default="", help="Path to HSVCReferenceEncoder .pth sidecar.")
    p_inf.add_argument("--cleanup-mode", choices=("off", "light", "speech"), default="off", help="Optional denoiser.")
    p_inf.add_argument("--cleanup-strength", type=float, default=12.0, help="Denoiser attenuation limit in dB [1..30].")
    p_inf.add_argument("--cleanup-stage", choices=("input", "output", "both"), default="input")
    p_inf.add_argument("--noise-gate-db", type=float, default=-100.0, help="Soft background noise gate threshold in dB (<= -95 disables).")
    p_inf.add_argument("--embedder", default="auto", help="Speech embedder name or local directory ('auto' matches checkpoint).")
    p_inf.add_argument("--f0-method", choices=("rmvpe", "hspe", "hspe_fast"), default="hspe", help="Pitch/voicing extractor ('hspe', 'hspe_fast', or 'rmvpe').")
    p_inf.add_argument("--rmvpe-path", default=None, help="Optional local rmvpe.pt path (auto-downloads if omitted).")
    p_inf.add_argument("--hspe-path", default=None, help="Optional local hspe_offline.onnx or hspe_fast.onnx path (auto-downloads if omitted).")
    p_inf.add_argument("--device", default=None, help="PyTorch device (cuda, cpu, mps).")
    p_inf.add_argument("--cache-dir", default=None, help="Override HSVC cache directory.")
    p_inf.add_argument("--list-speakers", action="store_true", help="List available speakers in the checkpoint and exit.")
    p_inf.add_argument("--limit", type=int, default=40, help="Max speakers to display with --list-speakers.")
    p_inf.set_defaults(func=_cmd_infer)

    # oneshot
    p_os = sub.add_parser("oneshot", help="One-shot voice-to-voice conversion (offline or real-time streaming) from a 3-30 s reference clip.")
    p_os.add_argument("--model", default="v5", help="Local HSVC .pth path or pretrained variant ('v5', 'v5-fp16').")
    p_os.add_argument("--ref-encoder", required=True, help="Path to HSVCReferenceEncoder .pth sidecar.")
    p_os.add_argument("--ref-audio", "-r", required=True, help="3-30 s target reference audio clip.")
    p_os.add_argument("--input", "-i", required=True, help="Input audio file or directory.")
    p_os.add_argument("--output", "-o", required=True, help="Output WAV file or directory.")
    p_os.add_argument("--pitch", "-p", type=float, default=0.0, help="Pitch shift in semitones.")
    p_os.add_argument("--auto-pitch", type=float, default=0.0, help="Speech register auto-pitch matching strength [0..1] toward ref-audio (0 disables; keep 0 for singing).")
    p_os.add_argument("--adapt-steps", type=int, default=0, help="Optional fast test-time reference adaptation steps on ref-audio (e.g. 60 = ~6s on GPU for 17 KB timbre).")
    p_os.add_argument("--adapt-film-lora", action="store_true", help="Also adapt mergeable FiLM LoRA layers during --adapt-steps for higher speaker similarity.")
    p_os.add_argument("--adapt-lora-rank", type=int, default=8, help="Rank for --adapt-film-lora (default: 8).")
    p_os.add_argument("--broadband-noise-guard", action=argparse.BooleanOptionalAction, default=True)
    p_os.add_argument("--target-sr", type=int, default=None, help="Zero-shot target sample rate (16000..48000).")
    p_os.add_argument("--streaming", action="store_true", help="Use bounded-context phase-continuous real-time streaming.")
    p_os.add_argument("--chunk-frames", type=int, default=8, help="Streaming chunk size in 10 ms frames (default: 8 = 80 ms).")
    p_os.add_argument("--noise-scale", type=float, default=1.0)
    p_os.add_argument("--reduce-artifacts", action=argparse.BooleanOptionalAction, default=True)
    p_os.add_argument("--cleanup-mode", choices=("off", "light", "speech"), default="off")
    p_os.add_argument("--cleanup-strength", type=float, default=12.0)
    p_os.add_argument("--cleanup-stage", choices=("input", "output", "both"), default="input")
    p_os.add_argument("--noise-gate-db", type=float, default=-100.0)
    p_os.add_argument("--embedder", default="auto", help="Speech embedder name or local directory ('auto' matches checkpoint).")
    p_os.add_argument("--f0-method", choices=("rmvpe", "hspe", "hspe_fast"), default="hspe", help="Pitch/voicing extractor ('hspe', 'hspe_fast', or 'rmvpe').")
    p_os.add_argument("--rmvpe-path", default=None)
    p_os.add_argument("--hspe-path", default=None)
    p_os.add_argument("--device", default=None)
    p_os.add_argument("--cache-dir", default=None)
    p_os.set_defaults(func=_cmd_oneshot)

    # tts
    p_tts = sub.add_parser("tts", help="Multilingual HSVC-TTS synthesis driving any trained HSVC voice or one-shot reference.")
    p_tts.add_argument("--text", "-t", help="Input text to synthesize.")
    p_tts.add_argument("--output", "-o", help="Output WAV file path.")
    p_tts.add_argument("--lang", "-l", default="en", help="Language code (en, es, fr, de, it, ru, ar, hi, ta, tr, vi, zh, ja, ko, pt).")
    p_tts.add_argument("--tts-model", help="Path to a trained HSTTS .pth checkpoint. Downloads the official base by default.")
    p_tts.add_argument("--hsvc-model", help="HSVC voice checkpoint or variant. Defaults to the TTS package variant ('v5').")
    p_tts.add_argument("--speaker", "-s", help="Target speaker ID or name. Defaults to the package voice for the selected language.")
    p_tts.add_argument("--list-speakers", action="store_true", help="List package defaults and HSVC speaker names and IDs.")
    p_tts.add_argument("--ref-audio", "-r", default="", help="Optional 3-10 s reference audio for prosody style and/or one-shot timbre.")
    p_tts.add_argument("--ref-encoder", default="", help="Optional HSVCReferenceEncoder .pth for one-shot timbre cloning.")
    p_tts.add_argument("--style-lora", default="", help="Optional per-speaker Style LoRA .pth adapter (< 1 MB).")
    p_tts.add_argument("--target-f0", type=float, default=None, help="Target median pitch in Hz (reference or package default when omitted).")
    p_tts.add_argument("--pitch", "-p", type=float, default=0.0, help="Pitch shift in semitones.")
    p_tts.add_argument("--target-sr", type=int, default=None, help="Optional native multi-rate output (16000..48000).")
    p_tts.add_argument("--steps", type=int, default=8, help="OT-CFM midpoint sampling steps (default: 8).")
    p_tts.add_argument("--sway-coef", type=float, default=0.0, help="Optional F5-TTS sway time-schedule coefficient (e.g. -1.0; default: 0.0 uniform).")
    p_tts.add_argument("--solver", choices=("midpoint", "euler"), default="midpoint", help="OT-CFM ODE integrator (default: midpoint).")
    p_tts.add_argument("--cfg", type=float, default=1.5, help="Classifier-Free Guidance scale (default: 1.5).")
    p_tts.add_argument("--length-scale", type=float, default=1.0, help="Speaking rate multiplier (>1 slower, <1 faster).")
    p_tts.add_argument("--temperature", type=float, default=0.40, help="CFM prior sampling temperature.")
    p_tts.add_argument("--noise-scale", type=float, default=0.55, help="HSVC aperiodic noise excitation scale.")
    p_tts.add_argument("--voiced-hf-trim-db", type=float, default=6.0, help="Soft >3 kHz noise trim (dB) on voiced frames.")
    p_tts.add_argument("--seed", type=int, default=None)
    p_tts.add_argument("--no-phonemizer", action="store_true", help="Use UTF-8 bytes with legacy or byte-trained checkpoints.")
    p_tts.add_argument("--reduce-artifacts", action=argparse.BooleanOptionalAction, default=True)
    p_tts.add_argument("--embedder", default="auto", help="Speech embedder name or local directory ('auto' matches checkpoint).")
    p_tts.add_argument("--rmvpe-path", default=None)
    p_tts.add_argument("--device", default=None)
    p_tts.add_argument("--cache-dir", default=None)
    p_tts.set_defaults(func=_cmd_tts)

    # convert-sr
    p_conv = sub.add_parser("convert-sr", help="Convert an HSVC checkpoint to another sample rate and/or FP16.")
    p_conv.add_argument("--input", "-i", required=True, help="Source HSVC .pth checkpoint or pretrained variant.")
    p_conv.add_argument("--output", "-o", default="", help="Destination .pth file path (single-rate mode).")
    p_conv.add_argument("--target-sr", type=int, default=48000, help="Target sample rate in Hz (16000..48000).")
    p_conv.add_argument("--out-dir", default="", help="Output directory for batch multi-rate export.")
    p_conv.add_argument("--rates", type=int, nargs="+", default=[32000, 40000, 44100, 48000], help="Target rates for --out-dir.")
    p_conv.add_argument("--prefix", default=None, help="Optional filename prefix for --out-dir.")
    p_conv.add_argument("--fp16", action="store_true", help="Quantize weights to FP16 (~41 MB).")
    p_conv.add_argument("--cache-dir", default=None)
    p_conv.set_defaults(func=_cmd_convert_sr)

    # download
    p_dl = sub.add_parser("download", help="Download and verify official HSVC V5 weights, RMVPE, and embedders.")
    p_dl.add_argument("--model", nargs="*", default=None, help="Pretrained variants: v5, v5-fp16, v5-disc, v5-ref-encoder, v5-ref-encoder-fp16.")
    p_dl.add_argument("--rmvpe", action="store_true", help="Download RMVPE pitch predictor.")
    p_dl.add_argument("--hspe", action="store_true", help="Download HSPE and HSPE-Fast ONNX pitch predictors.")
    p_dl.add_argument("--embedder", default="", help="Download embedder (e.g. spin-v2).")
    p_dl.add_argument("--all", action="store_true", help="Download v5 generator + RMVPE + SpIn v2.")
    p_dl.add_argument("--force", action="store_true", help="Re-download even if already cached.")
    p_dl.add_argument("--cache-dir", default=None)
    p_dl.set_defaults(func=_cmd_download)

    # embed-index
    p_emb = sub.add_parser("embed-index", help="Embed a compact pure-tensor retrieval index directly inside a .pth checkpoint.")
    p_emb.add_argument("--model", "-m", required=True, help="Target .pth checkpoint file.")
    p_emb.add_argument("--output", "-o", default="", help="Optional output .pth path (modifies --model in place when omitted).")
    p_emb.add_argument("--index", default="", help="Legacy FAISS .index file to compress and embed.")
    p_emb.add_argument("--feat-dir", default="", help="Directory of prepared .npy/.npz features to cluster and embed.")
    p_emb.add_argument("--max-vectors", "-k", type=int, default=4096, help="Max prototype centroids (default: 4096, ~3 MB INT8).")
    p_emb.add_argument("--quant", choices=("int8", "fp16"), default="int8", help="Prototype quantization format (default: int8).")
    p_emb.add_argument("--iters", type=int, default=25, help="k-means iterations (default: 25).")
    p_emb.add_argument("--device", default=None, help="Device for k-means clustering (cuda or cpu).")
    p_emb.set_defaults(func=_cmd_embed_index)

    # info
    p_info = sub.add_parser("info", help="Inspect an HSVC .pth checkpoint.")
    p_info.add_argument("checkpoint", help="Local .pth path or pretrained variant ('v5', 'v5-fp16').")
    p_info.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_info.add_argument("--cache-dir", default=None)
    p_info.set_defaults(func=_cmd_info)

    # Passthrough subcommands for full training / preparation / pretraining / UI CLIs
    sub.add_parser("ui", add_help=False, help="Launch the minimal standalone Gradio web interface.")
    sub.add_parser("train", add_help=False, help="Fine-tune or train an HSVC voice model.")
    sub.add_parser("prepare", add_help=False, help="Unified HSVC dataset preprocessing, QA, and batched feature extraction.")
    sub.add_parser("prepare-pretrain", add_help=False, help="Build manifest and extract sharded .npz features for large pretraining corpora.")
    sub.add_parser("pretrain", add_help=False, help="Run multi-speaker/multilingual base pretraining.")
    sub.add_parser("train-tts", add_help=False, help="Train multilingual HSVC-TTS or a rapid per-speaker Style LoRA.")

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in ("ui", "train", "prepare", "prepare-pretrain", "pretrain", "train-tts"):
        cmd, rest = raw_argv[0], raw_argv[1:]
        if cmd == "ui":
            from hsvc.app import main as ui_main

            ui_main(rest)
            return
        if cmd == "train":
            from hsvc.vc.train import main as train_main

            train_main(rest)
            return
        if cmd == "train-tts":
            from hsvc.tts.train import main as train_tts_main

            train_tts_main(rest)
            return
        if cmd == "prepare":
            if "--manifest" in rest or "--manifest-only" in rest:
                from hsvc.vc.prepare_pretrain import main as prepare_pretrain_main

                prepare_pretrain_main(rest)
            else:
                from hsvc.vc.prepare import main as prepare_main

                prepare_main(rest)
            return
        if cmd == "prepare-pretrain":
            from hsvc.vc.prepare_pretrain import main as prepare_pretrain_main

            prepare_pretrain_main(rest)
            return
        if cmd == "pretrain":
            from hsvc.vc.pretrain import main as pretrain_main

            pretrain_main(rest)
            return

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command == "download" and args.all and not args.model:
        args.model = ["v5"]
    args.func(args)


if __name__ == "__main__":
    main()
