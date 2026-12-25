"""Unit tests for native pure-tensor EmbeddedFeatureIndex inside HSVC checkpoints."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from hsvc import (
    EmbeddedFeatureIndex,
    HSVCConfig,
    HSVCGenerator,
    convert_hsvc_checkpoint,
    embed_index_into_checkpoint,
    extract_embedded_index,
    inspect_checkpoint,
    inspect_embedded_index,
)
from hsvc.vc.pipeline import HSVCPipeline


def _tiny_config() -> HSVCConfig:
    return HSVCConfig(
        content_dim=32,
        bottleneck_dim=32,
        hidden_dim=32,
        spk_dim=32,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=16,
        erb_2d_bins=16,
        num_speakers=4,
        n_erb_bands=16,
        use_spec_res=False,
        embedder_model="spin-v2",
    )


def test_embedded_index_int8_and_fp16_roundtrip_and_weights_only():
    rng = np.random.default_rng(42)
    centers = rng.standard_normal((12, 32)).astype(np.float32) * 2.0
    feats = np.concatenate([centers[i % 12][None, :] + 0.05 * rng.standard_normal((25, 32)).astype(np.float32) for i in range(12)], axis=0)

    for quant in ("int8", "fp16"):
        idx = EmbeddedFeatureIndex.from_features(feats, max_vectors=16, quant=quant, iters=10, device="cpu")
        assert idx.ntotal == 16
        assert idx.dim == 32
        assert idx.num_source_frames == len(feats)

        payload = idx.to_dict()
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = os.path.join(td, f"model_{quant}.pth")
            gen = HSVCGenerator(_tiny_config()).eval()
            gen.export_package(ckpt_path, speaker_map={"spk0": 0}, fp16=True, feature_index=payload)

            # Must load cleanly under strict weights_only=True
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            meta = inspect_embedded_index(raw)
            assert meta is not None
            assert meta["num_vectors"] == 16
            assert meta["quant"] == quant
            assert meta["dim"] == 32

            loaded = extract_embedded_index(raw, device="cpu")
            assert loaded is not None
            assert loaded.ntotal == 16

            # Query near center 0 should retrieve close to center 0
            q = torch.from_numpy(centers[0:2]).unsqueeze(0)  # [1, 2, 32]
            out = loaded.retrieve_torch(q, index_rate=1.0, k=4)
            assert out.shape == q.shape
            cos = torch.nn.functional.cosine_similarity(out[0], q[0], dim=-1)
            assert float(cos.min()) > 0.95

            # Adaptive mode with unvoiced f0 should attenuate retrieval strongly
            f0_unvoiced = np.zeros(4, dtype=np.float32)
            out_adapt = loaded.retrieve_torch(q, index_rate=0.75, k=4, f0_100=f0_unvoiced, adaptive=True)
            diff_adapt = (out_adapt - q).abs().mean().item()
            diff_plain = (loaded.retrieve_torch(q, index_rate=0.75, k=4) - q).abs().mean().item()
            assert diff_adapt < diff_plain * 0.5


def test_convert_and_inspect_preserve_embedded_index():
    rng = np.random.default_rng(7)
    feats = rng.standard_normal((120, 32)).astype(np.float32)
    idx = EmbeddedFeatureIndex.from_features(feats, max_vectors=24, quant="int8", iters=8, device="cpu")

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src_48k.pth")
        dst = os.path.join(td, "dst_32k.pth")
        gen = HSVCGenerator(_tiny_config()).eval()
        gen.export_package(src, speaker_map={"spk0": 0}, feature_index=idx.to_dict())

        info_src = inspect_checkpoint(src)
        assert "embedded_index" in info_src
        assert info_src["embedded_index"]["num_vectors"] == 24

        convert_hsvc_checkpoint(src, dst, target_sr=32000, fp16=True)
        info_dst = inspect_checkpoint(dst)
        assert info_dst["sample_rate"] == 32000
        assert "embedded_index" in info_dst
        assert info_dst["embedded_index"]["num_vectors"] == 24


def test_embed_index_into_checkpoint_from_feat_dir_and_pipeline_fallback():
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        feat_dir = os.path.join(td, "feats")
        os.makedirs(feat_dir)
        np.save(os.path.join(feat_dir, "clip0.npy"), rng.standard_normal((60, 32)).astype(np.float32))
        np.savez(os.path.join(feat_dir, "clip1.npz"), content_50hz=rng.standard_normal((60, 32)).astype(np.float32))

        ckpt_path = os.path.join(td, "voice.pth")
        gen = HSVCGenerator(_tiny_config()).eval()
        gen.export_package(ckpt_path, speaker_map={"spk0": 0})
        assert "embedded_index" not in inspect_checkpoint(ckpt_path)

        out_path, summary = embed_index_into_checkpoint(
            ckpt_path, feat_dir=feat_dir, max_vectors=32, quant="int8", iters=6, device="cpu"
        )
        assert os.path.abspath(out_path) == os.path.abspath(ckpt_path)
        assert summary["num_vectors"] == 32
        assert summary["num_source_frames"] == 120

        loaded_model, _ = HSVCGenerator.from_package(ckpt_path, device="cpu")
        assert getattr(loaded_model, "_embedded_index_dict", None) is not None

        # Verify HSVCPipeline retrieval uses embedded index when faiss_index is None
        pipe = object.__new__(HSVCPipeline)
        pipe.faiss_index = None
        pipe.faiss_feats = None
        pipe.embedded_index = EmbeddedFeatureIndex.from_dict(loaded_model._embedded_index_dict, device="cpu")
        assert pipe.has_index is True

        q = rng.standard_normal((10, 32)).astype(np.float32)
        blended = pipe._apply_index_retrieval(q, index_rate=0.5)
        assert blended.shape == q.shape
        assert not np.allclose(blended, q)
