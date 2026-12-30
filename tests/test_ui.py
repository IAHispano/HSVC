"""Tests for the standalone minimal Gradio interface (hsvc.app / app.py / hsvc ui)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from hsvc import app as ui_app
from hsvc.vc.model import HSVCConfig, HSVCGenerator


def test_ui_helper_parsers():
    assert ui_app._parse_optional_sr("Auto / Native") is None
    assert ui_app._parse_optional_sr("48000") == 48000
    assert ui_app._parse_optional_sr("32000") == 32000
    assert ui_app._parse_train_sr("auto") == "auto"
    assert ui_app._parse_train_sr("0 (keep base)") == "0"
    assert ui_app._parse_train_sr("44100") == "44100"
    assert ui_app._parse_speaker_choice("exp_ex01 [id=12] (en)") == "exp_ex01"
    assert ui_app._parse_speaker_choice("42") == "42"
    assert ui_app._resolve_device_choice("auto") is None
    assert ui_app._resolve_device_choice("cpu") == "cpu"


def test_load_speaker_choices_and_checkpoint_markdown(tmp_path):
    choices, default, note = ui_app._load_speaker_choices("v5", cache_dir=str(tmp_path))
    assert len(choices) > 0
    assert default in choices
    assert "V5" in note

    cfg = HSVCConfig(
        sample_rate=48000,
        content_dim=768,
        bottleneck_dim=32,
        hidden_dim=32,
        spk_dim=32,
        num_protos=4,
        n_enc_layers=1,
        n_dec_1d_layers=1,
        n_spec_2d_layers=1,
        spec_2d_channels=16,
        erb_2d_bins=16,
        n_erb_bands=16,
        num_speakers=4,
    )
    ckpt = tmp_path / "mini_voice.pth"
    HSVCGenerator(cfg).eval().export_package(str(ckpt), speaker_map={"alice": 0, "bob": 1})

    local_choices, local_default, local_note = ui_app._load_speaker_choices(str(ckpt), cache_dir=str(tmp_path))
    assert local_choices == ["alice [id=0]", "bob [id=1]"]
    assert local_default == "alice [id=0]"
    assert "48000 Hz" in local_note

    from hsvc.vc.convert import inspect_checkpoint

    md = ui_app._format_checkpoint_markdown(inspect_checkpoint(str(ckpt)))
    assert "48000 Hz" in md
    assert "alice" in md


def test_cli_ui_help():
    res = subprocess.run(
        [sys.executable, "-m", "hsvc.cli", "ui", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--port" in res.stdout
    assert "--host" in res.stdout


def test_build_gradio_blocks_when_gradio_installed(tmp_path):
    if ui_app.gr is None:
        pytest.skip("gradio optional extra not installed")
    demo = ui_app.build_app(cache_dir=str(tmp_path))
    assert isinstance(demo, ui_app.gr.Blocks)
    # Verify Gradio config serializes cleanly with all 4 top-level tabs and event listeners
    cfg = demo.get_config_file()
    labels = {
        comp.get("props", {}).get("label")
        for comp in cfg.get("components", [])
        if isinstance(comp, dict)
    }
    for expected_tab in ("Voice Conversion", "Multilingual TTS (HSTTS)", "Train & Prepare", "Model Tools"):
        assert expected_tab in labels, f"Missing tab '{expected_tab}' in {labels}"
    assert len(cfg.get("dependencies", [])) >= 12
