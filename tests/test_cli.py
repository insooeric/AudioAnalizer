"""CLI: clear one-line errors instead of tracebacks, output paths checked before the
analysis, UTF-8 JSON on stdout whatever the console code page."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from audioanalizer.cli import app
from tests.synth import natural_conversation

ROOT = Path(__file__).resolve().parents[1]
MODEL_FREE = ROOT / "configs" / "model_free.yaml"
runner = CliRunner()


@pytest.fixture(scope="module")
def korean_wav(tmp_path_factory) -> Path:
    audio, _, _ = natural_conversation()
    path = tmp_path_factory.mktemp("cli") / "회의 녹음.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def test_json_on_stdout_is_utf8(korean_wav, no_network):
    res = runner.invoke(app, ["analyze", str(korean_wav), "-c", str(MODEL_FREE)])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout_bytes.decode("utf-8"))
    assert out["input"]["file_name"] == "회의 녹음.wav"


def test_output_folder_is_created_and_a_folder_is_refused(korean_wav, tmp_path, no_network):
    target = tmp_path / "results" / "out.json"
    res = runner.invoke(app, ["analyze", str(korean_wav), "-c", str(MODEL_FREE), "-o", str(target)])
    assert res.exit_code == 0, res.output
    assert json.loads(target.read_text(encoding="utf-8"))["schema_version"]
    res = runner.invoke(app, ["analyze", str(korean_wav), "-c", str(MODEL_FREE), "-o", str(tmp_path)])
    assert res.exit_code == 2 and "is a folder" in res.output


def test_missing_or_bad_config_is_a_one_line_error(korean_wav, tmp_path):
    res = runner.invoke(app, ["analyze", str(korean_wav), "-c", str(tmp_path / "nope.yaml")])
    assert res.exit_code == 2 and "config file not found" in res.output
    bad = tmp_path / "bad.yaml"
    bad.write_text("stt:\n  beam_sise: 3\n", encoding="utf-8")  # misspelt key
    res = runner.invoke(app, ["analyze", str(korean_wav), "-c", str(bad)])
    assert res.exit_code == 2 and "bad config" in res.output and "Traceback" not in res.output


def test_unreadable_media_is_a_one_line_error(tmp_path):
    fake = tmp_path / "notes.mp3"
    fake.write_bytes(b"this is not audio at all" * 100)
    res = runner.invoke(app, ["analyze", str(fake), "-c", str(MODEL_FREE)])
    assert res.exit_code == 2 and res.output.startswith("error: ")


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "configs").glob("*.yaml")))
def test_shipped_configs_load(name):
    from audioanalizer.config import Config

    cfg = Config.load(ROOT / "configs" / name)
    if name == "finetuned.yaml":  # every fine-tune route turns its spelled numbers into digits
        assert cfg.stt.per_language_models and cfg.stt.spelled_numbers == "per_language_models"
