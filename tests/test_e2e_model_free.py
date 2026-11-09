"""End-to-end: synthetic two-speaker audio -> full model-free pipeline -> valid JSON.

Runs under the no_network guard: the analyzer must never open a socket.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.runner import _check_order, run
from audioanalizer.pipeline.stages import DEFAULT_STAGES
from audioanalizer.schema import AnalysisOutput
from tests.synth import natural_conversation


class _ArrayIngest:
    """Replaces the ffmpeg-based ingest so the test needs no mp3 on disk."""

    name = "ingest"
    requires: tuple[str, ...] = ()
    provides = ("audio", "input_info")

    def __init__(self, audio: np.ndarray, sr: int):
        self.audio, self.sr = audio, sr

    def __call__(self, ctx: Context) -> None:
        from audioanalizer.schema import output as S

        ctx.audio = self.audio
        ctx.sample_rate = self.sr
        ctx.input_info = S.InputInfo(
            file_name="synthetic.wav", sha256="0" * 64, format="wav",
            duration_sec=len(self.audio) / self.sr, sample_rate_hz=self.sr, channels=1,
        )


@pytest.fixture(scope="module")
def result() -> AnalysisOutput:
    audio, _turns, _dur = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    _check_order(stages)
    return run(Path("synthetic.wav"), Config.model_free(), stages)


def test_runs_offline(no_network):
    audio, _, _ = natural_conversation()
    stages = [_ArrayIngest(audio, 16000), *DEFAULT_STAGES[1:]]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    assert out.schema_version


def test_output_validates_and_roundtrips(result):
    text = result.model_dump_json(by_alias=True)
    again = AnalysisOutput.model_validate(json.loads(text))
    assert again.input.duration_sec == pytest.approx(30.0, abs=0.01)


def test_two_speakers_found(result):
    assert result.conversation.speaker_count == 2
    assert len(result.speakers) == 2
    shares = sorted(result.conversation.speech_share.values(), reverse=True)
    assert shares[0] > 0.5 and shares[1] < 0.3  # A dominates


def test_main_speaker_is_the_dominant_one(result):
    top = result.main_speaker_candidates[0]
    dominant = max(result.conversation.speech_share, key=result.conversation.speech_share.get)
    assert top.speaker_id == dominant
    assert top.signals.spoke_first


def test_acoustic_tier_reported(result):
    assert result.language_support, "language_support must be filled even without STT"
    assert all(ls.tier_reached == "acoustic" for ls in result.language_support)
    assert result.transcript.segments == []


def test_voice_and_affect_present(result):
    for spk in result.speakers:
        assert spk.voice.f0_median_hz is not None
        assert spk.affect.arousal_index_mean is not None
    medians = sorted(s.voice.f0_median_hz for s in result.speakers)
    assert 100 < medians[0] < 145   # A ~120 Hz
    assert 180 < medians[1] < 240   # B ~210 Hz


def test_excited_turn_flagged(result):
    dominant = max(result.conversation.speech_share, key=result.conversation.speech_share.get)
    spk = next(s for s in result.speakers if s.id == dominant)
    hits = [h for h in spk.affect.high_arousal_segments if h.end_sec > 16.0 and h.start_sec < 22.0]
    assert hits, "A's raised-pitch, louder turn at 16-22 s should be flagged"


def test_audio_quality_filled(result):
    q = result.audio_quality
    assert q.integrated_loudness_lufs is not None
    assert q.snr_db is not None and q.snr_db > 20
    assert q.clipping_ratio == pytest.approx(0.0, abs=1e-4)


def test_timeline_resolution(result):
    tl = result.timeline
    assert tl.resolution_sec == 1.0
    # ceil(30 s / 1 s) bins, the same bins as the loudness and f0 arrays
    assert len(tl.speaker_activity) == 30
    assert len(tl.loudness_lufs_short_term) == 30
    assert any(f.active for f in tl.speaker_activity)


@pytest.mark.parametrize("failing", [st.name for st in DEFAULT_STAGES[1:]])
def test_a_failing_stage_is_a_warning_not_a_lost_run(failing, monkeypatch):
    """Any stage after ingest that raises (a CUDA out-of-memory error, a model bug) is
    reported and skipped; the JSON is still built from everything else."""
    audio, _, _ = natural_conversation()

    class Broken:
        def __init__(self, stage):
            self.name, self.requires, self.provides = stage.name, stage.requires, stage.provides

        def __call__(self, ctx):
            raise RuntimeError("CUDA out of memory (simulated)")

    stages = [_ArrayIngest(audio, 16000)] + [
        Broken(st) if st.name == failing else st for st in DEFAULT_STAGES[1:]
    ]
    out = run(Path("synthetic.wav"), Config.model_free(), stages)
    failed = [w for w in out.analysis.warnings if w.code == "STAGE_FAILED"]
    assert [w.message.split(":")[0] for w in failed] == [failing]
    AnalysisOutput.model_validate(json.loads(out.model_dump_json(by_alias=True)))
