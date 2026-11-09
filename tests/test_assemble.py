"""assemble.build_output: speaker turn stats, timeline bins and the fallbacks used when a
stage did not run (None for what was not computed, never a zero placeholder)."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, Turn
from audioanalizer.pipeline.stages.assemble import build_output
from audioanalizer.schema import output as S

SR = 16000

# SPK_00 holds one merged 20 s turn (two short pauses inside it); SPK_01 only backchannels.
ONE_TURN_DIAR = [
    DiarSegment(0.0, 10.0, "SPK_00"),
    DiarSegment(4.0, 4.4, "SPK_01"),
    DiarSegment(10.6, 11.0, "SPK_00"),
    DiarSegment(11.5, 20.0, "SPK_00"),
    DiarSegment(14.0, 14.4, "SPK_01"),
]


def _ctx(diar, duration_sec=30.0, turns=(), overlap_measurable=True):
    ctx = Context(config=Config.model_free(), input_path=Path("x.mp3"))
    ctx.audio = np.zeros(round(duration_sec * SR), dtype=np.float32)
    ctx.sample_rate = SR
    ctx.input_info = S.InputInfo(
        file_name="x.mp3", sha256="0" * 64, format="mp3", duration_sec=duration_sec,
        sample_rate_hz=SR, channels=1,
    )
    ctx.diar_segments = list(diar)
    ctx.turns = list(turns)
    ctx.overlap_measurable = overlap_measurable
    return ctx


def _build(ctx):
    analysis = S.AnalysisInfo(
        analyzer_version="test", created_at=datetime.now(UTC), processing_time_sec=0.0,
        device="cpu", pipeline=S.PipelineInfo(),
    )
    return build_output(ctx, analysis)


def _speaker(out, spk):
    return next(s for s in out.speakers if s.id == spk)


# ------------------------------------------------------------------ speaker turn stats


def test_speaker_turn_stats_come_from_conversation_turns():
    out = _build(_ctx(ONE_TURN_DIAR, turns=[Turn("SPK_00", 0.0, 20.0)]))
    a, b = _speaker(out, "SPK_00"), _speaker(out, "SPK_01")
    # one merged turn, not three diar segments
    assert (a.turn_count, a.mean_turn_sec, a.longest_turn_sec) == (1, 20.0, 20.0)
    # backchannels are not turns: a measured 0, with no turn length to report
    assert (b.turn_count, b.mean_turn_sec, b.longest_turn_sec) == (0, None, None)
    assert sum(s.turn_count for s in out.speakers) == out.conversation.turn_count == 1
    # speech time, first / last speech and active segments stay diarization-based
    assert a.total_speech_sec == pytest.approx(18.9)
    assert (a.first_speech_sec, a.last_speech_sec) == (0.0, 20.0)
    assert len(a.active_segments) == 3
    assert b.total_speech_sec == pytest.approx(0.8)
    assert (b.first_speech_sec, b.last_speech_sec) == (4.0, 14.4)
    assert len(b.active_segments) == 2


def test_speaker_turn_stats_average_over_the_speakers_turns():
    turns = [Turn("SPK_00", 0.0, 10.0), Turn("SPK_01", 10.5, 12.0), Turn("SPK_00", 15.0, 18.0)]
    diar = [DiarSegment(t.start_sec, t.end_sec, t.speaker_id) for t in turns]
    out = _build(_ctx(diar, turns=turns))
    a, b = _speaker(out, "SPK_00"), _speaker(out, "SPK_01")
    assert (a.turn_count, a.mean_turn_sec, a.longest_turn_sec) == (2, 6.5, 10.0)
    assert (b.turn_count, b.mean_turn_sec, b.longest_turn_sec) == (1, 1.5, 1.5)


# -------------------------------------------------------------------------- timeline


def _active_bins(out, spk):
    return [i for i, f in enumerate(out.timeline.speaker_activity) if spk in f.active]


def test_timeline_has_one_bin_per_resolution_step_like_loudness_and_f0():
    diar = [DiarSegment(0.0, 10.0, "SPK_00"), DiarSegment(15.2, 15.8, "SPK_01")]
    out = _build(_ctx(diar, duration_sec=30.0))
    frames = out.timeline.speaker_activity
    assert len(frames) == 30  # ceil(30 s / 1 s), as dsp / prosody bin loudness and f0
    assert [f.t_sec for f in frames] == [float(i) for i in range(30)]
    # a segment ending exactly on a bin edge is not active in the next bin
    assert _active_bins(out, "SPK_00") == list(range(10))
    # a reply shorter than the resolution still shows in the bin it falls in
    assert _active_bins(out, "SPK_01") == [15]


def test_timeline_last_partial_bin_is_kept():
    out = _build(_ctx([DiarSegment(29.0, 30.5, "SPK_00")], duration_sec=30.5))
    assert len(out.timeline.speaker_activity) == 31
    assert _active_bins(out, "SPK_00") == [29, 30]


def test_timeline_bin_edges_are_robust_to_float_steps():
    ctx = _ctx([DiarSegment(0.3, 0.5, "SPK_00")], duration_sec=1.0)
    ctx.config.thresholds.timeline_resolution_sec = 0.1
    out = _build(ctx)
    assert len(out.timeline.speaker_activity) == 10
    assert _active_bins(out, "SPK_00") == [3, 4]
    assert out.timeline.speaker_activity[3].t_sec == 0.3


# ------------------------------------------------------------------------- fallbacks


def test_language_fallback_is_undetermined_without_confidence():
    out = _build(_ctx([DiarSegment(0.0, 5.0, "SPK_00")]))
    assert out.language.primary == "und"
    assert out.language.primary_confidence is None


@pytest.mark.parametrize("overlap_measurable", [True, False])
def test_conversation_fallback_reports_none_for_what_was_not_computed(overlap_measurable):
    # SPK_00 speaks 3 s and SPK_01 1 s of a 10 s file; the interaction stage did not run
    diar = [DiarSegment(0.0, 3.0, "SPK_00"), DiarSegment(5.0, 6.0, "SPK_01")]
    out = _build(_ctx(diar, duration_sec=10.0, overlap_measurable=overlap_measurable))
    c = out.conversation
    assert (c.overlap_sec, c.overlap_ratio, c.interruption_matrix) == (None, None, None)
    assert (c.turn_count, c.mean_turn_sec) == (None, None)
    assert c.response_latency == S.LatencyStats(mean_sec=None, median_sec=None, p90_sec=None)
    assert c.response_latency.count == 0
    # what the diarization gives directly is still reported
    assert c.speaker_count == 2
    assert c.total_speech_sec == pytest.approx(4.0)
    assert c.speech_ratio == pytest.approx(0.4)
    assert c.silence_ratio == pytest.approx(0.6)
    assert c.speech_share == {"SPK_00": 0.3, "SPK_01": 0.1}
    assert c.gini_speech_share == pytest.approx(0.25)
    for spk in out.speakers:
        assert all(v is None for v in spk.interaction.model_dump().values()), spk.id
        # no turns were built: not "zero turns"
        assert (spk.turn_count, spk.mean_turn_sec, spk.longest_turn_sec) == (None, None, None)


def test_conversation_fallback_counts_the_turns_it_has():
    turns = [Turn("SPK_00", 0.0, 3.0), Turn("SPK_01", 5.0, 6.0)]
    diar = [DiarSegment(t.start_sec, t.end_sec, t.speaker_id) for t in turns]
    c = _build(_ctx(diar, duration_sec=10.0, turns=turns)).conversation
    assert (c.turn_count, c.mean_turn_sec) == (2, 2.0)


def test_conversation_from_the_interaction_stage_is_kept():
    ctx = _ctx([DiarSegment(0.0, 3.0, "SPK_00")], duration_sec=10.0)
    ctx.conversation = S.Conversation(
        speaker_count=1, total_speech_sec=3.0, speech_ratio=0.3, silence_ratio=0.7,
        overlap_sec=0.0, overlap_ratio=0.0, turn_count=1, mean_turn_sec=3.0,
        speech_share={"SPK_00": 0.3}, gini_speech_share=0.0,
    )
    assert _build(ctx).conversation is ctx.conversation
