"""audioanalizer.dsp pitch / nuclei / robust-stat helpers and the Prosody stage on
synthetic audio."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt
from synth import (
    SR,
    TALKER_A,
    A,
    B,
    SynthSpeaker,
    SynthTurn,
    natural_conversation,
    render,
    two_speaker_conversation,
)

from audioanalizer import dsp
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment
from audioanalizer.pipeline.stages import prosody as prosody_stage
from audioanalizer.pipeline.stages.prosody import Prosody, _Tracks
from audioanalizer.voice_quality import VoiceQuality


def _single_turn(speaker, sec: float = 4.0):
    audio, _ = render([SynthTurn(speaker, 0.2, 0.2 + sec)], sec + 0.4)
    return audio


# --------------------------------------------------------------------------- f0


@pytest.mark.parametrize("speaker", [A, B])
def test_f0_track_on_steady_synthetic_voice(speaker):
    audio = _single_turn(speaker)
    res = dsp.f0_track(audio, SR, frame_sec=0.04, hop_sec=0.01, f0_min_hz=60, f0_max_hz=500)
    inside = (res.times > 0.4) & (res.times < 4.0)
    f0 = res.f0_hz[inside]
    voiced = res.voiced[inside]
    assert voiced.mean() > 0.6
    assert np.nanmedian(f0) == pytest.approx(speaker.f0_hz, rel=0.05)
    # no octave errors on a clean periodic signal
    assert np.nanpercentile(f0, [5, 95]) == pytest.approx([speaker.f0_hz] * 2, rel=0.05)
    # the silence around the turn is unvoiced
    assert not res.voiced[res.times < 0.15].any()
    assert len(res.f0_hz) == len(res.times) == len(res.voiced) == 1 + len(audio) // 160


def test_f0_track_frame_too_short_raises():
    with pytest.raises(ValueError, match="frame"):
        dsp.f0_track(np.zeros(SR), SR, frame_sec=0.01, hop_sec=0.01, f0_min_hz=60)


def test_f0_track_pure_sine():
    t = np.arange(2 * SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 180.0 * t)
    res = dsp.f0_track(x, SR, frame_sec=0.04, hop_sec=0.01)
    assert np.nanmedian(res.f0_hz) == pytest.approx(180.0, rel=0.01)
    assert res.voiced[5:-5].all()


def test_hz_to_semitones():
    assert dsp.hz_to_semitones(27.5) == pytest.approx(0.0)
    assert dsp.hz_to_semitones(55.0) == pytest.approx(12.0)
    assert dsp.hz_to_semitones(440.0) == pytest.approx(48.0)
    out = dsp.hz_to_semitones(np.array([110.0, np.nan]))
    assert out[0] == pytest.approx(24.0) and np.isnan(out[1])


# --------------------------------------------------------------------------- syllable nuclei


@pytest.mark.parametrize("speaker", [A, B])
def test_syllable_nuclei_rate_matches_am_rate(speaker):
    audio = _single_turn(speaker, sec=6.0)
    hop = 0.01
    f0 = dsp.f0_track(audio, SR, frame_sec=0.04, hop_sec=hop)
    rms, _ = dsp.rms_db_track(audio, SR, 0.03, hop)
    nuclei = dsp.syllable_nuclei(rms, f0.voiced, hop)
    inside = nuclei[(nuclei > 0.3) & (nuclei < 6.1)]
    rate = len(inside) / 5.8
    assert rate == pytest.approx(speaker.syllable_rate_hz, rel=0.2)
    # nuclei are spaced roughly one AM period apart
    assert np.median(np.diff(inside)) == pytest.approx(1.0 / speaker.syllable_rate_hz, rel=0.15)


def test_syllable_nuclei_none_in_silence():
    rng = np.random.default_rng(0)
    noise = 0.001 * rng.standard_normal(3 * SR)
    rms, _ = dsp.rms_db_track(noise, SR, 0.03, 0.01)
    assert len(dsp.syllable_nuclei(rms, np.zeros(len(rms), bool), 0.01)) == 0


# --------------------------------------------------------------------------- robust stats


def test_ema_time_aware():
    tau = 1.0
    gain = 1.0 - np.exp(-0.5 / tau)
    # each value holds until the next sample; ema_i is the past, without x_i
    out = dsp.ema_time_aware([1.0, 1.0, 5.0, 5.0], [0.0, 0.5, 1.0, 1.5], tau)
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0, 1.0 + 4.0 * gain])
    # seeded: the first sample is compared with the seed, not with itself
    assert dsp.ema_time_aware([3.0, 3.0], [0.0, 0.01], 60.0, seed=1.0)[0] == 1.0
    # NaN samples are skipped: the last finite value keeps holding
    out = dsp.ema_time_aware([1.0, np.nan, 3.0, 3.0], [0.0, 0.5, 1.0, 1.5], tau)
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0, 1.0 + 2.0 * gain])


def test_median_mad_and_robust_z():
    v = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    med, mad = dsp.median_mad(v)
    assert med == 3.0 and mad == 1.0
    assert dsp.robust_z(3.0 + 1.4826, med, mad) == pytest.approx(1.0)
    assert np.isnan(dsp.robust_z(1.0, 0.0, 0.0))  # degenerate scale -> NaN
    assert dsp.robust_z(1.4826, 0.0, 0.0, mad_floor=1.0) == pytest.approx(1.0)
    z = dsp.robust_z(np.array([0.0, 1.4826]), 0.0, 1.0)
    np.testing.assert_allclose(z, [0.0, 1.0])
    assert np.isnan(dsp.median_mad(np.array([np.nan]))[0])


def test_runs_and_spans():
    assert dsp.bool_runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert dsp.merge_spans([(0, 1), (1.5, 2), (5, 6)], max_gap_sec=1.0) == [(0, 2), (5, 6)]
    times = np.arange(10) * 0.1
    m = dsp.mask_from_spans([(0.25, 0.55)], times)
    assert m.tolist() == [False, False, False, True, True, True, False, False, False, False]


# --------------------------------------------------------------------------- stage


def _conversation_ctx():
    audio, turns, dur = two_speaker_conversation()
    ctx = Context(config=Config.model_free(), input_path=Path("synthetic.wav"))
    ctx.audio = audio
    ctx.sample_rate = SR
    ids = {"A": "SPK_00", "B": "SPK_01"}
    ctx.diar_segments = [DiarSegment(t.start_sec, t.end_sec, ids[t.speaker.id]) for t in turns]
    return ctx, turns, dur


def _overlaps(seg, start, end) -> bool:
    return seg.start_sec < end and seg.end_sec > start


def test_prosody_stage_voice_and_tracks():
    ctx, turns, dur = _conversation_ctx()
    Prosody()(ctx)
    cfg = ctx.config
    a, b = ctx.voice_by_speaker["SPK_00"], ctx.voice_by_speaker["SPK_01"]
    assert a.f0_median_hz == pytest.approx(120.0, rel=0.10)
    assert b.f0_median_hz == pytest.approx(210.0, rel=0.10)
    # the excited turn (x1.25) lifts A's p95 and widens the range
    assert a.f0_p95_hz > a.f0_median_hz * 1.15
    assert a.f0_range_semitones == pytest.approx(12 * np.log2(1.25), abs=0.5)
    for v in (a, b):
        assert v.f0_mean_hz and v.f0_std_hz is not None and v.f0_p5_hz
        assert v.monotony_index is not None and 0.0 <= v.monotony_index <= 1.0
        assert v.intensity_mean_db is not None and v.intensity_mean_db < 0
        assert v.intensity_std_db is not None and v.intensity_range_db is not None
        assert v.voiced_ratio is not None and 0.5 < v.voiced_ratio <= 1.0
        assert v.spectral_tilt_db is not None and v.spectral_tilt_db < 0  # 1/k harmonics
    # B is monotone (one pitch); A moved for one turn
    assert b.monotony_index > a.monotony_index

    # whole-file tracks
    n = 1 + int(len(ctx.audio) // round(cfg.prosody.frame_sec * SR))
    assert ctx.frame_sec == cfg.prosody.frame_sec
    assert len(ctx.f0_track_hz) == len(ctx.intensity_track_db) == n
    hop = cfg.prosody.frame_sec
    around_3s = [v for v in ctx.f0_track_hz[int(2.5 / hop) : int(3.5 / hop)] if v is not None]
    assert len(around_3s) > 50 and np.median(around_3s) == pytest.approx(120.0, rel=0.05)
    assert ctx.f0_track_hz[int(6.3 / cfg.prosody.frame_sec)] is None  # gap between turns
    speech_sec = sum(t.end_sec - t.start_sec for t in turns)
    assert len(ctx.syllable_nuclei_sec) == pytest.approx(5.0 * speech_sec, rel=0.25)
    assert ctx.syllable_nuclei_sec == sorted(ctx.syllable_nuclei_sec)

    # per-speaker f0 timeline at timeline resolution
    n_bins = int(np.ceil(dur / cfg.thresholds.timeline_resolution_sec))
    for spk in ("SPK_00", "SPK_01"):
        assert len(ctx.f0_tracks[spk]) == n_bins
    assert ctx.f0_tracks["SPK_00"][3] == pytest.approx(120.0, rel=0.05)
    assert ctx.f0_tracks["SPK_00"][18] == pytest.approx(150.0, rel=0.05)
    assert ctx.f0_tracks["SPK_00"][7] is None  # B talking, A silent
    assert ctx.f0_tracks["SPK_01"][7] == pytest.approx(210.0, rel=0.05)
    assert ctx.f0_tracks["SPK_01"][3] is None

    assert ctx.pipeline_info.prosody is not None
    assert ctx.pipeline_info.prosody.name == "audioanalizer.dsp"  # no GPL Praat binding
    assert not [w for w in ctx.warnings if w.code == "STAGE_STUB"]


def test_prosody_stage_affect_flags_excited_turn_only():
    ctx, _turns, _dur = _conversation_ctx()
    Prosody()(ctx)
    cfg = ctx.config.prosody
    aff = ctx.affect_by_speaker["SPK_00"]
    assert aff.model_emotion is None
    assert aff.ema_window_sec == cfg.ema_window_sec
    assert aff.high_arousal_threshold == cfg.high_arousal_threshold
    bl = aff.baseline
    assert bl.f0_median_semitones == pytest.approx(12 * np.log2(120 / 27.5), abs=0.5)
    assert bl.f0_mad_semitones is not None and bl.intensity_median_db is not None
    assert bl.intensity_mad_db is not None
    assert bl.rate_median_syl_per_sec == pytest.approx(5.0, rel=0.2)
    assert bl.rate_mad_syl_per_sec is not None

    segs = aff.high_arousal_segments
    assert any(_overlaps(s, 16.0, 22.0) for s in segs), segs
    assert not any(_overlaps(s, 0.5, 6.0) for s in segs), segs
    hot = next(s for s in segs if _overlaps(s, 16.0, 22.0))
    assert hot.peak_index >= cfg.high_arousal_threshold
    assert hot.f0_z_global is not None and hot.f0_z_global > 2.0
    assert hot.end_sec - hot.start_sec >= 1.0
    assert aff.arousal_index_mean is not None and aff.arousal_index_std is not None
    assert aff.high_arousal_ratio is not None and 0.15 < aff.high_arousal_ratio < 0.5

    # timeline bins at affect_timeline_sec; the excited bins are high, the first is not
    tl = {f.t_sec: f for f in aff.arousal_timeline}
    assert all(t % cfg.affect_timeline_sec == 0 for t in tl)
    assert tl[0.0].arousal_index < cfg.high_arousal_threshold
    assert tl[15.0].arousal_index >= cfg.high_arousal_threshold
    assert tl[15.0].f0_z_global > 2.0 and tl[15.0].f0_z_ema is not None
    for f in tl.values():
        assert f.intensity_z_global is not None and f.rate_z_global is not None

    # B never changes -> no high-arousal segments
    affb = ctx.affect_by_speaker["SPK_01"]
    assert affb.high_arousal_segments == []
    assert affb.high_arousal_ratio == 0.0
    assert affb.baseline.f0_median_semitones == pytest.approx(12 * np.log2(210 / 27.5), abs=0.5)


def test_prosody_stage_flags_excited_turn_with_natural_intonation():
    # Real voices move +-3 st all the time, which widens the f0 MAD: the excited turn
    # (higher, louder, faster) must still stand out, and the calm turns must not. Oracle
    # diarization, so a failure here is the stage's, not the diarizer's.
    audio, turns, _dur = natural_conversation()
    ctx, _, _ = _conversation_ctx()
    ctx.audio = audio
    ids = {"A": "SPK_00", "B": "SPK_01"}
    ctx.diar_segments = [DiarSegment(t.start_sec, t.end_sec, ids[t.speaker.id]) for t in turns]
    Prosody()(ctx)
    a, b = ctx.voice_by_speaker["SPK_00"], ctx.voice_by_speaker["SPK_01"]
    assert a.f0_median_hz == pytest.approx(120.0, rel=0.10)
    assert b.f0_median_hz == pytest.approx(210.0, rel=0.10)
    aff = ctx.affect_by_speaker["SPK_00"]
    assert aff.baseline.f0_mad_semitones > 1.0  # the intonation is really there
    segs = aff.high_arousal_segments
    assert any(_overlaps(s, 16.0, 22.0) for s in segs), segs
    for calm in ((0.5, 6.0), (8.5, 14.0), (24.5, 29.0)):
        assert not any(_overlaps(s, *calm) for s in segs), (calm, segs)
    assert 0.1 < aff.high_arousal_ratio < 0.5
    assert ctx.affect_by_speaker["SPK_01"].high_arousal_segments == []


def test_intensity_z_follows_turn_loudness_not_syllable_swing():
    # One natural voice; the 16-22 s turn is 6 dB louder at the same pitch and rate.
    # Frame-level intensity has a > 10 dB swing inside every syllable, which made the
    # MAD ~6 dB and the louder turn only ~0.4 z; the syllable-peak envelope follows the
    # turn's loudness.
    loud = 10 ** (6 / 20)
    spans = [(0.5, 6.0, 1.0), (8.5, 14.0, 1.0), (16.0, 22.0, loud), (24.5, 29.0, 1.0)]
    turns = [SynthTurn(TALKER_A, s, e, gain_scale=g) for s, e, g in spans]
    audio, _ = render(turns, 30.0)
    ctx, _, _ = _conversation_ctx()
    ctx.audio = audio
    ctx.diar_segments = [DiarSegment(s, e, "SPK_00") for s, e, _g in spans]
    Prosody()(ctx)
    aff = ctx.affect_by_speaker["SPK_00"]
    tl = {f.t_sec: f for f in aff.arousal_timeline}
    assert tl[15.0].intensity_z_global >= 1.0  # frames 16-20 s: the loud turn only
    for calm in (0.0, 10.0, 25.0):
        assert abs(tl[calm].intensity_z_global) < 0.5, (calm, tl[calm])
    assert abs(tl[15.0].f0_z_global) < 1.0  # same pitch
    # the baseline is the syllable-peak level: about the calm turns' peak level
    first_turn = ctx.intensity_track_db[int(1.0 / ctx.frame_sec) : int(5.5 / ctx.frame_sec)]
    calm_peak = np.percentile(first_turn, 90)
    assert aff.baseline.intensity_median_db == pytest.approx(calm_peak, abs=3.0)


def test_prosody_stage_handles_speaker_without_voiced_frames():
    ctx, _turns, _dur = _conversation_ctx()
    # a bogus speaker who only "speaks" during silence
    ctx.diar_segments.append(DiarSegment(29.2, 29.9, "SPK_02"))
    Prosody()(ctx)
    v = ctx.voice_by_speaker["SPK_02"]
    assert v.f0_median_hz is None
    assert v.voiced_ratio is not None
    aff = ctx.affect_by_speaker["SPK_02"]
    assert aff.high_arousal_segments == [] and aff.arousal_timeline == []
    assert aff.arousal_index_mean is None
    assert all(x is None for x in ctx.f0_tracks["SPK_02"])


# --------------------------------------------------------------------------- regressions


def _ctx(audio: np.ndarray, segs: list[tuple[float, float, str]]) -> Context:
    ctx = Context(config=Config.model_free(), input_path=Path("synthetic.wav"))
    ctx.audio = np.asarray(audio, dtype=np.float32)
    ctx.sample_rate = SR
    ctx.diar_segments = [DiarSegment(s, e, spk) for s, e, spk in segs]
    return ctx


def _tracks(f0_hz, intensity_db, nuclei, hop: float = 0.01) -> _Tracks:
    f0_hz = np.asarray(f0_hz, dtype=np.float64)
    return _Tracks(
        hop=hop,
        times=np.arange(len(f0_hz)) * hop,
        f0_hz=f0_hz,
        voiced=np.isfinite(f0_hz),
        intensity_db=np.asarray(intensity_db, dtype=np.float64),
        nuclei=np.asarray(nuclei, dtype=int),
    )


def test_overlapped_frames_belong_to_nobody():
    # pyannote emits overlapping turns for backchannels. A (120 Hz) talks 0.5-20 s; B
    # (210 Hz, 3 dB quieter) talks over A at 3-4, 8-9 and 13-14 s. The mixed frames used
    # to count for both: A got p95 210 Hz, a 9.7 st range and three high-arousal
    # segments exactly at the backchannels; both f0 timelines read ~165 Hz there.
    quiet_b = SynthSpeaker("B", 210.0, gain=0.3 * 10 ** (-3 / 20))
    starts = (3.0, 8.0, 13.0)
    turns = [SynthTurn(A, 0.5, 20.0)] + [SynthTurn(quiet_b, s, s + 1.0) for s in starts]
    audio, _ = render(turns, 21.0)
    ctx = _ctx(audio, [(0.5, 20.0, "A")] + [(s, s + 1.0, "B") for s in starts])
    Prosody()(ctx)
    a = ctx.voice_by_speaker["A"]
    assert a.f0_p95_hz == pytest.approx(120.0, rel=0.03)
    assert a.f0_range_semitones < 0.5
    assert ctx.affect_by_speaker["A"].high_arousal_segments == []
    assert ctx.f0_tracks["A"][3] is None
    assert ctx.f0_tracks["A"][5] == pytest.approx(120.0, rel=0.03)
    # B only ever spoke over A: nothing of B alone is left, so nothing is measured
    b, affb = ctx.voice_by_speaker["B"], ctx.affect_by_speaker["B"]
    assert b.voiced_ratio is None and b.f0_median_hz is None and b.f0_p5_hz is None
    assert b.intensity_mean_db is None and b.spectral_tilt_db is None
    assert affb.arousal_index_mean is None and affb.high_arousal_ratio is None
    assert all(v is None for v in ctx.f0_tracks["B"])


@pytest.mark.parametrize("level_db", [-10.0, -15.0])
def test_quiet_speaker_keeps_its_syllable_nuclei(level_db):
    # One threshold for the whole file (median + 2 dB) gave a speaker 10 dB under the
    # main one no nuclei at all: rate 0.0 syl/s, a false measured zero.
    quiet_b = SynthSpeaker("B", 210.0, gain=0.3 * 10 ** (level_db / 20))
    turns = [SynthTurn(A, 0.5, 18.0), SynthTurn(quiet_b, 18.5, 24.5), SynthTurn(A, 25.0, 43.0)]
    audio, _ = render(turns, 44.0)
    ctx = _ctx(audio, [(t.start_sec, t.end_sec, t.speaker.id) for t in turns])
    Prosody()(ctx)
    nuclei = np.asarray(ctx.syllable_nuclei_sec)
    assert ((nuclei > 18.5) & (nuclei < 24.5)).sum() / 6.0 == pytest.approx(5.0, rel=0.15)
    for spk in ("A", "B"):
        rate = ctx.affect_by_speaker[spk].baseline.rate_median_syl_per_sec
        assert rate == pytest.approx(5.0, rel=0.15)


def _phrases_with_background(kind: str) -> tuple[np.ndarray, list[SynthTurn]]:
    """A in 2 s phrases with 0.6 s pauses, plus a -50 dBFS (RMS) low-frequency background."""
    turns = [SynthTurn(A, 0.5 + 2.6 * i, 2.5 + 2.6 * i) for i in range(7)]
    audio, _ = render(turns, 19.0)
    t = np.arange(len(audio)) / SR
    level = 10 ** (-50 / 20)
    if kind == "rumble":
        noise = np.random.default_rng(5).standard_normal(len(t))
        bg = sosfilt(butter(4, 100, fs=SR, output="sos"), noise)
        bg *= level / bg.std()
    else:
        bg = np.sqrt(2) * level * np.sin(2 * np.pi * {"hum60": 60.0, "hum50": 50.0}[kind] * t)
    return audio.astype(np.float64) + bg, turns


@pytest.mark.parametrize("kind", ["hum60", "hum50", "rumble"])
def test_hum_and_rumble_in_pauses_are_not_voiced(kind):
    # The pauses lie inside one diarized segment. 60 Hz hum at -50 dBFS used to become
    # voiced 61 Hz frames in every pause (p5 61 Hz, range 11.6 st); 50 Hz hum and rumble
    # produced 500 Hz edge maxima (range 24.7 st).
    x, turns = _phrases_with_background(kind)
    ctx = _ctx(x, [(0.5, turns[-1].end_sec, "A")])
    Prosody()(ctx)
    v = ctx.voice_by_speaker["A"]
    assert v.f0_p5_hz == pytest.approx(120.0, rel=0.03)
    assert v.f0_p95_hz == pytest.approx(120.0, rel=0.03)
    assert v.f0_range_semitones < 0.5
    times = np.arange(len(ctx.f0_track_hz)) * ctx.frame_sec
    in_pause = np.zeros(len(times), bool)
    for prev, nxt in itertools.pairwise(turns):
        in_pause |= (times > prev.end_sec + 0.1) & (times < nxt.start_sec - 0.1)
    assert all(ctx.f0_track_hz[i] is None for i in np.flatnonzero(in_pause))


def test_dc_offset_leaves_intensity_and_nuclei_alone():
    # A 0.01 (-40 dBFS) DC offset used to lift every quiet frame: the intensity range of
    # SPK_00 shrank from 25.5 to 19.2 dB and the nuclei fell from 131 to 32.
    results = []
    for offset in (0.0, 0.01):
        ctx, _turns, _dur = _conversation_ctx()
        ctx.audio = (ctx.audio.astype(np.float64) + offset).astype(np.float32)
        Prosody()(ctx)
        results.append(ctx)
    clean, dc = results
    va, vd = clean.voice_by_speaker["SPK_00"], dc.voice_by_speaker["SPK_00"]
    assert vd.intensity_range_db == pytest.approx(va.intensity_range_db, abs=0.5)
    assert vd.intensity_mean_db == pytest.approx(va.intensity_mean_db, abs=0.5)
    assert len(dc.syllable_nuclei_sec) == pytest.approx(len(clean.syllable_nuclei_sec), rel=0.05)
    rate = dc.affect_by_speaker["SPK_00"].baseline.rate_median_syl_per_sec
    assert rate == pytest.approx(5.0, rel=0.2)


def test_ema_baseline_is_seeded_and_ignores_turn_onsets():
    # Five 6 s turns, one every 20 s, each opening with 0.25 s at 1.3x pitch. The EMA
    # used to restart from the first frame of every turn after a > 10 s gap, so f0_z_ema
    # sat near -5.6 in every bin while f0_z_global was ~0.
    hop = 0.01
    t = np.arange(0, 100.0, hop)
    f0 = np.full(len(t), np.nan)
    rng = np.random.default_rng(6)
    for start in np.arange(0.0, 100.0, 20.0):
        turn = (t >= start) & (t < start + 6.0)
        f0[turn] = 120.0 * 2 ** (rng.uniform(-0.3, 0.3, turn.sum()) / 12)
        f0[(t >= start) & (t < start + 0.25)] = 156.0
    intensity = np.where(np.isfinite(f0), -25.0 + rng.uniform(-2, 2, len(t)), -60.0)
    nuclei = np.flatnonzero(np.isfinite(f0))[::20]
    tr = _tracks(f0, intensity, nuclei)
    aff = Prosody()._affect(tr, np.isfinite(f0), Config.model_free().prosody)
    assert len(aff.arousal_timeline) == 10
    for frame in aff.arousal_timeline:
        assert frame.f0_z_ema == pytest.approx(frame.f0_z_global, abs=0.5), frame


def test_sparse_pitch_accents_do_not_chain_into_a_high_arousal_segment():
    # 30 s of neutral speech (+-1.5 st, +-3 dB) with 40 ms accents (+6 st, +6 dB) every
    # 0.8 s: 5 % of the frames are hot. Bridging raw hot frames before the 1 s check used
    # to give one 0.4-29.2 s segment and high_arousal_ratio 0.96.
    hop = 0.01
    t = np.arange(0, 30.0, hop)
    rng = np.random.default_rng(7)
    st = rng.uniform(-1.5, 1.5, len(t))
    lvl = -25.0 + rng.uniform(-3.0, 3.0, len(t))
    accent = (t % 0.8) < 0.04
    st[accent] += 6.0
    lvl[accent] += 6.0
    nuclei = np.arange(0, len(t), 20)
    cfg = Config.model_free().prosody
    everyone = np.ones(len(t), bool)
    aff = Prosody()._affect(_tracks(120.0 * 2 ** (st / 12), lvl, nuclei), everyone, cfg)
    assert aff.high_arousal_segments == []
    assert aff.high_arousal_ratio == 0.0
    # a genuinely raised 3 s stretch is still found, and the ratio counts its hot frames
    st[1000:1300] += 6.0
    lvl[1000:1300] += 6.0
    aff = Prosody()._affect(_tracks(120.0 * 2 ** (st / 12), lvl, nuclei), everyone, cfg)
    (seg,) = aff.high_arousal_segments
    assert seg.start_sec == pytest.approx(10.0, abs=0.5)
    assert seg.end_sec == pytest.approx(13.0, abs=0.5)
    assert aff.high_arousal_ratio == pytest.approx(3.0 / 30.0, abs=0.02)


def test_speaker_without_nuclei_has_no_rate():
    # No nuclei means the rate is unknown: rate z used to be 0 (median 0, MAD 0) and
    # still diluted the arousal mean by a third.
    t = np.arange(0, 10.0, 0.01)
    rng = np.random.default_rng(8)
    f0 = 120.0 * 2 ** (rng.uniform(-1, 1, len(t)) / 12)
    tr = _tracks(f0, -25.0 + rng.uniform(-2, 2, len(t)), [])
    aff = Prosody()._affect(tr, np.ones(len(t), bool), Config.model_free().prosody)
    assert aff.baseline.rate_median_syl_per_sec is None
    assert aff.baseline.rate_mad_syl_per_sec is None
    assert aff.arousal_index_mean is not None
    for f in aff.arousal_timeline:
        assert f.rate_z_global is None and f.arousal_index is not None


def test_voice_quality_comes_from_analyze_voice_on_non_overlapped_audio(monkeypatch):
    calls: list[tuple[float, float, float]] = []

    def fake_analyze_voice(pieces, sr, *, f0_min_hz, f0_max_hz):
        calls.append((sum(len(p) for p in pieces) / sr, f0_min_hz, f0_max_hz))
        return VoiceQuality(
            hnr_db=12.3456, jitter_local=0.0123456, shimmer_local=0.0456789,
            f1_mean_hz=500.04, f2_mean_hz=1500.06, f3_mean_hz=2500.0,
        )

    monkeypatch.setattr(prosody_stage, "analyze_voice", fake_analyze_voice)
    ctx, _turns, _dur = _conversation_ctx()
    Prosody()(ctx)
    cfg = ctx.config.prosody
    # SPK_00 and SPK_01 without the 13.5-14.0 s overlap (measured on threads: any order)
    calls.sort()
    assert len(calls) == 2
    assert calls[1] == pytest.approx((21.0, cfg.f0_min_hz, cfg.f0_max_hz), abs=0.01)
    assert calls[0] == pytest.approx((4.1, cfg.f0_min_hz, cfg.f0_max_hz), abs=0.01)
    a = ctx.voice_by_speaker["SPK_00"]
    assert (a.hnr_db, a.jitter_local, a.shimmer_local) == (12.35, 0.01235, 0.04568)
    formants = a.formants_hz
    assert (formants.f1_mean, formants.f2_mean, formants.f3_mean) == (500.0, 1500.1, 2500.0)


def test_hop_that_is_not_a_whole_number_of_samples():
    # frame_sec 0.0333 rounds to 533 samples: tracks and masks must use 533 / 16000 s.
    ctx, _turns, _dur = _conversation_ctx()
    ctx.config.prosody.frame_sec = 0.0333
    Prosody()(ctx)
    assert ctx.frame_sec == 533 / SR
    assert len(ctx.f0_track_hz) == 1 + len(ctx.audio) // 533
    assert ctx.f0_tracks["SPK_00"][27] == pytest.approx(120.0, rel=0.05)
    assert ctx.f0_tracks["SPK_00"][7] is None
    assert ctx.f0_tracks["SPK_01"][23] == pytest.approx(210.0, rel=0.05)


def test_short_voicing_gives_no_f0_statistics_but_a_level():
    # B's only voicing is 0.3 s: below the 0.5 s floor, so no f0 statistics; intensity
    # then comes from all of B's non-silent frames (the noise floor around the word)
    audio, _ = render([SynthTurn(A, 0.2, 4.2), SynthTurn(B, 5.0, 5.3)], 6.0)
    ctx = _ctx(audio, [(0.2, 4.2, "A"), (4.9, 5.9, "B")])
    Prosody()(ctx)
    a, b = ctx.voice_by_speaker["A"], ctx.voice_by_speaker["B"]
    assert a.f0_median_hz == pytest.approx(120.0, rel=0.05) and a.monotony_index is not None
    assert b.voiced_ratio is not None and 0.0 < b.voiced_ratio < 0.5
    assert b.f0_median_hz is None and b.f0_range_semitones is None
    assert b.monotony_index is None
    assert b.intensity_mean_db is not None and b.intensity_mean_db < a.intensity_mean_db

# review VQP-03: the whole-file tracks with one float64 signal at a time -----------------


def _tracks_before_vqp03(x, sr, cfg, hum_hz, diarized):
    """Prosody._whole_file_tracks before VQP-03 (x already float64)."""
    from audioanalizer.pipeline.base import subtract_spans
    hop = max(1, round(cfg.frame_sec * sr)) / sr
    x_lvl = dsp.dc_block(x, sr)
    x_f0 = x_lvl
    if hum_hz:
        background = [x_lvl[round(s * sr): round(e * sr)]
                      for s, e in subtract_spans([(0.0, len(x) / sr)], diarized)]
        x_f0 = dsp.notch(x_lvl, sr, dsp.hum_harmonics_hz(background, sr, hum_hz))
    f0_win = max(0.025, 2.5 / cfg.f0_min_hz)
    raw, times = dsp.rms_db_track(x, sr, f0_win, hop)
    filtered, _ = dsp.rms_db_track(x_f0, sr, f0_win, hop)
    level = np.minimum(raw, filtered)
    floor = dsp.noise_floor(level, dsp.mask_from_spans(diarized, times), hop).floor_db
    f0 = dsp.f0_track(x_f0, sr, frame_sec=f0_win, hop_sec=hop, f0_min_hz=cfg.f0_min_hz,
                      f0_max_hz=cfg.f0_max_hz, noise_floor_db=floor, rms_db=filtered)
    intensity, _ = dsp.ac_level_db_track(x, sr, prosody_stage.INTENSITY_FRAME_SEC, hop, filtered=x_lvl)
    return times, f0.f0_hz, f0.voiced, intensity


@pytest.mark.parametrize("hum", [None, 60.0, "find"])
def test_whole_file_tracks_are_those_before_the_reordering(hum):
    audio, _ = render([SynthTurn(SynthSpeaker("a", 140.0), 0.5, 4.0),
                       SynthTurn(SynthSpeaker("b", 210.0), 4.5, 7.5)], 8.0)
    audio = (audio + 0.01 * np.sin(2 * np.pi * 60 * np.arange(len(audio)) / SR)).astype(np.float32)
    cfg = Config().prosody
    diarized = [(0.5, 4.0), (4.5, 7.5)]
    x = np.asarray(audio, dtype=np.float64)
    hum_hz = dsp.hum_frequency_hz(x, SR) if hum == "find" else hum
    if hum == "find":
        assert hum_hz == 60.0
    ref = _tracks_before_vqp03(x, SR, cfg, hum_hz, diarized)
    got = Prosody._whole_file_tracks(audio, SR, cfg, None if hum == "find" else hum, diarized,
                                     find_hum=hum == "find")
    for a, b in zip((got.times, got.f0_hz, got.voiced, got.intensity_db), ref, strict=True):
        np.testing.assert_array_equal(a, b)
