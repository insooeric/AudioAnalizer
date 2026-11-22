from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SpeechRegion
from audioanalizer.pipeline.stages import diarization as diar_mod
from audioanalizer.pipeline.stages.diarization import (
    Diarization,
    relabel_by_first_appearance,
    separation_dprime,
    simple_diarization,
)
from audioanalizer.pipeline.stages.vad import Vad
from tests.synth import SR, A, B, SynthSpeaker, SynthTurn, render

MIN_CONSISTENT_SHARE = 0.85


def _two_speaker_conversation():
    """tests.synth.two_speaker_conversation with A's loud turn kept at A's pitch.

    The synthetic voices have no within-speaker pitch spread, so the original x1.25
    pitch shift makes that turn a different voice to any acoustic test (it is as far
    from A as two of these voices 2-3 semitones apart are from each other)."""
    turns = [
        SynthTurn(A, 0.5, 6.0),
        SynthTurn(B, 6.6, 8.0),
        SynthTurn(A, 8.5, 14.0),
        SynthTurn(B, 13.5, 15.5),  # overlaps A's tail
        SynthTurn(A, 16.0, 22.0, gain_scale=1.6),  # louder
        SynthTurn(B, 22.8, 24.0),
        SynthTurn(A, 24.5, 29.0),
    ]
    audio, _ = render(turns, 30.0)
    return audio, turns


def _round_robin(f0s_hz, rounds=3, turn_sec=2.5, gap_sec=0.5):
    """Speakers at the given pitches take `rounds` turns each, in order."""
    speakers = [SynthSpeaker(f"S{i}", f0) for i, f0 in enumerate(f0s_hz)]
    turns, t = [], 0.5
    for _ in range(rounds):
        for sp in speakers:
            turns.append(SynthTurn(sp, t, t + turn_sec))
            t += turn_sec + gap_sec
    audio, _ = render(turns, t + 0.5)
    return audio, turns


def _diarize(audio, cfg=None):
    ctx = Context(config=cfg or Config.model_free(), input_path=Path("x.mp3"))
    ctx.audio = audio
    ctx.sample_rate = SR
    Vad()(ctx)
    Diarization()(ctx)
    return ctx


def _run_model_free():
    audio, turns = _two_speaker_conversation()
    return _diarize(audio), turns


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _exclusive_span(turn, turns):
    """Parts of `turn` not covered by any other synthetic turn (overlap is ambiguous)."""
    pieces = [(turn.start_sec, turn.end_sec)]
    for other in turns:
        if other is turn:
            continue
        nxt = []
        for a, b in pieces:
            if other.end_sec <= a or other.start_sec >= b:
                nxt.append((a, b))
                continue
            if other.start_sec > a:
                nxt.append((a, other.start_sec))
            if other.end_sec < b:
                nxt.append((other.end_sec, b))
        pieces = nxt
    return pieces


def _dominant_speakers(ctx, turns):
    """Per synthetic turn: (synth speaker id, dominant diar speaker, its share)."""
    out = []
    for turn in turns:
        pieces = _exclusive_span(turn, turns)
        total = sum(b - a for a, b in pieces)
        cover = defaultdict(float)
        for a, b in pieces:
            for d in ctx.diar_segments:
                cover[d.speaker_id] += _overlap(a, b, d.start_sec, d.end_sec)
        best = max(cover, key=cover.get)
        out.append((turn.speaker.id, best, cover[best] / total))
    return out


def _assert_one_to_one(ctx, turns, n_speakers):
    """Every turn is dominated by one diar speaker; synth -> diar is a bijection."""
    shares = _dominant_speakers(ctx, turns)
    for synth_id, best, share in shares:
        assert share >= MIN_CONSISTENT_SHARE, (synth_id, best, share)
    mapping = {}
    for synth_id, best, _ in shares:
        assert mapping.setdefault(synth_id, best) == best, shares
    assert len(set(mapping.values())) == n_speakers == len(ctx.speaker_ids), shares


# ------------------------------------------------------------- two speakers


def test_simple_diarization_finds_two_speakers():
    ctx, _ = _run_model_free()
    assert ctx.speaker_ids == ["SPK_00", "SPK_01"]
    assert ctx.speaker_count_confidence is not None
    assert 0.5 < ctx.speaker_count_confidence <= 1.0
    assert ctx.pipeline_info.diarization is not None
    assert not [w for w in ctx.warnings if w.code == "STAGE_STUB"]


def test_simple_diarization_assigns_turns_consistently():
    ctx, turns = _run_model_free()
    _assert_one_to_one(ctx, turns, 2)


def test_simple_diarization_segments_are_sane():
    ctx, _ = _run_model_free()
    for d in ctx.diar_segments:
        assert d.start_sec < d.end_sec
        assert d.speaker_id.startswith("SPK_")
    starts = [d.start_sec for d in ctx.diar_segments]
    assert starts == sorted(starts)
    # first speaker to appear is SPK_00
    assert ctx.diar_segments[0].speaker_id == "SPK_00"


def test_relabel_by_first_appearance():
    segs = [
        DiarSegment(5.0, 6.0, "zeta"),
        DiarSegment(0.0, 1.0, "beta"),
        DiarSegment(2.0, 3.0, "alpha"),
        DiarSegment(7.0, 8.0, "beta"),
    ]
    out = relabel_by_first_appearance(segs)
    assert [d.speaker_id for d in out] == ["SPK_00", "SPK_01", "SPK_02", "SPK_00"]
    assert [d.start_sec for d in out] == [0.0, 2.0, 5.0, 7.0]


# ------------------------------------------------------------- overlap


def test_simple_backend_marks_overlap_not_measurable_once():
    ctx, _ = _run_model_free()
    assert ctx.overlap_measurable is False
    stage = Diarization()
    stage(ctx)  # a second run on the same context does not repeat the warning
    assert [w.code for w in ctx.warnings].count("OVERLAP_NOT_MEASURED") == 1


# ------------------------------------------------------------- speaker count


def test_close_pitch_voices_are_not_merged():
    # two men 2.2 semitones apart plus a woman: the old pitch merge folded the men
    audio, turns = _round_robin([110.0, 125.0, 210.0])
    ctx = _diarize(audio)
    _assert_one_to_one(ctx, turns, 3)
    assert ctx.speaker_count_confidence > 0.5


def test_two_close_pairs_give_four_speakers():
    audio, turns = _round_robin([110.0, 125.0, 190.0, 210.0])
    _assert_one_to_one(_diarize(audio), turns, 4)


def test_single_voice_is_one_speaker():
    audio, _turns = _round_robin([120.0], rounds=8)
    ctx = _diarize(audio)
    assert ctx.speaker_ids == ["SPK_00"]
    assert ctx.speaker_count_confidence > 0.5


def test_max_speakers_above_simple_cap_is_searched():
    # eight voices, max_speakers=10: the old search stopped at simple_max_speakers (6)
    audio, turns = _round_robin([95.0, 110.0, 128.0, 148.0, 170.0, 196.0, 226.0, 260.0])
    cfg = Config.model_free()
    cfg.diarization.max_speakers = 10
    ctx = _diarize(audio, cfg)
    _assert_one_to_one(ctx, turns, 8)
    assert not [w for w in ctx.warnings if w.code == "SPEAKER_CAP_REACHED"]


def test_binding_cap_is_warned_and_lowers_confidence():
    audio, _ = _round_robin([110.0, 125.0, 210.0])
    cfg = Config.model_free()
    cfg.diarization.max_speakers = 2
    ctx = _diarize(audio, cfg)
    assert len(ctx.speaker_ids) == 2
    assert [w.code for w in ctx.warnings].count("SPEAKER_CAP_REACHED") == 1
    assert ctx.speaker_count_confidence < 0.5  # the audio supports a third speaker


def test_speaker_count_is_chosen_on_a_subsample(monkeypatch):
    # long files: Ward linkage only ever sees _MAX_SELECTION_WINDOWS rows; the rest of
    # the windows go to the nearest centroid
    from scipy.cluster import hierarchy

    seen = []
    real_linkage = hierarchy.linkage

    def spy(Z, *args, **kwargs):
        seen.append(len(Z))
        return real_linkage(Z, *args, **kwargs)

    monkeypatch.setattr(hierarchy, "linkage", spy)
    monkeypatch.setattr(diar_mod, "_MAX_SELECTION_WINDOWS", 60)
    audio, turns = _round_robin([110.0, 125.0, 210.0])
    ctx = _diarize(audio)
    assert seen and max(seen) <= 60
    _assert_one_to_one(ctx, turns, 3)


def test_no_speech_gives_no_segments_and_no_confidence():
    cfg = Config.model_free().diarization
    segs, conf = simple_diarization(np.zeros(SR, dtype=np.float32), SR, [], cfg)
    assert segs == [] and conf is None  # None = not computed, never 0


def test_too_little_speech_is_one_speaker_without_confidence():
    audio, _ = _round_robin([120.0], rounds=1, turn_sec=1.2)
    cfg = Config.model_free().diarization
    segs, conf = simple_diarization(audio, SR, [SpeechRegion(0.5, 1.7)], cfg)
    assert {d.speaker_id for d in segs} == {"c0"}
    assert conf is None


def test_separation_dprime_is_scale_free_and_measures_spread():
    rng = np.random.default_rng(0)
    P = rng.standard_normal((200, 5))
    Q = rng.standard_normal((200, 5)) + np.array([6.0, 0, 0, 0, 0])
    d = separation_dprime(P, Q)
    assert d == pytest.approx(6.0, abs=0.5)
    assert separation_dprime(10 * P, 10 * Q) == pytest.approx(d)
    # the same centroid gap with twice the within-cluster spread halves d'
    assert separation_dprime(2 * P, 2 * Q - np.array([6.0, 0, 0, 0, 0])) == pytest.approx(d / 2, rel=0.1)


def _mfcc_before_dia06(x, sr, n_mfcc=20, n_mels=40, frame_sec=0.025, hop_sec=0.010, n_fft=512):
    x = np.asarray(x, dtype=np.float64)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frame, hop = round(frame_sec * sr), round(hop_sec * sr)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n_frames = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hamming(frame)[None, :], n=n_fft)) ** 2
    mel = np.log(spec @ diar_mod.mel_filterbank(sr, n_fft, n_mels).T + 1e-10)
    k, n = np.arange(n_mfcc + 1)[:, None], np.arange(n_mels)
    dct = np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    dct[0] *= 1.0 / np.sqrt(2.0)
    return (mel @ (dct * np.sqrt(2.0 / n_mels)).T)[:, 1:]


def _f0_before_dia06(x, sr, fmin, fmax, frame_sec=0.04, hop_sec=0.02, voicing_threshold=0.3):
    x = np.asarray(x, dtype=np.float64)
    frame, hop = round(frame_sec * sr), round(hop_sec * sr)
    lag_min, lag_max = int(sr / fmax), min(int(sr / fmin), frame - 1)
    if len(x) < frame or lag_max <= lag_min:
        return float("nan")
    n_frames = 1 + (len(x) - frame) // hop
    frames = x[np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * frame)))
    spec = np.fft.rfft(frames, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:, :frame]
    r0 = ac[:, 0] + 1e-12
    ac = ac / r0[:, None]
    seg = ac[:, lag_min:lag_max + 1]
    peak_lag = np.argmax(seg, axis=1) + lag_min
    voiced = (seg[np.arange(len(seg)), peak_lag - lag_min] > voicing_threshold) & (r0 > np.max(r0) * 1e-3)
    return float(np.median(sr / peak_lag[voiced])) if np.any(voiced) else float("nan")


def test_cached_constants_give_the_features_of_before():
    # review DIA-06: the DCT basis, the Hamming window and the frame grids kept between windows
    rng = np.random.default_rng(5)
    t = np.arange(SR * 3) / SR
    voiced = (0.3 * np.sin(2 * np.pi * 140 * t) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
    diar_mod._FRAME_INDEX.clear()
    for n in (8000, 4321, 8000, 400, 100, 12000, 8000, 47999, 160):  # longer and shorter after each other
        for x in (voiced[:n], rng.standard_normal(n).astype(np.float32)):
            assert np.array_equal(diar_mod.mfcc(x, SR), _mfcc_before_dia06(x, SR))
            f0 = diar_mod.estimate_f0_hz(x, SR)
            want = _f0_before_dia06(x, SR, diar_mod._F0_MIN_HZ, diar_mod._F0_MAX_HZ)
            assert f0 == want or (np.isnan(f0) and np.isnan(want))
    for arr in (diar_mod._dct_matrix(21, 40), diar_mod._hamming(400), diar_mod._frame_index(400, 160, 10)):
        with pytest.raises(ValueError):
            arr[0, 0] = 1.0
    grid = diar_mod._frame_index(400, 160, 3)
    assert np.array_equal(grid, np.arange(400)[None, :] + 160 * np.arange(3)[:, None])
    big = diar_mod._frame_index(16, 8, diar_mod._FRAME_INDEX_MAX + 1)
    assert big.flags.writeable and len(diar_mod._frame_index(16, 8, 5)) == 5  # not kept: too long
    diar_mod._FRAME_INDEX.clear()
