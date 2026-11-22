"""base.DiarIndex (review W1): every lookup through the index gives the plain scan's result,
bit for bit, on random timelines (unsorted, ties on a 0.01 grid, zero-length and inverted
spans, segments over the whole file, NaN), and align_segments as a whole does too."""

from __future__ import annotations

import copy
import math
import random

import pytest

from audioanalizer.pipeline.base import DiarIndex, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import align as A


def _t(rng: random.Random, top: float) -> float:
    return round(rng.uniform(0.0, top), 2)  # a 0.01 grid: equal ends and starts are common


def _diar(rng: random.Random, n: int, top: float, *, shuffle: bool) -> list[DiarSegment]:
    out = []
    for _ in range(n):
        a = _t(rng, top)
        kind = rng.random()
        if kind < 0.05:
            b = a  # zero length
        elif kind < 0.08:
            a, b = 0.0, top  # over the whole file
        else:
            b = round(a + rng.choice([0.01, 0.3, 1.0, 2.5, 8.0]) * rng.random(), 2)
        out.append(DiarSegment(a, b, f"SPK_{rng.randrange(4):02d}"))
    out.sort(key=lambda d: (d.start_sec, d.end_sec))
    if shuffle:
        rng.shuffle(out)
    return out


def _span(rng: random.Random, top: float) -> tuple[float, float]:
    a = _t(rng, top)
    kind = rng.random()
    if kind < 0.05:
        return a, a
    if kind < 0.08:
        return a, round(a - 0.2, 2)  # inverted
    return a, round(a + rng.choice([0.05, 0.3, 1.0, 4.0]) * rng.random(), 2)


CASES = [(seed, shuffle) for seed in range(150) for shuffle in (False, True)]


@pytest.mark.parametrize(("seed", "shuffle"), CASES)
def test_lookups_match_the_scan(seed, shuffle):
    rng = random.Random(seed)
    top = rng.choice([20.0, 120.0])
    diar = _diar(rng, rng.randrange(16, 80), top, shuffle=shuffle)
    index = DiarIndex(diar)
    for _ in range(60):
        a, b = _span(rng, top)
        want, got = A._overlap_by_speaker(a, b, diar), A._overlap_by_speaker(a, b, diar, index)
        assert list(got.items()) == list(want.items())
        assert A.speaker_by_overlap(a, b, diar, index) == A.speaker_by_overlap(a, b, diar)
        for gap in (0.0, 0.5, 3.0, math.inf):
            assert A.nearest_speaker(a, b, diar, gap, index) == A.nearest_speaker(a, b, diar, gap)
        assert list(A._speech_shares(a, b, diar, index).items()) == list(
            A._speech_shares(a, b, diar).items())
        for spk in ("SPK_00", "SPK_01", "SPK_03"):
            assert A._cover_ratio(a, b, spk, diar, index) == A._cover_ratio(a, b, spk, diar)


def test_few_segments_or_nan_scan_everything():
    diar = [DiarSegment(float(i), i + 0.5, "SPK_00") for i in range(20)]
    few = diar[:15]
    assert DiarIndex(few).overlapping(3.0, 4.0) is few
    nan = [*diar, DiarSegment(math.nan, 3.0, "SPK_01")]
    assert DiarIndex(nan).overlapping(3.0, 4.0) is nan
    index = DiarIndex(diar)
    assert index.overlapping(3.2, 4.1) == diar[3:5]
    assert index.overlapping(math.nan, 4.0) is diar  # a query that is not finite
    assert index.overlapping(4.0, 3.0) is diar  # inverted
    assert index.within(3.6, 3.7, 0.5) == diar[3:5]
    assert index.within(3.6, 3.7, math.inf) is diar


def _stt(rng: random.Random, top: float) -> list[SttSegment]:
    segs = []
    t = 0.0
    while t < top:
        n = rng.randrange(0, 12)
        words, w = [], t
        for k in range(n):
            a = round(w + rng.random() * 0.3, 2)
            b = a if rng.random() < 0.05 else round(a + rng.random() * 0.6, 2)
            words.append(SttWord(text=f"w{k}", start_sec=a, end_sec=b, confidence=0.9, raw=f" w{k}"))
            w = b
        end = max(w, round(t + rng.random() * 3.0, 2))
        segs.append(SttSegment(start_sec=t, end_sec=end, text=" ".join(x.text for x in words) or "x",
                               language="en", avg_logprob=-0.3, no_speech_prob=0.05, words=words))
        t = round(end + rng.random() * 1.5, 2)
    return segs


@pytest.mark.parametrize("seed", range(40))
def test_align_segments_matches_the_scan(seed, monkeypatch):
    rng = random.Random(1000 + seed)
    top = 90.0
    diar = _diar(rng, rng.randrange(16, 120), top, shuffle=seed % 2 == 1)
    stt = _stt(rng, top)
    got = A.align_segments(copy.deepcopy(stt), diar)
    monkeypatch.setattr(DiarIndex, "MIN_SEGMENTS", 10**9)  # every query scans
    want = A.align_segments(copy.deepcopy(stt), diar)
    assert got == want


@pytest.mark.parametrize("seed", range(40))
def test_speaker_stt_diarized_matches_the_scan(seed):
    from audioanalizer.pipeline.stages.speaker_stt import _diarized

    rng = random.Random(2000 + seed)
    diar = _diar(rng, rng.randrange(16, 80), 60.0, shuffle=seed % 2 == 1)
    index = DiarIndex(diar)
    for seg in _stt(rng, 60.0):
        near = index.overlapping(seg.start_sec, seg.end_sec)
        assert _diarized(seg, near) == _diarized(seg, diar)


@pytest.mark.parametrize("seed", range(40))
def test_stt_speaker_at_matches_the_scan(seed):
    from audioanalizer.pipeline.stages.stt import _speaker_at

    rng = random.Random(3000 + seed)
    diar = _diar(rng, rng.randrange(16, 80), 60.0, shuffle=seed % 2 == 1)
    index = DiarIndex(diar)
    for _ in range(80):
        a, b = _span(rng, 60.0)
        assert _speaker_at(a, b, index.overlapping(a, b)) == _speaker_at(a, b, diar)


@pytest.mark.parametrize(("seed", "shuffle"), [(s, s % 2 == 1) for s in range(60)])
def test_overlaps_with_from_the_index_matches_all_pairs(seed, shuffle):
    from audioanalizer.pipeline.stages.interaction import _overlap

    rng = random.Random(4000 + seed)
    segs = []
    for _ in range(rng.randrange(0, 90)):
        a, b = _span(rng, 60.0)
        spk = rng.choice([None, "SPK_00", "SPK_01", "SPK_02"])
        segs.append(SttSegment(start_sec=a, end_sec=b, text="x", language="en", avg_logprob=-0.3,
                               no_speech_prob=0.05, words=[], speaker_id=spk))
    if shuffle:
        rng.shuffle(segs)
    near = DiarIndex(segs)
    for i, s in enumerate(segs):
        want = [j for j, o in enumerate(segs) if j != i and o.speaker_id != s.speaker_id
                and _overlap(s.start_sec, s.end_sec, o.start_sec, o.end_sec) > 0]
        got = [j for j in near.overlapping_indices(s.start_sec, s.end_sec) if j != i
               and segs[j].speaker_id != s.speaker_id
               and _overlap(s.start_sec, s.end_sec, segs[j].start_sec, segs[j].end_sec) > 0]
        assert got == want
