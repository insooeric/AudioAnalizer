"""Error rates: WER / CER with substitutions, deletions and insertions, cpWER (best
speaker mapping), DER on frames, bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

# backpointer codes of the alignment
_DIAG, _UP, _LEFT = 0, 1, 2


@dataclass(frozen=True)
class Errors:
    """Edit counts of one hypothesis against one reference (or a sum of them)."""

    ref: int
    sub: int = 0
    dele: int = 0
    ins: int = 0

    @property
    def total(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        """Errors / reference units (0 for an empty pair; inf for words out of nothing)."""
        if self.ref:
            return self.total / self.ref
        return 0.0 if not self.total else math.inf

    def __add__(self, other: Errors) -> Errors:
        return Errors(self.ref + other.ref, self.sub + other.sub, self.dele + other.dele,
                      self.ins + other.ins)

    @staticmethod
    def sum(items: Sequence[Errors]) -> Errors:
        total = Errors(0)
        for e in items:
            total = total + e
        return total


def align(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> list[tuple[str, int, int]]:
    """A minimum-edit alignment: (op, ref index, hyp index) in order, op one of "ok",
    "sub", "del" (ref unit missing, hyp index -1) and "ins" (hyp unit extra, ref index -1).

    Rows are filled with numpy (the insertion chain by a running minimum); memory is one
    byte per cell, so two 20k-word streams take 400 MB.
    """
    n, m = len(ref), len(hyp)
    vocab: dict[Hashable, int] = {}
    a = np.array([vocab.setdefault(w, len(vocab)) for w in ref], dtype=np.int64)
    b = np.array([vocab.setdefault(w, len(vocab)) for w in hyp], dtype=np.int64)
    idx = np.arange(m + 1)
    prev = idx.copy()
    back = np.empty((n + 1, m + 1), dtype=np.uint8)
    back[0, :] = _LEFT
    for i in range(1, n + 1):
        diag = prev[:-1] + (b != a[i - 1])
        up = prev[1:] + 1
        cand = np.empty(m + 1, dtype=np.int64)
        cand[0] = i
        cand[1:] = np.minimum(diag, up)
        cur = np.minimum.accumulate(cand - idx) + idx
        back[i, 0] = _UP
        back[i, 1:] = np.where(cur[1:] == diag, _DIAG, np.where(cur[1:] == up, _UP, _LEFT))
        prev = cur
    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i or j:
        step = back[i, j]
        if step == _DIAG:
            ops.append(("ok" if a[i - 1] == b[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == _UP:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()
    return ops


def word_errors(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> Errors:
    """Edit counts of `hyp` against `ref` (units: words or characters)."""
    if not ref or not hyp:
        return Errors(len(ref), dele=len(ref), ins=len(hyp))
    counts = {"sub": 0, "del": 0, "ins": 0}
    for op, _, _ in align(ref, hyp):
        if op != "ok":
            counts[op] += 1
    return Errors(len(ref), counts["sub"], counts["del"], counts["ins"])


def cp_word_errors(
    ref_streams: dict[str, Sequence[Hashable]], hyp_streams: dict[str, Sequence[Hashable]]
) -> tuple[Errors, dict[str, str]]:
    """Concatenated minimum-permutation WER: every reference speaker's words against one
    hypothesis speaker's, with the mapping that minimises the total; a speaker left over
    on either side counts whole (deletions / insertions). Returns the errors and the
    mapping hypothesis speaker -> reference speaker."""
    from scipy.optimize import linear_sum_assignment

    refs, hyps = sorted(ref_streams), sorted(hyp_streams)
    n = max(len(refs), len(hyps))
    if n == 0:
        return Errors(0), {}
    cells: dict[tuple[int, int], Errors] = {}
    cost = np.zeros((n, n), dtype=np.int64)
    for r in range(n):
        for h in range(n):
            rw = ref_streams[refs[r]] if r < len(refs) else ()
            hw = hyp_streams[hyps[h]] if h < len(hyps) else ()
            cells[r, h] = word_errors(rw, hw)
            cost[r, h] = cells[r, h].total
    rows, cols = linear_sum_assignment(cost)
    total = Errors.sum([cells[r, h] for r, h in zip(rows, cols, strict=True)])
    mapping = {hyps[h]: refs[r] for r, h in zip(rows, cols, strict=True)
               if r < len(refs) and h < len(hyps)}
    return total, mapping


@dataclass(frozen=True)
class DiarizationErrors:
    """Seconds of missed speech, false alarm and speaker confusion over `total` seconds
    of reference speech (overlap counts once per speaker)."""

    total: float
    miss: float
    false_alarm: float
    confusion: float
    mapping: dict[str, str]  # hypothesis speaker -> reference speaker

    @property
    def der(self) -> float:
        return (self.miss + self.false_alarm + self.confusion) / self.total if self.total else 0.0


def _activity(segments, speakers: list[str], frames: int, step: float) -> np.ndarray:
    act = np.zeros((len(speakers), frames), dtype=bool)
    pos = {s: k for k, s in enumerate(speakers)}
    for start, end, spk in segments:
        a, b = max(0, round(start / step)), min(frames, round(end / step))
        if b > a:
            act[pos[spk], a:b] = True
    return act


def diarization_errors(
    ref: Sequence[tuple[float, float, str]],
    hyp: Sequence[tuple[float, float, str]],
    *,
    collar: float = 0.0,
    step: float = 0.01,
) -> DiarizationErrors:
    """DER on `step`-second frames: overlapping speech scored, the hypothesis speakers
    mapped one-to-one onto the reference speakers to maximise their common time
    (Hungarian), `collar` seconds around every reference boundary not scored."""
    from scipy.optimize import linear_sum_assignment

    end = max([e for _, e, _ in ref] + [e for _, e, _ in hyp] + [0.0])
    frames = math.ceil(end / step) + 1
    rs, hs = sorted({s for *_, s in ref}), sorted({s for *_, s in hyp})
    ra, ha = _activity(ref, rs, frames, step), _activity(hyp, hs, frames, step)
    keep = np.ones(frames, dtype=bool)
    if collar > 0:
        c = round(collar / step)
        for start, stop, _ in ref:
            for t in (round(start / step), round(stop / step)):
                keep[max(0, t - c): t + c] = False
    ra, ha = ra[:, keep], ha[:, keep]
    nr, nh = ra.sum(axis=0), ha.sum(axis=0)
    correct = np.zeros(ra.shape[1], dtype=np.int64)
    mapping: dict[str, str] = {}
    if rs and hs:
        common = ra.astype(np.int64) @ ha.T.astype(np.int64)
        rows, cols = linear_sum_assignment(-common)
        for r, h in zip(rows, cols, strict=True):
            correct += ra[r] & ha[h]
            mapping[hs[h]] = rs[r]
    return DiarizationErrors(
        total=float(nr.sum() * step),
        miss=float(np.maximum(0, nr - nh).sum() * step),
        false_alarm=float(np.maximum(0, nh - nr).sum() * step),
        confusion=float((np.minimum(nr, nh) - correct).sum() * step),
        mapping=mapping,
    )


def merge_word_segments(
    words: Sequence[tuple[float, float, str]], gap: float = 0.2
) -> list[tuple[float, float, str]]:
    """Speech regions from timed reference words: one speaker's words less than `gap`
    seconds apart joined (the "only_words" reference of the pyannote AMI benchmark)."""
    out: list[tuple[float, float, str]] = []
    for spk in sorted({s for *_, s in words}):
        cur: list[float] | None = None
        for start, end, _ in sorted(w for w in words if w[2] == spk):
            if cur is not None and start - cur[1] < gap:
                cur[1] = max(cur[1], end)
                continue
            if cur is not None:
                out.append((cur[0], cur[1], spk))
            cur = [start, end]
        if cur is not None:
            out.append((cur[0], cur[1], spk))
    return sorted(out)


def bootstrap_rate_ci(
    items: Sequence[Errors], *, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval of the corpus error rate, resampling utterances."""
    if not items:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    err = np.array([e.total for e in items], dtype=np.float64)
    ref = np.array([e.ref for e in items], dtype=np.float64)
    picks = rng.integers(0, len(items), size=(n_boot, len(items)))
    den = ref[picks].sum(axis=1)
    rates = np.where(den > 0, err[picks].sum(axis=1) / np.maximum(den, 1), 0.0)
    lo, hi = np.quantile(rates, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def paired_rate_difference_ci(
    a: Sequence[Errors], b: Sequence[Errors], *, n_boot: int = 2000, level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(rate(b) - rate(a), interval low, high) for two systems scored on the same
    utterances (a[i] and b[i] are one utterance): the utterances are resampled together, so
    the interval reflects the difference, not each system's own spread."""
    if len(a) != len(b):
        raise ValueError("paired scores need the same utterances")
    if not a:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    ea = np.array([e.total for e in a], dtype=np.float64)
    eb = np.array([e.total for e in b], dtype=np.float64)
    ref = np.array([e.ref for e in a], dtype=np.float64)
    picks = rng.integers(0, len(a), size=(n_boot, len(a)))
    den = np.maximum(ref[picks].sum(axis=1), 1)
    diffs = (eb[picks].sum(axis=1) - ea[picks].sum(axis=1)) / den
    lo, hi = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return float((eb.sum() - ea.sum()) / max(ref.sum(), 1)), float(lo), float(hi)

