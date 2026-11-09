"""Voice-quality measures without Praat: HNR, jitter, shimmer and mean formants.

Pure numpy / scipy, so no GPL dependency (praat-parselmouth is GPLv3+). The methods
re-implement the published definitions behind the Praat commands the project used before,
with the same arguments, so the numbers stay comparable with the phonetics literature:

  hnr_db         Praat "To Harmonicity (cc)" (time step 0.01 s, silence threshold 0.1,
                 1 period per window) + "Get mean". Per frame the highest peak r of the
                 normalised cross-correlation gives HNR = 10 log10(r / (1 - r)) (Boersma
                 1993); the mean is taken in dB over every frame that is not silent.
  jitter_local   Praat "Get jitter (local)" (period floor 0.0001 s, ceiling 0.02 s, maximum
                 period factor 1.3): mean |T_i - T_(i+1)| over consecutive periods divided
                 by the mean period (a fraction, 0.01 = 1 %).
  shimmer_local  Praat "Get shimmer (local)" (same period arguments, maximum amplitude
                 factor 1.6): mean |A_i - A_(i+1)| over consecutive periods divided by the
                 mean amplitude; A_i is the peak absolute amplitude of period i (a fraction).
  f1..f3_mean_hz Praat "To Formant (burg)" (ceiling 5500 Hz, 25 ms Gaussian window,
                 pre-emphasis from 50 Hz, LPC order 10): per voiced 10 ms frame the lowest
                 three LPC resonances above 90 Hz with a bandwidth under 400 Hz; mean over
                 the voiced frames.

Period marks for jitter and shimmer follow Praat "To PointProcess (cc)": a pitch track
(normalised cross-correlation with Praat's voicing rule) guides a walk from the middle of
each voiced stretch outwards; each next mark sits where the waveform best correlates with
the current period, searched 0.8 .. 1.25 local periods ahead.

Every speaker piece is analysed on its own, so no frame or period straddles a junction
between two spans. A field is None when it cannot be measured, never 0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, signal

# ------------------------------------------------------------------- general analysis
HOP_SEC = 0.01  # analysis time step of every frame track (Praat time step 0.01 s)
MIN_VOICED_SEC = 0.5  # less voiced speech than this in total: every field is None
MIN_PIECE_PERIODS = 3.0  # pieces shorter than this many periods of f0_min are skipped
BLOCK_SEC = 30.0  # longer pieces are cut into blocks of at most this length (bounds memory)
MIN_FRAMES = 10  # an HNR or formant mean needs at least this many frames
MIN_PERIOD_PAIRS = 10  # jitter / shimmer need at least this many consecutive-period pairs
_TINY = np.finfo(np.float64).tiny  # floor for energies under a square root

# ------------------------------------------------- pitch track (Praat "To Pitch (cc)")
PITCH_SILENCE_THRESHOLD = 0.03  # of the global peak
PITCH_VOICING_THRESHOLD = 0.45
PITCH_OCTAVE_COST_PER_OCTAVE = 0.01  # strength penalty per octave below the ceiling
PITCH_SHORTEST_LAG_WITHIN = 0.85  # pick the shortest lag peaking within 85 % of the best
VOICED_UNVOICED_COST = 0.14  # a voiced stretch must beat "unvoiced" by twice this in total
PITCH_MEDIAN_FRAMES = 5  # median smoothing of log f0 inside a voiced stretch

# ---------------------------------------------- harmonicity (Praat "To Harmonicity (cc)")
HNR_SILENCE_THRESHOLD = 0.1  # of the global peak; voicing threshold 0
HNR_R_LIMIT = 1e-15  # Praat maps r <= 1e-15 to -150 dB and r >= 1 - 1e-15 to +150 dB
HNR_LIMIT_DB = 150.0
SINC_HALF_TAPS = 8  # windowed-sinc interpolation of correlation peaks: taps per side
SINC_GRID_POINTS = 21  # sub-sample offsets evaluated in [-0.5, 0.5] lag

# ------------------------------------------- period marks (Praat "To PointProcess (cc)")
MARK_SEARCH_MIN_PERIODS = 0.8
MARK_SEARCH_MAX_PERIODS = 1.25
MARK_MIN_CORRELATION = 0.3
MARK_MIN_PEAK_RATIO = 0.01  # local peak must exceed this fraction of the global peak

# --------------------------------------------- jitter / shimmer arguments (Praat values)
PERIOD_FLOOR_SEC = 0.0001
PERIOD_CEILING_SEC = 0.02
MAX_PERIOD_FACTOR = 1.3
MAX_AMPLITUDE_FACTOR = 1.6

# --------------------------------------------------- formants (Praat "To Formant (burg)")
FORMANT_CEILING_HZ = 5500.0  # the signal is resampled to twice this
FORMANT_WINDOW_SEC = 0.025  # Praat's window length; its Gaussian window spans twice this
PRE_EMPHASIS_FROM_HZ = 50.0
LPC_ORDER = 10  # two poles per formant, five formants
FORMANT_MIN_HZ = 90.0
FORMANT_MAX_BANDWIDTH_HZ = 400.0
FORMANT_NYQUIST_MARGIN_HZ = 50.0  # resonances this close to the Nyquist frequency are dropped
N_FORMANTS_REPORTED = 3
BURG_BATCH_ROWS = 256  # frames per Burg batch (keeps the working set in cache)


@dataclass
class VoiceQuality:
    hnr_db: float | None = None
    jitter_local: float | None = None  # fraction, Praat "jitter (local)"
    shimmer_local: float | None = None  # fraction, Praat "shimmer (local)"
    f1_mean_hz: float | None = None
    f2_mean_hz: float | None = None
    f3_mean_hz: float | None = None


def analyze_voice(
    pieces: list[np.ndarray],
    sr: int,
    *,
    f0_min_hz: float = 60.0,
    f0_max_hz: float = 500.0,
) -> VoiceQuality:
    """Measure one speaker. `pieces` are that speaker's audio spans (float, [-1, 1]),
    already free of other speakers' overlapping speech; they are analysed separately so
    no period or frame straddles a junction. A field is None when it cannot be measured
    (for example under about 0.5 s of voiced speech in total)."""
    if sr <= 0 or not 0.0 < f0_min_hz < f0_max_hz < sr / 2.0:
        raise ValueError(
            f"need 0 < f0_min_hz < f0_max_hz < sr / 2; got {f0_min_hz}, {f0_max_hz}, sr={sr}"
        )
    min_len = int(np.ceil(MIN_PIECE_PERIODS * sr / f0_min_hz))
    blocks = [b for p in pieces for b in _blocks(np.asarray(p).ravel(), sr) if len(b) >= min_len]
    peaks = [_peak(b) for b in blocks]
    blocks = [b for b, peak in zip(blocks, peaks) if np.isfinite(peak)]  # skip NaN / inf audio
    global_peak = max((peak for peak in peaks if np.isfinite(peak)), default=0.0)
    if global_peak <= 0.0:
        return VoiceQuality()  # nothing long enough, or digital silence

    periods = _PeriodStats()
    hnr_parts: list[np.ndarray] = []
    formant_parts: list[np.ndarray] = []
    voiced_frames = 0
    for b in blocks:
        x = np.asarray(b, dtype=np.float64)
        x = x - x.mean()
        track = _periodicity(x, sr, f0_min_hz, f0_max_hz, global_peak)
        voiced = np.isfinite(track.f0_hz)
        voiced_frames += int(voiced.sum())
        hnr_parts.append(track.hnr_db[np.isfinite(track.hnr_db)])
        _collect_periods(x, sr, track, MARK_MIN_PEAK_RATIO * global_peak, periods)
        formant_parts.append(_formants(x, sr, track.centres[voiced]))

    if voiced_frames * _hop(sr) / sr < MIN_VOICED_SEC:
        return VoiceQuality()
    formants = np.concatenate(formant_parts)
    f1, f2, f3 = (_mean_or_none(formants[:, k]) for k in range(N_FORMANTS_REPORTED))
    return VoiceQuality(
        hnr_db=_mean_or_none(np.concatenate(hnr_parts)),
        jitter_local=periods.jitter_local(),
        shimmer_local=periods.shimmer_local(),
        f1_mean_hz=f1,
        f2_mean_hz=f2,
        f3_mean_hz=f3,
    )


# ------------------------------------------------------------------------ helpers


def _hop(sr: int) -> int:
    return max(1, round(HOP_SEC * sr))


def _blocks(x: np.ndarray, sr: int) -> list[np.ndarray]:
    """`x` cut into equal blocks of at most BLOCK_SEC (views, no copy)."""
    max_len = max(1, int(BLOCK_SEC * sr))
    n_blocks = max(1, -(-len(x) // max_len))
    size = -(-len(x) // n_blocks)
    return [x[i : i + size] for i in range(0, len(x), size)] if len(x) else []


def _peak(x: np.ndarray) -> float:
    """Peak absolute amplitude after removing the mean (Praat's global peak); NaN when
    `x` holds a NaN or infinite sample."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.max(np.abs(x - x.mean())))


def _mean_or_none(values: np.ndarray) -> float | None:
    v = values[np.isfinite(values)]
    return float(v.mean()) if len(v) >= MIN_FRAMES else None


def _rowdot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dot product of each row of `a` with the same row of `b`."""
    return np.einsum("ij,ij->i", a, b)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index runs [start, end) where `mask` is True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _sinc_weights() -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed sinc weights [grid point, tap] for sub-sample peak interpolation."""
    taps = np.arange(-SINC_HALF_TAPS, SINC_HALF_TAPS + 1)
    grid = np.linspace(-0.5, 0.5, SINC_GRID_POINTS)
    d = grid[:, None] - taps[None, :]
    window = 0.5 + 0.5 * np.cos(np.pi * d / (SINC_HALF_TAPS + 1))
    return grid, np.sinc(d) * window


_SINC_GRID, _SINC_W = _sinc_weights()


_SINC_TAPS = np.arange(-SINC_HALF_TAPS, SINC_HALF_TAPS + 1)


def _sinc_peak(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-sample offset (within +-0.5) and height of the maximum of a band-limited
    sequence, per row of `windows` (2 * SINC_HALF_TAPS + 1 samples centred on an integer
    maximum): windowed-sinc interpolation on a 0.05-sample grid, then a parabola through
    the best grid point and its neighbours."""
    values = windows @ _SINC_W.T
    g = np.clip(np.argmax(values, axis=1), 1, SINC_GRID_POINTS - 2)
    rows = np.arange(len(values))
    y0, y1, y2 = values[rows, g - 1], values[rows, g], values[rows, g + 1]
    curv = y0 - 2.0 * y1 + y2
    p = np.divide(0.5 * (y0 - y2), curv, out=np.zeros_like(y1), where=curv < 0)
    p = np.clip(p, -1.0, 1.0)
    step = _SINC_GRID[1] - _SINC_GRID[0]
    return _SINC_GRID[g] + p * step, y1 - 0.25 * (y0 - y2) * p


def _refine_peaks(ncc: np.ndarray, lags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-sample lag and height of the peak of each row of `ncc` near integer `lags`.
    Lags below zero mirror (r(-t) = r(t))."""
    idx = np.minimum(np.abs(lags[:, None] + _SINC_TAPS[None, :]), ncc.shape[1] - 1)
    offset, height = _sinc_peak(np.take_along_axis(ncc, idx, axis=1))
    return lags + offset, height


def _cycle_peaks(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Peak absolute amplitude of each segment [bounds[k], bounds[k+1]) of `x`, refined
    between samples by windowed-sinc interpolation (a sampled peak can fall up to half a
    sample off the true one, which alone would read as a few % shimmer)."""
    abs_x = np.abs(x)
    seg_max = np.maximum.reduceat(abs_x, bounds)[:-1]
    seg_id = np.repeat(np.arange(len(seg_max)), np.diff(bounds))
    hits = np.flatnonzero(abs_x[bounds[0] : bounds[-1]] == seg_max[seg_id])
    first = hits[np.unique(seg_id[hits], return_index=True)[1]] + bounds[0]
    idx = np.clip(first[:, None] + _SINC_TAPS[None, :], 0, len(x) - 1)
    sign = np.where(x[first] < 0, -1.0, 1.0)
    return np.maximum(_sinc_peak(x[idx] * sign[:, None])[1], seg_max)


def _best_local_max(
    ncc: np.ndarray, lo: int, hi: int, shortest_within: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per row, the lag in [lo, hi] of the highest positive local maximum, and whether any
    exists. With `shortest_within`, the shortest lag whose peak reaches that fraction of
    the highest one instead (a periodic signal peaks about equally at T, 2T, ...; this
    picks T). Needs lo >= 1 and hi < ncc width - 1."""
    inner = ncc[:, lo : hi + 1]
    is_peak = (inner > ncc[:, lo - 1 : hi]) & (inner >= ncc[:, lo + 1 : hi + 2]) & (inner > 0)
    peaks = np.where(is_peak, inner, -np.inf)
    best = np.argmax(peaks, axis=1)
    if shortest_within is not None:
        top = peaks[np.arange(len(peaks)), best]
        best = np.argmax(peaks >= shortest_within * top[:, None], axis=1)
    return lo + best, is_peak.any(axis=1)


# ------------------------------------------------------------- periodicity frame track


@dataclass
class _Track:
    """Per-frame results of one block. Frame k is centred at sample `centres[k]`."""

    centres: np.ndarray  # int, sample index of each frame centre
    f0_hz: np.ndarray  # NaN where unvoiced
    hnr_db: np.ndarray  # NaN where the harmonicity frame is silent


def _ncc(seg: np.ndarray, n_win: int, n_lags: int) -> np.ndarray:
    """Normalised cross-correlation r[t] = sum x[i] x[i+t] / sqrt(sum x[i]^2 sum x[i+t]^2),
    i over the first `n_win` samples of each row, for lags t = 0 .. n_lags-1 (Praat's
    forward cross-correlation). Numerators by FFT, energies by cumulative sums."""
    nfft = sfft.next_fast_len(seg.shape[1], real=True)
    spec = sfft.rfft(seg, nfft, axis=1)
    ref = sfft.rfft(seg[:, :n_win], nfft, axis=1)
    num = sfft.irfft(spec * np.conj(ref), nfft, axis=1)[:, :n_lags]
    sq = np.concatenate([np.zeros((len(seg), 1)), np.cumsum(seg * seg, axis=1)], axis=1)
    taus = np.arange(n_lags)
    den = np.sqrt(sq[:, n_win : n_win + 1] * (sq[:, taus + n_win] - sq[:, taus]))
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _periodicity(
    x: np.ndarray, sr: int, f0_min: float, f0_max: float, global_peak: float
) -> _Track:
    """Pitch and harmonicity per 10 ms frame from one normalised cross-correlation pass.

    Frame window: one period of f0_min plus lags up to one period of f0_min (Praat cc).
    Pitch: among local maxima at lags for [f0_min, f0_max] the shortest lag reaching 85 %
    of the highest (no octave-down errors); its strength r - 0.01 * octaves below f0_max
    makes the frame voiced when it beats Praat's unvoiced strength
    0.45 + max(0, 2 - q / (0.03 / 1.45)), q = local peak / global peak (Boersma 1993).
    Voiced stretches whose total margin is under twice the voiced/unvoiced cost are
    dropped (Praat's path cost for entering and leaving voicing), and log f0 is
    median-smoothed inside each stretch.
    Harmonicity: highest positive local maximum at any lag (voicing threshold 0); a frame
    counts unless r <= max(0, 2 - q / 0.1)."""
    n_win = max(2, round(sr / f0_min))
    lag_max = int(np.ceil(sr / f0_min))
    lag_min = max(2, int(np.floor(sr / f0_max)))
    span = n_win + lag_max  # samples one frame analyses
    width = span + SINC_HALF_TAPS + 1  # plus the interpolation taps beyond the last lag
    n_frames = max(0, (len(x) - width) // _hop(sr) + 1)
    starts = np.arange(n_frames) * _hop(sr)
    track = _Track(starts + span // 2, np.full(n_frames, np.nan), np.full(n_frames, np.nan))
    if n_frames == 0:
        return track

    frames = np.lib.stride_tricks.sliding_window_view(x, width)[starts]
    q = np.abs(frames[:, :span]).max(axis=1) / global_peak
    active = np.flatnonzero(q > PITCH_SILENCE_THRESHOLD)  # quieter frames cannot be voiced
    if len(active) == 0:
        return track
    seg = frames[active] - frames[active, :span].mean(axis=1, keepdims=True)
    ncc = _ncc(seg, n_win, lag_max + SINC_HALF_TAPS + 1)
    qa = q[active]

    # harmonicity
    lag, has = _best_local_max(ncc, 2, lag_max)
    _, r = _refine_peaks(ncc, lag)
    counted = has & (r > np.maximum(0.0, 2.0 - qa / HNR_SILENCE_THRESHOLD))
    r = np.clip(r, HNR_R_LIMIT, 1.0 - HNR_R_LIMIT)
    hnr = np.clip(10.0 * np.log10(r / (1.0 - r)), -HNR_LIMIT_DB, HNR_LIMIT_DB)
    track.hnr_db[active[counted]] = hnr[counted]

    # pitch
    lag, has = _best_local_max(ncc, lag_min, lag_max, PITCH_SHORTEST_LAG_WITHIN)
    frac_lag, r = _refine_peaks(ncc, lag)
    f0 = sr / frac_lag
    strength = r - PITCH_OCTAVE_COST_PER_OCTAVE * np.log2(np.maximum(f0_max / f0, 1.0))
    silence = PITCH_SILENCE_THRESHOLD / (1.0 + PITCH_VOICING_THRESHOLD)
    unvoiced = PITCH_VOICING_THRESHOLD + np.maximum(0.0, 2.0 - qa / silence)
    margin = np.full(n_frames, -np.inf)
    margin[active[has]] = (strength - unvoiced)[has]
    f0_all = np.full(n_frames, np.nan)
    f0_all[active] = f0
    for a, b in _runs(margin > 0):
        if margin[a:b].sum() >= 2.0 * VOICED_UNVOICED_COST:
            log_f0 = ndimage.median_filter(np.log(f0_all[a:b]), PITCH_MEDIAN_FRAMES, mode="nearest")
            track.f0_hz[a:b] = np.exp(log_f0)
    return track


# ---------------------------------------------------------------- period marks


@dataclass
class _PeriodStats:
    """Running sums for jitter and shimmer, pooled over every chain of period marks.
    A chain is a run of marks with no gap, so only true neighbours are paired."""

    jitter_abs_sum_sec: float = 0.0
    jitter_pairs: int = 0
    period_sum_sec: float = 0.0
    period_count: int = 0
    shimmer_abs_sum: float = 0.0
    shimmer_pairs: int = 0
    amplitude_sum: float = 0.0
    amplitude_count: int = 0

    def add_chain(self, marks: np.ndarray, x: np.ndarray, sr: int) -> None:
        """Add consecutive period marks `marks` (sample positions into the signal `x`).

        Jitter pairs (Praat): both periods within [floor, ceiling] and their ratio at
        most MAX_PERIOD_FACTOR. Mean period: periods within [floor, ceiling] that are not
        off by more than that factor from both neighbours. Shimmer: the amplitude of the
        cycle around an interior mark is the peak |x| from half the previous period
        before it to half the next period after it, kept when its two periods form a
        jitter pair; consecutive amplitudes pair when their ratio is at most
        MAX_AMPLITUDE_FACTOR."""
        if len(marks) < 2:
            return
        p = np.diff(marks) / sr
        in_range = (p >= PERIOD_FLOOR_SEC) & (p <= PERIOD_CEILING_SEC)
        ratio = np.maximum(p[:-1], p[1:]) / np.minimum(p[:-1], p[1:])
        pair_ok = in_range[:-1] & in_range[1:] & (ratio <= MAX_PERIOD_FACTOR)
        self.jitter_abs_sum_sec += float(np.abs(np.diff(p))[pair_ok].sum())
        self.jitter_pairs += int(pair_ok.sum())

        off = ratio > MAX_PERIOD_FACTOR
        period_ok = in_range & ~(np.r_[False, off] & np.r_[off, False])
        self.period_sum_sec += float(p[period_ok].sum())
        self.period_count += int(period_ok.sum())

        bounds = np.round((marks[:-1] + marks[1:]) / 2.0).astype(np.int64)
        if len(marks) < 3 or np.any(np.diff(bounds) <= 0):
            return
        amps = _cycle_peaks(x, bounds)  # the cycles around marks[1:-1]
        amp_ok = pair_ok & (amps > 0)
        a1, a2 = amps[:-1], amps[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.maximum(a1, a2) / np.minimum(a1, a2)
        shim_ok = amp_ok[:-1] & amp_ok[1:] & (factor <= MAX_AMPLITUDE_FACTOR)
        self.shimmer_abs_sum += float(np.abs(a1 - a2)[shim_ok].sum())
        self.shimmer_pairs += int(shim_ok.sum())
        self.amplitude_sum += float(amps[amp_ok].sum())
        self.amplitude_count += int(amp_ok.sum())

    def jitter_local(self) -> float | None:
        if self.jitter_pairs < MIN_PERIOD_PAIRS or self.period_count == 0:
            return None
        mean_period = self.period_sum_sec / self.period_count
        return float(self.jitter_abs_sum_sec / self.jitter_pairs / mean_period)

    def shimmer_local(self) -> float | None:
        if self.shimmer_pairs < MIN_PERIOD_PAIRS or self.amplitude_sum <= 0:
            return None
        mean_amplitude = self.amplitude_sum / self.amplitude_count
        return float(self.shimmer_abs_sum / self.shimmer_pairs / mean_amplitude)


def _collect_periods(
    x: np.ndarray, sr: int, track: _Track, min_peak: float, stats: _PeriodStats
) -> None:
    """Place period marks in every voiced stretch of `track` and add them to `stats`."""
    hop = _hop(sr)
    for a, b in _runs(np.isfinite(track.f0_hz)):
        periods = sr / track.f0_hz[a:b]  # samples, at the frame centres
        lo = track.centres[a] - hop / 2.0
        hi = min(track.centres[b - 1] + hop / 2.0, len(x) - 1.0)
        margin = int(2.0 * periods.max()) + 2  # the walk reads up to 1.75 periods beyond
        r0, r1 = max(0, int(lo) - margin), min(len(x), int(hi) + margin)
        xr = x[r0:r1]
        chains = _run_marks(xr, lo - r0, hi - r0, periods, track.centres[a] - r0, hop, min_peak)
        for chain in chains:
            stats.add_chain(chain, xr, sr)


def _run_marks(
    xr: np.ndarray,
    lo: float,
    hi: float,
    periods: np.ndarray,
    first_centre: int,
    hop: int,
    min_peak: float,
) -> list[np.ndarray]:
    """Period marks (sample positions into `xr`) of one voiced stretch [lo, hi], as chains.

    `periods` are the track's local periods (samples) at frames centred `first_centre`,
    `first_centre + hop`, ... The first mark is the absolute extremum within one period
    around the middle; the walk then goes right and left from it. A weak step
    (correlation <= 0.3 or a local peak under 1 % of the global peak) is not marked and
    ends the current chain."""
    abs_x = np.abs(xr)
    cs = np.concatenate([[0.0], np.cumsum(xr * xr)])
    period_list = periods.tolist()
    last = len(period_list) - 1

    def period_at(m: float) -> float:
        u = (m - first_centre) / hop
        if u <= 0.0 or last == 0:
            return period_list[0]
        i = int(u)
        if i >= last:
            return period_list[last]
        w = u - i
        return period_list[i] * (1.0 - w) + period_list[i + 1] * w

    mid = (lo + hi) / 2.0
    half = period_at(mid) / 2.0
    a, b = max(0, round(mid - half)), min(len(xr), round(mid + half) + 1)
    if b <= a:
        return []
    start = float(a + int(np.argmax(abs_x[a:b])))
    left = _walk(xr, abs_x, cs, start, lo, hi, period_at, -1, min_peak)
    right = _walk(xr, abs_x, cs, start, lo, hi, period_at, +1, min_peak)
    chains: list[np.ndarray] = []
    current: list[float] = []
    for pos, strong in [*left[::-1], (start, True), *right]:
        if strong:
            current.append(pos)
            continue
        if len(current) >= 2:
            chains.append(np.array(current))
        current = []
    if len(current) >= 2:
        chains.append(np.array(current))
    return chains


def _walk(
    xr: np.ndarray,
    abs_x: np.ndarray,
    cs: np.ndarray,
    start: float,
    lo: float,
    hi: float,
    period_at: Callable[[float], float],
    direction: int,
    min_peak: float,
) -> list[tuple[float, bool]]:
    """Successive marks from `start` (exclusive) in `direction` while inside [lo, hi].

    Each step correlates the one-period window centred on the current mark with every
    window centred 0.8 .. 1.25 local periods away and moves to the best match (parabolic
    sub-sample refinement). Returns (position, strong) in walking order."""
    out: list[tuple[float, bool]] = []
    n = len(xr)
    m = start
    while True:
        period = period_at(m)
        h = max(1, int(period / 2.0))
        m0 = round(m)
        near = max(1, round(MARK_SEARCH_MIN_PERIODS * period))
        far = max(near, round(MARK_SEARCH_MAX_PERIODS * period))
        c0, c1 = (m0 + near, m0 + far) if direction > 0 else (m0 - far, m0 - near)
        if m0 - h < 0 or c0 - h < 0 or m0 + h > n or c1 + h > n:
            break
        num = np.correlate(xr[c0 - h : c1 + h], xr[m0 - h : m0 + h], "valid")
        energy = (cs[c0 + h : c1 + h + 1] - cs[c0 - h : c1 - h + 1]) * (cs[m0 + h] - cs[m0 - h])
        ncc = num / np.sqrt(np.maximum(energy, _TINY))
        j = int(np.argmax(ncc))
        frac = 0.0
        if 0 < j < len(ncc) - 1:
            y0, y1, y2 = float(ncc[j - 1]), float(ncc[j]), float(ncc[j + 1])
            curv = y0 - 2.0 * y1 + y2
            if curv < 0:
                frac = min(0.5, max(-0.5, 0.5 * (y0 - y2) / curv))
        new_m = m + (c0 + j + frac - m0)
        if not lo <= new_m <= hi:
            break
        centre = c0 + j
        peak = float(abs_x[centre - h : centre + h].max())
        out.append((new_m, float(ncc[j]) > MARK_MIN_CORRELATION and peak > min_peak))
        m = new_m
    return out


# -------------------------------------------------------------------------- formants


def _gaussian_window(n: int) -> np.ndarray:
    """Praat's Gaussian analysis window: exp(-12 (t - 1/2)^2) over t in (0, 1), shifted
    and scaled to reach 0 at the edges."""
    edge = np.exp(-12.0)
    t = (np.arange(n) + 0.5) / n
    return (np.exp(-12.0 * (t - 0.5) ** 2) - edge) / (1.0 - edge)


def _burg_lpc(frames: np.ndarray, order: int) -> np.ndarray:
    """LPC coefficients [1, a1 .. a_order] per row by Burg's method: each stage picks the
    reflection coefficient minimising the summed forward and backward prediction error.
    Rows go in small batches with reused buffers (cache-sized, no per-stage allocation)."""
    a = np.zeros((len(frames), order + 1))
    a[:, 0] = 1.0
    width = frames.shape[1]
    for s in range(0, len(frames), BURG_BATCH_ROWS):
        fwd = frames[s : s + BURG_BATCH_ROWS].copy()  # forward errors, stage k valid at [k:]
        bwd = fwd.copy()  # backward errors, stage k valid at [: width - k]
        tmp_f, tmp_b = np.empty_like(fwd), np.empty_like(fwd)
        coef = a[s : s + BURG_BATCH_ROWS]
        for k in range(order):
            n = width - k - 1
            f, b = fwd[:, k + 1 :], bwd[:, :n]
            den = _rowdot(f, f) + _rowdot(b, b)
            refl = np.divide(-2.0 * _rowdot(f, b), den, out=np.zeros(len(f)), where=den > 0)
            r = refl[:, None]
            np.multiply(f, r, out=tmp_f[:, :n])
            np.multiply(b, r, out=tmp_b[:, :n])
            f += tmp_b[:, :n]
            b += tmp_f[:, :n]
            coef[:, 1 : k + 2] = coef[:, 1 : k + 2] + r * coef[:, k::-1]
    return a


def _lowest_formants(a: np.ndarray, fs: float) -> np.ndarray:
    """Lowest N_FORMANTS_REPORTED resonances (Hz) per row of LPC coefficients `a`: roots
    of the predictor polynomial with positive frequency above FORMANT_MIN_HZ, bandwidth
    under FORMANT_MAX_BANDWIDTH_HZ and away from Nyquist. NaN where fewer exist."""
    order = a.shape[1] - 1
    companion = np.zeros((len(a), order, order))
    companion[:, 0, :] = -a[:, 1:]
    companion[:, np.arange(1, order), np.arange(order - 1)] = 1.0
    roots = np.linalg.eigvals(companion)
    with np.errstate(divide="ignore"):
        bandwidth = -np.log(np.abs(roots)) * fs / np.pi
    freq = np.angle(roots) * fs / (2.0 * np.pi)
    keep = (
        (roots.imag > 0)
        & (freq > FORMANT_MIN_HZ)
        & (freq < fs / 2.0 - FORMANT_NYQUIST_MARGIN_HZ)
        & (bandwidth < FORMANT_MAX_BANDWIDTH_HZ)
    )
    out = np.sort(np.where(keep, freq, np.inf), axis=1)[:, :N_FORMANTS_REPORTED]
    out[~np.isfinite(out)] = np.nan
    return out


def _formants(x: np.ndarray, sr: int, centres: np.ndarray) -> np.ndarray:
    """F1-F3 (Hz, NaN where not found) for frames centred at samples `centres` of `x`:
    resample to twice the formant ceiling, pre-emphasise, Gaussian window, Burg LPC."""
    empty = np.zeros((0, N_FORMANTS_REPORTED))
    if len(centres) == 0:
        return empty
    fs = int(min(sr, 2.0 * FORMANT_CEILING_HZ))
    if fs != sr:
        g = gcd(fs, sr)
        y = signal.resample_poly(x, fs // g, sr // g)
    else:
        y = x
    alpha = np.exp(-2.0 * np.pi * PRE_EMPHASIS_FROM_HZ / fs)
    y = np.concatenate([y[:1], y[1:] - alpha * y[:-1]])
    n_win = round(2.0 * FORMANT_WINDOW_SEC * fs)
    starts = np.round(centres * (fs / sr) - n_win / 2.0).astype(np.int64)
    starts = starts[(starts >= 0) & (starts + n_win <= len(y))]
    if len(starts) == 0:
        return empty
    frames = np.lib.stride_tricks.sliding_window_view(y, n_win)[starts] * _gaussian_window(n_win)
    return _lowest_formants(_burg_lpc(frames, LPC_ORDER), fs)
