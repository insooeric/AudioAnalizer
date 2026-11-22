"""Shared DSP helpers: framing, levels, DC / hum removal, f0 tracking, loudness
(BS.1770-4 / EBU R128), true peak, noise floor, syllable nuclei, spectral measures,
run/span utilities.

Pure numpy + scipy so the acoustic tier runs with no optional dependency.
Conventions:
- all signals are 1-D float arrays, mono, nominal full scale 1.0
- all times are seconds, all levels dB (dBFS for signal levels, LUFS/LU for loudness)
- "frame i" in any track produced here is *centred* at ``i * hop / sr`` with
  ``hop = round(hop_sec * sr)`` samples (the signal is zero-padded by half a frame on
  each side), so tracks computed with the same ``hop_sec`` line up index-for-index
  regardless of their window length. Map times to frames with the returned ``times``
  (``mask_from_spans``), never with the nominal ``hop_sec``
- level tracks (RMS, intensity, noise floor) come from ``ac_level_db_track``: a DC
  offset would otherwise lift every quiet frame. Clipping and true peak always use
  the raw samples
- ``DB_FLOOR`` (-120 dB) is what ``db`` returns for digital silence; frames within
  ``DIGITAL_SILENCE_MARGIN_DB`` of it carry no level information and are left out of
  every statistic that would otherwise collapse onto the placeholder
- NaN in a float track means "not defined here" (e.g. unvoiced); the stages convert
  that to ``None`` at the schema boundary
- whole-file filters, true peak and Welch spectra run in blocks, so memory stays flat
  for hour-long files
"""

from __future__ import annotations

import contextlib
import math
import os
import queue
import threading
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

EPS = 1e-12
DB_FLOOR = -120.0  # dB value reported for digital silence
DIGITAL_SILENCE_MARGIN_DB = 1.0  # frames at or below DB_FLOOR + this are digital silence
DC_BLOCK_CUTOFF_HZ = 20.0
HUM_NOTCH_Q = 30.0  # -3 dB notch width = f / Q (2 Hz at 60 Hz)
HUM_HARMONICS = 5
HUM_HARMONIC_PROMINENCE_DB = 10.0  # a hum harmonic is notched when it stands out this much
NCCF_CANDIDATE_RATIO = 0.85  # f0 candidate: an NCCF peak >= this x the best interior peak
VOICING_MARGIN_DB = 10.0  # a voiced frame is at least this far above the noise floor
NOISE_MIN_BACKGROUND_SEC = 1.0
NOISE_PERCENTILE = 10.0
NOISE_IN_SPEECH_PERCENTILE = 5.0
NOISE_MIN_SPEECH_FRAMES = 20
NUCLEI_SILENCE_DB = -25.0  # de Jong & Wempe (2009) "silence threshold" re the 99th percentile
TRUE_PEAK_BLOCK_SEC = 2.0
LOUDNESS_STEP_SEC = 0.1  # BS.1770 block hop
WELCH_NPERSEG = 2048
BANDWIDTH_SNR_DB = 10.0
BANDWIDTH_RANGE_DB = 50.0
BANDWIDTH_MIN_HZ = 250.0
CODEC_CLIFF_DB = 25.0
CODEC_CLIFF_MIN_HZ = 1000.0
THIRD_OCTAVE = 1.0 / 3.0

_BLOCK_SAMPLES = 1 << 20  # chunk length for whole-file IIR filters (~65 s at 16 kHz)
_WELCH_BLOCK_SEGMENTS = 256  # Welch segments materialised at once
_TRUE_PEAK_PAD = 64  # input samples of context per block, > the 4x interpolator's half length
_TRUE_PEAK_SUB = 2048  # frames per sub-window of a true-peak block (each checked against the bound)
_METER_MIN_BLOCK = 1 << 15  # LevelMeter holds smaller pushes until it has this many frames
_METER_QUEUE = 4  # blocks a LevelMeter worker thread may have waiting
_MEDIAN_CHUNK = 1 << 16
_F0_BLOCK_FRAMES = 512  # NCCF frames per block (any size gives the same values; this one is cache-sized)
CPU_THREADS_ENV = "AUDIOANALIZER_CPU_THREADS"  # threads for the block loops (default: half the CPUs, at most 4)


def cpu_threads() -> int:
    """Threads run_blocks uses: AUDIOANALIZER_CPU_THREADS when it is a positive integer,
    else half the CPUs, at most 4 (more gains little: the blocks share memory bandwidth)."""
    try:
        n = int(os.environ.get(CPU_THREADS_ENV, ""))
    except ValueError:
        n = 0
    return n if n > 0 else max(1, min(4, (os.cpu_count() or 2) // 2))


def run_blocks(fn: Callable[[int], None], starts: Iterable[int]) -> None:
    """``fn(start)`` for every start, on up to ``cpu_threads()`` threads. For independent
    blocks that write disjoint slices of preallocated arrays (numpy releases the GIL in
    FFTs and array arithmetic), so the result does not depend on the order. An exception
    in a block is raised here."""
    starts = list(starts)
    n = min(cpu_threads(), len(starts))
    if n <= 1:
        for a in starts:
            fn(a)
        return
    with ThreadPoolExecutor(n, thread_name_prefix="dsp") as ex:
        for _ in ex.map(fn, starts):
            pass

# --------------------------------------------------------------------------- basics


def db(power: np.ndarray | float) -> np.ndarray:
    """10*log10 with a floor so silence maps to DB_FLOOR instead of -inf."""
    power = np.maximum(np.asarray(power, dtype=np.float64), EPS)
    return np.maximum(10.0 * np.log10(power), DB_FLOOR)


def amp_db(amplitude: np.ndarray | float) -> np.ndarray:
    """20*log10 of an amplitude (|x|, RMS, ...) with the same floor as ``db``."""
    return db(np.square(np.asarray(amplitude, dtype=np.float64)))


def is_digital_silence(level_db: np.ndarray | float) -> np.ndarray:
    """True where a dB level is within DIGITAL_SILENCE_MARGIN_DB of DB_FLOOR (exact zeros
    from a noise gate, an edit or padding)."""
    return np.asarray(level_db, dtype=np.float64) <= DB_FLOOR + DIGITAL_SILENCE_MARGIN_DB


def hz_to_semitones(hz: np.ndarray | float, ref_hz: float = 27.5) -> np.ndarray | float:
    """Semitones above A0 (27.5 Hz). Log scale makes pitch deviations comparable
    between a 100 Hz voice and a 220 Hz voice. NaN in -> NaN out."""
    hz_arr = np.asarray(hz, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 12.0 * np.log2(hz_arr / ref_hz)
    return float(out) if out.ndim == 0 else out


def frame_signal(
    x: np.ndarray, sr: int, frame_sec: float, hop_sec: float
) -> tuple[Frames, np.ndarray]:
    """Slice ``x`` into centred, overlapping frames.

    Returns ``(frames, times)`` where ``frames`` (``Frames``) reads like a read-only
    ``[n_frames, frame_len]`` array by slices of consecutive frames, each a view (no copy,
    so it is cheap for hour-long files), and ``times[i] = i * hop / sr`` is the centre of
    frame ``i`` (``hop`` = ``hop_sec`` rounded to whole samples). Frame ``i`` holds
    ``x[i * hop - frame_len // 2:][:frame_len]``, zeros where that reaches past either end.
    ``n_frames = 1 + len(x) // hop`` so a track at hop ``h`` always has the same length
    for a given signal, whatever the window length.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    frame_len = max(1, round(frame_sec * sr))
    hop = max(1, round(hop_sec * sr))
    n_frames = 1 + len(x) // hop
    times = np.arange(n_frames) * (hop / sr)
    return Frames(x, frame_len, hop, n_frames), times


class Frames:
    """frame_signal's frames. ``frames[a:b]`` is a read-only (b - a, frame_len) view of
    ``x`` with rows ``hop`` samples apart; frames that reach past either end of ``x`` are
    a view of a zero-padded copy of only their own samples (review DSP-02: not a padded
    float64 copy of the whole signal on every call). The rows are the same samples, with
    the same strides, as those of one sliding window over the padded signal."""

    def __init__(self, x: np.ndarray, frame_len: int, hop: int, n_frames: int):
        self.x, self.frame_len, self.hop = x, frame_len, hop
        self.shape = (n_frames, frame_len)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: slice) -> np.ndarray:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("frames are read in slices of consecutive frames")
        a, b, _ = key.indices(self.shape[0])
        flen, hop = self.frame_len, self.hop
        if b <= a:
            return np.empty((0, flen))
        lo = a * hop - flen // 2  # the first sample of frame a
        hi = (b - 1) * hop - flen // 2 + flen  # past the last sample of frame b - 1
        n = len(self.x)
        if lo >= 0 and hi <= n:
            seg = self.x[lo:hi]
        else:
            seg = np.zeros(hi - lo)
            s, e = max(lo, 0), min(hi, n)
            if e > s:
                seg[s - lo : e - lo] = self.x[s:e]
        return np.lib.stride_tricks.sliding_window_view(seg, flen)[::hop]


def rms_db_track(
    x: np.ndarray, sr: int, frame_sec: float = 0.025, hop_sec: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame RMS level in dBFS (rectangular window) of ``x`` as given. Returns
    ``(rms_db, times)``. For level metrics use ``ac_level_db_track``."""
    frames, times = frame_signal(x, sr, frame_sec, hop_sec)
    ms = np.empty(len(frames))
    chunk = 8192  # keep the materialised frame block small
    for a in range(0, len(frames), chunk):
        fr = frames[a : a + chunk]
        ms[a : a + chunk] = np.einsum("ij,ij->i", fr, fr) / frames.shape[1]
    return db(ms), times


def ac_level_db_track(
    x: np.ndarray,
    sr: int,
    frame_sec: float = 0.025,
    hop_sec: float = 0.01,
    filtered: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame signal level in dBFS without the DC offset: the lower of the RMS level
    of the raw frame and of the same frame of ``filtered`` (default ``dc_block(x)``;
    pass it when already computed). The DC-blocked level ignores an offset, which would
    otherwise lift every quiet frame (noise floor, SNR, intensity range); the raw level
    keeps an abrupt cut to digital silence exact, where the blocker's output still
    decays for about 0.1 s. Returns ``(level_db, times)``."""
    raw, times = rms_db_track(x, sr, frame_sec, hop_sec)
    if filtered is None:
        filtered = dc_block(x, sr)
    blocked, _ = rms_db_track(filtered, sr, frame_sec, hop_sec)
    return np.minimum(raw, blocked), times


# --------------------------------------------------------------------------- DC / hum


def dc_block(x: np.ndarray, sr: int, cutoff_hz: float = DC_BLOCK_CUTOFF_HZ) -> np.ndarray:
    """The signal without DC offset or sub-audio drift.

    The file mean is subtracted, then a first-order DC blocker runs:
    ``y[n] = x[n] - x[n-1] + R * y[n-1]`` with ``R = exp(-2 pi cutoff_hz / sr)``
    (-3 dB near ``cutoff_hz``, -0.4 dB at 60 Hz, flat above). Used for level and
    intensity tracks only; clipping and true peak need the raw samples, because a
    high-pass changes sample peaks.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    out = np.empty_like(x)
    if len(x) == 0:
        return out
    r = float(np.exp(-2.0 * np.pi * cutoff_hz / sr))
    b, a = np.array([1.0, -1.0]), np.array([1.0, -r])
    mean = float(x.mean())
    zi = np.zeros(1)
    for s in range(0, len(x), _BLOCK_SAMPLES):
        block = x[s : s + _BLOCK_SAMPLES] - mean
        out[s : s + _BLOCK_SAMPLES], zi = signal.lfilter(b, a, block, zi=zi)
    return out


def hum_harmonics_hz(
    background: list[np.ndarray],
    sr: int,
    hum_hz: float,
    harmonics: int = HUM_HARMONICS,
    min_prominence_db: float = HUM_HARMONIC_PROMINENCE_DB,
) -> list[float]:
    """Frequencies to notch for mains hum at ``hum_hz``: the fundamental, plus each
    harmonic ``k * hum_hz`` (k = 2 .. ``harmonics``, below 0.95 x Nyquist) that stands
    >= ``min_prominence_db`` above its +-(3..15) Hz neighbourhood in the 1 Hz-resolution
    PSD of the ``background`` audio (stretches without speech). A notch where the hum
    has no energy would only cut speech there and ring after every syllable. Without
    >= 1 s of background in one piece every harmonic is kept."""
    freqs = [k * hum_hz for k in range(1, harmonics + 1) if k * hum_hz < 0.95 * sr / 2]
    f, p, n_seg = welch_psd_pieces(background, sr, nperseg=sr)
    if n_seg == 0 or len(freqs) < 2:
        return freqs
    pdb = db(p)
    return freqs[:1] + [fc for fc in freqs[1:] if _peak_excess_db(f, pdb, fc) >= min_prominence_db]


def notch(x: np.ndarray, sr: int, freqs_hz: list[float], q: float = HUM_NOTCH_Q) -> np.ndarray:
    """The signal with an IIR notch (``scipy.signal.iirnotch``, quality ``q``, -3 dB
    width f / q) at each frequency, run causally in blocks. Used to take mains hum out
    of the pitch tracker's input: hum is periodic and would otherwise be tracked as a
    voiced f0 in every pause."""
    x = np.asarray(x, dtype=np.float64).ravel()
    freqs = [f for f in freqs_hz if 0.0 < f < sr / 2]
    if not freqs or len(x) == 0:
        return x.copy()
    sos = np.vstack([signal.tf2sos(*signal.iirnotch(f, q, fs=sr)) for f in freqs])
    out = np.empty_like(x)
    zi = np.zeros((len(sos), 2))
    for s in range(0, len(x), _BLOCK_SAMPLES):
        out[s : s + _BLOCK_SAMPLES], zi = signal.sosfilt(sos, x[s : s + _BLOCK_SAMPLES], zi=zi)
    return out


# --------------------------------------------------------------------------- f0


@dataclass
class F0Result:
    times: np.ndarray  # frame centres, s
    f0_hz: np.ndarray  # NaN where unvoiced
    voiced: np.ndarray  # bool
    clarity: np.ndarray  # best interior NCCF peak in [0, 1]; 0 when there is none
    rms_db: np.ndarray  # same framing, for convenience


def _nan_median_filter(v: np.ndarray, k: int) -> np.ndarray:
    """Running median over ``k`` (odd) samples that ignores NaN; NaN where a window
    holds no finite value."""
    half = k // 2
    vp = np.pad(v, half, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(vp, k)
    out = np.empty(len(v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows -> NaN
        for a in range(0, len(v), _MEDIAN_CHUNK):
            out[a : a + _MEDIAN_CHUNK] = np.nanmedian(win[a : a + _MEDIAN_CHUNK], axis=1)
    return out


def f0_track(
    x: np.ndarray,
    sr: int,
    frame_sec: float = 0.025,
    hop_sec: float = 0.01,
    f0_min_hz: float = 60.0,
    f0_max_hz: float = 500.0,
    clarity_threshold: float = 0.6,
    min_db: float = -60.0,
    rel_db: float = 50.0,
    median_frames: int = 5,
    *,
    noise_floor_db: float | None = None,
    voicing_margin_db: float = VOICING_MARGIN_DB,
    rms_db: np.ndarray | None = None,
) -> F0Result:
    """Pitch track by normalised cross-correlation (NCCF, as in RAPT).

    For each frame ``r[tau] = sum x[n] x[n+tau] / sqrt(sum x[n]^2 * sum x[n+tau]^2)``,
    computed for all lags at once via FFT autocorrelation plus cumulative energies.
    The two-sided normalisation keeps the peak near 1 for periodic frames even
    when the amplitude changes inside the window (syllable onsets/offsets).

    Candidates are the *interior* local maxima for lags in ``[sr/f0_max, sr/f0_min]``
    (one guard lag on each side, so a maximum that is only the edge of the lag range
    never counts: low-frequency rumble rises towards the long-lag edge and is not a
    period). The shortest-lag candidate >= 85 % of the best interior peak wins; a
    perfectly periodic signal has equal peaks at T, 2T, 3T, ... and this rule picks T,
    avoiding octave-down errors. Sub-sample precision by parabolic interpolation.
    A frame without an interior peak is unvoiced (clarity 0).

    Voicing: ``clarity >= clarity_threshold`` AND frame RMS >= the energy gate. The
    gate is ``noise_floor_db + voicing_margin_db`` when the caller knows the noise
    floor, else ``max(min_db, file peak - rel_db)``. A running median over
    ``median_frames`` voiced frames removes isolated octave glitches.

    Mains hum is periodic: callers that know it is present pass
    ``notch(x, sr, hum_harmonics_hz(...))``.

    ``rms_db``: ``rms_db_track(x, sr, frame_sec, hop_sec)[0]`` when the caller already has
    it (computed here otherwise).
    """
    frames, times = frame_signal(x, sr, frame_sec, hop_sec)
    rms = rms_db_track(x, sr, frame_sec, hop_sec)[0] if rms_db is None else rms_db
    if len(rms) != len(frames):
        raise ValueError(f"rms_db has {len(rms)} frames, the framing {len(frames)}")
    n_frames, frame_len = frames.shape
    lag_min = max(2, int(np.floor(sr / f0_max_hz)))
    lag_max = int(np.ceil(sr / f0_min_hz))
    lag_lo, lag_hi = lag_min - 1, lag_max + 1  # guard lags
    if lag_hi >= frame_len - 1:
        raise ValueError(
            f"frame of {frame_len} samples too short for f0_min={f0_min_hz} Hz "
            f"(needs > {lag_hi + 1}); use frame_sec >= {(lag_hi + 2) / sr:.3f}"
        )
    nfft = int(2 ** np.ceil(np.log2(2 * frame_len)))
    # Only the searched lags (with their guards) are normalised; lag_lo >= 1.
    lags = np.arange(lag_lo, lag_hi + 1)

    f0 = np.full(n_frames, np.nan)
    clarity = np.zeros(n_frames)

    def block(a: int) -> None:
        fr = np.asarray(frames[a : a + _F0_BLOCK_FRAMES], dtype=np.float64)
        # No taper: NCCF normalises each lag by both halves' energies, and a window
        # would make the two halves unequal in shape and pull the peak below 1.
        fr = fr - fr.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(fr, nfft, axis=1)
        r = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, lag_lo : lag_hi + 1]
        sq = np.cumsum(fr * fr, axis=1)
        e0 = sq[:, frame_len - 1 - lags]  # energy of x[0 .. N-1-tau]
        e1 = sq[:, -1:] - sq[:, lags - 1]  # energy of x[tau .. N-1]
        seg = r / np.sqrt(e0 * e1 + EPS)  # NCCF at lags lag_lo .. lag_hi
        inner = seg[:, 1:-1]  # lags lag_min .. lag_max, each with both neighbours
        is_peak = (inner > seg[:, :-2]) & (inner >= seg[:, 2:])
        best_val = np.where(is_peak, inner, -np.inf).max(axis=1, keepdims=True)
        has = best_val[:, 0] > 0.0
        cand = is_peak & (inner >= NCCF_CANDIDATE_RATIO * best_val)
        k = np.argmax(cand, axis=1) + 1  # index into seg; +1: inner is offset by one
        rows = np.arange(len(fr))
        b, am, ap = seg[rows, k], seg[rows, k - 1], seg[rows, k + 1]
        denom = am - 2 * b + ap
        delta = np.where(np.abs(denom) > EPS, 0.5 * (am - ap) / np.where(denom == 0, 1, denom), 0.0)
        lag = k + np.clip(delta, -0.5, 0.5) + lag_lo
        f0[a : a + _F0_BLOCK_FRAMES] = np.where(has, sr / lag, np.nan)
        clarity[a : a + _F0_BLOCK_FRAMES] = np.where(has, np.clip(b, 0.0, 1.0), 0.0)

    # Every frame's NCCF is its own (same values whatever the block size or order), and
    # numpy's FFTs and array arithmetic release the GIL: the blocks run on a few threads.
    run_blocks(block, range(0, n_frames, _F0_BLOCK_FRAMES))

    if noise_floor_db is not None:
        energy_gate = noise_floor_db + voicing_margin_db
    else:
        energy_gate = max(min_db, float(rms.max()) - rel_db)
    voiced = np.isfinite(f0) & (clarity >= clarity_threshold) & (rms >= energy_gate)
    f0 = np.where(voiced, f0, np.nan)
    if median_frames > 1 and n_frames >= median_frames:
        k_med = median_frames if median_frames % 2 else median_frames + 1
        f0 = np.where(voiced, _nan_median_filter(f0, k_med), np.nan)
    return F0Result(times=times, f0_hz=f0, voiced=voiced, clarity=clarity, rms_db=rms)


# --------------------------------------------------------------------------- loudness (BS.1770-4)


def k_weighting_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting as two biquads (second-order sections).

    Stage 1: high shelf (+4 dB above ~1.5 kHz, head/torso model).
    Stage 2: RLB high-pass (~38 Hz).
    Coefficients are derived from the analogue prototypes via the bilinear
    transform so any sample rate works; at 48 kHz they reproduce the tabulated
    values in the Recommendation to ~1e-6.
    """
    # Stage 1
    f0, g_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = [
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ]
    # Stage 2
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    hp = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.array([shelf, hp], dtype=np.float64)


def k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """Apply the K-weighting filter."""
    return signal.sosfilt(k_weighting_sos(sr), np.asarray(x, dtype=np.float64))


def _loudness_from_ms(ms: np.ndarray | float) -> np.ndarray:
    """BS.1770 loudness of a mean-square value (channel energies already summed with
    weight 1, as for left, right and centre)."""
    return -0.691 + 10.0 * np.log10(np.maximum(np.asarray(ms, dtype=np.float64), EPS))


@dataclass
class LoudnessResult:
    integrated_lufs: float | None
    loudness_range_lu: float | None
    momentary_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    momentary_lufs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    short_term_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    short_term_lufs: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class LoudnessSteps:
    """K-weighted energy in consecutive LOUDNESS_STEP_SEC steps, summed over the channels:
    what every BS.1770 measure is built from (400 ms and 3 s blocks are 4 and 30 steps).
    ``frames[i]`` is the length of step i; only the last one can be short."""

    energy: np.ndarray
    frames: np.ndarray
    sr: int
    step_sec: float = LOUDNESS_STEP_SEC

    @property
    def n_frames(self) -> int:
        return int(self.frames.sum())


def _frames_to_steps(e: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum a per-frame energy over consecutive `step`-frame steps (the last may be short)."""
    full = len(e) // step
    sums = [e[: full * step].reshape(full, step).sum(axis=1)] if full else []
    frames = [np.full(full, step)] if full else []
    if len(e) > full * step:
        sums.append(np.array([e[full * step :].sum()]))
        frames.append(np.array([len(e) - full * step]))
    if not sums:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.concatenate(sums), np.concatenate(frames).astype(np.int64)


def loudness_steps(x: np.ndarray, sr: int) -> LoudnessSteps:
    """LoudnessSteps of a whole signal: 1-D mono or (frames, channels)."""
    x = np.asarray(x, dtype=np.float64)
    x = x.reshape(len(x), -1)
    e = np.square(signal.sosfilt(k_weighting_sos(sr), x, axis=0)).sum(axis=1)
    energy, frames = _frames_to_steps(e, max(1, round(LOUDNESS_STEP_SEC * sr)))
    return LoudnessSteps(energy, frames, sr)


def _block_loudness(steps: LoudnessSteps, n_steps: int) -> np.ndarray:
    """Loudness of every full block of `n_steps` steps, one per step (75 % overlap at 4)."""
    step = max(1, round(steps.step_sec * steps.sr))
    full = len(steps.frames) - int(bool(len(steps.frames)) and steps.frames[-1] < step)
    if full < n_steps:
        return np.zeros(0)
    cs = np.concatenate([[0.0], np.cumsum(steps.energy[:full])])
    ms = (cs[n_steps:] - cs[:-n_steps]) / (n_steps * step)
    return _loudness_from_ms(ms)


def loudness_from_steps(
    steps: LoudnessSteps,
    momentary_sec: float = 0.4,
    short_term_sec: float = 3.0,
    absolute_gate_lufs: float = -70.0,
    relative_gate_lu: float = -10.0,
) -> LoudnessResult:
    """Programme loudness per ITU-R BS.1770-4 and loudness range per EBU R128 / Tech 3342.

    - momentary: 400 ms blocks, 75 % overlap (hop 100 ms)
    - integrated: blocks above the -70 LUFS absolute gate, then above a relative
      gate 10 LU under the gated mean; result is the power mean of what is left
    - short-term: 3 s blocks at the same hop (used for LRA and timelines)
    - LRA: short-term values above -70 LUFS, then above -20 LU relative to the
      gated power mean; LRA = 95th - 10th percentile

    Times reported are block *start* times, as in the standard.
    """
    m_l = _block_loudness(steps, max(1, round(momentary_sec / steps.step_sec)))
    s_l = _block_loudness(steps, max(1, round(short_term_sec / steps.step_sec)))
    m_t = np.arange(len(m_l)) * steps.step_sec
    s_t = np.arange(len(s_l)) * steps.step_sec

    # integrated
    integrated: float | None = None
    abs_keep = m_l > absolute_gate_lufs
    if abs_keep.any():
        ms_abs = 10.0 ** ((m_l[abs_keep] + 0.691) / 10.0)
        rel_gate = _loudness_from_ms(ms_abs.mean()) + relative_gate_lu
        keep = abs_keep & (m_l > rel_gate)
        if keep.any():
            ms_keep = 10.0 ** ((m_l[keep] + 0.691) / 10.0)
            integrated = float(_loudness_from_ms(ms_keep.mean()))

    # loudness range
    lra: float | None = None
    if len(s_l):
        abs_keep = s_l > absolute_gate_lufs
        if abs_keep.any():
            ms_abs = 10.0 ** ((s_l[abs_keep] + 0.691) / 10.0)
            rel_gate = _loudness_from_ms(ms_abs.mean()) - 20.0
            keep = abs_keep & (s_l > rel_gate)
            if keep.sum() >= 2:
                p10, p95 = np.percentile(s_l[keep], [10, 95])
                lra = float(p95 - p10)

    return LoudnessResult(integrated, lra, m_t, m_l, s_t, s_l)


def k_weighted_lufs(x: np.ndarray, sr: int, **gates: float) -> LoudnessResult:
    """loudness_from_steps of a whole signal (1-D mono or (frames, channels))."""
    return loudness_from_steps(loudness_steps(x, sr), **gates)


def timeline_from_steps(
    steps: LoudnessSteps,
    resolution_sec: float = 1.0,
    window_sec: float = 3.0,
    gate_lufs: float = -70.0,
    n_bins: int | None = None,
) -> list[float | None]:
    """Short-term (3 s) loudness sampled once per ``resolution_sec`` bin.

    The window is centred on the bin centre (to the nearest step) and truncated at the
    file edges (no zero padding, which would artificially lower the first/last
    values). Values under the absolute gate are ``None``. ``n_bins`` defaults to the
    bins the signal covers; pass it to line the track up with others."""
    if n_bins is None:
        n_bins = int(np.ceil(steps.n_frames / steps.sr / resolution_sec)) if steps.n_frames else 0
    if n_bins <= 0:
        return []
    n = len(steps.energy)
    cs_e = np.concatenate([[0.0], np.cumsum(steps.energy)])
    cs_f = np.concatenate([[0], np.cumsum(steps.frames)])
    centres = (np.arange(n_bins) + 0.5) * resolution_sec
    half = window_sec / 2.0
    starts = np.clip(np.round((centres - half) / steps.step_sec).astype(int), 0, n)
    ends = np.clip(np.round((centres + half) / steps.step_sec).astype(int), 0, n)
    frames = cs_f[ends] - cs_f[starts]
    lufs = _loudness_from_ms((cs_e[ends] - cs_e[starts]) / np.maximum(frames, 1))
    return [
        float(round(v, 2)) if (f > 0 and v > gate_lufs) else None
        for v, f in zip(lufs, frames)
    ]


def short_term_loudness_timeline(
    x: np.ndarray, sr: int, resolution_sec: float = 1.0, **kw: float
) -> list[float | None]:
    """timeline_from_steps of a whole signal (1-D mono or (frames, channels))."""
    return timeline_from_steps(loudness_steps(x, sr), resolution_sec, **kw)


def true_peak_dbtp(
    x: np.ndarray, sr: int, oversample: int = 4, block_sec: float = TRUE_PEAK_BLOCK_SEC
) -> float | None:
    """True-peak level (dBTP): the largest |x| after 4x oversampling of the raw samples
    (BS.1770-4 Annex 2, polyphase FIR interpolation).

    Runs in blocks of ``block_sec`` with ``_TRUE_PEAK_PAD`` samples of context on each
    side (more than the interpolator's reach), so the result equals oversampling the
    whole signal at once while memory stays a few blocks. None for an empty or
    digitally silent signal (no peak to measure)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    block = max(1, round(block_sec * sr))
    peak = 0.0
    for a in range(0, len(x), block):
        b = min(len(x), a + block)
        a0, b0 = max(0, a - _TRUE_PEAK_PAD), min(len(x), b + _TRUE_PEAK_PAD)
        up = signal.resample_poly(x[a0:b0], oversample, 1)
        own = up[(a - a0) * oversample : (b - a0) * oversample]
        peak = max(peak, float(own.max()), -float(own.min()))
    if peak <= 10.0 ** (DB_FLOOR / 20.0):
        return None
    return float(amp_db(peak))



_TRUE_PEAK_GAIN_BOUND: dict[int, float] = {}


def _true_peak_gain_bound(oversample: int) -> float:
    """The most the oversampling interpolator can amplify: max over its output phases of
    the sum of |taps|. A block whose sample peak times this is under the true peak found
    so far cannot raise it, so it need not be oversampled."""
    if oversample not in _TRUE_PEAK_GAIN_BOUND:
        impulse = np.zeros(4 * _TRUE_PEAK_PAD + 1)
        impulse[2 * _TRUE_PEAK_PAD] = 1.0
        h = np.abs(signal.resample_poly(impulse, oversample, 1))
        _TRUE_PEAK_GAIN_BOUND[oversample] = float(
            max(h[p::oversample].sum() for p in range(oversample))
        ) * (1.0 + 1e-9)
    return _TRUE_PEAK_GAIN_BOUND[oversample]


def _oversampling_taps(oversample: int) -> np.ndarray:
    """The FIR filter resample_poly(x, oversample, 1) designs on every call (float64 x)."""
    return signal.firwin(2 * 10 * oversample + 1, 1.0 / oversample, window=("kaiser", 5.0))


def _oversampled_peak(seg: np.ndarray, a: int, n: int, oversample: int, taps: np.ndarray,
                      bound: float, peak: float) -> float:
    """max(peak, the largest |value| of seg[a : a + n] oversampled with the rest of seg as
    its context); seg is (frames, channels).

    A block that cannot raise the peak (its sample peak times `bound` is not above it, or
    it holds a NaN) is skipped whole. Else it goes in sub-windows of _TRUE_PEAK_SUB frames,
    loudest first, each oversampled with _TRUE_PEAK_PAD frames of context (2026-11-19,
    review DSP-03: speech is mostly far under its peak, so most of a loud block need not be
    oversampled). A window is oversampled only while its context's sample peak times
    `bound` is above the peak found so far; the values it gets are those of the whole
    block's oversampling, bit for bit (more context than the filter reaches, and the same
    filter), so the peak is the same. A block with an infinite sample goes whole, as its
    NaNs leave it. The windows' contexts cover seg when its context sides are no longer
    than _TRUE_PEAK_PAD (LevelMeter's are), so their sample peaks give the block's."""
    if n <= _TRUE_PEAK_SUB:
        top = float(np.abs(seg).max(initial=0.0))
        windows = []
    else:
        windows = []
        for s in range(a, a + n, _TRUE_PEAK_SUB):
            c0, c1 = max(0, s - _TRUE_PEAK_PAD), min(len(seg), s + _TRUE_PEAK_SUB + _TRUE_PEAK_PAD)
            windows.append((float(np.abs(seg[c0:c1]).max()), s, c0, c1))
        top = float(np.max([w[0] for w in windows]))  # a NaN stays a NaN
        if a > _TRUE_PEAK_PAD or len(seg) - a - n > _TRUE_PEAK_PAD:
            top = max(top, float(np.abs(seg).max()))  # sides past the windows' reach
    if not top * bound > peak:
        return peak
    if top == math.inf or not windows:
        up = signal.resample_poly(seg, oversample, 1, axis=0, window=taps)
        return max(peak, float(np.abs(up[a * oversample : (a + n) * oversample]).max()))
    windows.sort(key=lambda w: -w[0])
    for loud, s, c0, c1 in windows:
        if not loud * bound > peak:
            break  # the rest are quieter still
        e = min(s + _TRUE_PEAK_SUB, a + n)
        up = signal.resample_poly(seg[c0:c1], oversample, 1, axis=0, window=taps)
        peak = max(peak, float(np.abs(up[(s - c0) * oversample : (e - c0) * oversample]).max()))
    return peak


class _InOrder:
    """Calls `fn` on each item put, in order, on a thread of its own; `put` waits while
    _METER_QUEUE items are waiting. An exception of `fn` drops the items after it and is
    raised by the next `put` or by `close`."""

    def __init__(self, fn: Callable[[np.ndarray], None], name: str):
        self._fn = fn
        self._q: queue.Queue = queue.Queue(_METER_QUEUE)
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (x := self._q.get()) is not None:
            if self._exc is None:
                try:
                    self._fn(x)
                except BaseException as exc:  # noqa: BLE001 - handed to the caller
                    self._exc = exc

    def put(self, x: np.ndarray) -> None:
        if self._exc is not None:
            raise self._exc
        self._q.put(x)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()
        if self._exc is not None:
            raise self._exc


@dataclass
class Levels:
    """What LevelMeter measured: loudness steps, true peak, clipping."""

    steps: LoudnessSteps
    true_peak_dbtp: float | None  # None: digital silence throughout
    clipping_ratio: float  # of all samples (every channel), in clipped runs
    clipping_spans: list[tuple[float, float]]
    sample_rate: int
    channels: int


class LevelMeter:
    """Loudness, true peak and clipping of a signal that arrives in blocks, measured at
    its own sample rate with the channels apart (ITU-R BS.1770-4: the channels'
    K-weighted energies add up; true peak and clipping are per sample of any channel).

    The results equal ``loudness_steps``, ``true_peak_dbtp`` and ``clipping`` over the
    whole signal, with memory of a few blocks. Use: ``start(sr, channels)`` once,
    ``push(block)`` with (frames, channels) arrays, then ``result()`` (or ``abort()`` when
    the signal will not be finished).

    Pushes shorter than _METER_MIN_BLOCK frames are held and measured together once that
    many frames are in (2026-11-19: Media Foundation hands out one AAC frame, 1,024 frames,
    at a time, and the per-block work cost more than the measuring: 3.1 s of a 5-minute
    48 kHz stereo m4a's 4.7 s ingest on the laptop). Pushes of that size or more are
    measured as they come. ``threaded`` measures on two threads of its own, loudness and
    clipping on one and the true peak on the other, each block in order, so the work runs
    beside the decoding that feeds it (reviews MED-01, MED-07); the results are the same
    bits as without."""

    def __init__(
        self,
        clip_threshold: float = 0.99,
        clip_min_run: int = 3,
        clip_merge_gap_sec: float = 0.05,
        oversample: int = 4,
        block_sec: float = TRUE_PEAK_BLOCK_SEC,
        threaded: bool = False,
    ):
        self.clip_threshold = clip_threshold
        self.clip_min_run = clip_min_run
        self.clip_merge_gap_sec = clip_merge_gap_sec
        self.oversample = oversample
        self.block_sec = block_sec
        self.threaded = threaded
        self.sr = 0
        self._workers: tuple[_InOrder, ...] = ()

    def start(self, sr: int, channels: int) -> None:
        self.sr, self.channels = int(sr), int(channels)
        self._sos = k_weighting_sos(self.sr)
        self._zi = np.zeros((self._sos.shape[0], 2, self.channels))
        self._step = max(1, round(LOUDNESS_STEP_SEC * self.sr))
        self._energy: list[np.ndarray] = []
        self._part_e, self._part_f = 0.0, 0
        self._frames = 0
        # true peak: blocks of _tp_block frames with _TRUE_PEAK_PAD frames of context
        self._tp_block = max(1, round(self.block_sec * self.sr))
        self._tp_bound = _true_peak_gain_bound(self.oversample)
        self._tp_taps = _oversampling_taps(self.oversample)
        self._tp_left = np.zeros((0, self.channels))
        self._tp_pending: list[np.ndarray] = []
        self._tp_pending_n = 0
        self._peak = 0.0
        # clipping: per channel, the start of a run still open at the end of a block
        self._open: list[int | None] = [None] * self.channels
        self._clipped = 0
        self._spans: list[list[int]] = []
        self._gap = round(self.clip_merge_gap_sec * self.sr)
        self._held: list[np.ndarray] = []
        self._held_n = 0
        self.abort()
        if self.threaded:
            try:
                self._workers = (_InOrder(self._levels, "level-meter"),
                                 _InOrder(self._peaks, "level-meter-peak"))
            except RuntimeError:  # no thread to be had: measured on the caller's
                self.abort()

    def push(self, block: np.ndarray) -> None:
        x = np.array(block, dtype=np.float64)  # a copy of its own: it may be measured later
        x = x.reshape(len(x), -1)
        if not len(x):
            return
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        if self._held_n or len(x) < _METER_MIN_BLOCK:
            self._held.append(x)
            self._held_n += len(x)
            if self._held_n < _METER_MIN_BLOCK:
                return
            x = np.concatenate(self._held)
            self._held, self._held_n = [], 0
        self._measure(x)

    def result(self) -> Levels:
        if self._held_n:
            x = np.concatenate(self._held)
            self._held, self._held_n = [], 0
            self._measure(x)
        workers, self._workers = self._workers, ()
        for w in workers:
            w.close()
        while self._tp_pending_n:
            self._true_peak(final=True)
        for c, start in enumerate(self._open):
            if start is not None:
                self._add_run(start, self._frames)
                self._open[c] = None
        energy = list(self._energy)
        frames = [np.full(sum(len(e) for e in energy), self._step, dtype=np.int64)]
        if self._part_f:
            energy.append(np.array([self._part_e]))
            frames.append(np.array([self._part_f], dtype=np.int64))
        steps = LoudnessSteps(
            np.concatenate(energy) if energy else np.zeros(0),
            np.concatenate(frames) if frames else np.zeros(0, dtype=np.int64),
            self.sr,
        )
        peak = None if self._peak <= 10.0 ** (DB_FLOOR / 20.0) else float(amp_db(self._peak))
        total = self._frames * self.channels
        spans = merge_spans([(a / self.sr, b / self.sr) for a, b in self._spans],
                            self.clip_merge_gap_sec)
        return Levels(steps, peak, self._clipped / total if total else 0.0, spans,
                      self.sr, self.channels)

    def abort(self) -> None:
        """Stop the worker threads of a signal that will not be finished."""
        workers, self._workers = self._workers, ()
        for w in workers:
            with contextlib.suppress(BaseException):
                w.close()

    # ------------------------------------------------------------------ internals

    def _measure(self, x: np.ndarray) -> None:
        if self._workers:
            for w in self._workers:
                w.put(x)
        else:
            self._levels(x)
            self._peaks(x)

    def _levels(self, x: np.ndarray) -> None:
        self._loudness(x)
        self._clipping(x)
        self._frames += len(x)

    def _peaks(self, x: np.ndarray) -> None:
        self._tp_pending.append(x)
        self._tp_pending_n += len(x)
        while self._tp_pending_n >= self._tp_block + _TRUE_PEAK_PAD:
            self._true_peak(final=False)

    def _loudness(self, x: np.ndarray) -> None:
        xk, self._zi = signal.sosfilt(self._sos, x, axis=0, zi=self._zi)
        e = np.square(xk).sum(axis=1)
        need = self._step - self._part_f
        if len(e) < need:
            self._part_e += float(e.sum())
            self._part_f += len(e)
            return
        first = self._part_e + float(e[:need].sum())
        energy, frames = _frames_to_steps(e[need:], self._step)
        if len(frames) and frames[-1] < self._step:
            self._part_e, self._part_f = float(energy[-1]), int(frames[-1])
            energy = energy[:-1]
        else:
            self._part_e, self._part_f = 0.0, 0
        self._energy.append(np.concatenate([[first], energy]))

    def _true_peak(self, final: bool) -> None:
        # the left context and the pending frames in one copy: the block with its context
        # (left, own, right) is a view of it
        a = len(self._tp_left)
        frames = np.concatenate([self._tp_left, *self._tp_pending])
        n_own = self._tp_pending_n if final else min(self._tp_block, self._tp_pending_n - _TRUE_PEAK_PAD)
        end = a + n_own
        self._peak = _oversampled_peak(frames[: end + _TRUE_PEAK_PAD], a, n_own, self.oversample,
                                       self._tp_taps, self._tp_bound, self._peak)
        self._tp_left = frames[max(0, end - _TRUE_PEAK_PAD) : end].copy()
        rest = frames[end:]
        self._tp_pending = [rest] if len(rest) else []
        self._tp_pending_n = len(rest)

    def _clipping(self, x: np.ndarray) -> None:
        base, n = self._frames, len(x)
        hot = np.abs(x) >= self.clip_threshold
        for c in range(self.channels):
            runs = bool_runs(hot[:, c])
            start = self._open[c]
            if start is not None:
                self._open[c] = None
                if runs and runs[0][0] == 0:
                    runs[0] = (start - base, runs[0][1])
                else:
                    self._add_run(start, base)
            if runs and runs[-1][1] == n:
                self._open[c] = base + runs[-1][0]
                runs = runs[:-1]
            for a, b in runs:
                self._add_run(base + a, base + b)

    def _add_run(self, a: int, b: int) -> None:
        if b - a < self.clip_min_run:
            return
        self._clipped += b - a
        last = self._spans[-1] if self._spans else None
        if last is not None and a - last[1] < self._gap and b - last[0] > -self._gap:
            last[0], last[1] = min(last[0], a), max(last[1], b)
        else:
            self._spans.append([a, b])


def measure_levels(x: np.ndarray, sr: int) -> Levels:
    """LevelMeter over a whole signal (1-D mono or (frames, channels))."""
    x = np.asarray(x)
    x = x.reshape(len(x), -1)
    meter = LevelMeter()
    meter.start(sr, x.shape[1])
    for a in range(0, len(x), _BLOCK_SAMPLES):
        meter.push(x[a : a + _BLOCK_SAMPLES])
    return meter.result()


# --------------------------------------------------------------------------- noise floor


@dataclass
class NoiseFloor:
    floor_db: float | None = None  # None: no usable frames
    is_upper_bound: bool | None = None  # True: estimated from inside speech
    digital_silence_ratio: float | None = None  # of the non-speech frames; None without any


def noise_floor(
    level_db: np.ndarray,
    speech_mask: np.ndarray,
    hop_sec: float,
    *,
    min_background_sec: float = NOISE_MIN_BACKGROUND_SEC,
) -> NoiseFloor:
    """Background (noise) level of a recording in dBFS, from a frame level track
    (``ac_level_db_track``) and a speech mask on the same frames.

    - background frames: outside ``speech_mask`` and not digital silence (exact zeros
      from a noise gate, an edit or padding say nothing about the noise).
    - at least ``min_background_sec`` of background: floor = their 10th percentile,
      ``is_upper_bound`` False.
    - otherwise (gated or edited audio, or speech everywhere): floor = the 5th
      percentile of the non-silent speech frames, ``is_upper_bound`` True. Speech
      troughs sit on top of the background, so the true floor is at most this.
    - neither available: ``floor_db`` None.
    ``digital_silence_ratio`` = share of the non-speech frames that are digital silence.
    """
    level_db = np.asarray(level_db, dtype=np.float64)
    speech = np.asarray(speech_mask, dtype=bool)
    silent = is_digital_silence(level_db)
    non_speech = ~speech
    ratio = float(silent[non_speech].mean()) if non_speech.any() else None
    background = level_db[non_speech & ~silent]
    if len(background) * hop_sec >= min_background_sec:
        return NoiseFloor(float(np.percentile(background, NOISE_PERCENTILE)), False, ratio)
    live_speech = level_db[speech & ~silent]
    if len(live_speech) >= NOISE_MIN_SPEECH_FRAMES:
        floor = float(np.percentile(live_speech, NOISE_IN_SPEECH_PERCENTILE))
        return NoiseFloor(floor, True, ratio)
    return NoiseFloor(None, None, ratio)


# --------------------------------------------------------------------------- syllable nuclei


def nuclei_threshold_db(
    intensity_db: np.ndarray, silence_db: float = NUCLEI_SILENCE_DB
) -> float | None:
    """de Jong & Wempe (2009) intensity threshold for syllable nuclei: the 99th
    percentile of the (non digitally silent) intensity plus ``silence_db`` (-25 dB),
    but not below the track's minimum. None for an empty / silent track."""
    v = np.asarray(intensity_db, dtype=np.float64)
    v = v[np.isfinite(v) & ~is_digital_silence(v)]
    if len(v) == 0:
        return None
    return float(max(np.percentile(v, 99) + silence_db, v.min()))


def syllable_nuclei_frames(
    intensity_db: np.ndarray,
    voiced: np.ndarray,
    hop_sec: float,
    min_dip_db: float = 2.0,
    min_height_db: float | np.ndarray | None = None,
    min_distance_sec: float = 0.06,
) -> np.ndarray:
    """Frame indices of acoustic syllable nuclei after de Jong & Wempe (2009).

    A nucleus is an intensity peak that (a) is at or above the threshold, (b) is
    preceded *and* followed by a dip of at least ``min_dip_db`` before the next higher
    peak (= topographic prominence), and (c) is voiced at the peak.
    ``min_distance_sec`` suppresses double peaks faster than any plausible syllable rate.

    Threshold: ``min_height_db`` if given (one level, or one per frame so that each
    speaker can be held to their own), else ``nuclei_threshold_db(intensity_db)``.
    """
    intensity_db = np.asarray(intensity_db, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    if len(intensity_db) < 3:
        return np.zeros(0, dtype=int)
    if min_height_db is None:
        min_height_db = nuclei_threshold_db(intensity_db)
        if min_height_db is None:
            return np.zeros(0, dtype=int)
    distance = max(1, round(min_distance_sec / hop_sec))
    peaks, _ = signal.find_peaks(
        intensity_db, height=min_height_db, prominence=min_dip_db, distance=distance
    )
    return peaks[voiced[peaks]]


def syllable_nuclei(
    intensity_db: np.ndarray,
    voiced: np.ndarray,
    hop_sec: float,
    min_dip_db: float = 2.0,
    min_height_db: float | np.ndarray | None = None,
    min_distance_sec: float = 0.06,
) -> np.ndarray:
    """Nucleus times in seconds (frame centres) for a track whose frames are exactly
    ``hop_sec`` apart; see ``syllable_nuclei_frames``."""
    return (
        syllable_nuclei_frames(
            intensity_db, voiced, hop_sec, min_dip_db, min_height_db, min_distance_sec
        )
        * hop_sec
    )


# --------------------------------------------------------------------------- robust statistics


def ema_time_aware(
    values: np.ndarray | list[float],
    times_sec: np.ndarray | list[float],
    tau_sec: float,
    seed: float | None = None,
) -> np.ndarray:
    """Exponential moving average of the *past* with a wall-clock time constant
    (Eckner's "last value" EMA for unevenly spaced series).

    ``ema_i = ema_(i-1) + a_i * (x_(i-1) - ema_(i-1))`` with
    ``a_i = 1 - exp(-(t_i - t_(i-1)) / tau_sec)``: each value is taken to hold until
    the next sample, so the average covers about the last ``tau_sec`` seconds however
    irregularly the samples come (a speaker's voiced frames, with long gaps between
    turns). A value enters with the weight of the time it held: a frame followed by a
    10 ms step barely moves it, the last frame before a long gap moves it a lot.
    ``ema_i`` excludes ``x_i`` itself, so ``x_i - ema_i`` reads "changed vs. the
    last tau seconds". Starts from ``seed`` (e.g. the series' median, so the first
    samples are not compared with themselves) or, without one, from the first value.
    NaN samples are skipped.
    """
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(times_sec, dtype=np.float64)
    out = np.empty_like(v)
    if len(v) == 0:
        return out
    acc = float(seed) if seed is not None and np.isfinite(seed) else float(v[0])
    gain = 1.0 - np.exp(-np.maximum(np.diff(t, prepend=t[0]), 0.0) / tau_sec)
    prev = np.nan
    for i, x in enumerate(v):
        if np.isfinite(prev):
            acc += gain[i] * (prev - acc)
        out[i] = acc
        if np.isfinite(x):
            prev = x
    return out


def median_mad(values: np.ndarray) -> tuple[float, float]:
    """Median and median absolute deviation, ignoring NaN. Returns (nan, nan) if empty."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    med = float(np.median(v))
    return med, float(np.median(np.abs(v - med)))


def robust_z(
    x: np.ndarray | float, median: float, mad: float, mad_floor: float = 0.0
) -> np.ndarray | float:
    """Robust z-score ``(x - median) / (1.4826 * MAD)``. 1.4826 scales the MAD to the
    standard deviation of a normal distribution. ``mad_floor`` guards against a
    near-constant track blowing z up; NaN when the scale is not positive."""
    scale = 1.4826 * max(float(mad) if np.isfinite(mad) else 0.0, mad_floor)
    x_arr = np.asarray(x, dtype=np.float64)
    if scale <= 0:
        out = np.full_like(x_arr, np.nan)
    else:
        out = (x_arr - median) / scale
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------------- spectral


_PSD_WINDOWS: dict[tuple[int, float], np.ndarray] = {}


def _psd_window(nperseg: int, sr: float) -> np.ndarray:
    """The Hann window scipy.signal.welch multiplies each segment by, already scaled to
    a power spectral density (scipy's ShortTimeFFT with scale_to='psd'), cached."""
    key = (nperseg, float(sr))
    win = _PSD_WINDOWS.get(key)
    if win is None:
        sft = signal.ShortTimeFFT(signal.get_window("hann", nperseg), nperseg - nperseg // 2, sr,
                                  fft_mode="onesided", mfft=nperseg, scale_to="psd",
                                  phase_shift=None)
        win = _PSD_WINDOWS[key] = np.asarray(sft.win, dtype=np.float64)
    return win


def _welch_block_mean(
    xb: np.ndarray, sr: int, nperseg: int, k: int, bins: slice | None = None
) -> np.ndarray:
    """``scipy.signal.welch(xb, fs=sr, nperseg=nperseg)[1]`` for a block holding exactly
    ``k`` segments, in whole-array steps: scipy (1.18) runs the same steps one segment at
    a time in Python (mean removed, psd-scaled window, rfft, |X|^2, all bins but DC and
    Nyquist doubled, mean over segments). Differs from it in the last bit only, where the
    FFT library vectorises over several segments. ``bins``: only those (_welch_bins)."""
    from scipy import fft as sfft

    step = nperseg - nperseg // 2
    frames = np.lib.stride_tricks.sliding_window_view(xb, nperseg)[::step][:k]
    if bins is not None:
        return _welch_bins(frames, sr, nperseg, bins)
    fr = frames - frames.mean(axis=-1, keepdims=True)
    spec = sfft.rfft(fr * _psd_window(nperseg, sr), n=nperseg, axis=-1)
    p = spec.real**2 + spec.imag**2
    p[:, 1 : -1 if nperseg % 2 == 0 else None] *= 2
    return np.ascontiguousarray(p.T).mean(axis=-1)  # scipy averages a (freq, segment) array


_WELCH_FFT_VALUES = 1 << 21  # samples per FFT batch of _welch_bins (64000-point: 32 rows)


def _welch_bins(frames: np.ndarray, sr: int, nperseg: int, bins: slice) -> np.ndarray:
    """_welch_block_mean of the segments ``frames`` for the bins ``bins`` only (review
    DSP-01: hum reads 35-75 Hz, 161 of 32001 bins of a 64000-point PSD). |X|^2, the
    doubling and the mean over segments for those bins alone, the same operations per bin;
    the FFTs in batches of a multiple of 8 rows, so a few MB at a time instead of several
    131 MB arrays (a row's FFT and window product are the same in any batch: rows are
    taken in vector-width groups from the first)."""
    from scipy import fft as sfft

    k = len(frames)
    n_bins = nperseg // 2 + 1
    lo, hi, _ = bins.indices(n_bins)
    hi = max(lo, hi)
    win = _psd_window(nperseg, sr)
    p = np.empty((k, hi - lo))
    m = max(8, _WELCH_FFT_VALUES // nperseg // 8 * 8)
    for a in range(0, k, m):
        fr = frames[a : a + m]
        fr = fr - fr.mean(axis=-1, keepdims=True)
        spec = sfft.rfft(fr * win, n=nperseg, axis=-1)[:, lo:hi]
        p[a : a + m] = spec.real**2 + spec.imag**2
    d0, d1 = max(lo, 1), min(hi, n_bins - 1 if nperseg % 2 == 0 else n_bins)
    if d1 > d0:  # all bins but DC and Nyquist
        p[:, d0 - lo : d1 - lo] *= 2
    return np.ascontiguousarray(p.T).mean(axis=-1)


def _welch_sum(
    x: np.ndarray, sr: int, nperseg: int, bins: slice | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sum of the Welch segment periodograms of ``x`` (scipy.signal.welch defaults:
    Hann window, 50 % overlap, per-segment mean removed), computed a few hundred
    segments at a time. Returns ``(freqs, sum, n_segments)``; 0 segments when ``x`` is
    shorter than ``nperseg``. ``bins``: only those frequency bins (the same values)."""
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    if bins is not None:
        freqs = freqs[bins]
    total = np.zeros(len(freqs))
    if len(x) < nperseg:
        return freqs, total, 0
    step = nperseg - nperseg // 2
    n_seg = 1 + (len(x) - nperseg) // step
    for s0 in range(0, n_seg, _WELCH_BLOCK_SEGMENTS):
        k = min(_WELCH_BLOCK_SEGMENTS, n_seg - s0)
        a = s0 * step
        total += _welch_block_mean(x[a : a + (k - 1) * step + nperseg], sr, nperseg, k, bins) * k
    return freqs, total, n_seg


def welch_psd(
    x: np.ndarray, sr: int, nperseg: int = WELCH_NPERSEG,
    f_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Long-term power spectral density (Welch), equal to
    ``scipy.signal.welch(x, fs=sr, nperseg=min(nperseg, len(x)))`` but in blocks.
    Empty arrays for fewer than 8 samples. ``f_range`` (lo, hi) Hz: only the bins with
    lo <= f <= hi, each the same value as in the whole PSD."""
    x = np.asarray(x, dtype=np.float64).ravel()
    nperseg = int(min(nperseg, len(x)))
    if nperseg < 8:
        return np.zeros(0), np.zeros(0)
    bins = None
    if f_range is not None:
        sel = np.flatnonzero((np.fft.rfftfreq(nperseg, 1.0 / sr) >= f_range[0])
                             & (np.fft.rfftfreq(nperseg, 1.0 / sr) <= f_range[1]))
        bins = slice(int(sel[0]), int(sel[-1]) + 1) if len(sel) else slice(0, 0)
    f, total, n = _welch_sum(x, sr, nperseg, bins)
    return f, total / n


def welch_psd_pieces(
    pieces: list[np.ndarray], sr: int, nperseg: int = WELCH_NPERSEG
) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean Welch PSD over separate stretches of audio (each analysed on its own, so no
    segment straddles a junction); stretches shorter than ``nperseg`` are skipped.
    Returns ``(freqs, psd, n_segments)``; the PSD is all zeros when ``n_segments`` is 0."""
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    total = np.zeros(len(freqs))
    count = 0
    for piece in pieces:
        _, s, n = _welch_sum(np.asarray(piece, dtype=np.float64).ravel(), sr, nperseg)
        total += s
        count += n
    return freqs, (total / count if count else total), count


def spectral_rolloff_hz(f: np.ndarray, p: np.ndarray, fraction: float = 0.99) -> float | None:
    """Frequency below which ``fraction`` of the PSD's energy lies (spectral roll-off).
    It follows the spectral tilt and the noise level, so it is not a bandwidth."""
    if len(p) == 0 or p.sum() <= 0:
        return None
    cum = np.cumsum(p) / p.sum()
    return float(f[min(int(np.searchsorted(cum, fraction)), len(f) - 1)])


def _octave_smooth_db(f: np.ndarray, p: np.ndarray, width_octaves: float) -> np.ndarray:
    """dB of the mean PSD over ``[f / 2^(w/2), f * 2^(w/2)]`` around every bin."""
    cs = np.concatenate([[0.0], np.cumsum(p)])
    half = 2.0 ** (width_octaves / 2.0)
    lo = np.searchsorted(f, f / half, side="left")
    hi = np.maximum(np.searchsorted(f, f * half, side="right"), lo + 1)
    return db((cs[hi] - cs[lo]) / (hi - lo))


def codec_cliff_hz(
    f: np.ndarray,
    p: np.ndarray,
    drop_db: float = CODEC_CLIFF_DB,
    min_hz: float = CODEC_CLIFF_MIN_HZ,
    range_db: float = BANDWIDTH_RANGE_DB,
) -> float | None:
    """Upper edge of a codec / channel low-pass: the lowest frequency >= ``min_hz``
    where the PSD (1/12-octave smoothed) falls by more than ``drop_db`` within one
    third of an octave while still inside ``range_db`` of its peak. Reported is the
    point inside that third of an octave where the level is first ``drop_db / 2``
    below its start. None without such a cliff (speech's own roll-off is far gentler)."""
    if len(p) < 4:
        return None
    lc = _octave_smooth_db(f, p, 1.0 / 12.0)
    j = np.minimum(np.searchsorted(f, f * 2.0**THIRD_OCTAVE), len(f) - 1)
    hit = (f >= min_hz) & (f * 2.0**THIRD_OCTAVE <= f[-1]) & (lc >= lc.max() - range_db)
    hit &= lc - lc[j] > drop_db
    if not hit.any():
        return None
    i = int(np.flatnonzero(hit)[0])
    below = np.flatnonzero(lc[i : j[i] + 1] < lc[i] - drop_db / 2.0)
    return float(f[i + int(below[0])]) if len(below) else float(f[j[i]])


def effective_bandwidth_hz(
    f: np.ndarray,
    p_speech: np.ndarray,
    p_noise: np.ndarray | None = None,
    *,
    snr_db: float = BANDWIDTH_SNR_DB,
    range_db: float = BANDWIDTH_RANGE_DB,
    min_hz: float = BANDWIDTH_MIN_HZ,
) -> float | None:
    """Highest frequency the speech clearly carries.

    On 1/3-octave smoothed long-term spectra: the highest frequency >= ``min_hz`` where
    the speech PSD (speech frames) is (a) at least ``snr_db`` (10 dB) above the noise
    PSD (non-speech frames) and (b) within ``range_db`` (50 dB) of its own peak, and
    (c) below any codec cliff (``codec_cliff_hz``). Without a noise PSD (too little
    background) only (b) and (c) apply. Unlike a roll-off, it does not move with the
    speech's spectral tilt, and broadband noise narrows it instead of widening it.
    None when no frequency qualifies.
    """
    if len(p_speech) < 4 or p_speech.sum() <= 0:
        return None
    ls = _octave_smooth_db(f, p_speech, THIRD_OCTAVE)
    band = f >= min_hz
    if not band.any():
        return None
    ok = band & (ls >= ls[band].max() - range_db)
    if p_noise is not None:
        ok &= ls - _octave_smooth_db(f, p_noise, THIRD_OCTAVE) >= snr_db
    cliff = codec_cliff_hz(f, p_speech, range_db=range_db)
    if cliff is not None:
        ok &= f <= cliff
    return float(f[np.flatnonzero(ok)[-1]]) if ok.any() else None


def spectral_tilt_db_per_octave(
    f: np.ndarray, p: np.ndarray, fmin_hz: float = 100.0, fmax_hz: float = 4000.0
) -> float | None:
    """Slope of a long-term power spectrum ``(f, p)`` in dB/octave between fmin and fmax
    (least-squares fit of dB against log2 frequency)."""
    m = (f >= fmin_hz) & (f <= fmax_hz) & (p > 0)
    if m.sum() < 4:
        return None
    slope, _ = np.polyfit(np.log2(f[m]), 10.0 * np.log10(p[m]), 1)
    return float(slope)


def _peak_excess_db(f: np.ndarray, pdb: np.ndarray, fc: float) -> float:
    """How far the PSD (dB) peaks within +-1 Hz of ``fc`` above the median of its
    +-(3..15) Hz neighbourhood; -inf when the resolution cannot tell."""
    core = (f >= fc - 1.0) & (f <= fc + 1.0)
    ring = (np.abs(f - fc) >= 3.0) & (np.abs(f - fc) <= 15.0)
    if not core.any() or not ring.any():
        return -np.inf
    return float(pdb[core].max() - np.median(pdb[ring]))


def hum_frequency_hz(
    x: np.ndarray,
    sr: int,
    candidates: tuple[float, ...] = (50.0, 60.0),
    min_prominence_db: float = 20.0,
) -> float | None:
    """Mains hum: a narrow PSD peak at 50 or 60 Hz standing >= ``min_prominence_db``
    above the median of its +-(3..15) Hz neighbourhood. Returns the candidate with the
    largest excess, or None."""
    x = np.asarray(x, dtype=np.float64)
    if min(len(x), 4 * sr) < sr:  # need >= 1 s for any meaningful low-frequency resolution
        return None
    # ~0.25 Hz resolution; only the bins _peak_excess_db reads (+-15 Hz), and a margin
    f, p = welch_psd(x, sr, nperseg=4 * sr,
                     f_range=(min(candidates) - 16.0, max(candidates) + 16.0))
    pdb = db(p)
    excess = {fc: _peak_excess_db(f, pdb, fc) for fc in candidates}
    best = max(excess, key=excess.get, default=None)
    return best if best is not None and excess[best] >= min_prominence_db else None


# --------------------------------------------------------------------------- runs / spans


def bool_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index runs ``[start, end)`` where ``mask`` is True."""
    m = np.asarray(mask, dtype=bool)
    if len(m) == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_spans(spans: list[tuple[float, float]], max_gap_sec: float) -> list[tuple[float, float]]:
    """Merge time spans whose gap is < ``max_gap_sec``; input need not be sorted."""
    if not spans:
        return []
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] < max_gap_sec:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def clipping(
    x: np.ndarray, sr: int, threshold: float = 0.99, min_run: int = 3, merge_gap_sec: float = 0.05
) -> tuple[float, list[tuple[float, float]]]:
    """Clipped-sample ratio and clipped spans: ``|x| >= threshold`` for at least
    ``min_run`` consecutive samples; spans closer than ``merge_gap_sec`` are merged."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return 0.0, []
    runs = [(a, b) for a, b in bool_runs(np.abs(x) >= threshold) if b - a >= min_run]
    clipped = sum(b - a for a, b in runs)
    spans = merge_spans([(a / sr, b / sr) for a, b in runs], merge_gap_sec)
    return clipped / len(x), spans


def mask_from_spans(spans: list[tuple[float, float]], times: np.ndarray) -> np.ndarray:
    """Boolean frame mask: True where the frame centre ``times[i]`` lies inside any
    closed span ``[start, end]``. Indexes by the actual (sorted) frame times, so it
    stays exact whatever the hop rounds to."""
    times = np.asarray(times, dtype=np.float64)
    m = np.zeros(len(times), dtype=bool)
    for s, e in spans:
        a = int(np.searchsorted(times, s, side="left"))
        b = int(np.searchsorted(times, e, side="right"))
        if b > a:
            m[a:b] = True
    return m
