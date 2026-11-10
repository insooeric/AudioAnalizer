"""Overlapped speech split into its speakers without a trained separation model.

Each speaker's voice is learned from this recording: a non-negative matrix factorisation
(NMF) of the magnitude spectrogram of the speech the speaker holds alone gives a
dictionary of spectral shapes (their harmonics, formants, timbre). An overlapped stretch is
then explained as a non-negative mix of the overlapping speakers' dictionaries (plus a
dictionary of the room's background, from the pauses), and each speaker's share of every
time-frequency cell becomes a soft (Wiener) mask on the mixture. The masked spectrogram,
with the mixture's phase, is that speaker's audio.

With ``pitch``, each voice's fundamental is tracked through the overlap as well: a
harmonic-sum salience over a quarter-tone f0 grid, two tracks assigned by each speaker's
pitch range (learned from their solo speech) and continuity, the first voice's harmonics
cancelled before the second is searched. A comb on each track's harmonics then weights that
speaker's NMF estimate before the masks are formed.

Everything is numpy / scipy: short-time Fourier transform, KL-divergence NMF with
multiplicative updates (Lee & Seung), Wiener masks.

Not used by the analyzer yet: bench/sep_synth.py and bench/sep_meeting.py measure it.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

N_FFT = 1024  # 64 ms at 16 kHz: resolves the harmonics of a low voice (~16 Hz bins)
HOP = 256
_EPS = 1e-10
# Mixture frames kept on each side of a separated stretch, so the window edges settle on
# real (separated) audio rather than on zeros.
_CONTEXT_FRAMES = 4


@dataclass(frozen=True)
class SeparationConfig:
    atoms: int = 40  # spectral shapes per speaker
    noise_atoms: int = 8
    learn_iters: int = 150
    separate_iters: int = 120
    max_train_sec: float = 90.0  # solo speech per speaker used to learn the dictionary
    min_train_sec: float = 4.0  # a speaker with less solo speech is not separated
    mask_power: float = 2.0  # Wiener mask exponent on the speakers' estimated magnitudes
    pitch: bool = False  # sharpen the estimates onto each voice's harmonics (f0 tracks)
    # frames on each side stacked with every frame: an atom is then a short spectral
    # movement (2 * context + 1 frames), not a single spectrum
    context: int = 0


def stft(x: np.ndarray) -> np.ndarray:
    """Complex STFT, shape (N_FFT // 2 + 1, frames); Hann window, hop HOP."""
    from scipy.signal import stft as _stft

    _, _, z = _stft(x, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann")
    return z


def istft(z: np.ndarray, length: int) -> np.ndarray:
    from scipy.signal import istft as _istft

    _, x = _istft(z, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann")
    x = np.asarray(x, dtype=np.float32)
    if len(x) < length:
        x = np.pad(x, (0, length - len(x)))
    return x[:length]


def frame_of(t_sec: float, sr: int) -> int:
    """The STFT frame centred nearest to time `t_sec` (scipy pads half a window)."""
    return max(0, round(t_sec * sr / HOP))


def _kl_nmf(
    v: np.ndarray, w: np.ndarray, h: np.ndarray, iters: int, *, update_w: bool,
    fixed_cols: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """KL-divergence NMF v ~ w @ h by multiplicative updates. With update_w, the first
    `fixed_cols` columns of w stay as given (learned elsewhere).

    No L1 penalty on h: with unit-L1 columns of w, a uniform one only rescales the KL
    optimum (h / (1 + lambda)), and the masks, being ratios, would not change."""
    ones = np.ones_like(v)
    for _ in range(iters):
        wh = w @ h + _EPS
        h *= (w.T @ (v / wh)) / (w.T @ ones + _EPS)
        if update_w:
            wh = w @ h + _EPS
            upd = ((v / wh) @ h.T) / (ones @ h.T + _EPS)
            if fixed_cols:
                upd[:, :fixed_cols] = 1.0
            w *= upd
            norm = w.sum(axis=0, keepdims=True) + _EPS
            if fixed_cols:
                norm[:, :fixed_cols] = 1.0
            w /= norm
            h *= norm.T
    return w, h


def stack_frames(mag: np.ndarray, idx: np.ndarray, context: int) -> np.ndarray:
    """Columns `idx` of `mag` (F x T), each with its `context` neighbours on either side
    below it ((2 * context + 1) * F rows; neighbours past the edges repeat the edge)."""
    if context == 0:
        return mag[:, idx]
    last = mag.shape[1] - 1
    return np.concatenate([mag[:, np.clip(idx + j, 0, last)] for j in range(-context, context + 1)],
                          axis=0)


def learn_dictionary(mag: np.ndarray, atoms: int, iters: int, seed: int = 0) -> np.ndarray:
    """Spectral shapes (columns, unit L1 norm) of a magnitude spectrogram (F x T)."""
    rng = np.random.default_rng(seed)
    f, t = mag.shape
    w = rng.random((f, atoms)) + 0.1
    w /= w.sum(axis=0, keepdims=True)
    h = rng.random((atoms, t)) * (mag.mean() + _EPS)
    w, _ = _kl_nmf(mag.astype(np.float64), w, h, iters, update_w=True)
    return w


def separate_spectrogram(
    z: np.ndarray, dictionaries: Sequence[np.ndarray], noise: np.ndarray | None,
    cfg: SeparationConfig, seed: int = 0, combs: Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Each dictionary's masked share of the complex spectrogram `z` (same shape).
    `combs` (one F x T weight per dictionary, from `harmonic_combs`) sharpen the speakers'
    estimates onto their own harmonics before the masks are formed."""
    rng = np.random.default_rng(seed)
    f = z.shape[0]
    c = cfg.context
    v = stack_frames(np.abs(z).astype(np.float64), np.arange(z.shape[1]), c)
    blocks = list(dictionaries) + ([noise] if noise is not None else [])
    w = np.concatenate(blocks, axis=1)
    h = rng.random((w.shape[1], v.shape[1])) * (v.mean() + _EPS)
    _, h = _kl_nmf(v, w, h, cfg.separate_iters, update_w=False)
    parts, k = [], 0
    for d in blocks:
        parts.append(d[c * f : (c + 1) * f] @ h[k : k + d.shape[1]])  # the centre frame
        k += d.shape[1]
    if combs is not None:
        parts = [p * c for p, c in zip(parts, combs, strict=False)] + parts[len(combs):]
    powered = [p**cfg.mask_power for p in parts]
    total = sum(powered) + _EPS
    return [z * (p / total) for p in powered[: len(dictionaries)]]


# ------------------------------------------------------------------- pitch (harmonics)

F0_GRID = 60.0 * 2.0 ** (np.arange(0, 68) / 24.0)  # 60 - 425 Hz in quarter tones
HARMONIC_MAX_HZ = 4000.0  # above this the harmonics blur; the NMF estimate decides
_VOICING_RATIO = 1.8  # salience peak / mean over the grid for a voiced frame
_COMB_FLOOR = 0.25  # an inter-harmonic cell keeps this share of a voiced speaker's estimate


def _harmonic_matrix(sr: int, n_bins: int) -> np.ndarray:
    """Weights (len(F0_GRID) x n_bins): the decaying harmonic sum of a magnitude
    spectrum for every f0 candidate, harmonics read by linear interpolation."""
    df = sr / N_FFT
    a = np.zeros((len(F0_GRID), n_bins))
    for g, f0 in enumerate(F0_GRID):
        for h in range(1, int(HARMONIC_MAX_HZ // f0) + 1):
            pos = h * f0 / df
            lo = int(pos)
            if lo + 1 >= n_bins:
                break
            frac = pos - lo
            wgt = 0.85 ** (h - 1)
            a[g, lo] += wgt * (1 - frac)
            a[g, lo + 1] += wgt * frac
    return a / a.sum(axis=1, keepdims=True)


def salience(mag: np.ndarray, sr: int) -> np.ndarray:
    """Harmonic-sum salience (grid x frames) of a magnitude spectrogram."""
    return _harmonic_matrix(sr, mag.shape[0]) @ np.sqrt(mag)


@dataclass(frozen=True)
class PitchPrior:
    """A speaker's voiced f0 distribution, in log2 Hz."""

    mean: float
    std: float

    def loglik(self, f0: np.ndarray | float) -> np.ndarray:
        return -0.5 * ((np.log2(f0) - self.mean) / self.std) ** 2


def pitch_prior(mag: np.ndarray, sr: int) -> PitchPrior | None:
    """From a speaker's solo spectrogram: the f0 of the voiced frames (salience peak)."""
    s = salience(mag, sr)
    voiced = s.max(axis=0) > _VOICING_RATIO * (s.mean(axis=0) + _EPS)
    if voiced.sum() < 50:
        return None
    lf = np.log2(F0_GRID[s[:, voiced].argmax(axis=0)])
    q1, q2, q3 = np.percentile(lf, [25, 50, 75])
    return PitchPrior(mean=float(q2), std=max(0.12, float(q3 - q1) / 1.35))


def comb(f0: np.ndarray, n_bins: int, sr: int) -> np.ndarray:
    """F x T weights in [floor, 1]: near a harmonic of the frame's f0 -> 1, between
    harmonics -> _COMB_FLOOR; unvoiced frames (NaN) and bins above HARMONIC_MAX_HZ -> 1."""
    freqs = np.arange(n_bins) * sr / N_FFT
    out = np.ones((n_bins, len(f0)))
    for t, f in enumerate(f0):
        if not np.isfinite(f):
            continue
        h = np.round(freqs / f)
        dist = np.abs(freqs - h * f)
        bw = 0.35 * (sr / N_FFT) + 0.01 * h * f  # wider at high harmonics (jitter)
        g = np.exp(-0.5 * (dist / bw) ** 2)
        g[h < 1] = 0.0
        w = _COMB_FLOOR + (1 - _COMB_FLOOR) * g
        w[freqs > HARMONIC_MAX_HZ] = 1.0
        out[:, t] = w
    return out


def two_pitch_tracks(mag: np.ndarray, sr: int, priors: Sequence[PitchPrior]) -> list[np.ndarray]:
    """One f0 track per speaker (NaN where that voice is not found) for a two-voice
    spectrogram: the most salient f0 goes to the speaker whose pitch range and previous
    frame fit it best; its harmonics are cancelled and the other speaker's f0 is searched
    in their own range."""
    a = _harmonic_matrix(sr, mag.shape[0])
    root = np.sqrt(mag)
    s = a @ root
    n = mag.shape[1]
    tracks = [np.full(n, np.nan) for _ in priors]
    prev: list[float | None] = [None] * len(priors)
    for t in range(n):
        col = s[:, t]
        if col.max() <= _VOICING_RATIO * (col.mean() + _EPS):
            prev = [None] * len(priors)
            continue
        g1 = int(col.argmax())
        f1 = F0_GRID[g1]
        score = [p.loglik(f1) - (4.0 * abs(np.log2(f1) - np.log2(q)) if q else 0.0)
                 for p, q in zip(priors, prev, strict=True)]
        first = int(np.argmax(score))
        tracks[first][t] = f1
        other = 1 - first if len(priors) == 2 else None
        if other is None:
            continue
        resid = root[:, t] * (1.0 - (comb(np.array([f1]), mag.shape[0], sr)[:, 0] - _COMB_FLOOR)
                              / (1 - _COMB_FLOOR))
        s2 = a @ resid
        pr = priors[other]
        ok = (np.abs(np.log2(F0_GRID) - pr.mean) < 2.5 * pr.std) & \
             (np.abs(np.log2(F0_GRID) - np.log2(f1)) > 1 / 12)
        if ok.any():
            masked = np.where(ok, s2, -np.inf)
            g2 = int(masked.argmax())
            if s2[g2] > _VOICING_RATIO * 0.75 * (s2.mean() + _EPS):
                tracks[other][t] = F0_GRID[g2]
        prev = [None if not np.isfinite(tr[t]) else float(tr[t]) for tr in tracks]
    return [_median_nan(tr, 5) for tr in tracks]


def _median_nan(x: np.ndarray, width: int) -> np.ndarray:
    out = x.copy()
    half = width // 2
    for t in range(len(x)):
        if not np.isfinite(x[t]):
            continue
        win = x[max(0, t - half): t + half + 1]
        win = win[np.isfinite(win)]
        out[t] = 2.0 ** np.median(np.log2(win))
    return out


def _frames_mask(spans: Sequence[tuple[float, float]], n_frames: int, sr: int,
                 margin_sec: float = 0.05) -> np.ndarray:
    m = np.zeros(n_frames, dtype=bool)
    for s, e in spans:
        a, b = frame_of(s + margin_sec, sr), frame_of(e - margin_sec, sr)
        if b > a:
            m[a:min(b, n_frames)] = True
    return m


def solo_spans(
    segments: Sequence[tuple[float, float, str]], speaker: str
) -> list[tuple[float, float]]:
    """The stretches where `speaker` is active and nobody else is."""
    own = sorted((s, e) for s, e, spk in segments if spk == speaker)
    others = sorted((s, e) for s, e, spk in segments if spk != speaker)
    out = []
    for s, e in own:
        cuts = [(max(s, a), min(e, b)) for a, b in others if a < e and b > s]
        t = s
        for a, b in sorted(cuts):
            if a > t:
                out.append((t, a))
            t = max(t, b)
        if t < e:
            out.append((t, e))
    return [(s, e) for s, e in out if e - s > 0.15]


def overlap_spans(
    segments: Sequence[tuple[float, float, str]], min_sec: float = 0.2
) -> list[tuple[float, float, tuple[str, ...]]]:
    """Stretches where two or more speakers are active: (start, end, speakers)."""
    edges = sorted({t for s, e, _ in segments for t in (s, e)})
    out: list[tuple[float, float, tuple[str, ...]]] = []
    for a, b in itertools.pairwise(edges):
        mid = (a + b) / 2
        active = tuple(sorted({spk for s, e, spk in segments if s <= mid < e}))
        if len(active) >= 2:
            if out and out[-1][2] == active and abs(out[-1][1] - a) < 1e-9:
                out[-1] = (out[-1][0], b, active)
            else:
                out.append((a, b, active))
    return [o for o in out if o[1] - o[0] >= min_sec]


class Separator:
    """Speaker dictionaries learned once per recording, then any stretch separated."""

    def __init__(self, audio: np.ndarray, sr: int, segments: Sequence[tuple[float, float, str]],
                 speech: Sequence[tuple[float, float]] | None = None,
                 cfg: SeparationConfig | None = None):
        self.audio, self.sr, self.cfg = audio, sr, cfg or SeparationConfig()
        self.z = stft(audio)
        n = self.z.shape[1]
        mag = np.abs(self.z)
        self.dictionaries: dict[str, np.ndarray] = {}
        self.priors: dict[str, PitchPrior] = {}
        max_frames = int(self.cfg.max_train_sec * sr / HOP)
        for k, spk in enumerate(sorted({s for *_, s in segments})):
            idx = np.flatnonzero(_frames_mask(solo_spans(segments, spk), n, sr))
            if len(idx) * HOP / sr < self.cfg.min_train_sec:
                continue
            if len(idx) > max_frames:  # evenly spread over the recording
                idx = idx[np.linspace(0, len(idx) - 1, max_frames).round().astype(int)]
            self.dictionaries[spk] = learn_dictionary(stack_frames(mag, idx, self.cfg.context),
                                                      self.cfg.atoms, self.cfg.learn_iters, seed=k)
            if self.cfg.pitch:
                prior = pitch_prior(mag[:, idx], sr)
                if prior is not None:
                    self.priors[spk] = prior
        busy = _frames_mask([(s, e) for s, e, _ in segments] + list(speech or []), n, sr, -0.1)
        quiet = np.flatnonzero(~busy)[:: max(1, int((~busy).sum()) // 2000)]
        # a background dictionary only for a real background: one learned from digital
        # silence is random shapes that soak up speech
        self.noise = None
        if (self.cfg.noise_atoms and len(quiet) * HOP / sr >= 1.0
                and float(mag[:, quiet].mean()) > 1e-6):
            self.noise = learn_dictionary(stack_frames(mag, quiet, self.cfg.context),
                                          self.cfg.noise_atoms, self.cfg.learn_iters, seed=99)

    def can_separate(self, speakers: Sequence[str]) -> bool:
        return all(s in self.dictionaries for s in speakers)

    def separate(self, start: float, end: float, speakers: Sequence[str]) -> dict[str, np.ndarray]:
        """Each speaker's audio over [start, end): round((end - start) * sr) samples from
        sample round(start * sr)."""
        a0 = max(0, frame_of(start, self.sr) - _CONTEXT_FRAMES)
        b0 = min(self.z.shape[1], frame_of(end, self.sr) + 1 + _CONTEXT_FRAMES)
        z = self.z[:, a0:b0]
        combs = None
        if self.cfg.pitch and len(speakers) == 2 and all(s in self.priors for s in speakers):
            tracks = two_pitch_tracks(np.abs(z), self.sr, [self.priors[s] for s in speakers])
            combs = [comb(tr, z.shape[0], self.sr) for tr in tracks]
        parts = separate_spectrogram(z, [self.dictionaries[s] for s in speakers], self.noise,
                                     self.cfg, combs=combs)
        # local frame k is centred on global sample (a0 + k) * HOP (scipy's centred frames)
        first = round(start * self.sr) - a0 * HOP
        n = round((end - start) * self.sr)
        return {spk: istft(zp, first + n)[first:].astype(np.float32)
                for spk, zp in zip(speakers, parts, strict=True)}
