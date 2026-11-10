"""Noise for robustness runs: every utterance mixed with noise at a given SNR.

- white: flat spectrum
- pink: 1/f power (closer to room / traffic noise)
- babble: five other utterances of the same set summed, at random offsets (cafe /
  meeting-room chatter; the hardest, it is speech)

SNR is measured over the whole utterance (speech power / noise power). Deterministic for a
seed. Used by bench/run_asr.py --noise.
"""

from __future__ import annotations

import numpy as np


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n)


def _babble(n: int, pool: list[np.ndarray], skip: int, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros(n)
    others = [k for k in range(len(pool)) if k != skip] or [skip]
    for k in rng.choice(others, size=min(5, len(others)), replace=False):
        src = np.tile(pool[k], int(np.ceil(n / max(len(pool[k]), 1))) + 1)
        start = int(rng.integers(0, max(1, len(pool[k]))))
        piece = src[start : start + n].astype(np.float64)
        out += piece / (np.sqrt(np.mean(piece**2)) + 1e-12)
    return out


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """`speech` + `noise` scaled to `snr_db`, peak-limited to [-1, 1]."""
    ps = float(np.mean(speech.astype(np.float64) ** 2))
    pn = float(np.mean(noise**2)) + 1e-20
    out = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    return (out / peak if peak > 1.0 else out).astype(np.float32)


def add_noise(items, kind: str, snr_db: float, seed: int = 0):
    """(id, language, reference, audio) items with noise mixed in (ids get a suffix)."""
    items = list(items)
    rng = np.random.default_rng(seed)
    pool = [it[3] for it in items]
    for k, (uid, lang, ref, audio) in enumerate(items):
        n = len(audio)
        if kind == "white":
            noise = rng.standard_normal(n)
        elif kind == "pink":
            noise = _pink(n, rng)
        elif kind == "babble":
            noise = _babble(n, pool, k, rng)
        else:
            raise ValueError(f"unknown noise {kind!r}")
        yield f"{uid}@{kind}{snr_db:g}", lang, ref, mix(audio, noise, snr_db)
