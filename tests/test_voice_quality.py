"""audioanalizer.voice_quality on synthetic voices whose jitter, shimmer, HNR and formants
are known by construction."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import signal

from audioanalizer.voice_quality import VoiceQuality, analyze_voice

SR = 16000
OVERSAMPLE = 4  # pulses are rendered at 4 x SR, then decimated: band-limited, exact timing
VOWEL_FORMANTS_HZ = (700.0, 1220.0, 2600.0, 3500.0, 4500.0)
VOWEL_BANDWIDTHS_HZ = (80.0, 90.0, 120.0, 150.0, 200.0)


def _glottal_pulses(periods_sec: np.ndarray, amplitudes: np.ndarray) -> np.ndarray:
    """Rosenberg glottal-flow-derivative pulses, one per period, each with its own length
    and amplitude (opening 40 %, closing 16 % of the mean period). Peak |x| = 1."""
    mean_period = float(np.mean(periods_sec))
    t_open, t_close = 0.4 * mean_period, 0.16 * mean_period
    onsets = np.concatenate([[0.0], np.cumsum(periods_sec)[:-1]])
    fs = SR * OVERSAMPLE
    t = np.arange(int((onsets[-1] + periods_sec[-1]) * fs)) / fs
    k = np.clip(np.searchsorted(onsets, t, side="right") - 1, 0, len(periods_sec) - 1)
    tau = t - onsets[k]
    opening = 0.5 * np.pi / t_open * np.sin(np.pi * tau / t_open)
    closing = -np.pi / (2 * t_close) * np.sin(np.pi * (tau - t_open) / (2 * t_close))
    closed = np.where(tau < t_open + t_close, closing, 0.0)
    flow_derivative = np.where(tau < t_open, opening, closed)
    y = signal.resample_poly(amplitudes[k] * flow_derivative, 1, OVERSAMPLE)
    return y / np.max(np.abs(y))


def _vowel(source: np.ndarray) -> np.ndarray:
    """`source` through a cascade of second-order (Klatt) resonators. Peak |x| = 1."""
    y = source
    for f, bw in zip(VOWEL_FORMANTS_HZ, VOWEL_BANDWIDTHS_HZ):
        c = -np.exp(-2 * np.pi * bw / SR)
        b = 2 * np.exp(-np.pi * bw / SR) * np.cos(2 * np.pi * f / SR)
        y = signal.lfilter([1 - b - c], [1, -b, -c], y)
    return y / np.max(np.abs(y))


def _harmonic(f0_hz: float, sec: float, seed: int = 0) -> np.ndarray:
    """Exactly periodic, band-limited voice: harmonics up to 5 kHz with 1/k amplitudes and
    random phases. Peak |x| = 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    x = sum(
        np.sin(2 * np.pi * k * f0_hz * t + rng.uniform(0, 2 * np.pi)) / k
        for k in range(1, int(5000 // f0_hz) + 1)
    )
    return x / np.max(np.abs(x))


def _local_variation(values: np.ndarray) -> float:
    """mean |v_i - v_(i+1)| / mean v: the definition of jitter / shimmer (local)."""
    return float(np.mean(np.abs(np.diff(values))) / np.mean(values))


def _jittered(f0_hz: float, n: int, jitter_sd: float, rng) -> np.ndarray:
    return (1.0 / f0_hz) * (1.0 + jitter_sd * rng.standard_normal(n))


# ------------------------------------------------------------------ nothing to measure


def test_empty_silent_and_short_input_give_none():
    assert analyze_voice([], SR) == VoiceQuality()
    assert analyze_voice([np.zeros(2 * SR, dtype=np.float32)], SR) == VoiceQuality()
    assert analyze_voice([np.zeros(0)], SR) == VoiceQuality()
    # 0.3 s of clean voice: under the 0.5 s of voicing every measure needs
    assert analyze_voice([0.3 * _harmonic(150.0, 0.3)], SR) == VoiceQuality()


def test_about_half_a_second_of_voicing_is_needed():
    pause = np.zeros(SR // 4)
    short = analyze_voice([np.concatenate([pause, 0.3 * _harmonic(150.0, 0.4), pause])], SR)
    enough = analyze_voice([np.concatenate([pause, 0.3 * _harmonic(150.0, 0.7), pause])], SR)
    assert short == VoiceQuality()
    assert enough.hnr_db is not None
    assert enough.jitter_local is not None and enough.shimmer_local is not None


def test_pieces_shorter_than_three_periods_of_f0_min_are_skipped():
    x = 0.3 * _harmonic(150.0, 3.0)
    # 45 ms pieces: under 3 periods of 60 Hz (50 ms), so none is analysed
    tiny = [x[i : i + 720] for i in range(0, len(x) - 720, 720)]
    assert analyze_voice(tiny, SR) == VoiceQuality()
    # the same audio in 0.5 s pieces is measured
    assert analyze_voice([x[i : i + SR // 2] for i in range(0, len(x), SR // 2)], SR).hnr_db


def test_pieces_with_nan_samples_are_skipped():
    broken = 0.3 * _harmonic(150.0, 1.0)
    broken[500] = np.nan
    assert analyze_voice([broken], SR) == VoiceQuality()
    good = 0.3 * _harmonic(150.0, 1.0, seed=1)
    with_broken = analyze_voice([broken, good], SR)
    assert with_broken == analyze_voice([good], SR)
    assert with_broken.hnr_db is not None


def test_white_noise_is_not_voice():
    noise = 0.1 * np.random.default_rng(3).standard_normal(3 * SR)
    assert analyze_voice([noise], SR) == VoiceQuality()


# ------------------------------------------------------------------ known jitter / shimmer


@pytest.mark.parametrize("jitter_sd, shimmer_sd", [(0.005, 0.03), (0.01, 0.05), (0.02, 0.1)])
def test_jitter_and_shimmer_recovered_on_glottal_pulses(jitter_sd, shimmer_sd):
    rng = np.random.default_rng(7)
    n = 300
    periods = _jittered(125.0, n, jitter_sd, rng)
    amplitudes = 1.0 + shimmer_sd * rng.standard_normal(n)
    vq = analyze_voice([0.5 * _glottal_pulses(periods, amplitudes)], SR)
    assert vq.jitter_local == pytest.approx(_local_variation(periods), rel=0.1)
    assert vq.shimmer_local == pytest.approx(_local_variation(amplitudes), rel=0.1)


def test_periodic_voice_has_no_jitter_or_shimmer_and_a_high_hnr():
    vq = analyze_voice([0.3 * _harmonic(140.0, 2.0)], SR)
    assert vq.jitter_local is not None and 0.0 <= vq.jitter_local < 1e-3
    assert vq.shimmer_local is not None and 0.0 <= vq.shimmer_local < 5e-3
    assert vq.hnr_db is not None and vq.hnr_db > 30.0
    assert all(
        isinstance(v, float) for v in (vq.hnr_db, vq.jitter_local, vq.shimmer_local)
    )


def test_hnr_follows_the_signal_to_noise_ratio():
    x = _harmonic(140.0, 3.0)
    rng = np.random.default_rng(11)
    hnr = [analyze_voice([0.3 * x], SR).hnr_db]
    for snr_db in (20.0, 10.0, 0.0):
        noise = rng.standard_normal(len(x))
        noise *= np.sqrt(np.mean(x**2) / np.mean(noise**2) / 10 ** (snr_db / 10))
        y = x + noise
        value = analyze_voice([0.3 * y / np.max(np.abs(y))], SR).hnr_db
        assert value == pytest.approx(snr_db, abs=2.0)
        hnr.append(value)
    assert hnr == sorted(hnr, reverse=True)  # falls monotonically with the noise


# ------------------------------------------------------------------ formants


@pytest.mark.parametrize("f0_hz", [110.0, 220.0])
def test_vowel_formants_recovered(f0_hz):
    rng = np.random.default_rng(5)
    n = int(2.0 * f0_hz)
    periods = _jittered(f0_hz, n, 0.01, rng)
    vq = analyze_voice([0.5 * _vowel(_glottal_pulses(periods, np.ones(n)))], SR)
    for got, want in zip((vq.f1_mean_hz, vq.f2_mean_hz, vq.f3_mean_hz), VOWEL_FORMANTS_HZ):
        assert got == pytest.approx(want, rel=0.1)
    # resonances smear the cycles a little; jitter stays in the right range
    assert vq.jitter_local == pytest.approx(_local_variation(periods), rel=0.3)
    assert vq.hnr_db is not None and vq.hnr_db > 10.0


def test_pulse_train_without_resonances_has_no_formants():
    n = 300
    periods = _jittered(125.0, n, 0.01, np.random.default_rng(2))
    vq = analyze_voice([0.5 * _glottal_pulses(periods, np.ones(n))], SR)
    assert vq.jitter_local is not None
    assert vq.f2_mean_hz is None and vq.f3_mean_hz is None


# ------------------------------------------------------------------ pieces, level, speed


def test_pieces_are_analysed_separately():
    # each piece starts at a new random phase: a junction would read as one odd period
    pieces = [0.3 * _harmonic(150.0, 0.4, seed=i) for i in range(8)]
    separate = analyze_voice(pieces, SR)
    joined = analyze_voice([np.concatenate(pieces)], SR)
    assert separate.jitter_local is not None and separate.jitter_local < 1e-3
    assert joined.jitter_local is not None and joined.jitter_local > 2e-3
    assert separate.hnr_db > joined.hnr_db


def test_level_does_not_change_the_measures():
    rng = np.random.default_rng(4)
    n = 300
    y = _glottal_pulses(_jittered(130.0, n, 0.01, rng), 1.0 + 0.04 * rng.standard_normal(n))
    loud, quiet = analyze_voice([0.5 * y], SR), analyze_voice([0.005 * y], SR)
    for field in ("hnr_db", "jitter_local", "shimmer_local"):
        assert getattr(quiet, field) == pytest.approx(getattr(loud, field), rel=1e-6)


def test_invalid_pitch_range_raises():
    x = 0.3 * _harmonic(150.0, 1.0)
    with pytest.raises(ValueError):
        analyze_voice([x], SR, f0_min_hz=300.0, f0_max_hz=200.0)
    with pytest.raises(ValueError):
        analyze_voice([x], SR, f0_max_hz=SR / 2)


def test_a_minute_of_voice_takes_seconds():
    """An hour of speech must take well under a minute: one 60 s piece (cut into 30 s
    blocks internally) runs in about 0.7 s on a laptop; the bound leaves wide margin."""
    rng = np.random.default_rng(9)
    parts = []
    for _ in range(30):
        f0_hz = 100.0 + 80.0 * rng.random()
        n = int(2.0 * f0_hz)
        source = _glottal_pulses(_jittered(f0_hz, n, 0.01, rng), 1 + 0.03 * rng.standard_normal(n))
        parts.append(_vowel(source))
    audio = (0.3 * np.concatenate(parts)).astype(np.float32)
    t0 = time.perf_counter()
    vq = analyze_voice([audio], SR)
    elapsed = time.perf_counter() - t0
    assert elapsed < 6.0
    assert None not in (vq.hnr_db, vq.jitter_local, vq.shimmer_local, vq.f1_mean_hz)
