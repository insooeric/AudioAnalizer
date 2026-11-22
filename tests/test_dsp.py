"""audioanalizer.dsp building blocks: DC / hum removal, f0 edge rules, noise floor,
syllable-nucleus threshold, time-aware EMA, blockwise true peak / Welch, bandwidth,
frame masks."""

from __future__ import annotations

import itertools
import tracemalloc

import numpy as np
import pytest
from scipy import signal
from synth import SR, SynthSpeaker, SynthTurn, render

from audioanalizer import dsp


def _sine(freq: float, sec: float, rms_dbfs: float) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return np.sqrt(2.0) * 10 ** (rms_dbfs / 20) * np.sin(2 * np.pi * freq * t)


def _noise(sec: float, rms_dbfs: float, seed: int = 0) -> np.ndarray:
    return 10 ** (rms_dbfs / 20) * np.random.default_rng(seed).standard_normal(int(sec * SR))


# --------------------------------------------------------------------------- DC offset


def test_ac_level_ignores_dc_offset_but_keeps_digital_silence_exact():
    x = _noise(4.0, -60.0) + 0.01  # -40 dBFS of DC on -60 dBFS of noise
    raw, _ = dsp.rms_db_track(x, SR, 0.025, 0.01)
    level, times = dsp.ac_level_db_track(x, SR, 0.025, 0.01)
    assert np.median(raw) == pytest.approx(-40.0, abs=0.5)  # the offset dominates
    assert np.median(level[10:-10]) == pytest.approx(-60.0, abs=0.5)
    # an abrupt cut to exact zeros stays digital silence from its first full frame on,
    # although the DC blocker's own output still decays there
    y = _noise(4.0, -20.0)
    y[2 * SR :] = 0.0
    level, times = dsp.ac_level_db_track(y, SR, 0.025, 0.01)
    after = (times > 2.0 + 0.0125) & (times < 3.9)
    assert dsp.is_digital_silence(level[after]).all()


def test_dc_block_keeps_the_speech_band():
    x = _sine(200.0, 2.0, -20.0)
    y = dsp.dc_block(x + 0.05, SR)
    assert abs(y[SR:].mean()) < 1e-4
    assert y[SR:].std() == pytest.approx(x[SR:].std(), rel=0.01)
    hum = _sine(60.0, 2.0, -20.0)
    assert dsp.dc_block(hum, SR)[SR:].std() == pytest.approx(hum[SR:].std(), rel=0.06)  # < 0.5 dB


# --------------------------------------------------------------------------- f0 edge rules


def test_f0_frame_without_interior_peak_is_unvoiced():
    # A 50 Hz tone's period (320 samples) lies beyond lag_max (267): its NCCF only rises
    # towards the lag-range edge. The old global-argmax fallback called it 500 Hz voiced.
    res = dsp.f0_track(_sine(50.0, 2.0, -30.0), SR, frame_sec=2.5 / 60, hop_sec=0.01)
    assert not res.voiced.any()
    assert (res.clarity == 0.0).all()


def test_f0_near_f0_max_has_no_octave_error():
    # 497 Hz: the true period sits on lag_min; without a guard lag it was no interior
    # peak and the tracker took 2T (248.5 Hz).
    audio, _ = render([SynthTurn(SynthSpeaker("H", 497.0), 0.2, 3.2)], 3.4)
    res = dsp.f0_track(audio, SR, frame_sec=2.5 / 60, hop_sec=0.01)
    assert res.voiced[30:310].mean() > 0.8
    assert np.nanmedian(res.f0_hz) == pytest.approx(497.0, rel=0.02)
    assert np.nanpercentile(res.f0_hz, 5) > 450.0


def test_f0_energy_gate_follows_the_noise_floor():
    # A periodic tone 5 dB above a -60 dBFS floor is background, not voice.
    x = _noise(2.0, -60.0) + _sine(150.0, 2.0, -55.0)
    loose = dsp.f0_track(x, SR, frame_sec=2.5 / 60, hop_sec=0.01)
    gated = dsp.f0_track(x, SR, frame_sec=2.5 / 60, hop_sec=0.01, noise_floor_db=-60.0)
    assert loose.voiced.mean() > 0.9
    assert not gated.voiced.any()


def test_hum_harmonics_are_notched_only_where_the_background_has_them():
    pure = _noise(3.0, -60.0) + _sine(60.0, 3.0, -45.0)
    assert dsp.hum_harmonics_hz([pure], SR, 60.0) == [60.0]
    buzzy = pure + _sine(180.0, 3.0, -50.0)
    assert dsp.hum_harmonics_hz([buzzy], SR, 60.0) == [60.0, 180.0]
    # no background long enough to look at: every harmonic
    assert dsp.hum_harmonics_hz([pure[: SR // 2]], SR, 60.0) == [60.0, 120.0, 180.0, 240.0, 300.0]
    # the notch removes the tone and keeps the rest
    y = dsp.notch(pure, SR, [60.0])
    assert 10 * np.log10(np.mean(y[SR:] ** 2)) < -58.0


# --------------------------------------------------------------------------- noise floor


def test_noise_floor_needs_real_background():
    hop = 0.01
    speech = np.r_[np.full(300, -20.0), np.full(200, -45.0)]  # 5 s of speech, troughs at -45
    # 2 s of background at -60 dBFS: measured directly
    level = np.r_[np.full(200, -60.0), speech]
    mask = np.r_[np.zeros(200, bool), np.ones(500, bool)]
    nf = dsp.noise_floor(level, mask, hop)
    assert nf.floor_db == pytest.approx(-60.0) and nf.is_upper_bound is False
    assert nf.digital_silence_ratio == 0.0
    # gated: the gaps are digital silence, the floor comes from inside speech
    level = np.r_[np.full(200, dsp.DB_FLOOR), np.full(5, -62.0), speech]
    mask = np.r_[np.zeros(205, bool), np.ones(500, bool)]
    nf = dsp.noise_floor(level, mask, hop)
    assert nf.floor_db == pytest.approx(-45.0) and nf.is_upper_bound is True
    assert nf.digital_silence_ratio == pytest.approx(200 / 205)
    # all digital silence: nothing to measure
    nf = dsp.noise_floor(np.full(300, dsp.DB_FLOOR), np.zeros(300, bool), hop)
    assert nf.floor_db is None and nf.is_upper_bound is None and nf.digital_silence_ratio == 1.0


# --------------------------------------------------------------------------- syllable nuclei


def test_nuclei_threshold_keeps_unstressed_syllables():
    # 5 syllables/s for 10 s; every other syllable 10 dB weaker (unstressed). The old
    # "median of the active frames + 2 dB" reference dropped all the weak ones.
    hop = 0.01
    t = np.arange(0, 10.0, hop)
    phase = (t * 5.0) % 1.0
    gain = np.where(np.floor(t * 5.0) % 2 == 0, 1.0, 10 ** (-10 / 20))
    env = gain * np.sin(np.pi * phase) ** 2 + 1e-3
    intensity = 20 * np.log10(env)
    nuclei = dsp.syllable_nuclei(intensity, np.ones(len(t), bool), hop)
    assert len(nuclei) == 50
    assert dsp.nuclei_threshold_db(intensity) == pytest.approx(-25.0, abs=0.1)
    assert dsp.nuclei_threshold_db(np.full(10, dsp.DB_FLOOR)) is None


# --------------------------------------------------------------------------- EMA


def test_ema_time_constant_is_wall_clock_seconds():
    # Voiced 2 s of every 10 s (10 ms frames), +4 st step at t = 300 s. With tau = 60 s
    # the remaining distance one minute later must be 1/e; the old per-frame alpha
    # (hop / tau per voiced frame) left 82 % of it.
    t = np.array([s + k * 0.01 for s in np.arange(0, 600, 10.0) for k in range(200)])
    x = np.where(t >= 300.0, 4.0, 0.0)
    out = dsp.ema_time_aware(x, t, 60.0, seed=0.0)
    for later in (60.0, 120.0):
        i = int(np.searchsorted(t, 300.0 + later))
        assert (x[i] - out[i]) / 4.0 == pytest.approx(np.exp(-later / 60.0), abs=0.002)


# --------------------------------------------------------------------------- blockwise


def test_true_peak_blockwise_equals_whole_signal_and_stays_small():
    rng = np.random.default_rng(2)
    x = 0.05 * rng.standard_normal(60 * SR)
    t = np.arange(400) / SR
    # an inter-sample peak right across a block edge
    x[10 * SR - 200 : 10 * SR + 200] = 0.5 * np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4)
    whole = float(dsp.amp_db(np.abs(signal.resample_poly(x, 4, 1)).max()))
    tracemalloc.start()
    got = dsp.true_peak_dbtp(x, SR)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert got == pytest.approx(whole, abs=1e-9)
    assert peak_bytes < x.nbytes  # whole-signal oversampling needed > 8x the input
    assert dsp.true_peak_dbtp(np.zeros(SR), SR) is None
    assert dsp.true_peak_dbtp(np.zeros(0), SR) is None


def test_welch_blockwise_equals_scipy_and_skips_short_pieces():
    x = np.random.default_rng(3).standard_normal(40 * SR)
    f, p = dsp.welch_psd(x, SR)
    f_ref, p_ref = signal.welch(x, fs=SR, nperseg=2048)
    np.testing.assert_allclose(f, f_ref)
    np.testing.assert_allclose(p, p_ref, rtol=1e-10)
    _, p_pieces, n = dsp.welch_psd_pieces([x[: 10 * SR], x[10 * SR : 10 * SR + 100]], SR)
    assert n == 1 + (10 * SR - 2048) // 1024
    _, p_first = signal.welch(x[: 10 * SR], fs=SR, nperseg=2048)
    np.testing.assert_allclose(p_pieces, p_first, rtol=1e-10)


# --------------------------------------------------------------------------- bandwidth


def _speech_like_psd(cutoff_hz: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Long-term speech spectrum: flat to 500 Hz, then -9 dB/octave, optional codec cut."""
    f = np.fft.rfftfreq(512, 1 / SR)
    p = np.where(f < 500, 1.0, (np.maximum(f, 500) / 500) ** -3.0) * 1e-6
    if cutoff_hz is not None:
        p = p * np.where(f <= cutoff_hz, 1.0, 1e-8)  # brick-wall low-pass
    return f, p


def test_bandwidth_is_where_speech_stands_above_noise():
    f, full = _speech_like_psd()
    _, phone = _speech_like_psd(3400.0)
    quiet = np.full(len(f), 1e-14)
    assert dsp.effective_bandwidth_hz(f, full, quiet) >= 7900.0
    assert dsp.effective_bandwidth_hz(f, phone, quiet) == pytest.approx(3400.0, abs=150.0)
    # white noise after the codec: the speech above 3.4 kHz is gone, and the noise must
    # not make the channel look wider (the 99 % roll-off did exactly that)
    # (1/3-octave smoothing lets the edge spill about 5 % past a brick wall)
    noisy = phone + 1e-10
    bw = dsp.effective_bandwidth_hz(f, noisy, np.full(len(f), 1e-10))
    assert bw is not None and 3000.0 <= bw <= 3400.0 * 1.06
    # codec cliff alone (no background to compare with)
    assert dsp.codec_cliff_hz(f, phone) == pytest.approx(3400.0, abs=150.0)
    assert dsp.codec_cliff_hz(f, full) is None
    assert dsp.effective_bandwidth_hz(f, phone) == pytest.approx(3400.0, abs=150.0)


# --------------------------------------------------------------------------- frame masks


def test_mask_from_spans_uses_actual_frame_times():
    # frame_sec 0.0333 at 16 kHz rounds to 533 samples (0.0333125 s): mapping span times
    # with the nominal hop drifted by 1.35 s near the end of an hour.
    hop = 533 / SR
    times = np.arange(int(3600 / hop)) * hop
    m = dsp.mask_from_spans([(3590.0, 3591.0)], times)
    sel = times[m]
    assert sel.min() >= 3590.0 and sel.max() <= 3591.0
    assert len(sel) == pytest.approx(1.0 / hop, abs=1)

# review DSP-02: the frames without a padded copy of the whole signal ---------------------


def _padded_frames(x, sr, frame_sec, hop_sec):
    """frame_signal before DSP-02: one sliding window over the zero-padded signal."""
    x = np.asarray(x, dtype=np.float64).ravel()
    frame_len = max(1, round(frame_sec * sr))
    hop = max(1, round(hop_sec * sr))
    n_frames = 1 + len(x) // hop
    pad = frame_len // 2
    xp = np.pad(x, (pad, pad + frame_len))
    frames = np.lib.stride_tricks.sliding_window_view(xp, frame_len)[: n_frames * hop : hop]
    return frames, np.arange(n_frames) * (hop / sr)


@pytest.mark.parametrize("n", [0, 1, 7, 159, 160, 161, 401, 16000, 16000 * 3 + 77])
@pytest.mark.parametrize("frame_sec,hop_sec", [(0.025, 0.01), (0.03, 0.01), (0.0417, 0.01),
                                               (0.005, 1.0 / SR), (0.01, 0.01), (0.1, 0.005)])
def test_frames_are_those_of_the_padded_signal(n, frame_sec, hop_sec):
    x = np.random.default_rng(n).normal(0, 0.1, n)
    ref, ref_t = _padded_frames(x, SR, frame_sec, hop_sec)
    got, t = dsp.frame_signal(x, SR, frame_sec, hop_sec)
    assert got.shape == ref.shape and len(got) == len(ref)
    np.testing.assert_array_equal(t, ref_t)
    rng = np.random.default_rng(n + 1)
    cuts = sorted({0, len(ref), *rng.integers(0, len(ref) + 1, 6).tolist()})
    for a, b in itertools.pairwise(cuts):
        block = got[a:b]
        assert block.strides == ref[a:b].strides and not block.flags.writeable
        np.testing.assert_array_equal(block, ref[a:b])
    np.testing.assert_array_equal(got[:], ref)
    with pytest.raises(TypeError):
        got[::2]


@pytest.mark.parametrize("hum", [False, True])
def test_level_and_pitch_tracks_are_those_of_the_padded_frames(monkeypatch, hum):
    x, _ = render([SynthTurn(SynthSpeaker("a", 120.0), 0.3, 4.0)], 5.0)
    x = x.astype(np.float64) + (0.01 * np.sin(2 * np.pi * 60 * np.arange(len(x)) / SR) if hum else 0)

    def tracks():
        raw, t = dsp.rms_db_track(x, SR, 0.025, 0.01)
        lvl, _ = dsp.ac_level_db_track(x, SR, 0.03, 0.01)
        f0 = dsp.f0_track(x, SR, frame_sec=2.5 / 60, hop_sec=0.01, noise_floor_db=-60.0)
        return raw, t, lvl, f0.f0_hz, f0.clarity, f0.voiced, f0.rms_db

    new = tracks()
    monkeypatch.setattr(dsp, "frame_signal", _padded_frames)
    old = tracks()
    for a, b in zip(new, old, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_level_track_holds_no_padded_copy_of_the_signal():
    x = np.random.default_rng(3).normal(0, 0.1, SR * 300)  # longer than two blocks of frames
    tracemalloc.start()
    try:
        dsp.rms_db_track(x, SR, 0.025, 0.01)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < x.nbytes / 3  # the padded copy alone was x.nbytes and more; now a block's

# review DSP-01: the hum PSD for the bins it reads ----------------------------------------


@pytest.mark.parametrize("fft_values", [None, 8 * 1024, 40 * 1024])
@pytest.mark.parametrize("n,nperseg", [(5000, 1024), (1024 * 151 + 9, 1024), (SR * 70 + 5, 4 * SR),
                                       (SR * 3, 4 * SR), (300 * 512 + 3, 1023)])
def test_a_psd_band_is_the_whole_psd_s_bins(monkeypatch, fft_values, n, nperseg):
    if fft_values is not None:
        monkeypatch.setattr(dsp, "_WELCH_FFT_VALUES", fft_values)  # FFT batches of 8 / 40 rows
    rng = np.random.default_rng(n)
    x = rng.normal(0, 0.05, n) + 0.02 * np.sin(2 * np.pi * 60 * np.arange(n) / SR)
    f, p = dsp.welch_psd(x, SR, nperseg)
    for lo, hi in [(34.0, 76.0), (0.0, 30.0), (7900.0, 8000.0), (0.0, 8000.0), (100.0, 100.1)]:
        g, q = dsp.welch_psd(x, SR, nperseg, f_range=(lo, hi))
        sel = (f >= lo) & (f <= hi)
        np.testing.assert_array_equal(g, f[sel])
        np.testing.assert_array_equal(q, p[sel])


def test_hum_is_found_from_the_band_as_from_the_whole_psd(monkeypatch):
    rng = np.random.default_rng(9)
    n = SR * 30
    noise = rng.normal(0, 0.05, n)
    whole = dsp.welch_psd

    def full(x, sr, nperseg=dsp.WELCH_NPERSEG, f_range=None):
        return whole(x, sr, nperseg)

    for hz, amp in [(50.0, 0.02), (60.0, 0.02), (60.0, 0.0005), (55.0, 0.02), (None, 0.0)]:
        x = noise + (amp * np.sin(2 * np.pi * hz * np.arange(n) / SR) if hz else 0)
        got = dsp.hum_frequency_hz(x, SR)
        monkeypatch.setattr(dsp, "welch_psd", full)
        ref = dsp.hum_frequency_hz(x, SR)
        monkeypatch.setattr(dsp, "welch_psd", whole)
        assert got == ref
