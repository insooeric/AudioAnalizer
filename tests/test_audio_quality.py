"""audioanalizer.dsp loudness / level helpers and the AudioQualityStage on synthetic audio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt
from synth import SR, render, two_speaker_conversation

from audioanalizer import dsp
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, SpeechRegion
from audioanalizer.pipeline.stages.audio_quality import AudioQualityStage


def _sine(freq: float, sr: int, sec: float, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(sec * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


# --------------------------------------------------------------------------- K-weighting


def test_k_weighting_matches_bs1770_table_at_48k():
    sos = dsp.k_weighting_sos(48000)
    shelf_b = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    shelf_a = [1.0, -1.69065929318241, 0.73248077421585]
    hp_b = [1.0, -2.0, 1.0]
    hp_a = [1.0, -1.99004745483398, 0.99007225036621]
    np.testing.assert_allclose(sos[0, :3], shelf_b, atol=1e-6)
    np.testing.assert_allclose(sos[0, 3:], shelf_a, atol=1e-6)
    np.testing.assert_allclose(sos[1, :3], hp_b, atol=1e-6)
    np.testing.assert_allclose(sos[1, 3:], hp_a, atol=1e-6)


@pytest.mark.parametrize("sr", [48000, 16000])
def test_full_scale_1khz_sine_is_about_minus_3_lufs(sr):
    # K-weighting is ~0 dB at 1 kHz, so a 0 dBFS sine (-3.01 dB RMS) reads -3.01 LUFS.
    res = dsp.k_weighted_lufs(_sine(1000, sr, 10.0), sr)
    assert res.integrated_lufs == pytest.approx(-3.01, abs=1.0)
    assert res.loudness_range_lu == pytest.approx(0.0, abs=0.1)
    assert len(res.momentary_lufs) > 0 and len(res.short_term_lufs) > 0


def test_six_db_gain_is_six_lu():
    sr = 16000
    a = dsp.k_weighted_lufs(_sine(1000, sr, 8.0, 0.25), sr).integrated_lufs
    b = dsp.k_weighted_lufs(_sine(1000, sr, 8.0, 0.5), sr).integrated_lufs
    assert b - a == pytest.approx(6.02, abs=0.05)


def test_integrated_gate_ignores_silence():
    sr = 16000
    tone = _sine(1000, sr, 5.0, 0.5)
    silence = np.zeros(10 * sr)
    with_gaps = np.concatenate([silence, tone, silence])
    assert dsp.k_weighted_lufs(with_gaps, sr).integrated_lufs == pytest.approx(
        dsp.k_weighted_lufs(tone, sr).integrated_lufs, abs=0.5  # edge blocks are half tone
    )


def test_loudness_range_of_two_level_signal():
    sr = 16000
    x = np.concatenate([_sine(1000, sr, 20.0, 0.5), _sine(1000, sr, 20.0, 0.5 * 10 ** (-10 / 20))])
    lra = dsp.k_weighted_lufs(x, sr).loudness_range_lu
    assert lra == pytest.approx(10.0, abs=1.5)


def test_short_term_timeline_shape_and_gate():
    sr = 16000
    x = np.concatenate([np.zeros(5 * sr), _sine(1000, sr, 5.0, 0.5)])
    tl = dsp.short_term_loudness_timeline(x, sr, resolution_sec=1.0)
    assert len(tl) == 10
    assert tl[0] is None and tl[1] is None  # digital silence is under the gate
    assert tl[-1] == pytest.approx(-9.0, abs=0.5)


def test_true_peak_of_half_scale_sine():
    assert dsp.true_peak_dbtp(_sine(1000, 16000, 1.0, 0.5), 16000) == pytest.approx(-6.02, abs=0.1)


def test_true_peak_sees_inter_sample_peaks():
    # A sine at fs/4 sampled exactly at +-sqrt(2)/2 has a true peak 3 dB above the samples.
    sr = 16000
    t = np.arange(sr) / sr
    x = 0.5 * np.sin(2 * np.pi * (sr / 4) * t + np.pi / 4)
    sample_peak = float(dsp.amp_db(np.abs(x).max()))
    assert dsp.true_peak_dbtp(x, sr) > sample_peak + 2.5


# --------------------------------------------------------------------------- other dsp


def test_clipping_detection_and_merge():
    sr = 16000
    x = 0.3 * np.ones(sr)
    x[1000:1010] = 1.0  # 10 samples
    x[1200:1203] = -1.0  # 3 samples, 190 samples (12 ms) later -> merged
    x[8000:8002] = 1.0  # only 2 samples -> ignored
    ratio, spans = dsp.clipping(x, sr)
    assert ratio == pytest.approx(13 / sr)
    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(1000 / sr) and spans[0][1] == pytest.approx(1203 / sr)


def test_spectral_rolloff_of_lowpassed_noise():
    sr = 16000
    rng = np.random.default_rng(0)
    sos = butter(8, 3000, fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(10 * sr))
    f, p = dsp.welch_psd(x, sr)
    assert 2800 <= dsp.spectral_rolloff_hz(f, p, 0.99) <= 3600


def test_hum_detection():
    sr = 16000
    rng = np.random.default_rng(1)
    noise = 0.01 * rng.standard_normal(10 * sr)
    assert dsp.hum_frequency_hz(noise, sr) is None
    assert dsp.hum_frequency_hz(noise + 0.02 * _sine(60, sr, 10.0), sr) == 60.0
    assert dsp.hum_frequency_hz(noise + 0.02 * _sine(50, sr, 10.0), sr) == 50.0


def test_rms_track_level_and_length():
    sr = 16000
    x = _sine(440, sr, 2.0, 0.5)
    rms_db, times = dsp.rms_db_track(x, sr, 0.025, 0.01)
    assert len(rms_db) == len(times) == 1 + len(x) // 160
    assert np.median(rms_db) == pytest.approx(-9.03, abs=0.2)  # 0.5 / sqrt(2)


# --------------------------------------------------------------------------- stage


def _ctx(audio: np.ndarray, regions: list[tuple[float, float]]) -> Context:
    ctx = Context(config=Config.model_free(), input_path=Path("synthetic.wav"))
    ctx.audio = audio.astype(np.float32)
    ctx.sample_rate = SR
    ctx.speech_regions = [SpeechRegion(s, e) for s, e in regions]
    return ctx


def test_stage_on_synthetic_conversation():
    audio, turns, dur = two_speaker_conversation()
    ctx = _ctx(audio, [(t.start_sec, t.end_sec) for t in turns])
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq is not None
    # synth adds white noise at -60 dBFS RMS
    assert aq.noise_floor_dbfs == pytest.approx(-60.0, abs=3.0)
    assert aq.snr_db is not None and aq.snr_db > 20
    assert aq.integrated_loudness_lufs is not None and -40 < aq.integrated_loudness_lufs < -10
    assert aq.loudness_range_lu is not None and aq.loudness_range_lu >= 0
    assert aq.true_peak_dbtp is not None and -10 < aq.true_peak_dbtp < 0
    assert aq.clipping_ratio == 0.0 and aq.clipping_segments == []
    # band-passed 300-3400 Hz voices
    assert aq.effective_bandwidth_hz is not None and 1500 < aq.effective_bandwidth_hz < 5000
    assert aq.reverb_rt60_estimate_sec is None
    assert aq.dropout_segments == []
    assert aq.hum_detected_hz is None
    assert aq.stereo_correlation is None and aq.is_effectively_mono is None
    n_bins = int(np.ceil(dur / ctx.config.thresholds.timeline_resolution_sec))
    assert len(ctx.loudness_short_term) == n_bins
    assert all(v is None or -60 < v < 0 for v in ctx.loudness_short_term)
    assert not [w for w in ctx.warnings if w.code == "STAGE_STUB"]


def test_stage_detects_dropout_and_clipping():
    audio, turns, _dur = two_speaker_conversation()
    x = audio.astype(np.float64)
    x[int(2.0 * SR) : int(2.4 * SR)] = 0.0  # 400 ms dropout inside A's first turn
    x[int(25.0 * SR) : int(25.1 * SR)] = 0.0  # 100 ms: too short to count
    x[int(9.0 * SR) : int(9.0 * SR) + 50] = 1.0  # clipped burst
    ctx = _ctx(x, [(t.start_sec, t.end_sec) for t in turns])
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq is not None
    assert len(aq.dropout_segments) == 1
    assert aq.dropout_segments[0].start_sec == pytest.approx(2.0, abs=0.05)
    assert aq.dropout_segments[0].end_sec == pytest.approx(2.4, abs=0.05)
    assert aq.clipping_ratio is not None and aq.clipping_ratio > 0
    assert len(aq.clipping_segments) == 1
    assert aq.clipping_segments[0].start_sec == pytest.approx(9.0, abs=0.01)
    assert aq.hum_detected_hz is None
    assert "CLIPPING_DETECTED" in {w.code for w in ctx.warnings}


def test_dropout_found_after_the_real_vad_split_it_off():
    # In the pipeline the speech regions come from the VAD, which ends its region exactly
    # where the signal vanishes. Hand-written turn boundaries would hide that.
    from audioanalizer.pipeline.stages.vad import energy_vad

    audio, _turns, _dur = two_speaker_conversation()
    x = audio.astype(np.float64)
    x[int(2.0 * SR) : int(2.6 * SR)] = 0.0  # 600 ms dropout in A's first turn
    regions = energy_vad(x.astype(np.float32), SR, Config.model_free().vad)
    assert not any(r.start_sec < 2.3 < r.end_sec for r in regions), "VAD should split it off"
    ctx = _ctx(x, [(r.start_sec, r.end_sec) for r in regions])
    AudioQualityStage()(ctx)
    (d,) = ctx.audio_quality.dropout_segments
    assert d.start_sec == pytest.approx(2.0, abs=0.02)
    assert d.end_sec == pytest.approx(2.6, abs=0.02)
    assert "DROPOUT_DETECTED" in {w.code for w in ctx.warnings}


def test_gated_pause_and_silent_file_edges_are_not_dropouts():
    audio, turns, _dur = two_speaker_conversation()
    x = audio.astype(np.float64)
    # a noise gate: A's turn ends at 6.0 s, the gate holds 100 ms of room noise, then
    # closes to digital silence until B starts at 6.6 s
    x[int(6.1 * SR) : int(6.6 * SR)] = 0.0
    x[: int(0.45 * SR)] = 0.0  # leading digital silence
    x[int(29.5 * SR) :] = 0.0  # trailing digital silence
    ctx = _ctx(x, [(t.start_sec, t.end_sec) for t in turns])
    AudioQualityStage()(ctx)
    assert ctx.audio_quality.dropout_segments == []


def test_stage_detects_hum():
    audio, turns, dur = two_speaker_conversation()
    x = audio.astype(np.float64) + 0.02 * _sine(60, SR, dur)
    ctx = _ctx(x, [(t.start_sec, t.end_sec) for t in turns])
    AudioQualityStage()(ctx)
    assert ctx.audio_quality is not None
    assert ctx.audio_quality.hum_detected_hz == 60.0
    assert "HUM_DETECTED" in {w.code for w in ctx.warnings}


def test_stage_without_vad_falls_back_and_warns():
    audio, _turns, _dur = two_speaker_conversation()
    ctx = _ctx(audio, [])
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq is not None
    assert aq.noise_floor_dbfs == pytest.approx(-60.0, abs=3.0)
    assert aq.snr_db is not None and aq.snr_db > 15
    assert "AQ_NO_VAD" in {w.code for w in ctx.warnings}


def test_stage_uses_stereo_correlation_from_extras():
    audio, turns, _dur = two_speaker_conversation()
    ctx = _ctx(audio, [(t.start_sec, t.end_sec) for t in turns])
    ctx.extras["stereo_correlation"] = 0.995
    AudioQualityStage()(ctx)
    assert ctx.audio_quality is not None
    assert ctx.audio_quality.stereo_correlation == pytest.approx(0.995)
    assert ctx.audio_quality.is_effectively_mono is True


# --------------------------------------------------------------------------- regressions


def test_dc_offset_does_not_become_the_noise_floor():
    # A 0.01 offset (-40 dBFS, cheap USB interfaces) used to read as the noise floor:
    # -40.0 dBFS and 9.3 dB SNR instead of -60.4 / 29.1. Loudness never saw it.
    audio, turns, _dur = two_speaker_conversation()
    regions = [(t.start_sec, t.end_sec) for t in turns]
    clean, dc = _ctx(audio, regions), _ctx(audio.astype(np.float64) + 0.01, regions)
    AudioQualityStage()(clean)
    AudioQualityStage()(dc)
    a, b = clean.audio_quality, dc.audio_quality
    assert b.noise_floor_dbfs == pytest.approx(a.noise_floor_dbfs, abs=0.5)
    assert b.snr_db == pytest.approx(a.snr_db, abs=0.5)
    assert b.integrated_loudness_lufs == pytest.approx(a.integrated_loudness_lufs, abs=0.05)


def _gated_export() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The conversation with -45 dBFS noise during speech and exact zeros between turns."""
    _audio, turns, dur = two_speaker_conversation()
    audio, _ = render(turns, dur, noise_db=-45.0)
    x = audio.astype(np.float64)
    keep = np.zeros(len(x), bool)
    for t in turns:
        keep[int(t.start_sec * SR) : int(t.end_sec * SR)] = True
    x[~keep] = 0.0
    return x, [(t.start_sec, t.end_sec) for t in turns]


def test_gated_recording_floor_is_an_upper_bound_from_inside_speech():
    # Zeros between turns used to make the floor the -120 dB placeholder and SNR ~89 dB.
    x, regions = _gated_export()
    ctx = _ctx(x, regions)
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq.noise_floor_dbfs == pytest.approx(-45.0, abs=3.0)
    assert aq.noise_floor_is_upper_bound is True
    assert aq.digital_silence_ratio is not None and aq.digital_silence_ratio > 0.9
    assert 8.0 < aq.snr_db < 20.0
    assert "NOISE_GATED" in {w.code for w in ctx.warnings}


def test_ungated_recording_reports_measured_floor_and_no_digital_silence():
    audio, turns, _dur = two_speaker_conversation()
    ctx = _ctx(audio, [(t.start_sec, t.end_sec) for t in turns])
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq.noise_floor_is_upper_bound is False
    assert aq.digital_silence_ratio == 0.0
    assert "NOISE_GATED" not in {w.code for w in ctx.warnings}


@pytest.mark.parametrize("regions", [[(0.1, 0.5)], []])
def test_all_zero_input_measures_nothing(regions):
    # 0.6 s of zeros used to report true peak, noise floor and SNR as -120 / -120 / 0.
    ctx = _ctx(np.zeros(int(0.6 * SR)), regions)
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq.true_peak_dbtp is None and aq.integrated_loudness_lufs is None
    assert aq.noise_floor_dbfs is None and aq.snr_db is None
    assert aq.noise_floor_is_upper_bound is None
    assert aq.effective_bandwidth_hz is None and aq.spectral_rolloff_99_hz is None
    assert aq.clipping_ratio == 0.0  # measured: no sample is clipped
    assert aq.digital_silence_ratio == 1.0


@pytest.mark.parametrize("base_sec", [2.0, 7.0])
def test_dropout_starting_in_a_syllable_dip_is_found(base_sec):
    # A 0.3 s cut whose start sweeps one syllable cycle (5 ms steps), in a turn of A (2 s)
    # and of B (7 s). The old 50 ms look-back missed every cut that began in the dip
    # between two syllables (16 % of them).
    from audioanalizer.pipeline.stages.audio_quality import _dropouts

    audio, turns, _dur = two_speaker_conversation()
    x0 = audio[: 10 * SR].astype(np.float64)
    level, times = dsp.ac_level_db_track(x0, SR, 0.025, 0.01)
    speech = dsp.mask_from_spans([(t.start_sec, t.end_sec) for t in turns], times)
    median = float(np.median(level[speech]))
    for k in range(40):
        cut = base_sec + 0.005 * k
        x = x0.copy()
        x[int(cut * SR) : int((cut + 0.3) * SR)] = 0.0
        found = _dropouts(dsp.ac_level_db_track(x, SR, 0.025, 0.01)[0], times, median)
        assert len(found) == 1, (cut, found)
        assert found[0][0] == pytest.approx(cut, abs=0.02)
        assert found[0][1] == pytest.approx(cut + 0.3, abs=0.02)


def _noise_gate(x: np.ndarray, release_sec: float, threshold_dbfs: float = -45.0) -> np.ndarray:
    """A noise gate with no hold: open while the 5 ms RMS is above the threshold, then a
    linear release to digital silence."""
    env, _ = dsp.rms_db_track(x, SR, 0.005, 1.0 / SR)
    is_open = env[: len(x)] >= threshold_dbfs
    idx = np.arange(len(x))
    last_open = np.maximum.accumulate(np.where(is_open, idx, -(10**9)))
    gain = np.clip(1.0 - (idx - last_open) / (release_sec * SR), 0.0, 1.0)
    return x * gain


@pytest.mark.parametrize("release_sec", [0.01, 0.05])
def test_fast_noise_gate_is_reported_as_gated_and_low_confidence(release_sec):
    # A gate with no hold and a 10-50 ms release closes as abruptly as a cut, so at frame
    # level its closures look like dropouts. The recording must then be flagged gated
    # (floor from inside speech) and any dropout reported as low confidence.
    from audioanalizer.pipeline.stages.vad import energy_vad

    audio, _turns, _dur = two_speaker_conversation()
    x = _noise_gate(audio.astype(np.float64), release_sec)
    regions = energy_vad(x.astype(np.float32), SR, Config.model_free().vad)
    ctx = _ctx(x, [(r.start_sec, r.end_sec) for r in regions])
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq.noise_floor_is_upper_bound is True
    assert aq.digital_silence_ratio > 0.9
    dropout_warnings = [w.message for w in ctx.warnings if w.code == "DROPOUT_DETECTED"]
    assert all("low confidence" in m for m in dropout_warnings)


def _speech_shaped(seed: int = 3) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """30 s of noise with a long-term speech spectrum (flat to 500 Hz, -9 dB/octave
    above, up to 8 kHz) in 2 s bursts every 4 s, at -20 dBFS RMS."""
    rng = np.random.default_rng(seed)
    n = 30 * SR
    f = np.fft.rfftfreq(n, 1 / SR)
    shape = 10 ** (-9 / 20 * np.log2(np.maximum(f, 500) / 500))
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
    regions = [(s, s + 2.0) for s in np.arange(0.0, 30.0, 4.0)]
    on = np.zeros(n, bool)
    for s, e in regions:
        on[int(s * SR) : int(e * SR)] = True
    x = np.where(on, 0.1 * x / x[on].std(), 0.0)
    return x, regions


def test_bandwidth_tells_a_phone_channel_from_full_band():
    # The 99 % roll-off read 2750 Hz full band, 2219 Hz through a 3.4 kHz channel and
    # 2523 Hz for that channel plus noise: the noisy call looked the widest-band.
    x, regions = _speech_shaped()
    rng = np.random.default_rng(4)
    phone = sosfilt(butter(10, 3400, fs=SR, output="sos"), x)
    cases = {
        "full": x + 1e-4 * rng.standard_normal(len(x)),
        "phone": phone + 1e-4 * rng.standard_normal(len(x)),
        "noisy_phone": phone + 10 ** (-45 / 20) * rng.standard_normal(len(x)),
    }
    bw, rolloff = {}, {}
    for name, sig in cases.items():
        ctx = _ctx(sig, regions)
        AudioQualityStage()(ctx)
        bw[name] = ctx.audio_quality.effective_bandwidth_hz
        rolloff[name] = ctx.audio_quality.spectral_rolloff_99_hz
    assert bw["full"] >= 7000.0
    assert 3000.0 <= bw["phone"] <= 4000.0
    assert bw["noisy_phone"] <= bw["phone"]
    assert all(r is not None and r < 4000.0 for r in rolloff.values())  # kept, renamed


# ------------------------------------------------------------------ level meter (stereo)


def test_stereo_tone_reads_as_ebu_tech_3341_says():
    # EBU Tech 3341 case 1: a 1 kHz sine at -23 dBFS in both channels is -23.0 LUFS.
    # Its mono mix (the 16 kHz analysis signal) reads -26: BS.1770 adds the channels.
    sr = 48000
    tone = _sine(1000, sr, 20.0, 10 ** (-23 / 20))
    stereo = np.stack([tone, tone], axis=1)
    assert dsp.k_weighted_lufs(stereo, sr).integrated_lufs == pytest.approx(-23.0, abs=0.1)
    assert dsp.k_weighted_lufs(stereo.mean(axis=1), sr).integrated_lufs == pytest.approx(-26.0, abs=0.1)


def test_level_meter_in_blocks_equals_the_whole_signal_measures():
    sr = 44100
    rng = np.random.default_rng(7)
    n = 12 * sr + 777
    t = np.arange(n) / sr
    x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.3 * t)),
                  0.1 * rng.standard_normal(n)], axis=1)
    x[5000:5010, 0] = 1.0  # clipped in the left channel only
    x[5006:5020, 1] = -1.0  # and an overlapping run in the right
    x[90000:90002, 1] = 1.0  # too short a run
    x[300000:300050, 1] = 0.995
    x = x.astype(np.float32)
    meter = dsp.LevelMeter()
    meter.start(sr, 2)
    i = 0
    while i < n:  # blocks of any length, as decoders hand them out
        k = int(rng.integers(1, 20000))
        meter.push(x[i : i + k])
        i += k
    got = meter.result()
    whole = dsp.loudness_steps(x, sr)
    np.testing.assert_allclose(got.steps.energy, whole.energy, rtol=1e-6)
    np.testing.assert_array_equal(got.steps.frames, whole.frames)
    peaks = [dsp.true_peak_dbtp(x[:, c], sr) for c in range(2)]
    assert got.true_peak_dbtp == pytest.approx(max(peaks), abs=1e-6)
    clips = [dsp.clipping(x[:, c], sr) for c in range(2)]
    assert got.clipping_ratio == pytest.approx((clips[0][0] + clips[1][0]) / 2)
    want = dsp.merge_spans(clips[0][1] + clips[1][1], 0.05)
    assert len(got.clipping_spans) == len(want) == 2
    np.testing.assert_allclose(np.array(got.clipping_spans), np.array(want))


def _write_stereo_wav(path: Path, x: np.ndarray, sr: int) -> None:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def test_stereo_file_levels_are_measured_at_its_own_rate_with_channels_apart(tmp_path):
    from audioanalizer.pipeline.stages.ingest import Ingest

    sr = 48000
    tone = _sine(1000, sr, 20.0, 10 ** (-23 / 20))
    left = tone.copy()
    left[sr * 5 : sr * 5 + 480] = 1.0  # 10 ms clipped in one channel
    path = tmp_path / "stereo.wav"
    _write_stereo_wav(path, np.stack([left, tone], axis=1), sr)
    ctx = Context(config=Config.model_free(), input_path=path)
    Ingest()(ctx)
    ctx.speech_regions = [SpeechRegion(0.0, 20.0)]
    AudioQualityStage()(ctx)
    aq = ctx.audio_quality
    assert aq.integrated_loudness_lufs == pytest.approx(-23.0, abs=0.2)
    assert aq.clipping_ratio == pytest.approx(480 / (2 * 20 * sr), rel=0.05)
    assert [(s.start_sec, s.end_sec) for s in aq.clipping_segments] == [pytest.approx((5.0, 5.01), abs=1e-3)]
    assert aq.true_peak_dbtp > 0.0  # a hard clip overshoots full scale between samples
    assert "levels" not in ctx.extras  # freed once used
    assert len(ctx.loudness_short_term) == 20
