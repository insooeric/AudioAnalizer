import numpy as np
import pytest

from audioanalizer import laughter as L


def test_mel_filters_are_librosas_slaney_bank():
    fb = L.mel_filters()
    assert fb.shape == (128, 1025)
    assert (fb >= 0).all()
    # Slaney area normalisation: each triangle's peak is 2 / its width in Hz
    peaks = fb.max(axis=1)
    assert peaks[0] > peaks[-1] > 0  # narrow low bands, wide high ones
    # every FFT bin up to Nyquist (but DC) is covered by some band
    assert (fb[:, 1:-1].sum(axis=0) > 0).all()
    # the band centres rise with the band index
    centres = fb.argmax(axis=1)
    assert (np.diff(centres) >= 0).all()


def test_features_frames_and_db_range():
    t = np.arange(16000) / 8000.0  # 2 s at 8 kHz
    y = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    f = L.features(y)
    assert f.shape == (1 + 16000 // L.HOP, 128)  # centred frames
    assert f.max() == pytest.approx(0.0, abs=1e-4) and f.min() >= -80.0
    # the 440 Hz band is the loudest
    band = int(f.mean(axis=0).argmax())
    lo, hi = L.mel_filters()[band].nonzero()[0][[0, -1]]
    assert lo * 4000 / 1024 <= 440 <= hi * 4000 / 1024


def test_speech_reference_ignores_how_far_a_peak_stands_above_the_speech():
    rng = np.random.default_rng(0)
    speech = (0.05 * rng.standard_normal(20 * 8000)).astype(np.float32)
    clicked = speech.copy()
    clicked[1000:1010] = 0.99  # one loud click: the original reference moves with it
    peak_a, peak_b = L.features(speech), L.features(clicked)
    assert np.median(peak_b) < np.median(peak_a) - 5
    ref_a, ref_b = L.features(speech, speech_ref_db=30.0), L.features(clicked, speech_ref_db=30.0)
    assert abs(float(np.median(ref_b) - np.median(ref_a))) < 1.0
    assert ref_a.max() <= 0.0
    # the speech's 99th percentile sits 30 dB under the reference
    lin = 10 ** (ref_a / 20.0)
    assert 20 * np.log10(np.percentile(lin, 99)) == pytest.approx(-30.0, abs=0.5)


def test_speech_reference_keeps_the_trained_range_on_normalised_audio():
    # speech near the file's peak (a normalised podcast) with silence between: shifting by
    # K = 50 dB must not push the silence under the -80 dB the model was trained on
    rng = np.random.default_rng(1)
    y = (0.5 * rng.standard_normal(20 * 8000)).astype(np.float32)
    y[40000:80000] = 1e-6
    for k in (40.0, 50.0, 60.0):
        f = L.features(y, speech_ref_db=k)
        assert f.min() >= -80.0 and f.max() <= 0.0
        assert (f == -80.0).mean() > 0.2  # the silence sits on the floor


def test_features_do_not_depend_on_the_recording_level():
    rng = np.random.default_rng(2)
    t = np.arange(10 * 8000) / 8000.0
    on = (np.sin(2 * np.pi * 0.7 * t) > -0.2).astype(np.float32)
    y = (on * (0.3 * rng.standard_normal(len(t)) + 0.3 * np.sin(2 * np.pi * 180 * t))).astype(np.float32)
    y += 1e-3 * rng.standard_normal(len(t)).astype(np.float32)  # room noise 60 dB under the speech
    y *= 0.9 / np.abs(y).max()
    for k in (None, 45.0):
        loud = L.features(y, speech_ref_db=k)
        for gain_db in (-20.0, -60.0, -90.0):  # a quiet recording, and one barely there
            quiet = L.features(y * np.float32(10 ** (gain_db / 20)), speech_ref_db=k)
            assert np.abs(quiet - loud).max() < 0.05
    silent = L.features(np.zeros(8000, dtype=np.float32))  # digital silence: no division by zero
    assert silent.shape == (1 + 8000 // L.HOP, 128) and np.isfinite(silent).all()


def test_window_times_are_window_centres():
    times = L.window_times(3, 8)
    step = 8 * L.HOP / L.SR
    assert times[0] == pytest.approx(21.5 * L.HOP / L.SR)
    assert np.diff(times) == pytest.approx([step, step])


def test_instances_are_smoothed_runs_over_the_threshold():
    step = 8 * L.HOP / L.SR
    times = L.window_times(200, 8)
    probs = np.full(200, 0.02)
    probs[100:110] = 0.95  # about 1.9 s of laughter from 19.2 s
    probs[150] = 0.95  # one window: smoothed away
    out = L.instances(probs, times, 0.3, 0.2)
    assert len(out) == 1
    s, e, peak = out[0]
    # the low-pass (0.215 Hz, as the original) widens a run by up to about a second a side
    assert times[100] - 1.0 < s < times[100] and times[109] < e < times[109] + 1.0
    assert 0.3 < peak <= 0.95
    raw = L.instances(probs, times, 0.3, 0.0, cutoff_hz=None)
    assert [(round(a, 3), round(b, 3)) for a, b, _ in raw] == [
        (round(times[100] - step / 2, 3), round(times[109] + step / 2, 3)),
        (round(times[150] - step / 2, 3), round(times[150] + step / 2, 3))]
    assert L.instances(np.zeros(0), np.zeros(0), 0.3, 0.2) == []


def test_resampled_to_8k():
    y = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    assert len(L.to_8k(y, 16000)) == 8000
    assert L.to_8k(y[:8000], 8000) is not None


def test_loading_without_the_weights_names_the_download_script(tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError, match="download_models"):
        L.LaughterDetector.load(L.weights_path(tmp_path), device="cpu")
