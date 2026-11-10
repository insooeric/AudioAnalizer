import numpy as np
import pytest

from audioanalizer.separation import (
    SeparationConfig,
    Separator,
    overlap_spans,
    pitch_prior,
    solo_spans,
    stft,
    two_pitch_tracks,
)

SR = 16000


def _voice(f0: float, sec: float, seed: int, formant: float) -> np.ndarray:
    """A harmonic tone with a vibrato and one formant: a crude, distinct 'voice'."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    f = f0 * (1 + 0.03 * np.sin(2 * np.pi * 4.5 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = np.zeros_like(t)
    for h in range(1, int(3500 // f0)):
        amp = np.exp(-0.5 * ((h * f0 - formant) / 500.0) ** 2) + 0.05
        x += amp * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t + seed) ** 2  # syllable-like level changes
    return (x * env / np.max(np.abs(x)) * 0.3).astype(np.float32)


def _si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    target = (est @ ref) / (ref @ ref) * ref
    return 10 * np.log10((target @ target) / ((est - target) @ (est - target)))


def test_solo_and_overlap_spans():
    segs = [(0.0, 5.0, "A"), (4.0, 9.0, "B"), (8.5, 12.0, "A")]
    assert solo_spans(segs, "A") == [(0.0, 4.0), (9.0, 12.0)]
    assert solo_spans(segs, "B") == [(5.0, 8.5)]
    assert overlap_spans(segs) == [(4.0, 5.0, ("A", "B")), (8.5, 9.0, ("A", "B"))]
    assert overlap_spans(segs, min_sec=0.6) == [(4.0, 5.0, ("A", "B"))]


def test_stft_round_trip_is_exact():
    from audioanalizer.separation import istft

    x = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    assert np.allclose(istft(stft(x), len(x)), x, atol=1e-4)


def test_pitch_prior_and_tracks_find_both_voices():
    low, high = _voice(110, 4, 1, 700), _voice(220 * 1.12, 4, 2, 1500)
    pa = pitch_prior(np.abs(stft(low)), SR)
    pb = pitch_prior(np.abs(stft(high)), SR)
    assert pa is not None and pb is not None
    assert 2 ** pa.mean == pytest.approx(110, rel=0.06)
    assert 2 ** pb.mean == pytest.approx(246, rel=0.06)
    ta, tb = two_pitch_tracks(np.abs(stft(low + high)), SR, [pa, pb])
    va, vb = np.isfinite(ta), np.isfinite(tb)
    assert va.mean() > 0.6 and vb.mean() > 0.5
    assert np.median(ta[va]) == pytest.approx(110, rel=0.06)
    assert np.median(tb[vb]) == pytest.approx(246, rel=0.06)


@pytest.mark.parametrize(("pitch", "shift", "context"),
                         [(False, 0, 0), (True, 0, 0), (False, 77, 0), (False, -101, 0), (False, 33, 2)])
def test_separator_improves_both_voices_in_an_overlap(pitch, shift, context):
    """`shift` samples move the overlap off the STFT frame grid (frames every HOP)."""
    a_solo, b_solo = _voice(120, 6, 3, 600), _voice(210, 6, 4, 1800)
    a_ov, b_ov = _voice(118, 2, 5, 600), _voice(214, 2, 6, 1800)
    lead = np.zeros(SR // 2 + shift, np.float32)
    audio = np.concatenate([lead, a_solo, b_solo, a_ov + b_ov, np.zeros(SR // 2, np.float32)])
    t0 = len(lead) / SR
    ov = (t0 + 12.0, t0 + 14.0)
    segs = [(t0, t0 + 6.0, "A"), (t0 + 6.0, t0 + 12.0, "B"), (*ov, "A"), (*ov, "B")]
    cfg = SeparationConfig(atoms=12, learn_iters=60, separate_iters=60, pitch=pitch,
                           context=context)
    sep = Separator(audio, SR, segs, cfg=cfg)
    assert sep.can_separate(("A", "B"))
    est = sep.separate(*ov, ("A", "B"))
    mix = a_ov + b_ov
    for spk, ref in (("A", a_ov), ("B", b_ov)):
        assert est[spk].shape == ref.shape
        assert _si_sdr(est[spk], ref) > _si_sdr(mix, ref) + 6.0


def test_stack_frames_puts_neighbours_below_and_repeats_edges():
    from audioanalizer.separation import stack_frames

    m = np.arange(12, dtype=float).reshape(2, 6)  # F=2, T=6
    out = stack_frames(m, np.array([0, 3, 5]), 1)
    assert out.shape == (6, 3)
    assert out[:, 0].tolist() == [0, 6, 0, 6, 1, 7]  # left neighbour repeats frame 0
    assert out[:, 1].tolist() == [2, 8, 3, 9, 4, 10]
    assert out[:, 2].tolist() == [4, 10, 5, 11, 5, 11]
    assert np.array_equal(stack_frames(m, np.array([1, 2]), 0), m[:, [1, 2]])


def test_separated_stretch_lines_up_with_the_audio():
    """A lone voice 'separated' from itself comes back sample for sample."""
    x = _voice(140, 8, 9, 900)
    sep = Separator(x, SR, [(0.0, 8.0, "A")], cfg=SeparationConfig(atoms=8, learn_iters=30,
                                                                    separate_iters=30))
    start, end = 3.0 + 37 / SR, 5.0 - 11 / SR
    out = sep.separate(start, end, ("A",))["A"]
    ref = x[round(start * SR) : round(start * SR) + len(out)]
    assert len(out) == round((end - start) * SR)
    assert np.allclose(out, ref, atol=1e-4)


def test_speaker_without_enough_solo_speech_is_not_separable():
    audio = _voice(150, 3, 7, 900)
    sep = Separator(audio, SR, [(0.0, 3.0, "A"), (1.0, 3.0, "B")],
                    cfg=SeparationConfig(atoms=8, learn_iters=20))
    assert not sep.can_separate(("A", "B"))
