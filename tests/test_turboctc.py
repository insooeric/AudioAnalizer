"""The TurboCTC backend (``pipeline.stages.turboctc``) without weights: the words of a CTC path,
its batches and (with torch) its features."""

from __future__ import annotations

import types

import numpy as np
import pytest

from audioanalizer.pipeline.stages import turboctc as T

SR = 16000
PIECES = ["<blank>", "▁He", "llo", ",", "▁", "wor", "ld", ".", "<|en|>", "▁it", "'", "s", "ll"]


def _bare() -> T.TurboCtc:
    m = object.__new__(T.TurboCtc)
    m.tok = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "".join(
        PIECES[i] for i in ids).replace("▁", " ").strip())
    m._pieces, m._blank = PIECES, 0
    return m


def _path(*spec):
    """(piece, frames, probability) -> ids and probabilities, a frame each."""
    ids = [PIECES.index(p) for p, n, _ in spec for _ in range(n)]
    return ids, np.asarray([x for _, n, x in spec for x in [x] * n], dtype=np.float32)


def test_words_are_what_a_ctc_path_spells():
    words = _bare()._words(*_path(
        ("<blank>", 2, 1), ("<|en|>", 1, 1), ("▁He", 2, 0.9), ("<blank>", 1, 1), ("llo", 1, 0.6),
        (",", 1, 0.7), ("<blank>", 3, 1), ("▁", 1, 0.8), ("wor", 1, 0.95), ("ld", 3, 0.99), (".", 1, 0.5)))
    assert [w.text for w in words] == [" Hello,", " world."]
    assert [(round(w.start, 2), round(w.end, 2)) for w in words] == [(0.24, 0.56), (0.96, 1.28)]
    assert [w.probability for w in words] == pytest.approx([0.6, 0.5])  # its least sure token's


def test_a_token_said_twice_needs_a_blank_between_and_marks_are_no_words():
    m = _bare()
    twice = m._words(*_path(("▁it", 2, 1), ("▁it", 1, 1), ("<blank>", 1, 1), ("▁it", 1, 1)))
    assert [w.text for w in twice] == [" it", " it"]
    words = m._words(*_path(
        ("▁", 1, 1), (",", 1, 0.9), ("▁it", 1, 0.8), ("'", 1, 1), ("s", 1, 1), ("▁", 1, 1), (".", 1, 1)))
    assert [w.text for w in words] == [" ,it's."]
    assert m._words(*_path(("<blank>", 5, 1))) == []


def test_clips_are_read_longest_first_up_to_240_seconds_together(monkeypatch):
    m, seen = _bare(), []

    def batch(clips):
        seen.append([len(c) // SR for c in clips])
        return [[T.M.WhisperWord(f" {len(c) // SR}", 0, 1, 1.0)] for c in clips]

    monkeypatch.setattr(m, "_batch", batch, raising=False)
    sec = [3, 100, 70, 80, 5]
    out = m.read([np.zeros(s * SR, np.float32) for s in sec], SR)
    assert [w[0].text for w in out] == [f" {s}" for s in sec]
    assert seen == [[100, 80], [70, 5, 3]]
    assert m.read([], SR) == []
    with pytest.raises(ValueError, match="16000"):
        m.read([np.zeros(8000, np.float32)], 8000)


def test_a_clips_features_are_its_own():
    torch = pytest.importorskip("torch")
    audio_utils = pytest.importorskip("transformers.audio_utils")
    m = object.__new__(T.TurboCtc)
    m.device, m._window = "cpu", torch.hann_window(400)
    m._mels = torch.from_numpy(np.asarray(audio_utils.mel_filter_bank(
        num_frequency_bins=257, num_mel_filters=80, min_frequency=0.0, max_frequency=8000.0,
        sampling_rate=SR, norm=None, mel_scale="htk"), dtype=np.float32).T)
    rng = np.random.default_rng(0)
    long, short = (0.1 * rng.standard_normal(n).astype(np.float32) for n in (SR * 2, SR + 170))
    both, mask = m._features([long, short])
    assert both.shape == (2, 100, 320) and mask.sum(1).tolist() == [100, 51]
    alone, own = m._features([short])
    assert own.sum() == 51 and alone.shape == (1, 51, 320)
    assert torch.allclose(alone[0, :50], both[1, :50], atol=1e-5)  # the last pair's slope reaches past it
    # two frames of 80 mels and their slopes, the first frame's first
    frames = both[0].reshape(200, 160)
    mel = frames[:, :80]
    assert torch.allclose(frames[1:-1, 80:], (mel[2:] - mel[:-2]) / 2, atol=1e-5)
    assert mel.max() - mel.min() <= 2.0 + 1e-5  # 8 of log10 at most, over 4
