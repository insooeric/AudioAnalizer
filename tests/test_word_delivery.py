"""stages/word_delivery.py on synthetic speech: one word said louder, higher and brighter than
the speaker's other words stands out, the others do not, and the accent-group z-scores scale
the same rise by each group's norm."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages.prosody import Prosody
from audioanalizer.pipeline.stages.word_delivery import WordDelivery
from audioanalizer.schema import output as S

SR = 16000
SPK = "SPK_00"
N_WORDS = 14
LOUD = 7  # the word said with force
WORD_SEC, GAP_SEC, T0 = 0.4, 0.06, 0.6
ROOT = Path(__file__).resolve().parents[1]


def _tone(n: int, f0: float, amp: float, tilt_power: float, rng) -> np.ndarray:
    """A harmonic voice-like tone: harmonic k at amplitude k**-tilt_power (smaller = brighter)."""
    t = np.arange(n) / SR
    x = sum(k ** -tilt_power * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
            for k in range(1, int(3800 / f0)))
    env = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.03)  # 30 ms fades
    return amp * env * x / np.max(np.abs(x))


def _ctx(cfg: Config | None = None, overlap_word: int | None = None) -> Context:
    rng = np.random.default_rng(7)
    dur = T0 + N_WORDS * (WORD_SEC + GAP_SEC) + 0.5
    audio = 0.0005 * rng.standard_normal(int(dur * SR))
    words = []
    for j in range(N_WORDS):
        s = T0 + j * (WORD_SEC + GAP_SEC)
        a, n = int(s * SR), int(WORD_SEC * SR)
        loud = j == LOUD
        audio[a: a + n] += _tone(n, 180.0 if loud else 120.0 + 4 * (j % 3), 0.3 if loud else 0.06,
                                 0.6 if loud else 1.2, rng)
        words.append(SttWord(text="word", start_sec=round(s, 3), end_sec=round(s + WORD_SEC, 3),
                             confidence=0.9, speaker_id=SPK))
    ctx = Context(config=cfg or Config.model_free(), input_path=Path("synthetic.wav"))
    ctx.audio, ctx.sample_rate = audio.astype(np.float32), SR
    speech_end = round(words[-1].end_sec + 0.05, 3)
    ctx.diar_segments = [DiarSegment(T0 - 0.05, speech_end, SPK)]
    if overlap_word is not None:
        w = words[overlap_word]
        ctx.diar_segments.append(DiarSegment(w.start_sec - 0.02, w.end_sec + 0.02, "SPK_01"))
    ctx.stt_segments = [SttSegment(T0, speech_end, " ".join(w.text for w in words), "en",
                                   None, None, words=words, speaker_id=SPK)]
    Prosody()(ctx)
    return ctx


@pytest.fixture(scope="module")
def measured() -> Context:
    ctx = _ctx()
    WordDelivery()(ctx)
    return ctx


def test_the_forceful_word_stands_out(measured):
    cells = measured.word_delivery[0]
    assert len(cells) == N_WORDS and all(c is not None for c in cells)
    loud = cells[LOUD]
    others = [c for j, c in enumerate(cells) if j != LOUD]
    assert loud.intensity_rel_db > 10
    assert loud.intensity_z > 3 and loud.f0_z > 3
    assert loud.f0_peak_rel_semitones == pytest.approx(7.0, abs=1.0)  # 180 / 120 Hz
    assert loud.tilt_z > 1  # brighter than the speaker's other words
    assert loud.intensity_contrast_db > 10
    assert loud.is_emphasized is True
    assert all(c.is_emphasized is False for c in others)
    assert max(abs(c.intensity_z) for c in others) < 2
    # the same length every word: no word is drawn out
    assert all(c.duration_ratio == pytest.approx(1.0, abs=0.05) for c in cells)
    assert loud.own_group is None and loud.listener_group is None  # no accent group here


def test_output_carries_the_delivery(measured):
    from audioanalizer.pipeline.stages import assemble

    word = assemble._transcript(measured).segments[0].words[LOUD]
    assert word.delivery is not None and word.delivery.is_emphasized


def test_group_norms_scale_the_same_rise():
    ctx = _ctx()
    norms = json.loads((ROOT / "data" / "norms" / "prosody_by_accent.json").read_text("utf-8"))
    own, listener = "en:us", "en:indian"
    ctx.config.text.listener_groups = {"en": "indian"}
    ctx.affect_by_speaker[SPK].group_relative = S.GroupRelative(
        accent=own, own_group=S.GroupNorm(group=own, speakers=1),
        listener_group=S.GroupNorm(group=listener, speakers=1))
    WordDelivery()(ctx)
    loud = ctx.word_delivery[0][LOUD]
    for name, block in ((own, loud.own_group), (listener, loud.listener_group)):
        mad = norms["groups"][name]["features"]["intensity_mad_db"]["median"]
        assert block.group == name
        assert block.intensity_z == pytest.approx(loud.intensity_rel_db / (1.4826 * mad), abs=0.02)
        f0_mad = norms["groups"][name]["features"]["f0_mad_st"]["median"]
        assert block.f0_z == pytest.approx(loud.f0_peak_rel_semitones / (1.4826 * f0_mad), abs=0.02)


def test_overlapped_word_has_no_measures():
    ctx = _ctx(overlap_word=3)
    WordDelivery()(ctx)
    cell = ctx.word_delivery[0][3]
    assert cell.intensity_peak_db is None and cell.f0_z is None and cell.spectral_tilt_db is None
    assert cell.duration_ratio is not None  # the timing is still the word's
    assert ctx.word_delivery[0][LOUD].is_emphasized is True


def test_off_switch_and_few_words():
    cfg = Config.model_free()
    cfg.prosody.word_delivery = False
    ctx = _ctx(cfg)
    WordDelivery()(ctx)
    assert ctx.word_delivery == {}

    cfg = Config.model_free()
    cfg.prosody.word_min_words = N_WORDS + 1  # too few words for the speaker's statistics
    ctx = _ctx(cfg)
    WordDelivery()(ctx)
    loud = ctx.word_delivery[0][LOUD]
    assert loud.intensity_z is None and loud.emphasis_index is None and loud.is_emphasized is None
    assert loud.intensity_rel_db > 10  # the rise over the baseline needs no word statistics
