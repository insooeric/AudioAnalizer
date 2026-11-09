from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config, MainSpeakerWeights
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment
from audioanalizer.pipeline.stages.interaction import InteractionStage
from audioanalizer.pipeline.stages.main_speaker import MainSpeaker, raw_score
from audioanalizer.schema import output as S

_RATIOS = {"question_ratio", "answer_ratio", "backchannel_ratio"}


def _seg(spk, s, e, text, lang="en"):
    return SttSegment(s, e, text, lang, -0.2, 0.01, [], spk)


def _ranked(diar, segs=(), lang="en"):
    ctx = Context(config=Config.model_free(), input_path=Path("x.wav"))
    ctx.audio = np.zeros(16000 * 60, dtype=np.float32)
    ctx.language = S.LanguageInfo(
        primary=lang, primary_confidence=1.0, code_switching_detected=False,
        distribution={lang: 1.0},
    )
    ctx.diar_segments = [DiarSegment(s, e, spk) for spk, s, e in diar]
    ctx.stt_segments = list(segs)
    InteractionStage()(ctx)
    MainSpeaker()(ctx)
    return {c.speaker_id: c for c in ctx.main_speaker_candidates}


def _signals(**over):
    base = {
        "speech_share": 1.0, "turn_share": 1.0, "longest_monologue_sec": 180.0,
        "question_ratio": None, "answer_ratio": None, "transition_centrality": 1.0,
        "spoke_first": True, "spoke_last": True, "backchannel_ratio": None,
    }
    return S.MainSpeakerSignals(**(base | over))


def test_ratios_none_without_transcript():
    # finding acoustic-tier-zero-signals
    cands = _ranked([("A", 0, 20), ("B", 21, 25), ("A", 26, 40)])
    for c in cands.values():
        assert c.signals.question_ratio is None
        assert c.signals.answer_ratio is None
        assert c.signals.backchannel_ratio is None
        assert set(c.signals_missing) == _RATIOS
    assert cands["A"].rank == 1


def test_missing_weights_are_renormalised_per_sign():
    w = MainSpeakerWeights()
    # every positive signal at its maximum, no ratio computed: the full positive total
    raw, missing = raw_score(_signals(), w)
    assert set(missing) == _RATIOS
    assert raw == pytest.approx(1.0)
    # question_ratio computed: it carries the whole negative total (-0.10 - 0.10)
    raw, missing = raw_score(_signals(question_ratio=1.0), w)
    assert set(missing) == {"answer_ratio", "backchannel_ratio"}
    assert raw == pytest.approx(1.0 - 0.2)
    # nothing missing: the plain weighted sum
    raw, missing = raw_score(
        _signals(question_ratio=0.5, answer_ratio=1.0, backchannel_ratio=0.0), w
    )
    assert missing == []
    assert raw == pytest.approx(1.0 - 0.05)


def test_rank_follows_raw_score_when_scores_clip_to_zero():
    # finding main-speaker-score-clipping-ties: two listeners, both raw < 0
    diar = [("A", 0, 40), ("B", 5.0, 5.3), ("C", 10, 10.5), ("C", 20, 20.5), ("C", 30, 30.5)]
    segs = [
        _seg("A", 0, 40, "Here is the full quarterly review for everyone."),
        _seg("B", 5.0, 5.3, "Yeah."),
        _seg("C", 10, 10.5, "Yeah."),
        _seg("C", 20, 20.5, "Right."),
        _seg("C", 30, 30.5, "Okay."),
    ]
    cands = _ranked(diar, segs)
    b, c = cands["B"], cands["C"]
    assert b.score == 0.0 and c.score == 0.0
    assert c.raw_score > b.raw_score > -1.0
    assert c.rank == 2 and b.rank == 3       # by raw score, not by speaker id
    assert b.signals.backchannel_ratio == 1.0 and c.signals.backchannel_ratio == 1.0
    assert 0.0 <= cands["A"].score <= 1.0 and cands["A"].rank == 1


def test_question_ratio_does_not_depend_on_stt_segmentation():
    # finding question-ratio-per-segment: one question in one turn, cut 1 or 3 ways
    diar = [("A", 0, 10), ("B", 10.5, 16), ("A", 16.5, 30)]
    a_segs = [_seg("A", 0, 10, "That was the plan."), _seg("A", 16.5, 30, "Yes, right now.")]
    one = [a_segs[0], _seg("B", 10.5, 16, "Hello everyone, thanks for coming, can we start?"),
           a_segs[1]]
    three = [a_segs[0], _seg("B", 10.5, 12, "Hello everyone."),
             _seg("B", 12, 14, "Thanks for coming."), _seg("B", 14, 16, "Can we start?"),
             a_segs[1]]
    r1, r3 = _ranked(diar, one)["B"].signals, _ranked(diar, three)["B"].signals
    assert r1.question_ratio == r3.question_ratio == 1.0


def test_answer_outside_own_turns_counts_as_a_contribution():
    # B's only contribution is a short answer the turn layer treats as listener feedback
    cands = _ranked(
        [("A", 0, 3), ("B", 3.15, 3.85), ("A", 3.95, 9.0)],
        [
            _seg("A", 0, 3, "Should we ship on Friday?"),
            _seg("B", 3.15, 3.85, "No, Monday."),
            _seg("A", 3.95, 9.0, "Okay, then we move the release."),
        ],
    )
    b = cands["B"].signals
    assert b.turn_share == 0.0
    assert b.answer_ratio == 1.0 and b.backchannel_ratio == 0.0
    assert cands["B"].signals_missing == []
