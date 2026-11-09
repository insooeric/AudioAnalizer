from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import interaction as interaction_mod
from audioanalizer.pipeline.stages.interaction import (
    TOPIC_MIN_SEGMENTS,
    InteractionStage,
    build_turns,
    gini,
)
from audioanalizer.pipeline.stages.main_speaker import MainSpeaker
from audioanalizer.schema import output as S
from audioanalizer.text.lexicons import Lexicons


def _seg(spk, s, e, text, lang="ko"):
    words = []
    toks = text.split()
    if toks:
        step = (e - s) / len(toks)
        for i, t in enumerate(toks):
            words.append(SttWord(t, s + i * step, s + (i + 1) * step, 0.9, spk))
    return SttSegment(s, e, text, lang, -0.2, 0.01, words, spk)


def _context(diar, segs=(), lang="ko", duration_sec=60):
    ctx = Context(config=Config.model_free(), input_path=Path("x.mp3"))
    ctx.audio = np.zeros(16000 * duration_sec, dtype=np.float32)
    ctx.language = S.LanguageInfo(
        primary=lang, primary_confidence=1.0, code_switching_detected=False,
        distribution={lang: 1.0},
    )
    ctx.diar_segments = [DiarSegment(s, e, spk) for spk, s, e in diar]
    ctx.stt_segments = list(segs)
    return ctx


def _run(diar, segs=(), lang="ko", measurable=True):
    ctx = _context(diar, segs, lang)
    ctx.overlap_measurable = measurable
    InteractionStage()(ctx)
    return ctx


def _turns(ctx):
    return [(t.speaker_id, t.start_sec, t.end_sec) for t in ctx.turns]


def _transitions(ctx):
    return {(t.from_, t.to): t.count for t in ctx.conversation.turn_transitions}


# A: host-like long turns, B: asks questions, C: backchannels only
_DIAR = [
    ("SPK_00", 0.0, 10.0),
    ("SPK_01", 10.3, 12.0),
    ("SPK_00", 12.3, 22.0),
    ("SPK_02", 15.0, 15.5),   # backchannel inside A's turn
    ("SPK_01", 21.5, 23.5),   # overlaps A's tail -> interrupts A
    ("SPK_00", 24.0, 40.0),
    ("SPK_02", 30.0, 30.4),   # backchannel inside A's turn
    ("SPK_01", 41.0, 42.0),
]


def _segments():
    return [
        _seg("SPK_00", 0.0, 10.0, "오늘 안건은 배포 일정입니다. 세 가지를 정리하겠습니다."),
        _seg("SPK_01", 10.3, 12.0, "언제까지 끝나나요?"),
        _seg("SPK_00", 12.3, 22.0, "다음 주 금요일까지 끝낼 예정입니다. 테스트는 수요일에 시작합니다."),
        _seg("SPK_02", 15.0, 15.5, "네"),
        _seg("SPK_01", 21.5, 23.5, "그러면 QA 인원은 충분한가요?"),
        _seg("SPK_00", 24.0, 40.0, "QA는 두 명 추가로 배정했습니다. 질문 더 있으신가요?"),
        _seg("SPK_02", 30.0, 30.4, "음"),
        _seg("SPK_01", 41.0, 42.0, "없습니다."),
    ]


def test_gini():
    assert gini([1, 1, 1]) == 0.0
    assert gini([0, 0, 1]) > 0.6


def test_interaction_and_main_speaker():
    ctx = _run(_DIAR, _segments())
    conv = ctx.conversation
    assert conv.speaker_count == 3
    a, b, c = (ctx.interaction_by_speaker[s] for s in ("SPK_00", "SPK_01", "SPK_02"))
    assert b.questions_asked == 2 and b.questions_received == 1
    assert a.questions_asked == 1 and a.questions_received == 2
    assert b.interruptions_made == 1 and a.interruptions_received == 1
    assert a.yielded_turn_count == 1 and a.held_turn_through_overlap_count == 0
    assert c.backchannels_given == 2 and a.backchannels_received == 2
    assert conv.turn_count == 6              # C's listener contributions are not turns
    assert conv.response_latency.count == 4
    assert conv.response_latency.mean_sec == pytest.approx(0.525)

    MainSpeaker()(ctx)
    ranked = [c.speaker_id for c in ctx.main_speaker_candidates]
    assert ranked == ["SPK_00", "SPK_01", "SPK_02"]
    top = ctx.main_speaker_candidates[0]
    assert top.signals.spoke_first and top.signals.speech_share > 0.6
    assert ctx.main_speaker_candidates[-1].signals.backchannel_ratio == 1.0


# ------------------------------------------------------------------ turn layer


def test_build_turns_merges_pauses_but_not_lapses_or_other_turns():
    """SCHEMA: a turn runs on across gaps no other speaker takes a turn in; a pause of a
    few seconds does not end it, a lapse of turn_lapse_sec (10 s) does."""
    turns = build_turns(
        [DiarSegment(0, 1, "A"), DiarSegment(1.3, 2, "A"), DiarSegment(5, 6, "A"),
         DiarSegment(20, 21, "A"), DiarSegment(22, 25, "B"), DiarSegment(26, 27, "A")],
        merge_gap_sec=1.0, backchannel_max_sec=1.5, resume_within_sec=1.0, lapse_sec=10.0,
    )
    assert [(t.speaker_id, t.start_sec, t.end_sec) for t in turns] == [
        ("A", 0, 6), ("A", 20, 21), ("B", 22, 25), ("A", 26, 27)]


def test_answer_with_pauses_is_one_long_turn():
    """Four ~60 s answers paused every 9 s are four turns, not 24 (review B5)."""
    diar = []
    t = 0.0
    for _ in range(4):
        diar.append(DiarSegment(t, t + 3.0, "B"))  # the question
        t += 3.5
        start = t
        while t < start + 60.0:
            diar.append(DiarSegment(t, t + 9.0, "A"))
            t += 9.0 + 1.2
        t += 0.5
    turns = build_turns(diar, merge_gap_sec=1.0, backchannel_max_sec=1.5,
                        resume_within_sec=1.0, lapse_sec=10.0)
    a = [x for x in turns if x.speaker_id == "A"]
    assert len(a) == 4 and min(x.end_sec - x.start_sec for x in a) > 55.0


def test_okay_after_a_long_answer_is_no_backchannel_to_the_old_question():
    """B asks (0-3), A answers (3.5-40), pauses, says "Okay." (41.2-41.7), B speaks at
    42.2: the "Okay." is A's, not feedback to B's 37 s old turn (review B4)."""
    turns = build_turns(
        [DiarSegment(0, 3, "B"), DiarSegment(3.5, 40, "A"), DiarSegment(41.2, 41.7, "A"),
         DiarSegment(42.2, 50, "B")],
        merge_gap_sec=1.0, backchannel_max_sec=1.5, resume_within_sec=1.0, lapse_sec=10.0,
    )
    assert [(t.speaker_id, t.start_sec, t.end_sec) for t in turns] == [
        ("B", 0, 3), ("A", 3.5, 41.7), ("B", 42.2, 50)]


def test_holder_word_between_listener_feedback_keeps_the_floor():
    """B holds the floor; A's "mm-hmm" and "yeah" around B's "Right." do not make the
    "Right." a backchannel B gave to A (review B4)."""
    turns = build_turns(
        [DiarSegment(0, 5.5, "A"), DiarSegment(6, 20.5, "B"), DiarSegment(20.5, 20.85, "A"),
         DiarSegment(20.9, 21.5, "B"), DiarSegment(21.55, 21.9, "A"), DiarSegment(22, 40, "B")],
        merge_gap_sec=1.0, backchannel_max_sec=1.5, resume_within_sec=1.0, lapse_sec=10.0,
    )
    assert [(t.speaker_id, t.start_sec, t.end_sec) for t in turns] == [("A", 0, 5.5), ("B", 6, 40)]


def test_short_reply_in_a_pause_is_no_phantom_overlap():
    # finding turn-bridging-phantom-overlap (a): no overlap at all in this diarization
    ctx = _run([("A", 0, 5), ("B", 5.1, 5.8), ("A", 5.9, 10)])
    assert _turns(ctx) == [("A", 0, 10)]     # B's 0.7 s bridges A's turn: listener feedback
    assert ctx.conversation.overlap_sec == 0.0
    a, b = ctx.interaction_by_speaker["A"], ctx.interaction_by_speaker["B"]
    assert a.held_turn_through_overlap_count == 0
    assert b.overlap_ratio_of_own_speech == 0.0


def test_another_speakers_turn_in_the_gap_splits_the_turn():
    # A's 0.8 s gap would merge, but B takes a 1.6 s turn in it
    ctx = _run([("A", 0, 5), ("B", 4.0, 5.6), ("A", 5.8, 10)])
    assert _turns(ctx) == [("A", 0, 5), ("B", 4.0, 5.6), ("A", 5.8, 10)]
    assert _transitions(ctx) == {("A", "B"): 1, ("B", "A"): 1}


def test_overlap_is_time_with_two_or_more_speakers():
    # finding turn-bridging-phantom-overlap (c): three-way overlap is counted once
    ctx = _run([("A", 0, 5), ("A", 5.8, 10), ("B", 5.0, 5.6), ("C", 5.2, 5.7)])
    assert ctx.conversation.overlap_sec == pytest.approx(0.4)
    for spk in ("B", "C"):
        inter = ctx.interaction_by_speaker[spk]
        assert inter.overlap_sec == pytest.approx(0.4)
        assert inter.overlap_ratio_of_own_speech <= 1.0


def test_backchannel_overlap_is_counted():
    # finding backchannel-overlap-not-counted: C's '네' / '음' overlap A
    ctx = _run(_DIAR, _segments())
    assert ctx.conversation.overlap_sec == pytest.approx(1.4)
    assert ctx.interaction_by_speaker["SPK_02"].overlap_sec == pytest.approx(0.9)


def test_turn_layer_is_identical_with_and_without_transcript():
    # finding tier-a-turn-metrics-depend-on-stt
    with_tx = _run(_DIAR, _segments())
    without = _run(_DIAR)
    assert _turns(with_tx) == _turns(without)
    keys = ("turn_count", "mean_turn_sec", "turn_transitions", "response_latency",
            "overlap_sec", "overlap_ratio", "interruption_matrix")
    a, b = with_tx.conversation.model_dump(), without.conversation.model_dump()
    assert {k: a[k] for k in keys} == {k: b[k] for k in keys}
    acoustic = ("interruptions_made", "interruptions_received", "overlap_sec",
                "overlap_ratio_of_own_speech", "mean_response_latency_sec",
                "yielded_turn_count", "held_turn_through_overlap_count")
    for spk in with_tx.speaker_ids:
        x = with_tx.interaction_by_speaker[spk].model_dump()
        y = without.interaction_by_speaker[spk].model_dump()
        assert {k: x[k] for k in acoustic} == {k: y[k] for k in acoustic}


def test_nested_turn_takes_no_floor():
    # finding latency-from-nested-turn: B's 3 s turn sits inside A's 20 s turn
    ctx = _run([("A", 0, 20), ("B", 5, 8), ("C", 21, 25)])
    assert _transitions(ctx) == {("A", "C"): 1}
    lat = ctx.conversation.response_latency
    assert (lat.mean_sec, lat.median_sec, lat.p90_sec, lat.count) == (1.0, 1.0, 1.0, 1)
    assert ctx.interaction_by_speaker["C"].mean_response_latency_sec == 1.0
    assert ctx.interaction_by_speaker["A"].held_turn_through_overlap_count == 1


def test_overlap_that_a_outlasts_is_held_not_an_interruption():
    # finding interruption-without-yield: A ends 1.8 s after B starts (within the yield
    # window) but B stopped first, at 9.9: A finished its turn, so A held the floor
    ctx = _run([("A", 0, 10), ("B", 8.2, 9.9), ("B", 12, 15)])
    a, b = ctx.interaction_by_speaker["A"], ctx.interaction_by_speaker["B"]
    assert b.interruptions_made == 0 and a.yielded_turn_count == 0
    assert a.held_turn_through_overlap_count == 1


def test_interruption_when_a_yields():
    ctx = _run([("A", 0, 10), ("B", 9.0, 13)])
    a, b = ctx.interaction_by_speaker["A"], ctx.interaction_by_speaker["B"]
    assert b.interruptions_made == 1 and a.interruptions_received == 1
    assert a.yielded_turn_count == 1 and a.held_turn_through_overlap_count == 0
    assert ctx.conversation.interruption_matrix == {"A": {"B": 0}, "B": {"A": 1}}


def test_no_latency_is_none_not_zero():
    # finding latency-zero-placeholder: a single speaker has no transition
    ctx = _run([("A", 0, 30), ("A", 45, 60)])  # a 15 s lapse: two turns
    lat = ctx.conversation.response_latency
    assert (lat.mean_sec, lat.median_sec, lat.p90_sec, lat.count) == (None, None, None, 0)
    assert ctx.conversation.mean_turn_sec == 22.5


def test_no_speakers_has_no_turn_length():
    ctx = _run([])
    assert ctx.conversation.turn_count == 0
    assert ctx.conversation.mean_turn_sec is None
    assert ctx.conversation.response_latency.mean_sec is None


def test_overlap_not_measurable_gives_none():
    # finding simple-diar-no-overlap-zero
    ctx = _run([("A", 0, 10), ("B", 9.0, 13)], measurable=False)
    conv = ctx.conversation
    assert conv.overlap_sec is None and conv.overlap_ratio is None
    assert conv.interruption_matrix is None
    for inter in ctx.interaction_by_speaker.values():
        assert inter.interruptions_made is None and inter.interruptions_received is None
        assert inter.overlap_sec is None and inter.overlap_ratio_of_own_speech is None
        assert inter.yielded_turn_count is None
        assert inter.held_turn_through_overlap_count is None
    assert _transitions(ctx) == {("A", "B"): 1}    # turn-taking is still measured


# ------------------------------------------------------------- transcript layer


def test_answer_to_a_question_is_not_a_backchannel():
    # finding answers-flagged-as-backchannels: 'Yes.' bridges A's turn but answers A
    ctx = _run(
        [("A", 0, 2.0), ("B", 2.3, 2.7), ("A", 3.0, 6.0)],
        [
            _seg("A", 0, 2.0, "Did you finish the report?", "en"),
            _seg("B", 2.3, 2.7, "Yes.", "en"),
            _seg("A", 3.0, 6.0, "Great, send it to me.", "en"),
        ],
        lang="en",
    )
    assert ctx.segment_flags[1]["is_backchannel"] is False
    assert ctx.segment_flags[1]["is_answer"] is True
    b = ctx.interaction_by_speaker["B"]
    assert b.questions_received == 1 and b.backchannels_given == 0
    assert ctx.interaction_by_speaker["A"].backchannels_received == 0


def test_answer_overlapping_the_question_end_is_credited():
    # finding question-attribution-skips-early-answers
    ctx = _run(
        [("A", 10, 12), ("B", 11.5, 14), ("C", 30, 32)],
        [
            _seg("A", 10, 12, "Can you do Tuesday?", "en"),
            _seg("B", 11.5, 14, "Tuesday works for me, yes.", "en"),
            _seg("C", 30, 32, "Next item, please.", "en"),
        ],
        lang="en",
    )
    assert ctx.interaction_by_speaker["B"].questions_received == 1
    assert ctx.interaction_by_speaker["C"].questions_received == 0


def test_backchannel_bridging_another_turn():
    # finding backchannel-lexicon-answers-and-dead-entries: context rule
    diar = [("A", 0, 5), ("B", 5.2, 5.6), ("A", 6.2, 10)]
    segs = [
        _seg("A", 0, 5, "We moved the launch to March.", "en"),
        _seg("B", 5.2, 5.6, "Yeah.", "en"),
        _seg("A", 6.2, 10, "Marketing needs the extra weeks.", "en"),
    ]
    ctx = _run(diar, segs, lang="en")
    assert ctx.segment_flags[1]["is_backchannel"] is True
    assert ctx.interaction_by_speaker["A"].backchannels_received == 1

    # A resumes 1.6 s later: B's 'Yeah.' is a turn of its own, not feedback
    diar[2] = ("A", 7.2, 10)
    segs[2] = _seg("A", 7.2, 10, "Marketing needs the extra weeks.", "en")
    ctx = _run(diar, segs, lang="en")
    assert ctx.segment_flags[1]["is_backchannel"] is False
    assert ("B", 5.2, 5.6) in _turns(ctx)


def test_backchannel_text_comes_from_the_lexicon_module(monkeypatch):
    # finding backchannel-lexicon-phrases-never-match: matching is Lexicons' job
    seen = []

    def fake(self, text, lang):
        seen.append((text, lang))
        return text == "I see."

    monkeypatch.setattr(Lexicons, "is_backchannel_text", fake)
    diar = [("A", 0, 10), ("B", 3, 3.5), ("B", 6, 6.5)]
    segs = [
        _seg("A", 0, 10, "The plan has three phases.", "en"),
        _seg("B", 3, 3.5, "I see.", "en"),
        _seg("B", 6, 6.5, "Hmm, odd.", "en"),
    ]
    ctx = _run(diar, segs, lang="en")
    assert ("I see.", "en") in seen
    assert ctx.segment_flags[1]["is_backchannel"] is True
    assert ctx.segment_flags[2]["is_backchannel"] is False


def test_question_is_never_a_backchannel():
    # finding question-also-backchannel: a short clarifying question inside A's turn
    ctx = _run(
        [("A", 0, 10), ("A", 10.5, 20), ("B", 4, 5), ("B", 21, 24)],
        [
            _seg("A", 0, 10, "The budget is split over four lines.", "en"),
            _seg("B", 4, 5, "Which budget line?", "en"),
            _seg("A", 10.5, 20, "Mostly the second one.", "en"),
            _seg("B", 21, 24, "Thanks, that helps a lot.", "en"),
        ],
        lang="en",
    )
    assert ctx.segment_flags[1]["is_question"] is True
    assert ctx.segment_flags[1]["is_backchannel"] is False
    b = ctx.interaction_by_speaker["B"]
    assert b.questions_asked == 1 and b.backchannels_given == 0
    MainSpeaker()(ctx)
    sig = next(c.signals for c in ctx.main_speaker_candidates if c.speaker_id == "B")
    assert sig.backchannel_ratio == 0.0


def test_question_uses_lexicons_terminal_punctuation():
    # finding question-suffix-ignores-punctuation: '.' wins over the ko suffix '까'
    ctx = _run(
        [("A", 0, 3), ("B", 3.5, 6)],
        [_seg("A", 0, 3, "비가 오니까."), _seg("B", 3.5, 6, "내일 회의는 몇 시예요?")],
    )
    assert ctx.segment_flags[0]["is_question"] is False
    assert ctx.segment_flags[1]["is_question"] is True
    assert not hasattr(interaction_mod, "is_question")


def test_question_and_backchannel_counts_none_without_transcript():
    # finding acoustic-tier-zero-signals
    ctx = _run(_DIAR)
    for inter in ctx.interaction_by_speaker.values():
        assert inter.questions_asked is None and inter.questions_received is None
        assert inter.backchannels_given is None and inter.backchannels_received is None
    # only the speaker without a transcript segment is None when others have one
    segs = [s for s in _segments() if s.speaker_id != "SPK_02"]
    ctx = _run(_DIAR, segs)
    assert ctx.interaction_by_speaker["SPK_02"].backchannels_given is None
    assert ctx.interaction_by_speaker["SPK_01"].questions_asked == 2


def test_topic_boundaries_none_when_not_computed():
    # finding topic-boundaries-docstring-mismatch
    def segs(n):
        return [_seg("A", i * 5.0, i * 5.0 + 4.0, f"topic sentence number {i}.", "en")
                for i in range(n)]

    diar = [("A", 0, 60)]
    few = _run(diar, segs(TOPIC_MIN_SEGMENTS - 1), lang="en").conversation
    assert few.topic_boundaries_sec == [] and few.topic_boundary_method is None
    enough = _run(diar, segs(TOPIC_MIN_SEGMENTS), lang="en").conversation
    assert enough.topic_boundary_method == "texttiling-lite"
    assert enough.topic_boundaries_sec[0] == 0.0


def test_stage_declares_what_it_reads_and_writes():
    # finding undeclared-stage-reads
    assert "language" in InteractionStage.requires
    assert "segment_flags" in InteractionStage.provides


def test_floor_holders_own_word_between_feedback_is_not_a_backchannel():
    """Transcript layer of review B4: B's "Right." inside B's own turn, with A's "mm-hmm"
    and "yeah" around it, is not a backchannel B gave A."""
    diar = [("A", 0, 5.5), ("B", 6, 20.5), ("A", 20.5, 20.85), ("B", 20.9, 21.5),
            ("A", 21.55, 21.9), ("B", 22, 40)]
    segs = [_seg("A", 0, 5.5, "So what happened next?", "en"),
            _seg("B", 6, 20.5, "Well we tried the new process and it worked out fine", "en"),
            _seg("A", 20.5, 20.85, "Mm-hmm.", "en"),
            _seg("B", 20.9, 21.5, "Right.", "en"),
            _seg("A", 21.55, 21.9, "Yeah.", "en"),
            _seg("B", 22, 40, "and then we shipped it to every customer", "en")]
    ctx = _run(diar, segs, lang="en")
    assert ctx.segment_flags[3]["is_backchannel"] is False
    assert ctx.segment_flags[2]["is_backchannel"] is True and ctx.segment_flags[4]["is_backchannel"] is True
    assert ctx.interaction_by_speaker["B"].backchannels_given == 0


def test_a_lapse_is_no_response_latency():
    ctx = _run([("A", 0, 10), ("B", 10.5, 20), ("A", 65, 70)])  # 45 s of music before A
    lat = ctx.conversation.response_latency
    assert lat.count == 1 and lat.mean_sec == 0.5
    assert _transitions(ctx) == {("A", "B"): 1, ("B", "A"): 1}


def test_touching_edges_without_overlap_measurement_are_no_zero_latency():
    ctx = _run([("A", 0, 10), ("B", 10.0, 20), ("A", 20.4, 30)], measurable=False)
    lat = ctx.conversation.response_latency
    assert lat.count == 1 and lat.mean_sec == 0.4
