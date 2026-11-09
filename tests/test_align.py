from pathlib import Path

import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages.align import Align, align_segments


def _ctx(stt, diar):
    ctx = Context(config=Config.model_free(), input_path=Path("x.mp3"))
    ctx.stt_segments = stt
    ctx.diar_segments = diar
    return ctx


def _words(spec):
    """spec: list of (text, start, end) or (text, start, end, raw)."""
    out = []
    for t, a, b, *raw in spec:
        out.append(SttWord(text=t, start_sec=a, end_sec=b, confidence=0.9, raw=raw[0] if raw else None))
    return out


def _seg(start, end, words, text=None, language="en"):
    return SttSegment(
        start_sec=start,
        end_sec=end,
        text=text or " ".join(w.text for w in words),
        language=language,
        avg_logprob=-0.3,
        no_speech_prob=0.05,
        words=words,
    )


def _spk_text(segments):
    return [(s.speaker_id, s.text) for s in segments]


DIAR = [
    DiarSegment(0.0, 5.0, "SPK_00"),
    DiarSegment(5.0, 8.0, "SPK_01"),
    DiarSegment(10.0, 12.0, "SPK_00"),
]

# SPK_00 holds the floor 0-10 s; SPK_01's "mm-hm" at 6.0-6.5 overlaps it.
NESTED = [DiarSegment(0.0, 10.0, "SPK_00"), DiarSegment(6.0, 6.5, "SPK_01")]


def test_word_takes_speaker_with_most_overlap():
    # word straddles the 5.0 boundary: 0.3 s on SPK_00, 0.1 s on SPK_01
    seg = _seg(4.0, 5.1, _words([("hello", 4.0, 4.6), ("there", 4.7, 5.1)]))
    ctx = _ctx([seg], DIAR)
    Align()(ctx)
    assert len(ctx.stt_segments) == 1
    out = ctx.stt_segments[0]
    assert out.speaker_id == "SPK_00"
    assert [w.speaker_id for w in out.words] == ["SPK_00", "SPK_00"]
    assert not ctx.warnings


def test_segment_is_split_when_speakers_change():
    words = _words(
        [("I", 4.0, 4.2), ("think", 4.3, 4.7), ("so", 4.8, 4.95),
         ("yes", 5.2, 5.5), ("exactly", 5.6, 6.0)]
    )
    seg = _seg(4.0, 6.0, words)
    out = align_segments([seg], DIAR)

    assert len(out) == 2
    first, second = out
    assert first.speaker_id == "SPK_00"
    assert first.text == "I think so"
    assert first.start_sec == 4.0  # keeps the parent's start
    assert first.end_sec == 4.95  # ends with its last word
    assert second.speaker_id == "SPK_01"
    assert second.text == "yes exactly"
    assert second.start_sec == 5.2
    assert second.end_sec == 6.0  # keeps the parent's end
    for s in out:
        assert s.language == "en"
        assert s.avg_logprob == -0.3
        assert s.no_speech_prob == 0.05
        assert all(w.speaker_id == s.speaker_id for w in s.words)


def test_split_preserves_time_order_across_segments():
    seg_a = _seg(4.0, 6.0, _words([("a", 4.0, 4.5), ("b", 5.5, 6.0)]))
    seg_b = _seg(6.5, 7.5, _words([("c", 6.5, 7.0), ("d", 7.0, 7.5)]))
    out = align_segments([seg_b, seg_a], DIAR)
    assert [s.text for s in out] == ["a", "b", "c d"]
    assert [s.speaker_id for s in out] == ["SPK_00", "SPK_01", "SPK_01"]
    starts = [s.start_sec for s in out]
    assert starts == sorted(starts)


def test_word_without_overlap_uses_nearest_within_half_second():
    # gap 8.0-10.0 has no diarization; word at 8.1-8.3 is 0.1 s from SPK_01
    seg = _seg(8.1, 8.3, _words([("um", 8.1, 8.3)]))
    out = align_segments([seg], DIAR)
    assert out[0].words[0].speaker_id == "SPK_01"
    assert out[0].speaker_id == "SPK_01"


def test_word_far_from_any_diar_takes_segment_majority():
    # "far" sits at 9.0-9.1 (1.0 s from both neighbours); the rest is SPK_00
    words = _words([("we", 10.1, 10.3), ("agree", 10.4, 10.9), ("far", 9.0, 9.1)])
    words.sort(key=lambda w: w.start_sec)
    seg = _seg(9.0, 10.9, words)
    out = align_segments([seg], DIAR)
    assert len(out) == 1
    assert [w.speaker_id for w in out[0].words] == ["SPK_00", "SPK_00", "SPK_00"]
    assert out[0].speaker_id == "SPK_00"


# ------------------------------------------------------------- ties in overlapped speech


def test_tie_inside_overlap_goes_to_the_neighbouring_words():
    # "budget" lies inside both SPK_00's turn and SPK_01's backchannel (a tie). It is
    # SPK_00's word: the sentence must not be split around the backchannel.
    words = _words([("so", 5.5, 5.7), ("the", 5.75, 5.95), ("budget", 6.05, 6.45),
                    ("is", 6.6, 6.8), ("fine", 6.85, 7.2)])
    ctx = _ctx([_seg(5.5, 7.2, words)], NESTED)
    Align()(ctx)
    assert _spk_text(ctx.stt_segments) == [("SPK_00", "so the budget is fine")]
    assert not ctx.warnings


def test_tie_at_segment_start_takes_the_next_words_speaker():
    words = _words([("budget", 6.05, 6.45), ("is", 6.6, 6.8), ("fine", 6.85, 7.2)])
    out = align_segments([_seg(6.05, 7.2, words)], NESTED)
    assert _spk_text(out) == [("SPK_00", "budget is fine")]


def test_tie_between_two_speakers_handing_over_keeps_the_previous_one():
    # SPK_00 ends at 6.5 while SPK_01 starts at 6.0: "and" (6.1-6.4) is inside both.
    diar = [DiarSegment(0.0, 6.5, "SPK_00"), DiarSegment(6.0, 12.0, "SPK_01")]
    words = _words([("that's", 5.2, 5.5), ("it", 5.6, 5.9), ("and", 6.1, 6.4),
                    ("now", 6.7, 7.0), ("me", 7.1, 7.4)])
    out = align_segments([_seg(5.2, 7.4, words)], diar)
    assert _spk_text(out) == [("SPK_00", "that's it and"), ("SPK_01", "now me")]


def test_tie_without_neighbours_goes_to_the_best_matching_segment():
    # straddles a speaker change: 0.5 s on each side; SPK_00's 2 s segment matches better
    diar = [DiarSegment(0.0, 2.0, "SPK_00"), DiarSegment(2.0, 10.0, "SPK_01")]
    out = align_segments([_seg(1.5, 2.5, _words([("tie", 1.5, 2.5)]))], diar)
    assert out[0].words[0].speaker_id == "SPK_00"
    # a standalone utterance inside a nested overlap is the nested speaker's backchannel
    out = align_segments([_seg(6.05, 6.45, _words([("mm-hm", 6.05, 6.45)]))], NESTED)
    assert _spk_text(out) == [("SPK_01", "mm-hm")]


# --------------------------------------------------------- short runs inside an overlap


def test_short_run_inside_an_overlap_joins_its_neighbour():
    # SPK_01 starts a backchannel at 9.8 as SPK_00 finishes: "fine" overlaps SPK_01 more
    # (0.4 s vs 0.25 s), but a one-word run inside the overlap is not split off.
    diar = [DiarSegment(0.0, 10.0, "SPK_00"), DiarSegment(9.8, 10.6, "SPK_01")]
    words = _words([("the", 8.9, 9.1), ("budget", 9.15, 9.5), ("is", 9.55, 9.7),
                    ("fine", 9.75, 10.2)])
    out = align_segments([_seg(8.9, 10.2, words)], diar)
    assert _spk_text(out) == [("SPK_00", "the budget is fine")]
    assert all(w.speaker_id == "SPK_00" for w in out[0].words)


def test_short_reply_outside_an_overlap_is_still_split():
    words = _words([("I", 4.0, 4.2), ("think", 4.3, 4.7), ("so", 4.8, 4.95),
                    ("right", 5.2, 5.5)])
    out = align_segments([_seg(4.0, 5.5, words)], DIAR)
    assert _spk_text(out) == [("SPK_00", "I think so"), ("SPK_01", "right")]


# ------------------------------------------------------------------- split segment text


def test_split_text_joins_raw_tokens_without_inserting_spaces():
    # Whisper gives zh words as bare characters (no leading space)
    diar = [DiarSegment(0.0, 2.0, "SPK_00"), DiarSegment(2.0, 4.0, "SPK_01")]
    first, second = "我们明天讨论", "好的没问题。"
    spec = [(c, 0.2 + i * 0.25, 0.4 + i * 0.25, c) for i, c in enumerate(first)]
    spec += [(c, 2.2 + i * 0.25, 2.4 + i * 0.25, c) for i, c in enumerate(second)]
    seg = _seg(0.2, 3.65, _words(spec), text=first + second, language="zh")
    out = align_segments([seg], diar)
    assert _spk_text(out) == [("SPK_00", first), ("SPK_01", second)]


def test_split_text_keeps_raw_spacing_and_falls_back_to_word_texts():
    spec = [("I", 4.0, 4.2, " I"), ("think", 4.3, 4.7, " think"), ("so,", 4.8, 4.95, " so,"),
            ("yes", 5.2, 5.5, " yes"), ("exactly.", 5.6, 6.0, " exactly.")]
    out = align_segments([_seg(4.0, 6.0, _words(spec))], DIAR)
    assert [s.text for s in out] == ["I think so,", "yes exactly."]
    # without a raw token on every word the texts are joined by spaces
    words = _words(spec)
    words[3].raw = None
    out = align_segments([_seg(4.0, 6.0, words)], DIAR)
    assert [s.text for s in out] == ["I think so,", "yes exactly."]


# -------------------------------------------------------------- segments without words


def test_segment_without_words_takes_the_speaker_holding_its_speech():
    seg = _seg(4.75, 7.0, [], text="no words here")
    out = align_segments([seg], DIAR)
    assert out[0].speaker_id == "SPK_01"  # 2.0 s of the 2.25 s of speech
    assert out[0].text == "no words here"


@pytest.mark.parametrize(
    "diar",
    [
        # silence 12-19.8 s is not speech: SPK_00 holds 12.0 of its 12.2 s of speech
        [DiarSegment(0.0, 12.0, "SPK_00"), DiarSegment(19.8, 25.0, "SPK_01")],
        # a backchannel over SPK_00 leaves SPK_00 active through all the speech
        [DiarSegment(0.0, 20.0, "SPK_00"), DiarSegment(6.0, 6.5, "SPK_01")],
    ],
)
def test_wordless_span_dominated_by_one_speaker_is_theirs(diar):
    ctx = _ctx([_seg(0.0, 20.0, [], text="untimed text")], diar)
    Align()(ctx)
    assert ctx.stt_segments[0].speaker_id == "SPK_00"
    assert not ctx.warnings


def test_wordless_span_shared_by_speakers_is_unassigned_with_warning():
    # speech-LLM text the aligner could not time: SPK_00 speaks 12 s of it and SPK_01
    # 7.8 s (61 % / 39 %)
    diar = [DiarSegment(0.0, 12.0, "SPK_00"), DiarSegment(12.2, 20.0, "SPK_01")]
    ctx = _ctx([_seg(0.0, 20.0, [], text="untimed text")], diar)
    Align()(ctx)
    assert ctx.stt_segments[0].speaker_id is None
    assert ctx.stt_segments[0].text == "untimed text"
    assert [w.code for w in ctx.warnings] == ["ALIGN_SPEAKER_AMBIGUOUS"]


def test_segment_without_words_and_no_diar_is_unassigned_with_warning():
    seg = _seg(20.0, 21.0, [], text="orphan")
    ctx = _ctx([seg], DIAR)
    Align()(ctx)
    assert ctx.stt_segments[0].speaker_id is None
    assert [w.code for w in ctx.warnings] == ["ALIGN_UNASSIGNED"]


@pytest.mark.parametrize("span", [(5.0, 5.4), (5.02, 5.38), (4.95, 5.4), (5.05, 5.45), (4.9, 5.3)])
@pytest.mark.parametrize("timed", [True, False])
def test_backchannel_in_overlap_goes_to_its_own_diar_segment_when_edges_differ(span, timed):
    """Review B2: "yeah" inside A's long turn went to A unless its timing nested inside
    B's diar segment exactly; pyannote and word edges never agree to 50 ms."""
    diar = [DiarSegment(0.0, 10.0, "A"), DiarSegment(5.0, 5.4, "B")]
    s, e = span
    words = [SttWord("yeah", s, e, 0.9)] if timed else []
    seg = SttSegment(s, e, "yeah", "en", -0.1, 0.01, words)
    (out,) = align_segments([seg], diar)
    if timed or span != (4.9, 5.3):
        assert out.speaker_id == "B"
    else:  # B holds 75 % of the speech in it, under the 80 % a wordless segment needs
        assert out.speaker_id is None
