"""Stage speaker_stt (Pandemonium or DiCoW per diarized speaker): masks, windows, borrowed format,
gating, and the stage end to end with a stand-in model. The FDDT tests need torch and safetensors."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import speaker_stt as T
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.align import Align

SR = 16000


def _w(text, a, b, raw=None):
    return SttWord(text=text, start_sec=a, end_sec=b, confidence=0.9, raw=raw)


def _seg(words, language="en"):
    return SttSegment(start_sec=words[0].start_sec, end_sec=words[-1].end_sec,
                      text=" ".join(w.text for w in words), language=language, avg_logprob=-0.2,
                      no_speech_prob=0.01, words=words, model="granite:x")


# ------------------------------------------------------------------- masks and windows


def test_stno_mask_classes_partition_every_frame():
    act = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 0, 0]], dtype=np.float32)
    m = T.stno_mask(act, 0)
    assert m.shape == (4, 5)
    assert np.allclose(m.sum(axis=0), 1.0)
    #            silence      target alone   others alone   overlap
    assert m[:, 0].tolist() == [0, 1, 0, 0]
    assert m[:, 1].tolist() == [0, 0, 0, 1]
    assert m[:, 2].tolist() == [0, 0, 1, 0]
    assert m[:, 3].tolist() == [1, 0, 0, 0]
    assert m[:, 4].tolist() == [0, 1, 0, 0]
    assert T.stno_mask(act, 1)[:, 2].tolist() == [0, 1, 0, 0]


def test_stno_mask_single_speaker():
    m = T.stno_mask(np.array([[0, 1]], dtype=np.float32), 0)
    assert m[:, 0].tolist() == [1, 0, 0, 0] and m[:, 1].tolist() == [0, 1, 0, 0]


def test_activity_frames_from_window_start():
    diar = [DiarSegment(10.0, 10.1, "A"), DiarSegment(10.04, 10.2, "B"), DiarSegment(0, 1, "C")]
    act = T.activity(diar, ["A", "B"], 10.0, 10)
    assert act[0].tolist() == [1] * 5 + [0] * 5
    assert act[1].tolist() == [0, 0] + [1] * 8


def test_speaker_windows_merge_pack_and_cut():
    audio = np.random.default_rng(0).normal(0, 0.1, 120 * SR).astype(np.float32)
    spans = [(1.0, 3.0), (3.5, 6.0), (20.0, 25.0), (40.0, 100.0)]
    wins = T.speaker_windows(spans, audio, SR, max_sec=30.0, merge_gap=2.0, pad=0.3)
    assert all(b - a <= 30.0 + 1e-6 for a, b, _ in wins)
    assert wins[0][0] == pytest.approx(0.7)  # 1.0 - pad
    assert wins[0][2] == [(1.0, 3.0), (3.5, 6.0), (20.0, 25.0)]  # joined runs share a window
    long = [w for w in wins if w[0] >= 39.0]
    assert len(long) >= 3  # 60 s cut into pieces of at most 29.4 s
    assert long[0][0] == pytest.approx(39.7) and long[-1][1] == pytest.approx(100.3)
    covered = sum(min(b, 100.0) - max(a, 40.0) for a, b, _ in long)
    assert covered == pytest.approx(60.0 + 0.6 * (len(long) - 1), abs=0.01)


# ------------------------------------------------------------------------- format


def test_borrow_format_takes_nearest_first_pass_word():
    first = [_w("OK.", 1.0, 1.3), _w("So", 1.5, 1.7), _w("we've", 1.8, 2.0), _w("ok", 9.0, 9.2),
             _w("Paris?", 2.6, 3.0)]
    words = [_w("ok", 1.1, 1.3), _w("so", 1.6, 1.8), _w("i", 2.0, 2.1), _w("paris", 2.7, 3.0),
             _w("ok", 5.0, 5.2), _w("i'm", 6.0, 6.2)]
    assert T.borrow_format(words, first, 1.0) == 3
    # "ok" (no first-pass word near) starts a sentence after "Paris?"
    assert [w.text for w in words] == ["OK.", "So", "I", "Paris?", "Ok", "I'm"]
    assert [w.raw for w in words][:2] == [" OK.", " So"]


def test_borrow_format_takes_an_overlapping_word_however_far_its_start():
    # DiCoW's word holds the pause before it; the first pass's is pulled into the speech
    first = [_w("of", 1671.55, 1672.53), _w("February.", 1673.6, 1674.2), _w("february", 1680.0, 1680.4)]
    words = [_w("of", 1671.55, 1672.53), _w("february", 1672.53, 1674.31)]
    assert T.borrow_format(words, first, 1.0) == 2
    assert [w.text for w in words] == ["of", "February."]
    # without overlap the start must lie within max_shift, as before
    words = [_w("february", 1672.53, 1673.0)]
    assert T.borrow_format(words, first, 1.0) == 0


def test_borrow_format_drops_a_capital_that_only_started_a_first_pass_sentence():
    # first pass: "draw Hannibal. And ... know. You know. Bart said. I met Bart. GCC rules."
    first = [_w("draw", 1.0, 1.3), _w("Hannibal.", 1.4, 1.9), _w("And", 2.0, 2.2),
             _w("know.", 3.0, 3.2), _w("You", 3.3, 3.4), _w("know.", 3.5, 3.7), _w("Bart", 4.0, 4.2),
             _w("said.", 4.3, 4.5), _w("I", 5.0, 5.1), _w("met", 5.2, 5.4), _w("Bart.", 5.5, 5.7),
             _w("GCC", 6.0, 6.4), _w("rules.", 6.5, 6.9)]
    words = [_w("draw", 1.0, 1.3), _w("hennibal", 1.4, 1.9), _w("and", 2.0, 2.2),  # one sentence
             _w("know.", 3.0, 3.2), _w("you", 3.3, 3.4),  # a sentence ends before it here too
             _w("so", 3.9, 4.0), _w("bart", 4.0, 4.2),  # a name: capitalized inside a sentence too
             _w("the", 5.9, 6.0), _w("gcc", 6.0, 6.4)]  # an acronym keeps its capitals
    assert T.borrow_format(words, first, 1.0) == 6
    assert [w.text for w in words] == ["draw", "hennibal", "and", "know.", "You", "so", "Bart",
                                       "the", "GCC"]
    # the first word of a window keeps it (the segment starts with a capital anyway)
    words = [_w("and", 2.0, 2.2)]
    T.borrow_format(words, first, 1.0)
    assert words[0].text == "And"


def test_borrow_format_takes_the_first_pass_word_after_the_one_before():
    # ES2004a, arm new63: the first pass's "So," lies 1.82 s after DiCoW's "so", out of reach,
    # but it follows the "that." DiCoW's word before took
    first = [_w("like", 582.78, 582.79), _w("that.", 582.79, 582.87), _w("So,", 584.0, 584.0),
             _w("yeah", 584.0, 584.15), _w("about", 584.15, 584.39)]
    words = [_w("like", 581.8, 581.96), _w("that", 581.96, 582.18), _w("so", 582.18, 582.72),
             _w("the", 582.72, 582.9), _w("yeah", 582.9, 584.1)]
    assert T.borrow_format(words, first, 1.0) == 4
    assert [w.text for w in words] == ["like", "that.", "So,", "the", "yeah"]
    # not when the word before took no first-pass word, nor past twice the reach
    words = [_w("this", 581.96, 582.18), _w("so", 582.18, 582.72)]
    assert T.borrow_format(words, first, 1.0) == 0
    words = [_w("that", 581.96, 582.18), _w("so", 581.9, 581.95)]
    assert T.borrow_format(words, first, 1.0) == 1
    assert [w.text for w in words] == ["that.", "So"]  # its own text, after a sentence end
    # nor when the word after it in the first pass has another key
    words = [_w("that", 581.96, 582.18), _w("yeah", 582.18, 582.4)]
    assert T.borrow_format(words, first, 1.0) == 1
    assert words[1].text == "Yeah"


def test_borrow_format_starts_a_sentence_after_one_the_first_pass_ended():
    # AMI, arm new63: the first pass ends a sentence where another speaker comes in ("gone.
    # Well"), DiCoW goes on with the target speaker's words ("gone. good start")
    first = [_w("already", 1.0, 1.4), _w("gone.", 1.4, 1.8), _w("Well,", 1.9, 2.1),
             _w("good", 2.2, 2.4), _w("start.", 2.4, 2.8), _w("Then", 3.5, 3.7), _w("out", 5.0, 5.2),
             _w("of.", 5.2, 5.4), _w("your", 5.5, 5.7), _w("Dr.", 7.0, 7.2), _w("Who", 7.3, 7.5)]
    words = [_w("already", 1.0, 1.4), _w("gone", 1.4, 1.8), _w("good", 1.8, 2.4),
             _w("start", 2.4, 2.8), _w("ok", 2.8, 3.0)]
    assert T.borrow_format(words, first, 1.0) == 4
    assert [w.text for w in words] == ["already", "gone.", "Good", "start.", "Ok"]
    assert [w.raw for w in words][2] == " Good"
    # no capital where the first pass's own text ends no sentence: "of. your", "Dr. Who"
    words = [_w("out", 5.0, 5.2), _w("of", 5.2, 5.4), _w("your", 5.5, 5.7)]
    T.borrow_format(words, first, 1.0)
    assert [w.text for w in words] == ["out", "of.", "your"]
    words = [_w("dr", 7.0, 7.2), _w("smith", 7.3, 7.5)]
    T.borrow_format(words, first, 1.0)
    assert [w.text for w in words] == ["Dr.", "smith"]


def test_borrow_format_writes_i_as_I_borrowed_or_not():
    # EN2002b-5m, arm new65: the first pass wrote "i", DiCoW's words took it ("at the moment i think")
    first = [_w("moment", 1.0, 1.3), _w("i", 1.4, 1.5), _w("think", 1.5, 1.8), _w("i.", 3.0, 3.1),
             _w("i'm,", 4.0, 4.2), _w("i.e.", 5.0, 5.4), _w("it", 6.0, 6.1)]
    words = [_w("moment", 1.0, 1.3), _w("i", 1.4, 1.5), _w("think", 1.5, 1.8), _w("i", 3.0, 3.1),
             _w("i'm", 4.0, 4.2), _w("ie", 5.0, 5.4), _w("it", 6.0, 6.1), _w("i've", 7.0, 7.2)]
    assert T.borrow_format(words, first, 1.0) == 7
    assert [w.text for w in words] == ["moment", "I", "think", "I.", "I'm,", "i.e.", "it", "I've"]


def test_borrow_format_drops_a_whisper_segment_capital_inside_a_sentence():
    # EN2002b, arm new65: a first-pass segment starts at "The" inside a sentence ("color code
    # those The results"); the first pass writes "the" in lower case far more often, so the
    # capital is the segment's, not the word's. "Java" it capitalizes as often as not: kept.
    first = [_w("the", 0.1, 0.2), _w("the", 0.3, 0.4), _w("the", 0.5, 0.6), _w("code", 1.0, 1.2),
             _w("those", 1.3, 1.5), _w("The", 1.6, 1.7), _w("results", 1.8, 2.2), _w("in", 3.0, 3.1),
             _w("Java", 3.2, 3.5), _w("java", 4.0, 4.3)]
    words = [_w("code", 1.0, 1.2), _w("those", 1.3, 1.5), _w("the", 1.6, 1.7), _w("results", 1.8, 2.2),
             _w("in", 3.0, 3.1), _w("java", 3.2, 3.5)]
    assert T.borrow_format(words, first, 1.0) == 6
    assert [w.text for w in words] == ["code", "those", "the", "results", "in", "Java"]
    # a second "The" inside a sentence: three in lower case against two is not more than twice
    first += [_w("and", 4.4, 4.5), _w("The", 4.6, 4.7)]
    words = [_w("those", 1.3, 1.5), _w("the", 1.6, 1.7)]
    T.borrow_format(words, first, 1.0)
    assert [w.text for w in words] == ["those", "The"]
    words = [_w("those", 1.3, 1.5), _w("the", 1.6, 1.7)]  # five against two is
    T.borrow_format(words, first + [_w("the", 5.0, 5.1), _w("the", 5.2, 5.3)], 1.0)
    assert [w.text for w in words] == ["those", "the"]


def test_borrow_format_off():
    words = [_w("ok", 1.0, 1.2)]
    assert T.borrow_format(words, [_w("OK.", 1.0, 1.2)], 0.0) == 0
    assert words[0].text == "ok"


def test_join_letters_makes_the_first_pass_acronym():
    first = [_w("the", 1.0, 1.1), _w("GCC.", 1.2, 1.6), _w("AI", 5.0, 5.3)]
    words = [_w("the", 1.0, 1.1), _w("g", 1.2, 1.3), _w("c", 1.3, 1.4), _w("c", 1.4, 1.6),
             _w("a", 3.0, 3.1), _w("b", 3.1, 3.2),  # no first-pass "AB": left alone
             _w("a", 4.9, 5.0), _w("a", 5.0, 5.1), _w("i", 5.1, 5.3)]  # "a" then "AI"
    out = T.join_letters(words, first, 1.0)
    assert [(w.text, w.start_sec, w.end_sec) for w in out] == [
        ("the", 1.0, 1.1), ("gcc", 1.2, 1.6), ("a", 3.0, 3.1), ("b", 3.1, 3.2), ("a", 4.9, 5.0),
        ("ai", 5.0, 5.3)]
    assert out[1].confidence == pytest.approx(0.9)
    T.borrow_format(out, first, 1.0)
    assert [w.text for w in out][:2] == ["the", "GCC."]
    assert T.join_letters(words, first, 0.0) is words


def test_word_key():
    assert T.word_key("We've,") == "we've"
    assert T.word_key("'Hello!'") == "hello"
    assert T.word_key("--") == ""


def test_word_key_takes_either_apostrophe():
    assert T.word_key("We’ll,") == T.word_key("we'll") == "we'll"


@pytest.mark.parametrize(("key", "parts"), [
    ("we'll", ("we", "will")), ("don't", ("do", "not")), ("won't", ("will", "not")),
    ("it's", ("it", "is")), ("ed's", ("ed", "is")), ("i'm", ("i", "am")), ("okay", ("ok",)),
    ("gonna", ("going", "to")), ("cannot", ("can", "not")), ("so", None), ("'s", None), ("", None)])
def test_written_out(key, parts):
    assert T.written_out(key) == parts


def _joined(words, first, shift=1.0):
    return [(w.text, w.start_sec, w.end_sec) for w in
            T.join_contractions(words, T.contracted_forms(first), shift)]


def test_join_contractions_where_the_first_pass_wrote_one():
    words = [_w("so", 0.0, 0.1), _w("we", 0.2, 0.3), _w("will", 0.3, 0.4), _w("see", 0.5, 0.6),
             _w("we", 9.0, 9.1), _w("will", 9.1, 9.2)]
    words[1].speaker_id = "SPK_01"
    first = [_w("So", 0.0, 0.1), _w("we'll", 0.25, 0.4), _w("see.", 0.5, 0.6)]
    got = T.join_contractions(words, T.contracted_forms(first), 1.0)
    # the second "we will" is far from any "we'll"
    assert [(w.text, w.start_sec, w.end_sec) for w in got] == [
        ("so", 0.0, 0.1), ("we'll", 0.2, 0.4), ("see", 0.5, 0.6), ("we", 9.0, 9.1), ("will", 9.1, 9.2)]
    assert got[1].speaker_id == "SPK_01" and got[1].confidence == pytest.approx(0.9)
    T.borrow_format(got, first, 1.0)
    assert [w.text for w in got][:3] == ["So", "we'll", "see."]


def test_join_contractions_takes_the_closest_form_and_no_word_across_a_pause():
    first = [_w("I'm", 0.2, 0.4), _w("I'll", 1.0, 1.1)]
    assert _joined([_w("i", 0.9, 1.0), _w("will", 1.0, 1.1)], first) == [("i'll", 0.9, 1.1)]
    assert len(_joined([_w("i", 0.9, 1.0), _w("am", 2.0, 2.1)], first)) == 2  # 1 s of silence
    assert len(_joined([_w("i", 0.9, 1.0)], first)) == 1  # the words end before the form does
    assert len(_joined([_w("i", 0.9, 1.0), _w("will", 1.0, 1.1)], first, shift=0.0)) == 2


def test_join_contractions_of_one_word():
    assert _joined([_w("ok", 0.9, 1.0)], [_w("Okay.", 0.9, 1.0)]) == [("okay", 0.9, 1.0)]


def _fillers(windows, first, diar):
    speakers = {}
    for spk, a, b, words in windows:
        for w in words:
            w.speaker_id = spk
        speakers.setdefault(spk, []).append((a, b, words))
    n = T.add_fillers(speakers, first, diar)
    return n, {s: [[w.text for w in ws] for _a, _b, ws in wins] for s, wins in speakers.items()}


def test_add_fillers_where_one_speaker_is_diarized_and_no_word_is():
    diar = [DiarSegment(0.0, 4.0, "A"), DiarSegment(3.0, 8.0, "B")]
    windows = [("A", 0.0, 4.0, [_w("so", 0.5, 0.8), _w("yes", 2.0, 2.4)]), ("B", 3.0, 8.0, [])]
    first = [_w("So", 0.5, 0.8), _w("um,", 1.0, 1.3),  # A's
             _w("Uh", 2.1, 2.3),  # under A's "yes"
             _w("mm-hmm.", 3.4, 3.6),  # both are diarized
             _w("Hmm.", 5.0, 5.2),  # B's
             _w("um", 9.0, 9.2),  # nobody's
             _w("well", 6.0, 6.2)]  # not a filler
    n, got = _fillers(windows, first, diar)
    assert n == 2 and got == {"A": [["so", "um", "yes"]], "B": [["hmm"]]}
    assert _fillers(windows, first[:1], diar)[0] == 0


def test_end_sentences_where_a_speaker_stops():
    """A pause of 5 s, or of 1.5 s in which another speaker starts; a word with a mark, a word
    broken off and a pause with nobody else in it are left alone."""
    a = [_w("we", 0.0, 0.2), _w("could", 0.3, 0.6), _w("yeah", 2.2, 2.5), _w("maybe", 4.1, 4.4),
         _w("wor-", 4.5, 4.8), _w("no,", 12.0, 12.2), _w("ok", 20.0, 20.4), _w("is", 25.5, 25.6),
         _w("done", 25.7, 26.0)]
    b = [_w("right", 1.0, 1.3), _w("sure", 26.1, 26.4)]
    n = T.end_sentences({"A": a, "B": b}, 5.0, 1.5)
    # "could": B's "right" starts in the 1.6 s; "yeah": 1.6 s of nobody; "wor-" and "no,": long
    # pauses, but broken off and marked; "ok": 5.1 s; B's "right": 24.8 s; the last words
    assert [w.text for w in a] == ["we", "could.", "Yeah", "maybe", "wor-", "no,", "ok.", "Is", "done."]
    assert [w.text for w in b] == ["right.", "Sure."]
    assert n == 5
    assert all(w.raw == " " + w.text for w in [a[1], a[2], *b])


def test_end_sentences_without_a_pause_length():
    def words():
        return {"A": [_w("we", 0.0, 0.2), _w("could", 3.0, 3.4), _w("go", 30.0, 30.2)],
                "B": [_w("right.", 1.0, 1.3)]}

    for pause, turn, want in ((None, None, ["we", "could", "go"]),
                              (None, 1.5, ["we.", "Could", "go"]),
                              (5.0, None, ["we", "could.", "Go."])):
        ws = words()
        T.end_sentences(ws, pause, turn)
        assert [w.text for w in ws["A"]] == want


def test_capitalize_first():
    seg = _seg([_w("so", 0, 1, " so"), _w("Paris", 1, 2, " Paris")])
    T.capitalize_first(seg)
    assert seg.text == "So Paris" and seg.words[0].text == "So"


# -------------------------------------------------------------------------- stage


class _FakeDicow:
    """Writes "<speaker> said hello" for whichever speaker the mask targets, timed 0.2-0.6 s
    into the window."""

    def __init__(self):
        self.calls = []

    def transcribe_speaker(self, clip, sr, stno, *, language, beam_size):
        target = stno[1] + stno[3]
        self.calls.append((len(clip) / sr, float(target.sum()) / T.FPS))
        words = [M.WhisperWord(" ok", 0.2, 0.4, 0.9), M.WhisperWord(" so", 0.4, 0.6, 0.8)]
        return M.WhisperTranscript("ok so", language, None, -0.1, 0.01, words)

    def transcribe_speakers(self, clips, sr, stnos, *, language, beam_size):
        self.batches = [*getattr(self, "batches", []), len(clips)]
        return [self.transcribe_speaker(c, sr, s, language=language, beam_size=beam_size)
                for c, s in zip(clips, stnos, strict=True)]


def _stage_ctx(segments, diar, seconds=12.0):
    cfg = Config.model_free()
    cfg.stt.backend = "tiered"
    cfg.stt.target_speaker.backend = "dicow"
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.audio = np.zeros(int(seconds * SR), dtype=np.float32)
    ctx.sample_rate = SR
    ctx.device = "cpu"
    ctx.stt_segments = segments
    ctx.diar_segments = diar
    return ctx


DIAR2 = [DiarSegment(1.0, 4.0, "SPK_00"), DiarSegment(3.5, 6.0, "SPK_01")]


def test_stage_replaces_transcript_with_speaker_attributed_words(monkeypatch):
    fake = _FakeDicow()
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    first = [_seg([_w("OK.", 1.2, 1.4), _w("So", 1.4, 1.6)])]
    ctx = _stage_ctx(first, DIAR2)
    T.SpeakerStt()(ctx)
    assert len(fake.calls) == 2
    assert fake.calls[0][1] == pytest.approx(3.0)  # SPK_00's 3 s are the target in its window
    got = [(s.speaker_id, s.text, s.model) for s in ctx.stt_segments]
    # a speaker's last word ends a sentence (end_sentences)
    assert got == [("SPK_00", "OK.", "dicow:BUT-FIT/DiCoW_v3_3"), ("SPK_00", "So.", "dicow:BUT-FIT/DiCoW_v3_3"),
                   ("SPK_01", "Ok so.", "dicow:BUT-FIT/DiCoW_v3_3")]
    assert ctx.pipeline_info.stt.name == "dicow"
    assert ctx.stt_model_used["en"] == "dicow:BUT-FIT/DiCoW_v3_3"
    Align()(ctx)  # keeps the speakers DiCoW wrote for
    assert [s.speaker_id for s in ctx.stt_segments] == ["SPK_00", "SPK_00", "SPK_01"]
    assert all(w.speaker_id == s.speaker_id for s in ctx.stt_segments for w in s.words)


class _FakePandemonium:
    """Writes, whatever the audio, one speaker's "we will see" at 1.2 s and another's "ok"."""

    def transcribe(self, audio, spans):
        self.seen = (len(audio) / SR, spans)
        return [[M.WhisperWord(" we", 1.2, 1.3, 0.9), M.WhisperWord(" will", 1.3, 1.5, 0.8),
                 M.WhisperWord(" see", 1.5, 1.9, 0.9), M.WhisperWord(" me", 9.0, 9.2, 0.5)],
                [M.WhisperWord(" ok", 4.4, 4.6, 0.7)], []][: len(spans)]


def test_stage_with_pandemonium_writes_the_recording_in_one_pass(monkeypatch):
    fake = _FakePandemonium()
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    first = [_seg([_w("We'll", 1.3, 1.5), _w("see.", 1.5, 1.9), _w("Um,", 2.4, 2.6),
                   _w("Okay.", 4.4, 4.6)])]
    diar = [*DIAR2, DiarSegment(7.0, 7.2, "SPK_02")]
    ctx = _stage_ctx(first, diar)
    ctx.config.stt.target_speaker.backend = "pandemonium"
    ctx.config.stt.whisper_drop_fillers = True  # Whisper's hallucinations: not Pandemonium's
    T.SpeakerStt()(ctx)
    assert fake.seen == (12.0, [[(1.0, 4.0)], [(3.5, 6.0)], [(7.0, 7.2)]])
    # "me" is past SPK_00's only window: it stays SPK_00's, where it was heard
    assert [w.text for s in ctx.stt_segments for w in s.words if s.speaker_id == "SPK_00"] == [
        "We'll", "see.", "Um,", "Me."]
    assert [w.text for s in ctx.stt_segments for w in s.words if s.speaker_id == "SPK_01"] == ["Okay."]
    assert sorted(w.start_sec for s in ctx.stt_segments for w in s.words) == [1.2, 1.5, 2.4, 4.4, 9.0]
    assert {s.model for s in ctx.stt_segments} == {"pandemonium:BUT-FIT/Pandemonium"}
    (okay,) = [s for s in ctx.stt_segments if s.speaker_id == "SPK_01"]
    assert okay.avg_logprob == pytest.approx(math.log(0.7)) and okay.no_speech_prob is None
    assert ctx.pipeline_info.stt.name == "pandemonium"
    assert ctx.stt_model_used["en"] == "pandemonium:BUT-FIT/Pandemonium"
    before = [s.speaker_id for s in ctx.stt_segments]
    Align()(ctx)
    assert [s.speaker_id for s in ctx.stt_segments] == before


def test_stage_leaves_the_words_as_written_without_a_shift(monkeypatch):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakePandemonium())
    ctx = _stage_ctx([_seg([_w("We'll", 1.3, 1.5), _w("Um,", 2.4, 2.6)])], DIAR2)
    ctx.config.stt.target_speaker.backend = "pandemonium"
    ctx.config.stt.target_speaker.format_max_shift_sec = 0.0
    T.SpeakerStt()(ctx)
    assert [w.text.lower() for s in ctx.stt_segments for w in s.words if s.speaker_id == "SPK_00"] == [
        "we", "will", "see.", "me."]


def test_the_stages_model_and_whether_it_is_here(tmp_path):
    cfg = Config.model_free()
    ts = cfg.stt.target_speaker
    cfg.models_dir = tmp_path
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ts.backend = "dicow"
    assert T.model_id(ts) == "BUT-FIT/DiCoW_v3_3" and not T.model_here(ctx)
    ts.model = "some/dicow"
    assert T.model_id(ts) == "some/dicow"
    ts.backend, ts.model = "pandemonium", None
    assert T.model_id(ts) == "BUT-FIT/Pandemonium" and not T.model_here(ctx)
    path = T.pandemonium.weights_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    assert T.model_here(ctx) and T._pandemonium_file(ctx) == path
    own = tmp_path / "own.safetensors"
    own.write_bytes(b"x")
    ts.model = str(own)
    assert T._pandemonium_file(ctx) == own


def test_stage_loads_pandemonium_once(monkeypatch, tmp_path):
    loads = []
    monkeypatch.setattr(T.pandemonium.Pandemonium, "load",
                        classmethod(lambda cls, path, *, device: loads.append((path, device)) or "model"))
    cfg = Config.model_free()
    cfg.models_dir = tmp_path
    cfg.stt.target_speaker.backend = "pandemonium"
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.device = "cpu"
    stage = T.SpeakerStt()
    assert stage._load(ctx) == stage._load(ctx) == "model"
    assert loads == [(T.pandemonium.weights_path(tmp_path), "cpu")]


def test_stage_without_the_pause_rule_leaves_words_unmarked(monkeypatch):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakeDicow())
    ctx = _stage_ctx([_seg([_w("OK.", 1.2, 1.4), _w("So", 1.4, 1.6)])], DIAR2)
    ctx.config.stt.target_speaker.end_pause_sec = None
    ctx.config.stt.target_speaker.turn_end_pause_sec = None
    T.SpeakerStt()(ctx)
    assert [s.text for s in ctx.stt_segments] == ["OK.", "So", "Ok so"]


def test_stage_keeps_other_languages_and_drops_dicow_words_there(monkeypatch):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakeDicow())
    ko = _seg([_w("안녕", 3.65, 3.95)], language="ko")
    en = [_seg([_w(f"w{i}", 1.0 + 0.05 * i, 1.04 + 0.05 * i) for i in range(40)])]
    ctx = _stage_ctx(en + [ko], DIAR2)
    T.SpeakerStt()(ctx)
    assert ko in ctx.stt_segments
    # SPK_01's window starts at 3.2 s: its words at 3.4-3.8 s; the one inside the Korean span goes
    assert [w.text for s in ctx.stt_segments if s.speaker_id == "SPK_01" for w in s.words] == ["Ok."]


@pytest.mark.parametrize("change", ["backend_none", "one_speaker", "foreign"])
def test_stage_leaves_the_transcript_alone(monkeypatch, change):
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: _FakeDicow())
    first = [_seg([_w("Hello", 1.2, 1.4)], language="fr" if change == "foreign" else "en")]
    diar = DIAR2[:1] if change == "one_speaker" else DIAR2
    ctx = _stage_ctx(list(first), diar)
    if change == "backend_none":
        ctx.config.stt.target_speaker.backend = "none"
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first
    assert [w.code for w in ctx.warnings] == (["TARGET_SPEAKER_SKIPPED"] if change == "foreign" else [])


def test_speaker_changes_per_minute():
    diar = [DiarSegment(0.0, 10.0, "A"), DiarSegment(10.2, 20.0, "A"),  # one turn (gap < 0.5 s)
            DiarSegment(19.0, 30.0, "B"), DiarSegment(31.0, 40.0, "A"), DiarSegment(41.0, 60.0, "A")]
    # turns A, B, A, A: two changes over 57.8 s of speech
    assert T.speaker_changes_per_min(diar) == pytest.approx(60 * 2 / 57.8)
    assert T.speaker_changes_per_min([]) == 0.0


def test_overlap_share():
    diar = [DiarSegment(0.0, 10.0, "A"), DiarSegment(8.0, 12.0, "A"),  # its own segments: not an overlap
            DiarSegment(11.0, 20.0, "B"), DiarSegment(11.5, 13.0, "C"), DiarSegment(30.0, 40.0, "B")]
    # 30 s of speech; A and B from 11, B and C to 13: 2 s with two or more
    assert T.overlap_share(diar) == pytest.approx(2.0 / 30.0)
    assert T.overlap_share(diar[:2]) == 0.0
    assert T.overlap_share([]) == 0.0
    # segments that only touch do not overlap
    assert T.overlap_share([DiarSegment(0.0, 5.0, "A"), DiarSegment(5.0, 9.0, "B")]) == 0.0


def test_overlapped_speech_is_conversation_at_few_changes():
    cfg = Config().stt.target_speaker
    slow = [DiarSegment(0.0, 20.0, "A"), DiarSegment(20.5, 40.0, "B"), DiarSegment(40.5, 60.0, "A")]
    assert T.not_conversation(cfg, slow).startswith("2.0 speaker changes a minute (needs 10), 0.0 % of the speech")
    over = [DiarSegment(0.0, 20.0, "A"), DiarSegment(18.4, 40.0, "B"), DiarSegment(40.5, 60.0, "A")]
    assert T.overlap_share(over) == pytest.approx(1.6 / 59.5)  # 2.7 %
    assert T.not_conversation(cfg, over) is None
    assert T.not_conversation(cfg.model_copy(update={"min_overlap": 0.05}), over) is not None
    assert T.not_conversation(cfg.model_copy(update={"min_overlap": 0.0}), slow) is None
    assert T.not_conversation(cfg.model_copy(update={"min_changes_per_min": 2.0}), slow) is None
    assert T.not_conversation(cfg, []) is not None


def test_stage_leaves_speeches_to_the_first_pass(monkeypatch):
    """Two speakers taking long turns (3 changes a minute): no DiCoW, no warning."""
    fake = _FakeDicow()
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    first = [_seg([_w("Hello", 1.2, 1.4)])]
    diar = [DiarSegment(0.0, 20.0, "SPK_00"), DiarSegment(20.5, 40.0, "SPK_01"),
            DiarSegment(40.5, 60.0, "SPK_00")]
    ctx = _stage_ctx(list(first), diar, seconds=60.0)
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first and fake.calls == [] and ctx.warnings == []
    assert ctx.extras["target_speaker"].startswith("skipped: 2.0 speaker changes a minute")
    assert "overlapped (needs 2.5 %)" in ctx.extras["target_speaker"]
    ctx.config.stt.target_speaker.min_changes_per_min = 0.0
    T.SpeakerStt()(ctx)
    assert fake.calls


def _many_windows_ctx():
    """Three speakers taking turns of 1-3 s for a minute: many windows of different lengths."""
    diar, t, i = [], 0.0, 0
    while t < 58.0:
        dur = 1.0 + (i * 7 % 5) * 0.5
        diar.append(DiarSegment(t, t + dur, f"SPK_0{i % 3}"))
        t += dur + 2.5
        i += 1
    first = [_seg([_w(f"w{j}", 0.5 * j, 0.5 * j + 0.3) for j in range(110)])]
    ctx = _stage_ctx(first, diar, seconds=60.0)
    ctx.config.stt.target_speaker.max_window_sec = 4.0  # about a window per turn
    return ctx


def _segments(ctx):
    return [(s.speaker_id, s.start_sec, s.end_sec, s.text, [(w.text, w.start_sec, w.end_sec) for w in s.words])
            for s in ctx.stt_segments]


@pytest.mark.parametrize("batch", [2, 3, 8, 100])
def test_batched_windows_give_what_one_at_a_time_gives(monkeypatch, batch):
    one, many = _FakeDicow(), _FakeDicow()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    ctxb.config.stt.target_speaker.batch_windows = batch
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: one)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: many)
    T.SpeakerStt()(ctxb)
    assert not hasattr(one, "batches") and len(one.calls) > 8
    assert sorted(many.calls) == sorted(one.calls)  # the same windows and masks
    n = len(one.calls)
    assert many.batches == [batch] * (n // batch) + ([n % batch] if n % batch else []) or batch >= n
    lens = [c[0] for c in many.calls]
    assert lens == sorted(lens, reverse=True)  # longest first
    assert _segments(ctxb) == _segments(ctx1)


def test_a_batch_out_of_gpu_memory_is_split(monkeypatch):
    class OutOfMemoryError(RuntimeError):
        pass

    class Tight(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            if len(clips) > 2:
                raise OutOfMemoryError("CUDA out of memory")
            return super().transcribe_speakers(clips, sr, stnos, **kw)

    ref, tight = _FakeDicow(), Tight()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: ref)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: tight)
    T.SpeakerStt()(ctxb)  # batches of 8 -> 4 -> 2
    assert set(tight.batches) <= {1, 2} and _segments(ctxb) == _segments(ctx1)


def test_a_batch_generate_cannot_cut_decodes_its_windows_alone(monkeypatch):
    # transformers' Whisper generate, given encoder outputs, fails to drop a finished row
    # (TypeError in _maybe_reduce_batch, 2026-11-19 EN2002b): those windows one at a time
    def _maybe_reduce_batch(input_features):
        return input_features[:1]  # None: TypeError, as transformers' own

    class Cut(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            if len(clips) > 1 and len(getattr(self, "batches", [])) % 2 == 0:
                self.batches = [*getattr(self, "batches", []), -len(clips)]  # failed
                _maybe_reduce_batch(None)
            return super().transcribe_speakers(clips, sr, stnos, **kw)

    ref, cut = _FakeDicow(), Cut()
    ctx1, ctxb = _many_windows_ctx(), _many_windows_ctx()
    ctx1.config.stt.target_speaker.batch_windows = 1
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: ref)
    T.SpeakerStt()(ctx1)
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: cut)
    T.SpeakerStt()(ctxb)
    assert any(b < 0 for b in cut.batches) and 1 in cut.batches
    assert _segments(ctxb) == _segments(ctx1)
    assert not ctxb.warnings or all(w.code != "STAGE_FAILED" for w in ctxb.warnings)


def test_whisper_batch_cut_is_only_generates_batch_cut():
    def _maybe_reduce_batch(x):
        return x[:1]

    def elsewhere(x):
        return x[:1]

    for fn, want in ((_maybe_reduce_batch, True), (elsewhere, False)):
        try:
            fn(None)
        except TypeError as exc:
            assert M.whisper_batch_cut(exc) is want
    assert not M.whisper_batch_cut(RuntimeError("x"))


def test_the_next_batchs_features_are_made_ahead_and_those_left_dropped_at_the_end(monkeypatch):
    class Ahead(_FakeDicow):
        def __init__(self):
            super().__init__()
            self.ahead: list = []
            self.forgot = 0

        def _features_ahead(self, clips, sr, *, thread=False, keep=False):
            done = len(getattr(self, "batches", []))
            self.ahead.append(([len(c) / sr for c in clips], thread, keep, done))

        def forget_encoding(self):
            self.forgot += 1

    fake = Ahead()
    ctx = _many_windows_ctx()
    ctx.config.stt.target_speaker.batch_windows = 3
    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: fake)
    T.SpeakerStt()(ctx)
    lens = [c[0] for c in fake.calls]  # decode order, batch after batch
    batches = [lens[i : i + 3] for i in range(0, len(lens), 3)]
    assert len(batches) > 2
    assert [a[0] for a in fake.ahead] == batches[1:]  # each batch's next one
    assert [a[3] for a in fake.ahead] == list(range(len(batches) - 1))  # before it decodes
    assert all(thread and keep for _l, thread, keep, _d in fake.ahead)
    assert fake.forgot == 1


def test_an_error_other_than_out_of_memory_is_not_retried(monkeypatch):
    class Broken(_FakeDicow):
        def transcribe_speakers(self, clips, sr, stnos, **kw):
            raise RuntimeError("cuDNN error")

    monkeypatch.setattr(T.SpeakerStt, "_load", lambda self, ctx: Broken())
    with pytest.raises(RuntimeError, match="cuDNN"):
        T.SpeakerStt()(_many_windows_ctx())


def test_stage_without_the_model_warns_and_keeps_the_first_pass(monkeypatch):
    def broken(self, ctx):
        raise OSError("model.safetensors not found")

    monkeypatch.setattr(T.SpeakerStt, "_load", broken)
    first = [_seg([_w("Hello", 1.2, 1.4)])]
    ctx = _stage_ctx(list(first), DIAR2)
    T.SpeakerStt()(ctx)
    assert ctx.stt_segments == first
    assert [w.code for w in ctx.warnings] == ["TARGET_SPEAKER_UNAVAILABLE"]


def test_target_speaker_is_on_by_default_for_english_conversation():
    ts = Config().stt.target_speaker
    assert ts.backend == "pandemonium" and ts.languages == ["en"] and ts.min_changes_per_min == 10.0
    assert ts.min_overlap == 0.025
    assert T.model_id(ts) == "BUT-FIT/Pandemonium"


# --------------------------------------------------------------------------- FDDT


def test_fddt_is_the_per_class_affine_mix(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    d, n_layers = 6, 2
    g = torch.Generator().manual_seed(0)
    tensors = {}
    for name in ["model.encoder.initial_fddt"] + [f"model.encoder.fddts.{i}" for i in range(n_layers)]:
        for c in T._STNO:
            tensors[f"{name}.{c}_linear.weight"] = torch.randn(d, generator=g)
            tensors[f"{name}.{c}_linear.bias"] = torch.randn(d, generator=g)
    st.save_file(tensors, str(tmp_path / "model.safetensors"))
    scale, shift = T.fddt_weights(tmp_path / "model.safetensors", n_layers)
    assert scale.shape == shift.shape == (n_layers + 1, 4, d)

    model = object.__new__(T.Dicow)
    model._scale, model._shift = scale, shift
    mask = torch.tensor([[1.0, 0, 0, 0], [0, 0.25, 0.75, 0], [0, 0, 0, 1]])[None]
    model._mask = mask
    x = torch.randn(1, 3, d, generator=g)
    got = model._fddt(1, x)
    name = "model.encoder.fddts.0"
    want = sum(mask[0, :, k:k + 1] * (x[0] * tensors[f"{name}.{c}_linear.weight"]
                                      + tensors[f"{name}.{c}_linear.bias"])
               for k, c in enumerate(T._STNO))
    assert torch.allclose(got[0], want, atol=1e-5)


def test_fddt_weights_refuses_a_plain_whisper_file(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    st.save_file({"model.encoder.conv1.weight": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="not a DiCoW checkpoint"):
        T.fddt_weights(tmp_path / "model.safetensors", 1)
