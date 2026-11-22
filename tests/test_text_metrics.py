import contextlib
import random
import sys
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

# Imported before any test fakes torch in sys.modules: ecapa binds torch at import.
from audioanalizer import ecapa
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord, Turn
from audioanalizer.pipeline.stages import text_metrics as tm
from audioanalizer.pipeline.stages.text_metrics import TextMetrics
from audioanalizer.schema import output as S
from audioanalizer.text import sentiment as sentiment_mod
from audioanalizer.text.lexicons import Lexicons
from audioanalizer.text.syllables import count_syllables
from audioanalizer.text.tokenize import tokenize

# ----------------------------------------------------------------------------- builders


def _words(spk: str, spec: list[tuple[str, float, float]], conf: float = 0.9) -> list[SttWord]:
    return [SttWord(text=t, start_sec=s, end_sec=e, confidence=conf, speaker_id=spk) for t, s, e in spec]


def _seg(spk: str, lang: str, start: float, end: float, words: list[SttWord]) -> SttSegment:
    return SttSegment(
        start_sec=start,
        end_sec=end,
        text=" ".join(w.text for w in words),
        language=lang,
        avg_logprob=-0.2,
        no_speech_prob=0.05,
        words=words,
        speaker_id=spk,
    )


def _tseg(spk: str, lang: str, spec: list[tuple[str, float, float]], conf: float = 0.9) -> SttSegment:
    """A segment with word timings; its span is its words' span."""
    ws = _words(spk, spec, conf)
    return _seg(spk, lang, ws[0].start_sec, ws[-1].end_sec, ws)


def _useg(spk: str, lang: str, start: float, end: float, text: str) -> SttSegment:
    """A segment without word timings (text the forced aligner could not time)."""
    return SttSegment(start, end, text, lang, -0.2, 0.05, [], spk)


def _spaced(texts: list[str], start: float, dur: float, gap: float) -> list[tuple[str, float, float]]:
    out, t = [], start
    for text in texts:
        out.append((text, round(t, 6), round(t + dur, 6)))
        t += dur + gap
    return out


def _interaction(ctx: Context, backchannels: tuple[int, ...] = ()) -> None:
    """What the interaction stage provides: segment flags and conversation turns."""
    for i, s in enumerate(ctx.stt_segments):
        ctx.segment_flags[i] = {
            "is_backchannel": i in backchannels,
            "is_question": s.text.rstrip().endswith(("?", "？")),
        }
    turns = []
    for d in sorted(ctx.diar_segments, key=lambda d: d.start_sec):
        ids = [
            i for i, s in enumerate(ctx.stt_segments)
            if s.speaker_id == d.speaker_id and s.start_sec < d.end_sec and d.start_sec < s.end_sec
        ]
        if ids and all(i in backchannels for i in ids):
            continue  # interaction drops backchannel-only turns
        turns.append(Turn(d.speaker_id, d.start_sec, d.end_sec, ids))
    ctx.turns = turns


def _build(
    segs: list[SttSegment],
    *,
    diar: list[DiarSegment] | None = None,
    primary: str = "en",
    dist: dict[str, float] | None = None,
    backchannels: tuple[int, ...] = (),
) -> Context:
    """Context after interaction. By default each speaker is diarized over its words only
    (pyannote leaves silences out) or over the whole segment without word timings."""
    cfg = Config.model_free()
    cfg.text.sentiment_backend = "none"
    ctx = Context(config=cfg, input_path=Path("dummy.mp3"))
    ctx.audio = np.zeros(16000 * 240, dtype=np.float32)
    dist = dist or {primary: 1.0}
    ctx.language = S.LanguageInfo(
        primary=primary, primary_confidence=0.9, code_switching_detected=len(dist) > 1,
        distribution=dist,
    )
    ctx.stt_segments = segs
    if diar is None:
        diar = []
        for s in segs:
            if s.words:
                diar += [DiarSegment(w.start_sec, w.end_sec, s.speaker_id) for w in s.words]
            else:
                diar.append(DiarSegment(s.start_sec, s.end_sec, s.speaker_id))
    ctx.diar_segments = diar
    ctx.stt_model_used = {lang: "large-v3" for lang in dist}
    _interaction(ctx, backchannels)
    return ctx


def _ctx(with_transcript: bool = True) -> Context:
    cfg = Config.model_free()
    cfg.text.sentiment_backend = "none"
    ctx = Context(config=cfg, input_path=Path("dummy.mp3"))
    ctx.audio = np.zeros(16000 * 60, dtype=np.float32)
    ctx.sample_rate = 16000
    ctx.language = S.LanguageInfo(
        primary="ko", primary_confidence=0.9, code_switching_detected=True,
        distribution={"ko": 0.6, "en": 0.4},
    )
    ctx.diar_segments = [
        DiarSegment(0.0, 12.0, "SPK_00"),
        DiarSegment(25.0, 45.0, "SPK_01"),
    ]
    ctx.stt_model_used = {"ko": "large-v3", "en": "large-v3"}
    if not with_transcript:
        _interaction(ctx)
        return ctx

    # Korean speaker: fillers 음 x2 among others; repetition "그 그"; one 0.3 s pause,
    # one 3.0 s long pause (inside a segment), a question with 나요 + '?'.
    ko1 = _words("SPK_00", [
        ("음", 0.0, 0.3), ("어", 0.5, 0.7), ("그", 1.0, 1.2), ("그", 1.4, 1.6),
        ("사람이", 1.8, 2.4), ("어제", 2.6, 3.0), ("회의에", 3.2, 3.8), ("왔어요.", 4.0, 4.6),
        ("그리고", 7.6, 8.0),
    ])
    ko2 = _words("SPK_00", [
        ("음", 8.2, 8.5), ("그거", 8.7, 9.1), ("정말", 9.3, 9.7), ("했나요?", 9.9, 10.5),
    ])
    # English speaker: filler um; repetition "the the"; one 0.5 s pause, and a 4.5 s
    # silence between the segments in which nobody else speaks (a long pause, same run).
    en1 = _words("SPK_01", [
        ("Um,", 25.0, 25.3), ("I", 25.5, 25.6), ("think", 25.7, 26.0), ("the", 26.2, 26.4),
        ("the", 26.5, 26.7), ("meeting", 26.9, 27.4), ("was,", 27.5, 27.7), ("you", 28.2, 28.4),
        ("know,", 28.5, 28.7), ("really", 28.9, 29.3), ("long.", 29.5, 30.0),
    ])
    en2 = _words("SPK_01", [
        ("Did", 34.5, 34.7), ("you", 34.8, 34.9), ("finish", 35.0, 35.4), ("the", 35.5, 35.6),
        ("report?", 35.7, 36.2),
    ])
    ctx.stt_segments = [
        _seg("SPK_00", "ko", 0.0, 8.0, ko1),
        _seg("SPK_00", "ko", 8.2, 12.0, ko2),
        _seg("SPK_01", "en", 25.0, 33.0, en1),
        _seg("SPK_01", "en", 34.5, 40.0, en2),
    ]
    _interaction(ctx)
    return ctx


class _Recorder:
    """Replaces Lexicons.find_fillers / find_corrections and records every call."""

    def __init__(self, result=None):
        self.calls: list[dict] = []
        self.result = result or (lambda toks, lang: [])

    def __call__(self, toks, lang, **kwargs):  # set on the class: not bound, no self
        self.calls.append({"toks": toks, "lang": lang, **kwargs})
        return self.result(toks, lang)


# ----------------------------------------------------------------------------- base fixture


def test_korean_speaker_delivery_and_content():
    ctx = _ctx()
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["SPK_00"]
    c = ctx.content_by_speaker["SPK_00"]

    assert d.fillers is not None and d.fillers.by_token.get("음") == 2
    assert d.disfluencies.repetitions == 1
    assert d.pauses.count == 2
    assert d.pauses.long_pause_count == 1
    assert d.pauses.max_sec == 3.0
    assert d.pauses.long_pause_threshold_sec == ctx.config.thresholds.long_pause_sec
    # floor time = first word start to last word end = 10.5 s; 13 tokens -> 74.3 wpm
    assert d.speaking_rate_wpm == round(13 / (10.5 / 60), 1)
    # text syllables 1+1+1+1+3+2+3+3+3 + 1+2+2+3 = 26; articulation = 10.5 - 3.3 s pauses
    assert d.speaking_rate_syl_per_sec == round(26 / 10.5, 3)
    assert d.articulation_rate_syl_per_sec == round(26 / 7.2, 3)
    assert d.pauses.pause_time_ratio == round(3.3 / 10.5, 4)
    assert d.sentence_completion_ratio == 1.0
    assert d.clarity.mean_word_confidence == 0.9
    assert d.clarity.low_confidence_word_ratio == 0.0

    assert c.word_count == 13
    assert c.unique_word_count == 11
    assert c.type_token_ratio == round(11 / 13, 4)
    assert c.character_count is None  # Korean words are delimited
    assert c.mattr_window_100 is None
    assert c.long_word_ratio is not None  # Hangul rule: >= 3 syllable blocks
    assert c.sentiment is None
    assert all(k.term not in {"음", "어", "그"} for k in c.top_keywords)
    assert any(k.term == "사람이" for k in c.top_keywords)


def test_english_speaker_delivery_and_content():
    ctx = _ctx()
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["SPK_01"]
    c = ctx.content_by_speaker["SPK_01"]

    assert d.fillers is not None and d.fillers.by_token.get("um") == 1
    assert d.disfluencies.repetitions == 1
    # 0.5 s inside the first segment and the 4.5 s silence nobody else filled
    assert d.pauses.count == 2
    assert d.pauses.max_sec == 4.5
    assert d.pauses.long_pause_count == 1
    # 16 tokens over the 25.0-36.2 s floor time
    assert d.speaking_rate_wpm == round(16 / (11.2 / 60), 1)
    assert d.sentence_completion_ratio == 1.0
    assert c.word_count == 16
    assert c.unique_word_count == len({"um", "i", "think", "the", "meeting", "was", "you", "know",
                                       "really", "long", "did", "finish", "report"})
    assert c.long_word_ratio == round(1 / 16, 4)  # Latin rule >= 7 chars: only 'meeting'
    assert ctx.speaker_language["SPK_01"].primary == "en"
    assert ctx.speaker_language["SPK_00"].primary == "ko"


def test_language_support_lexical_tiers_and_accent_notes():
    ctx = _ctx()
    TextMetrics()(ctx)
    by_lang = {ls.language: ls for ls in ctx.language_support}
    assert set(by_lang) == {"ko", "en"}
    assert by_lang["ko"].tier_reached == "lexical"
    assert by_lang["en"].tier_reached == "lexical"
    assert by_lang["ko"].stt_model == "large-v3"
    for ls in by_lang.values():
        assert "speakers[].content.sentiment" in ls.skipped_metrics
        assert "speakers[].accent" in ls.skipped_metrics
        assert "speakers[].delivery.fillers" not in ls.skipped_metrics
        assert sentiment_mod.CALIBRATION_NOTE not in ls.notes  # sentiment did not run
    for spk in ("SPK_00", "SPK_01"):
        acc = ctx.accent_by_speaker[spk]
        assert acc.label is None and acc.confidence is None and acc.note
    assert ctx.accent_by_speaker["SPK_00"].language == "ko"
    assert not any(w.code == "STAGE_STUB" for w in ctx.warnings)


def test_without_transcript_only_acoustic_tier():
    ctx = _ctx(with_transcript=False)
    TextMetrics()(ctx)
    assert ctx.delivery_by_speaker == {}
    assert ctx.content_by_speaker == {}
    assert {ls.language for ls in ctx.language_support} == {"ko", "en"}
    assert all(ls.tier_reached == "acoustic" for ls in ctx.language_support)
    assert all("speakers[].delivery" in ls.skipped_metrics for ls in ctx.language_support)
    # speaker language falls back to the file-level primary; accent still filled
    assert ctx.speaker_language["SPK_01"].primary == "ko"
    assert set(ctx.accent_by_speaker) == {"SPK_00", "SPK_01"}


def test_transcript_language_without_lexicon_is_transcript_tier():
    ctx = _ctx()
    for s in ctx.stt_segments:
        s.language = "ru"
    ctx.language = S.LanguageInfo(
        primary="ru", primary_confidence=0.9, code_switching_detected=False, distribution={"ru": 1.0}
    )
    TextMetrics()(ctx)
    (ls,) = ctx.language_support
    assert ls.language == "ru" and ls.tier_reached == "transcript"
    assert "speakers[].delivery.fillers" in ls.skipped_metrics
    d = ctx.delivery_by_speaker["SPK_00"]
    assert d.fillers is None  # no lexicon -> not computed, not zero
    assert d.disfluencies.self_corrections is None
    # no text syllable counter and no acoustic nuclei -> None, reported
    assert d.speaking_rate_syl_per_sec is None
    assert "speakers[].delivery.speaking_rate_syl_per_sec" in ls.skipped_metrics


def test_acoustic_syllable_fallback_counts_nuclei_in_word_spans():
    ctx = _ctx()
    for s in ctx.stt_segments:
        s.language = "ru"
    ctx.language = S.LanguageInfo(
        primary="ru", primary_confidence=0.9, code_switching_detected=False, distribution={"ru": 1.0}
    )
    # 5 nuclei inside SPK_00 words, 1 in a pause (4.6-7.6), 2 inside SPK_01 words
    ctx.syllable_nuclei_sec = [0.1, 0.2, 1.1, 2.0, 9.4, 6.0, 25.1, 35.2]
    TextMetrics()(ctx)
    assert ctx.delivery_by_speaker["SPK_00"].speaking_rate_syl_per_sec == round(5 / 10.5, 3)
    assert ctx.delivery_by_speaker["SPK_01"].speaking_rate_syl_per_sec == round(2 / 11.2, 3)


def test_acoustic_syllable_rate_is_none_when_no_nucleus_falls_in_the_speakers_speech():
    ctx = _ctx()
    for s in ctx.stt_segments:
        s.language = "ru"
    ctx.language = S.LanguageInfo(
        primary="ru", primary_confidence=0.9, code_switching_detected=False, distribution={"ru": 1.0}
    )
    ctx.syllable_nuclei_sec = [25.1, 35.2]  # nuclei only inside SPK_01's words
    TextMetrics()(ctx)
    # SPK_00 spoke for 10.5 s with no detected nucleus: a detection miss, not 0 syl/s
    assert ctx.delivery_by_speaker["SPK_00"].speaking_rate_syl_per_sec is None
    assert ctx.delivery_by_speaker["SPK_01"].speaking_rate_syl_per_sec == round(2 / 11.2, 3)


def test_acoustic_syllables_inside_overlap_are_left_out_with_their_time():
    ctx = _ctx()
    for s in ctx.stt_segments:
        s.language = "ru"
    ctx.language = S.LanguageInfo(
        primary="ru", primary_confidence=0.9, code_switching_detected=False, distribution={"ru": 1.0}
    )
    # SPK_01 also talks over SPK_00's word 1.8-2.4 s: that word's time is a mix of voices
    ctx.diar_segments = [*ctx.diar_segments, DiarSegment(1.8, 2.4, "SPK_01")]
    ctx.syllable_nuclei_sec = [0.1, 0.2, 1.1, 2.0, 9.4]
    TextMetrics()(ctx)
    # the nucleus at 2.0 s and the 0.6 s overlap are not SPK_00's
    assert ctx.delivery_by_speaker["SPK_00"].speaking_rate_syl_per_sec == round(4 / 9.9, 3)


def test_output_assembles_with_real_metrics():
    from audioanalizer.pipeline.stages import assemble

    ctx = _ctx()
    ctx.input_info = S.InputInfo(
        file_name="dummy.mp3", sha256="0" * 64, format="mp3", duration_sec=60.0,
        sample_rate_hz=16000, channels=1,
    )
    TextMetrics()(ctx)
    out = assemble.build_output(
        ctx,
        S.AnalysisInfo(
            analyzer_version="0", created_at="2026-01-01T00:00:00Z", processing_time_sec=0.0,
            device="cpu", pipeline=S.PipelineInfo(),
        ),
    )
    spk = {s.id: s for s in out.speakers}
    assert spk["SPK_00"].delivery.fillers.by_token.get("음") == 2
    assert out.language_support[0].tier_reached == "lexical"
    out.model_dump_json()  # serialisable


def test_stage_declares_what_it_reads():
    for name in ("turns", "segment_flags", "syllable_nuclei_sec", "language", "aligned"):
        assert name in TextMetrics.requires


# ----------------------------------------------------------------------------- time base


def test_rates_use_one_floor_time_base():
    """8 one-syllable words of 0.3 s with 0.9 s silences, diarized over the words only."""
    spec = _spaced(["cat"] * 8, 0.0, 0.3, 0.9)
    ctx = _build([_tseg("A", "en", spec)])
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    floor = spec[-1][2] - spec[0][1]  # 8.7 s
    assert d.speaking_rate_wpm == round(8 / (floor / 60), 1)  # 55.2, not 200
    assert d.speaking_rate_syl_per_sec == round(8 / floor, 3)
    assert d.articulation_rate_syl_per_sec == round(8 / 2.4, 3)  # words only
    assert d.pauses.count == 7
    assert d.pauses.pause_time_ratio == round(6.3 / floor, 4)
    assert d.pauses.pause_time_ratio <= 1.0
    # the curve is in the unit of the scalar rate
    assert [p.wpm for p in d.rate_curve_wpm] == [d.speaking_rate_wpm]


def test_rate_with_diarization_split_at_the_pause():
    a = _spaced(["one", "two", "three", "four"], 0.0, 0.9, 0.1)  # 0.0-3.9
    b = _spaced(["five", "six", "sev", "eight"], 6.0, 0.9, 0.1)  # 6.0-9.9
    ctx = _build(
        [_tseg("A", "en", a), _tseg("A", "en", b)],
        diar=[DiarSegment(0.0, 4.0, "A"), DiarSegment(6.0, 10.0, "A")],
    )
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    syl = sum(count_syllables(t, "en") for t, _, _ in a + b)
    assert d.speaking_rate_syl_per_sec == round(syl / 9.9, 3)  # the 2.1 s pause is included
    assert d.articulation_rate_syl_per_sec == round(syl / (9.9 - 2.1), 3)
    assert d.pauses.count == 1 and d.pauses.max_sec == 2.1


def test_pause_between_segments_when_nobody_else_speaks():
    ctx = _build([
        _tseg("A", "en", [("So", 0.0, 0.3), ("the", 0.35, 0.5), ("budget.", 0.55, 1.2)]),
        _tseg("A", "en", [("And", 3.7, 4.0), ("the", 4.05, 4.2), ("timeline.", 4.25, 5.0)]),
    ])
    TextMetrics()(ctx)
    p = ctx.delivery_by_speaker["A"].pauses
    assert p.count == 1 and p.long_pause_count == 1 and p.max_sec == 2.5


def test_gap_filled_by_another_speaker_is_not_a_pause():
    ctx = _build([
        _tseg("A", "en", [("Did", 0.0, 0.3), ("you", 0.3, 0.5), ("check?", 0.5, 0.9)]),
        _tseg("B", "en", [("No.", 1.0, 1.3)]),
        _tseg("A", "en", [("Okay,", 1.6, 1.9), ("please", 2.0, 2.3), ("do.", 2.3, 2.6)]),
    ])
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    assert d.pauses.count == 0
    assert d.speaking_rate_wpm == round(6 / ((0.9 + 1.0) / 60), 1)  # two runs, B's time out


def _pause_with_listener(extra_turn: Turn) -> Context:
    segs = [
        _tseg("A", "en", [("We", 0.0, 0.3), ("ship", 0.4, 0.8)]),
        _tseg("B", "en", [("Mhm.", 1.2, 1.5)]),  # backchannel inside A's pause
        _tseg("A", "en", [("next", 2.0, 2.4), ("week.", 2.5, 3.0)]),
    ]
    ctx = _build(segs, backchannels=(1,))
    ctx.turns.append(extra_turn)  # diarized speech of C that has no transcript
    TextMetrics()(ctx)
    return ctx


def test_backchannel_or_short_untranscribed_turn_does_not_end_the_run():
    # bc_max = backchannel_max_sec (1.5 s): a shorter untranscribed turn is not floor speech
    p = _pause_with_listener(Turn("C", 1.6, 1.9, [])).delivery_by_speaker["A"].pauses
    assert p.count == 1 and p.max_sec == 1.2
    p = _pause_with_listener(Turn("C", 0.85, 2.6, [])).delivery_by_speaker["A"].pauses
    assert p.count == 0  # 1.75 s of someone else's speech: A's run ended


def test_without_word_timings_pause_fields_are_none_and_rate_uses_diarized_extent():
    seg = _useg("A", "en", 0.0, 20.0, "I was go- going to the the store and then I uh waited")
    ctx = _build([seg], diar=[DiarSegment(2.0, 8.0, "A"), DiarSegment(10.0, 18.0, "A")])
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    p = d.pauses
    assert (p.count, p.per_minute, p.long_pause_count, p.pause_time_ratio) == (None,) * 4
    assert d.disfluencies.false_starts is None
    assert d.disfluencies.prolongations is None
    assert d.articulation_rate_syl_per_sec is None
    assert d.disfluencies.repetitions == 1  # "the the" is text-only
    n = len(tokenize(seg.text, "en"))
    assert d.speaking_rate_wpm == round(n / (16.0 / 60), 1)  # extent 2-18 s of diarized speech
    assert d.disfluencies.total_per_minute is not None
    (ls,) = ctx.language_support
    for path in ("pauses", "disfluencies.false_starts", "disfluencies.prolongations",
                 "articulation_rate_syl_per_sec"):
        assert f"speakers[].delivery.{path}" in ls.skipped_metrics


def test_speaker_without_tokens_gets_none_not_zero():
    ctx = _build([
        _tseg("A", "en", [("Hello", 0.0, 0.5), ("there.", 0.6, 1.0)]),
        _useg("B", "en", 2.0, 4.0, "♪ ♪"),
    ])
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["B"], ctx.content_by_speaker["B"]
    assert d.speaking_rate_wpm is None and d.fillers is None
    assert d.pauses.count is None and d.disfluencies.total_per_minute is None
    assert c.word_count is None and c.unique_word_count is None
    assert c.type_token_ratio is None


# ----------------------------------------------------------------------------- backchannels


def test_backchannels_are_left_out_of_delivery_and_content():
    segs = [_tseg("A", "ko", _spaced(["이번", "회의는", "길었어요."] * 10, 0.0, 0.5, 0.1))]
    for k in range(5):
        segs.append(_tseg("B", "ko", [("음.", 2.0 + 3 * k, 2.4 + 3 * k)]))
    ctx = _build(segs, primary="ko", backchannels=(1, 2, 3, 4, 5))
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["B"], ctx.content_by_speaker["B"]
    assert d.fillers is None
    assert d.disfluencies.repetitions is None
    assert d.disfluencies.total_per_minute is None
    assert d.speaking_rate_wpm is None
    assert c.word_count is None


def test_no_tokens_cross_segment_or_turn_boundaries(monkeypatch):
    # "you" ends one segment, "know" opens another 118 s later: never "you know"
    segs = [
        _tseg("A", "en", [("Thank", 0.0, 0.3), ("you", 0.4, 0.7)]),
        _tseg("A", "en", [("Know", 118.0, 118.3), ("this.", 118.4, 118.8)]),
        # "네" ends one turn and "네" opens the next, with B speaking in between
        _tseg("A", "ko", [("알겠습니다", 130.0, 130.8), ("네", 130.9, 131.1)]),
        _tseg("B", "ko", [("그럼", 131.5, 131.9), ("시작하죠", 132.0, 132.6)]),
        _tseg("A", "ko", [("네", 133.0, 133.2), ("좋아요", 133.3, 133.8)]),
    ]
    rec = _Recorder()
    monkeypatch.setattr(Lexicons, "find_fillers", rec)
    ctx = _build(segs, dist={"en": 0.5, "ko": 0.5})
    TextMetrics()(ctx)
    assert ctx.delivery_by_speaker["A"].disfluencies.repetitions == 0
    a_calls = [[t.text for t in call["toks"]] for call in rec.calls]
    assert ["Thank", "you"] in a_calls and ["Know", "this."] in a_calls


# ----------------------------------------------------------------------------- languages


def test_code_switched_segments_use_their_own_language():
    ko = [_tseg("A", "ko", _spaced(["이번", "회의는", "길었어요."], 20.0 * k, 0.5, 0.1)) for k in range(3)]
    en = [
        _tseg("A", "en", _spaced(["Um,", "like,", "the", "deployment", "failed."], 60.0 + 20 * k, 0.4, 0.1))
        for k in range(2)
    ]
    ctx = _build(ko + en, primary="ko", dist={"ko": 0.6, "en": 0.4})
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    assert d.fillers is not None and d.fillers.by_token.get("um") == 2  # en lexicon applied
    syl = sum(count_syllables(t, s.language) for s in ko + en for t in tokenize(s.text, s.language))
    floor = sum(s.end_sec - s.start_sec for s in ko + en)  # 20 s lapses split the runs
    assert d.speaking_rate_syl_per_sec == round(syl / floor, 3)
    by_lang = {ls.language: ls for ls in ctx.language_support}
    assert by_lang["en"].tier_reached == "lexical"
    assert "speakers[].delivery.fillers" not in by_lang["en"].skipped_metrics


def test_tokens_without_syllable_count_are_left_out_with_their_time():
    spec = [("We", 0.0, 0.2), ("hit", 0.3, 0.5), ("35%", 0.6, 1.4), ("growth", 1.5, 1.9),
            ("in", 2.0, 2.1), ("2024", 2.2, 3.2), ("at", 3.3, 3.4), ("IBM.", 3.5, 4.3)]
    ctx = _build([_tseg("A", "en", spec)])
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    counts = [count_syllables(tokenize(t, "en")[0], "en") for t, _, _ in spec]
    known = [c for c in counts if c is not None]
    left_out = sum(e - s for (_, s, e), c in zip(spec, counts, strict=True) if c is None)
    assert left_out > 0
    assert d.speaking_rate_syl_per_sec == round(sum(known) / (4.3 - left_out), 3)
    assert d.speaking_rate_wpm == round(8 / (4.3 / 60), 1)  # the words still count as words


def test_zh_without_segmenter_reports_characters_not_words(monkeypatch):
    monkeypatch.setattr(tm, "segmenter_available", lambda lang: False)
    text = "谢谢你，我妈妈常常说慢慢来。"
    chars = [ch for ch in text if ch.isalpha()]
    spec = [(ch, 0.25 * i, 0.25 * i + 0.2) for i, ch in enumerate(text)]
    words = [SttWord(t, s, e, 0.9, "A", raw=t) for t, s, e in spec]
    ctx = _build([_seg("A", "zh", 0.0, spec[-1][2], words)], primary="zh")
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["A"], ctx.content_by_speaker["A"]
    assert d.disfluencies.repetitions is None  # 谢谢 / 妈妈 / 常常 / 慢慢 are words
    assert d.fillers is None
    assert d.disfluencies.self_corrections is None
    assert d.speaking_rate_wpm is None and d.rate_curve_wpm == [] and d.rate_variability_cv is None
    assert d.speaking_rate_syl_per_sec is not None  # Han characters are syllables
    assert c.word_count is None and c.unique_word_count is None and c.type_token_ratio is None
    assert c.mean_sentence_length_words is None and c.top_keywords == []
    assert c.character_count == len(chars)
    (ls,) = ctx.language_support
    for path in ("delivery.speaking_rate_wpm", "delivery.rate_curve_wpm", "delivery.fillers",
                 "delivery.disfluencies.repetitions", "content.word_count",
                 "content.type_token_ratio", "content.top_keywords"):
        assert f"speakers[].{path}" in ls.skipped_metrics


def test_zh_with_segmenter_passes_segmenter_words_with_pos(monkeypatch):
    monkeypatch.setattr(tm, "segmenter_available", lambda lang: True)
    segmented = {"这个问题很重要。": [("这个", "r"), ("问题", "n"), ("很", "d"), ("重要", "a")]}
    monkeypatch.setattr(tm, "tokenize_tagged", lambda text, lang=None: segmented[text])
    rec = _Recorder()
    monkeypatch.setattr(Lexicons, "find_fillers", rec)
    text = "这个问题很重要。"
    spec = [(ch, 0.3 * i, 0.3 * i + 0.25) for i, ch in enumerate(text)]
    words = [SttWord(t, s, e, 0.9, "A", raw=t) for t, s, e in spec]
    ctx = _build([_seg("A", "zh", 0.0, spec[-1][2], words)], primary="zh")
    TextMetrics()(ctx)
    (call,) = rec.calls
    toks = call["toks"]
    assert [(t.text, t.pos) for t in toks] == [("这个", "r"), ("问题", "n"), ("很", "d"), ("重要。", "a")]
    assert (toks[0].start_sec, toks[0].end_sec) == (0.0, 0.55)  # spans 这 and 个
    assert ctx.content_by_speaker["A"].word_count == 4


# ----------------------------------------------------------------------------- lexicon calls


def test_filler_and_correction_calls_get_utterance_context(monkeypatch):
    fill, corr = _Recorder(), _Recorder()
    monkeypatch.setattr(Lexicons, "find_fillers", fill)
    monkeypatch.setattr(Lexicons, "find_corrections", corr)
    segs = [
        _tseg("B", "en", [("Ready", 0.0, 0.4), ("now?", 0.5, 0.9)]),
        _tseg("A", "en", [("Um,", 1.2, 1.5), ("like,", 1.6, 1.8), ("yes.", 1.9, 2.2)]),
        _tseg("A", "en", [("It", 2.4, 2.5), ("is", 2.6, 2.7), ("done.", 2.8, 3.3)]),
    ]
    ctx = _build(segs)
    TextMetrics()(ctx)
    a = [c for c in fill.calls if c["toks"][0].text in ("Um,", "It")]
    first, second = a
    assert [t.text for t in first["toks"]] == ["Um,", "like,", "yes."]  # punctuation kept
    assert (first["toks"][0].start_sec, first["toks"][0].end_sec) == (1.2, 1.5)
    assert first["turn_initial"] is True and first["after_other_question"] is True
    assert second["turn_initial"] is False and second["after_other_question"] is False
    assert first["is_question"] is False
    b = next(c for c in fill.calls if c["toks"][0].text == "Ready")
    assert b["is_question"] is True and b["turn_initial"] is True
    assert first["pause_min_sec"] == ctx.config.thresholds.pause_min_sec
    # one-syllable words of A: Um 0.3, like 0.2, yes 0.3, It 0.1, is 0.1, done 0.5
    assert first["median_syllable_sec"] == pytest.approx(0.25)
    assert {c["lang"] for c in corr.calls} == {"en"}
    assert all("is_question" not in c for c in corr.calls)


def test_adjacent_correction_hits_are_one_repair(monkeypatch):
    def hits(toks, lang):
        texts = [t.text for t in toks]
        if texts[:2] == ["아니", "그게"]:
            return [(0, 2, "아니 그게"), (2, 3, "아니라")]  # one repair
        if "sorry" in texts:
            return [(1, 2, "sorry"), (6, 7, "sorry")]  # far apart: two repairs
        return []

    monkeypatch.setattr(Lexicons, "find_corrections", _Recorder(hits))
    segs = [
        _tseg("A", "ko", [("아니", 0.0, 0.3), ("그게", 0.4, 0.7), ("아니라", 0.8, 1.2),
                          ("내일이에요.", 1.3, 2.0)]),
        _tseg("B", "en", _spaced(["Oh,", "sorry", "I", "was", "late", "today", "sorry", "again"],
                                 5.0, 0.3, 0.5)),
    ]
    ctx = _build(segs, dist={"ko": 0.5, "en": 0.5})
    TextMetrics()(ctx)
    assert ctx.delivery_by_speaker["A"].disfluencies.self_corrections == 1
    assert ctx.delivery_by_speaker["B"].disfluencies.self_corrections == 2


def test_portuguese_corrections_reported_as_computed():
    ctx = _build(
        [_tseg("A", "pt", _spaced(["Vamos", "amanhã,", "quer", "dizer,", "hoje."], 0.0, 0.4, 0.3))],
        primary="pt",
    )
    TextMetrics()(ctx)
    (ls,) = ctx.language_support
    d = ctx.delivery_by_speaker["A"]
    assert d.disfluencies.self_corrections is not None
    assert d.fillers is None
    assert ls.tier_reached == "lexical"
    assert "speakers[].delivery.disfluencies.self_corrections" not in ls.skipped_metrics
    assert "speakers[].delivery.fillers" in ls.skipped_metrics
    assert not any("correction metrics skipped" in n for n in ls.notes)


# ----------------------------------------------------------------------------- sentences


def test_sentence_metrics_use_only_punctuated_turns():
    texts = ["그거 했나요?"] + ["그거 했어요 정말 좋았어요"] * 9
    segs = []
    for k, text in enumerate(texts):  # 15 s apart: every utterance is its own run
        segs.append(_tseg("A", "ko", _spaced(text.split(), 15.0 * k, 0.4, 0.1)))
    ctx = _build(segs, primary="ko")
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["A"], ctx.content_by_speaker["A"]
    assert d.sentence_completion_ratio == 1.0
    assert c.mean_sentence_length_words == 2.0


def test_abbreviation_and_decimal_periods_do_not_end_sentences():
    words = ["Mr.", "Kim", "paid", "3.5", "dollars."]
    ctx = _build([_tseg("A", "en", _spaced(words, 0.0, 0.4, 0.1))])
    TextMetrics()(ctx)
    assert ctx.content_by_speaker["A"].mean_sentence_length_words == 5.0
    assert ctx.delivery_by_speaker["A"].sentence_completion_ratio == 1.0


def test_final_ellipsis_is_an_unfinished_sentence():
    words = ["I", "went", "home.", "And", "then..."]
    ctx = _build([_tseg("A", "en", _spaced(words, 0.0, 0.4, 0.1))])
    TextMetrics()(ctx)
    assert ctx.delivery_by_speaker["A"].sentence_completion_ratio == 0.5


def test_japanese_without_reader_notes_the_mora_estimate(monkeypatch):
    from audioanalizer.text import syllables

    monkeypatch.setattr(syllables, "ja_reader_available", lambda: False)
    words = ["東京", "に", "行きました。"]
    ctx = _build([_tseg("A", "ja", _spaced(words, 0.0, 0.4, 0.1))], primary="ja")
    TextMetrics()(ctx)
    (ls,) = ctx.language_support
    assert any("kanji morae estimated" in n for n in ls.notes)


def test_sentence_metrics_none_without_punctuation():
    words = ["그거", "했어요", "정말", "좋았어요"]
    segs = [_tseg("A", "ko", _spaced(words, 15.0 * k, 0.4, 0.1)) for k in range(3)]
    ctx = _build(segs, primary="ko")
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["A"], ctx.content_by_speaker["A"]
    assert d.sentence_completion_ratio is None
    assert c.mean_sentence_length_words is None and c.sentence_length_std is None
    (ls,) = ctx.language_support
    assert "speakers[].delivery.sentence_completion_ratio" in ls.skipped_metrics
    assert "speakers[].content.mean_sentence_length_words" in ls.skipped_metrics


# ----------------------------------------------------------------------------- keywords

_A_LINES = [
    "The budget for the project is on track and the budget review is next week.",
    "I think the budget is fine but the forecast is a bit low.",
    "We moved the budget to the new forecast model in March.",
    "The forecast and the budget are both in the shared folder.",
    "If the budget slips we will tell the board.",
    "The board saw the forecast last month and it was fine.",
]
_B_LINES = [
    "The launch date is risky and the launch needs more testers.",
    "I think the testers are not ready for the launch.",
    "We need the testers to finish the regression suite.",
    "The regression suite is the main risk for the launch date.",
    "If the suite fails we move the launch to May.",
    "The date is the problem and we know it.",
]


def _dialogue() -> list[SttSegment]:
    segs, t = [], 0.0
    for a, b in zip(_A_LINES, _B_LINES, strict=True):
        for spk, line in (("A", a), ("B", b)):
            spec = _spaced(line.split(), t, 0.3, 0.05)
            segs.append(_tseg(spk, "en", spec))
            t = spec[-1][2] + 0.5
    return segs


def test_keywords_are_not_function_words():
    ctx = _build(_dialogue())
    TextMetrics()(ctx)
    stop = {"the", "is", "and", "a", "to", "we", "i", "it", "in", "for", "of"}
    for spk, topic in (("A", {"budget", "forecast"}), ("B", {"launch", "testers"})):
        top = [k.term.lower() for k in ctx.content_by_speaker[spk].top_keywords[:3]]
        assert not stop & set(top), (spk, top)
        assert topic & set(top), (spk, top)
    assert all(k.term.lower() != "the" for k in ctx.content_by_speaker["A"].top_keywords)


def test_keywords_beat_words_said_all_through_next_to_short_listener_turns():
    # A talks all along, saying "know" in every sentence and one topic per minute; B only
    # answers "Yeah." With single segments as documents B's one-word turns made "know"
    # look rare; with what each speaker said per window it is the most common word
    topics = ["budget", "forecast", "launch", "testers", "pricing"]
    segs = []
    for k in range(20):
        t0 = 12.0 * k
        words = ["Well", "you", "know", topics[k // 4], "matters", "here."]
        segs.append(_tseg("A", "en", _spaced(words, t0, 0.3, 0.05)))
        segs.append(_tseg("B", "en", [("Yeah.", t0 + 8.0, 8.4)]))
    ctx = _build(segs)
    TextMetrics()(ctx)
    terms = [k.term.lower() for k in ctx.content_by_speaker["A"].top_keywords]
    assert set(terms[:5]) == set(topics), terms
    assert "know" not in terms[:5] and "here" not in terms


def test_keywords_keep_words_of_filler_phrases_and_original_form():
    lines = ["The sort order of IBM jobs is wrong.", "Mean latency of IBM jobs went up.",
             "Fix the sort order before Friday.", "Report mean latency to IBM daily."]
    segs, t = [], 0.0
    for line in lines:
        spec = _spaced(line.split(), t, 0.3, 0.05)
        segs.append(_tseg("A", "en", spec))
        t = spec[-1][2] + 0.5
    segs.append(_tseg("B", "en", _spaced(["Okay", "the", "jobs", "are", "fine"], t, 0.3, 0.05)))
    ctx = _build(segs)
    TextMetrics()(ctx)
    terms = [k.term for k in ctx.content_by_speaker["A"].top_keywords]
    assert "sort" in terms  # not excluded by the filler phrase "sort of"
    assert {"mean", "Mean"} & set(terms)  # ... nor by "I mean"
    assert "IBM" in terms and "ibm" not in terms  # most frequent transcribed form


# ----------------------------------------------------------------------------- sentiment


def test_sentiment_skips_backchannels_and_adds_calibration_note(monkeypatch):
    seen = []

    def analyze(utterances, cfg):
        seen.extend(utterances)
        return {"negative": 0.1, "neutral": 0.6, "positive": 0.3}, None

    monkeypatch.setattr(tm.sentiment_mod, "analyze", analyze)
    segs = [
        _tseg("A", "en", [("Great", 0.0, 0.4), ("work", 0.5, 0.9), ("everyone.", 1.0, 1.6)]),
        _tseg("B", "ko", [("네.", 0.7, 0.9)]),  # backchannel
    ]
    ctx = _build(segs, dist={"en": 0.9, "ko": 0.1}, backchannels=(1,))
    TextMetrics()(ctx)
    assert [t for t, _ in seen] == ["Great work everyone."]
    assert ctx.content_by_speaker["A"].sentiment["neutral"] == 0.6
    by_lang = {ls.language: ls for ls in ctx.language_support}
    assert sentiment_mod.CALIBRATION_NOTE in by_lang["en"].notes
    assert sentiment_mod.CALIBRATION_NOTE not in by_lang["ko"].notes


# ----------------------------------------------------------------------------- accent

_COS = np.concatenate([[0.8, 0.4], np.linspace(-0.3, 0.3, 14)])


class _FakeClassifier:
    instances: ClassVar[list] = []
    load_calls: ClassVar[list] = []
    fail_load: ClassVar[Exception | None] = None
    fail_infer: ClassVar[Exception | None] = None
    calibration: ClassVar[dict | None] = None
    output_kind: ClassVar[str] = "cosine"
    scores: ClassVar[np.ndarray] = _COS

    def __init__(self):
        self.batches: list[tuple[tuple[int, ...], np.ndarray]] = []
        self.hparams = types.SimpleNamespace(
            label_encoder=types.SimpleNamespace(decode_ndim=lambda idx: [f"acc{i}" for i in idx])
        )

    @classmethod
    def load(cls, repo_id, models_dir, device="cpu", offline=True):
        """Stands in for ecapa.load_classifier."""
        cls.load_calls.append((repo_id, models_dir, device, offline))
        if cls.fail_load is not None:
            raise cls.fail_load
        inst = cls()
        cls.instances.append(inst)
        return inst

    def classify_batch(self, wavs, wav_lens=None):
        if self.fail_infer is not None:
            raise self.fail_infer
        wavs = np.asarray(wavs)
        self.batches.append((wavs.shape, np.asarray(wav_lens)))
        return np.tile(self.scores, (wavs.shape[0], 1)), None, None, None


@pytest.fixture
def fake_ecapa(monkeypatch):
    """Fakes the classifier at its seam (ecapa.load_classifier) and torch in sys.modules."""
    _FakeClassifier.instances, _FakeClassifier.load_calls = [], []
    _FakeClassifier.fail_load = _FakeClassifier.fail_infer = None
    _FakeClassifier.calibration, _FakeClassifier.output_kind = None, "cosine"
    _FakeClassifier.scores = _COS
    monkeypatch.setattr(ecapa, "load_classifier", _FakeClassifier.load)
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a
    torch.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    return _FakeClassifier


def _accent_ctx() -> Context:
    cfg = Config.model_free()
    cfg.text.accent_backend = "ecapa"
    cfg.text.accent_max_windows = 3
    ctx = Context(config=cfg, input_path=Path("dummy.mp3"))
    ctx.audio = np.zeros(16000 * 60, dtype=np.float32)
    ctx.language = S.LanguageInfo(primary="en", code_switching_detected=False, distribution={"en": 1.0})
    ctx.diar_segments = [DiarSegment(0.0, 50.0, "A"), DiarSegment(50.0, 60.0, "B")]
    return ctx


def test_accent_windows_batches_and_aam_softmax(fake_ecapa):
    ctx = _accent_ctx()
    TextMetrics()(ctx)
    cfg = ctx.config
    # loaded once for both speakers, in place from the models dir
    assert fake_ecapa.load_calls == [
        (cfg.text.accent_model, cfg.models_dir, ctx.device, cfg.offline)
    ]
    clf = fake_ecapa.instances[0]
    shapes = [shape for shape, _ in clf.batches]
    assert shapes == [(3, 160000), (1, 160000)]  # A: 3 of 5 windows, B: 1 window
    z = 30.0 * _COS
    expected = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    acc = ctx.accent_by_speaker["A"]
    assert acc.label == "acc0"
    assert acc.confidence == round(float(expected[0]), 4)
    assert acc.confidence > 0.99  # a clear winner is not "0.12"
    assert [a["label"] for a in acc.alternatives] == ["acc0", "acc1", "acc15"]
    assert sum(a["confidence"] for a in acc.alternatives) <= 1.0 + 1e-6
    assert "uncalibrated" in acc.note
    assert ctx.pipeline_info.accent_id is not None
    assert ctx.pipeline_info.accent_id.name == "ecapa"
    assert ctx.pipeline_info.accent_id.model == cfg.text.accent_model


def test_accent_windows_spread_and_bounded():
    pieces = [np.zeros(16000 * 25, dtype=np.float32), np.zeros(16000 * 3, dtype=np.float32),
              np.zeros(8000, dtype=np.float32)]
    wins = tm._accent_windows(pieces, 16000, 10.0, 12)
    assert [len(w) for w in wins] == [160000, 160000, 80000, 48000]  # 0.5 s piece dropped
    wins = tm._accent_windows(pieces, 16000, 10.0, 2)
    assert [len(w) for w in wins] == [160000, 48000]  # first and last candidate
    wins = tm._accent_windows([np.zeros(48000 * 12, dtype=np.float32)], 48000, 10.0, 12)
    assert [len(w) for w in wins] == [160000, 32000]  # resampled to 16 kHz


@pytest.mark.parametrize(
    ("exc", "name"),
    [
        (OSError("LocalEntryNotFoundError: not in cache"), "OSError"),
        (ImportError("audioanalizer.ecapa needs torch to run a model"), "ImportError"),
        (ecapa.EcapaLoadError("checkpoint does not fit"), "EcapaLoadError"),
    ],
)
def test_accent_load_failure_degrades_once(fake_ecapa, exc, name):
    fake_ecapa.fail_load = exc
    ctx = _accent_ctx()
    TextMetrics()(ctx)
    assert len(fake_ecapa.load_calls) == 1  # the failure is not retried per speaker
    for spk in ("A", "B"):
        acc = ctx.accent_by_speaker[spk]
        assert acc.label is None and acc.confidence is None and name in acc.note
    (ls,) = ctx.language_support
    assert "speakers[].accent" in ls.skipped_metrics
    assert ctx.pipeline_info.accent_id is None


def test_uncached_accent_model_degrades_with_the_real_loader(tmp_path):
    """The real loader over an empty models dir: ImportError without torch, OSError with it."""
    ctx = _accent_ctx()
    ctx.config.models_dir = tmp_path
    TextMetrics()(ctx)
    for spk in ("A", "B"):
        acc = ctx.accent_by_speaker[spk]
        assert acc.label is None and "accent classifier unavailable" in acc.note
    (ls,) = ctx.language_support
    assert "speakers[].accent" in ls.skipped_metrics


def test_accent_inference_errors_are_not_swallowed(fake_ecapa):
    fake_ecapa.fail_infer = ValueError("bad input")
    with pytest.raises(ValueError):
        TextMetrics()(_accent_ctx())


def test_accent_model_per_language(fake_ecapa):
    ctx = _accent_ctx()
    ctx.config.text.accent_models = {"fr": "accent-fr-n1"}
    tmx = TextMetrics()
    support = tm._Support()
    acc_fr = tmx._accent(ctx, "A", "fr", support)
    acc_en = tmx._accent(ctx, "B", "en", support)
    acc_de = tmx._accent(ctx, "B", "de", support)
    assert [c[0] for c in fake_ecapa.load_calls] == ["accent-fr-n1", ctx.config.text.accent_model]
    assert acc_fr.label == "acc0" and acc_en.label == "acc0"
    assert acc_de.label is None and "no accent classifier for de" in acc_de.note
    info = ctx.pipeline_info
    assert [(m.model, m.languages) for m in info.accent_models] == [
        ("accent-fr-n1", ["fr"]), (ctx.config.text.accent_model, ["en"])]
    assert info.accent_id.model == "accent-fr-n1"
    tmx._accent(ctx, "A", "fr", support)
    assert len(fake_ecapa.load_calls) == 2  # each model loaded once


def test_accent_calibration_and_abstain(fake_ecapa):
    fake_ecapa.calibration = {"temperature": 4.0, "abstain_below": 0.6, "source": "dev split"}
    fake_ecapa.scores = np.concatenate([[0.30, 0.28], np.zeros(14)])
    ctx = _accent_ctx()
    acc = TextMetrics()._accent(ctx, "A", "en", tm._Support())
    z = 30.0 * fake_ecapa.scores / 4.0
    expected = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert acc.confidence == round(float(expected[0]), 4) < 0.6
    assert acc.label == "und"  # abstained, the alternatives still say what it heard
    assert acc.alternatives[0]["label"] == "acc0"
    assert "/ 4)" in acc.note and "calibrated" in acc.note and "abstained" in acc.note
    ctx.config.text.accent_min_confidence = 0.0  # config overrides the model's threshold
    assert TextMetrics()._accent(ctx, "A", "en", tm._Support()).label == "acc0"


def test_accent_xvector_head_log_posteriors(fake_ecapa):
    fake_ecapa.output_kind = "log_posteriors"
    p = np.array([0.7, 0.2, 0.1])
    fake_ecapa.scores = np.log(p)
    acc = TextMetrics()._accent(_accent_ctx(), "A", "en", tm._Support())
    assert acc.label == "acc0" and acc.confidence == 0.7
    assert acc.note.startswith("softmax(log p)")


_NORMS = {
    "note": "Common Voice 27 read speech",
    "groups": {
        "en:acc0": {"speakers": 120, "features": {
            "f0_mad_st": {"median": 1.5, "spread": 0.25},
            "intensity_mad_db": {"median": 2.5, "spread": 0.5},
            "rate_syl_per_sec": {"median": 4.0, "spread": 0.5},
            "monotony_index": {"median": 0.5, "spread": 0.2}}},  # not a table feature: ignored
        "en:acc1": {"speakers": 80, "features": {"f0_mad_st": {"median": 1.25, "spread": 0.25}}},
    },
}


def _group_ctx(monkeypatch, norms=_NORMS, calibrated=True) -> Context:
    monkeypatch.setattr(tm, "_read_accent_norms", lambda path: norms)
    if calibrated:
        _FakeClassifier.calibration = {"temperature": 1.0, "abstain_below": 0.0}
    ctx = _accent_ctx()
    for spk in ("A", "B"):
        ctx.voice_by_speaker[spk] = S.Voice(f0_range_semitones=12.0, intensity_range_db=18.0,
                                            monotony_index=0.4)
        ctx.affect_by_speaker[spk] = S.Affect(baseline=S.AffectBaseline(
            f0_mad_semitones=2.0, intensity_mad_db=2.5, rate_median_syl_per_sec=5.0))
    return ctx


def test_group_relative_z_scores(fake_ecapa, monkeypatch):
    ctx = _group_ctx(monkeypatch)
    ctx.config.text.listener_groups = {"en": "acc1"}
    TextMetrics()(ctx)
    gr = ctx.affect_by_speaker["A"].group_relative
    assert gr.accent == "en:acc0" and gr.accent_confidence > 0.99
    assert gr.own_group.group == "en:acc0" and gr.own_group.speakers == 120
    assert gr.own_group.z == {"f0_mad_semitones": 2.0, "intensity_mad_db": 0.0,
                              "rate_median_syl_per_sec": 2.0}
    assert gr.listener_group.group == "en:acc1"
    assert gr.listener_group.z == {"f0_mad_semitones": 3.0}
    assert gr.note == "Common Voice 27 read speech"


def test_group_relative_needs_a_confident_accent(fake_ecapa, monkeypatch):
    fake_ecapa.scores = np.concatenate([[0.10, 0.09], np.zeros(14)])  # top about 0.41
    ctx = _group_ctx(monkeypatch)
    TextMetrics()(ctx)
    gr = ctx.affect_by_speaker["A"].group_relative
    assert gr.own_group is None and gr.accent is None
    assert "below 0.5: no own-group comparison" in gr.note
    (ls,) = ctx.language_support
    assert tm._GROUP_RELATIVE in ls.skipped_metrics


def test_group_relative_needs_a_calibrated_accent(fake_ecapa, monkeypatch):
    ctx = _group_ctx(monkeypatch, calibrated=False)
    ctx.config.text.listener_groups = {"en": "acc1"}
    TextMetrics()(ctx)
    gr = ctx.affect_by_speaker["A"].group_relative
    assert gr.own_group is None and "uncalibrated model" in gr.note
    assert gr.listener_group.z == {"f0_mad_semitones": 3.0}  # needs no accent label


def test_a_second_run_does_not_inherit_the_first_run_s_calibration(fake_ecapa, monkeypatch):
    """One TextMetrics for two files (DEFAULT_STAGES reused): speaker ids repeat, so the
    first file's "calibrated" must not reach the second (review LCP-14)."""
    stage = TextMetrics()
    stage(_group_ctx(monkeypatch))
    assert stage._accent_calibrated == {"A": True, "B": True}
    ctx = _group_ctx(monkeypatch)
    ctx.config.text.accent_backend = "none"
    stage(ctx)
    assert stage._accent_calibrated == {}


def test_group_relative_without_norms_or_switched_off(fake_ecapa, monkeypatch):
    ctx = _group_ctx(monkeypatch, norms=None)
    TextMetrics()(ctx)
    assert ctx.affect_by_speaker["A"].group_relative is None
    (ls,) = ctx.language_support
    assert tm._GROUP_RELATIVE in ls.skipped_metrics
    assert any("no accent-group norms for en" in n for n in ls.notes)
    ctx = _group_ctx(monkeypatch)
    ctx.config.text.accent_norms = False
    TextMetrics()(ctx)
    assert ctx.affect_by_speaker["A"].group_relative is None


def test_shipped_accent_norms_table_is_readable():
    """data/norms/prosody_by_accent.json, when shipped: every group keyed language:label with
    a speaker count and a median and positive spread per feature the pipeline knows."""
    path = Config().data_dir / tm._ACCENT_NORMS_FILE
    if not path.is_file():
        pytest.skip("no accent norms table shipped yet")
    norms = tm._read_accent_norms(str(path))
    assert norms["groups"]
    for key, g in norms["groups"].items():
        lang, _, label = key.partition(":")
        assert lang and label and g["speakers"] > 0
        for feat, stats in g["features"].items():
            assert feat in tm._NORM_FEATURES
            assert stats["spread"] > 0 and stats["median"] is not None


def test_one_untimed_utterance_does_not_cost_the_speaker_the_timing_metrics():
    """Text the aligner could not time (one chunk) used to turn every pause field, false
    start, prolongation and the articulation rate of the speaker into None."""
    words = ["we", "shipped", "the", "release", "on", "time", "today."]
    a1 = _tseg("A", "en", _spaced(words, 0.0, 0.3, 0.1) + [("then", 4.0, 4.3), ("more.", 4.4, 4.7)])
    loose = _useg("A", "nl", 6.0, 9.0, "dat is een goed idee")  # Dutch: the aligner lacks it
    a2 = _tseg("A", "en", [("and", 9.2, 9.4), ("so", 9.5, 9.7), ("on.", 9.8, 10.1)])
    ctx = _build([a1, loose, a2], dist={"en": 0.8, "nl": 0.2})
    TextMetrics()(ctx)
    d = ctx.delivery_by_speaker["A"]
    p = d.pauses
    assert p.count == 1  # 2.7 -> 4.0 within a1; 4.7 -> 9.2 holds the Dutch speech
    assert p.max_sec == pytest.approx(1.3)
    timed_min = ((2.7 - 0.0) + (4.7 - 4.0) + (10.1 - 9.2) + 1.3) / 60.0
    assert p.per_minute == pytest.approx(1 / timed_min, rel=1e-3)
    assert d.articulation_rate_syl_per_sec is not None
    assert d.disfluencies.false_starts is not None and d.speaking_rate_wpm is not None
    nl = next(ls for ls in ctx.language_support if ls.language == "nl")
    assert "speakers[].delivery.pauses" in nl.skipped_metrics
    en = next(ls for ls in ctx.language_support if ls.language == "en")
    assert "speakers[].delivery.pauses" not in en.skipped_metrics


def test_clarity_from_segment_logprob_is_a_note_not_a_skip():
    # forced-aligner words carry no score: clarity comes from the segment's avg_logprob,
    # so it has a value and must not be listed as skipped
    seg = _tseg("A", "en", _spaced(["This", "works", "fine."], 0.0, 0.3, 0.1), conf=None)
    ctx = _build([seg])
    TextMetrics()(ctx)
    clarity = ctx.delivery_by_speaker["A"].clarity
    assert clarity.mean_word_confidence == pytest.approx(np.exp(-0.2), abs=1e-4)
    (ls,) = ctx.language_support
    assert "speakers[].delivery.clarity" not in ls.skipped_metrics
    assert any(n.startswith("speakers[].delivery.clarity: no word confidences") for n in ls.notes)


def test_sentence_length_std_needs_two_sentences():
    one = ["We", "tested", "the", "new", "build", "on", "Monday", "and", "it", "worked", "well."]
    ctx = _build([_tseg("A", "en", _spaced(one, 0.0, 0.3, 0.1))])
    TextMetrics()(ctx)
    c = ctx.content_by_speaker["A"]
    assert c.mean_sentence_length_words is not None and c.sentence_length_std is None
    two = one + ["Then", "it", "broke", "again."]
    ctx = _build([_tseg("A", "en", _spaced(two, 0.0, 0.3, 0.1))])
    TextMetrics()(ctx)
    assert ctx.content_by_speaker["A"].sentence_length_std is not None


@pytest.mark.parametrize(("text", "lang", "surfaces"), [
    # French sets ? ! : ; » after a space (also U+00A0 / U+202F): still the token's own
    ("Comment ça va ? Très bien ! Et toi\u202f?", "fr",
     ["Comment", "ça", "va?", "Très", "bien!", "Et", "toi?"]),
    ("« Bonjour » dit-il.", "fr", ["Bonjour»", "dit-il."]),
    # an opening quote after a full stop belongs to the next sentence
    ("言った。「明日」", "ja", None),
    ("他说了。“明天来。”", "zh", None),
    # a straight quote after a space opens a quotation: not glued to "said"
    ('He said "hello" then.', "en", ["He", "said", 'hello"', "then."]),
])
def test_units_keep_closing_punctuation_and_leave_opening_ones(text, lang, surfaces):
    units = tm._units(SttSegment(0.0, 2.0, text, lang, -0.2, 0.05, [], "A"), lang)
    got = [u.surface for u in units]
    if surfaces is not None:
        assert got == surfaces
    assert not any(s.endswith(("「", "“", "«")) for s in got)
    if lang in ("ja", "zh"):  # the first sentence still ends at its 。
        assert any(s.endswith("。") for s in got[:-1])


def test_french_spaced_punctuation_counts_sentences():
    # the punctuation stands alone, as French writes it: 3 sentences of 3, 2 and 2 words
    ctx = _build([_useg("A", "fr", 0.0, 4.0, "Comment ça va ? Très bien ! On commence ?")],
                 primary="fr")
    TextMetrics()(ctx)
    d, c = ctx.delivery_by_speaker["A"], ctx.content_by_speaker["A"]
    assert d.sentence_completion_ratio == 1.0
    assert c.mean_sentence_length_words == pytest.approx(7 / 3, abs=1e-3)


_EN_WORDS = ["so", "the", "meeting", "is", "long.", "what?", "um", "really", "report", "today,"]
_RU_WORDS = ["привет", "мир", "да.", "нет?", "хорошо", "встреча", "сегодня,"]


def _random_meeting(seed: int) -> Context:
    """Four speakers over ten minutes: timed and untimed utterances in a language with a text
    syllable counter (en) and one without (ru, acoustic nuclei), turns that run over each
    other, and diarized time that covers an untimed utterance only in part."""
    rng = random.Random(seed)
    segs, diar = [], []
    t = 0.0
    while t < 600:
        spk, lang = f"S{rng.randrange(4)}", rng.choice(["en", "ru"])
        words = [rng.choice(_EN_WORDS if lang == "en" else _RU_WORDS) for _ in range(rng.randrange(1, 12))]
        if rng.random() < 0.4:
            end = round(t + 0.4 * len(words), 2)
            segs.append(_useg(spk, lang, round(t, 2), end, " ".join(words)))
            for _ in range(rng.randrange(1, 3)):
                a = round(rng.uniform(t - 0.5, end), 2)
                diar.append(DiarSegment(a, round(min(end + 0.5, a + rng.uniform(0.2, 3.0)), 2), spk))
        else:
            seg = _tseg(spk, lang, _spaced(words, t, 0.25, rng.choice([0.05, 0.1, 0.6, 1.2])))
            segs.append(seg)
            diar += [DiarSegment(w.start_sec, w.end_sec, spk) for w in seg.words]
            end = seg.end_sec
        t = max(0.0, end + rng.choice([-1.0, -0.3, 0.0, 0.2, 1.5, 4.0]))
    ctx = _build(segs, diar=diar, dist={"en": 0.5, "ru": 0.5})
    ctx.syllable_nuclei_sec = sorted(round(rng.uniform(0, 610), 3) for _ in range(1500))
    return ctx


@pytest.mark.parametrize("seed", range(6))
def test_span_lookups_of_the_nearby_spans_only_change_no_output(seed, monkeypatch):
    # 2026-11-19, review LXS-03: the rate curve's windows and the untimed and acoustic
    # syllable paths read only the spans near each window, utterance or piece
    def run() -> list[str]:
        ctx = _random_meeting(seed)
        TextMetrics()(ctx)
        d = ctx.delivery_by_speaker
        assert sum(len(x.rate_curve_wpm) for x in d.values()) > 8
        assert any(x.speaking_rate_syl_per_sec is not None for x in d.values())
        return [repr(getattr(ctx, k)) for k in TextMetrics.provides]

    got = run()
    monkeypatch.setattr(tm._SpanIndex, "near", lambda self, a, b: self.spans)  # every span
    assert run() == got
