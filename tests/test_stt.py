"""STT stage: coverage of every speech region, chunk languages, code mapping, model
loading and fallbacks; the Whisper wrapper's pure parts (decoding fallback, DTW word
timings, word grouping).

``stt_models.Whisper`` is replaced by a fake at its seam (load / transcribe /
detect_language); torch and transformers are never imported. No weights, no network.
"""

from __future__ import annotations

import contextlib
import random
import string
import sys
import threading
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from audioanalizer.config import Config, SttTier
from audioanalizer.pipeline.base import Context, SpeechRegion, SttSegment, SttWord
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import build_language_info, undetermined_language
from audioanalizer.pipeline.stages.stt import (
    Stt,
    carry_confidence,
    plan_chunks,
    snap_to_speech,
    span_language,
    split_long_region,
    whisper_language,
)
from audioanalizer.schema import output as S

SR = 16000
WHISPER = "openai/whisper-large-v3"  # SttConfig.model

VOXLINGUA107 = (  # speechbrain/lang-id-voxlingua107-ecapa labels
    "ab", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "ceb",
    "cs", "cy", "da", "de", "el", "en", "eo", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl",
    "gn", "gu", "gv", "ha", "haw", "hi", "hr", "ht", "hu", "hy", "ia", "id", "is", "it", "iw",
    "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi",
    "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps",
    "pt", "ro", "ru", "sa", "sco", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv",
    "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "war", "yi",
    "yo", "zh",
)
NOT_IN_WHISPER = {"ab", "ceb", "eo", "gn", "gv", "ia", "iw", "sco", "war"}
_NO_MODELS_DIR = Path(__file__).parent / "no-such-models-dir"


# ------------------------------------------------------------------ fakes


class FakeWhisper:
    """Stands in for ``stt_models.Whisper``: rejects language codes it has no token for,
    like the real wrapper, and returns one transcript over the whole clip with two words
    (the second running past the clip's end)."""

    instances: ClassVar[list[FakeWhisper]] = []
    fail_ids: ClassVar[dict[str, Exception]] = {}
    detect: ClassVar[tuple[str, float]] = ("en", 0.97)
    probs: ClassVar[list[tuple[str, float]] | None] = None  # detect_language's ranking
    accepted: ClassVar[frozenset[str]] = stt_mod._WHISPER_LANGS
    logprobs: ClassVar[dict[str, float]] = {}  # avg_logprob per decoded language (else -0.2)
    texts: ClassVar[dict[str, str]] = {}  # transcript per decoded language (else " Hello world.")

    def __init__(self, repo: str, device: str, cache_dir: Path, offline: bool):
        self.repo, self.device, self.cache_dir, self.offline = repo, device, cache_dir, offline
        self.calls: list[tuple[float, str | None]] = []
        self.options: list[tuple[int, list[str], bool]] = []
        self.detected: list[float] = []

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline) -> FakeWhisper:
        if repo in cls.fail_ids:
            raise cls.fail_ids[repo]
        model = cls(repo, device, cache_dir, offline)
        cls.instances.append(model)
        return model

    def transcribe(self, clip, sr, *, language, beam_size, keywords, word_timestamps):
        if language is not None and language not in self.accepted:
            raise ValueError(f"{language!r} is not a language token of this Whisper model")
        dur = len(clip) / sr
        self.calls.append((dur, language))
        self.options.append((beam_size, list(keywords), word_timestamps))
        lang, prob = (language, None) if language else self.detect
        words = [M.WhisperWord(" Hello", 0.0, dur / 2, 0.9),
                 M.WhisperWord(" world.", dur / 2, dur + 0.5, 0.8)] if word_timestamps else []
        if word_timestamps and lang in self.texts:  # a set transcript: its words, evenly
            toks = self.texts[lang].split()
            words = [M.WhisperWord(" " + t, i * dur / len(toks), (i + 1) * dur / len(toks), 0.9)
                     for i, t in enumerate(toks)]
        return M.WhisperTranscript(self.texts.get(lang, " Hello world."), lang, prob,
                                   self.logprobs.get(lang, -0.2),
                                   0.01, words)

    def detect_language(self, clip, sr):
        self.detected.append(len(clip) / sr)
        lang, prob = self.detect
        return lang, prob, list(self.probs or [(lang, prob)])


@pytest.fixture
def fake_whisper(monkeypatch):
    FakeWhisper.instances = []
    FakeWhisper.fail_ids = {}
    FakeWhisper.detect = ("en", 0.97)
    FakeWhisper.probs = None
    FakeWhisper.accepted = stt_mod._WHISPER_LANGS
    FakeWhisper.logprobs = {}
    FakeWhisper.texts = {}
    monkeypatch.setattr(M, "Whisper", FakeWhisper)
    monkeypatch.setattr(M, "QwenAligner", MissingAligner)  # Whisper keeps its DTW words
    return FakeWhisper


class MissingAligner:
    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        raise OSError("aligner weights missing")


def _all_calls(fake) -> list[tuple[float, str | None]]:
    return [c for m in fake.instances for c in m.calls]


def _ctx(regions, duration=30.0, language=None, tmp_path: Path | None = None) -> Context:
    cfg = Config()
    cfg.stt.backend = "whisper"  # Whisper behaviour; the tiered router: test_stt_router
    # the fake detects 'en' for everything; the check itself: test_forced_language_*
    cfg.stt.min_forced_language_prob = 0.0
    cfg.stt.rescore_language_mass = 0.0  # likewise; the rescoring: test_stt_router
    cfg.stt.sparse_redecode_ratio = 0.0  # the fake's two words; the re-decode: test_sparse_*
    cfg.stt.sparse_hole_ratio = 0.0  # likewise
    # never a real models dir: real weights there must not change what is tested
    cfg.models_dir = tmp_path if tmp_path is not None else _NO_MODELS_DIR
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    rng = np.random.default_rng(0)
    ctx.audio = (0.1 * rng.standard_normal(int(duration * SR))).astype(np.float32)
    ctx.sample_rate = SR
    ctx.speech_regions = [SpeechRegion(s, e) for s, e in regions]
    ctx.language = language if language is not None else undetermined_language()
    return ctx


def _lid(windows, min_confidence=0.8, min_dwell_sec=12.0) -> S.LanguageInfo:
    return build_language_info(windows, min_confidence=min_confidence, min_dwell_sec=min_dwell_sec)


def _codes(ctx) -> list[str]:
    return [w.code for w in ctx.warnings]


def _covered(ctx, start, end) -> bool:
    return any(s.start_sec <= start + 1e-6 and s.end_sec >= end - 1e-6 for s in ctx.stt_segments)


# --------------------------------------------------------------- coverage


def test_every_speech_region_is_transcribed(fake_whisper, no_network):
    """LID classifies only regions >= 3 s; the short ones must still be transcribed."""
    regions = [(0.5, 2.5), (3.0, 9.0), (9.5, 11.0), (12.0, 18.0)]
    lid = _lid([(3.0, 6.0, "en", 0.95), (6.0, 9.0, "en", 0.95),
                (12.0, 15.0, "en", 0.95), (15.0, 18.0, "en", 0.95)])
    ctx = _ctx(regions, language=lid)
    ctx.config.stt.word_timestamps = False  # one segment per chunk (words move the edges)
    Stt()(ctx)
    for s, e in regions:
        assert _covered(ctx, s, e), (s, e)
    assert "STT_UNTRANSCRIBED" not in _codes(ctx)
    # (0.5-2.5) lies outside every LID span: detected; the rest is one forced-en chunk
    assert sorted(_all_calls(fake_whisper)) == [(2.0, None), (15.0, "en")]
    assert len(fake_whisper.instances) == 1  # one model for every chunk


def test_synthetic_conversation_fully_transcribed_after_lid(fake_whisper, monkeypatch):
    """The reviewed failure: energy VAD + ECAPA LID on the synthetic conversation left
    B's 1.5 s and 1.3 s turns (under min_segment_sec) out of the transcript."""
    from audioanalizer.pipeline.stages.language_id import LanguageId
    from audioanalizer.pipeline.stages.vad import energy_vad
    from tests.synth import two_speaker_conversation

    class English:
        def classify_batch(self, wav):
            return None, [float(np.log(0.95))], [0], ["en: English"]

    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a
    monkeypatch.setitem(sys.modules, "torch", torch)
    audio, _turns, dur = two_speaker_conversation()
    ctx = _ctx([], duration=dur)
    ctx.config.stt.word_timestamps = False  # one segment per chunk (words move the edges)
    ctx.audio = audio
    ctx.speech_regions = energy_vad(audio, SR, ctx.config.vad)
    assert any(r.end_sec - r.start_sec < 3.0 for r in ctx.speech_regions)
    lid = LanguageId()
    monkeypatch.setattr(lid, "_load", lambda c, k: English())
    lid(ctx)
    Stt()(ctx)
    for r in ctx.speech_regions:
        assert _covered(ctx, r.start_sec, r.end_sec), (r.start_sec, r.end_sec)


def test_whole_file_path_follows_vad(fake_whisper):
    """Without LID segments, only speech is sent, starting at the first speech region."""
    ctx = _ctx([(40.0, 52.0), (53.0, 60.0)], duration=70.0)
    Stt()(ctx)
    assert min(s.start_sec for s in ctx.stt_segments) == pytest.approx(40.0)
    assert sorted(_all_calls(fake_whisper)) == [(20.0, None)]


def test_chunks_respect_max_and_region_boundaries():
    regions = [SpeechRegion(float(t), float(t) + 3.0) for t in range(0, 100, 4)]
    audio = np.zeros(110 * SR, dtype=np.float32)
    chunks = plan_chunks(regions, [], audio, SR, 30.0)
    starts = {r.start_sec for r in regions}
    ends = {r.end_sec for r in regions}
    assert all(c.end_sec - c.start_sec <= 30.0 for c in chunks)
    assert all(c.start_sec in starts and c.end_sec in ends for c in chunks)
    assert sum(len(c.pieces) for c in chunks) == len(regions)


def test_long_region_cut_at_quietest_points():
    rng = np.random.default_rng(1)
    audio = (0.3 * rng.standard_normal(70 * SR)).astype(np.float32)
    for dip in (20.0, 47.0):
        audio[int(dip * SR) : int((dip + 0.1) * SR)] *= 0.001
    pieces = split_long_region(0.0, 70.0, audio, SR, 30.0)
    assert len(pieces) == 3
    assert pieces[0][1] == pytest.approx(20.05, abs=0.06)
    assert pieces[1][1] == pytest.approx(47.05, abs=0.06)
    assert all(e - s <= 30.0 for s, e in pieces)


def test_chunk_never_spans_a_language_switch():
    lid = _lid([(0.0, 5.0, "en", 0.95), (5.0, 10.0, "en", 0.95), (10.0, 15.0, "en", 0.95),
                (16.0, 21.0, "ko", 0.95), (21.0, 26.0, "ko", 0.95), (26.0, 31.0, "ko", 0.95)])
    regions = [SpeechRegion(0.0, 15.0), SpeechRegion(16.0, 31.0)]
    chunks = plan_chunks(regions, lid.segments, np.zeros(40 * SR, np.float32), SR, 30.0)
    assert [(c.start_sec, c.end_sec, c.language) for c in chunks] == [
        (0.0, 15.0, "en"), (16.0, 31.0, "ko")
    ]


def test_low_confidence_window_does_not_force_a_language(fake_whisper):
    lid = _lid([(2.0, 7.0, "en", 0.93), (7.0, 12.0, "hi", 0.34), (12.0, 17.0, "en", 0.91)])
    ctx = _ctx([(2.0, 17.0)], language=lid)
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(15.0, "en")]  # one chunk, never forced to hi


def test_span_language_needs_one_language_covering_half():
    spans = [S.LanguageSpan(start_sec=0.0, end_sec=10.0, language="en", confidence=0.9)]
    assert span_language(2.0, 8.0, spans) == "en"
    assert span_language(8.0, 20.0, spans) is None  # covered 2 of 12 s
    spans.append(S.LanguageSpan(start_sec=10.0, end_sec=20.0, language="ko", confidence=0.9))
    assert span_language(8.0, 12.0, spans) is None  # two languages


# ---------------------------------------------------------- language codes


def test_voxlingua_codes_map_to_whisper_or_detection():
    for code in VOXLINGUA107:
        mapped = whisper_language(code)
        if code in NOT_IN_WHISPER - {"iw"}:
            assert mapped is None, code
        else:
            assert mapped in stt_mod._WHISPER_LANGS, code
    assert len(stt_mod._WHISPER_LANGS) == 100
    assert whisper_language("iw") == whisper_language("he") == "he"
    assert whisper_language("jv") == "jw"
    assert whisper_language("und") is None
    assert whisper_language(None) is None


def test_hebrew_reaches_whisper_as_he(fake_whisper):
    lid = _lid([(1.0, 5.0, "iw", 0.97), (5.0, 9.0, "iw", 0.97)])  # VoxLingua107 label
    ctx = _ctx([(1.0, 9.0)], language=lid)
    Stt()(ctx)  # 'iw' is no Whisper language token: it would be rejected
    assert _all_calls(fake_whisper) == [(8.0, "he")]
    assert {s.language for s in ctx.stt_segments} == {"he"}


def test_language_whisper_lacks_is_detected(fake_whisper):
    lid = _lid([(1.0, 5.0, "sco", 0.95), (5.0, 9.0, "sco", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, None)]
    assert {s.language for s in ctx.stt_segments} == {"en"}  # what Whisper detected


def test_rejected_language_is_retried_with_detection(fake_whisper):
    fake_whisper.accepted = frozenset({"ko"})  # e.g. a fine-tune with a restricted vocabulary
    lid = _lid([(1.0, 5.0, "en", 0.95), (5.0, 9.0, "en", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    Stt()(ctx)
    assert "STT_LANGUAGE_REJECTED" in _codes(ctx)
    assert _all_calls(fake_whisper) == [(8.0, None)]
    assert ctx.stt_segments


def _check_on(ctx, min_prob=0.1):
    ctx.config.stt.min_forced_language_prob = min_prob
    return ctx


def test_forced_language_whisper_does_not_hear_is_overridden(fake_whisper):
    """English that language ID took for Welsh: forcing 'cy' would make Whisper translate."""
    fake_whisper.detect = ("en", 0.98)
    fake_whisper.probs = [("en", 0.98), ("cy", 0.004)]
    lid = _lid([(1.0, 5.0, "cy", 0.9), (5.0, 9.0, "cy", 0.9)])
    ctx = _check_on(_ctx([(1.0, 9.0)], language=lid))
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, "en")]
    assert {s.language for s in ctx.stt_segments} == {"en"}
    warn = [w for w in ctx.warnings if w.code == "STT_LANGUAGE_OVERRIDDEN"]
    assert len(warn) == 1 and "'cy'" in warn[0].message and "'en'" in warn[0].message


def test_forced_language_whisper_also_hears_is_kept(fake_whisper):
    fake_whisper.detect = ("en", 0.7)
    fake_whisper.probs = [("en", 0.7), ("cy", 0.25)]
    lid = _lid([(1.0, 5.0, "cy", 0.9), (5.0, 9.0, "cy", 0.9)])
    ctx = _check_on(_ctx([(1.0, 9.0)], language=lid))
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, "cy")]
    assert "STT_LANGUAGE_OVERRIDDEN" not in _codes(ctx)


def test_forced_language_check_off_always_forces(fake_whisper):
    fake_whisper.probs = [("en", 0.98), ("cy", 0.004)]
    lid = _lid([(1.0, 5.0, "cy", 0.9), (5.0, 9.0, "cy", 0.9)])
    ctx = _check_on(_ctx([(1.0, 9.0)], language=lid), min_prob=0.0)
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, "cy")]
    assert fake_whisper.instances[0].detected == []  # no detection pass at all


def test_forced_language_kept_when_detection_fails(fake_whisper, monkeypatch):
    def broken(self, clip, sr):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(FakeWhisper, "detect_language", broken)
    lid = _lid([(1.0, 5.0, "cy", 0.9), (5.0, 9.0, "cy", 0.9)])
    ctx = _check_on(_ctx([(1.0, 9.0)], language=lid))
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, "cy")]


def test_forced_language_veto_helper():
    class Det:
        def __init__(self, ranked):
            self.ranked = ranked

        def detect_language(self, clip, sr):
            return (*self.ranked[0], self.ranked)

    clip = np.zeros(SR, np.float32)
    assert stt_mod.forced_language_veto(Det([("en", 0.9), ("cy", 0.01)]), clip, "cy", 0.1) == (
        "en", 0.9, 0.01)
    assert stt_mod.forced_language_veto(Det([("en", 0.9), ("cy", 0.1)]), clip, "cy", 0.1) is None
    assert stt_mod.forced_language_veto(Det([("cy", 0.05)]), clip, "cy", 0.1) is None  # top
    assert stt_mod.forced_language_veto(Det([("en", 0.9)]), clip, "sw", 0.1) == ("en", 0.9, 0.0)


def test_whisper_tier_without_force_language_detects(fake_whisper):
    lid = _lid([(1.0, 5.0, "en", 0.95), (5.0, 9.0, "en", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    ctx.config.stt.backend = "tiered"
    ctx.config.stt.tiers = [SttTier(backend="whisper", force_language=False)]
    Stt()(ctx)
    assert _all_calls(fake_whisper) == [(8.0, None)]
    assert len(fake_whisper.instances) == 1  # the tier and the last resort share the model


def test_value_error_leaves_only_that_chunk_untranscribed(fake_whisper, monkeypatch):
    real = FakeWhisper.transcribe

    def picky(self, clip, sr, **kw):
        if len(clip) / sr < 3.0:
            raise ValueError("input rejected")
        return real(self, clip, sr, **kw)

    monkeypatch.setattr(FakeWhisper, "transcribe", picky)
    lid = _lid([(5.0, 10.0, "en", 0.95), (10.0, 15.0, "en", 0.95), (15.0, 20.0, "en", 0.95)])
    ctx = _ctx([(0.5, 2.5), (5.0, 20.0)], language=lid)
    Stt()(ctx)
    warn = [w for w in ctx.warnings if w.code == "STT_UNTRANSCRIBED"]
    assert [(w.start_sec, w.end_sec) for w in warn] == [(0.5, 2.5)]
    assert _covered(ctx, 5.0, 20.0)



def test_whisper_text_still_looping_after_every_temperature_is_dropped(fake_whisper, monkeypatch):
    """Whisper keeps its best failed attempt; a loop must not reach the transcript."""
    real = FakeWhisper.transcribe

    def looping(self, clip, sr, **kw):
        out = real(self, clip, sr, **kw)
        if len(clip) / sr < 3.0:
            out.text, out.words = " thank you." * 40, []
        return out

    monkeypatch.setattr(FakeWhisper, "transcribe", looping)
    lid = _lid([(5.0, 10.0, "en", 0.95), (10.0, 15.0, "en", 0.95), (15.0, 20.0, "en", 0.95)])
    ctx = _ctx([(0.5, 2.5), (5.0, 20.0)], language=lid)
    Stt()(ctx)
    assert not any("thank you" in s.text for s in ctx.stt_segments)
    warn = [w for w in ctx.warnings if w.code == "STT_UNTRANSCRIBED"]
    assert [(w.start_sec, w.end_sec) for w in warn] == [(0.5, 2.5)]
    assert "repeats itself" in warn[0].message
    assert _covered(ctx, 5.0, 20.0)

# -------------------------------------------------------------- words / text


def test_raw_token_kept_with_its_space(fake_whisper):
    ctx = _ctx([(1.0, 5.0)])
    Stt()(ctx)
    words = ctx.stt_segments[0].words
    assert [w.text for w in words] == ["Hello", "world."]
    assert [w.raw for w in words] == [" Hello", " world."]
    assert [w.confidence for w in words] == [0.9, 0.8]  # Whisper's word probabilities
    assert "".join(w.raw for w in words).strip() == ctx.stt_segments[0].text
    # times are file times, clamped to the chunk
    assert words[0].start_sec == pytest.approx(1.0)
    assert ctx.stt_segments[0].end_sec == pytest.approx(5.0)
    seg = ctx.stt_segments[0]
    assert (seg.avg_logprob, seg.no_speech_prob, seg.model) == (-0.2, 0.01, WHISPER)


class EvenAligner:
    """Times the words of the text evenly over the clip, 0.1 s into each slot."""

    calls: ClassVar[list[tuple[str, str]]] = []

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        return cls()

    def align(self, clip, sr, text, language):
        EvenAligner.calls.append((text, language))
        words = text.split()
        step = len(clip) / sr / len(words)
        return [{"text": w.strip(".,"), "start_time": i * step + 0.1,
                 "end_time": (i + 1) * step} for i, w in enumerate(words)]


def _word(text, start, end, conf=None, raw=None):
    return SttWord(text=text.strip(), start_sec=start, end_sec=end, confidence=conf,
                   raw=raw if raw is not None else text)


def test_word_after_a_pause_is_pulled_into_the_speech_it_overlaps_most():
    pieces = [(1.0, 3.0), (3.0, 4.0), (5.0, 8.0)]  # the first two touch: one stretch
    words = [
        _word(" one", 1.0, 3.6),
        _word(" two", 3.6, 5.4),  # DTW: starts in the silence, 0.4 s of it in speech
        _word(" three", 5.4, 7.0),
        _word(" four", 7.0, 8.3),  # past the speech: its end is cut
        _word(" hum", 8.3, 8.6),  # overlaps no speech: left alone
    ]
    snap_to_speech(words, pieces)
    assert [(w.start_sec, w.end_sec) for w in words] == [
        (1.0, 3.6), (5.0, 5.4), (5.4, 7.0), (7.0, 8.0), (8.3, 8.6)]
    early = [_word(" two", 3.6, 5.4)]  # mostly in the stretch before: its end is cut
    snap_to_speech(early, [(1.0, 5.0), (5.3, 8.0)])
    assert (early[0].start_sec, early[0].end_sec) == (3.6, 5.0)


def test_whisper_words_are_snapped_to_the_chunk_speech(fake_whisper):
    ctx = _ctx([(1.0, 3.0), (4.0, 9.0)])
    ctx.config.stt.align_whisper = False
    Stt()(ctx)
    # " Hello" 1.0-5.0 lies mostly in the first region, " world." 5.0-9.0 in the second
    words = [w for s in ctx.stt_segments for w in s.words]
    assert [(w.start_sec, w.end_sec) for w in words] == [(1.0, 3.0), (5.0, 9.0)]
    assert [s.text for s in ctx.stt_segments] == ["Hello", "world."]  # split at the gap


def test_whisper_text_is_retimed_by_the_aligner_keeping_its_probabilities(
    fake_whisper, monkeypatch
):
    EvenAligner.calls = []
    monkeypatch.setattr(M, "QwenAligner", EvenAligner)
    ctx = _ctx([(1.0, 5.0)])
    Stt()(ctx)
    assert EvenAligner.calls == [("Hello world.", "en")]
    (seg,) = ctx.stt_segments
    assert [(w.text, w.start_sec, w.end_sec) for w in seg.words] == [
        ("Hello", 1.1, 3.0), ("world.", 3.1, 5.0)]
    assert [w.confidence for w in seg.words] == pytest.approx([0.9, 0.8])  # Whisper's, not the aligner's
    assert "".join(w.raw for w in seg.words) == seg.text == "Hello world."
    assert seg.model == WHISPER
    assert "STT_NO_WORD_TIMINGS" not in _codes(ctx)


def test_whisper_keeps_dtw_words_when_not_retimed(fake_whisper, monkeypatch):
    EvenAligner.calls = []
    monkeypatch.setattr(M, "QwenAligner", EvenAligner)
    off = _ctx([(1.0, 5.0)])
    off.config.stt.align_whisper = False
    Stt()(off)
    nl = _ctx([(1.0, 5.0)], language=_lid([(1.0, 5.0, "nl", 0.95)], min_dwell_sec=1.0))
    Stt()(nl)  # Dutch: a language the aligner lacks
    assert EvenAligner.calls == []
    for ctx in (off, nl):
        words = ctx.stt_segments[0].words
        assert [(w.start_sec, w.end_sec) for w in words] == [(1.0, 3.0), (3.0, 5.0)]


class PauseAligner(EvenAligner):
    """Times "Next" from the end of "there." across the silence, as Qwen3-ForcedAligner
    does after a long pause (FLEURS ko, 2026-11-22)."""

    def align(self, clip, sr, text, language):
        return [{"text": "Hello", "start_time": 0.0, "end_time": 1.0},
                {"text": "there", "start_time": 1.0, "end_time": 2.0},
                {"text": "Next", "start_time": 2.0, "end_time": 7.0},
                {"text": "words", "start_time": 7.0, "end_time": 8.0}]


def test_aligner_words_are_snapped_to_the_speech(monkeypatch):
    """A word the aligner starts in the pause before it (2 s of its 5 s here, 6 of 7 s on
    FLEURS ko) is pulled into the VAD speech it overlaps most, as Whisper's DTW words are:
    otherwise its midpoint falls in the sentence before, which a session's utterance or a
    speaker turn then gets."""
    monkeypatch.setattr(M, "QwenAligner", PauseAligner)
    ctx = _ctx([(1.0, 3.0), (7.0, 9.0)])
    seg = SttSegment(start_sec=1.0, end_sec=9.0, text="Hello there. Next words.", language="en",
                     avg_logprob=None, no_speech_prob=None, words=[])
    state = stt_mod._Pass()
    state.untimed.append(seg)
    out = Stt()._align_untimed(ctx, ctx.config.stt, ctx.audio, state)
    assert [(w.text, w.start_sec, w.end_sec) for s in out for w in s.words] == [
        ("Hello", 1.0, 2.0), ("there.", 2.0, 3.0), ("Next", 7.0, 8.0), ("words.", 8.0, 9.0)]
    assert [s.text for s in out] == ["Hello there.", "Next words."]


class FlakyAligner(EvenAligner):
    """EvenAligner that raises the first `fail_first` calls, and every call on `fail_on`."""

    loaded: ClassVar[list[str]] = []
    fail_first: ClassVar[int] = 0
    fail_on: ClassVar[str | None] = None
    tries: ClassVar[int] = 0

    def __init__(self, device="cpu"):
        self.device = device

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        cls.loaded.append(device)
        return cls(device)

    def align(self, clip, sr, text, language):
        FlakyAligner.tries += 1
        if FlakyAligner.tries <= FlakyAligner.fail_first or self.device == FlakyAligner.fail_on:
            raise RuntimeError("CUDA out of memory")
        return super().align(clip, sr, text, language)


@pytest.fixture
def flaky_aligner(monkeypatch):
    FlakyAligner.loaded, FlakyAligner.tries = [], 0
    FlakyAligner.fail_first, FlakyAligner.fail_on = 0, None
    monkeypatch.setattr(M, "QwenAligner", FlakyAligner)
    return FlakyAligner


def _timed_words(ctx):
    return [(w.text, w.start_sec, w.end_sec) for s in ctx.stt_segments for w in s.words]


def test_aligner_that_fails_once_is_retried(fake_whisper, flaky_aligner):
    flaky_aligner.fail_first = 1
    ctx = _ctx([(1.0, 5.0)])
    Stt()(ctx)
    assert _timed_words(ctx) == [("Hello", 1.1, 3.0), ("world.", 3.1, 5.0)]  # the aligner's
    assert flaky_aligner.loaded == ["cpu"]


def test_aligner_failing_on_the_gpu_falls_back_to_a_cpu_copy(fake_whisper, flaky_aligner):
    flaky_aligner.fail_on = "cuda"
    ctx = _ctx([(1.0, 5.0)])
    ctx.device = "cuda"
    Stt()(ctx)
    assert _timed_words(ctx) == [("Hello", 1.1, 3.0), ("world.", 3.1, 5.0)]
    assert flaky_aligner.loaded == ["cuda", "cpu"]


def test_aligner_failing_everywhere_names_what_it_raised(monkeypatch, flaky_aligner):
    """Speech-LLM text the aligner cannot time stays whole, the warning says why."""
    flaky_aligner.fail_first = 99
    ctx = _ctx([(1.0, 5.0)])
    st = Stt()
    seg = SttSegment(start_sec=1.0, end_sec=5.0, text="Hello world.", language="en",
                     avg_logprob=None, no_speech_prob=None, words=[])
    state = stt_mod._Pass()
    state.untimed.append(seg)
    out = st._align_untimed(ctx, ctx.config.stt, ctx.audio, state)
    assert [s.words for s in out] == [[]]
    assert "STT_NO_WORD_TIMINGS" not in _codes(ctx)  # warned once the transcript is final
    Stt._warn_untimed(ctx, out, state)
    (w,) = [w for w in ctx.warnings if w.code == "STT_NO_WORD_TIMINGS"]
    assert "RuntimeError on 1" in w.message
    assert flaky_aligner.tries == 2  # on the CPU: once more after emptying the cache, no copy


@pytest.mark.parametrize("on", [True, False])
def test_speech_llm_english_under_a_welsh_label_is_timed_as_english(monkeypatch, on):
    """Granite's English on a span the language ID heard as Welsh: the label is checked
    before the aligner runs (stt.text_language_check), so the aligner, which has no Welsh,
    times it in English instead of leaving it without words (and so without a speaker
    where it spans a turn change; VoxPopuli session vp06, 2026-11-15)."""
    EvenAligner.calls = []
    monkeypatch.setattr(M, "QwenAligner", EvenAligner)
    ctx = _ctx([(1.0, 5.0)])
    ctx.config.stt.text_language_check = on
    text = "The second source is a lot of smaller changes."
    seg = SttSegment(start_sec=1.0, end_sec=5.0, text=text, language="cy",
                     avg_logprob=None, no_speech_prob=None, words=[])
    state = stt_mod._Pass()
    state.untimed.append(seg)
    out = Stt()._align_untimed(ctx, ctx.config.stt, ctx.audio, state)
    Stt._warn_untimed(ctx, out, state)
    assert EvenAligner.calls == ([(text, "en")] if on else [])
    assert {s.language for s in out} == {"en" if on else "cy"}
    assert bool([w for s in out for w in s.words]) is on
    assert ("STT_NO_WORD_TIMINGS" in _codes(ctx)) is not on
    assert ("STT_LANGUAGE_RELABELLED" in _codes(ctx)) is on


def test_missing_aligner_keeps_whisper_dtw_words_without_a_warning(fake_whisper):
    ctx = _ctx([(1.0, 5.0)])  # the fixture's aligner cannot load
    Stt()(ctx)
    words = ctx.stt_segments[0].words
    assert [(w.text, w.confidence) for w in words] == [("Hello", 0.9), ("world.", 0.8)]
    assert "STT_NO_WORD_TIMINGS" not in _codes(ctx)


def test_confidence_carries_over_by_shared_characters():
    old = [_word(" Hello", 0, 1, 0.9), _word(",", 1, 1, 0.5, raw=","), _word(" world.", 1, 2, 0.6)]
    new = [_word("Hello,", 0, 1), _word(" world.", 1, 2)]
    carry_confidence(old, new)
    assert new[0].confidence == pytest.approx((5 * 0.9 + 1 * 0.5) / 6)
    assert new[1].confidence == pytest.approx(0.6)
    # Chinese: Whisper's two-character word, the aligner's characters
    old = [_word("你好", 0, 1, 0.8, raw="你好"), _word("世界。", 1, 2, 0.4, raw="世界。")]
    new = [_word(c, 0, 1, raw=r) for c, r in (("你", "你"), ("好", "好"), ("世", "世"),
                                               ("界。", "界。"))]
    carry_confidence(old, new)
    assert [w.confidence for w in new] == [0.8, 0.8, 0.4, 0.4]
    other = [_word("Goodbye", 0, 1)]  # not the same text: nothing carried
    carry_confidence([_word(" Hello", 0, 1, 0.9)], other)
    assert other[0].confidence is None


def test_decoding_options_reach_the_model(fake_whisper):
    ctx = _ctx([(1.0, 5.0)])
    ctx.config.stt.beam_size = 3
    ctx.config.stt.keywords = ["Watsonx", "Kim Insoo"]
    ctx.config.stt.word_timestamps = False
    Stt()(ctx)
    (model,) = fake_whisper.instances
    assert model.options == [(3, ["Watsonx", "Kim Insoo"], False)]
    (seg,) = ctx.stt_segments  # no word timings: one segment over the chunk
    assert (seg.start_sec, seg.end_sec, seg.text, seg.words) == (1.0, 5.0, "Hello world.", [])


def test_silent_chunk_gives_no_segment(fake_whisper, monkeypatch):
    def silent(self, clip, sr, *, language, **kw):
        return M.WhisperTranscript("", language or "en", None, -1.5, 0.9)

    monkeypatch.setattr(FakeWhisper, "transcribe", silent)
    ctx = _ctx([(1.0, 5.0)])
    Stt()(ctx)
    assert ctx.stt_segments == []
    assert "STT_EMPTY" in _codes(ctx)


def _rate_whisper(monkeypatch, sparse: dict[float, int]):
    """Whisper writing 2.5 words per second of clip, except `sparse` clip lengths -> words."""
    def transcribe(self, clip, sr, *, language, beam_size, keywords, word_timestamps):
        dur = len(clip) / sr
        self.calls.append((round(dur, 2), language))
        n = next((k for d, k in sparse.items() if abs(dur - d) < 0.01), round(2.5 * dur))
        step = dur / max(1, n)
        words = [M.WhisperWord(f" w{i}", i * step, (i + 1) * step, 0.9) for i in range(n)]
        text = "".join(w.text for w in words)
        return M.WhisperTranscript(text, language or "en", None if language else 0.97, -0.2,
                                   0.01, words)

    monkeypatch.setattr(FakeWhisper, "transcribe", transcribe)


# five 20 s chunks set the rate; the sixth, 22 s in two pieces, comes out sparse
_RATE_REGIONS = [(21.0 * k, 21.0 * k + 20.0) for k in range(5)] + [(105.0, 115.0), (116.0, 127.0)]


def _words_in(ctx, start, end) -> int:
    return sum(len(s.text.split()) for s in ctx.stt_segments if start <= s.start_sec < end)


def test_sparse_whisper_chunk_is_decoded_again_in_parts(fake_whisper, monkeypatch):
    _rate_whisper(monkeypatch, {22.0: 5})  # 5 words for 21 s of speech: sentences skipped
    ctx = _ctx(_RATE_REGIONS, duration=130.0)
    ctx.config.stt.sparse_redecode_ratio = 0.75
    Stt()(ctx)
    (warn,) = [w for w in ctx.warnings if w.code == "STT_SPARSE_REDECODED"]
    assert (warn.start_sec, warn.end_sec) == (105.0, 127.0)
    assert "5 words for 21.0 s of speech" in warn.message and "2 parts: 53 words" in warn.message
    # the parts, between the two pieces (half the chunk: 11 s at most), forced to the
    # language the chunk was decoded in
    assert _all_calls(fake_whisper)[-2:] == [(10.0, "en"), (11.0, "en")]
    assert _words_in(ctx, 105.0, 127.0) == 25 + 28
    assert _words_in(ctx, 0.0, 100.0) == 5 * 50  # the others as decoded


def test_slow_speech_keeps_its_one_decoding_when_the_parts_say_the_same(fake_whisper,
                                                                       monkeypatch):
    _rate_whisper(monkeypatch, {22.0: 5, 10.0: 3, 11.0: 4})  # 7: not clearly more
    ctx = _ctx(_RATE_REGIONS, duration=130.0)
    ctx.config.stt.sparse_redecode_ratio = 0.75
    Stt()(ctx)
    assert "STT_SPARSE_REDECODED" not in _codes(ctx)
    assert len(_all_calls(fake_whisper)) == 6 + 2  # tried
    assert _words_in(ctx, 105.0, 127.0) == 5


def test_a_sparse_chunk_under_ten_seconds_keeps_its_one_decoding(fake_whisper, monkeypatch):
    """Cut in two, a 7 s chunk gives parts of 3.5 s or less, where Whisper writes its
    filler phrases ("Vielen Dank."): it is not decoded again however few words it holds
    (nor for a stretch holding none)."""
    _rate_whisper(monkeypatch, {7.0: 3})  # 3 words for 6.5 s of speech
    regions = _RATE_REGIONS[:5] + [(115.0, 118.0), (118.5, 122.0)]
    ctx = _ctx(regions, duration=130.0)
    ctx.config.stt.sparse_redecode_ratio = 0.75
    Stt()(ctx)
    calls = _all_calls(fake_whisper)
    assert len(calls) == 6 and calls[-1][0] == 7.0  # the chunk, decoded once
    assert "STT_SPARSE_REDECODED" not in _codes(ctx)
    assert _words_in(ctx, 115.0, 122.0) == 3


def test_a_few_chunks_give_no_rate_to_hold_a_sparse_one_against(fake_whisper, monkeypatch):
    _rate_whisper(monkeypatch, {22.0: 5})
    ctx = _ctx(_RATE_REGIONS[3:], duration=130.0)  # two 20 s chunks and the sparse one
    ctx.config.stt.sparse_redecode_ratio = 0.75
    Stt()(ctx)
    assert len(_all_calls(fake_whisper)) == 3
    assert "STT_SPARSE_REDECODED" not in _codes(ctx)


def _skipping_whisper(monkeypatch, hole_words: int):
    """Whisper writing 2.5 words per second of clip, except the 16 s chunk at 110-126 s
    (speech 110-118, 120-121.5, 123.5-126): 20 words in its first stretch, 6 in its last,
    the short utterance between them skipped. Decoded alone, that 1.5 s gives
    `hole_words`."""
    def transcribe(self, clip, sr, *, language, beam_size, keywords, word_timestamps):
        dur = round(len(clip) / sr, 2)
        self.calls.append((dur, language))
        if dur == 16.0:
            runs = [(0.0, 8.0, 20), (13.5, 16.0, 6)]
        else:
            runs = [(0.0, dur, hole_words if dur == 1.5 else round(2.5 * dur))]
        words: list[M.WhisperWord] = []
        for a, b, n in runs:
            step = (b - a) / max(1, n)
            words += [M.WhisperWord(f" w{len(words) + i}", a + i * step, a + (i + 1) * step, 0.9)
                      for i in range(n)]
        text = "".join(w.text for w in words)
        return M.WhisperTranscript(text, language or "en", None if language else 0.97, -0.2,
                                   0.01, words)

    monkeypatch.setattr(FakeWhisper, "transcribe", transcribe)


# five 20 s chunks set the rate; the sixth holds a long utterance and two short ones
_HOLE_REGIONS = [(21.0 * k, 21.0 * k + 20.0) for k in range(5)] + [
    (110.0, 118.0), (120.0, 121.5), (123.5, 126.0)]


@pytest.mark.parametrize("hole_words", [4, 0])
def test_a_sentence_skipped_beside_well_decoded_speech_is_decoded_again(
        fake_whisper, monkeypatch, hole_words):
    """26 words for 12 s of speech is near the median rate (2.5/s), but the 1.5 s stretch
    between the two others holds none of them: the chunk is decoded again in parts cut
    before and after it, kept with the skipped sentence back. A stretch that comes out
    empty again (noise) leaves the one decoding."""
    _skipping_whisper(monkeypatch, hole_words)
    ctx = _ctx(_HOLE_REGIONS, duration=130.0)
    ctx.config.stt.sparse_redecode_ratio = 0.75
    ctx.config.stt.sparse_hole_ratio = 0.25
    Stt()(ctx)
    assert _all_calls(fake_whisper)[-3:] == [(8.0, "en"), (1.5, "en"), (2.5, "en")]
    warns = [w for w in ctx.warnings if w.code == "STT_SPARSE_REDECODED"]
    if hole_words:
        (warn,) = warns
        assert "next to nothing in 120.0-121.5 s" in warn.message
        assert "3 parts: 30 words" in warn.message
        assert _words_in(ctx, 110.0, 126.0) == 30
    else:
        assert warns == []
        assert _words_in(ctx, 110.0, 126.0) == 26


def test_sparse_holes_are_stretches_of_speech_holding_too_few_words():
    chunk = stt_mod.Chunk(0.0, 9.0, "de", pieces=[(0.0, 4.0), (5.0, 6.5), (6.5, 7.0), (8.0, 9.0)])
    words = [SttWord(f"w{i}", 0.5 * i, 0.5 * i + 0.4, 0.9) for i in range(8)]  # 0-4 s
    words.append(SttWord("x", 8.1, 8.5, 0.9))
    seg = SttSegment(0.0, 9.0, "", "de", None, None, words)
    # 5-7 s (two touching pieces joined) holds nothing; 8-9 s holds one word in 1 s
    assert stt_mod.sparse_holes(chunk, [seg], "de", 0.6) == [(5.0, 7.0)]
    assert stt_mod.sparse_holes(chunk, [seg], "de", 1.2) == [(5.0, 7.0), (8.0, 9.0)]
    one = stt_mod.Chunk(0.0, 4.0, "de", pieces=[(0.0, 4.0)])
    assert stt_mod.sparse_holes(one, [SttSegment(0.0, 4.0, "", "de", None, None, [])],
                                "de", 0.6) == []  # one stretch: the rate check's


def test_sparse_parts_are_cut_before_and_after_a_hole():
    audio = np.full(12 * SR, 0.5, dtype=np.float32)
    chunk = stt_mod.Chunk(0.0, 9.0, "de", pieces=[(0.0, 4.0), (5.0, 6.0), (7.0, 9.0)])
    plain = stt_mod.sparse_parts(chunk, audio, SR, 12.0)  # half the chunk: 4.5 s at most
    assert [(p.start_sec, p.end_sec) for p in plain] == [(0.0, 4.0), (5.0, 9.0)]
    cut = stt_mod.sparse_parts(chunk, audio, SR, 12.0, cuts=[(5.0, 6.0)])
    assert [(p.start_sec, p.end_sec) for p in cut] == [(0.0, 4.0), (5.0, 6.0), (7.0, 9.0)]


def test_sparse_parts_cut_long_pieces_at_their_quietest_points():
    audio = np.full(40 * SR, 0.5, dtype=np.float32)
    audio[round(17.3 * SR) : round(17.4 * SR)] = 0.0  # a pause inside the second piece
    chunk = stt_mod.Chunk(2.0, 28.0, "it", pieces=[(2.0, 10.0), (11.0, 28.0)])
    parts = stt_mod.sparse_parts(chunk, audio, SR, 12.0)
    assert [(round(p.start_sec, 2), round(p.end_sec, 2)) for p in parts] == [
        (2.0, 10.0), (11.0, 17.31), (17.31, 28.0)]  # the first quiet frame
    assert all(p.language == "it" for p in parts)
    # half the chunk when that is shorter: a 9 s chunk of one piece in parts of 4.5 s at most
    short = stt_mod.sparse_parts(stt_mod.Chunk(0.0, 9.0, None, pieces=[(0.0, 9.0)]), audio,
                                 SR, 12.0)
    assert len(short) >= 2 and all(p.end_sec - p.start_sec <= 4.5 for p in short)


def test_transcript_units_count_characters_where_words_are_not_spaced():
    assert stt_mod.transcript_units("Grazie a tutti.", "it") == 3
    assert stt_mod.transcript_units("ありがとう、皆さん。", "ja") == 8


# -------------------------------------------------------- model loading


def test_whisper_loads_from_the_hub_cache_offline(fake_whisper, tmp_path):
    ctx = _ctx([(1.0, 5.0), (8.0, 12.0)], tmp_path=tmp_path)
    Stt()(ctx)
    (model,) = fake_whisper.instances
    assert (model.repo, model.device) == (WHISPER, "cpu")
    assert model.cache_dir == tmp_path / "hub"
    assert model.offline is True
    assert not (tmp_path / "faster-whisper").exists()


@pytest.mark.parametrize("device, dtype", [("cpu", "float32"), ("cuda", "float16")])
def test_model_info_names_whisper_and_its_dtype(fake_whisper, device, dtype):
    ctx = _ctx([(1.0, 5.0)])
    ctx.device = device
    Stt()(ctx)
    info = ctx.pipeline_info.stt
    assert (info.name, info.model, info.dtype, info.languages) == ("whisper", WHISPER, dtype,
                                                                   ["en"])
    assert ctx.pipeline_info.stt_models == [info]
    assert ctx.stt_model_used == {"en": WHISPER}


@pytest.mark.parametrize(
    "exc",
    [OSError("LocalEntryNotFoundError"), RuntimeError("CUDA out of memory"),
     ValueError("not a multilingual Whisper model (no language tokens)")],
)
def test_default_model_failure_skips_stt(fake_whisper, exc):
    fake_whisper.fail_ids = {WHISPER: exc}
    ctx = _ctx([(1.0, 5.0), (8.0, 12.0)])
    Stt()(ctx)  # must not raise
    assert ctx.stt_segments == []
    assert ctx.pipeline_info.stt is None
    assert _codes(ctx).count("STT_SKIPPED") == 1
    assert "BACKEND_FALLBACK" not in _codes(ctx)  # the last resort has nothing to fall to


def test_missing_transformers_skips_stt(monkeypatch, no_network):
    """The real wrapper: without torch / transformers loading raises ImportError."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    ctx = _ctx([(1.0, 5.0)])
    Stt()(ctx)
    assert ctx.stt_segments == []
    skipped = [w.message for w in ctx.warnings if w.code == "STT_SKIPPED"]
    assert len(skipped) == 1 and "ModuleNotFoundError" in skipped[0] and WHISPER in skipped[0]


def test_per_language_model_is_used_for_its_language(fake_whisper):
    lid = _lid([(1.0, 5.0, "ko", 0.95), (5.0, 9.0, "ko", 0.95),
                (12.0, 16.0, "en", 0.95), (16.0, 20.0, "en", 0.95)], min_dwell_sec=4.0)
    ctx = _ctx([(1.0, 9.0), (12.0, 20.0)], language=lid)
    ctx.config.stt.per_language_models = {"ko": "org/whisper-ko"}
    Stt()(ctx)
    assert [(m.repo, m.calls) for m in fake_whisper.instances] == [
        ("org/whisper-ko", [(8.0, "ko")]), (WHISPER, [(8.0, "en")])]
    assert ctx.stt_model_used == {"ko": "org/whisper-ko", "en": WHISPER}
    assert [s.model for s in ctx.stt_segments] == ["org/whisper-ko", WHISPER]


def test_per_language_model_failure_falls_back_to_default(fake_whisper):
    fake_whisper.fail_ids = {"my-ko-finetune": OSError("missing")}
    lid = _lid([(1.0, 5.0, "ko", 0.95), (5.0, 9.0, "ko", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    ctx.config.stt.per_language_models = {"ko": "my-ko-finetune"}
    Stt()(ctx)
    fallback = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(fallback) == 1
    assert "whisper 'my-ko-finetune' unavailable (OSError: missing)" in fallback[0]
    assert f"last resort whisper {WHISPER!r}" in fallback[0]
    assert [m.repo for m in fake_whisper.instances] == [WHISPER]
    assert ctx.stt_model_used == {"ko": WHISPER}


def _it_en_ctx():
    lid = _lid([(1.0, 5.0, "it", 0.95), (5.0, 9.0, "it", 0.95),
                (12.0, 16.0, "en", 0.95), (16.0, 20.0, "en", 0.95)], min_dwell_sec=4.0)
    ctx = _ctx([(1.0, 9.0), (12.0, 20.0)], language=lid)
    ctx.config.stt.per_language_models = {"it": "org/whisper-it"}
    return ctx


@pytest.mark.parametrize("mode", ["per_language_models", "all", "off"])
def test_spelled_numbers_become_digits_on_fine_tune_routes(fake_whisper, mode):
    pytest.importorskip("text_to_num")
    fake_whisper.texts = {"it": " Ha pagato cento cinquanta euro.",
                          "en": " One hundred and fifty people."}
    ctx = _it_en_ctx()
    ctx.config.stt.spelled_numbers = mode
    Stt()(ctx)
    it = [s for s in ctx.stt_segments if s.language == "it"]
    en = [s for s in ctx.stt_segments if s.language == "en"]
    assert [s.model for s in it] == ["org/whisper-it"]
    assert it[0].text == ("Ha pagato cento cinquanta euro." if mode == "off"
                          else "Ha pagato 150 euro.")
    assert en[0].text == ("150 people." if mode == "all" else "One hundred and fifty people.")
    if mode != "off":  # "cento cinquanta" is one word from the first's start to the second's end
        words = it[0].words
        assert [w.text for w in words] == ["Ha", "pagato", "150", "euro."]
        assert words[2].start_sec == pytest.approx(1.0 + 2 * 8.0 / 5, abs=0.05)
        assert words[2].end_sec == pytest.approx(1.0 + 4 * 8.0 / 5, abs=0.05)
        assert words[2].confidence == pytest.approx(0.9)
    assert "STT_NUMBERS_NOT_CONVERTED" not in _codes(ctx)


@pytest.mark.parametrize("on", [True, False])
def test_romanian_segments_get_s_and_t_with_the_comma_below(fake_whisper, on):
    """stt.standard_letters: the Romanian fine-tune's cedilla s / t (U+015F, U+0163) become the
    comma-below letters (U+0219, U+021B) in the text and the words; Turkish keeps its cedillas."""
    lid = _lid([(1.0, 5.0, "ro", 0.95), (5.0, 9.0, "ro", 0.95),
                (12.0, 16.0, "tr", 0.95), (16.0, 20.0, "tr", 0.95)], min_dwell_sec=4.0)
    ctx = _ctx([(1.0, 9.0), (12.0, 20.0)], language=lid)
    ctx.config.stt.per_language_models = {"ro": "org/whisper-ro"}
    ctx.config.stt.standard_letters = on
    fake_whisper.texts = {"ro": " Aşa ţară și el.", "tr": " Kaş ve taş."}
    Stt()(ctx)
    ro = [s for s in ctx.stt_segments if s.language == "ro"]
    tr = [s for s in ctx.stt_segments if s.language == "tr"]
    want = "Așa țară și el." if on else "Aşa ţară și el."
    assert [s.text for s in ro] == [want]
    assert "".join(w.text for w in ro[0].words).replace(" ", "") == want.replace(" ", "")
    if on:  # the raw text too, which rebuilds the segment
        assert not any("ş" in (w.raw or "") or "ţ" in (w.raw or "") for w in ro[0].words)
    assert [s.text for s in tr] == ["Kaş ve taş."]
    assert Config().stt.standard_letters is True


def test_spelled_numbers_without_text2num_warn_once(fake_whisper, monkeypatch):
    monkeypatch.setattr(stt_mod.numbers, "available", lambda: False)
    fake_whisper.texts = {"it": " Ha pagato cento cinquanta euro."}
    ctx = _it_en_ctx()
    Stt()(ctx)
    assert _codes(ctx).count("STT_NUMBERS_NOT_CONVERTED") == 1
    assert [s.text for s in ctx.stt_segments if s.language == "it"] == [
        "Ha pagato cento cinquanta euro."]


@pytest.mark.parametrize("check", [True, False])
def test_fine_tune_writing_another_script_passes_the_chunk_on(fake_whisper, check):
    fake_whisper.texts = {"fr": " En deux милли-cinq."}
    lid = _lid([(1.0, 5.0, "fr", 0.95), (5.0, 9.0, "fr", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    ctx.config.stt.per_language_models = {"fr": "org/whisper-fr"}
    ctx.config.stt.per_language_script_check = check
    Stt()(ctx)
    fallback = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    if check:  # the default Whisper is not checked: it keeps what it wrote
        assert len(fallback) == 1 and "letters outside the 'fr' script ('мил')" in fallback[0]
        assert [s.model for s in ctx.stt_segments] == [WHISPER]
    else:
        assert fallback == []
        assert [s.model for s in ctx.stt_segments] == ["org/whisper-fr"]


# ------------------------------------------------- language from Whisper


def test_language_filled_from_whisper_when_deferred(fake_whisper):
    fake_whisper.detect = ("jw", 0.95)  # Whisper's Javanese token
    ctx = _ctx([(1.0, 9.0), (10.0, 20.0)])
    ctx.extras["language_from_stt"] = True
    Stt()(ctx)
    assert ctx.language.primary == "jv"
    assert ctx.language.primary_confidence == pytest.approx(0.95)
    assert ctx.language.distribution == {"jv": 1.0}
    assert ctx.pipeline_info.language_id.name == "whisper-language-detection"
    assert ctx.pipeline_info.language_id.model == WHISPER
    assert {s.language for s in ctx.stt_segments} == {"jv"}


def test_language_left_alone_when_lid_ran(fake_whisper):
    lid = _lid([(1.0, 5.0, "en", 0.95), (5.0, 9.0, "en", 0.95)])
    ctx = _ctx([(1.0, 9.0)], language=lid)
    Stt()(ctx)
    assert ctx.language is lid


def test_no_speech_regions_transcribes_nothing(fake_whisper):
    ctx = _ctx([])
    Stt()(ctx)
    assert ctx.stt_segments == []
    assert _all_calls(fake_whisper) == []
    assert "STT_EMPTY" in _codes(ctx)


# ------------------------------------------------- the Whisper wrapper itself


def _gen_config(**over):
    gen = {
        "lang_to_id": {"<|en|>": 50259, "<|ko|>": 50264, "<|ja|>": 50266},
        "decoder_start_token_id": 50258, "no_timestamps_token_id": 50364,
        "task_to_id": {"transcribe": 50360, "translate": 50359},
        "alignment_heads": [[7, 0], [10, 17]],
    }
    return types.SimpleNamespace(**(gen | over))


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = types.SimpleNamespace(eos_token_id=50257)
        self.prompts: list[str] = []

    def get_prompt_ids(self, text, return_tensors=None):
        self.prompts.append(text)
        return np.array([50362] + list(range(1000, 1300)))  # <|startofprev|> + 300 tokens


def _wrapper(**gen) -> M.Whisper:
    model = types.SimpleNamespace(
        generation_config=_gen_config(**gen),
        config=types.SimpleNamespace(median_filter_width=7, max_target_positions=448),
    )
    return M.Whisper(_FakeProcessor(), model, "cpu")


def test_wrapper_reads_the_special_tokens_from_the_generation_config():
    w = _wrapper()
    assert w.languages == {"en", "ko", "ja"}
    assert (w._sot, w._eot, w._no_timestamps, w._no_speech, w._transcribe) == (
        50258, 50257, 50364, 50363, 50360)
    assert w._heads == [(7, 0), (10, 17)]
    with pytest.raises(ValueError, match="language tokens"):
        _wrapper(lang_to_id={})  # an English-only checkpoint: unusable for routing


def test_wrapper_rejects_a_language_it_has_no_token_for():
    with pytest.raises(ValueError, match="'sw'"):  # before any torch work
        _wrapper().transcribe(np.zeros(SR, np.float32), SR, language="sw", beam_size=5,
                              keywords=[], word_timestamps=True)


class _FakeExtractor:
    """WhisperFeatureExtractor's call: features [1, 2, 3] all equal to the clip's sum plus the
    rate; each call's first sample (the clip's key here) and thread logged. A clip whose first
    sample is in `fail` raises, once."""

    def __init__(self, torch, fail=(), log=None):
        self.torch, self.fail = torch, set(fail)
        self.calls: list[float] = []
        self.threads: list[str] = []
        self.log = log if log is not None else []

    def __call__(self, clip, sampling_rate, return_tensors):
        assert return_tensors == "pt" and clip.dtype == np.float32
        key = float(clip[0])
        self.calls.append(key)
        self.threads.append(threading.current_thread().name)
        self.log.append(("features", key))
        if key in self.fail:
            self.fail.discard(key)
            raise RuntimeError("odd clip")
        value = float(clip.astype(np.float64).sum()) + sampling_rate
        return types.SimpleNamespace(input_features=self.torch.full((1, 2, 3), value))


def _featured_wrapper(torch, fail=(), log=None) -> M.Whisper:
    w = _wrapper()
    w.model.device, w.model.dtype = torch.device("cpu"), torch.float32
    w.processor.feature_extractor = _FakeExtractor(torch, fail, log)
    return w


def _two_clips():
    a = np.linspace(1.0, 2.0, SR, dtype=np.float32)
    b = np.linspace(2.0, 3.0, SR, dtype=np.float32)
    return a, b


def test_features_made_ahead_are_those_made_when_asked_and_are_taken_once():
    torch = pytest.importorskip("torch")
    a, b = _two_clips()
    want = _featured_wrapper(torch)._features([a, b], SR)
    w = _featured_wrapper(torch)
    fe = w.processor.feature_extractor
    w._features_ahead([a, b], SR)
    assert fe.calls == [1.0, 2.0]
    got = w._features([a, b], SR)
    assert fe.calls == [1.0, 2.0] and torch.equal(got, want)  # taken, not made again
    assert torch.equal(w._features([a], SR), want[:1])
    assert fe.calls == [1.0, 2.0, 1.0]  # taken once


def test_features_made_ahead_are_not_taken_for_other_samples_or_another_rate():
    torch = pytest.importorskip("torch")
    a, _b = _two_clips()
    w = _featured_wrapper(torch)
    fe = w.processor.feature_extractor
    w._features_ahead([a], SR)
    other = a.copy()
    other[-1] = 0.5  # the same shape and first sample
    w._features([other], SR)
    w._features([a[:-1]], SR)
    w._features([a], 8000)
    assert fe.calls == [1.0] * 4  # each made when asked
    assert torch.equal(w._features([a], SR), _featured_wrapper(torch)._features([a], SR))
    assert len(fe.calls) == 4  # still kept, and taken now


def test_features_made_ahead_hold_the_samples_as_they_were_then():
    torch = pytest.importorskip("torch")
    a, _b = _two_clips()
    w = _featured_wrapper(torch)
    fe = w.processor.feature_extractor
    w._features_ahead([a], SR)
    a[5] = 9.0  # the caller's buffer written again
    assert torch.equal(w._features([a], SR), _featured_wrapper(torch)._features([a], SR))
    assert len(fe.calls) == 2  # made for the new samples


def test_features_made_ahead_on_the_worker_thread_are_the_same():
    torch = pytest.importorskip("torch")
    a, b = _two_clips()
    want = _featured_wrapper(torch)._features([a, b], SR)
    w = _featured_wrapper(torch)
    fe = w.processor.feature_extractor
    w._features_ahead([a, b], SR, thread=True)
    assert torch.equal(w._features([a, b], SR), want)
    assert fe.calls == [1.0, 2.0]
    assert all(name.startswith("features") for name in fe.threads)


@pytest.mark.parametrize("thread", [False, True])
def test_features_that_fail_ahead_are_made_when_asked(thread):
    torch = pytest.importorskip("torch")
    a, b = _two_clips()
    want = _featured_wrapper(torch)._features([a, b], SR)
    w = _featured_wrapper(torch, fail={1.0})
    fe = w.processor.feature_extractor
    w._features_ahead([a, b], SR, thread=thread)  # a's fails, quietly
    assert torch.equal(w._features([a, b], SR), want)
    # a's made again, b's taken (on the worker pool b's may finish after a's second making)
    assert sorted(fe.calls) == [1.0, 1.0, 2.0]


def test_features_made_ahead_are_dropped_by_the_next_unless_kept_and_by_forget():
    torch = pytest.importorskip("torch")
    a, b = _two_clips()
    w = _featured_wrapper(torch)
    fe = w.processor.feature_extractor
    w._features_ahead([a], SR)
    w._features_ahead([b], SR)  # a's dropped
    w._features([a], SR)
    assert fe.calls == [1.0, 2.0, 1.0]
    w._features_ahead([a], SR, keep=True)  # b's kept beside it
    w._features([b, a], SR)
    assert fe.calls == [1.0, 2.0, 1.0, 1.0]
    w._features_ahead([a], SR)
    w.forget_encoding()
    w._features([a], SR)
    assert fe.calls == [1.0, 2.0, 1.0, 1.0, 1.0, 1.0]


def test_detection_makes_the_next_clips_features_while_this_ones_encoder_is_queued(monkeypatch):
    torch = pytest.importorskip("torch")
    a, b = _two_clips()
    log: list = []

    def detector(**kw):
        w = _featured_wrapper(torch, log=log)
        w.model.get_encoder = lambda: lambda feats: log.append(("encode", float(feats[0, 0, 0]))) or feats
        monkeypatch.setattr(w, "_language_probs", lambda enc: log.append("probs") or [
            ("en", 0.75 + float(enc[0, 0, 0]) * 1e-9), ("de", 0.25)])
        return w

    plain = detector()
    want = [plain.detect_language(a, SR), plain.detect_language(b, SR)]
    log.clear()
    w = detector()
    got = [w.detect_language(a, SR, ahead=b), w.detect_language(b, SR)]
    assert got == want
    fa, fb = (float(x.astype(np.float64).sum()) + SR for x in (a, b))
    assert log == [("features", 1.0), ("encode", fa), ("features", 2.0), "probs",
                   ("encode", fb), "probs"]  # b's features made once, after a's encoder
    assert M.Whisper.detects_ahead


def _scored_wrapper(monkeypatch, bad=()):
    """A wrapper whose decoder is stood in for: _generate writes [11, 12] at every temperature,
    _score finds tokens in `bad` improbable (a fallback) and the rest fine, _decode joins ids."""
    w = _wrapper()
    calls = []

    def gen(enc, language, prompt, beam_size, temperature, *, timestamps=False):
        calls.append(temperature)
        return [11, 12]

    def score(enc, prompt, init, tokens, n_frames, *, attention):
        logp = -2.0 if tuple(tokens) in bad else -0.1
        return M.WhisperScore(list(tokens), logp, 0.01, np.full(len(tokens), 0.9))

    monkeypatch.setattr(w, "_generate", gen)
    monkeypatch.setattr(w, "_score", score)
    monkeypatch.setattr(w, "_decode", lambda ids: " ".join(map(str, ids)))
    return w, calls


def test_a_first_decode_already_made_is_not_made_again(monkeypatch):
    w, calls = _scored_wrapper(monkeypatch, bad={(99,)})
    out = w._finish(None, SR, "en", None, 1, [], False, first=[5, 6])
    assert out.text == "5 6" and calls == []
    out = w._finish(None, SR, "en", None, 1, [], False, first=[99])  # improbable: fallback
    assert out.text == "11 12" and calls == [0.2]
    out = w._finish(None, SR, "en", None, 1, [], False)
    assert out.text == "11 12" and calls == [0.2, 0.0]


def test_with_eager_attention_the_kept_attempt_scores_and_times_words_in_one_pass(monkeypatch):
    """Eager attention: every attempt's scoring pass keeps the alignment heads' weights and the kept attempt's
    time the words (no second pass). sdpa: the score without weights, then the timing pass on the kept tokens."""
    w, _calls = _scored_wrapper(monkeypatch)
    passes, timed = [], []

    def score(enc, prompt, init, tokens, n_frames, *, attention):
        passes.append((tuple(tokens), attention))
        weights = np.ones((2, len(tokens) + 5, 10)) if attention else None
        return M.WhisperScore(list(tokens), -2.0 if tuple(tokens) == (99,) else -0.1, 0.01,
                              np.full(len(tokens), 0.9), weights)

    monkeypatch.setattr(w, "_score", score)
    monkeypatch.setattr(M, "align_words",
                        lambda tokens, weights, **kw: timed.append((tuple(tokens), weights is not None)) or [])
    w._finish(None, SR, "en", None, 1, [], True, first=[5, 6])
    assert passes == [((5, 6), True)] and timed == [((5, 6), True)]
    passes.clear(), timed.clear()
    w._finish(None, SR, "en", None, 1, [], True, first=[99])  # improbable: the fallback's attempt is kept
    assert passes == [((99,), True), ((11, 12), True)] and timed == [((11, 12), True)]
    passes.clear()
    w._finish(None, SR, "en", None, 1, [], False, first=[5, 6])  # no word timings: no weights
    assert passes == [((5, 6), False)]
    passes.clear(), timed.clear()
    w.model.config._attn_implementation = "sdpa"
    w._finish(None, SR, "en", None, 1, [], True, first=[5, 6])
    assert passes == [((5, 6), False), ((5, 6), True)] and timed == [((5, 6), True)]


class _Out:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


def test_transcribe_many_encodes_and_first_decodes_every_clip_at_once(monkeypatch):
    import contextlib

    monkeypatch.setattr(M, "_torch", lambda: types.SimpleNamespace(inference_mode=contextlib.nullcontext))
    w, calls = _scored_wrapper(monkeypatch, bad={(12,)})
    hidden = np.arange(3.0)[:, None, None] * np.ones((3, 4, 2))
    encoded, batched, scored = [], [], []
    monkeypatch.setattr(w, "_encode_many", lambda clips, sr: encoded.append(len(clips)) or _Out(hidden))

    def generate_many(enc, language, prompt, beam_size, temperature, *, timestamps=False):
        batched.append((enc.last_hidden_state.shape[0], temperature, timestamps))
        return [[10 + i] for i in range(enc.last_hidden_state.shape[0])]

    def score(enc, prompt, init, tokens, n_frames, *, attention):
        scored.append((float(enc.last_hidden_state[0, 0, 0]), tuple(tokens)))
        logp = -2.0 if tuple(tokens) == (12,) else -0.1
        return M.WhisperScore(list(tokens), logp, 0.01, np.full(len(tokens), 0.9))

    monkeypatch.setattr(w, "_generate_many", generate_many)
    monkeypatch.setattr(w, "_score", score)
    outs = w.transcribe_many([np.zeros(SR, np.float32)] * 3, SR, language="en", beam_size=1,
                             keywords=[], word_timestamps=False)
    assert encoded == [3] and batched == [(3, 0.0, False)]
    # clip 2's first decode was improbable: only it decodes again, alone, on its own states
    assert [o.text for o in outs] == ["10", "11", "11 12"] and calls == [0.2]
    assert scored == [(0.0, (10,)), (1.0, (11,)), (2.0, (12,)), (2.0, (11, 12))]
    assert w.transcribe_many([], SR, language="en", beam_size=1, keywords=[],
                             word_timestamps=False) == []
    with pytest.raises(ValueError, match="'sw'"):
        w.transcribe_many([np.zeros(SR)], SR, language="sw", beam_size=1, keywords=[],
                          word_timestamps=False)


def test_sampling_is_seeded_and_leaves_the_random_state_alone():
    torch = pytest.importorskip("torch")
    torch.manual_seed(123)
    before = torch.get_rng_state()
    with M._seeded(torch, "cpu", enabled=True):
        a = torch.rand(4)
    assert torch.equal(torch.get_rng_state(), before)
    with M._seeded(torch, torch.device("cpu"), enabled=True):
        b = torch.rand(4)
    assert torch.equal(a, b)
    with M._seeded(torch, "cpu", enabled=False):
        c = torch.rand(4)
    assert not torch.equal(c, a)  # not seeded: the global stream goes on


def test_the_same_audio_asked_again_is_encoded_once(monkeypatch):
    w = _wrapper()
    runs = []
    monkeypatch.setattr(w, "_encode_many", lambda clips, sr: runs.append(len(clips)) or object())
    a = np.linspace(-1, 1, SR, dtype=np.float32)
    first = w._encode(a, SR)
    assert w._encode(a.copy(), SR) is first and runs == [1]  # equal samples: kept output
    a[0] = 0.5  # the caller's array changed: the kept copy does not match it any more
    assert w._encode(a, SR) is not first and runs == [1, 1]
    assert w._encode(a[: SR // 2], SR) is not None and runs == [1, 1, 1]
    w._encode(a[: SR // 2], 8000)  # another rate
    assert runs == [1, 1, 1, 1]
    w.forget_encoding()
    w._encode(a[: SR // 2], 8000)
    assert runs == [1, 1, 1, 1, 1]
    w.remember_encoding = False  # as DiCoW: every call encodes
    w._encode(a, SR)
    w._encode(a, SR)
    assert runs == [1] * 7


def test_dicow_never_reuses_an_encoding():
    from audioanalizer.pipeline.stages.speaker_stt import Dicow

    assert Dicow.remember_encoding is False and M.Whisper.remember_encoding is True


def test_cuda_cache_is_freed_only_past_the_slack():
    freed = []

    def fake(reserved, allocated, available=True):
        cuda = types.SimpleNamespace(is_available=lambda: available, memory_reserved=lambda: reserved,
                                     memory_allocated=lambda: allocated,
                                     empty_cache=lambda: freed.append(reserved))
        return types.SimpleNamespace(cuda=cuda)

    mb = 2**20
    M._trim_cuda_cache(fake(4000 * mb, 3600 * mb))  # 400 MB idle: kept for the next batch
    assert freed == []
    M._trim_cuda_cache(fake(5000 * mb, 3600 * mb))
    assert freed == [5000 * mb]
    M._trim_cuda_cache(fake(5000 * mb, 3600 * mb, available=False))
    M._trim_cuda_cache(types.SimpleNamespace())  # no cuda at all
    assert freed == [5000 * mb]


def test_pad_batch_pads_text_left_and_audio_right_and_refuses_unknown_keys():
    torch = pytest.importorskip("torch")
    how = {"ids": ("left", 0), "feats": ("right", -1.0)}
    a = {"ids": torch.tensor([[5, 6, 7]]), "feats": torch.ones(1, 2, 4)}
    b = {"ids": torch.tensor([[8]]), "feats": torch.ones(1, 2, 2)}
    out = M._pad_batch(torch, [a, b], how)
    assert out["ids"].tolist() == [[5, 6, 7], [0, 0, 8]]
    assert out["feats"][1].tolist() == [[1, 1, -1, -1], [1, 1, -1, -1]]
    assert out["feats"].dtype == a["feats"].dtype and out["ids"].dtype == a["ids"].dtype
    with pytest.raises(ValueError, match="cannot pad"):
        M._pad_batch(torch, [{**a, "extra": torch.ones(1, 1)}, {**b, "extra": torch.ones(1, 1)}], how)
    with pytest.raises(ValueError, match="different keys"):
        M._pad_batch(torch, [a, {"ids": b["ids"]}], how)


def test_qwen_transcribe_many_pads_each_clips_own_inputs_and_decodes_them_together():
    torch = pytest.importorskip("torch")

    class Feat(dict):
        def to(self, *_a):
            return self

    class Proc:
        feature_extractor = types.SimpleNamespace(padding_value=0.0)
        tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=9)

        def apply_transcription_request(self, audio, language, prompt):
            n = len(audio) // SR  # a second of audio: one prompt token, 100 frames
            return Feat(input_ids=torch.full((1, 2 + n), 3), attention_mask=torch.ones(1, 2 + n,
                        dtype=torch.long), input_features=torch.ones(1, 2, 100 * n),
                        input_features_mask=torch.ones(1, 100 * n, dtype=torch.int32))

        def decode(self, ids, return_format):
            ids = [int(t) for t in ids]
            return {"language": "Korean", "transcription": " ".join(str(t) for t in ids if t != 9)}

    class Model:
        device, dtype = "cpu", torch.float32
        generation_config = types.SimpleNamespace(eos_token_id=[9])

        def __init__(self):
            self.calls = []

        def generate(self, *, logits_processor, max_new_tokens, **batch):
            self.calls.append(batch)
            rows = len(batch["input_ids"])
            new = torch.tensor([[10 + j, 20 + j, 9] if j % 2 == 0 else [10 + j, 9, 9]
                                for j in range(rows)])
            for _k in range(new.shape[1]):
                logits_processor(batch["input_ids"], torch.zeros(rows, 30))
            return types.SimpleNamespace(sequences=torch.cat([batch["input_ids"], new], dim=1))

    q = M.QwenAsr(Proc(), Model(), "cpu")
    clips = [np.zeros(2 * SR, np.float32), np.zeros(SR, np.float32), np.zeros(3 * SR, np.float32)]
    outs = q.transcribe_many(clips, SR, languages=["ko", None, "ko"], keywords=[],
                             max_new_tokens=8)
    (batch,) = q.model.calls
    assert batch["input_ids"].tolist() == [[0, 3, 3, 3, 3], [0, 0, 3, 3, 3], [3, 3, 3, 3, 3]]
    assert batch["attention_mask"].tolist() == [[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [1] * 5]
    assert batch["input_features"].shape == (3, 2, 300)
    assert batch["input_features_mask"].sum(-1).tolist() == [200, 100, 300]
    assert float(batch["input_features"][1, :, 100:].abs().sum()) == 0.0
    assert [o.text for o in outs] == ["10 20", "11", "12 22"]
    assert [o.n_tokens for o in outs] == [3, 2, 3]  # up to the first end token, as alone
    assert all(o.language == "ko" for o in outs)
    assert outs[0].avg_logprob == pytest.approx(-np.log(30), rel=1e-6)
    with pytest.raises(ValueError, match="2 clips for 1"):
        q.transcribe_many(clips[:2], SR, languages=["ko"], keywords=[], max_new_tokens=8)


def test_graph_decoding_is_off_where_it_cannot_run():
    class Wrapper(M._GraphDecoding):
        def __init__(self, model):
            self.model, self.processor = model, None

    off = Wrapper(types.SimpleNamespace())  # no language model / head: generate decodes
    assert off._greedy_decoder() is None and off._greedy_off
    cpu = Wrapper(types.SimpleNamespace(
        model=types.SimpleNamespace(language_model=types.SimpleNamespace(
            config=types.SimpleNamespace(_attn_implementation="sdpa"))),
        lm_head=types.SimpleNamespace(weight=types.SimpleNamespace(is_cuda=False))))
    assert not M._GraphGreedy.usable(cpu.model)
    cpu.model.lm_head.weight.is_cuda = True
    assert M._GraphGreedy.usable(cpu.model)
    cpu.model.model.language_model.config._attn_implementation = "eager"  # the step's mask is sdpa's
    assert not M._GraphGreedy.usable(cpu.model)
    cpu.model.model.language_model.config._attn_implementation = "sdpa"
    cpu.model._hf_peft_config_loaded = True  # Granite's generate switches adapters per call
    assert not M._GraphGreedy.usable(cpu.model)
    switched = Wrapper(None)
    switched.graph_decode = False
    assert switched._greedy_decoder() is None and not switched._greedy_off
    assert M.GraniteSpeech.graph_decode and M.QwenAsr.graph_decode
    assert M.GraniteSpeech._graph_remap == "audio_token_id" and M.QwenAsr._graph_remap is None


def test_a_greedy_decoder_that_cannot_be_built_leaves_generate_to_decode(monkeypatch):
    """A checkpoint whose config lacks the id the graph step remaps (Granite's audio_token_id)
    gets no graph decoder and generate's path from then on, not a failed chunk (SML-16)."""

    class Wrapper(M._GraphDecoding):
        _graph_remap = "audio_token_id"

        def __init__(self, model):
            self.model = model
            self.processor = types.SimpleNamespace(tokenizer=None)

    monkeypatch.setattr(M._GraphGreedy, "usable", staticmethod(lambda model: True))
    w = Wrapper(types.SimpleNamespace(
        generation_config=types.SimpleNamespace(eos_token_id=[2], pad_token_id=None),
        config=types.SimpleNamespace()))  # no audio_token_id
    assert w._greedy_decoder() is None
    assert w._greedy is None and w._greedy_off
    assert w._greedy_decoder() is None


def test_a_failed_graph_decode_falls_back_to_generate_and_stays_off():
    torch = pytest.importorskip("torch")

    class Feat(dict):
        def to(self, *_a):
            return self

    class Proc:
        feature_extractor = types.SimpleNamespace(padding_value=0.0)
        tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=9)

        def apply_transcription_request(self, audio, language, prompt):
            return Feat(input_ids=torch.full((1, 3), 3), attention_mask=torch.ones(1, 3, dtype=torch.long),
                        input_features=torch.ones(1, 2, 100),
                        input_features_mask=torch.ones(1, 100, dtype=torch.int32))

        def decode(self, ids, return_format):
            return {"language": "Korean", "transcription": "x"}

    class Model:
        device, dtype = "cpu", torch.float32
        generation_config = types.SimpleNamespace(eos_token_id=[9])
        calls = 0

        def generate(self, *, max_new_tokens, **kw):
            Model.calls += 1
            rows = len(kw["input_ids"])
            new = torch.tensor([[10, 9]] * rows)
            if "logits_processor" in kw:
                for _ in range(2):
                    kw["logits_processor"](kw["input_ids"], torch.zeros(rows, 30))
            return types.SimpleNamespace(sequences=torch.cat([kw["input_ids"], new], dim=1), scores=None)

    class Broken:
        def decode(self, *a, **k):
            raise RuntimeError("capture failed")

        decode_rows = decode

    q = M.QwenAsr(Proc(), Model(), "cpu")
    q._greedy = Broken()
    outs = q.transcribe_many([np.zeros(SR, np.float32)] * 2, SR, languages=["ko", "ko"], keywords=[],
                             max_new_tokens=8)
    assert [o.n_tokens for o in outs] == [2, 2] and Model.calls == 1
    assert q._greedy is None and q._greedy_off  # later calls go straight to generate
    assert q._greedy_decoder() is None


def test_graph_greedy_decodes_the_tokens_generate_decodes():
    """A tiny random Qwen3 language model (float64, so no rounding can flip a token): the graph decode of
    one row and of a left-padded batch gives generate's tokens and log-probabilities, a row ends at its first end
    token, a step is reused for the next call and grown when a prompt needs a longer cache; once a batched step
    exists, one-row prompts run in its spare rows; decode_rows of unpadded prompts gives each prompt's own decode."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a GPU")
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=2048)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = transformers.Qwen3ForCausalLM(cfg).to("cuda", torch.float64).eval()
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm.model), lm_head=lm.lm_head)
    assert M._GraphGreedy.usable(shim)

    def reference(ids, mask, eos, pad, n):
        with torch.inference_mode():
            out = lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, do_sample=False,
                              eos_token_id=eos, pad_token_id=pad, output_scores=True,
                              return_dict_in_generate=True)
        rows = []
        for j in range(ids.shape[0]):
            new = out.sequences[j, ids.shape[1]:].tolist()
            k = next((i + 1 for i, t in enumerate(new) if t == eos), len(new))
            lp = torch.stack([torch.log_softmax(s[j].float(), -1).max() for s in out.scores[:k]])
            rows.append((new[:k], float(lp.mean())))
        return rows

    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(2, 64, (3, 9), generator=gen).cuda()
    mask = torch.ones_like(ids)
    mask[1, :3] = 0
    mask[2, :6] = 0
    ids = ids.masked_fill(mask == 0, 0)
    eos = reference(ids, mask, None, 0, 20)[0][0][4]  # row 0's fifth token ends it
    greedy = M._GraphGreedy(shim, eos={eos}, pad_id=0, remap=None)

    def decode(i, m, n):
        with torch.inference_mode():
            return greedy.decode(lm.generate, {"input_ids": i, "attention_mask": m, "eos_token_id": eos,
                                               "pad_token_id": 0}, m, max_new_tokens=n)

    for i, m in [(ids[:1], mask[:1]), (ids, mask), (ids[1:2], mask[1:2])]:
        want = reference(i, m, eos, 0, 20)
        got = decode(i, m, 20)
        assert [t for t, _ in got] == [t for t, _ in want]
        assert [lp for _, lp in got] == pytest.approx([lp for _, lp in want], abs=1e-6)
    assert len(want[0][0]) <= 20 and len(reference(ids[:1], mask[:1], eos, 0, 20)[0][0]) <= 5
    # the three-row step freed the one-row step before its capture, and the last row ran in its spare rows
    assert sorted(greedy.steps) == [3] and greedy.steps[3].length == 64  # 9 + 20, rounded up to ALIGN 64
    long_ids = torch.randint(2, 64, (1, 300), generator=gen).cuda()
    long_mask = torch.ones_like(long_ids)
    assert [t for t, _ in decode(long_ids, long_mask, 20)] == [
        t for t, _ in reference(long_ids, long_mask, eos, 0, 20)]
    assert sorted(greedy.steps) == [3] and greedy.steps[3].length == 320  # 300 + 20, a multiple of 64
    # the one-row step captured first was freed while the three-row step lives: then empty_cache, as the
    # wrappers' _trim_cuda_cache does (the opt-wgraph crash, before the shared graph pool)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    two = decode(ids[1:], mask[1:], 20)  # two rows run in the three-row step's spare row
    assert [t for t, _ in two] == [t for t, _ in reference(ids[1:], mask[1:], eos, 0, 20)]
    assert sorted(greedy.steps) == [3]
    # decode_rows: each prompt unpadded, prefilled alone, decoded in the three-row step (lengths 9, 6, 3, and 2 rows)
    alone = [(ids[j:j + 1, mask[j] == 1], mask[j:j + 1, mask[j] == 1]) for j in range(3)]
    for prompts in (alone, alone[1:]):
        with torch.inference_mode():
            got = greedy.decode_rows(lm.generate, [({"input_ids": i, "attention_mask": m, "eos_token_id": eos,
                                                      "pad_token_id": 0}, m) for i, m in prompts], max_new_tokens=20)
        want = [reference(i, m, eos, 0, 20)[0] for i, m in prompts]
        assert [t for t, _ in got] == [t for t, _ in want]
        assert [lp for _, lp in got] == pytest.approx([lp for _, lp in want], abs=1e-6)
    assert sorted(greedy.steps) == [3]


def test_graph_greedy_frees_the_steps_it_replaces_before_capturing_the_new_one(monkeypatch):
    """A step that grows (or the other batched size) is gone before the new step is captured, not after; a batched
    step frees the one-row step too, and then takes one-row prompts in its spare rows."""
    import weakref

    made, alive_at_capture = [], []

    class Step:
        def __init__(self, torch, lm, head, *, rows, length, eos, pad_id, remap):
            alive_at_capture.append(sorted((s.rows, s.length) for s in (r() for r in made) if s is not None))
            self.rows, self.length = rows, length
            made.append(weakref.ref(self))

    monkeypatch.setattr(M, "_GraphStep", Step)
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None)
    g = M._GraphGreedy(shim, eos={2}, pad_id=0, remap=None)
    g._step(None, 1, 100)  # (1, 128): ALIGN 64
    g._step(None, 1, 300)  # (1, 320) in place of (1, 128)
    g._step(None, 4, 100)  # (4, 320) in place of (1, 320)
    g._step(None, 4, 600)  # (4, 640) in place of (4, 320)
    assert g._step(None, 2, 100) is g.steps[4]  # two rows in the four-row step
    assert g._step(None, 1, 300) is g.steps[4]  # and one
    g._step(None, 1, 900)  # (4, 960): a longer one row grows the four-row step
    assert alive_at_capture == [[], [], [], [], []]
    assert sorted((s.rows, s.length) for s in g.steps.values()) == [(4, 960)]


def test_graph_greedy_keeps_a_batched_steps_cache_within_the_row_budget(monkeypatch):
    """Granite's language model (40 layers, 8 key/value heads of 64, bf16): 80 KB a row's position. Under a 160 MiB
    budget past one row, a step of 768 or 1024 positions takes 3 rows; decode_rows' groups and a grown step keep to
    that, and a captured step that takes a batch as it is costs nothing more."""
    made = []

    class Step:
        def __init__(self, torch, lm, head, *, rows, length, eos, pad_id, remap):
            self.rows, self.length = rows, length
            made.append((rows, length))

    monkeypatch.setattr(M, "_GraphStep", Step)
    cfg = types.SimpleNamespace(num_hidden_layers=40, num_attention_heads=32, num_key_value_heads=8, head_dim=64,
                                hidden_size=2048)
    lm = types.SimpleNamespace(config=cfg, parameters=lambda: iter([types.SimpleNamespace(element_size=lambda: 2)]))
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm), lm_head=None)
    g = M._GraphGreedy(shim, eos={2}, pad_id=0, remap=None)
    assert g.ROW_BUDGET == 160 * 2**20 and g._position_bytes() == 40 * 2 * 8 * 64 * 2
    assert g._row_cap(768) == 3 and g._row_cap(1024) == 3 and g._row_cap(4096) == 1
    assert g.next_group([300] * 4, 448) == 3  # 748 -> 768 positions
    assert g.next_group([330, 300], 448) == 2  # 778 -> 832 positions
    assert g.next_group([300], 448) == 1
    g._step(None, 3, 300 + 448)  # (3, 768)
    assert g.next_group([300] * 4, 448) == 3
    monkeypatch.setattr(g, "ROW_BUDGET", 50 * 2**20)  # now one row's cache at 768 (60 MiB) is past it
    assert g.next_group([300] * 4, 448) == 3  # the 3-row step takes them as it is
    assert g.next_group([600] * 4, 448) == 1  # it would grow (1088 positions): one at a time
    assert g._step(None, 1, 600 + 448).rows == 1  # grown, the step keeps no more rows than allowed
    assert made == [(3, 768), (1, 1088)] and list(g.steps) == [1]
    shim_lm = types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None)
    assert M._GraphGreedy(shim_lm, eos={2}, pad_id=0, remap=None).next_group([300] * 9, 448) == 9  # no config


def test_decode_rows_longest_first_groups_the_longest_prompts_and_answers_in_the_order_given(monkeypatch):
    """stt.llm_sort_rows: decode_rows with longest_first decodes the longest prompts together (equal lengths in the
    order given) and gives each prompt's row back where it was given; without it the groups follow the order given."""
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None)
    g = M._GraphGreedy(shim, eos={2}, pad_id=0, remap=None)
    monkeypatch.setattr(g, "_row_cap", lambda length: 3)
    groups = []

    def group(generate, prompts, *, max_new_tokens):
        groups.append([inputs["k"] for inputs, _mask in prompts])
        return [([inputs["k"]], -0.5) for inputs, _mask in prompts]

    monkeypatch.setattr(g, "_decode_group", group)
    lengths = [5, 30, 12, 30, 7, 20, 3]
    prompts = [({"k": k}, types.SimpleNamespace(shape=(1, n))) for k, n in enumerate(lengths)]
    got = g.decode_rows(None, prompts, max_new_tokens=8, longest_first=True)
    assert groups == [[1, 3, 5], [2, 4, 0], [6]]
    assert got == [([k], -0.5) for k in range(7)]
    groups.clear()
    assert g.decode_rows(None, prompts, max_new_tokens=8) == got
    assert groups == [[0, 1, 2], [3, 4, 5], [6]]


@pytest.mark.parametrize("cls", ["GraniteSpeech", "QwenAsr"])
@pytest.mark.parametrize("on", [True, False])
def test_speech_llm_batches_ask_decode_rows_for_their_sort_rows(monkeypatch, cls, on):
    """transcribe_many hands decode_rows its wrapper's sort_rows (stt.llm_sort_rows, which the stage sets at load)."""
    seen = []

    class Greedy:
        def decode_rows(self, generate, prompts, *, max_new_tokens, longest_first=False):
            seen.append(longest_first)
            return [([7], -0.1) for _ in prompts]

    monkeypatch.setattr(M, "_runtime", lambda device: (types.SimpleNamespace(inference_mode=contextlib.nullcontext),
                                                       None))
    monkeypatch.setattr(M, "_prompt_mask", lambda torch, inputs: None)
    monkeypatch.setattr(M, "_trim_cuda_cache", lambda torch: None)
    w = object.__new__(getattr(M, cls))
    w.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(decode=lambda ids, **k: "x"))
    w.model, w.device, w._greedy = types.SimpleNamespace(generate=None), "cpu", Greedy()
    w._inputs = (lambda clip, language, keywords: {}) if cls == "GraniteSpeech" else (
        lambda clip, language, keywords: ({}, None))
    w._result = lambda new, n, forced, lp: M.LlmTranscript("x", None, lp, n)
    w.sort_rows = on
    outs = w.transcribe_many([np.zeros(SR, np.float32)] * 2, SR, languages=["en", "en"], keywords=[],
                             max_new_tokens=8)
    assert seen == [on] and [o.n_tokens for o in outs] == [1, 1]
    assert not (M.GraniteSpeech.sort_rows or M.QwenAsr.sort_rows or Config().stt.llm_sort_rows)  # off


def test_the_stt_stage_sets_each_speech_llm_s_sort_rows_from_the_config_at_load(monkeypatch):
    class Loaded:
        sort_rows = False

        @classmethod
        def load(cls, repo, **kw):
            return cls()

    monkeypatch.setattr(M, "GraniteSpeech", Loaded)
    ctx = _ctx([(0.0, 1.0)])
    ctx.config.stt.llm_sort_rows = True
    assert stt_mod.Stt()._load(ctx, stt_mod.Route("granite", "g")).sort_rows is True


def test_granite_asks_for_twelve_chunks_at_a_time_with_the_graph_decoder_and_qwen_for_one():
    """stt.llm_batch unset: Granite 12 chunks a turn (groups of 2, 3 or 4 rows come out full), one at a time
    without the graph decoder (generate would pad them into one batch); Qwen3-ASR one at a time either way (its
    batched rows cost a real error on FLEURS Korean, opt-new2-quick)."""
    g = object.__new__(M.GraniteSpeech)
    g._greedy_decoder = lambda: object()
    assert g.batch_ahead() == M.GraniteSpeech.BATCH_AHEAD == 12
    g._greedy_decoder = lambda: None
    assert g.batch_ahead() == 1
    q = object.__new__(M.QwenAsr)
    q._greedy_decoder = lambda: object()
    assert q.batch_ahead() == M.QwenAsr.BATCH_AHEAD == 1
    q._greedy_decoder = lambda: None
    assert q.batch_ahead() == 1


def test_graphs_in_the_shared_pool_survive_an_earlier_graph_freed_and_empty_cache():
    """opt-gfree-toy (2026-11-16, torch 2.14): with a pool per graph, a graph freed after a later graph's capture,
    then empty_cache, made the later graph's next replay an illegal memory access. In _graph_pool's one pool the
    later graph replays and gives its eager result."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a GPU")
    dev = torch.device("cuda")
    w = torch.randn(512, 1536, device=dev, dtype=torch.float16) / 512**0.5

    def f(x):
        return torch.relu(x @ w) @ w.T @ w

    def capture():
        x = torch.randn(4, 512, device=dev, dtype=torch.float16)
        out = torch.zeros(4, 1536, device=dev, dtype=torch.float16)
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            out.copy_(f(x))
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=M._graph_pool(torch, dev)):
            out.copy_(f(x))
        return graph, x, out

    earlier = capture()
    graph, x, out = capture()
    del earlier
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out.float(), f(x).float(), rtol=1e-3, atol=1e-2)
    here = f"cuda:{torch.cuda.current_device()}"
    assert M._graph_pool(torch, dev) == M._graph_pool(torch, here)  # one pool per device


def test_reorder_self_attention_leaves_the_cross_attention_cache():
    calls = []
    part = lambda name: types.SimpleNamespace(reorder_cache=lambda idx: calls.append((name, idx)))
    cache = types.SimpleNamespace(self_attention_cache=part("self"), cross_attention_cache=part("cross"))
    assert M._reorder_self_attention(cache, [1, 0]) is cache and calls == [("self", [1, 0])]
    plain = part("plain")  # not an encoder-decoder cache: reordered whole
    assert M._reorder_self_attention(plain, [0]) is plain and calls[-1] == ("plain", [0])


def test_a_reorder_in_eight_byte_words_moves_the_same_values():
    """_wide: a cache layer's float16 / float32 / float64 keys seen as int64 words, reordered over their first
    positions with repeated beams, hold bit for bit what the plain reorder leaves (CUDA too where there is one);
    rows that are no multiple of 8 bytes, or a slice, are left as they are."""
    torch = pytest.importorskip("torch")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    gen = torch.Generator().manual_seed(1)
    for dev in devices:
        for dtype in (torch.float16, torch.float32, torch.float64):
            full = torch.randn((5, 3, 40, 64), generator=gen).to(dev, dtype)
            idx = torch.tensor([2, 2, 0, 4, 1], device=dev)
            for upto in (40, 17, 1):
                plain, wide = full.clone(), full.clone()
                part = plain[:, :, :upto]
                part.copy_(part.index_select(0, idx))
                words = M._wide(wide)
                assert words.dtype == torch.int64 and words.data_ptr() == wide.data_ptr()
                part = words[:, :, :upto]
                part.copy_(part.index_select(0, idx))
                assert torch.equal(wide.view(torch.int16 if dtype == torch.float16 else wide.dtype),
                                   plain.view(torch.int16 if dtype == torch.float16 else plain.dtype))
                assert torch.equal(plain[:, :, upto:], full[:, :, upto:])
    odd = torch.zeros((2, 3, 6), dtype=torch.float16)  # 12-byte rows
    assert M._wide(odd) is odd
    sliced = torch.zeros((2, 3, 8), dtype=torch.float16)[:, :2]
    assert M._wide(sliced) is sliced
    ints = torch.zeros((2, 4), dtype=torch.int32)
    assert M._wide(ints) is ints


def test_beam_search_without_reordering_the_cross_attention_cache_finds_the_same_beams():
    """A tiny random Whisper, two inputs at three beams: the same sequences and scores with the cross-attention
    cache left in place as with generate's own reordering of it."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.generation.utils import GenerationMixin

    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).eval()
    feats = torch.randn(2, 16, 100, generator=torch.Generator().manual_seed(3))

    def run():
        with torch.inference_mode():
            out = GenerationMixin.generate(model, input_features=feats, decoder_input_ids=torch.ones(2, 1).long(),
                                           num_beams=3, max_new_tokens=12, do_sample=False,
                                           output_scores=True, return_dict_in_generate=True)
        return out.sequences.tolist(), out.sequences_scores.tolist()

    plain = run()
    model._reorder_cache = M._reorder_self_attention
    assert run() == plain


def test_whisper_graph_decoding_is_off_where_it_cannot_run_and_after_a_failure():
    torch = pytest.importorskip("torch")
    from transformers.modeling_outputs import BaseModelOutput

    w = _wrapper()
    assert w.graph_decode and w._whisper_graph() is None and w._wgraph_off  # no CUDA parameters
    off = _wrapper()
    off.graph_decode = False
    assert off._whisper_graph() is None and not off._wgraph_off
    calls = []

    def generate(**kw):
        calls.append(sorted(kw))
        if "cache_implementation" in kw:
            raise RuntimeError("capture failed")
        return torch.tensor([[50258, 50259, 50360, 50364, 11, 12, 50257]])

    w.model.generate, w.model.device = generate, "cpu"
    groups = []

    @contextlib.contextmanager
    def active(group):
        groups.append(group)
        yield

    w._wgraph_off, w._wgraph = False, types.SimpleNamespace(active=active)
    enc = BaseModelOutput(last_hidden_state=torch.zeros(1, 4, 8))
    assert w._generate_many(enc, "en", [], 5, 0.0) == [[11, 12]]
    assert len(calls) == 2 and "cache_implementation" in calls[0] and "cache_implementation" not in calls[1]
    assert groups == [5]  # rows per input: the beams
    assert w._wgraph is None and w._wgraph_off and w._whisper_graph() is None
    assert w._generate_many(enc, "en", [], 5, 0.0) == [[11, 12]] and len(calls) == 3  # generate alone


def _late_stop(torch):
    """A _LaggedStop on the CPU: a plain flags tensor and events that do nothing."""

    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

    lag = object.__new__(M._LaggedStop)
    lag.flags, lag.events = torch.ones(2, dtype=torch.bool), (Event(), Event())
    lag._reset()
    return lag


def test_the_late_stop_check_ends_a_decode_one_step_late_and_never_past_the_buffers():
    """generate's loop as _beam_search runs it: the step's new length to the heuristic, then the
    stop condition. Read late, the loop ends one step after the first false flag (the first,
    even when a later one is true again), reads nothing back at once until the step whose
    length is one short of max_length, and never takes a step past it."""
    torch = pytest.importorskip("torch")

    class Flag:  # a one-element CUDA tensor's face; bool() is a read back from the device
        device = types.SimpleNamespace(type="cuda")
        reads = 0

        def __init__(self, value):
            self.value = value

        def numel(self):
            return 1

        def reshape(self, *_shape):
            return torch.tensor([self.value])

        def __bool__(self):
            Flag.reads += 1
            return self.value

    class Model:
        @staticmethod
        def _check_early_stop_heuristic(**kw):
            return kw["cur_len"]

        @staticmethod
        def _beam_search_has_unfinished_sequences(flag, *_rest):
            return flag

    def loop(model, flags, start, limit):
        cur, steps, finished = start, 0, False
        while not finished:
            assert cur < limit  # a step writes position cur of buffers max_length long
            cur += 1
            steps += 1
            model._check_early_stop_heuristic(cur_len=cur, max_length=limit)
            finished = not model._beam_search_has_unfinished_sequences(Flag(flags(cur)), None, None, False)
        return steps

    lag, model = _late_stop(torch), Model()
    cases = [  # (flag at each new length, start, limit, steps as generate takes them, read late, reads)
        (lambda c: c < 7, 4, 100, 3, 4, 0),
        (lambda c: c != 5, 4, 100, 1, 2, 0),  # false once, true again after
        (lambda c: False, 4, 100, 1, 2, 0),
        (lambda c: c < 10, 4, 10, 6, 6, 2),  # to max_length: lengths 9 and 10 read at once
        (lambda c: c < 9, 4, 10, 5, 5, 1),  # false one short of it: read at once there
        (lambda c: c < 8, 4, 10, 4, 5, 0),  # false at 8, read at 9 (no read: it ends)
    ]
    for flags, start, limit, plain, late, reads in cases:
        assert loop(Model(), flags, start, limit) == plain
        Flag.reads = 0
        with lag.active(model):
            assert loop(model, flags, start, limit) == late
        assert Flag.reads == reads
        assert "_check_early_stop_heuristic" not in vars(model)
        assert "_beam_search_has_unfinished_sequences" not in vars(model)
        assert lag.pending is None and lag.calls == 0
    # a heuristic called without the lengths by name: every step read at once, as generate does

    def positional(model, flags):
        finished, steps = False, 0
        while not finished:
            steps += 1
            model._check_early_stop_heuristic(steps)
            finished = not model._beam_search_has_unfinished_sequences(Flag(flags(steps)), None, None, False)
        return steps

    Model._check_early_stop_heuristic = staticmethod(lambda *a, **kw: None)
    Flag.reads = 0
    with lag.active(model):
        assert positional(model, lambda s: s < 3) == 3
    assert Flag.reads == 3


def test_whisper_reads_beam_searchs_stop_late_only_for_beams_and_again_at_once_after_an_index_error():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutput

    w = _wrapper()
    seen, fail = [], [True]

    class Lag:
        active_now = False

        @contextlib.contextmanager
        def active(self, model):
            assert model is w.model
            Lag.active_now = True
            try:
                yield
            finally:
                Lag.active_now = False

    def generate(**kw):
        seen.append((kw.get("num_beams"), Lag.active_now))
        if Lag.active_now and fail[0]:
            raise IndexError("index 448 is out of bounds for dimension 2 with size 448")
        return torch.tensor([[50258, 50259, 50360, 50364, 11, 12, 50257]])

    w.model.generate, w.model.device = generate, "cpu"
    w._wgraph_off, w._lag = True, Lag()
    enc = BaseModelOutput(last_hidden_state=torch.zeros(1, 4, 8))
    fail[0] = False
    assert w._generate_many(enc, "en", [], 5, 0.0) == [[11, 12]]
    assert w._generate_many(enc, "en", [], 5, 0.4) == [[11, 12]]  # sampling: read at once
    assert w._generate_many(enc, "en", [], 1, 0.0) == [[11, 12]]  # one beam: generate's greedy steps
    assert seen == [(5, True), (1, False), (1, False)]
    seen.clear()
    fail[0] = True
    assert w._generate_many(enc, "en", [], 5, 0.0) == [[11, 12]]
    assert seen == [(5, True), (5, False)] and w._lag_off and w._lagged() is None
    seen.clear()
    assert w._generate_many(enc, "en", [], 5, 0.0) == [[11, 12]] and seen == [(5, False)]
    switched = _wrapper()
    switched._lag, switched.lagged_stop = Lag(), False
    assert switched._lagged() is None and not switched._lag_off
    cpu = _wrapper()
    cpu.model.device = types.SimpleNamespace(type="cpu")
    assert cpu._lagged() is None and cpu._lag_off  # pinned copies and events need CUDA


def test_whisper_sdpa_switch_and_the_eager_alignment_pass():
    w = _wrapper()
    w.model.config._attn_implementation = "eager"
    w._wgraph = object()
    w.set_sdpa(True)
    assert w.model.config._attn_implementation == "sdpa" and w._wgraph is None  # captured steps dropped
    with w._eager():
        assert w.model.config._attn_implementation == "eager"
    assert w.model.config._attn_implementation == "sdpa"
    w.set_sdpa(False)
    with w._eager():
        assert w.model.config._attn_implementation == "eager"
    assert w.model.config._attn_implementation == "eager"


def test_timestamp_rules_on_the_device_give_transformers_scores_bit_for_bit():
    """_vector_timestamps: WhisperTimeStampLogitsProcessor's call on whole batches against transformers' own
    row-by-row call: random rows of text, special and timestamp tokens (in order and out of it) after a 2-token
    prompt, at the begin index and 1-12 tokens past it, with and without the initial cap and the log-probability
    rule, float32 and float16 scores with some already -inf, on the CPU and on CUDA where there is one."""
    torch = pytest.importorskip("torch")
    lp = pytest.importorskip("transformers.generation.logits_process")
    M._vector_timestamps()
    patched = dict(M._TIMESTAMPS_PATCHED)
    cls = lp.WhisperTimeStampLogitsProcessor
    assert cls in patched and cls.__call__ is not patched[cls]
    plain = patched[cls]
    eos, notimestamps, vocab, rows = 20, 24, 40, 7  # timestamps from 25 on
    gen = torch.Generator().manual_seed(4)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    masked = 0
    for dev in devices:
        for detect in (True, False):
            for cap in (None, 3):
                cfg = types.SimpleNamespace(no_timestamps_token_id=notimestamps, eos_token_id=eos, bos_token_id=1,
                                            max_initial_timestamp_index=cap)
                proc = cls(cfg, begin_index=2, _detect_timestamp_from_logprob=detect)
                for n in (0, 1, 2, 3, 5, 12):
                    for dtype in (torch.float32, torch.float16):
                        for rep in range(6):
                            stamp = torch.rand((rows, n), generator=gen) < 0.45
                            text = torch.randint(2, notimestamps + 1, (rows, n), generator=gen)
                            times = torch.randint(notimestamps + 1, vocab, (rows, n), generator=gen)
                            if rep % 2:  # timestamps in order, as the rules make them
                                times = times.sort(dim=1).values
                            body = torch.where(stamp, times, text)
                            ids = torch.cat([torch.ones((rows, 2), dtype=torch.long), body], dim=1).to(dev)
                            scores = (torch.randn((rows, vocab), generator=gen) * 3).to(dev, dtype)
                            scores[0, 5] = scores[3, 30] = -float("inf")
                            before = scores.clone()
                            want = plain(proc, ids, scores)
                            got = proc(ids, scores)
                            assert got.dtype == want.dtype and torch.equal(got, want), (dev, detect, cap, n, dtype)
                            assert torch.equal(scores, before)  # its input untouched, as transformers'
                            masked += int(torch.isinf(want).sum()) > 2 * rows
    assert masked > 100  # the rules masked more than the no-timestamps token


def test_suppress_masks_are_made_once_per_processor_and_give_generates_scores(monkeypatch):
    torch = pytest.importorskip("torch")
    lp = pytest.importorskip("transformers.generation.logits_process")
    M._cache_suppress_masks()
    assert lp.SuppressTokensLogitsProcessor in M._SUPPRESS_PATCHED  # this transformers is patched
    M.forget_suppress_masks()

    def reference(scores, tokens):  # transformers' own: the mask made at every step
        hit = torch.isin(torch.arange(scores.shape[-1]), torch.tensor(tokens))
        return torch.where(hit, -float("inf"), scores)

    calls = []
    isin = torch.isin
    monkeypatch.setattr(torch, "isin", lambda *a, **k: calls.append(1) or isin(*a, **k))
    tokens = [3, 7, 50, 51, 90]
    sup = lp.SuppressTokensLogitsProcessor(tokens)
    torch.manual_seed(0)
    for step in range(4):
        scores = torch.randn(5, 96)
        ids = torch.zeros(5, 3 + step, dtype=torch.long)
        assert torch.equal(sup(ids, scores), reference(scores, tokens))
    wide = torch.randn(2, 120)  # another vocabulary size: made again
    assert torch.equal(sup(torch.zeros(2, 1, dtype=torch.long), wide), reference(wide, tokens))
    assert len(calls) == 2 + 5  # the processor's: once at 96, once at 120; the reference's: 5
    begin = lp.SuppressTokensAtBeginLogitsProcessor([4, 9], 3)
    scores = torch.randn(5, 96)
    assert begin(torch.zeros(5, 2, dtype=torch.long), scores) is scores  # not at the begin index
    assert torch.equal(begin(torch.zeros(5, 3, dtype=torch.long), scores), reference(scores, [4, 9]))


def test_whisper_loads_in_one_stt_stage_share_the_processor(monkeypatch, tmp_path):
    import sys
    import types

    made = []

    class Processor:
        def __init__(self, repo):
            self.repo = repo
            self.tokenizer = types.SimpleNamespace(eos_token_id=50257)

        @classmethod
        def from_pretrained(cls, repo, **kw):
            made.append((repo, kw))
            return cls(repo)

    def model(*a, **k):
        gen = types.SimpleNamespace(lang_to_id={"<|en|>": 50259}, decoder_start_token_id=50258,
                                    no_timestamps_token_id=50363, task_to_id={"transcribe": 50359},
                                    alignment_heads=[])
        return types.SimpleNamespace(generation_config=gen, eval=lambda: None,
                                     config=types.SimpleNamespace(median_filter_width=7,
                                                                  max_target_positions=448))

    fake_tf = types.ModuleType("transformers")
    fake_tf.WhisperProcessor = Processor
    fake_tf.WhisperForConditionalGeneration = object
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(M, "_torch", lambda: types.SimpleNamespace(float16="f16", float32="f32"))
    monkeypatch.setattr(M, "_from_pretrained", model)
    M.forget_processors()
    a = M.Whisper.load("openai/whisper-large-v3", device="cpu", cache_dir=tmp_path, offline=True)
    b = M.Whisper.load("openai/whisper-large-v3", device="cpu", cache_dir=tmp_path, offline=True)
    assert a.processor is b.processor and len(made) == 1  # the second load takes the first one's
    other = M.Whisper.load("openai/whisper-small", device="cpu", cache_dir=tmp_path, offline=True)
    assert other.processor.repo == "openai/whisper-small" and len(made) == 2
    M.Whisper.load("openai/whisper-large-v3", device="cpu", cache_dir=tmp_path, offline=False)
    assert len(made) == 3  # another lookup (online): its own
    M.forget_processors()
    c = M.Whisper.load("openai/whisper-large-v3", device="cpu", cache_dir=tmp_path, offline=True)
    assert c.processor is not a.processor and len(made) == 4
    M.forget_processors()


def test_suppress_masks_are_kept_across_generate_calls(monkeypatch):
    torch = pytest.importorskip("torch")
    lp = pytest.importorskip("transformers.generation.logits_process")
    M._cache_suppress_masks()
    M.forget_suppress_masks()

    def reference(scores, tokens):
        hit = torch.isin(torch.arange(scores.shape[-1]), torch.tensor(tokens))
        return torch.where(hit, -float("inf"), scores)

    calls = []
    isin = torch.isin
    monkeypatch.setattr(torch, "isin", lambda *a, **k: calls.append(1) or isin(*a, **k))
    torch.manual_seed(1)
    tokens = [3, 7, 50, 51, 90]
    for _ in range(3):  # a processor per generate call, the same tokens
        sup = lp.SuppressTokensLogitsProcessor(list(tokens))
        scores = torch.randn(4, 96)
        got = sup(torch.zeros(4, 2, dtype=torch.long), scores)
        monkeypatch.setattr(torch, "isin", isin)
        assert torch.equal(got, reference(scores, tokens))
        monkeypatch.setattr(torch, "isin", lambda *a, **k: calls.append(1) or isin(*a, **k))
    assert len(calls) == 1
    other = lp.SuppressTokensLogitsProcessor([3, 8])  # other tokens: their own mask
    scores = torch.randn(4, 96)
    got = other(torch.zeros(4, 2, dtype=torch.long), scores)
    assert len(calls) == 2
    monkeypatch.setattr(torch, "isin", isin)
    assert torch.equal(got, reference(scores, [3, 8]))
    begin = lp.SuppressTokensAtBeginLogitsProcessor([3, 7, 50, 51, 90], 2)  # the same tokens
    monkeypatch.setattr(torch, "isin", lambda *a, **k: calls.append(1) or isin(*a, **k))
    scores = torch.randn(4, 96)
    got = begin(torch.zeros(4, 2, dtype=torch.long), scores)
    assert len(calls) == 2
    monkeypatch.setattr(torch, "isin", isin)
    assert torch.equal(got, reference(scores, tokens))
    tensor_given = lp.SuppressTokensLogitsProcessor([np.int64(t) for t in tokens])  # not ints: its own
    assert tensor_given.__dict__.get("_aa_tokens") is None
    assert len(M._SUPPRESS_MASKS) == 2
    M.forget_suppress_masks()
    assert not M._SUPPRESS_MASKS


def test_whisper_sdpa_gives_eager_logits_and_the_eager_pass_gives_weights():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).eval()
    w = _wrapper()
    w.model = model
    feats = torch.randn(1, 16, 100, generator=torch.Generator().manual_seed(3))
    ids = torch.tensor([[1, 5, 6, 7]])
    with torch.inference_mode():
        eager = model(input_features=feats, decoder_input_ids=ids).logits
        w.set_sdpa(True)
        layers = [*model.model.encoder.layers, *model.model.decoder.layers]
        assert all(lay.self_attn.config is model.config for lay in layers)  # one switch for all
        sdpa = model(input_features=feats, decoder_input_ids=ids).logits
        with w._eager():
            weighted = model(input_features=feats, decoder_input_ids=ids, output_attentions=True)
    assert model.config._attn_implementation == "sdpa"
    assert torch.allclose(sdpa, eager, atol=1e-5) and torch.allclose(weighted.logits, eager, atol=1e-6)
    assert weighted.cross_attentions[0].shape == (1, 4, 4, 50)


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_score_keeps_the_alignment_heads_weights_output_attentions_gives(attn_impl):
    """_score(attention=True) takes the alignment heads' cross-attention by forward hooks: the same weights, bit for
    bit, as output_attentions=True gives, the same logits; under eager its score is attention=False's exactly."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=3, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).eval()
    w = _wrapper()
    w.model = model
    w._sot, w._eot, w._no_speech, w._max_tokens = 1, 90, 3, 64
    w._heads = [(2, 1), (0, 3), (2, 0)]
    init, tokens = [1, 4, 5, 6], [10, 11, 12, 13]
    feats = torch.randn(1, 16, 100, generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        enc = model.get_encoder()(feats)
        ids = torch.tensor([init + tokens + [w._eot]])
        ref = model(encoder_outputs=enc, decoder_input_ids=ids, use_cache=False, output_attentions=True)
        hooks = sum(len(m._forward_hooks) for m in model.modules())  # transformers' own recorders, if any
        w.set_sdpa(attn_impl == "sdpa")
        kept = w._score(enc, [], init, tokens, 100, attention=True)
        plain = w._score(enc, [], init, tokens, 100, attention=False)
    want = torch.stack([ref.cross_attentions[lay][0, head] for lay, head in w._heads])[:, :, :50]
    assert np.array_equal(kept.weights, want.float().numpy()) and plain.weights is None
    assert sum(len(m._forward_hooks) for m in model.modules()) == hooks  # _score's hooks went
    if attn_impl == "eager":
        assert (kept.avg_logprob, kept.no_speech_prob) == (plain.avg_logprob, plain.no_speech_prob)
        assert np.array_equal(kept.token_probs, plain.token_probs)


class _KeptStep:
    """A graph step's cross-attention part, as Whisper._kept_projections reads it."""

    def __init__(self, cross, enc_len):
        self.cross, self.enc_len = cross, enc_len
        self.epoch, self.cross_ready, self.split = 1, True, True


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_score_reads_the_decode_s_cross_attention_projections(attn_impl):
    """Review SMW-01: a scoring pass on a row of the encoder output the last graph decode was given takes the
    decoder's cross-attention keys and values from that decode's step, projected from that row alone: the same
    score, weights and probabilities bit for bit, with k_proj / v_proj not run on the encoder output. Another
    input, a step begun again since, or a step gone, is projected as before; the projections' forwards are put
    back."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import weakref

    from transformers.modeling_outputs import BaseModelOutput

    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=3, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to(torch.float64).eval()
    w = _wrapper()
    w.model = model
    w._sot, w._eot, w._no_speech, w._max_tokens = 1, 90, 3, 64
    w._heads = [(2, 1), (0, 3)]
    w.set_sdpa(attn_impl == "sdpa")
    init, tokens = [1, 4, 5, 6], [10, 11, 12, 13]
    feats = torch.randn(2, 16, 100, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    calls = []
    layers = model.get_decoder().layers
    for lay, layer in enumerate(layers):  # count the projections run on an encoder output (50 positions)
        for name in ("k_proj", "v_proj"):
            lin = getattr(layer.encoder_attn, name)

            def counted(x, _plain=lin.forward, _key=(lay, name)):
                calls.append(_key)
                return _plain(x)

            lin.forward = counted
    with torch.inference_mode():
        hidden = model.get_encoder()(feats).last_hidden_state.contiguous()
        cross = []
        for layer in layers:
            attn = layer.encoder_attn
            kv = [torch.cat([lin(hidden[j:j + 1]).view(1, -1, 4, 8).transpose(1, 2) for j in range(2)])
                  for lin in (attn.k_proj, attn.v_proj)]
            cross.append((kv[0].contiguous(), kv[1].contiguous()))
        step = _KeptStep(cross, 50)

        def score(j):
            enc = BaseModelOutput(last_hidden_state=hidden[j:j + 1])  # the encoder's output type
            out = [w._score(enc, [], init, tokens, 100, attention=a) for a in (True, False)]
            return [(s.avg_logprob, s.no_speech_prob, s.token_probs.tolist(),
                     None if s.weights is None else s.weights.tolist()) for s in out]

        calls.clear()
        want = [score(j) for j in range(2)]
        assert len(calls) == 2 * 2 * 2 * 3  # rows x passes x (k, v) x layers
        w._kept_cross = (weakref.ref(hidden), weakref.ref(step), 1)
        calls.clear()
        assert [score(j) for j in range(2)] == want
        assert calls == []
        other = hidden.clone()  # the same values elsewhere: not the decode's input
        enc = BaseModelOutput(last_hidden_state=other[1:2])
        w._score(enc, [], init, tokens, 100, attention=True)
        assert len(calls) == 2 * 3
        step.epoch = 2  # the step began another call
        calls.clear()
        assert score(0) == want[0] and len(calls) == 2 * 2 * 3
    for layer in layers:  # the counters (instance attributes) are back
        assert vars(layer.encoder_attn.k_proj)["forward"].__name__ == "counted"
    w._kept_cross = (weakref.ref(hidden), weakref.ref(step), 2)
    del step
    with torch.inference_mode():
        calls.clear()
        assert score(1) == want[1] and len(calls) == 2 * 2 * 3


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_cross_attention_once_per_input_equals_whisper_attention(attn_impl):
    """_cross_attention: keys and values from each input's first row, the beams' queries side by side, gives
    WhisperAttention's own cross-attention over the beam-expanded encoder output (prompt, then a step)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=1, decoder_layers=2,
                                     encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64,
                                     decoder_ffn_dim=64, max_source_positions=50, max_target_positions=64,
                                     decoder_start_token_id=1, pad_token_id=0, eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = attn_impl
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to(torch.float64).eval()
    attn = model.get_decoder().layers[1].encoder_attn
    enc = torch.randn(2, 50, 32, dtype=torch.float64).repeat_interleave(3, dim=0)  # 2 inputs, 3 beams
    step = types.SimpleNamespace(group=3, cross_ready=False,
                                 cross=[(torch.zeros(2, 4, 50, 8, dtype=torch.float64),) * 2,
                                        (torch.zeros(2, 4, 50, 8, dtype=torch.float64),
                                         torch.zeros(2, 4, 50, 8, dtype=torch.float64))])
    with torch.inference_mode():
        for t in (3, 1):  # the prompt's forward fills the keys and values; a step reads them
            hidden = torch.randn(6, t, 32, dtype=torch.float64)
            want, _ = attn(hidden, key_value_states=enc)
            got, _ = M._cross_attention(step, attn, hidden, enc if not step.cross_ready else None)
            step.cross_ready = True
            assert torch.allclose(got, want, atol=1e-12)
    split = types.SimpleNamespace(group=3, cross_ready=False, split=True,
                                  cross=[(torch.zeros(2, 4, 50, 8, dtype=torch.float64),) * 2,
                                         (torch.zeros(2, 4, 50, 8, dtype=torch.float64),
                                          torch.zeros(2, 4, 50, 8, dtype=torch.float64))])
    with torch.inference_mode():
        hidden = torch.randn(6, 3, 32, dtype=torch.float64)
        got, _ = M._cross_attention(split, attn, hidden, enc)
        assert torch.allclose(got, attn(hidden, key_value_states=enc)[0], atol=1e-12)
        for j in range(2):  # each input's keys and values: its own rows projected alone
            alone = enc[3 * j:3 * j + 1]
            assert torch.equal(split.cross[1][0][j], attn.k_proj(alone).view(1, -1, 4, 8).transpose(1, 2)[0])
            assert torch.equal(split.cross[1][1][j], attn.v_proj(alone).view(1, -1, 4, 8).transpose(1, 2)[0])


def test_whisper_graph_steps_decode_what_generate_decodes():
    """A tiny random Whisper on CUDA (float64, so no rounding can flip a token), two inputs: beam search at three
    beams and sampling, each with its decoding steps replayed from a captured step on a static cache, give the
    sequences and scores of generate's own steps; a later call of the same shape reuses the captured step. The
    cross-attention keys and values are held once per input, not per beam (the static cache's copy unused)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a GPU")
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput

    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to("cuda", torch.float64).eval()
    model._reorder_cache = M._reorder_self_attention
    assert M._WhisperGraph.usable(model)
    feats = torch.randn(2, 16, 100, generator=torch.Generator().manual_seed(3)).to("cuda", torch.float64)
    with torch.inference_mode():
        hidden = model.get_encoder()(feats).last_hidden_state
    prompt = torch.tensor([[1, 5, 6]] * 2, device="cuda")
    graph = M._WhisperGraph(model)

    def run(beams, sample, use_graph):
        kw = {"num_beams": beams, "max_new_tokens": 12, "output_scores": True, "return_dict_in_generate": True}
        kw.update(do_sample=True, top_k=0, temperature=0.9) if sample else kw.update(do_sample=False)
        ctx = contextlib.nullcontext()
        if use_graph:
            kw.update(cache_implementation="static", max_cache_len=64, disable_compile=True)
            ctx = graph.active(group=beams)
        torch.manual_seed(7)
        with torch.inference_mode(), ctx:
            out = GenerationMixin.generate(model, encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                           decoder_input_ids=prompt, **kw)
        scores = out.sequences_scores if beams > 1 else torch.stack(out.scores).amax(-1)
        return out.sequences.tolist(), scores.cpu()

    for beams, sample in [(3, False), (1, True)]:
        want_seq, want_scores = run(beams, sample, False)
        got_seq, got_scores = run(beams, sample, True)
        assert got_seq == want_seq
        assert got_scores.flatten().tolist() == pytest.approx(want_scores.flatten().tolist(), abs=1e-9)
        assert len(want_seq[0]) > prompt.shape[1] + 1  # the decode ran steps after the prompt
    # (rows, encoder length, rows per input): sampling, three beams
    assert sorted(graph.steps) == [(2, 50, 1), (6, 50, 3)]
    step = graph.steps[(6, 50, 3)]
    assert step.cross[0][0].shape == (2, 4, 50, 8) and len(step.cross) == 2
    # review SMW-02: the two steps (two inputs each) hold one set of cross-attention keys and values, and a
    # call begun on either counts for both (a decode's keys and values are its own only until the next call)
    sampler = graph.steps[(2, 50, 1)]
    assert sampler.cross is step.cross and sampler.shared is step.shared
    assert all(a is b for pair_a, pair_b in zip(sampler.cross, step.cross, strict=True)
               for a, b in zip(pair_a, pair_b, strict=True))
    before = step.epoch
    with torch.inference_mode():  # as generate calls it: the cache's tensors are inference tensors
        sampler.begin()
    assert step.epoch == sampler.epoch == before + 1
    # beam search again after the sampling call wrote over the shared set: generate's own beams
    assert run(3, False, True)[0] == run(3, False, False)[0]
    del sampler
    assert not any(layer.is_initialized for layer in step.cache.cross_attention_cache.layers)
    # beam search's reorders replayed from graphs, one per bucket of written positions
    assert step.reorders and set(step.reorders) <= {32, 64}
    captured, reorders = step.graph, dict(step.reorders)
    again, _ = run(3, False, True)
    assert again == run(3, False, False)[0] and graph.steps[(6, 50, 3)] is step and step.graph is captured
    assert step.reorders == reorders  # the same graphs replayed
    assert "forward" not in vars(model.get_decoder().layers[0].encoder_attn)
    # the class's methods again after the context
    assert "forward" not in vars(model) and "_prepare_static_cache" not in vars(model)
    # the cache's reorder hook does not keep its step alive: dropped from steps, it is freed at once
    import weakref

    alive, kv = weakref.ref(step), weakref.ref(step.shared)
    del step, captured, reorders
    graph.steps.clear()
    assert alive() is None
    assert kv() is None and len(graph._cross) == 0  # the shared set goes with the last step holding it


def test_whisper_beam_search_read_late_decodes_what_generate_decodes():
    """A tiny random Whisper on CUDA (float64), four inputs, beam search with its stop condition read one step late
    (_LaggedStop) against generate's own: the same sequences, scores and beam indices, with generate's steps and
    with the graph's, at 2-5 beams, early_stopping off and on, decodes that end on the end token (made likely by a
    logits processor) and decodes that run to max_length."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("pinned copies and events need a GPU")
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput

    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=2,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to("cuda", torch.float64).eval()
    model._reorder_cache = M._reorder_self_attention
    feats = torch.randn(4, 16, 100, generator=torch.Generator().manual_seed(5)).to("cuda", torch.float64)
    with torch.inference_mode():
        hidden = model.get_encoder()(feats).last_hidden_state
    prompt = torch.tensor([[1, 5, 6]] * 4, device="cuda")
    graph = M._WhisperGraph(model)
    lag = M._LaggedStop(torch)
    late_reads = []
    read = lag._read

    def counted(flag):
        late_reads.append(lag.calls)  # reads so far that did not wait
        return read(flag)

    lag._read = counted

    class Boost:  # the end token this much more likely
        def __init__(self, by):
            self.by = by

        def __call__(self, input_ids, scores):
            scores[:, 2] += self.by
            return scores

    def run(beams, new, early, by, use_graph, late):
        # output_scores: generate gives sequences_scores only with it (scores then holds the late step's too)
        kw = {"num_beams": beams, "max_new_tokens": new, "output_scores": True, "return_dict_in_generate": True,
              "do_sample": False, "early_stopping": early, "output_logits": False,
              "logits_processor": transformers.LogitsProcessorList([Boost(by)])}
        ctx = contextlib.nullcontext()
        if use_graph:
            kw.update(cache_implementation="static", max_cache_len=64, disable_compile=True)
            ctx = graph.active(group=beams)
        with torch.inference_mode(), ctx, lag.active(model) if late else contextlib.nullcontext():
            out = GenerationMixin.generate(model, encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                           decoder_input_ids=prompt, **kw)
        return out.sequences.tolist(), out.sequences_scores.tolist()

    ended = full = 0
    for beams, new, early, by, use_graph in [(3, 12, False, 0.0, False), (3, 12, False, 0.0, True),
                                             (5, 40, False, 3.0, True), (2, 61, False, 1.5, True),
                                             (4, 30, True, 3.0, True), (4, 30, True, 3.0, False),
                                             (3, 61, False, 0.0, True), (5, 8, "never", 2.0, True)]:
        want = run(beams, new, early, by, use_graph, False)
        got = run(beams, new, early, by, use_graph, True)
        assert got[0] == want[0], (beams, new, early, by, use_graph)
        assert got[1] == pytest.approx(want[1], abs=1e-12)
        ended += len(want[0][0]) < prompt.shape[1] + new
        full += len(want[0][0]) == prompt.shape[1] + new
    assert ended and full  # both ways a decode ends were taken
    assert max(late_reads) > 10  # the lengths reached the check: read late
    assert "_beam_search_has_unfinished_sequences" not in vars(model) and lag.pending is None


def test_text_tokens_strip_start_tokens_prompt_and_end():
    w = _wrapper()
    assert w._text_tokens([50258, 50259, 50360, 50364, 11, 12, 13, 50257]) == [11, 12, 13]
    assert w._text_tokens([11, 12, 50257, 14]) == [11, 12]  # generated part only
    assert w._text_tokens([50362, 5, 6, 50258, 50259, 50360, 50364, 7, 8]) == [7, 8]
    assert w._text_tokens([50257]) == []


class _WordTokenizer:
    """The tokens of a few words; encode splits at spaces (every word then has its space)."""

    eos_token_id = 50257
    vocab: ClassVar = {11: " design", 12: "and", 13: " and", 14: " whether", 15: "yes", 16: " yes"}

    def decode(self, ids, **_kw):
        return "".join(self.vocab[i] for i in ids)

    def encode(self, text, add_special_tokens=True):
        assert not add_special_tokens
        back = {v: k for k, v in self.vocab.items()}
        return [back[" " + word] for word in text.split()]


def test_timestamped_tokens_keep_the_timestamps_and_drop_the_start():
    w = _wrapper()
    seq = [50258, 50259, 50360, 50365, 11, 50415, 50415, 12, 50450, 50257, 9]
    assert w._timestamped_tokens(seq) == [50365, 11, 50415, 50415, 12, 50450]
    assert w._timestamped_tokens([50365, 11, 50363, 50257]) == [50365, 11]  # <|nospeech|> dropped


def test_segment_texts_are_joined_by_a_space():
    # DiCoW writes a segment's first word without its space: "<|0.00|> design<|1.00|>
    # <|1.00|>and whether<|2.00|>" decoded without timestamps ran "designand" together
    w = _wrapper()
    w.processor.tokenizer = _WordTokenizer()
    assert w._segment_text_tokens([50365, 11, 50415, 50415, 12, 14, 50465]) == [11, 13, 14]
    assert w._segment_text_tokens([50365, 15, 50415]) == [16]
    assert w._segment_text_tokens([50365, 50415]) == []


def test_keywords_become_a_prompt_capped_like_openai_whisper():
    w = _wrapper()
    assert w._prompt([]) == []
    ids = w._prompt(["Watsonx", "Kim Insoo"])
    assert w.processor.prompts == ["Watsonx, Kim Insoo"]
    assert ids[0] == 50362 and len(ids) == 1 + 223
    assert ids[1:] == list(range(1300 - 223, 1300))  # the last tokens are kept


def test_load_uses_eager_attention_the_dtype_and_the_cache(monkeypatch, tmp_path):
    seen: dict[str, dict] = {}

    class Model(types.SimpleNamespace):
        def to(self, device):
            seen["to"] = {"device": device}
            return self

        def eval(self):
            return self

    class Processor:
        @staticmethod
        def from_pretrained(repo, **kw):
            seen["processor"] = {"repo": repo, **kw}
            return _FakeProcessor()

    class WhisperForConditionalGeneration:
        @staticmethod
        def from_pretrained(repo, **kw):
            seen["model"] = {"repo": repo, **kw}
            return Model(generation_config=_gen_config(),
                         config=types.SimpleNamespace(max_target_positions=448))

    torch = types.ModuleType("torch")
    torch.float16, torch.float32 = "f16", "f32"
    transformers = types.ModuleType("transformers")
    transformers.WhisperProcessor = Processor
    transformers.WhisperForConditionalGeneration = WhisperForConditionalGeneration
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.delitem(sys.modules, "transformers.utils", raising=False)  # the real one's

    w = M.Whisper.load(WHISPER, device="cuda", cache_dir=tmp_path / "hub", offline=True)
    assert seen["processor"] == {"repo": WHISPER, "cache_dir": str(tmp_path / "hub"),
                                 "local_files_only": True}
    # by default straight onto the GPU only where transformers takes a device_map (accelerate
    # installed); this fake transformers has no transformers.utils: onto the CPU, then .to
    assert seen["model"] == {"repo": WHISPER, "dtype": "f16", "attn_implementation": "eager",
                             "cache_dir": str(tmp_path / "hub"), "local_files_only": True}
    assert seen.pop("to") == {"device": "cuda"}
    assert w._medfilt == 7  # config without median_filter_width: openai-whisper's default
    utils = types.ModuleType("transformers.utils")
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    for accelerate, on_device in ((False, False), (True, True)):
        utils.is_accelerate_available = lambda a=accelerate: a
        M.Whisper.load(WHISPER, device="cuda", cache_dir=tmp_path / "hub", offline=True)
        assert ("device_map" in seen["model"]) is on_device
        assert (seen.pop("to", None) == {"device": "cuda"}) is not on_device
    monkeypatch.setattr(M, "LOAD_ON_DEVICE", False)  # forced off: accelerate or not
    M.Whisper.load(WHISPER, device="cuda", cache_dir=tmp_path / "hub", offline=True)
    assert "device_map" not in seen["model"] and seen.pop("to") == {"device": "cuda"}
    monkeypatch.setattr(M, "LOAD_ON_DEVICE", True)  # straight onto the GPU, no .to() after
    M.Whisper.load(WHISPER, device="cuda", cache_dir=tmp_path / "hub", offline=True)
    assert seen["model"]["device_map"] == "cuda" and "to" not in seen
    M.Whisper.load(WHISPER, device="cpu", cache_dir=tmp_path / "hub", offline=False)
    assert seen["model"]["dtype"] == "f32" and seen["model"]["local_files_only"] is False
    assert "device_map" not in seen["model"] and seen["to"] == {"device": "cpu"}


# ---------------------------------------------- decoding fallback (openai-whisper)


def _score(avg: float, no_speech: float = 0.01, token: int = 0) -> M.WhisperScore:
    return M.WhisperScore([token], avg, no_speech, np.ones(1))


def test_compression_ratio_flags_repetition():
    assert M.compression_ratio("ha " * 60) > M.WHISPER_MAX_COMPRESSION
    assert M.compression_ratio("The quick brown fox jumps over the lazy dog.") < 2.4
    assert M.compression_ratio("") == 0.0


def _compression_ratio_before(text: str) -> float:
    """compression_ratio before 2026-11-19 (openai-whisper's: UTF-8 bytes for every script)."""
    import zlib

    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


_TAMIL = ("இன்று காலை நான் சந்தைக்குச் சென்றேன். அங்கே பல வகையான காய்கறிகளும் பழங்களும் விற்கப்பட்டன. "
          "என் அம்மா எனக்கு ஒரு பட்டியல் கொடுத்திருந்தார், அதில் தக்காளி, வெங்காயம், கத்தரிக்காய் இருந்தன. "
          "கடைக்காரர் மிகவும் அன்பாகப் பேசினார், விலையும் நியாயமாக இருந்தது. "
          "வீட்டுக்குத் திரும்பும் வழியில் மழை பெய்யத் தொடங்கியது.")
_GEORGIAN = ("დღეს დილით ბაზარში წავედი. იქ ბევრი სხვადასხვა ხილი და ბოსტნეული იყიდებოდა. "
             "დედამ სია მომცა, რომელშიც პომიდორი, ხახვი და ბადრიჯანი ეწერა. გამყიდველი ძალიან "
             "თბილად მელაპარაკა და ფასიც სამართლიანი იყო. სახლში დაბრუნებისას წვიმა დაიწყო.")


@pytest.mark.parametrize("text", [
    "The museum opens at nine, and the guided tour starts at half past ten every Sunday.",
    "Über die Brücke fährt jeden Morgen ein grüner Bus, der Schüler zur Schule bringt.",
    "À côté de la gare, un café très ancien sert des crêpes et du thé à prix modéré.",
    "今朝は駅の近くの小さな店でパンを買って、公園で友達と一緒に食べました。",
    "今天早上我在车站附近的小店买了面包，然后和朋友在公园里一起吃了。",
    "오늘 아침에 역 근처 작은 가게에서 빵을 사서 공원에서 친구와 함께 먹었어요.",
    "Сегодня утром я купил хлеб в маленьком магазине у вокзала и съел его в парке.",
    "اشتريت هذا الصباح خبزا من متجر صغير قرب المحطة وأكلته مع صديقي في الحديقة.",
    "ha " * 60, "",
])
def test_compression_ratio_of_other_scripts_is_openai_whisper_s_to_the_bit(text):
    assert M.compression_ratio(text) == _compression_ratio_before(text)


@pytest.mark.parametrize("text", [_TAMIL, _GEORGIAN])
def test_natural_tamil_and_georgian_are_not_taken_for_repetition(text):
    # in UTF-8 bytes natural text read as repetition, and the same said twice as a loop
    assert _compression_ratio_before(text) > M.WHISPER_MAX_COMPRESSION
    twice = f"{text} {text}"
    assert _compression_ratio_before(twice) > M.REPEAT_KEEP_MAX_COMPRESSION
    assert M.compression_ratio(text) < 1.8  # as English
    assert M.WHISPER_MAX_COMPRESSION < M.compression_ratio(twice) <= M.REPEAT_KEEP_MAX_COMPRESSION
    word = text.split()[1]
    assert M.compression_ratio(f"{word} " * 60) > 10  # a loop is still a loop
    assert M.transcript_problem(text) is None
    assert "repeats itself" in M.transcript_problem(f"{word} " * 60)


@pytest.mark.parametrize("seed", range(20))
def test_compression_ratio_is_never_above_openai_whisper_s(seed):
    rng = random.Random(seed)
    pool = [*_TAMIL.split(), *_GEORGIAN.split(), "the", "bus", "stops", "at", "nine", "多謝", "ok", "123"]
    for _ in range(50):
        text = " ".join(rng.choice(pool) for _ in range(rng.randrange(1, 80)))
        assert M.compression_ratio(text) <= _compression_ratio_before(text)


def test_fallback_stops_at_the_first_good_temperature():
    texts = {0: "ha " * 60, 1: "A normal sentence."}
    temps: list[float] = []

    def attempt(t):
        temps.append(t)
        return _score(-0.3, token=0 if t == 0.0 else 1)

    best, silent = M.decode_with_fallback(attempt, lambda toks: texts[toks[0]])
    assert (best.tokens, silent) == ([1], False)
    assert temps == [0.0, 0.2]  # repetitive at 0: resampled once


def test_fallback_recognises_silence_at_once():
    temps: list[float] = []

    def attempt(t):
        temps.append(t)
        return _score(-1.5, no_speech=0.9)

    _best, silent = M.decode_with_fallback(attempt, lambda toks: "um")
    assert silent and temps == [0.0]
    # a confident decode is speech whatever no_speech_prob says
    _best, silent = M.decode_with_fallback(lambda t: _score(-0.2, no_speech=0.9), lambda _: "Hi.")
    assert not silent


def test_fallback_keeps_the_most_probable_non_repetitive_attempt():
    avgs = dict(zip(M.WHISPER_TEMPERATURES, (-1.6, -1.2, -1.4, -0.5, -1.8, -1.3)))
    repetitive = {0.6}  # the most probable attempt is a repetition loop
    texts = {i: ("ha " * 60 if t in repetitive else "fine words")
             for i, t in enumerate(M.WHISPER_TEMPERATURES)}

    def attempt(t):
        avg = avgs[t] if t not in repetitive else -0.5
        return _score(avg, token=M.WHISPER_TEMPERATURES.index(t))

    best, silent = M.decode_with_fallback(attempt, lambda toks: texts[toks[0]])
    assert not silent and best.avg_logprob == -1.2  # t = 0.2


def test_fallback_keeps_a_sentence_said_twice_over_high_temperature_noise():
    """FLEURS reads some sentences twice: the true decoding compresses past 2.4 at every
    temperature, the samples that do not are noise in many scripts. The most probable
    attempt that is no loop is kept, not the noise."""
    said = ("Am anderen Ende des Spektrums verwandelt man sich in ein nicht "
            "wiederzuerkennendes Individuum, das alles anders machen muss als das Team es "
            "gemacht hat. ") * 2
    noise = "따라 essentials ist. Er die Ed COVID Iيمat speeches dem."
    assert M.WHISPER_MAX_COMPRESSION < M.compression_ratio(said) <= M.REPEAT_KEEP_MAX_COMPRESSION

    def attempt(t):
        return _score(-0.3 if t == 0.0 else -1.6 - t, token=0 if t == 0.0 else 1)

    best, silent = M.decode_with_fallback(attempt, lambda toks: said if toks[0] == 0 else noise)
    assert not silent and best.tokens == [0]


@pytest.mark.parametrize("loops", [(), (0.6,), (0.0, 0.2), M.WHISPER_TEMPERATURES])
def test_fallback_lets_go_of_the_weights_of_attempts_it_cannot_keep(loops):
    """Every attempt fails: the one kept is the one the old rule keeps (the same object, its
    weights intact), and while the ladder runs only that rule's choice so far holds its
    alignment weights; the other attempts' are freed (review SMW-14)."""
    import gc
    import weakref

    temps = M.WHISPER_TEMPERATURES
    avgs = dict(zip(temps, (-1.6, -1.2, -1.4, -0.5, -1.8, -1.2)))
    scores: list[weakref.ref] = []
    weights: list[weakref.ref] = []
    alive: list[list[bool]] = []

    def choice(n: int) -> int:  # the old rule over the first n attempts
        pool = [k for k in range(n) if temps[k] not in loops] or list(range(n))
        return max(pool, key=lambda k: avgs[temps[k]])

    def attempt(t):
        gc.collect()
        alive.append([r() is not None for r in weights])
        w = np.full((2, 3, 4), t)
        s = M.WhisperScore([temps.index(t)], avgs[t], 0.01, np.ones(1), w)
        scores.append(weakref.ref(s))
        weights.append(weakref.ref(w))
        return s

    def text(toks):
        return "ha " * 60 if temps[toks[0]] in loops else "lo " * 14  # all fail the 2.4 check

    best, silent = M.decode_with_fallback(attempt, text)
    assert not silent and best is scores[choice(len(temps))]()
    assert best.weights is not None and best.weights.flat[0] == temps[choice(len(temps))]
    for n in range(1, len(temps)):
        assert alive[n] == [k == choice(n) for k in range(n)]


# ------------------------------------------------ word timings (openai-whisper)


def _reference_dtw(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """openai-whisper's dtw_cpu + backtrace (whisper/timing.py, MIT), cell by cell."""
    n, m = x.shape
    cost = np.full((n + 1, m + 1), np.inf)
    trace = -np.ones((n + 1, m + 1))
    cost[0, 0] = 0
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            c0, c1, c2 = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i, j] = x[i - 1, j - 1] + c
            trace[i, j] = t
    i, j = n, m
    trace[0, :] = 2
    trace[:, 0] = 1
    result = []
    while i > 0 or j > 0:
        result.append((i - 1, j - 1))
        if trace[i, j] == 0:
            i, j = i - 1, j - 1
        elif trace[i, j] == 1:
            i -= 1
        else:
            j -= 1
    rows, cols = np.array(result[::-1]).T
    return rows, cols


@pytest.mark.parametrize("shape", [(1, 6), (3, 3), (5, 12), (8, 40), (12, 7)])
def test_dtw_matches_openai_whisper(shape):
    x = np.random.default_rng(sum(shape)).standard_normal(shape)
    rows, cols = M.dtw(x)
    ref_rows, ref_cols = _reference_dtw(x)
    np.testing.assert_array_equal(rows, ref_rows)
    np.testing.assert_array_equal(cols, ref_cols)
    assert rows[0] == cols[0] == 0 and rows[-1] == shape[0] - 1 and cols[-1] == shape[1] - 1


@pytest.mark.parametrize("kind", ["ties", "flat", "wide"])
def test_dtw_breaks_ties_as_openai_whisper(kind):
    """The anti-diagonal storage keeps dtw_cpu's tie-breaking: matrices with many equal costs (small integers, all
    zeros) and a wide one (frames far more than tokens) give openai-whisper's path."""
    rng = np.random.default_rng(len(kind))
    for _ in range(20):
        n, m = int(rng.integers(1, 15)), int(rng.integers(1, 60))
        if kind == "ties":
            x = rng.integers(-2, 3, (n, m)).astype(np.float64)
        elif kind == "flat":
            x = np.zeros((n, m))
        else:
            x = rng.standard_normal((n, 25 * n + 3))
        rows, cols = M.dtw(x)
        ref_rows, ref_cols = _reference_dtw(x)
        np.testing.assert_array_equal(rows, ref_rows)
        np.testing.assert_array_equal(cols, ref_cols)


def test_median_filter_on_cuda_gives_scipys_values(monkeypatch):
    """On a CUDA device the median filter gives scipy's values exactly (a median picks one of its window's values),
    also across pieces; without one it is scipy's."""
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(5).standard_normal((3, 17, 400))
    assert np.array_equal(M.median_filter(x, 7, "cpu"), M.median_filter(x, 7))  # not CUDA: scipy
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    want = M.median_filter(x, 7)
    assert np.array_equal(M.median_filter(x, 7, "cuda"), want)
    monkeypatch.setattr(M, "_MEDIAN_PIECE_BYTES", 400 * 7 * 8 * 5)  # pieces of 5 rows
    assert np.array_equal(M.median_filter(x, 7, torch.device("cuda")), want)
    short = x[..., :4]  # 4 frames: reflected by 3, as scipy's mirror
    assert np.array_equal(M.median_filter(short, 7, "cuda"), M.median_filter(short, 7))


def test_median_filter_reflects_without_repeating_the_edge():
    x = np.array([[5.0, 1.0, 9.0, 2.0, 8.0, 3.0]])
    padded = np.pad(x, ((0, 0), (1, 1)), mode="reflect")  # torch's / openai-whisper's padding
    expected = np.array([[np.median(padded[0, i : i + 3]) for i in range(6)]])
    np.testing.assert_array_equal(M.median_filter(x, 3), expected)
    assert M.median_filter(x, 1) is x
    short = x[:, :3]
    assert M.median_filter(short, 7) is short  # too short to filter: returned as is


_VOCAB = {1: " Hello", 2: ",", 3: " wor", 4: "ld", 5: ".", 6: " big"}
_EOT = 100


def _decode(tokens: list[int]) -> str:
    return "".join("<|endoftext|>" if t >= _EOT else _VOCAB[t] for t in tokens)


def test_words_split_at_spaces_and_punctuation():
    words, tokens = M.split_to_word_tokens([1, 2, 3, 4, 5, _EOT], _decode, "en", _EOT)
    assert words == [" Hello", ",", " world", ".", "<|endoftext|>"]
    assert tokens == [[1], [2], [3, 4], [5], [_EOT]]
    assert "," in string.punctuation


def test_unspaced_languages_split_at_whole_characters():
    pieces = {1: "你".encode()[:2], 2: "你".encode()[2:], 3: "好".encode(), 4: "。".encode()}

    def decode(tokens):
        data = b"".join(b"<|endoftext|>" if t >= _EOT else pieces[t] for t in tokens)
        return data.decode("utf-8", errors="replace")

    words, tokens = M.split_to_word_tokens([1, 2, 3, 4, _EOT], decode, "zh", _EOT)
    assert words == ["你", "好", "。", "<|endoftext|>"]
    assert tokens == [[1, 2], [3], [4], [_EOT]]


def _attention(blocks: list[tuple[int, int]], n_frames: int, n_init: int = 4) -> np.ndarray:
    """(2 heads, rows, frames) cross-attention: the start tokens look everywhere, the row
    predicting text token k (and the last one, <|endoftext|>) looks at frames blocks[k]."""
    rows = n_init + len(blocks)  # start tokens, text tokens, <|endoftext|>
    w = np.full((rows, n_frames), 1e-6)
    w[: n_init - 1] = 1.0
    for k, (a, b) in enumerate(blocks):
        w[n_init - 1 + k, a:b] = 1.0
    return np.stack([w, w])


def test_align_words_times_words_from_the_attention_path():
    # " Hello" 0-0.4 s, " big" 0.4-0.8 s, " wor"+"ld" 0.8-1.4 s, "." 1.4-1.5 s, then the end
    tokens = [1, 6, 3, 4, 5]
    blocks = [(0, 20), (20, 40), (40, 55), (55, 70), (70, 75), (75, 100)]
    probs = np.array([0.9, 0.8, 0.6, 0.4, 0.95])
    words = M.align_words(tokens, _attention(blocks, 100), n_init=4, token_probs=probs,
                          decode=_decode, language="en", eot=_EOT)
    assert [w.text for w in words] == [" Hello", " big", " world."]  # "." joins its word
    assert [round(w.start, 2) for w in words] == [0.0, 0.4, 0.8]
    assert [round(w.end, 2) for w in words] == [0.4, 0.8, 1.4]
    assert [round(w.probability, 3) for w in words] == [0.9, 0.8, 0.5]
    assert "".join(w.text for w in words) == _decode(tokens)


def test_first_word_over_leading_silence_is_cut_to_twice_the_median():
    tokens = [1, 6, 3, 4, 5]
    blocks = [(0, 80), (80, 90), (90, 95), (95, 100), (100, 105), (105, 120)]
    words = M.align_words(tokens, _attention(blocks, 120), n_init=4,
                          token_probs=np.ones(5), decode=_decode, language="en", eot=_EOT)
    hello = words[0]
    # word lengths 1.6, 0.2, 0.2 (+ 0.1 for "."): median 0.2, so "Hello" keeps 0.4 s
    assert (round(hello.start, 2), round(hello.end, 2)) == (1.2, 1.6)


def test_align_words_gives_nothing_without_usable_attention():
    kw = {"n_init": 4, "token_probs": np.ones(2), "decode": _decode, "language": "en",
          "eot": _EOT}
    assert M.align_words([1, 6], None, **kw) == []
    assert M.align_words([], np.ones((2, 7, 10)), **kw) == []
    assert M.align_words([1, 6], np.ones((2, 9, 10)), **kw) == []  # rows do not match


def test_confidence_is_carried_across_whitespace_differences():
    """Review C8: a double space in Whisper's text lost every probability."""
    old = [SttWord("Hello", 0.0, 0.4, 0.9, raw=" Hello"), SttWord(" ", 0.4, 0.4, 0.1, raw="  "),
           SttWord("world.", 0.5, 0.9, 0.5, raw=" world.")]
    new = [SttWord("Hello", 0.0, 0.4, None, raw="Hello"), SttWord("world.", 0.5, 0.9, None, raw=" world.")]
    carry_confidence(old, new)
    assert [w.confidence for w in new] == [pytest.approx(0.9), pytest.approx(0.5)]



# ------------------------------------------------------------ labels by their words


@pytest.mark.parametrize("on", [True, False])
def test_english_written_under_a_german_label_is_relabelled(fake_whisper, no_network, on):
    """Whisper forced to the German span writes the English it hears in English: the label
    moves to English (stt.text_language_check), the text and the decoding stay."""
    fake_whisper.texts = {"de": " It is a very important achievement for all of us."}
    ctx = _ctx([(0.0, 6.0)], language=_lid([(0.0, 6.0, "de", 0.95)], min_dwell_sec=4.0))
    ctx.config.stt.text_language_check = on
    Stt()(ctx)
    assert [c for m in fake_whisper.instances for c in m.calls] == [(6.0, "de")]
    assert {s.language for s in ctx.stt_segments} == {"en" if on else "de"}
    assert " ".join(s.text.strip() for s in ctx.stt_segments) == (
        "It is a very important achievement for all of us.")
    assert ("STT_LANGUAGE_RELABELLED" in _codes(ctx)) is on
    assert set(ctx.stt_model_used) == {"en" if on else "de"}  # the seconds moved with it


def test_german_words_keep_their_german_label(fake_whisper, no_network):
    fake_whisper.texts = {"de": " Die Kommission hat das in der Sitzung gesagt, und wir auch."}
    ctx = _ctx([(0.0, 6.0)], language=_lid([(0.0, 6.0, "de", 0.95)], min_dwell_sec=4.0))
    Stt()(ctx)
    assert {s.language for s in ctx.stt_segments} == {"de"}
    assert "STT_LANGUAGE_RELABELLED" not in _codes(ctx)


def _timed_seg(start, end, n, language):
    step = (end - start) / n
    words = [SttWord(text=f"w{i}", start_sec=start + i * step, end_sec=start + (i + 1) * step,
                     confidence=0.9, raw=f" w{i}") for i in range(n)]
    return SttSegment(start_sec=start, end_sec=end, text=" ".join(w.text for w in words),
                      language=language, avg_logprob=None, no_speech_prob=None, words=words)


def _info(spans, distribution, primary, confidence):
    return S.LanguageInfo(
        primary=primary, primary_confidence=confidence, code_switching_detected=True,
        distribution=distribution,
        segments=[S.LanguageSpan(start_sec=a, end_sec=b, language=lang, confidence=c)
                  for a, b, lang, c in spans])


def test_language_span_heard_as_welsh_takes_the_transcripts_english():
    """VoxPopuli session vp06: 90 s of accented English heard as Welsh (0.95) made Welsh the
    primary language; its transcript words are English (decoded or relabelled so)."""
    info = _info([(1.0, 91.0, "cy", 0.95), (95.0, 118.0, "en", 0.9)], {"cy": 0.85, "en": 0.15},
                 "cy", 0.95)
    segs = [_timed_seg(1.0, 40.0, 50, "en"), _timed_seg(41.0, 91.0, 60, "en"),
            _timed_seg(60.0, 61.0, 2, "cy"), _timed_seg(95.0, 118.0, 40, "en")]
    new, moves = stt_mod.relabel_spans(info, segs)
    assert [(sp.language, round(share, 3), n) for sp, _lang, share, n in moves] == [("cy", 0.982, 112)]
    assert [(sp.start_sec, sp.end_sec, sp.language) for sp in new.segments] == [(1.0, 118.0, "en")]
    assert new.distribution == {"en": 1.0}
    assert new.primary == "en" and not new.code_switching_detected
    assert new.primary_confidence == pytest.approx((90 * 110 / 112 + 23 * 0.9) / 113)
    ctx = _ctx([(1.0, 118.0)], duration=120.0)
    assert Stt._relabel_spans(ctx, info, segs).primary == "en"
    assert _codes(ctx) == ["LANGUAGE_RELABELLED"]


@pytest.mark.parametrize(("n_en", "n_other"), [(15, 0), (12, 8)])  # too few words; not 80 %
def test_language_span_stays_without_clear_transcript_evidence(n_en, n_other):
    info = _info([(0.0, 30.0, "nl", 0.9)], {"nl": 1.0}, "nl", 0.9)
    segs = [_timed_seg(0.0, 15.0, n_en, "en")] + ([_timed_seg(15.0, 30.0, n_other, "nl")] if n_other else [])
    new, moves = stt_mod.relabel_spans(info, segs)
    assert new is info and moves == []


def test_language_span_move_splits_a_language_share_by_span_length():
    """Two Albanian spans, only one of them English by its words: half the share moves."""
    info = _info([(0.0, 20.0, "sq", 0.8), (20.0, 60.0, "en", 0.9), (60.0, 80.0, "sq", 0.8)],
                 {"en": 0.6, "sq": 0.4}, "en", 0.9)
    segs = [_timed_seg(0.0, 20.0, 30, "en"), _timed_seg(60.0, 80.0, 30, "sq")]
    new, _moves = stt_mod.relabel_spans(info, segs)
    assert new.distribution == {"en": 0.8, "sq": 0.2}
    assert [(sp.start_sec, sp.end_sec, sp.language) for sp in new.segments] == [
        (0.0, 60.0, "en"), (60.0, 80.0, "sq")]
    assert new.primary == "en" and new.primary_confidence == 0.9 and new.code_switching_detected


def _meeting_with_dutch_pieces():
    """AMI TS3003a's kind: English, with short pieces Whisper wrote in Dutch or Chinese."""
    return [_timed_seg(0.0, 50.0, 80, "en"), _timed_seg(50.5, 52.0, 3, "nl"),
            _timed_seg(52.3, 53.0, 2, "nl"), _timed_seg(53.0, 90.0, 60, "en"),
            _timed_seg(91.0, 91.3, 1, "zh"), _timed_seg(92.0, 130.0, 60, "en")]


def test_minority_runs_are_the_short_pieces_in_a_language_with_little_speech():
    assert stt_mod.minority_runs(_meeting_with_dutch_pieces()) == ("en", [[1, 2], [4]])
    # a long piece stays (a switch of its own), and so does a language with a real share
    long = [_timed_seg(0.0, 100.0, 150, "en"), _timed_seg(100.0, 111.0, 20, "nl")]
    assert stt_mod.minority_runs(long) is None
    switch = [_timed_seg(0.0, 80.0, 120, "en"), _timed_seg(80.0, 89.0, 15, "nl"),
              _timed_seg(89.0, 100.0, 15, "nl")]
    assert stt_mod.minority_runs(switch) is None
    # a session that switches every utterance has no main language
    mix = [_timed_seg(0.0, 50.0, 80, "en"), _timed_seg(50.0, 51.0, 2, "nl"),
           _timed_seg(51.0, 100.0, 80, "es")]
    assert stt_mod.minority_runs(mix) is None
    # a run ends at another segment, a gap or the length limit
    gap = [_timed_seg(0.0, 100.0, 150, "en"), _timed_seg(100.0, 101.0, 2, "nl"),
           _timed_seg(102.5, 103.0, 1, "nl")]
    assert stt_mod.minority_runs(gap) == ("en", [[1], [2]])


@pytest.mark.parametrize(("probs", "redecoded"), [
    ([("nl", 0.6), ("en", 0.35)], True),  # Dutch-accented English: Whisper hears both
    ([("nl", 0.97), ("en", 0.02)], False),  # Dutch it hears clearly: a switch, it stays
])
def test_dutch_pieces_of_an_english_file_are_decoded_again_in_english(fake_whisper, probs,
                                                                      redecoded):
    fake_whisper.probs = probs
    fake_whisper.texts = {"en": " First I will introduce myself."}
    ctx = _ctx([(0.0, 130.0)], duration=130.0)
    ctx.config.stt.min_forced_language_prob = 0.1  # the default (_ctx turns it off)
    segs = _meeting_with_dutch_pieces()
    stage, state = Stt(), stt_mod._Pass()
    segs[1].words = []  # the aligner had no Dutch for it (AMI TS3003a: 19 such pieces)
    state.no_timing, state.no_timing_why = [segs[1]], "aligner does not cover them"
    out = stage._redecode_minority(ctx, ctx.config.stt, ctx.audio, segs, state)
    Stt._warn_untimed(ctx, out, state)
    # warned only while the untimed piece is still in the transcript
    assert ("STT_NO_WORD_TIMINGS" in _codes(ctx)) is not redecoded
    langs = [s.language for s in out]
    if not redecoded:
        assert out is segs and "STT_MINORITY_REDECODED" not in _codes(ctx)
        return
    assert "nl" not in langs and "zh" not in langs
    first = next(s for s in out if s.start_sec >= 50.0)
    assert first.text == "First I will introduce myself." and first.language == "en"
    assert 50.5 <= first.words[0].start_sec and first.words[-1].end_sec <= 53.0
    assert _codes(ctx).count("STT_MINORITY_REDECODED") == 2
    assert [c[1] for c in _all_calls(fake_whisper)] == ["en", "en"]
    assert state.used[stt_mod.Route("whisper", ctx.config.stt.model)] == {"en": pytest.approx(2.8)}


@pytest.mark.parametrize(("text", "label", "expected"), [
    ("The reality is that hard working migrants have been coming here.", "cy", "en"),
    ("And could you please also tell me what you are supporting?", "la", "en"),
    ("We have to deliver.", "de", "en"),  # 4 words, 2 of them English only
    ("Hezbollah en Hamas.", "nl", None),  # too short to say
    ("Dann mal.", "de", None),
    ("Die Kommission hat das Meeting gestern abgesagt.", "de", None),  # a loanword
    ("Es la hora de decir a los sirios que si quieren nuestra ayuda.", "es", None),
    ("É o momento de dizer aos sírios que se querem a nossa ajuda.", "pt", None),
    ("Isso foi muito bom para os amigos, e com eles também.", "es", "pt"),
    ("In der Tat ist das Programm sehr gut.", "en", "de"),
])
def test_text_language_reads_the_function_words(text, label, expected):
    own = stt_mod.distinctive_function_words(stt_mod.Lexicons(Config().data_dir))
    assert "the" in own["en"] and "in" not in own["en"]  # "in" is German and Italian too
    assert stt_mod.text_language(text, label, own) == expected


# ------------------------------------------------------------ Whisper's subtitle credits


def _transcript(words: list[str], text: str | None = None) -> M.WhisperTranscript:
    ws = [M.WhisperWord(w, float(i), float(i + 1), 0.9) for i, w in enumerate(words)]
    return M.WhisperTranscript("".join(words) if text is None else text, "ja", None, -0.2,
                               0.01, ws)


def test_a_subtitle_credit_inside_japanese_text_is_removed_with_its_words():
    words = ["同じ", "ように", "男性", "は", "ご", "視聴", "ありがとう", "ござい", "まし", "た",
             "本", "を", "履く"]
    out = M.strip_whisper_fillers(_transcript(words))
    assert out.text == "同じように男性は本を履く"
    assert [w.text for w in out.words] == ["同じ", "ように", "男性", "は", "本", "を", "履く"]
    assert [w.start for w in out.words][-3:] == [10.0, 11.0, 12.0]  # times kept
    assert out.fillers == ["ご視聴ありがとうございました"]


def test_a_subtitle_credit_inside_latin_text_leaves_one_space():
    words = [" Internet", " riunisce", " elementi", " Grazie", " per", " la", " visione!",
             " sia", " della", " comunicazione."]
    out = M.strip_whisper_fillers(_transcript(words))
    assert out.text == "Internet riunisce elementi sia della comunicazione."
    assert [w.text for w in out.words] == [" Internet", " riunisce", " elementi", " sia",
                                           " della", " comunicazione."]
    assert out.fillers == ["Grazie per la visione!"]


@pytest.mark.parametrize("text, left", [
    (" Thank you for watching!", ""),
    ("ご視聴ありがとうございました。ご視聴ありがとうございました", ""),
    (" Subtitles by the Amara.org community", ""),
    ("字幕由Amara.org社区提供", ""),
    (" 오늘은 여기까지입니다. 시청해 주셔서 감사합니다.", "오늘은 여기까지입니다."),
    (" MBC 뉴스 김성현입니다. 그는 또한 참여했는데", "그는 또한 참여했는데"),
    (" 이 시각 세계였습니다. 미군과 자유 프랑스 군은", "미군과 자유 프랑스 군은"),
])
def test_text_without_word_times_loses_its_credits(text, left):
    out = M.strip_whisper_fillers(M.WhisperTranscript(text, "en", None, -0.2, 0.01, []))
    assert out.text == left and out.fillers


@pytest.mark.parametrize("text", [
    " Thank you for coming.", " Vielen Dank.", " Thank you.", "ありがとうございました。",
    " We were watching the vote.", " Grazie, presidente.",
])
def test_speech_like_a_credit_but_said_in_meetings_stays(text):
    tr = M.WhisperTranscript(text, "en", None, -0.2, 0.01, [])
    assert M.strip_whisper_fillers(tr) is tr


@pytest.mark.parametrize("on", [True, False])
def test_whisper_output_loses_its_subtitle_credits(fake_whisper, on):
    fake_whisper.texts = {"en": " Hello world. Thank you for watching!"}
    ctx = _ctx([(0.0, 5.0)])
    ctx.config.stt.whisper_drop_fillers = on
    Stt()(ctx)
    text = " ".join(s.text for s in ctx.stt_segments)
    assert (text == "Hello world.") is on
    assert ("watching" in text) is not on
    assert ("STT_FILLER_REMOVED" in _codes(ctx)) is on


def test_whisper_encoding_kept_in_host_memory_serves_the_same_weights_loaded_again():
    """Whisper.kept_encoding (the last encoding, in host memory) seeded into another model of the
    same weights: those samples are not encoded again there, and give what was kept; other
    samples are encoded as before; a model that keeps no encoding (DiCoW) takes no seed."""
    torch = pytest.importorskip("torch")

    class Out:  # the encoder's output container
        def __init__(self, last_hidden_state):
            self.last_hidden_state = last_hidden_state

    encoded = []

    def model():
        w = object.__new__(M.Whisper)
        w.model = types.SimpleNamespace(device=torch.device("cpu"))

        def encode_many(clips, sr):
            encoded.append(len(clips[0]))
            return Out(torch.tensor(np.stack(clips)[:, None, :8] * 2, dtype=torch.float16))

        w._encode_many = encode_many
        return w

    a, b = model(), model()
    clip = np.linspace(-1, 1, 1600, dtype=np.float32)
    first = a._encode(clip, 16000)
    kept = a.kept_encoding()
    assert kept[3].device.type == "cpu" and torch.equal(kept[3], first.last_hidden_state)
    b.seed_encoding(kept)
    again = b._encode(clip.copy(), 16000)
    assert encoded == [1600] and type(again) is Out
    assert torch.equal(again.last_hidden_state, first.last_hidden_state)
    b._encode(clip[::-1].copy(), 16000)
    assert encoded == [1600, 1600]
    c = model()
    c.remember_encoding = False
    c.seed_encoding(kept)
    assert getattr(c, "_last_encoding", None) is None


def test_detect_languages_detects_its_clips_together_in_sdpa_and_keeps_no_encoding(monkeypatch):
    """stt.detect_batch / stt.detect_sdpa: one encoder call and one decoder step for every clip, in sdpa when
    detect_sdpa (the attention setting back after it), the next clips' features made while the encoder is queued,
    and no encoding left kept (a decode of the same samples encodes them in its own kernels)."""
    import contextlib

    monkeypatch.setattr(M, "_torch", lambda: types.SimpleNamespace(inference_mode=contextlib.nullcontext))
    w = _wrapper()
    w.model.config._attn_implementation = "eager"
    w._last_encoding = (np.zeros(3, np.float32), SR, "an older clip's")
    log: list = []
    attn = lambda: w.model.config._attn_implementation
    monkeypatch.setattr(w, "_encode_many",
                        lambda clips, sr: log.append(("encode", len(clips), attn())) or _Out(np.zeros((2, 1, 1))))
    monkeypatch.setattr(w, "_features_ahead", lambda clips, sr: log.append(("ahead", len(clips))))
    ranks = [[("en", 0.9), ("ko", 0.1)], [("ko", 0.6), ("en", 0.4)]]
    monkeypatch.setattr(w, "_language_probs_many", lambda enc: log.append(("probs", attn())) or ranks)
    clips = [np.zeros(SR, np.float32), np.ones(SR, np.float32)]
    w.detect_sdpa = True
    got = w.detect_languages(clips, SR, ahead=[np.zeros(SR // 2, np.float32)])
    assert got == [("en", 0.9, ranks[0]), ("ko", 0.6, ranks[1])]
    assert log == [("encode", 2, "sdpa"), ("ahead", 1), ("probs", "sdpa")]
    assert attn() == "eager" and w.kept_encoding() is None
    log.clear()
    w.detect_sdpa = False
    w.detect_languages(clips, SR)
    assert log == [("encode", 2, "eager"), ("probs", "eager")]
    assert (M.Whisper.detect_batch, M.Whisper.detect_sdpa) == (1, False)  # until the stage sets them at load


class _RowLm:
    """A decoder whose logits after <|startoftranscript|> are rows[k] for an encoder row holding k."""

    device = "cpu"

    def __init__(self, rows, sot, config, generation_config):
        self.rows, self.sot, self.config, self.generation_config = rows, sot, config, generation_config

    def __call__(self, encoder_outputs, decoder_input_ids, use_cache):
        k = encoder_outputs.last_hidden_state[:, 0, 0].long()
        assert decoder_input_ids.tolist() == [[self.sot]] * len(k) and use_cache is False
        return types.SimpleNamespace(logits=self.rows[k])


def test_language_probs_many_gives_each_row_what_language_probs_gives_it_alone():
    torch = pytest.importorskip("torch")
    w = _wrapper()
    rows = torch.randn(3, 1, 51866, generator=torch.Generator().manual_seed(0))
    w.model = _RowLm(rows, w._sot, w.model.config, w.model.generation_config)
    hidden = torch.arange(3.0).view(3, 1, 1)
    many = w._language_probs_many(_Out(hidden))
    alone = [w._language_probs(_Out(hidden[i:i + 1])) for i in range(3)]
    assert [[c for c, _p in r] for r in many] == [[c for c, _p in r] for r in alone]
    for got, want in zip(many, alone):
        assert [p for _c, p in got] == pytest.approx([p for _c, p in want], rel=1e-6)
    assert all(abs(sum(p for _c, p in r) - 1.0) < 1e-5 for r in many)
