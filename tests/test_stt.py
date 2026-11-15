"""STT stage: coverage of every speech region, chunk languages, code mapping, model
loading and fallbacks; the Whisper wrapper's pure parts (decoding fallback, DTW word
timings, word grouping).

``stt_models.Whisper`` is replaced by a fake at its seam (load / transcribe /
detect_language); torch and transformers are never imported. No weights, no network.
"""

from __future__ import annotations

import string
import sys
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

    w = M.Whisper.load(WHISPER, device="cuda", cache_dir=tmp_path / "hub", offline=True)
    assert seen["processor"] == {"repo": WHISPER, "cache_dir": str(tmp_path / "hub"),
                                 "local_files_only": True}
    assert seen["model"] == {"repo": WHISPER, "dtype": "f16", "attn_implementation": "eager",
                             "cache_dir": str(tmp_path / "hub"), "local_files_only": True}
    assert seen["to"] == {"device": "cuda"}
    assert w._medfilt == 7  # config without median_filter_width: openai-whisper's default
    M.Whisper.load(WHISPER, device="cpu", cache_dir=tmp_path / "hub", offline=False)
    assert seen["model"]["dtype"] == "f32" and seen["model"]["local_files_only"] is False


# ---------------------------------------------- decoding fallback (openai-whisper)


def _score(avg: float, no_speech: float = 0.01, token: int = 0) -> M.WhisperScore:
    return M.WhisperScore([token], avg, no_speech, np.ones(1))


def test_compression_ratio_flags_repetition():
    assert M.compression_ratio("ha " * 60) > M.WHISPER_MAX_COMPRESSION
    assert M.compression_ratio("The quick brown fox jumps over the lazy dog.") < 2.4
    assert M.compression_ratio("") == 0.0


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
