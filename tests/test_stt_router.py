"""Tiered STT router: per-piece model choice (Whisper / Qwen3-ASR / Granite), switching
back and forth with the language, fallbacks, forced alignment of speech-LLM text.

Granite, Qwen3-ASR and the aligner are fakes swapped into ``stt_models``; Whisper is the
``stt_models.Whisper`` fake from test_stt. The aligner wrapper itself is tested against a
fake processor that splits words like the real one. No weights, no network.
"""

from __future__ import annotations

import contextlib
import gc
import sys
import types
import unicodedata
import weakref
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from audioanalizer.config import Config, SttTier
from audioanalizer.pipeline.base import (
    Context,
    DiarSegment,
    LanguageWindow,
    SpeechRegion,
    SttSegment,
)
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import _posterior, build_language_info
from audioanalizer.pipeline.stages.stt import Route, Stt, resolve_routes, split_timed_segment
from tests.test_stt import FakeWhisper, fake_whisper  # noqa: F401 - fixture

SR = 16000
_NO_MODELS_DIR = Path(__file__).parent / "no-such-models-dir"


# ------------------------------------------------------------------ fakes


class FakeLlm:
    """A speech-LLM backend: records (start of clip in samples, duration, language)."""

    loads: ClassVar[list[str]] = []
    fail: ClassVar[set[str]] = set()
    calls: ClassVar[list[tuple[str, float, str | None]]] = []
    reply: ClassVar[dict[str, tuple[str, str | None]]] = {}

    def __init__(self, kind: str):
        self.kind = kind

    @classmethod
    def loader(cls, kind: str):
        def load(repo, *, device, cache_dir, offline):
            if kind in cls.fail:
                raise ImportError(f"no {kind}")
            cls.loads.append(kind)
            return cls(kind)

        return types.SimpleNamespace(load=load)

    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        FakeLlm.calls.append((self.kind, round(len(clip) / sr, 3), language))
        text, lang = FakeLlm.reply[self.kind]
        return M.LlmTranscript(text, lang, -0.1)


class FakeAligner:
    hints: ClassVar[list[str]] = []
    fail: ClassVar[bool] = False
    loads: ClassVar[int] = 0

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        cls.loads += 1
        if cls.fail:
            raise OSError("aligner weights missing")
        return cls()

    def align(self, clip, sr, text, language):
        FakeAligner.hints.append(language)
        words = text.split()
        step = len(clip) / sr / max(1, len(words))
        return [
            {"text": w.strip(".,?!"), "start_time": i * step, "end_time": (i + 0.8) * step}
            for i, w in enumerate(words)
        ]


@pytest.fixture
def llms(monkeypatch, fake_whisper):  # noqa: F811 - the imported fixture
    FakeLlm.loads, FakeLlm.fail, FakeLlm.calls = [], set(), []
    FakeLlm.reply = {"granite": ("Hello there, friends.", None),
                     "qwen": ("안녕하세요 여러분.", "ko")}
    FakeAligner.hints, FakeAligner.fail, FakeAligner.loads = [], False, 0
    monkeypatch.setattr(M, "GraniteSpeech", FakeLlm.loader("granite"))
    monkeypatch.setattr(M, "QwenAsr", FakeLlm.loader("qwen"))
    monkeypatch.setattr(M, "QwenAligner", FakeAligner)
    return FakeLlm


def _windows(spec: list[tuple[float, float, dict[str, float]]]) -> list[LanguageWindow]:
    return [LanguageWindow(s, e, dict(p)) for s, e, p in spec]


def _ctx(regions, windows, duration=40.0, diar=()) -> Context:
    cfg = Config()
    cfg.models_dir = _NO_MODELS_DIR
    cfg.stt.min_forced_language_prob = 0.0  # the fakes detect 'en'; the check: test_stt
    cfg.stt.rescore_language_mass = 0.0  # likewise; the rescoring: test_*_more_probable_*
    cfg.stt.sparse_redecode_ratio = 0.0  # the fakes' fixed text; the re-decode: test_stt
    cfg.stt.sparse_hole_ratio = 0.0  # likewise
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.audio = (0.05 * np.random.default_rng(0).standard_normal(int(duration * SR))).astype(
        np.float32
    )
    ctx.sample_rate = SR
    ctx.speech_regions = [SpeechRegion(s, e) for s, e in regions]
    ctx.language_windows = windows
    obs = [(w.start_sec, w.end_sec, max(w.posterior, key=w.posterior.get),
            max(w.posterior.values())) for w in windows]
    ctx.language = build_language_info(obs, min_confidence=0.8, min_dwell_sec=4.0)
    ctx.diar_segments = [DiarSegment(s, e, spk) for s, e, spk in diar]
    return ctx


EN = {"en": 0.97, "de": 0.02}
KO = {"ko": 0.96, "ja": 0.03}


def _models(ctx) -> list[tuple[float, str]]:
    return [(round(s.start_sec, 2), s.model) for s in ctx.stt_segments]


def _codes(ctx) -> list[str]:
    return [w.code for w in ctx.warnings]


# --------------------------------------------------------------- routing


def test_default_routes_send_each_language_to_its_measured_model():
    routes = resolve_routes(Config().stt)
    assert [r.kind for r in routes] == ["whisper", "qwen", "granite", "qwen", "whisper"]
    assert routes[0].languages == {"es", "de", "it", "ja", "el", "sv", "tr", "mk"}
    assert routes[1].languages == {"pt"}
    assert "ko" not in routes[2].languages and "ko" in routes[3].languages
    assert routes[-1].languages is None  # Whisper takes anything (last resort)
    assert [r.force_language for r in routes] == [True, False, False, False, True]

    def first(post):
        return next(i for i, r in enumerate(routes) if r.takes(post, 0.2))

    expected = {"es": 0, "de": 0, "it": 0, "ja": 0, "el": 0, "sv": 0, "tr": 0,
                "mk": 0, "nl": 3, "ro": 3, "pt": 1, "en": 2, "fr": 2, "ko": 3, "zh": 3, "id": 3, "sw": 4}
    assert {lang: first({lang: 0.97}) for lang in expected} == expected
    # The narrowed tiers want 80 % of the posterior: English with some Spanish in it, and
    # mixed Spanish, German or Portuguese with English, stay on Granite, which has them all
    assert first({"en": 0.7, "es": 0.25}) == 2
    assert first({"es": 0.6, "en": 0.38}) == 2
    assert first({"de": 0.6, "en": 0.38}) == 2
    assert first({"it": 0.6, "en": 0.38}) == 3  # Granite has no Italian: Qwen3-ASR
    assert first({"es": 0.5, "it": 0.45}) == 0  # Spanish or Italian: Whisper either way
    assert first({"pt": 0.6, "en": 0.38}) == 2
    assert first({"ja": 0.6, "en": 0.38}) == 2  # mixed Japanese / English: Granite
    assert first({"ko": 0.6, "en": 0.38}) == 3  # mixed Korean / English: Qwen3-ASR


ES = {"es": 0.95, "pt": 0.04}
SW = {"sw": 0.95}


def test_routes_sharing_a_model_run_back_to_back(llms, fake_whisper):  # noqa: F811
    """Spanish (the Whisper tier), English (Granite), Swahili (the catch-all Whisper): the
    two Whisper routes run one after the other, so Whisper loads once, and its languages
    are reported as one model."""
    regions = [(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)]
    ctx = _ctx(regions, _windows([(0, 3, ES), (3, 6, ES), (7, 10, EN), (10, 13, EN),
                                  (14, 17, SW), (17, 20, SW)]))
    ctx.config.stt.whisper_route_check = False  # the fake detects English everywhere
    Stt()(ctx)
    assert len(fake_whisper.instances) == 1
    assert fake_whisper.instances[0].calls == [(6.0, "es"), (6.0, "sw")]
    assert llms.loads == ["granite"]
    assert [m for _t, m in _models(ctx)] == ["openai/whisper-large-v3",
                                             "granite:ibm-granite/granite-speech-5.0-2b",
                                             "openai/whisper-large-v3"]
    assert [(i.name, i.languages) for i in ctx.pipeline_info.stt_models] == [
        ("whisper", ["es", "sw"]), ("granite-speech", ["en"])]
    assert ctx.stt_model_used == {"es": "openai/whisper-large-v3", "en":
                                  "granite:ibm-granite/granite-speech-5.0-2b",
                                  "sw": "openai/whisper-large-v3"}


ES_STRAY = {"es": 0.6, "gl": 0.35}  # Spanish the classifier half hears as Galician


@pytest.mark.parametrize("check", [True, False])
def test_a_stray_language_guess_does_not_cut_a_chunk_out(llms, fake_whisper, check):  # noqa: F811
    """Spanish, one piece with Galician in its posterior (the catch-all Whisper takes it,
    not the Spanish Whisper tier), Spanish: one Whisper call over all of it, as Whisper
    alone would make, whether or not Whisper's check moves the middle piece."""
    fake_whisper.detect = ("es", 0.97)
    ctx = _ctx([(0.0, 6.0), (7.0, 10.0), (11.0, 17.0)],
               _windows([(0, 3, ES), (3, 6, ES), (7, 10, ES_STRAY), (11, 14, ES), (14, 17, ES)]))
    ctx.config.stt.whisper_route_check = check
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert calls == [(17.0, "es")]
    assert llms.calls == []


def test_the_detection_whisper_is_kept_for_a_whisper_tier_that_runs_first(llms, fake_whisper):  # noqa: F811
    """The same file as above with the check on: Whisper detects the middle piece, then the
    Spanish Whisper tier runs first; the detection's model is used for it, not loaded again
    (2026-11-16). Granite, loaded after it, still finds it released."""
    fake_whisper.detect = ("es", 0.97)
    ctx = _ctx([(0.0, 6.0), (7.0, 10.0), (11.0, 17.0), (18.0, 24.0)],
               _windows([(0, 3, ES), (3, 6, ES), (7, 10, ES_STRAY), (11, 14, ES), (14, 17, ES),
                         (18, 21, EN), (21, 24, EN)]))
    ctx.config.stt.whisper_route_check = True
    stage = Stt()
    stage(ctx)
    assert len(fake_whisper.instances) == 1
    assert [d for m in fake_whisper.instances for d in m.detected]  # the detection ran
    assert llms.loads == ["granite"]
    assert not any(k[0] == "whisper" for k in stage._models) and stage._idle is None


EN_UNPLACED = {"cy": 0.6, "en": 0.3, "lb": 0.1}  # accented English the classifier cannot place


@pytest.mark.parametrize("check", [True, False])
def test_speech_heard_in_another_language_is_not_merged_into_its_neighbours(
        llms, fake_whisper, check):  # noqa: F811
    """Spanish, English the classifier cannot place, Spanish: the English is in the Spanish
    language span (a span runs over the untrusted windows between its trusted ones), and
    Whisper's check leaves it to the catch-all Whisper (Whisper unsure too). It is not
    merged with the Spanish chunks on either side, which one Whisper call would decode as
    Spanish, English included."""
    fake_whisper.detect = ("en", 0.55)
    fake_whisper.probs = [("en", 0.55), ("cy", 0.45)]
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)],
               _windows([(0, 3, ES), (3, 6, ES), (7, 10, EN_UNPLACED), (10, 13, EN_UNPLACED),
                         (14, 17, ES), (17, 20, ES)]))
    ctx.config.stt.whisper_route_check = check
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert sorted(d for d, _lang in calls) == [6.0, 6.0, 6.0]
    assert llms.calls == []


ES_FRAGMENT = {"af": 0.6, "la": 0.3, "es": 0.1}  # 2 s of Spanish the classifier misplaces


DE = {"de": 0.96, "lb": 0.03}
DE_AS_AFRIKAANS = {"af": 0.7, "la": 0.3}  # 2 s of German the classifier misplaces
DE_AS_CZECH = {"cs": 0.95, "sk": 0.05}  # 2 s of German the classifier is sure is Czech
GERMAN_FRAGMENT = [(0, 3, DE), (3, 6, DE), (7, 9, DE_AS_AFRIKAANS), (10, 13, DE), (13, 16, DE)]


# German on a speech LLM: the default before German went to Whisper
GERMAN_ON_GRANITE = [SttTier(backend="whisper", languages=["es", "it"]),
                     SttTier(backend="qwen3-asr", languages=["pt"]), SttTier(backend="granite"),
                     SttTier(backend="qwen3-asr"), SttTier(backend="whisper")]


@pytest.mark.parametrize("share", [0.8, 0.0])
def test_a_fragment_whisper_hears_as_its_span_language_is_decoded_in_it(
        llms, fake_whisper, share):  # noqa: F811
    """German (Granite), 2 s the classifier hears as Afrikaans, German, all in one German
    span. Whisper's check on the fragment gives German 0.08, near its top (Dutch 0.09). With
    stt.span_language_share the fragment takes the span's German, and with
    stt.span_piece_alone Whisper decodes it alone in German, the Granite chunks around it as
    they were; the forced-language veto does not ask the same detection again. Off, it
    stays on the catch-all, and the veto decodes it as Dutch."""
    fake_whisper.probs = [("nl", 0.09), ("de", 0.08), ("af", 0.01)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)], _windows(GERMAN_FRAGMENT))
    ctx.config.stt.span_language_share = share
    ctx.config.stt.span_piece_alone = True
    ctx.config.stt.span_doubt_rescore = False  # its weighing of the veto: test_*_misplace_*
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.tiers = GERMAN_ON_GRANITE
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert calls == [(2.0, "de" if share else "nl")]
    assert [(k, d) for k, d, _lang in llms.calls] == [("granite", 6.0), ("granite", 6.0)]


def test_a_fragment_that_takes_its_span_language_can_join_the_speech_llm_s_chunks(
        llms, fake_whisper):  # noqa: F811
    """The fragment above by default (stt.span_piece_alone off): it takes the span's German
    and goes with it to Granite, merged with the speech around it; Whisper decodes nothing
    (cut out, 1-3 s pieces of French sentences lost words on Whisper alone)."""
    fake_whisper.probs = [("nl", 0.09), ("de", 0.08), ("af", 0.01)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)], _windows(GERMAN_FRAGMENT))
    ctx.config.stt.span_language_share = 0.8
    ctx.config.stt.span_doubt_rescore = False
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.tiers = GERMAN_ON_GRANITE
    Stt()(ctx)
    assert [c for m in fake_whisper.instances for c in m.calls] == []
    assert [(k, d) for k, d, _lang in llms.calls] == [("granite", 16.0)]


def test_a_misplaced_stretch_longer_than_the_language_id_dwell_keeps_its_own_check(
        llms, fake_whisper):  # noqa: F811
    """6 s the classifier cannot place inside a German span: speech that long could have
    formed a span of its own and can hold two languages, of which Whisper's detection hears
    the one that dominates. It does not take the span's German; as a catch-all chunk, the
    veto decodes it as Whisper hears it."""
    fake_whisper.probs = [("nl", 0.09), ("de", 0.08), ("af", 0.01)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 10, DE_AS_AFRIKAANS),
                         (10, 13, DE_AS_AFRIKAANS), (14, 17, DE), (17, 20, DE)]))
    ctx.config.stt.span_language_share = 0.8
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.tiers = GERMAN_ON_GRANITE
    Stt()(ctx)
    assert [c for m in fake_whisper.instances for c in m.calls] == [(6.0, "nl")]


@pytest.mark.parametrize(("probs", "together"), [
    ([("pt", 0.2), ("de", 0.18), ("nl", 0.1)], True),  # unsure, German all but at the top
    ([("pt", 0.35), ("nl", 0.3), ("de", 0.15)], False),  # German under 0.8 of the top
])
def test_a_fragment_takes_its_span_language_only_near_the_top_of_whisper_s_detection(
        llms, fake_whisper, probs, together):  # noqa: F811
    """German on the Whisper tier (the default): the fragment that takes the span's German
    is merged with the German around it, one decoding; one whose German Whisper hears too
    little stays on the catch-all, decoded alone."""
    fake_whisper.probs, fake_whisper.detect = probs, probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)], _windows(GERMAN_FRAGMENT))
    ctx.config.stt.span_language_share = 0.8
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert sorted(calls) == ([(16.0, "de")] if together else
                             [(2.0, "de"), (6.0, "de"), (6.0, "de")])
    assert llms.calls == []


def test_a_fragment_the_classifier_places_in_another_language_of_the_file_is_not_doubted(
        llms, fake_whisper):  # noqa: F811
    """English the classifier is sure of, 2 s between German utterances (inside their span),
    in a file with English speech of its own: Whisper hearing German there more than English
    does not make it German (an English utterance came out translated into German)."""
    fake_whisper.probs, fake_whisper.detect = [("de", 0.6), ("en", 0.4)], ("de", 0.6)
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0), (20.0, 26.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 9, EN), (10, 13, DE), (13, 16, DE),
                         (20, 23, EN), (23, 26, EN)]))
    ctx.config.stt.span_language_share = 0.8
    ctx.config.stt.tiers = GERMAN_ON_GRANITE
    Stt()(ctx)
    assert [(k, d) for k, d, _lang in llms.calls] == [
        ("granite", 6.0), ("granite", 2.0), ("granite", 6.0), ("granite", 6.0)]
    assert [d for m in fake_whisper.instances for d in m.detected] == []


EN_AS_UZBEK = {"uz": 0.49, "la": 0.32, "tk": 0.19}  # 2 s of English the classifier misplaces


@pytest.mark.parametrize("share", [0.8, 0.0])
def test_a_fragment_takes_another_language_of_the_file_whisper_hears_at_its_top(
        llms, fake_whisper, share):  # noqa: F811
    """English inside a Korean span, 2 s the classifier hears as Uzbek, in a file with
    English speech of its own. Whisper's check hears English (0.26) and next to no Korean,
    so the span is not trusted; English, a language of the file, is at Whisper's top, so
    the fragment takes it and goes to Granite, English's route (with stt.span_piece_alone,
    Whisper alone in English). Off, it is decoded in the span's Korean (and in a real run,
    by the product of the two opinions, it came out in Romanian)."""
    fake_whisper.probs = [("en", 0.26), ("fr", 0.17), ("de", 0.12)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0), (20.0, 26.0)],
               _windows([(0, 3, KO), (3, 6, KO), (7, 9, EN_AS_UZBEK), (10, 13, KO), (13, 16, KO),
                         (20, 23, EN), (23, 26, EN)]))
    ctx.config.stt.span_language_share = share
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert calls == ([] if share else [(2.0, "ko")])
    assert sorted((k, d) for k, d, _lang in llms.calls) == (
        [("granite", 2.0), ("granite", 6.0), ("qwen", 6.0), ("qwen", 6.0)] if share
        else [("granite", 6.0), ("qwen", 6.0), ("qwen", 6.0)])


def test_with_span_piece_alone_a_fragment_taking_english_goes_to_whisper_alone(
        llms, fake_whisper):  # noqa: F811
    """The English fragment above, stt.span_piece_alone on: Whisper decodes it alone in
    English, forced to it."""
    fake_whisper.probs = [("en", 0.26), ("fr", 0.17), ("de", 0.12)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0), (20.0, 26.0)],
               _windows([(0, 3, KO), (3, 6, KO), (7, 9, EN_AS_UZBEK), (10, 13, KO), (13, 16, KO),
                         (20, 23, EN), (23, 26, EN)]))
    ctx.config.stt.span_piece_alone = True
    Stt()(ctx)
    assert [c for m in fake_whisper.instances for c in m.calls] == [(2.0, "en")]
    assert sorted((k, d) for k, d, _lang in llms.calls) == [
        ("granite", 6.0), ("qwen", 6.0), ("qwen", 6.0)]


EN_AS_ALBANIAN = {"sq": 0.5, "uz": 0.3, "tk": 0.2}  # English the classifier cannot place


@pytest.mark.parametrize("share", [0.8, 0.0])
def test_a_longer_stretch_is_not_forced_to_a_span_language_whisper_hears_far_less(
        llms, fake_whisper, share):  # noqa: F811
    """6 s of English inside a German span, in a file with English speech of its own, that
    the classifier cannot place: too long to take a language outright, it stays on the
    catch-all Whisper, which would force the span's German (Whisper German 0.12, over the
    veto's 0.1) and write the English in German. Whisper hears English most, a language of
    the file, so English is forced instead; the veto still weighs it."""
    fake_whisper.probs = [("en", 0.27), ("fr", 0.2), ("de", 0.12)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0), (24.0, 30.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 10, EN_AS_ALBANIAN), (10, 13, EN_AS_ALBANIAN),
                         (14, 17, DE), (17, 20, DE), (24, 27, EN), (27, 30, EN)]))
    ctx.config.stt.span_language_share = share
    ctx.config.stt.min_forced_language_prob = 0.1
    Stt()(ctx)
    calls = [c for m in fake_whisper.instances for c in m.calls]
    assert sorted(calls) == [(6.0, "de"), (6.0, "de"), (6.0, "en" if share else "de")]
    assert [(k, d) for k, d, _lang in llms.calls] == [("granite", 6.0)]


def test_a_fragment_whisper_hears_as_another_language_keeps_that_language(
        llms, fake_whisper):  # noqa: F811
    """English between Spanish utterances lies in their span too: Whisper gives Spanish a
    twentieth of English, so the span is not trusted over it."""
    fake_whisper.probs = [("en", 0.45), ("cy", 0.3), ("es", 0.02)]
    fake_whisper.detect = fake_whisper.probs[0]
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)],
               _windows([(0, 3, ES), (3, 6, ES), (7, 9, EN_UNPLACED), (10, 13, ES),
                         (13, 16, ES)]))
    Stt()(ctx)
    assert sorted(d for m in fake_whisper.instances for d, _lang in m.calls) == [2.0, 6.0, 6.0]


@pytest.mark.parametrize("share", [0.8, 0.0])
def test_a_fragment_a_tier_took_for_another_language_is_checked_too(
        llms, fake_whisper, share):  # noqa: F811
    """German, 2 s the classifier is sure is Czech (Qwen3-ASR takes Czech), German, in one
    German span. The fragment doubts its span, so Whisper's check runs on it although a
    tier takes it; Whisper hears German, so the fragment takes German and joins Granite's
    German chunks instead of Qwen3-ASR writing it in Czech."""
    fake_whisper.probs, fake_whisper.detect = [("de", 0.9), ("cs", 0.05)], ("de", 0.9)
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 9, DE_AS_CZECH), (10, 13, DE),
                         (13, 16, DE)]))
    ctx.config.stt.span_language_share = share
    ctx.config.stt.tiers = GERMAN_ON_GRANITE
    Stt()(ctx)
    assert [(k, d) for k, d, _lang in llms.calls] == (
        [("granite", 16.0)] if share
        else [("granite", 6.0), ("granite", 6.0), ("qwen", 2.0)])
    assert [d for m in fake_whisper.instances for d in m.detected] == ([2.0] if share else [])
    assert [c for m in fake_whisper.instances for c in m.calls] == []


DE_AS_TATAR = {"tt": 0.67, "tk": 0.23, "he": 0.1}  # 2 s of German the classifier misplaces


@pytest.mark.parametrize("on", [True, False])
def test_a_fragment_both_detectors_misplace_is_weighed_in_its_span_language(
        llms, fake_whisper, monkeypatch, on):  # noqa: F811
    """German, 2 s the classifier hears as Tatar and Whisper as Russian (German 0.07), German,
    in one German span: German is far under Whisper's top, so the span is not taken, and the
    two detectors disagree. Whisper alone decodes the fragment; the veto sets German aside
    for Russian, and the German decoding, the more probable, is kept ("Denken Sie daran."
    against "Денкен зи даран."). Off (stt.span_doubt_rescore), the Russian decoding stands."""
    def detect(self, clip, sr):
        self.detected.append(len(clip) / sr)
        if len(clip) / sr < 3.0:
            return "ru", 0.84, [("ru", 0.84), ("de", 0.07), ("he", 0.02)]
        return "de", 0.97, [("de", 0.97)]

    monkeypatch.setattr(fake_whisper, "detect_language", detect)
    fake_whisper.logprobs = {"ru": -0.34, "de": -0.09}
    fake_whisper.texts = {"ru": " Денкен зи даран.", "de": " Denken Sie daran."}
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 9, DE_AS_TATAR), (10, 13, DE),
                         (13, 16, DE)]))
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.span_doubt_rescore = on
    Stt()(ctx)
    calls = sorted(c for m in fake_whisper.instances for c in m.calls)
    assert calls == ([(2.0, "de"), (2.0, "ru"), (6.0, "de"), (6.0, "de")] if on
                     else [(2.0, "ru"), (6.0, "de"), (6.0, "de")])
    fragment = [s for s in ctx.stt_segments if s.start_sec < 9.0 and s.end_sec > 7.0]
    assert fragment and {s.language for s in fragment} == {"de" if on else "ru"}
    assert {s.text.strip() for s in fragment} == {
        "Denken Sie daran." if on else "Денкен зи даран."}
    assert llms.calls == []


def test_a_span_language_decoding_with_the_same_words_keeps_the_detected_label(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """English, 2 s inside a German span, the classifier unsure (Tatar), Whisper English:
    the veto sets German aside, and German is tried too. Whisper writes the same English
    words in both (its German decoding a hair more probable): the words say nothing of the
    language, so the segment stays English."""
    def detect(self, clip, sr):
        self.detected.append(len(clip) / sr)
        if len(clip) / sr < 3.0:
            return "en", 0.6, [("en", 0.6), ("de", 0.05), ("nl", 0.05)]
        return "de", 0.97, [("de", 0.97)]

    monkeypatch.setattr(fake_whisper, "detect_language", detect)
    fake_whisper.logprobs = {"en": -0.04, "de": -0.03}
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 9, DE_AS_TATAR), (10, 13, DE),
                         (13, 16, DE)]))
    ctx.config.stt.min_forced_language_prob = 0.1
    Stt()(ctx)
    calls = sorted(c for m in fake_whisper.instances for c in m.calls)
    assert calls == [(2.0, "de"), (2.0, "en"), (6.0, "de"), (6.0, "de")]
    fragment = [s for s in ctx.stt_segments if s.start_sec < 9.0 and s.end_sec > 7.0]
    assert fragment and {s.language for s in fragment} == {"en"}


@pytest.mark.parametrize(("lid", "on_llm"), [
    ({"pl": 0.97, "de": 0.03}, False),  # the classifier sure of Polish, Whisper Czech
    ({"cs": 0.9, "de": 0.1}, True),  # both hear Czech: a short switch, left to its tier
])
def test_a_fragment_a_tier_took_moves_to_whisper_only_when_the_detectors_disagree(
        llms, fake_whisper, monkeypatch, lid, on_llm):  # noqa: F811
    """German, 2 s Qwen3-ASR would take (Polish or Czech), German, in one German span;
    Whisper hears Czech, German 0.13 (no veto). Where the classifier says Polish, Whisper
    decodes the fragment in German instead of Qwen3-ASR following the classifier; where
    both say Czech, Qwen3-ASR takes it as planned. (Romanian and Turkish, the languages
    here until 2026-11-21, are on the forcing Whisper tier now.)"""
    def detect(self, clip, sr):
        self.detected.append(len(clip) / sr)
        if len(clip) / sr < 3.0:
            return "cs", 0.58, [("cs", 0.58), ("de", 0.13), ("ru", 0.08)]
        return "de", 0.97, [("de", 0.97)]

    monkeypatch.setattr(fake_whisper, "detect_language", detect)
    ctx = _ctx([(0.0, 6.0), (7.0, 9.0), (10.0, 16.0)],
               _windows([(0, 3, DE), (3, 6, DE), (7, 9, lid), (10, 13, DE), (13, 16, DE)]))
    ctx.config.stt.min_forced_language_prob = 0.1
    Stt()(ctx)
    calls = sorted(c for m in fake_whisper.instances for c in m.calls)
    assert calls == ([(6.0, "de"), (6.0, "de")] if on_llm
                     else [(2.0, "de"), (6.0, "de"), (6.0, "de")])
    assert [(k, d) for k, d, _lang in llms.calls] == ([("qwen", 2.0)] if on_llm else [])


def test_a_fragment_given_its_span_language_is_not_vetoed_by_the_same_detection(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """Spanish the classifier misplaces, alone between long silences of the Spanish span
    (too far to merge), checked: Whisper gives Spanish 0.09, near its top but under
    stt.min_forced_language_prob. The fragment takes Spanish and is decoded in it; the
    forced-language veto does not ask the same detection again and decode it as Galician."""
    def detect(self, clip, sr):
        self.detected.append(len(clip) / sr)
        if len(clip) / sr < 3.0:
            return "gl", 0.1, [("gl", 0.1), ("es", 0.09), ("pt", 0.08)]
        return "es", 0.97, [("es", 0.97)]

    monkeypatch.setattr(fake_whisper, "detect_language", detect)
    ctx = _ctx([(0.0, 6.0), (20.0, 22.0), (36.0, 39.0)],
               _windows([(0, 3, ES), (3, 6, ES), (20, 22, ES_FRAGMENT), (36, 39, ES)]))
    ctx.config.stt.span_language_share = 0.8
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.max_chunk_sec = 12.0
    Stt()(ctx)
    assert sorted(c for m in fake_whisper.instances for c in m.calls) == [
        (2.0, "es"), (3.0, "es"), (6.0, "es")]
    assert "STT_LANGUAGE_OVERRIDDEN" not in _codes(ctx)


ES_DOUBTED = {"es": 0.73, "gn": 0.27}  # Spanish the classifier is not sure enough of


def test_speech_the_classifier_cannot_place_is_checked_apart_from_its_neighbour(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """Doubted Spanish, then English the classifier cannot place: both only the catch-all
    takes. Checked as one chunk, Whisper hears the Spanish and the whole chunk goes to the
    Spanish Whisper tier, the English written in Spanish; checked apart, the Spanish goes
    there and the English to Granite."""
    def detect(self, clip, sr):
        dur = len(clip) / sr
        self.detected.append(dur)
        if dur < 5.0:
            return "es", 0.9, [("es", 0.9), ("en", 0.05)]
        if dur < 7.0:
            return "en", 0.8, [("en", 0.8), ("es", 0.1)]
        return "es", 0.96, [("es", 0.96), ("en", 0.03)]  # both together: the Spanish wins

    monkeypatch.setattr(fake_whisper, "detect_language", detect)
    ctx = _ctx([(0.0, 4.0), (5.0, 11.0)],
               _windows([(0, 2, ES_DOUBTED), (2, 4, ES_DOUBTED), (5, 8, EN_UNPLACED),
                         (8, 11, EN_UNPLACED)]))
    routes = resolve_routes(ctx.config.stt)
    assert not any(r.takes(ES_DOUBTED, 0.2) for r in routes[:-1])  # only the catch-all
    Stt()(ctx)
    assert [d for m in fake_whisper.instances for d, _lang in m.calls] == [4.0]
    assert [(k, d) for k, d, _lang in llms.calls] == [("granite", 6.0)]


def test_a_chunk_one_model_failed_on_is_not_given_to_it_again(llms, fake_whisper, monkeypatch):  # noqa: F811
    """Whisper loops on a Spanish chunk and the other models are missing: the catch-all
    route is the same Whisper, so it is not asked again; the chunk is untranscribed."""
    llms.fail = {"granite", "qwen"}
    calls = []

    def looping(self, clip, sr, *, language, beam_size, keywords, word_timestamps):
        calls.append(language)
        return M.WhisperTranscript(" ha" * 120, language, None, -0.2, 0.01, [])

    monkeypatch.setattr(fake_whisper, "transcribe", looping)
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, ES), (3, 6, ES)]))
    Stt()(ctx)
    assert calls == ["es"]
    assert "STT_SKIPPED" in _codes(ctx)


def test_a_model_that_cannot_load_is_tried_once_for_all_its_routes(llms):
    """Qwen3-ASR as a Portuguese tier and as the general tier, and missing: Portuguese goes
    on to Granite, Korean to Whisper, and the missing model is announced once."""
    llms.fail = {"qwen"}
    PT, KO2 = {"pt": 0.95, "es": 0.04}, {"ko": 0.96, "ja": 0.03}
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0)],
               _windows([(0, 3, PT), (3, 6, PT), (7, 10, KO2), (10, 13, KO2)]))
    ctx.config.stt.tiers = [SttTier(backend="qwen3-asr", languages=["pt"]),
                            SttTier(backend="granite"), SttTier(backend="qwen3-asr"),
                            SttTier(backend="whisper")]
    Stt()(ctx)
    assert [m for _t, m in _models(ctx)] == ["granite:ibm-granite/granite-speech-5.0-2b",
                                             "openai/whisper-large-v3"]
    fallbacks = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(fallbacks) == 1 and "Qwen/Qwen3-ASR-1.7B-hf" in fallbacks[0]


def test_route_takes_only_when_little_posterior_is_unsupported():
    granite = Route("granite", "g", M.GRANITE_SPEECH_LANGUAGES, False)
    assert granite.takes({"en": 0.97, "de": 0.02}, 0.2)
    assert not granite.takes({"en": 0.7, "ko": 0.3}, 0.2)  # Korean in it: next tier
    assert not granite.takes({"en": 0.75}, 0.2)  # unknown remainder counts as unsupported
    assert not granite.takes(None, 0.2)
    assert Route("whisper", "openai/whisper-large-v3").takes(None, 0.2)


def test_english_korean_english_switches_model_and_back(llms):
    regions = [(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)]
    ctx = _ctx(regions, _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO),
                                  (14, 17, EN), (17, 20, EN)]))
    Stt()(ctx)
    g, q = "granite:ibm-granite/granite-speech-5.0-2b", "qwen3-asr:Qwen/Qwen3-ASR-1.7B-hf"
    assert sorted({m for _t, m in _models(ctx)}) == sorted({g, q})
    by_time = [m for _t, m in _models(ctx)]
    assert by_time.index(q) > 0 and by_time[-1] == g  # en -> ko -> en
    assert [c for c in llms.calls] == [("granite", 6.0, None), ("granite", 6.0, None),
                                       ("qwen", 6.0, None)]  # grouped by model, no forcing
    assert llms.loads == ["granite", "qwen"]  # each model loaded once despite alternation
    assert {s.language for s in ctx.stt_segments if s.model == q} == {"ko"}
    assert ctx.stt_model_used == {"en": g, "ko": q}
    assert [i.name for i in ctx.pipeline_info.stt_models] == ["granite-speech", "qwen3-asr"]
    assert ctx.pipeline_info.stt_models[1].languages == ["ko"]


@pytest.mark.parametrize(("size", "fail", "batches"), [
    (3, False, [3, 3]),  # 7 chunks: 3 + 3 decoded ahead, the last one alone in its turn
    (8, False, [7]),
    (3, True, [3]),  # a failed batch halves the size: 1, so the rest go one by one
    (4, True, [4, 2]),
])
def test_granite_chunks_decoded_in_batches_give_what_one_at_a_time_gives(
        llms, monkeypatch, size, fail, batches):
    class Batched(FakeLlm):
        sizes: ClassVar[list[int]] = []

        def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
            dur = round(len(clip) / sr, 3)
            FakeLlm.calls.append((self.kind, dur, language))
            return M.LlmTranscript(f"Said {dur} seconds.", None, -0.1, 5)

        def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
            Batched.sizes.append(len(clips))
            if fail:
                raise RuntimeError("CUDA out of memory")
            return [self.transcribe(c, sr, language=x, keywords=keywords,
                                    max_new_tokens=max_new_tokens)
                    for c, x in zip(clips, languages, strict=True)]

    monkeypatch.setattr(M, "GraniteSpeech", Batched.loader("granite"))
    regions = [(0.0, 2.0), (4.0, 6.5), (9.0, 10.0), (12.0, 16.0), (18.0, 21.0), (23.0, 24.2),
               (26.0, 30.0)]
    outs = []
    for n in (1, size):
        FakeLlm.calls, Batched.sizes = [], []
        ctx = _ctx(regions, _windows([(t, t + 3, EN) for t in range(0, 30, 3)]))
        ctx.config.stt.max_chunk_sec = 5.0  # a chunk per region
        ctx.config.stt.llm_batch = n
        Stt()(ctx)
        outs.append(([(s.start_sec, s.end_sec, s.text, s.model) for s in ctx.stt_segments],
                     list(FakeLlm.calls), _codes(ctx)))
    assert outs[1] == outs[0]
    assert len(outs[0][1]) == 7 and Batched.sizes == batches


@pytest.mark.parametrize(("off_after", "batches"), [
    (None, [4, 3]),  # the graph decoder throughout: 4 chunks as the model asks, then the 3 left
    (1, [4]),  # it turned off in the first batch: the rest one at a time
])
def test_llm_batch_unset_decodes_as_many_together_as_the_model_asks(llms, monkeypatch, off_after, batches):
    """stt.llm_batch None (the default): the model's batch_ahead (with the graph decoder 12, without it 1), asked
    again before each batch; a model without batch_ahead (the fakes elsewhere) decodes one at a time."""
    class Batched(FakeLlm):
        sizes: ClassVar[list[int]] = []

        def batch_ahead(self):
            return 1 if off_after is not None and len(Batched.sizes) >= off_after else 4

        def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
            dur = round(len(clip) / sr, 3)
            FakeLlm.calls.append((self.kind, dur, language))
            return M.LlmTranscript(f"Said {dur} seconds.", None, -0.1, 5)

        def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
            Batched.sizes.append(len(clips))
            return [self.transcribe(c, sr, language=x, keywords=keywords, max_new_tokens=max_new_tokens)
                    for c, x in zip(clips, languages, strict=True)]

    monkeypatch.setattr(M, "GraniteSpeech", Batched.loader("granite"))
    regions = [(0.0, 2.0), (4.0, 6.5), (9.0, 10.0), (12.0, 16.0), (18.0, 21.0), (23.0, 24.2),
               (26.0, 30.0)]
    outs = []
    for n in (1, None):
        FakeLlm.calls, Batched.sizes = [], []
        ctx = _ctx(regions, _windows([(t, t + 3, EN) for t in range(0, 30, 3)]))
        ctx.config.stt.max_chunk_sec = 5.0  # a chunk per region
        ctx.config.stt.llm_batch = n
        Stt()(ctx)
        outs.append(([(s.start_sec, s.end_sec, s.text, s.model) for s in ctx.stt_segments],
                     list(FakeLlm.calls), _codes(ctx)))
    assert outs[1] == outs[0]
    assert len(outs[0][1]) == 7 and Batched.sizes == batches
    assert type(ctx.config.stt).model_fields["llm_batch"].default is None


def _translating_qwen(monkeypatch, llms):
    """Qwen3-ASR that names English for a clip with the short English piece in it and then
    translates the Korean (as it did on the Korean + English mix), Korean for the Korean
    alone, English for the English alone."""
    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        dur = round(len(clip) / sr, 3)
        llms.calls.append((self.kind, dur, language))
        if self.kind != "qwen":
            return M.LlmTranscript("Hello there.", None, -0.1)
        if dur > 7.0:
            return M.LlmTranscript("Madagascar is the largest continent.", "en", -0.1)
        if dur >= 5.0:
            return M.LlmTranscript("마다가스카르는 가장 큰 대륙이다.", "ko", -0.1)
        return M.LlmTranscript("If not, then when?", "en", -0.1)

    monkeypatch.setattr(llms, "transcribe", transcribe)


def test_a_chunk_written_in_a_language_its_evidence_lacks_is_split_at_borrowed_pieces(
        llms, monkeypatch):
    """Korean, then a piece too short to classify (it borrows the Korean's posterior), which
    is English: one Qwen3-ASR call names English for both and translates the Korean. The
    chunk is decoded again in two parts: the Korean comes out Korean, the piece English."""
    _translating_qwen(monkeypatch, llms)
    ctx = _ctx([(0.0, 6.0), (8.0, 8.8)], _windows([(0, 3, KO), (3, 6, KO)]))
    Stt()(ctx)
    assert llms.calls == [("qwen", 8.8, None), ("qwen", 6.0, None), ("qwen", 0.8, None)]
    assert [(s.start_sec, s.language, s.text) for s in ctx.stt_segments] == [
        (0.0, "ko", "마다가스카르는 가장 큰 대륙이다."), (8.0, "en", "If not, then when?")]
    split = [w for w in ctx.warnings if w.code == "STT_CHUNK_SPLIT"]
    assert len(split) == 1 and (split[0].start_sec, split[0].end_sec) == (0.0, 8.8)


def test_a_chunk_whose_evidence_is_all_its_own_is_not_split(llms, monkeypatch):
    """The same answer for Korean whose every piece the classifier heard itself: nothing to
    cut off, and the classifier can be the one that is wrong (it hears accented English as
    Dutch or Polish), so the model's language stands."""
    _translating_qwen(monkeypatch, llms)
    ctx = _ctx([(0.0, 6.0), (6.5, 9.0)], _windows([(0, 3, KO), (3, 6, KO), (6.5, 9.0, KO)]))
    Stt()(ctx)
    assert llms.calls == [("qwen", 9.0, None)]
    # one decoding; its text in segments split at the pause (the fake aligner's "largest"
    # runs 0.84 s into it and is pulled back to the speech, leaving a 1.2 s gap)
    assert {s.language for s in ctx.stt_segments} == {"en"}
    assert " ".join(s.text for s in ctx.stt_segments) == "Madagascar is the largest continent."
    assert "STT_CHUNK_SPLIT" not in _codes(ctx)


def test_a_model_that_names_no_language_is_never_split(llms, monkeypatch):
    """Granite reports no language: English with a borrowed piece is decoded once."""
    _translating_qwen(monkeypatch, llms)
    ctx = _ctx([(0.0, 6.0), (8.0, 8.8)], _windows([(0, 3, EN), (3, 6, EN)]))
    Stt()(ctx)
    assert llms.calls == [("granite", 8.8, None)]
    assert "STT_CHUNK_SPLIT" not in _codes(ctx)


def test_switch_too_short_for_the_language_summary_still_switches_model(llms, fake_whisper):  # noqa: F811
    """One 3 s Korean window is flicker for the reported segments (min_dwell 4 s) but its
    piece still goes to Qwen3-ASR. It lies in the English span, so Whisper's check runs on
    it (stt.span_language_share); Whisper hears Korean, so it keeps its route."""
    fake_whisper.detect, fake_whisper.probs = ("ko", 0.95), [("ko", 0.95), ("ja", 0.03)]
    ctx = _ctx([(0.0, 6.0), (7.0, 10.0), (11.0, 17.0)],
               _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (11, 14, EN), (14, 17, EN)]))
    Stt()(ctx)
    assert [(s.start_sec, s.language) for s in ctx.language.segments] == [(0.0, "en")]
    assert [k for k, _d, _l in llms.calls].count("qwen") == 1
    assert next(m for t, m in _models(ctx) if t == 7.0).startswith("qwen3-asr:")


def test_mixed_speech_goes_to_the_tier_covering_both_languages(llms):
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, {"ko": 0.55, "en": 0.44}),
                                       (3, 6, {"en": 0.7, "ko": 0.29})]))
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["qwen"]


def test_language_no_tier_has_goes_to_whisper(llms, fake_whisper):  # noqa: F811
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, {"sw": 0.95}), (3, 6, {"sw": 0.94})]))
    Stt()(ctx)
    assert llms.calls == []
    assert [c for m in fake_whisper.instances for c in m.calls] == [(6.0, "sw")]
    assert {s.model for s in ctx.stt_segments} == {"openai/whisper-large-v3"}


# English as VoxLingua107 sometimes hears it: a different stray language in every window
SCATTERED_EN = [(0, 3, {"en": 0.7, "cy": 0.25}), (3, 6, {"en": 0.75, "la": 0.2}),
                (6, 9, {"en": 0.7, "sw": 0.25})]


def test_geometric_pooling_damps_languages_one_window_gives():
    w = _windows(SCATTERED_EN)
    mean = stt_mod.piece_posterior(0.0, 9.0, w)
    geo = stt_mod.piece_posterior(0.0, 9.0, w, pooling="geometric")
    assert sum(v for k, v in mean.items() if k != "en") == pytest.approx(0.7 / 3)
    assert geo["en"] > 0.99 and sum(geo.values()) == pytest.approx(1.0)
    # one window: nothing to pool, the same as the mean
    assert stt_mod.piece_posterior(0.0, 3.0, w, pooling="geometric") == pytest.approx(
        {"en": 0.7 / 0.95, "cy": 0.25 / 0.95})
    # languages every window gives keep their share
    both = _windows([(0, 3, {"ko": 0.55, "en": 0.44}), (3, 6, {"en": 0.7, "ko": 0.29})])
    assert 0.3 < stt_mod.piece_posterior(0.0, 6.0, both, pooling="geometric")["ko"] < 0.5


@pytest.mark.parametrize(("pooling", "model"), [("mean", "whisper"), ("geometric", "granite")])
def test_scattered_english_reaches_granite_only_with_geometric_pooling(llms, fake_whisper,  # noqa: F811
                                                                         pooling, model):
    ctx = _ctx([(0.0, 9.0)], _windows(SCATTERED_EN))
    ctx.config.stt.window_pooling = pooling
    ctx.config.stt.whisper_route_check = False  # the classifier's posterior alone
    Stt()(ctx)
    got = {s.model for s in ctx.stt_segments}
    assert got == ({"openai/whisper-large-v3"} if model == "whisper"
                   else {"granite:ibm-granite/granite-speech-5.0-2b"})


def test_korean_between_english_still_switches_with_geometric_pooling(llms):
    regions = [(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)]
    ctx = _ctx(regions, _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO),
                                  (14, 17, EN), (17, 20, EN)]))
    ctx.config.stt.window_pooling = "geometric"
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["granite", "granite", "qwen"]


def test_file_prior_keeps_unknown_mass_and_favours_the_files_languages():
    prior = {"en": 0.9, "ko": 0.08, "cy": 0.02}
    out = stt_mod.with_prior({"en": 0.6, "cy": 0.3}, prior, 0.5)
    assert sum(out.values()) == pytest.approx(0.9)  # the unknown 0.1 stays unknown
    assert out["cy"] < 0.3 * 0.5 and out["en"] > 0.6
    assert stt_mod.with_prior({"en": 0.6, "cy": 0.3}, prior, 0.0) == pytest.approx(
        {"en": 0.6, "cy": 0.3})
    w = _windows([(0, 3, {"en": 1.0}), (3, 9, {"ko": 0.5, "en": 0.5})])
    assert stt_mod.file_posterior(w) == pytest.approx({"en": (3 + 6 * 0.5) / 9, "ko": 3 / 9})


def test_file_prior_sends_a_stray_guess_back_to_the_files_language(llms):
    """An English file: one piece that the classifier gives 30 % Welsh stays on Granite."""
    windows = [(t, t + 3, EN) for t in range(0, 30, 3)] + [(31, 34, {"en": 0.68, "cy": 0.3})]
    regions = [(0.0, 30.0), (31.0, 34.0)]
    for prior, want in ((0.0, {"granite", "whisper"}), (0.5, {"granite"})):
        ctx = _ctx(regions, _windows(windows))
        ctx.config.stt.file_language_prior = prior
        ctx.config.stt.whisper_route_check = False  # the classifier's posterior alone
        llms.calls.clear()
        Stt()(ctx)
        kinds = {"whisper" if s.model == "openai/whisper-large-v3" else s.model.split(":")[0]
                 for s in ctx.stt_segments}
        assert {"granite" if k == "granite" else k for k in kinds} == want, prior


def test_file_prior_keeps_a_korean_reply_in_an_english_file_on_qwen(llms):
    windows = [(t, t + 3, EN) for t in range(0, 30, 3)] + [(31, 34, KO)]
    ctx = _ctx([(0.0, 30.0), (31.0, 34.0)], _windows(windows))
    ctx.config.stt.file_language_prior = 0.5
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls].count("qwen") == 1


WELSH_HEARD = [(0, 3, {"en": 0.6, "cy": 0.38}), (3, 6, {"en": 0.55, "cy": 0.43})]


@pytest.mark.parametrize(
    ("heard", "check", "want"),
    [
        ([("en", 0.97), ("cy", 0.01)], True, "granite"),  # English the classifier took for Welsh
        ([("en", 0.97), ("cy", 0.01)], False, "whisper"),
        ([("cy", 0.8), ("en", 0.15)], True, "whisper"),  # Whisper hears Welsh too: stays
    ],
)
def test_whisper_second_opinion_reroutes_catch_all_chunks(llms, fake_whisper, heard, check,  # noqa: F811
                                                          want):
    fake_whisper.detect, fake_whisper.probs = heard[0], heard
    ctx = _ctx([(0.0, 6.0)], _windows(WELSH_HEARD))
    ctx.config.stt.whisper_route_check = check
    Stt()(ctx)
    models = {s.model for s in ctx.stt_segments}
    assert models == ({"granite:ibm-granite/granite-speech-5.0-2b"} if want == "granite"
                      else {"openai/whisper-large-v3"})
    detected = [d for m in fake_whisper.instances for d in m.detected]
    assert detected == ([6.0] if check else [])


def test_whisper_second_opinion_skips_chunks_a_tier_already_takes(llms, fake_whisper):  # noqa: F811
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0)], _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO)]))
    Stt()(ctx)
    assert fake_whisper.instances == []  # nothing for the catch-all: Whisper never loaded


def test_whisper_second_opinion_failure_keeps_the_route(llms, fake_whisper, monkeypatch):  # noqa: F811
    def broken(self, clip, sr):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(FakeWhisper, "detect_language", broken)
    ctx = _ctx([(0.0, 6.0)], _windows(WELSH_HEARD))
    Stt()(ctx)
    assert {s.model for s in ctx.stt_segments} == {"openai/whisper-large-v3"}


@pytest.mark.parametrize(
    ("logprobs", "want"),
    [
        ({"cy": -0.7, "en": -0.25}, "en"),  # Welsh-accented English: the English decoding
        ({"cy": -0.2, "en": -0.6}, "cy"),  # Welsh: its Welsh decoding (no translation)
    ],
)
def test_ambiguous_whisper_chunk_keeps_the_more_probable_language(llms, fake_whisper,  # noqa: F811
                                                                   logprobs, want):
    """Both detectors hear Welsh: the chunk stays on Whisper, is decoded as Welsh (what
    Whisper detects) and as English (the posterior's second language), and the decoding
    Whisper finds more probable is kept."""
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    fake_whisper.logprobs = logprobs
    ctx = _ctx([(0.0, 6.0)], _windows(WELSH_HEARD))
    ctx.config.stt.rescore_language_mass = 0.1
    Stt()(ctx)
    assert [lang for m in fake_whisper.instances for _, lang in m.calls] == [None, "en"]
    assert {s.language for s in ctx.stt_segments} == {want}
    assert ("STT_LANGUAGE_OVERRIDDEN" in [w.code for w in ctx.warnings]) == (want == "en")


def test_rescoring_also_tries_the_second_language_whisper_alone_hears(llms, fake_whisper):  # noqa: F811
    """The classifier is sure of Welsh, Whisper leans Welsh but gives English 24 %: their
    product leaves English under 3 %, Whisper's own detection still makes it worth a try."""
    welsh = [(0, 3, {"cy": 0.92, "en": 0.075}), (3, 6, {"cy": 0.93, "en": 0.065})]
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.68), [("cy", 0.68), ("en", 0.24)]
    fake_whisper.logprobs = {"cy": -0.31, "en": -0.09}
    ctx = _ctx([(0.0, 6.0)], _windows(welsh))
    ctx.config.stt.rescore_language_mass = 0.1
    Stt()(ctx)
    assert [lang for m in fake_whisper.instances for _, lang in m.calls] == ["cy", "en"]
    assert {s.language for s in ctx.stt_segments} == {"en"}


def test_rescoring_off_decodes_once(llms, fake_whisper):  # noqa: F811
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    fake_whisper.logprobs = {"cy": -0.7, "en": -0.25}
    ctx = _ctx([(0.0, 6.0)], _windows(WELSH_HEARD))
    Stt()(ctx)
    assert [lang for m in fake_whisper.instances for _, lang in m.calls] == [None]
    assert {s.language for s in ctx.stt_segments} == {"cy"}


def test_alternative_language_is_the_runner_up_whisper_can_decode():
    alt = stt_mod.alternative_language
    assert alt({"cy": 0.79, "en": 0.21}, "cy", 0.1) == "en"
    assert alt({"cy": 0.79, "en": 0.21}, "en", 0.1) == "cy"
    assert alt({"cy": 0.95, "en": 0.05}, "cy", 0.1) is None  # too little of it
    assert alt({"cy": 0.79, "en": 0.21}, "cy", 0.0) is None  # off
    assert alt(None, "cy", 0.1) is None
    assert alt({"en": 1.0}, "en", 0.1) is None
    assert alt({"sw": 0.6, "ceb": 0.4}, "sw", 0.1) is None  # no Whisper token for Cebuano


def test_combine_opinions_is_a_normalised_product():
    out = stt_mod.combine_opinions({"en": 0.6, "cy": 0.4}, {"en": 0.9, "cy": 0.1})
    assert out["en"] == pytest.approx(0.54 / 0.58) and out["cy"] == pytest.approx(0.04 / 0.58)
    assert stt_mod.combine_opinions({"en": 1.0}, {"ko": 1.0}) == pytest.approx({"en": 0.5, "ko": 0.5})


_POOL_SCRIPT = """
import types
from audioanalizer.pipeline.stages import stt as S
langs = ["en", "fr", "de", "es", "it", "pt", "nl", "pl", "cy", "ga", "ta", "ka", "gl", "ja", "ko", "zh"]
a = {k: (i * 7 % 11 + 1) / 97.0 for i, k in enumerate(langs)}
b = {k: (i * 5 % 13 + 1) / 89.0 for i, k in enumerate(reversed(langs))}
w = [types.SimpleNamespace(start_sec=t * 0.5, end_sec=t * 0.5 + 2.0,
                           posterior={k: ((i + t) % 9 + 1) / 45.0 for i, k in enumerate(langs)})
     for t in range(12)]
ends = [x.end_sec for x in w]
print(repr(S.combine_opinions(a, b)))
print(repr(S._geometric_pool(0.3, 5.7, w, ends, list(dict.fromkeys(langs)))))
"""


def test_language_pooling_does_not_depend_on_the_hash_seed():
    """combine_opinions and the geometric pool sum in a fixed language order, so two
    processes with different string hash seeds give the same floats."""
    import os
    import subprocess

    outs = []
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run([sys.executable, "-c", _POOL_SCRIPT], env=env, capture_output=True, text=True,
                             timeout=120, check=True)
        outs.append(run.stdout)
    assert outs[0] == outs[1] == outs[2]
    assert outs[0].startswith("{'en': ")


def test_tier_that_cannot_load_hands_its_speech_to_the_next_that_covers_it(llms):
    llms.fail = {"granite"}
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)],
               _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO), (14, 17, EN),
                         (17, 20, EN)]))
    Stt()(ctx)
    assert "BACKEND_FALLBACK" in _codes(ctx)
    assert [k for k, _d, _l in llms.calls] == ["qwen", "qwen", "qwen"]
    assert "STT_UNTRANSCRIBED" not in _codes(ctx)


def test_a_chunk_the_model_fails_on_goes_to_the_next_tier(llms, monkeypatch):
    """A CUDA out-of-memory error on one chunk costs that chunk one tier, not the run."""
    real = FakeLlm.transcribe

    def flaky(self, clip, sr, **kw):
        if self.kind == "granite" and len(FakeLlm.calls) == 1:
            FakeLlm.calls.append(("granite", round(len(clip) / sr, 3), None))
            raise RuntimeError("CUDA out of memory")
        return real(self, clip, sr, **kw)

    monkeypatch.setattr(FakeLlm, "transcribe", flaky)
    ctx = _ctx([(0.0, 6.0), (36.0, 40.0)], _windows([(0, 3, EN), (3, 6, EN), (36, 40, EN)]))
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["granite", "granite", "qwen"]
    fallback = [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(fallback) == 1 and "RuntimeError" in fallback[0].message
    assert fallback[0].start_sec == 36.0  # the chunk that failed, with its times
    assert {s.model.split(":")[0] for s in ctx.stt_segments} == {"granite", "qwen3-asr"}


def test_a_tier_model_is_freed_before_the_next_one_loads(llms, monkeypatch):
    """8 GB of VRAM holds one tier: nothing may keep Granite alive while Qwen3-ASR loads."""
    import gc
    import weakref

    alive: list[weakref.ref] = []
    seen_alive: list[list[str]] = []
    base = {kind: FakeLlm.loader(kind).load for kind in ("granite", "qwen")}

    def tracking(kind):
        def load(repo, **kw):
            gc.collect()
            seen_alive.append([r().kind for r in alive if r() is not None])
            model = base[kind](repo, **kw)
            alive.append(weakref.ref(model))
            return model

        return types.SimpleNamespace(load=load)

    monkeypatch.setattr(M, "GraniteSpeech", tracking("granite"))
    monkeypatch.setattr(M, "QwenAsr", tracking("qwen"))
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0)], _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO),
                                                    (10, 13, KO)]))
    Stt()(ctx)
    assert seen_alive == [[], []]  # Granite was gone when Qwen3-ASR loaded


def test_unclassified_short_piece_takes_its_speakers_language(llms):
    """B speaks Korean; B's 0.6 s reply between A's English goes to Qwen3-ASR, A's own
    0.6 s piece stays with Granite."""
    regions = [(0.0, 6.0), (6.5, 7.1), (8.0, 14.0), (15.0, 15.6), (16.0, 22.0)]
    windows = _windows([(0, 3, EN), (3, 6, EN), (8, 11, EN), (11, 14, EN),
                        (16, 19, KO), (19, 22, KO)])
    diar = [(0.0, 6.0, "A"), (6.5, 7.1, "B"), (8.0, 14.0, "A"), (15.0, 15.6, "A"),
            (16.0, 22.0, "B")]
    ctx = _ctx(regions, windows, diar=diar)
    plan = stt_mod.plan_chunks(
        ctx.speech_regions, ctx.language.segments, ctx.audio, SR, 30.0,
        windows=windows, routes=resolve_routes(ctx.config.stt), diar=ctx.diar_segments,
    )
    kinds = [(c.start_sec, c.route.kind) for c in plan]
    assert kinds == [(0.0, "granite"), (6.5, "qwen"), (8.0, "granite"), (16.0, "qwen")]
    assert plan[2].pieces == [(8.0, 14.0), (15.0, 15.6)]  # A's short piece joins A's English


def test_no_language_evidence_uses_whisper_detection_to_route(llms, fake_whisper):  # noqa: F811
    fake_whisper.detect = ("ko", 0.95)
    fake_whisper.probs = [("ko", 0.95), ("ja", 0.04)]
    ctx = _ctx([(0.0, 6.0)], [])
    ctx.language = None
    ctx.extras["language_from_stt"] = True
    Stt()(ctx)
    (whisper,) = fake_whisper.instances  # the detection prepass, then unloaded
    assert whisper.detected == [6.0] and whisper.calls == []
    assert [k for k, _d, _l in llms.calls] == ["qwen"]
    assert ctx.language.primary == "ko"
    assert ctx.pipeline_info.language_id.model == "openai/whisper-large-v3"


class AheadWhisper(FakeWhisper):
    """FakeWhisper told the clip detection asks next (stt_models.Whisper.detects_ahead)."""

    detects_ahead = True

    def __init__(self, *args):
        super().__init__(*args)
        self.asked: list[np.ndarray] = []
        self.ahead: list[np.ndarray | None] = []

    def detect_language(self, clip, sr, *, ahead=None):
        self.asked.append(np.array(clip))
        self.ahead.append(None if ahead is None else np.array(ahead))
        return super().detect_language(clip, sr)


def test_detection_tells_a_model_that_takes_it_the_clip_it_asks_next(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", AheadWhisper)
    ctx = _ctx([(0.0, 25.0), (26.0, 50.0), (51.0, 75.0)], [], duration=80.0)
    ctx.language = None
    ctx.extras["language_from_stt"] = True
    Stt()(ctx)
    whisper = fake_whisper.instances[0]
    assert len(whisper.asked) == 3
    for k in range(2):
        assert np.array_equal(whisper.ahead[k], whisper.asked[k + 1])
    assert whisper.ahead[2] is None  # the last one asked


class BatchWhisper(FakeWhisper):
    """FakeWhisper that also detects several clips at once (stt_models.Whisper.detect_languages; stt.detect_batch,
    stt.detect_sdpa set at load). A group of a size in `fail_sizes` raises, as CUDA running out of memory would."""

    fail_sizes: ClassVar[set[int]] = set()

    def __init__(self, *args):
        super().__init__(*args)
        self.groups: list[list[float]] = []
        self.aheads: list[list[float] | None] = []
        self.single = 0

    def detect_language(self, clip, sr, *, ahead=None):
        self.single += 1
        return super().detect_language(clip, sr)

    def detect_languages(self, clips, sr, *, ahead=None):
        self.groups.append([round(len(c) / sr, 3) for c in clips])
        self.aheads.append(None if ahead is None else [round(len(c) / sr, 3) for c in ahead])
        if len(clips) in self.fail_sizes:
            raise RuntimeError("CUDA out of memory")
        return [FakeWhisper.detect_language(self, c, sr) for c in clips]


# five chunks without language evidence, 25 / 22 / 23 / 20 / 26 s (none merges with the next under 30 s)
_FIVE = [(0.0, 25.0), (26.0, 48.0), (49.0, 72.0), (73.0, 93.0), (94.0, 120.0)]


def _five(batch: int, sdpa: bool):
    ctx = _ctx(_FIVE, [], duration=125.0)
    ctx.language = None
    ctx.extras["language_from_stt"] = True
    ctx.config.stt.detect_batch, ctx.config.stt.detect_sdpa = batch, sdpa
    return ctx


def test_detection_hands_detect_languages_its_clips_in_groups_the_next_group_ahead(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", BatchWhisper)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", set())
    ctx = _five(2, True)
    Stt()(ctx)
    whisper = fake_whisper.instances[0]
    assert (whisper.detect_batch, whisper.detect_sdpa) == (2, True)  # set at load from the config
    assert whisper.groups == [[25.0, 22.0], [23.0, 20.0], [26.0]]
    assert whisper.aheads == [[23.0, 20.0], [26.0], None]
    assert whisper.single == 0 and whisper.detected == [25.0, 22.0, 23.0, 20.0, 26.0]
    assert [k for k, _d, _l in llms.calls] == ["granite"] * 5  # every chunk routed by its detection
    assert ctx.language.primary == "en"


def test_a_detection_group_that_fails_is_detected_clip_by_clip(llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", BatchWhisper)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", {2})
    Stt()(_five(2, True))
    whisper = fake_whisper.instances[0]
    assert whisper.groups == [[25.0, 22.0], [25.0], [22.0], [23.0, 20.0], [23.0], [20.0], [26.0]]
    assert whisper.aheads == [[23.0, 20.0], None, None, [26.0], None, None, None]
    assert whisper.detected == [25.0, 22.0, 23.0, 20.0, 26.0]


def test_a_clip_whose_detection_fails_alone_too_has_none(llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", BatchWhisper)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", {1, 2})
    ctx = _five(2, True)
    Stt()(ctx)  # the stage goes on: those chunks keep no evidence, as when detect_language raised
    whisper = fake_whisper.instances[0]
    assert whisper.detected == []
    assert whisper.groups == [[25.0, 22.0], [25.0], [22.0], [23.0, 20.0], [23.0], [20.0], [26.0], [26.0]]


@pytest.mark.parametrize(("batch", "sdpa", "groups"), [
    (1, False, []),  # as before: detect_language one clip at a time
    (1, True, [[25.0], [22.0], [23.0], [20.0], [26.0]]),  # one at a time, in sdpa
])
def test_detection_in_ones_takes_detect_languages_only_for_sdpa(
        llms, fake_whisper, monkeypatch, batch, sdpa, groups):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", BatchWhisper)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", set())
    Stt()(_five(batch, sdpa))
    whisper = fake_whisper.instances[0]
    assert whisper.groups == groups
    assert whisper.single == (0 if groups else 5)
    assert whisper.detected == [25.0, 22.0, 23.0, 20.0, 26.0]


def test_detection_in_fours_in_sdpa_is_the_default():
    from audioanalizer.config import SttConfig

    assert (SttConfig().detect_batch, SttConfig().detect_sdpa) == (4, True)


def test_per_language_whisper_model_comes_before_the_tiers(llms, fake_whisper):  # noqa: F811
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0)],
               _windows([(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO)]))
    ctx.config.stt.per_language_models = {"ko": "org/whisper-ko"}
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["granite"]
    assert [(m.repo, m.calls) for m in fake_whisper.instances] == [
        ("org/whisper-ko", [(6.0, "ko")])]  # Whisper routes force the language


def test_force_language_tier_option_passes_the_language(llms):
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, KO), (3, 6, KO)]))
    ctx.config.stt.tiers = [SttTier(backend="qwen3-asr", force_language=True)]
    Stt()(ctx)
    assert llms.calls == [("qwen", 6.0, "ko")]


# -------------------------------------------------------------- alignment


def test_speech_llm_text_gets_word_timings_and_sentence_segments(llms):
    llms.reply["granite"] = ("Hello there. How are you?", None)
    ctx = _ctx([(0.0, 8.0)], _windows([(0, 4, EN), (4, 8, EN)]))
    Stt()(ctx)
    assert [s.text for s in ctx.stt_segments] == ["Hello there.", "How are you?"]
    words = [w for s in ctx.stt_segments for w in s.words]
    assert [w.text for w in words] == ["Hello", "there.", "How", "are", "you?"]
    assert all(w.confidence is None for w in words)
    assert all(s.avg_logprob == -0.1 for s in ctx.stt_segments)
    assert FakeAligner.hints == ["en"]


IDN = {"id": 0.97, "ms": 0.02}


@pytest.mark.parametrize("fail", [False, True])
def test_the_aligner_is_not_loaded_for_text_only_in_languages_it_lacks(llms, fail):
    """Indonesian speech-LLM text: nothing the aligner could time, so it is not loaded;
    the text, its timings and the warning are what they were with it loaded. (Dutch, the
    language here until 2026-11-21, is on the Whisper tier now.)"""
    FakeAligner.fail = fail
    llms.reply["qwen"] = ("Halo semuanya, selamat pagi.", "id")
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, IDN), (3, 6, IDN)]))
    Stt()(ctx)
    assert FakeAligner.loads == 0 and FakeAligner.hints == []
    assert [(s.text, s.language, s.words) for s in ctx.stt_segments] == [
        ("Halo semuanya, selamat pagi.", "id", [])]
    (msg,) = [w.message for w in ctx.warnings if w.code == "STT_NO_WORD_TIMINGS"]
    assert "does not cover or could not align them" in msg


def test_the_aligner_is_loaded_once_a_segment_is_in_a_language_it_covers(llms):
    llms.reply["granite"] = ("Hello there. How are you?", None)
    ctx = _ctx([(0.0, 8.0)], _windows([(0, 4, EN), (4, 8, EN)]))
    Stt()(ctx)
    assert FakeAligner.loads == 1 and FakeAligner.hints == ["en"]


def test_no_aligner_keeps_text_whole_and_warns(llms):
    FakeAligner.fail = True
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, EN), (3, 6, EN)]))
    Stt()(ctx)
    assert "STT_NO_WORD_TIMINGS" in _codes(ctx)
    assert [(s.text, s.words) for s in ctx.stt_segments] == [("Hello there, friends.", [])]


def test_raw_tokens_rebuild_the_text_exactly():
    for text, items in [
        ("Hello, world.", ["Hello", "world"]),
        ("안녕하세요, 여러분. 반갑습니다!", ["안녕하세요", "여러분", "반갑습니다"]),
        ("你好，世界。", ["你", "好", "世", "界"]),
    ]:
        ws = M.words_from_alignment(
            text, [{"text": t, "start_time": i, "end_time": i + 0.5} for i, t in enumerate(items)],
            10.0,
        )
        assert "".join(w.raw for w in ws) == text
        assert ws[0].start_sec == 10.0
    ws = M.words_from_alignment("Hello, world.", [{"text": "Hello", "start_time": 0,
                                                    "end_time": 1}, {"text": "world",
                                                    "start_time": 1, "end_time": 2}], 0.0)
    assert [w.text for w in ws] == ["Hello,", "world."]


def test_words_with_inner_punctuation_are_found_without_it():
    """The processor drops punctuation inside a word: "3.5%" comes back as "35". Before,
    such a word was not found and its text was glued onto the word before it."""
    text = "Growth fell from 12% to 3.5%. The U.S. state-of-the-art e-mail costs $4,000 at 9:30."
    items = ["Growth", "fell", "from", "12", "to", "35", "The", "US", "stateoftheart",
             "email", "costs", "4000", "at", "930"]
    ws = M.words_from_alignment(
        text, [{"text": t, "start_time": i, "end_time": i + 0.5} for i, t in enumerate(items)],
        0.0,
    )
    assert [w.text for w in ws] == [
        "Growth", "fell", "from", "12%", "to", "3.5%.", "The", "U.S.", "state-of-the-art",
        "e-mail", "costs", "$4,000", "at", "9:30."]
    assert [w.start_sec for w in ws] == list(range(len(items)))
    assert "".join(w.raw for w in ws) == text
    # the earliest match wins: "12" is the "1/2" right here, not the "12" further on
    ws = M.words_from_alignment("1/2 of 12", [{"text": t, "start_time": i, "end_time": i}
                                              for i, t in enumerate(["12", "of", "12"])], 0.0)
    assert [w.text for w in ws] == ["1/2", "of", "12"]


def _aligned(text: str, times: list[tuple[float, float]]) -> list:
    items = [{"text": w.strip(".,?!"), "start_time": s, "end_time": e}
             for w, (s, e) in zip(text.split(), times)]
    return M.words_from_alignment(text, items, 0.0)


def test_timed_segment_splits_at_sentence_ends_and_long_gaps():
    text = "Go now. Then wait"
    seg = SttSegment(0.0, 10.0, text, "en", None, None)
    ws = _aligned(text, [(0.0, 0.4), (0.5, 0.9), (1.0, 1.4), (3.0, 3.4)])  # 1.6 s gap
    assert [s.text for s in split_timed_segment(seg, ws)] == ["Go now.", "Then", "wait"]


def test_timed_segment_is_not_split_after_an_abbreviation():
    text = "I met Dr. Smith in the U.S. last year. It was fun."
    seg = SttSegment(0.0, 10.0, text, "en", None, None)
    ws = _aligned(text, [(0.4 * i, 0.4 * i + 0.3) for i in range(len(text.split()))])
    assert [s.text for s in split_timed_segment(seg, ws)] == [
        "I met Dr. Smith in the U.S. last year.", "It was fun."]


def test_korean_is_aligned_without_soynlp(monkeypatch):
    """The aligner's 'Korean' word splitter imports soynlp (LGPL / GPL): never asked for."""
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "f32"
    torch.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    seen = {}

    class Inputs(dict):
        def to(self, *a):
            return self

    class Processor:
        def prepare_forced_aligner_inputs(self, audio, transcript, language):
            seen["language"] = language
            return Inputs(input_ids=[[1]]), [transcript.split()]

        def decode_forced_alignment(self, **kw):
            return [[{"text": w, "start_time": 0.0, "end_time": 0.1} for w in kw["word_lists"][0]]]

    class Model:
        device, dtype = "cpu", "f32"
        config = types.SimpleNamespace(timestamp_token_id=7)

        def __call__(self, **kw):
            seen["use_cache"] = kw.get("use_cache")
            return types.SimpleNamespace(logits=None)

    aligner = M.QwenAligner(Processor(), Model(), "cpu")
    out = aligner.align(np.zeros(SR, np.float32), SR, "안녕하세요 여러분", "ko")
    assert seen["language"] is None
    assert seen["use_cache"] is False  # a single pass: no key/value cache made
    assert [o["text"] for o in out] == ["안녕하세요", "여러분"]


def _split_like_the_processor(text: str) -> list[str]:
    """Qwen3ASRProcessor.split_words_for_alignment with language=None (transformers):
    each CJK ideograph alone, other letters / digits / apostrophes buffered up to the next
    whitespace, everything else dropped without ending the buffer."""
    def cjk(ch):
        cp = ord(ch)
        return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF

    tokens, buf = [], []
    for ch in text.strip():
        if cjk(ch):
            tokens += ["".join(buf)] if buf else []
            buf = []
            tokens.append(ch)
        elif ch.isspace():
            tokens += ["".join(buf)] if buf else []
            buf = []
        elif ch == "'" or unicodedata.category(ch)[0] in "LN":
            buf.append(ch)
    return tokens + (["".join(buf)] if buf else [])


def _fake_aligner(monkeypatch, seen: dict) -> M.QwenAligner:
    """The real QwenAligner over a processor that splits like transformers' and times its
    k-th piece at k * 0.1 s .. k * 0.1 + 0.08 s."""
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "f32"
    torch.inference_mode = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Inputs(dict):
        def to(self, *a):
            return self

    class Processor:
        def prepare_forced_aligner_inputs(self, audio, transcript, language):
            seen.update(transcript=transcript, language=language)
            return Inputs(input_ids=[[1]]), [_split_like_the_processor(transcript)]

        def decode_forced_alignment(self, **kw):
            return [[{"text": w, "start_time": k * 0.1, "end_time": k * 0.1 + 0.08}
                     for k, w in enumerate(kw["word_lists"][0])]]

    class Model:
        device, dtype = "cpu", "f32"
        config = types.SimpleNamespace(timestamp_token_id=7)

        def __call__(self, **kw):
            return types.SimpleNamespace(logits=None)

    return M.QwenAligner(Processor(), Model(), "cpu")


def test_japanese_is_aligned_without_nagisa_over_fugashi_words(monkeypatch):
    """The aligner's 'Japanese' splitter imports nagisa (BCCWJ-trained model): never asked
    for. The project's own words go in space-separated and come back merged per word."""
    from audioanalizer.text import tokenize as tk

    monkeypatch.setitem(sys.modules, "nagisa", None)  # importing it would fail loudly
    monkeypatch.setattr(tk, "tokenize", lambda text, lang=None, **kw: (
        ["今日", "は", "晴れ", "です"] if lang == "ja" else text.split()))
    seen: dict = {}
    text = "今日は晴れです。"
    out = _fake_aligner(monkeypatch, seen).align(np.zeros(SR, np.float32), SR, text, "ja")
    assert seen == {"transcript": "今日 は 晴れ です", "language": None}
    # the processor's pieces: 今 日 は 晴 れ です (kanji alone, kana runs whole)
    assert [(o["text"], o["start_time"], o["end_time"]) for o in out] == [
        ("今日", 0.0, pytest.approx(0.18)), ("は", 0.2, pytest.approx(0.28)),
        ("晴れ", pytest.approx(0.3), pytest.approx(0.48)), ("です", 0.5, pytest.approx(0.58))]
    words = M.words_from_alignment(text, out, 0.0)
    assert [w.raw for w in words] == ["今日", "は", "晴れ", "です。"]  # rebuilds the text


def test_japanese_without_fugashi_is_aligned_per_character(monkeypatch):
    from audioanalizer.text import tokenize as tk

    monkeypatch.setattr(tk, "segmenter_available", lambda lang: False)
    real = tk.tokenize
    monkeypatch.setattr(tk, "tokenize", lambda text, lang=None, **kw: real(
        text, lang, use_segmenter=False))
    seen: dict = {}
    text = "です。そしてGPUが"
    out = _fake_aligner(monkeypatch, seen).align(np.zeros(SR, np.float32), SR, text, "ja")
    assert seen["language"] is None
    # per character (Latin runs whole): the kana are never glued across the dropped "。"
    assert seen["transcript"] == "で す そ し て GPU が"
    assert [o["text"] for o in out] == ["で", "す", "そ", "し", "て", "GPU", "が"]
    assert "".join(w.raw for w in M.words_from_alignment(text, out, 0.0)) == text


def test_merge_into_units_regroups_pieces_and_skips_strays():
    units = ["東京都", "に", "Wi-Fi", "行く"]
    items = [{"text": t, "start_time": i, "end_time": i + 0.5}
             for i, t in enumerate(["東", "京", "都", "WiFi", "X", "行く"])]
    out = M.merge_into_units(units, items)
    assert [(o["text"], o["start_time"], o["end_time"]) for o in out] == [
        ("東京都", 0, 2.5), ("Wi-Fi", 3, 3.5), ("行く", 5, 5.5)]  # "に" got no piece
    assert M.merge_into_units(["a"], []) == []


# ------------------------------------------------------------ small pieces


def test_granite_prompt_forces_language_and_lists_keywords():
    p = M.GraniteSpeech.prompt("fr", ["Watsonx", "Kim Insoo"])
    assert p.startswith("<|audio|>The speech is in French. Transcribe it exactly; do not "
                        "translate. ")
    assert p.endswith(" Keywords: Watsonx, Kim Insoo")
    assert M.GraniteSpeech.prompt(None, []) == (
        "<|audio|>transcribe the speech with proper punctuation and capitalization."
    )


def test_qwen_language_names_map_to_canonical_codes():
    assert M.qwen_language_code("Korean") == "ko"
    assert M.qwen_language_code("Korean,English") == "ko"
    assert M.qwen_language_code("Filipino") == "tl"
    assert M.qwen_language_code("Klingon") is None
    assert "tl" in M.QWEN3_ASR_LANGUAGES


def test_lid_window_keeps_the_full_posterior():
    class Row:
        def __init__(self, v):
            self.v = np.asarray(v)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.v

    labels = ["en", "ko", "ja"]
    logp = np.log([0.7, 0.25, 0.05])
    post = _posterior([Row(logp)], labels, "en", 0.7)
    assert post == pytest.approx({"en": 0.7, "ko": 0.25, "ja": 0.05})
    assert _posterior(None, None, "en", 0.7) == {"en": 0.7}


@pytest.mark.parametrize("reply", ["and then we " * 30, "short but endless"])
def test_a_looping_llm_transcript_goes_to_the_next_tier(llms, monkeypatch, reply):
    """A speech LLM stuck in a loop (repeating text, or running into the token limit)
    must not become the transcript: the chunk is decoded again by the next tier."""
    real = FakeLlm.transcribe

    def looping(self, clip, sr, *, language, keywords, max_new_tokens):
        if self.kind == "granite":
            FakeLlm.calls.append(("granite", round(len(clip) / sr, 3), language))
            n = max_new_tokens if reply == "short but endless" else 120
            return M.LlmTranscript(reply, None, -0.05, n)
        return real(self, clip, sr, language=language, keywords=keywords,
                    max_new_tokens=max_new_tokens)

    monkeypatch.setattr(FakeLlm, "transcribe", looping)
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, EN), (3, 6, EN)]))
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["granite", "qwen"]
    fallback = [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(fallback) == 1
    assert ("repeats itself" in fallback[0].message) or ("token limit" in fallback[0].message)
    assert "SuspectTranscript" not in fallback[0].message
    assert all("and then we and then" not in s.text for s in ctx.stt_segments)
    assert {s.model.split(":")[0] for s in ctx.stt_segments} == {"qwen3-asr"}


_SAID = "The museum opens at nine in the morning and closes at five in the evening. "


@pytest.mark.parametrize(("granite", "qwen", "whisper", "kept"), [
    # speech said three times, by every model: the least repetitive output is kept
    (_SAID * 3, "The museum opens at nine in the morning and closes at five. " * 3, _SAID * 3,
     "qwen3-asr"),
    # a decoding loop in every model's output (or the token limit) is still dropped
    ("and then we " * 30, "and then we " * 30, " thank you." * 40, None),
])
def test_speech_every_model_hears_repeated_is_kept_but_not_a_loop(
        llms, fake_whisper, monkeypatch, granite, qwen, whisper, kept):  # noqa: F811
    """FLEURS has sentences read twice in one recording; every model's transcript of them
    compresses past WHISPER_MAX_COMPRESSION. That chunk must not be left untranscribed."""
    llms.reply = {"granite": (granite.strip(), None), "qwen": (qwen.strip(), "en")}
    real = FakeWhisper.transcribe

    def repeating(self, clip, sr, **kw):
        out = real(self, clip, sr, **kw)
        out.text, out.words = whisper, []
        return out

    monkeypatch.setattr(FakeWhisper, "transcribe", repeating)
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, EN), (3, 6, EN)]))
    Stt()(ctx)
    assert [k for k, _d, _l in llms.calls] == ["granite", "qwen"]
    if kept is None:
        assert ctx.stt_segments == []
        assert "STT_SKIPPED" in _codes(ctx)  # its only chunk: no transcript at all
        return
    assert "STT_UNTRANSCRIBED" not in _codes(ctx)
    assert {s.model.split(":")[0] for s in ctx.stt_segments} == {kept}
    assert " ".join(s.text for s in ctx.stt_segments).count("museum") == 3
    note = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"][-1]
    assert f"kept {kept}" in note and "repeats itself" in note


def test_a_rejected_output_does_not_keep_its_model_loaded(llms, monkeypatch):
    """The output Granite gave and the router set aside (it repeats itself) is kept for
    later, but not the model: with Granite released, Qwen3-ASR must not load next to it on
    a 6 GB GPU (the exception's traceback held the frame that held Granite)."""
    real = FakeLlm.transcribe
    granite: list[weakref.ref] = []
    alive: list[bool] = []

    def watch(self, clip, sr, *, language, keywords, max_new_tokens):
        if self.kind == "granite":
            granite.append(weakref.ref(self))
            return M.LlmTranscript("and then we " * 30, None, -0.05, 120)
        gc.collect()
        alive.append(granite[0]() is not None)
        return real(self, clip, sr, language=language, keywords=keywords,
                    max_new_tokens=max_new_tokens)

    monkeypatch.setattr(FakeLlm, "transcribe", watch)
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, EN), (3, 6, EN)]))
    Stt()(ctx)
    assert alive == [False]


def test_transcript_problem_spares_natural_text():
    natural = {
        "en": "So the results from this quarter, briefly: revenue went up about fifteen "
              "percent over last year, and costs stayed roughly flat. The problem now is "
              "that new customer acquisition is slower than we expected.",
        "ko": "네 그래서 저희가 이번 분기에 진행했던 프로젝트 결과를 간단하게 말씀드리면요 "
              "일단 매출은 작년 대비 한 십오 퍼센트 정도 올랐고 비용은 거의 비슷한 수준으로 "
              "유지가 됐습니다 근데 이제 문제는 신규 고객 유입이 생각보다 좀 더디다는 거예요",
        "ja": "それでは今四半期のプロジェクトの結果を簡単にご報告しますと、売上は前年比で約十五"
              "パーセント増加し、コストはほぼ同じ水準を維持しました。",
    }
    for text in natural.values():
        assert M.transcript_problem(text, 80, 448) is None
    assert M.transcript_problem("네 " * 60) is not None
    assert M.transcript_problem("fine", 448, 448) is not None



def test_a_few_whisper_detections_do_not_replace_the_language_guess():
    """Review C7: language ID found Korean but trusted no window; only a music intro went
    to Whisper's detection, which said English. That must not make the file English;
    detections over most of the speech do decide."""
    low_ko = {"ko": 0.6, "ja": 0.3}
    for detected_sec, want in ((4.0, "ko"), (20.0, "en")):
        ctx = _ctx([(0.0, 4.0), (10.0, 30.0)], _windows([(10, 20, low_ko), (20, 30, low_ko)]))
        assert ctx.language.primary == "ko" and not ctx.language.segments
        state = stt_mod._Pass()
        state.detections = [(0.0, detected_sec, "en", 0.95)]
        Stt._fill_language(ctx, state)
        assert ctx.language.primary == want


# ------------------------------------------------- sparse speech-LLM chunks


def _rate_llm(monkeypatch, sparse: dict[float, int], repeat: frozenset[float] = frozenset()):
    """Speech LLMs writing 2.5 words per second of clip, except `sparse` clip lengths ->
    words, and `repeat` clip lengths: one word over and over (a decoding loop)."""
    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        dur = round(len(clip) / sr, 3)
        FakeLlm.calls.append((self.kind, dur, language))
        if any(abs(dur - d) < 0.01 for d in repeat):
            return M.LlmTranscript("la " * 60, "en", -0.1)
        n = next((k for d, k in sparse.items() if abs(dur - d) < 0.01), round(2.5 * dur))
        return M.LlmTranscript(" ".join(f"w{i}" for i in range(n)) + ".", "en", -0.1)

    monkeypatch.setattr(FakeLlm, "transcribe", transcribe)


# five 20 s chunks set the rate; the sixth, 22 s in two pieces (a sentence read twice, one
# reading after the other), is written once
_READ_TWICE = [(21.0 * k, 21.0 * k + 20.0) for k in range(5)] + [(105.0, 115.0), (116.0, 127.0)]


def _read_twice_ctx() -> Context:
    ctx = _ctx(_READ_TWICE, _windows([(0.0, 130.0, EN)]), duration=130.0)
    ctx.config.stt.sparse_redecode_ratio = 0.75
    return ctx


def _granite_calls(kind="granite") -> list[float]:
    return [d for k, d, _ in FakeLlm.calls if k == kind]


def _words(ctx, start, end) -> int:
    return sum(len(s.text.split()) for s in ctx.stt_segments if start <= s.start_sec < end)


def test_a_speech_llm_chunk_written_once_for_speech_said_twice_is_decoded_in_parts(
        llms, monkeypatch):
    _rate_llm(monkeypatch, {22.0: 26})  # one reading of 26 words for 21 s of speech
    ctx = _read_twice_ctx()
    Stt()(ctx)
    (warn,) = [w for w in ctx.warnings if w.code == "STT_SPARSE_REDECODED"]
    assert (warn.start_sec, warn.end_sec) == (105.0, 127.0)
    assert "granite" in warn.message and "26 words for 21.0 s of speech" in warn.message
    assert "its 'en' chunks" in warn.message and "2 parts: 53 words" in warn.message
    assert _granite_calls()[-2:] == [10.0, 11.0]  # the same model, the parts between pieces
    assert _words(ctx, 105.0, 127.0) == 25 + 28
    assert _words(ctx, 0.0, 100.0) == 5 * 50


@pytest.mark.parametrize("fail", [False, True])
def test_a_batching_llm_decodes_the_parts_together_and_gives_what_one_at_a_time_gives(
        llms, monkeypatch, fail):
    """The parts of a chunk decoded again go through transcribe_many where the route batches
    its chunks (opt-stt-phases: Granite's six parts one at a time took 3.5 s of the quick
    meeting); a batch that fails leaves them one at a time."""
    _rate_llm(monkeypatch, {22.0: 26})
    sizes: list[list[float]] = []

    def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
        sizes.append([round(len(c) / sr, 3) for c in clips])
        if fail and len(clips) == 2:
            raise RuntimeError("CUDA out of memory")
        return [self.transcribe(c, sr, language=x, keywords=keywords,
                                max_new_tokens=max_new_tokens)
                for c, x in zip(clips, languages, strict=True)]

    outs = []
    for batched in (False, True):
        FakeLlm.calls, sizes[:] = [], []
        if batched:
            monkeypatch.setattr(FakeLlm, "transcribe_many", transcribe_many, raising=False)
        ctx = _read_twice_ctx()
        ctx.config.stt.llm_batch = 12 if batched else None
        Stt()(ctx)
        outs.append(([(s.start_sec, s.end_sec, s.text, s.model) for s in ctx.stt_segments],
                     _codes(ctx), sorted(_granite_calls())))
    assert outs[1] == outs[0]
    assert "STT_SPARSE_REDECODED" in outs[0][1]
    assert [10.0, 11.0] in sizes  # the two parts, together


def test_speech_llm_chunks_keep_their_one_decoding_with_the_llm_check_off(llms, monkeypatch):
    _rate_llm(monkeypatch, {22.0: 26})
    ctx = _read_twice_ctx()
    ctx.config.stt.sparse_redecode_llm = False
    Stt()(ctx)
    assert "STT_SPARSE_REDECODED" not in [w.code for w in ctx.warnings]
    assert len(_granite_calls()) == 6
    assert _words(ctx, 105.0, 127.0) == 26


def test_the_catch_all_holds_its_few_chunks_against_the_rates_of_the_others(
        llms, monkeypatch):
    """Both speech LLMs wrote the two readings (their output compresses like a loop), and
    the chunk went to Whisper, which wrote one: its only English chunk, held against
    Granite's five."""
    from tests.test_stt import _rate_whisper

    _rate_llm(monkeypatch, {}, repeat=frozenset({22.0}))
    _rate_whisper(monkeypatch, {22.0: 26})
    ctx = _read_twice_ctx()
    Stt()(ctx)
    (warn,) = [w for w in ctx.warnings if w.code == "STT_SPARSE_REDECODED"]
    assert "whisper" in warn.message and "the file's 'en' chunks" in warn.message
    assert [round(d, 1) for d, _ in _all_whisper_calls()][-2:] == [10.0, 11.0]
    assert _words(ctx, 105.0, 127.0) == 25 + 28
    # without the LLM check the catch-all has no rate of its own to go by
    FakeLlm.calls = []
    ctx = _read_twice_ctx()
    ctx.config.stt.sparse_redecode_llm = False
    Stt()(ctx)
    assert "STT_SPARSE_REDECODED" not in [w.code for w in ctx.warnings]
    assert _words(ctx, 105.0, 127.0) == 26


def _all_whisper_calls():
    return [c for m in FakeWhisper.instances for c in m.calls]


# ------------------------------------------------------- detection's encodings


class KeepingWhisper(FakeWhisper):
    """FakeWhisper with stt_models.Whisper's kept_encoding / seed_encoding: the samples of the
    last clip detection encoded stand for its encoding."""

    def __init__(self, *args):
        super().__init__(*args)
        self.last: np.ndarray | None = None
        self.seeded: list[np.ndarray] = []
        self.decoded: list[np.ndarray] = []

    def detect_language(self, clip, sr):
        self.last = np.array(clip)
        return super().detect_language(clip, sr)

    def transcribe(self, clip, sr, **kw):
        self.decoded.append(np.array(clip))
        return super().transcribe(clip, sr, **kw)

    def kept_encoding(self):
        return None if self.last is None else ("encoding", self.last)

    def seed_encoding(self, kept):
        self.seeded.append(kept[1])


def _welsh_then_korean(monkeypatch, fake_whisper):  # noqa: F811
    monkeypatch.setattr(M, "Whisper", KeepingWhisper)
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    # Welsh both detectors hear (the catch-all Whisper), Korean (Qwen3-ASR) after it
    return _ctx([(0.0, 6.0), (7.0, 13.0)], _windows(WELSH_HEARD + [(7, 10, KO), (10, 13, KO)]))


def test_detections_encoding_reaches_the_catch_all_whisper_loaded_again(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """Whisper's detection is released before Qwen3-ASR loads; the catch-all Whisper loaded
    again after it starts the chunk detection encoded from that encoding (the same samples)."""
    ctx = _welsh_then_korean(monkeypatch, fake_whisper)
    Stt()(ctx)
    detector, decoder = fake_whisper.instances
    assert detector.detected == [6.0] and llms.loads == ["qwen"]
    assert len(decoder.seeded) == 1 and np.array_equal(decoder.seeded[0], detector.last)
    assert np.array_equal(decoder.decoded[0], decoder.seeded[0])
    assert {s.model for s in ctx.stt_segments if s.start_sec < 6.0} == {"openai/whisper-large-v3"}


def test_no_encoding_is_kept_past_the_limit(llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(stt_mod, "_KEPT_ENCODINGS", 0)
    ctx = _welsh_then_korean(monkeypatch, fake_whisper)
    Stt()(ctx)
    _detector, decoder = fake_whisper.instances
    assert decoder.seeded == [] and len(decoder.decoded) == 1
