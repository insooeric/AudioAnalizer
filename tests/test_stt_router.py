"""Tiered STT router: per-piece model choice (Whisper / Qwen3-ASR / Granite), switching
back and forth with the language, fallbacks, forced alignment of speech-LLM text.

Granite, Qwen3-ASR and the aligner are fakes swapped into ``stt_models``; Whisper is the
``stt_models.Whisper`` fake from test_stt. The aligner wrapper itself is tested against a
fake processor that splits words like the real one. No weights, no network.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import sys
import types
import unicodedata
import weakref
from dataclasses import replace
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
from audioanalizer.pipeline.stages import canary, parakeet, turboctc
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


class FakeParakeet(FakeLlm):
    """Timed words, whatever the language; clips handed over together."""

    batches: ClassVar[list[int]] = []
    text: ClassVar[str] = "Good morning, everyone."

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        if "parakeet" in FakeLlm.fail:
            raise OSError("no parakeet")
        FakeLlm.loads.append("parakeet")
        return cls("parakeet")

    def batch_ahead(self):
        return 64

    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        FakeLlm.calls.append((self.kind, round(len(clip) / sr, 3), language))
        sec = len(clip) / sr
        words = self.text.split()
        return M.LlmTranscript(self.text, None, -0.05, None, words=[
            M.WhisperWord(" " + w, 0.1 + i * 0.3, min(sec, 0.3 + i * 0.3), 0.9) for i, w in enumerate(words)])

    def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
        FakeParakeet.batches.append(len(clips))
        return [self.transcribe(c, sr, language=lang, keywords=keywords, max_new_tokens=max_new_tokens)
                for c, lang in zip(clips, languages, strict=True)]


class FakeSecond:
    """TurboCTC (stt.second_readers): hears what CuttingParakeet does, but for `hears`; it is not
    there for a Parakeet that reads no clips."""

    loads: ClassVar[int] = 0
    lengths: ClassVar[list[list[float]]] = []
    hears: ClassVar[dict[int, str]] = {}  # second of the recording -> the words said there
    fail: ClassVar[str] = ""

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        if cls.fail == "load":
            raise OSError("no TurboCTC")
        assert repo == "ibm-granite/granite-speech-5.0-470m-turboctc"
        cls.loads += 1
        return cls()

    def read(self, clips, sr):
        FakeSecond.lengths.append([round(len(c) / sr, 2) for c in clips])
        if self.fail == "read":
            raise RuntimeError("CUDA out of memory")
        out = []
        for clip in clips:
            t0, seconds = CuttingParakeet._heard(CuttingParakeet, clip, sr)
            out.append([M.WhisperWord(f" {w}", s - t0 + 0.1 * k, s - t0 + 0.1 * k + 0.3, 0.99)
                        for s in seconds for k, w in enumerate(self.hears.get(s, f"s{s}").split())])
        return out


class FakeCanary:
    """Canary (stt.second_readers): hears what CuttingParakeet does, but for `hears`, in capitals."""

    loads: ClassVar[int] = 0
    lengths: ClassVar[list[list[tuple[float, str]]]] = []  # seconds and the language told
    hears: ClassVar[dict[int, str]] = {}  # second of the recording -> the words said there
    fail: ClassVar[str] = ""

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        if cls.fail == "load":
            raise OSError("no Canary")
        assert repo == "nvidia/canary-1b-v2"
        cls.loads += 1
        return cls()

    def read(self, clips, sr, languages):
        FakeCanary.lengths.append([(round(len(c) / sr, 2), x) for c, x in zip(clips, languages, strict=True)])
        if self.fail == "read":
            raise RuntimeError("CUDA out of memory")
        return [[M.WhisperWord(f" {w}", 0.0, 0.0, 0.9) for s in CuttingParakeet._heard(CuttingParakeet, clip, sr)[1]
                 for w in self.hears.get(s, _letters(s).capitalize()).split()] for clip in clips]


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
    FakeParakeet.batches, FakeParakeet.text = [], "Good morning, everyone."
    monkeypatch.setattr(parakeet, "Parakeet", FakeParakeet)
    monkeypatch.setattr(turboctc, "TurboCtc", FakeSecond)
    monkeypatch.setattr(canary, "Canary", FakeCanary)
    for fake in (FakeSecond, FakeCanary):
        fake.loads, fake.lengths, fake.hears, fake.fail = 0, [], {}, ""
    return FakeLlm


def _windows(spec: list[tuple[float, float, dict[str, float]]]) -> list[LanguageWindow]:
    return [LanguageWindow(s, e, dict(p)) for s, e, p in spec]


RUMBLE = "Reson8/Rumble-2-Flash"
# the default tiers after Parakeet's and Rumble's: what most of these tests are about
LLM_TIERS = [t for t in Config().stt.tiers if t.backend != "parakeet" and t.model != RUMBLE]


def _ctx(regions, windows, duration=40.0, diar=()) -> Context:
    cfg = Config()
    cfg.models_dir = _NO_MODELS_DIR
    cfg.stt.tiers = list(LLM_TIERS)
    cfg.stt.min_forced_language_prob = 0.0  # the fakes detect 'en'; the check: test_stt
    cfg.stt.rescore_language_mass = 0.0  # likewise; the rescoring: test_*_more_probable_*
    cfg.stt.sparse_redecode_ratio = 0.0  # the fakes' fixed text; the re-decode: test_stt
    cfg.stt.sparse_hole_ratio = 0.0  # likewise
    cfg.stt.llm_margin_sec = 0.0  # the calls are told by their length; the margin: test_stt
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


def test_a_tier_of_the_files_language_is_only_that_files():
    def routes(language):
        return resolve_routes(Config().stt, types.SimpleNamespace(language=language))

    def file(**share):
        return types.SimpleNamespace(distribution=share)

    every = resolve_routes(Config().stt)
    (swedish, danish, norwegian, bitig), others, (maltese, *omni), rest = (
        every[:4], every[4:5], every[5:22], every[22:])
    assert (swedish.model, swedish.languages) == ("KlangAI/pianissimo-sv", {"sv"})
    assert (danish.model, danish.languages) == ("KlangAI/pianissimo-da", {"da"})
    assert (norwegian.model, norwegian.languages) == ("ahdrage/norwegian-parakeet", {"nn", "no"})
    assert (bitig.model, bitig.languages) == ("turkish-sa-asr/bitig-large-v1.0", {"tr"})
    assert [(r.kind, r.model, r.languages, r.beam) for r in (bitig, *others)] == [
        ("whisper", model, {x}, None) for x, model in (
            ("tr", "turkish-sa-asr/bitig-large-v1.0"), ("he", "ivrit-ai/whisper-large-v3"))]
    assert maltese == Route("qwen", RUMBLE, frozenset({"mt"}), True)
    assert routes(file(mt=0.7, it=0.3)) == [maltese, *rest] and rest[0].languages > {"mt"}
    assert routes(file(sv=0.6, nn=0.4)) == [swedish, *rest]  # half the file or more
    assert routes(file(da=0.6, sv=0.4)) == [danish, *rest]
    assert routes(file(no=0.6, nn=0.3, da=0.1)) == [norwegian, *rest]
    assert routes(file(no=0.4, nn=0.4, da=0.2)) == [norwegian, *rest]  # the two ways to write it together
    assert routes(file(tr=0.6, az=0.4)) == [bitig, *rest]
    assert routes(file(tr=0.5, sv=0.5)) == [swedish, bitig, *rest]
    assert [(r.kind, r.model, r.languages) for r in omni] == [
        ("parakeet", f"hf-audio/omniasr-ctc-1b-v2#{x}", {x})
        for x in ("am", "ha", "jv", "km", "lb", "ln", "lo", "mi", "mn", "my", "ps", "sd", "sn", "so", "tg", "yo")]
    assert all(stt_mod._one_language(r) for r in omni)
    assert routes(file(lb=0.6, de=0.4)) == [omni[4], *rest] and routes(file(de=0.6, lb=0.4)) == rest
    assert routes(file(jw=0.8, id=0.2)) == [omni[2], *rest]  # language ID's name of Javanese
    for other in (file(en=0.9, sv=0.1), file(it=0.6, mt=0.4), file(da=0.4, sv=0.4, no=0.2), file(en=0.6, tr=0.4), file(), None):
        assert routes(other) == rest
    cfg = Config().stt
    for tier in cfg.tiers[:22]:
        tier.file_share = 0.0  # in every file
    assert resolve_routes(cfg, types.SimpleNamespace(language=file(en=1.0))) == every


def test_default_routes_send_each_language_to_its_measured_model():
    every = resolve_routes(Config().stt)
    for model, languages in (("KlangAI/pianissimo-sv", {"sv"}), ("KlangAI/pianissimo-da", {"da"}),
                             ("ahdrage/norwegian-parakeet", {"nn", "no"})):
        assert every.pop(0) == Route("parakeet", model, frozenset(languages), False)
    turkish = every.pop(0)
    assert turkish == Route("whisper", "turkish-sa-asr/bitig-large-v1.0", frozenset({"tr"}))
    assert all(every.pop(0).kind == "whisper" for _ in range(1))  # Whispers of one language
    assert every.pop(0) == Route("qwen", RUMBLE, frozenset({"mt"}), True)
    assert len(omni := every[:16]) == 16 and all(r.model.startswith("hf-audio/omniasr") for r in omni)
    del every[:16]
    assert every[0] == Route("parakeet", "moondream/parakeet-ultra", parakeet.LANGUAGES - {"el"}, False)
    turbo, second = stt_mod._reader_routes(Config().stt)
    assert turbo == Route("turboctc", "ibm-granite/granite-speech-5.0-470m-turboctc",
                          frozenset({"de", "en", "es", "fr", "it"}))
    assert (second.kind, second.model) == ("canary", "nvidia/canary-1b-v2")
    assert {"ro", "sv"} < second.languages < every[0].languages - turbo.languages
    assert second.languages <= canary.LANGUAGES
    with_keywords = Config().stt
    with_keywords.keywords = ["Sukhothai"]  # Parakeet takes none
    routes = resolve_routes(with_keywords)
    assert [(r.model, r.languages) for r in every[1:22]] == [
        *((f"nvidia/stt_{x}_fastconformer_hybrid_large_pc", {x}) for x in ("ka", "uz", "hy", "be")),
        ("nvidia/stt_kk_ru_fastconformer_hybrid_large", {"kk"}), ("nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0", {"ar"}),
        *((f"ai4bharat/indic-conformer-600m-multilingual#{x}", {x})
          for x in ("as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "ta", "te", "ur")),
        ("third-intelligence/Haas-ja-v1.0", {"ja"}), ("nectec/Pathumma-parakeet-rnnt-th-0.6b", {"th"})]
    assert routes.pop(0) == turkish
    del routes[:1]
    assert routes.pop(0) == Route("qwen", RUMBLE, frozenset({"mt"}), True)
    assert routes == every[22:]  # omniASR's none either
    assert [(r.kind, r.model, r.languages, r.force_language) for r in routes[:6]] == [
        ("qwen", RUMBLE, {"el", "fa", "mk", "ms", "tl", "tr"}, True),
        *(("qwen", RUMBLE, {x}, True) for x in ("af", "is", "sr")),
        ("qwen", RUMBLE, {"gl"}, False), ("qwen", RUMBLE, {"bn", "ta"}, False)]
    routes = routes[6:]
    assert [r.kind for r in routes] == ["whisper", "whisper", "qwen", "granite", "qwen", "whisper"]
    assert routes[0].languages == {"ro", "sv"}
    assert routes[1].languages == {"es", "de", "it", "ja", "el", "tr", "mk"}
    assert routes[2].languages == {"pt"}
    assert "ko" not in routes[3].languages and "ko" in routes[4].languages
    assert routes[-1].languages is None  # Whisper takes anything (last resort)
    assert [r.force_language for r in routes] == [True, True, False, False, False, True]

    def parakeets(post):
        return next(r for r in every if r.takes(post, 0.2)).kind == "parakeet"

    assert all(parakeets({lang: 0.97}) for lang in (  # sv: in a file that is not Swedish
        "en", "fr", "de", "fi", "nl", "ru", "uk", "mt", "ro", "sv", "bs", "ka", "uz", "kk", "hy", "ar", "ja", "te", "hi"))
    assert not parakeets({"ka": 0.7, "uz": 0.25})  # a model each
    assert parakeets({"es": 0.5, "en": 0.5})  # a mix of two of its languages
    assert parakeets({"it": 0.7, "ro": 0.15}) and parakeets({"sv": 0.6, "da": 0.3})
    assert not any(parakeets({lang: 0.97}) for lang in ("el", "gl", "ko", "tr", "mk"))
    assert not parakeets({"ko": 0.5, "en": 0.5}) and not parakeets({"hr": 0.5, "sr": 0.5})

    def first(post):
        return next(i for i, r in enumerate(routes) if r.takes(post, 0.2))

    expected = {"es": 1, "de": 1, "it": 1, "ja": 1, "el": 1, "sv": 0, "tr": 1,
                "mk": 1, "ro": 0, "nl": 4, "pt": 2, "en": 3, "fr": 3, "ko": 4, "zh": 4, "id": 4, "sw": 5}
    assert {lang: first({lang: 0.97}) for lang in expected} == expected
    # The narrowed tiers want 80 % of the posterior: English with some Spanish in it, and
    # mixed Spanish, German or Portuguese with English, stay on Granite, which has them all
    assert first({"en": 0.7, "es": 0.25}) == 3
    assert first({"es": 0.6, "en": 0.38}) == 3
    assert first({"de": 0.6, "en": 0.38}) == 3
    assert first({"it": 0.6, "en": 0.38}) == 4  # Granite has no Italian: Qwen3-ASR
    assert first({"es": 0.5, "it": 0.45}) == 1  # Spanish or Italian: Whisper either way
    assert first({"it": 0.7, "ro": 0.15, "en": 0.1}) == 4  # neither Whisper tier: Qwen3-ASR, as before
    assert first({"ro": 0.85, "it": 0.1}) == 0
    assert first({"pt": 0.6, "en": 0.38}) == 3
    assert first({"ja": 0.6, "en": 0.38}) == 3  # mixed Japanese / English: Granite
    assert first({"ko": 0.6, "en": 0.38}) == 4  # mixed Korean / English: Qwen3-ASR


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


def test_a_tiers_whisper_has_beams_of_its_own(llms, fake_whisper):  # noqa: F811
    ctx = _ctx([(0.0, 8.0), (20.0, 28.0)], _windows([
        (0.0, 4.0, {"tr": 0.97}), (4.0, 8.0, {"tr": 0.97}), (20.0, 24.0, {"he": 0.97}), (24.0, 28.0, {"he": 0.97})]))
    ctx.config.stt.tiers = [SttTier(backend="whisper", model="tr/only", languages=["tr"], beam_size=1),
                            SttTier(backend="whisper")]
    ctx.config.stt.whisper_route_check = False  # the fake hears English
    Stt()(ctx)
    assert {m.repo: {o[0] for o in m.options} for m in fake_whisper.instances if m.options} == {
        "tr/only": {1}, ctx.config.stt.model: {ctx.config.stt.beam_size}}
    own = [Route("whisper", "tr/only", frozenset({"tr"}), beam=n) for n in (1, None)]
    assert own[0] == own[1] and len(set(own)) == 1  # one model, however it decodes


def test_a_short_file_is_one_of_less_than_few_seconds_of_speech():
    def short(windows):
        return stt_mod._short_file(_ctx([(0.0, 3.0 * windows)], _windows(
            [(3.0 * k, 3.0 * k + 3, {"ka": 1.0}) for k in range(windows)]), duration=3.0 * windows))

    few = int(stt_mod._FEW_SEC / 3)
    assert short(2) and short(few - 1) and not short(few) and not short(0)
    cfg = Config().stt
    cfg.per_language_models = {"gl": "gl/tuned"}
    own = [stt_mod._own_language(Route("whisper", model, frozenset(langs)), cfg) for model, langs in (
        ("tr/only", {"tr"}), (cfg.model, {"ro"}), ("gl/tuned", {"gl"}), ("ro/sv", {"ro", "sv"}))]
    assert own == [True, False, False, False]
    assert stt_mod._own_language(Route("parakeet", "nvidia/stt_ka_fastconformer_hybrid_large_pc", frozenset({"ka"})), cfg)
    assert not stt_mod._own_language(None, cfg)
    assert stt_mod._not_english_s(Route("whisper", "tr/only", frozenset({"tr"})), cfg)
    assert not stt_mod._not_english_s(Route("whisper", "en/only", frozenset({"en"})), cfg)


@pytest.mark.parametrize("english", [0.97, 0.3])
def test_a_sentence_of_english_heard_as_welsh_is_not_left_to_a_welsh_whisper(llms, fake_whisper, english):  # noqa: F811
    """Language ID sure of Welsh (as of Luxembourgish in a VoxPopuli sentence): in a file of a few
    seconds, Whisper hearing English takes it to English's route; not in a long one, nor where it
    hears English less."""
    fake_whisper.detect, fake_whisper.probs = ("en", english), [("en", english), ("cy", 0.99 - english)]
    for n, models in ((2, {"ibm-granite/granite-speech-5.0-2b" if english > 0.5 else "cy/only"}),
                      (20, {"cy/only"})):
        ctx = _ctx([(0.0, 3.0 * n)], _windows([(3.0 * k, 3.0 * k + 3, {"cy": 0.999}) for k in range(n)]),
                   duration=3.0 * n)
        ctx.config.stt.tiers = [SttTier(backend="whisper", model="cy/only", languages=["cy"], file_share=0.5),
                                *LLM_TIERS[-3:]]
        Stt()(ctx)
        assert {s.model.split(":")[-1] for s in ctx.stt_segments} == models


@pytest.mark.parametrize("english", [0.97, 0.52, 0.3])
def test_a_sentence_of_english_heard_as_a_language_with_sisters_is_not_left_to_its_model(
        llms, fake_whisper, english):  # noqa: F811
    """As for Welsh, for a language of a sibling group (Belarusian and Danish in VoxPopuli
    sentences), whose pieces Whisper is asked about anyway: in a file of a few seconds, Whisper
    hearing English takes it to English's route."""
    fake_whisper.detect, fake_whisper.probs = ("en", english), [("en", english), ("be", 0.99 - english)]
    ctx = _ctx([(0.0, 6.0)], _windows([(0.0, 3.0, {"be": 0.999}), (3.0, 6.0, {"be": 0.999})]), duration=6.0)
    ctx.config.stt.tiers = [SttTier(backend="whisper", model="be/only", languages=["be"], file_share=0.5),
                            *LLM_TIERS[-3:]]
    Stt()(ctx)
    assert {s.model.split(":")[-1] for s in ctx.stt_segments} == {
        "ibm-granite/granite-speech-5.0-2b" if english > stt_mod._HEARS_ENGLISH else "be/only"}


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


ID = {"id": 0.97, "ms": 0.02}


def _aligning(monkeypatch):
    from tests.test_stt import AligningWhisper

    AligningWhisper.instances, AligningWhisper.aligned, AligningWhisper.fail = [], [], False
    monkeypatch.setattr(M, "Whisper", AligningWhisper)
    # Swahili, which the aligner lacks: Whisper's text keeps its DTW words, so the aligner
    # (and the release of Whisper before it loads) is not needed for it
    monkeypatch.setattr(AligningWhisper, "detect", ("sw", 0.95))
    return AligningWhisper


@pytest.mark.parametrize("minority", [True, False])
def test_the_last_route_s_whisper_times_the_text_the_aligner_lacks_without_a_new_load(
        llms, monkeypatch, minority):
    """probe-wal (2026-11-23): Qwen3-ASR's Indonesian, which the forced aligner lacks, is
    timed by the default Whisper. The catch-all Whisper route (Swahili here, decoded in the
    language it detects) ran last, on detection's Whisper before Qwen3-ASR loaded: the Whisper
    loaded for that text then serves the minority redecode, where the stage released it and
    loaded it again for each (+15 % wall on FLEURS hi id nl fi vi da). Released by the stage's end."""
    whisper = _aligning(monkeypatch)
    llms.reply["qwen"] = ("Saya pergi ke pasar.", "id")
    ctx = _ctx([(0.0, 8.0), (9.0, 17.0), (18.0, 26.0), (28.0, 30.5)],
               _windows([(a, a + 4, ID) for a in (0, 4, 9, 13, 18, 22)]
                        + [(28, 30.5, {"sw": 0.95})]))
    ctx.config.stt.text_language_check = False
    ctx.config.stt.redecode_minority = minority
    stage = Stt()
    stage(ctx)
    assert [k for k, _d, _l in llms.calls] == ["qwen"] * 3  # cut at the pauses
    # detection's Whisper, which decodes the Swahili (released before Qwen3-ASR loads), then the
    # one that times the Indonesian and decodes the Swahili run again in Indonesian
    assert len(whisper.instances) == 2
    assert [lang for _d, lang in whisper.instances[0].calls] == [None]
    assert [lang for _d, lang in whisper.instances[1].calls] == ["id"] * minority
    assert [s.language for s in ctx.stt_segments][-1] == ("id" if minority else "sw")
    assert ("STT_MINORITY_REDECODED" in _codes(ctx)) is minority
    assert whisper.aligned == [("Saya pergi ke pasar.", "id")] * 3 and FakeAligner.loads == 0
    assert all(s.words for s in ctx.stt_segments)
    assert not any(k[0] == "whisper" for k in stage._models) and stage._idle is None


def test_the_kept_whisper_times_its_text_first_and_is_gone_when_the_aligner_loads(
        llms, monkeypatch):
    """Korean (the aligner's) and Indonesian (Whisper's) from Qwen3-ASR, Swahili last, on
    detection's Whisper: Whisper times the Indonesian first, then is released before the aligner
    loads for the Korean (one model at a time, stt.unload_between_tiers)."""
    whisper = _aligning(monkeypatch)
    replies = iter([("안녕하세요 여러분.", "ko"), ("Saya pergi ke pasar.", "id")])
    real = FakeLlm.transcribe

    def reply(self, clip, sr, **kw):
        FakeLlm.reply["qwen"] = next(replies)
        return real(self, clip, sr, **kw)

    monkeypatch.setattr(FakeLlm, "transcribe", reply)
    stage = Stt()
    alive: list[list[tuple]] = []
    load = FakeAligner.load.__func__

    def aligner_load(cls, repo, **kw):
        alive.append([k for k in stage._models if k[0] == "whisper"])
        return load(cls, repo, **kw)

    monkeypatch.setattr(FakeAligner, "load", classmethod(aligner_load))
    ctx = _ctx([(0.0, 6.0), (8.0, 14.0), (16.0, 22.0)],
               _windows([(0, 3, KO), (3, 6, KO), (8, 11, ID), (11, 14, ID),
                         (16, 19, {"sw": 0.95}), (19, 22, {"sw": 0.94})]))
    ctx.config.stt.text_language_check = False
    ctx.config.stt.redecode_minority = False
    stage(ctx)
    assert [k for k, _d, _l in llms.calls] == ["qwen", "qwen"]
    assert whisper.aligned == [("Saya pergi ke pasar.", "id")]
    assert FakeAligner.hints == ["ko"] and alive == [[]]
    assert len(whisper.instances) == 2  # detection's, which decoded the Swahili, and the timing's
    assert len(whisper.instances[0].calls) == 1 and whisper.instances[1].calls == []
    assert all(s.words for s in ctx.stt_segments)
    assert not any(k[0] == "whisper" for k in stage._models) and stage._idle is None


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


TA = {"ta": 0.86, "ml": 0.12}


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize(("case", "detect", "probs", "off_calls", "off_lang"), [
    # the posterior's second language is Malayalam: decoded in it too, and kept when Whisper
    # finds it more probable (Malayalam letters for Tamil speech)
    ("alt", ("ta", 0.6), [("ta", 0.6), ("ml", 0.35)], ["ta", "ml"], "ml"),
    # Whisper's detection gives Telugu 0.7, Tamil 0.02: the veto decodes Telugu, then Tamil
    ("veto", ("te", 0.7), [("te", 0.7), ("ta", 0.02)], ["te", "ta"], "te"),
])
def test_in_an_indic_file_whisper_is_not_moved_onto_another_indic_language(
        llms, fake_whisper, on, case, detect, probs, off_calls, off_lang):  # noqa: F811
    """stt.whisper_indic_main: FLEURS ta (probe-dec-ta, arm new63) spent 94 s of 539 on
    decodings in Malayalam, Telugu and Kannada; the Malayalam ones never won and the others
    that did are wrong there. In a file whose main language is Tamil the chunk is decoded in
    Tamil once."""
    fake_whisper.detect, fake_whisper.probs = detect, probs
    fake_whisper.logprobs = {"ta": -0.3, "ml": -0.2, "te": -0.25}
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, TA), (3, 6, TA)]))
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.whisper_indic_main = on
    Stt()(ctx)
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls == (["ta"] if on else off_calls)
    assert {s.language for s in ctx.stt_segments} == {"ta" if on else off_lang}
    assert ("STT_LANGUAGE_OVERRIDDEN" in _codes(ctx)) is not on


@pytest.mark.parametrize("on", [True, False])
def test_in_an_indic_file_whisper_still_moves_a_chunk_to_the_main_language(
        llms, fake_whisper, on):  # noqa: F811
    """A span language ID gives Telugu in a Tamil file (80 % Tamil): Whisper hears Tamil
    there (0.9, Telugu 0.05), so the veto decodes it in Tamil as before; the Telugu
    decoding that then won on its mean log-probability is not tried."""
    fake_whisper.detect, fake_whisper.probs = ("ta", 0.9), [("ta", 0.9), ("te", 0.05)]
    fake_whisper.logprobs = {"ta": -0.3, "te": -0.25}
    ctx = _ctx([(0.0, 20.0), (21.0, 26.0)],
               _windows([(a, a + 4, TA) for a in (0, 4, 8, 12, 16)]
                        + [(21, 26, {"te": 0.9, "ta": 0.09})]), duration=30.0)
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.whisper_indic_main = on
    Stt()(ctx)
    assert ctx.language.distribution == {"ta": 0.8, "te": 0.2}
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls == ["ta", "ta"] + ([] if on else ["te"])
    assert [s.language for s in ctx.stt_segments] == ["ta", "ta" if on else "te"]


def test_indic_main_needs_an_indic_language_with_most_of_the_file():
    info = stt_mod.S.LanguageInfo
    main = stt_mod._indic_main
    assert main(info(primary="ta", code_switching_detected=False, distribution={"ta": 1.0})) == "ta"
    assert main(info(primary="bn", code_switching_detected=True,
                     distribution={"bn": 0.79, "hi": 0.21})) is None
    assert main(info(primary="en", code_switching_detected=False, distribution={"en": 1.0})) is None
    assert main(None) is None
    state = stt_mod._Pass(indic_main="ta")
    assert [stt_mod._off_indic_main(state, x) for x in ("ml", "te", "si", "ta", "en", None)] == [
        True, True, True, False, False, False]
    assert not stt_mod._off_indic_main(stt_mod._Pass(), "ml")
    assert Config().stt.whisper_indic_main is True



BN_MI = {"bn": 0.86, "mi": 0.12}
MK_EL = {"mk": 0.86, "el": 0.12}


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize(("switch", "windows", "probs", "logprobs", "off_calls", "off_lang"), [
    # probe-im (arm new76), FLEURS bn: Whisper heard Hindi (0.17, Bengali 0.036); with the veto
    # set aside the posterior's Maori was decoded too and kept, "Māna te pārene."
    ("whisper_indic_main", BN_MI, [("hi", 0.17), ("mi", 0.05), ("bn", 0.036)],
     {"bn": -0.36, "hi": -0.3, "mi": -0.34}, ["hi", "bn"], "hi"),
    ("whisper_main_siblings", MK_EL, [("bg", 0.7), ("el", 0.05), ("mk", 0.02)],
     {"mk": -0.36, "bg": -0.3, "el": -0.34}, ["bg", "mk"], "bg"),
])
def test_a_main_language_chunk_whose_sibling_veto_was_set_aside_is_decoded_once(
        llms, fake_whisper, on, switch, windows, probs, logprobs, off_calls, off_lang):  # noqa: F811
    """Whisper heard a language it takes for the file's main one: the chunk is decoded in the
    main language and in no other (no second decoding in the posterior's next language)."""
    main = next(iter(windows))
    fake_whisper.detect, fake_whisper.probs = probs[0], probs
    fake_whisper.logprobs = logprobs
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, windows), (3, 6, windows)]))
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    setattr(ctx.config.stt, switch, on)
    Stt()(ctx)
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls == ([main] if on else off_calls)
    assert {s.language for s in ctx.stt_segments} == {main if on else off_lang}
    assert ("STT_LANGUAGE_OVERRIDDEN" in _codes(ctx)) is not on


@pytest.mark.parametrize(("state", "detect", "posterior", "want"), [
    # probe-im, FLEURS hi: a chunk without a label decoded in Swahili, its Assamese decoding
    # the more probable (the minority redecode then writes it in Hindi)
    (stt_mod._Pass(indic_main="hi"), ("sw", 0.5), {"as": 0.6, "hi": 0.3}, "as"),
    (stt_mod._Pass(main_group=("mk", stt_mod._SIBLING_GROUPS[0])), ("el", 0.5),
     {"bg": 0.6, "mk": 0.3}, "bg"),
])
def test_a_chunk_first_decoded_off_the_main_language_still_gets_its_sibling_decoding(
        fake_whisper, state, detect, posterior, want):  # noqa: F811
    """The sibling rules skip a second decoding in a sibling only after a first in the main
    language: from Swahili (or Greek in a Macedonian file) the sibling is the way back."""
    fake_whisper.detect = detect
    fake_whisper.logprobs = {detect[0]: -0.69, want: -0.33}
    ctx = _ctx([(0.0, 3.0)], [])
    ctx.config.stt.rescore_language_mass = 0.1
    cfg = ctx.config.stt
    model = FakeWhisper(cfg.model, "cpu", Path("."), True)
    chunk = stt_mod.Chunk(0.0, 3.0, None, pieces=[(0.0, 3.0)], posterior=posterior)
    route = Route("whisper", cfg.model, force_language=False)
    segs = Stt()._whisper_chunk(ctx, model, route, np.zeros(3 * SR, np.float32), chunk, state)
    assert [lang for _d, lang in model.calls] == [None, want]
    assert {s.language for s in segs} == {want}
    # after a first decoding in the main language the sibling is not tried
    main = state.indic_main or state.main_group[0]
    model.calls.clear()
    fake_whisper.detect = (main, 0.5)
    Stt()._whisper_chunk(ctx, model, route, np.zeros(3 * SR, np.float32), chunk, state)
    assert [lang for _d, lang in model.calls] == [None]


def test_sibling_main_is_the_main_language_of_either_rule():
    indic = stt_mod._Pass(indic_main="bn")
    group = stt_mod._Pass(main_group=("mk", stt_mod._SIBLING_GROUPS[0]))
    assert [stt_mod._sibling_main(indic, x) for x in ("bn", "hi", "en", None)] == [
        True, False, False, False]
    assert [stt_mod._sibling_main(group, x) for x in ("mk", "bg", None)] == [True, False, False]
    assert not stt_mod._sibling_main(stt_mod._Pass(), "bn")
    assert [stt_mod._off_sibling(indic, x) for x in ("hi", "bn", "mi")] == [True, False, False]
    assert [stt_mod._off_sibling(group, x) for x in ("bg", "mk", "el")] == [True, False, False]



ID = {"id": 0.95, "ms": 0.04}
MS = {"ms": 0.95, "id": 0.04}
SAID = {None: ("Menghemat waktu, wang dan dokumen.", "ms"),
        "id": ("Menghemat waktu, uang dan dokumen.", "id")}


def _told(monkeypatch, said):
    """Qwen3-ASR's fake writes what `said` gives for the language it is told."""
    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        FakeLlm.calls.append((self.kind, round(len(clip) / sr, 3), language))
        text, lang = said.get(language, said[None])
        return M.LlmTranscript(text, lang, -0.1)

    monkeypatch.setattr(FakeLlm, "transcribe", transcribe)


@pytest.mark.parametrize("on", [True, False])
def test_a_chunk_qwen_writes_in_malay_in_an_indonesian_file_is_decoded_again_in_indonesian(
        llms, monkeypatch, on):
    """stt.llm_main_siblings: FLEURS id 100 (probe-sg, arm new78) had 149 s of its 911 in
    Qwen3-ASR segments it named Malay, with Malay words ('wang' for 'uang')."""
    _told(monkeypatch, SAID)
    ctx = _ctx([(0.0, 9.0)], _windows([(t, t + 3, ID) for t in range(0, 9, 3)]))
    if not on:
        ctx.config.stt.llm_main_siblings = None
    Stt()(ctx)
    qwen = [lang for k, _d, lang in llms.calls if k == "qwen"]
    (seg,) = ctx.stt_segments
    if on:
        assert qwen == [None, "id"]
        assert (seg.text, seg.language) == (SAID["id"][0], "id")
        (warn,) = [w for w in ctx.warnings if w.code == "STT_LANGUAGE_OVERRIDDEN"]
        assert "in 'ms', another language of the file's main language 'id'" in warn.message
        assert "'Menghemat waktu, wang dan dokumen.' -> 'Menghemat waktu, uang" in warn.message
    else:
        assert qwen == [None]
        assert (seg.text, seg.language) == (SAID[None][0], "ms")
        assert "STT_LANGUAGE_OVERRIDDEN" not in _codes(ctx)


@pytest.mark.parametrize(("windows", "said", "region"), [
    # Indonesian under the share the main language needs (3/7 of the speech)
    ([(0, 3, ID), (3, 6, ID), (6, 9, ID), (9, 12, EN), (12, 15, EN), (15, 18, {"de": 0.95}),
      (18, 21, {"de": 0.95})], SAID, None),
    # a file of Indonesian (0.6) and Malay: the chunk language ID hears as Malay stays Malay
    ([(0, 3, MS), (3, 6, MS), (6, 9, ID), (9, 12, ID), (12, 15, ID)], SAID, (0.0, 6.0)),
    # Qwen3-ASR writes Indonesian itself
    ([(0, 3, ID), (3, 6, ID), (6, 9, ID)], {None: SAID["id"]}, None),
    # English, which has no sibling group: Qwen3-ASR's Malay stands
    ([(0, 3, EN), (3, 6, EN), (6, 9, EN)], SAID, None),
])
def test_qwen_s_language_stands_outside_a_main_language_s_sibling_group(
        llms, monkeypatch, windows, said, region):
    _told(monkeypatch, said)
    ctx = _ctx([region or (0.0, float(windows[-1][1]))], _windows(windows))
    ctx.config.stt.tiers = [SttTier(backend="qwen3-asr"), SttTier(backend="whisper")]
    Stt()(ctx)
    assert all(lang is None for k, _d, lang in llms.calls if k == "qwen")
    assert "STT_LANGUAGE_OVERRIDDEN" not in _codes(ctx)


@pytest.mark.parametrize(("share", "again"), [(0.5, True), (0.8, False)])
def test_under_the_sure_share_a_chunk_language_id_hears_as_the_main_language_is_told_it(
        llms, monkeypatch, share, again):
    """FLEURS id 100 (probe-lm): sessions 0 and 2 hold Indonesian at 0.5-0.8."""
    _told(monkeypatch, SAID)
    ctx = _ctx([(0.0, 9.0)], _windows([(0, 3, ID), (3, 6, ID), (6, 9, ID), (9, 12, EN), (12, 15, EN)]))
    ctx.config.stt.llm_main_siblings = share
    Stt()(ctx)
    assert [lang for k, _d, lang in llms.calls if k == "qwen"] == ([None, "id"] if again else [None])


def test_heard_as_main():
    def heard(posterior, language=None):
        return stt_mod._heard_as_main(stt_mod.Chunk(0.0, 5.0, language, posterior=posterior), "id", "ms")
    assert heard({"id": 0.4, "ms": 0.3, "jv": 0.3}) and not heard({"id": 0.3, "ms": 0.4})
    assert not heard({"en": 1.0})  # neither
    assert heard(None) and heard(None, "id") and not heard(None, "ms")  # no evidence: the label


def test_llm_sibling_and_llm_knows():
    assert [stt_mod._llm_sibling("id", x) for x in ("ms", "id", "en", None)] == [
        True, False, False, False]
    assert stt_mod._llm_sibling("pt", "es") and stt_mod._llm_sibling("gl", "pt")
    assert not stt_mod._llm_sibling(None, "ms") and not stt_mod._llm_sibling("en", "ms")
    qwen = Route("qwen", "Qwen/Qwen3-ASR-1.7B-hf", None, False)
    assert stt_mod._llm_knows(qwen, "id") and not stt_mod._llm_knows(qwen, "gl")
    assert not stt_mod._llm_knows(qwen, None)
    assert not stt_mod._llm_knows(Route("granite", "g", None, False), "id")


MK = {"mk": 0.86, "bg": 0.12}


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize(("case", "detect", "probs", "off_calls", "off_lang"), [
    # the posterior's second language is Bulgarian: decoded in it too, kept when more probable
    ("alt", ("mk", 0.6), [("mk", 0.6), ("bg", 0.35)], ["mk", "bg"], "bg"),
    # Whisper's detection gives Russian 0.7, Macedonian 0.02: the veto decodes Russian, then
    # Macedonian
    ("veto", ("ru", 0.7), [("ru", 0.7), ("mk", 0.02)], ["ru", "mk"], "ru"),
])
def test_in_a_macedonian_file_whisper_is_not_moved_onto_another_slavic_language(
        llms, fake_whisper, on, case, detect, probs, off_calls, off_lang):  # noqa: F811
    """stt.whisper_main_siblings: FLEURS mk 200 (probe-tb, arm new73) had 26 vetoes onto
    other Slavic languages and 4 Bulgarian second decodings kept, 66 % of those paths' words
    wrong. In a file whose main language is Macedonian the chunk is decoded in it once."""
    fake_whisper.detect, fake_whisper.probs = detect, probs
    fake_whisper.logprobs = {"mk": -0.3, "bg": -0.2, "ru": -0.25}
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, MK), (3, 6, MK)]))
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.whisper_main_siblings = on
    Stt()(ctx)
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls == (["mk"] if on else off_calls)
    assert {s.language for s in ctx.stt_segments} == {"mk" if on else off_lang}
    assert ("STT_LANGUAGE_OVERRIDDEN" in _codes(ctx)) is not on


def test_main_group_needs_a_grouped_language_with_most_of_the_file():
    info = stt_mod.S.LanguageInfo
    grp = stt_mod._main_group
    mk = grp(info(primary="mk", code_switching_detected=False, distribution={"mk": 1.0}))
    assert mk is not None and mk[0] == "mk" and {"bg", "ru", "sr"} <= mk[1]
    assert grp(info(primary="gl", code_switching_detected=False, distribution={"gl": 0.9, "es": 0.1}))[1] == {
        "ca", "es", "gl", "pt"}
    assert grp(info(primary="es", code_switching_detected=True,
                    distribution={"es": 0.79, "gl": 0.21})) is None
    assert grp(info(primary="en", code_switching_detected=False, distribution={"en": 1.0})) is None
    assert grp(None) is None
    state = stt_mod._Pass(main_group=mk)
    assert [stt_mod._off_main_group(state, x) for x in ("bg", "ru", "uk", "mk", "el", "la", None)] == [
        True, True, True, False, False, False, False]
    assert not stt_mod._off_main_group(stt_mod._Pass(), "bg")
    assert Config().stt.whisper_main_siblings is True


GL = {"gl": 0.93, "es": 0.06}


@pytest.mark.parametrize(("detect", "probs", "on", "decoded"), [
    # Whisper hears Spanish in what language ID took for Galician: not decoded told Galician
    (("es", 0.97), [("es", 0.97), ("gl", 0.01)], True, ["es"]),
    # ... whisper_main_siblings off: the veto onto Spanish as before
    (("es", 0.97), [("es", 0.97), ("gl", 0.01)], False, ["es"]),
    # Galician it hears too (over the veto's floor): language ID's word stands
    (("es", 0.6), [("es", 0.6), ("gl", 0.3)], True, ["gl"]),
    # it hears Portuguese, Galician under the floor, but under the half: the rule stands
    (("pt", 0.4), [("pt", 0.4), ("gl", 0.02), ("es", 0.35)], True, ["gl"]),
])
def test_a_file_language_id_hears_as_galician_and_whisper_as_spanish_is_decoded_in_spanish(
        llms, fake_whisper, detect, probs, on, decoded):  # noqa: F811
    """stt.whisper_main_siblings' check (_doubted_main): VoxPopuli Spanish, session 0 (full suite
    on new80, 2026-11-23): language ID calls 448 of 480 s Galician at 0.92-0.95, Whisper's
    detection hears Spanish at 0.85-0.99 and Galician at 0.003-0.09; with the rule on, the
    vetoes onto Spanish were set aside and 292 s came out in Galician (+5.7 points)."""
    fake_whisper.detect, fake_whisper.probs = detect, probs
    ctx = _ctx([(0.0, 12.0)], _windows([(0, 3, GL), (3, 6, GL), (6, 9, GL), (9, 12, GL)]))
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.stt.whisper_main_siblings = on
    Stt()(ctx)
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls[0] == decoded[0]
    assert {s.language for s in ctx.stt_segments} == set(decoded)
    doubted = [w for w in ctx.warnings if w.code == "STT_MAIN_LANGUAGE_DOUBTED"]
    assert len(doubted) == (1 if on and decoded == ["es"] else 0)
    if doubted:
        assert "'gl'" in doubted[0].message and "'es'" in doubted[0].message


PK, RB = "parakeet:moondream/parakeet-ultra", f"qwen3-asr:{RUMBLE}"
ES_WINDOWS = [(0, 6, {"es": 0.97, "gl": 0.02}), (7, 13, {"gl": 0.95, "es": 0.04}),
              (14, 20, {"es": 0.97, "gl": 0.02}), (21, 27, {"es": 0.97, "gl": 0.02})]


@pytest.mark.parametrize(("heard", "model"), [
    ([("es", 0.9), ("gl", 0.05)], PK), ([("es", 0.3), ("gl", 0.6)], RB), ([("gl", 0.95)], RB)])
def test_a_sister_language_whisper_hears_as_the_file_s_is_on_its_route(llms, fake_whisper, heard, model):  # noqa: F811
    """VoxPopuli Spanish (new99b): pieces heard as Galician went to the model that knows Galician
    only, whatever Whisper's detection said of them, unless the two together gave Spanish 0.8."""
    fake_whisper.probs, fake_whisper.detect = heard, heard[0]
    ctx = _parakeet_ctx([(a, b) for a, b, _p in ES_WINDOWS], _windows(
        [(i, i + 2, p) for a, b, p in ES_WINDOWS for i in np.arange(float(a), b, 2.0)]))
    Stt()(ctx)
    assert {m for t, m in _models(ctx)} == {PK, model}
    if model == PK:  # with the speech around it
        assert len(_models(ctx)) == 1 and {s.language for s in ctx.stt_segments} == {"es"}
    else:
        assert [m for t, m in _models(ctx) if t == 7] == [model]


def test_the_language_whisper_hears_in_place_of_a_doubted_one_has_its_route(llms, fake_whisper):  # noqa: F811
    """A Spanish file language ID calls Galician (``_doubted_main``): the chunks Whisper hears as
    Spanish are Parakeet's, as they would be in a file it calls Spanish."""
    fake_whisper.probs, fake_whisper.detect = [("es", 0.95), ("gl", 0.03)], ("es", 0.95)
    windows = _windows([(i, i + 2, {"gl": 0.97, "es": 0.02}) for i in np.arange(0.0, 20.0, 2.0)])
    ctx = _parakeet_ctx([(0, 9.5), (10, 20)], windows)
    ctx.config.stt.min_forced_language_prob = 0.1
    Stt()(ctx)
    assert "STT_MAIN_LANGUAGE_DOUBTED" in _codes(ctx)
    assert {m for _t, m in _models(ctx)} == {PK}
    assert {s.language for s in ctx.stt_segments} == {"es"}
    # and not in a file it calls Galician with reason
    fake_whisper.probs, fake_whisper.detect = [("gl", 0.8), ("es", 0.15)], ("gl", 0.8)
    ctx = _parakeet_ctx([(0, 9.5), (10, 20)], windows)
    Stt()(ctx)
    assert {m for _t, m in _models(ctx)} == {RB}


def test_a_file_half_galician_to_language_id_is_spanish_when_whisper_hears_spanish(llms, fake_whisper):  # noqa: F811
    """VoxPopuli Spanish, session 2 (new99d): 0.62 Galician, so no file of it to
    ``_main_group``; the pieces the two detectors place between went to its model."""
    def run(heard, *, main=0.6):
        fake_whisper.probs, fake_whisper.detect = heard, heard[0]
        n = round(20 * main / 2)
        ctx = _parakeet_ctx([(0, 9.5), (10, 20)], _windows(
            [(i, i + 2, {"gl": 0.97, "es": 0.02} if k < n else {"es": 0.6, "gl": 0.39})
             for k, i in enumerate(np.arange(0.0, 20.0, 2.0))]))
        ctx.config.stt.min_forced_language_prob = 0.1
        ctx.language.distribution = {"gl": main, "es": round(1 - main, 2)}
        ctx.language.primary = "gl"
        Stt()(ctx)
        return ctx

    spanish = run([("es", 0.9), ("gl", 0.03)])
    assert {m for _t, m in _models(spanish)} == {PK}
    assert "STT_MAIN_LANGUAGE_DOUBTED" not in _codes(spanish)  # its vetoes are as they were
    galician = run([("gl", 0.7), ("es", 0.2)])
    assert RB in {m for _t, m in _models(galician)}


def test_a_piece_of_a_doubted_file_whisper_hears_little_in_is_on_its_route():
    piece, near = stt_mod.Chunk(0.0, 0.7, "gl", [(0.0, 0.7)]), stt_mod._heard_near
    guess = {"gl": 0.956, "es": 0.01}
    piece.heard = {"es": 0.15, "nl": 0.14, "gl": 0.03}
    assert not near(piece, guess, "es") and near(piece, guess, "es", "gl", 0.1)
    assert not near(piece, {"pt": 0.9}, "es", "gl", 0.1)  # not heard as the doubted one
    piece.heard = {"nl": 0.15, "es": 0.14}
    assert not near(piece, guess, "es", "gl", 0.1)
    piece.heard = {"es": 0.4, "gl": 0.13}  # under half of it
    assert near(piece, guess, "es", "gl", 0.1) and not near(piece, guess, "es")
    piece.heard = {"es": 0.4, "gl": 0.25}
    assert not near(piece, guess, "es", "gl", 0.1)


def test_a_piece_of_the_main_language_with_a_sister_s_share_is_on_its_route():
    """VoxPopuli Spanish (route99k): Spanish 0.75, Catalan 0.21 and Whisper's Spanish 0.74 went to
    Whisper, as Parakeet takes no piece a fifth of which is in a language it does not know."""
    piece, near = stt_mod.Chunk(0.0, 3.0, None, [(0.0, 3.0)]), stt_mod._heard_near
    piece.heard = {"es": 0.744, "it": 0.06}
    assert near(piece, {"es": 0.752, "ca": 0.208}, "es")
    piece.heard = {"es": 0.368, "en": 0.16}  # both hear it most
    assert near(piece, {"es": 0.65, "la": 0.2}, "es")
    piece.heard = {"en": 0.4, "es": 0.35}
    assert not near(piece, {"es": 0.65, "ca": 0.3}, "es")
    piece.heard = None
    assert not near(piece, {"es": 0.752, "ca": 0.208}, "es")


def test_a_parakeet_s_chunk_is_labelled_with_one_of_its_languages():
    pk = stt_mod.Route("parakeet", "p", frozenset({"es", "it"}), False)
    def named(language, posterior, route=pk):
        c = stt_mod.Chunk(0.0, 3.0, language, [(0.0, 3.0)], route, posterior)
        stt_mod._name_own(c)
        return c.language
    assert named("gl", {"es": 0.84, "gl": 0.15, "it": 0.01}) == "es"
    assert named("es", {"it": 0.9, "es": 0.1}) == "es"  # one it knows stays
    assert named(None, {"es": 0.9}) is None and named("gl", None) == "gl"
    assert named("gl", {"gl": 0.9, "ca": 0.1}) == "gl"
    assert named("gl", {"es": 0.9}, stt_mod.Route("whisper", "w")) == "gl"
    assert named("gl", {"es": 0.9}, None) == "gl"


def test_a_doubted_file_s_short_pieces_neither_detector_places_are_on_its_route(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """VoxPopuli Spanish, session 1: a second of Spanish, Croatian to the classifier and nothing
    to Whisper (Portuguese 0.19), in a file it calls Galician."""
    def run(short, slip, p=0.2):
        monkeypatch.setattr(FakeWhisper, "detect_language", lambda self, clip, sr: (
            (short, p, [(short, p)]) if len(clip) < 3 * sr else ("es", 0.95, [("es", 0.95), ("gl", 0.03)])))
        ctx = _parakeet_ctx([(0, 9.5), (10, 20), (24, 25.4)], _windows([
            *((i, i + 2, {"gl": 0.97, "es": 0.02}) for i in np.arange(0.0, 20.0, 2.0)), (24.0, 25.4, slip)]))
        ctx.config.stt.min_forced_language_prob = 0.1
        Stt()(ctx)
        assert "STT_MAIN_LANGUAGE_DOUBTED" in _codes(ctx)
        return {m for _t, m in _models(ctx)}

    assert run("pt", {"hr": 0.99}) == run("fr", {"cy": 0.5, "gl": 0.3}) == {PK}
    assert run("cy", {"cy": 0.99}, 0.9) == {PK, Config().stt.model}  # both hear one other language


def test_doubted_main_needs_a_sibling_whisper_hears_in_most_of_the_speech():
    group = ("gl", frozenset({"ca", "es", "gl", "pt"}))
    def chunk(a, b, lang, heard):
        return stt_mod.Chunk(start_sec=a, end_sec=b, language=lang, heard=heard)
    es = {"es": 0.98, "gl": 0.01}
    assert stt_mod._doubted_main(group, [chunk(0, 10, "gl", es), chunk(10, 20, "gl", es)], 0.1) == (
        "es", 20.0, 20.0)
    # in under half of the seconds Whisper hears Galician itself
    assert stt_mod._doubted_main(group, [chunk(0, 10, "gl", es), chunk(10, 25, "gl", {"gl": 0.9, "es": 0.05})],
                                 0.1) is None
    # chunks of another language or without a detection do not count
    assert stt_mod._doubted_main(group, [chunk(0, 10, "es", es), chunk(0, 10, "gl", None)], 0.1) is None
    # Whisper hears a language outside the group, or the sibling under half
    assert stt_mod._doubted_main(group, [chunk(0, 10, "gl", {"fr": 0.95, "gl": 0.01})], 0.1) is None
    assert stt_mod._doubted_main(group, [chunk(0, 10, "gl", {"es": 0.45, "pt": 0.4, "gl": 0.01})], 0.1) is None
    assert stt_mod._doubted_main(None, [chunk(0, 10, "gl", es)], 0.1) is None
    # Norwegian: Whisper's 'no' is the canonical 'nb' (language ID's 'nb'/'nn' vary)
    assert stt_mod._doubted_main(("no", frozenset({"no", "sv", "da", "nn"})),
                                 [chunk(0, 10, "no", {"sv": 0.9, "no": 0.05})], 0.1) == ("sv", 10.0, 10.0)


UR = {"ur": 0.86, "hi": 0.12}


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize(("case", "detect", "probs", "off_calls", "off_qwen"), [
    # the posterior's second language is Hindi: decoded in it too, kept when more probable
    ("alt", ("ur", 0.6), [("ur", 0.6), ("hi", 0.35)], ["ur", "hi"], []),
    # Whisper's detection gives Hindi 0.7, Urdu 0.02: with the classifier's opinion the
    # catch-all chunk is Hindi's (0.83), so it goes to Qwen3-ASR, which writes Devanagari
    ("veto", ("hi", 0.7), [("hi", 0.7), ("ur", 0.02)], [], [("qwen", 6.0, None)]),
])
def test_in_an_urdu_file_whisper_does_not_write_hindi(
        llms, fake_whisper, on, case, detect, probs, off_calls, off_qwen):  # noqa: F811
    """language_id.same_speech_by_file: Hindi and Urdu are one spoken language in two scripts;
    in a file language ID labelled Urdu, the chunk stays Urdu's and Whisper decodes it in Urdu
    only (on: Whisper's veto onto Hindi is dropped as well), not in Devanagari."""
    fake_whisper.detect, fake_whisper.probs = detect, probs
    fake_whisper.logprobs = {"ur": -0.3, "hi": -0.2}
    llms.reply["qwen"] = ("ताहम इसने मजीद कहा", "hi")
    ctx = _ctx([(0.0, 6.0)], _windows([(0, 3, UR), (3, 6, UR)]))
    ctx.config.stt.rescore_language_mass = 0.1
    ctx.config.stt.min_forced_language_prob = 0.1
    ctx.config.language_id.same_speech_by_file = on
    Stt()(ctx)
    calls = [lang for m in fake_whisper.instances for _d, lang in m.calls]
    assert calls == (["ur"] if on else off_calls)
    assert llms.calls == ([] if on else off_qwen)
    assert {s.language for s in ctx.stt_segments} == {"ur" if on else "hi"}
    assert ("STT_LANGUAGE_OVERRIDDEN" in _codes(ctx)) is (not on and case == "alt")


def test_same_speech_maps_the_other_script_onto_the_file_s_one():
    info = stt_mod.S.LanguageInfo
    same = stt_mod._same_speech
    assert same(info(primary="ur", code_switching_detected=False, distribution={"ur": 1.0})) == {
        "hi": "ur"}
    assert same(info(primary="hi", code_switching_detected=False,
                     distribution={"hi": 0.9, "en": 0.1})) == {"ur": "hi"}
    assert same(info(primary="hi", code_switching_detected=True,
                     distribution={"hi": 0.6, "ur": 0.4})) == {}  # both: merge was off
    assert same(info(primary="en", code_switching_detected=False, distribution={"en": 1.0})) == {}
    assert same(None) == {}
    state = stt_mod._Pass(same_speech={"hi": "ur"})
    assert stt_mod._fold_same_speech(state, {"hi": 0.7, "ur": 0.2, "en": 0.1}) == {
        "ur": pytest.approx(0.9), "en": 0.1}
    assert stt_mod._fold_same_speech(stt_mod._Pass(), {"hi": 0.7}) == {"hi": 0.7}
    assert [stt_mod._other_script(state, x, "ur") for x in ("hi", "ur", "en", None)] == [
        True, False, False, False]
    assert not stt_mod._other_script(state, "hi", "en")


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


class HeardInTurn(BatchWhisper):
    """BatchWhisper that hears `turn[k]` in the k-th clip it is asked about (the last one in those after)."""

    turn: ClassVar[list[tuple[str, float]]] = [("es", 0.9)]

    def detect_languages(self, clips, sr, *, ahead=None):
        n = len(self.detected)
        super().detect_languages(clips, sr, ahead=ahead)
        of = [self.turn[min(n + k, len(self.turn) - 1)] for k in range(len(clips))]
        return [(lang, p, [(lang, p), ("gl" if lang == "es" else "es", round(0.95 - p, 2))]) for lang, p in of]


def _one_way(fake, monkeypatch, turn, few, *, fail=frozenset()):
    """Some 80 sentences (26 chunks) language ID calls Galician; Whisper hears `turn` in them."""
    monkeypatch.setattr(M, "Whisper", HeardInTurn)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", set(fail))
    monkeypatch.setattr(HeardInTurn, "turn", turn)
    fake.instances.clear()
    regions = [(8.0 * k, 8.0 * k + 5 + (k % 3)) for k in range(80)]
    ctx = _parakeet_ctx(regions, _windows([
        (a + i, min(a + i + 2, b), {"gl": 0.95, "es": 0.04})
        for a, b in regions for i in np.arange(0.0, b - a, 2.0)]), duration=645.0)
    ctx.config.stt.detect_few, ctx.config.stt.min_forced_language_prob = few, 0.1
    Stt()(ctx)
    asked = [m for m in fake.instances if m.groups]
    return ctx, (asked[0] if asked else None)


def test_a_file_whisper_hears_one_way_in_is_asked_about_a_few_of_its_chunks(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """stt.detect_few: VoxPopuli Spanish (200 utterances) was asked about in 317 chunks, 52 of the 74 s."""
    ctx, whisper = _one_way(fake_whisper, monkeypatch, [("es", 0.9)], 0)
    assert len(whisper.detected) > 20  # each of them
    few, some = _one_way(fake_whisper, monkeypatch, [("es", 0.9)], 8)
    assert [len(g) for g in some.groups] == [4, 4] and set(some.detected) <= set(whisper.detected)
    assert some.aheads == [some.groups[1], None]
    for c in (ctx, few):  # and what comes of it is the same
        assert {m for _t, m in _models(c)} == {PK} and "STT_MAIN_LANGUAGE_DOUBTED" in _codes(c)
        assert {s.language for s in c.stt_segments} == {"es"}
    assert _models(ctx) == _models(few)


@pytest.mark.parametrize(("turn", "asked"), [
    ([("gl", 0.9)], "few"),
    ([("gl", 0.9)] * 3 + [("es", 0.9)] + [("gl", 0.9)], "few"),  # one of eight, as language ID hears the others
    ([("gl", 0.9)] * 3 + [("es", 0.9)] * 2 + [("gl", 0.9)], "all"),  # two
    ([("es", 0.9)] * 3 + [("gl", 0.9)] + [("es", 0.9)], "all"),  # one, and the others not as language ID
    ([("es", 0.9)] * 7 + [("es", 0.4)], "all"),  # one not heard well
    ([("fr", 0.9)], "all"),  # no sister of it
])
def test_a_file_whisper_hears_two_ways_in_is_asked_about_in_all_its_chunks(
        llms, fake_whisper, monkeypatch, turn, asked):  # noqa: F811
    _ctx0, every = _one_way(fake_whisper, monkeypatch, turn, 0)
    ctx, whisper = _one_way(fake_whisper, monkeypatch, turn, 8)
    assert len(whisper.detected) in ((8, 9) if asked == "few" else (len(every.detected),))  # none of them twice
    if turn[0][0] == "gl":
        of = [m for _t, m in _models(ctx)]
        assert of.count(RB) > 0.9 * len(of)


BE, RU = {"be": 0.8, "ru": 0.15, "uk": 0.04}, {"ru": 0.95, "uk": 0.03, "be": 0.002}
BE_MODEL = "parakeet:nvidia/stt_be_fastconformer_hybrid_large_pc"


def _heard_belarusian(fake, monkeypatch, heard, few=8, sentences=80, post=None, some=None, of=10, n=2):
    """Sentences language ID calls Belarusian (`n` of each `of` `some`), in which Whisper hears `heard` in turn."""
    class Hears(BatchWhisper):
        def detect_languages(self, clips, sr, *, ahead=None):
            n = len(self.detected)
            super().detect_languages(clips, sr, ahead=ahead)
            of = [heard[(n + k) % len(heard)] for k in range(len(clips))]
            return [(max(h, key=h.get), max(h.values()), list(h.items())) for h in of]

    monkeypatch.setattr(M, "Whisper", Hears)
    monkeypatch.setattr(BatchWhisper, "fail_sizes", set())
    fake.instances.clear()
    regions = [(8.0 * k, 8.0 * k + 5 + (k % 3)) for k in range(sentences)]
    ctx = _parakeet_ctx(regions, _windows([
        (a + i, min(a + i + 2, b), some if some and k % of < n else post or {"be": 0.97, "ru": 0.02})
        for k, (a, b) in enumerate(regions) for i in np.arange(0.0, b - a, 2.0)]), duration=8.0 * sentences + 5)
    ctx.config.stt.detect_few, ctx.config.stt.min_forced_language_prob = few, 0.1
    Stt()(ctx)
    return [m for _t, m in _models(ctx)], sum(len(m.detected) for m in fake.instances if m.groups)


def test_belarusian_that_whisper_often_mistakes_stays_with_its_model(llms, fake_whisper, monkeypatch):  # noqa: F811
    each, all_of_them = _heard_belarusian(fake_whisper, monkeypatch, [RU, BE], few=0)
    assert set(each) > {BE_MODEL} and all_of_them > 20  # some read by others
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [RU, BE])
    assert set(models) == {BE_MODEL} and asked == 8
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [RU, RU, BE], sentences=9)
    assert set(models) == {BE_MODEL} and asked == 3  # few: all are heard
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [RU])  # Russian to language ID's Belarusian
    assert BE_MODEL not in models
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [RU, BE], some={"ru": 0.95, "be": 0.04})
    assert asked > 8 and set(models) > {BE_MODEL}  # a fifth of the file in Russian: each is asked about


def test_belarusian_whisper_hears_as_russian_is_its_models_when_that_is_as_sure(llms, fake_whisper, monkeypatch):  # noqa: F811
    """FLEURS Belarusian, two sessions of twelve: Whisper hears Russian at 0.94."""
    asked, sure = [], {"be": -0.06, "pk": -0.05}

    class Sure(FakeParakeet):
        @classmethod
        def load(cls, repo, **kw):
            made = super().load(repo, **kw)
            made.repo = repo
            return made

        def sureness(self, clips, sr):
            asked.append((self.repo, len(clips)))
            if sure["be"] == "fails":
                raise RuntimeError("CUDA out of memory")
            return [(sure["be" if "_be_" in self.repo else "pk"] * 40, 40) for _ in clips]

    monkeypatch.setattr(parakeet, "Parakeet", Sure)
    models, heard = _heard_belarusian(fake_whisper, monkeypatch, [RU])
    assert set(models) == {BE_MODEL} and heard == 8
    assert asked == [(BE_MODEL.split(":")[1], 8), (PK.split(":")[1], 8)]
    sure["be"] = -0.1  # Russian
    asked.clear()
    models, heard = _heard_belarusian(fake_whisper, monkeypatch, [RU])
    assert BE_MODEL not in models and len(asked) == 2
    sure["be"] = "fails"
    models, _ = _heard_belarusian(fake_whisper, monkeypatch, [RU])
    assert BE_MODEL not in models
    asked.clear()
    models, _ = _heard_belarusian(fake_whisper, monkeypatch, [RU, BE])  # Whisper hears some Belarusian: not asked
    assert set(models) == {BE_MODEL} and asked == []
    models, _ = _heard_belarusian(fake_whisper, monkeypatch, [RU], some={"ru": 0.95, "be": 0.04})
    assert asked == []  # a fifth of the file in Russian to language ID


def test_russian_that_is_belarusian_to_language_id_here_and_there_is_asked_about_in_a_few(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """FLEURS Russian: 0.52 Russian and 0.48 Belarusian to language ID, Russian to Whisper in every piece."""
    ru, be = {"ru": 0.95, "be": 0.04}, {"be": 0.97, "ru": 0.02}
    half = {"post": ru, "some": be, "of": 9, "n": 4, "sentences": 160}
    each, all_of_them = _heard_belarusian(fake_whisper, monkeypatch, [RU], few=0, **half)
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [RU], **half)
    assert models == each and set(models) == {PK} and asked < all_of_them
    # Whisper hears some Belarusian too
    models, asked = _heard_belarusian(fake_whisper, monkeypatch, [{"ru": 0.9, "be": 0.08}], **half)
    assert asked > 8


def test_what_is_heard_by_and_large_in_a_file():
    def of(main, heard, **share):
        ctx = types.SimpleNamespace(language=types.SimpleNamespace(primary=main, distribution=share))
        return stt_mod._by_and_large(ctx, main, heard)

    assert of("be", [RU, BE, {}], be=0.95, ru=0.05) == pytest.approx({"ru": 0.55, "uk": 0.035, "be": 0.401})
    assert of("be", [RU, BE], be=0.85, ru=0.15) is None and of("be", [RU] * 4 + [BE], be=1.0) is None
    assert of("ru", [BE], ru=1.0) is None and of("be", [], be=1.0) is None and of("be", [{}], be=1.0) is None
    sr = {"sr": 0.5, "hr": 0.3, "bs": 0.2}
    assert of("sr", [sr], sr=0.7, hr=0.15, bs=0.1, sl=0.05) == sr and of("sr", [sr], sr=0.7, sl=0.3) is None


def test_detection_of_a_few_chunks_that_fails_asks_about_each(llms, fake_whisper, monkeypatch):  # noqa: F811
    ctx, whisper = _one_way(fake_whisper, monkeypatch, [("es", 0.9)], 8, fail={4})
    assert len(whisper.detected) > 20 and {len(g) for g in whisper.groups} == {1, 2, 4}
    assert {m for _t, m in _models(ctx)} == {PK}


def test_which_chunks_are_heard_first_and_which_may_be_as_they_are():
    def chunk(a, b, **post):
        return stt_mod.Chunk(a, b, None, [(a, b)], posterior=post)

    def file(primary, **share):
        return types.SimpleNamespace(language=types.SimpleNamespace(primary=primary, distribution=share))

    gl = [chunk(10.0 * k, 10.0 * k + 3 + k % 2, gl=0.9, es=0.08) for k in range(16)]
    other = chunk(200, 206, en=0.9, es=0.05)  # not of the family
    piece = chunk(210, 211.5, en=0.9)  # two seconds or less
    first, others = stt_mod._alike(file("gl", gl=0.7, es=0.2, en=0.1), [*gl, other, piece], 8)
    assert [c.start_sec for c in first] == [10.0 * k for k in range(1, 16, 2)]  # the longest of each part
    assert [id(c) for c in others] == [id(c) for c in [*gl[::2], piece]]
    none = ([], [])
    assert stt_mod._alike(file("gl", gl=0.5, es=0.2, en=0.3), gl, 8) == none  # 70 % of it in the family
    assert stt_mod._alike(file("de", de=1.0), gl, 8) == none
    assert stt_mod._alike(file("gl", gl=1.0), gl[:15], 8) == none
    be = [chunk(10.0 * k, 10.0 * k + 3, be=0.9, ru=0.08) for k in range(3)]
    assert stt_mod._alike(file("be", be=1.0), be, 8) == (be, []) and stt_mod._alike(file("be", be=1.0), be, 0) == none
    assert stt_mod._alike(file("gl", gl=1.0), gl, 0) == none
    assert stt_mod._alike(types.SimpleNamespace(language=None), gl, 8) == none
    many = [chunk(10.0 * k, 10.0 * k + 3, gl=0.9, es=0.08) for k in range(160)]
    assert len(stt_mod._alike(file("gl", gl=1.0), many, 8)[0]) == 20  # an eighth of them


def test_what_a_few_chunks_are_heard_as():
    alike = stt_mod._all_alike
    es, gl = {"es": 0.9, "gl": 0.1}, {"gl": 0.8, "es": 0.2}
    top, mass = alike("gl", [es] * 8)
    assert top == "es" and mass == pytest.approx(es)
    assert alike("gl", [gl] * 7 + [es])[0] == "gl" and alike("gl", [gl] * 6 + [es] * 2) is None
    assert alike("gl", [es] * 7 + [gl]) is None
    assert alike("gl", [{"fr": 0.9}] * 8) is None and alike("gl", [{"es": 0.45, "pt": 0.4}] * 8) is None
    assert alike("gl", [{}] * 8) is None and alike("gl", []) is None


class Indic(FakeParakeet):
    """IndicConformer: its output layers say `says`."""

    says: ClassVar[str] = "or"
    asked: ClassVar[list] = []
    became: ClassVar[list[str]] = []

    def language_scores(self, clips, sr, langs):
        if self.says == "fails":
            raise RuntimeError("CUDA out of memory")
        Indic.asked.append(([round(len(c) / sr, 1) for c in clips], langs))
        return [{k: (-10.0 if k == self.says else -20.0, 10) for k in langs} for _ in clips]

    def become(self, lang):
        Indic.became.append(lang)


def _indic(monkeypatch, says, post, regions=((0, 9), (10, 29), (30, 34))):
    monkeypatch.setattr(parakeet, "Parakeet", Indic)
    monkeypatch.setattr(Indic, "says", says)
    Indic.asked, Indic.became = [], []
    FakeLlm.loads = []
    ctx = _parakeet_ctx(list(regions), _windows([
        (a + i, min(a + i + 2, b), post[k % len(post)]) for k, (a, b) in enumerate(regions)
        for i in np.arange(0.0, b - a, 2.0)]))
    Stt()(ctx)
    return ctx, {m.split("#")[-1] for _t, m in _models(ctx)}


AS = {"as": 0.95, "bn": 0.04}


def test_odia_is_heard_by_the_layers_of_the_model_that_knows_it(llms, fake_whisper, monkeypatch):  # noqa: F811
    """stt.hear_odia: FLEURS Odia was read as Assamese, which language ID, without Odia, hears it as."""
    ctx, langs = _indic(monkeypatch, "or", [AS])
    assert langs == {"or"} and {s.language for s in ctx.stt_segments} == {"or"}
    assert Indic.asked == [([9.0, 15.0, 4.0], ["as", "or"])] and Indic.became == ["or"]
    assert llms.loads == ["parakeet"] and not fake_whisper.instances  # loaded once; nothing else is asked
    assert ctx.language.primary == "or" and ctx.language.distribution == {"or": 1.0}
    assert [s.language for s in ctx.language.segments] == ["or"]
    (warned,) = [w for w in ctx.warnings if w.code == "LANGUAGE_RELABELLED"]
    assert "'as'" in warned.message and "or -1.00, as -2.00" in warned.message
    # scattered over several of them, none for 80 %
    some = [{"ne": 0.9, "as": 0.08}, {"as": 0.85, "bn": 0.1}, {"bn": 0.95}]
    ctx, langs = _indic(monkeypatch, "or", some, regions=((0, 9), (10, 19), (20, 29), (30, 38)))
    assert langs == {"or"} and set(Indic.asked[0][1]) == {"ne", "as", "bn", "or"}


def test_a_file_of_another_language_of_india_stays_its_own(llms, fake_whisper, monkeypatch):  # noqa: F811
    ctx, langs = _indic(monkeypatch, "as", [AS])
    assert langs == {"as"} and Indic.became == [] and ctx.language.primary == "as"
    assert llms.loads == ["parakeet"] and "LANGUAGE_RELABELLED" not in _codes(ctx)
    ctx, langs = _indic(monkeypatch, "fails", [AS])
    assert langs == {"as"} and Indic.became == []
    for post in ([{"bn": 0.97}], [{"te": 0.9, "kn": 0.05}], [AS, {"en": 0.97}]):  # not in question
        ctx, langs = _indic(monkeypatch, "or", post)
        assert Indic.asked == [] and "or" not in langs
    ctx = _parakeet_ctx([(0, 9)], _windows([(i, i + 2, AS) for i in np.arange(0.0, 9.0, 2.0)]))
    ctx.config.stt.hear_odia = False
    Stt()(ctx)
    assert Indic.asked == [] and ctx.language.primary == "as"


def test_which_language_the_layers_say():
    def scores(*of):
        return [dict(zip(("or", "as", "bn"), x, strict=True)) for x in of]

    sure, other, none = ((-1, 10), (-2, 10), (-3, 10)), ((-2, 10), (-1, 10), (-3, 10)), ((0, 0), (-2, 10), (-3, 10))
    assert stt_mod._surest_of(scores(sure, sure, sure, other), "or")
    assert not stt_mod._surest_of(scores(sure, sure, other, other), "or")
    assert not stt_mod._surest_of(scores(sure, other, other, other), "or")
    assert not stt_mod._surest_of([], "or") and not stt_mod._surest_of(scores(none), "or")
    assert stt_mod._surest_of(scores(other), "as")
    regions = [SpeechRegion(10.0 * k, 10.0 * k + 3 + (k % 3)) for k in range(24)]
    assert stt_mod._some_speech(regions) == [(10.0 * k, 10.0 * k + 5) for k in range(2, 24, 3)]
    assert stt_mod._some_speech([SpeechRegion(1, 40)]) == [(1, 16)]
    assert stt_mod._some_speech([]) == []


def test_a_few_chunks_are_heard_first_by_default():
    from audioanalizer.config import SttConfig

    assert SttConfig().detect_few == 8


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


def test_several_texts_are_aligned_in_one_pass():
    """Each one's inputs as its own call makes them, padded on the right without a mask."""
    torch = pytest.importorskip("torch")
    seen = []

    class Processor:
        tokenizer = types.SimpleNamespace(pad_token_id=3, eos_token_id=2)
        feature_extractor = types.SimpleNamespace(padding_value=0.0)

        def prepare_forced_aligner_inputs(self, audio, transcript, language):
            assert language is None
            n, frames = 2 + len(transcript.split()), len(audio) // 160
            return {"input_ids": torch.full((1, n), n), "attention_mask": torch.ones(1, n, dtype=torch.long),
                    "input_features": torch.full((1, 4, frames), 0.5), "input_features_mask": torch.ones(1, frames, dtype=torch.long)
                    }, [transcript.split()]

        def decode_forced_alignment(self, *, logits, input_ids, word_lists, timestamp_token_id):
            assert timestamp_token_id == 7 and input_ids.shape[0] == len(word_lists)
            return [[{"text": w, "start_time": float(logits[r]), "end_time": k} for k, w in enumerate(words)] for r, words in enumerate(word_lists)]

    class Model:
        device, dtype = "cpu", torch.float32
        config = types.SimpleNamespace(timestamp_token_id=7)

        def __call__(self, *, use_cache, **kw):
            assert use_cache is False
            seen.append(kw)
            return types.SimpleNamespace(logits=torch.arange(len(kw["input_ids"])))

    aligner = M.QwenAligner(Processor(), Model(), "cpu")
    items = [(np.zeros(1600 * k, np.float32), text, "ko") for k, text in ((10, "하나 둘 셋"), (20, "..."), (5, "하나"), (10, ""))]
    got = aligner.align_many(items, SR)
    assert [[o["text"] for o in one] for one in got] == [["하나", "둘", "셋"], ["..."], ["하나"], []]
    assert [one[0]["start_time"] for one in got[:3]] == [0.0, 1.0, 2.0]
    (kw,) = seen
    assert set(kw) == {"input_ids", "input_features", "input_features_mask"}
    assert kw["input_ids"].tolist() == [[5] * 5, [3] * 5, [3] * 5]  # the second and third padded with id 3
    assert kw["input_features"].shape == (3, 4, 200) and kw["input_features_mask"].sum(-1).tolist() == [100, 200, 50]
    assert aligner.align_many([(items[0][0], "", "ko")], SR) == [[]] and len(seen) == 1


def test_segments_the_aligner_takes_are_aligned_several_in_a_pass():
    calls = []

    class Aligner:
        BATCH, device = 2, "cuda"

        def align_many(self, items, sr):
            calls.append([(len(c) / sr, t, lang) for c, t, lang in items])
            if any(t == "fails" for _c, t, _l in items):
                raise RuntimeError("out of memory")
            return [[{"text": t, "start_time": 0.0, "end_time": 1.0}] for _c, t, _l in items]

    def seg(a, b, text, language="ko"):
        return SttSegment(a, b, text, language, None, None)

    audio = np.zeros(60 * SR, np.float32)
    segs = [seg(0, 2, "하나"), seg(3, 13, "둘"), seg(14, 15, "xin", "vi"), seg(16, 21, "cafe\u0301", "fr"), seg(22, 23, "fails"), seg(24, 25, "셋")]
    got = stt_mod._aligned_ahead(Aligner(), segs, audio)
    assert calls == [[(10.0, "둘", "ko"), (5.0, "café", "fr")], [(2.0, "하나", "ko"), (1.0, "fails", "ko")]]  # one left over: alone
    assert list(got) == [id(segs[1]), id(segs[3])]
    cpu = Aligner()
    cpu.device = "cpu"
    assert stt_mod._aligned_ahead(cpu, segs, audio) == {} and stt_mod._aligned_ahead(object(), segs, audio) == {}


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
    assert M.qwen_language_code("Klingon") is None and M.qwen_language_code("ko") == "ko"
    assert "tl" in M.QWEN3_ASR_LANGUAGES
    more = M._MORE_NAMES[RUMBLE]  # what Rumble can be told besides
    assert M.qwen_language_code("Serbian") is None
    assert M.qwen_language_code("Serbian", more) == "sr" and M.qwen_language_code("is", more) == "is"
    assert not set(more) & M.QWEN3_ASR_LANGUAGES


def test_a_model_is_told_the_languages_it_has_names_for():
    told = []

    class Proc:
        def apply_transcription_request(self, audio, language, prompt):
            told.append(language)
            return _Feat()

        def decode(self, ids, return_format):
            return {"transcription": "x"}

    class _Feat(dict):
        def to(self, *_a):
            return self

    q = M.QwenAsr(Proc(), types.SimpleNamespace(device="cpu", dtype=None), "cpu")
    clip = np.zeros(SR, np.float32)
    assert [q._inputs(clip, x, [])[1] for x in ("ko", "tl", "sr", None)] == ["Korean", "Filipino", None, None]
    q.names = {**q.names, **M._MORE_NAMES[RUMBLE]}
    assert q._inputs(clip, "sr", [])[1] == "Serbian" and told[-1] == "Serbian"
    assert q._result([], 1, "Serbian", None).language == "sr"
    assert M.QwenAsr.names is M._QWEN_NAMES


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
    post = _posterior(Row(logp), labels, "en", 0.7)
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


@pytest.mark.parametrize("batch", [None, 12, 3])
def test_the_parts_of_several_sparse_chunks_are_decoded_together(llms, monkeypatch, batch):
    _rate_llm(monkeypatch, {22.0: 26})
    sizes: list[list[float]] = []

    def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
        sizes.append([round(len(c) / sr, 3) for c in clips])
        return [self.transcribe(c, sr, language=x, keywords=keywords, max_new_tokens=max_new_tokens)
                for c, x in zip(clips, languages, strict=True)]

    if batch:
        monkeypatch.setattr(FakeLlm, "transcribe_many", transcribe_many, raising=False)
    regions = [*_READ_TWICE, (130.0, 140.0), (141.0, 152.0)]
    ctx = _ctx(regions, _windows([(0.0, 155.0, EN)]), duration=155.0)
    ctx.config.stt.sparse_redecode_ratio, ctx.config.stt.llm_batch = 0.75, batch
    Stt()(ctx)
    assert _codes(ctx).count("STT_SPARSE_REDECODED") == 2
    assert _words(ctx, 105.0, 127.0) == _words(ctx, 130.0, 152.0) == 25 + 28
    again = [s for s in sizes if max(s) < 15]
    assert again == {None: [], 12: [[10.0, 11.0, 10.0, 11.0]], 3: [[10.0, 11.0, 10.0]]}[batch]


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


@pytest.mark.parametrize("ahead", [True, False])
def test_detections_encoding_reaches_the_catch_all_whisper(
        llms, fake_whisper, monkeypatch, ahead):  # noqa: F811
    """The chunk detection encoded is decoded from that encoding (the same samples), on detection's
    own Whisper before Qwen3-ASR loads, or (never now) on one loaded again after it."""
    ctx = _welsh_then_korean(monkeypatch, fake_whisper)
    if not ahead:
        monkeypatch.setattr(Stt, "_decode_on_detection", lambda *a, **k: {})
    Stt()(ctx)
    detector, decoder = fake_whisper.instances[0], fake_whisper.instances[-1]
    assert len(fake_whisper.instances) == (1 if ahead else 2)
    assert detector.detected == [6.0] and llms.loads == ["qwen"]
    assert len(decoder.seeded) == 1 and np.array_equal(decoder.seeded[0], detector.last)
    assert np.array_equal(decoder.decoded[0], decoder.seeded[0])
    assert {s.model for s in ctx.stt_segments if s.start_sec < 6.0} == {"openai/whisper-large-v3"}


def test_no_encoding_is_kept_past_the_limit(llms, fake_whisper, monkeypatch):  # noqa: F811
    monkeypatch.setattr(stt_mod, "_KEPT_ENCODINGS", 0)
    ctx = _welsh_then_korean(monkeypatch, fake_whisper)
    Stt()(ctx)
    (whisper,) = fake_whisper.instances
    assert whisper.seeded == [] and len(whisper.decoded) == 1


# --------------------------------------- the catch-all's chunks decoded on detection's Whisper


def _everything(ctx, stage):
    """What a run of the stage leaves: the transcript, the warnings in order, the models."""
    segs = [(s.start_sec, s.end_sec, s.text, s.language, s.model, s.avg_logprob,
             [(w.text, w.start_sec, w.end_sec, w.confidence) for w in s.words]) for s in ctx.stt_segments]
    assert not stage._models and stage._idle is None
    return (segs, [(w.code, w.message, w.start_sec, w.end_sec) for w in ctx.warnings],
            [i.model_dump() for i in ctx.pipeline_info.stt_models], ctx.language.model_dump(),
            dict(ctx.stt_model_used))


def _both_ways(monkeypatch, fake_whisper, make):  # noqa: F811
    """(what the stage leaves, its Whisper instances) with the chunks decoded on detection's
    Whisper, and as before, at their route's turn."""
    out = []
    for ahead in (True, False):
        FakeLlm.calls, FakeLlm.loads, fake_whisper.instances = [], [], []
        with monkeypatch.context() as m:
            if not ahead:
                m.setattr(Stt, "_decode_on_detection", lambda *a, **k: {})
            ctx, stage = make(), Stt()
            stage(ctx)
        out.append((_everything(ctx, stage), list(fake_whisper.instances), list(FakeLlm.loads)))
    return out


def test_the_catch_all_s_chunks_run_on_detection_s_whisper_and_leave_the_same(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """English on Granite, Korean on Qwen3-ASR, Welsh (both detectors hear it) on the catch-all:
    one Whisper load instead of two, the same transcript, warnings and models."""
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]

    def make():
        return _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)], _windows(
            [(0, 3, EN), (3, 6, EN), (7, 10, KO), (10, 13, KO),
             (14, 17, {"en": 0.6, "cy": 0.38}), (17, 20, {"en": 0.55, "cy": 0.43})]))

    (new, whispers, loads), (old, before, loads_old) = _both_ways(monkeypatch, fake_whisper, make)
    assert new == old and loads == loads_old == ["granite", "qwen"]
    assert len(whispers) == 1 and len(before) == 2
    assert whispers[0].calls == before[1].calls and before[0].calls == []
    assert len(whispers[0].calls) == 1


def test_a_chunk_that_fails_on_detection_s_whisper_fails_at_its_turn(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """A loop and a CUDA error on it, beside a Korean loop passed on to the catch-all (a new load
    for that one alone): the same warnings in the same order, the same kept text; the Korean's
    warning comes before the Welsh chunks'."""
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    real = FakeWhisper.transcribe

    def transcribe(self, clip, sr, **kw):
        dur = len(clip) / sr
        if abs(dur - 25.0) < 0.01:
            self.calls.append((dur, kw["language"]))
            raise RuntimeError("CUDA out of memory")
        out = real(self, clip, sr, **kw)
        if abs(dur - 27.0) < 0.01:
            out = replace(out, text="la " * 60, words=[])
        return out

    monkeypatch.setattr(FakeWhisper, "transcribe", transcribe)
    llms.reply["qwen"] = ("네 " * 60, "ko")  # a loop: on to the catch-all
    welsh = {"en": 0.6, "cy": 0.38}

    def make():
        regions = [(0.0, 6.0), (10.0, 35.0), (40.0, 67.0), (70.0, 96.0)]
        return _ctx(regions, _windows([(0, 3, KO), (3, 6, KO)] + [
            (float(t), min(b, t + 2.5), welsh) for a, b in regions[1:] for t in np.arange(a, b, 2.5)]),
            duration=100.0)

    (new, whispers, _loads), (old, before, _) = _both_ways(monkeypatch, fake_whisper, make)
    assert new == old
    codes = [c for c, *_ in new[1]]
    assert codes.count("BACKEND_FALLBACK") >= 3  # the Korean loop, the Welsh loop, the error
    korean = next(i for i, w in enumerate(new[1]) if "qwen" in w[1] and w[0] == "BACKEND_FALLBACK")
    failed = [i for i, w in enumerate(new[1]) if w[0] == "BACKEND_FALLBACK" and w[2] in (10.0, 40.0)]
    assert len(failed) == 2 and all(korean < i for i in failed)
    assert "RuntimeError: CUDA out of memory" in new[1][failed[0]][1]
    assert "Error" not in new[1][failed[1]][1]  # the loop
    # detection's decodes the Welsh; the one loaded again only what Qwen3-ASR passed on
    assert len(whispers) == len(before) == 2
    assert [round(d) for d, _ in whispers[0].calls] == [25, 27, 26]
    assert [round(d) for d, _ in whispers[1].calls] == [6]


def test_every_chunk_failed_on_detection_s_whisper_loads_no_other(llms, fake_whisper, monkeypatch):  # noqa: F811
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]

    def transcribe(self, clip, sr, **kw):
        self.calls.append((len(clip) / sr, kw["language"]))
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(FakeWhisper, "transcribe", transcribe)

    def make():
        return _ctx([(0.0, 6.0), (7.0, 13.0)], _windows([(0, 3, KO), (3, 6, KO)] + [
            (7, 10, {"en": 0.6, "cy": 0.38}), (10, 13, {"en": 0.55, "cy": 0.43})]))

    (new, whispers, _), (old, before, _) = _both_ways(monkeypatch, fake_whisper, make)
    assert new == old and len(whispers) == 1 and len(before) == 2
    assert [c for c, *_ in new[1]].count("BACKEND_FALLBACK") == 1


def test_a_sparse_chunk_of_detection_s_whisper_loads_it_for_its_parts(
        llms, fake_whisper, monkeypatch):  # noqa: F811
    """Six Welsh chunks, one with too few words: found at the route's turn, as before, its parts
    decoded on the Whisper loaded for them; none loaded when none is found."""
    from tests.test_stt import _rate_whisper

    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    regions = [(0.0, 6.0)] + [(a + 10.0, b + 10.0) for a, b in _READ_TWICE]

    def make():
        windows = [(0, 3, KO), (3, 6, KO)]
        for a, b in regions[1:]:
            windows += [(t, min(b, t + 2.5), {"en": 0.55, "cy": 0.43}) for t in np.arange(a, b, 2.5)]
        ctx = _ctx(regions, _windows(windows), duration=140.0)
        ctx.config.stt.sparse_redecode_ratio = 0.75
        ctx.config.stt.redecode_minority = False
        return ctx

    for sparse, loads in (({22.0: 5}, 2), ({}, 1)):
        _rate_whisper(monkeypatch, sparse)
        (new, whispers, _), (old, before, _) = _both_ways(monkeypatch, fake_whisper, make)
        assert new == old
        assert len(whispers) == loads and len(before) == 2
        assert ("STT_SPARSE_REDECODED" in [c for c, *_ in new[1]]) is bool(sparse)
        if sparse:
            assert [round(d, 1) for d, _ in whispers[1].calls] == [10.0, 11.0]
            assert [c for w in whispers for c in w.calls] == [c for w in before for c in w.calls]


def test_a_whisper_route_that_runs_first_runs_as_before(llms, fake_whisper, monkeypatch):  # noqa: F811
    """Swedish (a Whisper tier before the others) and a doubted chunk: the routes of detection's
    Whisper run first on it, nothing ahead of its turn."""
    fake_whisper.detect, fake_whisper.probs = ("cy", 0.8), [("cy", 0.8), ("en", 0.15)]
    seen = []
    real = Stt._decode_on_detection

    def spy(self, *a, **k):
        out = real(self, *a, **k)
        seen.append(len(out))
        return out

    monkeypatch.setattr(Stt, "_decode_on_detection", spy)
    sv = {"sv": 0.97}
    ctx = _ctx([(0.0, 6.0), (7.0, 13.0), (14.0, 20.0)], _windows(
        [(0, 3, sv), (3, 6, sv), (7, 10, KO), (10, 13, KO),
         (14, 17, {"en": 0.6, "cy": 0.38}), (17, 20, {"en": 0.55, "cy": 0.43})]))
    ctx.config.stt.tiers.pop(0)  # Swedish files' own Whisper
    Stt()(ctx)
    assert seen == [0] and len(fake_whisper.instances) == 1
    assert len(fake_whisper.instances[0].calls) == 2


# --------------------------------------------------------------------- Parakeet's tier

ULTRA = "parakeet:moondream/parakeet-ultra"


def _parakeet_ctx(regions, windows, **kw):
    ctx = _ctx(regions, windows, **kw)
    ctx.config.stt.tiers = Config().stt.tiers
    return ctx


def test_parakeet_decodes_its_languages_together_with_words_already_timed(llms):
    de = {"de": 0.95, "en": 0.03}
    ctx = _parakeet_ctx([(0, 10), (11, 20), (21, 29), (30, 40)], _windows(
        [(i, i + 2, EN if i < 20 else de) for i in np.arange(0.0, 40.0, 2.0)]))
    Stt()(ctx)
    assert llms.loads == ["parakeet"] and FakeAligner.loads == 0
    assert FakeParakeet.batches == [len(llms.calls)] and len(llms.calls) >= 2
    assert {m for _t, m in _models(ctx)} == {ULTRA}
    assert {s.language for s in ctx.stt_segments} == {"en", "de"}  # the router's
    assert all((s.start_sec < 20.5) == (s.language == "en") for s in ctx.stt_segments)
    for s in ctx.stt_segments:
        assert [w.text.strip() for w in s.words] == ["Good", "morning,", "everyone."]
        assert s.start_sec <= s.words[0].start_sec <= s.words[-1].end_sec <= s.end_sec
        assert s.words[0].confidence == pytest.approx(0.9)
    (info,) = [i for i in ctx.pipeline_info.stt_models if i.model == "moondream/parakeet-ultra"]
    assert info.name == "parakeet-tdt" and set(info.languages) == {"en", "de"}
    assert not {"STT_NO_WORD_TIMINGS", "BACKEND_FALLBACK"} & set(_codes(ctx))


def _speech(*spans, route="parakeet", language="en"):
    """A chunk of the pieces `spans`."""
    return stt_mod.Chunk(spans[0][0], spans[-1][1], language, list(spans), Route(route, "m"))


def _clips(chunks, every=None, duration=1000.0, **kw):
    cfg = Config().stt.model_copy(update={"parakeet_pause_sec": 1.0, "parakeet_margin_sec": 0.25, **kw})
    return stt_mod.speech_clips(chunks, every or chunks, duration, cfg)


def test_parakeets_clips_are_neighbouring_speech_up_to_a_pause():
    a, b, c = _speech((1, 4), (4.5, 9)), _speech((9.5, 11), language="de"), _speech((12, 14), (14.9, 16))
    one, two = _clips([c, a, b])  # whatever the languages, whatever the order
    assert [p[:2] for p in one.pieces] == [(1, 4), (4.5, 9), (9.5, 11)]
    assert (one.start_sec, one.end_sec) == (0.75, 11.25)
    assert one.parts() == [(a, 9.25 - 0.75), (b, 11.25 - 0.75)]
    assert (two.start_sec, two.end_sec) == (11.75, 16.25) and [p[0] for p in two.parts()] == [c]
    assert len(_clips([a, b, c], parakeet_pause_sec=1.01)) == 1
    assert len(_clips([a, b, c], parakeet_pause_sec=0.5)) == 5


def test_a_model_of_one_language_has_clips_of_its_own():
    a, b = _speech((3, 6), (7.5, 9)), _speech((12, 14))
    cfg = Config().stt.model_copy(update={"parakeet_pause_sec": 1.0, "parakeet_margin_sec": 0.25,
                                          "own_pause_sec": 1.9, "own_margin_sec": 2.0})
    theirs = stt_mod.speech_clips([a, b], [a, b], 100.0, cfg)
    mine = stt_mod.speech_clips([a, b], [a, b], 100.0, cfg, own=True)
    assert [(c.start_sec, c.end_sec) for c in theirs] == [(2.75, 6.25), (7.25, 9.25), (11.75, 14.25)]
    assert [(c.start_sec, c.end_sec) for c in mine] == [(1.0, 10.5), (10.5, 16.0)]  # halfway to 12
    own = [stt_mod._own_clips(Route("parakeet", m)) for m in (
        "hf-audio/omniasr-ctc-1b-v2#sd", "ai4bharat/indic-conformer-600m-multilingual#pa",
        "nvidia/stt_ka_fastconformer_hybrid_large_pc", "moondream/parakeet-ultra", "KlangAI/pianissimo-da")]
    assert own == [True, True, True, False, False]


def test_another_routes_speech_comes_between_two_clips():
    a, b, other = _speech((1, 4)), _speech((4.4, 6)), _speech((4.1, 4.3), route="whisper")
    one, two = _clips([a, b], [a, other, b])
    assert one.end_sec == pytest.approx(4.05) and two.start_sec == pytest.approx(4.35)  # halfway
    whole, = _clips([a, b])
    assert (whole.start_sec, whole.end_sec) == (0.75, 6.25)
    # a chunk of the route's that another route is to decode is not its own either
    assert [c.parts() for c in _clips([a], [a, b])] == [[(a, pytest.approx(3.45))]]


def test_a_clip_stays_inside_the_recording_and_holds_chunks_without_pieces():
    a = _speech((0.1, 2), (2, 5))
    a.pieces = []
    clip, = _clips([a], duration=5.1)
    assert (clip.start_sec, clip.end_sec) == (0.0, 5.1) and clip.pieces == [(0.1, 5, a)]
    assert _clips([]) == []
    # speech that runs over the end of what comes before it: no more of the recording there
    b, c = _speech((0, 5)), _speech((4.5, 8), route="granite")
    assert _clips([b], [b, c])[0].end_sec == 5


def test_more_than_thirty_seconds_are_cut_at_the_longest_pause_of_the_second_half():
    pauses = {3: 0.9, 6: 0.3, 8: 0.5, 11: 0.2}  # after the piece that ends at ...
    spans, t = [], 0.0
    for i in range(20):  # 2 s each
        spans.append((t, t + 2))
        t += 2 + pauses.get(i, 0.1)
    a = _speech(*spans)
    clips = _clips([a], parakeet_margin_sec=0.0)
    ends = [c.end_sec for c in clips]
    assert ends[0] == spans[8][1] and ends[-1] == spans[-1][1]  # not the 0.9 s at 8 s
    assert all(c.end_sec - c.start_sec <= 30 for c in clips)
    assert [p for c in clips for p in c.pieces] == [(*s, a) for s in spans]
    # one piece too long for a clip stays one
    long = _speech((0, 40), (40.2, 50))
    assert [c.end_sec for c in _clips([long], parakeet_margin_sec=0.0)] == [40, 50]


def test_a_clips_margins_end_at_digital_silence():
    audio = np.full(10 * SR, 0.01, dtype=np.float32)
    sound = stt_mod.within_sound
    assert sound(audio, 1.5, 2.0, 6.0, 6.5) == pytest.approx((1.5, 6.5))
    audio[int(1.6 * SR):int(1.7 * SR)] = 0.0  # before the speech, 0.3 s of sound between
    audio[int(6.2 * SR):int(6.205 * SR)] = 0.0  # 5 ms only
    assert sound(audio, 1.5, 2.0, 6.0, 6.5) == pytest.approx((1.7, 6.5), abs=1e-3)
    audio[int(6.3 * SR):] = 1e-5
    assert sound(audio, 1.5, 2.0, 6.0, 6.5) == pytest.approx((1.7, 6.3), abs=1e-3)
    assert sound(audio, 1.5, 2.0, 6.4, 6.9) == pytest.approx((1.7, 6.4), abs=1e-3)  # right after the speech
    assert sound(audio, 0.0, 0.0, 10.0, 10.0) == (0.0, 10.0)
    a, b = _speech((2, 4)), _speech((7, 9))
    audio[:] = 0.01
    audio[int(6.9 * SR):int(6.95 * SR)] = 0.0
    (c, d) = [x.within_sound(audio) for x in _clips([a, b], duration=10.0)]
    assert (c.start_sec, c.end_sec) == (1.75, 4.25) and (d.start_sec, d.end_sec) == pytest.approx((6.95, 9.25))
    assert c.pieces == [(2, 4, a)] and c.parts() == [(a, 2.5)]


def _letters(s: int) -> str:
    return f"w{chr(97 + s // 10)}{chr(97 + s % 10)}"


class CuttingParakeet(FakeParakeet):
    """Hears the seconds of the recording (its audio is a ramp of them) one per second."""

    word: ClassVar[str] = ""  # set: they are words without figures
    fails: ClassVar[set[int]] = set()  # batch sizes that run out of memory
    silent: ClassVar[set[int]] = set()
    lengths: ClassVar[list[list[float]]] = []

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        FakeLlm.loads.append("parakeet")
        return cls("parakeet")

    def _heard(self, clip, sr):
        t0 = float(clip[0]) * 1000
        first = int(np.ceil(t0 - 1e-3))
        return t0, [s for s in range(first, int(t0 + len(clip) / sr - 0.5) + 1) if s not in self.silent]

    def _say(self, seconds, t0):
        said = [_letters(s) if self.word else f"s{s}" for s in seconds]
        words = [M.WhisperWord(f" {w}", s - t0, s - t0 + 0.4, 0.9) for w, s in zip(said, seconds, strict=True)]
        return M.LlmTranscript(" ".join(said), None, -0.1 if words else None, None, words=words)

    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        FakeLlm.calls.append(("alone", round(len(clip) / sr, 3), language))
        t0, seconds = self._heard(clip, sr)
        return self._say(seconds, t0)

    def transcribe_cut(self, clips, sr, cuts):
        CuttingParakeet.lengths.append([round(len(c) / sr, 2) for c in clips])
        if len(clips) in self.fails:
            raise RuntimeError("CUDA out of memory")
        out = []
        for clip, at in zip(clips, cuts, strict=True):
            t0, seconds = self._heard(clip, sr)
            edges = [0.0, *at, 1e9]
            out.append([self._say([s for s in seconds if lo <= s - t0 + 0.2 < hi], t0)
                        for lo, hi in itertools.pairwise(edges)])
        return out


@pytest.fixture
def cutting(monkeypatch, llms):
    CuttingParakeet.fails, CuttingParakeet.lengths, CuttingParakeet.silent = set(), [], set()
    CuttingParakeet.word = ""
    monkeypatch.setattr(parakeet, "Parakeet", CuttingParakeet)
    return CuttingParakeet


def _ramp_ctx(regions, windows, **kw):
    ctx = _parakeet_ctx(regions, windows, **kw)
    ctx.audio = (np.arange(len(ctx.audio)) / SR / 1000).astype(np.float32)
    ctx.config.stt.parakeet_pause_sec, ctx.config.stt.parakeet_margin_sec = 1.0, 0.25
    return ctx


def _said(ctx):
    return [(s.language, [w.text for w in s.words]) for s in ctx.stt_segments]


DE = {"de": 0.95, "en": 0.03}


def test_parakeet_reads_its_chunks_together_and_each_gets_its_own_words(cutting):
    regions = [(0, 10), (10.5, 20), (20.5, 29.5), (31, 40)]
    windows = _windows([(i, i + 2, EN if i < 20 else DE) for i in np.arange(0.0, 40.0, 2.0)])
    ctx = _ramp_ctx(regions, windows)
    Stt()(ctx)
    assert cutting.lengths == [[29.75, 9.25]] and not FakeLlm.calls  # 0-29.75, 30.75-40
    got = _said(ctx)
    assert [w for _l, ws in got for w in ws] == [f"s{i}" for i in [*range(30), *range(31, 40)]]
    assert [w for lang, ws in got for w in ws if lang == "de"] == [f"s{i}" for i in [*range(21, 30), *range(31, 40)]]
    for s in ctx.stt_segments:  # timed in the file
        assert all(int(w.text[1:]) == pytest.approx(w.start_sec, abs=0.51) for w in s.words)
        assert s.start_sec <= s.words[0].start_sec and s.words[-1].end_sec <= s.end_sec
        assert s.avg_logprob == pytest.approx(-0.1)

    alone = _ramp_ctx(regions, windows)
    alone.config.stt.parakeet_pause_sec = 0.0  # as the router cut them
    Stt()(alone)
    assert len(cutting.lengths) == 1 and FakeLlm.calls
    assert {lang for lang, _ in _said(alone)} == {"en", "de"}


def test_a_batch_of_clips_that_fails_is_halved_and_a_clip_that_fails_leaves_its_chunks_alone(cutting):
    cutting.silent.update({10, 11, 20, 21, 29, 30})  # the pauses
    regions = [(0, 10), (12, 20), (22, 29), (31, 40)]
    windows = _windows([(i, i + 2, EN) for i in np.arange(0.0, 40.0, 2.0)])
    whole = _ramp_ctx(regions, windows)
    Stt()(whole)
    assert len(cutting.lengths) == 1 and len(cutting.lengths[0]) == 4
    cutting.fails.update({4, 3})
    halved = _ramp_ctx(regions, windows)
    Stt()(halved)
    assert _said(halved) == _said(whole) and not FakeLlm.calls
    assert [len(x) for x in cutting.lengths[1:]][-2:] == [2, 2]
    cutting.fails.update({1, 2})
    alone = _ramp_ctx(regions, windows)
    Stt()(alone)
    assert FakeLlm.calls and [w for _l, ws in _said(alone) for w in ws] == [w for _l, ws in _said(whole) for w in ws]
    assert "BACKEND_FALLBACK" not in _codes(alone)


def test_the_second_readers_words_stand_where_it_is_the_surer(cutting, monkeypatch):
    for name in ("ENGLISH", "OTHERS"):
        monkeypatch.setattr(stt_mod.readings, name, stt_mod.readings.Weights(0.0, 1.0, -1.0, -9.0, 0.0))
    cutting.word = "w"  # figures stay Parakeet's: words without any
    regions = [(0, 10), (10.5, 20), (20.5, 29.5), (31, 40)]
    windows = _windows([(i, i + 2, EN if i < 20 else DE) for i in np.arange(0.0, 40.0, 2.0)])
    ctx = _ramp_ctx(regions, windows)
    abc = {s: _letters(s) for s in range(40)}
    FakeSecond.hears = abc | {4: "other words", 9: f"{abc[9]} and", 19: f"{abc[19]} more", 25: "anders"}
    Stt()(ctx)
    assert FakeSecond.loads == 1 and FakeSecond.lengths == cutting.lengths == [[29.75, 9.25]]
    got = [w for _l, ws in _said(ctx) for w in ws]
    assert [w for w in got if w in ("other", "words", "and", "more", "anders")] == ["other", "words", "and", "more", "anders"]
    assert abc[4] not in got and abc[25] not in got
    assert got[got.index("other") - 1] == abc[3] and got[got.index("words") + 1] == abc[5]
    said = _said(ctx)
    assert "more" in next(ws for lang, ws in said if abc[19] in ws) and "anders" in [w for lang, ws in said if lang == "de" for w in ws]
    for s in ctx.stt_segments:
        assert s.text.split() == [w.text for w in s.words] and s.avg_logprob == pytest.approx(-0.1)
        assert [w.start_sec for w in s.words] == sorted(w.start_sec for w in s.words)
    infos = ctx.pipeline_info.stt_models
    assert [(i.name, i.languages) for i in infos] == [("parakeet-tdt", ["de", "en"]), ("granite-speech-turboctc", ["de", "en"])]
    assert ctx.pipeline_info.stt.name == "parakeet-tdt" and set(ctx.stt_model_used.values()) == {ULTRA}
    assert "BACKEND_FALLBACK" not in _codes(ctx)

    off = _ramp_ctx(regions, windows)
    off.config.stt.second_readers = []
    Stt()(off)
    assert FakeSecond.loads == 1 and abc[4] in [w for _l, ws in _said(off) for w in ws]


def test_the_second_reader_reads_its_languages_only(cutting):
    pl = {"pl": 0.95, "en": 0.02}
    ctx = _ramp_ctx([(0, 10), (15, 25), (30, 40)], _windows(
        [(i, i + 2, pl if i < 12 else EN) for i in np.arange(0.0, 40.0, 2.0)]))
    Stt()(ctx)
    assert cutting.lengths == [[10.25, 10.5, 10.25]] and FakeSecond.lengths == [[10.5, 10.25]]
    (info,) = [i for i in ctx.pipeline_info.stt_models if i.name == "granite-speech-turboctc"]
    assert info.languages == ["en"]
    ctx = _ramp_ctx([(0, 10)], _windows([(i, i + 2, pl) for i in np.arange(0.0, 10.0, 2.0)]), duration=10.0)
    FakeSecond.loads = 0
    Stt()(ctx)
    assert FakeSecond.loads == 0 and len(ctx.pipeline_info.stt_models) == 1
    ctx = _ramp_ctx([(0, 10)], _windows([(i, i + 2, EN) for i in np.arange(0.0, 10.0, 2.0)]), duration=10.0)
    ctx.config.stt.second_readers[0].languages = ["de"]
    Stt()(ctx)
    assert FakeSecond.loads == 0


UZ = {"uz": 0.96, "tk": 0.02}


def _uzbek(monkeypatch, spec, heard):
    """A file of `spec`'s windows, its Whisper hearing `heard`: (the models that read it, its Whispers)."""
    loads: list[str] = []
    monkeypatch.setattr(parakeet, "Parakeet", types.SimpleNamespace(
        load=lambda repo, **kw: (loads.append(repo.split("/")[-1]), FakeParakeet("parakeet"))[1]))
    FakeWhisper.detect = heard
    regions = [(a, b) for a, b, _ in spec]
    ctx = _parakeet_ctx(regions, _windows([(t, t + 2, p) for a, b, p in spec for t in np.arange(a, b, 2.0)]))
    FakeWhisper.instances.clear()
    Stt()(ctx)
    return loads, list(FakeWhisper.instances)


def test_a_model_of_one_language_reads_the_file_of_it_unasked(monkeypatch, llms):
    loads, whispers = _uzbek(monkeypatch, [(0, 20, UZ), (22, 40, UZ)], ("uz", 0.9))
    assert loads == ["stt_uz_fastconformer_hybrid_large_pc"] and not whispers


@pytest.mark.parametrize(("second", "asked"), [
    ({"no": 0.97}, False), ({"nn": 0.6, "no": 0.39}, False),
    ({"da": 0.95, "no": 0.03}, True),  # a sister language's share of the file
])
def test_norwegian_is_read_unasked_where_language_id_hears_no_sister_of_it(monkeypatch, llms, second, asked):
    loads, whispers = _uzbek(monkeypatch, [(0, 16, {"no": 0.97}), (17, 28, {"no": 0.97}), (30, 40, second)], ("no", 0.9))
    assert "norwegian-parakeet" in loads and any(w.detected for w in whispers) == asked


def test_elsewhere_it_reads_what_whisper_hears_too(monkeypatch, llms):
    spec = [(0, 22, EN), (23, 31, UZ), (32, 40, EN)]  # English the classifier hears as Uzbek
    loads, (whisper,) = _uzbek(monkeypatch, spec, ("en", 0.9))
    assert whisper.detected == [8.0] and len(whisper.calls) == 1 and set(loads) == {"parakeet-ultra"}  # as without the tier
    loads, (whisper,) = _uzbek(monkeypatch, spec, ("uz", 0.9))
    assert whisper.detected == [8.0] and not whisper.calls
    assert loads.count("stt_uz_fastconformer_hybrid_large_pc") == 1


CS = {"cs": 0.95, "sk": 0.03}


def _canary_ctx(regions, spec, duration=40.0):
    return _ramp_ctx(regions, _windows([(i, i + 2, next(p for a, b, p in spec if a <= i < b))
                                        for i in np.arange(0.0, duration, 2.0)]), duration=duration)


def test_canarys_text_stands_where_the_parakeet_is_not_the_surer(cutting):
    cutting.word = "w"
    FakeCanary.hears = {4: "Jinde,", 9: ""}
    ctx = _canary_ctx([(0, 10), (10.5, 20), (20.5, 29.5), (31, 40)], [(0, 40, CS)])
    Stt()(ctx)
    assert FakeCanary.loads == 1 and FakeSecond.loads == 0
    assert FakeCanary.lengths == [[(29.75, "cs"), (9.25, "cs")]]
    said = [w for s in ctx.stt_segments for w in s.words]
    for w in said:  # timed as the Parakeet's word there
        sec = next(k for k in range(40) if _letters(k) == w.text.lower() or (k == 4 and w.text == "Jinde,"))
        assert w.start_sec == pytest.approx(sec, abs=0.02) and w.end_sec == pytest.approx(sec + 0.4, abs=0.02)
    got = [w.text for w in said]
    assert got[:5] == ["Waa", "Wab", "Wac", "Wad", "Jinde,"]
    assert got[8:11] == ["Wai", "waj", "Wba"]  # the Parakeet is sure of its tenth word
    for s in ctx.stt_segments:
        assert s.text.split() == [w.text for w in s.words] and s.avg_logprob == pytest.approx(-0.1)
    assert [(i.name, i.languages) for i in ctx.pipeline_info.stt_models] == [("parakeet-tdt", ["cs"]), ("canary", ["cs"])]
    assert set(ctx.stt_model_used.values()) == {ULTRA} and "BACKEND_FALLBACK" not in _codes(ctx)


def test_canary_reads_clips_of_one_language_it_is_sure_of(cutting):
    cutting.word = "w"
    regions = [(0, 10), (15, 25), (30, 40)]
    sk, mixed = {"sk": 0.95, "cs": 0.03}, {"cs": 0.55, "sk": 0.4}
    Stt()(_canary_ctx(regions, [(0, 12, CS), (12, 28, sk), (28, 40, EN)]))
    assert FakeCanary.lengths == [[(10.25, "cs"), (10.5, "sk")]] and FakeSecond.lengths == [[10.25]]
    FakeCanary.lengths = []
    Stt()(_canary_ctx(regions, [(0, 12, mixed), (12, 40, EN)]))  # its language in doubt
    assert FakeCanary.lengths == []
    cutting.silent.update(range(10))  # the Parakeet wrote nothing there
    Stt()(_canary_ctx(regions, [(0, 40, CS)]))
    assert FakeCanary.lengths == [[(10.5, "cs"), (10.25, "cs")]]
    FakeCanary.loads = 0
    ctx = _canary_ctx(regions, [(0, 40, EN)])
    Stt()(ctx)
    assert FakeCanary.loads == 0
    ctx = _canary_ctx(regions, [(0, 40, CS)])
    ctx.config.stt.second_readers = ctx.config.stt.second_readers[:1]
    Stt()(ctx)
    assert FakeCanary.loads == 0


def test_canary_reads_croatian_that_language_id_gives_bosnian_a_quarter_of(cutting):
    """FLEURS hr: language ID gives a Croatian chunk Bosnian at 0.2-0.3 (and Serbian), which Canary,
    told Croatian, reads as Croatian; Slovenian it does not take for it."""
    cutting.word = "w"
    regions = [(0, 10), (15, 25), (30, 40)]
    Stt()(_canary_ctx(regions, [(0, 40, {"hr": 0.64, "bs": 0.23, "sl": 0.12, "sr": 0.01})]))
    assert FakeCanary.lengths and {x for got in FakeCanary.lengths for _, x in got} == {"hr"}
    FakeCanary.lengths = []
    Stt()(_canary_ctx(regions, [(0, 40, {"hr": 0.64, "sl": 0.36})]))
    assert FakeCanary.lengths == []
    assert stt_mod._read_as(Route("canary", "c", frozenset({"hr", "sl"})), stt_mod.Chunk(
        0, 1, "bs", [(0, 1)], posterior={"bs": 0.7, "hr": 0.3})) == {"bs": 0.7, "hr": 0.3}  # a Bosnian one


def test_another_text_of_canarys_is_not_taken(cutting):
    cutting.word = "w"
    FakeCanary.hears = {s: f"jiné slovo{_letters(s)}" for s in range(15)}  # 0-10: translated
    ctx = _canary_ctx([(0, 10), (15, 25)], [(0, 40, CS)], duration=26.0)
    Stt()(ctx)
    got = [w for _l, ws in _said(ctx) for w in ws]
    assert got[:10] == [_letters(s) for s in range(10)] and got[10] == _letters(15).capitalize()
    (info,) = [i for i in ctx.pipeline_info.stt_models if i.name == "canary"]
    assert info.languages == ["cs"]


@pytest.mark.parametrize("fail", ["load", "read"])
def test_without_canary_parakeets_words_stand(cutting, fail):
    cutting.word = "w"
    FakeCanary.fail = fail
    ctx = _canary_ctx([(0, 10)], [(0, 40, CS)], duration=12.0)
    Stt()(ctx)
    assert [w for _l, ws in _said(ctx) for w in ws] == [_letters(s) for s in range(10)]
    (why,) = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert "canary" in why and ("no Canary" in why or "out of memory" in why)
    assert [i.name for i in ctx.pipeline_info.stt_models] == ["parakeet-tdt"]


def test_one_reader_is_let_go_before_the_next_loads(cutting, monkeypatch):
    cutting.word = "w"
    held: list[set[str]] = []
    load = FakeCanary.load.__func__
    stage = Stt()
    monkeypatch.setattr(FakeCanary, "load", classmethod(lambda cls, repo, **kw: (
        held.append({k[0] for k in stage._models}), load(cls, repo, **kw))[1]))
    ctx = _canary_ctx([(0, 10), (15, 25)], [(0, 12, EN), (12, 40, CS)], duration=26.0)
    stage(ctx)
    assert FakeSecond.loads == FakeCanary.loads == 1 and held == [{"parakeet"}]
    assert not stage._models


def test_canarys_words_go_to_the_part_they_are_in():
    def t(text, at):
        words = [M.WhisperWord(" " + w, at + k, at + k + 0.5, 0.9) for k, w in enumerate(text.split())]
        return M.LlmTranscript(text, None, -0.1, None, words=words)

    texts = [t("jedna dva", 0.0), t("tři čtyři", 2.0), t("", 4.0)]
    words = [M.WhisperWord(" " + w, 0.0, 0.0, 0.95) for w in ("Jedna", "dvě,", "tři", "čtyři.")]
    got = stt_mod._canary_words(texts, [1.8, 4.0], words, 5.0)
    assert [x.text for x in got] == ["Jedna dvě,", "tři čtyři.", ""] and got[2] is texts[2]
    assert [(w.start, w.end) for x in got for w in x.words] == [(0.0, 0.5), (1.0, 1.5), (2.0, 2.5), (3.0, 3.5)]
    assert all(a is b for a, b in zip(stt_mod._canary_words(texts, [1.8, 4.0], [], 5.0), texts, strict=True))


@pytest.mark.parametrize("fail", ["load", "read"])
def test_without_its_second_reader_parakeets_words_stand(cutting, fail):
    cutting.word = "w"
    FakeSecond.fail, FakeSecond.hears = fail, {4: "other words"}
    ctx = _ramp_ctx([(0, 10), (15, 25)], _windows([(i, i + 2, EN) for i in np.arange(0.0, 26.0, 2.0)]), duration=26.0)
    Stt()(ctx)
    assert _letters(4) in [w for _l, ws in _said(ctx) for w in ws]
    (why,) = [w.message for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert "turboctc" in why and ("no TurboCTC" in why or "out of memory" in why)
    assert [i.name for i in ctx.pipeline_info.stt_models] == ["parakeet-tdt"]


def test_the_second_readers_words_go_to_the_part_they_are_in():
    def t(text, at):
        words = [M.WhisperWord(" " + w, at + k, at + k + 0.5, 0.9) for k, w in enumerate(text.split())]
        return M.LlmTranscript(text, None, -0.1, None, words=words)

    texts = [t("one two", 0.0), t("three four", 2.0), t("", 4.0)]
    sure = [M.WhisperWord(" " + w, s, s + 0.2, 0.999) for w, s in (
        ("one", 0), ("two", 1), ("between", 1.6), ("before", 1.9), ("three", 2), ("four", 3), ("after", 4.1), ("all", 4.5))]
    got = stt_mod._second_words(texts, [1.8, 4.0], sure, stt_mod.readings.ENGLISH)
    assert [x.text for x in got] == ["one two between", "before three four", "after all"]
    assert [x.avg_logprob for x in got] == [-0.1, -0.1, -0.1]
    same = stt_mod._second_words(texts, [1.8, 4.0], [sure[k] for k in (0, 1, 4, 5)], stt_mod.readings.ENGLISH)
    assert all(a is b for a, b in zip(same, texts, strict=True))  # as Parakeet wrote them


def test_a_chunk_read_in_two_clips_is_one_transcript():
    t = M.LlmTranscript
    one = stt_mod._one_transcript([
        (-0.25, t("a b", None, -0.1, None, words=[M.WhisperWord(" a", 0.5, 0.7, 0.9), M.WhisperWord(" b", 1, 1.2, 0.9)])),
        (5.0, t("", None, None, None, words=[])),
        (9.0, t("c.", None, -0.4, None, words=[M.WhisperWord(" c.", 0.1, 0.4, 0.5)]))])
    assert one.text == "a b c." and one.language is None and one.n_tokens is None
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in one.words] == [
        (" a", 0.25, 0.45), (" b", 0.75, 0.95), (" c.", 9.1, 9.4)]
    assert one.avg_logprob == pytest.approx(-0.2)  # by words
    none = stt_mod._one_transcript([(0.0, t("", None, None, None, words=[]))])
    assert none.text == "" and none.words == [] and none.avg_logprob is None


def test_what_parakeet_may_not_take_goes_to_the_tiers_after_it(llms):
    ctx = _parakeet_ctx([(0, 19), (20, 40)], _windows(
        [(i, i + 2, EN if i < 20 else KO) for i in np.arange(0.0, 40.0, 2.0)]))
    ctx.config.stt.redecode_minority = False
    Stt()(ctx)
    assert llms.loads == ["parakeet", "qwen"]
    assert list(dict.fromkeys(s.model.split(":")[0] for s in ctx.stt_segments)) == [
        "parakeet", "qwen3-asr"]


def test_no_parakeet_weights_and_keywords_both_leave_its_speech_to_granite(llms):
    windows = _windows([(i, i + 2, EN) for i in np.arange(0.0, 20.0, 2.0)])
    ctx = _parakeet_ctx([(0, 20)], windows, duration=20.0)
    ctx.config.stt.keywords = ["Sukhothai"]
    Stt()(ctx)
    assert llms.loads == ["granite"] and "BACKEND_FALLBACK" not in _codes(ctx)

    llms.loads.clear()
    llms.fail.add("parakeet")
    ctx = _parakeet_ctx([(0, 20)], windows, duration=20.0)
    Stt()(ctx)
    assert llms.loads == ["granite"] and _codes(ctx).count("BACKEND_FALLBACK") == 1
    assert {m.split(":")[0] for _t, m in _models(ctx)} == {"granite"}


def test_parakeet_repeating_what_is_said_is_kept_and_a_loop_is_not(llms):
    windows = _windows([(i, i + 2, EN) for i in np.arange(0.0, 30.0, 2.0)])
    FakeParakeet.text = "No, no, no, no, no, no, no. " + "She said so. " * 3
    ctx = _parakeet_ctx([(0, 30)], windows, duration=30.0)
    Stt()(ctx)
    assert {m for _t, m in _models(ctx)} == {ULTRA} and llms.loads == ["parakeet"]

    llms.loads.clear()
    FakeParakeet.text = "and so on " * 80
    ctx = _parakeet_ctx([(0, 30)], windows, duration=30.0)
    Stt()(ctx)
    assert llms.loads == ["parakeet", "granite"]
