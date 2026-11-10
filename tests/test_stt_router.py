"""Tiered STT router: per-piece model choice (Granite -> Qwen3-ASR -> Whisper), switching
back and forth with the language, fallbacks, forced alignment of speech-LLM text.

Granite, Qwen3-ASR and the aligner are fakes swapped into ``stt_models``; Whisper is the
``stt_models.Whisper`` fake from test_stt. The aligner wrapper itself is tested against a
fake processor that splits words like the real one. No weights, no network.
"""

from __future__ import annotations

import contextlib
import sys
import types
import unicodedata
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

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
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
    FakeAligner.hints, FakeAligner.fail = [], False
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


def test_default_routes_are_granite_qwen_whisper():
    routes = resolve_routes(Config().stt)
    assert [r.kind for r in routes] == ["granite", "qwen", "whisper"]
    assert "ko" not in routes[0].languages and "ko" in routes[1].languages
    assert routes[2].languages is None  # Whisper takes anything (last resort)
    assert [r.force_language for r in routes] == [False, False, True]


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


def test_switch_too_short_for_the_language_summary_still_switches_model(llms):
    """One 3 s Korean window is flicker for the reported segments (min_dwell 4 s) but its
    piece still goes to Qwen3-ASR."""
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
            return types.SimpleNamespace(logits=None)

    aligner = M.QwenAligner(Processor(), Model(), "cpu")
    out = aligner.align(np.zeros(SR, np.float32), SR, "안녕하세요 여러분", "ko")
    assert seen["language"] is None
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
