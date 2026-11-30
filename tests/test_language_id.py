"""Language ID: label smoothing, code mapping, loading and fallbacks.

The classifier is faked at its seam (audioanalizer.ecapa.load_classifier) and torch by a fake
module in sys.modules; no weights are loaded.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

# Imported before any test fakes torch in sys.modules: ecapa binds torch at import.
from audioanalizer import ecapa
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, LanguageWindow, SpeechRegion
from audioanalizer.pipeline.stages.language_id import (
    LanguageId,
    _label_codes,
    _posterior,
    build_language_info,
    canonical_lang,
    heard_as,
    same_speech,
    smooth_labels,
    undetermined_language,
)

SR = 16000


class _ScriptedClassifier:
    """Returns the scripted (label, posterior) pairs in call order (windows come in time order)."""

    def __init__(self, script: list[tuple[str, float]]):
        self.script = list(script)
        self.calls = 0

    def classify_batch(self, wav):
        label, prob = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return None, [float(np.log(prob))], [0], [label]


@pytest.fixture
def fake_ecapa(monkeypatch):
    """Fakes ecapa.load_classifier and torch; returns the load call log."""
    calls: dict[str, object] = {"args": None, "count": 0, "raise": None, "classifier": None}

    def load_classifier(repo_id, models_dir, device="cpu", offline=True):
        calls["args"] = (repo_id, models_dir, device, offline)
        calls["count"] += 1
        if calls["raise"] is not None:
            raise calls["raise"]
        return calls["classifier"]

    monkeypatch.setattr(ecapa, "load_classifier", load_classifier)
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a  # numpy arrays support [None] like tensors
    monkeypatch.setitem(sys.modules, "torch", torch)
    return calls


def _ctx(regions: list[tuple[float, float]], duration: float = 60.0, backend="ecapa"):
    cfg = Config()
    cfg.language_id.backend = backend
    # the scenarios below are written for 5 s windows over regions of at least 3 s
    cfg.language_id.window_sec, cfg.language_id.min_segment_sec = 5.0, 3.0
    cfg.language_id.min_dwell_sec = 12.0
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.audio = np.zeros(int(duration * SR), dtype=np.float32)
    ctx.sample_rate = SR
    ctx.speech_regions = [SpeechRegion(s, e) for s, e in regions]
    return ctx


def _codes(ctx) -> list[str]:
    return [w.code for w in ctx.warnings]


# ------------------------------------------------------------------ codes


def test_canonical_codes():
    assert canonical_lang("iw") == "he"  # VoxLingua107 Hebrew
    assert canonical_lang("jw") == "jv"  # VoxLingua107 / Whisper Javanese
    assert canonical_lang(" KO ") == "ko"
    assert canonical_lang("sco") == "sco"


class _WindowsClassifier(_ScriptedClassifier):
    """A scripted classifier that takes many windows at once, as ecapa.EcapaClassifier does."""

    def __init__(self, script):
        super().__init__(script)
        self.asked: list[tuple[list[int], int]] = []

    def classify_windows(self, wavs, batch):
        self.asked.append(([len(w) for w in wavs], batch))
        got = [self.classify_batch(w) for w in wavs]
        return tuple([one[k] if one[k] is None else one[k][0] for one in got] for k in range(4))


SCRIPT = [("en: English", 0.93), ("de: German", 0.95), ("en: English", 0.91), ("en: English", 0.9)]


@pytest.mark.parametrize("device,batch", [("cuda", 32), ("cuda", 1), ("cpu", 32)])
def test_windows_are_classified_at_once_on_cuda(fake_ecapa, device, batch):
    """_classify gives every window to classify_windows on CUDA; with batch_windows 1, off CUDA and
    for a classifier without it, each to classify_batch: the same."""
    regions = [(2.0, 17.0), (20.0, 21.5), (30.0, 30.6), (40.0, 46.0)]
    plain = _ScriptedClassifier(SCRIPT)
    fake_ecapa["classifier"] = plain
    ref = _ctx(regions)
    ref.device = device
    LanguageId()(ref)

    many = _WindowsClassifier(SCRIPT)
    fake_ecapa["classifier"] = many
    ctx = _ctx(regions)
    ctx.device, ctx.config.language_id.batch_windows = device, batch
    LanguageId()(ctx)
    # 5 s windows over regions of at least 3 s: 15 s -> three, 1.5 s and 0.6 s too short, 6 s -> two
    asked = [([5 * SR, 5 * SR, 5 * SR, 3 * SR, 3 * SR], batch)]
    assert many.asked == (asked if (device, batch) == ("cuda", 32) else [])
    assert many.calls == plain.calls == 5
    assert ctx.language == ref.language
    assert ctx.language_windows == ref.language_windows


def test_no_window_to_classify_at_once(fake_ecapa):
    fake_ecapa["classifier"] = many = _WindowsClassifier(SCRIPT)
    ctx = _ctx([(1.0, 1.4)])
    ctx.device = "cuda"
    LanguageId()(ctx)
    assert many.asked == [] and "LANGUAGE_ID_NO_INPUT" in _codes(ctx)


def test_hebrew_label_reported_as_he(fake_ecapa):
    fake_ecapa["classifier"] = _ScriptedClassifier([("iw: Hebrew", 0.97)])
    ctx = _ctx([(1.0, 9.0)])
    LanguageId()(ctx)
    assert ctx.language.primary == "he"
    assert {s.language for s in ctx.language.segments} == {"he"}


# ------------------------------------------------------------ None, not zero


def test_undetermined_has_no_confidence():
    assert undetermined_language().primary_confidence is None


@pytest.mark.parametrize("backend", ["none", "whisper"])
def test_no_language_id_means_no_confidence(backend):
    ctx = _ctx([(1.0, 9.0)], backend=backend)
    LanguageId()(ctx)
    assert ctx.language.primary == "und"
    assert ctx.language.primary_confidence is None
    assert bool(ctx.extras.get("language_from_stt")) == (backend == "whisper")


# --------------------------------------------------------------- loading


def test_ecapa_loads_from_the_models_dir_once(fake_ecapa):
    fake_ecapa["classifier"] = _ScriptedClassifier([("en: English", 0.95)])
    ctx = _ctx([(1.0, 9.0)])
    stage = LanguageId()
    stage(ctx)
    cfg = ctx.config
    assert fake_ecapa["args"] == (cfg.language_id.model, cfg.models_dir, ctx.device, cfg.offline)
    assert ctx.pipeline_info.language_id.name == "ecapa"
    assert ctx.pipeline_info.language_id.model == cfg.language_id.model
    assert ctx.language.primary == "en"
    stage(_ctx([(1.0, 9.0)]))
    assert fake_ecapa["count"] == 1  # same model and device: not loaded again


@pytest.mark.parametrize(
    "exc",
    [
        ImportError("audioanalizer.ecapa needs torch to run a model"),
        FileNotFoundError("LocalEntryNotFoundError: not in cache"),
        OSError("checkpoint missing"),
        RuntimeError("corrupt checkpoint"),
        ecapa.EcapaLoadError("InputNormalization norm_type 'global' is not ported"),
    ],
)
def test_load_failure_falls_back_to_stt_detection(fake_ecapa, exc):
    fake_ecapa["raise"] = exc
    ctx = _ctx([(1.0, 9.0)])
    LanguageId()(ctx)  # must not raise
    assert "BACKEND_FALLBACK" in _codes(ctx)
    assert ctx.extras["language_from_stt"] is True
    assert ctx.language.primary == "und" and ctx.language.primary_confidence is None
    assert ctx.pipeline_info.language_id.name == "whisper-language-detection"


def test_uncached_model_falls_back_with_the_real_loader(tmp_path):
    """The real loader over an empty models dir: ImportError without torch, OSError with it."""
    ctx = _ctx([(1.0, 9.0)])
    ctx.config.models_dir = tmp_path
    LanguageId()(ctx)
    assert "BACKEND_FALLBACK" in _codes(ctx)
    assert ctx.extras["language_from_stt"] is True


def test_label_codes_read_the_ecapa_label_encoder():
    enc = ecapa.LabelEncoder.parse("'en: English' => 0\n'iw: Hebrew' => 1\n'jw: Javanese' => 2\n")
    clf = types.SimpleNamespace(hparams=types.SimpleNamespace(label_encoder=enc))
    assert _label_codes(clf) == ["en", "he", "jv"]


class _Row:
    """A [1, n] tensor stand-in: what _posterior reads from out_prob."""

    def __init__(self, row):
        self.row = np.asarray(row, dtype=np.float64)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.row


def test_posterior_from_log_posteriors_and_from_raw_scores():
    labels = ["en", "ko", "ja"]
    p = np.array([0.7, 0.2, 0.1])
    post = _posterior(_Row(np.log(p)), labels, "en", 0.7)  # the VoxLingua107 head
    assert post == pytest.approx({"en": 0.7, "ko": 0.2, "ja": 0.1})
    post = _posterior(_Row([2.0, 1.0, 0.0]), labels, "en", 0.0)  # logits: softmax
    e = np.exp([2.0, 1.0, 0.0])
    assert post == pytest.approx(dict(zip(labels, e / e.sum(), strict=True)))


# ------------------------------------------------------------- smoothing


def test_low_confidence_window_is_not_a_switch(fake_ecapa):
    """Accented English: en (0.93), hi (0.34), en (0.91) over one 15 s region."""
    fake_ecapa["classifier"] = _ScriptedClassifier(
        [("en: English", 0.93), ("hi: Hindi", 0.34), ("en: English", 0.91)]
    )
    ctx = _ctx([(2.0, 17.0)])
    LanguageId()(ctx)
    lang = ctx.language
    assert lang.code_switching_detected is False
    assert lang.distribution == {"en": 1.0}
    assert [(s.start_sec, s.end_sec, s.language) for s in lang.segments] == [(2.0, 17.0, "en")]
    assert lang.primary_confidence == pytest.approx(0.92)


def test_short_confident_switch_is_flicker():
    obs = [(0.0, 5.0, "en", 0.95), (5.0, 10.0, "en", 0.95), (10.0, 15.0, "en", 0.95),
           (15.0, 20.0, "ko", 0.99),  # 5 s of Korean: under min_dwell_sec = 12
           (20.0, 25.0, "en", 0.95), (25.0, 30.0, "en", 0.95), (30.0, 35.0, "en", 0.95)]
    info = build_language_info(obs, min_confidence=0.8, min_dwell_sec=12.0)
    assert info.code_switching_detected is False
    assert info.distribution == {"en": 1.0}
    assert [(s.start_sec, s.end_sec, s.language) for s in info.segments] == [(0.0, 35.0, "en")]


def test_long_switch_counts():
    obs = [(float(t), float(t + 5), "en", 0.95) for t in range(0, 20, 5)]
    obs += [(float(t), float(t + 5), "ko", 0.95) for t in range(20, 40, 5)]  # 20 s of Korean
    info = build_language_info(obs, min_confidence=0.8, min_dwell_sec=12.0)
    assert info.code_switching_detected is True
    assert [(s.start_sec, s.end_sec, s.language) for s in info.segments] == [
        (0.0, 20.0, "en"), (20.0, 40.0, "ko")
    ]


def test_smoothing_drops_shortest_run_first():
    obs = [(0.0, 10.0, "en", 0.9), (10.0, 14.0, "ko", 0.9), (14.0, 20.0, "ja", 0.9),
           (20.0, 30.0, "en", 0.9)]
    labels = smooth_labels(obs, min_confidence=0.8, min_dwell_sec=5.0)
    assert labels == ["en", None, "ja", "en"]  # ko (4 s) goes, ja (6 s) stays


def test_segments_span_unclassified_short_regions(fake_ecapa):
    """Regions under min_segment_sec are not classified but lie inside the span around them."""
    fake_ecapa["classifier"] = _ScriptedClassifier([("en: English", 0.95)])
    ctx = _ctx([(0.5, 2.5), (3.0, 9.0), (9.5, 11.0), (12.0, 18.0)])
    LanguageId()(ctx)
    assert [(s.start_sec, s.end_sec, s.language) for s in ctx.language.segments] == [
        (3.0, 18.0, "en")
    ]


def test_nothing_trusted_defers_to_stt(fake_ecapa):
    fake_ecapa["classifier"] = _ScriptedClassifier([("hi: Hindi", 0.5)])
    ctx = _ctx([(1.0, 9.0)])
    LanguageId()(ctx)
    assert "LANGUAGE_ID_LOW_CONFIDENCE" in _codes(ctx)
    assert ctx.extras["language_from_stt"] is True
    assert ctx.language.segments == []
    assert ctx.language.code_switching_detected is False
    assert ctx.language.primary == "hi"
    assert ctx.language.primary_confidence == pytest.approx(0.5)


def test_no_classifiable_region_defers_to_stt(fake_ecapa):
    fake_ecapa["classifier"] = _ScriptedClassifier([("en: English", 0.95)])
    ctx = _ctx([(1.0, 2.0), (4.0, 5.5)])  # all under min_segment_sec = 3
    LanguageId()(ctx)
    assert "LANGUAGE_ID_NO_INPUT" in _codes(ctx)
    assert ctx.extras["language_from_stt"] is True
    assert ctx.language.primary_confidence is None


def test_empty_observations_are_undetermined():
    assert build_language_info([]).primary == "und"


# ------------------------------------------------------------------ one speech, two scripts


def test_hindi_and_urdu_windows_take_urdu_from_a_quarter_of_the_windows():
    """FLEURS ur 100 (probe-tb, arm new73): 353 s of 855 heard as Hindi, so written in
    Devanagari. The file is given Urdu: its windows hold a quarter of the pair's seconds or
    more (here two thirds)."""
    wins = [LanguageWindow(0.0, 5.0, {"ur": 0.9, "hi": 0.08}),
            LanguageWindow(5.0, 10.0, {"hi": 0.55, "ur": 0.4, "pa": 0.04}),
            LanguageWindow(10.0, 15.0, {"ur": 0.7, "hi": 0.25}),
            LanguageWindow(15.0, 18.0, {"pa": 0.6, "hi": 0.3})]
    obs = [(0.0, 5.0, "ur", 0.9), (5.0, 10.0, "hi", 0.55), (10.0, 15.0, "ur", 0.7),
           (15.0, 18.0, "pa", 0.6)]
    new_obs, new_wins, moved = same_speech(obs, wins)
    assert moved == [("hi", "ur", 5.0, ("ur", pytest.approx(2 / 3), 0.25))]
    assert [w.posterior for w in new_wins] == [
        {"ur": pytest.approx(0.98)}, {"ur": pytest.approx(0.95), "pa": 0.04},
        {"ur": pytest.approx(0.95)}, {"pa": 0.6, "ur": 0.3}]
    assert new_obs == [(0.0, 5.0, "ur", pytest.approx(0.98)), (5.0, 10.0, "ur", pytest.approx(0.95)),
                       (10.0, 15.0, "ur", pytest.approx(0.95)), (15.0, 18.0, "pa", 0.6)]
    assert obs[1] == (5.0, 10.0, "hi", 0.55) and wins[1].posterior["hi"] == 0.55  # not changed in place


def test_a_hindi_file_keeps_hindi_and_one_language_alone_is_left_as_it_is():
    """probe-ss (FLEURS, arm new77): Hindi sessions had 7-17 % of the pair's windows heard as
    Urdu; here 20 %."""
    wins = [LanguageWindow(0.0, 20.0, {"hi": 0.9, "ur": 0.08}),
            LanguageWindow(20.0, 25.0, {"ur": 0.5, "hi": 0.45})]
    obs = [(0.0, 20.0, "hi", 0.9), (20.0, 25.0, "ur", 0.5)]
    new_obs, new_wins, moved = same_speech(obs, wins)
    assert new_wins[1].posterior == {"hi": pytest.approx(0.95)}
    assert moved == [("ur", "hi", 5.0, ("ur", pytest.approx(0.2), 0.25))]
    assert [o[2] for o in new_obs] == ["hi", "hi"]
    # Urdu only in the posteriors, never a window's top label: nothing moves
    alone = [(0.0, 5.0, "hi", 0.9), (5.0, 10.0, "hi", 0.6)]
    wins2 = [LanguageWindow(0.0, 5.0, {"hi": 0.9, "ur": 0.08}),
             LanguageWindow(5.0, 10.0, {"hi": 0.6, "ur": 0.35})]
    assert same_speech(alone, wins2) == (alone, wins2, [])


def test_a_few_hindi_and_urdu_windows_of_an_english_file_are_left_as_they_are():
    """AMI ES2004a and the accented mix_en (full suites on new80 and new87, 2026-11-23/24):
    English speech heard as Hindi and as Urdu (under a tenth of the windows, a tenth or more).
    Together under half of the windows, they are not merged."""
    def file(en):
        wins = [LanguageWindow(0.0, en, {"en": 0.95}), LanguageWindow(en, en + 7.0, {"hi": 0.5, "ur": 0.4}),
                LanguageWindow(en + 7.0, en + 10.0, {"ur": 0.5, "hi": 0.4})]
        return [(0.0, en, "en", 0.95), (en, en + 7.0, "hi", 0.5), (en + 7.0, en + 10.0, "ur", 0.5)], wins
    for en in (90.0, 11.0):
        obs, wins = file(en)
        assert same_speech(obs, wins) == (obs, wins, [])
    # at half together they are
    _, new_wins, moved = same_speech(*file(10.0))
    assert moved == [("hi", "ur", 7.0, ("ur", pytest.approx(0.3), 0.25))]
    assert new_wins[1].posterior == {"ur": pytest.approx(0.9)}


def test_an_urdu_file_heard_mostly_as_hindi_stays_urdu():
    """probe-ss (FLEURS ur 200, arm new77): each Urdu session had 32-37 % of the pair's
    windows heard as Urdu and more posterior mass on Hindi; taking the larger mass wrote all
    four in Devanagari (errors 52.4 -> 102.3 %). A third of the windows here, Hindi's mass
    23.25 against Urdu's 19.5."""
    wins = [LanguageWindow(0.0, 30.0, {"hi": 0.6, "ur": 0.35}),
            LanguageWindow(30.0, 45.0, {"ur": 0.6, "hi": 0.35})]
    obs = [(0.0, 30.0, "hi", 0.6), (30.0, 45.0, "ur", 0.6)]
    new_obs, new_wins, moved = same_speech(obs, wins)
    assert moved == [("hi", "ur", 30.0, ("ur", pytest.approx(1 / 3), 0.25))]
    assert [o[2] for o in new_obs] == ["ur", "ur"]
    assert new_wins[0].posterior == {"ur": pytest.approx(0.95)}


@pytest.mark.parametrize("on", [True, False])
def test_language_id_merges_hindi_into_an_urdu_file(fake_ecapa, on):
    fake_ecapa["classifier"] = _ScriptedClassifier(
        [("ur: Urdu", 0.9), ("hi: Hindi", 0.85), ("ur: Urdu", 0.95), ("hi: Hindi", 0.9),
         ("ur: Urdu", 0.92)])
    ctx = _ctx([(0.0, 25.0)])
    ctx.config.language_id.same_speech_by_file = on
    LanguageId()(ctx)
    heard = [max(w.posterior, key=w.posterior.get) for w in ctx.language_windows]
    assert heard == (["ur"] * 5 if on else ["ur", "hi", "ur", "hi", "ur"])
    assert _codes(ctx) == (["LANGUAGE_RELABELLED"] if on else [])
    if on:
        assert "10.0 s of windows heard as 'hi' are labelled 'ur'" in ctx.warnings[0].message
        assert "(60% of the pair's windows heard as 'ur', which takes the file from 25%)" in (
            ctx.warnings[0].message)
        assert ctx.language.distribution == {"ur": 1.0}
    assert Config().language_id.same_speech_by_file is True


def test_windows_heard_as_one_language():
    wins = [LanguageWindow(0, 3, {"as": 0.5, "bn": 0.4, "en": 0.1}), LanguageWindow(3, 6, {"as": 0.97, "ne": 0.02}),
            LanguageWindow(6, 9, {"en": 0.98}), LanguageWindow(9, 12, {"mr": 0.9, "or": 0.05}), LanguageWindow(12, 15, {})]
    info, new = heard_as(wins, frozenset({"as", "bn", "ne", "mr"}), "or", min_confidence=0.8, min_dwell_sec=0.0)
    assert [w.posterior for w in new] == [pytest.approx(p) for p in (
        {"en": 0.1, "or": 0.9}, {"or": 0.99}, {"en": 0.98}, {"or": 0.95}, {})]
    assert [(w.start_sec, w.end_sec) for w in new] == [(w.start_sec, w.end_sec) for w in wins]
    assert info.primary == "or" and info.distribution == pytest.approx({"or": 0.75, "en": 0.25})
    assert [(s.language, s.start_sec) for s in info.segments] == [("or", 0), ("en", 6), ("or", 9)]
