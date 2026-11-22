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
from audioanalizer.pipeline.base import Context, SpeechRegion
from audioanalizer.pipeline.stages.language_id import (
    LanguageId,
    _label_codes,
    _posterior,
    build_language_info,
    canonical_lang,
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


class _GraphedClassifier(_ScriptedClassifier):
    """A scripted classifier that offers frame graphs, as ecapa.EcapaClassifier does on CUDA:
    frame_graphs returns None for min_count 0, else an object whose classify is classify_batch."""

    def __init__(self, script):
        super().__init__(script)
        self.asked: list[tuple[list[int], int]] = []
        self.graph_calls = 0
        self.closed = 0

    def frame_graphs(self, lengths, min_count):
        self.asked.append((list(lengths), min_count))
        if min_count <= 0:
            return None
        outer = self

        class _Graphs:
            def classify(self, wav):
                outer.graph_calls += 1
                return outer.classify_batch(wav)

            def close(self):
                outer.closed += 1

        return _Graphs()


SCRIPT = [("en: English", 0.93), ("de: German", 0.95), ("en: English", 0.91), ("en: English", 0.9)]


@pytest.mark.parametrize("min_windows", [4, 0])
def test_windows_go_through_the_frame_graphs_when_offered(fake_ecapa, min_windows):
    """_classify asks for graphs with every window's sample count and the configured count, uses
    them for every window and closes them; with 0 (or none offered) classify_batch, the same."""
    regions = [(2.0, 17.0), (20.0, 21.5), (30.0, 30.6), (40.0, 46.0)]
    plain = _ScriptedClassifier(SCRIPT)
    fake_ecapa["classifier"] = plain
    ref = _ctx(regions)
    LanguageId()(ref)

    graphed = _GraphedClassifier(SCRIPT)
    fake_ecapa["classifier"] = graphed
    ctx = _ctx(regions)
    ctx.config.language_id.graph_min_windows = min_windows
    LanguageId()(ctx)
    # 5 s windows over regions of at least 3 s: 15 s -> three, 1.5 s and 0.6 s too short, 6 s -> two
    assert graphed.asked == [([5 * SR, 5 * SR, 5 * SR, 3 * SR, 3 * SR], min_windows)]
    assert graphed.calls == plain.calls == 5
    assert graphed.graph_calls == (5 if min_windows else 0)
    assert graphed.closed == (1 if min_windows else 0)
    assert ctx.language == ref.language
    assert ctx.language_windows == ref.language_windows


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

    def __getitem__(self, i):
        assert i == 0
        return self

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
