"""The pyannote backend against fake pyannote.audio / torch modules (never the real ones).

Covers the 4.x API (token=, DiarizeOutput.speaker_diarization, telemetry switch), the
3.x API (use_auth_token=, Annotation), the HF cache location, and the fallback to the
simple backend when loading fails.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, SpeechRegion
from audioanalizer.pipeline.stages.diarization import Diarization
from tests.synth import SR, A, B, SynthTurn, render

TOKEN = "hf_fake_test_token"


class _Seg:
    def __init__(self, start: float, end: float):
        self.start, self.end = start, end


class FakeAnnotation:
    def __init__(self, tracks):
        self.tracks = tracks  # [(start, end, label)]

    def itertracks(self, yield_label=False):
        for i, (s, e, label) in enumerate(self.tracks):
            yield (_Seg(s, e), i, label) if yield_label else (_Seg(s, e), i)


class FakeDiarizeOutput:  # pyannote.audio 4.x
    def __init__(self, tracks):
        self.speaker_diarization = FakeAnnotation(tracks)
        # 4.x also offers an overlap-free variant; the stage must not read it
        self.exclusive_speaker_diarization = FakeAnnotation([(0.0, 99.0, "WRONG")])


class FakePipeline:
    def __init__(self, result, log, infer_error=None, to_error=None):
        self.result, self.log = result, log
        self.infer_error, self.to_error = infer_error, to_error
        self.calls = []

    def to(self, device):
        self.log.append(("to", device))
        if self.to_error is not None:
            raise self.to_error
        return self

    def __call__(self, file, **kwargs):
        self.calls.append((file, kwargs))
        if self.infer_error is not None:
            raise self.infer_error
        return self.result


OVERLAPPING = [(0.5, 4.0, "spk_b"), (3.5, 6.0, "spk_a"), (6.5, 8.0, "spk_b")]


def _install(monkeypatch, *, api="4", result=None, load_error=None, returns_none=False,
             infer_error=None, to_error=None):
    """Put fake torch / pyannote modules in sys.modules; returns the call log."""
    log: list = []
    if result is None:
        result = FakeDiarizeOutput(OVERLAPPING) if api == "4" else FakeAnnotation(OVERLAPPING)
    pipeline = FakePipeline(result, log, infer_error=infer_error, to_error=to_error)

    def load(checkpoint, kwargs):
        log.append(("from_pretrained", checkpoint, kwargs))
        if load_error is not None:
            raise load_error
        return None if returns_none else pipeline

    class Pipeline:
        if api == "4":

            @classmethod
            def from_pretrained(cls, checkpoint, revision=None, hparams_file=None,
                                subfolder=None, token=None, cache_dir=None):
                return load(checkpoint, {"token": token, "cache_dir": cache_dir})

        else:

            @classmethod
            def from_pretrained(cls, checkpoint_path, hparams_file=None, use_auth_token=None,
                                cache_dir="~/.cache/torch/pyannote"):
                return load(checkpoint_path, {"use_auth_token": use_auth_token, "cache_dir": cache_dir})

    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a
    torch.device = lambda name: f"device:{name}"
    pyannote = types.ModuleType("pyannote")
    audio = types.ModuleType("pyannote.audio")
    audio.Pipeline = Pipeline
    audio.__version__ = "4.0.7" if api == "4" else "3.4.0"
    pyannote.audio = audio
    modules = {"torch": torch, "pyannote": pyannote, "pyannote.audio": audio}
    if api == "4":
        telemetry = types.ModuleType("pyannote.audio.telemetry")
        telemetry.set_telemetry_metrics = lambda enabled, save_choice_as_default=False: log.append(
            ("telemetry", enabled, save_choice_as_default)
        )
        audio.telemetry = telemetry
        modules["pyannote.audio.telemetry"] = telemetry
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    _guard_env(monkeypatch)
    log.append(("pipeline", pipeline))
    return log


def _guard_env(monkeypatch):
    """The stage sets these process-wide; monkeypatch restores them after the test."""
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    monkeypatch.setenv("PYANNOTE_CACHE", "~/.cache/torch/pyannote")


def _ctx(cfg=None, with_speech=False):
    cfg = cfg or Config()
    cfg.diarization.backend = "pyannote"
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    if with_speech:
        audio, _ = render([SynthTurn(A, 0.5, 4.0), SynthTurn(B, 4.5, 8.0)], 9.0)
        ctx.audio = audio
        ctx.speech_regions = [SpeechRegion(0.5, 4.0), SpeechRegion(4.5, 8.0)]
    else:
        ctx.audio = np.zeros(9 * SR, dtype=np.float32)
    ctx.sample_rate = SR
    return ctx


def _pipeline(log):
    return next(entry[1] for entry in log if entry[0] == "pipeline")


def _codes(ctx):
    return [w.code for w in ctx.warnings]


def test_pyannote4_loads_with_token_and_models_hub_and_keeps_overlap(monkeypatch):
    log = _install(monkeypatch, api="4")
    ctx = _ctx()
    Diarization()(ctx)

    loads = [e for e in log if e[0] == "from_pretrained"]
    assert loads == [("from_pretrained", ctx.config.diarization.model,
                      {"token": TOKEN, "cache_dir": ctx.config.models_dir / "hub"})]
    # telemetry is off before the pipeline is created (from_pretrained reports its init)
    order = [e[0] for e in log if e[0] in ("telemetry", "from_pretrained", "to")]
    assert order == ["telemetry", "from_pretrained", "to"]
    assert ("telemetry", False, False) in log  # off for this session, package config untouched
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"

    # .speaker_diarization (with overlap) is read, relabelled by first appearance
    assert [(d.start_sec, d.end_sec, d.speaker_id) for d in ctx.diar_segments] == [
        (0.5, 4.0, "SPK_00"), (3.5, 6.0, "SPK_01"), (6.5, 8.0, "SPK_00"),
    ]
    assert ctx.overlap_measurable is True
    assert ctx.overlap_spans() == [(3.5, 4.0)]
    assert ctx.speaker_count_confidence is None  # pyannote exposes none
    assert "OVERLAP_NOT_MEASURED" not in _codes(ctx) and "BACKEND_FALLBACK" not in _codes(ctx)
    info = ctx.pipeline_info.diarization
    assert (info.name, info.version, info.model) == ("pyannote.audio", "4.0.7", ctx.config.diarization.model)

    (file, kwargs), = _pipeline(log).calls
    assert file["sample_rate"] == SR and file["waveform"].shape == (1, len(ctx.audio))
    assert kwargs == {}


def test_pyannote3_uses_use_auth_token_and_models_hub(monkeypatch):
    log = _install(monkeypatch, api="3")
    cfg = Config()
    cfg.diarization.model = "pyannote/speaker-diarization-3.1"
    ctx = _ctx(cfg)
    Diarization()(ctx)
    loads = [e for e in log if e[0] == "from_pretrained"]
    # 3.x would otherwise look in ~/.cache/torch/pyannote and never find models/hub:
    # cache_dir covers the pipeline, PYANNOTE_CACHE its sub-models
    assert loads == [("from_pretrained", "pyannote/speaker-diarization-3.1",
                      {"use_auth_token": TOKEN, "cache_dir": cfg.models_dir / "hub"})]
    assert os.environ["PYANNOTE_CACHE"] == str(cfg.models_dir / "hub")
    assert [d.speaker_id for d in ctx.diar_segments] == ["SPK_00", "SPK_01", "SPK_00"]
    assert ctx.overlap_measurable is True


def test_pyannote3_with_huggingface_hub_1_falls_back(monkeypatch):
    # 3.x forwards use_auth_token to hf_hub_download, which huggingface_hub 1.x removed
    err = TypeError("hf_hub_download() got an unexpected keyword argument 'use_auth_token'")
    _install(monkeypatch, api="3", load_error=err)
    ctx = _ctx(with_speech=True)
    Diarization()(ctx)
    fallback = [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(fallback) == 1 and "huggingface_hub" in fallback[0].message
    assert ctx.pipeline_info.diarization.name == "simple-mfcc-agglomerative"
    assert ctx.diar_segments


class LocalEntryNotFoundError(FileNotFoundError):
    """Stands in for huggingface_hub's error when offline weights are missing."""


@pytest.mark.parametrize(
    "failure",
    [
        {"load_error": LocalEntryNotFoundError("plda/xvec_transform.npz not in cache")},
        {"load_error": OSError("You are trying to access a gated repo")},
        {"returns_none": True},
        {"to_error": RuntimeError("CUDA is not available")},
    ],
    ids=["missing-weights", "gated", "no-config", "device"],
)
def test_loading_failure_falls_back_to_simple(monkeypatch, failure):
    _install(monkeypatch, api="4", **failure)
    ctx = _ctx(with_speech=True)
    Diarization()(ctx)
    assert _codes(ctx).count("BACKEND_FALLBACK") == 1
    assert ctx.pipeline_info.diarization.name == "simple-mfcc-agglomerative"
    assert ctx.overlap_measurable is False
    assert _codes(ctx).count("OVERLAP_NOT_MEASURED") == 1
    assert ctx.diar_segments


def test_missing_package_falls_back_to_simple(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)  # import raises ImportError
    _guard_env(monkeypatch)
    ctx = _ctx(with_speech=True)
    Diarization()(ctx)
    assert "BACKEND_FALLBACK" in _codes(ctx)
    assert ctx.pipeline_info.diarization.name == "simple-mfcc-agglomerative"


def test_an_inference_error_falls_back_to_simple_and_says_why(monkeypatch):
    """A pyannote failure must not cost the run its speakers (the runner would only
    record STAGE_FAILED): the simple backend diarizes instead, with the reason."""
    _install(monkeypatch, api="4", infer_error=ValueError("bad waveform"))
    ctx = _ctx(with_speech=True)
    Diarization()(ctx)
    (warn,) = [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert "bad waveform" in warn.message
    assert ctx.pipeline_info.diarization.name == "simple-mfcc-agglomerative"
    assert ctx.diar_segments


def test_out_of_memory_on_the_gpu_is_retried_on_the_cpu(monkeypatch):
    log = _install(monkeypatch, api="4")
    pipeline = _pipeline(log)
    real = FakePipeline.__call__

    def oom_on_gpu(self, file, **kwargs):
        moves = [e[1] for e in self.log if e[0] == "to"]
        if moves and moves[-1] == "device:cuda":
            raise RuntimeError("CUDA out of memory")
        return real(self, file, **kwargs)

    monkeypatch.setattr(FakePipeline, "__call__", oom_on_gpu)
    ctx = _ctx()
    ctx.device = "cuda"
    Diarization()(ctx)
    assert [e[1] for e in log if e[0] == "to"] == ["device:cuda", "device:cpu"]
    (warn,) = [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert "out of memory" in warn.message and "ran on the CPU" in warn.message
    assert ctx.pipeline_info.diarization.name == "pyannote.audio"
    assert ctx.overlap_measurable is True
    assert pipeline.calls  # it ran


def test_cuda_asked_for_with_a_cpu_build_of_torch_runs_on_the_cpu(monkeypatch):
    log = _install(monkeypatch, api="4")
    pipeline = _pipeline(log)
    real_to = FakePipeline.to

    def to(self, device):
        if device == "device:cuda":
            self.log.append(("to", device))
            raise AssertionError("Torch not compiled with CUDA enabled")
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    ctx = _ctx()
    ctx.device = "cuda"
    Diarization()(ctx)
    assert ctx.pipeline_info.diarization.name == "pyannote.audio"
    assert any("running on the CPU" in w.message for w in ctx.warnings)
    assert pipeline.calls


def test_speaker_bounds_are_passed(monkeypatch):
    log = _install(monkeypatch, api="4")
    cfg = Config()
    cfg.diarization.min_speakers = cfg.diarization.max_speakers = 3
    Diarization()(_ctx(cfg))
    cfg2 = Config()
    cfg2.diarization.min_speakers, cfg2.diarization.max_speakers = 2, 5
    Diarization()(_ctx(cfg2))
    assert [kw for _, kw in _pipeline(log).calls] == [
        {"num_speakers": 3}, {"min_speakers": 2, "max_speakers": 5},
    ]


def test_pipeline_is_loaded_once_per_model_and_device(monkeypatch):
    log = _install(monkeypatch, api="4")
    stage = Diarization()
    stage(_ctx())
    stage(_ctx())
    assert sum(1 for e in log if e[0] == "from_pretrained") == 1
