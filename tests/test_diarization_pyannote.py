"""The pyannote backend against fake pyannote.audio / torch modules (never the real ones).

Covers the 4.x API (token=, DiarizeOutput.speaker_diarization, telemetry switch), the
3.x API (use_auth_token=, Annotation), the HF cache location, and the fallback to the
simple backend when loading fails.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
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
    ctx.config.diarization.own_code = False  # audioanalizer.community needs no package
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


# ------------------------------------------------- prefetch: the load on a background thread


def _outcome(ctx):
    return ([(w.code, w.message) for w in ctx.warnings], ctx.pipeline_info.diarization.name,
            [(d.start_sec, d.end_sec, d.speaker_id) for d in ctx.diar_segments], ctx.overlap_measurable)


def test_a_prefetched_load_runs_on_its_own_thread_and_serves_the_stage(monkeypatch):
    log = _install(monkeypatch, api="4")
    threads = []
    real_to = FakePipeline.to

    def to(self, device):
        threads.append(threading.current_thread().name)
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    ctx = _ctx()
    stage = Diarization()
    stage.prefetch(ctx)
    stage.prefetch(ctx)  # already loading: nothing more
    stage(ctx)
    assert threads == ["audioanalizer-pyannote-load"]
    assert [e[0] for e in log if e[0] in ("telemetry", "from_pretrained", "to")] == [
        "telemetry", "from_pretrained", "to"]
    assert [d.speaker_id for d in ctx.diar_segments] == ["SPK_00", "SPK_01", "SPK_00"]
    assert "BACKEND_FALLBACK" not in _codes(ctx)
    stage.prefetch(ctx)  # loaded: nothing more
    stage(ctx)
    assert [e[0] for e in log].count("from_pretrained") == 1
    assert threads == ["audioanalizer-pyannote-load"]


@pytest.mark.parametrize(
    "failure",
    [
        {},
        {"load_error": LocalEntryNotFoundError("plda/xvec_transform.npz not in cache")},
        {"load_error": OSError("You are trying to access a gated repo")},
        {"returns_none": True},
        {"to_error": RuntimeError("CUDA is not available")},
    ],
    ids=["fine", "missing-weights", "gated", "no-config", "device"],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_prefetched_load_reports_what_the_stage_s_own_load_reports(monkeypatch, failure, device):
    def run(prefetch):
        _install(monkeypatch, api="4", **failure)
        ctx = _ctx(with_speech=True)
        ctx.device = device
        stage = Diarization()
        if prefetch:
            stage.prefetch(ctx)
            assert stage._prefetch is not None
        stage(ctx)
        return _outcome(ctx)

    assert run(True) == run(False)


def test_a_prefetched_load_that_moves_to_the_cpu_warns_as_the_stage_would(monkeypatch):
    real_to = FakePipeline.to

    def to(self, device):
        if device == "device:cuda":
            self.log.append(("to", device))
            raise AssertionError("Torch not compiled with CUDA enabled")
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    outcomes = []
    for prefetch in (True, False):
        log = _install(monkeypatch, api="4")
        ctx = _ctx()
        ctx.device = "cuda"
        stage = Diarization()
        if prefetch:
            stage.prefetch(ctx)
        stage(ctx)
        assert stage._pyannote_device == "cpu" and _pipeline(log).calls
        outcomes.append(_outcome(ctx))
    assert outcomes[0] == outcomes[1]
    assert any("running on the CPU" in m for _c, m in outcomes[0][0])


def test_a_prefetch_for_other_settings_is_not_used(monkeypatch):
    log = _install(monkeypatch, api="4")
    ctx = _ctx()
    first = ctx.config.diarization.model
    stage = Diarization()
    stage.prefetch(ctx)
    ctx.config.diarization.model = "pyannote/another-pipeline"
    stage(ctx)
    assert [e[1] for e in log if e[0] == "from_pretrained"] == [first, "pyannote/another-pipeline"]
    assert stage._pyannote_key == ("pyannote/another-pipeline", ctx.device)


def test_no_prefetch_when_switched_off_or_not_pyannote(monkeypatch):
    log = _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.config.diarization.prefetch = False
    stage = Diarization()
    stage.prefetch(ctx)
    assert stage._prefetch is None
    ctx.config.diarization.prefetch = True
    ctx.config.diarization.backend = "simple"
    stage.prefetch(ctx)
    assert stage._prefetch is None
    assert not [e for e in log if e[0] == "from_pretrained"]


def test_a_prefetched_load_holds_the_front_lock_until_it_ends(monkeypatch):
    from audioanalizer.pipeline.base import FRONT_LOADS

    held: list[bool] = []
    real_to = FakePipeline.to

    def to(self, device):
        held.append(FRONT_LOADS.locked())
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    for failure in ({}, {"load_error": OSError("gated")}):
        _install(monkeypatch, api="4", **failure)
        stage = Diarization()
        assert not FRONT_LOADS.locked()
        ctx = _ctx()
        ctx.config.diarization.own_code = False  # (the package's load holds it)
        stage.prefetch(ctx)
        stage(ctx)
        assert not FRONT_LOADS.locked()  # let go when the load ended, or failed
    assert held == [True]  # held while the (first, successful) load ran


def test_a_load_by_our_own_code_does_not_hold_the_front_lock(monkeypatch):
    from audioanalizer import community
    from audioanalizer.pipeline.base import FRONT_LOADS

    held: list[bool] = []
    real_to = FakePipeline.to

    def to(self, device):
        held.append(FRONT_LOADS.locked())
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    _install(monkeypatch, api="4")
    monkeypatch.setattr(community, "expected", lambda config, cfg: True)
    monkeypatch.setattr(community, "load", lambda config, cfg: None)  # the package's after all
    ctx = _ctx()
    ctx.config.diarization.own_code = True
    stage = Diarization()
    stage.prefetch(ctx)
    stage(ctx)
    assert held == [False]
    assert not FRONT_LOADS.locked()
    # off, or a model it was not written for: the package is imported, under the lock
    monkeypatch.setattr(community, "expected", lambda config, cfg: False)
    stage = Diarization()
    stage.prefetch(ctx)
    stage(ctx)
    assert held == [False, True]


def test_no_front_lock_without_a_prefetch(monkeypatch):
    from audioanalizer.pipeline.base import FRONT_LOADS

    _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.config.diarization.prefetch = False
    stage = Diarization()
    stage.prefetch(ctx)
    assert not FRONT_LOADS.locked()
    stage(ctx)
    assert not FRONT_LOADS.locked()


def test_ahead_gives_a_context_only_while_a_prefetched_load_is_in_flight(monkeypatch):
    _install(monkeypatch, api="4")
    ctx = _ctx()
    stage = Diarization()
    assert stage.ahead(ctx) is None  # nothing loading
    stage.prefetch(ctx)
    with stage.ahead(ctx):  # on the CPU: nothing to switch
        pass
    stage(ctx)
    assert stage.ahead(ctx) is None  # loaded and used


def test_the_ahead_context_turns_tf32_off_as_pyannote_does_and_back_after():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "backends") or not hasattr(torch.backends, "cudnn"):
        pytest.skip("a stand-in torch")
    from audioanalizer.pipeline.stages.diarization import _tf32_off

    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        with _tf32_off("cuda"):
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        with _tf32_off("cpu"):
            assert torch.backends.cudnn.allow_tf32
        from audioanalizer.pipeline.stages.diarization import _Prefetch

        job = _Prefetch(())
        with _tf32_off("cuda", beside=job):  # beside an early run not started: back after
            pass
        assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
        with _tf32_off("cuda", beside=job):
            job.started = True  # the run started meanwhile: left off, as it has them
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


# ------------------------------------- early run (RUN-01): pyannote's run on the prefetch thread


def _threads_of_calls(monkeypatch):
    """Patch FakePipeline.__call__ to log the thread of every call; returns that log."""
    names: list[str] = []
    real = FakePipeline.__call__

    def call(self, file, **kwargs):
        names.append(threading.current_thread().name)
        return real(self, file, **kwargs)

    monkeypatch.setattr(FakePipeline, "__call__", call)
    return names


def _early(monkeypatch, *, early=True, device="cuda", change=None, **failure):
    """One stage call after prefetch (and start_early with `early`); `change(ctx)` runs between
    start_early and the stage. Returns (outcome, the pipeline's calls)."""
    log = _install(monkeypatch, api="4", **failure)
    ctx = _ctx(with_speech=True)
    ctx.device = device
    stage = Diarization()
    stage.prefetch(ctx)
    if early:
        stage.start_early(ctx)
        stage._prefetch.thread.join()
    if change is not None:
        change(ctx)
    stage(ctx)
    return _outcome(ctx), _pipeline(log).calls


def test_an_early_run_runs_on_the_prefetch_thread_and_the_stage_takes_it(monkeypatch):
    names = _threads_of_calls(monkeypatch)
    early, calls = _early(monkeypatch)
    assert names == ["audioanalizer-pyannote-load"] and len(calls) == 1
    assert calls[0][1] == {} and calls[0][0]["sample_rate"] == SR
    names.clear()
    inline, _ = _early(monkeypatch, early=False)
    assert names == [threading.main_thread().name]
    assert early == inline


@pytest.mark.parametrize("failure", [
    {"infer_error": RuntimeError("CUDA out of memory")},
    {"load_error": OSError("You are trying to access a gated repo")},
    {"to_error": RuntimeError("CUDA is not available")},
], ids=["inference", "gated", "device"])
def test_an_early_run_gives_what_the_stage_s_own_run_gives(monkeypatch, failure):
    assert _early(monkeypatch, **failure)[0] == _early(monkeypatch, early=False, **failure)[0]


def test_an_early_run_that_fails_on_the_gpu_is_run_again_by_the_stage(monkeypatch):
    real = FakePipeline.__call__
    tries = []

    def oom_once(self, file, **kwargs):
        tries.append(threading.current_thread().name)
        if len(tries) == 1:
            raise RuntimeError("CUDA out of memory")
        return real(self, file, **kwargs)

    monkeypatch.setattr(FakePipeline, "__call__", oom_once)
    outcome, _ = _early(monkeypatch)
    assert tries == ["audioanalizer-pyannote-load", threading.main_thread().name]
    assert "BACKEND_FALLBACK" not in [c for c, _m in outcome[0]]  # the stage's own run went fine
    assert outcome[1] == "pyannote.audio"


@pytest.mark.parametrize("change", [
    lambda ctx: setattr(ctx.config.diarization, "max_speakers", 3),
    lambda ctx: setattr(ctx.config.diarization, "embedding_fp16", False),
    lambda ctx: setattr(ctx.config.diarization, "embedding_shared", False),
    lambda ctx: setattr(ctx.config.diarization, "segmentation_fp16", False),
    lambda ctx: setattr(ctx, "audio", ctx.audio.copy()),
    lambda ctx: setattr(ctx, "sample_rate", 8000),
], ids=["speakers", "fp16", "shared", "segmentation", "audio", "rate"])
def test_an_early_run_on_other_inputs_is_not_taken(monkeypatch, change):
    names = _threads_of_calls(monkeypatch)
    _, calls = _early(monkeypatch, change=change)
    assert names == ["audioanalizer-pyannote-load", threading.main_thread().name]
    assert len(calls) == 2


def test_an_early_run_with_another_thread_count_is_not_taken(monkeypatch):
    """The run sets torch's threads to 1 for a Silero VAD (silero-vad's import sets that for
    the process); the stage runs it itself when its own thread has another count."""
    per_thread = threading.local()
    names = _threads_of_calls(monkeypatch)

    def run(main_threads):
        _install(monkeypatch, api="4")
        torch = sys.modules["torch"]
        torch.set_num_threads = lambda n: setattr(per_thread, "n", n)
        torch.get_num_threads = lambda: getattr(per_thread, "n", 8)
        per_thread.n = main_threads
        names.clear()
        ctx = _ctx()
        ctx.device = "cuda"
        assert ctx.config.vad.backend == "silero"
        stage = Diarization()
        stage.prefetch(ctx)
        stage.start_early(ctx)
        stage(ctx)
        return list(names)

    load, main = "audioanalizer-pyannote-load", threading.main_thread().name
    assert run(1) == [load]
    assert run(8) == [load, main]


@pytest.mark.parametrize("how", ["cpu", "off", "no-prefetch"])
def test_no_early_run_off_cuda_switched_off_or_without_a_prefetch(monkeypatch, how):
    names = _threads_of_calls(monkeypatch)
    _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.device = "cpu" if how == "cpu" else "cuda"
    ctx.config.diarization.early_run = how != "off"
    ctx.config.diarization.prefetch = how != "no-prefetch"
    stage = Diarization()
    stage.prefetch(ctx)
    stage.start_early(ctx)
    assert stage._prefetch is None or stage._prefetch.early is None
    stage(ctx)
    assert names == [threading.main_thread().name]


def test_the_stage_ends_a_prefetch_thread_that_was_given_no_early_run(monkeypatch):
    names = _threads_of_calls(monkeypatch)
    _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.device = "cuda"
    stage = Diarization()
    stage.prefetch(ctx)
    thread = stage._prefetch.thread
    stage(ctx)  # no start_early: the thread waits after its load until the stage lets it end
    assert not thread.is_alive() and names == [threading.main_thread().name]


def test_settling_cancels_an_early_run_that_has_not_started(monkeypatch):
    gate = threading.Event()
    real_to = FakePipeline.to

    def slow_to(self, device):
        gate.wait(10)
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", slow_to)
    log = _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.device = "cuda"
    stage = Diarization()
    stage.prefetch(ctx)
    stage.start_early(ctx)
    thread = stage._prefetch.thread
    stage.settle_prefetch(0.01)  # the load is still in flight
    gate.set()
    thread.join(10)
    assert not thread.is_alive() and _pipeline(log).calls == []


def test_ahead_s_context_minds_the_early_run(monkeypatch):
    """With an early run, ahead's context is told of its prefetch (it leaves TensorFloat-32 off
    once that run has started); without one it restores the flags as before."""
    _install(monkeypatch, api="4")
    seen = []
    from audioanalizer.pipeline.stages import diarization as D

    monkeypatch.setattr(D, "_tf32_off", lambda device, beside=None: seen.append(beside)
                        or contextlib.nullcontext())
    for early in (False, True):
        ctx = _ctx()
        ctx.device = "cuda"
        stage = Diarization()
        stage.prefetch(ctx)
        job = stage._prefetch
        if early:
            stage.start_early(ctx)
        with stage.ahead(ctx):
            pass
        stage(ctx)
        assert seen[-1] is (job if early else None)
        if early:
            assert job.started  # the run turned the flags off under the lock


def test_an_early_run_that_never_starts_leaves_ahead_s_context_restoring(monkeypatch):
    """A load that moves the pipeline to the CPU (or fails) runs no early run, so language ID's
    context puts the flags back as without one (the STT after it computes as before)."""
    real_to = FakePipeline.to

    def to(self, device):
        if device == "device:cuda":
            raise AssertionError("Torch not compiled with CUDA enabled")
        return real_to(self, device)

    monkeypatch.setattr(FakePipeline, "to", to)
    _install(monkeypatch, api="4")
    ctx = _ctx()
    ctx.device = "cuda"
    stage = Diarization()
    stage.prefetch(ctx)
    job = stage._prefetch
    stage.start_early(ctx)
    job.thread.join()  # loaded on the CPU: no run
    stage(ctx)
    assert job.early is not None and not job.started


def _fake_helpers(monkeypatch, name="lightning.pytorch.utilities.model_helpers", restricted=True):
    import inspect as _inspect

    mod = types.ModuleType(name)
    mod.inspect = _inspect
    if restricted:
        mod._restricted_classmethod_impl = object
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_lightning_s_stack_has_no_source_context_while_the_pipeline_loads(monkeypatch):
    # review DIA-02: lightning's restricted classmethods call inspect.stack() for the frames' file names
    import inspect as _inspect

    from audioanalizer.pipeline.stages import diarization as D

    monkeypatch.delenv(D._STACK0_ENV, raising=False)
    mod = _fake_helpers(monkeypatch)
    other = _fake_helpers(monkeypatch, "pytorch_lightning.utilities.model_helpers", restricted=False)
    with D._lightning_stack0() as n:
        assert n == 1 and isinstance(mod.inspect, D._Stack0) and other.inspect is _inspect
        got, want = mod.inspect.stack(), _inspect.stack()
        assert mod.inspect.getmodule is _inspect.getmodule  # the rest is the real module's
    assert mod.inspect is _inspect
    assert all(f.code_context is None for f in got)
    # the same files (got starts with _Stack0.stack's own frame, want with this one)
    assert [f.filename for f in got[1:]] == [f.filename for f in want]
    with pytest.raises(RuntimeError), D._lightning_stack0():
        raise RuntimeError
    assert mod.inspect is _inspect  # put back on an error too
    monkeypatch.setenv(D._STACK0_ENV, "0")
    with D._lightning_stack0() as n:
        assert n == 0 and mod.inspect is _inspect


def test_lightning_s_restricted_classmethod_decides_as_before_under_stack0(monkeypatch):
    pl = pytest.importorskip("lightning.pytorch")
    from audioanalizer.pipeline.stages import diarization as D

    monkeypatch.delenv(D._STACK0_ENV, raising=False)
    m = pl.LightningModule()
    with pytest.raises(TypeError) as before:  # on an instance, outside TorchScript
        m.load_from_checkpoint("missing.ckpt")
    with D._lightning_stack0() as n:
        assert n >= 1
        with pytest.raises(TypeError) as under:
            m.load_from_checkpoint("missing.ckpt")
    assert str(under.value) == str(before.value)


@pytest.mark.parametrize("fp16", [False, True])
def test_the_embedding_switches_are_set_from_the_config_for_each_call(fp16):
    """_run_pyannote sets the pipeline's _aa_half from diarization.embedding_fp16 and its _aa_share from
    diarization.embedding_shared (and whether the installed per-chunk embeddings can do either)
    before each call."""
    pytest.importorskip("torch")
    from audioanalizer.pipeline.stages.diarization import _run_pyannote

    seen = []

    class Recording(FakePipeline):
        def __call__(self, file, **kwargs):
            seen.append((self._aa_half, self._aa_share))
            return super().__call__(file, **kwargs)

    for ok in (True, False):
        pipe = Recording(FakeDiarizeOutput(OVERLAPPING), [])
        pipe._aa_half, pipe._aa_half_ok = (not fp16), ok
        pipe._aa_share, pipe._aa_share_ok = fp16, ok
        cfg = Config()
        cfg.diarization.embedding_fp16, cfg.diarization.embedding_shared = fp16, not fp16
        segments, _ = _run_pyannote(pipe, _ctx(cfg), cfg.diarization)
        assert [s.speaker_id for s in segments] == ["spk_b", "spk_a", "spk_b"]
    assert seen == [(fp16, not fp16), (False, False)]
    plain = FakePipeline(FakeDiarizeOutput(OVERLAPPING), [])  # no per-chunk embeddings: nothing set
    _run_pyannote(plain, _ctx(), Config().diarization)
    assert not hasattr(plain, "_aa_half")


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_the_segmentation_s_fp16_and_batch_are_set_from_the_config_for_each_call(device):
    """_run_pyannote sets the pipeline's _aa_seg_half from diarization.segmentation_fp16 (on CUDA only), and the
    batch that goes with it."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from audioanalizer.pipeline.stages.diarization import _SEGMENTATION_BATCH, _run_pyannote

    seen = []

    class Recording(FakePipeline):
        def __call__(self, file, **kwargs):
            seen.append((self._aa_seg_half, self.segmentation_batch_size))
            return super().__call__(file, **kwargs)

    pipe = Recording(FakeDiarizeOutput(OVERLAPPING), [])
    pipe.device = SimpleNamespace(type=device)
    pipe._aa_seg_half, pipe._aa_seg_batch, pipe.segmentation_batch_size = False, 32, 32
    cfg = Config()
    for on in (True, False):
        cfg.diarization.segmentation_fp16 = on
        _run_pyannote(pipe, _ctx(cfg), cfg.diarization)
    cuda = device == "cuda"
    assert seen == [(cuda, _SEGMENTATION_BATCH if cuda else 32), (False, 32)]
