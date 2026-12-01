"""Who spoke when. Backend-swappable.

Backends (``config.diarization.backend``):

- ``pyannote``: ``config.diarization.model`` (default
  ``pyannote/speaker-diarization-community-1``), that model by ``audioanalizer.community``
  (``config.diarization.own_code``), others via ``pyannote.audio`` 4.x
  (``pyannote/speaker-diarization-3.1`` with 3.x also loads). Lazy import; weights
  come from the HF cache in ``models_dir/hub``, the token from ``$<hf_token_env>``.
  Telemetry is switched off. A missing package, missing / partial / gated weights or
  a failing device move fall back to ``simple`` with a ``BACKEND_FALLBACK`` warning.
  ``Diarization.prefetch`` (the runner calls it once ingest has the audio) starts that load
  on a background thread, beside the stages before this one; the stage waits for it and
  reports what loading it itself would have (``config.diarization.prefetch``). On CUDA
  ``Diarization.start_early`` (the runner, once ingest has the audio) has that thread run the
  pipeline too, as soon as it is loaded, and the stage takes what it found when that run is
  the one it would make itself (``config.diarization.early_run``).
- ``nemo``: not implemented. Falls back to ``simple`` with a warning.
- ``simple``: model-free MFCC(+log-f0) windows over the VAD regions, Ward
  agglomerative clustering, speaker count by a separation test (see
  :func:`simple_diarization`). One label per window, so it cannot represent
  overlapping speech: ``ctx.overlap_measurable`` is False and ``OVERLAP_NOT_MEASURED``
  is warned. Used by tests and ``Config.model_free()``.

Speaker ids are opaque ``SPK_00``, ``SPK_01``... ordered by first appearance.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from audioanalizer.config import DiarizationConfig
from audioanalizer.pipeline.base import FRONT_LOADS, Context, DiarSegment, SpeechRegion
from audioanalizer.schema import output as S

# "simple" backend knobs (not language- or speaker-specific, so they live here)
_WIN_SEC = 0.5
_HOP_SEC = 0.25
_N_MFCC = 20
_N_MELS = 40
_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 500.0
# log-f0 is one feature against 20 MFCCs; weight it so pitch can still split speakers.
_F0_WEIGHT = 3.0
# Speaker-count test. Two clusters are two speakers when their windows are at least this
# many pooled within-cluster standard deviations apart along the line joining their
# centroids (Fisher d'). Cutting ONE Gaussian cluster in two with a hyperplane already
# gives d' = 2.65 (3.46 for a uniform cluster); Ward cuts of one synthetic voice measured
# 2.6-3.5 and distinct synthetic voices >= 5.5. Not yet calibrated on real speech.
_MIN_SPEAKER_DPRIME = 4.5
# A cluster with less speech than this is a fragment (overlap, cough, transition), not a
# speaker: it never counts towards the speaker count and its windows join the nearest speaker.
_MIN_SPEAKER_SEC = 1.0
# The speaker count is chosen on at most this many evenly spaced windows (Ward linkage
# needs O(n^2) memory); every window is then assigned to the nearest speaker centroid.
_MAX_SELECTION_WINDOWS = 3000
# Fragments peel off between speaker splits; this many Ward cuts per candidate speaker
# bound the search.
_CUTS_PER_SPEAKER = 4
# How long prefetch waits for base.FRONT_LOADS before loading without it (an earlier run's
# import thread on it; the front's own imports take a few seconds)
_FRONT_WAIT_SEC = 30.0


@dataclass
class _EarlyRun:
    """A pyannote run on the prefetch thread (Diarization.start_early): what it runs on, as it was
    when ingest ended, and what it found."""

    audio: Any
    sample_rate: int
    cfg: DiarizationConfig  # a copy: the stage compares its own settings with these
    threads: int | None  # torch's intra-op threads for the run; None: as that thread has them
    threads_used: int | None = None  # what torch gave the run (None: no torch.get_num_threads)
    result: tuple[list[DiarSegment], float | None] | None = None
    error: BaseException | None = None


@dataclass
class _Prefetch:
    """A pyannote load running on a background thread (Diarization.prefetch), and the run of
    the loaded pipeline after it there (``early``), when start_early gives one."""

    key: tuple
    thread: threading.Thread | None = None
    result: tuple[Any, str] | None = None  # (pipeline, the device it runs on)
    error: BaseException | None = None
    warnings: list[tuple[str, str]] = field(default_factory=list)  # (code, message), in order
    # the loaded thread waits for this (start_early, the stage or settle_prefetch sets it), then
    # runs `early` if it was given and the run was not cancelled
    go: threading.Event = field(default_factory=threading.Event)
    early: _EarlyRun | None = None
    cancel: bool = False
    # the early run has turned TensorFloat-32 off (under `flags`, which ahead's context takes too)
    started: bool = False
    flags: threading.Lock = field(default_factory=threading.Lock)


class Diarization:
    name = "diarization"
    requires = ("audio", "speech_regions")
    provides = ("diar_segments",)

    def __init__(self) -> None:
        self._pyannote_pipeline: Any = None
        self._pyannote_key: tuple[str, str] | None = None
        self._pyannote_device: str | None = None  # where the loaded pipeline runs
        self._prefetch: _Prefetch | None = None
        self._early: _EarlyRun | None = None  # the joined prefetch's run, for this call

    def prefetch(self, ctx: Context) -> None:
        """Start loading the pyannote pipeline on a background thread, so that its imports and
        weights load while the stages before this one run (Silero's VAD call leaves the GIL to
        it). ``__call__`` waits for that load and reports what loading it itself would have
        reported: the same warnings, in order, and the same errors, so the same fallbacks.
        A load that imports pyannote.audio holds base.FRONT_LOADS until it ends (Stt.prefetch's
        imports wait for it); community.py's imports nothing large and does not.
        On CUDA with ``diarization.early_run`` the thread then waits for ``start_early``'s run
        (or the stage, or settle_prefetch) before it ends.
        Nothing when the backend is not pyannote, ``diarization.prefetch`` is off, or the
        pipeline is already loaded or loading."""
        cfg = ctx.config.diarization
        if cfg.backend != "pyannote" or not cfg.prefetch or self._prefetch is not None:
            return
        if self._pyannote_pipeline is not None and self._pyannote_key == (cfg.model, ctx.device):
            return
        job = _Prefetch(_prefetch_key(ctx, cfg))
        config, device, settings = ctx.config, ctx.device, cfg.model_copy(deep=True)
        early = cfg.early_run and str(device).startswith("cuda")
        # the front's other background imports wait for this load (base.FRONT_LOADS); a lock
        # some earlier run's thread still holds is not waited for long
        held = not _own_expected(config, settings) and FRONT_LOADS.acquire(timeout=_FRONT_WAIT_SEC)

        def work() -> None:
            try:
                job.result = _load_pyannote_pipeline(config, settings, device, job.warnings)
            except BaseException as exc:  # noqa: BLE001 - __call__ raises it as its own load would
                job.error = exc
            finally:
                if held:
                    FRONT_LOADS.release()
            if early and job.error is None:
                job.go.wait()
                _run_early(job)

        thread = threading.Thread(target=work, name="audioanalizer-pyannote-load", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # no thread to be had: the stage loads it itself
            if held:
                FRONT_LOADS.release()
            return
        job.thread = thread
        self._prefetch = job

    def start_early(self, ctx: Context) -> None:
        """Once ingest has the audio (the runner): the thread ``prefetch`` started runs the
        pipeline on it as soon as its load has ended, beside the stages before this one (the VAD,
        the audio-quality checks, language ID run ahead of this stage), and ``__call__`` takes what
        that run found when it is the run the stage would make: the same audio, speaker bounds and
        embedding_fp16, embedding_shared, and torch's intra-op thread count as the stage's thread has it then (the
        run sets 1 when the VAD is Silero, whose import sets that for the process; the stage
        checks). TensorFloat-32 is off for the run, as pyannote turns it off at every call, and
        stays off, as it does after the stage (``ahead``'s context for language ID does not turn
        it back on once the run has started).
        Otherwise, or when that run failed, the stage runs pyannote itself as before, and its
        retry on the CPU after it. Nothing off CUDA, with ``diarization.early_run`` off, or
        without a prefetched load for these settings (a pipeline an earlier run loaded is run in
        the stage)."""
        cfg = ctx.config.diarization
        job = self._prefetch
        if (job is None or job.thread is None or job.early is not None or job.cancel
                or not cfg.early_run or ctx.audio is None or not str(ctx.device).startswith("cuda")
                or job.key != _prefetch_key(ctx, cfg)):
            return
        vad = getattr(ctx.config, "vad", None)
        threads = 1 if getattr(vad, "backend", None) == "silero" else None
        job.early = _EarlyRun(ctx.audio, ctx.sample_rate, cfg.model_copy(deep=True), threads)
        job.go.set()

    def release_front(self) -> None:
        """Let go of the loaded pyannote pipeline (runner._release_front: no stage after the
        front uses it); a later run of this stage loads it again."""
        self._pyannote_pipeline = None
        self._pyannote_key = None
        self._pyannote_device = None

    def settle_prefetch(self, timeout: float) -> None:
        """Wait, at most `timeout` seconds, for the load ``prefetch`` started to end (the
        runner, for a run that ends before this stage); an early run not started yet is not
        started."""
        job = self._prefetch
        if job is not None and job.thread is not None:
            job.cancel = True
            job.go.set()
            job.thread.join(timeout)

    def ahead(self, ctx: Context) -> contextlib.AbstractContextManager | None:
        """While the pyannote load ``prefetch`` started is in flight: a context for a stage run
        before this one meanwhile (the runner's _AHEAD), in which it computes as it would after
        this stage: pyannote's pipeline turns TensorFloat-32 off on CUDA for the rest of the
        process when it runs (pyannote.audio's fix_reproducibility, at every call), so inside the
        context it is off, and the flags are back as they were when it ends, unless an early run
        (``start_early``) has started by then: that run has them off, and turning them back on
        would change its convolutions (pyannote leaves them off after it anyway). None when no
        load is in flight: the stage then keeps its place."""
        job = self._prefetch
        if job is None or job.thread is None:
            return None
        return _tf32_off(ctx.device, beside=job if job.early is not None else None)

    def __call__(self, ctx: Context) -> None:
        assert ctx.audio is not None, "diarization requires ctx.audio"
        cfg = ctx.config.diarization
        backend = cfg.backend

        if backend == "nemo":
            # NeMo's diarization API (ClusteringDiarizer / NeuralDiarizer with an
            # OmegaConf manifest) is not wired here on purpose: we do not want to
            # guess its call signature. Fall back rather than fail the run.
            ctx.warn(
                "BACKEND_FALLBACK",
                "diarization: nemo backend is not implemented; falling back to simple",
            )
            backend = "simple"

        if backend == "pyannote":
            try:
                pipeline = self._load_pyannote(ctx, cfg)
            except (ImportError, OSError, RuntimeError, AssertionError) as exc:
                ctx.warn(
                    "BACKEND_FALLBACK",
                    f"diarization: pyannote unavailable ({exc}); falling back to simple",
                )
                backend = "simple"
            else:
                result = self._early_result(ctx, cfg)
                if result is None:
                    result = self._run_pyannote_or_retry(ctx, cfg, pipeline)
                if result is None:
                    backend = "simple"
                else:
                    segments, conf = result
                    ctx.overlap_measurable = True
                    name, version = _backend_of(pipeline)
                    ctx.pipeline_info.diarization = S.ModelInfo(name=name, version=version, model=cfg.model)

        if backend == "simple":
            segments, conf = simple_diarization(
                ctx.audio, ctx.sample_rate, ctx.speech_regions, cfg, warn=ctx.warn
            )
            ctx.overlap_measurable = False
            if not any(w.code == "OVERLAP_NOT_MEASURED" for w in ctx.warnings):
                ctx.warn(
                    "OVERLAP_NOT_MEASURED",
                    "diarization: the simple backend gives every moment one speaker, so "
                    "overlap and interruption metrics are not measured",
                )
            ctx.pipeline_info.diarization = S.ModelInfo(name="simple-mfcc-agglomerative")

        ctx.diar_segments = relabel_by_first_appearance(segments)
        ctx.speaker_count_confidence = conf
        if not ctx.diar_segments:
            ctx.warn("NO_SPEAKERS", "diarization: no speaker segments produced")

    # ---------------------------------------------------------------- pyannote

    def _early_result(self, ctx: Context, cfg: DiarizationConfig):
        """(segments, confidence) the early run (``start_early``) found, when it ran the pipeline
        this call loaded on the same audio with the same settings and torch's thread count as
        this thread has it now; else None (the stage runs pyannote itself: an early run that
        failed leaves its memory to the CUDA cache first, as the retry does)."""
        e, self._early = self._early, None
        if e is None or (e.result is None and e.error is None):
            return None
        if e.error is not None:
            _empty_cuda_cache()
            return None
        if (e.audio is not ctx.audio or e.sample_rate != ctx.sample_rate
                or _run_args(e.cfg) != _run_args(cfg) or e.threads_used != _torch_threads(None)):
            return None
        return e.result

    def _run_pyannote_or_retry(self, ctx: Context, cfg: DiarizationConfig, pipeline: Any):
        """(segments, confidence) from pyannote; on a failure on the GPU (out of memory,
        a driver error) once more on the CPU; None (warned) when that fails too."""
        try:
            return _run_pyannote(pipeline, ctx, cfg)
        except Exception as exc:  # noqa: BLE001 - CUDA OOM, a pyannote bug: not the run
            first = f"{type(exc).__name__}: {exc}"
        _empty_cuda_cache()
        if self._pyannote_device not in (None, "cpu"):
            try:
                import torch

                pipeline.to(torch.device("cpu"))
                self._pyannote_device = "cpu"
                result = _run_pyannote(pipeline, ctx, cfg)
            except Exception as exc:  # noqa: BLE001
                first += f"; on the CPU: {type(exc).__name__}: {exc}"
            else:
                ctx.warn("BACKEND_FALLBACK",
                         f"diarization: pyannote failed on {ctx.device} ({first}); ran on the CPU")
                return result
        ctx.warn("BACKEND_FALLBACK", f"diarization: pyannote failed ({first}); falling back to simple")
        return None

    def _load_pyannote(self, ctx: Context, cfg: DiarizationConfig) -> Any:
        """The pyannote pipeline for (model, device), loaded once per stage instance: the
        prefetched one (``prefetch``) when it was started for this model, device and
        settings, otherwise loaded here (``_load_pyannote_pipeline``).

        Raises ImportError (package missing or unusable) or OSError (weights missing,
        partial or gated; huggingface_hub's errors subclass OSError); the caller falls
        back on these. A device the pipeline cannot move to (CUDA asked for with a CPU
        build of torch: AssertionError; a driver error: RuntimeError) leaves it on the
        CPU with a warning.
        """
        key = (cfg.model, ctx.device)
        self._early = None
        if self._pyannote_pipeline is not None and self._pyannote_key == key:
            return self._pyannote_pipeline
        job, self._prefetch = self._prefetch, None
        if job is not None and job.thread is not None:
            job.go.set()  # no early run given: the thread ends after its load
            job.thread.join()
            if job.key != _prefetch_key(ctx, cfg):
                job = None  # started for another model, device or settings: not this load
            elif job.error is None:
                self._early = job.early
        warns: list[tuple[str, str]] = []
        try:
            if job is not None:
                warns = job.warnings
                if job.error is not None:
                    raise job.error
                assert job.result is not None
                pipeline, device = job.result
            else:
                pipeline, device = _load_pyannote_pipeline(ctx.config, cfg, ctx.device, warns)
        finally:
            for code, message in warns:
                ctx.warn(code, message)
        self._pyannote_pipeline = pipeline
        self._pyannote_key = key
        self._pyannote_device = device
        return pipeline


@contextlib.contextmanager
def _tf32_off(device: str, beside: _Prefetch | None = None):
    """TensorFloat-32 off for CUDA matmuls and cuDNN convolutions, as pyannote.audio's
    fix_reproducibility leaves it on a CUDA device, then back as it was; with `beside` (a prefetch
    given an early run) back only if that run has not started by then (decided under its
    ``flags`` lock, which the run takes to start); nothing off CUDA."""
    if not str(device).startswith("cuda"):
        yield
        return
    import torch

    lock = beside.flags if beside is not None else contextlib.nullcontext()
    with lock:
        flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        _set_tf32_off(torch)
    try:
        yield
    finally:
        with lock:
            if beside is None or not beside.started:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def _set_tf32_off(torch: Any) -> None:
    """Both TensorFloat-32 flags off, as fix_reproducibility sets them (nothing on a stand-in
    torch without torch.backends)."""
    backends = getattr(torch, "backends", None)
    if backends is None:
        return
    backends.cuda.matmul.allow_tf32 = False
    backends.cudnn.allow_tf32 = False


def _torch_threads(n: int | None) -> int | None:
    """torch's intra-op thread count for this thread, set to `n` first when given (None
    without torch or its thread calls)."""
    torch = sys.modules.get("torch")
    if n is not None and hasattr(torch, "set_num_threads"):
        torch.set_num_threads(n)
    get = getattr(torch, "get_num_threads", None)
    return int(get()) if get is not None else None


def _run_args(cfg: DiarizationConfig) -> tuple:
    """The settings _run_pyannote reads."""
    return (cfg.min_speakers, cfg.max_speakers, cfg.segmentation_fp16, cfg.embedding_fp16, cfg.embedding_shared,
            cfg.short_split_max_sec, cfg.short_split_distance, cfg.short_split_min_rows)


def _run_early(job: _Prefetch) -> None:
    """The prefetch thread's run of its loaded pipeline (Diarization.start_early), when one was
    given, not cancelled, and the pipeline is on CUDA: TensorFloat-32 off first (pyannote's own
    call would turn it off; the run sees it off throughout: ``started`` is set with it, under the
    lock ahead's context decides under), torch's thread count as given, then _run_pyannote on the
    audio as it was given; its result or error go to the run for the stage."""
    e = job.early
    if e is None or job.cancel or job.result is None:
        return
    pipeline, used = job.result
    if not str(used).startswith("cuda"):
        return
    try:
        import torch

        with job.flags:
            job.started = True
            _set_tf32_off(torch)
        e.threads_used = _torch_threads(e.threads)
        e.result = _run_pyannote(pipeline, SimpleNamespace(audio=e.audio, sample_rate=e.sample_rate),
                                 e.cfg)
    except BaseException as exc:  # noqa: BLE001 - the stage runs it itself after a failure
        e.error = exc


def _prefetch_key(ctx: Context, cfg: DiarizationConfig) -> tuple:
    """What a pyannote load depends on: a prefetched load serves the stage only if equal."""
    c = ctx.config
    return (cfg.model, ctx.device, cfg.embedding_per_chunk, cfg.own_code, str(c.models_dir), c.hf_token_env,
            os.environ.get(c.hf_token_env))


# lightning's model_helpers, whose restricted classmethods (load_from_checkpoint, which
# pyannote's Model.from_pretrained calls for the segmentation and the embedding model) look
# for torch/jit in every frame's file name with inspect.stack() (review DIA-02)
_LIGHTNING_HELPERS = ("lightning.pytorch.utilities.model_helpers",
                      "pytorch_lightning.utilities.model_helpers")
_STACK0_ENV = "AUDIOANALIZER_LIGHTNING_STACK0"  # "0": inspect.stack() as lightning calls it


class _Stack0:
    """``inspect`` for lightning's model_helpers while the pyannote pipeline loads: stack()
    without the source lines around each frame (context 0), the rest the real module's.
    A FrameInfo's filename is getsourcefile(frame) or getfile(frame) whatever the context,
    so lightning's is_scripting test is the same; context 1 also read each frame's source
    (linecache) and mapped every loaded module to its file (inspect.getmodule, a realpath
    each): 0.27 s of the load's 2.80 s on the MSI (opt-dia02; the Whisper load after it the
    same, 1.71 -> 1.68 s)."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def stack(self, context: int = 1) -> list:
        return self._real.stack(0)


@contextlib.contextmanager
def _lightning_stack0():
    """While open, lightning's model_helpers modules (those loaded, each holding the real
    ``inspect`` and its restricted classmethod) see _Stack0; put back on the way out."""
    swapped = []
    if os.environ.get(_STACK0_ENV, "1") != "0":
        for name in _LIGHTNING_HELPERS:
            mod = sys.modules.get(name)
            if (mod is not None and getattr(mod, "inspect", None) is inspect
                    and hasattr(mod, "_restricted_classmethod_impl")):
                mod.inspect = _Stack0(inspect)
                swapped.append(mod)
    try:
        yield len(swapped)
    finally:
        for mod in swapped:
            mod.inspect = inspect


def _load_pyannote_pipeline(config: Any, cfg: DiarizationConfig, device: str,
                            warns: list[tuple[str, str]]) -> tuple[Any, str]:
    """(the pyannote pipeline for cfg.model, the device it runs on), loaded from the HF cache
    in ``config.models_dir/hub``; the warnings the load gives are appended to `warns` as
    (code, message), for the stage to report (``Context.warn`` is the stage's, and this may
    run on a background thread). Raises what ``Diarization._load_pyannote`` documents. With
    ``diarization.own_code`` and where it is the one audioanalizer.community was written for, its
    pipeline, without pyannote.audio; else pyannote's (_load_package)."""
    own = None
    if getattr(cfg, "own_code", False):
        from audioanalizer import community

        own = community.load(config, cfg)
    pipeline = own if own is not None else _load_package(config, cfg)
    import torch

    try:
        pipeline.to(torch.device(device))
    except (RuntimeError, AssertionError) as exc:
        if device == "cpu":
            raise
        warns.append(("BACKEND_FALLBACK",
                      f"diarization: pyannote cannot run on {device} ({exc}); running on the CPU"))
        pipeline.to(torch.device("cpu"))
        used = "cpu"
    else:
        used = device
    if own is None:
        if cfg.embedding_per_chunk:
            _install_embeddings_per_chunk(pipeline)
        _install_arrays(pipeline)
        _install_half_lstm(pipeline)
    return pipeline, used


def _own_expected(config: Any, cfg: DiarizationConfig) -> bool:
    """Whether ``_load_pyannote_pipeline`` will try audioanalizer.community."""
    if not getattr(cfg, "own_code", False):
        return False
    from audioanalizer import community

    return community.expected(config, cfg)


def _backend_of(pipeline: Any) -> tuple[str, str | None]:
    """(name, version) of what ran the diarization, for the output's pipeline info."""
    from audioanalizer import __version__, community

    if isinstance(pipeline, community.Pipeline):
        return "audioanalizer.community", __version__
    return "pyannote.audio", _pyannote_version()


def _load_package(config: Any, cfg: DiarizationConfig) -> Any:
    """pyannote.audio's pipeline for cfg.model, on the CPU.
    torchmetrics, which pyannote's import pulls in, is imported without its transformers-backed
    text and multimodal metrics (audioanalizer._tmimport): diarization uses none of them. lightning,
    which it imports too, is imported without torch._dynamo (audioanalizer._dynlazy): the STT's model
    classes import it later on their own thread."""
    from audioanalizer import _dynlazy, _tmimport

    _tmimport.install()
    _dynlazy.install()
    cache_dir = config.models_dir / "hub"  # where scripts/download_models.py writes
    _prepare_pyannote(cache_dir)
    from pyannote.audio import Pipeline

    token = os.environ.get(config.hf_token_env)
    if "token" in inspect.signature(Pipeline.from_pretrained).parameters:  # >= 4.0
        with _lightning_stack0():
            pipeline = Pipeline.from_pretrained(cfg.model, token=token, cache_dir=cache_dir)
    else:  # 3.x: its default cache_dir is ~/.cache/torch/pyannote, not the HF cache
        try:
            with _lightning_stack0():
                pipeline = Pipeline.from_pretrained(
                    cfg.model, use_auth_token=token, cache_dir=cache_dir
                )
        except TypeError as exc:  # 3.x forwards use_auth_token, which hub >= 1.0 removed
            raise ImportError(
                "pyannote.audio 3.x does not work with huggingface_hub >= 1.0; "
                "install pyannote.audio >= 4"
            ) from exc
    if pipeline is None:
        raise FileNotFoundError(
            f"pyannote pipeline '{cfg.model}' not found in {cache_dir} "
            f"(download it with scripts/download_models.py; gated: set ${config.hf_token_env})"
        )
    return pipeline


def _install_embeddings_per_chunk(pipeline: Any) -> bool:
    """Replace the pipeline's get_embeddings (pyannote 4.x SpeakerDiarization) with
    _embeddings_per_chunk; False, and nothing changed, when the pipeline is not the shape
    that function was written for (another pyannote version or embedding model)."""
    import types

    emb = getattr(pipeline, "_embedding", None)
    model = getattr(emb, "model_", None)
    resnet = getattr(model, "resnet", None)
    needed = ("_audio", "embedding_batch_size", "get_embeddings")
    if (resnet is None or getattr(resnet, "two_emb_layer", True) or not all(hasattr(pipeline, n) for n in needed)
            or not hasattr(emb, "min_num_samples") or not hasattr(emb, "sample_rate")):
        return False
    pipeline.get_embeddings = types.MethodType(_embeddings_per_chunk, pipeline)
    trunk = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "pool", "seg_1")
    pipeline._aa_half_ok = (hasattr(model, "compute_fbank") and not getattr(model, "fbank_only", False)
                            and all(hasattr(resnet, n) for n in trunk))
    pipeline._aa_half = False
    pipeline._aa_share_ok = pipeline._aa_half_ok and _fbank_is_known(model)
    pipeline._aa_share = False
    return True


# What _install_arrays replaces: the source, as pyannote.audio 4.0 has it, of the functions whose
# results it makes another way (sha256, first 16 digits). Another source: pyannote's own stay.
_ARRAYS_SOURCES = {
    "reconstruct": "dcc07ec3890daf4e", "to_diarization": "e298939741869ba3", "to_annotation": "790584fc8b37c710",
    "Binarize.__call__": "bb520b7e9f6f5729", "Inference.aggregate": "b874c31926ee62a7",
}


def _arrays_sources(pipeline: Any) -> dict[str, str]:
    """The sources of the pyannote functions that _install_arrays replaces, as _ARRAYS_SOURCES has them."""
    import hashlib

    from pyannote.audio.core.inference import Inference
    from pyannote.audio.utils.signal import Binarize

    found = {n: getattr(type(pipeline), n) for n in ("reconstruct", "to_diarization", "to_annotation")}
    found |= {"Binarize.__call__": Binarize.__call__, "Inference.aggregate": Inference.aggregate}
    return {n: hashlib.sha256(inspect.getsource(f).encode()).hexdigest()[:16] for n, f in found.items()}


# PyanNet.forward as _half_lstm was written from (as _ARRAYS_SOURCES), and the chunks of a batch: those its
# LSTM takes together (its time is mostly the 589 steps, however many chunks), and its SincNet (most of the memory).
_SEGMENTATION_SOURCE = "2e40af2101c2c578"
_SEGMENTATION_BATCH, _SINCNET_BATCH = 128, 32


def _install_half_lstm(pipeline: Any) -> bool:
    """Let the pipeline's segmentation model (pyannote.audio 4.0's PyanNet, one LSTM of all layers) run its LSTM in
    fp16 where the pipeline's _aa_seg_half says so (DiarizationConfig.segmentation_fp16, set per call by
    _run_pyannote) and the audio is on CUDA; False, and nothing changed, for another model."""
    import hashlib

    net = getattr(getattr(pipeline, "_segmentation", None), "model", None)
    try:
        source = hashlib.sha256(inspect.getsource(type(net).forward).encode()).hexdigest()[:16]
        ok = source == _SEGMENTATION_SOURCE and net.hparams.lstm["monolithic"] and net.hparams.linear["num_layers"] > 0
    except (AttributeError, OSError, TypeError, KeyError):
        return False
    if not ok or not hasattr(pipeline, "segmentation_batch_size"):
        return False
    plain = net.forward

    def forward(waveforms: Any) -> Any:
        half = pipeline._aa_seg_half and waveforms.device.type == "cuda"
        return _half_lstm(net, waveforms) if half else plain(waveforms)

    net.forward = forward
    pipeline._aa_seg_half, pipeline._aa_seg_batch = False, pipeline.segmentation_batch_size
    return True


def _half_lstm(net: Any, waveforms: Any) -> Any:
    """PyanNet.forward with the LSTM under fp16 autocast, again in fp32 where that is not finite. The SincNet
    stays fp32: its fp16 changes 2.5 to 5.5 % of the speaker time, the LSTM's 0.04 to 0.2 % (seg-half, 2026-11-24)."""
    import warnings

    import torch
    import torch.nn.functional as F

    x = torch.cat([net.sincnet(p) for p in waveforms.split(_SINCNET_BATCH)]).transpose(1, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the cast weights are not one piece of memory
        with torch.autocast("cuda", dtype=torch.float16):
            y = net.lstm(x)[0]
    y = y.float()
    if not torch.isfinite(y).all():
        y = net.lstm(x)[0]
    for linear in net.linear:
        y = F.leaky_relu(linear(y))
    return net.activation(net.classifier(y))


def _install_arrays(pipeline: Any) -> bool:
    """Replace the pipeline's reconstruct and to_annotation (pyannote.audio 4.0's SpeakerDiarization) with
    the same results made over arrays instead of a Python step a frame (_reconstruct, _to_annotation), and give its
    clustering's linkage the same distances made on several threads (_linkage). False, and nothing
    changed, where pyannote's source is not the one these were written from."""
    import types

    try:
        if _arrays_sources(pipeline) != _ARRAYS_SOURCES:
            return False
        from pyannote.audio.pipelines import clustering
    except (ImportError, AttributeError, OSError, TypeError):
        return False
    pipeline.reconstruct = types.MethodType(_reconstruct, pipeline)
    pipeline.to_annotation = types.MethodType(_to_annotation, pipeline)
    pipeline._aa_count = None
    real = getattr(clustering, "linkage", None)
    if real is not None and not hasattr(real, "_aa_real"):
        clustering.linkage = _linkage(real)
    return True


def _reconstruct(self: Any, segmentations: Any, hard_clusters: np.ndarray, count: Any) -> Any:
    """SpeakerDiarization.reconstruct: per chunk and cluster the highest of its local speakers, summed over the chunks,
    and per frame as many clusters as `count` says, the most active first. For segmentations of
    zeros and ones, whose sums are whole numbers; others, and cluster numbers below -2, go to
    pyannote's own.

    A run asks twice, with one `count` whose values are capped at 1 in between: the second time for
    an exclusive diarization, which is not read here and is left empty."""
    from pyannote.core import SlidingWindow, SlidingWindowFeature

    if count is self._aa_count:
        return SlidingWindowFeature(np.zeros((2, 1), dtype=np.float32), count.sliding_window)
    self._aa_count = count
    data, chunks = segmentations.data, segmentations.sliding_window
    clusters = np.asarray(hard_clusters)
    ones = data == 1
    if not (ones | (data == 0)).all() or ((clusters < 0) & (clusters != -2)).any():
        return type(self).reconstruct(self, segmentations, hard_clusters, count)
    n_chunks, n_frames, n_local = data.shape
    frames = count.sliding_window
    frames = SlidingWindow(start=chunks.start, duration=frames.duration, step=frames.step)
    total = frames.closest_frame(chunks.start + chunks.duration + (n_chunks - 1) * chunks.step
                                 + 0.5 * frames.duration) + 1
    n_clusters = int(clusters.max()) + 1
    active = np.zeros((total, n_clusters), dtype=np.float32)
    for c, row in enumerate(clusters.tolist()):
        at = frames.closest_frame(chunks[c].start + 0.5 * frames.duration)
        here = active[at: at + n_frames]
        for k in set(row):
            if k != -2:
                local = [s for s in range(n_local) if row[s] == k]
                here[:, k] += ones[c, :, local[0]] if len(local) == 1 else ones[c][:, local].any(1)
    most = int(count.data.max())
    if n_clusters < most:
        active = np.pad(active, ((0, 0), (0, most - n_clusters)))
    activations = SlidingWindowFeature(active, frames)
    extent = activations.extent & count.extent
    activations = activations.crop(extent, return_data=False)
    count = count.crop(extent, return_data=False)
    order = np.argsort(-activations.data, axis=-1)
    n = min(len(count.data), len(order))
    binary = np.zeros_like(activations.data)
    taken = np.arange(order.shape[1]) < count.data[:n, :1].astype(np.int64)
    np.put_along_axis(binary[:n], order[:n], taken.astype(binary.dtype), axis=-1)
    return SlidingWindowFeature(binary, activations.sliding_window)


def _to_annotation(self: Any, discrete_diarization: Any, min_duration_on: float = 0.0,
                   min_duration_off: float = 0.0) -> Any:
    """SpeakerDiarization.to_annotation (Binarize at 0.5) for zeros and ones: each speaker's runs of frames,
    from the middle of the first to the middle of the first one after it."""
    from pyannote.core import Annotation, Segment
    from pyannote.core.utils.generators import string_generator

    data, frames = discrete_diarization.data, discrete_diarization.sliding_window
    on = data > 0.5
    if min_duration_on > 0 or len(data) < 2 or not ((data == 1) | (data == 0)).all():
        return type(self).to_annotation(discrete_diarization, min_duration_on=min_duration_on,
                                        min_duration_off=min_duration_off)
    annotation, tracks = Annotation(), string_generator()
    labels = discrete_diarization.labels
    for k in range(data.shape[1]):
        track = next(tracks)
        edges = np.flatnonzero(np.diff(np.concatenate([[False], on[:, k], [False]])))
        for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
            annotation[Segment(frames[a].middle, frames[min(b, len(data) - 1)].middle), track] = (
                k if labels is None else labels[k])
    return annotation.support(collar=min_duration_off) if min_duration_off > 0.0 else annotation


_LINKAGE_MIN = 500  # rows from which the distances are worth several threads


def _linkage(real: Any) -> Any:
    """scipy's linkage, given the Euclidean distances between the rows (the ones it would make itself, _distances)."""

    def linkage(y: Any, method: str = "single", metric: Any = "euclidean", **kw: Any) -> Any:
        a = np.asarray(y)
        if a.ndim == 2 and len(a) >= _LINKAGE_MIN and metric == "euclidean" and np.isfinite(a).all():
            y = _distances(a)
        return real(y, method=method, metric=metric, **kw)

    linkage._aa_real = real  # type: ignore[attr-defined]
    return linkage


def _distances(x: np.ndarray, rows: int = 64) -> np.ndarray:
    """scipy.spatial.distance.pdist(x), made in blocks of rows on several threads (it leaves the GIL)."""
    import concurrent.futures as cf

    from scipy.spatial.distance import cdist

    from audioanalizer import dsp

    x = np.ascontiguousarray(x, dtype=np.float64)
    n = len(x)
    out = np.empty(n * (n - 1) // 2)

    def block(a: int) -> None:
        d = cdist(x[a: a + rows], x[a:])
        for i in range(len(d)):
            r = a + i
            at = r * (2 * n - r - 1) // 2
            out[at: at + n - 1 - r] = d[i, i + 1:]

    with cf.ThreadPoolExecutor(max(1, dsp.cpu_threads())) as pool:
        list(pool.map(block, range(0, n, rows)))
    return out


def _fbank_is_known(model: Any) -> bool:
    """Whether the embedding model's features are what _embeddings_shared makes: frames of 25 ms each
    10 ms of 16 kHz audio, none past the end, no dither, the whole chunk's mean subtracted."""
    kw = getattr(getattr(model, "_fbank", None), "keywords", None) or {}
    hparams = getattr(model, "hparams", None)
    span = hparams.get("fbank_centering_span") if hasattr(hparams, "get") else None
    return (kw.get("frame_length") == 25 and kw.get("frame_shift") == 10 and not kw.get("dither")
            and kw.get("sample_frequency") == 16000 and kw.get("snip_edges", True) and span is None)


def _half_trunk(torch: Any, model: Any, waveforms: Any, weights: Any, half: bool = True) -> Any:
    """model(waveforms, weights=weights) for pyannote 4.0's WeSpeakerResNet34 with one embedding
    layer (its forward and resnet.forward, step by step), the convolution trunk (conv1 to
    layer4) under fp16 autocast; the fbank, the statistics pooling and the embedding layer in
    fp32 on the trunk's output cast back. half=False: the same steps without autocast, which
    are the model's own (the tests hold them to its forward bit for bit)."""
    import torch.nn.functional as F

    r = model.resnet
    fbank = model.compute_fbank(waveforms)
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        x = fbank.permute(0, 2, 1).unsqueeze(1)
        out = F.relu(r.bn1(r.conv1(x)))
        out = r.layer4(r.layer3(r.layer2(r.layer1(out))))
    return r.seg_1(r.pool(out.float(), weights=weights))


def _embeddings_per_chunk(self: Any, file: Any, binary_segmentations: Any, exclude_overlap: bool = False,
                          hook: Any = None) -> np.ndarray:
    """pyannote 4.0's SpeakerDiarization.get_embeddings (same masks, same exclude-overlap
    rule), computing each chunk's ResNet frames once: the embedding model takes weights of
    shape (batch, speakers, frames) and pools the same frames once per speaker. Batches hold
    embedding_batch_size chunks; the last is padded to that size with copies of its first
    chunk (dropped from the result), so cuDNN never sees a new batch size.

    On a CUDA device the next batch is made on the CPU (crops, masks, stacking) while the GPU
    runs the one before: a batch's result is copied into pinned memory behind its kernels and
    read once the next batch is queued (the next batch's host-to-device copy waits for the
    stream, so it is there by then). Same kernels on the same inputs in the same order, so
    the same numbers; the hook gets the same calls, each a batch later.

    With the pipeline's _aa_half (DiarizationConfig.embedding_fp16, set per call by
    _run_pyannote) and on CUDA, the batches go through _half_trunk; a batch whose embeddings
    are not all finite is run again through the model in fp32 when it is read. With its
    _aa_share (DiarizationConfig.embedding_shared) the chunks share their frames, where they can
    (_embeddings_shared).

    Returns (num_chunks, num_speakers, dimension), like pyannote's."""
    import math
    import warnings

    import torch

    if getattr(self, "training", False):  # pyannote's training cache: its own code
        return type(self).get_embeddings(self, file, binary_segmentations, exclude_overlap=exclude_overlap,
                                         hook=hook)
    data = binary_segmentations.data
    num_chunks, num_frames, num_speakers = data.shape
    if exclude_overlap:
        duration = binary_segmentations.sliding_window.duration
        num_samples = duration * self._embedding.sample_rate
        min_num_frames = math.ceil(num_frames * self._embedding.min_num_samples / num_samples)
        clean_data = data * (1.0 * (np.sum(data, axis=2, keepdims=True) < 2))
    else:
        min_num_frames = -1
        clean_data = data
    model = self._embedding.model_
    device = self._embedding.device
    on_cuda = torch.device(device).type == "cuda"
    half = on_cuda and bool(getattr(self, "_aa_half", False))
    if getattr(self, "_aa_share", False):
        shared = _embeddings_shared(self, file, binary_segmentations, clean_data, min_num_frames, half, hook)
        if shared is not None:
            return shared
    size = max(1, int(self.embedding_batch_size))
    total = math.ceil(num_chunks / size)
    if hook is not None:
        hook("embeddings", None, total=total, completed=0)

    def launch(waves: list, weights: list):
        """The batch's embeddings: an array off CUDA; on CUDA (pinned copy, its event, rows, and
        with half the batch's device inputs for an fp32 rerun)."""
        n = len(waves)
        waves = waves + [waves[0]] * (size - n)
        weights = weights + [weights[0]] * (size - n)
        w = torch.vstack(waves)  # (size, 1, samples)
        m = torch.from_numpy(np.stack(weights))  # (size, speakers, frames)
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wd, md = w.to(device), m.to(device)
            e = _half_trunk(torch, model, wd, md) if half else model(wd, weights=md)
            if not on_cuda:
                return e.cpu().numpy()[:n]
            host = torch.empty(e.shape, dtype=e.dtype, pin_memory=True)
            host.copy_(e, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        return host, done, n, (wd, md) if half else None

    out: list[np.ndarray] = []
    pending: list = []

    def collect() -> None:
        """Read the batch before the last one queued into `out` (and tell the hook)."""
        p = pending.pop(0)
        if isinstance(p, np.ndarray):
            out.append(p)
        else:
            host, done, n, again = p
            done.synchronize()
            got = host.numpy()[:n]
            if again is not None and not np.isfinite(got).all():
                with torch.inference_mode(), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got = model(again[0], weights=again[1]).cpu().numpy()[:n]
            out.append(got.copy())
        if hook is not None:
            hook("embeddings", out[-1], total=total, completed=len(out))

    waves: list = []
    weights: list = []
    for (chunk, masks), clean_masks in zip(binary_segmentations, clean_data):
        waveform, _ = self._audio.crop(file, chunk, mode="pad")  # (1, samples)
        masks = np.nan_to_num(masks, nan=0.0).astype(np.float32)
        clean_masks = np.nan_to_num(clean_masks, nan=0.0).astype(np.float32)
        weights.append(np.stack([cm if np.sum(cm) > min_num_frames else m
                                 for m, cm in zip(masks.T, clean_masks.T)]))  # (speakers, frames)
        waves.append(waveform[None])
        if len(waves) == size:
            pending.append(launch(waves, weights))
            waves, weights = [], []
            if len(pending) > 1:
                collect()
    if waves:
        pending.append(launch(waves, weights))
    while pending:
        collect()
    return np.concatenate(out, axis=0) if out else np.zeros((0, num_speakers, 0), dtype=np.float32)


# What _embeddings_shared computes together, in chunks, and around it, in fbank frames (10 ms): context on
# each side (the trunk sees 112), the frames around each whose mean is subtracted from it; _TRUNK fbank
# frames are one of the trunk's
_SHARE_CHUNKS, _SHARE_MARGIN, _SHARE_MEAN, _TRUNK = 64, 160, 500, 8


def _embeddings_shared(self: Any, file: Any, segmentations: Any, clean_data: np.ndarray,
                       min_num_frames: int, half: bool, hook: Any = None) -> np.ndarray | None:
    """get_embeddings with the chunks' ResNet frames computed once: pyannote embeds a 10 s chunk each
    second, so its trunk goes over every second ten times. Here it goes over stretches of many
    chunks, and every chunk's statistics are pooled from its own frames of them, with its own masks
    (as _embeddings_per_chunk makes them). What a chunk's frames differ in from the chunk's alone:
    what is before and after the chunk (seen up to 1.1 s away at its ends, silence alone), the mean that is
    subtracted (of the 5 s around each frame, the chunk's 10 s alone), and every other chunk's
    place on the trunk's 80 ms (40 ms off). None (nothing done) when the chunks are not more than a
    batch, or not a 16 kHz one-channel waveform's on the fbank's 10 ms."""
    import torch
    import torch.nn.functional as F

    data, window = segmentations.data, segmentations.sliding_window
    model, device = self._embedding.model_, torch.device(self._embedding.device)
    wav = file.get("waveform") if hasattr(file, "get") else None
    hop, length, n = 160, 400, len(data)
    if (wav is None or getattr(wav, "ndim", 0) != 2 or wav.shape[0] != 1 or "channel" in file
            or file.get("sample_rate") != 16000 or self._embedding.sample_rate != 16000
            or n <= int(self.embedding_batch_size) or device.type not in ("cuda", "cpu")):
        return None
    starts = np.floor((window.start + window.step * np.arange(n)) * 16000 + 1e-6).astype(np.int64)
    step = int(starts[1] - starts[0])
    if step % hop or starts[0] % hop or (np.diff(starts) != step).any():
        return None
    starts, step = starts // hop, step // hop
    size = 1 + (round(window.duration * 16000) - length) // hop  # fbank frames of a chunk
    n_trunk = size
    for _ in range(3):
        n_trunk = (n_trunk + 1) // 2
    masks = np.nan_to_num(data, nan=0.0).astype(np.float32)
    clean = np.nan_to_num(clean_data, nan=0.0).astype(np.float32)
    weights = np.where((clean.sum(1) > min_num_frames)[:, None], clean, masks).transpose(0, 2, 1)
    real = 1 + max(0, wav.shape[1] - length) // hop  # fbank frames of the recording
    need = int(starts[-1]) + size  # the last chunk runs past the recording's end: silence, as cropped
    wav = F.pad(wav[0], (0, max(0, (need - 1) * hop + length - wav.shape[1])))
    # one length for every stretch but the last, so that cuDNN sees one size
    longest = (_SHARE_CHUNKS - 1) * step + size + 2 * _SHARE_MARGIN + _TRUNK
    before = _SHARE_MEAN // 2
    total = -(-n // _SHARE_CHUNKS)
    if hook is not None:
        hook("embeddings", None, total=total, completed=0)

    def stretch(g: int, half: bool) -> Any:
        at = starts[g: g + _SHARE_CHUNKS]
        a = max(0, int(at[0]) - _SHARE_MARGIN) // _TRUNK * _TRUNK
        b = min(need, int(at[-1]) + size + _SHARE_MARGIN)
        aa, bb = max(0, a - before), min(need, b + before)
        piece = wav[aa * hop: (bb - 1) * hop + length].to(device)
        fbank = model._fbank(piece[None] * (1 << 15))  # (frames, mels)
        good = min(bb, real) - aa  # those of the recording: the means are of them
        sums = torch.cat([fbank.new_zeros(1, fbank.shape[1], dtype=torch.float64), fbank[:good].double().cumsum(0)])
        lo = torch.arange(a, b, device=device) - before - aa
        hi = (lo + _SHARE_MEAN).clamp(max=good)
        lo = lo.clamp(min=0)
        if aa == 0:  # a frame at the recording's ends has as many around it as any
            hi = hi.clamp(min=min(_SHARE_MEAN, good))
        if bb >= real:
            lo = lo.clamp(max=max(0, good - _SHARE_MEAN))
        lo, hi = lo.clamp(0, good), hi.clamp(0, good)
        x = fbank[a - aa: b - aa] - ((sums[hi] - sums[lo]) / (hi - lo).clamp(min=1)[:, None]).float()
        if b < need:  # the recording's last frames end as a chunk's do, with nothing after them
            x = F.pad(x, (0, 0, 0, longest - x.shape[0]))
        r = model.resnet
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            y = F.relu(r.bn1(r.conv1(x.T[None, None])))
            y = r.layer4(r.layer3(r.layer2(r.layer1(y))))[0]  # (channels, mels / 8, frames / 8)
        first = torch.from_numpy(np.floor((at - a) / _TRUNK + 0.5).astype(np.int64)).to(device)
        y = y[:, :, first[:, None] + torch.arange(n_trunk, device=device)].permute(2, 0, 1, 3)
        w = torch.from_numpy(weights[g: g + _SHARE_CHUNKS]).to(device)
        return r.seg_1(r.pool(y.float(), weights=w))

    def run(half: bool) -> np.ndarray:
        got = []
        with torch.inference_mode():
            for k in range(total):
                got.append(stretch(k * _SHARE_CHUNKS, half))
                if hook is not None:
                    hook("embeddings", None, total=total, completed=k + 1)
            return torch.cat(got).cpu().numpy()

    out = run(half)
    return run(False) if half and not np.isfinite(out).all() else out


def _prepare_pyannote(cache_dir: Path) -> None:
    """Environment for pyannote.audio, set before it is imported.

    - PYANNOTE_CACHE: 3.x loads a pipeline's sub-models (segmentation, embedding) from
      here, read at import (default ~/.cache/torch/pyannote); 4.x ignores it.
    - telemetry: 4.x exports usage traces to otel.pyannote.ai unless switched off. The
      variable is read at import and on every call; set_telemetry_metrics (4.x only)
      is the documented switch. Switched off, its module is imported without OpenTelemetry
      (audioanalizer._pyatele: no exporter, provider or worker thread made for it).
    """
    os.environ["PYANNOTE_CACHE"] = str(cache_dir)
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    from audioanalizer import _pyatele

    _pyatele.install()
    try:
        from pyannote.audio.telemetry import set_telemetry_metrics
    except ImportError:
        return
    set_telemetry_metrics(False)


def _pyannote_version() -> str | None:
    import pyannote.audio

    return getattr(pyannote.audio, "__version__", None)


def _run_pyannote(
    pipeline: Any, ctx: Context, cfg: DiarizationConfig
) -> tuple[list[DiarSegment], float | None]:
    """Diarize ctx.audio with a loaded pipeline. Errors here are not caught (no fallback
    hides an inference failure)."""
    import torch

    assert ctx.audio is not None
    waveform = torch.from_numpy(np.ascontiguousarray(ctx.audio, dtype=np.float32))[None]
    kwargs: dict[str, int] = {}
    if cfg.min_speakers is not None and cfg.min_speakers == cfg.max_speakers:
        kwargs["num_speakers"] = cfg.min_speakers
    else:
        if cfg.min_speakers is not None:
            kwargs["min_speakers"] = cfg.min_speakers
        if cfg.max_speakers is not None:
            kwargs["max_speakers"] = cfg.max_speakers

    if hasattr(pipeline, "_aa_half"):
        pipeline._aa_half = bool(cfg.embedding_fp16 and pipeline._aa_half_ok)
        pipeline._aa_share = bool(cfg.embedding_shared and getattr(pipeline, "_aa_share_ok", False))
    if hasattr(pipeline, "_aa_split"):  # audioanalizer.community: the speaker count on short recordings
        pipeline._aa_split = ((cfg.short_split_max_sec, cfg.short_split_distance, cfg.short_split_min_rows)
                              if cfg.short_split_max_sec > 0 else None)
    if hasattr(pipeline, "_aa_seg_half"):
        pipeline._aa_seg_half = cfg.segmentation_fp16 and getattr(pipeline, "device", None) is not None and (
            pipeline.device.type == "cuda")
        pipeline.segmentation_batch_size = _SEGMENTATION_BATCH if pipeline._aa_seg_half else pipeline._aa_seg_batch
    result = pipeline({"waveform": waveform, "sample_rate": ctx.sample_rate}, **kwargs)
    # 4.x returns a DiarizeOutput whose .speaker_diarization keeps overlapping speech
    # (.exclusive_speaker_diarization would drop it); 3.x returns the Annotation itself.
    annotation = getattr(result, "speaker_diarization", result)

    segments = [
        DiarSegment(start_sec=float(turn.start), end_sec=float(turn.end), speaker_id=str(label))
        for turn, _, label in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda d: (d.start_sec, d.end_sec))
    # pyannote does not expose a speaker-count confidence (its clustering
    # threshold is internal). Report None ("not computed") rather than a number
    # that would read like a measurement.
    return segments, None


# ---------------------------------------------------------------------- helpers


def relabel_by_first_appearance(segments: list[DiarSegment]) -> list[DiarSegment]:
    """Map arbitrary labels to SPK_00, SPK_01... in order of first start time."""
    ordered = sorted(segments, key=lambda d: (d.start_sec, d.end_sec))
    mapping: dict[str, str] = {}
    for d in ordered:
        if d.speaker_id not in mapping:
            mapping[d.speaker_id] = f"SPK_{len(mapping):02d}"
    return [
        DiarSegment(start_sec=d.start_sec, end_sec=d.end_sec, speaker_id=mapping[d.speaker_id])
        for d in ordered
    ]


# ---------------------------------------------------------------- simple backend


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: float | None = None):
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1). Cached and read-only."""
    fmax = fmax or sr / 2.0
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        if c == lo:
            c += 1
        if hi == c:
            hi += 1
        hi = min(hi, fb.shape[1] - 1)
        for k in range(lo, c):
            fb[m - 1, k] = (k - lo) / (c - lo)
        for k in range(c, hi):
            fb[m - 1, k] = (hi - k) / (hi - c)
    fb.setflags(write=False)
    return fb


@lru_cache(maxsize=8)
def _dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II basis, rows 0..n_out-1. Cached and read-only (review DIA-06: the
    simple backend's windows made it again each, some 12,000 times an hour)."""
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    basis[0] *= 1.0 / np.sqrt(2.0)
    out = basis * np.sqrt(2.0 / n_in)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=8)
def _hamming(n: int) -> np.ndarray:
    """np.hamming(n) as one row, cached and read-only (review DIA-06)."""
    w = np.hamming(n)[None, :]
    w.setflags(write=False)
    return w


_FRAME_INDEX: dict[tuple[int, int], np.ndarray] = {}
_FRAME_INDEX_MAX = 4096  # frames: a grid this long or shorter is kept


def _frame_index(frame: int, hop: int, n_frames: int) -> np.ndarray:
    """The sample index of every frame, shape (n_frames, frame): row i is i * hop + 0..frame-1.
    Grids up to _FRAME_INDEX_MAX frames are kept per (frame, hop), read-only; a shorter one is
    the first rows of a longer (review DIA-06)."""
    kept = _FRAME_INDEX.get((frame, hop))
    if kept is not None and len(kept) >= n_frames:
        return kept[:n_frames]
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    if n_frames <= _FRAME_INDEX_MAX:
        idx.setflags(write=False)
        _FRAME_INDEX[(frame, hop)] = idx
    return idx


def mfcc(
    x: np.ndarray,
    sr: int,
    n_mfcc: int = _N_MFCC,
    n_mels: int = _N_MELS,
    frame_sec: float = 0.025,
    hop_sec: float = 0.010,
    n_fft: int = 512,
) -> np.ndarray:
    """MFCC frames, shape (n_frames, n_mfcc). Coefficient 0 (energy) is excluded so
    the features are loudness-invariant."""
    x = np.asarray(x, dtype=np.float64)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    frame = round(frame_sec * sr)
    hop = round(hop_sec * sr)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n_frames = 1 + (len(x) - frame) // hop
    frames = x[_frame_index(frame, hop, n_frames)] * _hamming(frame)
    spec = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel = np.log(spec @ fb.T + 1e-10)
    dct = _dct_matrix(n_mfcc + 1, n_mels)
    return (mel @ dct.T)[:, 1:]


def estimate_f0_hz(
    x: np.ndarray,
    sr: int,
    fmin: float = _F0_MIN_HZ,
    fmax: float = _F0_MAX_HZ,
    frame_sec: float = 0.04,
    hop_sec: float = 0.02,
    voicing_threshold: float = 0.3,
) -> float:
    """Median autocorrelation f0 over voiced frames; NaN if nothing is voiced."""
    x = np.asarray(x, dtype=np.float64)
    frame = round(frame_sec * sr)
    hop = round(hop_sec * sr)
    lag_min = int(sr / fmax)
    lag_max = min(int(sr / fmin), frame - 1)
    if len(x) < frame or lag_max <= lag_min:
        return float("nan")
    n_frames = 1 + (len(x) - frame) // hop
    frames = x[_frame_index(frame, hop, n_frames)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * frame)))
    spec = np.fft.rfft(frames, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:, :frame]
    r0 = ac[:, 0] + 1e-12
    ac = ac / r0[:, None]
    # ignore frames that are essentially silent
    energy_ok = r0 > np.max(r0) * 1e-3
    seg = ac[:, lag_min : lag_max + 1]
    peak_lag = np.argmax(seg, axis=1) + lag_min
    peak_val = seg[np.arange(len(seg)), peak_lag - lag_min]
    voiced = (peak_val > voicing_threshold) & energy_ok
    if not np.any(voiced):
        return float("nan")
    return float(np.median(sr / peak_lag[voiced]))


def _windows_for_region(r: SpeechRegion, win: float, hop: float) -> list[tuple[float, float]]:
    length = r.end_sec - r.start_sec
    if length <= win:
        return [(r.start_sec, r.end_sec)]
    starts = np.arange(r.start_sec, r.end_sec - win + 1e-9, hop)
    out = [(float(s), float(s + win)) for s in starts]
    if out[-1][1] < r.end_sec - 1e-6:  # tail window flush with region end
        out.append((r.end_sec - win, r.end_sec))
    return out


def _window_features(
    audio: np.ndarray, sr: int, regions: list[SpeechRegion]
) -> tuple[list[tuple[int, float, float]], np.ndarray]:
    """(region index, start, end) of every analysis window and its standardised
    features: mean MFCC and, when anything is voiced, weighted log-f0."""
    windows: list[tuple[int, float, float]] = []
    feats: list[np.ndarray] = []
    for ri, r in enumerate(regions):
        for ws, we in _windows_for_region(r, _WIN_SEC, _HOP_SEC):
            x = audio[int(ws * sr) : int(we * sr)]
            if len(x) < int(0.1 * sr):
                continue
            x = np.asarray(x, dtype=np.float64)  # once for both (they would each convert it)
            f0 = estimate_f0_hz(x, sr)
            feats.append(np.append(mfcc(x, sr).mean(axis=0), np.log(f0) if np.isfinite(f0) else np.nan))
            windows.append((ri, ws, we))
    if not windows:
        return [], np.zeros((0, _N_MFCC))
    X = np.vstack(feats)
    # unvoiced windows: fill log-f0 with the median so they do not distort clustering
    f0_col = X[:, -1]
    if np.all(np.isnan(f0_col)):
        X = X[:, :-1]
    else:
        f0_col[np.isnan(f0_col)] = np.nanmedian(f0_col)
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    if Z.shape[1] == _N_MFCC + 1:
        Z[:, -1] *= _F0_WEIGHT
    return windows, Z


def separation_dprime(P: np.ndarray, Q: np.ndarray) -> float:
    """Fisher d' of two clusters (rows = windows): the distance between their means
    projected on the line joining the centroids, in pooled within-cluster standard
    deviations along that line. Scale-free; needs >= 2 rows per cluster."""
    u = P.mean(axis=0) - Q.mean(axis=0)
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        return 0.0
    p, q = P @ (u / norm), Q @ (u / norm)
    pooled_var = (((p - p.mean()) ** 2).sum() + ((q - q.mean()) ** 2).sum()) / (len(p) + len(q) - 2)
    return float((p.mean() - q.mean()) / math.sqrt(max(pooled_var, 1e-12)))


def _prob_separated(d: float, n_p: float, n_q: float) -> float:
    """P(true d' >= _MIN_SPEAKER_DPRIME) given the measured d' and effective sample
    sizes, with the normal approximation of d's standard error."""
    se = math.sqrt(1.0 / n_p + 1.0 / n_q + d * d / (2.0 * (n_p + n_q)))
    return 0.5 * (1.0 + math.erf((d - _MIN_SPEAKER_DPRIME) / (se * math.sqrt(2.0))))


@dataclass
class _Cut:
    """One Ward cut seen as a speaker hypothesis: its speaker-sized clusters only."""

    centroids: np.ndarray  # (m, n_features)
    support: float  # P(every pair of speakers is separated); 1.0 for one speaker


def _evaluate_cut(Z: np.ndarray, labels: np.ndarray, min_windows: int, n_scale: float) -> _Cut:
    ids = [c for c in np.unique(labels) if (labels == c).sum() >= min_windows]
    members = [Z[labels == c] for c in ids]
    support = 1.0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            P, Q = members[i], members[j]
            d = separation_dprime(P, Q)
            support = min(support, _prob_separated(d, len(P) * n_scale, len(Q) * n_scale))
    centroids = np.vstack([m.mean(axis=0) for m in members]) if members else Z[:0]
    return _Cut(centroids=centroids, support=support)


@dataclass
class SpeakerCount:
    """Result of choose_speaker_count."""

    centroids: np.ndarray  # (k, n_features), one per speaker, standardised feature space
    confidence: float  # P(chosen k is supported) x P(k + 1 is not)
    cap_binds: bool  # k sits at the search cap although k + 1 speakers are supported


def choose_speaker_count(
    Z: np.ndarray, k_lo: int, k_hi: int, *, min_windows: int, n_scale: float
) -> SpeakerCount:
    """Pick the number of speakers among Ward cuts of Z (<= _MAX_SELECTION_WINDOWS rows).

    A cut with m speaker-sized clusters (>= min_windows; smaller ones are fragments) is
    supported when every pair of them is separated (d' >= _MIN_SPEAKER_DPRIME). The
    result is the largest supported m in [k_lo, k_hi] (k_lo when the user forces more
    than the audio supports). Confidence = P(that m is supported) x P(m + 1 is not),
    from the first cut reaching each m; n_scale turns window counts into effective
    sample sizes (overlapping windows are not independent).
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    link = linkage(Z, method="ward")
    first: dict[int, _Cut] = {}  # first Ward cut reaching each speaker count
    for k in range(1, min(len(Z), _CUTS_PER_SPEAKER * (k_hi + 1)) + 1):
        cut = _evaluate_cut(Z, fcluster(link, k, criterion="maxclust") - 1, min_windows, n_scale)
        m = len(cut.centroids)
        if m > k_hi + 1:
            break
        first.setdefault(m, cut)
    supported = [m for m, c in first.items() if k_lo <= m <= k_hi and c.support >= 0.5]
    if supported:
        m = max(supported)
    else:  # min_speakers asks for more than the audio supports
        m = min((c for c in first if c >= k_lo), default=max(first))
    above = first.get(m + 1)
    not_more = 1.0 - above.support if above is not None else 1.0
    return SpeakerCount(
        centroids=first[m].centroids,
        confidence=float(np.clip(first[m].support * not_more, 0.0, 1.0)),
        cap_binds=m == k_hi and above is not None and above.support >= 0.5,
    )


def _mode_filter_labels(labels: np.ndarray, width: int = 3) -> np.ndarray:
    """Replace each label by the majority of its `width` neighbours (ties keep it)."""
    if len(labels) < width:
        return labels
    half = width // 2
    out = labels.copy()
    for i in range(half, len(labels) - half):
        vals, counts = np.unique(labels[i - half : i + half + 1], return_counts=True)
        if counts.max() * 2 > width:
            out[i] = vals[np.argmax(counts)]
    return out


def simple_diarization(
    audio: np.ndarray,
    sr: int,
    regions: list[SpeechRegion],
    cfg: DiarizationConfig,
    *,
    warn: Callable[[str, str], None] | None = None,
) -> tuple[list[DiarSegment], float | None]:
    """MFCC + log-f0 per 0.5 s window, Ward clustering, speaker count by separation test.

    The count is searched in [min_speakers or 1, max_speakers or simple_max_speakers]
    on at most _MAX_SELECTION_WINDOWS evenly spaced windows (see
    choose_speaker_count); every window then goes to the nearest speaker centroid.
    `warn(code, message)` receives SPEAKER_CAP_REACHED when the cap stops a count the
    audio supports. Returns (segments with provisional labels, speaker_count_confidence);
    the confidence is None when there is too little speech to test (< 2 speakers' worth).

    Limitation: the features describe a voice, not a person. A turn held at a clearly
    different pitch (an excited stretch) can be reported as another speaker, exactly as
    two voices that far apart would be; nothing here folds clusters back by pitch.
    """
    windows, Z = _window_features(audio, sr, regions)
    if not windows:
        return [], None

    # 1. speaker count and centroids on (a subsample of) the windows
    n = len(Z)
    sel = np.unique(np.linspace(0, n - 1, min(n, _MAX_SELECTION_WINDOWS)).round().astype(int))
    spacing = n / len(sel)  # windows per selected window (1.0 = every window)
    min_windows = max(2, math.ceil(_MIN_SPEAKER_SEC / (_HOP_SEC * spacing)))
    k_lo = cfg.min_speakers or 1
    k_hi = max(cfg.max_speakers or cfg.simple_max_speakers, k_lo)
    if len(sel) < 2 * min_windows:
        labels = np.zeros(n, dtype=int)
        conf: float | None = None
    else:
        # half-overlapping windows carry half a window of new audio each; spaced-out ones all
        n_scale = min(1.0, spacing * _HOP_SEC / _WIN_SEC)
        count = choose_speaker_count(Z[sel], k_lo, k_hi, min_windows=min_windows, n_scale=n_scale)
        C = count.centroids
        sq_dist = (Z**2).sum(axis=1)[:, None] - 2.0 * Z @ C.T + (C**2).sum(axis=1)[None, :]
        labels = np.argmin(sq_dist, axis=1)
        conf = count.confidence
        if count.cap_binds and warn is not None:
            warn(
                "SPEAKER_CAP_REACHED",
                f"diarization: the speaker search stopped at its cap of {k_hi} "
                "(diarization.max_speakers, else simple_max_speakers) although the audio "
                "supports more speakers; raise diarization.max_speakers",
            )

    # 2. temporal smoothing within each region
    smoothed = labels.copy()
    region_ids = np.array([w[0] for w in windows])
    for ri in np.unique(region_ids):
        idx = np.where(region_ids == ri)[0]
        smoothed[idx] = _mode_filter_labels(labels[idx], width=3)

    # 3. merge consecutive same-label windows into segments (per region)
    segments: list[DiarSegment] = []
    half_overlap = (_WIN_SEC - _HOP_SEC) / 2.0
    for ri in np.unique(region_ids):
        idx = np.where(region_ids == ri)[0]
        run_start = windows[idx[0]][1]
        run_label = smoothed[idx[0]]
        for j in range(1, len(idx)):
            if smoothed[idx[j]] != run_label:
                # boundary in the middle of the overlap between window j-1 and j
                boundary = min(windows[idx[j]][1] + half_overlap, windows[idx[j - 1]][2])
                segments.append(DiarSegment(run_start, float(boundary), f"c{run_label}"))
                run_start, run_label = float(boundary), smoothed[idx[j]]
        segments.append(DiarSegment(run_start, windows[idx[-1]][2], f"c{run_label}"))

    return segments, conf


def _empty_cuda_cache() -> None:
    torch = sys.modules.get("torch")  # only when something already imported it
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        cuda.empty_cache()
