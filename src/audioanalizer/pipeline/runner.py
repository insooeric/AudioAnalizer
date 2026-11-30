"""Runs stages in order and assembles the final AnalysisOutput.

One stage may run ahead of the next while that one's prefetched load is in flight (``_AHEAD``:
language ID inside diarization's wait for pyannote), one may run on a thread beside the stages
after it until a stage needs what it provides (``_BESIDE``: audio_quality beside language ID
and diarization, prosody beside interaction and audio_events), a later stage may start a load
on a thread from an earlier one's start
(``_LOAD_AT``: text_metrics' sentiment model from prosody's), and a stage may compute in a
child process from an earlier stage's start, its fields taken in its own place (``_IN_CHILD``:
prosody from the STT stage's); the output lists warnings and stage times in the given order
all the same.

Only ingest may abort a run (no audio, no analysis). Any other stage that raises is
reported as STAGE_FAILED and the run goes on: the stage's outputs keep their empty
defaults, which every later stage already handles (a skipped backend looks the same), so
the JSON is still written with everything else that was computed.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import os
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from audioanalizer import __version__, _child_stage, _tflean, _torchahead
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, Stage
from audioanalizer.pipeline.stages import DEFAULT_STAGES, assemble
from audioanalizer.schema import output as S


def _resolve_device(cfg: Config) -> str:
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class _Device:
    """The run's device (``_resolve_device``), set on its context: before ingest, or, while the
    CLI's import of torch is still running on its thread (_torchahead), on a thread beside ingest,
    which needs no device."""

    def __init__(self, cfg: Config, ctx: Context) -> None:
        self._cfg, self._ctx = cfg, ctx
        self._lock = threading.Lock()
        self._known = False
        self._then: Callable[[], None] | None = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        if cfg.device == "auto" and _torchahead.importing():
            self._thread = threading.Thread(target=self._find, name="audioanalizer-device", daemon=True)
            self._thread.start()
        else:
            ctx.device = _resolve_device(cfg)
            self._known = True

    def _find(self) -> None:
        try:
            self._ctx.device = _resolve_device(self._cfg)
            with self._lock:
                self._known = True
                then, self._then = self._then, None
            if then is not None:
                then()
        except BaseException as exc:  # noqa: BLE001 - wait raises it
            self._error = exc

    def when_known(self, then: Callable[[], None]) -> None:
        """Call `then`: now, or on the thread that finds the device as soon as it has."""
        with self._lock:
            if not self._known:
                self._then = then
                return
        then()

    def wait(self) -> None:
        """Until the device is on the context and what waited for it was called."""
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def drop(self) -> None:
        """What waits for the device is not called any more (unless it was); the thread ends."""
        with self._lock:
            self._then = None
        if self._thread is not None:
            self._thread.join()


def _free_memory() -> None:
    """After a failed stage: drop its garbage and, when torch is loaded, cached CUDA blocks
    (an out-of-memory error must not starve the next stage)."""
    gc.collect()
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        cuda.empty_cache()


# Python's cyclic collector walks every object it tracks at each full collection: about 600,000 by
# the STT stage (the modules, classes and functions of every import, the front's models and data),
# and from there the stages collect fully at each model release (opt-gc-n18c, 2026-11-17: 1.40 s of
# the quick meeting's collections after the STT stage's start, 0.29 s with this, the outputs and
# CUDA memory the same). At that stage's start (its preloads and child started, as measured) the
# run collects once and freezes what is alive (gc.freeze: left out of later collections; garbage
# made later is collected as before, and refcounting frees what it frees whatever is frozen). The
# models loaded before that start (VAD, language ID, pyannote) are kept for the process either way
# (the stage objects, diarization's lru_cache), and the ones the later stages load and release come
# after the freeze, so no model's memory is held longer than before (opt-gc-n18c: CUDA at the end
# and its peak the same). The run's end unfreezes (gc.unfreeze, every frozen object), so in a
# process that runs several analyses what died after the freeze is collected after the run.
# AUDIOANALIZER_GC_FREEZE=0 leaves the collector as it is.
_FREEZE_BEFORE = "stt"
GC_FREEZE_ENV = "AUDIOANALIZER_GC_FREEZE"


def _freeze_gc() -> bool:
    """gc.collect() then gc.freeze() (see _FREEZE_BEFORE); False when off."""
    if os.environ.get(GC_FREEZE_ENV, "1").strip() == "0":
        return False
    gc.collect()
    gc.freeze()
    return True


# Before that freeze, the imports and the front's loads make most of those objects while the
# collector's automatic full collections (its oldest generation) walk them again and again (review
# RUN-02 / LME-07: about 0.45-0.6 s of the MSI meeting's front). From the run's start to the
# freeze the oldest generation is not collected automatically (its threshold out of reach; the
# young ones are collected as before, and refcounting frees what it frees), then the freeze's own
# full collection takes what died meanwhile and the thresholds are put back (at the run's end if
# it ends first). Off with the freeze (AUDIOANALIZER_GC_FREEZE=0) and for stages without STT.
_NO_FULL_GC = 1 << 30


def _hold_full_gc(stages) -> tuple[int, ...] | None:
    """The collector's thresholds before its full collections were held off, or None."""
    if (os.environ.get(GC_FREEZE_ENV, "1").strip() == "0" or not gc.isenabled()
            or _FREEZE_BEFORE not in [getattr(s, "name", None) for s in stages]):
        return None
    old = gc.get_threshold()
    gc.set_threshold(*old[:2], _NO_FULL_GC, *old[3:])
    return old


def _release_full_gc(old: tuple[int, ...] | None) -> None:
    if old is not None:
        gc.set_threshold(*old)


def _start_prefetches(stages: list[Stage], ctx: Context) -> None:
    """Once ingest has found the audio stream it decodes (the run goes on to every stage from
    there): the loads that later stages start ahead, each on its own thread
    (``Diarization.prefetch``)."""
    for st in stages:
        prefetch = getattr(st, "prefetch", None)
        if prefetch is not None:
            prefetch(ctx)


# Where those loads start: "probe" (the default) once ingest's probe has found the audio stream
# it will decode (Context.on_audio_stream), so that the pyannote load the front waits for runs
# beside the decoding (2026-11-19: a 5-minute 48 kHz m4a decodes in 1.4 s, a video's audio in
# 1.8 s); "audio" once ingest has the audio, as before.
PREFETCH_AT_ENV = "AUDIOANALIZER_PREFETCH_AT"
_SETTLE_SEC = 60.0  # the longest an ingest that failed waits for each prefetch thread


def _ingest(st: Stage, stages: list[Stage], ctx: Context, device: _Device) -> float:
    """Runs ingest, the prefetches started from its probe or after it (PREFETCH_AT_ENV) once the
    device is known, and once it has the audio the early runs (_start_early); ingest's own seconds.
    An ingest that fails once the prefetches
    started (a file that probes but does not decode) waits for their threads
    (``settle_prefetch``) before the error ends the run, so that no load is left running into the
    interpreter's exit; not on Ctrl+C."""
    started = False

    def found() -> None:
        nonlocal started
        if not started:
            started = True
            _start_prefetches(stages, ctx)

    if os.environ.get(PREFETCH_AT_ENV, "probe").strip().lower() != "audio":
        ctx.on_audio_stream = lambda: device.when_known(found)
    t = time.perf_counter()
    try:
        st(ctx)
    except Exception:
        device.drop()
        if started:
            for other in stages:
                settle = getattr(other, "settle_prefetch", None)
                if settle is not None:
                    settle(_SETTLE_SEC)
        raise
    finally:
        ctx.on_audio_stream = None
    seconds = time.perf_counter() - t
    device.wait()
    found()
    _start_early(stages, ctx)
    return seconds


def _start_early(stages: list[Stage], ctx: Context) -> None:
    """Once ingest has the audio: the runs later stages make early on their prefetch threads,
    beside the front (``Diarization.start_early``: pyannote's run once its load has ended)."""
    for st in stages:
        start = getattr(st, "start_early", None)
        if start is not None:
            start(ctx)


# A stage run ahead of another while that one's prefetched load is in flight, inside the
# context the other gives for it (its ``ahead``; the output lists warnings and stage times in
# the given order all the same): language ID inside diarization's wait for pyannote, which
# Diarization.prefetch loads on a thread from the end of ingest (opt-lid-first, 2026-11-17:
# the quick meeting 0.7-3.6 s sooner, mix_de 1.2-1.4 s). Neither reads what the other writes.
_AHEAD = {"language_id": "diarization"}


def _run_order(done: list[Stage], rest: list[Stage], ctx: Context
               ) -> tuple[list[Stage], dict[int, Stage]]:
    """`rest` (the stages after `done`) with each _AHEAD stage moved before the stage it runs
    ahead of, where both are there, that one has a load in flight (its ``ahead`` gives a
    context) and every stage still finds what it requires before it; and id() of each moved
    stage -> the stage it runs ahead of. Else `rest` as given."""
    order, moved = list(rest), {}
    for early, late in _AHEAD.items():
        names = [st.name for st in order]
        if early not in names or late not in names:
            continue
        i, j = names.index(early), names.index(late)
        ahead = getattr(order[j], "ahead", None)
        if i > j and ahead is not None and ahead(ctx) is not None:
            moved[id(order[i])] = order[j]
            order.insert(j, order.pop(i))
    if not moved:
        return list(rest), {}
    try:
        _check_order(done + order)
    except ValueError:
        return list(rest), {}
    return order, moved


# A stage run on a thread from its own place, beside the stages after it, up to the first one
# that reads something it provides (what that one requires, or what its child process is given;
# or the end of the run), on a shallow copy of the context: the fields it set and the warnings
# it gave are taken back when it is joined, and the output lists warnings and stage times in
# the given order all the same. Prosody (numpy and its own threads, CPU only) beside interaction
# and audio_events (the AST on the GPU): neither reads what the other writes, and only
# text_metrics and assemble read prosody's fields (opt-tail, 2026-11-17). audio_quality (numpy
# on the CPU) beside language ID and diarization, up to the STT stage, at whose start prosody's
# child is given the mains hum it found.
_BESIDE = ("audio_quality", "prosody")
# For measuring: "name,..." replaces _BESIDE for the run (empty: every stage in its own place).
BESIDE_ENV = "AUDIOANALIZER_BESIDE"


def _beside_names() -> tuple[str, ...]:
    said = os.environ.get(BESIDE_ENV)
    return _BESIDE if said is None else tuple(n.strip() for n in said.split(",") if n.strip())


def _reads(st: Stage) -> tuple[str, ...]:
    """The fields of the context that `st` reads: what it requires and what its child is given."""
    return (*st.requires, *getattr(st, "child_reads", ()))


# A stage -> the stage at whose start the runner calls its ``preload`` (a load on a thread,
# for its own use later in the run): text_metrics' sentiment model from prosody's start, so
# that it loads beside the tail instead of inside text_metrics (opt-tail).
_LOAD_AT = {"text_metrics": "prosody"}
# For measuring other places (review LCP-04): "stage=at,..." replaces _LOAD_AT's entries for
# those stages for the run, e.g. AUDIOANALIZER_LOAD_AT=text_metrics=speaker_stt.
LOAD_AT_ENV = "AUDIOANALIZER_LOAD_AT"


def _load_at() -> dict[str, str]:
    table = dict(_LOAD_AT)
    for part in os.environ.get(LOAD_AT_ENV, "").split(","):
        stage, sep, at = part.partition("=")
        if sep and stage.strip() and at.strip():
            table[stage.strip()] = at.strip()
    return table

# A stage -> the stage from whose start it computes in a child process (``_child_stage``),
# once what it reads is there; its own place takes the fields the child set (beside, as
# _BESIDE runs it, or inline), and runs the stage itself when there is no child or the child
# fails. Prosody (CPU only; its voice-quality loops in Python hold the GIL the tail's stages
# need, opt-tail2) from the STT stage's start, on another core beside the GPU-bound STT
# (opt-prosody-child, 2026-11-17). Only where the stage's ``child_worth`` says so.
_IN_CHILD = {"prosody": "stt"}


class _Beside:
    """A stage running on its own thread on a shallow copy of the run's context
    (``_BESIDE``)."""

    def __init__(self, st: Stage, ctx: Context, child: _child_stage.Child | None = None) -> None:
        self.stage, self.ctx, self.child = st, ctx, child
        self.own = copy.copy(ctx)
        self.own.warnings = []
        self.given = dict(vars(self.own))  # what each field held when the stage started
        self.seconds = 0.0
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, name=f"stage-{st.name}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        t = time.perf_counter()
        computed = None
        try:
            computed = _from_child(self.stage, self.child, self.own)
            if computed is None:
                self.stage(self.own)
        except Exception as exc:  # noqa: BLE001 - reported in its place when joined
            self.error = exc
        self.seconds = computed if computed is not None else time.perf_counter() - t

    def needed_by(self, st: Stage) -> bool:
        return any(r in self.stage.provides for r in _reads(st))

    def join(self) -> list[S.Warning]:
        """Wait for the stage; every field it set goes to the run's context. Returns its
        warnings as it gave them, STAGE_FAILED last when it raised."""
        self.thread.join()
        for name, value in vars(self.own).items():
            if name != "warnings" and value is not self.given.get(name):
                setattr(self.ctx, name, value)
        if self.error is not None:
            exc = self.error
            self.own.warn("STAGE_FAILED", f"{self.stage.name}: {type(exc).__name__}: {exc}")
            _free_memory()
        return list(self.own.warnings)


def _runs_beside(order: list[Stage], k: int) -> bool:
    """Whether order[k] runs beside the stages after it: a _BESIDE stage with at least one
    stage after it that does not need what it provides."""
    st = order[k]
    return (st.name in _beside_names() and k + 1 < len(order)
            and not any(r in st.provides for r in _reads(order[k + 1])))


def _preloads(order: list[Stage], st: Stage, ctx: Context) -> None:
    """The ``preload`` of every stage that _LOAD_AT starts from `st`'s start. A preload only
    starts a load the stage would make itself, so one that raises is left out."""
    load_at = _load_at()
    for later in order:
        preload = getattr(later, "preload", None)
        if preload is not None and load_at.get(later.name) == st.name:
            try:
                preload(ctx)
            except Exception:  # noqa: BLE001, S110 - the stage loads it itself as before
                pass


def _started_from(order: list[Stage], st: Stage) -> list[Stage]:
    """The stages that _IN_CHILD starts in a child process from `st`'s start."""
    return [later for later in order if _IN_CHILD.get(later.name) == st.name]


def _start_children(order: list[Stage], st: Stage, ctx: Context,
                    children: dict[int, _child_stage.Child]) -> None:
    """Start in a child process every stage that _IN_CHILD starts from `st`'s start and whose
    ``child_worth`` holds for this run."""
    for later in _started_from(order, st):
        worth = getattr(later, "child_worth", None)
        if id(later) not in children and worth is not None and worth(ctx):
            child = _child_stage.start(later, ctx)
            if child is not None:
                children[id(later)] = child


def _from_child(st: Stage, child: _child_stage.Child | None, ctx: Context) -> float | None:
    """What `st` computed in its child, set on `ctx`; the stage's own seconds there, or None
    when there is no child or no answer from it (the stage is then run as before)."""
    res = child.result() if child is not None else None
    if res is None:
        return None
    _child_stage.apply(st, res, ctx)
    return float(res["seconds"])


def _check_order(stages: list[Stage]) -> None:
    have: set[str] = set()
    for st in stages:
        missing = [r for r in st.requires if r not in have]
        if missing:
            raise ValueError(f"stage '{st.name}' requires {missing} which no earlier stage provides")
        have.update(st.provides)


def _release_front(stages: list[Stage]) -> None:
    """Every stage's ``release_front``: the front's models (pyannote's pipeline, the language
    ID classifier), which no stage from the STT stage on uses, let go before the collection at
    that stage's start (_freeze_gc: a model in a reference cycle is freed by it, and its CUDA
    blocks go back to torch's cache for the STT's loads). Review LME-06 / LGP-02: they were on the
    card through the run's CUDA peak (Granite's), about 118 MB of weights."""
    for st in stages:
        release = getattr(st, "release_front", None)
        if release is not None:
            release()


# What a process that analyzes several files keeps from one for the next (the sentiment model's
# 1,320 MB, the AST's 175 MB, the front's 135 MB) stays on the card while the next file's STT loads
# its own: with 4.8 GB to the process, a 160 s file's 389 words became 24 (multi-mem2, 2026-11-24,
# torch held to it; the card's own 6 GB spilled 0.3 GB to the host, slower by nothing to measure).
# Under this much CUDA memory left to the process at the STT stage's start, the late stages' models
# go first (Whisper's peak without them 4.4 GB), and load again beside the tail (0.3-1.8 s a file).
_STT_ROOM_MB = 5500


def _make_room(stages: list[Stage], ctx: Context) -> bool:
    """Every stage's ``release_late``, where the card has less than _STT_ROOM_MB left to this
    process (free on the card, or torch's and unused) at the STT stage's start."""
    torch = sys.modules.get("torch")
    if torch is None or not str(ctx.device).startswith("cuda"):
        return False
    try:
        free = torch.cuda.mem_get_info()[0]
        left = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    except Exception:  # noqa: BLE001 - no figures to be had: as it is
        return False
    if left >= _STT_ROOM_MB * 2**20:
        return False
    for st in stages:
        release = getattr(st, "release_late", None)
        if release is not None:
            release()
    _free_memory()
    return True


def run(
    input_path: str | Path,
    config: Config | None = None,
    stages: list[Stage] | None = None,
    *,
    single: bool = False,
) -> S.AnalysisOutput:
    """Analyze one file. `single`: this is the process's only analysis (the CLI), so the
    front's models are let go at the STT stage's start (_release_front); a process that runs
    several keeps them for the next file, and the late stages' where they leave the STT's room
    (_make_room)."""
    cfg = config or Config()
    stages = stages if stages is not None else list(DEFAULT_STAGES)
    _check_order(stages)

    cfg.apply_env()
    _tflean.install()  # before anything of the run imports transformers
    ctx = Context(config=cfg, input_path=Path(input_path))
    device = _Device(cfg, ctx)
    t0 = time.perf_counter()

    times: dict[int, float] = {}  # id(stage) -> its seconds
    said: dict[int, list[S.Warning]] = {}  # id(stage) -> the warnings it gave
    order, ahead_of = list(stages), {}
    beside: list[_Beside] = []  # stages running on their own threads (_BESIDE)
    children: dict[int, _child_stage.Child] = {}  # id(stage) -> its child process (_IN_CHILD)

    def take_back(job: _Beside) -> None:
        said[id(job.stage)] = job.join()
        times[id(job.stage)] = round(job.seconds, 3)
        beside.remove(job)

    froze, held = False, None
    try:
        held = _hold_full_gc(stages)
        k = 0
        while k < len(order):
            st = order[k]
            if st.name != "ingest":
                device.wait()
            due = [st, *_started_from(order, st)]
            for job in [j for j in beside if any(j.needed_by(s) for s in due)]:
                take_back(job)
            _preloads(order, st, ctx)
            _start_children(order, st, ctx, children)
            if st.name == _FREEZE_BEFORE and not froze:  # after the loads it starts, as measured
                if single:
                    _release_front(order)
                else:
                    _make_room(order, ctx)
                froze = _freeze_gc()
                _release_full_gc(held)
                held = None
            if st.name != "ingest" and _runs_beside(order, k):
                beside.append(_Beside(st, ctx, children.pop(id(st), None)))
                k += 1
                continue
            t_stage = time.perf_counter()
            n = len(ctx.warnings)
            computed = None
            if st.name == "ingest":
                computed = _ingest(st, stages, ctx, device)
                order[k + 1:], ahead_of = _run_order(order[:k + 1], order[k + 1:], ctx)
            else:
                late = ahead_of.get(id(st))
                try:
                    computed = _from_child(st, children.pop(id(st), None), ctx)
                    if computed is None:
                        with ((late.ahead(ctx) if late is not None else None)
                              or contextlib.nullcontext()):
                            st(ctx)
                except Exception as exc:  # noqa: BLE001 - one stage must not cost the whole run
                    ctx.warn("STAGE_FAILED", f"{st.name}: {type(exc).__name__}: {exc}")
                    _free_memory()
            elapsed_stage = computed if computed is not None else time.perf_counter() - t_stage
            times[id(st)] = round(elapsed_stage, 3)
            said[id(st)] = ctx.warnings[n:]
            k += 1
        while beside:  # take_back removes each
            take_back(beside[0])
        for child in children.values():  # started, never taken (a run that ended early)
            child.close()
        children.clear()
        # in the given order, as a run in that order lists them (warnings are only appended)
        ctx.warnings[:] = [w for st in stages for w in said.get(id(st), [])]
        stage_times = {st.name: times[id(st)] for st in stages if id(st) in times}

        elapsed = time.perf_counter() - t0
        analysis = S.AnalysisInfo(
            analyzer_version=__version__,
            created_at=datetime.now(UTC),
            processing_time_sec=round(elapsed, 3),
            stage_times_sec=stage_times,
            device=ctx.device,  # type: ignore[arg-type]
            pipeline=ctx.pipeline_info,
            warnings=ctx.warnings,
            thresholds=cfg.thresholds.model_dump(),
            main_speaker_weights=cfg.main_speaker_weights.model_dump(),
            omitted=[name for name, keep in (("timeline", cfg.include_timeline),
                                             ("words", cfg.include_words)) if not keep],
        )
        # still frozen: the output's objects do not make full collections walk every import
        # again (review LME-08)
        return assemble.build_output(ctx, analysis)
    finally:
        for child in children.values():  # started, never taken (a run that ended early)
            child.close()
        _release_full_gc(held)
        if froze:
            gc.unfreeze()
