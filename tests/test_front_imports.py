"""Stt.prefetch: transformers' Whisper classes imported on a thread once the front's pyannote load
has ended (base.FRONT_LOADS)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

from audioanalizer.config import Config
from audioanalizer.pipeline.base import FRONT_LOADS, Context
from audioanalizer.pipeline.stages import DEFAULT_STAGES
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.stt import Stt


def _ctx(device="cuda", backend=None):
    cfg = Config()
    if backend is not None:
        cfg.stt.backend = backend
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    ctx.device = device
    return ctx


def _recording(monkeypatch, fail=False):
    calls: list[str] = []

    def import_whisper():
        calls.append(threading.current_thread().name)
        if fail:
            raise ImportError("no transformers")

    monkeypatch.setattr(M, "import_whisper", import_whisper)
    monkeypatch.delitem(sys.modules, M.WHISPER_MODULE, raising=False)
    return calls


def test_the_imports_wait_for_the_front_lock_then_run_on_their_own_thread(monkeypatch):
    calls = _recording(monkeypatch)
    stage = Stt()
    FRONT_LOADS.acquire()
    try:
        stage.prefetch(_ctx())
        time.sleep(0.1)
        assert calls == []  # the pyannote load still holds it
        stage.prefetch(_ctx())  # still waiting: nothing more
    finally:
        FRONT_LOADS.release()
    stage._imports.join(5)
    assert calls == ["stt-imports"]
    assert not FRONT_LOADS.locked()


def test_a_failing_import_is_left_to_the_stage(monkeypatch):
    calls = _recording(monkeypatch, fail=True)
    stage = Stt()
    stage.prefetch(_ctx())
    stage._imports.join(5)
    assert calls == ["stt-imports"]
    assert not FRONT_LOADS.locked()


def test_nothing_off_cuda_without_a_backend_or_once_imported(monkeypatch):
    calls = _recording(monkeypatch)
    for ctx in (_ctx(device="cpu"), _ctx(backend="none")):
        stage = Stt()
        stage.prefetch(ctx)
        assert stage._imports is None
    monkeypatch.setitem(sys.modules, M.WHISPER_MODULE, object())
    stage = Stt()
    stage.prefetch(_ctx())
    assert stage._imports is None
    assert calls == []


def test_the_stage_waits_for_the_imports_before_its_own(monkeypatch):
    # opt-dyn-n30: the stage's Whisper load imported the same classes while the thread was still
    # in them, and failed; the stage now starts only once the thread's imports have ended
    gate = threading.Event()
    calls: list[str] = []

    def import_whisper():
        gate.wait(5)
        calls.append("thread")

    monkeypatch.setattr(M, "import_whisper", import_whisper)
    monkeypatch.delitem(sys.modules, M.WHISPER_MODULE, raising=False)
    stage = Stt()
    stage.prefetch(_ctx())
    thread = stage._imports
    assert thread is not None and thread.is_alive()

    def settle():
        stage._settle_imports()
        calls.append("stage")

    waiter = threading.Thread(target=settle)
    waiter.start()
    time.sleep(0.1)
    assert calls == []  # still waiting for the thread
    gate.set()
    waiter.join(5)
    assert calls == ["thread", "stage"]
    assert stage._imports is None
    stage._settle_imports()  # nothing left to wait for


def test_the_stage_settles_the_imports_before_anything_else(monkeypatch):
    seen: list[str] = []
    stage = Stt()
    monkeypatch.setattr(stage, "_settle_imports", lambda: seen.append("settled"))

    def release_idle():
        seen.append("release")
        raise RuntimeError("stop here")

    monkeypatch.setattr(stage, "_release_idle", release_idle)
    ctx = _ctx()
    ctx.audio = np.zeros(16000, dtype=np.float32)
    ctx.sample_rate = 16000
    try:
        stage(ctx)
    except RuntimeError:
        pass
    assert seen == ["settled", "release"]


def test_the_runner_starts_diarization_s_prefetch_before_the_stt_s():
    names = [st.name for st in DEFAULT_STAGES if getattr(st, "prefetch", None) is not None]
    assert names.index("diarization") < names.index("stt")
