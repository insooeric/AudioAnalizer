"""A pipeline stage run in a child Python process (``pipeline.runner._IN_CHILD``).

Prosody's voice-quality measures walk glottal pulses one at a time in Python, so on a thread
beside the tail they hold the GIL the tail's stages need for every torch call (opt-tail2:
prosody beside audio_events made it 2.78 -> 4.22 s). Its inputs (the audio and the
diarization) are ready long before its place in the order, and it is CPU only: started in a
child process at the STT stage's start, it runs on another core beside the GPU-bound STT and
shares no GIL with anything; its place in the order takes the fields it set.

The child is this interpreter (``sys.executable``) importing this same ``audioanalizer``
(the parent's package folder first on its path) and running the stage's own code on the
same inputs, so it sets what the stage sets in the parent. The stage names the context
fields it reads (``child_reads``), those it writes (``child_writes``) and its
``pipeline_info`` field (``child_info``); nothing else crosses. Whatever goes wrong in the
child (it cannot start, it raises, it dies, its answer does not parse) makes ``result``
None, and the runner runs the stage in its place as before: the same fields, the same
warnings, STAGE_FAILED when it raises there too.

Protocol, both ways over pipes: an 8-byte little-endian length, then a pickle; to the child
the audio's raw bytes follow the header (no pickled copy of a long recording)."""

from __future__ import annotations

import contextlib
import importlib
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

_MAGIC = b"AACS1"
# The child puts the parent's package folder first on its path, then runs main().
_BOOT = ("import sys; sys.path.insert(0, sys.argv[1]); "
         "from audioanalizer._child_stage import main; main()")


class Child:
    """One stage computing in a child process on a copy of the context fields it reads."""

    def __init__(self, stage, ctx) -> None:
        self.stage = stage
        root = str(Path(__file__).resolve().parent.parent)
        flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                 | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        audio = None if ctx.audio is None else np.ascontiguousarray(ctx.audio)
        head = {
            "stage": (type(stage).__module__, type(stage).__qualname__),
            "config": ctx.config,
            "input_path": ctx.input_path,
            "fields": {k: getattr(ctx, k) for k in stage.child_reads if k != "audio"},
            "audio": None if audio is None else (audio.dtype.str, audio.shape),
        }
        data = pickle.dumps(head, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _BOOT, root], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags,
        )
        # The answer is read as soon as it comes (it is larger than the pipe's buffer, so
        # unread the child would wait in its write, holding its copy of the audio and its
        # imports, until the stage's place in the order); it is parsed there as before.
        self._answer: bytes | None = None
        self._writer = threading.Thread(target=self._send, args=(data, audio),
                                        name="child-stage-send", daemon=True)
        self._reader = threading.Thread(target=self._recv, name="child-stage-recv", daemon=True)
        try:
            self._writer.start()
            self._reader.start()
        except BaseException:
            self.close()
            raise

    def _recv(self) -> None:
        f = self.proc.stdout
        assert f is not None
        with contextlib.suppress(Exception):  # no answer: result() gives None
            self._answer = f.read()

    def _send(self, head: bytes, audio: np.ndarray | None) -> None:
        f = self.proc.stdin
        assert f is not None
        try:
            f.write(_MAGIC + len(head).to_bytes(8, "little"))
            f.write(head)
            if audio is not None:
                f.write(memoryview(audio).cast("B"))
        except OSError:  # the child is gone: result() sees no answer
            pass
        finally:
            with contextlib.suppress(OSError):
                f.close()

    def result(self) -> dict[str, Any] | None:
        """The child's answer (waits for it): {"writes": {field: value}, "info": the
        pipeline_info field's value, "warnings": [...], "seconds": the stage's own time};
        None when the child could not run the stage to its end."""
        try:
            self._reader.join()
            out, self._answer = self._answer, None
            self.proc.wait()
            self._writer.join()
            if out is None or self.proc.returncode != 0 or not out.startswith(_MAGIC):
                return None
            n = int.from_bytes(out[len(_MAGIC):len(_MAGIC) + 8], "little")
            body = memoryview(out)[len(_MAGIC) + 8:]
            if len(body) != n:
                return None
            res = pickle.loads(body)
            return res if res.get("ok") else None
        except Exception:  # noqa: BLE001 - the stage runs in its place instead
            return None
        finally:
            self.close()

    def close(self) -> None:
        """Stop the child if it still runs (a run that ended before taking its answer)."""
        if self.proc.poll() is None:
            with contextlib.suppress(OSError):
                self.proc.kill()
            with contextlib.suppress(Exception):
                self.proc.wait(5)
        # The reader ends at the pipe's end once the child is gone. A pipe it still reads is
        # left open (closing it would wait for the read's lock); it is a daemon thread.
        reader = getattr(self, "_reader", None)
        if reader is not None and reader.ident is not None:
            reader.join(5)
        reading = reader is not None and reader.is_alive()
        for f in (self.proc.stdin, None if reading else self.proc.stdout):
            with contextlib.suppress(Exception):
                if f is not None:
                    f.close()


def start(stage, ctx) -> Child | None:
    """`stage` computing in a child process from now, or None when it cannot start."""
    try:
        return Child(stage, ctx)
    except Exception:  # noqa: BLE001 - no child: the stage runs in its place
        return None


def apply(stage, res: dict[str, Any], ctx) -> None:
    """Set on `ctx` what the stage set in the child (``Child.result``)."""
    for k, v in res["writes"].items():
        setattr(ctx, k, v)
    if stage.child_info:
        setattr(ctx.pipeline_info, stage.child_info, res["info"])
    ctx.warnings.extend(res["warnings"])


def _read(f, n: int) -> bytes:
    buf = bytearray(n)
    _readinto(f, memoryview(buf))
    return bytes(buf)


def _readinto(f, view: memoryview) -> None:
    got = 0
    while got < len(view):
        k = f.readinto(view[got:])
        if not k:
            raise EOFError(f"input ended after {got} of {len(view)} bytes")
        got += k


def main() -> None:
    """The child: read the stage and its inputs, run it, write what it set."""
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # a stray print must not reach the answer
    try:
        if _read(inp, len(_MAGIC)) != _MAGIC:
            raise ValueError("not a child-stage request")
        head = pickle.loads(_read(inp, int.from_bytes(_read(inp, 8), "little")))
        audio = None
        if head["audio"] is not None:
            dtype, shape = head["audio"]
            audio = np.empty(shape, dtype=np.dtype(dtype))
            _readinto(inp, memoryview(audio).cast("B"))
        from audioanalizer.pipeline.base import Context

        mod, name = head["stage"]
        stage = getattr(importlib.import_module(mod), name)()
        ctx = Context(config=head["config"], input_path=head["input_path"])
        ctx.audio = audio
        for k, v in head["fields"].items():
            setattr(ctx, k, v)
        t = time.perf_counter()
        stage(ctx)
        res = {
            "ok": True,
            "writes": {k: getattr(ctx, k) for k in stage.child_writes},
            "info": getattr(ctx.pipeline_info, stage.child_info) if stage.child_info else None,
            "warnings": list(ctx.warnings),
            "seconds": time.perf_counter() - t,
        }
    except BaseException as exc:  # noqa: BLE001 - the parent runs the stage itself
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    data = pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL)
    out.write(_MAGIC + len(data).to_bytes(8, "little"))
    out.write(data)
    out.flush()
