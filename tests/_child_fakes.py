"""Stages for tests/test_child_stage.py that a child process imports (as ``tests._child_fakes``,
the repository root being its working directory). A child is started with ``python -c``, so
``sys.argv[0] == "-c"`` there."""

from __future__ import annotations

import sys

import numpy as np


def in_child() -> bool:
    return sys.argv[0] == "-c"


class Echo:
    """Writes what it was given (and whether it ran in a child)."""

    name = "fake_echo"
    requires = ("audio",)
    provides = ("echo_out",)
    child_reads = ("audio", "sample_rate", "diar_segments")
    child_writes = ("frame_sec", "f0_track_hz")
    child_info = None

    def child_worth(self, ctx) -> bool:
        return True

    def __call__(self, ctx) -> None:
        ctx.frame_sec = float(np.asarray(ctx.audio, dtype=np.float64).sum())
        ctx.f0_track_hz = [len(ctx.diar_segments), ctx.sample_rate, in_child()]
        ctx.warn("FAKE_ECHO", "echo")


class RaisesInChild(Echo):
    """Raises in a child; in the run's own process it writes as Echo does."""

    name = "fake_raises"

    def __call__(self, ctx) -> None:
        if in_child():
            raise RuntimeError("raised in the child")
        super().__call__(ctx)
