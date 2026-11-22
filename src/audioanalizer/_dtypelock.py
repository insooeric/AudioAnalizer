"""Model construction one thread at a time (2026-11-17).

transformers builds a model inside ``modeling_utils.local_torch_dtype(dtype)``: torch's default
dtype is set to the model's for the construction and the old one is set back after. That default
is one value for the whole process, not one per thread, and a run builds models on two threads at
once: laya's sentiment model on its preload thread (its encoder in float32 by its config, its
decision head in whatever the default is then) while the main thread loads the AST in float16.
Two constructions that overlap interleave their sets and restores: part of one model is built in
the other's dtype, or the default is left at float16 for the rest of the process, and every
tensor made later without a dtype (a Whisper feature extractor's window, torchaudio's mel banks)
is float16 then.

``install()`` wraps local_torch_dtype so that each construction holds one process-wide reentrant
lock from its set to its restore, and ``guard(module, name)`` runs a function that builds modules
in the default dtype outside it (laya's build_model, its head included) under the same lock. A
thread waits only while another one builds a model (on the meta device or with its
initialisation skipped: no weights are read inside), and a thread's nested constructions take the
lock again. The dtypes and values are those of one construction at a time.

The lock covers constructions only: code on another thread that makes tensors in the default
dtype while a construction runs still sees the construction's dtype, so work on a thread beside
a model load must not do that (or must hold ``LOCK`` while it does).

AUDIOANALIZER_DTYPE_LOCK=0 leaves the constructions unlocked (read at each construction).
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

ENV = "AUDIOANALIZER_DTYPE_LOCK"
_MARK = "_audioanalizer_dtypelock"
LOCK = threading.RLock()


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip() != "0"


@contextlib.contextmanager
def holding() -> Iterator[None]:
    """The construction lock (nothing when it is turned off)."""
    if not enabled():
        yield
        return
    with LOCK:
        yield


def install() -> bool:
    """Wrap ``transformers.modeling_utils.local_torch_dtype`` once; False when that module is
    not imported or has no such function."""
    mu = sys.modules.get("transformers.modeling_utils")
    if mu is None:
        return False
    with LOCK:
        original = getattr(mu, "local_torch_dtype", None)
        if original is None or not callable(original):
            return False
        if getattr(original, _MARK, False):
            return True

        @contextlib.contextmanager
        def local_torch_dtype(*args: Any, **kwargs: Any) -> Iterator[None]:
            with holding(), original(*args, **kwargs):
                yield

        setattr(local_torch_dtype, _MARK, True)
        local_torch_dtype.__wrapped__ = original  # type: ignore[attr-defined]
        mu.local_torch_dtype = local_torch_dtype
        return True


def guard(module: Any, name: str) -> bool:
    """``module.<name>`` run under the construction lock (wrapped once); False when the module
    has no such function."""
    with LOCK:
        fn = getattr(module, name, None)
        if fn is None or not callable(fn):
            return False
        if getattr(fn, _MARK, False):
            return True

        @functools.wraps(fn)
        def locked(*args: Any, **kwargs: Any) -> Any:
            with holding():
                return fn(*args, **kwargs)

        setattr(locked, _MARK, True)
        setattr(module, name, locked)
        return True


def unwrapped(fn: Callable[..., Any]) -> Callable[..., Any]:
    """The function a wrapper of this module stands for (`fn` itself when it is none)."""
    while getattr(fn, _MARK, False):
        fn = fn.__wrapped__  # type: ignore[attr-defined]
    return fn
