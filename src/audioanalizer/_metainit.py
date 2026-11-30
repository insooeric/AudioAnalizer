"""Models are made on the meta device without torch's Python references (2026-11-24).

transformers makes a model on the meta device (shapes without memory) and then reads its weights
into it. What torch has no C++ kernel for there it runs through its Python references, and their
first use imports torch._dynamo (the references that promote types) and
torch.fx.experimental.symbolic_shapes (the shapes' checks), and with them sympy,
torch.distributed.fsdp and torch.distributed.tensor, which nothing else of a run needs: 2.2 s of the
first models' loads (turbo99b to turbo99f, the MSI). Three things the models do there need them:

- torch's modules fill their parameters as they are made (nn.Embedding: normal_, nn.Linear and
  nn.Conv1d: kaiming_uniform_). A meta tensor has no values and no generator moves: ``install()``
  wraps torch.nn.init's fills, once for the process, so that a meta tensor is returned as it is;
  any other tensor is filled as ever.
- they compute position tables (torch.arange, its powers, sines and differences) as buffers no file
  holds, which transformers makes anew on the real device after (``_init_weights``). Inside
  ``making()`` torch.arange gives CPU tensors, on this thread, where the call names no device, as
  transformers' own ``meta_device_safe_creation_ops`` has torch.linspace do: the tables are then
  computed by the CPU's kernels, and made anew as before.
- a meta tensor is given memory (torch.empty_like on a real device: transformers' for what no file
  holds, laya's ``to_empty`` for its head). Inside ``making()``, on this thread, that is torch.empty of
  its shape and dtype, for a contiguous one, as it would be.

AUDIOANALIZER_METAINIT=0 leaves both alone (read at each call).
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

ENV = "AUDIOANALIZER_METAINIT"
# what torch.nn.init's functions fill a tensor with, and the one nn.Linear and nn.Conv1d call that
# fills it itself
FILLS = ("_no_grad_normal_", "_no_grad_uniform_", "_no_grad_trunc_normal_", "_no_grad_fill_",
         "_no_grad_zero_", "kaiming_uniform_")
_MARK = "_audioanalizer_metainit"
_LOCK = threading.Lock()
_HERE = threading.local()  # .making: how many makings this thread is inside
_makings = 0  # how many are under way in the process (_PATCHED are ours while one is)
_PATCHED = ("arange", "empty_like")
_real: dict[str, Callable[..., Any]] = {}  # torch's own while they are


def _off() -> bool:
    return os.environ.get(ENV, "1").strip() == "0"


def _unfilled(real: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(real)
    def fill(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        return tensor if tensor.is_meta else real(tensor, *args, **kwargs)

    setattr(fill, _MARK, True)
    return fill


def _on_cpu(real: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(real)
    def arange(*args: Any, **kwargs: Any) -> Any:
        if getattr(_HERE, "making", 0) and kwargs.get("device") is None and kwargs.get("out") is None:
            kwargs["device"] = "cpu"
        return real(*args, **kwargs)

    return arange


def _of_its_own(real: Callable[..., Any], torch: Any) -> Callable[..., Any]:
    @functools.wraps(real)
    def empty_like(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        if (getattr(_HERE, "making", 0) and not args and set(kwargs) == {"device"}
                and kwargs["device"] is not None and tensor.is_meta and tensor.is_contiguous()
                and torch.device(kwargs["device"]).type != "meta"):
            return torch.empty(tensor.size(), dtype=tensor.dtype, device=kwargs["device"])
        return real(tensor, *args, **kwargs)

    return empty_like


def install() -> int:
    """Wrap the fills torch.nn.init has, once each; how many were wrapped now."""
    init = sys.modules.get("torch.nn.init")
    if init is None or _off():
        return 0
    with _LOCK:
        todo = [(name, getattr(init, name, None)) for name in FILLS]
        todo = [(name, fn) for name, fn in todo if callable(fn) and not getattr(fn, _MARK, False)]
        for name, fn in todo:
            setattr(init, name, _unfilled(fn))
    return len(todo)


@contextlib.contextmanager
def making() -> Iterator[None]:
    """While a model is made: torch.arange and torch.empty_like as the module's docstring says."""
    global _makings
    torch = sys.modules.get("torch")
    if not all(hasattr(torch, name) for name in _PATCHED) or _off():
        yield
        return
    with _LOCK:
        if not _makings:
            # torch.device("meta") keeps a list of the functions it gives its device to, made at its
            # first use: it must hold torch's own arange, not ours
            with contextlib.suppress(Exception):
                importlib.import_module("torch.utils._device")._device_constructors()
            _real.update((name, getattr(torch, name)) for name in _PATCHED)
            torch.arange = _on_cpu(_real["arange"])
            torch.empty_like = _of_its_own(_real["empty_like"], torch)
        _makings += 1
    _HERE.making = getattr(_HERE, "making", 0) + 1
    try:
        yield
    finally:
        _HERE.making -= 1
        with _LOCK:
            _makings -= 1
            if not _makings:
                for name in _PATCHED:
                    setattr(torch, name, _real[name])


def guard(module: Any, name: str) -> bool:
    """``module.<name>`` run inside ``making()`` (wrapped once), the fills installed; False when the
    module has no such function."""
    fn = getattr(module, name, None)
    if not callable(fn):
        return False
    if getattr(fn, _MARK, False):
        return True

    @functools.wraps(fn)
    def made(*args: Any, **kwargs: Any) -> Any:
        install()
        with making():
            return fn(*args, **kwargs)

    setattr(made, _MARK, True)
    setattr(module, name, made)
    return True
