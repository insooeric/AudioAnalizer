"""lightning imported without torch._dynamo (2026-11-19).

pyannote.audio's import (pyannote.audio.core.inference -> lightning.pytorch.utilities.memory -> lightning's
``__init__``) imports torch._dynamo from three of lightning's modules, for things a run never uses:

- lightning.fabric.wrappers and lightning.pytorch.utilities.compile import torch._dynamo at their top for one
  name, OptimizedModule (the class torch.compile wraps a module in), which they only test objects against
  (isinstance) and write in annotations;
- lightning.pytorch.trainer.connectors.logger_connector.result decorates two methods of _ResultCollection (log and
  update_metrics, the trainer's metric logging) with torch.compiler.disable, which imports torch._dynamo to wrap
  them as its class is made.

That import is 2.1 s of the 4.7 s pyannote.audio import on the MSI (pyimp, 2026-11-19), on the front's critical
path: the main thread waits for pyannote's load on its thread. The STT's model classes need torch._dynamo all the
same (transformers' masking_utils imports it), and they are imported on their own thread once pyannote's load has
ended (``Stt.prefetch``), beside pyannote's run on the GPU: that is where torch._dynamo is imported then.

``install()`` puts a finder at the front of sys.meta_path that runs those three modules from their own source,
when it is the one read here (lightning 2.6.6, by its SHA-256), with those lines replaced, each by one line, so
the line numbers stay the same and every other line runs as written:

- the import of OptimizedModule by an import of this module's OptimizedModule, which answers isinstance and
  issubclass as torch._dynamo's does once torch._dynamo.eval_frame defines it, and False before (no object can
  be one before its class exists);
- ``@torch.compiler.disable`` by this module's ``disable``, which applies torch.compiler.disable to the method at
  its first call and calls what that gives (the same call, made a call later).

Another source, another loader, or torch._dynamo imported already: the modules run as they are. The finder
removes itself once it has seen all three. AUDIOANALIZER_DYNLAZY=0 leaves lightning as it is.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import sys
import threading

ENV = "AUDIOANALIZER_DYNLAZY"
_REAL = "torch._dynamo.eval_frame"  # where torch defines OptimizedModule
_IMPORT = "from torch._dynamo import OptimizedModule\n"
_DISABLE = "    @torch.compiler.disable\n"
# module -> (SHA-256 of its source as the import system decodes it, {line: how many times it is there})
SOURCES = {
    "lightning.fabric.wrappers": (
        "a31309f029075175e5afe29ea03a6ed6ba821ad968bfef5b91d9119de385df6c", {_IMPORT: 1}),
    "lightning.pytorch.utilities.compile": (
        "1aaff5c251e0804141af51019a25ef307751690c8bb72e6df6026d0b021b72f4", {_IMPORT: 1}),
    "lightning.pytorch.trainer.connectors.logger_connector.result": (
        "3286aba7341a262d710789f4ec43d7fbf31bcf73886ded14bee350389e78bfb9", {_DISABLE: 2}),
}
_NEW = {
    _IMPORT: f"from {__name__} import OptimizedModule\n",
    _DISABLE: f"    @__import__({__name__!r}, fromlist=['disable']).disable\n",
}


def _real() -> type | None:
    module = sys.modules.get(_REAL)
    cls = getattr(module, "OptimizedModule", None) if module is not None else None
    return cls if isinstance(cls, type) else None


class _Meta(type):
    def __instancecheck__(cls, obj) -> bool:
        real = _real()
        return real is not None and isinstance(obj, real)

    def __subclasscheck__(cls, sub) -> bool:
        real = _real()
        return real is not None and issubclass(sub, real)


class OptimizedModule(metaclass=_Meta):
    """Stands in for torch._dynamo.OptimizedModule in isinstance and issubclass (see the module's docstring)."""


def disable(fn=None, **how):
    """``torch.compiler.disable(fn, **how)``, made at the first call of what this returns (see the module's
    docstring); without `fn`, the decorator."""
    if fn is None:
        return functools.partial(disable, **how)
    made = []

    @functools.wraps(fn)
    def call(*args, **kwargs):
        if not made:
            import torch

            made.append(torch.compiler.disable(fn, **how))
        return made[0](*args, **kwargs)

    return call


def code(name: str, source: str | None, origin: str):
    """The code object of `source` (module `name`, file `origin`) with its lines replaced, or None when `source` is
    not the one SOURCES names for `name` or does not hold each line as often as it says, at a line's start."""
    entry = SOURCES.get(name)
    if entry is None or not isinstance(source, str):
        return None
    want, lines = entry
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != want:
        return None
    for line, n in lines.items():
        if source.count(line) != n or ("\n" + source).count("\n" + line) != n:
            return None
    for line in lines:
        source = source.replace(line, _NEW[line])
    return compile(source, origin, "exec", dont_inherit=True)


class _Finder:
    """Waits on sys.meta_path for the SOURCES modules, lets the other finders find each, and runs it through
    ``code`` when that gives one. Removes itself once it has seen them all."""

    def __init__(self, names) -> None:
        self.left = set(names)
        self.lock = threading.Lock()

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.left:
            return None
        with self.lock:
            if fullname not in self.left:
                return None
            self.left.discard(fullname)
            if not self.left:
                with contextlib.suppress(ValueError):
                    sys.meta_path.remove(self)
        try:
            spec = None
            for finder in list(sys.meta_path):
                find = getattr(finder, "find_spec", None)
                if finder is self or find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
            loader = getattr(spec, "loader", None)
            run = getattr(loader, "exec_module", None)
            get_source = getattr(loader, "get_source", None)
            origin = getattr(spec, "origin", None)
            if run is None or get_source is None or not origin:
                return None  # the import system asks the other finders itself

            def exec_module(module):
                compiled = None
                with contextlib.suppress(Exception):  # the module as it is
                    compiled = code(fullname, get_source(fullname), origin)
                if compiled is None:
                    run(module)
                else:
                    exec(compiled, module.__dict__)  # noqa: S102 - the module's own source, its lines replaced

            loader.exec_module = exec_module
            return spec
        except Exception:  # noqa: BLE001 - the import system finds it as it would without us
            return None


def install() -> bool:
    """Put the finder in place before lightning is imported; False when it is off, when torch._dynamo or one of
    the modules is imported (or importing) already, or when a finder is in place."""
    if os.environ.get(ENV, "1").strip() == "0":
        return False
    if "torch._dynamo" in sys.modules or any(name in sys.modules for name in SOURCES):
        return False
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _Finder(SOURCES))
    return True
