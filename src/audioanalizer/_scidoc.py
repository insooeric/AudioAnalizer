"""scipy's array-API notes left out of the docstrings its import rewrites (2026-11-19).

scipy 1.18's xp_capabilities decorator (scipy._lib._array_api), applied to 639 functions while scipy.signal's import
runs (with the scipy.stats, scipy.interpolate, scipy.optimize, ... it imports), records each function's supported
array backends in a table and rewrites its docstring: it parses it with scipy._lib._docscrape.FunctionDoc, adds
that table to its Notes and writes it back out. The rewriting is 0.35 s of the 1.4 s ``import scipy.signal`` on
the MSI (scdoc, 2026-11-19), on the main thread before the run (audioanalizer.dsp and media import scipy.signal at
their top) and again in the prosody child.

``install()`` (audioanalizer's ``__init__`` calls it) puts a finder at the front of sys.meta_path that waits for
scipy._lib._array_api, lets the other finders find it and, once it has run, gives it a FunctionDoc that keeps the
docstring as written, when its source is the one read here (scipy 1.18.1, by its SHA-256): the decorator then sets
each function's ``__doc__`` to its own docstring, leading blank lines and spaces stripped, without the table. The
table the decorator records (what scipy's own tests read) is made as before; nothing else of scipy uses this
module's FunctionDoc (its other docstring rewriters import their own). Another source, or the module imported
already: nothing is done. The finder removes itself at that first lookup. AUDIOANALIZER_SCIDOC=0 leaves scipy as it
is.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys

ENV = "AUDIOANALIZER_SCIDOC"
TARGET = "scipy._lib._array_api"
# SHA-256 of the module's source (as the import system decodes it) the stand-in was checked against
SOURCES = {TARGET: "b34bce82c4fe526779956d8d7f6b0a2c073018de826af7079790c12c9a87d8a5"}
# what xp_capabilities does with its FunctionDoc, as scipy 1.18.1 writes it
USE = (
    "        doc = FunctionDoc(f)\n"
    "        if not np_only or out_of_scope:\n"
    "            note = _make_capabilities_note(f.__name__, sphinx_capabilities, extra_note)\n"
    "            doc['Notes'].append(note)\n"
    '        doc = str(doc).split("\\n", 1)[1].lstrip(" \\n")  # remove signature\n'
)


class PlainDoc:
    """What xp_capabilities uses of a FunctionDoc: its sections, written to and never read, and ``str()``, whose
    first line it drops (the signature) and whose rest becomes the docstring: here the docstring as written."""

    def __init__(self, func, *args, **kwargs) -> None:
        doc = getattr(func, "__doc__", None)
        self._doc = doc if isinstance(doc, str) else ""
        self._sections: dict[str, list] = {}

    def __getitem__(self, key: str) -> list:
        return self._sections.setdefault(key, [])

    def __setitem__(self, key: str, value) -> None:
        self._sections[key] = value

    def __str__(self) -> str:
        return "\n" + self._doc


def _source(module) -> str | None:
    import importlib.util

    path = getattr(module, "__file__", None)
    if not path:
        return None
    with open(path, "rb") as f:
        return importlib.util.decode_source(f.read())


def patch(module) -> bool:
    """Give `module` (scipy._lib._array_api, or a stand-in) PlainDoc as its FunctionDoc when its source is the one
    SOURCES names and holds USE once; True when it has it."""
    real = getattr(module, "FunctionDoc", None)
    if real is PlainDoc:
        return True
    want = SOURCES.get(getattr(module, "__name__", ""))
    if want is None or not isinstance(real, type):
        return False
    src = _source(module)
    if src is None or hashlib.sha256(src.encode("utf-8")).hexdigest() != want:
        return False
    if src.count(USE) != 1 or src.count("FunctionDoc") != 2:  # the import and that one use
        return False
    module.FunctionDoc = PlainDoc
    return True


class _Finder:
    """Waits on sys.meta_path for `target`, lets the other finders find it, and patches it once it has run.
    Removes itself at that first lookup."""

    def __init__(self, target: str = TARGET) -> None:
        self.target = target

    def find_spec(self, fullname, path, target=None):
        if fullname != self.target:
            return None
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(self)
        try:
            spec = None
            for finder in list(sys.meta_path):
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None:
                    break
            loader = getattr(spec, "loader", None)
            run = getattr(loader, "exec_module", None)
            if run is None:
                return None  # the import system asks the other finders itself

            def exec_module(module):
                run(module)
                with contextlib.suppress(Exception):  # scipy as it is
                    patch(module)

            loader.exec_module = exec_module
            return spec
        except Exception:  # noqa: BLE001 - the import system finds it as it would without us
            return None


def install() -> bool:
    """Put the finder in place before scipy._lib._array_api is imported; False when it is off, when that module is
    imported (or importing) already, or when a finder is in place."""
    if os.environ.get(ENV, "1").strip() == "0":
        return False
    if TARGET in sys.modules:
        return False
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _Finder(TARGET))
    return True
