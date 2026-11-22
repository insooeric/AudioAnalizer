"""torchmetrics imported without its transformers-backed metrics (2026-11-17).

pyannote.audio's import pulls in torchmetrics (lightning even imports it whole to read its
version), and torchmetrics' own ``__init__`` imports its text and multimodal metrics, whose
BERTScore, InfoLM and CLIP modules import transformers' AutoModel, AutoTokenizer and CLIP classes
whenever transformers is installed (the flags of ``torchmetrics.utilities.imports``:
_TRANSFORMERS_AVAILABLE, _TRANSFORMERS_GREATER_EQUAL_4_4, _TRANSFORMERS_GREATER_EQUAL_4_10). That
is most of transformers' import, and in a run it sits on the front's critical path: the main
thread waits for pyannote's load on its thread (opt-front-sampler, 2026-11-17: transformers 3.5 s
of the 7.75 s pyannote.audio import; opt-tm, the import chain 12.7-13.0 -> 7.5 s on the MSI with a
bench beside it). Diarization uses none of those metrics, and nothing else here imports
torchmetrics.

The same holds for matplotlib's pyplot (2026-11-19): torchmetrics.utilities.plot, which every
metric module imports, imports matplotlib, matplotlib.axes and pyplot whenever
_MATPLOTLIB_AVAILABLE, for the metrics' ``plot`` methods: 0.51 s of the pyannote.audio import on the
MSI (pyimp, -X importtime). pyannote.core imports the matplotlib package itself (0.18 s, to see
whether it is there), but nothing else in a run imports pyplot or the axes (lightning's lr_finder
only under TYPE_CHECKING). The flag off, torchmetrics defines its no-matplotlib stand-ins (a plot
then raises ModuleNotFoundError) and the metric modules skip their plot doctests; diarization plots
nothing.

``install()`` puts a finder at the front of sys.meta_path that waits for
torchmetrics.utilities.imports, lets the other finders find it, and sets those four flags False
right after the module ran, before any metric module reads them: torchmetrics then defines those
metrics as it does where transformers (or matplotlib) is not installed. The finder removes itself
at that first lookup, and nothing is done when torchmetrics is imported already. transformers
itself is imported later, by the stage that loads its models (``Stt.prefetch``, on a thread beside
pyannote's run).

AUDIOANALIZER_TMIMPORT=0 leaves torchmetrics as it is.
"""

from __future__ import annotations

import contextlib
import os
import sys

ENV = "AUDIOANALIZER_TMIMPORT"
_TARGET = "torchmetrics.utilities.imports"
FLAGS = ("_TRANSFORMERS_AVAILABLE", "_TRANSFORMERS_GREATER_EQUAL_4_4",
         "_TRANSFORMERS_GREATER_EQUAL_4_10", "_MATPLOTLIB_AVAILABLE")


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip() != "0"


def patch(module) -> bool:
    """Set `module`'s transformers and matplotlib flags (torchmetrics.utilities.imports) False; False if it had
    none of them."""
    found = False
    for name in FLAGS:
        if hasattr(module, name):
            setattr(module, name, False)
            found = True
    return found


class _Finder:
    """Waits on sys.meta_path for `target`, lets the other finders find it, and patches it once
    it has run. Removes itself at that first lookup."""

    def __init__(self, target: str = _TARGET) -> None:
        self.target = target

    def find_spec(self, fullname, path, target=None):
        if fullname != self.target:
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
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
                with contextlib.suppress(Exception):  # torchmetrics as it is
                    patch(module)

            loader.exec_module = exec_module
            return spec
        except Exception:  # noqa: BLE001 - the import system finds it as it would without us
            return None


def install() -> bool:
    """Put the finder in place before torchmetrics is imported; False when it is off, when
    torchmetrics (or its imports module) is imported or importing already, or when a finder is
    in place."""
    if not enabled():
        return False
    if _TARGET in sys.modules or _TARGET.split(".")[0] in sys.modules:
        return False
    if any(isinstance(f, _Finder) and f.target == _TARGET for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _Finder(_TARGET))
    return True
