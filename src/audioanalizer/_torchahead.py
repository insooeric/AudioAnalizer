"""torch imported on a thread beside the rest of a run's start (2026-11-24).

`import torch` is 2.1 s of every run on the MSI, a good part of it loading its libraries, off the GIL; the CLI came
to it only after its own imports (1.7 s) and before it read the audio, which needs no torch. ``start`` imports it on
a thread from the command's start; the runner reads the audio meanwhile and waits for the device where the
first thing that needs it is (runner._Device). imp-thread, 2026-11-24: the audio read and the device known after
3.2 s instead of 4.1 (a 149 s file), 3.9 instead of 4.8 (a 36-minute one).

An import that fails here fails again where it is needed, and is reported there. AUDIOANALIZER_TORCH_AHEAD=0: not
started, torch is imported where it is first needed. Before the thread starts, ``start`` settles scipy's array-API
checks (settle_array_api_checks), which would otherwise read the half-imported module (2026-11-26).
"""

from __future__ import annotations

import os
import sys
import threading

ENV = "AUDIOANALIZER_TORCH_AHEAD"
_thread: threading.Thread | None = None


def start() -> None:
    """Import torch on a thread, unless it is imported, being imported here already, or asked not to be."""
    global _thread
    if "torch" in sys.modules or importing() or os.environ.get(ENV, "1").strip() == "0":
        return
    settle_array_api_checks()  # here, not on the thread: torch is not in sys.modules yet, and scipy is imported once
    # not a daemon: a command that ends early must not leave it loading libraries into the interpreter's exit
    thread = threading.Thread(target=_import, name="torch-import")
    try:
        thread.start()
    except RuntimeError:  # no thread to be had
        return
    _thread = thread


def importing() -> bool:
    """Whether the thread that ``start`` started is still importing."""
    return _thread is not None and _thread.is_alive()


def settle_array_api_checks() -> None:
    """Ask scipy's array-API checks about the common types, before torch is half imported.

    The checks (array_api_compat's is_array_api_obj and is_torch_array, which scipy calls on its
    arguments: scipy.stats' import-time numbers, resample_poly's window ("kaiser", 5.0)) look for
    torch in sys.modules and read its Tensor. While the thread imports torch the module is there
    without it, and the call raises AttributeError ("partially initialized module 'torch' has no
    attribute 'Tensor'"); the CLI imports the pipeline (scipy.signal) and ingest calls scipy then
    (the level meter's true-peak bound), so the first analysis of a process could fail (test_cli
    did). The answers are cached per type (lru_cache): asked first, for the builtins and numpy's
    arrays and scalars, they never look at torch again. On the caller's thread, before the
    thread's: importing scipy on both at once breaks importlib (KeyError: 'scipy', 4 runs in 5).
    The helpers' import is 0.04 s, of scipy's import the CLI would make anyway."""
    try:
        import numpy as np

        try:
            from scipy._external.array_api_compat.common import _helpers as h
        except ImportError:  # scipy before 1.17 keeps its own copy here
            from scipy._lib.array_api_compat.common import _helpers as h
        values = [(), [], "", b"", 0, 0.0, 0j, True, None, {}, np.zeros(1)]
        values += [t(0) for t in (np.float64, np.float32, np.float16, np.int64, np.int32, np.int16, np.int8,
                                  np.uint64, np.uint32, np.uint16, np.uint8, np.bool_, np.complex128, np.complex64)]
        for v in values:
            h.is_array_api_obj(v)
            h.is_torch_array(v)
    except Exception:  # noqa: BLE001, S110 - another scipy, or none: nothing to settle
        pass


def _import() -> None:
    try:
        import torch

        torch.cuda.is_available()  # the driver's start, which the device's choice waits for
    except Exception:  # noqa: BLE001, S110 - raised again where it is needed
        pass
