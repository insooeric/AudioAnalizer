"""Faster weight reads for transformers' ``from_pretrained`` onto a CUDA device, same bytes.

transformers 5 reads every weight of a ``.safetensors`` checkpoint into fresh pageable memory
(``safe_open(..., device="cpu")``, then ``tensor[...]`` in its loading threads) and copies it
to the card from there. Whisper large-v3's 2.9 GiB took 3.1-3.2 s that way with 2, 4 or 8
loading threads alike (opt-load-phases, 2026-11-17: the conversion and copy were the whole
load), against 0.9 s for the same bytes read by 4 threads into pinned memory and copied
once. Fresh allocations fault in zeroed pages one at a time and pageable memory is copied
again by the driver before the transfer.

Inside ``engaged(device)``, every ``safe_open`` transformers' loading makes on this thread
hands back slices whose ``tensor[...]`` reads the weight's bytes from the file through two
small pinned buffers per loading thread straight into a tensor on the device, in the dtype
and shape the file stores. transformers then does with it what it does with its own CPU
tensor (``.to(device, dtype)``: nothing, or its cast), so the model gets the same values;
tests compare every parameter and buffer bit for bit. Anything else (another key access, a
dtype this does not know, an inconsistent header, a call outside the block or from another
thread) is passed to safetensors' own handle unchanged.

Each loading thread opens a file once for the whole block and queues its copies without
waiting for each tensor's last one (a pinned buffer is only refilled once its own copy has
left it); the block's end waits for every thread's last copy, so the model is whole on any
stream when ``from_pretrained`` hands it back, and closes the files (opt-fl2, 2026-11-17:
Whisper large-v3, Granite, Qwen3-ASR, the aligner and DiCoW 8.26 -> 7.13 s, every load the
same bit for bit; opening the file per tensor was most of the difference). A read made after
its block has ended opens the file itself and waits for its own copies, as before.

The patterns transformers compiles for every weight's name (a WeightRenaming each, which is asked for
none of them: 550 to 1,259 a model, and re's cache keeps 512) are compiled when they are first used
(2026-11-25). AUDIOANALIZER_FASTLOAD=0 turns all of it off.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Self

ENV = "AUDIOANALIZER_FASTLOAD"
# bytes per transfer: two buffers of this per loading thread (transformers runs 4), 64 MB
# pinned in all, reused across loads (torch keeps freed pinned blocks for the next request).
# 8 MiB since 2026-11-19 (opt-fl5b, review SML-05: Whisper, Granite, Qwen3-ASR, the aligner
# and DiCoW loaded in a fresh process, three rounds: 9.8-10.3 s at 8 MiB, 10.1-12.5 s at 16,
# 9.8-10.3 s at 4; peak working set 1,034 MB at 8 against 1,080-1,097 MB at 16).
CHUNK_BYTES = 8 << 20
_MAX_HEADER = 100 << 20  # safetensors' own limit
_DTYPES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
}
_MARK = "_audioanalizer_fastload"

_engaged = threading.local()  # .load: the engaging thread's _Load, while engaged
_buffers = threading.local()  # per reading thread: [pinned buffers, their events, device, next]


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip() != "0"


@contextlib.contextmanager
def engaged(device: Any) -> Iterator[None]:
    """Fast reads for the ``from_pretrained`` calls this thread makes inside the block, when
    `device` is a CUDA device and transformers' loader can be wrapped; otherwise nothing."""
    target = _cuda_device(device) if enabled() else None
    if target is None or not _install():
        yield
        return
    load = _Load(target)
    before = getattr(_engaged, "load", None)
    _engaged.load = load
    try:
        yield
    finally:
        _engaged.load = before
        load.finish()


def read_file(path: str, device: Any, made: Callable[[str, Any], Any], *, threads: int = 4,
              ) -> dict[str, Any] | None:
    """Every tensor of a safetensors file as ``made(key, tensor)`` of it on a CUDA device, read
    as above by `threads` threads (``safe_open`` onto the device maps the file: all of it counts
    as this process's memory while it is read); None when it cannot be: another device, a dtype
    or a header this does not know, a read that failed."""
    target = _cuda_device(device) if enabled() else None
    if target is None:
        return None
    try:
        base, entries = _header(path)
        todo = {}
        for key, e in entries.items():
            dtype, shape = _torch_dtype(e["dtype"]), tuple(e["shape"])
            begin, end = e["data_offsets"]
            if dtype is None or end - begin != math.prod(shape) * dtype.itemsize:
                return None
            todo[key] = (base + begin, end - begin, dtype, shape)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    load = _Load(target)

    def read(key: str):
        return made(key, _read(path, *todo[key], load))

    try:
        with ThreadPoolExecutor(threads, thread_name_prefix="weights") as pool:
            return dict(zip(todo, pool.map(read, todo), strict=True))
    except Exception:  # noqa: BLE001 - the caller's own way, whatever went wrong here
        return None
    finally:
        load.finish()


class _Load:
    """One engaged block: the files its loading threads keep open (one handle per thread and
    file) and each thread's last queued copy, waited for and closed at the block's end."""

    def __init__(self, device) -> None:
        self.device = device
        self._lock = threading.Lock()
        self._files: dict[tuple[int, str], Any] = {}
        self._last: dict[int, Any] = {}  # thread id -> the event of its last queued copy
        self._open = True

    def file(self, path: str):
        """This thread's handle on `path` for the block (opened on first use); None once
        the block has ended."""
        key = (threading.get_ident(), path)
        with self._lock:
            if not self._open:
                return None
            fh = self._files.get(key)
        if fh is not None:
            return fh
        fh = open(path, "rb", buffering=0)  # noqa: SIM115 - closed by finish()
        with self._lock:
            if self._open:
                self._files[key] = fh
                return fh
        fh.close()
        return None

    def queued(self, event) -> bool:
        """Note this thread's last queued copy; False once the block has ended (the caller
        then waits for it itself)."""
        with self._lock:
            if self._open:
                self._last[threading.get_ident()] = event
            return self._open

    def finish(self) -> None:
        """Wait for every thread's last copy (each thread's copies run in order on its
        stream), then close the files."""
        with self._lock:
            self._open = False
            last, files = list(self._last.values()), list(self._files.values())
            self._last.clear()
            self._files.clear()
        try:
            for event in last:
                event.synchronize()
        finally:
            for fh in files:
                fh.close()


def _cuda_device(device: Any):
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        return dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
    except Exception:  # noqa: BLE001 - no torch, a stand-in torch, a device it does not know: off
        return None


class _Later:
    """A pattern compiled when it is first asked for anything."""

    __slots__ = ("_args", "_made")

    def __init__(self, *args: Any) -> None:
        self._args, self._made = args, None

    def __getattr__(self, name: str) -> Any:
        made = self._made
        if made is None:
            made = self._made = re.compile(*self._args)
        return getattr(made, name)

    def __copy__(self) -> Self:  # as a pattern
        return self

    def __deepcopy__(self, _memo: Any) -> Self:
        return self


class _Re:
    """A module's `re`: every name is re's own, but that its patterns are compiled later."""

    compile = staticmethod(_Later)

    def __getattr__(self, name: str) -> Any:
        return getattr(re, name)


def _install() -> bool:
    """Wrap ``transformers.modeling_utils.safe_open`` once; False when it cannot be."""
    try:
        import transformers.modeling_utils as mu
    except ImportError:
        return False
    try:
        import transformers.core_model_loading as cml

        if getattr(cml, "re", None) is re:
            cml.re = _Re()
    except ImportError:
        pass
    current = getattr(mu, "safe_open", None)
    if current is None:
        return False
    if getattr(current, _MARK, False):
        return True

    def safe_open(filename, framework="pt", device="cpu", **kwargs):
        handle = current(filename, framework=framework, device=device, **kwargs)
        load = getattr(_engaged, "load", None)
        if load is None or framework != "pt" or str(device) != "cpu":
            return handle
        try:
            return _File(handle, os.fspath(filename), load)
        except (OSError, ValueError, KeyError, TypeError):
            return handle

    safe_open.__wrapped__ = current  # type: ignore[attr-defined]
    setattr(safe_open, _MARK, True)
    mu.safe_open = safe_open
    return True


def _header(path: str) -> tuple[int, dict]:
    """(where the data starts, the tensor entries) of a safetensors file."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= _MAX_HEADER:
            raise ValueError(f"header size {size}")
        raw = f.read(size)
        if len(raw) != size:
            raise ValueError("short header")
        total = os.fstat(f.fileno()).st_size
    entries = json.loads(raw)
    if not isinstance(entries, dict):
        raise TypeError("header is not an object")
    entries.pop("__metadata__", None)
    base = 8 + size
    for key, e in entries.items():
        begin, end = e["data_offsets"]
        if not (isinstance(begin, int) and isinstance(end, int) and 0 <= begin <= end
                and base + end <= total):
            raise ValueError(f"offsets of {key!r}")
    return base, entries


class _File:
    """A safetensors handle whose slices read themselves onto the device."""

    def __init__(self, inner, path: str, load: _Load) -> None:
        self._inner = inner
        self._path = path
        self._load = load
        self._base, self._entries = _header(path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> Any:
        return self._inner.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_slice(self, key: str):
        inner = self._inner.get_slice(key)
        e = self._entries.get(key)
        dtype = _torch_dtype(e.get("dtype")) if isinstance(e, dict) else None
        if dtype is None:
            return inner
        shape = e.get("shape")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            return inner
        begin, end = e["data_offsets"]
        numel = 1
        for d in shape:
            numel *= d
        if (end - begin) != numel * dtype.itemsize or list(inner.get_shape()) != shape:
            return inner
        return _Slice(inner, self._path, self._base + begin, end - begin, dtype, tuple(shape),
                      self._load)


def _torch_dtype(name: Any):
    import torch

    attr = _DTYPES.get(name) if isinstance(name, str) else None
    return getattr(torch, attr, None) if attr else None


class _Slice:
    """safetensors' slice, except that ``[...]`` (the whole tensor) comes back on the device."""

    __slots__ = ("_dtype", "_inner", "_load", "_nbytes", "_offset", "_path", "_shape")

    def __init__(self, inner, path: str, offset: int, nbytes: int, dtype, shape: tuple,
                 load: _Load) -> None:
        self._inner = inner
        self._path = path
        self._offset = offset
        self._nbytes = nbytes
        self._dtype = dtype
        self._shape = shape
        self._load = load

    def __getitem__(self, index):
        if index is not Ellipsis:
            return self._inner[index]
        try:
            return _read(self._path, self._offset, self._nbytes, self._dtype, self._shape,
                         self._load)
        except Exception:  # noqa: BLE001 - the way transformers reads it, whatever went wrong here
            return self._inner[index]

    def get_shape(self):
        return self._inner.get_shape()

    def get_dtype(self):
        return self._inner.get_dtype()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _thread_buffers(device) -> list:
    """This thread's [two pinned buffers, their events, device, the buffer to fill next]."""
    import torch

    got = getattr(_buffers, "pair", None)
    if got is None or got[2] != device:
        bufs = [torch.empty(CHUNK_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        events = [torch.cuda.Event() for _ in range(2)]
        got = [bufs, events, device, 0]
        _buffers.pair = got
    return got


def _read(path: str, offset: int, nbytes: int, dtype, shape: tuple, load: _Load):
    """The tensor stored at `offset` of `path`, on the load's device: read in CHUNK_BYTES
    pieces into this thread's two pinned buffers in turn (across tensors), each copied to its
    place while the next is read; inside its block the last copy is left to the block's end
    to wait for."""
    import torch

    device = load.device
    out = torch.empty(shape, dtype=dtype, device=device)
    if nbytes == 0:
        return out
    flat = out.view(-1).view(torch.uint8)
    state = _thread_buffers(device)
    bufs, events = state[0], state[1]
    kept = load.file(path)
    fh = kept if kept is not None else open(path, "rb", buffering=0)  # noqa: SIM115
    try:
        with torch.cuda.device(device):
            fh.seek(offset)
            pos = 0
            last = None
            while pos < nbytes:
                n = min(CHUNK_BYTES, nbytes - pos)
                k = state[3]
                buf, ev = bufs[k], events[k]
                ev.synchronize()  # its previous copy has left it
                view = memoryview(buf.numpy())[:n]
                got = 0
                while got < n:
                    r = fh.readinto(view[got:])
                    if not r:
                        raise OSError(f"{path}: file ends inside a tensor")
                    got += r
                flat[pos:pos + n].copy_(buf[:n], non_blocking=True)
                ev.record()
                last = ev
                pos += n
                state[3] = k ^ 1
            if kept is None or not load.queued(last):
                last.synchronize()  # outside its block: whole before anyone reads it
    finally:
        if kept is None:
            fh.close()
    return out
