"""transformers imported without torch.distributed.tensor and torch._dynamo (2026-11-24).

Importing transformers' Whisper is 2.6 s of a run's start on the MSI (load-prof), on a thread beside the front's
models, whose Python it takes turns with. Most of it is code that no run here uses:

- torch.distributed's DTensors, FSDP and checkpoints, and sympy, which they import. transformers imports them where
  its ``is_torch_distributed_available()`` says so; it says False here, as it does for a torch built without
  torch.distributed, so transformers runs as it would on one (nothing here starts a process group);
- torch's flex attention, which imports sympy again: transformers imports it where its
  ``is_torch_flex_attn_available()`` says so; it says False here, as on a TPU (nothing here asks for it);
- torch._dynamo, what torch.compile traces with, which eight of its modules import: for decorators that tell
  torch.compile what to do with a method or function (nothing here compiles), for ``torch.compiler.disable`` on two
  methods and a function (continuous batching, flex attention), and for one context manager that masking_utils
  enters when it makes a mask with vmap. These wait for their first use (``disable``,
  ``transform_get_item_to_index``) or are left out (``allow_in_graph``).

``install()`` puts a finder at the front of sys.meta_path that lets the other finders find each of these modules and
runs it from its own source, when it is the one read here (transformers 5.22.2, by its SHA-256), with each of those
lines replaced by one line, so the line numbers stay the same. The compiled code is kept in the cache folder
(_pkgmap's) as Python keeps its own. Another source, another loader, transformers imported already: the modules run
as they are. The finder removes itself once it has seen them all. AUDIOANALIZER_TFLEAN=0 leaves transformers as it is.
"""

from __future__ import annotations

import contextlib
import hashlib
import marshal
import os
import sys
import threading
import types
from pathlib import Path

from audioanalizer import _pkgmap
from audioanalizer._dynlazy import disable  # noqa: F401 - the replaced line calls it

ENV = "AUDIOANALIZER_TFLEAN"
_UTILS = "transformers.utils.import_utils"
_KEEP = 16  # cache files kept; older ones are removed
_ME = f"__import__({__name__!r}, fromlist=['_'])"
_ALLOW = ("@torch._dynamo.allow_in_graph\n", f"@{_ME}.allow_in_graph\n")
_CONSTANT = ("@torch._dynamo.assume_constant_result\n", f"@{_ME}.allow_in_graph\n")
# module -> (SHA-256 of its source as the import system decodes it, its lines and what stands in their place)
SOURCES = {
    "transformers.generation.continuous_batching.cache": (
        "21f0c81b1d9765885ab06b7f4d7aaba86f5d0aec17587a1dd96ebd9c5c089865",
        (("    @torch.compiler.disable  # does not play well with the views of the cache tensor\n",
          f"    @{_ME}.disable\n"),)),
    "transformers.integrations.deepgemm": (
        "565fc415488c79ceada9cd622d3a646739a5ab6bfd02f9631ff559ffebd2cd21", (_CONSTANT, _ALLOW)),
    "transformers.integrations.eager_paged": (
        "a3669ea7eb535640280babdf1897b794d77b09a81b3a128972acefb2e1420802",
        (("@torch.compiler.disable\n", f"@{_ME}.disable\n"),)),
    "transformers.integrations.finegrained_fp8": (
        "cad898137be9c473b92987aa21f57d43cc6987cb7293c2a0085c014b1a1e8499", (_ALLOW,)),
    "transformers.integrations.flex_attention": (
        "ef2230e130baa3e48eaab5d1e8ce3108786c7aecc6cf7ccdb396b6c771e88370",
        (("    @torch.compiler.disable(recursive=False)\n", f"    @{_ME}.disable(recursive=False)\n"),)),
    "transformers.integrations.sonicmoe": (
        "e26c9cd590ccb45c0318dd6e5329a874cc34afe014be4ca46103fc7d8ca573c9", (_CONSTANT, _ALLOW)),
    "transformers.masking_utils": (
        "931b92cf0deeb7a4925259a30c905bbf4d645fda88c6eebbc9e61770f5abaa89",
        (("from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex\n",
          f"TransformGetItemToIndex = {_ME}.transform_get_item_to_index\n"),)),
    "transformers.modeling_utils": (
        "251aaae7733affbb7cdb5aa05a84157c46cac02518d868898cd6d6282cc14571",
        (("    @torch.compiler.allow_in_graph\n", f"    @{_ME}.allow_in_graph\n"),)),
}


def allow_in_graph(fn):
    """The function as it is: what torch.compile would be told of it is of no account where nothing compiles."""
    return fn


def transform_get_item_to_index():
    """A new TransformGetItemToIndex, its class imported with torch._dynamo now."""
    from torch._dynamo._trace_wrapped_higher_order_op import TransformGetItemToIndex

    return TransformGetItemToIndex()


def is_torch_distributed_available() -> bool:
    return False


is_torch_distributed_available._dynamo_marked_constant = True  # as transformers marks its own


def is_torch_flex_attn_available() -> bool:
    return False


def patch(module) -> None:
    """Give `module` (transformers' import_utils, run but not yet read from) our answers."""
    for ours in (is_torch_distributed_available, is_torch_flex_attn_available):
        if callable(getattr(module, ours.__name__, None)):
            setattr(module, ours.__name__, ours)


def code(name: str, source: str | None, origin: str):
    """The code object of `source` (module `name`, file `origin`) with its lines replaced, or None when `source` is not
    the one SOURCES names for `name` or does not hold each of the lines, at lines' starts only."""
    entry = SOURCES.get(name)
    if entry is None or not isinstance(source, str):
        return None
    want, pairs = entry
    raw = source.encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != want:
        return None
    for line, new in pairs:
        if not 0 < source.count(line) == ("\n" + source).count("\n" + line):
            return None
        source = source.replace(line, new)
    key = hashlib.sha256(f"{sys.version}|{origin}|{want}|{pairs}".encode()).hexdigest()
    folder = _pkgmap.cache_dir()
    path = folder / f"tflean-{key[:24]}.bin" if folder else None
    got = _load(path, key) if path else None
    if got is None:
        got = compile(source, origin, "exec", dont_inherit=True)
        if path:
            _store(folder, path, key, got)
    return got


def _load(path: Path, key: str):
    try:
        data = path.read_bytes()
    except OSError:
        return None
    head = 64 + 32  # the key, and the SHA-256 of what follows
    if data[:64] != key.encode() or hashlib.sha256(data[head:]).digest() != data[64:head]:
        return None
    try:
        got = marshal.loads(data[head:])
    except (EOFError, ValueError, TypeError):
        return None
    return got if isinstance(got, types.CodeType) else None


def _store(folder: Path, path: Path, key: str, compiled) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        body = marshal.dumps(compiled)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(key.encode() + hashlib.sha256(body).digest() + body)
        os.replace(tmp, path)
        olds = sorted(folder.glob("tflean-*.bin"), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in olds[_KEEP:]:
            old.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass  # no cache this time; the code itself is right


class _Finder:
    """Waits on sys.meta_path for import_utils and the SOURCES modules, lets the other finders find each, and runs it
    with our answer or our lines. Removes itself once it has seen them all."""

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
            if run is None:
                return None  # the import system asks the other finders itself
            if fullname == _UTILS:
                def exec_module(module):
                    run(module)
                    patch(module)
            else:
                get_source = getattr(loader, "get_source", None)
                origin = getattr(spec, "origin", None)
                if get_source is None or not origin:
                    return None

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
    """Put the finder in place before transformers is imported; False when it is off, when transformers is imported
    (or importing) already, or when a finder is in place."""
    if os.environ.get(ENV, "1").strip() == "0":
        return False
    if _UTILS.split(".")[0] in sys.modules or any(isinstance(f, _Finder) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _Finder([_UTILS, *SOURCES]))
    return True
