"""transformers' lazy-import structure of its models folder kept on disk (2026-11-17).

transformers resolves its names through lazy modules whose structure (which module exports which
name, behind which backends) ``utils.import_utils.define_import_structure`` builds by reading every
file of its models folder (3,247 files in 5.22.2: ``__all__`` and ``@requires`` searched in each),
then moving the backends up the nested result in six passes. Every process calls it twice on that
folder: transformers/__init__ with the folder as a Path (prefix "models"), models/__init__ with its
own __init__.py as a str, which its lru_cache keys apart. 0.6-0.7 s each on the MSI (dis_bench).

The structure depends on nothing but those files (their names and text), so each of the two calls'
results is stored in a JSON file, as transformers computed it, under a key over the interpreter,
transformers' version and import_utils.py, and every folder and .py file below models/ (path, size
and modification time: what Python's own .pyc check compares; on Windows the sizes and times come
with the folder listing, no call per file). Any change there computes it again. Every other call
(a model's own __init__.py, a different folder) goes to transformers' function, and anything
unexpected (no cache folder, an unreadable or foreign file, a result of another shape) falls back
to it too.

transformers is wrapped as it is imported: a finder at the front of sys.meta_path waits for
``transformers.utils.import_utils``, lets the normal finders load it, and swaps its
define_import_structure right after the module ran, before transformers/__init__ and
models/__init__ import the name. The finder removes itself on that first use.

AUDIOANALIZER_TFIMPORT_CACHE=0 leaves transformers as it is; the cache folder is _pkgmap's.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path

from audioanalizer import _pkgmap

_FORMAT = 1
_KEEP = 8  # cache files kept; older ones are removed
_MARK = "_audioanalizer_tfimport"
_TARGET = "transformers.utils.import_utils"


def tree_key(folder: str, extra: object = None) -> str:
    """A key over every folder and .py file below `folder` (relative path, size, mtime)."""
    entries: list[tuple] = []
    stack = [("", folder)]
    while stack:
        rel, path = stack.pop()
        with os.scandir(path) as it:
            for e in it:
                if e.name == "__pycache__":
                    continue
                r = f"{rel}/{e.name}" if rel else e.name
                if e.is_dir():
                    entries.append((r, "dir"))
                    stack.append((r, e.path))
                elif e.name.endswith(".py"):
                    st = e.stat()
                    entries.append((r, st.st_size, st.st_mtime_ns))
    entries.sort()
    raw = json.dumps([_FORMAT, sys.version, extra, entries], default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _encode(structure: object) -> list | None:
    """The JSON form of {frozenset[str]: {str: set[str]}}, its orders kept, or None for another shape."""
    if not isinstance(structure, dict):
        return None
    out = []
    for backends, modules in structure.items():
        if not (isinstance(backends, frozenset) and all(isinstance(b, str) for b in backends)
                and isinstance(modules, dict)):
            return None
        mods = []
        for name, objs in modules.items():
            if not (isinstance(name, str) and isinstance(objs, set)
                    and all(isinstance(o, str) for o in objs)):
                return None
            mods.append([name, sorted(objs)])
        out.append([sorted(backends), mods])
    return out


def _decode(data: object) -> dict[frozenset, dict[str, set[str]]] | None:
    if not isinstance(data, list):
        return None
    out: dict[frozenset, dict[str, set[str]]] = {}
    for item in data:
        if not (isinstance(item, list) and len(item) == 2 and isinstance(item[0], list)
                and isinstance(item[1], list)):
            return None
        backends, mods = item
        if not all(isinstance(b, str) for b in backends):
            return None
        modules: dict[str, set[str]] = {}
        for m in mods:
            if not (isinstance(m, list) and len(m) == 2 and isinstance(m[0], str)
                    and isinstance(m[1], list) and all(isinstance(o, str) for o in m[1])):
                return None
            modules[m[0]] = set(m[1])
        key = frozenset(backends)
        if key in out:
            return None
        out[key] = modules
    return out


def _load(path: Path, key: str):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != _FORMAT or data.get("key") != key:
        return None
    return _decode(data.get("structure"))


def _store(folder: Path, path: Path, key: str, encoded: list) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"format": _FORMAT, "key": key, "structure": encoded}),
                       encoding="utf-8")
        os.replace(tmp, path)
        olds = sorted(folder.glob("tfimport-*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in olds[_KEEP:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass  # no cache this time; the structure itself is right


def _identity(module) -> list:
    """What else the structure depends on: transformers' version and import_utils.py itself."""
    pkg = sys.modules.get(module.__name__.split(".")[0])
    try:
        st = os.stat(module.__file__)
        code = (st.st_size, st.st_mtime_ns)
    except (OSError, TypeError):
        code = None
    return [getattr(pkg, "__version__", None), os.path.normcase(str(module.__file__)), code]


def patch(module) -> bool:
    """Wrap `module`'s define_import_structure (an import_utils module); False if it was not."""
    original = getattr(module, "define_import_structure", None)
    if not callable(original) or getattr(original, _MARK, False):
        return False
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(module.__file__)))
    except (TypeError, AttributeError):
        return False
    models = os.path.normcase(os.path.join(root, "models"))
    memo: dict = {}  # (module_path, prefix) as given -> structure, as transformers' lru_cache keys it
    keys: dict[str, str] = {}  # folder -> tree key, once per process

    def define_import_structure(module_path, prefix=None):
        try:
            folder = os.fspath(module_path)
            if os.path.isfile(folder):
                folder = os.path.dirname(folder)
            ours = os.path.normcase(os.path.abspath(folder)) == models and (
                prefix is None or isinstance(prefix, str))
            got = memo.get((module_path, prefix)) if ours else None
        except Exception:  # noqa: BLE001 - an unhashable or odd argument: transformers' own call
            return original(module_path, prefix)
        if not ours:
            return original(module_path, prefix)
        if got is not None:
            return got
        try:
            if folder not in keys:
                keys[folder] = tree_key(folder, _identity(module))
            key = hashlib.sha256(f"{keys[folder]}|{prefix!r}".encode()).hexdigest()
            cache = _pkgmap.cache_dir()
            path = cache / f"tfimport-{key[:24]}.json" if cache else None
            got = _load(path, key) if path else None
        except Exception:  # noqa: BLE001 - computed by transformers instead
            got, path = None, None
        if got is None:
            got = original(module_path, prefix)
            encoded = _encode(got) if path else None
            if encoded is not None:
                _store(cache, path, key, encoded)
        memo[(module_path, prefix)] = got
        return got

    def cache_clear() -> None:
        memo.clear()
        keys.clear()
        clear = getattr(original, "cache_clear", None)
        if callable(clear):
            clear()

    define_import_structure.__doc__ = original.__doc__
    define_import_structure.__wrapped__ = original  # type: ignore[attr-defined]
    define_import_structure.cache_clear = cache_clear  # type: ignore[attr-defined]
    if hasattr(original, "cache_info"):
        define_import_structure.cache_info = original.cache_info  # type: ignore[attr-defined]
    setattr(define_import_structure, _MARK, True)
    module.define_import_structure = define_import_structure
    return True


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
                with contextlib.suppress(Exception):  # transformers as it is
                    patch(module)

            loader.exec_module = exec_module
            return spec
        except Exception:  # noqa: BLE001 - the import system finds it as it would without us
            return None


def install() -> None:
    """Wrap transformers' define_import_structure when transformers is imported (a no-op when off)."""
    if os.environ.get("AUDIOANALIZER_TFIMPORT_CACHE", "1").strip() == "0":
        return
    loaded = sys.modules.get(_TARGET)
    if loaded is not None:
        patch(loaded)
        return
    # transformers itself half imported (its import_utils not yet run): left as it is
    if _TARGET.split(".")[0] in sys.modules or any(
            isinstance(f, _Finder) and f.target == _TARGET for f in sys.meta_path):
        return
    sys.meta_path.insert(0, _Finder(_TARGET))
