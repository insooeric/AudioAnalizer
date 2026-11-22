"""importlib.metadata.packages_distributions kept on disk per Python environment (2026-11-17).

transformers calls it once when imported (``utils.import_utils`` maps import names to distribution
names), and every analysis imports transformers (the STT models, and pyannote through lightning and
torchmetrics). For a distribution without a top_level.txt (69 in the MSI's venv: wheels built by
hatchling, flit, maturin, ...) the standard library infers its top-level names from its RECORD and
checks that each listed file exists: 30,479 stat calls, 2.7 s of every run on the MSI (5.6 s under
cProfile). The mapping depends only on what is installed, so the first run stores it, as the
standard library computed it, in a small JSON file whose name holds a key over the interpreter,
sys.path and every distribution's metadata folder on it (name, modification time, RECORD's time and
size); an install, upgrade or removal changes the key and the standard library computes the mapping
again. Every call returns a fresh copy, as the original does. Anything unexpected (no cache folder,
an unreadable or foreign file) falls back to the standard library's call.

AUDIOANALIZER_PKGMAP_CACHE=0 leaves importlib.metadata as it is; AUDIOANALIZER_CACHE_DIR moves the
cache folder (default %LOCALAPPDATA%\\audioanalizer or ~/.cache/audioanalizer).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

_FORMAT = 1
_KEEP = 8  # cache files kept (one per environment seen); older ones are removed
_MARK = "_audioanalizer_pkgmap"


def cache_dir() -> Path | None:
    env = os.environ.get("AUDIOANALIZER_CACHE_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache")
    return Path(base) / "audioanalizer"


def environment_key() -> str:
    """A key that changes whenever a distribution on sys.path is added, removed or replaced."""
    parts: list[object] = [_FORMAT, sys.version, sys.executable, list(sys.path)]
    for entry in sys.path:
        try:
            p = Path(entry or ".")
            if p.is_file():  # a zip on sys.path
                st = p.stat()
                parts.append((entry, "file", st.st_mtime_ns, st.st_size))
                continue
            metas = []
            with os.scandir(p) as it:
                for e in it:
                    low = e.name.lower()
                    if not low.endswith((".dist-info", ".egg-info")):
                        continue
                    st = e.stat()
                    rec = []
                    for leaf in ("RECORD", "installed-files.txt", "SOURCES.txt", "top_level.txt"):
                        try:
                            rs = os.stat(os.path.join(e.path, leaf))
                        except OSError:
                            continue
                        rec.append((leaf, rs.st_mtime_ns, rs.st_size))
                    metas.append((e.name, st.st_mtime_ns, st.st_size, rec))
            parts.append((entry, sorted(metas)))
        except OSError:
            parts.append((entry, None))
    raw = json.dumps(parts, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load(path: Path, key: str) -> dict[str, list[str]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != _FORMAT or data.get("key") != key:
        return None
    mapping = data.get("mapping")
    if not isinstance(mapping, dict) or not all(
            isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v)
            for k, v in mapping.items()):
        return None
    return mapping


def _store(folder: Path, path: Path, key: str, mapping: dict[str, list[str]]) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"format": _FORMAT, "key": key, "mapping": mapping}),
                       encoding="utf-8")
        os.replace(tmp, path)
        olds = sorted(folder.glob("pkgmap-*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in olds[_KEEP:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass  # no cache this time; the mapping itself is right


def install() -> None:
    """Put the cached packages_distributions in importlib.metadata (once; a no-op when off)."""
    if os.environ.get("AUDIOANALIZER_PKGMAP_CACHE", "1").strip() == "0":
        return
    import importlib.metadata as md

    original = md.packages_distributions
    if getattr(original, _MARK, False):
        return
    memo: dict[str, list[str]] | None = None

    def packages_distributions():
        nonlocal memo
        if memo is None:
            mapping = None
            try:
                key = environment_key()
                folder = cache_dir()
                path = folder / f"pkgmap-{key[:24]}.json" if folder else None
                mapping = _load(path, key) if path else None
                if mapping is None:
                    mapping = {k: list(v) for k, v in original().items()}
                    if path:
                        _store(folder, path, key, mapping)
            except Exception:  # noqa: BLE001 - the standard library's own answer instead
                return original()
            memo = mapping
        return {k: list(v) for k, v in memo.items()}

    packages_distributions.__doc__ = original.__doc__
    packages_distributions.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(packages_distributions, _MARK, True)
    md.packages_distributions = packages_distributions
