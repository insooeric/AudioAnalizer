"""transformers' legacy read of a whole tokenizer.json for its "added_tokens" (review LYA-01a, 2026-11-19).

PreTrainedTokenizerBase._from_pretrained (transformers 5.22.2) takes a legacy branch when tokenizer_config.json
has no "added_tokens_decoder": it reads the whole tokenizer.json with Python's json, pops "added_tokens" from the
result and lets the rest go, and the backend parses the same file again in Rust. Laya's laya-multilingual tokenizer
(32.8 MB: 256,000 entries, 580,604 merges), Qwen3-ASR's and Qwen3-ForcedAligner's (10.9 MB each) take it: 0.55 s of
the Laya load, 0.34 s of it decoding with the GIL held, beside the main thread at the tail (opt-tok2).

That one json.load (inside _from_pretrained, on the file in its `tokenizer_file`) is answered with
{"added_tokens": <the array>}, the array decoded by json's own decoder from the file's head: the top-level keys
before "added_tokens" must be the small ones tokenizers writes first (version, truncation, padding), and the file
must hold the bytes "added_tokens" once, so no later key could stand in for it. The whole file is still decoded as
UTF-8 (strict, as json.load's read of it), so a file json.load refuses is refused the same way. Anything else
(another caller, another file, another layout, a _from_pretrained whose source is not the one read here) goes to
json.load as before. AUDIOANALIZER_TOKJSON=0 leaves transformers as it is.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from json.decoder import scanstring
from typing import Any

ENV = "AUDIOANALIZER_TOKJSON"
_KEY = b'"added_tokens"'
_HEAD = frozenset({"version", "truncation", "padding"})
_WS = " \t\n\r"  # json's whitespace
# The legacy branch as transformers 5.22.2 writes it; the loaded dict's name appears nowhere else in the module, so
# nothing but its "added_tokens" is used.
SITE = (
    '                with open(tokenizer_file, encoding="utf-8") as tokenizer_file_handle:\n'
    "                    tokenizer_file_handle = json.load(tokenizer_file_handle)\n"
    '                    added_tokens = tokenizer_file_handle.pop("added_tokens")\n'
)
_SITE_NAME = "tokenizer_file_handle"
_SITE_NAME_COUNT = 4
_TARGET = "transformers.tokenization_utils_base"

_lock = threading.Lock()
_done: dict[str, bool] = {}  # module name -> patched


class _Json:
    """A module's `json`: every name is json's own, except that load answers the legacy branch's read."""

    def __init__(self, real, code) -> None:
        self._real, self._code = real, code

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def load(self, fp, *args, **kwargs):
        if not args and not kwargs:
            frame = sys._getframe(1)
            if frame.f_code is self._code:
                tokens = added_tokens(fp, frame.f_locals.get("tokenizer_file"))
                frame = None
                if tokens is not None:
                    return {"added_tokens": tokens}
        return self._real.load(fp, *args, **kwargs)


def added_tokens(fp, path: object) -> Any:
    """The "added_tokens" value of the tokenizer.json `fp` has open, when `fp` is the file at `path` and its head
    gives it as described above; else None (json.load reads it)."""
    if not isinstance(path, str) or getattr(fp, "name", None) != path:
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
        if raw.count(_KEY) != 1:
            return None
        return head_value(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - json.load reads it, and raises what it raises
        return None


def _skip(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in _WS:
        i += 1
    return i


_NONE = object()


def head_value(text: str) -> Any:
    """The value of the top-level "added_tokens" of the JSON object `text`, decoded by json's decoder, when only
    _HEAD keys come before it; else None."""
    dec = json.JSONDecoder()
    i = _skip(text, 0)
    if text[i : i + 1] != "{":
        return None
    i = _skip(text, i + 1)
    while text[i : i + 1] == '"':
        key, i = scanstring(text, i + 1)
        i = _skip(text, i)
        if text[i : i + 1] != ":":
            return None
        value, i = dec.raw_decode(text, _skip(text, i + 1))
        if key == "added_tokens":
            return value
        if key not in _HEAD:
            return None
        i = _skip(text, i)
        if text[i : i + 1] != ",":
            return None
        i = _skip(text, i + 1)
    return None


def patch(module) -> bool:
    """Give `module` (transformers.tokenization_utils_base, or a stand-in) the _Json above when its source holds
    SITE once inside PreTrainedTokenizerBase._from_pretrained; True when it has it."""
    real = getattr(module, "json", None)
    if isinstance(real, _Json):
        return True
    if real is not json:
        return False
    func = module.PreTrainedTokenizerBase._from_pretrained.__func__
    with open(module.__file__, encoding="utf-8") as f:
        src = f.read()
    if src.count(SITE) != 1 or src.count(_SITE_NAME) != _SITE_NAME_COUNT:
        return False
    first = func.__code__.co_firstlineno
    at = src[: src.index(SITE)].count("\n") + 1
    nxt = [c.co_firstlineno for c in _functions(module) if c.co_firstlineno > first]
    if not (first < at < min(nxt, default=sys.maxsize)):
        return False
    module.json = _Json(json, func.__code__)
    return True


def _functions(module):
    """The code objects of the functions defined in `module`'s classes and at its top."""
    for v in vars(module).values():
        if isinstance(v, type) and v.__module__ == module.__name__:
            for m in vars(v).values():
                f = getattr(m, "__func__", m)
                code = getattr(f, "__code__", None)
                if code is not None:
                    yield code
        elif getattr(v, "__module__", None) == module.__name__ and hasattr(v, "__code__"):
            yield v.__code__


def install(name: str = _TARGET) -> bool:
    """Patch transformers' tokenization_utils_base (imported here; it is what a tokenizer load imports first);
    False when off, not importable or not the source this was written against."""
    if os.environ.get(ENV, "1").strip() == "0":
        return False
    with _lock:
        if name not in _done:
            ok = False
            try:
                import importlib

                ok = patch(importlib.import_module(name))
            except Exception:  # noqa: BLE001 - transformers as it is
                ok = False
            _done[name] = ok
        return _done[name]
