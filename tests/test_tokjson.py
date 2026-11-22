"""transformers' legacy read of a whole tokenizer.json for its "added_tokens" (audioanalizer._tokjson).

A stand-in for transformers.tokenization_utils_base holds the legacy branch as transformers 5.22.2 writes it; the
real module is tested where transformers and tokenizers are installed (a small BPE tokenizer saved and loaded
both ways).
"""

from __future__ import annotations

import importlib
import json
import sys
import textwrap

import pytest

from audioanalizer import _tokjson

_STANDIN = '''
import json


class PreTrainedTokenizerBase:
    @classmethod
    def _from_pretrained(cls, tokenizer_config_file, tokenizer_file):
        with open(tokenizer_config_file, encoding="utf-8") as h:
            init_kwargs = json.load(h)
        added_tokens_decoder = {}
        if "added_tokens_decoder" not in init_kwargs:
            if tokenizer_file is not None:
                # This is for slow so can be done before
                with open(tokenizer_file, encoding="utf-8") as tokenizer_file_handle:
                    tokenizer_file_handle = json.load(tokenizer_file_handle)
                    added_tokens = tokenizer_file_handle.pop("added_tokens")
                for serialized_tokens in added_tokens:
                    idx = serialized_tokens.pop("id")
                    added_tokens_decoder[idx] = serialized_tokens
        return init_kwargs, added_tokens_decoder

    @classmethod
    def after(cls, tokenizer_file):
        with open(tokenizer_file, encoding="utf-8") as h:
            return json.load(h)


def whole(tokenizer_file):
    with open(tokenizer_file, encoding="utf-8") as h:
        return json.load(h)
'''


def _tokenizer_json(added=None, *, first_keys=("version", "truncation", "padding"), extra_vocab=()):
    """A tokenizer.json shaped as tokenizers writes it (pretty, the added tokens after three small keys)."""
    added = added if added is not None else [
        {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": 7, "content": "▁café «中»", "single_word": True, "lstrip": True,
         "rstrip": False, "normalized": True, "special": False},
    ]
    head = {"version": "1.0", "truncation": None,
            "padding": {"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": None,
                        "pad_id": 0, "pad_type_id": 0, "pad_token": "<pad>"}}
    doc = {k: head[k] for k in first_keys}
    doc["added_tokens"] = added
    vocab = {"<pad>": 0, "a": 1, "b": 2, "ab": 3, "▁x": 4, **{v: 10 + i for i, v in enumerate(extra_vocab)}}
    doc["normalizer"] = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
    doc["model"] = {"type": "BPE", "vocab": vocab, "merges": ["a b"]}
    return doc


def _write(path, doc, *, newline="\n", ascii_only=False, bom=False):
    text = json.dumps(doc, indent=2, ensure_ascii=ascii_only)
    data = text.replace("\n", newline).encode("utf-8")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data)
    return path


@pytest.fixture
def standin(tmp_path, monkeypatch, request):
    """The stand-in module, imported afresh under a name of this test's own."""
    name = "aa_tub_" + request.node.name[-40:].replace("[", "_").replace("]", "_").replace("-", "_")
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_STANDIN), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module(name)
    yield mod
    sys.modules.pop(name, None)


@pytest.fixture
def counted(monkeypatch):
    """The files json.load read whole (its own function, which _tokjson's fallback calls)."""
    seen = []
    plain = json.load

    def load(fp, *a, **k):
        seen.append(getattr(fp, "name", None))
        return plain(fp, *a, **k)

    monkeypatch.setattr(json, "load", load)
    return seen


def _config(tmp_path, decoder=False):
    cfg = {"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 512}
    if decoder:
        cfg["added_tokens_decoder"] = {}
    p = tmp_path / "tokenizer_config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("ascii_only", [False, True])
def test_head_value_is_what_json_load_gives(tmp_path, newline, ascii_only):
    path = _write(tmp_path / "tokenizer.json", _tokenizer_json(), newline=newline, ascii_only=ascii_only)
    with open(path, encoding="utf-8") as f:
        want = json.load(f)["added_tokens"]
    with open(path, encoding="utf-8") as f:
        got = _tokjson.added_tokens(f, str(path))
    assert got == want and got is not None
    assert [list(d) for d in got] == [list(d) for d in want]  # the keys in the file's order


@pytest.mark.parametrize("doc", [
    _tokenizer_json(first_keys=()),
    _tokenizer_json(first_keys=("version",)),
    _tokenizer_json(first_keys=("padding", "version")),
    _tokenizer_json(added=[]),
])
def test_head_value_for_other_small_heads(doc):
    text = json.dumps(doc, indent=2)
    assert _tokjson.head_value(text) == json.loads(text)["added_tokens"]


@pytest.mark.parametrize("text", [
    '{"model": {"vocab": {}}, "added_tokens": []}',  # a large key first: not read here
    '{"version": "1.0"}',  # no added_tokens
    '[{"added_tokens": []}]',  # not an object
    '﻿{"added_tokens": []}',  # a BOM: json.load refuses it, and still does
    '{"version": "1.0" "added_tokens": []}',  # no comma
    '{"version": "1.0", }',
    '',
])
def test_head_value_none_where_it_does_not_read_the_head(text):
    assert _tokjson.head_value(text) is None


def test_the_key_twice_in_the_file_goes_to_json_load(tmp_path):
    doc = _tokenizer_json(extra_vocab=("added_tokens",))  # a vocabulary entry spelled like the key
    path = _write(tmp_path / "tokenizer.json", doc)
    with open(path, encoding="utf-8") as f:
        assert _tokjson.added_tokens(f, str(path)) is None


def test_invalid_utf8_anywhere_goes_to_json_load_which_refuses_it(tmp_path):
    path = _write(tmp_path / "tokenizer.json", _tokenizer_json())
    path.write_bytes(path.read_bytes()[:-3] + b"\xff\n}")
    with open(path, encoding="utf-8") as f:
        assert _tokjson.added_tokens(f, str(path)) is None
    with open(path, encoding="utf-8") as f, pytest.raises(UnicodeDecodeError):
        json.load(f)


def test_another_file_than_the_callers_goes_to_json_load(tmp_path):
    path = _write(tmp_path / "tokenizer.json", _tokenizer_json())
    with open(path, encoding="utf-8") as f:
        assert _tokjson.added_tokens(f, str(tmp_path / "other.json")) is None
        assert _tokjson.added_tokens(f, None) is None


@pytest.mark.parametrize("decoder", [False, True])
def test_patched_standin_gives_what_it_gave_reading_the_head_only(standin, tmp_path, counted, decoder):
    tok = str(_write(tmp_path / "tokenizer.json", _tokenizer_json()))
    cfg = _config(tmp_path, decoder=decoder)
    want = standin.PreTrainedTokenizerBase._from_pretrained(cfg, tok)
    assert counted == ([cfg] if decoder else [cfg, tok])
    counted.clear()
    assert _tokjson.patch(standin) is True
    assert _tokjson.patch(standin) is True  # once is enough
    got = standin.PreTrainedTokenizerBase._from_pretrained(cfg, tok)
    assert got == want
    assert counted == [cfg]  # tokenizer_config.json read by json.load as before; tokenizer.json not whole
    # every other read of the file gets it whole
    with open(tok, encoding="utf-8") as f:
        assert standin.whole(tok) == json.loads(f.read())
    assert standin.PreTrainedTokenizerBase.after(tok)["model"]["type"] == "BPE"
    assert standin.json.dumps({"a": 1}) == '{"a": 1}' and standin.json.JSONDecodeError is json.JSONDecodeError


def test_patched_standin_falls_back_for_a_file_it_cannot_read_from_the_head(standin, tmp_path, counted):
    doc = _tokenizer_json()
    doc = {"model": doc.pop("model"), **doc}  # the model first
    tok = str(_write(tmp_path / "tokenizer.json", doc))
    cfg = _config(tmp_path)
    want = standin.PreTrainedTokenizerBase._from_pretrained(cfg, tok)
    counted.clear()
    _tokjson.patch(standin)
    assert standin.PreTrainedTokenizerBase._from_pretrained(cfg, tok) == want
    assert counted == [cfg, tok]


@pytest.mark.parametrize("change", ["no site", "name used again", "site elsewhere"])
def test_patch_refuses_another_source(tmp_path, monkeypatch, change):
    src = textwrap.dedent(_STANDIN)
    if change == "no site":
        src = src.replace('.pop("added_tokens")', '["added_tokens"]')
    elif change == "name used again":
        src = src.replace("        return init_kwargs, added_tokens_decoder",
                          "        print(tokenizer_file_handle)\n        return init_kwargs, added_tokens_decoder")
    else:  # the site in another method than _from_pretrained
        src = src.replace("    @classmethod\n    def _from_pretrained", "    @classmethod\n    def other")
        src = src.replace("\n\ndef whole", "\n    @classmethod\n    def _from_pretrained(cls, a, b):\n"
                                           "        return None\n\n\ndef whole")
    name = f"aa_tub_refuse_{change.replace(' ', '_')}"
    (tmp_path / f"{name}.py").write_text(src, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module(name)
    try:
        assert _tokjson.patch(mod) is False
        assert mod.json is json
    finally:
        sys.modules.pop(name, None)


def test_install_is_off_with_the_switch(monkeypatch, standin):
    monkeypatch.setenv(_tokjson.ENV, "0")
    monkeypatch.setattr(_tokjson, "_done", {})
    assert _tokjson.install(standin.__name__) is False
    assert standin.json is json
    monkeypatch.setenv(_tokjson.ENV, "1")
    assert _tokjson.install(standin.__name__) is True
    assert isinstance(standin.json, _tokjson._Json)


def test_install_of_a_module_that_is_not_there_is_false(monkeypatch):
    monkeypatch.setattr(_tokjson, "_done", {})
    assert _tokjson.install("aa_no_such_module_here") is False


# --------------------------------------------------------------------------- the real transformers


def _real_tokenizer_dir(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3}
    for ch in "abcdefghijklmnopqrstuvwxyz▁":
        vocab[ch] = len(vocab)
    merges = [("a", "b"), ("ab", "c"), ("▁", "a")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.add_special_tokens([tokenizers.AddedToken("<bos>", special=True),
                            tokenizers.AddedToken("<eos>", special=True)])
    tok.add_tokens([tokenizers.AddedToken("café", single_word=True, lstrip=True)])
    d = tmp_path / "tok"
    d.mkdir()
    tok.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>", "eos_token": "<eos>",
        "pad_token": "<pad>", "unk_token": "<unk>", "model_max_length": 128}), encoding="utf-8")
    return d


def _summary(tok):
    return {
        "backend": tok.backend_tokenizer.to_str(),
        "added": {i: repr(t) for i, t in tok.added_tokens_decoder.items()},
        "special": {k: str(getattr(tok, k, None)) for k in ("bos_token", "eos_token", "pad_token", "unk_token")},
        "init_kwargs": repr(sorted((k, repr(v)) for k, v in (getattr(tok, "init_kwargs", None) or {}).items())),
        "enc": [tok(t)["input_ids"] for t in ("abc cafe", "<bos>abc café xyz<eos>", "ab ab")],
        "class": type(tok).__name__,
    }


def test_real_transformers_loads_the_same_tokenizer(tmp_path, monkeypatch, counted):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    from transformers import tokenization_utils_base as tub

    d = _real_tokenizer_dir(tmp_path)
    monkeypatch.setattr(tub, "json", json)  # restored after the test
    want = _summary(AutoTokenizer.from_pretrained(str(d)))
    tok_file = str(d / "tokenizer.json")
    assert tok_file in counted  # this transformers reads it whole: the branch is taken
    counted.clear()
    assert _tokjson.patch(tub) is True
    got = _summary(AutoTokenizer.from_pretrained(str(d)))
    assert got == want
    assert tok_file not in counted
