"""audioanalizer._tflean: transformers imported without torch.distributed.tensor and torch._dynamo."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap

import pytest

from audioanalizer import _pkgmap, _tflean

CACHE = textwrap.dedent('''
    """A stand-in for a transformers module with a decorator line."""
    import fake_dyn_mod


    class Cache:
        @fake_dyn_mod.disable
        def update(self, x):
            return ("update", x)


    def where() -> int:
        import inspect
        return inspect.currentframe().f_lineno
''')
LINE = "    @fake_dyn_mod.disable\n"
UTILS = textwrap.dedent('''
    """A stand-in for transformers' import_utils."""


    def is_torch_distributed_available() -> bool:
        return True


    def is_torch_flex_attn_available() -> bool:
        return True
''')
UTILS_INIT = "from .import_utils import is_torch_distributed_available\n"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """A package `leanstand` like transformers (utils.import_utils, whose name utils/__init__ imports on, and one
    module with a line to replace), a `fake_dyn_mod` beside it, the cache in tmp_path/cache."""
    pkg = tmp_path / "leanstand"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "utils" / "__init__.py").write_text(UTILS_INIT, encoding="utf-8", newline="\n")
    (pkg / "utils" / "import_utils.py").write_text(UTILS, encoding="utf-8", newline="\n")
    (pkg / "cache.py").write_text(CACHE, encoding="utf-8", newline="\n")
    (tmp_path / "fake_dyn_mod.py").write_text(
        "def disable(fn):\n    fn.real = True\n    return fn\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_tflean, "_UTILS", "leanstand.utils.import_utils")
    monkeypatch.setattr(_tflean, "SOURCES", {
        "leanstand.cache": (_sha(CACHE), ((LINE, f"    @{_tflean._ME}.allow_in_graph\n"),))})
    monkeypatch.setattr(_pkgmap, "cache_dir", lambda: tmp_path / "cache")
    names = ("leanstand", "leanstand.utils", "leanstand.utils.import_utils", "leanstand.cache", "fake_dyn_mod")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    meta = list(sys.meta_path)
    sys.meta_path[:] = [f for f in meta if not isinstance(f, _tflean._Finder)]
    yield tmp_path
    sys.meta_path[:] = meta
    for name in names:
        sys.modules.pop(name, None)


def _finders():
    return [f for f in sys.meta_path if isinstance(f, _tflean._Finder)]


def test_the_stand_ins_get_our_answer_and_our_line(stand_ins):
    assert _tflean.install() and not _tflean.install()
    import leanstand.utils as u

    assert u.is_torch_distributed_available is _tflean.is_torch_distributed_available
    assert u.is_torch_distributed_available() is False and u.import_utils.is_torch_flex_attn_available() is False
    assert len(_finders()) == 1  # the other is not seen yet
    import leanstand.cache as c

    assert _finders() == []
    assert not hasattr(c.Cache.update, "real") and c.Cache().update(3) == ("update", 3)
    # one line for one: the line numbers stay those of the file
    assert c.where() == CACHE.splitlines().index("    return inspect.currentframe().f_lineno") + 1
    assert c.__file__ == str(stand_ins / "leanstand" / "cache.py")


def test_the_code_is_kept_and_read_again(stand_ins, monkeypatch):
    first = _tflean.code("leanstand.cache", CACHE, "x.py")
    kept = list((stand_ins / "cache").glob("tflean-*.bin"))
    assert len(kept) == 1
    read = []
    real = _tflean._load
    monkeypatch.setattr(_tflean, "_load", lambda *a: read.append(real(*a)) or read[-1])
    assert _tflean.code("leanstand.cache", CACHE, "x.py") == first
    assert read == [first]


@pytest.mark.parametrize("damage", [
    lambda b: b[:-1], lambda b: b[:100], lambda b: b"", lambda b: b"0" * 64 + b[64:],
    lambda b: b[:-1] + bytes([b[-1] ^ 1])])
def test_a_damaged_cache_file_is_made_again(stand_ins, damage):
    first = _tflean.code("leanstand.cache", CACHE, "x.py")
    kept = next((stand_ins / "cache").glob("tflean-*.bin"))
    whole = kept.read_bytes()
    kept.write_bytes(damage(whole))
    assert _tflean.code("leanstand.cache", CACHE, "x.py") == first
    assert kept.read_bytes() == whole


def test_another_source_runs_as_it_is(stand_ins, monkeypatch):
    monkeypatch.setattr(_tflean, "SOURCES", {"leanstand.cache": ("0" * 64, ((LINE, "    @None\n"),))})
    assert _tflean.install()
    import leanstand.cache as c

    assert c.Cache.update.real


def test_code_checks_the_line():
    _, ((line, _new),) = _tflean.SOURCES["transformers.masking_utils"]
    assert _tflean.code("transformers.masking_utils", line, "m.py") is None  # another source
    assert _tflean.code("transformers.masking_utils", None, "m.py") is None
    assert _tflean.code("other", line, "m.py") is None


def test_more_lines_than_one_are_replaced(stand_ins, monkeypatch):
    source = "@dec\ndef f():\n    return 1\n\n\n@dec\ndef g():\n    return 2\n\n\n@other\ndef h():\n    return 3\n"
    drop = f"@{_tflean._ME}.allow_in_graph\n"
    entry = {"leanstand.cache": (_sha(source), (("@dec\n", drop), ("@other\n", drop)))}
    monkeypatch.setattr(_tflean, "SOURCES", entry)
    space: dict = {}
    exec(_tflean.code("leanstand.cache", source, "x.py"), space)  # noqa: S102 - the source above
    assert (space["f"](), space["g"](), space["h"]()) == (1, 2, 3)
    entry["leanstand.cache"] = (_sha(source), (("@dec\n", drop), ("@third\n", drop)))
    assert _tflean.code("leanstand.cache", source, "x.py") is None  # a line it does not have
    entry["leanstand.cache"] = (_sha(source), (("dec\n", drop),))
    assert _tflean.code("leanstand.cache", source, "x.py") is None  # not at lines' starts


def test_install_refuses(stand_ins, monkeypatch):
    monkeypatch.setenv(_tflean.ENV, "0")
    assert not _tflean.install()
    monkeypatch.delenv(_tflean.ENV)
    import leanstand  # noqa: F401

    assert not _tflean.install()  # imported already
    assert _finders() == []


def test_the_replacements_are_lines_of_code():
    for name, (sha, pairs) in _tflean.SOURCES.items():
        assert len(sha) == 64 and pairs, name
        for line, new in pairs:
            assert line.endswith("\n") and new.endswith("\n") and new.count("\n") == 1, name
            indent = len(line) - len(line.lstrip(" "))
            assert new[:indent] == line[:indent] and new[indent] != " ", name
    assert _tflean.allow_in_graph(len) is len


_PROBE = textwrap.dedent("""
    import json, sys
    import audioanalizer
    from audioanalizer import _tflean
    installed = _tflean.install()
    from transformers import WhisperForConditionalGeneration, WhisperConfig, WhisperProcessor
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import torch
    heavy = ["torch._dynamo", "torch.distributed.tensor", "torch.distributed.fsdp",
             "torch.distributed.checkpoint", "torch.nn.attention.flex_attention", "sympy"]
    out = {"installed": installed, "after_import": [m for m in heavy if m in sys.modules]}
    torch.manual_seed(0)
    w = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=60, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_source_positions=50,
        max_target_positions=40, num_mel_bins=8, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=1, suppress_tokens=None, begin_suppress_tokens=None)).eval()
    ids = w.generate(input_features=torch.randn(2, 8, 100), max_new_tokens=8, do_sample=False)
    out["whisper"] = ids.tolist()
    q = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)).eval()
    ids = q.generate(input_ids=torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]]),
                     attention_mask=torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]),
                     max_new_tokens=8, do_sample=False, eos_token_id=None)
    out["qwen"] = ids.tolist()
    out["after_generate"] = [m for m in heavy if m in sys.modules]
    from transformers import masking_utils as mu

    def extra(batch_idx, head_idx, q_idx, kv_idx):
        return (q_idx % 2) == (kv_idx % 2)

    b, h = torch.arange(2), torch.arange(1)
    with mu.TransformGetItemToIndex():
        made = mu._vmap_expansion_sdpa(extra)(b, h, torch.arange(4), torch.arange(5))
    out["mask"] = made.tolist()
    out["after_mask"] = [m for m in heavy if m in sys.modules]
    print(json.dumps(out))
""")


def _probe(env_value: str) -> dict:
    env = dict(os.environ, **{_tflean.ENV: env_value, "PYTHONWARNINGS": "ignore", "HF_HUB_OFFLINE": "1"})
    r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, env=env, timeout=600,
                       check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_real_transformers_answers_the_same():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    if transformers.__version__ != "5.22.2":
        pytest.skip(f"the sources were read for transformers 5.22.2, not {transformers.__version__}")
    on, off = _probe("1"), _probe("0")
    assert on["installed"] and not off["installed"]
    assert on["after_import"] == [] and on["after_generate"] == []
    assert "torch._dynamo" in off["after_import"] and "torch.distributed.tensor" in off["after_import"]
    assert "torch._dynamo" in on["after_mask"]  # its first use
    for key in ("whisper", "qwen", "mask"):
        assert on[key] == off[key], key
