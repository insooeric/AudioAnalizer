"""Weights read through pinned buffers straight onto the GPU inside from_pretrained (audioanalizer._fastload).

The header checks run anywhere; the reads need torch, safetensors and a CUDA device, and the
from_pretrained round trip transformers and accelerate too (the MSI's suite).
"""

from __future__ import annotations

import copy
import json
import re
import struct
from pathlib import Path

import pytest

from audioanalizer import _fastload


def _write_raw(path: Path, header: dict, data: bytes) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def test_a_pattern_is_compiled_when_it_is_first_used(monkeypatch):
    asked = []
    shim = _fastload._Re()
    assert shim.sub is re.sub and shim.Pattern is re.Pattern
    made = shim.compile("(?P<g0>a+)(?!b)")
    monkeypatch.setattr(_fastload.re, "compile", lambda *a: asked.append(a) or _REAL(*a))
    assert not asked
    assert made.search("xaab").group(0) == "a" and made.groupindex == {"g0": 1}
    assert asked == [("(?P<g0>a+)(?!b)",)]  # once
    assert copy.deepcopy(made) is made and copy.copy(made) is made
    with pytest.raises(AttributeError):
        _ = made.nothing_of_the_kind


_REAL = re.compile


def test_header_gives_the_data_start_and_the_entries_without_metadata(tmp_path):
    f = tmp_path / "w.safetensors"
    _write_raw(f, {"__metadata__": {"format": "pt"},
                   "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, bytes(8))
    base, entries = _fastload._header(str(f))
    assert list(entries) == ["a"]
    assert base == f.stat().st_size - 8


@pytest.mark.parametrize("header, data", [
    ({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, bytes(8)),  # past the end
    ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}, bytes(8)),  # backwards
    ({"a": {"dtype": "F32", "shape": [2], "data_offsets": ["0", 8]}}, bytes(8)),  # not ints
])
def test_header_refuses_offsets_outside_the_file(tmp_path, header, data):
    f = tmp_path / "w.safetensors"
    _write_raw(f, header, data)
    with pytest.raises(ValueError):
        _fastload._header(str(f))


def test_header_refuses_a_bad_size_and_a_non_object(tmp_path):
    f = tmp_path / "w.safetensors"
    f.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError):
        _fastload._header(str(f))
    f.write_bytes(struct.pack("<Q", 10**12) + b"{}")
    with pytest.raises(ValueError):
        _fastload._header(str(f))
    _write_raw(f, [1, 2], b"")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _fastload._header(str(f))


def test_the_switch_and_a_non_cuda_device_leave_everything_as_it_is(monkeypatch):
    monkeypatch.setenv(_fastload.ENV, "0")
    assert not _fastload.enabled()
    with _fastload.engaged("cuda"):
        assert getattr(_fastload._engaged, "load", None) is None
    monkeypatch.delenv(_fastload.ENV)
    assert _fastload.enabled()
    with _fastload.engaged("cpu"):
        assert getattr(_fastload._engaged, "load", None) is None


class _Event:
    def __init__(self) -> None:
        self.waited = 0

    def synchronize(self) -> None:
        self.waited += 1


def test_a_load_keeps_one_handle_per_thread_and_file_until_its_end(tmp_path):
    import threading

    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    load = _fastload._Load("dev")
    fa = load.file(str(a))
    assert load.file(str(a)) is fa and load.file(str(b)) is not fa
    other = []
    t = threading.Thread(target=lambda: other.append(load.file(str(a))))
    t.start()
    t.join()
    assert other[0] is not fa and not other[0].closed  # another thread: its own handle
    load.finish()
    assert fa.closed and other[0].closed
    assert load.file(str(a)) is None  # after the end: the reader opens the file itself


def test_a_load_waits_for_every_threads_last_copy_at_its_end_and_not_after():
    import threading

    load = _fastload._Load("dev")
    first, mine, theirs = _Event(), _Event(), _Event()
    assert load.queued(first) and load.queued(mine)  # this thread's last one replaces the first
    t = threading.Thread(target=lambda: load.queued(theirs))
    t.start()
    t.join()
    load.finish()
    assert (first.waited, mine.waited, theirs.waited) == (0, 1, 1)
    late = _Event()
    assert not load.queued(late) and late.waited == 0  # the caller waits for it itself
    load.finish()  # a second end waits for nothing again
    assert (mine.waited, theirs.waited) == (1, 1)


def test_a_load_closes_its_files_when_a_wait_fails(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"a")

    class Broken:
        def synchronize(self):
            raise RuntimeError("device lost")

    load = _fastload._Load("dev")
    fh = load.file(str(f))
    load.queued(Broken())
    with pytest.raises(RuntimeError):
        load.finish()
    assert fh.closed


# ---------------------------------------------------------------- on a GPU

def _cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return torch


@pytest.fixture
def tensors():
    torch = _cuda()
    g = torch.Generator().manual_seed(0)
    return {
        "f16": torch.randn(37, 129, generator=g).half(),
        "bf16": torch.randn(3, 1000, generator=g).bfloat16(),
        "f32": torch.randn(5, 7, 11, generator=g),
        "i64": torch.arange(-50, 50, dtype=torch.int64),
        "flag": torch.tensor([True, False, True]),
        "scalar": torch.tensor(3.25),
        "empty": torch.zeros(0, 4),
        "u8": torch.randint(0, 255, (513,), generator=g, dtype=torch.uint8),
    }


def test_every_slice_reads_the_same_bytes_onto_the_device(tmp_path, tensors, monkeypatch):
    torch = _cuda()
    from safetensors import safe_open
    from safetensors.torch import save_file

    monkeypatch.setattr(_fastload, "CHUNK_BYTES", 1000)  # several pieces, both buffers in turn
    monkeypatch.setattr(_fastload, "_buffers", type(_fastload._buffers)())
    f = tmp_path / "w.safetensors"
    save_file(tensors, str(f))
    dev = torch.device("cuda", torch.cuda.current_device())
    load = _fastload._Load(dev)
    with safe_open(str(f), framework="pt", device="cpu") as inner:
        h = _fastload._File(inner, str(f), load)
        got = {}
        for k, want in tensors.items():
            s = h.get_slice(k)
            assert isinstance(s, _fastload._Slice), k
            got[k] = s[...]
            assert list(s.get_shape()) == list(want.shape)
        assert len(load._files) == 1  # one handle for every tensor of the file
        load.finish()  # every copy has arrived
        for k, want in tensors.items():
            g = got[k]
            assert g.device == dev and g.dtype == want.dtype and g.shape == want.shape, k
            assert torch.equal(g.cpu(), want), k
        late = h.get_slice("bf16")[...]  # after the load's end: its own file and its own wait
        assert torch.equal(late.cpu(), tensors["bf16"]) and not load._files
        assert h.get_slice("f16")[0:2].equal(tensors["f16"][0:2])  # anything but [...]: safetensors'
        assert sorted(h.keys()) == sorted(tensors)


def test_a_whole_file_is_read_by_several_threads(tmp_path, tensors, monkeypatch):
    torch = _cuda()
    from safetensors.torch import save_file

    monkeypatch.setattr(_fastload, "CHUNK_BYTES", 1000)
    monkeypatch.setattr(_fastload, "_buffers", type(_fastload._buffers)())
    f = tmp_path / "w.safetensors"
    save_file(tensors, str(f), metadata={"pieces": "[]"})
    got = _fastload.read_file(str(f), "cuda", lambda k, v: v.half() if k == "f32" else v)
    assert sorted(got) == sorted(tensors)
    for k, want in tensors.items():
        assert got[k].device.type == "cuda" and torch.equal(got[k].cpu(), want.half() if k == "f32" else want), k

    def broken(*a, **k):
        raise RuntimeError("pinned memory refused")

    monkeypatch.setattr(_fastload, "_read", broken)
    assert _fastload.read_file(str(f), "cuda", lambda k, v: v) is None


def test_a_whole_file_is_left_to_safetensors_where_it_cannot_be_read(tmp_path, monkeypatch):
    f = tmp_path / "w.safetensors"
    head = json.dumps({"a": {"dtype": "F8_E4M3", "shape": [2], "data_offsets": [0, 2]}}).encode()
    f.write_bytes(len(head).to_bytes(8, "little") + head + bytes(2))
    assert _fastload.read_file(str(f), "cpu", lambda k, v: v) is None  # not a CUDA device
    monkeypatch.setattr(_fastload, "_cuda_device", lambda device: "dev")
    monkeypatch.setattr(_fastload, "_torch_dtype", lambda name: None)
    assert _fastload.read_file(str(f), "cuda", lambda k, v: v) is None  # a dtype unknown here
    assert _fastload.read_file(str(tmp_path / "none"), "cuda", lambda k, v: v) is None
    monkeypatch.setenv(_fastload.ENV, "0")
    assert _fastload.read_file(str(f), "cuda", lambda k, v: v) is None


def test_a_failed_read_falls_back_to_safetensors(tmp_path, tensors, monkeypatch):
    torch = _cuda()
    from safetensors import safe_open
    from safetensors.torch import save_file

    def broken(*a, **k):
        raise RuntimeError("pinned memory refused")

    monkeypatch.setattr(_fastload, "_read", broken)
    f = tmp_path / "w.safetensors"
    save_file(tensors, str(f))
    with safe_open(str(f), framework="pt", device="cpu") as inner:
        h = _fastload._File(inner, str(f), _fastload._Load(torch.device("cuda", 0)))
        got = h.get_slice("f32")[...]
    assert got.device.type == "cpu" and torch.equal(got, tensors["f32"])


def test_install_wraps_transformers_once_and_only_engaged_calls_change(tmp_path, tensors):
    torch = _cuda()
    pytest.importorskip("transformers")
    import transformers.modeling_utils as mu
    from safetensors.torch import save_file

    assert _fastload._install() and _fastload._install()
    wrapped = mu.safe_open
    assert getattr(wrapped, _fastload._MARK)
    assert not getattr(wrapped.__wrapped__, _fastload._MARK, False)
    f = tmp_path / "w.safetensors"
    save_file(tensors, str(f))
    with wrapped(str(f), framework="pt", device="cpu") as plain:
        assert not isinstance(plain, _fastload._File)
    with _fastload.engaged("cuda"), wrapped(str(f), framework="pt", device="cpu") as fast:
        assert isinstance(fast, _fastload._File)
        assert torch.equal(fast.get_slice("bf16")[...].cpu(), tensors["bf16"])
    with wrapped(str(f), framework="pt", device="cpu") as after:
        assert not isinstance(after, _fastload._File)


@pytest.mark.parametrize("stored, wanted", [("float16", "float16"), ("float32", "float16"),
                                            ("float32", "float32"), ("bfloat16", "bfloat16")])
def test_from_pretrained_gives_the_same_model_bit_for_bit(tmp_path, stored, wanted):
    torch = _cuda()
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    cfg = transformers.WhisperConfig(
        vocab_size=300, d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
        decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128, num_mel_bins=80,
        max_source_positions=50, max_target_positions=40, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, decoder_start_token_id=1)
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to(getattr(torch, stored))
    model.save_pretrained(tmp_path / "m")
    kw = {"device_map": "cuda", "dtype": getattr(torch, wanted)}

    def state(m):
        return {k: v.detach().cpu() for k, v in list(m.named_parameters()) + list(m.named_buffers())}

    ref = transformers.WhisperForConditionalGeneration.from_pretrained(tmp_path / "m", **kw)
    with _fastload.engaged("cuda"):
        got = transformers.WhisperForConditionalGeneration.from_pretrained(tmp_path / "m", **kw)
    a, b = state(ref), state(got)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    assert {p.device.type for p in got.parameters()} == {"cuda"}
    assert ref.config.to_json_string() == got.config.to_json_string()
