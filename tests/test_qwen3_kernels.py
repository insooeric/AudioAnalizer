"""audioanalizer._qwen3_kernels: CUDA kernels for the small steps of Qwen3's layers (2026-11-25). The kernels need a
card, torch and transformers' Qwen3 (the MSI); skipped elsewhere."""

from __future__ import annotations

import sys

import pytest

from audioanalizer import _qwen3_kernels as K


@pytest.fixture
def Q3(monkeypatch):
    pytest.importorskip("torch")
    q3 = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    for cls in (q3.Qwen3RMSNorm, q3.Qwen3Attention, q3.Qwen3MLP):  # what install does is undone after the test
        monkeypatch.setattr(cls, "forward", K._plain.get(
            {"Qwen3RMSNorm": "rms", "Qwen3Attention": "attention", "Qwen3MLP": "mlp"}[cls.__name__], cls.forward))
    for name, value in (("_installed", None), ("_building", None), ("_functions", {}), ("_plain", {}), ("enabled", True)):
        monkeypatch.setattr(K, name, value)
    monkeypatch.delenv(K.ENV, raising=False)
    return q3


@pytest.fixture
def card(Q3):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no card")
    if not K.install():
        pytest.skip("another transformers file than the one _qwen3_kernels was read against")
    K._building.join()
    if not K._functions and sys.platform != "win32":  # on Windows torch brings NVRTC
        pytest.skip("no NVRTC")
    assert K._functions
    return Q3


def _model(Q3, **kw):
    import torch
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=128, **kw)
    cfg._attn_implementation = "sdpa"
    return Q3.Qwen3Model(cfg).eval().to("cuda", torch.bfloat16)


def _counted(monkeypatch):
    seen, launch = [], K._launch
    monkeypatch.setattr(K, "_launch", lambda name, *a: seen.append(name) or launch(name, *a))
    return seen


def test_a_layers_steps_are_kernels_and_give_the_same_numbers(card, monkeypatch):
    import torch

    model, seen = _model(card), _counted(monkeypatch)
    norm, attn, mlp = model.layers[0].input_layernorm, model.layers[0].self_attn, model.layers[0].mlp
    x = torch.randn(3, 11, 256, device="cuda", dtype=torch.bfloat16, generator=torch.Generator("cuda").manual_seed(1)) * 4
    with torch.inference_mode():
        for module, name in ((norm, "rms"), (mlp, "mlp")):
            own, plain = module(x), K._plain[name](module, x)
            assert float((own != plain).float().mean()) < 1e-3
            assert torch.allclose(own.float(), plain.float(), rtol=1e-2)
        for rows in (1, 3):  # the places of all the rows, or each row's own
            pos = torch.arange(11, device="cuda")[None].repeat(rows, 1)
            if rows == 3:
                pos = pos + torch.tensor([[0], [5], [9]], device="cuda")
            rotary = model.rotary_emb(x, pos)
            own = attn(x, rotary, None)[0]
            plain = K._plain["attention"](attn, x, rotary, None)[0]
            assert torch.allclose(own.float(), plain.float(), atol=2e-2 * float(plain.abs().max()))
    assert seen.count("rms") >= 1 and seen.count("gate") == 1 and seen.count("head") == 4


def test_a_whole_model_with_a_cache_and_a_mask(card, monkeypatch):
    import torch
    from transformers import DynamicCache

    model = _model(card)
    ids = torch.randint(0, 64, (2, 9), device="cuda", generator=torch.Generator("cuda").manual_seed(2))
    mask = torch.ones_like(ids)
    mask[0, :4] = 0

    def run():
        with torch.inference_mode():
            cache = DynamicCache()
            first = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True).last_hidden_state
            more = torch.cat([mask, mask.new_ones(2, 1)], dim=1)
            then = model(input_ids=ids[:, :1], attention_mask=more, past_key_values=cache, use_cache=True).last_hidden_state
        return torch.cat([first, then], dim=1).float()

    seen = _counted(monkeypatch)
    own = run()
    per_pass = 2 * 3 + 1 + 2 * 3 + 3  # norms and the last one, queries and keys, gates
    assert len(seen) == 2 * per_pass
    monkeypatch.setattr(K, "enabled", False)
    plain = run()
    assert len(seen) == 2 * per_pass
    assert torch.nn.functional.cosine_similarity(own[mask.bool().nonzero()[0, 0]:], plain[mask.bool().nonzero()[0, 0]:], dim=-1).min() > 0.99


def test_in_a_captured_graph(card):
    import torch

    model = _model(card)
    ids = torch.randint(0, 64, (2, 4), device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    with torch.inference_mode():
        want = model(input_ids=ids, use_cache=False).last_hidden_state.clone()
        toks, out = torch.zeros_like(ids), torch.empty_like(want)
        out.copy_(model(input_ids=toks, use_cache=False).last_hidden_state)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out.copy_(model(input_ids=toks, use_cache=False).last_hidden_state)
        toks.copy_(ids)
        graph.replay()
        assert torch.allclose(out.float(), want.float(), atol=2e-2 * float(want.abs().max()))


def test_where_a_kernel_does_not_apply_transformers_own_steps_run(card, monkeypatch):
    import torch

    model, seen = _model(card), _counted(monkeypatch)
    ids = torch.randint(0, 64, (1, 5), device="cuda")
    with torch.inference_mode():
        model.float()(input_ids=ids, use_cache=False)  # float32
        model.cpu().to(torch.bfloat16)(input_ids=ids.cpu(), use_cache=False)  # no card
    assert not seen
    with torch.enable_grad():  # something is learnt
        model.cuda()(input_ids=ids, use_cache=False).last_hidden_state.float().sum().backward()
    assert not seen
    with torch.inference_mode():
        model(input_ids=ids, use_cache=False)
    assert seen


def test_without_the_kernels_the_steps_are_transformers(Q3, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no card")

    def broken(*_a):
        raise RuntimeError("no NVRTC")

    monkeypatch.setattr(K, "_compile", broken)
    if not K.install():
        pytest.skip("another transformers file than the one _qwen3_kernels was read against")
    seen = _counted(monkeypatch)
    with torch.inference_mode():
        _model(Q3)(input_ids=torch.zeros((1, 3), dtype=torch.long, device="cuda"), use_cache=False)
    assert not seen and not K._functions


def test_not_installed_for_another_file_or_when_switched_off(Q3, monkeypatch):
    before = Q3.Qwen3MLP.forward
    monkeypatch.setattr(K, "KNOWN_FILES", frozenset())
    assert K.install() is False
    assert Q3.Qwen3MLP.forward is before
    monkeypatch.setattr(K, "_installed", None)
    monkeypatch.setattr(K, "KNOWN_FILES", frozenset({"63a6213c15d6fb04e58a1c64fd05a4cdfb49476443fbeef524f0e0486043824b"}))
    monkeypatch.setenv(K.ENV, "0")
    assert K.install() is False
    assert Q3.Qwen3MLP.forward is before


def test_install_without_transformers_changes_nothing(monkeypatch):
    monkeypatch.setattr(K, "_installed", None)
    monkeypatch.delenv(K.ENV, raising=False)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3.modeling_qwen3", None)
    assert K.install() is False
