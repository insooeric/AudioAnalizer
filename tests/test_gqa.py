"""_gqa: grouped-query attention without copying the keys and values."""

from __future__ import annotations

import types

import pytest

from audioanalizer import _gqa


@pytest.mark.parametrize("width", [1, 5])
def test_the_attention_is_the_plain_one(width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions

    plain = functions["sdpa"]
    gen = torch.Generator().manual_seed(0)
    module = types.SimpleNamespace(num_key_value_groups=4, training=False, is_causal=True)
    q = torch.randn(3, 8, width, 16, generator=gen, dtype=torch.float64)
    k, v = (torch.randn(3, 2, 20, 16, generator=gen, dtype=torch.float64) for _ in range(2))
    mask = torch.rand(3, 1, width, 20, generator=gen) < 0.7
    mask[..., 0] = True
    want, _ = plain(module, q, k, v, mask, scaling=0.25)
    with _gqa.grouped():
        assert functions["sdpa"] is not plain
        got, weights = functions["sdpa"](module, q, k, v, mask, scaling=0.25)
        assert weights is None and got.shape == want.shape and torch.allclose(got, want, atol=1e-12)
        # what it does not take is the plain one's
        alone, _ = functions["sdpa"](module, q, k, v, None, scaling=0.25, is_causal=False)
        assert torch.equal(alone, plain(module, q, k, v, None, scaling=0.25, is_causal=False)[0])
        one = types.SimpleNamespace(num_key_value_groups=1, training=False, is_causal=False)
        same, _ = functions["sdpa"](one, q[:, :2], k, v, mask, scaling=0.25)
        assert torch.equal(same, plain(one, q[:, :2], k, v, mask, scaling=0.25)[0])
    assert functions["sdpa"] is plain


def test_it_goes_when_the_work_fails():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions

    plain = functions["sdpa"]
    with pytest.raises(ValueError, match="mid-way"), _gqa.grouped():
        raise ValueError("mid-way")
    assert functions["sdpa"] is plain
