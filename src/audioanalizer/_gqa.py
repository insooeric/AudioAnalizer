"""Attention over a static key/value cache without copying it.

Qwen3's layers have fewer key and value heads than query heads (grouped-query attention), and
under a mask transformers' sdpa attention repeats the keys and values for every query head of a
group first: a step that decodes one token a row copies the rows' whole cache twice. The query
heads of a group are other queries of the same keys, though: with them as further query positions
of the key heads the same numbers come out of one scaled_dot_product_attention, which reads the
cache where it is (sixteen rows of Rumble-2-Flash, 14 layers: 25 ms a step with the copies,
ru-probe, 2026-11-24)."""

from __future__ import annotations

import contextlib


@contextlib.contextmanager
def grouped():
    """Within: transformers' sdpa attention takes the query heads of a group as query positions
    where a 4-D mask is given and nothing else is asked for; any other attention is the plain one."""
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions

    plain = functions["sdpa"]

    def forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        groups = getattr(module, "num_key_value_groups", 1)
        b, heads, t, width = query.shape
        if (groups == 1 or heads != groups * key.shape[1] or attention_mask is None
                or attention_mask.dim() != 4 or attention_mask.shape[1] != 1 or dropout
                or any(kw.get(k) is not None for k in ("position_bias", "cache", "softcap"))):
            return plain(module, query, key, value, attention_mask, dropout=dropout,
                         scaling=scaling, **kw)
        mask = attention_mask if t == 1 else attention_mask.repeat(1, 1, groups, 1)
        out = F.scaled_dot_product_attention(
            query.reshape(b, heads // groups, groups * t, width), key, value, attn_mask=mask,
            scale=scaling)
        return out.reshape(b, heads, t, width).transpose(1, 2).contiguous(), None

    functions["sdpa"] = forward
    try:
        yield
    finally:
        del functions["sdpa"]
