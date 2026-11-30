"""Pandemonium: who said what in a whole meeting, in one pass (stage ``speaker_stt``).

BUT-FIT/Pandemonium (CC-BY-4.0 weights, Apache-2.0 code; "Pandemonium: Longform Target-Speaker
Speech Recognition with Cross-Speaker Interactions", submitted to ICASSP 2027) is Parakeet's
FastConformer encoder with a CTC head, run once per diarized speaker over the whole recording:

- each row's frames (80 ms) are told who speaks (silence, the row's speaker alone, others
  alone, both: the STNO mask) by a diagonal affine map per class before every layer (FDDT);
- frames attend to 256 frames on each side and to four learnt tokens that see everything;
- after layers 8, 12, 16 and 20 a frame attends across the speakers' rows, and after 12, 16
  and 20 the mask is re-estimated from what the rows heard, which repairs some of the
  diarization's errors.

Greedy CTC per row gives lower-case words without marks, each with the frame of its first
piece. English only (trained on synthetic mixtures, YODAS2, NOTSOFAR-1 and AMI).

Written from the published inference code and NeMo's Longformer attention (both Apache-2.0);
NeMo is not used. The published checkpoint is a pickle: ``convert`` reads it with an unpickler
that can build tensors only (anything else becomes an inert object) and writes a safetensors
file, which is what is loaded, with the pieces of Parakeet v3's tokenizer (CC-BY-4.0) in its
metadata.

A meeting's rows are 12-26 % speech, and where a row's speaker is far from speaking there is nothing
to write: there its frames are left out (``near``: blocks of ``_BLOCK`` frames with no frame within
``_KEEP`` of its diarized speech). One more row, of a speaker who never speaks, goes through the
network whole, and its frames stand in for what is left out wherever a kept frame looks: in the local
attention and the convolution, for the tokens, and across the speakers, as often as rows are left out
there. A row far from its speaker's speech hears just what that silent row does. With four speakers
who all talk that saves nothing (``_WORTH``), and every frame of every row goes through.

A recording longer than the GPU takes in one pass is cut where nobody speaks (``windows``) into
windows with ``_MARGIN`` frames of the recording around each, whose words are dropped.
"""

from __future__ import annotations

import json
import math
import pickle
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audioanalizer import _fastload
from audioanalizer.pipeline.stages import stt_models as M

REPO = "BUT-FIT/Pandemonium"
CHECKPOINT_URL = (f"https://huggingface.co/{REPO}/resolve/92909594c6e3d47e1a98c261eaaf045b907bb1b1/"
                  "cp_wer%3D0.1597-epoch%3D16.ckpt")
CHECKPOINT_BYTES = 2_834_004_673
CHECKPOINT_SHA256 = "301ce9062571e3c4ae6724e13e0508ac5bf2aad4070d2dca5fbd40a71db43ccf"
TOKENIZER_URL = ("https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/"
                 "541d1f99c6b0c3cd0b11a95167540bb8edefd82b/tokenizer.json")
TOKENIZER_BYTES = 1_159_960
TOKENIZER_SHA256 = "bd321b096832a3f270bd3b2a88823957920f1a5c5ada71114a26ea729d0cbe91"
VOCAB = 8192  # Parakeet v3's pieces
FRAME_SEC = 0.08
_SR = 16000
_HOP = 160
_W = 256  # local attention, frames on each side
_SINKS = 4
_NORMS_FLOAT32 = True
_D, _HEADS, _LAYERS, _KERNEL = 1024, 8, 24, 9
_CROSS, _REFINE = (8, 12, 16, 20), (12, 16, 20)
# Kept frames of all rows (the silent one's too) in one pass: about 19 kB of GPU memory each over the
# weights' 1.4 GB
MAX_CELLS = 80_000
_PART = 24_000  # positions that go through the steps that look at one position only together
# Frames on each side of a row's diarized speech that go through the network for it (None: all), where that
# and the silent row are at most this share of all the rows' frames
_KEEP: int | None = 64
_WORTH = 0.6
_BLOCK = 32  # frames that are kept or left out together
_QUERY = 128  # frames of a row (whole blocks) whose attention is computed together
_QUERIES = 32  # such groups at a time
_MARGIN = 375  # frames (30 s) of the recording on each side of a window, words there dropped
# A word's last piece is read before the word ends: its end moves on by this many seconds, at
# most to the speaker's next word (15,825 words of five AMI meetings: ends 0.100 s off in the
# median without, 0.070 with, from 0.10 early to on time)
_TAIL_SEC = 0.16


# ---------------------------------------------------------------------- checkpoint


class _Stub:
    """Anything in the pickle that is not a tensor."""

    def __init__(self, *_a, **_k):
        pass

    def __setstate__(self, _state):
        pass

    def __call__(self, *_a, **_k):
        return _Stub()

    def append(self, *_a):
        pass

    def extend(self, *_a):
        pass

    def __setitem__(self, _k, _v):
        pass


_SAFE = {
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("collections", "OrderedDict"), ("torch", "Size"), ("torch", "device"),
    ("torch.serialization", "_get_layout"),
}
_DTYPES = ("float32", "bfloat16", "float16", "int64", "bool")


class _TensorsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _SAFE:
            return super().find_class(module, name)
        if module == "torch" and name in _DTYPES:
            return getattr(M._torch(), name)
        return type(name, (_Stub,), {})


_PICKLE = types.SimpleNamespace(
    Unpickler=_TensorsOnly, load=lambda f, **k: _TensorsOnly(f, **k).load(), __name__="tensors_only")


def weights_path(models_dir: Path) -> Path:
    return models_dir / "pandemonium" / "pandemonium.safetensors"


def pieces_of(tokenizer: bytes) -> list[str]:
    """The pieces of Parakeet v3's tokenizer.json by id, the control tokens' ("<|en|>") empty."""
    d = json.loads(tokenizer)
    pieces = [""] * VOCAB
    for text, i in d["model"]["vocab"].items():
        pieces[i] = text
    for added in d["added_tokens"]:
        if added["id"] < VOCAB:
            pieces[added["id"]] = ""
    if len(d["model"]["vocab"]) != VOCAB:
        raise ValueError(f"not Parakeet v3's vocabulary of {VOCAB} pieces")
    return pieces


def convert(checkpoint: Path, tokenizer: bytes, dst: Path) -> None:
    """The published checkpoint (a pickle) as a safetensors file of its tensors, with the pieces
    of `tokenizer` (Parakeet v3's tokenizer.json) in its metadata."""
    torch = M._torch()
    from safetensors.torch import save_file

    d = torch.load(str(checkpoint), map_location="cpu", pickle_module=_PICKLE, weights_only=False)
    state = {k: v for k, v in d["state_dict"].items()
             if k.split(".", 1)[0] in ("preprocessor", "encoder", "decoder")}
    for k, v in state.items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"{checkpoint}: {k} is not a tensor")
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    save_file({k: v.detach().contiguous().clone() for k, v in state.items()}, str(part),
              metadata={"source": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256,
                        "pieces": json.dumps(pieces_of(tokenizer))})
    part.replace(dst)


# ---------------------------------------------------------------------- masks and windows


def activity(spans: list[list[tuple[float, float]]], n_samples: int) -> np.ndarray:
    """(speakers, frames): 1 where the speaker's diarized segments are, rasterized as the
    model's training masks were."""
    n = -(-n_samples // int(_SR * FRAME_SEC))
    act = np.zeros((len(spans), n), dtype=np.float32)
    for row, segs in zip(act, spans, strict=True):
        for a, b in segs:
            row[int(a / FRAME_SEC): int(b / FRAME_SEC)] = 1.0
    return act


def windows(act: np.ndarray, keep: np.ndarray, max_cells: int) -> list[tuple[int, int]]:
    """Frame spans that cover the recording, each with its margins at most `max_cells` kept frames
    of all rows (and of the silent one): cut at the middle of the longest stretch with the fewest
    speakers in the last fifth of each."""
    n = act.shape[1]
    total = np.concatenate([[0], np.cumsum(keep.sum(0) + 1)])
    count = act.sum(0)
    out, lo = [], 0
    while True:
        # the furthest frame up to which the window's margin before and what follows fit
        end = int(np.searchsorted(total, total[max(0, lo - _MARGIN)] + max_cells, side="right")) - 1
        if end >= n:
            break
        size = max(end - _MARGIN - lo, _MARGIN)
        if lo + size >= n:
            break
        a, b = lo + int(0.8 * size), lo + size
        quiet = count[a:b] == count[a:b].min()
        best, start = (0, a), None
        for i in range(a, b + 1):
            if i < b and quiet[i - a]:
                start = i if start is None else start
            elif start is not None:
                best = max(best, (i - start, (start + i) // 2))
                start = None
        cut = best[1]
        out.append((lo, cut))
        lo = cut
    out.append((lo, n))
    return out


def _soft_stno(a, speakers: int | None = None, missing=None):
    """(G, 4, T): silence, target, others, overlap of each row of the activity (G, T) in [0, 1]. The
    rows past the first `speakers` (None: all) are nobody to the others; such a row stands in for
    the speakers left out, `missing` (T,) of them, and is not among its own others."""
    torch = M._torch()
    one = 1.0 - a
    n = a.shape[0] if speakers is None else speakers
    others = [torch.prod(torch.cat([one[:min(i, n)], one[i + 1:n]]), 0) for i in range(a.shape[0])]
    if n < a.shape[0] and missing is not None:
        others[n] = torch.where(missing > 0, (others[n] / one[n].clamp_min(1e-6)).clamp_max(1.0), others[n])
    others = torch.stack(others)
    return torch.stack([one * others, a * others, one * (1 - others), a * (1 - others)], 1)


def near(act: np.ndarray, margin: int | None) -> np.ndarray:
    """(rows, frames): the blocks of ``_BLOCK`` frames with a frame within `margin` frames of one
    where their row is active (None: all)."""
    g, n = act.shape
    if margin is None:
        return np.ones(act.shape, dtype=bool)
    total = np.concatenate([np.zeros((g, 1)), np.cumsum(act > 0, axis=1)], axis=1)
    lo = np.maximum(np.arange(n) - margin, 0)
    hi = np.minimum(np.arange(n) + margin + 1, n)
    return _whole_blocks(total[:, hi] > total[:, lo]).repeat(_BLOCK, axis=1)[:, :n]


def _whole_blocks(keep: np.ndarray) -> np.ndarray:
    """(rows, blocks): the blocks with a kept frame."""
    g, n = keep.shape
    pad = np.zeros((g, -n % _BLOCK), dtype=bool)
    return np.concatenate([keep, pad], axis=1).reshape(g, -1, _BLOCK).any(-1)


@dataclass
class _Packed:
    """Every row's four tokens, then every row's kept blocks, as one sequence of positions. Where a
    row's frame is asked for that is left out, the last row's (the silent one) is meant."""

    frame: object  # (n,): a position's frame
    cell: object  # (n,): row times frames, plus the frame
    real: object  # (m,): the positions that hold a frame
    at: object  # (rows, 4 + frames): where the row's own token or frame is, -1: left out
    asks: object  # (groups, _QUERY): the positions of a group's frames, those the row keeps (0: left out)
    answer: object  # (n - tokens,): where among the groups' frames a position's is
    near: object  # (groups, _QUERY + 2 _W): the positions of the frames around a group's, -1: none
    sinks: object  # (groups, 4): the positions of the tokens of a group's row
    conv: object  # (c,): the positions the convolution goes over, stretch after stretch, -1: none
    conv_out: object  # (n,): where in what it gives a position's output is
    theirs: object  # (rows, n): what a row's tokens see
    rows: list[tuple[slice, slice]]  # each row's positions: its tokens, its frames
    edge: list[bool]  # per _QUERIES groups: whether frames around them are none
    full: bool  # nothing is left out
    n_tokens: int
    n_rows: int
    # (4 + frames,): the logarithm of how many rows the silent one stands in for; None: no such row
    stands: object = None
    speakers: int | None = None  # the rows that are speakers (None: all)


def _pack(keep: np.ndarray, device) -> _Packed:
    torch = M._torch()
    g, t = keep.shape
    blocks = _whole_blocks(keep)
    row, block = np.nonzero(blocks)
    n_tok, first = g * _SINKS, block * _BLOCK
    n = n_tok + len(row) * _BLOCK
    which = np.full(blocks.shape, -1)
    which[row, block] = np.arange(len(row))
    f = np.arange(t)

    def places(w):  # (rows, 4 + frames): where each token and frame is, -1 where no block holds it
        own = w[:, f // _BLOCK]
        there = np.where(own < 0, -1, n_tok + own * _BLOCK + f % _BLOCK)
        return np.concatenate([np.arange(n_tok).reshape(g, _SINKS), there], axis=1)

    at, seen = places(which), places(np.where(which < 0, which[-1:], which))

    def around(where, rows, lo, width):  # the positions of frames lo ... lo + width - 1 (tokens: -4 ... -1)
        c = _SINKS + lo[:, None] + np.arange(width)
        inside = (c >= 0) & (c < _SINKS + t)
        return np.where(inside, where[rows[:, None], np.clip(c, 0, _SINKS + t - 1)], -1)

    # the attention's groups: the stretches of _QUERY frames with a kept block
    size = _QUERY // _BLOCK
    groups = np.concatenate([blocks, np.zeros((g, -blocks.shape[1] % size), dtype=bool)], axis=1)
    groups = groups.reshape(g, -1, size).any(-1)
    of_group, nth = np.nonzero(groups)
    group = np.full(groups.shape, -1)
    group[of_group, nth] = np.arange(len(of_group))
    answer = (group[row, block // size] * _QUERY + block % size * _BLOCK)[:, None] + np.arange(_BLOCK)
    # the convolution's stretches: a row's tokens, and its kept blocks that follow one another
    gap = (_KERNEL - 1) // 2
    new = np.flatnonzero(np.diff(row * (blocks.shape[1] + 1) + block, prepend=-2) != 1)
    stretches = [(r, -_SINKS, _SINKS) for r in range(g)]
    stretches += [(row[i], first[i], (j - i) * _BLOCK) for i, j in zip(new, [*new[1:], len(row)], strict=True)]
    conv = [around(seen, np.array([r]), np.array([lo - gap]), width + 2 * gap)[0] for r, lo, width in stretches]
    widths = np.array([width for _r, _lo, width in stretches])
    starts = np.concatenate([[0], np.cumsum(widths + 2 * gap)[:-1]])
    conv_out = np.concatenate([np.arange(a, a + w) for a, w in zip(starts, widths, strict=True)])
    theirs = np.zeros((g, n), dtype=bool)
    theirs[np.arange(g)[:, None], seen] = True
    ends = n_tok + np.searchsorted(row, np.arange(g + 1)) * _BLOCK
    own = [(slice(r * _SINKS, (r + 1) * _SINKS), slice(int(ends[r]), int(ends[r + 1]))) for r in range(g)]
    near_ = around(seen, of_group, nth * _QUERY - _W, _QUERY + 2 * _W)
    edge = [bool((near_[lo: lo + _QUERIES] < 0).any()) for lo in range(0, len(near_), _QUERIES)]
    frame = (first[:, None] + np.arange(_BLOCK)).ravel()
    real = n_tok + np.flatnonzero(frame < t)
    frame = np.concatenate([np.zeros(n_tok, dtype=np.int64), np.minimum(frame, t - 1)])
    rows = np.concatenate([np.repeat(np.arange(g), _SINKS), np.repeat(row, _BLOCK)])

    def index(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64)).to(device)

    return _Packed(
        index(frame), index(rows * t + frame), index(real), index(at),
        index(np.maximum(around(at, of_group, nth * _QUERY, _QUERY), 0)), index(answer.ravel()),
        index(near_), index(of_group[:, None] * _SINKS + np.arange(_SINKS)), index(np.concatenate(conv)), index(conv_out),
        torch.from_numpy(theirs).to(device), own, edge, bool((at >= 0).all()), n_tok, g)


# ---------------------------------------------------------------------- network


def _net():
    """The network's classes (torch is imported on first use): ``_Net``."""
    torch = M._torch()
    from torch import nn
    from torch.nn import functional as F

    class LayerNorm(nn.LayerNorm):
        def forward(self, x):
            w = self.weight
            return F.layer_norm(x.to(w.dtype), self.normalized_shape, w, self.bias, self.eps).to(x.dtype)

    class FeedForward(nn.Module):
        def __init__(self, d, inner):
            super().__init__()
            self.linear1 = nn.Linear(d, inner, bias=False)
            self.linear2 = nn.Linear(inner, d, bias=False)

        def forward(self, x):
            return self.linear2(F.silu(self.linear1(x), inplace=True))

    class Conv(nn.Module):
        def __init__(self, d, kernel):
            super().__init__()
            self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=False)
            self.depthwise_conv = nn.Conv1d(d, d, kernel, padding=(kernel - 1) // 2, groups=d, bias=False)
            self.batch_norm = nn.BatchNorm1d(d)
            self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=False)

        def forward(self, x, pk):
            x = F.glu(F.linear(x, self.pointwise_conv1.weight[..., 0]), dim=-1)
            x = torch.cat([x, x.new_zeros(1, x.shape[1])])  # at -1: before the tokens, past the last frame
            conv = self.depthwise_conv
            # as an image one frame high, channels last: the states as they lie, and a third of conv1d's time
            x = x[pk.conv][None, None].permute(0, 3, 1, 2)
            x = F.conv2d(x, conv.weight[:, :, None], conv.bias, groups=conv.groups)
            x = x.permute(0, 2, 3, 1)[0, 0][pk.conv_out]
            return F.linear(F.silu(self.batch_norm(x), inplace=True), self.pointwise_conv2.weight[..., 0])

    class Attention(nn.Module):
        """Transformer-XL relative attention over _W frames on each side, plus the row's _SINKS
        tokens, which every frame sees through their own projections and a per-head offset, and
        which see every frame of the row."""

        def __init__(self, d, heads):
            super().__init__()
            self.h, self.dk = heads, d // heads
            for n in ("linear_q", "linear_k", "linear_v", "linear_out", "global_q", "global_k", "global_v"):
                setattr(self, n, nn.Linear(d, d, bias=False))
            self.linear_pos = nn.Linear(d, d, bias=False)
            self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.dk))
            self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.dk))
            self.sink_gate = nn.Parameter(torch.zeros(heads))

        def forward(self, x, pos, pk):
            h, dk, s = self.h, self.dk, math.sqrt(self.dk)
            wide, span = _QUERY + 2 * _W, 2 * _W + 1

            def heads(y):  # (heads, n, dk)
                return y.view(-1, h, dk).transpose(0, 1)

            seen, gl = self._tokens(x, pk)
            q, k, v = heads(self.linear_q(x)), heads(self.linear_k(x)), heads(self.linear_v(x))
            p = heads(self.linear_pos(pos)[0]).transpose(1, 2).contiguous()  # (heads, dk, 2W + 1)
            outs, none = [], x.new_empty(1, 1, 1)
            for lo in range(0, len(pk.near), _QUERIES):
                c = slice(lo, lo + _QUERIES)
                asks, near, b = pk.asks[c].flatten(), pk.near[c], len(pk.near[c])
                qc = q.index_select(1, asks)  # (heads, b * _QUERY, dk)
                kc = k.index_select(1, near.flatten().clamp_min(0)).view(h * b, wide, dk)
                ac = torch.baddbmm(none, (qc + self.pos_bias_u[:, None]).view(h * b, _QUERY, dk), kc.transpose(1, 2),
                                   beta=0, alpha=1 / s)
                bd = torch.baddbmm(none, qc + self.pos_bias_v[:, None], p, beta=0, alpha=1 / s)
                # a query's scores: its row's tokens, then the span around it: of ac's row i, columns i ... i + 2W
                sc = torch.empty(h, b, _QUERY, _SINKS + span, device=x.device)
                sc[..., :_SINKS] = gl[asks].view(b, _QUERY, h, _SINKS).permute(2, 0, 1, 3)
                sc[..., _SINKS:] = ac.as_strided((h * b, _QUERY, span), (ac.stride(0), wide + 1, 1)).view(h, b, _QUERY, -1)
                sc[..., _SINKS:] += bd.view(h, b, _QUERY, span)
                if pk.edge[lo // _QUERIES]:
                    sc[..., _SINKS:].masked_fill_((near < 0).unfold(1, span, 1), float("-inf"))
                pr = torch.softmax(sc, -1).view(h * b, _QUERY, -1)
                full = x.new_zeros(h * b, _QUERY, _SINKS + wide)
                full[..., :_SINKS] = pr[..., :_SINKS]
                full.as_strided((h * b, _QUERY, span), (full.stride(0), _SINKS + wide + 1, 1), _SINKS)[:] = pr[..., _SINKS:]
                vc = v.index_select(1, torch.cat([pk.sinks[c], near.clamp_min(0)], 1).flatten())
                got = torch.bmm(full, vc.view(h * b, -1, dk))
                outs.append(got.view(h, -1, dk).transpose(0, 1).reshape(-1, h * dk))
            return self.linear_out(torch.cat([seen.to(x.dtype), torch.cat(outs)[pk.answer]]))

        def _tokens(self, x, pk):
            """What the tokens take from their rows, (tokens, d), and every position's scores for its
            row's tokens, (n, heads * _SINKS). Every position has a key and a value for the tokens and a
            query for their keys, which need not be made: a score is the product of the state and the
            token's query (key) taken back through the projection. In float32."""
            h, dk, s, nt, n = self.h, self.dk, math.sqrt(self.dk), pk.n_tokens, x.shape[0]
            wq, wk, wv = (m.weight.float().view(h, dk, -1) for m in (self.global_q, self.global_k, self.global_v))
            mine = torch.einsum("hkd,td->thk", wq, x[:nt].float())
            keys = torch.einsum("hkd,td->thk", wk, x[:nt].float())
            ask = torch.einsum("thk,hkd->thd", mine, wk).flatten(0, 1) / s  # (tokens * heads, d)
            key = (torch.einsum("thk,hkd->htd", keys, wq) / s).view(h, -1, _SINKS, x.shape[1])
            sc = torch.full((nt * h, n), float("-inf"), device=x.device)
            gl = torch.empty(n, h * _SINKS, device=x.device)
            gate = self.sink_gate.float().repeat_interleave(_SINKS)
            for r, (tokens, frames) in enumerate(pk.rows):
                for part in (tokens, frames):
                    y = x[part].float()
                    gl[part] = y @ key[:, r].flatten(0, 1).T + gate
                    rows = slice(0, nt) if r == pk.n_rows - 1 and part is frames else tokens  # the last row is everybody's
                    sc[rows.start * h: rows.stop * h, part] = ask[rows.start * h: rows.stop * h] @ y.T
            sc = torch.softmax(sc.masked_fill_(~pk.theirs.repeat_interleave(_SINKS * h, 0), float("-inf")), -1)
            got = torch.zeros(nt * h, x.shape[1], device=x.device)
            for r, (tokens, frames) in enumerate(pk.rows):
                for part in (tokens, frames):
                    rows = slice(0, nt) if r == pk.n_rows - 1 and part is frames else tokens
                    mine = slice(rows.start * h, rows.stop * h)
                    got[mine] += sc[mine, part] @ x[part].float()
            return torch.einsum("thd,hkd->thk", got.view(nt, h, -1), wv).flatten(1), gl

    class Layer(nn.Module):
        def __init__(self, d, heads, kernel):
            super().__init__()
            self.norm_feed_forward1, self.feed_forward1 = LayerNorm(d), FeedForward(d, 4 * d)
            self.norm_self_att, self.self_attn = LayerNorm(d), Attention(d, heads)
            self.norm_conv, self.conv = LayerNorm(d), Conv(d, kernel)
            self.norm_feed_forward2, self.feed_forward2 = LayerNorm(d), FeedForward(d, 4 * d)
            self.norm_out = LayerNorm(d)

        def forward(self, x, pos, pk):
            """In place."""
            for c in x.split(_PART):
                c.add_(self.feed_forward1(self.norm_feed_forward1(c)), alpha=0.5)
            x += self.self_attn(torch.cat([self.norm_self_att(c) for c in x.split(_PART)]), pos, pk)
            x += self.conv(torch.cat([self.norm_conv(c) for c in x.split(_PART)]), pk)
            for c in x.split(_PART):
                c.add_(self.feed_forward2(self.norm_feed_forward2(c)), alpha=0.5)
                c.copy_(self.norm_out(c))

    class Diagonal(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight, self.bias = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))

        def forward(self, x):
            return x * self.weight + self.bias

    class Fddt(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.silence_linear, self.target_linear = Diagonal(d), Diagonal(d)
            self.non_target_linear, self.overlap_linear = Diagonal(d), Diagonal(d)

        def forward(self, h, m):
            """In place: the four classes' maps, weighted by the mask `m` (n, 4)."""
            maps = (self.silence_linear, self.target_linear, self.non_target_linear, self.overlap_linear)
            return h.mul_(m @ torch.stack([c.weight for c in maps])).add_(m @ torch.stack([c.bias for c in maps]))

    class CrossSpeaker(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.norm, self.attn = LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
            self.gate = nn.Parameter(torch.zeros(1))

        def forward(self, x, pk):
            """In place: the rows that keep a frame (or a token) attend to each other, 4096 frames
            at a time, the silent one as often as it stands in for a row."""
            gate, at = torch.tanh(self.gate), self.attn
            h, d = at.num_heads, x.shape[1]
            qkv = torch.cat([F.linear(self.norm(c), at.in_proj_weight, at.in_proj_bias) for c in x.split(_PART)])
            for lo in range(0, pk.at.shape[1], 4096):
                cols = slice(lo, lo + 4096)
                at_ = pk.at[:, cols].T  # (columns, rows)
                here = at_ >= 0
                c, g = at_.shape
                q, k, v = qkv[at_.clamp_min(0)].view(c, g, 3, h, d // h).permute(2, 0, 3, 1, 4)
                mask = None
                if not pk.full:
                    mask = torch.zeros(c, g, device=x.device).masked_fill_(~here, float("-inf"))
                    if pk.stands is not None:
                        mask[:, -1] = pk.stands[cols]
                    mask = mask[:, None, None].to(q.dtype)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)[here]
                x[at_[here]] += gate * at.out_proj(out.reshape(-1, d))

    class Refiner(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.norm, self.activity = LayerNorm(d), nn.Linear(d, 1)
            self.blend_gate = nn.Parameter(torch.zeros(1))

        def forward(self, x, stno, pk):
            """The mask from what the rows heard; a row hears what the silent one does where its
            frame is left out."""
            a = torch.zeros(stno.shape[0] * stno.shape[2], device=x.device)
            for c in pk.real.split(_PART):
                a[pk.cell[c]] = torch.sigmoid(self.activity(self.norm(x[c])).squeeze(-1).float())
            a, missing = a.view(stno.shape[0], -1), None
            if pk.stands is not None:
                a = torch.where(pk.at[:, _SINKS:] >= 0, a, a[-1:])
                missing = pk.stands[_SINKS:].exp()
            b = torch.sigmoid(self.blend_gate.float())
            return (1.0 - b) * stno + b * _soft_stno(a, pk.speakers, missing)

    class PreEncode(nn.Module):
        """NeMo's dw_striding by 8: three 3x3 convolutions of stride 2 (depthwise and pointwise
        after the first)."""

        def __init__(self, d, ch=256, mels=128):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, ch, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(ch, ch, 3, 2, 1, groups=ch), nn.Conv2d(ch, ch, 1), nn.ReLU(),
                nn.Conv2d(ch, ch, 3, 2, 1, groups=ch), nn.Conv2d(ch, ch, 1), nn.ReLU())
            self.out = nn.Linear(ch * (mels // 8), d)

        def forward(self, mel, chunk=8000):
            """mel (T, mels) -> (T', d), `chunk` mel frames at a time with 16 on each side (the
            same numbers as all at once)."""
            t = mel.shape[0]
            outs = []
            for lo in range(0, t, chunk):
                a, b = max(0, lo - 16), min(t, lo + chunk + 16)
                y = self.conv(mel[None, None, a:b])
                y = self.out(y.transpose(1, 2).reshape(1, y.shape[2], -1))[0]
                s = (lo - a) // 8
                outs.append(y[s: s + chunk // 8 if lo + chunk < t else y.shape[0]])
            return torch.cat(outs)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_encode = PreEncode(_D)
            self.layers = nn.ModuleList([Layer(_D, _HEADS, _KERNEL) for _ in range(_LAYERS)])
            self.sink_embeddings = nn.Parameter(torch.zeros(_SINKS, _D))
            self.fddts = nn.ModuleList([Fddt(_D) for _ in range(_LAYERS)])
            self.cross_speaker = nn.ModuleDict({str(i): CrossSpeaker(_D, _HEADS) for i in _CROSS})
            self.mask_refiner = nn.ModuleDict({str(i): Refiner(_D) for i in _REFINE})
            self.pe = None

        def forward(self, mel, act, keep):
            """(positions, d) and their ``_Packed``: `act` (rows, frames) the diarized activity,
            `keep` which of its frames go through the network. A silent row follows them where
            frames are left out, and for a lone speaker (its partner in the published code). The
            states are kept in place."""
            h = self.pre_encode(mel)
            t, g = h.shape[0], act.shape[0]
            n, lone = min(t, act.shape[1]), g == 1
            act = F.pad(act[:, :n], (0, t - n))
            keep = np.pad(keep[:, :n], ((0, 0), (0, t - n)), mode="edge")
            keep = _whole_blocks(keep).repeat(_BLOCK, axis=1)[:, :t]
            stands = missing = None
            if lone or not keep.all():
                act = F.pad(act, (0, 0, 0, 1))
                missing = (~keep).sum(0)
                with np.errstate(divide="ignore"):  # none: -inf
                    stands = np.log(np.concatenate([np.full(_SINKS, float(lone)), missing + lone]))
                stands = torch.from_numpy(stands.astype(np.float32)).to(h.device)
                missing = torch.from_numpy(missing).to(h.device)
                keep = np.concatenate([keep, np.ones((1, t), dtype=bool)])
            pk = _pack(keep, h.device)
            pk.stands, pk.speakers = stands, g + lone
            x = h[pk.frame]
            x[:pk.n_tokens] = self.sink_embeddings.to(h.dtype).repeat(pk.n_rows, 1)
            stno = _soft_stno(act, pk.speakers, missing)
            m = self._masks(stno, pk, h.dtype)
            pos = self.pe.to(h.dtype)
            del h
            for i, layer in enumerate(self.layers):
                for c, mc in zip(x[pk.n_tokens:].split(_PART), m[pk.n_tokens:].split(_PART), strict=True):
                    self.fddts[i](c, mc)
                layer(x, pos, pk)
                if str(i) in self.cross_speaker:
                    self.cross_speaker[str(i)](x, pk)
                if str(i) in self.mask_refiner:
                    stno = self.mask_refiner[str(i)](x, stno, pk)
                    m = self._masks(stno, pk, x.dtype)
            return x, pk

        @staticmethod
        def _masks(stno, pk, dtype):
            """(positions, 4): the mask of each position's frame in its row."""
            return stno.transpose(1, 2).reshape(-1, 4)[pk.cell].to(dtype)

    class Head(nn.Module):
        """The transducer's joint read without its prediction network (a constant): CTC."""

        def __init__(self, hidden=640, extra=5):
            super().__init__()
            self.pred, self.enc = nn.Linear(hidden, hidden), nn.Linear(_D, hidden)
            self.joint_net = nn.Sequential(nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, VOCAB + 1 + extra))

        def forward(self, x):
            return self.joint_net(self.enc(x) + self.pred.bias)[..., : VOCAB + 1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.decoder = Encoder(), Head()

    return Net


def _keeps_float32(key: str) -> bool:
    """The layer norms' weights stay float32, as their arithmetic does (autocast's choice, under
    which the model is published)."""
    return _NORMS_FLOAT32 and ".norm" in key and not key.startswith("encoder.pre_encode")


def _positions(device):
    """(1, 2W + 1, d): sinusoids of the relative positions W ... -W."""
    torch = M._torch()
    pos = torch.arange(_W, -_W - 1, -1, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, _D, 2, dtype=torch.float32) * -(math.log(10000.0) / _D))
    pe = torch.zeros(2 * _W + 1, _D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe[None].to(device)


# ---------------------------------------------------------------------- wrapper


class Pandemonium:
    def __init__(self, net, filters, window, pieces: list[str], device: str):
        self.net, self.device, self.pieces = net, device, pieces
        self._filters, self._window = filters, window

    @classmethod
    def load(cls, path: Path, *, device: str) -> Pandemonium:
        torch, dtype = M._runtime(device)
        from safetensors import safe_open

        if not path.is_file():
            raise FileNotFoundError(f"{path} (scripts/download_models.py makes it)")

        def made(k: str, v):
            own = k.startswith("preprocessor.") or _keeps_float32(k)
            return v if own or not v.is_floating_point() else v.to(dtype)

        with safe_open(str(path), framework="pt", device="cpu") as f:
            pieces = json.loads((f.metadata() or {}).get("pieces", "[]"))
        if len(pieces) != VOCAB:
            raise ValueError(f"{path}: no pieces in its metadata (``pandemonium.convert``)")
        state = _fastload.read_file(str(path), device, made)
        if state is None:
            with safe_open(str(path), framework="pt", device=device) as f:
                state = {k: made(k, f.get_tensor(k)) for k in f.keys()}  # noqa: SIM118 - not a dict
        filters = state.pop("preprocessor.featurizer.fb")
        window = state.pop("preprocessor.featurizer.window")
        with torch.device("meta"):
            net = _net()()
        net.load_state_dict(state, strict=True, assign=True)
        net.eval()
        net.encoder.pe = _positions(device)
        return cls(net, filters.reshape(filters.shape[-2:]), window, pieces, device)

    def transcribe(self, audio: np.ndarray, spans: list[list[tuple[float, float]]],
                   ) -> list[list[M.WhisperWord]]:
        """Per speaker (`spans`: its diarized segments), its words in order, timed from the start
        of `audio` (16 kHz)."""
        torch = M._torch()
        out: list[list[M.WhisperWord]] = [[] for _ in spans]
        act = activity(spans, len(audio))
        keep = near(act, _KEEP)
        if keep.sum() + act.shape[1] > _WORTH * keep.size:
            keep[:] = True
        with torch.inference_mode():
            mel = self._mel(audio)
            cells = MAX_CELLS
            todo = windows(act, keep, cells)[::-1]
            while todo:
                lo, hi = todo.pop()
                # windows differ in length: blocks one leaves in the allocator do not fit the next,
                # and past the GPU's memory Windows pages to the host's (opt-pan-mod, 2026-11-24:
                # an hour of seven speakers 244 s in place of 58)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    rows = self._window_rows(mel, act, keep, lo, hi)
                except torch.cuda.OutOfMemoryError:
                    rows = None
                if rows is None:  # out of the except block: its traceback held the tensors
                    cells = min(cells, int(keep[:, max(0, lo - _MARGIN): hi + _MARGIN].sum())) // 2
                    if hi - lo < 4 * _MARGIN:
                        raise MemoryError("Pandemonium: no GPU memory for a short window")
                    parts = windows(act[:, lo:hi], keep[:, lo:hi], cells)
                    if len(parts) < 2:
                        parts = [(0, (hi - lo) // 2), ((hi - lo) // 2, hi - lo)]
                    todo.extend((lo + a, lo + b) for a, b in reversed(parts))
                    continue
                for k, first, ids, probs in rows:
                    out[k].extend(self._words(ids, probs, first, lo, hi))
        for words in out:
            extend_ends(words)
        return out

    def _window_rows(self, mel, act: np.ndarray, keep: np.ndarray, lo: int, hi: int):
        """Per speaker heard in frames [lo, hi) and the margins around them: (its row in `act`,
        the first of those frames, the best piece of each, its probability)."""
        torch = M._torch()
        a, b = max(0, lo - _MARGIN) // _BLOCK * _BLOCK, min(act.shape[1], hi + _MARGIN)
        ks = [k for k in range(act.shape[0]) if act[k, a:b].any()]
        if not ks:
            return []
        dtype = self.net.decoder.enc.weight.dtype
        x, pk = self.net.encoder(mel[8 * a: 8 * b].to(dtype), torch.from_numpy(act[ks, a:b]).to(self.device),
                                 keep[ks, a:b])
        out = []
        for i, k in enumerate(ks):
            mine = pk.at[i, _SINKS: _SINKS + b - a]  # the last window's mel may make a frame more
            frames = torch.nonzero(mine >= 0).flatten()
            best = [self.net.decoder(x[c]).float().softmax(-1).max(-1) for c in mine[frames].split(4096)]
            probs, ids = np.ones(b - a, dtype=np.float32), np.full(b - a, VOCAB)
            if best:
                frames = frames.cpu().numpy()
                probs[frames] = torch.cat([p for p, _ids in best]).cpu().numpy()
                ids[frames] = torch.cat([ids for _p, ids in best]).cpu().numpy()
            out.append((k, a, ids, probs))
        return out

    def _mel(self, audio: np.ndarray):
        """(frames, mels) log-mel of the whole recording, each mel normalised over it, as NeMo's
        AudioToMelSpectrogramPreprocessor."""
        torch = M._torch()
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(self.device)
        n = len(x) // _HOP
        x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
        x = torch.nn.functional.pad(x, (256, 256))
        win = torch.nn.functional.pad(self._window, (56, 56))
        outs = []
        for lo in range(0, n, 6000):
            hi = min(n, lo + 6000)
            frames = x[lo * _HOP: (hi - 1) * _HOP + 512].unfold(0, 512, _HOP) * win
            power = torch.view_as_real(torch.fft.rfft(frames)).pow(2).sum(-1)
            outs.append(torch.log(power @ self._filters.T + 2**-24))
        m = torch.cat(outs)
        mean = m.mean(0)
        std = ((m - mean) ** 2).sum(0).div(max(1, len(m) - 1)).sqrt()
        return (m - mean) / (std + 1e-5)

    def _words(self, ids: np.ndarray, probs: np.ndarray, first: int, lo: int, hi: int,
               ) -> list[M.WhisperWord]:
        """A row's greedy CTC words (`ids` from frame `first` on) whose first piece is in frames
        [lo, hi)."""
        words: list[list] = []  # text, first frame, last frame, log-probabilities
        prev = VOCAB  # the blank
        for i, k in enumerate(ids.tolist(), first):
            if k not in (VOCAB, prev) and (piece := self.pieces[k]):
                lp = math.log(max(float(probs[i - first]), 1e-9))
                if piece.startswith("▁") or not words:
                    words.append([piece.replace("▁", ""), i, i, [lp]])
                else:
                    words[-1][0] += piece.replace("▁", "")
                    words[-1][2] = i
                    words[-1][3].append(lp)
            prev = k
        return [
            M.WhisperWord(text=" " + text, start=at * FRAME_SEC, end=(last + 1) * FRAME_SEC,
                          probability=math.exp(sum(lps) / len(lps)))
            for text, at, last, lps in words if text and lo <= at < hi]


def extend_ends(words: list[M.WhisperWord]) -> None:
    """A word's last piece comes before it ends (_TAIL_SEC): its end moves on, at most to the
    next word's start, in place."""
    starts = [w.start for w in words[1:]] + [math.inf]
    for w, nxt in zip(words, starts, strict=False):
        w.end = max(w.end, min(w.end + _TAIL_SEC, nxt))
