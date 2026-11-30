"""Kimi Delta Attention (arXiv 2510.26692) as a transducer's prediction network: Haas-ja's, read by the
Parakeet backend (modules ``parakeet``, ``fastconformer``) a token at a time.

A layer turns its input into queries, keys and values, each through a depthwise convolution over
the last four inputs, and keeps per head a matrix that maps keys to values: it fades by a factor
per key dimension, the new pair is written into it as a correction of what it answered to that
key before, and the query reads it. So what a clip's network holds is, per layer, the last three
inputs of the convolutions (``past``) and the matrices (``memory``); a token costs the same
whatever came before it. Own code, from the paper and the layout of the checkpoint."""

from __future__ import annotations

from audioanalizer.pipeline.stages import stt_models as M

_EPS = 1e-5  # of the layers' norms


class Network:
    """The network of `weights` (the checkpoint's ``layers``, ``norms`` and ``final_norm``) between
    an embedding of the tokens and a projection into the joint network's input."""

    def __init__(self, weights: dict, embedding, projector):
        torch = M._torch()
        self.embedding, self.projector = embedding, projector
        n = 1 + max(int(k.split(".")[1]) for k in weights if k.startswith("layers."))
        self.layers = [_Layer(torch, {k.removeprefix(f"layers.{i}."): v for k, v in weights.items()
                                      if k.startswith(f"layers.{i}.")}) for i in range(n)]
        self.norms = [(weights[f"norms.{i}.weight"], weights[f"norms.{i}.bias"]) for i in range(n)]
        self.final = weights["final_norm.weight"], weights["final_norm.bias"]

    def zeros(self, rows: int, device):
        """The states before anything is written: (past, memory), layers first, then rows."""
        torch, first = M._torch(), self.layers[0]
        return (torch.zeros(len(self.layers), rows, 3, first.width - 1, first.heads * first.dim, device=device),
                torch.zeros(len(self.layers), rows, first.heads, first.dim, first.dim, device=device))

    def step(self, k, past, memory):
        """What the tokens `k` (one a row) put into the joint network's input, and the states
        after them."""
        torch = M._torch()
        F = torch.nn.functional
        x, pasts, memories = self.embedding(k), [], []
        for layer, norm, p, m in zip(self.layers, self.norms, past, memory, strict=True):
            y, p, m = layer.step(F.layer_norm(x, x.shape[-1:], *norm, _EPS), p, m)
            x = x + y
            pasts.append(p)
            memories.append(m)
        x = F.layer_norm(x, x.shape[-1:], *self.final, _EPS)
        return self.projector(x), torch.stack(pasts), torch.stack(memories)


class _Layer:
    def __init__(self, torch, w: dict):
        self.heads = w["b_proj.weight"].shape[0]
        self.dim = w["q_proj.weight"].shape[0] // self.heads
        # the three projections as one, the three convolutions as one sum over the last inputs
        self.qkv = torch.cat([w[f"{c}_proj.weight"] for c in "qkv"])
        self.conv = torch.stack([w[f"{c}_conv1d.weight"][:, 0].T for c in "qkv"])  # (3, width, channels)
        self.width = self.conv.shape[1]
        self.fade = -w["A_log"].float().exp().view(1, self.heads, 1)
        self.f = w["f_proj.0.weight"], w["f_proj.1.weight"], w["dt_bias"].float().view(1, -1)
        self.b = w["b_proj.weight"], w.get("b_proj.bias")
        self.g = w["g_proj.0.weight"], w["g_proj.1.weight"], w.get("g_proj.1.bias")
        self.norm, self.out = w["o_norm.weight"], w["o_proj.weight"]

    def step(self, x, past, memory):
        torch = M._torch()
        F, heads = torch.nn.functional, (x.shape[0], self.heads, self.dim)
        new = F.linear(x, self.qkv).view(x.shape[0], 3, 1, -1)
        seen = torch.cat([past, new], dim=2)
        q, k, v = F.silu((seen * self.conv).sum(2)).view(x.shape[0], 3, *heads[1:]).unbind(1)
        q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
        rate = F.softplus(F.linear(F.linear(x, self.f[0]), self.f[1]) + self.f[2]).view(heads)
        memory = memory * (self.fade * rate).exp()[:, :, None]
        v = (v - (memory @ k[..., None])[..., 0]) * F.linear(x, *self.b).sigmoid()[..., None]
        memory = memory + v[..., None] * k[:, :, None]
        o = (memory @ (q * self.dim**-0.5)[..., None])[..., 0]
        o = o / (o.square().mean(-1, keepdim=True) + _EPS).sqrt() * self.norm
        o = o * F.linear(F.linear(x, self.g[0]), *self.g[1:]).view(heads).sigmoid()
        return F.linear(o.flatten(1), self.out), seen[:, :, 1:], memory
