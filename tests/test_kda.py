"""Kimi Delta Attention as a prediction network (``pipeline.stages.kda``): a token at a time against the
formulas written out over a whole sequence, and inside the Parakeet backend's loop."""

from __future__ import annotations

import math
import types

import pytest

from audioanalizer.pipeline.stages import kda
from audioanalizer.pipeline.stages import parakeet as P

HEADS, DIM, WIDTH = 2, 3, 8


def weights(torch, seed=3):
    torch.manual_seed(seed)
    w = {}
    for i in range(2):
        at, inner = f"layers.{i}.", HEADS * DIM
        for c in "qkv":
            w[f"{at}{c}_proj.weight"] = torch.randn(inner, WIDTH)
            w[f"{at}{c}_conv1d.weight"] = torch.randn(inner, 1, 4)
        w |= {f"{at}A_log": torch.randn(HEADS), f"{at}dt_bias": torch.randn(inner), f"{at}b_proj.weight": torch.randn(HEADS, WIDTH),
              f"{at}f_proj.0.weight": torch.randn(DIM, WIDTH), f"{at}f_proj.1.weight": torch.randn(inner, DIM),
              f"{at}g_proj.0.weight": torch.randn(DIM, WIDTH), f"{at}g_proj.1.weight": torch.randn(inner, DIM),
              f"{at}g_proj.1.bias": torch.randn(inner), f"{at}o_norm.weight": torch.rand(DIM) + 0.5,
              f"{at}o_proj.weight": torch.randn(WIDTH, inner), f"norms.{i}.weight": torch.rand(WIDTH) + 0.5,
              f"norms.{i}.bias": torch.randn(WIDTH)}
    return w | {"final_norm.weight": torch.rand(WIDTH) + 0.5, "final_norm.bias": torch.randn(WIDTH)}


def _norm(x, weight, bias):
    mean = x.mean()
    return (x - mean) / math.sqrt(float(((x - mean) ** 2).mean()) + 1e-5) * weight + bias


def _layer(torch, w, xs):
    """What a layer makes of the inputs `xs` (steps, width), one head and key at a time."""
    out = []
    seqs = []
    for c in "qkv":
        seq = torch.stack([w[f"{c}_proj.weight"] @ x for x in xs])
        seq = torch.nn.functional.conv1d(torch.nn.functional.pad(seq.T[None], (3, 0)), w[f"{c}_conv1d.weight"],
                                         groups=HEADS * DIM)[0].T
        seqs.append(seq * seq.sigmoid())
    state = [[[0.0] * DIM for _ in range(DIM)] for _ in range(HEADS)]  # [head][value][key]
    for t, x in enumerate(xs):
        rate = w["f_proj.1.weight"] @ (w["f_proj.0.weight"] @ x) + w["dt_bias"]
        gate = (w["g_proj.1.weight"] @ (w["g_proj.0.weight"] @ x) + w["g_proj.1.bias"]).sigmoid()
        wrote = (w["b_proj.weight"] @ x).sigmoid()
        answer = []
        for h in range(HEADS):
            q, k, v = (s[t][h * DIM: (h + 1) * DIM].tolist() for s in seqs)
            q = [a / math.sqrt(sum(b * b for b in q) + 1e-6) / math.sqrt(DIM) for a in q]
            k = [a / math.sqrt(sum(b * b for b in k) + 1e-6) for a in k]
            for c in range(DIM):
                fade = math.exp(-math.exp(float(w["A_log"][h])) * math.log1p(math.exp(float(rate[h * DIM + c]))))
                for r in range(DIM):
                    state[h][r][c] *= fade
            v = [(v[r] - sum(state[h][r][c] * k[c] for c in range(DIM))) * float(wrote[h]) for r in range(DIM)]
            for r in range(DIM):
                for c in range(DIM):
                    state[h][r][c] += v[r] * k[c]
            o = [sum(state[h][r][c] * q[c] for c in range(DIM)) for r in range(DIM)]
            rms = math.sqrt(sum(a * a for a in o) / DIM + 1e-5)
            answer += [a / rms * float(w["o_norm.weight"][r]) for r, a in enumerate(o)]
        out.append(w["o_proj.weight"] @ (torch.tensor(answer) * gate))
    return torch.stack(out)


def test_a_token_at_a_time_is_the_whole_sequence():
    torch = pytest.importorskip("torch")
    w = weights(torch)
    emb, proj = torch.nn.Embedding(9, WIDTH), torch.nn.Linear(WIDTH, 5)
    net = kda.Network(w, emb, proj)
    tokens = torch.tensor([[3, 1, 4, 1, 5, 2], [8, 0, 0, 7, 6, 2]])
    with torch.inference_mode():
        past, memory = net.zeros(2, "cpu")
        got = []
        for t in range(tokens.shape[1]):
            g, past, memory = net.step(tokens[:, t], past, memory)
            got.append(g)
        for row in range(2):
            xs = list(emb(tokens[row]))
            for i in range(2):
                own = {k.removeprefix(f"layers.{i}."): v for k, v in w.items() if k.startswith(f"layers.{i}.")}
                ys = _layer(torch, own, [_norm(x, w[f"norms.{i}.weight"], w[f"norms.{i}.bias"]) for x in xs])
                xs = [x + y for x, y in zip(xs, ys, strict=True)]
            want = proj(torch.stack([_norm(x, w["final_norm.weight"], w["final_norm.bias"]) for x in xs]))
            assert torch.allclose(torch.stack(got, 1)[row], want, atol=1e-4)


def parakeet(torch, device="cpu"):
    """A Parakeet of random parts with such a network."""
    vocab, width, durations = 12, 16, [0, 1, 2, 3, 4]
    m = object.__new__(P.Parakeet)
    m._loops, m._cells, m._graphs = {}, None, False
    torch.manual_seed(5)
    emb, proj = torch.nn.Embedding(vocab, WIDTH).to(device), torch.nn.Linear(WIDTH, width).to(device)
    head = torch.nn.Linear(width, vocab + len(durations)).to(device)
    with torch.no_grad():
        head.weight.mul_(4)
        proj.weight.mul_(4)
    m._net = kda.Network({k: v.to(device) for k, v in weights(torch).items()}, emb, proj)
    m.model = types.SimpleNamespace(decoder=types.SimpleNamespace(lstm=None),
                                    joint=types.SimpleNamespace(activation=torch.relu, head=head))
    m._blank, m._vocab, m._durations = vocab - 1, vocab, torch.tensor(durations, device=device)
    return m


def _written(steps, rows):
    return [[(int(k), int(f), int(d)) for k, f, d in zip(*(s[:, i] for s in steps[:3]), strict=True) if k >= 0] for i in range(rows)]


def test_a_row_reads_the_same_alone():
    torch = pytest.importorskip("torch")
    m = parakeet(torch)
    h, lens = 2 * torch.randn(5, 60, 16), torch.tensor([60, 13, 44, 1, 29])
    with torch.inference_mode():
        together = _written(m._greedy(h, lens), 5)
        alone = [_written(m._greedy(h[i: i + 1, : lens[i]], lens[i: i + 1]), 1)[0] for i in range(5)]
    assert together == alone and len({k for row in together for k, *_ in row}) > 3


def test_the_captured_loop_writes_the_same():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    m = parakeet(torch, "cuda")
    with torch.inference_mode():
        batches = [(2 * torch.randn(b, n, 16, device="cuda"), torch.randint(1, n + 1, (b,), device="cuda")) for b, n in ((8, 200), (3, 40), (20, 150))]
        plain = [m._greedy(h, lens) for h, lens in batches]
        m._graphs = True
        for (h, lens), want in zip(batches, plain, strict=True):
            assert _written(m._greedy(h, lens), len(lens)) == _written(want, len(lens))
    assert sorted(m._loops) == [8, 32]
