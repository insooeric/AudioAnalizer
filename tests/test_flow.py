"""Module ``flow``: many texts of a small speech LLM, each where it has come to."""

import types
import weakref

import numpy as np
import pytest

from audioanalizer.pipeline.stages import flow as F
from audioanalizer.pipeline.stages import stt_models as M

END = 9


class _Tensor:
    """What ``decode`` asks of a tensor."""

    def __init__(self, values):
        self.values = np.asarray(values)

    def tolist(self):
        return self.values.tolist()

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Mask:
    def __init__(self, n):
        self.shape = (1, n)


class _Greedy:
    """Texts by their prompts: ``texts[n]`` is what is written after a prompt of `n` positions."""

    TOP, ALIGN = 0, 4
    eos = (END,)

    def __init__(self, texts, rows=99, top=0):
        self.texts, self._rows, self.TOP = texts, rows, top
        self.joined, self.steps, self.live, self.most = [], [], [], 20

    def _row_cap(self, length):
        return self._rows

    def _aligned(self, need):
        return -(-need // self.ALIGN) * self.ALIGN

    def _joinable(self, lengths, most):
        return min(most, len(lengths))

    def join(self, prompts):
        return {"n": [p["n"] for p, _ in prompts]}, None

    def _prefill(self, generate, inputs, mask, scores):
        ns = inputs["n"]
        self.joined.append(ns)
        if self.TOP:
            scores.best.append((_Tensor([[-0.1, -2.0]] * len(ns)), _Tensor([[self.texts[n][0], 50] for n in ns])))
        return _Tensor([self.texts[n][0] for n in ns]), _Tensor([-0.5] * len(ns)), [(n, 1) for n in ns]

    def _flowing(self, _torch, rows, length):
        outer = self

        class Step:
            top = 3  # more than is asked for

            def __init__(self):
                self.rows, self.length, self.at = rows, length, [None] * rows

            def load(self, row, cache, n, k, token):
                asked, wrote = cache[k]
                assert n == asked + wrote - 1 and self.at[row] is None and token == outer.texts[asked][wrote - 1]
                self.at[row] = [asked, wrote]

            def kept(self, row, n):
                asked, wrote = self.at[row]
                assert n == asked + wrote - 1 == self.length
                self.at[row] = None
                return [(asked, wrote)]

            def run(self, places):
                assert places <= self.length
                out = np.full((self.rows, 2 + 2 * self.top), np.nan, dtype=np.float32)
                outer.live.append(sum(a is not None for a in self.at))
                for r, a in enumerate(self.at):
                    if a is None:
                        continue
                    n, k = a
                    assert n + k <= places
                    text = outer.texts[n]
                    token = text[k]
                    out[r] = [token, -0.1 * k, -0.1, -2.0, -3.0, token, 60, 61]
                    a[1] += 1
                    if token == END or a[1] >= outer.most:
                        self.at[r] = None
                return out

        step = Step()
        self.steps.append((rows, length))
        return step


def _decode(greedy, ns, most=20, together=3):
    prompts = [({"n": n}, _Mask(n)) for n in ns]
    return F.decode(greedy, None, None, greedy.join, prompts, max_new_tokens=most, together=together)


def test_a_text_that_ends_makes_room_for_the_next_one():
    texts = {8: [1, 2, 3, END], 7: [4, END], 6: [END], 5: [1, 1, 1, 1, END], 4: [2, END], 3: [7, 8, END]}
    greedy = _Greedy(texts, rows=2)
    got = _decode(greedy, [3, 4, 5, 6, 7, 8])
    assert [ids for ids, _lp in got] == [texts[n] for n in (3, 4, 5, 6, 7, 8)]
    assert greedy.joined == [[8, 7, 6], [5, 4, 3]]  # the longest first, `together` at a time
    assert greedy.steps == [(2, 28)]  # 8 and the 20 a text may have
    # the tokens after the first: 3 + 1 + 4 + 1 + 2, two a step but for the last one
    assert greedy.live == [2, 2, 2, 2, 2, 1]
    assert got[0][1] == pytest.approx(np.mean([-0.5, -0.1, -0.2]))
    assert got[3][1] == pytest.approx(-0.5)  # ended by its first token


def test_a_text_has_as_many_tokens_as_it_may():
    assert F.room(80, 448) == 104 and F.room(8, 20) == 20
    got = _decode(_Greedy({8: [1] * 40, 4: [2, 2, END]}), [8, 4], most=20)
    assert got[0][0] == [1] * 20 and got[1][0] == [2, 2, END]


@pytest.mark.parametrize("top", [0, 2])
def test_a_text_that_needs_more_places_goes_on_afterwards(monkeypatch, top):
    monkeypatch.setattr(F, "room", lambda n, most: min(most, 5))
    texts = {8: list(range(10, 40)), 7: [*range(20, 35), END], 4: [*range(40, 48), END], 3: [*range(60, 72), END]}
    greedy = _Greedy(texts, rows=2, top=top)
    got = _decode(greedy, [3, 4, 7, 8])
    assert [r[0] for r in got] == [texts[3], texts[4], texts[7], texts[8][:20]]
    # places for five tokens after the longest prompt; then for all that the longer ones may have
    assert greedy.steps == [(2, 13), (2, 8 + 20 - 1)]
    assert greedy.joined == [[8, 7, 4], [3]]  # nothing is read twice
    for n, r in zip((3, 4, 7, 8), got, strict=True):
        lps = [-0.5, *(-0.1 * k for k in range(1, len(r[0])))]
        assert r[1] == pytest.approx(np.mean(lps))
        if top:
            assert r[2].shape == r[3].shape == (len(r[0]), 2) and r[3][:, 0].tolist() == texts[n][: len(r[0])]


def test_the_likeliest_tokens_of_every_place_come_with_it():
    greedy = _Greedy({8: [1, 2, END], 4: [END]}, top=2)
    got = _decode(greedy, [8, 4])
    ids, _lp, lps, best = got[0]
    assert ids == [1, 2, END]
    assert best.tolist() == [[1, 50], [2, 60], [END, 60]] and best.dtype == np.int64
    assert lps == pytest.approx(np.array([[-0.1, -2.0]] * 3))
    assert got[1][3].tolist() == [[END, 50]]


def test_the_texts_of_short_prompts_have_a_step_of_their_own_where_it_has_twice_the_rows(monkeypatch):
    monkeypatch.setattr(F, "ROWS", 8)
    cap = {100: 2, 60: 3, 40: 4, 20: 40}.get
    assert F.groups([20, 100, 60, 100, 100], cap) == [(2, 100, [1, 3, 4, 2, 0])]  # one short text: no step for it
    assert F.groups([100, 100, *[40] * 5], cap) == [(2, 100, [0, 1]), (4, 40, [2, 3, 4, 5, 6])]
    assert F.groups([100, *[40] * 5], cap) == [(2, 100, [0, 1]), (4, 40, [2, 3, 4, 5])]
    assert F.groups([20, 20], cap) == [(2, 20, [0, 1])]  # no more rows than texts


def test_decode_rows_writes_the_texts_by_flow(monkeypatch):
    asked = []
    greedy = M._GraphGreedy(types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None), eos={END},
                            pad_id=0, remap=None)
    prompts = [({}, _Mask(n)) for n in (5, 7, 6)]
    monkeypatch.setattr(M, "_torch", lambda: None)
    monkeypatch.setattr(F, "decode", lambda g, *a, **kw: asked.append(kw) or [([1, END], -0.1), ([4, END], -0.1), ([2, END], -0.2)])
    monkeypatch.setattr(greedy, "_decode_group", lambda generate, some, **kw: [([3, END], -0.3) for _ in some])
    monkeypatch.setattr(greedy, "next_group", lambda lengths, most: 1)
    kw = {"max_new_tokens": 9, "join": object(), "together": 4}
    assert [r[0] for r in greedy.decode_rows(None, prompts, **kw)] == [[3, END]] * 3 and not asked
    greedy.FLOW = True
    assert [r[0] for r in greedy.decode_rows(None, prompts, longest_first=True, **kw)] == [[1, END], [4, END], [2, END]]
    assert asked == [{"max_new_tokens": 9, "together": 4}]
    greedy.decode_rows(None, prompts[:1], **kw)
    greedy.decode_rows(None, prompts, max_new_tokens=9)
    assert len(asked) == 1  # one prompt, or none to be joined: as before
    assert [greedy.flows(*x) for x in ((2, 9), (1, 9), (2, 1))] == [True, False, False]


def test_the_flow_writes_what_the_rows_of_one_step_write():
    """A tiny random Qwen3 language model (float64): the texts, their log-probabilities and the likeliest
    tokens of ``decode_rows``, with rows that begin and end each on its own, and in every window."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a GPU")
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, max_position_embeddings=2048)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = transformers.Qwen3ForCausalLM(cfg).to("cuda", torch.float64).eval()
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm.model), lm_head=lm.lm_head)
    gen = torch.Generator().manual_seed(1)
    ids = [torch.randint(2, 64, (1, n), generator=gen).cuda() for n in (40, 9, 33, 14, 21, 9, 60, 5, 28, 17)]
    masks = [torch.ones_like(i) for i in ids]
    prompts = [({"input_ids": i, "attention_mask": m, "eos_token_id": 3, "pad_token_id": 0}, m) for i, m in zip(ids, masks, strict=True)]

    def join(some):
        n = max(m.shape[-1] for _i, m in some)
        i = torch.cat([torch.nn.functional.pad(x["input_ids"], (n - x["input_ids"].shape[-1], 0)) for x, _m in some])
        m = torch.cat([torch.nn.functional.pad(x, (n - x.shape[-1], 0)) for _x, x in some])
        return {"input_ids": i, "attention_mask": m, "eos_token_id": 3, "pad_token_id": 0}, m

    got = {}
    for on in (False, True):
        greedy = M._GraphGreedy(shim, eos={3}, pad_id=0, remap=None)
        greedy.FLOW, greedy.TOP = on, 4
        if on:
            greedy.ROW_BUDGET = 3 * 192 * greedy._position_bytes()  # five rows of the longest texts' places
        with torch.inference_mode():
            got[on] = greedy.decode_rows(lm.generate, prompts, max_new_tokens=60, join=join, together=3)
        if on:
            step = greedy._flow
            assert step.rows == 5 and step.length == 128 and step.windows == [64, 128]
            assert sorted(step._graphs) == [64, 128] and not greedy.steps
            # what is longer than its places goes on afterwards, with the same text
            with pytest.MonkeyPatch.context() as mp, torch.inference_mode():
                mp.setattr(F, "room", lambda n, most: min(most, 12))
                greedy._flow = None
                again = greedy.decode_rows(lm.generate, prompts, max_new_tokens=60, join=join, together=3)
            for a, b in zip(got[True], again, strict=True):
                assert a[0] == b[0] and a[1] == pytest.approx(b[1], abs=1e-6) and np.array_equal(a[3], b[3])
            assert not greedy.steps and greedy._flow.length > 60 + 12
            gone = weakref.ref(step)
            del step
            assert gone() is None  # at once, its graphs with it
    for a, b in zip(got[False], got[True], strict=True):
        assert a[0] == b[0] and a[1] == pytest.approx(b[1], abs=1e-6)
        assert np.array_equal(a[3], b[3]) and a[2] == pytest.approx(b[2], abs=1e-5)
    assert len({len(r[0]) for r in got[True]}) > 1 or all(len(r[0]) == 60 for r in got[True])
