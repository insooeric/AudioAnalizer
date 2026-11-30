"""pipeline.stages.drafts: a speech LLM's tokens checked against a smaller one's, many a pass."""

from __future__ import annotations

import types

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.stages import ctc
from audioanalizer.pipeline.stages import drafts as D
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.stt import Chunk, Route, Stt

END = 0


def _at(text, draft):
    follow = D.Draft(draft)
    for t in text:
        follow.add(t)
    return follow.ahead(3)


@pytest.mark.parametrize(("text", "draft", "ahead"), [
    ([], [1, 2, 3, 4], [1, 2, 3]),
    ([1, 2], [1, 2, 3, 4, 5], [3, 4, 5]),
    ([1, 9], [1, 2, 3, 4, 5], [3, 4, 5]),  # another token in its place
    ([1, 9, 3], [1, 2, 3, 4, 5], [4, 5]),
    ([1, 3], [1, 2, 3, 4, 5], [4, 5]),  # one of the draft's left out: found again at once
    ([1, 8, 2], [1, 2, 3, 4, 5], [3, 4, 5]),  # one more than the draft
    ([1, 2, 3], [1, 2, 3], []),
    ([7, 8], [], []),
    ([2, 2, 2], [2, 2, 2, 2, 5], [2, 5]),
])
def test_the_draft_is_followed_where_the_text_has_come_to(text, draft, ahead):
    assert _at(text, draft) == ahead


def _says(text, n, tokens, at):
    """The answer to `tokens`, the first at place `at`, of a model that writes `text` after `n` positions."""
    i = at - n  # the text's token the pass begins with
    assert len(tokens) <= D.WIDTH
    if i >= len(text):  # a draft's token stood where it ended: it ends after that
        return [END] * len(tokens), [-0.1] * len(tokens), [-9.0] * len(tokens)
    assert tokens[0] == text[i]
    out, right = [], True
    for k, t in enumerate(tokens):
        right = right and i + k < len(text) and t == text[i + k]
        out.append(text[i + k + 1] if right and i + k + 1 < len(text) else 63)
    return out, [-0.1 * t for t in out], [-9.0] * len(out)


class Writer:
    """The pass of a model that writes `text` in its first row whatever it is given, one token at a time."""

    rows = 3

    def __init__(self, text, n):
        self.text, self.n, self.passes, self.widths = [*text, END], n, 0, []

    def run(self, _torch, tokens, at, drafted):
        self.passes += 1
        self.widths.append(len(tokens[0]))
        assert len(tokens) == len(at) == 3 and tokens[1:] == drafted[1:] == [[], []]
        assert drafted[0][: D.WIDTH - 1] == tokens[0][1:] and len(drafted[0]) <= D.WIDTH
        return [_says(self.text, self.n, tokens[0], at[0]), ([], [], []), ([], [], [])]


def _write(text, draft, most=200):
    step = Writer(text, 30)
    got = D.write(step, None, D.Text(step.text[0], -0.1 * step.text[0], draft, 30, ends={END}, room=most))
    assert got.lps == pytest.approx([-0.1 * t for t in got.ids]) and got.done
    assert got.ended == (got.ids[-1] == END)
    return got.ids, step


def test_the_text_is_the_models_own_whatever_the_draft_says():
    rng = np.random.default_rng(0)
    for n in (1, 2, 15, 16, 17, 40, 90):
        text = rng.integers(1, 50, n).tolist()
        noisy = [int(rng.integers(1, 50)) if rng.random() < 0.15 else t for t in text if rng.random() > 0.05]
        for draft in ([], text, [*text, END], noisy, noisy[::-1], text[3:], [5, *text, 6, 7, 8]):
            got, step = _write(text, draft)
            assert got == [*text, END]
            assert step.passes <= n
        assert _write(text, [*text, END])[1].passes <= 1 + n // D.WIDTH  # a right draft
        assert _write(text, [])[1].widths == [1] * n  # none: a token at a time


def test_it_ends_at_the_cap_and_where_the_first_token_is_the_end():
    text = list(range(1, 60))
    assert _write(text, text, most=20)[0] == text[:20]
    assert _write(text, text, most=1)[0] == text[:1]
    assert _write([], [])[0] == [END] and _write([], [])[1].passes == 0
    # a draft that goes on past the model's end
    assert _write([3, 4], [3, 4, END, 9, 9])[0] == [3, 4, END]


class Doubter:
    """The pass of a model that writes `text`, at -0.5 a token, and gives the token of `nearly` at a place (the text's)
    its log-probability there, all others -9."""

    rows = 1

    def __init__(self, text, n, nearly):
        self.text, self.n, self.nearly, self.passes = [*text, END], n, nearly, 0

    def run(self, _torch, tokens, at, drafted):
        self.passes += 1
        i = at[0] - self.n + 1  # the place of the first answer
        ids = [self.text[i + k] if i + k < len(self.text) else END for k in range(len(tokens[0]))]
        theirs = [-0.5 if k < len(ids) and t == ids[k] else self.nearly.get((i + k, t), -9.0) for k, t in enumerate(drafted[0])]
        return [(ids, [-0.5] * len(ids), [*theirs, *[-7.0] * D.WIDTH][: len(ids)])]


@pytest.mark.parametrize(("says", "want"), [
    (None, [1, 2, 3, 4, 5, 6, 7, 8, END]),
    ({}, [1, 2, 3, 4, 5, 6, 7, 8, END]),  # it does not know
    # the large model gives 30 0.9 less than its 3, and minds 50 two tokens on by 1.9
    ({2: 2.7}, [1, 2, 3, 4, 5, 6, 7, 8, END]),
    ({2: 2.9}, [1, 2, 30, 4, 5, 6, 7, 8, END]),
    ({2: 2.9, 4: 2.8}, [1, 2, 30, 4, 5, 6, 7, 8, END]),  # 50: 1.9, and 1.0 of 70
    ({2: 2.9, 4: 3.0}, [1, 2, 30, 4, 50, 6, 7, 8, END]),
    ({4: 3.0, 6: 9.4}, [1, 2, 3, 4, 50, 6, 7, 8, END]),  # 70: 1.0, and 8.5 of the 9 it would not write
    ({4: 3.0, 6: 9.6, 8: 20.0}, [1, 2, 3, 4, 50, 6, 70, 8, 9, END]),
])
def test_the_drafting_model_has_a_say(says, want):
    nearly = {(2, 30): -1.4, (4, 50): -2.4, (6, 70): -1.5}
    draft, asked = [1, 2, 30, 4, 50, 6, 70, 8, 9], []

    def say(place, token):
        asked.append((place, token))
        return says.get(place)

    def written(room):
        step = Doubter(range(1, 9), 30, nearly)
        return D.write(step, None, D.Text(1, -0.5, draft, 30, ends={END}, room=room, say=None if says is None else say))

    got = written(50)
    assert got.ids == want
    lps = {30: -1.4, 50: -2.4, 70: -1.5, 9: -9.0}
    assert got.lps == pytest.approx([lps.get(t, -0.5) for t in want])
    if says is not None:  # of the tokens the large model would write where the draft has others
        assert set(asked) <= {(2, 3), (4, 5), (6, 7), (8, END)} and (2, 3) in asked
    assert written(4).ids == want[:4]


def test_a_place_at_a_passes_end_is_judged_by_the_next_one():
    """By as many of the draft's tokens after it as any other."""
    text = [*range(1, 12)]
    # the draft's 70 is at the sixth answer of the first pass; the large model minds its 100, at the ninth, by 8.5
    draft = [1, 2, 3, 4, 5, 6, 70, 8, 9, 100, 11, 12]
    assert 5 + 1 + D.LOOK > D.WIDTH
    for less, want in ((0.8, text), (9.3, text), (9.5, [*draft[:7], 8, 9, 10, 11])):  # 0.9 and 8.5
        step = Doubter(text, 30, {(6, 70): -1.4})
        got = D.write(step, None, D.Text(1, -0.5, draft, 30, ends={END}, room=50, say=lambda place, token, less=less: less if place == 6 else None))
        assert got.ids[:11] == want


def test_it_has_none_where_the_text_is_not_its_own():
    """After a word of the large model's own the small one thought of another text: until the two write the same again."""
    asked = []

    def say(place, token):
        asked.append(place)
        return 1000.0 if place == 4 else -1000.0

    # the large model's 3 4 5 stands in the place of the draft's 30 40 50
    got = D.write(Doubter(range(1, 9), 30, {}), None, D.Text(1, -0.5, [1, 2, 30, 40, 50, 6, 7, 80, 9], 30, ends={END}, room=50, say=say))
    assert got.ids == [*range(1, 9), END] and set(asked) == {2, 7}
    asked.clear()
    got = D.write(Doubter(range(1, 9), 30, {}), None, D.Text(1, -0.5, [2, 2, 30], 30, ends={END}, room=50, say=say))
    assert asked == [2]  # the first token was another: then the 2 is both's, and the place after it


def test_what_the_small_model_thought_of():
    """By the byte of its text: the two models cut words into tokens of their own."""
    end = D.Choices.END
    said = D.Choices(b"ab cd", {0: ([b"ab", b"a", b"x"], [-0.1, -3.0, -5.0]), 2: ([b" cd", b" ce", b" c", end], [-0.2, -2.0, -4.0, -6.0]),
                                5: ([end, b".", b"s"], [-0.3, -1.4, -4.0])})
    both = float(np.logaddexp(-0.1, -3.0))  # "ab" and "a" begin its text
    assert said.less(0, b"x", b"ab") == pytest.approx(both + 5.0)
    assert said.less(0, b"y", b"ab") == pytest.approx(both + 5.0)  # not one of the likeliest: no more than the last of them
    assert said.less(2, b" ce", b" cd") == pytest.approx(1.8) and said.less(2, b" cef", b" cd") == pytest.approx(1.8)  # it begins with " ce"
    both = float(np.logaddexp(-0.2, -4.0))
    assert said.less(2, end, b" cd") == pytest.approx(both + 6.0) and said.less(2, b".", b" cd") == pytest.approx(both + 6.0)
    assert said.less(2, b" c", b" cd") == pytest.approx(-0.2 - np.logaddexp(-2.0, -4.0))  # what begins so and is not the text
    assert said.less(5, b".", end) == pytest.approx(1.1)  # the text ends there
    assert said.less(1, b"b", b"b ") == pytest.approx(said.less(0, b"ab", b"ab cd"))  # from the middle of a token of its own
    assert said.less(1, b"z", b"b") == pytest.approx(-0.1 + 5.0)  # "az": by the token "ab", which says otherwise first
    assert said.less(0, b"ab", b"a") is None and said.less(2, b" ", b" ") is None  # the same text, cut otherwise
    # a token that is the beginning of the draft's: what follows it in the small model's text, against all else
    assert said.less(0, b"ab", b"ab cd") == pytest.approx(both - np.log(1 - np.exp(both)))
    assert said.less(0, b"a", b"ab") == pytest.approx(-0.1 + 3.0)  # where it has no place after it: the token itself
    sure = D.Choices(b"ab", {0: ([b"a", b"x"], [0.0, -9.0]), 1: ([b"b", b"c"], [0.0, -20.0]), 2: ([end, b"d"], [0.0, -30.0])})
    assert sure.less(0, b"a", b"ab") == pytest.approx(20.0)
    own = {7: b" ce", 8: b" f", 9: end, 10: b" cd"}
    say = said.say([b"language", b" X", b"<asr_text>", b"ab", b" cd"], 3, 1.5, own.get)
    assert say(4, 7) == pytest.approx(1.5 * 1.8) and say(4, 8) == pytest.approx(1.5 * (both + 6.0)) and say(4, 10) is None
    assert say(2, 7) is None and say(5, 7) is None  # the language's name; past the draft
    assert said.say([b"ab", b" ce"], 0, 1.0, own.get) is None  # another text


def test_a_decode_with_a_draft_takes_the_pass(monkeypatch):
    torch = pytest.importorskip("torch")
    made = []

    class Pass:
        def __init__(self, _torch, lm, head, *, rows, length, pad_id, remap):
            self.rows, self.length = rows, length
            made.append((rows, length))

        def load(self, row, prefill, n):
            assert row == 0 and prefill.get_seq_length() == n

        def run(self, _torch, tokens, at, drafted):
            return [([min(t + 1, 6) for t in row], [-0.5] * len(row), [-1.0] * len(row)) for row in tokens]

    monkeypatch.setattr(D, "Pass", Pass)
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None)
    greedy = M._GraphGreedy(shim, eos={6}, pad_id=0, remap=None)
    monkeypatch.setattr(greedy, "_step", lambda *_a: pytest.fail("a token at a time"))

    class Prefill:
        def get_seq_length(self):
            return 40

    def generate(*, logits_processor, **_kw):
        logits_processor[-1].steps.append(torch.tensor([-0.25]))
        return types.SimpleNamespace(sequences=torch.tensor([[9] * 40 + [2]]), past_key_values=Prefill())

    monkeypatch.setattr(M, "_processors", list)
    mask = torch.ones((1, 40), dtype=torch.long)
    ((row, lp),) = greedy.decode(generate, {}, mask, max_new_tokens=30, draft=[2, 3, 4, 9])
    assert row == [2, 3, 4, 5, 6] and lp == pytest.approx((-0.25 - 0.5 * 4) / 5)
    ((row, _),) = greedy.decode(generate, {}, mask, max_new_tokens=100)  # no draft: on the same pass
    assert row == [2, 3, 4, 5, 6]
    ((row, lp),) = greedy.decode(generate, {}, mask, max_new_tokens=100, draft=[2, 3, 4, 9, 6], say=lambda place, _t: 1.1 if place == 3 else None)
    assert row == [2, 3, 4, 9, 6] and lp == pytest.approx((-0.25 - 0.5 * 3 - 1.0) / 5)
    assert made == [(1, greedy._aligned(40 + 30 + D.WIDTH)), (1, greedy._aligned(40 + 100 + D.WIDTH))]


def test_what_the_rows_of_a_pass_hold():
    def align(n):
        return -(-(n + D.WIDTH) // 64) * 64

    place = 114688  # Qwen3-ASR 1.7B
    assert D.groups([], place, align) == []
    # 384 MiB: 8 rows of 384 places, 4 of 832, 2 of 1728
    got = D.groups([400] * 20, place, align)  # 448 places
    assert got == [(4, list(range(20)))]
    assert D.groups([300] * 20, place, align) == [(8, list(range(20)))]
    got = D.groups([1300, 330, *[900] * 4, *[300] * 16], place, align)
    assert got == [(2, [0, 2, 3, 4, 5]), (8, [1, *range(6, 22)])]
    got = D.groups([1300, *[900] * 4, *[300] * 15], place, align)  # too few for a pass of their own
    assert got == [(2, list(range(20)))]
    assert D.groups([3000] * 2, place, align) == [(1, [0, 1])]
    assert D.groups([3000] * 2, None, align) == [(D.ROWS, [0, 1])]  # no config to tell
    assert [D.room([0] * n, 448) for n in (0, 40, 400)] == [32, 92, 448]


class Rows:
    """The pass of a model that writes after a prompt of token numbers p the text `texts[p]`."""

    made = None  # the passes captured

    def __init__(self, _torch, lm, head, *, rows, length, pad_id, remap):
        self.rows, self.length, self.row, self.passes, self.most = rows, length, {}, 0, 0
        Rows.made.append(self)

    def load(self, row, prefill, n, k):
        self.row[row] = (prefill.texts[k], n)

    def run(self, _torch, tokens, at, drafted):
        self.passes += 1
        self.most = max(self.most, sum(map(bool, tokens)))
        assert all(a + D.WIDTH <= self.length for a in at) and len(drafted) == len(tokens)
        assert all(not t or d[: D.WIDTH - 1] == t[1:] for t, d in zip(tokens, drafted, strict=True))
        return [_says(*self.row[r], t, a) if t else ([], [], []) for r, (t, a) in enumerate(zip(tokens, at, strict=True))]


def _several(monkeypatch, texts, drafted, lengths, most=100, says=None):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(D, "Pass", Rows)
    monkeypatch.setattr(M, "_processors", list)
    shim = types.SimpleNamespace(model=types.SimpleNamespace(language_model=None), lm_head=None)
    greedy = M._GraphGreedy(shim, eos={END}, pad_id=0, remap=None)
    monkeypatch.setattr(greedy, "_position_bytes", lambda: 114688)
    joined = []

    class Prefill:
        def __init__(self, texts, n):
            self.texts, self.n = texts, n

        def get_seq_length(self):
            return self.n

    def generate(*, ks, logits_processor, n, **_kw):
        first = [texts[k][0] for k in ks]
        logits_processor[-1].steps.append(torch.tensor([-0.1 * t for t in first]))
        return types.SimpleNamespace(sequences=torch.tensor([[9] * n + [t] for t in first]), past_key_values=Prefill([texts[k] for k in ks], n))

    def join(prompts):
        ks = [k for inputs, _ in prompts for k in inputs["ks"]]
        n = max(m.shape[-1] for _, m in prompts)
        joined.append(ks)
        return {"ks": ks, "n": n}, torch.ones((len(ks), n), dtype=torch.long)

    prompts = [({"ks": [k], "n": n}, torch.ones((1, n), dtype=torch.long)) for k, n in enumerate(lengths)]
    Rows.made = []
    return greedy.decode_drafted(generate, join, prompts, drafted, max_new_tokens=most, says=says), joined


def test_several_texts_are_written_together(monkeypatch):
    rng = np.random.default_rng(3)
    texts = [[*rng.integers(1, 50, int(n)).tolist(), END] for n in rng.integers(1, 60, 25)]
    texts[7] = [END]  # nothing said
    noisy = [[int(rng.integers(1, 50)) if rng.random() < 0.15 else t for t in text if rng.random() > 0.05] for text in texts]
    lengths = [int(n) for n in rng.integers(20, 120, 25)]
    got, joined = _several(monkeypatch, texts, noisy, lengths)
    assert [row for row, _lp in got] == texts
    assert [lp for _row, lp in got] == pytest.approx([float(np.mean([-0.1 * t for t in text])) for text in texts], abs=1e-5)
    (step,) = Rows.made
    assert step.rows == step.most == D.ROWS and all(2 <= len(ks) <= D.TOGETHER for ks in joined)
    alone = sum(_write(text[:-1], draft)[1].passes for text, draft in zip(texts, noisy, strict=True))
    assert step.passes < alone / 6  # a row that is free takes the next text at once


def test_each_of_several_texts_has_its_own_say(monkeypatch):
    texts = [[1, 2, 3, END], [4, 5, 6, END]]
    got, _ = _several(monkeypatch, texts, [[1, 2, 3, 8], [4, 5, 6, 8]], [30, 40], says=[lambda *_: 20.0, None])
    assert [row for row, _ in got] == [[1, 2, 3, 8, 63, END], texts[1]]  # 63: the model's own after the draft's 8


def test_a_text_far_longer_than_its_draft_is_left_to_be_written_alone(monkeypatch):
    texts = [[*range(1, 41), END], [*range(1, 60), END], [5, END], [*range(1, 60), END]]
    got, _ = _several(monkeypatch, texts, [texts[0], [], [], texts[3]], [30, 40, 50, 60])
    assert [g and g[0] for g in got] == [texts[0], None, texts[2], texts[3]]
    got, _ = _several(monkeypatch, texts, [texts[0], [], [], texts[3]], [30, 40, 50, 60], most=20)  # its cap: as alone
    assert [g[0] for g in got] == [t[:20] for t in texts]


def test_a_drafted_decode_writes_what_generate_does(monkeypatch):
    """The real pass on the GPU, with a tiny model in float64 (so that no rounding tells them apart)."""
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
    prompts = [torch.randint(2, 64, (1, n), generator=gen).cuda() for n in (9, 30, 17)]
    with torch.inference_mode():
        whole = [lm.generate(input_ids=p, attention_mask=torch.ones_like(p), max_new_tokens=60, do_sample=False, eos_token_id=None,
                             pad_token_id=0)[0, p.shape[1]:].tolist() for p in prompts]
    eos = whole[0][37]
    greedy = M._GraphGreedy(shim, eos={eos}, pad_id=0, remap=None)
    rng = np.random.default_rng(0)
    passes, run = [], D.Pass.run
    monkeypatch.setattr(D.Pass, "run", lambda self, *a: passes.append(0) or run(self, *a))
    for p, text in zip(prompts, whole, strict=True):
        want = text[: text.index(eos) + 1] if eos in text else text
        noisy = [int(rng.integers(2, 64)) if rng.random() < 0.2 else t for t in want if rng.random() > 0.1]
        for draft in (want, noisy, [], text[::-1]):
            mask = torch.ones_like(p)
            passes.clear()
            with torch.inference_mode():
                ((row, lp),) = greedy.decode(lm.generate, {"input_ids": p, "attention_mask": mask, "eos_token_id": eos, "pad_token_id": 0}, mask,
                                             max_new_tokens=60, draft=draft)
            assert row == want and lp < 0
            if draft is want:  # all of it right
                assert len(passes) == -(-(len(want) - 1) // D.WIDTH)
            elif not draft:
                assert len(passes) == len(want) - 1
    assert not greedy.steps  # no step of one token was made
    # several in a pass, their prompts padded together
    def join(several):
        n = max(i["input_ids"].shape[1] for i, _ in several)
        ids = torch.cat([torch.nn.functional.pad(i["input_ids"], (n - i["input_ids"].shape[1], 0)) for i, _ in several])
        masks = torch.cat([torch.nn.functional.pad(m, (n - m.shape[1], 0)) for _, m in several])
        return {**several[0][0], "input_ids": ids, "attention_mask": masks}, masks

    several, want, drafts = [], [], []
    for _ in range(3):
        for p, text in zip(prompts, whole, strict=True):
            mask = torch.ones_like(p)
            several.append(({"input_ids": p, "attention_mask": mask, "eos_token_id": eos, "pad_token_id": 0}, mask))
            want.append(text[: text.index(eos) + 1] if eos in text else text)
            drafts.append([int(rng.integers(2, 64)) if rng.random() < 0.2 else t for t in want[-1] if rng.random() > 0.1])
    passes.clear()
    with torch.inference_mode():
        got = greedy.decode_drafted(lm.generate, join, several, drafts, max_new_tokens=60)
    assert [row for row, _ in got] == want and all(lp < 0 for _, lp in got)
    assert len(passes) < sum(map(len, want)) / 5 and greedy._pass.rows == D.ROWS
    # what a pass gives the draft's tokens is what the model gives them
    p, text, draft = prompts[1], want[1], drafts[1]
    with torch.inference_mode():
        ((row, lp),) = greedy.decode(lm.generate, {"input_ids": p, "attention_mask": torch.ones_like(p), "eos_token_id": eos, "pad_token_id": 0},
                                     torch.ones_like(p), max_new_tokens=60, draft=draft, say=lambda *_: 0.05)
        at = p.shape[1] - 1
        logits = lm(input_ids=torch.cat([p, torch.tensor([row], device="cuda")], dim=1)).logits[0, at: at + len(row)].float()
    lps = torch.log_softmax(logits, -1)
    own = lps.gather(-1, torch.tensor(row, device="cuda")[:, None])[:, 0]
    assert lp == pytest.approx(float(own.mean()), abs=1e-4) and bool((own >= lps.amax(-1) - 0.0501).all())
    assert row[0] == text[0]


class Small:
    """What stt.draft_model loads."""

    def __init__(self, log, fail=False):
        self.log, self.fail = log, fail

    def drafts(self, clips, sr, *, languages, told, max_new_tokens, hear, say):
        self.log.append(([len(c) / sr for c in clips], languages, told, max_new_tokens, hear, say))
        if self.fail:
            raise RuntimeError("out of memory")
        return [M.Drafted("a b" if k != 1 else "") for k in range(len(clips))]

    def timer(self):
        return "timer"


def _drafting(monkeypatch, log, *, fail=False, load_fails=False):
    stage = Stt()
    released = []

    def load(_ctx, route):
        log.append(route.model)
        if load_fails:
            raise OSError("not here")
        return Small(log, fail)

    monkeypatch.setattr(stage, "_load", load)
    monkeypatch.setattr(stage, "_release", lambda route: released.append(route.model))
    return stage, released


def _chunks():
    return [Chunk(0.0, 30.0, "ko", pieces=[(0.0, 30.0)], posterior={"ko": 1.0}),
            Chunk(31.0, 51.0, None, pieces=[(31.0, 51.0)], posterior={"zh": 0.6, "ko": 0.4}),
            Chunk(52.0, 72.0, "zh", pieces=[(52.0, 72.0)], posterior={"zh": 0.9})]


AUDIO = np.zeros(80 * 16000, np.float32)
QWEN = Route("qwen", "Qwen/Qwen3-ASR-1.7B-hf", M.QWEN3_ASR_LANGUAGES, False)


def _ctx(device="cuda"):
    ctx = types.SimpleNamespace(device=device, config=Config(), warnings=[])
    ctx.warn = lambda code, message, *_: ctx.warnings.append(types.SimpleNamespace(code=code, message=message))
    return ctx


def test_the_small_model_writes_before_the_large_one_loads(monkeypatch):
    log = []
    stage, released = _drafting(monkeypatch, log)
    cfg, chunks = Config().stt, _chunks()
    got, timer = stage._drafts(_ctx(), cfg, QWEN, chunks, AUDIO)
    assert {k: v.text for k, v in got.items()} == {id(chunks[0]): "a b", id(chunks[2]): "a b"} and timer == "timer"  # nothing for an empty one
    assert log == [cfg.draft_model, ([30.0, 20.0, 20.0], ["ko", "zh", "zh"], [False] * 3, cfg.llm_max_new_tokens, [False] * 3, True)]
    assert released == [cfg.draft_model]
    log.clear()
    stage._drafts(_ctx(), cfg, QWEN, [Chunk(0.0, 70.0, "hi", pieces=[(0.0, 70.0)], posterior={"hi": 1.0}), *chunks[:1]], AUDIO)
    assert log[1][4] == [True, False]  # the aligner does not cover Hindi
    cfg.aligner, cfg.draft_weight = "none", 0.0
    stage._drafts(_ctx(), cfg, QWEN, chunks, AUDIO)
    assert log[3][4:] == ([True] * 3, False)
    cfg.aligner = Config().stt.aligner
    log.clear()
    forced = Route("qwen", QWEN.model, QWEN.languages, True)
    stage._drafts(_ctx(), cfg, forced, chunks, AUDIO)
    assert log[1][1:3] == (["ko", "zh", "zh"], [True, False, True])


@pytest.mark.parametrize("change", [
    {"draft_model": None}, {"draft_min_sec": 71.0}, {"graph_decode": False}, {"llm_batch": 2}])
def test_there_is_none_when_it_is_off_or_not_worth_it(monkeypatch, change):
    log = []
    stage, _ = _drafting(monkeypatch, log)
    cfg = Config().stt
    for k, v in change.items():
        setattr(cfg, k, v)
    assert stage._drafts(_ctx(), cfg, QWEN, _chunks(), AUDIO) == ({}, None) and not log


def test_there_is_none_for_another_route_device_or_a_model_that_is_loaded(monkeypatch):
    log = []
    stage, _ = _drafting(monkeypatch, log)
    cfg = Config().stt
    assert stage._drafts(_ctx("cpu"), cfg, QWEN, _chunks(), AUDIO) == ({}, None)
    for route in (Route("granite", "ibm-granite/granite-speech-5.0-2b"), Route("qwen", cfg.draft_model), Route("whisper", cfg.model)):
        assert stage._drafts(_ctx(), cfg, route, _chunks(), AUDIO) == ({}, None)
    stage._models[("qwen", QWEN.model, "cuda")] = object()
    assert stage._drafts(_ctx(), cfg, QWEN, _chunks(), AUDIO) == ({}, None) and not log


@pytest.mark.parametrize("how", [{"fail": True}, {"load_fails": True}])
def test_without_the_small_model_the_large_one_writes_alone(monkeypatch, how):
    log = []
    stage, released = _drafting(monkeypatch, log, **how)
    ctx = _ctx()
    assert stage._drafts(ctx, Config().stt, QWEN, _chunks(), AUDIO) == ({}, None)
    assert released == [Config().stt.draft_model] and not ctx.warnings


def test_the_draft_reaches_the_model():
    calls = []

    class Large:
        def transcribe(self, clip, sr, **kw):
            calls.append(kw)
            return M.LlmTranscript("안녕하세요.", "ko", -0.1)

    chunk = Chunk(0.0, 2.0, "ko", pieces=[(0.0, 2.0)], posterior={"ko": 1.0})
    for draft in (M.Drafted("a b"), None):
        segs = stt_mod.Stt._llm_chunk(Config().stt, Large(), QWEN, np.zeros(32000, np.float32), chunk, draft=draft)
        assert segs[0].text == "안녕하세요."
    assert calls[0]["draft"].text == "a b" and "draft" not in calls[1]


class _Words:
    """A tokenizer of words, numbered as they come."""

    def __init__(self, first):
        self.words, self.first = [], first

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        new = [w for w in text.split() if w not in self.words]
        self.words += new
        return [self.first + self.words.index(w) for w in text.split()]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(self.words[i - self.first] for i in ids if i - self.first < len(self.words))

    def convert_ids_to_tokens(self, i):
        word = self.words[i - self.first] if i - self.first < len(self.words) else "?"
        return word if word in ("one", "language", "<asr_text>") else "\u0120" + word  # with the space before it


def test_a_draft_is_a_text_to_the_larger_model(monkeypatch):
    """The two models number their tokens apart (the draft-probe of 16:17 took one token a pass)."""
    torch = pytest.importorskip("torch")
    small = M.QwenAsr(types.SimpleNamespace(tokenizer=_Words(0)), types.SimpleNamespace(generate=None), "cpu")
    small.processor.tokenizer.encode("one two three", add_special_tokens=False)
    asked, together, says = [], [], []

    class Greedy:
        TOP, FLOW = 0, False

        def flows(self, n, max_new_tokens):
            return False

        def decode_rows(self, generate, prompts, *, max_new_tokens, join, together):
            assert together == M.QwenAsr.SMALL_TOGETHER
            best = np.array([[-0.1, -2.5], [-0.2, -1.5], [-0.3, -4.0]]), np.array([[0, 2], [1, 2], [99, 1]])
            return [([0, 1, 99], -0.1, *(best if self.TOP else ())) for _ in prompts]

        def decode_drafted(self, generate, join, prompts, drafted, *, max_new_tokens, says):
            together.append(drafted)
            asked_to_say(*says)
            return [None if len(d) > 2 else ([100, 101], -0.2) for d in drafted]

        def decode(self, generate, inputs, mask, *, max_new_tokens, draft, say):
            asked.append(draft)
            asked_to_say(say)
            return [([100, 101], -0.1)]

    def asked_to_say(*some):  # of a word of its own in the place of the draft's second
        says.append([None if say is None else round(say(place, 104), 6) for say in some])

    place = 1

    def inputs(clip, language, keywords, placed=True):
        assert placed
        return {"input_ids": torch.ones(1, 4, dtype=torch.long)}, {"ko": "Korean"}.get(language)

    monkeypatch.setattr(small, "_inputs", inputs)
    monkeypatch.setattr(small, "_greedy_decoder", Greedy)
    clips = [np.zeros(16000 * k, np.float32) for k in (1, 3, 2)]
    got = small.drafts(clips, 16000, languages=["ko", "gl", "ko"], told=[False, False, True], max_new_tokens=9)
    assert [d.text for d in got] == ["language Korean<asr_text>one two", "one two", "one two"] and not any(d.heard is not None for d in got)
    assert small.timer() is None and not any(d.choices for d in got)  # without a CTC head; not asked to say
    greedy = Greedy()
    monkeypatch.setattr(small, "_greedy_decoder", lambda: greedy)
    monkeypatch.setattr(M, "_eos_ids", lambda _model, tok: {99 + tok.first})
    said = small.drafts(clips, 16000, languages=["ko", "gl", "ko"], told=[False, False, True], max_new_tokens=9, say=True)
    assert greedy.TOP == D.CHOICES and said[1].choices is None  # its language has no name here
    assert said[0].choices.said == b"one two" and said[0].choices._at == {
        0: ([b"one", b" three"], [-0.1, -2.5]), 3: ([b" two", b" three"], [-0.2, -1.5]), 7: ([D.Choices.END, b" two"], [-0.3, -4.0])}
    large = M.QwenAsr(types.SimpleNamespace(tokenizer=_Words(100), decode=lambda new, return_format: {"transcription": "one two"}),
                      types.SimpleNamespace(generate=None), "cpu")
    monkeypatch.setattr(large, "_inputs", inputs)
    monkeypatch.setattr(large, "_greedy_decoder", Greedy)
    assert large.transcribe(clips[0], 16000, language=None, keywords=[], max_new_tokens=9, draft=M.Drafted("one two two")).text == "one two"
    large.transcribe(clips[0], 16000, language=None, keywords=[], max_new_tokens=9)
    assert asked == [[100, 101, 101], None]
    # together: the longest clip first; nothing for one without a draft or far longer than it
    got = large.transcribe_drafted(clips, 16000, languages=[None] * 3, keywords=[], max_new_tokens=9, drafted=[M.Drafted("one two two"), M.Drafted("two"), M.Drafted("")])
    assert [g and g.text for g in got] == [None, "one two", None] and together == [[[101], [100, 101, 101]]]
    assert says == [[None], [None], [None, None]]  # its own text
    tok = large.processor.tokenizer
    tok.encode("<asr_text> three", add_special_tokens=False)  # 103, 104
    tok.convert_tokens_to_ids = {"<asr_text>": 103}.get
    three = said[2]
    for weight, want in ((0.0, None), (2.0, 2.6)):
        large.draft_weight = weight
        large.transcribe(clips[0], 16000, language="ko", keywords=[], max_new_tokens=9, draft=three)
        assert asked[-1] == [100, 101] and says[-1] == [want]
    place = 4  # after the language's name, which Korean's tokens are here: "language", "Korean", "<asr_text>"
    named = M.Drafted("language Korean <asr_text> one two", None, said[0].choices)
    large.transcribe_drafted(clips, 16000, languages=[None, None, "ko"], keywords=[], max_new_tokens=9,
                             drafted=[named, M.Drafted(""), M.Drafted("one")])
    assert says[-1] == [None, 2.6]
    other = M.Drafted("two", None, said[0].choices)  # not the text it thought of
    large.transcribe(clips[0], 16000, language="ko", keywords=[], max_new_tokens=9, draft=other)
    assert says[-1] == [None]
    monkeypatch.setattr(large, "_greedy_decoder", lambda: None)
    assert large.transcribe_drafted(clips, 16000, languages=[None] * 3, keywords=[], max_new_tokens=9, drafted=[M.Drafted("one")] * 3) == [None] * 3


def test_the_words_of_a_part_are_timed_by_what_was_heard_of_it():
    frames = np.arange(13 * 30, dtype=np.float32)[:, None]
    whole = M.Drafted("a b", frames)
    got = ctc.part(whole, 3.0, 5.5)
    assert got.text == "" and got.heard[:, 0].tolist() == list(range(39, 72)) and got.at == 0.0
    got = ctc.part(whole, 2.1, 2.97)
    assert got.heard[:, 0].tolist() == list(range(27, 39)) and got.at == pytest.approx(-0.02)
    assert ctc.part(whole, 30.0, 31.0) is None and ctc.part(M.Drafted("a"), 0.0, 1.0) is None
    chunk = Chunk(10.0, 40.0, "vi", pieces=[(10.0, 20.0), (22.1, 40.0)], posterior={"vi": 1.0})
    part = Chunk(22.1, 40.0, "vi", pieces=[(22.1, 40.0)], posterior={"vi": 1.0})
    mine = stt_mod._part_heard(whole, chunk, part)
    assert mine.at == pytest.approx(ctc.second(13 * 12 + 1) - 12.1) and len(mine.heard) == 13 * 18 - 1
    seg = stt_mod.SttSegment(start_sec=22.1, end_sec=40.0, text="a b", language="vi", avg_logprob=None, no_speech_prob=None, words=[])
    seen = []

    def timer(text, heard, *, unspaced):
        seen.append(len(heard))
        return [M.WhisperWord("a", 0.5, 1.0, None), M.WhisperWord(" b", 1.2, 3.0, None)]

    stt_mod._time_by_draft(Config().stt, timer, [seg], mine, part)
    assert seen == [233] and [(w.text, round(w.start_sec, 2), round(w.end_sec, 2)) for w in seg.words] == [
        ("a", 22.58, 23.08), ("b", 23.28, 25.08)]


def test_the_chunks_with_a_draft_are_read_together():
    calls = []

    class Large:
        def transcribe_drafted(self, clips, sr, *, languages, keywords, max_new_tokens, drafted):
            calls.append(([len(c) / sr for c in clips], languages, [x.text for x in drafted]))
            if drafted[0].text == "fails":
                raise RuntimeError("out of memory")
            return [M.LlmTranscript("가", "ko", -0.1), None][: len(clips)]

    chunks, cfg = _chunks(), Config().stt
    got = stt_mod._drafted_ahead(cfg, QWEN, Large(), chunks, AUDIO, {id(chunks[0]): M.Drafted("a"), id(chunks[2]): M.Drafted("b")})
    assert [g.text for g in got.values()] == ["가"] and list(got) == [id(chunks[0])]
    assert calls == [([30.0, 20.0], [None, None], ["a", "b"])]
    assert stt_mod._drafted_ahead(cfg, QWEN, Large(), chunks, AUDIO, {id(chunks[0]): M.Drafted("fails")}) == {}
    assert stt_mod._drafted_ahead(cfg, QWEN, object(), chunks, AUDIO, {id(chunks[0]): M.Drafted("a")}) == {}


def test_a_malay_text_of_an_indonesian_file_is_read_again_by_its_draft_with_the_others():
    calls = []

    class Large:
        def transcribe_drafted(self, clips, sr, *, languages, keywords, max_new_tokens, drafted):
            calls.append(([len(c) / sr for c in clips], languages, [x.text for x in drafted]))
            return [M.LlmTranscript("uang" if lang else "wang", lang or "ms", -0.1) for lang in languages]

        def transcribe(self, clip, sr, *, language, **kw):
            calls.append((len(clip) / sr, language))
            return M.LlmTranscript("uang sendiri", language, -0.1)

    def chunk(a, b, lang, mass):
        return Chunk(a, b, lang, pieces=[(a, b)], posterior=mass)

    chunks = [chunk(0.0, 30.0, "id", {"id": 0.9, "ms": 0.1}), chunk(31.0, 51.0, "ms", {"ms": 0.6, "id": 0.4}),
              chunk(52.0, 72.0, "id", {"id": 1.0}), chunk(73.0, 79.0, "id", {"id": 1.0})]
    cfg, stage, ctx = Config().stt, Stt(), _ctx()
    drafts = {id(c): M.Drafted(f"language Indonesian<asr_text>{k}") for k, c in enumerate(chunks)}
    state = types.SimpleNamespace(llm_main="id", llm_main_sure=True, llm_forced=set(), fast=None)
    ahead = {id(c): M.LlmTranscript("wang", "ms", -0.1) for c in chunks[:3]}
    ahead[id(chunks[3])] = M.LlmTranscript("uang", "id", -0.1)  # as it is
    told = stage._told_ahead(cfg, QWEN, Large(), chunks, AUDIO, drafts, ahead, state)
    assert list(told) == [id(chunks[0]), id(chunks[2])]  # not of a draft told Malay
    assert calls == [([30.0, 20.0], ["id", "id"], ["0", "2"])]
    for k, want in enumerate(["uang", "uang sendiri", "uang", "uang"]):
        (seg,) = stage._decode(ctx, cfg, QWEN, Large(), chunks[k], AUDIO, state, ahead[id(chunks[k])],
                               drafts[id(chunks[k])], told.get(id(chunks[k])))
        assert (seg.text, seg.language) == (want, "id")
    assert calls[1:] == [(20.0, "id")] and state.llm_forced == {id(c) for c in chunks[:3]}
    assert [w.code for w in ctx.warnings] == ["STT_LANGUAGE_OVERRIDDEN"] * 3
    calls.clear()
    state.llm_main_sure = False  # a file of both: what language ID hears as Malay stays
    assert list(stage._told_ahead(cfg, QWEN, Large(), chunks, AUDIO, drafts, ahead, state)) == [id(chunks[0]), id(chunks[2])]
    ahead[id(chunks[0])] = M.LlmTranscript("", "ms", None)
    state.llm_main = None
    assert stage._told_ahead(cfg, QWEN, Large(), chunks, AUDIO, drafts, ahead, state) == {} and len(calls) == 1
    state.llm_main = "id"
    assert list(stage._told_ahead(cfg, QWEN, Large(), chunks, AUDIO, drafts, ahead, state)) == [id(chunks[2])]


def test_what_the_draft_was_heard_by_times_the_words_the_aligner_does_not():
    calls = []

    def timer(text, heard, *, unspaced):
        calls.append((text, len(heard), unspaced))
        if text == "fails":
            raise ValueError("unknown token")
        return None if text == "other" else [M.WhisperWord("a", 0.5, 1.0, None), M.WhisperWord(" b", 1.2, 3.0, None)]

    cfg, chunk = Config().stt, Chunk(10.0, 12.0, "hi", pieces=[(10.0, 12.0)], posterior={"hi": 1.0})

    def seg(language, text="a b"):
        return stt_mod.SttSegment(start_sec=10.0, end_sec=12.0, text=text, language=language, avg_logprob=None, no_speech_prob=None, words=[])

    heard = M.Drafted("a", np.zeros((26, 4), np.float16))
    one = seg("hi")
    stt_mod._time_by_draft(cfg, timer, [one], heard, chunk)
    assert [(w.text, w.start_sec, w.end_sec, w.confidence) for w in one.words] == [("a", 10.5, 11.0, None), ("b", 11.2, 12.0, None)]
    assert calls == [("a b", 26, False)]
    for s, d in ((seg("ko"), heard), (seg("hi"), M.Drafted("a")), (seg("hi", "other"), heard), (seg("hi", "fails"), heard)):
        stt_mod._time_by_draft(cfg, timer, [s], d, chunk)
        assert s.words == []
    stt_mod._time_by_draft(cfg, timer, [], heard, chunk)
    stt_mod._time_by_draft(cfg, timer, [seg("th")], heard, chunk)
    assert calls[-1] == ("a b", 26, True)
    cfg.aligner = "none"
    two = seg("ko")
    stt_mod._time_by_draft(cfg, timer, [two], heard, chunk)
    assert len(two.words) == 2
