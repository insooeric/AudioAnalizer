"""Drafted decoding of a speech LLM (``stt.draft_model``): a small model of its kind writes the
text first, and the large one reads many of that text's tokens in a pass and keeps those it would
have written itself.

At batch 1 a token of Qwen3-ASR 1.7B costs one pass over its 3.4 GB of weights, and a pass over
sixty-four tokens costs little more (the weights are read once; pass-probe, 2026-11-25: past that
the products take half as long again). So a pass is given the last token written of each of several
texts and the next seven of its draft; its answer at every place is the token the model writes
there, right as far as the draft has been: the matching beginning is kept with one token more, and
the rest is written over by the next pass. Without the small model's `say` the text is the large
one's own greedy text whatever the draft says, up to the rounding of a pass's kernels (as a batched
row's is); a draft only makes it fast. Of Rumble-2-Flash's drafts 85 to 94 of 100 tokens are Qwen3-ASR
1.7B's in Korean, Hindi, Indonesian, Malay, Vietnamese and Turkish (spec-sim, 2026-11-24): four to
six tokens of a text in a pass of eight.

With it (``stt.draft_weight``) the two models write the text together. They do not err in the same
places, and the drafting one keeps what it thought of at each place of its text (``Choices``). Where
the large one would write another token than the draft's, the draft's stands when the two together
rather have it: when the large one gives its own token, and its own ones at the next ``LOOK`` places
were the draft to go on, less than the small one gives the draft's over that token (as
log-probabilities, the small one's times the weight). Only where the text has been the draft's up to
there: elsewhere the small model thought of another text (measured: config).

The texts of a pass are each where they have come to (``_GraphGreedy.decode_drafted``): a text
that ends makes room for the next one at once. How long a text will be its draft tells, so the
rows' caches are short."""

from __future__ import annotations

import bisect
import functools
import weakref

import numpy as np

from audioanalizer import _gqa
from audioanalizer.pipeline.stages import stt_models as M

WIDTH = 8  # tokens of a text a pass reads
LOOK = 3  # the draft's tokens past a place where the models differ, by which it is judged too
CHOICES = 12  # the likeliest tokens the drafting model keeps of each place
ROWS = 8  # texts a pass reads of, as long as their caches hold no more than this
CACHE = 384 * 2**20
TOGETHER = 4  # texts whose prompts are read together
# What the drafting model's rows may hold in caches (``_GraphGreedy.ROW_BUDGET``): it has the GPU
# to itself, with the memory the large model takes after it
ROW_BUDGET = 1000 * 2**20
CLIPS = 64  # clips whose features are on the GPU together


class Draft:
    """A draft and how far the text being written has come in it: where the edit distance of the
    text so far to the draft's beginnings is smallest (``ahead`` goes on from there)."""

    def __init__(self, ids: list[int]):
        self.ids = np.asarray(ids, dtype=np.int64)
        self._row = np.arange(len(ids) + 1)
        self._at = 0

    def add(self, token: int) -> None:
        """The text's next token."""
        up, same = self._row[1:] + 1, self.ids == token
        sub = self._row[:-1] + ~same
        steps = np.arange(len(self._row))
        row = np.minimum.accumulate(
            np.concatenate([[self._row[0] + 1], np.minimum(up, sub)]) - steps) + steps
        lowest = np.flatnonzero(row == row.min())
        # the token itself in the draft, else as far on as the text may be
        here = [j for j in lowest if j and same[j - 1] and sub[j - 1] == row[j]]
        self._row, self._at = row, int(here[0] if here else lowest[-1])

    def ahead(self, n: int) -> list[int]:
        return self.ids[self._at: self._at + n].tolist()

    @property
    def at(self) -> int:
        """The place of the draft's token that is next."""
        return self._at


class Choices:
    """What the drafting model thought of at each place of its text `said` (bytes): its likeliest
    tokens there, as bytes, with their log-probabilities, by the byte the place is at. A token is
    what it writes: the two models cut words into tokens of their own. The end is one too (END)."""

    END = b"\0"

    def __init__(self, said: bytes, at: dict[int, tuple[list[bytes], list[float]]]):
        self.said, self._at, self._places = said, at, sorted(at)

    def less(self, byte: int, token: bytes, theirs: bytes) -> float | None:
        """How much less the model gives a text with `token` at `byte` of its own one than that (as
        log-probabilities), where the one who asks has the token `theirs` of it: by the first of its
        own tokens that says otherwise. None: `token` writes the same text, cut otherwise."""
        rest = self.said[byte:] + self.END
        same = next((k for k, (x, y) in enumerate(zip(token, rest, strict=False)) if x != y),
                    min(len(token), len(rest)))
        if same == len(token):  # the text goes on with the same bytes
            if len(theirs) <= same:
                return None
            if byte + same in self._at:  # and then with a token: the word may end there instead
                tokens, lps = self._at[byte + same]
                text = self.said[byte + same:] + self.END
                own = [lp for t, lp in zip(tokens, lps, strict=True) if t and text.startswith(t)]
                if not own:
                    return None
                p = min(float(np.logaddexp.reduce(own)), 0.0)
                return p - max(float(np.log(max(-np.expm1(p), 1e-30))), lps[-1])
        # its token that holds the first other byte (or the last of `token`, if it goes on with it)
        place = self._places[bisect.bisect_right(self._places, byte + min(same, len(token) - 1)) - 1]
        tokens, lps = self._at[place]
        text = self.said[place:] + self.END
        other = self.said[place:byte] + token if place < byte else token[place - byte:]
        shared = byte + same - place
        own = [lp for t, lp in zip(tokens, lps, strict=True) if len(t) > shared and text.startswith(t)]
        if not own:
            return None
        mine = [lp for t, lp in zip(tokens, lps, strict=True) if t and (
            (len(t) > shared and other.startswith(t))
            or (t.startswith(other) and not (len(t) > shared and text.startswith(t))))]
        # none of the likeliest: no more than the last of them
        return float(np.logaddexp.reduce(own)) - (float(np.logaddexp.reduce(mine)) if mine else lps[-1])

    def say(self, draft: list[bytes], name: int, weight: float, token_bytes):
        """What tells a ``Text`` with this draft (its tokens as the large model cuts it, after
        `name` ones that are the language's) how much less the model gives another token than the
        draft's, times `weight`: called with the place in the draft and the token. None when the
        draft is not the text."""
        if b"".join(draft[name:]) != self.said:
            return None
        starts = np.cumsum([0, *map(len, draft[name:])]).tolist()

        def less(place: int, token: int) -> float | None:
            k = place - name
            if not 0 <= k < len(draft) - name:
                return None
            got = self.less(starts[k], token_bytes(token), draft[place])
            return None if got is None else weight * got

        return less


def _put(layer, each, now: list, key, value, *_args, **_kw):
    """The update of a static cache's `layer` (a weak reference) that writes what a pass reads at
    each row's own places, now[0] [rows, WIDTH]."""
    own = layer()
    if not own.is_initialized:
        own.lazy_initialization(key, value)
    own.keys[each, :, now[0]] = key.transpose(1, 2)
    own.values[each, :, now[0]] = value.transpose(1, 2)
    return own.keys, own.values


class Pass:
    """One captured pass of a language model over ``WIDTH`` tokens of each of `rows` texts, for
    `length` places of a static key/value cache. Its buffers keep their addresses: ``load`` fills
    a row's cache, each ``run`` replays the pass."""

    def __init__(self, torch, lm, head, *, rows: int, length: int, pad_id: int,
                 remap: tuple[int, int] | None):
        from transformers import StaticCache

        dev = head.weight.device
        self.rows, self.length, self.pad_id = rows, length, pad_id
        self.cache = StaticCache(config=lm.config, max_cache_len=length)
        self.toks = torch.full((rows, WIDTH), pad_id, dtype=torch.long, device=dev)
        self.drafted = torch.full((rows, WIDTH), pad_id, dtype=torch.long, device=dev)
        self.at = torch.zeros((rows, 1), dtype=torch.long, device=dev)  # the first tokens' places
        self.out = torch.zeros((3, rows, WIDTH), dtype=torch.float32, device=dev)
        # kept, as every tensor the graph reads: it reads them where they are now
        self.each = torch.arange(rows, device=dev)[:, None]
        self.ahead = torch.arange(WIDTH, device=dev)
        self.places = torch.arange(length, device=dev)
        now: list = []  # the places of this pass's tokens
        for layer in self.cache.layers:
            layer.update = functools.partial(_put, weakref.ref(layer), self.each, now)

        def step():
            ids = self.toks
            if remap is not None:
                ids = torch.where(ids == remap[0], remap[1], ids)
            now[:] = [self.at + self.ahead]
            hidden = lm(input_ids=ids, position_ids=now[0],
                        attention_mask=(self.places <= now[0][:, :, None])[:, None],
                        past_key_values=self.cache, use_cache=True).last_hidden_state
            scores = head(hidden)  # the head's 600 MB of weights are read once, not for every row
            for r in range(rows):  # 152,000 scores a token: a row's at a time as float32
                logits = scores[r].float()
                self.out[0, r].copy_(logits.argmax(-1))  # ids of 18 bits: exact in a float32
                lps = torch.log_softmax(logits, dim=-1)
                self.out[1, r].copy_(lps.amax(dim=-1))
                self.out[2, r].copy_(lps.gather(-1, self.drafted[r][:, None])[:, 0])

        # warm-up on a side stream, then the capture (as ``_GraphStep``'s)
        with _gqa.grouped():
            side = M._side_stream(torch, dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    step()
            torch.cuda.current_stream(dev).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=M._graph_pool(torch, dev)):
                step()
        now.clear()

    def load(self, row: int, prefill, n: int, k: int = 0) -> None:
        """Row `row`'s prompt: the last `n` positions of `prefill`'s row `k` (a DynamicCache)."""
        for mine, theirs in zip(self.cache.layers, prefill.layers, strict=True):
            mine.keys[row, :, :n].copy_(theirs.keys[k, :, -n:])
            mine.values[row, :, :n].copy_(theirs.values[k, :, -n:])

    def run(self, torch, tokens: list[list[int]], at: list[int], drafted: list[list[int]],
            ) -> list[tuple[list[int], list[float], list[float]]]:
        """Per row (none: no tokens): the model's token after each of `tokens` (at most WIDTH, the
        first at place `at`), its log-probability and that of the draft's token there (`drafted`;
        meaningless past its end); each stands if the ones before it do."""
        for buffer, rows in ((self.toks, tokens), (self.drafted, drafted)):
            buffer.copy_(torch.tensor(
                [[*row, *[self.pad_id] * (WIDTH - len(row))] for row in rows], dtype=torch.long))
        self.at.copy_(torch.tensor(at, dtype=torch.long)[:, None])
        self.graph.replay()
        ids, lps, theirs = self.out.tolist()
        return [([int(i) for i in ids[r][: len(row)]], lps[r][: len(row)], theirs[r][: len(row)])
                for r, row in enumerate(tokens)]


class Text:
    """A text being written after a prompt of `n` positions, `first` the first token of it, by its
    draft, up to and with the first of `ends` or at most `room` tokens. `say`: how much less the
    drafting model gives a token than the draft's at a place of the draft (``Choices.say``; None:
    it has no say)."""

    def __init__(self, first: int, first_lp: float, draft: list[int], n: int, *, ends: set[int],
                 room: int, say=None):
        self.ids, self.lps = [first], [first_lp]
        self.n, self.ends, self.room, self.say = n, ends, room, say
        self._follow = Draft(draft)
        self._follow.add(first)
        self._ahead: list[int] = []
        self._place = 0  # of the first of them in the draft
        self._together = draft[:1] == [first]  # the last token is the draft's there

    @property
    def ended(self) -> bool:
        return self.ids[-1] in self.ends

    @property
    def done(self) -> bool:
        return self.ended or len(self.ids) >= self.room

    def next(self) -> tuple[list[int], int, list[int]]:
        """What the next pass reads, the place of its first token, and the draft's tokens after
        each of them."""
        self._ahead, self._place = self._follow.ahead(WIDTH), self._follow.at
        return [self.ids[-1], *self._ahead[: WIDTH - 1]], self.n + len(self.ids) - 1, self._ahead

    def take(self, ids: list[int], lps: list[float], theirs: list[float]) -> None:
        """The pass's answer."""
        for k, (token, lp) in enumerate(zip(ids, lps, strict=True)):
            drafted = self._ahead[k] if k < len(self._ahead) else None
            if (drafted is not None and token != drafted and self.say is not None and self._together
                    and (less := self.say(self._place + k, token)) is not None):
                end = min(k + 1 + LOOK, len(ids), len(self._ahead))
                if less > sum(lps[m] - theirs[m] for m in range(k, end)):
                    if k and end < k + 1 + LOOK and self._place + end < len(self._follow.ids):
                        return  # the next pass begins here, and reads as far on as it is to be judged by
                    token, lp = drafted, theirs[k]
            self.ids.append(token)
            self.lps.append(lp)
            self._follow.add(token)
            self._together = token == drafted
            if token != drafted or self.done:
                return


def write(step: Pass, torch, text: Text) -> Text:
    """`text` written to its end, its prompt in the cache of `step`'s first row."""
    spare = [[] for _ in range(step.rows - 1)]
    while not text.done:
        tokens, at, drafted = text.next()
        text.take(*step.run(torch, [tokens, *spare], [at, *[0] * len(spare)], [drafted, *spare])[0])
    return text


def room(draft: list[int], most: int) -> int:
    """The tokens a text with this draft is given (a longer one is written alone)."""
    return min(most, len(draft) + len(draft) // 2 + 32)


def groups(needs: list[int], place_bytes: int | None, align) -> list[tuple[int, list[int]]]:
    """(How many texts a pass reads of, which texts go through it): those of the longest caches
    first, whose passes have fewer rows (powers of two, ``CACHE``); a few go with the ones before."""
    made: list[tuple[int, list[int]]] = []
    for k in sorted(range(len(needs)), key=lambda k: -needs[k]):
        rows = ROWS
        while rows > 1 and place_bytes and rows * align(needs[k]) * place_bytes > CACHE:
            rows //= 2
        if not made or rows > made[-1][0]:
            made.append((rows, []))
        made[-1][1].append(k)
    out: list[tuple[int, list[int]]] = []
    for rows, texts in made:
        if out and len(texts) < 2 * rows:
            out[-1][1].extend(texts)
        else:
            out.append((rows, texts))
    return out
