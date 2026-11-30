"""Greedy decoding of many clips by a small speech LLM (Rumble-2-Flash), each text where it has come to.

A step of such a model costs about as much for thirty texts as for eight (its products are small: most
of a step is the launching of its kernels). In steps whose rows begin and end together
(``_GraphGreedy.decode_rows``) half of the rows of a step are texts that have ended, and a row keeps
places for as many tokens as a text may ever have (448), of which Korean writes 40 and Hindi 120 in
12 s of speech, so that the memory holds few of them. Here a text that ends makes room for the next
one at once, and a row keeps as many places as ``room`` gives the longest prompt (the prompt is the
audio, thirteen places a second): a text that needs more goes on afterwards, with all it may have.

The numbers of a step are those of ``_GraphStep`` up to the rounding of its kernels with other shapes."""

from __future__ import annotations

import functools
import types
import weakref
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from audioanalizer import _gqa
from audioanalizer.pipeline.stages import stt_models as M

ROWS = 48  # the most texts a step writes a token of
# How many of the rows asked for a step captured before must have to be kept (capturing takes 0.1 s)
ENOUGH = 0.75
# The positions of its caches a step reads: all of them, or this share, when the texts are within it
SHARES = (0.5, 0.75)
CLIPS = 256  # clips written in one go


def _put(layer, each, at, window: list[int], key, value, *_args, **_kw):
    """The update of a static cache's `layer` (a weak reference) that writes each row's token at the
    row's own place `at` [rows, 1], and reads the first window[0] places."""
    own = layer()
    if not own.is_initialized:
        own.lazy_initialization(key, value)
    own.keys[each, :, at] = key.transpose(1, 2)
    own.values[each, :, at] = value.transpose(1, 2)
    return own.keys[:, :, : window[0]], own.values[:, :, : window[0]]


class Step:
    """One captured step of a language model for `rows` texts, each at its own place of `length`
    places of a static key/value cache. Its buffers keep their addresses: ``load`` fills a row,
    each ``run`` replays the step. `top`: how many of the likeliest tokens it tells beside the next."""

    def __init__(self, torch, lm, head, *, rows: int, length: int, pad_id: int,
                 remap: tuple[int, int] | None, top: int = 0, align: int = 64):
        from transformers import StaticCache

        dev = head.weight.device
        self._torch, self._device = torch, dev
        self.rows, self.length, self.top = rows, length, top
        self.cache = StaticCache(config=lm.config, max_cache_len=length)
        self.tok = tok = torch.full((rows, 1), pad_id, dtype=torch.long, device=dev)
        self.at = at = torch.zeros((rows, 1), dtype=torch.long, device=dev)  # the tokens' places
        self.out = out = torch.zeros((rows, 2 + 2 * top), dtype=torch.float32, device=dev)
        each, places = torch.arange(rows, device=dev)[:, None], torch.arange(length, device=dev)
        self._window = window = [length]
        for layer in self.cache.layers:
            layer.update = functools.partial(_put, weakref.ref(layer), each, at, window)
        self.windows = sorted({*(-(-int(length * s) // align) * align for s in SHARES), length})
        self._graphs: dict[int, object] = {}
        cache = self.cache

        # keeps every tensor the graphs read, where it is now; and not this object, whose graphs are
        # to go with it at once (one freed later, while another is captured, breaks the capture)
        def step():
            ids = tok
            if remap is not None:
                ids = torch.where(ids == remap[0], remap[1], ids)
            mask = (places[: window[0]] <= at[:, :, None])[:, None]
            hidden = lm(input_ids=ids, position_ids=at, attention_mask=mask,
                        past_key_values=cache, use_cache=True).last_hidden_state
            logits = head(hidden[:, -1:, :])[:, -1, :].float()
            nxt = logits.argmax(-1)
            lps = torch.log_softmax(logits, dim=-1)
            out[:, 0].copy_(nxt)  # ids of 18 bits: exact in a float32
            out[:, 1].copy_(lps.amax(dim=-1))
            if top:
                best, ids = lps.topk(top, dim=-1)
                out[:, 2: 2 + top].copy_(best)
                out[:, 2 + top:].copy_(ids)
            tok.copy_(nxt[:, None])
            at.add_(1).clamp_(max=length - 1)  # a row without a text stays within the cache

        self._step = step

    def _graph(self, window: int):
        """The step captured for the first `window` places, captured at its first use: it leaves the
        rows as they are."""
        graph = self._graphs.get(window)
        if graph is not None:
            return graph
        torch, dev = self._torch, self._device
        tok, at = self.tok.clone(), self.at.clone()
        self._window[0] = window
        # warm-up on a side stream, then the capture (as ``_GraphStep``'s)
        with _gqa.grouped():
            side = M._side_stream(torch, dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._step()
                self.tok.copy_(tok)
                self.at.copy_(at)
            torch.cuda.current_stream(dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=M._graph_pool(torch, dev)):
                self._step()
        self._graphs[window] = graph
        return graph

    def load(self, row: int, prefill, n: int, k: int, first: int) -> None:
        """Row `row`: the last `n` positions of `prefill`'s row `k` (a DynamicCache, or what ``kept``
        gave) and the token after them."""
        for mine, theirs in zip(self.cache.layers, prefill.layers, strict=True):
            if not mine.is_initialized:
                mine.lazy_initialization(theirs.keys[:1].to(self._device).expand(self.rows, -1, -1, -1),
                                         theirs.values[:1].to(self._device).expand(self.rows, -1, -1, -1))
            mine.keys[row, :, :n].copy_(theirs.keys[k, :, -n:])
            mine.values[row, :, :n].copy_(theirs.values[k, :, -n:])
        self.tok[row] = first
        self.at[row] = n

    def kept(self, row: int, n: int):
        """The first `n` positions of row `row`, as ``load`` takes them, in the computer's memory."""
        return types.SimpleNamespace(layers=[types.SimpleNamespace(
            keys=x.keys[row: row + 1, :, :n].cpu(), values=x.values[row: row + 1, :, :n].cpu())
            for x in self.cache.layers])

    def run(self, places: int) -> np.ndarray:
        """The next token of every row, its log-probability, then the likeliest tokens'
        log-probabilities and ids ([rows, 2 + 2 top]), when the rows' tokens lie within the first
        `places` places."""
        self._graph(next(w for w in self.windows if w >= places)).replay()
        return self.out.cpu().numpy()


def room(n: int, most: int) -> int:
    """The tokens a text after a prompt of `n` positions is given at first."""
    return min(most, n // 2 + 64)


@dataclass
class _Text:
    """A text being written: its prompt's number, how many positions of it are read (its prompt's and
    its tokens' but for the last one), that last token, how many it has, and what the steps gave."""

    k: int
    n: int
    token: int
    wrote: int
    parts: list[np.ndarray] = field(default_factory=list)
    cache: object = None  # its positions, when it goes on afterwards


def groups(needs: list[int], cap) -> list[tuple[int, int, list[int]]]:
    """(Rows, places of their caches, texts) of each step: the texts with the longest caches first;
    `cap` tells how many rows of so many places there may be. Texts whose own places would allow
    twice as many rows as they were given go through a step of their own, if they fill its rows."""
    made: list[tuple[int, int, list[int]]] = []
    for k in sorted(range(len(needs)), key=lambda k: -needs[k]):
        rows = max(1, min(ROWS, cap(needs[k])))
        if not made or (rows >= 2 * made[-1][0] and len(made[-1][2]) >= made[-1][0]):
            made.append((rows, needs[k], []))
        made[-1][2].append(k)
    out: list[tuple[int, int, list[int]]] = []
    for rows, places, texts in made:
        if out and len(texts) < rows:
            out[-1][2].extend(texts)
        else:
            out.append((rows, places, texts))
    return [(min(rows, len(texts)), places, texts) for rows, places, texts in out]


def decode(greedy, torch, generate, join, prompts: list[tuple[dict, object]], *, max_new_tokens: int,
           together: int) -> list[tuple]:
    """``_GraphGreedy.decode_rows`` of several prompts, whose rows begin and end each on its own.
    `join` puts them where the model is."""
    top, ends = greedy.TOP, np.asarray(sorted(greedy.eos), dtype=np.int64)
    lengths = [int(mask.shape[-1]) for _inputs, mask in prompts]
    results: list = [None] * len(prompts)

    def ended(text: _Text) -> None:
        mine = np.concatenate(text.parts)
        vals = mine[:, 1][np.isfinite(mine[:, 1])]
        row = ([int(t) for t in mine[:, 0]], float(vals.mean()) if vals.size else None)
        results[text.k] = (*row, mine[:, 2: 2 + top], mine[:, 2 + top:].astype(np.int64)) if top else row

    def begun(order):
        """The texts in turn, with the cache their positions are in and their row there."""
        waiting, ready = deque(order), deque()
        while waiting:
            some = greedy._joinable([lengths[k] for k in waiting][:together], together)
            taken = [waiting.popleft() for _ in range(some)]
            inputs, mask = join([prompts[k] for k in taken])
            scores = M._StepLogprobs(top)
            firsts, lps, prefill = greedy._prefill(generate, inputs, mask, scores)
            given = [firsts.cpu().numpy()[:, None], lps.cpu().numpy()[:, None]]
            if top:
                given += [part.cpu().numpy() for part in scores.best[0]]
            for j, (k, row) in enumerate(zip(taken, np.concatenate(given, axis=1).astype(np.float32), strict=True)):
                text = _Text(k, lengths[k], int(row[0]), 1, [row[None]])
                if text.token in ends:
                    ended(text)
                else:
                    ready.append((text, prefill, j))
            del inputs, mask, scores, prefill  # the last of them to be loaded lets go of their cache
            while ready:
                yield ready.popleft()

    def again(order):
        while order:
            text = order.pop(0)
            cache, text.cache = text.cache, None
            yield text, cache, 0

    def write(step, texts) -> list[_Text]:
        """The texts written on `step`; those that need more places than it has, with theirs kept."""
        rows: list = [None] * step.rows
        base, since = np.zeros(step.rows, dtype=np.int64), np.zeros(step.rows, dtype=np.int64)
        told: list[np.ndarray] = []  # what every step gave
        left: list[_Text] = []
        while True:
            for r in range(step.rows):
                if rows[r] is None and (following := next(texts, None)) is not None:
                    text, cache, j = following
                    step.load(r, cache, text.n, j, text.token)
                    del following, cache
                    rows[r], base[r], since[r] = text, text.n, len(told)
            live = [r for r in range(step.rows) if rows[r] is not None]
            if not live:
                return left
            got = step.run(int((base[live] - since[live]).max()) + len(told) + 1)
            told.append(got)
            over = np.isin(got[live, 0].astype(np.int64), ends)
            for r, end in zip(live, over.tolist(), strict=True):
                text, n = rows[r], len(told) - since[r]  # the steps it has had
                if not end and text.wrote + n < max_new_tokens and base[r] + n < step.length:
                    continue
                rows[r] = None
                mine = np.stack([row[r] for row in told[since[r]:]])
                at = 2 + step.top
                text.parts.append(np.concatenate([mine[:, : 2 + top], mine[:, at: at + top]], axis=1))
                text.token, text.wrote, text.n = int(mine[-1, 0]), text.wrote + int(n), int(base[r] + n)
                if end or text.wrote >= max_new_tokens:
                    ended(text)
                else:
                    text.cache = step.kept(r, text.n)
                    left.append(text)

    def cap(need: int) -> int:
        return greedy._row_cap(greedy._aligned(need))

    left: list[_Text] = []
    for rows, places, order in groups([n + room(n, max_new_tokens) for n in lengths], cap):
        left += write(greedy._flowing(torch, rows, places), begun(order))
    for rows, places, order in groups([x.n + max_new_tokens - x.wrote for x in left], cap):
        write(greedy._flowing(torch, rows, places), again([left[k] for k in order]))
    return results
