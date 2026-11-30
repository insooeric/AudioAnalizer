"""Two models' readings of the same speech as one (``stt.second_readers``).

The first reader's words are the text; where the second reader wrote other words in their place,
one or the other's are taken, by how sure each model is of its own: the probability of the least
sure word on each side, as log odds, in a linear score (``takes_second``). Capitals and marks
stay the first reader's: words taken from the second get the first's last mark, and a capital
where its sentence begins.

Beside TurboCTC, which writes no marks to speak of, Parakeet (cased, punctuated, timed) is the
first. Canary writes both better than Parakeet in the languages it reads, but no times: there it
is the first, with the times of Parakeet's words (``timed``)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import groupby

from audioanalizer.pipeline.stages.stt_models import WhisperWord

_LETTERS = re.compile(r"[^\w&%$€£'’]", re.UNICODE)
_MARK = re.compile(r"[.,!?;:…]+$")
_ENDS = re.compile(r"[.!?…][\"'”’»)]*$")
_FLOOR = 1e-3  # a probability's least distance from 0 and 1
_LETTER_SEC = 0.07  # a letter's share of a word's length, where nothing says how long it is

# Hesitations (``word_key``): the second reader leaves some out, and what is fitted counts none
_SOUNDS = frozenset([
    "ah", "eh", "ehm", "er", "erm", "euh", "hem", "heu", "hm", "hmm", "hum", "mh", "mhm", "mm",
    "mmhm", "mmhmm", "mmm", "uh", "uhh", "uhhuh", "uhm", "um", "umm", "äh", "ähm", "öh", "öhm"])


@dataclass(frozen=True)
class Weights:
    """What speaks for the second reader's words: the constant, the log odds of the second's least
    sure word and of the first's, and for what one of them did not write."""

    base: float
    second: float
    first: float
    no_second: float
    no_first: float
    figures: bool = False  # words with figures chosen as others are; else they stay the first's
    # where one reading has this many words more than the other, the second's stand (0: no such
    # rule)
    apart: int = 0


# Parakeet's words and TurboCTC's, in English and in German, French, Spanish and Italian (pk-ctx3,
# 2026-11-24: 17 sets cut as the pipeline cuts them; each set's gain with the others' fit the same
# within 0.1 points)
ENGLISH = Weights(0.25, 0.3, -0.3, 0.8, -0.3)
OTHERS = Weights(-0.05, 0.3, -0.3, 0.8, -0.3)
# Canary's words and Parakeet's (cn-read, 2026-11-24: FLEURS in sixteen languages, 100 utterances
# each, a language's gain by the others' fit). Canary can write a sentence nobody said, or stop
# short: three words more or fewer are Parakeet's to say.
CANARY = Weights(-0.25, 0.35, -0.7, 0.15, -0.1, figures=True, apart=3)


def word_key(text: str) -> str:
    """What two spellings of a word share: its letters and figures in lower case."""
    return _LETTERS.sub("", text.casefold().replace("’", "'")).strip("'_")


def _odds(words: list[WhisperWord]) -> float:
    p = min(max(min(w.probability for w in words), _FLOOR), 1 - _FLOOR)
    return math.log(p / (1 - p))


def takes_second(first: list[WhisperWord], second: list[WhisperWord], weights: Weights) -> bool:
    """Whether the second reader's words go in the place of the first's (either may be none)."""
    if not weights.figures and any(c.isdigit() for w in [*first, *second] for c in w.text):
        return False  # figures are written as the first reader writes them
    if "".join(word_key(w.text) for w in first) == "".join(word_key(w.text) for w in second):
        return False  # the same letters, in other words
    if weights.apart and abs(len(first) - len(second)) >= weights.apart:
        return True
    s = weights.base
    s += weights.second * _odds(second) if second else weights.no_second
    s += weights.first * _odds(first) if first else weights.no_first
    return s > 0


def alike(first: list[WhisperWord], second: list[WhisperWord]) -> float:
    """How many of the words of both readings are the same (0 to 1)."""
    a, b = [word_key(w.text) for w in first], [word_key(w.text) for w in second]
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def timed(words: list[WhisperWord], by: list[WhisperWord], end_sec: float) -> list[WhisperWord]:
    """`words`, a reading without times of speech that ends at `end_sec`, with the times of `by`,
    another reading of it: a word's of the word like it, or of the one in its place; else a share,
    by its letters, of those in its place, or a guess (_LETTER_SEC a letter) beside the words
    around it."""
    a, b = [word_key(w.text) for w in words], [word_key(w.text) for w in by]
    spans: list[tuple[float, float] | None] = [None] * len(words)

    def share(i: int, i2: int, lo: float, hi: float) -> None:
        sizes = [max(1, len(k)) for k in a[i:i2]]
        at = 0
        for k, n in zip(range(i, i2), sizes, strict=True):
            spans[k] = (lo + (hi - lo) * at / sum(sizes), lo + (hi - lo) * (at + n) / sum(sizes))
            at += n

    for _op, i, i2, j, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if i2 - i == j2 - j:
            spans[i:i2] = [(w.start, w.end) for w in by[j:j2]]
        elif i2 > i and j2 > j:
            share(i, i2, by[j].start, max(by[j].start, by[j2 - 1].end))
    i = 0
    while i < len(words):
        if spans[i] is not None:
            i += 1
            continue
        i2 = next((k for k in range(i, len(words)) if spans[k] is not None), len(words))
        need = _LETTER_SEC * sum(max(1, len(k)) for k in a[i:i2])
        before = spans[i - 1][1] if i else None
        after = spans[i2][0] if i2 < len(words) else max(end_sec, before or 0.0)
        lo = before if before is not None else max(0.0, after - need) if i2 < len(words) else 0.0
        share(i, i2, min(lo, after), min(after, lo + need))
        i = i2
    return [replace(w, start=s, end=e) for w, (s, e) in zip(words, spans, strict=True)]


def _places(a: list[str], b: list[str]) -> Iterator[tuple[bool, int, int, int, int]]:
    """Whether a[i:i2] and b[j:j2] are the same, i, i2, j and j2, over both lists in order: words
    in the place of as many others are a place each."""
    for op, i, i2, j, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            yield True, i, i2, j, j2
        elif op == "replace" and i2 - i == j2 - j:
            for k in range(i2 - i):
                yield from _besides_sounds(a, b, i + k, i + k + 1, j + k, j + k + 1)
        else:
            yield from _besides_sounds(a, b, i, i2, j, j2)


def _besides_sounds(
    a: list[str], b: list[str], i: int, i2: int, j: int, j2: int,
) -> Iterator[tuple[bool, int, int, int, int]]:
    """The place a[i:i2], b[j:j2] without the hesitations of the first's that the second has none
    for, which stay: all of them where it wrote nothing, else those at the place's ends."""
    if any(k in _SOUNDS for k in b[j:j2]):
        yield False, i, i2, j, j2
        return
    if j == j2:
        for sound, run in groupby(range(i, i2), key=lambda k: a[k] in _SOUNDS):
            ks = list(run)
            yield sound, ks[0], ks[-1] + 1, j, j
        return
    s, e = i, i2
    while s < e and a[s] in _SOUNDS:
        s += 1
    while e > s and a[e - 1] in _SOUNDS:
        e -= 1
    if s > i:
        yield True, i, s, j, j
    yield False, s, e, j, j2
    if e < i2:
        yield True, e, i2, j2, j2


def merged(first: list[WhisperWord], second: list[WhisperWord], weights: Weights
           ) -> list[tuple[WhisperWord, int | None]]:
    """The words of both readings in order, each with the index of the `first` word it is, or
    stands for (None: the second's alone, with no word of the first in its place)."""
    first = [replace(w) for w in first]
    second = [w for w in second if word_key(w.text)]
    a, b = [word_key(w.text) for w in first], [word_key(w.text) for w in second]
    out: list[tuple[WhisperWord, int | None]] = []
    for same, i, i2, j, j2 in _places(a, b):
        if same or not takes_second(first[i:i2], second[j:j2], weights):
            out.extend((w, i + k) for k, w in enumerate(first[i:i2]))
            continue
        begins = not out or bool(_ENDS.search(out[-1][0].text.strip()))  # a sentence does, here
        mark = _mark(first[i2 - 1].text) if i2 > i else ""
        after = first[i2] if i2 < len(first) else None
        if j == j2:  # the first's words are left out
            if mark and out and not _mark(out[-1][0].text):
                out[-1][0].text = out[-1][0].text.rstrip() + mark
            if begins and after is not None:
                after.text = _cased(after.text, True)
            continue
        if begins and i2 == i and after is not None and j2 < len(second):
            # the first's sentence begins with another word now: the next one's capital is the
            # second reader's to give
            after.text = _cased(after.text, _initial(second[j2].text).isupper())
        if after is None:
            hi = math.inf
        else:
            hi = max(after.start, first[i2 - 1].end) if i2 > i else after.start
        lo = out[-1][0].end if out else 0.0
        if i2 > i:
            lo = min(lo, first[i].start)
        for k, w in enumerate(second[j:j2]):
            text = w.text.strip()
            if k == j2 - j - 1:
                text = _MARK.sub("", text) + mark
            if k == 0 and begins:
                text = _cased(text, True)
            elif k == 0 and i2 > i and _initial(first[i].text).islower() and (
                    j == 0 or _ENDS.search(second[j - 1].text.strip())):
                text = _cased(text, False)  # a sentence of the second's only began here
            start = min(max(w.start, lo), max(lo, hi))
            out.append((replace(w, text=" " + text, start=start,
                                end=max(start, min(w.end, max(lo, hi)))),
                        min(i + k, i2 - 1) if i2 > i else None))
    return out


def _mark(text: str) -> str:
    found = _MARK.search(text.strip())
    return found.group() if found else ""


def _initial(text: str) -> str:
    return next((c for c in text if c.isalpha()), "")


def _cased(text: str, upper: bool) -> str:
    """`text` with its first letter upper or lower case."""
    k = next((k for k, c in enumerate(text) if c.isalpha()), None)
    if k is None:
        return text
    return text[:k] + (text[k].upper() if upper else text[k].lower()) + text[k + 1:]
