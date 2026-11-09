"""Thai word segmentation: dictionary maximal matching over character clusters.

Written for this project (no PyThaiNLP code; the pythainlp wheel ships CC-BY-SA data).
Only the word list comes from PyThaiNLP: ``words_th.txt``, which the project releases
under CC0-1.0 (pythainlp/corpus/corpus_license.md). scripts/download_models.py fetches it
into the models directory; without it `segmenter()` returns None and Thai falls back to
per-grapheme tokens.

Method:
1. Character clusters. A word boundary may not fall before a combining mark (above /
   below vowels, tone marks, the karan), before a following vowel (sara a, aa, am,
   lakkhangyao) or the repetition / abbreviation marks, nor after a leading vowel
   (sara e, ae, o, ai maimuan, ai maimalai). These are the cluster rules that matter for
   counting words; anything finer is left to the dictionary.
2. Dynamic programming over the cluster boundaries. Each step is either a dictionary
   word or one unknown cluster. The best path covers the fewest characters with unknown
   clusters, then uses the fewest tokens (maximal matching).
3. Adjacent unknown clusters merge into one token, so an out-of-vocabulary name stays
   one word instead of falling apart into letters.
Runs of other scripts (Latin, digits) inside Thai text become words of their own.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

WORDS_FILE = "words_th.txt"
WORDS_URL = (  # CC0-1.0; pinned to a release tag so the list cannot change under a cache
    "https://raw.githubusercontent.com/PyThaiNLP/pythainlp/v5.4.0/pythainlp/corpus/words_th.txt"
)
WORDS_BYTES = 1_520_247  # size at v5.4.0 (62,107 lines)
WORDS_SHA256 = "35f65d43ea83b5b981134d5edc3b9afcb64b4ba96146900fc4d312f2940c3265"

_THAI = re.compile(r"[ก-๛]+")
_OTHER_WORD = re.compile(r"[^\W_]+(?:[.,'’][^\W_]+)*")
_LEADING_VOWELS = frozenset("เแโใไ")  # เ แ โ ใ ไ
_NO_BREAK_BEFORE = frozenset(
    "ะาำๅ"  # sara a, sara aa, sara am, lakkhangyao
    "ๆฯ"  # mai yamok (repetition), paiyannoi (abbreviation)
    "ัิีึืฺุู"  # above / below vowels, phinthu
    "็่้๊๋์ํ๎"  # maitaikhu, tone marks, karan, ...
)


def words_path(models_dir: Path | None = None) -> Path:
    if models_dir is None:
        from audioanalizer.config import default_models_dir

        models_dir = default_models_dir()
    return Path(models_dir) / "lexicons" / WORDS_FILE


def load_words(path: Path) -> frozenset[str]:
    with open(path, encoding="utf-8") as f:
        return frozenset(w for w in (line.strip() for line in f) if w and not w.startswith("#"))


class ThaiSegmenter:
    def __init__(self, words: frozenset[str] | set[str]):
        self.words = frozenset(words)
        self.max_len = max((len(w) for w in self.words), default=1)

    def __call__(self, text: str) -> list[str]:
        out: list[str] = []
        pos = 0
        for m in _THAI.finditer(text):
            out.extend(_OTHER_WORD.findall(text[pos:m.start()]))
            out.extend(self.segment_run(m.group()))
            pos = m.end()
        out.extend(_OTHER_WORD.findall(text[pos:]))
        return out

    def segment_run(self, run: str) -> list[str]:
        """Segment one run of Thai characters (no spaces)."""
        bounds = cluster_boundaries(run)
        n = len(bounds)
        inf = (len(run) + 1, len(run) + 1)
        best: list[tuple[int, int]] = [inf] * n  # (unknown characters, tokens) to reach bounds[k]
        back: list[tuple[int, bool]] = [(-1, False)] * n  # (previous k, step was unknown)
        best[0] = (0, 0)
        for k in range(n - 1):
            if best[k] == inf:
                continue
            unknown, tokens = best[k]
            start = bounds[k]
            # one unknown cluster
            nxt = k + 1
            cand = (unknown + bounds[nxt] - start, tokens + 1)
            if cand < best[nxt]:
                best[nxt], back[nxt] = cand, (k, True)
            # dictionary words starting here and ending on a cluster boundary
            limit = min(len(run), start + self.max_len)
            for j in range(k + 1, n):
                end = bounds[j]
                if end > limit:
                    break
                if run[start:end] in self.words:
                    cand = (unknown, tokens + 1)
                    if cand < best[j]:
                        best[j], back[j] = cand, (k, False)
        steps: list[tuple[int, int, bool]] = []
        k = n - 1
        while k > 0:
            prev, unknown = back[k]
            steps.append((bounds[prev], bounds[k], unknown))
            k = prev
        steps.reverse()
        out: list[str] = []
        merged_unknown = False
        for start, end, unknown in steps:
            if unknown and merged_unknown:
                out[-1] += run[start:end]
            else:
                out.append(run[start:end])
            merged_unknown = unknown
        return out


def cluster_boundaries(run: str) -> list[int]:
    """Offsets in `run` where a word may start or end (always 0 and len(run))."""
    bounds = [0]
    for i in range(1, len(run)):
        if run[i] in _NO_BREAK_BEFORE or run[i - 1] in _LEADING_VOWELS:
            continue
        bounds.append(i)
    if run:
        bounds.append(len(run))
    return bounds


@cache
def segmenter(models_dir: str | None = None) -> Callable[[str], list[str]] | None:
    """The segmenter over the downloaded word list, or None when the list is missing."""
    path = words_path(Path(models_dir) if models_dir else None)
    if not path.is_file():
        return None
    words = load_words(path)
    return ThaiSegmenter(words) if words else None
