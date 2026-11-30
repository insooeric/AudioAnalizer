"""Word times of a speech LLM from the CTC head it was trained with beside its decoder.

Reson8/Rumble-2-Flash (Apache-2.0, a Qwen3-ASR of 0.8 B) publishes such a head: one linear layer
over its audio encoder's output, whose classes are the first 99,630 ids of Qwen3-ASR's vocabulary
and a blank, thirteen frames to a second of audio. It writes worse than the decoder (25 to 41 of
100 tokens are other ones), but the decoder's own text, aligned with its scores, is timed by it in
every language the model writes, where Qwen3-ForcedAligner covers eleven and any other text was
timed by Whisper. Against that aligner in the languages both cover (ctc-times2, 2026-11-24, 50
FLEURS utterances each): starts 0.06 s apart in the mean in German, Spanish and French, 0.07 in
English, 0.08 in Korean, ends 0.06 to 0.10, with the two constants below.

The path that aligns a text does not depend on what the scores of a frame are divided by, so only
the rows of the text's own tokens and the blank are read: the head (357 MB) stays on disk, and
takes no memory on the GPU. Neither does it matter who wrote the text: the words Qwen3-ASR 1.7B
writes by Rumble's drafts (module ``drafts``) are timed by what Rumble heard (``Timer``), in the
languages the forced aligner does not cover."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from audioanalizer.pipeline.stages import stt_models as M

FILE = "ctc/ctc_head.safetensors"  # in the model's repo
_FRAMES = 13  # of the encoder's output, to a second of audio
_FRAME_SEC = 0.08  # each but a second's last one, which is half as long
# A token's frames are where the head is sure of it, some way into it: a word begins this much
# before its first one, and ends this much after its last one (or where the next word begins)
_BEFORE_SEC = 0.04
_AFTER_SEC = 0.16
_CROWDED = 0.6  # tokens to a frame, above which a frame is taken for two (CTC writes one a frame)


class Head:
    """The head's weights on disk."""

    def __init__(self, path: Path):
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            info = json.loads(f.read(n))

        def mapped(name: str) -> np.memmap:
            if info[name]["dtype"] != "F32":
                raise ValueError(f"{path}: {name} is {info[name]['dtype']}")
            return np.memmap(path, dtype="<f4", mode="r", shape=tuple(info[name]["shape"]),
                             offset=8 + n + info[name]["data_offsets"][0])

        self._weight, self._bias = mapped("weight"), mapped("bias")
        self.blank = len(self._bias) - 1

    @classmethod
    def beside(cls, repo: str, cache_dir: Path) -> Head | None:
        """The head of a model (a folder, or a repo in the cache); None when it has none here."""
        if Path(repo).is_dir():
            path = Path(repo) / FILE
            return cls(path) if path.is_file() else None
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(repo, FILE, cache_dir=cache_dir)
        return cls(Path(found)) if isinstance(found, str) else None

    def spans(self, hidden: np.ndarray, ids: list[int]) -> list[tuple[int, int]] | None:
        """The first and last frame of `hidden` (frames, width) of each token of a text; None for
        none, or more than the frames can hold."""
        if not ids or not len(hidden):
            return None
        known = sorted({i for i in ids if i < self.blank})
        rows = np.asarray([*known, self.blank])
        scores = hidden.astype(np.float32) @ self._weight[rows].T + self._bias[rows]
        at = {i: k for k, i in enumerate(known)}
        # a token the head does not know: whatever of the text is likeliest there
        wild = scores[:, :-1].max(axis=1) if known else np.zeros(len(scores), np.float32)
        tokens = np.stack([scores[:, at[i]] if i in at else wild for i in ids], axis=1)
        twice = len(ids) > _CROWDED * len(hidden)
        if twice:
            tokens, blank = np.repeat(tokens, 2, axis=0), np.repeat(scores[:, -1], 2)
        else:
            blank = scores[:, -1]
        got = _viterbi(tokens, blank, ids)
        return [(a // 2, b // 2) for a, b in got] if got and twice else got


def _viterbi(tokens: np.ndarray, blank: np.ndarray, ids: list[int]
             ) -> list[tuple[int, int]] | None:
    """The first and last frame of every token on the best CTC path through the text `ids`:
    `tokens` (frames, tokens) its tokens' scores, `blank` (frames)."""
    n, k = tokens.shape
    s = 2 * k + 1  # the blanks around the tokens, and the tokens
    score = np.empty((n, s), dtype=np.float32)
    score[:, 0::2] = blank[:, None]
    score[:, 1::2] = tokens
    skip = np.zeros(s, dtype=bool)  # the blank before a token may be left out, but not between two
    skip[3::2] = np.asarray(ids[1:]) != np.asarray(ids[:-1])  # of the same token
    best = np.full(s, -np.inf, dtype=np.float32)
    best[:2] = score[0, :2]
    back = np.zeros((n, s), dtype=np.int8)
    one, two = np.full(s, -np.inf, np.float32), np.full(s, -np.inf, np.float32)
    for i in range(1, n):
        one[1:] = best[:-1]
        two[2:] = np.where(skip[2:], best[:-2], -np.inf)
        top = np.maximum(np.maximum(best, one), two)
        back[i] = np.where(top == best, 0, np.where(top == one, 1, 2))
        best = top + score[i]
    j = s - 1 if best[s - 1] >= best[s - 2] else s - 2
    if not np.isfinite(best[j]):
        return None
    path = np.empty(n, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        path[i] = j
        j -= int(back[i, j])
    first, last = np.full(s, -1), np.full(s, -1)
    last[path] = np.arange(n)
    first[path[::-1]] = np.arange(n)[::-1]
    return list(zip(first[1::2].tolist(), last[1::2].tolist(), strict=True))


def second(frame: int) -> float:
    """Where a frame begins."""
    return frame // _FRAMES + (frame % _FRAMES) * _FRAME_SEC


def part(drafted: M.Drafted, start: float, end: float) -> M.Drafted | None:
    """What was heard of a clip from `start` to `end` (s); None where nothing was kept of it."""
    if drafted.heard is None:
        return None
    first, last = (int(x) * _FRAMES + min(_FRAMES - 1, int((x - int(x) + 1e-6) / _FRAME_SEC)) for x in (start, end))
    heard = drafted.heard[first:last + 1]
    return M.Drafted("", heard, at=second(first) - start) if len(heard) else None


def words(head: Head, hidden: np.ndarray, ids: list[int], tokenizer, *, unspaced: bool
          ) -> list[M.WhisperWord] | None:
    """The words of the text `ids` (its tokens: no special one among them), timed by `hidden`,
    what the audio encoder made of the clip (frames, width); None when they cannot be. A word is
    what is between two spaces, in a language without any (`unspaced`) a character or what a
    token says, but for Latin letters and digits."""
    spans = head.spans(hidden, ids)
    if spans is None:
        return None
    groups: list[tuple[list[int], list[tuple[int, int]]]] = []
    said, whole = "", True
    for i, span in zip(ids, spans, strict=True):
        piece = tokenizer.decode([i])
        apart = piece[:1].isspace() or unspaced and whole and not M.goes_on(said, piece)
        if not groups or apart:
            groups.append(([], []))
        groups[-1][0].append(i)
        groups[-1][1].append(span)
        said = tokenizer.decode(groups[-1][0])
        whole = not said.endswith("�")  # a character of more tokens than one
    out: list[M.WhisperWord] = []
    before = ""  # what comes before the first word
    for tokens, frames in groups:
        text = tokenizer.decode(tokens)
        solid = [f for i, f in zip(tokens, frames, strict=True) if _solid(tokenizer.decode([i]))]
        if any(c.isalnum() for c in text):
            solid = solid or frames
            start = max(0.0, second(solid[0][0]) - _BEFORE_SEC)
            out.append(M.WhisperWord(before + text, start, second(solid[-1][1] + 1), None))
            before = ""
        elif out:  # a dash between spaces: with the word before it
            out[-1].text += text
        else:
            before += text
    for k, word in enumerate(out):
        limit = out[k + 1].start if k + 1 < len(out) else float("inf")
        word.end = max(word.start, min(limit, word.end + _AFTER_SEC))
    return out or None


class Timer:
    """The words of any text, timed by what the audio encoder of a model with a head (its
    `tokenizer`) made of the clip; None when they cannot be. The model itself may be gone."""

    def __init__(self, head: Head, tokenizer):
        self._head, self._tokenizer = head, tokenizer

    def __call__(self, text: str, heard: np.ndarray, *, unspaced: bool) -> list[M.WhisperWord] | None:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        got = words(self._head, heard, ids, self._tokenizer, unspaced=unspaced)
        return got if got and "".join(w.text for w in got).strip() == text.strip() else None


def _solid(piece: str) -> bool:
    """Whether a token says something: not punctuation alone (part of a character does)."""
    return "�" in piece or any(c.isalnum() for c in piece)
