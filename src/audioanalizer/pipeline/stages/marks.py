"""Sentence marks for the text of a model that writes none (``stt.marks_model``; IndicConformer, and
NVIDIA's of Kazakh and omniASR, whose sentences get their capital letters too).

Horizon-Labs' punctuation-restoration-base (Apache-2.0, a fine-tune of mmBERT, MIT): transformers'
ModernBERT, which names the mark after every word of a text ("0" for none, ".", ",", "?", "-", ":"),
in 88 languages. It only names marks: no word is changed. Colons and dashes, which it names less well,
are not written. Nothing of the repository's own code runs: the vocabulary of its tokenizer and its
weights alone, which scripts/download_models.py puts into one file (``convert``).

What it names most would end sentences too often (pm-read, 2026-11-25, IndicConformer's text of 1,300
FLEURS utterances in thirteen languages: 42 of 100 of its sentence ends inside an utterance are one, 88
of 100 of those there are found): a sentence ends where it is surer than _END of a full stop or a question
mark, a comma stands where it is surer than _ANY of any of the three. Set on half of the utterances, on
the other half sentence ends F1 56.9 -> 63.0, commas 44.6 -> 52.8; Qwen3-ASR's own in Hindi are 63.4 and
57.3, Rumble's 52.6 and 48.8, where these are 79.2 and 58.7."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from audioanalizer.pipeline.base import SttSegment, SttWord
from audioanalizer.pipeline.stages import fastconformer
from audioanalizer.pipeline.stages import stt_models as M


@dataclass(frozen=True)
class Checkpoint:
    revision: str
    nbytes: int
    sha256: str
    beside: tuple[tuple[str, int, str], ...]  # the tokenizer and the config: name, bytes, SHA-256


CHECKPOINTS = {"Horizon-Labs/punctuation-restoration-base": Checkpoint(
    "a2994c980305accc9734691cdfe3fd3884fd6407", 1_230_153_736,
    "e1888f2b9196f54b2f6ba131a80b2f6e88e6d3d71cdbc1bae945736f48f30f5a",
    (("tokenizer.json", 34_363_286, "f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a"),
     ("config.json", 2111, "435999731dee57466afdb0268d86a1986e3517eedefa9e6d1ebe6033f7a25115")))}

_PIECES, _NUL = "vocabulary", chr(0)  # the tensor of the vocabulary's text, what parts its tokens
_WINDOW, _BESIDE = 400, 50  # tokens read at once, and how many of them at each end only for the others
_ROWS = 32
_END, _ANY = 0.7, 0.3
# what is written for them in a language where it is another sign
STOP = {"as": "।", "bn": "।", "hi": "।", "ne": "।", "or": "।", "pa": "।", "ur": "۔", "am": "።"}
COMMA = {"ur": "،", "sd": "،", "ps": "،", "am": "፣"}
QUESTION = {"ur": "؟", "sd": "؟", "ps": "؟"}
# A word said this long after the one before it, or by another speaker, begins a text of its own
_PAUSE_SEC = 2.0


def written(mark: str, lang: str) -> str:
    """The sign `lang` has for a mark."""
    return {".": STOP, ",": COMMA, "?": QUESTION}.get(mark, {}).get(lang, mark)


def wanting(seg: SttSegment) -> bool:
    """Whether a model that writes no marks wrote `seg`."""
    own = fastconformer.MODELS.get((seg.model or "").removeprefix("parakeet:"))
    return bool(seg.words) and own is not None and not own.marks


def url(repo: str, name: str = "model.safetensors") -> str:
    return f"https://huggingface.co/{repo}/resolve/{CHECKPOINTS[repo].revision}/{name}"


def weights_path(models_dir: Path, repo: str) -> Path:
    """The file ``convert`` makes of the model."""
    return models_dir / "marks" / (repo.split("/")[-1] + ".safetensors")


def convert(weights: Path, tokenizer: bytes, config: bytes, dst: Path) -> None:
    """The published weights in bfloat16 with the vocabulary of the tokenizer (its tokens by number, a
    NUL between two) and the config as the file `dst`: half as much to read, and no 34 MB of JSON, whose
    half a million merges ``Pieces`` goes without."""
    torch = M._torch()
    from safetensors import safe_open
    from safetensors.torch import save_file

    vocab = json.loads(tokenizer)["model"]["vocab"]
    pieces = sorted(vocab, key=vocab.get)
    if [vocab[p] for p in pieces] != list(range(len(pieces))) or any(_NUL in p for p in pieces):
        raise ValueError(f"{weights}: a vocabulary that is no list")
    with safe_open(str(weights), framework="pt") as f:
        state = {k: f.get_tensor(k).to(torch.bfloat16).contiguous() for k in f.keys()}  # noqa: SIM118
    state[_PIECES] = torch.frombuffer(bytearray(_NUL.join(pieces).encode("utf-8")), dtype=torch.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    save_file(state, str(part), metadata={"format": "pt", "config": json.dumps(json.loads(config))})
    part.replace(dst)


class Pieces:
    """The tokens of a SentencePiece BPE (Gemma's), of its vocabulary alone: the two neighbours that make
    the token of the lowest number are made one, as long as two make one. That is what the tokenizers
    library does with the merges, which are every pair of tokens that makes one, in the order of what
    it makes (marks-diff, 2026-11-25). Every word, the first one too, begins with a "▁" (Metaspace)."""

    def __init__(self, vocab: dict[str, int]):
        self._vocab = vocab
        self._known: dict[str, list[int]] = {}

    def token_to_id(self, piece: str) -> int:
        return self._vocab[piece]

    def tokens(self, words: list[str]) -> tuple[list[int], dict[int, int]]:
        """The tokens of `words` as one text, and which word each of their last tokens ends."""
        ids: list[int] = []
        ends: dict[int, int] = {}
        for k, w in enumerate(words):
            piece = "▁" + w
            got = self._known.get(piece)
            if got is None:
                got = self._known[piece] = self._tokens(piece)
            ids += got
            if got:
                ends[len(ids) - 1] = k
        return ids, ends

    def _tokens(self, word: str) -> list[int]:
        out: list[int] = []
        parts: list[str] = []
        for c in word:
            if c in self._vocab:
                parts.append(c)
                continue
            out += self._merged(parts)  # up to a character that is no token: the bytes of it
            out += [self._vocab[f"<0x{b:02X}>"] for b in c.encode("utf-8")]
            parts = []
        return out + self._merged(parts)

    def _merged(self, parts: list[str]) -> list[int]:
        get = self._vocab.get
        ids = [self._vocab[p] for p in parts]
        while len(parts) > 1:
            best, at = None, 0
            for k in range(len(parts) - 1):
                i = get(parts[k] + parts[k + 1])
                if i is not None and (best is None or i < best):
                    best, at = i, k
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
            ids[at:at + 2] = [best]
        return ids


class Library:
    """The same by the tokenizers library, for a model that has no converted file."""

    def __init__(self, tokenizer):
        self._tok = tokenizer

    def token_to_id(self, piece: str) -> int:
        return self._tok.token_to_id(piece)

    def tokens(self, words: list[str]) -> tuple[list[int], dict[int, int]]:
        enc = self._tok.encode(" ".join(words), add_special_tokens=False)
        word_at: list[int | None] = []  # of every character of the text (None: the space between two)
        for k, w in enumerate(words):
            word_at += [k] * len(w) + [None]
        ends: dict[int, int] = {}
        for k, (a, b) in enumerate(enc.offsets):
            if b > a and word_at[b - 1] is not None:  # (a "▁" alone is the next word's)
                ends[word_at[b - 1]] = k
        return list(enc.ids), {k: w for w, k in ends.items()}


class Marker:
    def __init__(self, pieces: Pieces | Library, model, device: str):
        self.pieces, self.model, self.device = pieces, model, device
        self._begin, self._end = pieces.token_to_id("<bos>"), pieces.token_to_id("<eos>")
        self._pad = pieces.token_to_id("<pad>")
        labels = [str(model.config.id2label[k]) for k in range(int(model.config.num_labels))]
        self._of = [labels.index(x) for x in (".", ",", "?")]

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Marker:
        """`repo`: its converted file, or what it publishes where there is none (a local folder)."""
        _torch, dtype = M._runtime(device)
        from transformers import ModernBertForTokenClassification

        made = weights_path(cache_dir.parent, repo)
        if made.is_file() and not Path(repo).is_dir():
            return cls._converted(made, ModernBertForTokenClassification, device, dtype)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        local = Path(repo) / "tokenizer.json"
        path = local if local.is_file() else hf_hub_download(
            repo, "tokenizer.json", cache_dir=str(cache_dir), local_files_only=offline)
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        model = M._from_pretrained(ModernBertForTokenClassification, repo, device, dtype=dtype,
                                   attn_implementation="sdpa", **M._pretrained_kwargs(cache_dir, offline))
        return cls(Library(tokenizer), model.eval(), device)

    @classmethod
    def _converted(cls, path: Path, kind, device: str, dtype) -> Marker:
        torch = M._torch()
        from safetensors import safe_open

        from audioanalizer import _fastload, _metainit

        def of(key: str, v):
            return v if key == _PIECES else v.to(dtype)

        with safe_open(str(path), framework="pt") as f:
            config = json.loads((f.metadata() or {})["config"])
        state = _fastload.read_file(str(path), device, of)
        if state is None:
            with safe_open(str(path), framework="pt", device=device) as f:
                state = {k: of(k, f.get_tensor(k)) for k in f.keys()}  # noqa: SIM118 - not a dict
        text = state.pop(_PIECES).cpu().numpy().tobytes().decode("utf-8")
        _metainit.install()
        with torch.device("meta"), _metainit.making():
            model = kind._from_config(kind.config_class.from_dict(config), attn_implementation="sdpa")
        model.load_state_dict(state, strict=True, assign=True)
        for m in model.modules():  # the tables of positions, which no file holds, were made on the CPU
            for name, b in m._buffers.items():
                if b is not None:
                    m._buffers[name] = b.to(device)
        return cls(Pieces({p: k for k, p in enumerate(text.split(_NUL))}), model.eval(), device)

    def marks(self, texts: list[list[str]]) -> list[list[str]]:
        """The mark after each word of each text (words without whitespace): ".", ",", "?" or "" for
        none. A text's last word ends a sentence."""
        out = [[""] * len(words) for words in texts]
        rows: list[tuple[int, list[int], dict[int, int]]] = []  # text, tokens, token -> the word it ends
        for t, words in enumerate(texts):
            ids, ends = self.pieces.tokens(words)
            for lo in self._starts(len(ids)):
                hi = min(len(ids), lo + _WINDOW)
                first = lo + _BESIDE if lo else 0
                last = hi - _BESIDE if hi < len(ids) else hi
                rows.append((t, ids[lo:hi], {k - lo: w for k, w in ends.items() if first <= k < last}))
        order = sorted(range(len(rows)), key=lambda k: -len(rows[k][1]))
        for s in range(0, len(order), _ROWS):
            part = [rows[k] for k in order[s:s + _ROWS]]
            for (t, _ids, ends), heard in zip(part, self._probs([x[1] for x in part]), strict=True):
                for k, w in ends.items():
                    out[t][w] = _named(*heard[k], last=w == len(texts[t]) - 1)
        return out

    @staticmethod
    def _starts(n: int) -> list[int]:
        """Where the windows over `n` tokens begin: each token is in the inner part of one of them."""
        starts = [0]
        while starts[-1] + _WINDOW < n:
            starts.append(starts[-1] + _WINDOW - 2 * _BESIDE)
        return starts

    def _probs(self, rows: list[list[int]]) -> list[list[list[float]]]:
        """Of each token of each row the probabilities of a full stop, a comma and a question mark after it."""
        torch = M._torch()
        n = max(map(len, rows)) + 2
        ids = torch.full((len(rows), n), self._pad, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, row in enumerate(rows):
            x = [self._begin, *row, self._end]
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        with torch.inference_mode():
            logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
            probs = logits.float().softmax(-1)[..., self._of].cpu().tolist()
        return [p[1:len(x) + 1] for p, x in zip(probs, rows, strict=True)]


def _named(stop: float, comma: float, question: float, *, last: bool) -> str:
    if last or stop + question >= _END:
        return "?" if question > stop else "."
    return "," if stop + comma + question >= _ANY else ""


def texts_of(segments: list[SttSegment], speaker_at=None) -> list[list[tuple[SttSegment, SttWord]]]:
    """The words of `segments` (in time order, those to be marked) as the texts they make: a text
    ends where the language changes, where the next word is _PAUSE_SEC away and where another
    speaker (`speaker_at` of a word's times; None: nobody knows) says it."""
    out: list[list[tuple[SttSegment, SttWord]]] = []
    before: tuple[SttSegment, SttWord] | None = None
    who = None
    for seg in segments:
        for w in seg.words:
            now = speaker_at(w.start_sec, w.end_sec) if speaker_at is not None else None
            if (before is None or before[0].language != seg.language
                    or w.start_sec - before[1].end_sec >= _PAUSE_SEC
                    or now is not None and who is not None and now != who):
                out.append([])
            out[-1].append((seg, w))
            before = (seg, w)
            who = now or who
    return out


def mark(segments: list[SttSegment], marker, speaker_at=None) -> int:
    """Writes the marks `marker` names into the words of `segments` and their raw text, with a capital
    letter after a sentence's end where the script has any, and gives the segments the text of their
    words; how many marks. A word that has a mark keeps it."""
    texts = texts_of(segments, speaker_at)
    n = 0
    for text, named in zip(texts, marker.marks([[w.text for _seg, w in text] for text in texts]), strict=True):
        begins = True
        for (seg, w), name in zip(text, named, strict=True):
            sign = written(name, seg.language)
            if begins:
                w.text = w.text[:1].upper() + w.text[1:]
                if w.raw is not None:
                    at = len(w.raw) - len(w.raw.lstrip())
                    w.raw = w.raw[:at] + w.raw[at:at + 1].upper() + w.raw[at + 1:]
            begins = name in (".", "?")
            if not sign or not w.text[-1:].isalnum() and not _letter(w.text[-1:]):
                continue
            w.text += sign
            if w.raw is not None:
                w.raw = w.raw.rstrip() + sign
            n += 1
    for seg in segments:
        if seg.words:
            seg.text = "".join(w.raw or "" for w in seg.words).strip() or " ".join(w.text for w in seg.words)
    return n


def _letter(c: str) -> bool:
    """A sign that belongs to a letter (a vowel sign, a virama) or a percent sign."""
    import unicodedata

    return bool(c) and (unicodedata.category(c)[0] == "M" or c in "%°")
