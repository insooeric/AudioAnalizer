"""Omnilingual ASR: the languages no other model of the router knows, as models of its ``parakeet``
backend (``fastconformer.MODELS``, ``<repo>#<language>``).

Meta's omniASR CTC 1B v2 (Apache-2.0; hf-audio's safetensors): wav2vec 2.0 of 48 layers under a CTC
head of 10,288 characters, 1,600 languages in one model, which is not told which one it hears. It
writes small letters, no sentence marks (module ``marks`` writes them) and one pass over the audio
(an hour in half a minute on an RTX 3060 laptop). What makes one of its languages a model of its own
here is that a file is given to it for that language alone, and that it writes that language's letters
(``_shut``): else the first letter of a Khmer word may come as a Latin one.

The network is written out here (transformers has it from 5.21 on): layer-normed convolutions over the
samples of a clip, its mean taken off and its variance one, a frame of 20 ms; a convolution over 2.6 s
of frames for where each stands; layers normed before the attention and before the feed-forward net.
scripts/download_models.py stores the 3.9 GB of float32 weights in the 16 bits they run in
(``convert``), with the characters in the file's metadata."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np

from audioanalizer.pipeline.stages import parakeet
from audioanalizer.pipeline.stages import stt_models as M

TOKENIZER = ("tokenizer.json", 453_320,
             "ad1af93a20c047647cbbaeaee9194571785287aa020b92cc4bf73a2c2906d41b")

_HEADS = 16  # what the shapes of the weights do not say
_KERNELS, _STRIDES = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)
_PLACES, _PLACE_GROUPS = 128, 16
_SPECIAL = 4  # ids below: <s>, the blank, </s>, <unk>
_MIN_SAMPLES = 1600  # a shorter clip is padded: it would leave no frame
BATCH_SEC = 60.0  # padded seconds of audio read in one pass (om-conv: 2.6 GB; 120 s: 3.4 GB, no faster)
_PREFIX = "model.audio_tower."
# the script of a language that is not written in Latin letters, as its letters' names begin
_SCRIPTS = {"am": "ETHIOPIC", "ps": "ARABIC", "sd": "ARABIC", "km": "KHMER", "lo": "LAO", "my": "MYANMAR",
            "mn": "CYRILLIC", "tg": "CYRILLIC"}
_UNSPACED = M._UNSPACED_LANGUAGES | {"km"}
# Amharic's bound words, which its transcripts often write apart: "of", "in", "to", "from" ... stand with the
# next word, the object's sign, "also" and "and" with the one before (om-mask, 2026-11-25, FLEURS 100, half
# of the words apart: 51.18 -> 29.0 %, 53 utterances better, two worse)
_BEFORE = {"am": frozenset(("የ", "በ", "ለ", "ከ", "እየ", "የሚ", "እንዲ"))}
_AFTER = {"am": frozenset(("ን", "ም", "ና", "ንና"))}


def convert(weights: Path, tokenizer: bytes, dst: Path) -> None:
    """The published weights in float16 and the tokenizer's characters as the file `dst`."""
    torch = M._torch()
    from safetensors import safe_open
    from safetensors.torch import save_file

    pieces = [piece for piece, _score in json.loads(tokenizer)["model"]["vocab"]]
    with safe_open(str(weights), framework="pt") as f:
        state = {k.removeprefix(_PREFIX): f.get_tensor(k).to(torch.float16)
                 for k in f.keys()}  # noqa: SIM118 - not a dict
    if state["ctc_head.weight"].shape[0] != len(pieces):
        raise ValueError(f"{weights}: {len(pieces)} characters and {state['ctc_head.weight'].shape[0]} outputs")
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    save_file(state, str(part), metadata={"format": "pt", "pieces": json.dumps(pieces)})
    part.replace(dst)


def frames(samples: int) -> int:
    """How many frames the convolutions make of so many samples."""
    for k, s in zip(_KERNELS, _STRIDES, strict=True):
        samples = (samples - k) // s + 1
    return max(0, samples)


def _net(width: int, heads: int, hidden: int, layers: int, conv: int, vocab: int):
    torch = M._torch()
    nn, F = torch.nn, torch.nn.functional

    class Convolution(nn.Module):
        def __init__(self, inputs, kernel, stride):
            super().__init__()
            self.conv, self.layer_norm = nn.Conv1d(inputs, conv, kernel, stride), nn.LayerNorm(conv)

        def forward(self, x):
            return F.gelu(self.layer_norm(self.conv(x).transpose(1, 2)).transpose(1, 2))

    class Subsampling(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_layers = nn.ModuleList(
                Convolution(conv if k else 1, *x)
                for k, x in enumerate(zip(_KERNELS, _STRIDES, strict=True)))
            self.layer_norm, self.projection = nn.LayerNorm(conv), nn.Linear(conv, width)

        def forward(self, wav):
            x = wav[:, None]
            for layer in self.conv_layers:
                x = layer(x)
            return self.projection(self.layer_norm(x.transpose(1, 2)))

    class Places(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(width, width, _PLACES, padding=_PLACES // 2, groups=_PLACE_GROUPS)

        def forward(self, x):
            return F.gelu(self.conv(x.transpose(1, 2))[..., :-1]).transpose(1, 2)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.k_proj, self.v_proj, self.q_proj, self.out_proj = (
                nn.Linear(width, width) for _ in range(4))

        def forward(self, x, inside):
            b, n, _ = x.shape
            q, k, v = (p(x).view(b, n, heads, -1).transpose(1, 2)
                       for p in (self.q_proj, self.k_proj, self.v_proj))
            got = F.scaled_dot_product_attention(q, k, v, attn_mask=inside)
            return self.out_proj(got.transpose(1, 2).reshape(b, n, width))

    class FeedForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.intermediate_dense, self.output_dense = nn.Linear(width, hidden), nn.Linear(hidden, width)

        def forward(self, x):
            return self.output_dense(F.gelu(self.intermediate_dense(x)))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_norm, self.attention = nn.LayerNorm(width), Attention()
            self.final_layer_norm, self.feed_forward = nn.LayerNorm(width), FeedForward()

        def forward(self, x, inside):
            x = x + self.attention(self.layer_norm(x), inside)
            return x + self.feed_forward(self.final_layer_norm(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.subsampling, self.encode_positions = Subsampling(), Places()
            self.layers = nn.ModuleList(Layer() for _ in range(layers))
            self.layer_norm, self.ctc_head = nn.LayerNorm(width), nn.Linear(width, vocab)

        def forward(self, wav, lens):
            """(rows, frames, characters) scores of the clips `wav` (rows, samples), of which each
            row has `lens` frames."""
            x = self.subsampling(wav)
            n, inside = x.shape[1], None
            if int(lens.min()) < n:
                own = torch.arange(n, device=x.device)[None] < lens[:, None]
                x = x * own[..., None]
                inside = own[:, None, None]
            x = x + self.encode_positions(x)
            for layer in self.layers:
                x = layer(x, inside)
            return self.ctc_head(self.layer_norm(x))

    return Net


def _written(piece: str, language: str) -> bool:
    """Whether a text in `language` may have the characters: its script's letters, signs and digits, the
    digits 0 to 9, and whatever is neither."""
    own = _SCRIPTS.get(language, "LATIN")
    for c in piece:
        kind, name = unicodedata.category(c)[0], unicodedata.name(c, "")
        if kind in "LM" and not name.startswith((own, "COMBINING", "MODIFIER")):
            return False
        if kind == "N" and not (c.isascii() or own in name):
            return False
    return True


class _Characters:
    """The tokenizer ``Parakeet._transcript`` asks for a text."""

    def __init__(self, pieces: list[str]):
        self._pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join("".join(self._pieces[k] for k in ids).replace("▁", " ").split())


class OmniAsr(parakeet.Parakeet):
    _frame_sec = 0.02
    _batch_sec = BATCH_SEC
    _shortest = 3  # a character is written at the one or two frames it is surest in

    def __init__(self, net, pieces: list[str], device: str, dtype, language: str = ""):
        # its own: no transducer
        self.net, self.device, self.dtype = net, device, dtype
        self._unspaced = language in _UNSPACED
        self._before, self._after = (x.get(language, frozenset()) for x in (_BEFORE, _AFTER))
        self._pieces = ["▁" if p == " " else p for p in pieces]
        self.tok = _Characters(self._pieces)
        # the characters no text in `language` has
        self._shut = [k for k, p in enumerate(pieces) if language and k >= _SPECIAL and not _written(p, language)]

    @classmethod
    def load(cls, path: Path, language: str, *, device: str) -> OmniAsr:
        torch = M._torch()
        from safetensors import safe_open

        from audioanalizer import _fastload

        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32

        def made(_key: str, v):
            return v.to(dtype)

        with safe_open(str(path), framework="pt") as f:
            pieces = json.loads((f.metadata() or {}).get("pieces", "[]"))
        if not pieces:
            raise ValueError(f"{path}: no characters in its metadata (``omniasr.convert``)")
        state = _fastload.read_file(str(path), device, made)
        if state is None:
            with safe_open(str(path), framework="pt", device=device) as f:
                state = {k: made(k, f.get_tensor(k)) for k in f.keys()}  # noqa: SIM118 - not a dict
        vocab, width = state["ctc_head.weight"].shape
        hidden = state["layers.0.feed_forward.intermediate_dense.weight"].shape[0]
        layers = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("layers."))
        with torch.device("meta"):
            net = _net(width, _HEADS, hidden, layers, len(state["subsampling.layer_norm.weight"]), vocab)()
        net.load_state_dict(state, strict=True, assign=True)
        return cls(net.eval(), pieces, device, dtype, language)

    def _transcript(self, tokens: list[parakeet._Token]) -> M.LlmTranscript:
        got = super()._transcript(tokens)
        if self._before and got.words:
            got.words = _bound(got.words, self._before, self._after)
            got.text = "".join(w.text for w in got.words).strip()
        return got

    def _batch(self, clips: list[np.ndarray]) -> list[list[parakeet._Token]]:
        torch = M._torch()
        wide = max(_MIN_SAMPLES, *(len(c) for c in clips))
        wav = np.zeros((len(clips), wide), dtype=np.float32)
        for row, c in zip(wav, clips, strict=True):
            c = np.asarray(c, dtype=np.float32)
            if len(c):
                row[: len(c)] = (c - c.mean()) / np.sqrt(c.var() + 1e-7)
        own = [frames(max(_MIN_SAMPLES, len(c))) for c in clips]
        with torch.inference_mode():
            scores = self.net(torch.from_numpy(wav).to(self.device, self.dtype),
                              torch.tensor(own, device=self.device))
            lp = scores.float().log_softmax(-1)
            if self._shut:
                lp[..., self._shut] = float("-inf")
            lp, best = lp.max(-1)
            lp, best = lp.cpu().numpy(), best.cpu().numpy()
        return [_collapsed(best[i, :n], lp[i, :n]) for i, n in enumerate(own)]


def _bound(words: list[M.WhisperWord], before: frozenset[str], after: frozenset[str]) -> list[M.WhisperWord]:
    """`words` with each of `before` written with the next word, each of `after` with the one before."""
    out: list[M.WhisperWord] = []
    open_ = False  # the last word goes on
    for w in words:
        bare = w.text.strip()
        if out and (open_ or bare in after):
            was = out[-1]
            probs = [p for p in (was.probability, w.probability) if p is not None]
            out[-1] = replace(was, text=was.text.rstrip() + bare, end=w.end,
                              probability=sum(probs) / len(probs) if probs else None)
            open_ = open_ and bare in before
        else:
            out.append(w)
            open_ = bare in before
    return out


def _collapsed(best: np.ndarray, lp: np.ndarray) -> list[parakeet._Token]:
    """The characters of a clip's frames: each run of one (but the blank) is one, as sure as at its
    surest frame."""
    out: list[parakeet._Token] = []
    at = 0
    for k, run in groupby(best.tolist()):
        n = len(list(run))
        if k >= _SPECIAL:
            out.append((k, at, n, float(lp[at:at + n].max())))
        at += n
    return out
