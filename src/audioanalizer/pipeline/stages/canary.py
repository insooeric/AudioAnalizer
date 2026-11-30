"""Canary: the second reader of what Parakeet reads in the smaller European languages
(``stt.second_readers``).

NVIDIA's canary-1b-v2 (CC-BY-4.0): Parakeet's kind of FastConformer encoder (32 layers) under a
Transformer decoder of 8 layers, 25 European languages, told which one it hears, cased and
punctuated text without times. Run as transformers' own ``CanaryForConditionalGeneration`` from
safetensors, no remote code; scripts/download_models.py stores the 3.9 GB of float32 weights as
the bfloat16 the model runs in on a GPU (``convert``). It runs in bfloat16, not float16: cuDNN
takes 260 to 330 ms over a depthwise float16 convolution of a shape it has not seen, and every
batch's is one (conv-cold, 2026-11-24: an encoder pass 1.5 s instead of 0.3).

Alone it reads Danish, Finnish, Croatian, Lithuanian, Latvian, Romanian, Slovene or Swedish a fifth
to two fifths better than Parakeet, and Spanish, French, Italian, Polish, Russian or Ukrainian
worse; where the two are read as one (``readings.merged``) the text is better than either. As a
decoder that writes on from what it wrote, it can write what nobody said or stop short: the words
of a clip it does not finish within its room are none (``_room``).

The features are Parakeet's (``Parakeet._features``). The decoder runs here, a step at a time
over its own weights with the attention keys and values of the steps before in fixed tensors:
transformers' ``generate`` was four fifths of the model's time (cn-read, 2026-11-24)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audioanalizer.pipeline.stages import parakeet
from audioanalizer.pipeline.stages import stt_models as M

LANGUAGES = parakeet.LANGUAGES
_KNOWN_AS = {"bs": "hr"}  # what it is told for a language whose name it does not know

_SR = 16000
_MIN_SAMPLES = 1600  # a shorter clip is padded: it would leave no encoder frame
BATCH_SEC = 300.0  # padded seconds of audio read in one pass
# ... and through the encoder's first convolutions, whose outputs of 300 s are a gigabyte
SUBSAMPLED_SEC = 60.0
_LOOK = 8  # steps between two looks at whether every clip is done
# What a clip may be written in: this many tokens, and as many more a second
_ROOM, _ROOM_PER_SEC = 24, 10
# the prompt, as the model's chat_template.jinja makes it: no emotion, the language heard and
# written, punctuation and capitals, numbers as they are said, no times, no speakers
_PROMPT = ("<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", "<|{0}|>", "<|{0}|>",
           "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>")


@dataclass(frozen=True)
class Checkpoint:
    revision: str
    nbytes: int
    sha256: str
    beside: tuple[tuple[str, int, str], ...]  # the other files: name, bytes, SHA-256


CHECKPOINTS = {"nvidia/canary-1b-v2": Checkpoint(
    "d455706339a6b32e1aa40f82c713a482a0c938e2", 3_916_173_816,
    "4f6d381f6a939b95e9f8516212148b701e9b3805d26462c4c3e9e34f3d89b6f8",
    (("config.json", 1591, "e6818410f7dd0a460a4f09324d5fb4ec76b64410416e1ce172e06658335b2aa2"),
     ("tokenizer.json", 2_189_980,
      "286dd42a7b27e15332195df556c2df6d383bb4c4869774b055e1666a72e6bc64")))}


def url(repo: str, name: str = "model.safetensors") -> str:
    return f"https://huggingface.co/{repo}/resolve/{CHECKPOINTS[repo].revision}/{name}"


def weights_path(models_dir: Path, repo: str) -> Path:
    """The weights ``convert`` wrote; config.json and tokenizer.json are beside them."""
    return models_dir / "canary" / repo.split("/")[-1] / "model.safetensors"


def convert(src: Path, beside: dict[str, bytes], dst: Path) -> None:
    """The weights `src` in bfloat16 and the files `beside` them as the folder of `dst`
    (``weights_path``), which is written last."""
    torch = M._torch()
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(src), framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 - no dict
        for k, v in state.items():
            if v.is_floating_point():
                state[k] = v.to(torch.bfloat16)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for name, data in beside.items():
        (dst.parent / name).write_bytes(data)
    part = dst.with_name(dst.name + ".part")
    save_file(state, str(part), metadata={"format": "pt", "source": json.dumps(src.name)})
    part.replace(dst)


class Canary:
    def __init__(self, tokenizer, model, device: str):
        torch = M._torch()
        from transformers.audio_utils import mel_filter_bank

        self.tok, self.model, self.device = tokenizer, model, device
        fb = mel_filter_bank(
            num_frequency_bins=parakeet._FFT // 2 + 1,
            num_mel_filters=model.config.encoder_config.num_mel_bins,
            min_frequency=0.0, max_frequency=_SR / 2, sampling_rate=_SR,
            norm="slaney", mel_scale="slaney")
        self._mels = torch.from_numpy(np.asarray(fb, dtype=np.float32).T).to(device)  # (mels, bins)
        self._window = torch.hann_window(400, periodic=False, device=device)
        self._eos = int(model.config.eos_token_id)
        self._pieces = [tokenizer.id_to_token(i) or "" for i in range(int(model.config.vocab_size))]

    _features = parakeet.Parakeet._features

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Canary:
        _torch, dtype = M._runtime(device)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import CanaryForConditionalGeneration

        stored = weights_path(Path(cache_dir).parent, repo)
        if stored.is_file():
            repo = str(stored.parent)
        local = Path(repo) / "tokenizer.json"
        path = local if local.is_file() else hf_hub_download(
            repo, "tokenizer.json", cache_dir=str(cache_dir), local_files_only=offline)
        tokenizer = Tokenizer.from_file(str(path))
        model = M._from_pretrained(CanaryForConditionalGeneration, repo, device, dtype=dtype,
                                   **M._pretrained_kwargs(cache_dir, offline))
        model.eval()
        _subsample_in_parts(model.model.encoder.subsampling)
        return cls(tokenizer, model, device)

    def read(self, clips: list[np.ndarray], sr: int, languages: list[str],
             ) -> list[list[M.WhisperWord]]:
        """The words of every clip in its language (one of LANGUAGES), without times (all 0),
        longest clips first in batches of BATCH_SEC padded seconds, halved where the GPU has no
        memory for them. A word's probability is its tokens' (geometric) mean."""
        if sr != _SR:
            raise ValueError(f"Canary takes {_SR} Hz audio, not {sr}")
        torch = M._torch()
        out: list[list[M.WhisperWord]] = [[] for _ in clips]
        order = sorted(range(len(clips)), key=lambda k: -len(clips[k]))
        room = BATCH_SEC
        while order:
            size = max(1, int(room * _SR // max(1, len(clips[order[0]]))))
            group = order[:size]
            try:
                got = self._batch([clips[k] for k in group], [languages[k] for k in group])
            except torch.cuda.OutOfMemoryError:
                got = None
                if len(group) == 1:
                    raise
            if got is None:  # out of the except block: its traceback holds the batch's tensors
                torch.cuda.empty_cache()
                room /= 2
                continue
            order = order[size:]
            for k, words in zip(group, got, strict=True):
                out[k] = words
        return out

    def _batch(self, clips: list[np.ndarray], languages: list[str]) -> list[list[M.WhisperWord]]:
        torch = M._torch()
        padded = [c if len(c) >= _MIN_SAMPLES else np.pad(c, (0, _MIN_SAMPLES - len(c))) for c in clips]
        with torch.inference_mode():
            feats, mask = self._features(padded)
            enc = self.model.model.encoder(
                input_features=feats.to(self.model.dtype), attention_mask=mask,
                output_attention_mask=True)
            prompts = torch.tensor([self._prompt(x) for x in languages], device=self.device)
            ids, lps = self._greedy(enc.last_hidden_state, enc.attention_mask.bool(), prompts,
                                    _room(max(len(c) for c in clips) / _SR))
        return [self._words(ids[:, i].tolist(), lps[:, i].tolist(), _room(len(c) / _SR))
                for i, c in enumerate(clips)]

    def _prompt(self, language: str) -> list[int]:
        ids = [self.tok.token_to_id(p.format(_KNOWN_AS.get(language, language))) for p in _PROMPT]
        if None in ids:
            raise ValueError(f"Canary does not read {language!r}")
        return ids

    # ---------------------------------------------------------------- decoding

    def _greedy(self, enc, mask, prompts, room: int):
        """Arrays (steps, rows) of the tokens read after the `prompts` from the encoder's frames
        `enc` (its own where `mask`), and their log-probabilities; a row ends at its first end
        token, or after `room` tokens."""
        torch = M._torch()
        import torch.nn.functional as F

        dec, head = self.model.model.decoder, self.model.proj_out
        layers = list(dec.layers)
        b, n = prompts.shape
        heads, size = layers[0].self_attn.config.num_attention_heads, layers[0].self_attn.head_dim
        room = min(room, dec.pos_emb.positional_embedding.shape[0] - n)

        def split(x):
            return x.view(b, -1, heads, size).transpose(1, 2)

        def join(x):
            return x.transpose(1, 2).reshape(b, -1, heads * size)

        where = None if bool(mask.all()) else mask[:, None, None, :]
        cross = [(split(x.encoder_attn.k_proj(enc)), split(x.encoder_attn.v_proj(enc))) for x in layers]
        past = [(enc.new_empty(b, heads, n + room, size), enc.new_empty(b, heads, n + room, size))
                for _ in layers]
        scale = math.sqrt(dec.pos_emb.channels)
        places = (dec.pos_emb.positional_embedding[: n + room].to(enc.device) / scale).to(enc.dtype)

        def run(tokens, at: int):
            """The next tokens' logits after `tokens` (rows, k), the first of them token `at`."""
            k = tokens.shape[1]
            x = dec.embedding_layernorm(dec.embed_tokens(tokens) + places[at: at + k])
            for layer, (ck, cv), (pk, pv) in zip(layers, cross, past, strict=True):
                h = layer.input_layernorm(x)
                own = layer.self_attn
                q = split(own.q_proj(h))
                pk[:, :, at: at + k] = split(own.k_proj(h))
                pv[:, :, at: at + k] = split(own.v_proj(h))
                h = F.scaled_dot_product_attention(
                    q, pk[:, :, : at + k], pv[:, :, : at + k], is_causal=k > 1)
                x = x + own.o_proj(join(h))
                h = layer.encoder_attn.q_proj(layer.post_attention_layernorm(x))
                h = F.scaled_dot_product_attention(split(h), ck, cv, attn_mask=where)
                x = x + layer.encoder_attn.o_proj(join(h))
                x = x + layer.mlp(layer.final_layernorm(x))
            return head(dec.norm(x[:, -1:]))[:, 0]

        ids, lps = [], []
        tokens, at = prompts, 0
        done = torch.zeros(b, dtype=torch.bool, device=enc.device)
        for step in range(room):
            lp, best = run(tokens, at).float().log_softmax(-1).max(-1)
            ids.append(best)
            lps.append(lp)
            done |= best == self._eos
            if step % _LOOK == _LOOK - 1 and bool(done.all()):
                break
            at += tokens.shape[1]
            tokens = best[:, None]
        return torch.stack(ids).cpu().numpy(), torch.stack(lps).cpu().numpy()

    def _words(self, ids: list[int], lps: list[float], room: int) -> list[M.WhisperWord]:
        """The words the tokens `ids` spell up to the end token, from one SentencePiece word mark
        to the next; none when it does not come within `room` tokens."""
        if self._eos not in ids[: room + 1]:
            return []
        groups: list[list[tuple[str, float]]] = []
        for k, lp in zip(ids[: ids.index(self._eos)], lps, strict=False):
            piece = self._pieces[k]
            if piece.startswith("<") and piece.endswith(">"):
                continue
            if not groups or piece.startswith("▁"):
                groups.append([])
            groups[-1].append((piece, lp))
        words: list[M.WhisperWord] = []
        before = ""  # what comes before the first word
        for group in groups:
            text = "".join(p for p, _ in group).replace("▁", " ")
            if any(c.isalnum() for c in text):
                prob = float(np.exp(np.mean([lp for _, lp in group])))
                words.append(M.WhisperWord(before + text, 0.0, 0.0, prob))
                before = ""
            elif words:
                words[-1].text += text.rstrip()
            else:
                before += text
        return words


def _subsample_in_parts(module) -> None:
    """The encoder's convolutions (`module`) over SUBSAMPLED_SEC padded seconds of clips at a time:
    each clip's output is its own."""
    torch = M._torch()
    forward = module.forward

    def in_parts(features, attention_mask=None):
        rows = max(1, int(SUBSAMPLED_SEC * 100 // features.shape[1]))
        if rows >= len(features):
            return forward(features, attention_mask)
        return torch.cat([
            forward(features[k: k + rows],
                    None if attention_mask is None else attention_mask[k: k + rows])
            for k in range(0, len(features), rows)])

    module.forward = in_parts


def _room(sec: float) -> int:
    """The tokens a clip of `sec` seconds may be written in."""
    return _ROOM + int(_ROOM_PER_SEC * sec)
