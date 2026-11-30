"""Granite Speech TurboCTC: the second reader of what Parakeet reads in English, German, Spanish,
French and Italian (``stt.second_readers``).

IBM's granite-speech-5.0-470m-turboctc (Apache-2.0): a Conformer encoder with a CTC head, seven
languages in one model (English, French, German, Spanish, Portuguese, Italian, Japanese), one
pass over the audio (an hour in ten seconds on an RTX 3060 laptop). Run as transformers' own
``GraniteSpeech5ForCTC`` from safetensors, no remote code.

On read and spontaneous English its words are better than Granite Speech's own (a 2 B language
model), while its capitals, marks and numbers are not: numbers as words or half digits
("thir00"), no marks in meetings. So it does not write the text: ``readings.merged`` takes from
it the words where it is surer of its own than Parakeet is of other ones.

The features are computed here, on the model's device (transformers' extractor needs
torchaudio): 25 ms Hann frames every 10 ms, 80 mels of the HTK scale, log10 down to 8 under the
clip's loudest, with their slopes, two frames together."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

import numpy as np

from audioanalizer.pipeline.stages import stt_models as M

LANGUAGES = frozenset({"de", "en", "es", "fr", "it", "ja", "pt"})

_SR = 16000
_HOP = 160
_FFT = 512
_FRAME_SEC = 0.08  # a frame of the encoder's output
_MIN_SAMPLES = 3200  # a shorter clip is padded: it would leave no frame
BATCH_SEC = 240.0  # padded seconds of audio read in one pass


class TurboCtc:
    def __init__(self, tokenizer, model, device: str):
        torch = M._torch()
        from transformers.audio_utils import mel_filter_bank

        self.tok, self.model, self.device = tokenizer, model, device
        enc = model.config.encoder_config
        fb = mel_filter_bank(
            num_frequency_bins=_FFT // 2 + 1, num_mel_filters=enc.num_mel_bins,
            min_frequency=0.0, max_frequency=_SR / 2, sampling_rate=_SR,
            norm=None, mel_scale="htk")
        self._mels = torch.from_numpy(np.asarray(fb, dtype=np.float32).T).to(device)  # (mels, bins)
        self._window = torch.hann_window(400, device=device)
        self._blank = int(model.config.pad_token_id or 0)
        self._halvings = len(enc.subsample_layers)
        self._pieces = [tokenizer.id_to_token(i) or "" for i in range(int(model.config.vocab_size))]

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> TurboCtc:
        _torch, dtype = M._runtime(device)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import GraniteSpeech5ForCTC

        local = Path(repo) / "tokenizer.json"
        path = local if local.is_file() else hf_hub_download(
            repo, "tokenizer.json", cache_dir=str(cache_dir), local_files_only=offline)
        tokenizer = Tokenizer.from_file(str(path))
        model = M._from_pretrained(GraniteSpeech5ForCTC, repo, device, dtype=dtype,
                                   **M._pretrained_kwargs(cache_dir, offline))
        model.eval()
        return cls(tokenizer, model, device)

    def read(self, clips: list[np.ndarray], sr: int) -> list[list[M.WhisperWord]]:
        """The words of every clip, timed from its start, longest clips first in batches of
        BATCH_SEC padded seconds. A word's probability is that of its least sure token."""
        if sr != _SR:
            raise ValueError(f"TurboCTC takes {_SR} Hz audio, not {sr}")
        out: list[list[M.WhisperWord]] = [[] for _ in clips]
        order = sorted(range(len(clips)), key=lambda k: -len(clips[k]))
        while order:
            size = max(1, int(BATCH_SEC * _SR // max(1, len(clips[order[0]]))))
            group, order = order[:size], order[size:]
            for k, words in zip(group, self._batch([clips[k] for k in group]), strict=True):
                out[k] = words
        return out

    def _batch(self, clips: list[np.ndarray]) -> list[list[M.WhisperWord]]:
        torch = M._torch()
        with torch.inference_mode():
            feats, mask = self._features([
                c if len(c) >= _MIN_SAMPLES else np.pad(c, (0, _MIN_SAMPLES - len(c)))
                for c in clips])
            logits = self.model(input_features=feats, attention_mask=mask).logits
            prob, ids = logits.float().softmax(-1).max(-1)
            frames = mask.sum(-1)
            for _ in range(self._halvings):
                frames = torch.div(frames, 2, rounding_mode="floor")
            prob, ids, frames = prob.cpu().numpy(), ids.cpu().numpy(), frames.cpu().tolist()
        return [self._words(ids[i, :n].tolist(), prob[i, :n]) for i, n in enumerate(frames)]

    def _features(self, clips: list[np.ndarray]):
        """(batch, frames, 4 x mels) features and the mask of each clip's own frames."""
        torch = M._torch()
        n = torch.tensor([len(c) for c in clips], device=self.device)
        # silence past every clip: its last frames do not depend on the clips beside it
        wav = torch.zeros(len(clips), int(max(len(c) for c in clips)) + 2 * _FFT, device=self.device)
        for i, c in enumerate(clips):
            wav[i, : len(c)] = torch.from_numpy(
                np.ascontiguousarray(c, dtype=np.float32)).to(self.device)
        spec = torch.stft(wav, _FFT, hop_length=_HOP, win_length=400, window=self._window,
                          return_complex=True, pad_mode="reflect")
        count = torch.div(n, _HOP, rounding_mode="floor")
        pairs = torch.div(count + 1, 2, rounding_mode="floor")  # of frames, the last one filled up
        power = torch.view_as_real(spec[..., : 2 * int(pairs.max())]).pow(2).sum(-1)
        mel = (self._mels @ power).clamp_min_(1e-10).log10_()
        mel = torch.maximum(mel, mel.amax(dim=(-2, -1), keepdim=True) - 8.0).div_(4).add_(1)
        edge = torch.nn.functional.pad(mel, (1, 1), mode="replicate")
        both = torch.cat([mel, (edge[..., 2:] - edge[..., :-2]) / 2], dim=-2).transpose(-1, -2)
        feats = both.reshape(len(clips), -1, 2 * both.shape[-1])
        mask = torch.arange(feats.shape[1], device=self.device)[None] < pairs[:, None]
        return feats, mask.long()

    def _words(self, ids: list[int], prob: np.ndarray) -> list[M.WhisperWord]:
        """The words a CTC path spells: the tokens of its runs other than the blank's, a word
        from one SentencePiece word mark to the next."""
        groups: list[list[tuple[int, int, int, float]]] = []  # id, first frame, past the last, p
        at = 0
        for k, run in groupby(ids):
            first, at = at, at + sum(1 for _ in run)
            piece = self._pieces[k]
            if k == self._blank or (piece.startswith("<|") and piece.endswith("|>")):
                continue
            if not groups or piece.startswith("▁"):
                groups.append([])
            groups[-1].append((k, first, at, float(prob[first:at].max())))
        words: list[M.WhisperWord] = []
        before = ""
        for g in groups:
            text = self.tok.decode([k for k, *_ in g], skip_special_tokens=True)
            solid = [t for t in g if any(c.isalnum() for c in self._pieces[t[0]])]
            if not solid or not any(c.isalnum() for c in text):
                if words:
                    words[-1].text += text
                else:
                    before += text
                continue
            words.append(M.WhisperWord(" " + before + text.strip(), solid[0][1] * _FRAME_SEC,
                                       solid[-1][2] * _FRAME_SEC, min(p for *_, p in g)))
            before = ""
        return words
