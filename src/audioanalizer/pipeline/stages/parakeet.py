"""Parakeet TDT speech recognition (the STT router's ``parakeet`` backend).

NVIDIA's parakeet-tdt-0.6b-v3 (CC-BY-4.0) and models post-trained from it: a FastConformer
encoder (an 80 ms frame per eight 10 ms mel frames) under a token-and-duration transducer, 25
European languages in one model, cased and punctuated text. Run as transformers' own
``ParakeetForTDT`` from safetensors; no NeMo, no remote code.

What sets it apart from the other tiers:

- every token comes with the encoder frame it was read at and its length, so its words are
  timed as it writes them, in every one of its languages (the forced aligner, which the
  speech LLMs' text needs, knows eleven);
- it cannot be told a language or keywords and reports no language: a chunk is labelled with
  the language the router gives it. The router keeps a Parakeet tier out when
  ``stt.keywords`` is set;
- a transducer writes a token where it hears one: no decoding loops, no text over silence.

The log-mel features are computed here, on the model's device (transformers' extractor imports
librosa, which pulls in LGPL soxr): NeMo's, 25 ms Hann frames every 10 ms after a 0.97
pre-emphasis, 128 Slaney mels, log, each normalised over the clip's own frames.

``_greedy`` decodes every clip of a batch at once: per step the joint network's best token and
duration at each row's frame; a blank moves on by its duration, a token updates the row's
prediction network and moves by its own (which can be 0: more tokens at the frame). A step is
some forty small kernels, launch-bound, and the steps were four fifths of the model's time, so
on CUDA ``_Loop`` replays eight of them as one captured graph.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from bisect import bisect_right
from pathlib import Path

import numpy as np

from audioanalizer import _cudagraph
from audioanalizer.pipeline.stages import fastconformer, kda
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import kazakh, orthography

# Bosnian is none of its 25, but the Croatian that is one of them
LANGUAGES = frozenset({
    "bg", "bs", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
})

_SR = 16000
_HOP = 160
_FFT = 512
_FRAME_SEC = 0.08  # an encoder frame
_MAX_SYMBOLS = 10  # tokens read at one frame at most, as NeMo's decoder
_STUCK = 4  # as often as this, one word at one frame is a transducer that does not move on
_MIN_SAMPLES = 1600  # a shorter clip is padded: it would leave no encoder frame
# Padded seconds of audio decoded in one batch (opt-pk-screen, 2026-11-24: 240 s peak at 2.0 GB
# of GPU memory with the model's 1.2 GB)
BATCH_SEC = 240.0
# Chunks the router hands over together; the batches are made from them by length
_AHEAD = 64
_STEPS = 8  # steps between two looks at whether every row is done
# A captured loop holds a batch of up to this many clips and encoder frames (BATCH_SEC of them,
# and every clip's own rounding up); a batch past either, or whose longest clip is under
# _GRAPH_FRAMES while nothing of its size is captured yet, runs step by step
_GRAPH_ROWS = 64
_GRAPH_CELLS = 4096
_GRAPH_FRAMES = 128

_Token = tuple[int, int, int, float]  # id, frame, duration in frames, log-probability


class Parakeet:
    _frame_sec = _FRAME_SEC
    _batch_sec = BATCH_SEC
    _shortest = 0  # the frames a token lasts at least
    _unspaced = False  # a language without spaces: a word is a piece
    _segmented = ""  # one whose pieces make up the words of ``stt_models.word_units``
    _small = False  # no capitals in its vocabulary (``orthography.capitals``)
    _apart = False  # a space before its marks ("ён ,"), which goes
    _kazakh = False  # what it wrote for "т?б" (module ``kazakh``)
    _net: kda.Network | None = None  # the prediction network; None: the model's LSTM
    _folder: Path | None = None  # of a model of several languages (fastconformer.INDIC): its own
    _language = ""  # which of them it writes

    def __init__(self, tokenizer, model, device: str):
        torch = M._torch()
        from transformers.audio_utils import mel_filter_bank

        self.tok, self.model, self.device = tokenizer, model, device
        fb = mel_filter_bank(
            num_frequency_bins=_FFT // 2 + 1,
            num_mel_filters=model.config.encoder_config.num_mel_bins,
            min_frequency=0.0, max_frequency=_SR / 2, sampling_rate=_SR,
            norm="slaney", mel_scale="slaney")
        self._mels = torch.from_numpy(np.asarray(fb, dtype=np.float32).T).to(device)  # (mels, bins)
        self._window = torch.hann_window(400, periodic=False, device=device)
        self._blank = int(model.config.blank_token_id)
        self._vocab = int(model.config.vocab_size)
        self._durations = torch.tensor(list(model.config.durations), device=device)
        if max(model.config.durations) == 0:  # a transducer without durations (fastconformer)
            self._shortest = 1
        self._pieces = [tokenizer.id_to_token(i) or "" for i in range(self._vocab)]
        self._loops: dict[int, _Loop] = {}  # rows -> its captured loop
        self._cells = None  # the encoder frames they read
        self._graphs = str(device).startswith("cuda")

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Parakeet:
        torch, dtype = M._runtime(device)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import ParakeetForTDT

        own = fastconformer.MODELS.get(repo)
        if own is not None:  # made at download, in the models folder
            path = fastconformer.weights_path(cache_dir.parent, repo)
            if not path.is_file():
                raise FileNotFoundError(f"{path} (scripts/download_models.py makes it)")
            if repo.startswith(fastconformer.OMNI):
                from audioanalizer.pipeline.stages import omniasr  # it imports this module

                return omniasr.OmniAsr.load(path, own.language, device=device)
            repo, dtype = str(path.parent), dtype if own.half else torch.float32
        local = fastconformer.tokenizer_path(Path(repo), own.language if own is not None else "")
        path = local if local.is_file() else hf_hub_download(
            repo, "tokenizer.json", cache_dir=str(cache_dir), local_files_only=offline)
        tokenizer = Tokenizer.from_file(str(path))
        model = M._from_pretrained(ParakeetForTDT, repo, device, dtype=dtype,
                                   **M._pretrained_kwargs(cache_dir, offline))
        model.eval()
        model.decoder.float()  # the prediction and joint networks stay float32: small, and
        model.joint.float()  # their log-probabilities are read
        made = cls(tokenizer, model, device)
        if own is not None and own.over_channels:
            fastconformer.over_channels(model)
        if own is not None:
            fastconformer.speak(Path(repo), model, own.language)
            made._unspaced = own.language in M._UNSPACED_LANGUAGES
            made._segmented = own.language if own.language in M.SEGMENTED_LANGUAGES else ""
            made._apart = own.language == "be"
            made._kazakh = own.language == "kk"
            made._small = own.language == "ja" and not any(
                re.search("[A-Z]", p) for p in made._pieces if not _BYTE.fullmatch(p))
            made._net = fastconformer.network(Path(repo), model, device)
            made._folder, made._language = Path(repo), own.language
        return made

    def become(self, lang: str) -> None:
        """Another of the languages of a model of several (``fastconformer.INDIC``)."""
        from tokenizers import Tokenizer

        fastconformer.speak(self._folder, self.model, lang)
        self.tok = Tokenizer.from_file(str(fastconformer.tokenizer_path(self._folder, lang)))
        self._pieces = [self.tok.id_to_token(i) or "" for i in range(self._vocab)]
        self._language = lang

    def language_scores(self, clips: list[np.ndarray], sr: int, langs: list[str],
                        ) -> list[dict[str, tuple[float, int]]]:
        """For each clip, what a model of several languages writes with the output layer of each of
        `langs`: the sum of its tokens' log-probabilities and how many they are. A language's own
        layer is the surest, token by token (ic-lid, 2026-11-25: FLEURS, thirteen languages)."""
        torch = M._torch()
        if sr != _SR:
            raise ValueError(f"Parakeet takes {_SR} Hz audio, not {sr}")
        out: list[dict[str, tuple[float, int]]] = [{} for _ in clips]
        try:
            with torch.inference_mode():
                h, lens = self._encode(clips)
                for lang in langs:
                    fastconformer.speak(self._folder, self.model, lang)
                    ids, _frames, _durations, lp = self._greedy(h, lens)
                    for i, of in enumerate(out):
                        wrote = ids[:, i] >= 0
                        of[lang] = float(lp[wrote, i].sum()), int(wrote.sum())
        finally:
            fastconformer.speak(self._folder, self.model, self._language)
        return out

    def sureness(self, clips: list[np.ndarray], sr: int) -> list[tuple[float, int]]:
        """For each clip, the sum of the log-probabilities of the tokens written and how many they are."""
        kept = [[t[3] for t in tokens if not _special(self._pieces[t[0]])] for tokens in self._read(clips, sr)]
        return [(float(sum(lps)), len(lps)) for lps in kept]

    def batch_ahead(self) -> int:
        """How many chunks the router hands over together (``stt._batch_size``)."""
        return _AHEAD

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, keywords: list[str],
        max_new_tokens: int,
    ) -> M.LlmTranscript:
        return self.transcribe_many([clip], sr, languages=[language], keywords=keywords,
                                    max_new_tokens=max_new_tokens)[0]

    def transcribe_many(
        self, clips: list[np.ndarray], sr: int, *, languages: list[str | None],
        keywords: list[str], max_new_tokens: int,
    ) -> list[M.LlmTranscript]:
        """A transcript per clip."""
        return [self._transcript(tokens) for tokens in self._read(clips, sr)]

    def transcribe_cut(
        self, clips: list[np.ndarray], sr: int, cuts: list[list[float]],
    ) -> list[list[M.LlmTranscript]]:
        """A clip's transcripts of its parts, one more than it has `cuts` (seconds from its
        start, rising), all read as one clip: a part holds the words whose middle is in it, the
        marks written with them too, timed from the clip's start."""
        return [[self._transcript(part) for part in self._parts(tokens, at)]
                for tokens, at in zip(self._read(clips, sr), cuts, strict=True)]

    def _read(self, clips: list[np.ndarray], sr: int) -> list[list[_Token]]:
        """The tokens of every clip, longest clips first in batches of so many padded seconds."""
        if sr != _SR:
            raise ValueError(f"Parakeet takes {_SR} Hz audio, not {sr}")
        out: list[list[_Token]] = [[] for _ in clips]
        order = sorted(range(len(clips)), key=lambda k: -len(clips[k]))
        while order:
            size = max(1, int(self._batch_sec * _SR // max(1, len(clips[order[0]]))))
            group, order = order[:size], order[size:]
            for k, tokens in zip(group, self._batch([clips[k] for k in group]), strict=True):
                out[k] = tokens
        return out

    def _encode(self, clips: list[np.ndarray]):
        """The encoder's frames of the clips, and how many are each one's own."""
        padded = [c if len(c) >= _MIN_SAMPLES else np.pad(c, (0, _MIN_SAMPLES - len(c))) for c in clips]
        feats, mask = self._features(padded)
        enc = self.model.get_audio_features(
            input_features=feats.to(self.model.dtype), attention_mask=mask,
            output_attention_mask=True)
        return enc.pooler_output.float(), enc.attention_mask.sum(-1)

    def _batch(self, clips: list[np.ndarray]) -> list[list[_Token]]:
        torch = M._torch()
        with torch.inference_mode():
            steps = self._greedy(*self._encode(clips))
        wrote = steps[0] >= 0
        return [self._unstuck(list(zip(*(x[wrote[:, i], i].tolist() for x in steps), strict=True)))
                for i in range(len(clips))]

    def _unstuck(self, tokens: list[_Token]) -> list[_Token]:
        """The tokens with a word of one token written _STUCK times or more at one frame written
        once (Georgian's read "E E PC" as two of them and ten at one frame, _MAX_SYMBOLS)."""
        out: list[_Token] = []
        for (k, frame), same in itertools.groupby(tokens, key=lambda t: t[:2]):
            run = list(same)
            if (len(run) >= _STUCK and self._pieces[k].startswith("▁")
                    and any(c.isalnum() for c in self._pieces[k])):
                run = [(k, frame, run[-1][2], run[0][3])]
            out += run
        return out

    # ---------------------------------------------------------------- features

    def _features(self, clips: list[np.ndarray]):
        """(batch, frames, mels) features and the mask of each clip's own frames."""
        torch = M._torch()
        n = torch.tensor([len(c) for c in clips], device=self.device)
        wav = torch.zeros(len(clips), int(max(len(c) for c in clips)), device=self.device)
        for i, c in enumerate(clips):
            wav[i, : len(c)] = torch.from_numpy(
                np.ascontiguousarray(c, dtype=np.float32)).to(self.device)
        inside = torch.arange(wav.shape[1], device=self.device)[None] < n[:, None]
        wav = torch.cat([wav[:, :1], wav[:, 1:] - 0.97 * wav[:, :-1]], dim=1).masked_fill(~inside, 0.0)
        spec = torch.stft(wav, _FFT, hop_length=_HOP, win_length=400, window=self._window,
                          return_complex=True, pad_mode="constant")
        power = torch.view_as_real(spec).pow(2).sum(-1)
        mel = torch.log(self._mels @ power + 2**-24).permute(0, 2, 1)
        frames = torch.div(n, _HOP, rounding_mode="floor")
        mask = torch.arange(mel.shape[1], device=self.device)[None] < frames[:, None]
        m = mask.unsqueeze(-1)
        mean = (mel * m).sum(1) / frames[:, None]
        var = ((mel - mean[:, None]) ** 2 * m).sum(1) / (frames - 1)[:, None]
        return (mel - mean[:, None]) / (var.sqrt()[:, None] + 1e-5) * m, mask

    # ---------------------------------------------------------------- decoding

    def _greedy(self, h, lens):
        """Arrays (steps, rows) of the token each step wrote (-1: none), the frame it was read
        at, its duration in frames and its log-probability."""
        torch = M._torch()
        b, n = h.shape[:2]
        loop = self._loop(h)
        loop.load(h, lens)
        rec, rec_lp = [], []
        for _ in range(12 * n // _STEPS + 1):
            r, lp, going = loop.run()
            rec.append(r)
            rec_lp.append(lp)
            if not going:
                break
        r = torch.cat(rec)[:, :, :b].cpu().numpy()
        return r[:, 0], r[:, 1], r[:, 2], torch.cat(rec_lp)[:, :b].cpu().numpy()

    def _loop(self, h) -> _Loop:
        """The loop that reads the frames `h`: a captured one, made for the next power of two
        of rows, or on the CPU and for what is not worth a capture a plain one."""
        b, n, width = h.shape
        if self._graphs and b <= _GRAPH_ROWS and b * n <= _GRAPH_CELLS:
            rows = max(8, 1 << (b - 1).bit_length())
            if rows not in self._loops and n >= _GRAPH_FRAMES:
                if self._cells is None:
                    self._cells = h.new_zeros(_GRAPH_CELLS, width)
                loop = _Loop(self, rows, self._cells)
                try:
                    loop.capture()
                    self._loops[rows] = loop
                except RuntimeError:  # the loop runs step by step from here on
                    self._graphs = False
            if rows in self._loops:
                return self._loops[rows]
        return _Loop(self, b, h.new_zeros(b * n, width))

    def _states(self, rows: int, device):
        """The prediction network's states before anything is written: layers first, then rows."""
        if self._net is not None:
            return self._net.zeros(rows, device)
        lstm = self.model.decoder.lstm
        state = M._torch().zeros(lstm.num_layers, rows, lstm.hidden_size, device=device)
        return state, state

    def _predict(self, k, hs, cs):
        """The prediction network after the tokens `k`: its part of the joint network's input
        and its states; those of an LSTM, whose layers run as cells (nn.LSTM's numbers to rounding,
        without cuDNN's setup for a sequence of one), or of ``kda.Network``."""
        if self._net is not None:
            return self._net.step(k, hs, cs)
        torch = M._torch()
        dec = self.model.decoder
        x, states = dec.embedding(k), []
        for layer, weights in enumerate(dec.lstm.all_weights):
            states.append(torch.lstm_cell(x, (hs[layer], cs[layer]), *weights))
            x = states[-1][0]
        return dec.decoder_projector(x), torch.stack([h for h, _ in states]), torch.stack(
            [c for _, c in states])

    # ---------------------------------------------------------------- text

    def _transcript(self, tokens: list[_Token]) -> M.LlmTranscript:
        kept = [t for t in tokens if not _special(self._pieces[t[0]])]
        text = self.tok.decode([t[0] for t in kept], skip_special_tokens=True).strip()
        lp = float(np.mean([t[3] for t in kept])) if kept else None
        words = self._words(kept)
        if self._apart:
            text = _BEFORE_MARK.sub("", text)
            for w in words:
                w.text = _BEFORE_MARK.sub("", w.text)
        if self._small:
            text, spelled = (orthography.capitals(x) for x in (text, "".join(w.text for w in words)))
            for w in words:
                w.text, spelled = spelled[: len(w.text)], spelled[len(w.text):]
        if self._kazakh:
            words = _mended(words)
            text = "".join(w.text for w in words).strip()
        words = M.as_units(words, self._segmented)
        return M.LlmTranscript(text, None, lp, None, words=words)

    def _groups(self, tokens: list[_Token]) -> list[list[_Token]]:
        """The tokens between two SentencePiece word marks; in a language without spaces every
        token but the ones that go on from Latin letters and digits, or from a byte, alone."""
        groups: list[list[_Token]] = []
        before = ""
        for t in tokens:
            piece = self._pieces[t[0]]
            apart = self._unspaced and not (
                _BYTE.fullmatch(before) and _BYTE.fullmatch(piece) or M.goes_on(before, piece))
            if not groups or apart or piece.startswith("▁"):
                groups.append([])
            groups[-1].append(t)
            before = piece
        return groups

    def _span(self, group: list[_Token]) -> tuple[float, float] | None:
        """The seconds from the frame of a group's first letter or digit to the end of its last
        one's; None for one without."""
        solid = [t for t in group if any(c.isalnum() for c in self._pieces[t[0]])]
        if not solid:
            return None
        start = solid[0][1] * self._frame_sec
        last = max(f + max(d, self._shortest) for _, f, d, _ in solid)
        return start, max(start, last * self._frame_sec)

    def _parts(self, tokens: list[_Token], cuts: list[float]) -> list[list[_Token]]:
        """The tokens by the part of the clip their word is in (``transcribe_cut``); those of a
        group that is no word go with the word before it (the first word when there is none)."""
        parts: list[list[_Token]] = [[] for _ in range(len(cuts) + 1)]
        at, before = None, []
        for group in self._groups([t for t in tokens if not _special(self._pieces[t[0]])]):
            span = self._span(group)
            if span is not None:
                part = bisect_right(cuts, (span[0] + span[1]) / 2)
                at = part if at is None else max(at, part)
            if at is None:
                before += group
                continue
            parts[at] += before + group
            before = []
        parts[0] += before
        return parts

    def _words(self, tokens: list[_Token]) -> list[M.WhisperWord]:
        """Timed words: the groups of tokens with a letter or digit (``_span``); one without (a
        dash between spaces) stays with the word before it."""
        words: list[M.WhisperWord] = []
        before = ""  # what comes before the first word
        for group in self._groups(tokens):
            text = _BYTES.sub(_characters, "".join(self._pieces[k] for k, *_ in group)).replace("▁", " ")
            span = self._span(group)
            if span is not None:
                prob = float(np.exp(np.mean([lp for *_, lp in group])))
                words.append(M.WhisperWord(before + text, *span, prob))
                before = ""
            elif words:
                words[-1].text += text.rstrip()
            else:
                before += text
        return words


_BYTE = re.compile("<0x[0-9A-F]{2}>")  # a piece that is a byte of UTF-8
_BEFORE_MARK = re.compile(r"(?<=\S)\s+(?=[.,?!])")
_BYTES = re.compile("(?:<0x[0-9A-F]{2}>)+")


def _characters(run: re.Match) -> str:
    return bytes.fromhex(run[0].replace("<0x", "").replace(">", "")).decode("utf-8", "replace")


def _special(piece: str) -> bool:
    return piece.startswith("<") and piece.endswith(">") and not _BYTE.fullmatch(piece)


def _mended(words: list[M.WhisperWord]) -> list[M.WhisperWord]:
    """Kazakh's words as they were said (``kazakh.said``)."""
    out: list[M.WhisperWord] = []
    for w in words:
        new = kazakh.said(out[-1].text.strip(), w.text.strip()) if out else None
        if new is None:
            out.append(w)
            continue
        first, _, second = new.partition(" ")
        was = out[-1]
        space = was.text[: len(was.text) - len(was.text.lstrip())]
        out[-1] = dataclasses.replace(was, text=space + first, end=was.end if second else w.end)
        if second:
            out.append(dataclasses.replace(w, text=" " + second))
    return out


class _Loop:
    """The greedy loop over up to `rows` clips, whose encoder frames go into the buffer `frames`:
    its state, and ``run``, which takes ``_STEPS`` steps. Its buffers keep their addresses, so the
    steps can be captured as a CUDA graph (into the pipeline's one pool, whose rule it keeps:
    nothing stays there between replays)."""

    def __init__(self, pk: Parakeet, rows: int, frames):
        torch = M._torch()
        self.pk, self.frames, self.graph = pk, frames, None
        longs = {"dtype": torch.long, "device": frames.device}
        self.first = torch.zeros(rows, **longs)  # where a row's frames begin,
        self.lens = torch.zeros(rows, **longs)  # how many it has,
        self.t = torch.zeros(rows, **longs)  # the one it is at
        self.at = torch.zeros(rows, **longs)  # and the tokens it has read there
        # the prediction network before anything is written
        self.start = pk._predict(torch.full((rows,), pk._blank, **longs),
                                 *pk._states(rows, frames.device))
        self.g, *self.states = (x.clone() for x in self.start)
        self.rec = torch.zeros(_STEPS, 3, rows, **longs)
        self.rec_lp = torch.zeros(_STEPS, rows, device=frames.device)
        self.going = torch.zeros((), dtype=torch.bool, device=frames.device)

    def load(self, h, lens) -> None:
        """Begin on the encoder's frames `h` (rows, frames, width), `lens` of each row's."""
        b, n, width = h.shape
        self.frames[: b * n] = h.reshape(b * n, width)
        self.first.zero_()
        self.first[:b] = M._torch().arange(b, device=h.device) * n
        self.lens.zero_()  # a row past the clips is done
        self.lens[:b] = lens
        self.t.zero_()
        self.at.zero_()
        for x, y in zip((self.g, *self.states), self.start, strict=True):
            x.copy_(y)

    def run(self):
        """(tokens, frames, durations) (steps, 3, rows), the tokens' log-probabilities, and
        whether a row has frames left."""
        if self.graph is None:
            self._steps()
        else:
            self.graph.replay()
        return self.rec.clone(), self.rec_lp.clone(), bool(self.going)

    def _steps(self) -> None:
        torch, pk = M._torch(), self.pk
        joint = pk.model.joint
        for step in range(_STEPS):
            live = self.t < self.lens
            x = self.frames[self.first + torch.minimum(self.t, (self.lens - 1).clamp(min=0))]
            logits = joint.head(joint.activation(x + self.g))
            lp, k = logits[:, : pk._vocab].log_softmax(-1).max(-1)
            d = pk._durations[logits[:, pk._vocab :].argmax(-1)]
            blank = k == pk._blank
            emit = live & ~blank
            at = torch.where(emit, self.at + 1, 0)
            # a blank moves on by a frame at least, and so does a frame's last token
            d = torch.where((blank | (at >= _MAX_SYMBOLS)) & (d == 0), 1, d)
            self.at.copy_(torch.where(d > 0, 0, at))
            self.rec[step].copy_(torch.stack([torch.where(emit, k, -1), self.t, d]))
            self.rec_lp[step].copy_(lp)
            g, *states = pk._predict(k, *self.states)
            self.g.copy_(torch.where(emit[:, None], g, self.g))
            for old, new in zip(self.states, states, strict=True):
                old.copy_(torch.where(emit.view(1, -1, *[1] * (old.dim() - 2)), new, old))
            self.t.copy_(torch.where(live, self.t + d, self.t))
        self.going.copy_((self.t < self.lens).any())

    def capture(self) -> None:
        """Run the steps as a graph from here on. The warm-up's and the capture's writes are of
        no account: every ``load`` sets the state anew."""
        torch = M._torch()
        dev = self.frames.device
        pool = _cudagraph.graph_pool(torch, dev)
        cur = torch.cuda.current_stream(dev)
        side = torch.cuda.Stream(device=dev)  # a capture needs one that is not the default
        graph = torch.cuda.CUDAGraph()
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for _ in range(2):
                self._steps()
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                self._steps()
            finally:
                graph.capture_end()
        cur.wait_stream(side)
        self.graph = graph
