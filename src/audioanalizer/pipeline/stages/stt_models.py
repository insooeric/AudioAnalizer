"""Transformers STT backends (IBM Granite Speech, Qwen3-ASR, Whisper) and the Qwen3 forced
aligner.

All of them run on Hugging Face transformers (>= 5.13 for the Qwen3-ASR ``-hf`` checkpoints;
Granite Speech is native since 4.52, Whisper long before). Licensing is why these wrappers
exist:

- Whisper runs here instead of faster-whisper, which imports PyAV, whose wheels bundle an
  FFmpeg build linked with x264 / x265 (GPL).
- The official ``qwen-asr`` package is not used: it pins transformers 4.57 and depends on
  soynlp (LGPL / GPL).
- The aligner is never given a language. Its Korean word splitter imports soynlp; its
  Japanese one imports nagisa, whose model was trained on BCCWJ (unclear provenance).
  Korean goes in as written, split at spaces (eojeol, the word unit the metrics use).
  Japanese is split into words first by the project's own tokenizer
  (``audioanalizer.text.tokenize``: fugashi + unidic-lite, BSD / MIT) and the aligner's
  pieces are merged back into those words (``japanese_units``, ``merge_into_units``).

Everything heavy is imported lazily inside ``load``; loading raises ImportError / OSError /
ValueError when the install or the weights are missing (``offline``: local files only).
Model facts (checked 2026-11-09):

- ibm-granite/granite-speech-5.0-2b (Apache-2.0, ~5.1 GB): en fr de es pt ja; prompt-based
  language forcing and keyword biasing (up to 2,000 keywords); best on segments <= ~2 min;
  no timestamps, no language output.
- Qwen/Qwen3-ASR-1.7B-hf (Apache-2.0, ~4.1 GB): 30 languages (+ 22 Chinese dialects), own
  language ID ("language Korean<asr_text>..."), optional forced language and context prompt;
  up to 1,200 s per call; no timestamps.
- Qwen/Qwen3-ForcedAligner-0.6B-hf (Apache-2.0, ~1.9 GB): word timings for text in 11
  languages (zh en yue fr de it ja ko pt ru es), 80 ms timestamp classes, up to ~180 s.
- openai/whisper-large-v3 (Apache-2.0, ~3.1 GB of float16 safetensors): 100 language tokens,
  30 s windows, language detection, prompt biasing; ten alignment heads
  (``generation_config.alignment_heads``) whose cross-attention times the words.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import itertools
import re
import string
import threading
import unicodedata
import weakref
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from audioanalizer import _cudagraph, _gqa, _qwen3_kernels, _qwen_cu, _tokjson
from audioanalizer.pipeline.base import SttWord

GRANITE_SPEECH_LANGUAGES = frozenset({"en", "fr", "de", "es", "pt", "ja"})

# Qwen3-ASR's language names (transformers' LANGUAGE_CODE_TO_NAME for qwen3_asr). The router
# uses canonical codes: VoxLingua107 / Whisper call Filipino-Tagalog "tl", Qwen "fil".
_QWEN_NAMES = {
    "ar": "Arabic", "yue": "Cantonese", "zh": "Chinese", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "fil": "Filipino", "fi": "Finnish", "fr": "French",
    "de": "German", "el": "Greek", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "mk": "Macedonian", "ms": "Malay",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "es": "Spanish", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}
_CODE_ALIASES = {"tl": "fil"}  # canonical code -> Qwen's code
QWEN3_ASR_LANGUAGES = frozenset(_QWEN_NAMES) | frozenset(_CODE_ALIASES)
_QWEN_NAME_TO_CODE = {name.lower(): code for code, name in _QWEN_NAMES.items()}
# ... and those of a model of its kind trained on more (Rumble's README: 45 languages)
_MORE_NAMES = {"Reson8/Rumble-2-Flash": {
    "af": "Afrikaans", "bn": "Bengali", "bs": "Bosnian", "ca": "Catalan", "ceb": "Cebuano",
    "eu": "Basque", "hr": "Croatian", "is": "Icelandic", "lt": "Lithuanian", "lv": "Latvian",
    "mt": "Maltese", "no": "Norwegian", "sq": "Albanian", "sr": "Serbian", "uk": "Ukrainian",
}}
ALIGNER_LANGUAGES = frozenset({"zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"})

_GRANITE_LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese",
    "ja": "Japanese",
}
_GRANITE_MAX_KEYWORDS = 2000


@dataclass
class Drafted:
    """What a smaller model wrote for a chunk (module ``drafts``), and what its audio encoder made
    of it (frames, width), by which its CTC head times the larger one's words (``ctc.Timer``)."""

    text: str
    heard: np.ndarray | None = None
    choices: object | None = None  # what else it thought of (``drafts.Choices``)
    at: float = 0.0  # where in the chunk its first frame begins, s (``ctc.part``)


@dataclass
class LlmTranscript:
    text: str
    language: str | None  # canonical code the model reported; None when it reports none
    avg_logprob: float | None  # mean log-probability of the generated tokens
    n_tokens: int | None = None  # tokens generated (end-of-text included); None: unknown
    # timed words, from a model that times them (Parakeet, a Qwen3-ASR with a CTC head)
    words: list[WhisperWord] | None = None


def torch_dtype_name(device: str) -> str:
    return "bfloat16" if device == "cuda" else "float32"


def whisper_dtype_name(device: str) -> str:
    return "float16" if device == "cuda" else "float32"


def _runtime(device: str):
    import torch

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return torch, dtype


def _pretrained_kwargs(cache_dir: Path, offline: bool) -> dict[str, object]:
    return {"cache_dir": str(cache_dir), "local_files_only": offline}


# Whisper.load's processors by (repo, cache dir, offline) for one STT stage (review LDI-10): a
# file whose first route is another model loads Whisper twice, for the detection and for its
# own route after the other model, and the processor (tokenizer files parsed, the feature
# extractor) is the same both times; nothing changes it after the load. The STT stage lets
# them go at its end (forget_processors).
_PROCESSORS: dict = {}


def forget_processors() -> None:
    """Let the processors Whisper.load kept go."""
    _PROCESSORS.clear()


# True: from_pretrained straight onto the GPU (a device_map) instead of onto the CPU and then
# .to(), each weight going from the file to the card once; False: onto the CPU first; None:
# straight onto the GPU when transformers takes a device_map, which it does only with
# accelerate installed (opt-load-bench, 2026-11-16 23:35: every device_map load raised
# ValueError without it).
LOAD_ON_DEVICE: bool | None = None


def _load_on_device(device: str) -> bool:
    if not str(device).startswith("cuda"):
        return False
    if LOAD_ON_DEVICE is not None:
        return LOAD_ON_DEVICE
    try:
        from transformers.utils import is_accelerate_available
    except ImportError:
        return False
    return bool(is_accelerate_available())


# Whisper's model module, imported by import_whisper (stt.Stt.prefetch's thread) or Whisper.load
WHISPER_MODULE = "transformers.models.whisper.modeling_whisper"


def import_whisper() -> None:
    """Import what Whisper.load imports: transformers and its Whisper classes."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: F401


def _from_pretrained(cls, repo: str, device: str, **kw):
    """`cls.from_pretrained(repo, **kw)` on `device` (see LOAD_ON_DEVICE); straight onto a
    CUDA device its weights are read by audioanalizer._fastload (the same bytes through
    pinned buffers, not through fresh pageable memory per weight). Its construction holds
    audioanalizer._dtypelock's lock (torch's default dtype is one for the whole process), and
    needs none of torch's Python references (audioanalizer._metainit)."""
    from audioanalizer import _dtypelock, _metainit

    _dtypelock.install()
    _metainit.install()
    if _load_on_device(device):
        from audioanalizer import _fastload

        with _fastload.engaged(device), _metainit.making():
            return cls.from_pretrained(repo, device_map=device, **kw)
    with _metainit.making():
        return cls.from_pretrained(repo, **kw).to(device)


def _avg_logprob(model, out, n_new: int) -> float | None:
    """Mean log-probability of the generated tokens (None when scores are unavailable)."""
    try:
        scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        row = scores[0][:n_new].float().cpu().numpy()
        row = row[np.isfinite(row)]
        return float(row.mean()) if row.size else None
    except Exception:  # noqa: BLE001 - a missing score is "not computed", never fatal
        return None


class _StepLogprobs:
    """A logits processor recording, per generation step and row, the largest log-probability
    of the scores it is given. Generate runs it after its own processors, so it sees the
    scores greedy search takes the largest of: the value is the log-probability of the token
    taken, what ``compute_transition_scores(normalize_logits=True)`` gathers from stored
    scores, without storing a vocabulary-sized row per step. With `top` it keeps that many of the
    likeliest tokens of every step too (log-probabilities, ids)."""

    def __init__(self, top: int = 0) -> None:
        self.steps: list = []
        self.best: list = []
        self._top = top
        self._table: np.ndarray | None = None

    def __call__(self, input_ids, scores):
        torch = _torch()
        lps = torch.log_softmax(scores.float(), dim=-1)
        self.steps.append(lps.amax(dim=-1))
        if self._top:
            self.best.append(tuple(lps.topk(self._top, dim=-1)))
        self._table = None
        return scores

    def mean(self, row: int, n: int) -> float | None:
        """Mean over the first `n` steps of `row` (non-finite steps left out), as
        ``_avg_logprob`` takes it; None without steps."""
        if not self.steps:
            return None
        if self._table is None:
            self._table = _torch().stack(self.steps).cpu().numpy()  # [steps, rows]
        vals = self._table[:n, row]
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else None


class _FloorScores:
    """The logits processor of a _SampleFloor: the log-softmax of the scores generate samples
    from (it runs after generate's own processors), times the temperature, kept for the
    criterion; the scores pass unchanged."""

    def __init__(self, floor) -> None:
        self.floor = floor

    def __call__(self, input_ids, scores):
        self.floor.prev = _torch().log_softmax(scores.float() * self.floor.temperature, dim=-1)
        return scores


@functools.lru_cache(maxsize=1)
def _sample_floor_class():
    """_SampleFloor, a transformers StoppingCriteria (imported when first needed)."""
    from transformers import StoppingCriteria

    class _SampleFloor(StoppingCriteria):
        """One sampling decode's running sum of its tokens' log-probabilities, and its stop
        below `floor` (Whisper._finish under stt.alt_sample_floor). ``processor`` keeps the
        log-softmax of the scores each token is sampled from times the temperature: the
        model's logits with the suppressed tokens left out, so each value is at least the
        full-vocabulary log-probability the scoring pass takes. The criterion adds the token
        just sampled, up to the first special token (where the text ends: _text_tokens) and
        for at most `room` tokens (what the scoring pass takes), and ends a row once its sum
        is below `floor`. No score or token changes; the sums stay on the device until
        ``stopped`` reads them, once."""

        def __init__(self, floor: float, temperature: float, eot: int, room: int) -> None:
            self.floor, self.temperature = float(floor), float(temperature)
            self.eot, self.room = int(eot), int(room)
            self.prev = self.total = self.open = self.count = None
            self.processor = _FloorScores(self)

        def __call__(self, input_ids, scores, **kwargs):
            torch = _torch()
            if self.prev is None:  # nothing sampled from a kept row yet
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            tok = input_ids[:, -1]
            lp = self.prev.gather(-1, tok[:, None])[:, 0]
            if self.total is None:
                self.total = torch.zeros_like(lp)
                self.open = torch.ones_like(tok, dtype=torch.bool)
                self.count = torch.zeros_like(tok)
            self.open &= tok < self.eot
            self.count += self.open.long()
            self.open &= self.count <= self.room
            self.total += torch.where(self.open, lp, torch.zeros_like(lp))
            return self.total < self.floor

        def stopped(self) -> bool:
            return self.total is not None and bool((self.total < self.floor).any())

    return _SampleFloor


class _LaggedStop:
    """transformers' beam search reads its stop condition back from the device after every
    step (``this_peer_finished = not self._beam_search_has_unfinished_sequences(...)``), so the
    GPU waits while Python prepares each next step (2026-11-19, opt-stt-phases-long-n34: a
    beam decode to the token limit about 20 ms a step). Within ``active(model)`` the condition
    is read one step late: each step's flag is copied to pinned host memory without waiting,
    and the step after reads it, while its own work is queued. A decode then ends one step
    after it would have; that step changes no output: once a batch item can no longer improve
    (or every beam is done under early_stopping), _update_finished_beams gives every candidate
    -1e9, so its finished rows stay; when every running beam has hit a stopping criterion,
    those beams carry -1e9 into the extra step, so nothing from it can rank above a real
    finished sequence; generate returns only the top finished rows, and its length is theirs
    (with output_scores, which no decode here asks for, ``scores`` holds the late step's too).
    Batched decodes already take such steps for the items that ended first. The step that
    would reach the length of generate's buffers (max_length) is never taken: a step whose
    length is one short of it reads its condition at once, as before, and so does any step
    whose length did not reach the wrapper. A stop read late is still the first: the loop
    ends at the first false flag it reads, which is the first false one generate computed."""

    def __init__(self, torch) -> None:
        self.flags = torch.ones(2, dtype=torch.bool, pin_memory=True)
        self.events = (torch.cuda.Event(), torch.cuda.Event())
        self._reset()

    def _reset(self) -> None:
        self.calls = 0
        self.pending: int | None = None
        self.length = self.limit = None

    @contextlib.contextmanager
    def active(self, model):
        names = ("_check_early_stop_heuristic", "_beam_search_has_unfinished_sequences")
        before = {n: model.__dict__[n] for n in names if n in model.__dict__}
        heuristic = model._check_early_stop_heuristic
        unfinished = model._beam_search_has_unfinished_sequences
        self._reset()

        def check_heuristic(*args, **kwargs):  # called with each step's new length
            self.length, self.limit = kwargs.get("cur_len"), kwargs.get("max_length")
            return heuristic(*args, **kwargs)

        def has_unfinished(*args, **kwargs):
            return self._read(unfinished(*args, **kwargs))

        model._check_early_stop_heuristic = check_heuristic
        model._beam_search_has_unfinished_sequences = has_unfinished
        try:
            yield
        finally:
            for n in names:
                if n in before:
                    setattr(model, n, before[n])
                else:
                    model.__dict__.pop(n, None)
            self._reset()

    def _previous(self) -> bool:
        if self.pending is None:
            return True
        self.events[self.pending].synchronize()
        ok = bool(self.flags[self.pending])
        self.pending = None
        return ok

    def _read(self, flag) -> bool:
        length, limit = self.length, self.limit
        self.length = None  # every step sets it again
        if (type(length) is not int or type(limit) is not int or length + 1 >= limit
                or getattr(flag, "device", None) is None or flag.device.type != "cuda"
                or flag.numel() != 1):
            return self._previous() and bool(flag)  # at once
        slot = self.calls % 2
        self.calls += 1
        self.flags[slot : slot + 1].copy_(flag.reshape(1), non_blocking=True)
        self.events[slot].record()
        ok = self._previous()  # the other slot: the step before's flag
        self.pending = slot
        return ok


# stt.loop_stop: a Whisper decode of a clip ends once every hypothesis it runs has looped.
# A loop compresses to 10 and more (REPEAT_KEEP_MAX_COMPRESSION: three sayings of a sentence
# are about 3.2-3.6); checked every LOOP_STOP_EVERY tokens from LOOP_STOP_MIN_TOKENS on, so
# a decode of fewer tokens is never read, and one to the 444-token limit about 22 times.
LOOP_STOP_RATIO = 4.0
LOOP_STOP_MIN_TOKENS = 96
LOOP_STOP_EVERY = 16


class _LoopCut(list):
    """The text tokens of a decode stt.loop_stop ended as a loop (``_LoopStop``)."""


@functools.lru_cache(maxsize=1)
def _loop_stop_class():
    """_LoopStop, a transformers StoppingCriteria (imported when first needed)."""
    from transformers import StoppingCriteria

    class _LoopStop(StoppingCriteria):
        """stt.loop_stop for the decode of `items` clips at once (each its own beam search or
        sampled row; generate passes each clip's candidates of a step together, best first):
        beam search (`keep` = num_beams: the 2 x num_beams candidates of each clip, the first
        `keep` those an <|endoftext|> would finish) or sampling and greedy decoding (`keep` =
        1, one row a clip). Every LOOP_STOP_EVERY generated tokens from LOOP_STOP_MIN_TOKENS
        on, the candidates of each clip none of whose top candidates has ended so far
        (``ended``, kept on the device between reads) are read (``text_of``: a row's ids ->
        its text); when every one compresses past LOOP_STOP_RATIO the criterion holds for
        that clip's rows from then on. For beam search the clip's best candidates of that
        step are then its finished hypotheses and its running ones fall a billion below
        them, so nothing after changes its result and generate ends once no clip runs on
        (with one clip: no valid continuation); a sampled or greedy row is done. ``fired``:
        each clip's generated tokens at that point, else None (``fired_at``: the first's).
        No score or token of a clip changes before it, nor any of a clip it does not hold for.
        `past_ended` (beam search only; stt.loop_stop_ended): a clip one of whose top candidates
        ended earlier is read as well; ``unsure`` marks the clips it then held for, whose best
        hypothesis may be that ended one rather than the loop (``Whisper._generate_many``).
        """

        def __init__(self, text_of, eot: int, keep: int, items: int = 1, *,
                     past_ended: bool = False) -> None:
            self.text_of, self.eot, self.keep, self.items = text_of, int(eot), int(keep), int(items)
            self.past_ended = bool(past_ended) and self.keep > 1
            self.start: int | None = None
            self.ended = None
            self.fired: list[int | None] = [None] * self.items
            self.unsure: list[bool] = [False] * self.items
            self._out = None  # the rows it holds for, on the device

        @property
        def fired_at(self) -> int | None:
            return self.fired[0]

        def looped(self, rows: list[list[int]]) -> bool:
            return all(compression_ratio(self.text_of(r)) > LOOP_STOP_RATIO for r in rows)

        def __call__(self, input_ids, scores, **kwargs):
            torch = _torch()
            n_rows, length = input_ids.shape
            group = n_rows // self.items
            if self.start is None:  # the decoder prompt, and the token just chosen
                self.start = length - 1
            if self._out is None or self._out.shape[0] != n_rows:
                self._out = torch.zeros(n_rows, dtype=torch.bool, device=input_ids.device)
            if all(f is not None for f in self.fired):
                return self._out
            hit = (input_ids.view(self.items, group, length)[:, : self.keep, -1] == self.eot).any(dim=1)
            self.ended = hit if self.ended is None else self.ended | hit
            n = length - self.start
            if n >= LOOP_STOP_MIN_TOKENS and n % LOOP_STOP_EVERY == 0:
                ended = self.ended.tolist()
                open_ = [i for i in range(self.items)
                         if self.fired[i] is None and (self.past_ended or not ended[i])]
                new = [i for i in open_
                       if self.looped(input_ids[i * group:(i + 1) * group].tolist())]
                if new:
                    out = self._out.clone()  # a new tensor: generate may keep the last one
                    for i in new:
                        self.fired[i], self.unsure[i] = n, bool(ended[i])
                        out[i * group:(i + 1) * group] = True
                    self._out = out
            return self._out

    return _LoopStop


# Cached but unused CUDA memory past which a batched decode gives it back. Batches of other
# lengths fragment the cache; on Windows a reserve past the card's memory spills into shared
# (host) memory and every later step runs slower instead of failing (FLEURS ko at B=4 and 8:
# 6 GB spilled with 5.4 GB allocated at most).
_CUDA_CACHE_SLACK = 512 * 2**20


def _trim_cuda_cache(torch) -> None:
    """Free the CUDA cache when it holds more than _CUDA_CACHE_SLACK beyond what is allocated
    (no effect on any result: only memory nothing uses goes)."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return
    if cuda.memory_reserved() - cuda.memory_allocated() > _CUDA_CACHE_SLACK:
        cuda.empty_cache()


_SUPPRESS_PATCHED: list = []  # the processor classes whose __call__ _cache_suppress_masks replaced
# (vocabulary size, device, stream, token tuple) -> the mask, across generate calls (review
# SMW-09); a few at most, emptied when the STT lets a model go (forget_suppress_masks)
_SUPPRESS_MASKS: dict = {}
_SUPPRESS_MASKS_MAX = 8


def forget_suppress_masks() -> None:
    """Let the suppress-token masks kept across generate calls go (their CUDA memory)."""
    _SUPPRESS_MASKS.clear()


def _token_tuple(tokens) -> tuple[int, ...] | None:
    """A processor's tokens as given, when they are a list of ints (no device read)."""
    if isinstance(tokens, list | tuple) and all(type(t) is int for t in tokens):
        return tuple(tokens)
    return None


def _cache_suppress_masks() -> None:
    """Whisper's suppress-token masks made once per generate call instead of at every step
    (2026-11-16). transformers' SuppressTokensLogitsProcessor builds its vocabulary mask with
    torch.isin at each step; with Whisper's ~90 suppressed tokens isin takes its sort path on
    CUDA: 2.1 ms and 3 synchronizations a step (opt-isin-bench) against 0.05 ms for a mask
    made once (the scores the same, bit for bit). SuppressTokensAtBeginLogitsProcessor builds
    its mask at every step too and uses it only at the begin index. A processor is made per
    generate call, so its mask is cached on the instance (vocabulary size and device checked
    at every step). The patch applies only to the transformers whose processors have the
    attributes it reads; otherwise generate keeps its own. Across generate calls (review
    SMW-09): a processor given its tokens as a list of ints takes the mask made for the same
    tokens, vocabulary size, device and CUDA stream by an earlier one (_SUPPRESS_MASKS; the
    same stream, so the mask is made before it is read)."""
    if _SUPPRESS_PATCHED:
        return
    try:
        torch = _torch()
        from transformers.generation import logits_process as lp
    except ImportError:  # a wrapper over a stand-in model (tests without torch)
        return

    sup = getattr(lp, "SuppressTokensLogitsProcessor", None)
    begin = getattr(lp, "SuppressTokensAtBeginLogitsProcessor", None)
    if sup is None or begin is None:
        return

    def mask(proc, scores, tokens):
        key = (scores.shape[-1], scores.device)
        got = proc.__dict__.get("_aa_suppress_mask")
        if got is None or got[0] != key:
            listed, shared, made = proc.__dict__.get("_aa_tokens"), None, None
            if listed is not None:
                dev = scores.device
                stream = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else 0
                shared = (*key, stream, listed)
                made = _SUPPRESS_MASKS.get(shared)
            if made is None:
                vocab = torch.arange(scores.shape[-1], device=scores.device)
                made = torch.isin(vocab, tokens.to(scores.device))
                if shared is not None:
                    while len(_SUPPRESS_MASKS) >= _SUPPRESS_MASKS_MAX:
                        _SUPPRESS_MASKS.pop(next(iter(_SUPPRESS_MASKS)))
                    _SUPPRESS_MASKS[shared] = made
            got = (key, made)
            proc._aa_suppress_mask = got
        return got[1]

    sup_init, begin_init = sup.__init__, begin.__init__

    def sup_init_listed(self, *args, **kwargs):
        sup_init(self, *args, **kwargs)
        self._aa_tokens = _token_tuple(args[0] if args else kwargs.get("suppress_tokens"))

    def begin_init_listed(self, *args, **kwargs):
        begin_init(self, *args, **kwargs)
        self._aa_tokens = _token_tuple(args[0] if args else kwargs.get("begin_suppress_tokens"))

    def sup_call(self, input_ids, scores):
        return torch.where(mask(self, scores, self.suppress_tokens), -float("inf"), scores)

    def begin_call(self, input_ids, scores):
        if input_ids.shape[-1] != self.begin_index:
            return scores
        return torch.where(mask(self, scores, self.begin_suppress_tokens), -float("inf"), scores)

    probe_s, probe_b = sup([1]), begin([1], 1)
    if not (hasattr(probe_s, "suppress_tokens") and hasattr(probe_b, "begin_suppress_tokens")
            and hasattr(probe_b, "begin_index")):
        return
    sup.__call__, begin.__call__ = sup_call, begin_call
    sup.__init__, begin.__init__ = sup_init_listed, begin_init_listed
    _SUPPRESS_PATCHED.extend([sup, begin])


_TIMESTAMPS_PATCHED: list = []  # (WhisperTimeStampLogitsProcessor, its own __call__) once patched


def _vector_timestamps() -> None:
    """Whisper's timestamp rules (transformers' WhisperTimeStampLogitsProcessor) on the device,
    for the whole batch at once (2026-11-19). transformers reads every row's tokens back to the
    host at each step (``input_ids.tolist()``: a synchronization), walks them in Python and masks
    row by row, a kernel launch a row; DiCoW decodes its timestamped windows at 8 windows x 5
    beams. ``_timestamp_rules`` sets the same positions to -inf from the tokens on the device, so
    the scores are the same bit for bit (tests compare both on random batches). A processor
    whose ids are not plain ints, or a transformers without these attributes, keeps
    transformers' own call."""
    if _TIMESTAMPS_PATCHED:
        return
    try:
        torch = _torch()
        from transformers.generation import logits_process as lp
    except ImportError:  # a wrapper over a stand-in model (tests without torch)
        return
    cls = getattr(lp, "WhisperTimeStampLogitsProcessor", None)
    if cls is None:
        return
    plain = cls.__call__
    names = ("timestamp_begin", "eos_token_id", "no_timestamps_token_id", "begin_index")

    def call(self, input_ids, scores):
        ids = [getattr(self, n, None) for n in names]
        cap = getattr(self, "max_initial_timestamp_index", None)
        if (not all(type(v) is int for v in ids) or not (cap is None or type(cap) is int)
                or not hasattr(self, "_detect_timestamp_from_logprob")
                or input_ids.dim() != 2 or scores.dim() != 2):
            return plain(self, input_ids, scores)
        return _timestamp_rules(torch, self, input_ids, scores, *ids)

    cls.__call__ = call
    _TIMESTAMPS_PATCHED.append((cls, plain))


def _timestamp_rules(torch, proc, input_ids, scores, tb: int, eos: int, notimestamps: int,
                     begin: int):
    """transformers' WhisperTimeStampLogitsProcessor.__call__ without the host: the same -inf
    positions for every row. After the begin index a timestamp just written after text (the
    first of a pair) forbids text up to the end token, one written after a timestamp forbids
    timestamps; a row's timestamps below its latest (below it plus one, but for the first of a
    pair) are forbidden; at the begin index text is, and timestamps past the initial cap; then,
    on those scores, text is forbidden where the timestamps' total log-probability beats the
    best text token's."""
    neg = -float("inf")
    out = scores.clone()
    out[:, notimestamps] = neg
    seq = input_ids[:, begin:]
    n = int(seq.shape[1])
    vocab = torch.arange(out.shape[-1], device=out.device)
    if n:
        stamp = seq >= tb
        last = stamp[:, -1]
        before = stamp[:, -2] if n >= 2 else torch.ones_like(last)
        opens = last & ~before  # a timestamp after text: the first of a pair
        out.masked_fill_(((last & before)[:, None] & (vocab >= tb)[None, :])
                         | (opens[:, None] & (vocab < eos)[None, :]), neg)
        at = torch.where(stamp, torch.arange(n, device=seq.device), -1).amax(dim=1)
        latest = seq.gather(1, at.clamp(min=0)[:, None])[:, 0]
        lowest = torch.where(at >= 0, latest + (~opens).long(), tb)
    else:
        lowest = torch.full((out.shape[0],), tb, dtype=torch.long, device=out.device)
    out.masked_fill_((vocab >= tb)[None, :] & (vocab[None, :] < lowest[:, None].to(vocab.device)),
                     neg)
    if input_ids.shape[1] == begin:
        out[:, :tb] = neg
        cap = proc.max_initial_timestamp_index
        if cap is not None:
            out[:, tb + cap + 1:] = neg
    if proc._detect_timestamp_from_logprob:
        logprobs = torch.nn.functional.log_softmax(out.float(), dim=-1)
        stamps = logprobs[:, tb:].logsumexp(dim=-1)
        text = logprobs[:, :tb].max(dim=-1).values
        out[:, :tb].masked_fill_((stamps > text).unsqueeze(-1), neg)
    return out


# The one graph pool per device, shared with parakeet's (see _cudagraph).
_graph_pool = _cudagraph.graph_pool
_side_stream = _cudagraph.side_stream


def _processors(items: list):
    from transformers import LogitsProcessorList

    return LogitsProcessorList(items)


def _eos_ids(model, tok) -> set[int]:
    """The token ids that end a generation (the generation config's, else the tokenizer's)."""
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = tok.eos_token_id
    ids = ids if isinstance(ids, list | tuple) else [ids]
    return {int(i) for i in ids if i is not None}


def _pad_batch(torch, items: list, how: dict[str, tuple[str, float]]) -> dict:
    """One batch from single-row processor outputs: each key's rows padded along their last
    axis to the longest, on the side and with the value `how` gives for that key. A key
    `how` does not name is refused (its padding is unknown), so the caller decodes one by
    one instead."""
    keys = set(items[0].keys())
    if any(set(it.keys()) != keys for it in items):
        raise ValueError("processor outputs with different keys")
    unknown = keys - how.keys()
    if unknown:
        raise ValueError(f"cannot pad processor outputs {sorted(unknown)}")
    batch = {}
    for key in items[0]:
        side, value = how[key]
        rows = [it[key] for it in items]
        n = max(r.shape[-1] for r in rows)
        padded = []
        for r in rows:
            fill = r.new_full((*r.shape[:-1], n - r.shape[-1]), value)
            padded.append(torch.cat([fill, r] if side == "left" else [r, fill], dim=-1))
        batch[key] = torch.cat(padded, dim=0)
    return batch


def _prompt_mask(torch, inputs):
    """The prompt's 2-D attention mask (all ones when the processor gives none)."""
    mask = inputs.get("attention_mask")
    if mask is None:
        ids = inputs["input_ids"]
        mask = torch.ones(ids.shape, dtype=torch.long, device=ids.device)
    return mask


def _cut(layer, window: list[int], key, value, *_args, **_kw):
    """The update of a static cache's `layer` (a weak reference) of which the first window[0]
    places are read."""
    own = layer()
    keys, values = type(own).update(own, key, value)
    return keys[:, :, : window[0]], values[:, :, : window[0]]


class _GraphStep:
    """One captured decoding step of a language model over a static key/value cache, for
    `rows` rows and `length` cache positions (see ``_GraphGreedy``). Its buffers keep their
    addresses: ``load`` fills them for a decode, each ``replay`` runs one step. `windows`: the
    step is captured for these many positions of the cache too (as long as the tokens are within
    them, it reads no more), and its attention copies nothing (module ``_gqa``). `top`: how many of
    the likeliest tokens of a step it gives (`best`: log-probabilities, `best_ids`)."""

    def __init__(self, torch, lm, head, *, rows: int, length: int, eos: list[int], pad_id: int,
                 remap: tuple[int, int] | None, windows: tuple[int, ...] = (), top: int = 0):
        from transformers import StaticCache

        dev = head.weight.device
        self.rows, self.length, self.top = rows, length, top
        self.best = torch.zeros((rows, top), dtype=torch.float32, device=dev)
        self.best_ids = torch.zeros((rows, top), dtype=torch.long, device=dev)
        self.cache = StaticCache(config=lm.config, max_cache_len=length)
        self.tok = torch.full((rows, 1), pad_id, dtype=torch.long, device=dev)
        self.pos = torch.zeros((rows, 1), dtype=torch.long, device=dev)
        self.mask = torch.zeros((rows, 1, 1, length), dtype=torch.bool, device=dev)
        self.wpos = torch.zeros(1, dtype=torch.long, device=dev)
        self.live = torch.ones(rows, dtype=torch.bool, device=dev)
        self.eos = torch.tensor(eos, dtype=torch.long, device=dev)
        self.nxt = torch.zeros(rows, dtype=torch.long, device=dev)
        self.lp = torch.zeros(rows, dtype=torch.float32, device=dev)
        window = [length]
        if windows:
            for layer in self.cache.layers:
                layer.update = functools.partial(_cut, weakref.ref(layer), window)

        def step():
            ids = self.tok
            if remap is not None:
                ids = torch.where(ids == remap[0], remap[1], ids)
            self.mask.index_fill_(3, self.wpos, True)
            mask = self.mask[..., : window[0]] if windows else self.mask
            hidden = lm(input_ids=ids, attention_mask=mask, position_ids=self.pos,
                        past_key_values=self.cache, use_cache=True).last_hidden_state
            logits = head(hidden[:, -1:, :])[:, -1, :].float()
            # as generate's greedy step: argmax of the float32 scores, the pad token for a row
            # already finished, a row finished by an end token
            nxt = torch.where(self.live, logits.argmax(-1), pad_id)
            lps = torch.log_softmax(logits, dim=-1)
            self.lp.copy_(lps.amax(dim=-1))
            if top:
                best, best_ids = lps.topk(top, dim=-1)
                self.best.copy_(best)
                self.best_ids.copy_(best_ids)
            self.live.logical_and_(~(nxt[:, None] == self.eos[None, :]).any(-1))
            self.nxt.copy_(nxt)
            self.tok.copy_(nxt[:, None])
            self.pos.add_(1)
            self.wpos.add_(1)

        # warm-up on a side stream (allocations, kernel selection), then the capture; the
        # warm-up's writes are overwritten by every load
        self.graphs = []  # (the positions it reads, the step), the shortest first
        with _gqa.grouped() if windows else contextlib.nullcontext():
            for places in sorted({*(w for w in windows if w < length), length}):
                window[0] = places
                side = _side_stream(torch, dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        for layer in self.cache.layers:  # within the window
                            layer.cumulative_length.fill_(0)
                        self.wpos.fill_(0)
                        step()
                torch.cuda.current_stream(dev).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=_graph_pool(torch, dev)):
                    step()
                self.graphs.append((places, graph))

    def replay(self, place: int) -> None:
        """The step whose tokens are at `place` of the cache."""
        next(g for w, g in self.graphs if w > place).replay()

    def load(self, torch, prefill, mask, first, n: int) -> None:
        """The prompt's cache (`prefill`, a DynamicCache of `n` positions), its 2-D attention
        mask and the first generated token, for the first `len(first)` rows; any further rows
        repeat the last one (their results are not read)."""
        b = first.shape[0]
        idx = torch.tensor(list(range(b)) + [b - 1] * (self.rows - b), device=first.device)
        for mine, theirs in zip(self.cache.layers, prefill.layers, strict=True):
            mine.keys[:, :, :n].copy_(theirs.keys[idx])
            mine.values[:, :, :n].copy_(theirs.values[idx])
            mine.cumulative_length.fill_(n)
        m = mask[idx].to(torch.bool)
        self.mask.zero_()
        self.mask[:, 0, 0, :n] = m
        self.pos.copy_(m.long().sum(-1, keepdim=True))  # generate: the last position + 1
        self.wpos.fill_(n)
        f = first[idx]
        self.live.copy_(~(f[:, None] == self.eos[None, :]).any(-1))
        self.tok.copy_(f[:, None])

    def begin_rows(self, n: int) -> None:
        """Before ``load_row``: nothing attended yet; the steps write after `n` prompt slots."""
        self.mask.zero_()
        self.wpos.fill_(n)

    def load_row(self, j: int, prefill, mask, first, n: int, k: int = 0) -> None:
        """Row `j`: one prompt (its 2-D attention mask `mask` [1, n_j]), the last n_j positions of
        row `k` of `prefill` (a DynamicCache), right-aligned in the first `n` slots, and its first
        generated token (`first`, [1]). Its positions go on from the prompt's last + 1, as in
        ``load`` of the prompt alone."""
        n_j = int(mask.shape[-1])
        for mine, theirs in zip(self.cache.layers, prefill.layers, strict=True):
            mine.keys[j, :, n - n_j:n].copy_(theirs.keys[k, :, -n_j:])
            mine.values[j, :, n - n_j:n].copy_(theirs.values[k, :, -n_j:])
            mine.cumulative_length.fill_(n)
        m = mask[0].to(self.mask.dtype)
        self.mask[j, 0, 0, n - n_j:n] = m
        self.pos[j].copy_(m.long().sum(-1, keepdim=True))
        self.live[j:j + 1].copy_(~(first[:, None] == self.eos[None, :]).any(-1))
        self.tok[j].copy_(first)

    def fill_spare(self, b: int, n: int) -> None:
        """Rows `b`.. (unused) as copies of row b - 1 (their results are not read)."""
        if b >= self.rows:
            return
        last = slice(b - 1, b)
        for layer in self.cache.layers:
            for full in (layer.keys, layer.values):
                full[b:, :, :n].copy_(full[last, :, :n].expand_as(full[b:, :, :n]))
        for buf in (self.mask, self.pos, self.live, self.tok):
            buf[b:].copy_(buf[last].expand_as(buf[b:]))


class _GraphGreedy:
    """Greedy decoding of a speech LLM (Granite Speech, Qwen3-ASR) with every step after the
    first replayed from a CUDA graph (2026-11-16 speed work). At batch 1 their language models
    took 60-70 ms a token on the i7-10750H, nearly all of it Python and kernel launches for
    28-40 layers; a replayed step costs only its GPU work.

    The prompt goes through the model's own generate for one token: the same prefill, first
    token and first log-probability as generate. Its key/value cache is copied into a static
    cache, and each later step is one replay of a captured step of the language model: the
    token embedded (``remap``: an id the model's own forward maps to another first, Granite's
    audio placeholder to 0), attention over the static cache under a mask holding the prompt's
    padding and the steps so far, the next token as generate takes it and its log-probability
    as ``_StepLogprobs`` takes it. A row ends at its first end token, as generate cuts it.

    The step attends over the whole static cache with the unused part masked out, where
    generate attends over the tokens so far: the same up to the rounding of the attention
    kernel. One step is kept per batch size in use (batch 1 and one batched size; a smaller
    batch runs in a larger step's spare rows), its cache rounded up to ``ALIGN`` positions
    and grown when a decode needs more. A batched step's cache holds at most ``ROW_BUDGET``
    bytes past one row's: ``decode_rows`` decodes no more prompts together than that allows,
    and a step captured anew has no more rows than it allows (a smaller batch keeps its own
    rows)."""

    # opt-llm-align (2026-11-17): 64 in place of 256 gave the same tokens and log-probabilities bit for bit
    # (Granite and Qwen3-ASR, 1 to 4 rows, 14 chunks of EN2002a) and as fast, with 15-56 MB less cache
    ALIGN = 64
    # opt-llm-mem-r2 (2026-11-17): Granite at 4 rows x 1024 positions held 336 MB of cache
    # against one row's 82 MB, past the +5 % CUDA rule on items peaking in the Granite phase
    ROW_BUDGET = 160 * 2**20
    # how many positions past the prompts the shorter graphs of a step read (``_GraphStep``'s
    # windows; they and its attention without copies are a small model's, whose rows' caches are
    # most of what a step reads: ``QwenAsr.SMALL_WINDOWS``)
    WINDOWS: tuple[int, ...] = ()
    # positions (padding included) of the prompts read together: the audio encoder's convolutions
    # of eight clips of 30 s took 1.4 GB (Rumble-2-Flash, drafts-many, 2026-11-24)
    TOGETHER_POSITIONS = 2048
    # how many of the likeliest tokens of every step ``decode_rows`` tells (``drafts.Choices``)
    TOP = 0
    # whether ``decode_rows`` of prompts it can join writes each text where it has come to (module
    # ``flow``); a small model's
    FLOW = False

    def _joinable(self, lengths: list[int], most: int) -> int:
        """How many of the next prompts (their lengths, in order; at least one) are read together."""
        k, n = 1, lengths[0]
        while k < min(most, len(lengths)) and (k + 1) * max(n, lengths[k]) <= self.TOGETHER_POSITIONS:
            n = max(n, lengths[k])
            k += 1
        return k

    def _position_bytes(self) -> int | None:
        """Bytes of one row's cache position (keys and values of every layer); None when the
        language model gives no config to tell (no row limit then)."""
        try:
            cfg = self.lm.config
            heads = int(cfg.num_attention_heads)
            kv = int(getattr(cfg, "num_key_value_heads", None) or heads)
            dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // heads)
            size = next(self.lm.parameters()).element_size()
            return int(cfg.num_hidden_layers) * 2 * kv * dim * size
        except (AttributeError, StopIteration, TypeError):
            return None

    def _row_cap(self, length: int) -> int:
        """The most rows a step of `length` positions may have under ROW_BUDGET."""
        per = self._position_bytes()
        if not per:
            return 1 << 30
        return 1 + self.ROW_BUDGET // (length * per)

    def _aligned(self, need: int) -> int:
        return -(-need // self.ALIGN) * self.ALIGN

    def next_group(self, lengths: list[int], max_new_tokens: int) -> int:
        """How many of the next prompts (their lengths, in order; at least one) ``decode_rows``
        decodes together: the most that a captured batched step takes as it is, or that a
        step captured for them may hold under ROW_BUDGET (its cache as long as the longest
        step it frees)."""
        longest = max((s.length for s in self.steps.values()), default=0)
        r, n = 1, lengths[0]
        while r < len(lengths):
            n2 = max(n, lengths[r])
            need = self._aligned(n2 + max_new_tokens)
            kept = any(rows > r and s.length >= need for rows, s in self.steps.items())
            if not kept and r + 1 > self._row_cap(max(need, longest)):
                break
            r, n = r + 1, n2
        return r

    def __init__(self, model, *, eos: set[int], pad_id: int, remap: tuple[int, int] | None):
        self.lm, self.head = model.model.language_model, model.lm_head
        self.eos, self.pad_id, self.remap = sorted(eos), int(pad_id), remap
        self.steps: dict[int, _GraphStep] = {}
        self._pass = None  # what reads a draft (module drafts)
        self._flow = None  # what writes many texts (module flow)

    @staticmethod
    def usable(model) -> bool:
        """CUDA, the sdpa attention (the step's boolean mask is an sdpa mask), no adapters."""
        try:
            lm = model.model.language_model
            return (model.lm_head.weight.is_cuda
                    and getattr(lm.config, "_attn_implementation", None) == "sdpa"
                    and not getattr(model, "_hf_peft_config_loaded", False))
        except Exception:  # noqa: BLE001 - a model without these parts decodes through generate
            return False

    def _step(self, torch, b: int, need: int, n: int = 0) -> _GraphStep:
        """The step for `b` rows of `need` positions, `n` of them the prompts'."""
        length = self._aligned(need)
        batched = [r for r in self.steps if r > 1]
        if b == 1 and not batched:
            rows = 1
        else:  # a batched step also takes smaller batches and single prompts, in its spare rows
            rows = min((r for r in batched if r >= b), default=b)
        old = self.steps.get(rows)
        if old is not None and old.length >= length and (not self.TOP or old.top >= self.TOP):
            return old
        old = None
        # freed before the new one is captured (no reference left here either): a step of this
        # size whose cache is too short, and for a batched step every other (the new cache is as
        # long as the longest freed; batch 1's would only add memory, 96 MB for Granite, while a
        # batched step serves its prompts too). A graph freed after a later capture, then
        # empty_cache, left the later graph reading freed memory (Qwen3-ASR batched, opt-wgraph
        # 2026-11-16).
        for r in [r for r in self.steps if r == rows or rows > 1]:
            length = max(length, self.steps.pop(r).length)
        # a larger step grown longer could pass ROW_BUDGET: then only as many rows as it allows
        rows = max(b, min(rows, self._row_cap(length)))
        more: dict = {"windows": tuple(self._aligned(n + k) for k in self.WINDOWS)} if self.WINDOWS else {}
        if self.TOP:
            more["top"] = self.TOP
        self.steps[rows] = _GraphStep(torch, self.lm, self.head, rows=rows, length=length,
                                      eos=self.eos, pad_id=self.pad_id, remap=self.remap, **more)
        return self.steps[rows]

    def _drafting(self, torch, need: int, rows: int = 1):
        """The pass that reads the drafts of `rows` texts, for `need` positions and its own last
        tokens past them."""
        from audioanalizer.pipeline.stages import drafts

        length = self._aligned(need + drafts.WIDTH)
        if self._pass is None or self._pass.length < length or self._pass.rows < rows:
            self._pass = None  # freed before the new one is captured (``_step``)
            self._pass = drafts.Pass(torch, self.lm, self.head, rows=rows, length=length,
                                     pad_id=self.pad_id, remap=self.remap)
        return self._pass

    def flows(self, prompts: int, max_new_tokens: int) -> bool:
        """Whether module ``flow`` writes so many texts (their prompts are put where the model is as
        they are read)."""
        return self.FLOW and prompts > 1 and max_new_tokens > 1

    def _flowing(self, torch, rows: int, length: int):
        """The step of module ``flow`` for `rows` texts of `length` places, or the last one if it
        has those places and nearly as many rows."""
        from audioanalizer.pipeline.stages import flow

        length = self._aligned(length)
        old = self._flow
        if old is None or old.length < length or old.rows < flow.ENOUGH * rows or old.top < self.TOP:
            old = self._flow = None  # freed before the new one is captured (``_step``)
            old = self._flow = flow.Step(torch, self.lm, self.head, rows=rows, length=length,
                                         pad_id=self.pad_id, remap=self.remap, top=self.TOP)
        return old

    @staticmethod
    def _prefill(generate, inputs: dict, mask, first_steps: _StepLogprobs | None = None):
        """The first tokens [b] after the prompts of `inputs` (`mask`: their 2-D attention mask),
        their log-probabilities and the prompts' key/value cache."""
        first_steps = first_steps or _StepLogprobs()
        out = generate(**inputs, max_new_tokens=1, do_sample=False, num_beams=1,
                       logits_processor=_processors([first_steps]), return_dict_in_generate=True)
        prefill = out.past_key_values
        if prefill is None or int(prefill.get_seq_length()) != int(mask.shape[-1]):
            raise RuntimeError("the prefill cache does not hold the prompt")
        return out.sequences[:, -1], first_steps.steps[0], prefill

    def decode(self, generate, inputs: dict, mask, *, max_new_tokens: int,
               draft: list[int] | None = None, say: Callable | None = None,
               ) -> list[tuple[list[int], float | None]]:
        """The rows of `inputs` (generate's keyword arguments; `mask` their 2-D attention
        mask) decoded greedily: per row its tokens up to and with its first end token (at most
        `max_new_tokens`) and their mean log-probability (non-finite steps left out). `draft`: the
        tokens a smaller model wrote for a single row, and `say` what it has to say of others
        (module ``drafts``)."""
        torch = _torch()
        first, first_lps, prefill = self._prefill(generate, inputs, mask)
        b, n = mask.shape
        toks, lps = [first], [first_lps]
        if b == 1 and max_new_tokens > 1 and (draft is not None or self._pass is not None) and bool(mask.all()):
            from audioanalizer.pipeline.stages import drafts

            step = self._drafting(torch, n + max_new_tokens)
            step.load(0, prefill, n)
            del prefill
            return [self._written(drafts.write(step, torch, drafts.Text(
                int(first[0]), float(first_lps[0]), draft or [], n, ends=set(self.eos),
                room=max_new_tokens, say=say)))]
        if max_new_tokens > 1:
            step = self._step(torch, b, n + max_new_tokens, n)
            step.load(torch, prefill, mask, first, n)
            del prefill
            for k in range(max_new_tokens - 1):
                if not bool(step.live[:b].any()):
                    break
                step.replay(n + k)
                toks.append(step.nxt[:b].clone())
                lps.append(step.lp[:b].clone())
        return self._rows(torch, toks, lps)

    @staticmethod
    def _written(text) -> tuple[list[int], float | None]:
        """A drafts.Text as ``decode`` returns a row."""
        vals = np.asarray(text.lps, dtype=np.float32)
        vals = vals[np.isfinite(vals)]
        return text.ids, float(vals.mean()) if vals.size else None

    def decode_drafted(self, generate, join, prompts: list[tuple[dict, object]], drafted: list[list[int]],
                       *, max_new_tokens: int, says: list[Callable | None] | None = None,
                       ) -> list[tuple[list[int], float | None] | None]:
        """``decode`` of several prompts, each by its draft (a smaller model's tokens, module
        ``drafts``), several in a pass; None for one whose text goes far past its draft. `join`
        makes one batch of some of the prompts."""
        from collections import deque

        from audioanalizer.pipeline.stages import drafts

        torch = _torch()
        ends = set(self.eos)
        lengths = [int(mask.shape[-1]) for _inputs, mask in prompts]
        rooms = [drafts.room(d, max_new_tokens) for d in drafted]
        needs = [n + m for n, m in zip(lengths, rooms, strict=True)]
        results: list[tuple[list[int], float | None] | None] = [None] * len(prompts)
        for rows, group in drafts.groups(needs, self._position_bytes(), lambda n: self._aligned(n + drafts.WIDTH)):
            step = self._drafting(torch, max(needs[k] for k in group), rows)
            waiting, ready, texts = deque(group), deque(), {}  # ready: their prompts read, not in a row
            while waiting or ready or texts:
                for r in range(step.rows):
                    if r in texts:
                        continue
                    if waiting and not ready:
                        some = self._joinable([lengths[k] for k in itertools.islice(waiting, drafts.TOGETHER)],
                                              min(drafts.TOGETHER, rows))
                        taken = [waiting.popleft() for _ in range(some)]
                        inputs, mask = prompts[taken[0]] if some == 1 else join([prompts[k] for k in taken])
                        firsts, first_lps, prefill = self._prefill(generate, inputs, mask)
                        ready.extend((k, first, lp, prefill, j) for j, (k, first, lp) in enumerate(
                            zip(taken, firsts.tolist(), first_lps.tolist(), strict=True)))
                        del prefill
                    if not ready:
                        break
                    k, first, lp, prefill, j = ready.popleft()
                    step.load(r, prefill, lengths[k], j)
                    texts[r] = (k, drafts.Text(first, lp, drafted[k], lengths[k], ends=ends, room=rooms[k],
                                               say=says[k] if says else None))
                    del prefill  # the last of those read together lets go of their cache
                for r, (k, text) in list(texts.items()):
                    if text.done:
                        if text.ended or rooms[k] == max_new_tokens:
                            results[k] = self._written(text)
                        del texts[r]
                if not texts:
                    continue
                asked = [texts[r][1].next() if r in texts else ([], 0, []) for r in range(step.rows)]
                got = step.run(torch, *(list(part) for part in zip(*asked, strict=True)))
                for r, (_k, text) in texts.items():
                    text.take(*got[r])
        return results

    def decode_rows(self, generate, prompts: list[tuple[dict, object]], *, max_new_tokens: int,
                    longest_first: bool = False, join=None, together: int = 1,
                    ) -> list[tuple[list[int], float | None]]:
        """``decode`` of several prompts ((generate's keyword arguments, 2-D attention mask)
        each, as ``decode`` takes one) at once, as ``decode`` returns them. Each prompt's
        prefill runs alone, as its own ``decode`` runs it (the same first token, log-probability
        and key/value cache), and goes right-aligned into its row of a batched step, whose
        steps then decode every row together. Only one prompt's prefill cache is held at a
        time, not a padded batch's (opt-llm-mem, Granite at 4 rows: the padded prefill's cache,
        106 MB, was held beside the step's while it was copied in). More prompts than one step
        may hold under ROW_BUDGET go in turns (``next_group``), in the order given or, with
        `longest_first`, longest prompt first (stable; stt.llm_sort_rows): a group steps until
        its longest row ends, and a speech LLM's prompt holds its clip's audio, so clips of
        about the same length, which write about as many tokens, share their steps. The
        results come back in the order given either way. With `join` (which makes one batch of
        some of the prompts) the prefills of `together` prompts run together, and with ``FLOW`` the
        texts begin and end each on its own (module ``flow``). With ``TOP`` each
        result has two parts more: the log-probabilities and the ids of the likeliest tokens at
        every one of its own ((tokens, TOP) each)."""
        lengths = [int(mask.shape[-1]) for _inputs, mask in prompts]
        order = list(range(len(prompts)))
        if longest_first:
            order.sort(key=lambda k: -lengths[k])
        results: list = [None] * len(prompts)
        if join is not None and self.flows(len(prompts), max_new_tokens):
            from audioanalizer.pipeline.stages import flow

            return flow.decode(self, _torch(), generate, join, prompts,
                               max_new_tokens=max_new_tokens, together=together)
        i = 0
        while i < len(order):
            r = self.next_group([lengths[k] for k in order[i:]], max_new_tokens)
            group = order[i:i + r]
            rows = self._decode_group(generate, [prompts[k] for k in group], max_new_tokens=max_new_tokens,
                                      **({"join": join, "together": together} if join is not None else {}))
            for k, row in zip(group, rows, strict=True):
                results[k] = row
            i += r
        return results

    def _decode_group(self, generate, prompts: list[tuple[dict, object]], *, max_new_tokens: int,
                      join=None, together: int = 1) -> list[tuple]:
        torch = _torch()
        b = len(prompts)
        n = max(int(mask.shape[-1]) for _inputs, mask in prompts)
        step = self._step(torch, b, n + max_new_tokens, n) if max_new_tokens > 1 else None
        if step is not None:
            step.begin_rows(n)
        firsts, first_lps, begun = [], [], []
        lengths, at = [int(mask.shape[-1]) for _inputs, mask in prompts], 0
        while at < b:
            some = prompts[at: at + self._joinable(lengths[at:], together)]
            inputs, mask = some[0] if len(some) == 1 else join(some)
            scores = _StepLogprobs(self.TOP)
            first, lp, prefill = self._prefill(generate, inputs, mask, scores)
            begun.extend(scores.best)
            if step is not None:
                for k, (_inputs, own) in enumerate(some):
                    step.load_row(at + k, prefill, own, first[k:k + 1], n, k)
            del prefill
            at += len(some)
            firsts.append(first)
            first_lps.append(lp)
        toks, lps = [torch.cat(firsts)], [torch.cat(first_lps)]
        best = [tuple(map(torch.cat, zip(*begun, strict=True)))] if begun else []
        if step is not None:
            step.fill_spare(b, n)
            for k in range(max_new_tokens - 1):
                if not bool(step.live[:b].any()):
                    break
                step.replay(n + k)
                toks.append(step.nxt[:b].clone())
                lps.append(step.lp[:b].clone())
                if best:
                    best.append((step.best[:b].clone(), step.best_ids[:b].clone()))
        rows = self._rows(torch, toks, lps)
        if best:
            told = [torch.stack(part, dim=1).cpu().numpy() for part in zip(*best, strict=True)]
            rows = [(*row, *(part[j, : len(row[0])] for part in told)) for j, row in enumerate(rows)]
        return rows

    def _rows(self, torch, toks: list, lps: list) -> list[tuple[list[int], float | None]]:
        """Per row: its tokens up to and with its first end token, their mean log-probability
        (non-finite steps left out)."""
        tok_rows = torch.stack(toks, dim=1).tolist()
        lp_rows = torch.stack(lps, dim=1).cpu().numpy()
        ends = set(self.eos)
        results = []
        for row, lp in zip(tok_rows, lp_rows, strict=True):
            k = next((i + 1 for i, t in enumerate(row) if t in ends), len(row))
            vals = lp[:k][np.isfinite(lp[:k])]
            results.append(([int(t) for t in row[:k]], float(vals.mean()) if vals.size else None))
        return results


class _GraphDecoding:
    """For a speech-LLM wrapper (``processor``, ``model``): ``graph_decode`` True decodes
    through ``_GraphGreedy`` where it can run (CUDA, sdpa, no adapters), False through
    generate. A graph decode that fails turns it off for the wrapper; that call and the later
    ones go through generate."""

    graph_decode = True
    # decode_rows' longest_first (stt.llm_sort_rows, set at every load)
    sort_rows = False
    _graph_remap: str | None = None  # the config attribute of an id the forward maps to 0
    _greedy: _GraphGreedy | None = None
    _greedy_off = False
    # chunks a route hands ``transcribe_many`` at a time when stt.llm_batch is not set (2026-11-17,
    # opt-llm-sweep): decode_rows decodes as many of them together as ROW_BUDGET allows (Granite 3
    # at 30 s chunks); 12 is a multiple of 2, 3 and 4, so no group runs half empty. Qwen3-ASR sets
    # its own (QwenAsr.BATCH_AHEAD).
    BATCH_AHEAD = 12

    def batch_ahead(self) -> int:
        """How many chunks to decode together when stt.llm_batch is not set: BATCH_AHEAD with the
        graph decoder, 1 without it (one at a time, as before; generate would pad them into one
        batch, whose prefill cache took 106 MB more at 4 Granite rows)."""
        return self.BATCH_AHEAD if self._greedy_decoder() is not None else 1

    def _greedy_decoder(self) -> _GraphGreedy | None:
        if not self.graph_decode or self._greedy_off:
            return None
        if self._greedy is None:
            if not _GraphGreedy.usable(self.model):
                self._greedy_off = True
                return None
            try:  # a checkpoint without the ids it needs decodes through generate (review SML-16)
                eos = getattr(self.model.generation_config, "eos_token_id", None)
                eos = list(eos) if isinstance(eos, list | tuple) else [eos]
                pad = getattr(self.model.generation_config, "pad_token_id", None)
                remap = None
                if self._graph_remap:
                    remap = (int(getattr(self.model.config, self._graph_remap)), 0)
                self._greedy = _GraphGreedy(
                    self.model, eos=_eos_ids(self.model, self.processor.tokenizer),
                    pad_id=pad if pad is not None else eos[0], remap=remap)
            except Exception as exc:  # noqa: BLE001 - generate's own path instead
                self._greedy_failed(exc)
                return None
        return self._greedy

    def _greedy_failed(self, exc: Exception) -> None:
        import logging

        logging.getLogger(__name__).warning(
            "CUDA graph decoding off for %s after %s: %s", type(self.model).__name__,
            type(exc).__name__, str(exc)[:300])
        self._greedy, self._greedy_off = None, True


class GraniteSpeech(_GraphDecoding):
    """IBM Granite Speech through transformers (AutoModelForSpeechSeq2Seq)."""

    _graph_remap = "audio_token_id"  # GraniteSpeechModel embeds the audio placeholder as id 0

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> GraniteSpeech:
        _torch, dtype = _runtime(device)
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        kw = _pretrained_kwargs(cache_dir, offline)
        processor = AutoProcessor.from_pretrained(repo, **kw)
        model = _from_pretrained(AutoModelForSpeechSeq2Seq, repo, device, dtype=dtype, **kw)
        model.eval()
        return cls(processor, model, device)

    @staticmethod
    def prompt(language: str | None, keywords: list[str]) -> str:
        """The user turn: the card's transcription prompt, with the 5.0 language prefix
        when a language is forced and its keyword list when there are keywords."""
        parts = ["<|audio|>"]
        name = _GRANITE_LANGUAGE_NAMES.get(language or "")
        if name:
            parts.append(f"The speech is in {name}. Transcribe it exactly; do not translate. ")
        parts.append("transcribe the speech with proper punctuation and capitalization.")
        if keywords:
            parts.append(" Keywords: " + ", ".join(keywords[:_GRANITE_MAX_KEYWORDS]))
        return "".join(parts)

    def _inputs(self, clip: np.ndarray, language: str | None, keywords: list[str]):
        torch, _dtype = _runtime(self.device)
        tok = self.processor.tokenizer
        chat = [{"role": "user", "content": self.prompt(language, keywords)}]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        wav = torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32))[None]
        return self.processor(prompt, wav, device=self.device, return_tensors="pt").to(self.device)

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, keywords: list[str],
        max_new_tokens: int,
    ) -> LlmTranscript:
        torch, _dtype = _runtime(self.device)
        tok = self.processor.tokenizer
        inputs = self._inputs(clip, language, keywords)
        n_in = inputs["input_ids"].shape[-1]
        greedy = self._greedy_decoder()
        if greedy is not None:
            try:
                with torch.inference_mode():
                    ((new, lp),) = greedy.decode(
                        self.model.generate, dict(inputs), _prompt_mask(torch, inputs),
                        max_new_tokens=max_new_tokens)
                return LlmTranscript(tok.decode(new, skip_special_tokens=True).strip(), None, lp,
                                     len(new))
            except Exception as exc:  # noqa: BLE001 - decoded through generate instead
                self._greedy_failed(exc)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                output_scores=True, return_dict_in_generate=True,
            )
        new = out.sequences[0, n_in:]
        text = tok.decode(new, skip_special_tokens=True).strip()
        return LlmTranscript(text, None, _avg_logprob(self.model, out, len(new)), len(new))

    def transcribe_many(
        self, clips: list[np.ndarray], sr: int, *, languages: list[str | None],
        keywords: list[str], max_new_tokens: int,
    ) -> list[LlmTranscript]:
        """``transcribe`` of several clips: each clip's audio goes through the encoder alone
        (it has no padding mask, so padded audio would change its output), and the language
        model decodes them together (greedy) over their merged embeddings, left-padded with
        an attention mask. A clip's text matches its own decode up to the rounding of
        batched kernels. The log-probabilities are taken step by step (``_StepLogprobs``),
        not from stored scores, which would take a vocabulary-sized row per step per clip.
        With the graph decoder (``_GraphGreedy.decode_rows``) each clip's prompt and prefill
        are its own decode's, and only the steps after the first token run batched."""
        if len(clips) != len(languages):
            raise ValueError(f"{len(clips)} clips for {len(languages)} languages")
        if len(clips) <= 1:
            return [self.transcribe(c, sr, language=lang, keywords=keywords,
                                    max_new_tokens=max_new_tokens)
                    for c, lang in zip(clips, languages, strict=True)]
        torch, _dtype = _runtime(self.device)
        tok = self.processor.tokenizer
        model = self.model
        greedy = self._greedy_decoder()
        if greedy is not None:  # each clip's prompt as its own decode makes it, decoded together
            try:
                with torch.inference_mode():
                    prompts = []
                    for clip, language in zip(clips, languages, strict=True):
                        inputs = self._inputs(clip, language, keywords)
                        prompts.append((dict(inputs), _prompt_mask(torch, inputs)))
                    rows = greedy.decode_rows(model.generate, prompts, max_new_tokens=max_new_tokens,
                                              longest_first=self.sort_rows)
                    del prompts
                results = [LlmTranscript(tok.decode(new, skip_special_tokens=True).strip(),
                                         None, lp, len(new)) for new, lp in rows]
                _trim_cuda_cache(torch)
                return results
            except Exception as exc:  # noqa: BLE001 - decoded through generate instead
                self._greedy_failed(exc)
        with torch.inference_mode():
            embs = []
            for clip, language in zip(clips, languages, strict=True):
                inputs = self._inputs(clip, language, keywords)
                feats = inputs["input_features"]
                if feats.dtype != model.dtype:  # as GraniteSpeechModel.forward casts them
                    feats = feats.to(model.dtype)
                audio = model.get_audio_features(feats, return_dict=True).pooler_output
                embs.append(model.model.get_merged_audio_embeddings(
                    input_ids=inputs["input_ids"], audio_features=audio,
                    input_features_mask=inputs.get("input_features_mask"))[0])
            n = max(len(e) for e in embs)
            device = embs[0].device
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            pad = model.get_input_embeddings()(torch.tensor([pad_id], device=device))[0]
            batch = torch.stack([torch.cat([pad.expand(n - len(e), -1), e]) for e in embs])
            mask = torch.zeros((len(embs), n), dtype=torch.long, device=device)
            for j, e in enumerate(embs):
                mask[j, n - len(e):] = 1
            gen = model.generate
            if getattr(model, "_hf_peft_config_loaded", False):
                # Granite's generate turns its LoRA adapter off without input_features, and
                # here the audio is merged into the embeddings already
                model.enable_adapters()
                gen = super(type(model), model).generate
            steps = _StepLogprobs()
            out = gen(inputs_embeds=batch, attention_mask=mask, max_new_tokens=max_new_tokens,
                      do_sample=False, num_beams=1, logits_processor=_processors([steps]),
                      return_dict_in_generate=True)
        seq = out.sequences if hasattr(out, "sequences") else out
        ends = _eos_ids(model, tok)
        results = []
        for j in range(len(clips)):
            row = [int(t) for t in seq[j].tolist()]
            n_new = next((k + 1 for k, t in enumerate(row) if t in ends), len(row))
            text = tok.decode(row[:n_new], skip_special_tokens=True).strip()
            results.append(LlmTranscript(text, None, steps.mean(j, n_new), n_new))
        _trim_cuda_cache(torch)
        return results


class QwenAsr(_GraphDecoding):
    """Qwen3-ASR (``-hf`` checkpoint) through transformers."""

    # one chunk at a time unless stt.llm_batch says otherwise (opt-new2-quick, 2026-11-17): its
    # batched rows (2 at 30 s chunks, 1.4x faster decoding) differ from one-at-a-time decodes in
    # the rounding of batched kernels more often than Granite's (12 of 14 texts the same in
    # opt-llm-sweep, Granite 14 of 14), and on FLEURS Korean one such difference was a real error
    # (쓰여졌다 -> 수여졌다: 254 errors against 253 over the quick suite)
    BATCH_AHEAD = 1
    # a small one with a CTC head (Rumble-2-Flash): how many chunks it is given together (those of
    # an hour; the longest first), what the caches of those decoded together may hold
    # (``_GraphGreedy.ROW_BUDGET``; it has the GPU to itself), and its steps' shorter graphs
    SMALL_BATCH_AHEAD = 256
    SMALL_ROW_BUDGET = 1000 * 2**20
    SMALL_WINDOWS = (96, 224)
    SMALL_TOGETHER = 8  # prompts read together
    SMALL_FLOW = True  # its texts begin and end each on its own (module flow)
    draft_weight = 0.0  # what a draft's model has to say weighs (stt.draft_weight, module ``drafts``)
    ctc = None  # its CTC head (module ctc), which times its words
    names = _QWEN_NAMES  # of the languages it can be told
    _post: list | None = None  # what the head reads of the audio of the prompts being read

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device
        self._bytes: dict[int, bytes] = {}  # ``_token_bytes``

    def _listen(self, head) -> None:
        """Let the CTC head `head` time the words this model writes."""
        self.ctc, self.BATCH_AHEAD = head, self.SMALL_BATCH_AHEAD
        post = next(m for n, m in self.model.named_modules() if n.endswith("audio_tower.ln_post"))
        me = weakref.ref(self)

        def keep(_module, _args, out):
            if (own := me()) is not None and own._post is not None:
                own._post.append(out.detach())  # some of the prompts' at a time (``_qwen_cu``)

        post.register_forward_hook(keep)

    def _greedy_decoder(self) -> _GraphGreedy | None:
        greedy = super()._greedy_decoder()
        if greedy is not None and self.ctc is not None:
            greedy.ROW_BUDGET, greedy.WINDOWS = self.SMALL_ROW_BUDGET, self.SMALL_WINDOWS
            greedy.FLOW = self.SMALL_FLOW
        return greedy

    def _padding(self) -> dict[str, tuple[str, float]]:
        """How the processor pads a batch (``_pad_batch``)."""
        tok = self.processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        return {"input_ids": ("left", pad_id), "attention_mask": ("left", 0),
                "input_features": ("right", float(getattr(
                    self.processor.feature_extractor, "padding_value", 0.0))),
                "input_features_mask": ("right", 0)}

    def _joined(self, prompts: list[tuple[dict, object]]) -> tuple[dict, object]:
        """The inputs of several prompts as one batch's, padded as the processor pads a batch, and
        its 2-D attention mask."""
        batch = _pad_batch(_torch(), [inputs for inputs, _mask in prompts], self._padding())
        there = {key: value.to(self.model.device) for key, value in batch.items()}
        mask = batch.get("input_features_mask")
        if mask is not None:
            _qwen_cu.remember(self.model, mask.cpu(), there["input_features_mask"])
        return there, there["attention_mask"]

    def _heard(self) -> tuple[Callable, Callable, dict[int, np.ndarray]]:
        """The model's generate, ``_joined``, and what its CTC head (if any) reads of the audio of
        the prompts given to it, (frames, width) by the id() of their features."""
        heard: dict[int, np.ndarray] = {}
        if self.ctc is None:
            return self.model.generate, self._joined, heard
        members: dict[int, list[int]] = {}  # a batch's features -> its prompts'

        def join(prompts):
            inputs, mask = self._joined(prompts)
            members[id(inputs.get("input_features"))] = [id(m.get("input_features")) for m, _ in prompts]
            return inputs, mask

        def generate(**inputs):
            self._post = []
            try:
                out = self.model.generate(**inputs)
            finally:
                heads, self._post = self._post, None
            if heads:
                post = np.concatenate([h.float().reshape(-1, h.shape[-1]).cpu().numpy() for h in heads])
                own = members.pop(id(inputs.get("input_features")), None)
                if own is None:
                    heard[id(inputs.get("input_features"))] = post
                else:  # the encoder gives the prompts' frames one after the other
                    frames = (inputs["input_ids"] == self.model.config.audio_token_id).sum(-1).tolist()
                    if sum(frames) == len(post):
                        heard.update(zip(own, np.split(post, np.cumsum(frames)[:-1]), strict=True))
            return out

        return generate, join, heard

    def _timed(self, got: LlmTranscript, new, heard: np.ndarray | None) -> LlmTranscript:
        """The transcript of the generated tokens `new`, its words timed by the CTC head where
        that can be done."""
        if self.ctc is None or heard is None or not got.text:
            return got
        from audioanalizer.pipeline.stages import ctc

        tok = self.processor.tokenizer
        ids = [int(t) for t in (new[0] if getattr(new, "ndim", 1) == 2 else new)]
        special = set(tok.all_special_ids) | _eos_ids(self.model, tok)
        begin = tok.convert_tokens_to_ids("<asr_text>")  # after the language, if it wrote that
        if begin in ids:
            ids = ids[len(ids) - ids[::-1].index(begin):]
        ids = [t for t in ids if t not in special]
        words = ctc.words(self.ctc, heard, ids, tok, unspaced=got.language in _UNSPACED_LANGUAGES)
        if words and "".join(w.text for w in words).strip() == got.text:
            got.words = as_units(words, got.language)
        return got

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> QwenAsr:
        _torch, dtype = _runtime(device)
        import transformers

        kw = _pretrained_kwargs(cache_dir, offline)
        model_cls = (
            getattr(transformers, "Qwen3ASRForConditionalGeneration", None)
            or transformers.AutoModelForMultimodalLM
        )
        _tokjson.install()  # tokenizer.json's added tokens read from its head (no added_tokens_decoder)
        _qwen_cu.install()  # its audio encoder's attention windows made on the CPU (audioanalizer._qwen_cu)
        _qwen3_kernels.install()  # its language model's small steps as kernels of ours
        processor = transformers.AutoProcessor.from_pretrained(repo, **kw)
        model = _from_pretrained(model_cls, repo, device, dtype=dtype, **kw)
        model.eval()
        made = cls(processor, model, device)
        more = _MORE_NAMES.get(repo)
        if more:
            from transformers.models.qwen3_asr import processing_qwen3_asr

            processing_qwen3_asr.LANGUAGE_CODE_TO_NAME.update(more)  # it refuses other names
            made.names = {**_QWEN_NAMES, **more}
        from audioanalizer.pipeline.stages import ctc

        head = ctc.Head.beside(repo, cache_dir)
        if head is not None:
            made._listen(head)
        return made

    def _inputs(self, clip: np.ndarray, language: str | None, keywords: list[str], placed: bool = True):
        """The processor's inputs for one clip, where the model is (`placed`; else ``_joined`` puts
        them there), and the language name it is forced to."""
        code = _CODE_ALIASES.get(language or "", language)
        forced = self.names.get(code or "")
        context = ("Vocabulary: " + ", ".join(keywords) + ".") if keywords else None
        inputs = self.processor.apply_transcription_request(
            audio=np.ascontiguousarray(clip, dtype=np.float32), language=forced, prompt=context
        )
        mask = inputs.get("input_features_mask")  # before the move: its windows made on the CPU
        inputs = inputs.to(self.model.device if placed else "cpu", self.model.dtype)
        _qwen_cu.remember(self.model, mask, inputs.get("input_features_mask"))
        return inputs, forced

    def _result(self, new, n_new: int, forced: str | None,
                avg_logprob: float | None) -> LlmTranscript:
        """The transcript of the generated tokens `new` (`n_new` of them)."""
        parsed = self.processor.decode(new, return_format="parsed")
        parsed = parsed[0] if isinstance(parsed, list) else parsed
        reported = parsed.get("language") or forced
        lang = qwen_language_code(reported, self.names if forced else _QWEN_NAMES) if reported else None
        return LlmTranscript(str(parsed.get("transcription") or "").strip(), lang, avg_logprob,
                             n_new)

    def timer(self):
        """What times the words of a text by what this model heard (``ctc.Timer``); None without a
        CTC head."""
        from audioanalizer.pipeline.stages import ctc

        return ctc.Timer(self.ctc, self.processor.tokenizer) if self.ctc is not None else None

    def drafts(
        self, clips: list[np.ndarray], sr: int, *, languages: list[str | None], told: list[bool],
        max_new_tokens: int, hear: list[bool] | None = None, say: bool = False,
    ) -> list[Drafted]:
        """What this model writes for the clips, told their `languages`, as a larger one of its
        kind would write it that is `told` the language or not (module ``drafts``; as text: the
        two's tokens have other numbers), with what its CTC head hears of those `hear` asks for,
        and with `say` what else it thought of (``drafts.Choices``); "" each without the graph
        decoder."""
        from audioanalizer.pipeline.stages import drafts, flow

        torch, _dtype = _runtime(self.device)
        greedy = self._greedy_decoder()
        out = [Drafted("") for _ in clips]
        if greedy is None:
            return out
        greedy.ROW_BUDGET, greedy.TOP = drafts.ROW_BUDGET, drafts.CHOICES if say else 0
        wanted = hear is not None and any(hear) and self.ctc is not None
        order = sorted(range(len(clips)), key=lambda k: -len(clips[k]))
        many = flow.CLIPS if greedy.FLOW else drafts.CLIPS
        for at in range(0, len(order), many):
            group = order[at: at + many]
            placed = not greedy.flows(len(group), max_new_tokens)
            made = [self._inputs(clips[k], languages[k], [], placed) for k in group]
            generate, join, heard = self._heard() if wanted else (self.model.generate, self._joined, {})
            with torch.inference_mode():
                rows = greedy.decode_rows(
                    generate, [(dict(m), _prompt_mask(torch, m)) for m, _ in made],
                    max_new_tokens=max_new_tokens, join=join, together=self.SMALL_TOGETHER)
            for k, (new, _lp, *best), (m, forced) in zip(group, rows, made, strict=True):
                name = "" if told[k] or forced is None else f"language {forced}<asr_text>"
                frames = heard.get(id(m.get("input_features"))) if wanted and hear[k] else None
                out[k] = Drafted(name + self.processor.tokenizer.decode(new, skip_special_tokens=True),
                                 None if frames is None else frames.astype(np.float16),
                                 self._choices(new, *best) if best and forced is not None else None)
        return out

    def _token_bytes(self, token: int) -> bytes:
        """What a token writes; ``drafts.Choices.END`` for one that ends the text."""
        from audioanalizer.pipeline.stages import drafts

        got = self._bytes.get(token)
        if got is None:
            tok = self.processor.tokenizer
            if token in _eos_ids(self.model, tok):
                got = drafts.Choices.END
            else:
                alphabet = _char_bytes()
                piece = str(tok.convert_ids_to_tokens(token) or "")
                got = (bytes(alphabet[c] for c in piece) if all(c in alphabet for c in piece)
                       else piece.encode("utf-8"))
            self._bytes[token] = got
        return got

    def _choices(self, new: list[int], lps: np.ndarray, ids: np.ndarray):
        """What this model thought of at each place of its text: the likeliest tokens there
        (log-probabilities and ids, a row for each token of `new`)."""
        from audioanalizer.pipeline.stages import drafts

        said, at = b"", {}
        for token, place_lps, place_ids in zip(new, lps.tolist(), ids.tolist(), strict=True):
            at[len(said)] = ([self._token_bytes(i) for i in place_ids], place_lps)
            wrote = self._token_bytes(token)
            said += b"" if wrote == drafts.Choices.END else wrote
        return drafts.Choices(said, at)

    def _draft(self, drafted: Drafted) -> tuple[list[int], Callable | None]:
        """A draft's tokens, and what its model has to say of others (``drafts.Choices.say``)."""
        tok = self.processor.tokenizer
        ids = tok.encode(drafted.text, add_special_tokens=False)
        if drafted.choices is None or not self.draft_weight:
            return ids, None
        begins = tok.convert_tokens_to_ids("<asr_text>")
        name = ids.index(begins) + 1 if begins in ids else 0
        return ids, drafted.choices.say([self._token_bytes(i) for i in ids], name,
                                        self.draft_weight, self._token_bytes)

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, keywords: list[str],
        max_new_tokens: int, draft: Drafted | None = None,
    ) -> LlmTranscript:
        torch, _dtype = _runtime(self.device)
        inputs, forced = self._inputs(clip, language, keywords)
        n_in = inputs["input_ids"].shape[-1]
        greedy = self._greedy_decoder()
        generate, _join, heard = self._heard()
        if greedy is not None:
            ahead, say = self._draft(draft) if draft is not None and draft.text else (None, None)
            try:
                with torch.inference_mode():
                    ((new, lp),) = greedy.decode(
                        generate, dict(inputs), _prompt_mask(torch, inputs),
                        max_new_tokens=max_new_tokens, draft=ahead, say=say)
                return self._timed(self._result(new, len(new), forced, lp), new,
                                   heard.get(id(inputs.get("input_features"))))
            except Exception as exc:  # noqa: BLE001 - decoded through generate instead
                self._greedy_failed(exc)
        with torch.inference_mode():
            out = generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )
        new = out.sequences[:, n_in:]
        got = self._result(new, int(new.shape[-1]), forced,
                           _avg_logprob(self.model, out, new.shape[-1]))
        return self._timed(got, new, heard.get(id(inputs.get("input_features"))))

    def transcribe_drafted(
        self, clips: list[np.ndarray], sr: int, *, languages: list[str | None],
        keywords: list[str], max_new_tokens: int, drafted: list[Drafted],
    ) -> list[LlmTranscript | None]:
        """``transcribe`` of several clips, each by its draft, several in a pass (module
        ``drafts``); None for one to be read alone: without a draft, or far longer than it."""
        from audioanalizer.pipeline.stages import drafts

        torch, _dtype = _runtime(self.device)
        greedy = self._greedy_decoder()
        out: list[LlmTranscript | None] = [None] * len(clips)
        if greedy is None:
            return out
        order = sorted((k for k, d in enumerate(drafted) if d.text), key=lambda k: -len(clips[k]))
        generate, join, heard = self._heard()
        for at in range(0, len(order), drafts.CLIPS):
            group = order[at: at + drafts.CLIPS]
            made = [self._inputs(clips[k], languages[k], keywords) for k in group]
            ahead, says = zip(*(self._draft(drafted[k]) for k in group), strict=True)
            with torch.inference_mode():
                rows = greedy.decode_drafted(
                    generate, join, [(dict(m), _prompt_mask(torch, m)) for m, _ in made],
                    list(ahead), max_new_tokens=max_new_tokens, says=list(says))
            for k, row, (inputs, forced) in zip(group, rows, made, strict=True):
                if row is not None:
                    new, lp = row
                    out[k] = self._timed(self._result(new, len(new), forced, lp), new,
                                         heard.get(id(inputs.get("input_features"))))
        return out

    def transcribe_many(
        self, clips: list[np.ndarray], sr: int, *, languages: list[str | None],
        keywords: list[str], max_new_tokens: int,
    ) -> list[LlmTranscript]:
        """``transcribe`` of several clips in one generate: each clip's inputs are made alone
        (the same features and prompt as its own decode), then padded together as the
        processor pads a batch (text on the left, audio frames on the right under a zero
        mask; the encoder packs the unmasked frames of each clip on its own). A clip's text
        matches its own decode up to the rounding of batched kernels. Log-probabilities are
        taken step by step (``_StepLogprobs``), as for Granite. With the graph decoder
        (``_GraphGreedy.decode_rows``) nothing is padded: each clip's prompt and prefill are
        its own decode's, and only the steps after the first token run batched."""
        if len(clips) != len(languages):
            raise ValueError(f"{len(clips)} clips for {len(languages)} languages")
        if len(clips) <= 1:
            return [self.transcribe(c, sr, language=lang, keywords=keywords,
                                    max_new_tokens=max_new_tokens)
                    for c, lang in zip(clips, languages, strict=True)]
        torch, _dtype = _runtime(self.device)
        tok = self.processor.tokenizer
        greedy = self._greedy_decoder()
        placed = greedy is None or not greedy.flows(len(clips), max_new_tokens)
        made = [self._inputs(c, lang, keywords, placed) for c, lang in zip(clips, languages, strict=True)]
        if greedy is not None:  # each clip's prompt as its own decode makes it, decoded together
            generate, join, heard = self._heard()
            small = {"join": join, "together": self.SMALL_TOGETHER} if self.ctc is not None else {}
            greedy.TOP = 0
            try:
                with torch.inference_mode():
                    rows = greedy.decode_rows(
                        generate, [(dict(m), _prompt_mask(torch, m)) for m, _ in made],
                        max_new_tokens=max_new_tokens,
                        longest_first=self.sort_rows or self.ctc is not None, **small)
                results = [self._timed(self._result(new, len(new), forced, lp), new,
                                       heard.get(id(inp.get("input_features"))))
                           for (new, lp), (inp, forced) in zip(rows, made, strict=True)]
                _trim_cuda_cache(torch)
                return results
            except Exception as exc:  # noqa: BLE001 - decoded through generate instead
                self._greedy_failed(exc)
        batch = _pad_batch(torch, [m for m, _ in made], self._padding())
        if not placed:
            batch = {key: value.to(self.model.device) for key, value in batch.items()}
        n_in = batch["input_ids"].shape[-1]
        steps = _StepLogprobs()
        with torch.inference_mode():
            out = self.model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=False,
                logits_processor=_processors([steps]), return_dict_in_generate=True,
            )
        seq = out.sequences if hasattr(out, "sequences") else out
        ends = _eos_ids(self.model, tok)
        results = []
        for j, (_inp, forced) in enumerate(made):
            row = [int(t) for t in seq[j, n_in:].tolist()]
            n_new = next((k + 1 for k, t in enumerate(row) if t in ends), len(row))
            results.append(self._result(row[:n_new], n_new, forced, steps.mean(j, n_new)))
        _trim_cuda_cache(torch)
        return results


def qwen_language_code(name: str, names: dict[str, str] = _QWEN_NAMES) -> str | None:
    """Canonical code for a Qwen3-ASR language name ('Korean' -> 'ko'; 'Filipino' -> 'tl')."""
    first = name.split(",")[0].strip().lower()
    code = _QWEN_NAME_TO_CODE.get(first) or next(
        (c for c, n in names.items() if first in (c, n.lower())), None)
    return {v: k for k, v in _CODE_ALIASES.items()}.get(code, code) if code else None


# ----------------------------------------------------------------------------- Whisper

# Decoding of one window as openai-whisper's transcribe() does it by default (MIT).
WHISPER_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
WHISPER_MAX_COMPRESSION = 2.4  # gzip ratio of the text above which decoding is retried
# A chunk whose text repeats itself (over WHISPER_MAX_COMPRESSION) in every model's output
# is still transcribed with the least repetitive of them up to this ratio. A sentence said
# twice compresses to 2.1-2.9 (FLEURS has sentences read twice, by two speakers), three
# times to about 3.2-3.6, and a decoding loop to 10 and more.
REPEAT_KEEP_MAX_COMPRESSION = 4.0
WHISPER_MIN_LOGPROB = -1.0  # mean token log-probability below which decoding is retried
WHISPER_NO_SPEECH = 0.6  # no_speech_prob above which a window with a low logprob is silence
# stt.alt_sample_floor (review STA-01): a sampling attempt of a decoding that is kept only
# above a mean log-probability `beat` stops once the sum of its tokens' log-probabilities
# is below (room + 1) * min(beat, WHISPER_MIN_LOGPROB), the mean over the most tokens the
# scoring pass takes, widened by SAMPLE_FLOOR_MARGIN of it and SAMPLE_FLOOR_SLACK nats for
# what generate's logits and the scoring pass's differ by (float16 rounding: hundredths of
# a nat a token); only when the beam attempt's no_speech_prob is at most
# SAMPLE_FLOOR_MAX_NO_SPEECH (every attempt of a decoding has the same one up to rounding:
# the <|startoftranscript|> position sees none of the tokens they differ in), so that a
# stopped attempt is sure to fail and to be no silence (Whisper._finish, decode_against)
SAMPLE_FLOOR_MARGIN = 0.10
SAMPLE_FLOOR_SLACK = 10.0
SAMPLE_FLOOR_MAX_NO_SPEECH = 0.5
_WHISPER_SR = 16000
_WHISPER_HOP = 160  # mel frames are 10 ms
_WHISPER_FRAMES_PER_SEC = 50  # encoder frames (cross-attention columns) are 20 ms
_WHISPER_MAX_MEL_FRAMES = 3000  # one 30 s window
_WHISPER_MAX_PROMPT = 223  # prompt tokens kept after <|startofprev|> (n_text_ctx // 2 - 1)
# Languages whose words are not separated by spaces: tokens are grouped at character
# boundaries instead (openai-whisper's Tokenizer.split_to_word_tokens).
_UNSPACED_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "my", "yue"})
SEGMENTED_LANGUAGES = frozenset({"ja", "th"})  # the ones whose words a segmenter finds (``word_units``)
_PREPEND_PUNCTUATION = "\"'“¿([{-"
_APPEND_PUNCTUATION = "\"'.。,，!！?？:：”)]}、"
_SENTENCE_END_MARKS = ".。!！?？"


@dataclass
class WhisperWord:
    text: str  # as decoded, its leading space kept (none in zh / ja / th ...)
    start: float  # seconds from the start of the clip
    end: float
    probability: float | None  # mean probability of its tokens; None: not known


@dataclass
class WhisperTranscript:
    text: str  # "" for silence
    language: str  # the Whisper language code the clip was decoded with
    language_probability: float | None  # of the detected language; None when it was forced
    avg_logprob: float | None
    no_speech_prob: float | None
    words: list[WhisperWord] = field(default_factory=list)
    fillers: list[str] = field(default_factory=list)  # removed by strip_whisper_fillers


# Whisper's subtitle credits: phrases it learned from the closing captions of videos and
# writes over a pause, a noise or speech it does not make out, in the middle of real text
# too ("同じように男性はご視聴ありがとうございました本を履く"; 8 of 650 FLEURS Japanese
# utterances on Whisper, "Grazie per la visione!" inside an Italian sentence, "MBC 뉴스
# 김성현입니다" for a breath before a Korean one; YouTube channel outros, "Hãy subscribe
# cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn" and four more, in 15 of 400
# FLEURS Vietnamese utterances through the pipeline, 2026-11-23). Each is a
# thanks-for-watching, a broadcast sign-off or a captioning credit, which nobody says in a
# meeting.
WHISPER_FILLERS = re.compile(
    r"(?:ご視聴(?:いただき)?(?:誠に)?ありがとうございま(?:した|す)"
    r"|시청해\s?주셔서\s?감사합니다"
    r"|(?:MBC|KBS|SBS|YTN|JTBC)\s?뉴스\s?[가-힣]{2,4}(?:\s?기자)?입니다|이 시각 세계였습니다"
    r"|thanks? (?:you )?(?:so much |very much )?for watching"
    r"|grazie per la visione|gracias por ver(?:nos)?|obrigad[oa] por assistir"
    r"|merci d'avoir regardé(?: cette vidéo)?"
    r"|hãy subscribe cho kênh ghiền mì gõ|hãy đăng ký kênh để ủng hộ kênh của mình nhé"
    r"|cảm ơn các bạn đã theo dõi và (?:hẹn gặp lại|ủng hộ cho kênh lalaschool)"
    r"|để không bỏ lỡ những video hấp dẫn|hẹn gặp lại các bạn trong những video tiếp theo"
    r"|请不吝点赞 ?订阅 ?转发 ?打赏支持明镜与点点栏目|請不吝點贊 ?訂閱 ?轉發 ?打賞支持明鏡與點點欄目"
    r"|(?:subtitles by the |sottotitoli creati dalla comunità |subtítulos realizados por la "
    r"comunidad de |sous-titres réalisés par la communauté d'|untertitel der |legendas pela "
    r"comunidade |字幕由)?amara\.org(?:[- ]community|-community|社区提供|社區提供)?)"
    r"[\s.。!！,，、]*",
    re.IGNORECASE,
)


def strip_whisper_fillers(out: WhisperTranscript) -> WhisperTranscript:
    """`out` without Whisper's subtitle credits (WHISPER_FILLERS), the phrases removed
    listed in `fillers`; `out` itself when it has none. A word goes with a phrase when
    more than half of its characters lie in it (word times are kept for the rest)."""
    found = [m.group().strip() for m in WHISPER_FILLERS.finditer(out.text) if m.group().strip()]
    if not found:
        return out
    def gap(m: re.Match) -> str:  # a space between two Latin words, none inside CJK text
        before, after = m.string[m.start() - 1:m.start()], m.string[m.end():m.end() + 1]
        return " " if before.isascii() and after.isascii() else ""

    text = re.sub(r"\s{2,}", " ", WHISPER_FILLERS.sub(gap, out.text)).strip()
    joined, spans = "", []
    for w in out.words:
        spans.append((len(joined), len(joined) + len(w.text)))
        joined += w.text
    cuts = [(m.start(), m.end()) for m in WHISPER_FILLERS.finditer(joined) if m.group().strip()]
    words = [w for w, (a, b) in zip(out.words, spans, strict=True)
             if not any(2 * (min(b, e) - max(a, s)) > len(w.text.strip() or w.text)
                        for s, e in cuts)]
    return WhisperTranscript(text, out.language, out.language_probability, out.avg_logprob,
                             out.no_speech_prob, words, out.fillers + found)


def whisper_digits(out: WhisperTranscript, threshold: float = 3.0) -> WhisperTranscript:
    """`out` with its spelled numbers as digits in its language (``text.numbers.digit_groups``):
    the text, and the words, where the words a number spans become one word from the first's
    start to the last's end, with their mean probability. `out` itself when nothing changes
    (a language text2num does not convert, text2num missing)."""
    from audioanalizer.text import numbers

    lang = str(out.language or "")
    text = numbers.to_digits(out.text, lang, threshold)
    tokens = [w.text.strip() for w in out.words]
    groups = numbers.digit_groups(tokens, lang, threshold) if all(tokens) else []
    if text == out.text and not groups:
        return out
    return WhisperTranscript(text, out.language, out.language_probability, out.avg_logprob,
                             out.no_speech_prob, _as_one(out.words, groups), out.fillers)


def large_numbers(out: LlmTranscript, lang: str) -> LlmTranscript:
    """A Parakeet's `out` in `lang` (or Qwen3-ASR's Korean or Chinese) with the large numbers it
    spelled out as digits (``text.numbers.large_groups``), its words merged as ``whisper_digits``
    does; `out` itself when nothing changes."""
    from audioanalizer.text import numbers

    tokens = [w.text if lang == "th" else w.text.strip() for w in out.words or []]
    text = numbers.to_digits(out.text, lang, large=True)
    if text == out.text:
        return out
    groups = numbers.large_groups(tokens, lang) if all(tokens) else []
    return replace(out, text=text, words=_as_one(out.words or [], groups) or out.words)


def _as_one(words: list[WhisperWord], groups: list[tuple[int, int, str]]) -> list[WhisperWord]:
    """`words` with each group (i, j, text) as one word from the first's start to the last's
    end, with their mean probability."""
    out: list[WhisperWord] = []
    i = 0
    for a, b, t in groups:
        out.extend(words[i:a])
        span = words[a:b]
        lead = span[0].text[: len(span[0].text) - len(span[0].text.lstrip())]
        out.append(WhisperWord(t if t[:1].isspace() else lead + t, span[0].start, span[-1].end,
                               float(np.mean([w.probability for w in span]))))
        i = b
    return out + list(words[i:])


@dataclass
class WhisperScore:
    """One teacher-forced decoder pass over a decoded token sequence."""

    tokens: list[int]  # text tokens (no special tokens)
    avg_logprob: float  # mean log-probability of the text tokens and <|endoftext|>
    no_speech_prob: float  # P(<|nospeech|>) at the <|startoftranscript|> position
    token_probs: np.ndarray  # per text token, softmax over the text vocabulary only
    # alignment-head cross-attention (heads, rows from <|startoftranscript|> to
    # <|endoftext|>, encoder frames of the clip); None when not requested
    weights: np.ndarray | None = None
    # the decode was ended as a loop (stt.loop_stop): avg_logprob is the cut tokens' only
    cut: bool = False


def _torch():
    import torch

    return torch


@functools.lru_cache(maxsize=1)
def _byte_chars() -> dict[int, str]:
    """Byte-level BPE's alphabet (GPT-2's, Whisper's tokenizer): each byte -> the character
    its token strings write it as (printable bytes as themselves, the rest from U+0100 on)."""
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
            *range(ord("®"), ord("ÿ") + 1)]
    chars = {b: chr(b) for b in keep}
    n = 0
    for b in range(256):
        if b not in chars:
            chars[b] = chr(256 + n)
            n += 1
    return chars


@functools.lru_cache(maxsize=1)
def _char_bytes() -> dict[str, int]:
    """The byte each character of that alphabet stands for."""
    return {c: b for b, c in _byte_chars().items()}


_FEATURE_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_FEATURE_POOL_LOCK = threading.Lock()


def _feature_pool() -> concurrent.futures.ThreadPoolExecutor:
    """The one worker thread that makes Whisper features ahead (``Whisper._features_ahead``)."""
    global _FEATURE_POOL
    with _FEATURE_POOL_LOCK:
        if _FEATURE_POOL is None:
            _FEATURE_POOL = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="features")
        return _FEATURE_POOL


# The seed of every sampling decode (a fallback at temperature above 0): unseeded, a rerun of
# the same audio could write a different text wherever the first decode failed.
WHISPER_SAMPLE_SEED = 0


@contextlib.contextmanager
def _seeded(torch, device, *, enabled: bool):
    """Within: the random generator of `device` (and the CPU's) seeded with
    WHISPER_SAMPLE_SEED; after: their states as before. Does nothing unless `enabled`."""
    if not enabled:
        yield
        return
    dev = torch.device(device)
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            torch.default_generator.manual_seed(WHISPER_SAMPLE_SEED)
            with torch.cuda.device(index):
                torch.cuda.manual_seed(WHISPER_SAMPLE_SEED)
            yield
    else:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(WHISPER_SAMPLE_SEED)
            yield


def whisper_batch_cut(exc: BaseException) -> bool:
    """Whether `exc` is transformers' Whisper generate failing to drop a finished row from a
    batch decoded from encoder outputs: with timestamps, a row whose decode stops inside a
    segment is decoded again from its last timestamp, and once another row is done
    ``_maybe_reduce_batch`` cuts the input features, which are None (TypeError). Its rows
    decode alone (DiCoW, 2026-11-19: EN2002b and TS3003a failed at batch 8)."""
    if not isinstance(exc, TypeError):
        return False
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name == "_maybe_reduce_batch":
            return True
        tb = tb.tb_next
    return False


def _wide(full):
    """`full` (a static cache layer's keys or values) seen as 8-byte words where its rows allow:
    a reorder moves the same bytes, four float16 values at a time (opt-beam-n34: the reorder's
    index_select on float16 ran at about 100 GB/s, 56 us a layer's keys or values, a fifth of
    a Whisper beam step on the GPU). Anything else as it is."""
    torch = _torch()
    if (full.is_floating_point() and full.is_contiguous() and full.dim() >= 1
            and (full.shape[-1] * full.element_size()) % 8 == 0 and full.data_ptr() % 8 == 0):
        return full.view(torch.int64)
    return full


def _reorder_self_attention(cache, beam_idx):
    """generate's beam reordering of an encoder-decoder key/value cache, the self-attention
    part only. All beams of one input hold the same cross-attention cache (keys and values of
    the same encoder output, which generate repeats per beam), and beam search picks a step's
    beams only among its own input's, so reordering that part changes no value. For Whisper
    large-v3 at five beams it copied 32 layers of 5 x 1500 x 1280 halfs for keys and for
    values, about 1.2 GB, at every step, and held a second copy meanwhile. A static cache is
    reordered in place (a captured step holds its addresses), over its written positions
    when ``_WhisperGraph`` counted them (the rest is masked out and written before use)."""
    try:
        from transformers.cache_utils import StaticLayer
    except ImportError:  # no transformers, so no static cache either
        StaticLayer = ()  # isinstance against an empty tuple: never

    inner = getattr(cache, "self_attention_cache", None)
    target = cache if inner is None else inner
    layers = getattr(target, "layers", None) or []
    if layers and all(isinstance(layer, StaticLayer) for layer in layers):
        n = getattr(cache, "_aa_written", None)
        replay = getattr(cache, "_aa_reorder", None)  # a _WhisperStep's: one graph replay
        if replay is not None and n is not None and replay(beam_idx, n):
            return cache
        for layer in layers:
            if layer.is_initialized:
                idx = beam_idx.to(layer.keys.device)
                for full in (layer.keys, layer.values):
                    full = _wide(full)
                    part = full if n is None else full[:, :, :n]
                    part.copy_(part.index_select(0, idx))
    else:
        target.reorder_cache(beam_idx)
    return cache


def _cross_attention(step, attn, hidden_states, key_value_states):
    """A Whisper decoder layer's cross-attention (``attn``, transformers' WhisperAttention) on a
    graph step's cache, with the keys and values held once per input: generate's rows are the
    inputs' beams side by side (``step.group`` consecutive rows of one input), which see the same
    encoder output, so the static cache's copy per beam (Whisper large-v3 at beam 5: 1.2 GB of
    the 1.5 GB cache, kept between calls) is left unused. The prompt's forward fills the keys and
    values from every group's first row; the rows of one input attend together, their queries
    side by side, which is the same attention as row by row (cross-attention has no mask).

    With ``step.split`` (review SMW-01) each input's keys and values come from its own
    projection (the encoder rows of that input alone), the same GEMM as a scoring pass on that
    input computes: ``Whisper._kept_projections`` reads them from here instead."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.whisper.modeling_whisper import eager_attention_forward

    rows, t = hidden_states.shape[:2]
    g = step.group
    n, heads, hd = rows // g, attn.num_heads, attn.head_dim
    keys, values = step.cross[attn.layer_idx]
    if not step.cross_ready:
        if key_value_states.shape[0] != rows:
            raise RuntimeError(f"{key_value_states.shape[0]} encoder rows for {rows} decoder rows")
        src = key_value_states[::g]
        if getattr(step, "split", False) and n > 1:
            for j in range(n):
                row = src[j : j + 1]
                keys[j : j + 1].copy_(attn.k_proj(row).view(1, -1, heads, hd).transpose(1, 2))
                values[j : j + 1].copy_(attn.v_proj(row).view(1, -1, heads, hd).transpose(1, 2))
        else:
            keys.copy_(attn.k_proj(src).view(n, -1, heads, hd).transpose(1, 2))
            values.copy_(attn.v_proj(src).view(n, -1, heads, hd).transpose(1, 2))
    # as WhisperAttention: the query scaled before the attention, which then scales by 1
    q = (attn.q_proj(hidden_states) * attn.scaling).view(n, g * t, heads, hd)
    q = q.transpose(1, 2).contiguous()
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn.config._attn_implementation,
                                                      eager_attention_forward)
    out, _ = interface(attn, q, keys, values, None, dropout=0.0, scaling=1.0,
                       output_attentions=False)
    return attn.out_proj(out.reshape(rows, t, heads * hd)), None


class _CrossKV:
    """The cross-attention keys and values of a Whisper decoder for `inputs` encoder outputs of
    one length, one (keys, values) pair per decoder layer, held by every graph step of that
    many inputs and that length (review SMW-02, 2026-11-19). The router's Whisper keeps a beam
    step (five rows) and, after its first sampling fallback, a sampling step (one row) of the
    same input: Whisper large-v3's 32 layers' keys and values are 246 MB a set, once now
    instead of twice. Sharing changes no value: each generate call's prompt forward writes all
    of them before any step reads them (``_cross_attention``) and the calls of one wrapper do not
    overlap. `epoch` counts the calls begun on any step that holds this set, so a scoring pass
    reads a decode's keys and values only while no other call has written over them
    (``Whisper._kept_projections``). Freed with the last step that holds it."""

    __slots__ = ("__weakref__", "epoch", "tensors")

    def __init__(self, torch, inputs: int, enc_len: int, model) -> None:
        cfg = model.config
        heads = cfg.decoder_attention_heads
        shape = (inputs, heads, enc_len, cfg.d_model // heads)
        dev, dtype = model.device, model.dtype
        self.tensors = [(torch.zeros(shape, dtype=dtype, device=dev),
                         torch.zeros(shape, dtype=dtype, device=dev))
                        for _ in range(cfg.decoder_layers)]
        self.epoch = 0

    def fits(self, inputs: int, enc_len: int, model) -> bool:
        k = self.tensors[0][0]
        return (len(self.tensors) == model.config.decoder_layers and k.shape[0] == inputs
                and k.shape[2] == enc_len and k.dtype == model.dtype and k.device == model.device)


class _WhisperStep:
    """One captured decoding step of a Whisper decoder over generate's static encoder-decoder
    cache for `rows` rows (`group` beams per input); see ``_WhisperGraph``. The cache's
    self-attention part is generate's; the cross-attention keys and values are held once per
    input (``_cross_attention``), in a set shared with the other steps of as many inputs of the
    same length (`shared`, ``_CrossKV``; a set of its own when not given)."""

    def __init__(self, torch, cache, rows: int, enc_len: int, model, group: int = 1,
                 shared: _CrossKV | None = None):
        if group < 1 or rows % group:
            raise ValueError(f"{rows} rows are not inputs of {group} beams")
        self.cache, self.rows, self.enc_len, self.group = cache, rows, enc_len, group
        self.graph = None
        self.prefilled = self.loaded = self.cross_ready = False
        self.split = False  # each input's cross-attention projections alone (_cross_attention)
        dev, dtype = model.device, model.dtype
        cfg = model.config
        self.min = torch.finfo(dtype).min
        self.length = int(cache.self_attention_cache.layers[0].max_cache_len)
        self.ids = torch.zeros((rows, 1), dtype=torch.long, device=dev)
        if shared is None or not shared.fits(rows // group, enc_len, model):
            shared = _CrossKV(torch, rows // group, enc_len, model)
        self.shared = shared
        self.cross = shared.tensors
        # the encoder output a replayed step is given: not read (the keys and values are in
        # self.cross), so one position
        self.enc = torch.zeros((rows, 1, cfg.d_model), dtype=dtype, device=dev)
        # the additive mask the eager attention takes, as transformers builds it for a static
        # cache: 0 up to the position being written, the dtype's minimum after it
        self.mask = torch.full((rows, 1, 1, self.length), self.min, dtype=dtype, device=dev)
        self.logits = None
        self.written = 0  # self-attention positions written this call (counted on the host)
        # beam search's reorder of the self-attention part, replayed from a graph per bucket of
        # REORDER_BUCKET written positions (``reorder``)
        self.beam = torch.zeros(rows, dtype=torch.long, device=dev)
        self.reorders: dict[int, object] = {}
        # a weak reference: the cache must not keep its step alive (a step popped from
        # _WhisperGraph.steps frees its cache at once, before a larger one is made)
        me = weakref.ref(self)
        cache._aa_reorder = lambda beam_idx, n: (s := me()) is not None and s.reorder(torch, beam_idx, n)

    # Beam reordering copied 32 layers x keys and values, an index_select and a copy each: 128
    # kernel launches a step, 1.5-3.5 ms of launch overhead on Windows (opt-reorder-bench). A
    # replay launches them at once. It reorders the first `n` positions rounded up to the
    # bucket: the ones past `n` hold no written step (masked out, softmax weight exactly 0, and
    # written before they are attended to), so moving them between beams changes no value.
    REORDER_BUCKET = 32

    def begin(self) -> None:
        """A new generate call on the cache: its lengths back to 0. The self-attention
        part is zeroed as transformers' reset zeroes it; the cross-attention keys and values
        are not, as the prompt's forward writes all of them before any step reads them."""
        cache = self.cache
        cache.self_attention_cache.reset()
        for layer in cache.cross_attention_cache.layers:  # unused; as transformers' reset
            layer.cumulative_length.zero_()
        for i in cache.is_updated:
            cache.is_updated[i] = False
        self.prefilled = self.loaded = self.cross_ready = False
        self.shared.epoch += 1
        self.set_written(0)

    @property
    def epoch(self) -> int:
        """Generate calls begun on the steps that share this step's cross-attention keys and
        values (``Whisper._kept_projections``: they are a decode's own only until the next)."""
        return self.shared.epoch

    def set_written(self, n: int) -> None:
        self.written = n
        self.cache._aa_written = n  # for _reorder_self_attention

    def _reorder_parts(self, upto: int) -> None:
        for layer in self.cache.self_attention_cache.layers:
            for full in (layer.keys, layer.values):
                part = _wide(full)[:, :, :upto]
                part.copy_(part.index_select(0, self.beam))

    def reorder(self, torch, beam_idx, n: int) -> bool:
        """Beam search's reorder of the first `n` self-attention positions (see
        REORDER_BUCKET); False, doing nothing, when the cache is not in place yet."""
        layers = self.cache.self_attention_cache.layers
        if beam_idx.shape != self.beam.shape or not all(layer.is_initialized for layer in layers):
            return False
        upto = min(self.length, -(-n // self.REORDER_BUCKET) * self.REORDER_BUCKET)
        self.beam.copy_(beam_idx)
        graph = self.reorders.get(upto)
        if graph is not None:
            graph.replay()
            return True
        self._reorder_parts(upto)  # this call's reorder, run as it is; then captured for the next
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=_graph_pool(torch, self.beam.device)):
            self._reorder_parts(upto)
        self.reorders[upto] = graph
        return True

    def _reset_mask(self) -> int:
        n = self.written
        self.mask.fill_(self.min)
        self.mask[..., :n] = 0
        return n

    def _capture(self, torch, forward) -> None:
        layers = self.cache.self_attention_cache.layers
        pos = layers[0].cumulative_length

        def step():
            self.mask.index_fill_(3, pos.view(1), 0)
            out = forward(decoder_input_ids=self.ids, encoder_outputs=(self.enc,),
                          past_key_values=self.cache, decoder_attention_mask=self.mask,
                          use_cache=True, return_dict=True)
            if self.logits is None:
                self.logits = out.logits.clone()
            else:
                self.logits.copy_(out.logits)

        n = self._reset_mask()
        dev = self.ids.device
        side = _side_stream(torch, dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=_graph_pool(torch, dev)):
            step()
        # the warm-up wrote two positions past the prompt: the lengths go back, those
        # positions are written again before they are attended to
        for layer in layers:
            layer.cumulative_length.fill_(n)
        self.graph = graph

    def replay(self, torch, forward, ids):
        from transformers.modeling_outputs import Seq2SeqLMOutput

        if self.graph is None:
            self._capture(torch, forward)
        if not self.loaded:
            self._reset_mask()
            self.loaded = True
        self.ids.copy_(ids)
        self.graph.replay()
        self.set_written(self.written + 1)
        return Seq2SeqLMOutput(logits=self.logits, past_key_values=self.cache)


class _WhisperGraph:
    """Whisper's decoding steps (beam search and the sampling fallback alike) replayed from
    a CUDA graph inside transformers' own generate (2026-11-16 speed work): generate keeps its
    search, logits processors and stopping; only the decoder's forward for one new token per
    row is a replay. Within ``active()`` generate takes a static cache from here (one per row
    count and encoder length, reset for every call, so a step captured once serves the later
    calls) and the model's forward replays the step for a one-token input on that cache after
    its prompt went through the real forward.

    The decoder attends over the whole static cache with the unused part masked out, as
    transformers' own static cache does; against the dynamic cache that is the same up to the
    rounding of the attention reductions (texts equal on the cg bench's static runs)."""

    MAX_STEPS = 3  # kept captured steps (row counts); the oldest goes first

    def __init__(self, model, split: bool = False):
        self.model = model
        self.steps: dict[tuple[int, int, int], _WhisperStep] = {}  # (rows, encoder length, beams)
        # (inputs, encoder length) -> the steps' shared cross-attention set (_CrossKV), held by
        # the steps only: it goes with the last of them
        self._cross: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self.split = split  # the steps' _WhisperStep.split
        self.last_step = None  # a weak reference to the step of the last generate call

    @staticmethod
    def usable(model) -> bool:
        try:
            return bool(next(model.parameters()).is_cuda)
        except Exception:  # noqa: BLE001 - not a torch model: generate decodes
            return False

    @contextlib.contextmanager
    def active(self, group: int = 1):
        """Within: generate's static cache and decoding steps are this object's. `group`: the
        rows per input generate makes (its num_beams; 1 when sampling)."""
        torch = _torch()
        model = self.model
        forward = model.forward
        prepare = model._prepare_static_cache
        current: list[_WhisperStep] = []

        def static_cache(*, cache_implementation, batch_size, max_cache_len, prefill_chunk_size,
                         model_kwargs):
            key = (int(batch_size), int(model_kwargs["encoder_outputs"][0].shape[1]), group)
            step = self.steps.pop(key, None)
            if step is None or step.length < max_cache_len:
                # the cross-attention set of as many inputs of this length, if a step holds
                # one, kept while the step it replaces goes (review SMW-02)
                where = (key[0] // max(group, 1), key[1])
                shared = self._cross.get(where)
                step = None  # freed before the new one (its cache is the larger part)
                cache = prepare(cache_implementation=cache_implementation, batch_size=batch_size,
                                max_cache_len=max_cache_len, prefill_chunk_size=prefill_chunk_size,
                                model_kwargs=model_kwargs)
                step = _WhisperStep(torch, cache, key[0], key[1], model, group, shared)
                self._cross[where] = step.shared
                shared = None
                while len(self.steps) >= self.MAX_STEPS:
                    self.steps.pop(next(iter(self.steps)))
            self.steps[key] = step
            step.split = self.split
            step.begin()
            self.last_step = weakref.ref(step)
            current[:] = [step]
            return step.cache

        # the forward's own signature (functools.wraps): generate checks its keyword arguments
        # (encoder_outputs, ...) against the model's forward
        @functools.wraps(forward)
        def replayed(*args, **kw):
            step = current[0] if current else None
            ids = kw.get("decoder_input_ids")
            if (step is not None and step.prefilled and not args and ids is not None
                    and ids.shape == (step.rows, 1) and kw.get("past_key_values") is step.cache
                    and not kw.get("output_attentions") and not kw.get("output_hidden_states")):
                return step.replay(torch, forward, ids)
            out = forward(*args, **kw)
            if step is not None and kw.get("past_key_values") is step.cache:
                step.prefilled, step.loaded = True, False  # the next replay's mask from here
                step.cross_ready = True  # the prompt's forward wrote the cross-attention part
                if ids is not None:
                    step.set_written(step.written + int(ids.shape[1]))
                else:  # not seen in Whisper's generate; the device count, at a sync
                    layer = step.cache.self_attention_cache.layers[0]
                    step.set_written(int(layer.cumulative_length))
            return out

        def cross_for(attn):
            plain = attn.forward

            @functools.wraps(plain)
            def cross(hidden_states, key_value_states=None, past_key_values=None,
                      attention_mask=None, output_attentions=False, **kw):
                step = current[0] if current else None
                if (step is None or key_value_states is None
                        or past_key_values is not step.cache):
                    return plain(hidden_states, key_value_states=key_value_states,
                                 past_key_values=past_key_values, attention_mask=attention_mask,
                                 output_attentions=output_attentions, **kw)
                if attention_mask is not None or output_attentions:
                    raise RuntimeError("a cross-attention mask or weights on a graph step's cache")
                return _cross_attention(step, attn, hidden_states, key_value_states)

            return cross

        attns = [layer.encoder_attn for layer in model.get_decoder().layers]
        model.forward, model._prepare_static_cache = replayed, static_cache
        for attn in attns:
            attn.forward = cross_for(attn)
        try:
            yield
        finally:
            del model.forward, model._prepare_static_cache  # the class's methods again
            for attn in attns:
                del attn.forward


class Whisper:
    """Whisper through transformers: WhisperForConditionalGeneration with eager attention.

    One call decodes one clip of at most 30 s (one Whisper window), the way openai-whisper's
    transcribe() decodes a window:

    1. The encoder runs once. Without a forced language, the language is the most probable
       language token after <|startoftranscript|> (``detect_language``).
    2. Beam search at temperature 0, retried by sampling at rising temperatures while the
       text is repetitive (gzip ratio > 2.4) or improbable (mean token log-probability
       < -1); a window with no_speech_prob > 0.6 and a low log-probability is silence and
       gives no text (``decode_with_fallback``). Keywords are a prompt (``get_prompt_ids``).
    3. One teacher-forced decoder pass over the chosen tokens gives avg_logprob,
       no_speech_prob (at the <|startoftranscript|> position, prompt included), the token
       probabilities and the cross-attention of the alignment heads, from which
       ``align_words`` times the words by DTW.

    Word timings are not taken from ``generate(return_token_timestamps=True)``: that drops
    the attention row of the <|notimestamps|> input, which is the row predicting the first
    text token, so the first word always gets zero length; it also keeps the
    cross-attention of every beam at every step.

    ``timestamped`` (a subclass's): step 2 decodes with timestamp tokens, as a model
    fine-tuned on timestamped targets only expects, and is scored over them; the segments'
    texts, joined by a space where a segment starts without one, are the text tokens of
    step 3 (openai-whisper times words the same way, by a <|notimestamps|> pass).
    """

    # DiCoW (speaker_stt.Dicow): without timestamp tokens it runs words together where a
    # segment would end ("design and" -> "designand": 15 times in one AMI meeting)
    timestamped = False

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device
        gen = model.generation_config
        lang_to_id = getattr(gen, "lang_to_id", None) or {}
        if not lang_to_id:
            raise ValueError("not a multilingual Whisper model (no language tokens)")
        self._languages = {str(tok).strip("<|>"): int(i) for tok, i in lang_to_id.items()}
        self._sot = int(gen.decoder_start_token_id)
        self._eot = int(processor.tokenizer.eos_token_id)
        self._no_timestamps = int(gen.no_timestamps_token_id)
        self._no_speech = self._no_timestamps - 1  # <|nospeech|> (<|nocaptions|> before v3)
        self._transcribe = int(gen.task_to_id["transcribe"])
        heads = getattr(gen, "alignment_heads", None) or []
        self._heads = [(int(lay), int(head)) for lay, head in heads]
        self._medfilt = int(getattr(model.config, "median_filter_width", 7) or 7)
        self._max_tokens = int(model.config.max_target_positions)
        # beam search reorders only the self-attention cache (generate calls the model's
        # _reorder_cache when it has one)
        model._reorder_cache = _reorder_self_attention
        _cache_suppress_masks()
        _vector_timestamps()

    # decoding steps replayed from a CUDA graph where it can run (``_WhisperGraph``); the
    # router sets it from stt.graph_decode. A graph decode that fails turns it off for the
    # wrapper, and that call and the later ones go through generate's own steps.
    graph_decode = True
    _wgraph: _WhisperGraph | None = None
    _wgraph_off = False
    # review SMW-01: a scoring pass on an input a graph decode just decoded reads the decoder's
    # cross-attention projections from that decode's step (``_kept_projections``) instead of
    # computing them again (Whisper large-v3: 64 GEMMs of 1500 x 1280 x 1280 a pass)
    keep_cross = True
    _kept_cross = None  # (encoder output, step, the step's epoch), weak references
    # the graph-decoded steps under eager attention whatever set_sdpa chose (the encoder keeps
    # sdpa): sdpa's gain is launch overhead, which a replay does not have. opt-gfix2: Whisper
    # the same either way (62.8 / 62.7 s); DiCoW the same speed, and with eager steps its texts
    # stay eager's (70/71, WER 14.55 %; sdpa steps 68/71, 14.51 %)
    graph_eager = True
    # beam search's stop condition read one step late (``_LaggedStop``: the same tokens, the
    # GPU no longer idle while each step's Python runs); stt.lagged_stop, set at every load.
    # A decode that fails under it turns it off for the wrapper and runs again without it.
    lagged_stop = True
    # stt.loop_stop (``_LoopStop``; DiCoW's: stt.target_speaker.loop_stop), set at every load
    loop_stop = False
    # stt.loop_stop_ended (``_LoopStop``'s past_ended), set at every load; DiCoW decodes with timestamp tokens,
    # which it leaves out
    loop_ended = False
    _lag: _LaggedStop | None = None
    _lag_off = False
    # stt.whisper_script_suppress, set at every load: a decode forced to an Indic language
    # (orthography.INDIC_SCRIPTS) suppresses the tokens that start a letter of another Indic
    # script (``_script_suppressed``)
    script_suppress = False
    _script_tokens: dict[str, list[int] | None] | None = None

    def _script_suppressed(self, language: str) -> list[int] | None:
        """generate's suppress_tokens for a decode forced to `language`: the generation
        config's, with the tokens that hold the start of a letter of another Indic script
        (``orthography.foreign_indic_bytes``) put in before its last two (transformers reads
        the second-to-last as <|startofprev|> when the config names none); None (the config's
        own) when `language` is not an Indic one or no token is left out. Base Whisper writes
        Bengali or Tamil words in Devanagari, Kannada or Telugu now and then (FLEURS bn 9 of
        100 utterances, ta 7). generate applies the suppression after its log-softmax, so the
        scores of the tokens left in are the same; a beam differs only where one of the
        suppressed tokens would have been among its candidates."""
        from audioanalizer.text import orthography

        if not self.script_suppress or language not in orthography.INDIC_SCRIPTS:
            return None
        if self._script_tokens is None:
            self._script_tokens = {}
        if language not in self._script_tokens:
            own = list(getattr(self.model.generation_config, "suppress_tokens", None) or [])
            have = set(own)
            byte_of = {ch: b for b, ch in _byte_chars().items()}
            extra = []
            for tok, i in self.processor.tokenizer.get_vocab().items():
                if int(i) >= self._eot or int(i) in have:
                    continue
                data = bytes(byte_of[ch] for ch in tok if ch in byte_of)
                if len(data) == len(tok) and orthography.foreign_indic_bytes(data, language):
                    extra.append(int(i))
            got = None
            if extra:
                extra.sort()
                got = own[:-2] + extra + own[-2:] if len(own) >= 2 else own + extra
            self._script_tokens[language] = got
        return self._script_tokens[language]

    def _lagged(self) -> _LaggedStop | None:
        if not self.lagged_stop or self._lag_off:
            return None
        if self._lag is None:
            device = getattr(self.model, "device", None)
            if (getattr(device, "type", None) != "cuda" or not all(
                    callable(getattr(self.model, n, None)) for n in (
                        "_check_early_stop_heuristic", "_beam_search_has_unfinished_sequences"))):
                self._lag_off = True
                return None
            try:
                self._lag = _LaggedStop(_torch())
            except Exception:  # noqa: BLE001 - no pinned memory or events: read at once
                self._lag_off = True
                return None
        return self._lag

    def _whisper_graph(self) -> _WhisperGraph | None:
        if not self.graph_decode or self._wgraph_off:
            return None
        if self._wgraph is None:
            if not _WhisperGraph.usable(self.model):
                self._wgraph_off = True
                return None
            self._wgraph = _WhisperGraph(self.model, split=self.keep_cross)
        return self._wgraph

    def set_sdpa(self, on: bool) -> None:
        """Attention kernels (2026-11-16 speed work). True: sdpa for the encoder, language
        detection, decoding and the scoring pass, eager only for the pass that reads the
        alignment heads' cross-attention (sdpa returns no weights; ``_score``). False: eager
        throughout, as the model is loaded. The router sets it from stt.whisper_sdpa,
        speaker_stt from stt.target_speaker.sdpa."""
        impl = "sdpa" if on else "eager"
        cfg = self.model.config
        if getattr(cfg, "_attn_implementation", None) != impl:
            cfg._attn_implementation = impl  # every attention module reads this config
            self._wgraph = None  # captured steps hold the other kernels

    @contextlib.contextmanager
    def _eager(self):
        cfg = self.model.config
        old = getattr(cfg, "_attn_implementation", None)
        if old in (None, "eager"):
            yield
            return
        cfg._attn_implementation = "eager"
        try:
            yield
        finally:
            cfg._attn_implementation = old

    @contextlib.contextmanager
    def _sdpa_if(self, on: bool):
        """sdpa attention for the block when `on` and the model is set otherwise; the setting it had after. Not
        ``set_sdpa``: the graph decode's captured steps stay (no step is captured or replayed inside)."""
        cfg = self.model.config
        old = getattr(cfg, "_attn_implementation", None)
        if not on or old == "sdpa":
            yield
            return
        cfg._attn_implementation = "sdpa"
        try:
            yield
        finally:
            cfg._attn_implementation = old

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Whisper:
        torch = _torch()
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        kw = _pretrained_kwargs(cache_dir, offline)
        key = (repo, str(cache_dir), bool(offline))
        processor = _PROCESSORS.get(key)
        if processor is None:
            processor = _PROCESSORS[key] = WhisperProcessor.from_pretrained(repo, **kw)
        # eager: sdpa / flash attention return no attention weights, and the word timings
        # are read from the cross-attention of the alignment heads (``set_sdpa`` switches
        # every other pass to sdpa)
        model = _from_pretrained(WhisperForConditionalGeneration, repo, device, dtype=dtype,
                                 attn_implementation="eager", **kw)
        model.eval()
        return cls(processor, model, device)

    @property
    def languages(self) -> frozenset[str]:
        return frozenset(self._languages)

    # ------------------------------------------------------------------ public

    # Detection asks for one clip after another (stt.Stt._detect_unknown): ``ahead``, the
    # clip asked next, has its log-mel features made on the CPU while the GPU runs this
    # clip's encoder, and the next _features call on the same samples takes them.
    detects_ahead = True
    # transcribe takes `beat` (stt.alt_sample_floor)
    bounds_alternatives = True

    def detect_language(
        self, clip: np.ndarray, sr: int, *, ahead: np.ndarray | None = None,
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """(language, its probability, every language token's probability, best first).
        `ahead`: the clip that will be asked next, if known (at the same rate)."""
        torch = _torch()
        with torch.inference_mode():
            enc = self._encode(clip, sr)  # queued on the GPU
            if ahead is not None:
                self._features_ahead([ahead], sr)
            ranked = self._language_probs(enc)
        return ranked[0][0], ranked[0][1], ranked

    # stt.detect_batch and stt.detect_sdpa, set at every load: the clips stt._detect_unknown hands detect_languages
    # at once, and its attention kernels (1 and False: it asks detect_language one clip at a time instead)
    detect_batch = 1
    detect_sdpa = False

    def detect_languages(
        self, clips: list[np.ndarray], sr: int, *, ahead: list[np.ndarray] | None = None,
    ) -> list[tuple[str, float, list[tuple[str, float]]]]:
        """``detect_language`` of each of `clips`, all in one encoder call and one decoder step, in sdpa attention
        when ``detect_sdpa``: other kernels than one clip's in eager, so the probabilities round otherwise
        (opt-det-batch: within 0.0041). The encoding is not kept (``_encode``'s last one goes too): a decode of
        these samples encodes them as it would have. `ahead`: the clips asked next, their features made on the
        CPU while the GPU encodes these."""
        torch = _torch()
        self._last_encoding = None
        with torch.inference_mode(), self._sdpa_if(self.detect_sdpa):
            enc = self._encode_many(list(clips), sr)  # queued on the GPU
            if ahead:
                self._features_ahead(list(ahead), sr)
            ranked = self._language_probs_many(enc)
        return [(r[0][0], r[0][1], r) for r in ranked]

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, beam_size: int,
        keywords: list[str], word_timestamps: bool, beat: float | None = None,
    ) -> WhisperTranscript:
        """Decode `clip` (<= 30 s at 16 kHz) in `language` (a Whisper language code), or in
        the detected language when None. ValueError for a language the model lacks.
        `beat`: the decoding is kept only when its mean log-probability is above this (the
        second-language decoding of stt._whisper_chunk); one that cannot be is returned
        without text, log-probability or words (``_finish``)."""
        if language is not None and language not in self._languages:
            raise ValueError(f"{language!r} is not a language token of this Whisper model")
        torch = _torch()
        with torch.inference_mode():
            enc = self._encode(clip, sr)
            probability = None
            if language is None:
                (language, probability), *_rest = self._language_probs(enc)
            return self._finish(enc, len(clip), language, probability, beam_size,
                                self._prompt(keywords), word_timestamps, beat=beat)

    def transcribe_many(
        self, clips: list[np.ndarray], sr: int, *, language: str, beam_size: int,
        keywords: list[str], word_timestamps: bool,
    ) -> list[WhisperTranscript]:
        """``transcribe`` of several clips in a given language: the encoder and the first
        decode (temperature 0) run on all of them at once; the fallback attempts, scoring
        and word timing clip by clip, as ``transcribe`` does them. A clip's result does not
        depend on the others (Whisper pads every clip to 30 s and its decoder inputs all
        start alike, so nothing is masked); batched kernels may round the floats differently
        from one clip alone."""
        if language not in self._languages:
            raise ValueError(f"{language!r} is not a language token of this Whisper model")
        if not clips:
            return []
        torch = _torch()
        with torch.inference_mode():
            enc = self._encode_many(clips, sr)
            prompt = self._prompt(keywords)
            firsts = self._generate_many(enc, language, prompt, beam_size, 0.0,
                                         timestamps=self.timestamped)
            hidden = enc.last_hidden_state
            outs = [  # each clip's own encoder output, in the container the encoder returned
                self._finish(type(enc)(last_hidden_state=hidden[i : i + 1]), len(clip),
                             language, None, beam_size, prompt, word_timestamps, first=firsts[i])
                for i, clip in enumerate(clips)
            ]
        del enc, hidden
        _trim_cuda_cache(torch)
        return outs

    def align(self, clip: np.ndarray, sr: int, text: str, language: str) -> list[WhisperWord]:
        """Word timings for `text`, another model's transcript of `clip` (<= 30 s at 16 kHz)
        in `language` (a Whisper language code): step 3 alone, one teacher-forced decoder
        pass over the text's tokens after the start tokens of `language`, its alignment
        heads' cross-attention timed by DTW (``align_words``). The words joined give `text`
        with a space before it, as Whisper writes its own (none in a language written without
        spaces; in Japanese and Thai they are those of ``as_units``, not characters); empty when the model lacks the language or the alignment heads, the clip is
        longer than one window, the text is empty, longer than the decoder's positions or
        does not come back from its tokens unchanged."""
        plan = self._align_plan(clip, sr, text, language)
        if plan is None:
            return []
        torch = _torch()
        with torch.inference_mode():
            return self._align_encoded(self._encode(clip, sr), len(clip), language, *plan)

    def align_many(
        self, items: list[tuple[np.ndarray, str, str]], sr: int, *, batch: int = 1,
        sdpa: bool = False,
    ) -> list[list[WhisperWord]]:
        """``align`` of each (clip, text, language) of `items`, the encoder on `batch` clips per call, in sdpa
        attention when `sdpa` (the encoder's output feeds only the teacher-forced pass, whose alignment heads'
        weights are taken in eager as ``align`` takes them); 1 and False: each clip encoded as ``align`` encodes
        it. Batched and sdpa kernels round the encoder's floats otherwise, so a word boundary may move by a
        frame. The last encoding kept (``_encode``) goes: these are encoded once each."""
        plans = [self._align_plan(clip, sr, text, language) for clip, text, language in items]
        out: list[list[WhisperWord]] = [[] for _ in items]
        todo = [i for i, plan in enumerate(plans) if plan is not None]
        if not todo:
            return out
        self._last_encoding = None
        size = max(1, int(batch))
        torch = _torch()
        with torch.inference_mode():
            for k in range(0, len(todo), size):
                group = todo[k:k + size]
                with self._sdpa_if(sdpa):
                    enc = self._encode_many([items[i][0] for i in group], sr)
                hidden = enc.last_hidden_state
                for j, i in enumerate(group):
                    one = type(enc)(last_hidden_state=hidden[j:j + 1])
                    out[i] = self._align_encoded(one, len(items[i][0]), items[i][2], *plans[i])
                enc = hidden = one = None
        return out

    def _align_plan(
        self, clip: np.ndarray, sr: int, text: str, language: str
    ) -> tuple[list[int], list[int]] | None:
        """``align``'s guards: (the text's tokens, the start tokens), or None when it gives no words."""
        text = text.strip()
        if (language not in self._languages or not self._heads or not text
                or len(clip) > _WHISPER_MAX_MEL_FRAMES * _WHISPER_HOP * sr // _WHISPER_SR):
            return None
        if language not in _UNSPACED_LANGUAGES:
            text = " " + text
        tokens = list(self.processor.tokenizer.encode(text, add_special_tokens=False))
        init = [self._sot, self._languages[language], self._transcribe, self._no_timestamps]
        if not tokens or len(tokens) > self._max_tokens - len(init) - 1:
            return None
        if self._decode(tokens) != text:
            return None
        return tokens, init

    def _align_encoded(
        self, enc, n_samples: int, language: str, tokens: list[int], init: list[int]
    ) -> list[WhisperWord]:
        """``align``'s pass on one clip's encoder output (under inference_mode)."""
        n_frames = min(_WHISPER_MAX_MEL_FRAMES, n_samples // _WHISPER_HOP)
        score = self._score(enc, [], init, tokens, n_frames, attention=True)
        return as_units(align_words(
            tokens, score.weights, n_init=len(init), token_probs=score.token_probs,
            decode=self._decode, language=language, eot=self._eot,
            medfilt_width=self._medfilt, device=self._median_device(),
        ), language)

    def _finish(
        self, enc, n_samples: int, language: str, probability: float | None, beam_size: int,
        prompt: list[int], word_timestamps: bool, *, first: list[int] | None = None,
        beat: float | None = None,
    ) -> WhisperTranscript:
        """Steps 2 and 3 on one clip's encoder output (under inference_mode). `first`: the
        tokens of the temperature-0 decode when it already ran (``transcribe_many``).
        `beat`: the result is kept only when its mean log-probability is above this
        (stt._whisper_chunk's second-language decoding): with no prompt, a sampling attempt
        stops once its log-probabilities show that its mean is below SAMPLE_FLOOR's floor
        (it fails, below `beat`), and a decoding whose result could not be kept comes back
        without text, log-probability or words (``decode_against``)."""
        init = [self._sot, self._languages[language], self._transcribe, self._no_timestamps]
        n_frames = min(_WHISPER_MAX_MEL_FRAMES, n_samples // _WHISPER_HOP)
        # Under eager attention an attempt's scoring pass is the word-timing pass itself (the
        # same input, and eager computes the weights whether they are kept or not), so the
        # attempts keep the alignment heads' weights and the kept attempt's serve the words:
        # one teacher-forced pass less per clip. Not under sdpa (the timing pass is eager, the
        # score's is not) nor with timestamp tokens (the timing pass leaves them out).
        timing = (word_timestamps and bool(self._heads) and not self.timestamped
                  and getattr(self.model.config, "_attn_implementation", None) in (None, "eager"))
        floor = None
        if (beat is not None and first is None and not self.timestamped and not prompt
                and np.isfinite(beat)):
            # the scoring pass's mean is over at most room + 1 values, each at most 0
            room = self._max_tokens - len(init) - 1
            bound = (room + 1) * min(float(beat), WHISPER_MIN_LOGPROB)
            floor = (bound * (1 + SAMPLE_FLOOR_MARGIN) - SAMPLE_FLOOR_SLACK, room)
        beam_no_speech: list[float] = []

        def generate(temperature: float, timestamps: bool, bounded: bool = False,
                     whole: bool = False):
            if (first is not None and temperature == 0.0
                    and not (whole and isinstance(first, _LoopCut))):
                return first
            kw: dict[str, object] = {"floor": floor} if bounded else {}
            if whole:
                kw["loop"] = False  # to its end (stt.loop_stop)
            return self._generate(enc, language, prompt, beam_size, temperature,
                                  timestamps=timestamps, **kw)

        def attempt(temperature: float, bounded: bool = False,
                    whole: bool = False) -> WhisperScore | None:
            if self.timestamped:
                seq = generate(temperature, True, whole=whole)
                cut = isinstance(seq, _LoopCut)
                score = self._score(enc, prompt, init[:-1], list(seq), n_frames, attention=False)
                score = replace(score, tokens=self._segment_text_tokens(seq),
                                token_probs=np.zeros(0))
                return replace(score, cut=True) if cut else score
            tokens = generate(temperature, False, bounded, whole)
            if tokens is None:
                return None  # stopped below the floor (_SampleFloor)
            cut = isinstance(tokens, _LoopCut)
            score = self._score(enc, prompt, init, list(tokens), n_frames,
                                attention=timing and not cut)
            if temperature == 0.0 and not beam_no_speech:
                beam_no_speech.append(score.no_speech_prob)
            return replace(score, cut=True) if cut else score

        def whole(temperature: float) -> WhisperScore:
            return attempt(temperature, whole=True)

        if floor is None:
            best, silent = decode_with_fallback(attempt, self._decode, whole)
        else:
            def bounded(temperature: float) -> WhisperScore | None:
                # the beam attempt runs to its end and tells whether a stopped one could be silence
                ok = (temperature > 0 and bool(beam_no_speech)
                      and beam_no_speech[0] <= SAMPLE_FLOOR_MAX_NO_SPEECH)
                return attempt(temperature, ok)

            best, silent = decode_against(bounded, whole, self._decode, float(beat))
            if best is None:  # its result's mean log-probability would be at most `beat`
                return WhisperTranscript("", language, probability, None, None)
        if silent:
            return WhisperTranscript("", language, probability, best.avg_logprob,
                                     best.no_speech_prob)
        words: list[WhisperWord] = []
        if word_timestamps and self._heads and best.tokens:
            if best.weights is None:
                best = self._score(enc, prompt, init, best.tokens, n_frames, attention=True)
            words = align_words(
                best.tokens, best.weights, n_init=len(init), token_probs=best.token_probs,
                decode=self._decode, language=language, eot=self._eot,
                medfilt_width=self._medfilt, device=self._median_device(),
            )
        return WhisperTranscript(self._decode(best.tokens), language, probability,
                                 best.avg_logprob, best.no_speech_prob, words)

    # ----------------------------------------------------------------- helpers

    def _median_device(self):
        """The model's device when it is a CUDA one (word timing's median filter runs there),
        else None."""
        dev = getattr(self.model, "device", None)
        return dev if getattr(dev, "type", None) == "cuda" else None

    def _decode(self, ids: list[int]) -> str:
        # no clean-up: "".join of the word texts must give the text back exactly
        return self.processor.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def _features(self, clips: list[np.ndarray], sr: int):
        """Log-mel features [len(clips), 128, 3000], each clip's own (as one clip alone):
        those made ahead of the call for the same samples (``_features_ahead``), else made
        here."""
        torch = _torch()
        feats = []
        for clip in clips:
            made = self._take_ahead(clip, sr)
            feats.append(made if made is not None else self._cpu_features(clip, sr))
        feats = feats[0] if len(feats) == 1 else torch.cat(feats)
        return feats.to(self.model.device, self.model.dtype)

    def _cpu_features(self, clip: np.ndarray, sr: int):
        return self.processor.feature_extractor(
            np.ascontiguousarray(clip, dtype=np.float32), sampling_rate=sr, return_tensors="pt",
        ).input_features

    def _features_ahead(self, clips: list[np.ndarray], sr: int, *, thread: bool = False,
                        keep: bool = False) -> None:
        """Make the CPU features of `clips` now (on this thread, or with `thread` on a
        worker while this thread goes on) for the next _features calls on the same samples;
        any made before and not taken yet are dropped, or with `keep` kept as well
        (``forget_encoding`` drops them). A clip whose features fail here has them made
        again when asked."""
        made = list(getattr(self, "_ahead", None) or []) if keep else []
        self._ahead = []
        for clip in clips:
            x = np.array(clip, dtype=np.float32, copy=True)  # the samples as asked now
            if thread:
                made.append((x, sr, _feature_pool().submit(self._cpu_features, x, sr)))
                continue
            try:
                made.append((x, sr, self._cpu_features(x, sr)))
            except Exception:  # noqa: BLE001, S112 - made again when asked
                continue
        self._ahead = made

    def _take_ahead(self, clip: np.ndarray, sr: int):
        """The features made ahead for these samples at this rate (taken once), or None."""
        made = getattr(self, "_ahead", None)
        if not made:
            return None
        for i, (x, rate, feats) in enumerate(made):
            if rate == sr and x.shape == np.shape(clip) and np.array_equal(x, clip):
                del made[i]
                if isinstance(feats, concurrent.futures.Future):
                    try:
                        return feats.result()
                    except Exception:  # noqa: BLE001 - made again by the caller
                        return None
                return feats
        return None

    # The last clip's encoder output is kept: the same audio asked again (language detection,
    # then its decode; a second decode in another language; a fallback without the forced
    # language) is encoded once. Off where the encoder takes more than the audio (DiCoW).
    remember_encoding = True

    def _encode(self, clip: np.ndarray, sr: int):
        """One clip's encoder output (under inference_mode); the same samples at the same
        rate as the last call give the output kept from it, which is what encoding them
        again gives (the same kernels on the same input)."""
        if not self.remember_encoding:
            return self._encode_many([clip], sr)
        last = getattr(self, "_last_encoding", None)
        if (last is not None and last[1] == sr and last[0].shape == np.shape(clip)
                and np.array_equal(last[0], clip)):
            return last[2]
        self._last_encoding = None  # the old one goes before the new one is made
        enc = self._encode_many([clip], sr)
        self._last_encoding = (np.array(clip, dtype=np.float32, copy=True), sr, enc)
        return enc

    def forget_encoding(self) -> None:
        """Let the kept encoder output go (it holds GPU memory), and features made ahead."""
        self._last_encoding = None
        self._ahead = []

    def kept_encoding(self):
        """The last encoding kept (``_encode``) as (samples, rate, output type, last hidden state in
        host memory), for ``seed_encoding`` on this model or on the same weights loaded again;
        None when none is kept."""
        last = getattr(self, "_last_encoding", None)
        if last is None:
            return None
        clip, sr, enc = last
        return clip, sr, type(enc), enc.last_hidden_state.to("cpu")

    def seed_encoding(self, kept) -> None:
        """`kept` (``kept_encoding``'s, of these weights) as the last encoding: those samples at
        that rate asked next are not encoded again (``_encode`` compares the samples)."""
        if kept is None or not self.remember_encoding:
            return
        clip, sr, kind, hidden = kept
        self._last_encoding = None  # the old one goes before the new one is made
        self._last_encoding = (clip, sr, kind(last_hidden_state=hidden.to(self.model.device)))

    def _encode_many(self, clips: list[np.ndarray], sr: int):
        return self.model.get_encoder()(self._features(clips, sr))

    def _language_probs(self, enc) -> list[tuple[str, float]]:
        """openai-whisper's detect_language: the decoder's logits after
        <|startoftranscript|> alone, softmax over the language tokens; best first."""
        torch = _torch()
        ids = torch.tensor([[self._sot]], device=self.model.device)
        logits = self.model(encoder_outputs=enc, decoder_input_ids=ids, use_cache=False).logits
        codes = list(self._languages)
        idx = torch.tensor([self._languages[c] for c in codes], device=logits.device)
        probs = torch.softmax(logits[0, -1].float()[idx], dim=-1).cpu().numpy()
        return sorted(zip(codes, (float(p) for p in probs)), key=lambda cp: -cp[1])

    def _language_probs_many(self, enc) -> list[list[tuple[str, float]]]:
        """``_language_probs`` of every row of an encoder output of several clips, in one decoder step."""
        torch = _torch()
        n = int(enc.last_hidden_state.shape[0])
        ids = torch.full((n, 1), self._sot, device=self.model.device, dtype=torch.long)
        logits = self.model(encoder_outputs=enc, decoder_input_ids=ids, use_cache=False).logits
        codes = list(self._languages)
        idx = torch.tensor([self._languages[c] for c in codes], device=logits.device)
        probs = torch.softmax(logits[:, -1].float()[:, idx], dim=-1).cpu().numpy()
        return [sorted(zip(codes, (float(p) for p in row)), key=lambda cp: -cp[1]) for row in probs]

    def _prompt(self, keywords: list[str]) -> list[int]:
        """<|startofprev|> + the keywords' tokens (the last _WHISPER_MAX_PROMPT of them)."""
        if not keywords:
            return []
        ids = np.asarray(
            self.processor.get_prompt_ids(", ".join(keywords), return_tensors="np")
        ).ravel()
        ids = [int(i) for i in ids]
        return ids[:1] + ids[1:][-_WHISPER_MAX_PROMPT:]

    def _generate(
        self, enc, language: str, prompt: list[int], beam_size: int, temperature: float,
        *, timestamps: bool = False, floor: tuple[float, int] | None = None, loop: bool = True,
    ) -> list[int] | None:
        kw = {} if loop else {"loop": False}
        return self._generate_many(enc, language, prompt, beam_size, temperature,
                                   timestamps=timestamps, floor=floor, **kw)[0]

    def _generate_many(
        self, enc, language: str, prompt: list[int], beam_size: int, temperature: float,
        *, timestamps: bool = False, floor: tuple[float, int] | None = None, loop: bool = True,
    ) -> list[list[int] | None]:
        """The tokens generated for each row of `enc`. Sampling (temperature above 0) draws
        from a generator seeded alike every time, so a fallback decode is reproducible; the
        global random state is left as it was. `floor` (sampling only): (the floor, the most
        tokens summed); a row whose sum of token log-probabilities falls below it stops there
        and is None (_SampleFloor: the tokens it drew up to then are the same). `loop`: under
        loop_stop, a decode ends a row once it loops, which then gives a _LoopCut (``_LoopStop``; the tokens up to there
        are the same, and every other row's). Under loop_ended a beam decode is cut even after one of its hypotheses
        ended (not with timestamp tokens): where that ended hypothesis is then the best, the decode runs again whole.
        A cut loop that is the best one is taken to stay the best to the token limit, as a rule: its mean
        log-probability rises as it repeats (each repeat near certain) while an ended hypothesis's stays put (not
        exact where it falls instead, or where a running hypothesis would still have ended; opt-loop-probe's escapes)."""
        torch = _torch()
        from transformers.modeling_outputs import BaseModelOutput

        kwargs: dict[str, object] = {}
        if prompt:
            kwargs["prompt_ids"] = torch.tensor(prompt, device=self.model.device)
        suppressed = self._script_suppressed(language)
        if suppressed is not None:
            kwargs["suppress_tokens"] = suppressed
        if temperature > 0:  # Whisper's generate samples when the temperature is above 0
            kwargs.update(num_beams=1, top_k=0)
        else:
            kwargs["num_beams"] = beam_size
            floor = None
        stops: list = []
        cuts: list = []
        loop = loop and self.loop_stop

        @contextlib.contextmanager
        def graphed(graph):
            # graph_eager: eager attention inside the decode (not the encoder, which ran before)
            with self._eager() if self.graph_eager else contextlib.nullcontext(), \
                    graph.active(group=1 if temperature > 0 else beam_size):
                yield

        def run(graph):
            lag = self._lagged() if temperature <= 0 and beam_size > 1 else None
            if lag is None:
                return attempt(graph, None)
            try:
                return attempt(graph, lag)
            except IndexError as exc:  # a step past generate's buffers: the decode again, at once
                import logging

                logging.getLogger(__name__).warning(
                    "Whisper's late stop check off after IndexError: %s", str(exc)[:300])
                self._lag_off = True
                return attempt(graph, None)

        def attempt(graph, lag):
            extra: dict[str, object] = {}
            ctx = contextlib.nullcontext()
            if graph is not None:
                # one cache length for every call, so one captured step serves them all
                extra = {"cache_implementation": "static", "max_cache_len": self._max_tokens,
                         "disable_compile": True}
                ctx = graphed(graph)
            criteria: list = []
            if floor is not None:  # a new one for every run (a failed graph decode's is dropped)
                stop = _sample_floor_class()(floor[0], temperature, self._eot, floor[1])
                stops[:] = [stop]
                criteria.append(stop)
                extra.update(logits_processor=_processors([stop.processor]))
            if loop:  # likewise
                cut = _loop_stop_class()(
                    lambda ids: self._loop_text(ids, timestamps), self._eot,
                    1 if temperature > 0 else beam_size, enc.last_hidden_state.shape[0],
                    past_ended=self.loop_ended and not timestamps)
                cuts[:] = [cut]
                criteria.append(cut)
            if criteria:
                from transformers import StoppingCriteriaList

                extra.update(stopping_criteria=StoppingCriteriaList(criteria))
            late = lag.active(self.model) if lag is not None else contextlib.nullcontext()
            with _seeded(torch, self.model.device, enabled=temperature > 0), ctx, late:
                return self.model.generate(
                    # a fresh container: generate expands encoder outputs for beam search in place
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc.last_hidden_state),
                    language=f"<|{language}|>", task="transcribe", return_timestamps=timestamps,
                    temperature=temperature, **kwargs, **extra,
                )

        graph = self._whisper_graph()
        out = None
        self._kept_cross = None
        if graph is not None:
            try:
                out = run(graph)
                self._note_cross(graph, enc.last_hidden_state)
            except Exception as exc:  # decoded through generate's own steps instead
                if whisper_batch_cut(exc):
                    raise  # generate's, not the graph's: the caller decodes the rows alone
                import logging

                logging.getLogger(__name__).warning(
                    "CUDA graph decoding off for Whisper after %s: %s", type(exc).__name__,
                    str(exc)[:300])
                self._wgraph, self._wgraph_off = None, True
        if out is None:
            out = run(None)
        seq = out["sequences"] if isinstance(out, dict) else getattr(out, "sequences", out)
        rows = [[int(t) for t in row] for row in seq.tolist()]
        pick = self._timestamped_tokens if timestamps else self._text_tokens
        picked: list[list[int] | None] = [pick(ids) for ids in rows]
        if stops and stops[0].total is not None:
            low = (stops[0].total < stops[0].floor).tolist()
            picked = [None if low[i] else ids for i, ids in enumerate(picked)]
        if cuts and any(n is not None and cuts[0].unsure[i] and picked[i] is not None and len(picked[i]) < n
                        for i, n in enumerate(cuts[0].fired)):
            # a hypothesis that ended before the cut scored above the cut loop (its text is shorter than the
            # cut): run on, the loop could have overtaken it, so the decode runs again whole (the same rows)
            return self._generate_many(enc, language, prompt, beam_size, temperature, timestamps=timestamps,
                                       floor=floor, loop=False)
        if cuts:  # a clip's tokens to where it was ended as a loop: its n generated ones (a
            # batch pads a row that ended before the longest)
            for i, n in enumerate(cuts[0].fired):
                if n is not None and picked[i] is not None:
                    picked[i] = _LoopCut(picked[i][:n])
        return picked

    def _note_cross(self, graph: _WhisperGraph, hidden) -> None:
        """After a graph decode of the rows of `hidden` (the encoder output generate was given):
        its step, which holds each row's cross-attention keys and values, for the scoring passes
        on those rows (``_kept_projections``)."""
        step = graph.last_step() if graph.last_step is not None else None
        if (step is None or not self.keep_cross or not step.split or not step.cross_ready
                or hidden.dim() != 3 or step.cross[0][0].shape[0] != hidden.shape[0]
                or step.enc_len != hidden.shape[1] or not hidden.is_contiguous()):
            return
        self._kept_cross = (weakref.ref(hidden), weakref.ref(step), step.epoch)

    @contextlib.contextmanager
    def _kept_projections(self, x):
        """Within: the decoder layers' cross-attention projections (k_proj, v_proj) of `x`, one
        row of the encoder output the last graph decode was given, are that decode's own (its
        step's keys and values of that row) instead of computed again; any other input is
        projected as before. Each row's keys and values were projected from that row alone
        (``_cross_attention`` with ``split``), the same GEMM on the same values as here, so the
        pass is the same bit for bit (review SMW-01). Nothing changes when the step has begun
        another call since, was dropped, or `x` is not such a row."""
        found = None
        kept = self._kept_cross
        if kept is not None and x.dim() == 3 and x.shape[0] == 1:
            hidden, step = kept[0](), kept[1]()
            if (hidden is not None and step is not None and step.epoch == kept[2]
                    and step.cross_ready and x.shape[1:] == hidden.shape[1:]
                    and x.dtype == hidden.dtype and x.device == hidden.device
                    and x.stride() == hidden.stride()):
                row = hidden.stride(0) * hidden.element_size()
                off = x.data_ptr() - hidden.data_ptr()
                if off >= 0 and off % row == 0 and off // row < hidden.shape[0]:
                    found = (step, off // row)
        if found is None:
            yield
            return
        step, j = found
        t, d = int(x.shape[1]), int(x.shape[2])
        patched = []

        def kept_proj(plain, buf):
            def proj(inp):
                if (inp.data_ptr() == x.data_ptr() and inp.shape == x.shape
                        and inp.stride() == x.stride() and inp.dtype == x.dtype):
                    # [1, heads, t, head_dim] -> the projection's own [1, t, d]
                    return buf[j : j + 1].transpose(1, 2).reshape(1, t, d)
                return plain(inp)

            return proj

        try:
            for layer in self.model.get_decoder().layers:
                attn = layer.encoder_attn
                keys, values = step.cross[attn.layer_idx]
                for lin, buf in ((attn.k_proj, keys), (attn.v_proj, values)):
                    patched.append((lin, lin.__dict__.get("forward")))
                    lin.forward = kept_proj(lin.forward, buf)
            yield
        finally:
            for lin, before in reversed(patched):
                if before is None:
                    del lin.forward
                else:
                    lin.forward = before

    def _text_tokens(self, ids: list[int]) -> list[int]:
        """The text tokens of a generated sequence: after the last <|notimestamps|> (when
        the start tokens and prompt are included), up to the first special token."""
        if self._no_timestamps in ids:
            ids = ids[len(ids) - ids[::-1].index(self._no_timestamps):]
        out: list[int] = []
        for t in ids:
            if t >= self._eot:  # <|endoftext|> and every special / timestamp token
                break
            out.append(t)
        return out

    def _timestamped_tokens(self, ids: list[int]) -> list[int]:
        """The timestamp and text tokens of a sequence generated with timestamps: after
        the start tokens (and prompt, when included), up to <|endoftext|>."""
        if self._transcribe in ids:
            ids = ids[len(ids) - ids[::-1].index(self._transcribe):]
        out: list[int] = []
        for t in ids:
            if t == self._eot:
                break
            if t < self._eot or t > self._no_timestamps:  # text, or a timestamp
                out.append(t)
        return out

    def _segment_text(self, seq: list[int]) -> str:
        """The text of a timestamped sequence: its segments' texts, each starting with a
        space (the word boundary the timestamp tokens marked)."""
        parts: list[str] = []
        cur: list[int] = []
        for t in [*seq, self._eot]:
            if t < self._eot:
                cur.append(t)
            elif cur:
                parts.append(self._decode(cur))
                cur = []
        return "".join(p if p[:1].isspace() else " " + p for p in parts if p.strip())

    def _segment_text_tokens(self, seq: list[int]) -> list[int]:
        """The text tokens of a timestamped sequence: ``_segment_text`` tokenized again."""
        text = self._segment_text(seq)
        if not text:
            return []
        return [int(i) for i in self.processor.tokenizer.encode(text, add_special_tokens=False)]

    def _loop_text(self, ids: list[int], timestamps: bool) -> str:
        """The text stt.loop_stop reads of a generated row (prompt and start tokens
        included): that of its text tokens, or with timestamp tokens its segments' text (the
        text the fallback's repetition test reads of the tokens up to there: decoded, a
        retokenized text gives itself back)."""
        if timestamps:
            return self._segment_text(self._timestamped_tokens(ids))
        return self._decode(self._text_tokens(ids))

    def _score(
        self, enc, prompt: list[int], init: list[int], tokens: list[int], n_frames: int, *,
        attention: bool,
    ) -> WhisperScore:
        """Teacher-forced pass over prompt + start tokens + `tokens` + <|endoftext|>
        (`tokens` may hold timestamp tokens: their token_probs are meaningless). `attention`:
        under eager attention, with the alignment heads' cross-attention (``weights``)."""
        torch = _torch()
        room = self._max_tokens - len(init) - 1
        tokens = tokens[:room]  # a runaway decode that never ended
        if len(prompt) + len(tokens) > room:
            prompt = []
        ids = prompt + init + tokens + [self._eot]
        sot = len(prompt)
        first = sot + len(init)  # position of the first text token
        with self._eager() if attention else contextlib.nullcontext(), \
                self._head_weights(self._heads if attention else []) as kept, \
                self._kept_projections(enc.last_hidden_state):
            out = self.model(
                encoder_outputs=enc,
                decoder_input_ids=torch.tensor([ids], device=self.model.device),
                use_cache=False,
            )
        logits = out.logits[0].float()
        targets = torch.tensor(tokens + [self._eot], device=logits.device)
        steps = logits[first - 1 : first + len(tokens)]  # position p predicts token p + 1
        logp = torch.log_softmax(steps, dim=-1).gather(-1, targets[:, None])[:, 0]
        no_speech = torch.softmax(logits[sot], dim=-1)[self._no_speech]
        # openai-whisper's word probabilities: softmax over the text tokens only
        text = torch.softmax(steps[: len(tokens), : self._eot], dim=-1)
        token_probs = text[torch.arange(len(tokens), device=text.device),
                           targets[: len(tokens)].clamp(max=self._eot - 1)]
        weights = None
        if attention and self._heads and all(h in kept for h in self._heads):
            w = torch.stack([kept[lay, head] for lay, head in self._heads])
            weights = w[:, sot:, : max(1, n_frames // 2)].float().cpu().numpy()
        return WhisperScore(
            tokens, float(logp.mean()), float(no_speech),
            token_probs.cpu().numpy().astype(np.float64), weights,
        )

    @contextlib.contextmanager
    def _head_weights(self, heads: list[tuple[int, int]]):
        """Within: a dict filled by each forward with {(layer, head): that head's
        cross-attention weights [tokens, frames]} for `heads`, copied out of the layer's
        weights by a forward hook on its cross-attention (eager computes the weights whether
        or not output_attentions keeps them; keeping them held every layer's self- and
        cross-attention weights to the end of the pass, about 1 GB at 448 tokens on
        large-v3). Nothing is kept from an attention that gives no weights (sdpa)."""
        kept: dict[tuple[int, int], object] = {}
        if not heads:
            yield kept
            return
        by_layer: dict[int, list[int]] = {}
        for lay, head in heads:
            by_layer.setdefault(lay, []).append(head)
        layers = self.model.get_decoder().layers
        handles = []
        for lay, hs in by_layer.items():
            def keep(_module, _args, out, lay=lay, hs=hs):
                w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
                if w is not None:
                    picked = w[0, hs]  # a copy (list index): the layer's weights can go
                    for i, head in enumerate(hs):
                        kept[lay, head] = picked[i]
            handles.append(layers[lay].encoder_attn.register_forward_hook(keep))
        try:
            yield kept
        finally:
            for h in handles:
                h.remove()


# Scripts written with a small alphabet of multi-byte UTF-8 letters: two bytes, Greek,
# Cyrillic, Armenian, Hebrew, Arabic, Syriac, Thaana, N'Ko (U+0370-U+07FF); three bytes,
# Indic (Devanagari to Sinhala), Thai, Lao, Tibetan, Myanmar, Georgian, Ethiopic, Khmer.
_SMALL_ALPHABET = re.compile("[Ͱ-߿ऀ-ჿሀ-᎟ក-៿]")


def compression_ratio(text: str) -> float:
    """openai-whisper's repetition measure: UTF-8 length over its zlib-compressed length.

    In a script of _SMALL_ALPHABET the UTF-8 bytes of natural text repeat more than
    English's do (every letter's lead bytes are the same few), so the ratio is the lower of
    that and the same measure over the text with each of its characters as one byte
    (2026-11-19: 3 to 6 sentences, 10-35 s of speech, of FLEURS and Common Voice Tamil and
    Georgian are 2.5-3.0 in UTF-8, every one of them over WHISPER_MAX_COMPRESSION and some
    over REPEAT_KEEP_MAX_COMPRESSION, so every Tamil chunk was decoded at every temperature
    and some were dropped as loops; with a byte per character they are 1.5-1.6, as English
    and German are, while a loop stays past 20). Two-byte letters do it less (2026-11-23:
    five distinct FLEURS sentences of Greek and Macedonian, median 2.2 in UTF-8 and 1.6-1.7
    with a byte per character; a paragraph said twice 3.6-4.0, at LOOP_STOP_RATIO, against
    2.8-3.0), so a sentence a speaker says again crosses WHISPER_MAX_COMPRESSION where the
    same in English would not: 37 of 176 30-second windows of base Whisper's FLEURS el
    output, 31 of 202 of mk, each holding a sentence two speakers read. Other text is
    measured as before, to the bit."""
    data = text.encode("utf-8")
    if not data:
        return 0.0
    ratio = len(data) / len(zlib.compress(data))
    if _SMALL_ALPHABET.search(text):
        chars = sorted(set(text))
        if len(chars) <= 256:
            one = text.translate({ord(c): i for i, c in enumerate(chars)}).encode("latin-1")
            ratio = min(ratio, len(one) / len(zlib.compress(one)))
    return ratio


def transcript_problem(text: str, n_tokens: int | None = None,
                       max_new_tokens: int | None = None) -> str | None:
    """Why a transcript looks like a decoding loop rather than speech, or None: it repeats
    itself (compression_ratio over WHISPER_MAX_COMPRESSION; natural text in English,
    Korean or Japanese is 1.3 to 1.6, a loop over 10) or its generation ran into the
    token limit."""
    if n_tokens is not None and max_new_tokens is not None and n_tokens >= max_new_tokens:
        return f"output ran into the {max_new_tokens}-token limit"
    ratio = compression_ratio(text)
    if ratio > WHISPER_MAX_COMPRESSION:
        return f"output repeats itself (compression ratio {ratio:.1f} > {WHISPER_MAX_COMPRESSION})"
    return None


def decode_with_fallback(
    attempt: Callable[[float], WhisperScore], decode: Callable[[list[int]], str],
    whole: Callable[[float], WhisperScore] | None = None,
) -> tuple[WhisperScore, bool]:
    """Decode at each of WHISPER_TEMPERATURES until a result is neither repetitive nor
    improbable; (result, is silence). Silence (no_speech_prob > WHISPER_NO_SPEECH with a
    log-probability under WHISPER_MIN_LOGPROB) stops at once. When every temperature fails,
    the most probable result is kept, preferring results that are not a loop: at most
    REPEAT_KEEP_MAX_COMPRESSION, so a sentence said twice (2.5) still wins over the
    high-temperature samples, which do not repeat because they are noise in many scripts.

    An attempt ended as a loop (``cut``, stt.loop_stop) fails as a loop; `whole` decodes it
    again to its end where its own mean log-probability could decide: when it may be
    silence (no_speech_prob over WHISPER_NO_SPEECH), and when every attempt fails with none
    loop-free (the attempts are then gone through again in order, each cut one whole).

    Adapted from openai-whisper (MIT, whisper/transcribe.py decode_with_fallback) and
    faster-whisper (MIT, faster_whisper/transcribe.py generate_with_fallback: the choice of
    the best failed attempt)."""
    tried: list[tuple[bool, WhisperScore]] = []
    for temperature in WHISPER_TEMPERATURES:
        result = attempt(temperature)
        if result.cut:
            if whole is None:
                raise ValueError("a decode cut short as a loop, and nothing to decode it whole")
            if result.no_speech_prob <= WHISPER_NO_SPEECH:
                tried.append((False, result))
                _drop_unchosen_weights(tried)
                continue
            result = whole(temperature)
        if result.no_speech_prob > WHISPER_NO_SPEECH and result.avg_logprob < WHISPER_MIN_LOGPROB:
            return result, True
        ratio = compression_ratio(decode(result.tokens))
        if ratio <= WHISPER_MAX_COMPRESSION and result.avg_logprob >= WHISPER_MIN_LOGPROB:
            return result, False
        tried.append((ratio <= REPEAT_KEEP_MAX_COMPRESSION, result))
        del result  # in `tried` now (or its copy without weights), not held through the next
        _drop_unchosen_weights(tried)
    if not any(no_loop for no_loop, _r in tried) and any(r.cut for _no_loop, r in tried):
        assert whole is not None
        done = iter(tried)

        def replay(temperature: float) -> WhisperScore:
            _no_loop, r = next(done)
            return whole(temperature) if r.cut else r

        return decode_with_fallback(replay, decode)
    pool = [r for no_loop, r in tried if no_loop] or [r for _no_loop, r in tried]
    return max(pool, key=lambda r: r.avg_logprob), False


def _drop_unchosen_weights(tried: list[tuple[bool, WhisperScore]]) -> None:
    """Of the failed attempts so far only the one decode_with_fallback's choice would take can
    still be taken (a later attempt can only replace it), so the others let go of their
    alignment weights (up to 27 MB each at 448 tokens; review SMW-14). Same pool, key and
    tie (the first) as the choice; an attempt cut short as a loop has no weights and its
    mean is not the whole decode's, so it is not the choice here."""
    pool = ([k for k, (no_loop, _r) in enumerate(tried) if no_loop]
            or [k for k, (_no_loop, r) in enumerate(tried) if not r.cut])
    if not pool:
        return
    best = max(pool, key=lambda k: tried[k][1].avg_logprob)
    for k, (no_loop, r) in enumerate(tried):
        if k != best and r.weights is not None:
            tried[k] = (no_loop, replace(r, weights=None))


def decode_against(
    attempt: Callable[[float], WhisperScore | None], full: Callable[[float], WhisperScore],
    decode: Callable[[list[int]], str], beat: float,
) -> tuple[WhisperScore | None, bool]:
    """decode_with_fallback for a decoding whose result is kept only when its mean
    log-probability is above `beat` (stt.alt_sample_floor): (result, is silence) as
    decode_with_fallback gives them, or (None, False) where its result's mean would be at
    most `beat`. `attempt` may give None for a sampling attempt it stopped early, only when
    that attempt's mean log-probability is sure to be below both WHISPER_MIN_LOGPROB and
    `beat` and the attempt is sure not to be silence (Whisper._finish): such an attempt fails,
    as it would have run to its end, so the same temperatures are tried in the same order
    (each sampling attempt is seeded alike: a stopped one changes no later one) and the
    first that passes, or silence, is decode_with_fallback's. When every attempt fails,
    decode_with_fallback keeps the most probable that is no loop, or of all when every one
    loops: a stopped attempt, below `beat`, cannot be kept by the comparison, but whether it
    loops decides that pool. That is known unless no finished attempt is a loop-free one and
    the most probable finished one is above `beat`; there `full` runs the stopped attempts
    to their end and decode_with_fallback chooses among them all."""
    tried: list[tuple[bool | None, WhisperScore | None]] = []
    for temperature in WHISPER_TEMPERATURES:
        result = attempt(temperature)
        if result is None:  # failed, below beat; whether it loops is not known
            tried.append((None, None))
            continue
        if result.cut:  # a loop (stt.loop_stop); its own mean not known (decode_with_fallback)
            if result.no_speech_prob <= WHISPER_NO_SPEECH:
                tried.append((False, result))
                _drop_weights_against(tried)
                continue
            result = full(temperature)
        if result.no_speech_prob > WHISPER_NO_SPEECH and result.avg_logprob < WHISPER_MIN_LOGPROB:
            return result, True
        ratio = compression_ratio(decode(result.tokens))
        if ratio <= WHISPER_MAX_COMPRESSION and result.avg_logprob >= WHISPER_MIN_LOGPROB:
            return result, False
        tried.append((ratio <= REPEAT_KEEP_MAX_COMPRESSION, result))
        del result
        _drop_weights_against(tried)
    cut = any(r is not None and r.cut for _no_loop, r in tried)
    known = [r for _no_loop, r in tried if r is not None and not r.cut]
    if len(known) == len(tried):  # none stopped: decode_with_fallback's choice
        pool = [r for no_loop, r in tried if no_loop] or known
        return max(pool, key=lambda r: r.avg_logprob), False
    loose = [r for no_loop, r in tried if r is not None and no_loop]
    if loose:  # the pool is the loop-free attempts, the stopped ones' below every kept one
        best = max(loose, key=lambda r: r.avg_logprob)
        return (best, False) if best.avg_logprob > beat else (None, False)
    if not cut and (not known or max(r.avg_logprob for r in known) <= beat):
        return None, False  # the choice, whichever pool it is from, is at most beat
    done = iter(tried)

    def replay(temperature: float) -> WhisperScore:
        _no_loop, r = next(done)
        return r if r is not None and not r.cut else full(temperature)

    return decode_with_fallback(replay, decode)


def _drop_weights_against(tried: list[tuple[bool | None, WhisperScore | None]]) -> None:
    """_drop_unchosen_weights for decode_against's attempts: only the most probable finished
    attempt that is no loop and the most probable finished one of all can still be kept
    (whatever the stopped ones are); the others let go of their alignment weights."""
    finished = [k for k, (_no_loop, r) in enumerate(tried) if r is not None and not r.cut]
    loose = [k for k in finished if tried[k][0]]
    keep = {max(ks, key=lambda k: tried[k][1].avg_logprob) for ks in (loose, finished) if ks}
    for k in finished:
        no_loop, r = tried[k]
        if k not in keep and r.weights is not None:
            tried[k] = (no_loop, replace(r, weights=None))


# --------------------------------------------------- Whisper word timings (pure numpy)
#
# Adapted from openai-whisper (MIT): whisper/timing.py (median_filter, dtw_cpu, backtrace,
# find_alignment, merge_punctuations, add_word_timestamps) and whisper/tokenizer.py
# (split_to_word_tokens, split_tokens_on_unicode, split_tokens_on_spaces).


def median_filter(x: np.ndarray, width: int, device=None) -> np.ndarray:
    """Median over windows of `width` along the last axis, edges reflected without
    repeating the edge sample (torch's "reflect", scipy's "mirror"). `device`: a CUDA
    device to compute it on (a median picks one of its window's values, so where it is
    computed changes no value; scipy took 55 ms for a 30 s window's 10 heads x 66 rows,
    opt-align 2026-11-17); anything else, or a failure there, computes it with scipy."""
    if width <= 1 or x.shape[-1] <= width // 2:
        return x
    if device is not None:
        out = _median_filter_torch(x, width, device)
        if out is not None:
            return out
    from scipy.ndimage import median_filter as _scipy_median

    return _scipy_median(x, size=(1,) * (x.ndim - 1) + (width,), mode="mirror")


_MEDIAN_PIECE_BYTES = 16 << 20  # the windows of one piece on the device (unfold's copy)


def _median_filter_torch(x: np.ndarray, width: int, device) -> np.ndarray | None:
    """``median_filter`` on `device` (CUDA only), piece by piece; None when torch or the
    device cannot do it."""
    try:
        import torch
        import torch.nn.functional as F

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        h = width // 2
        flat = np.ascontiguousarray(x).reshape(-1, x.shape[-1])
        out = np.empty_like(flat)
        step = max(1, _MEDIAN_PIECE_BYTES // (flat.shape[1] * width * flat.itemsize))
        with torch.inference_mode():
            for a in range(0, flat.shape[0], step):
                t = torch.from_numpy(flat[a : a + step]).to(dev)
                padded = F.pad(t[None], (h, h), mode="reflect")[0]
                out[a : a + step] = padded.unfold(-1, width, 1).median(dim=-1).values.cpu().numpy()
        return out.reshape(x.shape)
    except Exception:  # noqa: BLE001 - no torch, a stand-in, CUDA out of memory: scipy's
        return None


def dtw(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cheapest monotonic path through cost matrix `x` (rows: tokens, columns: frames) from
    (0, 0) to the last cell; (row indices, column indices) along it. openai-whisper's
    dtw_cpu + backtrace, same recurrence and tie-breaking, computed one anti-diagonal at a
    time instead of cell by cell. The costs and the steps taken are stored by anti-diagonal
    (``cost[d, i]`` is cell (i, d - i)), so each diagonal reads its three neighbours as
    slices and writes into kept buffers (2.8x the speed of gathering them by index on the
    laptop; opt-align, 2026-11-17)."""
    n, m = x.shape
    cost = np.full((n + m + 1, n + 1), np.inf)
    diagonal = np.zeros((n + m + 1, n + 1), dtype=bool)  # came from (i - 1, j - 1)
    above = np.zeros((n + m + 1, n + 1), dtype=bool)  # came from (i - 1, j); else from the left
    cost[0, 0] = 0.0
    rows_, cols_ = np.meshgrid(np.arange(1, n + 1), np.arange(1, m + 1), indexing="ij")
    skewed = np.zeros((n + m + 1, n + 1))  # skewed[i + j, i] = x[i - 1, j - 1]
    skewed[rows_ + cols_, rows_] = x
    lt_a = np.empty(n + 1, dtype=bool)
    lt_b = np.empty(n + 1, dtype=bool)
    less, both, where = np.less, np.logical_and, np.where
    for d in range(2, n + m + 1):
        lo, hi = max(1, d - m), min(n, d - 1)  # the rows i of the cells (i, d - i) inside
        k = hi - lo + 1
        c0 = cost[d - 2, lo - 1 : hi]  # (i - 1, j - 1)
        c1 = cost[d - 1, lo - 1 : hi]  # (i - 1, j)
        c2 = cost[d - 1, lo : hi + 1]  # (i, j - 1)
        t0, t1 = diagonal[d, lo : hi + 1], above[d, lo : hi + 1]
        less(c0, c1, out=lt_a[:k])
        less(c0, c2, out=lt_b[:k])
        both(lt_a[:k], lt_b[:k], out=t0)
        less(c1, c0, out=lt_a[:k])
        less(c1, c2, out=lt_b[:k])
        both(lt_a[:k], lt_b[:k], out=t1)
        np.add(skewed[d, lo : hi + 1], where(t0, c0, where(t1, c1, c2)), out=cost[d, lo : hi + 1])
    i, j = n, m
    rows: list[int] = []
    cols: list[int] = []
    while i > 0 or j > 0:
        rows.append(i - 1)
        cols.append(j - 1)
        if i == 0:  # row 0: from the left
            j -= 1
        elif j == 0:  # column 0: from above
            i -= 1
        elif diagonal[i + j, i]:
            i, j = i - 1, j - 1
        elif above[i + j, i]:
            i -= 1
        else:
            j -= 1
    return np.array(rows[::-1]), np.array(cols[::-1])


def split_to_word_tokens(
    tokens: list[int], decode: Callable[[list[int]], str], language: str, eot: int
) -> tuple[list[str], list[list[int]]]:
    """Group `tokens` into words: at character boundaries for zh / ja / th / lo / my / yue,
    else at tokens that start with a space, are punctuation or are special."""
    if language in _UNSPACED_LANGUAGES:
        return _split_on_unicode(tokens, decode)
    subwords, subword_tokens = _split_on_unicode(tokens, decode)
    words: list[str] = []
    word_tokens: list[list[int]] = []
    for sub, toks in zip(subwords, subword_tokens):
        special = toks[0] >= eot
        with_space = sub.startswith(" ")
        punctuation = sub.strip() in string.punctuation
        if special or with_space or punctuation or not words:
            words.append(sub)
            word_tokens.append(list(toks))
        else:
            words[-1] += sub
            word_tokens[-1].extend(toks)
    return words, word_tokens


def _split_on_unicode(
    tokens: list[int], decode: Callable[[list[int]], str]
) -> tuple[list[str], list[list[int]]]:
    """Cut wherever the tokens so far decode to whole characters (a multi-byte character
    split across tokens decodes to U+FFFD until its last token)."""
    full = decode(tokens)
    words: list[str] = []
    word_tokens: list[list[int]] = []
    current: list[int] = []
    offset = 0
    for t in tokens:
        current.append(t)
        piece = decode(current)
        bad = piece.find("�")
        if bad < 0 or offset + bad >= len(full) or full[offset + bad] == "�":
            words.append(piece)
            word_tokens.append(current)
            current = []
            offset += len(piece)
    return words, word_tokens


@dataclass
class _Timing:
    word: str
    tokens: list[int]
    start: float
    end: float
    probability: float


def align_words(
    tokens: list[int], weights: np.ndarray | None, *, n_init: int, token_probs: np.ndarray,
    decode: Callable[[list[int]], str], language: str, eot: int, medfilt_width: int = 7,
    device=None,
) -> list[WhisperWord]:
    """Words of `tokens` with times (seconds from the clip start) and probabilities.

    `weights`: (alignment heads, decoder rows, encoder frames of the clip) attention, the
    rows running from <|startoftranscript|> over `n_init` start tokens (the last one
    <|notimestamps|>), the text tokens and <|endoftext|>. As openai-whisper does: each
    head's attention is renormalised over the clip's frames, standardised per frame over
    the rows, median-filtered over time and averaged over the heads; DTW through the rows
    that predict each text token (<|notimestamps|> .. last text token) gives the frame at
    which each token starts; a word lasts from its first token's start to the next word's.
    Long words at sentence ends and a first word stretched over leading silence are cut to
    twice the median word duration; punctuation joins its neighbouring word. `device`: where
    the median filter may run (``median_filter``)."""
    if not tokens or weights is None or weights.ndim != 3 or weights.shape[-1] == 0:
        return []
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    std = w.std(axis=-2, keepdims=True)
    w = (w - w.mean(axis=-2, keepdims=True)) / np.where(std > 0, std, 1.0)
    matrix = median_filter(w, medfilt_width, device).mean(axis=0)[n_init - 1 : -1]
    if matrix.shape[0] != len(tokens) + 1:
        return []
    text_idx, time_idx = dtw(-matrix)
    words, word_tokens = split_to_word_tokens(list(tokens) + [eot], decode, language, eot)
    if len(word_tokens) <= 1:
        return []
    bounds = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))
    jumps = np.pad(np.diff(text_idx), (1, 0), constant_values=1).astype(bool)
    jump_times = time_idx[jumps] / _WHISPER_FRAMES_PER_SEC
    probs = np.asarray(token_probs, dtype=np.float64)
    timed = [
        _Timing(word, toks, float(jump_times[a]), float(jump_times[b]),
                float(probs[a:b].mean()) if b > a else 0.0)
        for word, toks, a, b in zip(words, word_tokens, bounds[:-1], bounds[1:])
    ]
    durations = np.array([t.end - t.start for t in timed])
    durations = durations[durations.nonzero()]
    median = min(0.7, float(np.median(durations))) if len(durations) else 0.0
    max_duration = median * 2
    if len(durations):
        for prev, cur in itertools.pairwise(timed):
            if cur.end - cur.start > max_duration:
                if cur.word in _SENTENCE_END_MARKS:
                    cur.end = cur.start + max_duration
                elif prev.word in _SENTENCE_END_MARKS:
                    cur.start = cur.end - max_duration
    _merge_punctuations(timed)
    kept = [t for t in timed if t.word]
    if kept:
        first = kept[0]
        # the clip starts at speech (VAD), so a first word that ends late after a long
        # stretch is a word that absorbed leading silence
        if median > 0 and first.end > median * 4 and (
            first.end - first.start > max_duration
            or (len(kept) > 1 and kept[1].end - first.start > max_duration * 2)
        ):
            if len(kept) > 1 and kept[1].end - kept[1].start > max_duration:
                boundary = max(kept[1].end / 2, kept[1].end - max_duration)
                first.end = kept[1].start = boundary
            first.start = max(0.0, first.end - max_duration)
    return [WhisperWord(t.word, t.start, t.end, t.probability) for t in kept]


def _merge_punctuations(timed: list[_Timing]) -> None:
    """Opening punctuation joins the next word, closing punctuation the previous one (the
    word that absorbs it keeps its own times)."""
    i, j = len(timed) - 2, len(timed) - 1
    while i >= 0:
        prev, nxt = timed[i], timed[j]
        if prev.word.startswith(" ") and prev.word.strip() in _PREPEND_PUNCTUATION:
            nxt.word, nxt.tokens = prev.word + nxt.word, prev.tokens + nxt.tokens
            prev.word, prev.tokens = "", []
        else:
            j = i
        i -= 1
    i, j = 0, 1
    while j < len(timed):
        prev, nxt = timed[i], timed[j]
        if not prev.word.endswith(" ") and nxt.word in _APPEND_PUNCTUATION:
            prev.word, prev.tokens = prev.word + nxt.word, prev.tokens + nxt.tokens
            nxt.word, nxt.tokens = "", []
        else:
            i = j
        j += 1


# --------------------------------------------------------------------- forced aligner


class QwenAligner:
    """Qwen3-ForcedAligner (``-hf`` checkpoint): word timings for a known transcript."""

    BATCH = 8  # texts ``align_many`` is given together, of clips of about one length

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> QwenAligner:
        _torch, dtype = _runtime(device)
        import transformers

        kw = _pretrained_kwargs(cache_dir, offline)
        model_cls = (
            getattr(transformers, "Qwen3ASRForTokenClassification", None)
            or transformers.AutoModelForTokenClassification
        )
        _tokjson.install()  # tokenizer.json's added tokens read from its head (no added_tokens_decoder)
        _qwen_cu.install()  # its audio encoder's attention windows made on the CPU (audioanalizer._qwen_cu)
        _qwen3_kernels.install()  # its language model's small steps as kernels of ours
        processor = transformers.AutoProcessor.from_pretrained(repo, **kw)
        model = _from_pretrained(model_cls, repo, device, dtype=dtype, **kw)
        model.eval()
        return cls(processor, model, device)

    def align(self, clip: np.ndarray, sr: int, text: str, language: str) -> list[dict]:
        """[{"text", "start_time", "end_time"}] (seconds from the clip start) per aligned
        word. The processor never gets a language (module docstring): without one it splits
        at whitespace, drops punctuation and emits each CJK ideograph on its own, which is
        how Korean (eojeol) and Chinese (characters) are aligned. Japanese is given its
        words space-separated (`japanese_units`) and the aligner's pieces of each word (its
        kanji one by one, its kana together) are merged back into it."""
        torch, _dtype = _runtime(self.device)
        prepared = self._prepared(clip, text, language)
        if prepared is None:
            return []
        inputs, word_lists, units = prepared
        mask = inputs.get("input_features_mask")  # before the move: its windows made on the CPU
        inputs = inputs.to(self.model.device, self.model.dtype)
        _qwen_cu.remember(self.model, mask, inputs.get("input_features_mask"))
        with torch.inference_mode():
            # one pass, nothing generated after it: no key/value cache made (opt-align-prof, 120 clips of
            # ICSI Bns001: the same logits bit for bit, 1.035x a call)
            outputs = self.model(**inputs, use_cache=False)
        result = self.processor.decode_forced_alignment(
            logits=outputs.logits, input_ids=inputs["input_ids"], word_lists=word_lists,
            timestamp_token_id=self.model.config.timestamp_token_id,
        )
        items = list(result[0]) if result else []
        return merge_into_units(units, items) if units else items

    def _prepared(self, clip: np.ndarray, text: str, language: str):
        """The processor's inputs for a clip and its text, the words it aligns, and the units
        those are merged into (Japanese); None without a word."""
        units = japanese_units(text) if language == "ja" else None
        if units is not None and not units:
            return None
        inputs, word_lists = self.processor.prepare_forced_aligner_inputs(
            audio=np.ascontiguousarray(clip, dtype=np.float32),
            transcript=" ".join(units) if units else text, language=None,
        )
        return (inputs, word_lists, units) if word_lists and word_lists[0] else None

    def align_many(self, items: list[tuple[np.ndarray, str, str]], sr: int) -> list[list[dict]]:
        """``align`` of several (clip, text, language) in one pass: each one's inputs as its own
        call makes them, padded on the right, which what comes before it does not attend to (the
        model is causal, and the audio encoder packs each clip's frames on their own), so without
        a mask. The same times up to the rounding of batched kernels."""
        torch, _dtype = _runtime(self.device)
        out: list[list[dict]] = [[] for _ in items]
        made = [(k, p) for k, item in enumerate(items) if (p := self._prepared(*item)) is not None]
        if not made:
            return out
        tok = self.processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        batch = _pad_batch(torch, [{k: p[0][k] for k in ("input_ids", "input_features", "input_features_mask")}
                                   for _k, p in made],
                           {"input_ids": ("right", pad_id), "input_features": ("right", float(getattr(
                               self.processor.feature_extractor, "padding_value", 0.0))),
                            "input_features_mask": ("right", 0)})
        mask = batch["input_features_mask"]  # before the move: its windows made on the CPU
        dev, dtype = self.model.device, self.model.dtype
        batch = {k: v.to(dev, dtype) if v.is_floating_point() else v.to(dev) for k, v in batch.items()}
        _qwen_cu.remember(self.model, mask, batch["input_features_mask"])
        with torch.inference_mode():
            outputs = self.model(**batch, use_cache=False)
        got = self.processor.decode_forced_alignment(
            logits=outputs.logits, input_ids=batch["input_ids"],
            word_lists=[p[1][0] for _k, p in made],
            timestamp_token_id=self.model.config.timestamp_token_id,
        )
        for (k, (_inputs, _words, units)), found in zip(made, got, strict=True):
            out[k] = merge_into_units(units, list(found)) if units else list(found)
        return out


def japanese_units(text: str) -> list[str]:
    """Japanese `text` as the words the aligner times: fugashi + UniDic words (the unit
    text_metrics counts) when fugashi is installed. Without it, `tokenize` gives one unit
    per character of kana / kanji (Latin and digit runs stay whole), the same fallback
    text_metrics counts with. Characters are the safe fallback: the aligner already times
    kanji one by one, and a kana run handed over unsplit would be glued across the
    punctuation the processor drops ("です。そして" -> "ですそして"), which is then not in the
    text and cannot be mapped back."""
    from audioanalizer.text import tokenize as tk

    return tk.tokenize(text, "ja")


def word_units(text: str, language: str) -> list[str]:
    """The words of `text` in one of SEGMENTED_LANGUAGES: ``japanese_units``, Thai's by the dictionary
    (its characters with their marks, where the word list is not there)."""
    if language == "ja":
        return japanese_units(text)
    from audioanalizer.text import tokenize as tk

    return tk.tokenize(text, language)


def merge_into_units(units: list[str], items: list[dict]) -> list[dict]:
    """The aligner's items regrouped into `units`, the words its input was built from: an
    item is the run of kept characters of one unit (the processor never joins units, which
    are space-separated), so each item is matched as a subsequence of the rest of the
    current unit, else of a later one. A unit spans its first item's start to its last
    item's end; a unit no item fell into is left out; an item matching no unit is
    skipped."""
    groups: list[list[dict]] = [[] for _ in units]
    k, pos = 0, 0  # current unit, characters of it consumed
    for it in items:
        piece = str(it.get("text", ""))
        if not piece:
            continue
        for j in range(k, len(units)):
            end = _subsequence_end(units[j], piece, pos if j == k else 0)
            if end is not None:
                groups[j].append(it)
                k, pos = j, end
                break
    return [
        {"text": unit, "start_time": g[0].get("start_time", 0.0),
         "end_time": g[-1].get("end_time", g[0].get("start_time", 0.0))}
        for unit, g in zip(units, groups)
        if g
    ]


_UNDER = ("\u17d2", "\u1039")  # Khmer's coeng, Burmese's virama: the next letter stands under this one


def goes_on(before: str, piece: str) -> bool:
    """Whether a token of a language without spaces goes on from what is written before it: Latin letters
    and digits, a vowel sign or tone mark of the letter there, or the letter under it (Khmer's and
    Burmese's, after the sign that says so)."""
    return bool(piece) and (before[-1:].isascii() and before[-1:].isalnum() and piece[0].isascii() and piece[0].isalnum()
                            or unicodedata.category(piece[0])[0] == "M" or before[-1:] in _UNDER)


def as_units(words: list[WhisperWord], language: str | None) -> list[WhisperWord]:
    """`words`, timed pieces of a text of one of SEGMENTED_LANGUAGES, as its words; those of another
    as they are."""
    if language not in SEGMENTED_LANGUAGES or not words:
        return words
    return words_by_units(words, word_units("".join(w.text for w in words), language))


def words_by_units(words: list[WhisperWord], units: list[str]) -> list[WhisperWord]:
    """A transducer's timed pieces (their texts one after the other are the text) as `units`, the
    text's words: a piece two units share is cut where they meet, its time spread over its letters.
    What comes after a unit (punctuation) stays with it, what comes before the first with that."""
    text = "".join(w.text for w in words)
    found: list[tuple[int, int]] = []  # each unit's place in the text
    cursor = 0
    for unit in units:
        at = text.find(unit, cursor)
        if at >= 0 and unit:
            cursor = at + len(unit)
            found.append((at, cursor))
    letters: list[tuple[int, float, float, float | None]] = []  # place, start, end, the piece's probability
    at = 0
    for w in words:
        own = [k for k, ch in enumerate(w.text) if ch.isalnum()]
        each = (w.end - w.start) / len(own) if own else 0.0
        letters += [(at + k, w.start + each * n, w.start + each * (n + 1), w.probability) for n, k in enumerate(own)]
        at += len(w.text)
    out: list[WhisperWord] = []
    for k, (a, b) in enumerate(found):
        mine = [x for x in letters if a <= x[0] < b]
        begin = 0 if not out else a
        until = found[k + 1][0] if k + 1 < len(found) else len(text)
        if not mine:  # no letter: with the word before it
            if out:
                out[-1].text += text[a:until]
            continue
        probs = [p for *_, p in mine if p is not None]
        out.append(WhisperWord(text[begin:until], mine[0][1], mine[-1][2], float(np.mean(probs)) if probs else None))
    return out or words


def _subsequence_end(s: str, sub: str, start: int) -> int | None:
    """Index just past the last character of `sub` matched in order in `s[start:]`, or
    None when `sub` is not a subsequence of it."""
    i = start
    for ch in sub:
        i = s.find(ch, i)
        if i < 0:
            return None
        i += 1
    return i


def words_from_alignment(text: str, items: list[dict], offset_sec: float) -> list[SttWord]:
    """SttWords for the aligner's word items, in file time, with raw tokens cut from `text`
    so that ``"".join(raw)`` gives `text` back with its spacing and punctuation: each word
    owns the text from just after the previous word up to its own end, the whitespace
    before it included and the punctuation after it too (the last word takes the rest).
    The processor drops the punctuation inside a word ("3.5%" -> "35", "U.S." -> "US",
    "9:30" -> "930"), so an item is found with punctuation allowed between its characters
    (``_find_item``). An item still not found in the text is skipped."""
    found: list[tuple[int, int, dict]] = []
    cursor = 0
    for it in items:
        token = str(it.get("text", ""))
        span = _find_item(text, token, cursor) if token else None
        if span is None:
            continue
        found.append((*span, it))
        cursor = span[1]
    words: list[SttWord] = []
    for k, (pos, _end, it) in enumerate(found):
        start = 0 if k == 0 else _owner_start(text, found[k - 1][1], pos)
        stop = len(text) if k + 1 == len(found) else _owner_start(text, _end, found[k + 1][0])
        raw = text[start:stop]
        t0 = offset_sec + float(it.get("start_time", 0.0))
        t1 = offset_sec + float(it.get("end_time", t0 - offset_sec))
        words.append(SttWord(
            text=raw.strip(), start_sec=t0, end_sec=max(t0, t1), confidence=None, raw=raw,
        ))
    return [w for w in words if w.text]


def _find_item(text: str, token: str, cursor: int) -> tuple[int, int] | None:
    """(start, end) in `text` of the first match of `token` at or after `cursor`, other
    punctuation (not letters, digits or spaces) allowed between its characters."""
    m = re.compile(r"[^\w\s]*".join(map(re.escape, token))).search(text, cursor)
    return (m.start(), m.end()) if m else None


def _owner_start(text: str, prev_end: int, pos: int) -> int:
    """Where the word at `pos` starts owning text: after the punctuation that follows the
    previous word (which stays with it), at the whitespace before this word."""
    i = prev_end
    while i < pos and not text[i].isspace():
        i += 1
    return i
