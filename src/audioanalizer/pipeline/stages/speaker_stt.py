"""Speaker-attributed transcription of multi-speaker speech with DiCoW (``stt.target_speaker``).

The first pass (stage ``stt``) transcribes the mix; stage ``align`` then gives each word the
speaker diarized under it. In overlapped speech the mix carries one voice's words at most,
and a word near a diarization boundary goes to whoever the boundary says. DiCoW
(BUT-FIT/DiCoW_v3_3, CC-BY-4.0 weights; Polok et al., "DiCoW: Diarization-Conditioned
Whisper for Target Speaker Automatic Speech Recognition") is Whisper large-v3-turbo whose
encoder is told, frame by frame, who speaks: for one target speaker it writes that speaker's
words only, those under another voice included. On four AMI meetings its speaker-attributed
WER (cpWER) was 20.7 % against the first pass's 33.8 % with the same diarization.

What the stage does, when ``stt.target_speaker.backend`` is dicow, diarization found at least
``min_speakers`` speakers who take turns at least ``min_changes_per_min`` times a minute
(conversation: on synthetic sessions of VoxPopuli speeches, 3-7 changes a minute, DiCoW's
words were worse than the first pass's) and the first pass wrote at least
``min_language_share`` of its words in ``languages`` (English: DiCoW was trained on English
only):

1. Per speaker, its diarized speech in windows of at most 30 s (``speaker_windows``): its
   segments closer than ``merge_gap_sec`` share a window, ``pad_sec`` kept around.
2. Per window, the STNO mask at the encoder's 50 frames/s (``stno_mask``): silence, the
   target alone, others without the target, the target in overlap. Frames past the clip
   (Whisper pads to 30 s) are silence.
3. The window decoded by the project's Whisper wrapper (``stt_models.Whisper``) with this
   encoder: before the positional embedding and before each of the 32 encoder layers, every
   frame is mapped by the diagonal affine map of its STNO class, mixed by the mask's
   weights (DiCoW's FDDT; ``Dicow._encode``). The decoder is plain Whisper, run with
   timestamp tokens as DiCoW was trained (``Whisper.timestamped``; without them it ran
   words together where a segment ends); words are timed by DTW over its alignment heads
   and kept inside the speaker's diarized speech.
4. DiCoW writes lower-case text without punctuation (its training targets), numbers in
   words and acronyms letter by letter. Its spelled numbers become digits unless
   ``stt.spelled_numbers`` is off (``stt_models.whisper_digits``); a run of single letters
   that makes a first-pass word near it becomes that word ("g c c" -> "GCC",
   ``join_letters``); each word then takes the cased, punctuated text of the first-pass word
   with the same letters closest in time, within ``format_max_shift_sec``
   (``borrow_format``); others stay lower case ("i" -> "I").
   The words are split into segments at sentence ends and pauses, as the first pass's are.
5. The result replaces the first-pass segments in ``languages``. First-pass segments in other
   languages stay, and DiCoW words inside them are dropped; a first-pass segment no
   diarized speech touches stays too. The segments carry their speaker, which ``align``
   keeps.

The checkpoint is loaded as a plain ``WhisperForConditionalGeneration`` (its own code is not
run: it needs transformers 4.55); the FDDT weights, which Whisper does not have, are read
from its safetensors file. The STNO mask and the FDDT formula follow BUTSpeechFIT/DiCoW
(Apache-2.0). Its CTC head is not used (the checkpoint's generation config sets ctc_weight
0).
"""

from __future__ import annotations

import bisect
import gc
import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audioanalizer.pipeline.base import (
    Context,
    DiarIndex,
    DiarSegment,
    SttSegment,
    SttWord,
    union_spans,
)
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import canonical_lang
from audioanalizer.pipeline.stages.stt import (
    _LOAD_ERRORS,
    _STT_SR,
    _clip,
    _empty_cuda_cache,
    _to_stt_rate,
    snap_to_speech,
    split_long_region,
    split_timed_segment,
)
from audioanalizer.schema import output as S

FPS = 50  # Whisper encoder frames per second
_N_FRAMES = 1500  # one 30 s window
# FDDT classes in the order of the STNO mask's rows
_STNO = ("silence", "target", "non_target", "overlap")
_KEY = re.compile(r"[^\w']+")
_I_FORMS = {"i": "I", "i'm": "I'm", "i've": "I've", "i'll": "I'll", "i'd": "I'd"}


# ------------------------------------------------------------------- masks and windows


def speaker_changes_per_min(diar: list[DiarSegment], gap: float = 0.5) -> float:
    """Speaker changes per minute of diarized speech: one speaker's segments less than `gap`
    apart make one turn, the turns ordered by start, a change wherever the next turn is
    someone else's (``stt.target_speaker.min_changes_per_min``)."""
    turns: list[list] = []
    for d in sorted(diar, key=lambda d: (d.start_sec, d.end_sec)):
        if turns and turns[-1][2] == d.speaker_id and d.start_sec - turns[-1][1] < gap:
            turns[-1][1] = max(turns[-1][1], d.end_sec)
        else:
            turns.append([d.start_sec, d.end_sec, d.speaker_id])
    changes = sum(a[2] != b[2] for a, b in itertools.pairwise(turns))
    speech = sum(e - s for s, e in union_spans([(d.start_sec, d.end_sec) for d in diar]))
    return 60.0 * changes / speech if speech > 0 else 0.0


def activity(diar: list[DiarSegment], speakers: list[str], start: float, n_frames: int) -> np.ndarray:
    """[speakers, n_frames] 0/1: who is diarized at each 20 ms frame from `start`."""
    act = np.zeros((len(speakers), n_frames), dtype=np.float32)
    index = {s: i for i, s in enumerate(speakers)}
    for d in diar:
        a = max(0, round((d.start_sec - start) * FPS))
        b = min(n_frames, round((d.end_sec - start) * FPS))
        if b > a and d.speaker_id in index:
            act[index[d.speaker_id], a:b] = 1.0
    return act


def stno_mask(act: np.ndarray, target: int) -> np.ndarray:
    """[4, T]: silence, `target` alone, others without it, `target` in overlap (rows sum to 1).
    From a [speakers, T] 0/1 activity matrix (BUTSpeechFIT/DiCoW pipeline.py)."""
    others = np.ones(act.shape[0], dtype=bool)
    others[target] = False
    silence = np.prod(1 - act, axis=0)
    nobody_else = np.prod(1 - act[others], axis=0) if others.any() else np.ones(act.shape[1])
    alone = act[target] * nobody_else
    non_target = (1 - act[target]) * (1 - nobody_else)
    overlap = act[target] - alone
    return np.stack([silence, alone, non_target, overlap]).astype(np.float32)


def speaker_windows(
    spans: list[tuple[float, float]], audio: np.ndarray, sr: int, *, max_sec: float,
    merge_gap: float, pad: float,
) -> list[tuple[float, float, list[tuple[float, float]]]]:
    """(start, end, the speaker's spans inside) windows of at most `max_sec` over one
    speaker's diarized `spans`: spans less than `merge_gap` apart are joined, joined runs
    share a window while it stays within `max_sec` with `pad` on each side, and a run too
    long for one window is cut at its quietest frames (``stt.split_long_region``)."""
    total = len(audio) / sr
    runs: list[list[float]] = []
    for s, e in sorted(spans):
        if runs and s - runs[-1][1] < merge_gap:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    inner = max_sec - 2 * pad
    pieces: list[tuple[float, float]] = []
    for s, e in runs:
        pieces.extend(split_long_region(s, e, audio, sr, inner) if e - s > inner else [(s, e)])
    out: list[tuple[float, float, list[tuple[float, float]]]] = []
    cur: list[tuple[float, float]] = []
    for s, e in pieces:
        if cur and e + pad - (cur[0][0] - pad) > max_sec:
            out.append(_window(cur, spans, pad, total))
            cur = []
        cur.append((s, e))
    if cur:
        out.append(_window(cur, spans, pad, total))
    return out


def _window(pieces, spans, pad: float, total: float):
    a, b = max(0.0, pieces[0][0] - pad), min(total, pieces[-1][1] + pad)
    inside = [(max(a, s), min(b, e)) for s, e in spans if s < b and e > a]
    return a, b, union_spans(inside)


# ------------------------------------------------------------------------- format


def word_key(text: str) -> str:
    """Lower case, letters, digits and inner apostrophes only: what DiCoW and the first pass
    share of a word."""
    return _KEY.sub("", text.lower()).strip("'")


def _first_index(first: list[SttWord]) -> dict[str, tuple[list[float], list[str]]]:
    """Per word key, the first-pass words' starts (sorted) and texts."""
    index: dict[str, tuple[list[float], list[str]]] = {}
    for w in sorted(first, key=lambda x: x.start_sec):
        k = word_key(w.text)
        if k:
            starts, texts = index.setdefault(k, ([], []))
            starts.append(w.start_sec)
            texts.append(w.text)
    return index


def _nearest(index: dict[str, tuple[list[float], list[str]]], key: str, t: float,
             max_shift: float) -> str | None:
    """The text of the first-pass word with this key whose start is closest to `t`, within
    `max_shift` s; None if there is none."""
    hit = index.get(key)
    if hit is None:
        return None
    starts, texts = hit
    i = bisect.bisect_left(starts, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(starts):
            d = abs(starts[j] - t)
            if d <= max_shift and (best is None or d < best[0]):
                best = (d, texts[j])
    return None if best is None else best[1]


def join_letters(words: list[SttWord], first: list[SttWord], max_shift: float,
                 index: dict[str, tuple[list[float], list[str]]] | None = None) -> list[SttWord]:
    """DiCoW spells acronyms letter by letter ("the g c c"): a run of two or more one-letter
    words whose letters make a first-pass word starting within `max_shift` s of the run
    ("GCC") becomes one word, from the run's first letter to its last. Returns the words.
    `index`: _first_index(first), when the caller has it already."""
    if max_shift <= 0:
        return words
    if index is None:
        index = _first_index(first)
    out: list[SttWord] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and len(k := word_key(words[j].text)) == 1 and k.isalpha():
            j += 1
        for end in range(j, i + 1, -1):  # the longest run from i first, two letters at least
            key = "".join(word_key(w.text) for w in words[i:end])
            if _nearest(index, key, words[i].start_sec, max_shift) is not None:
                run = words[i:end]
                conf = [w.confidence for w in run if w.confidence is not None]
                out.append(SttWord(text=key, start_sec=run[0].start_sec, end_sec=run[-1].end_sec,
                                   confidence=float(np.mean(conf)) if conf else None,
                                   speaker_id=run[0].speaker_id, raw=" " + key))
                i = end
                break
        else:
            out.append(words[i])
            i += 1
    return out


def borrow_format(words: list[SttWord], first: list[SttWord], max_shift: float,
                  index: dict[str, tuple[list[float], list[str]]] | None = None) -> int:
    """Give each of `words` (DiCoW's) the text of the `first`-pass word with the same key
    whose start is closest to its own, within `max_shift` s; the others "I" for "i" and
    their own text. In place, raw text included; returns how many borrowed.
    `index`: _first_index(first), when the caller has it already."""
    if index is None:
        index = _first_index(first)
    n = 0
    for w in words:
        best = _nearest(index, word_key(w.text), w.start_sec, max_shift) if max_shift > 0 else None
        if best is not None:
            w.text = best
            n += 1
        else:
            w.text = _I_FORMS.get(w.text, w.text)
        w.raw = " " + w.text
    return n


def capitalize_first(seg: SttSegment) -> None:
    """Upper-case the first letter of a segment that starts with an all-lower-case word."""
    if seg.words and seg.words[0].text.islower():
        w = seg.words[0]
        w.text = w.text[:1].upper() + w.text[1:]
        w.raw = " " + w.text
        seg.text = "".join(x.raw or "" for x in seg.words).strip()


# -------------------------------------------------------------------------- model


class Dicow(M.Whisper):
    """DiCoW through the Whisper wrapper: ``_encode`` runs the encoder with FDDT under the
    STNO mask set by ``transcribe_speaker``; decoding (with timestamp tokens), fallback and
    DTW word timing are the wrapper's."""

    timestamped = True
    remember_encoding = False  # the encoder's output depends on the mask as well as the audio
    # CUDA-graph decoding (Whisper's): stt.target_speaker.graph_decode, set at every load; the
    # router's stt.graph_decode does not reach this stage's model.
    graph_decode = False

    def __init__(self, processor, model, device: str, scale, shift):
        super().__init__(processor, model, device)
        self._scale, self._shift = scale, shift  # [layers + 1, 4, d]; 0: before the positions
        self._mask = None

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Dicow:
        torch = M._torch()
        from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        kw = M._pretrained_kwargs(cache_dir, offline)
        config = WhisperConfig.from_pretrained(repo, **kw)
        processor = WhisperProcessor.from_pretrained(repo, **kw)
        model = M._from_pretrained(WhisperForConditionalGeneration, repo, device, config=config,
                                   dtype=dtype, attn_implementation="eager", **kw)
        model.eval()
        scale, shift = fddt_weights(_weights_file(repo, cache_dir, offline), config.encoder_layers)
        return cls(processor, model, device, scale.to(device, dtype), shift.to(device, dtype))

    def transcribe_speaker(
        self, clip: np.ndarray, sr: int, stno: np.ndarray, *, language: str, beam_size: int,
    ) -> M.WhisperTranscript:
        """Decode the target speaker of `stno` ([4, T] at 50 frames/s from the clip's start)."""
        self._mask = self._masks([stno])
        try:
            return self.transcribe(clip, sr, language=language, beam_size=beam_size, keywords=[],
                                   word_timestamps=True)
        finally:
            self._mask = None

    def transcribe_speakers(
        self, clips: list[np.ndarray], sr: int, stnos: list[np.ndarray], *, language: str,
        beam_size: int,
    ) -> list[M.WhisperTranscript]:
        """``transcribe_speaker`` of several windows, their encoder and first decode batched
        (``Whisper.transcribe_many``)."""
        if len(clips) != len(stnos):
            raise ValueError(f"{len(clips)} clips for {len(stnos)} masks")
        self._mask = self._masks(stnos)
        try:
            return self.transcribe_many(clips, sr, language=language, beam_size=beam_size,
                                        keywords=[], word_timestamps=True)
        finally:
            self._mask = None

    def _masks(self, stnos: list[np.ndarray]):
        """[len(stnos), 1500, 4] STNO masks over the 30 s encoder frames: past a mask's end
        (the window's padding) silence."""
        torch = M._torch()
        m = np.zeros((len(stnos), _N_FRAMES, 4), dtype=np.float32)
        m[:, :, 0] = 1.0
        for i, stno in enumerate(stnos):
            n = min(_N_FRAMES, stno.shape[1])
            m[i, :n] = stno[:, :n].T
        return torch.from_numpy(m).to(self.model.device, self.model.dtype)

    def _encode_many(self, clips: list[np.ndarray], sr: int):
        torch = M._torch()
        from transformers.modeling_outputs import BaseModelOutput

        if self._mask is None:
            raise RuntimeError("Dicow decodes only through transcribe_speaker(s)")
        if self._mask.shape[0] != len(clips):
            raise RuntimeError(f"{self._mask.shape[0]} masks for {len(clips)} clips")
        feats = self._features(clips, sr)
        enc = self.model.get_encoder()
        gelu = torch.nn.functional.gelu
        x = gelu(enc.conv2(gelu(enc.conv1(feats)))).permute(0, 2, 1)
        x = self._fddt(0, x)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        for i, layer in enumerate(enc.layers):
            x = self._fddt(i + 1, x)
            out = layer(x, None)
            x = out[0] if isinstance(out, tuple) else out
        return BaseModelOutput(last_hidden_state=enc.layer_norm(x))

    def _fddt(self, k: int, x):
        m = self._mask[:, : x.shape[1]]
        return x * (m @ self._scale[k]) + m @ self._shift[k]


def _weights_file(repo: str, cache_dir: Path, offline: bool) -> Path:
    if Path(repo).is_dir():
        return Path(repo) / "model.safetensors"
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, "model.safetensors", cache_dir=str(cache_dir),
                                local_files_only=offline))


def fddt_weights(path: Path, n_layers: int):
    """(scale, shift), each [n_layers + 1, 4, d]: DiCoW's diagonal FDDT maps, row 0 the one
    before the positional embedding (``initial_fddt``), row i + 1 the one before layer i,
    classes in STNO order. ValueError when the file has none (not a DiCoW checkpoint)."""
    torch = M._torch()
    from safetensors import safe_open

    names = ["model.encoder.initial_fddt"] + [f"model.encoder.fddts.{i}" for i in range(n_layers)]
    scale, shift = [], []
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        for name in names:
            need = [f"{name}.{c}_linear.{p}" for c in _STNO for p in ("weight", "bias")]
            if not all(k in keys for k in need):
                raise ValueError(f"{path}: no {name} (not a DiCoW checkpoint)")
            scale.append(torch.stack([f.get_tensor(f"{name}.{c}_linear.weight") for c in _STNO]))
            shift.append(torch.stack([f.get_tensor(f"{name}.{c}_linear.bias") for c in _STNO]))
    return torch.stack(scale).float(), torch.stack(shift).float()


# -------------------------------------------------------------------------- stage


class SpeakerStt:
    name = "speaker_stt"
    requires = ("audio", "stt_segments", "diar_segments")
    provides = ("stt_segments",)

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], Dicow] = {}

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.stt.target_speaker
        if cfg.backend == "none" or ctx.config.stt.backend == "none" or not ctx.stt_segments:
            return
        speakers = sorted({d.speaker_id for d in ctx.diar_segments})
        if len(speakers) < cfg.min_speakers:
            return
        rate = speaker_changes_per_min(ctx.diar_segments)
        if rate < cfg.min_changes_per_min:  # speeches, not conversation: the first pass is better
            ctx.extras["target_speaker"] = (
                f"skipped: {rate:.1f} speaker changes a minute (needs {cfg.min_changes_per_min:g})")
            return
        langs = {canonical_lang(x) for x in cfg.languages}
        mine = [s for s in ctx.stt_segments if canonical_lang(s.language) in langs]
        share = _words(mine) / max(1, _words(ctx.stt_segments))
        if not mine or share < cfg.min_language_share:
            ctx.warn("TARGET_SPEAKER_SKIPPED",
                     f"speaker_stt: {share:.0%} of the transcript is in {sorted(langs)} "
                     f"(needs {cfg.min_language_share:.0%}); the first-pass transcript is kept")
            return
        language = cfg.languages[0]
        try:
            model = self._load(ctx)
        except _LOAD_ERRORS as exc:
            ctx.warn("TARGET_SPEAKER_UNAVAILABLE",
                     f"speaker_stt: {cfg.model!r} unavailable ({type(exc).__name__}: {exc}); "
                     "the first-pass transcript is kept")
            return
        try:
            segments = self._transcribe(ctx, model, speakers, language)
        finally:
            model = None
            self._models.clear()
            gc.collect()
            _empty_cuda_cache()
        others = [s for s in ctx.stt_segments if canonical_lang(s.language) not in langs]
        near = DiarIndex(ctx.diar_segments)  # the segments that may overlap each one
        untouched = [s for s in mine if not _diarized(s, near.overlapping(s.start_sec, s.end_sec))]
        ctx.stt_segments = sorted(segments + others + untouched, key=lambda s: (s.start_sec, s.end_sec))
        info = S.ModelInfo(name="dicow", model=cfg.model, dtype=M.whisper_dtype_name(ctx.device),
                           languages=[canonical_lang(language)])
        ctx.pipeline_info.stt_models = [i for i in ctx.pipeline_info.stt_models
                                        if not set(i.languages or []) <= langs] + [info]
        ctx.pipeline_info.stt = info
        for lang in langs:
            ctx.stt_model_used[lang] = _label(cfg.model)

    def _load(self, ctx: Context) -> Dicow:
        cfg = ctx.config.stt.target_speaker
        key = (cfg.model, ctx.device)
        if key not in self._models:
            self._models[key] = Dicow.load(cfg.model, device=ctx.device,
                                           cache_dir=ctx.config.models_dir / "hub",
                                           offline=ctx.config.offline)
        model = self._models[key]
        model.set_sdpa(cfg.sdpa)
        model.graph_decode = cfg.graph_decode
        model.lagged_stop = ctx.config.stt.lagged_stop
        model.loop_stop = cfg.loop_stop
        return model

    def _transcribe(self, ctx: Context, model: Dicow, speakers: list[str], language: str
                    ) -> list[SttSegment]:
        cfg = ctx.config.stt.target_speaker
        assert ctx.audio is not None, "speaker_stt requires ctx.audio"
        audio = _to_stt_rate(ctx.audio, ctx.sample_rate)
        langs = {canonical_lang(x) for x in cfg.languages}
        first = [w for s in ctx.stt_segments if canonical_lang(s.language) in langs for w in s.words]
        foreign = union_spans([(s.start_sec, s.end_sec) for s in ctx.stt_segments
                               if canonical_lang(s.language) not in langs])
        label = _label(cfg.model)
        # built once: `first` does not change across windows (it was rebuilt for each window)
        index = _first_index(first)
        d_start = np.array([d.start_sec for d in ctx.diar_segments], dtype=float)
        d_end = np.array([d.end_sec for d in ctx.diar_segments], dtype=float)
        jobs: list[_Window] = []
        for k, spk in enumerate(speakers):
            spans = [(d.start_sec, d.end_sec) for d in ctx.diar_segments if d.speaker_id == spk]
            for a, b, inside in speaker_windows(spans, audio, _STT_SR, max_sec=cfg.max_window_sec,
                                                merge_gap=cfg.merge_gap_sec, pad=cfg.pad_sec):
                # only segments near the window can mark a frame of it (1 s of margin)
                near = np.flatnonzero((d_end > a - 1.0) & (d_start < b + 1.0))
                jobs.append(_Window(k, spk, a, b, inside, near))

        def stno(job: _Window) -> np.ndarray:
            act = activity([ctx.diar_segments[i] for i in job.near], speakers, job.a,
                           round((job.b - job.a) * FPS))
            return stno_mask(act, job.k)

        results = _decode_windows(model, audio, jobs, stno, language, cfg.beam_size,
                                  cfg.batch_windows)
        out: list[SttSegment] = []
        for job, res in zip(jobs, results, strict=True):
            spk, a, b, inside = job.spk, job.a, job.b, job.inside
            if ctx.config.stt.whisper_drop_fillers:
                res = M.strip_whisper_fillers(res)
            if ctx.config.stt.spelled_numbers != "off":  # DiCoW spells them, Granite does not
                res = M.whisper_digits(res)
            words = [
                SttWord(text=w.text.strip(), start_sec=min(b, a + float(w.start)),
                        end_sec=min(b, max(a + float(w.start), a + float(w.end))),
                        confidence=float(w.probability), speaker_id=spk, raw=w.text)
                for w in res.words if w.text and w.text.strip()
            ]
            snap_to_speech(words, inside or [(a, b)])
            words = [w for w in words if not _inside(0.5 * (w.start_sec + w.end_sec), foreign)]
            if not words:
                continue
            words = join_letters(words, first, cfg.format_max_shift_sec, index)
            borrow_format(words, first, cfg.format_max_shift_sec, index)
            seg = SttSegment(start_sec=words[0].start_sec, end_sec=words[-1].end_sec,
                             text=" ".join(w.text for w in words), language=language,
                             avg_logprob=res.avg_logprob, no_speech_prob=res.no_speech_prob,
                             words=words, speaker_id=spk, model=label)
            for part in split_timed_segment(seg, words):
                part.speaker_id = spk
                capitalize_first(part)
                out.append(part)
        return out


@dataclass
class _Window:
    """One window to decode: the target speaker (index, id), the window's span, the target's
    spans inside it, and the indices of the diarized segments near it."""

    k: int
    spk: str
    a: float
    b: float
    inside: list[tuple[float, float]]
    near: np.ndarray


def _decode_windows(
    model: Dicow, audio: np.ndarray, jobs: list[_Window], stno: Callable[[_Window], np.ndarray],
    language: str, beam_size: int, batch: int,
) -> list[M.WhisperTranscript]:
    """DiCoW's transcript of every window, in the order of `jobs`. With `batch` above 1 the
    windows are decoded `batch` at a time, longest first (windows of a length decode for
    about as many steps, and a batch decodes until its longest text ends); a batch the GPU
    has no memory for is split in halves. Masks and clips are made per batch; the next
    batch's log-mel features are made on a worker thread while this one decodes (the same
    features, taken by the next batch's encoder: ``Whisper._features_ahead``), and those
    not taken are dropped at the end."""
    if batch <= 1:
        return [model.transcribe_speaker(_clip(audio, j.a, j.b), _STT_SR, stno(j),
                                         language=language, beam_size=beam_size) for j in jobs]
    order = sorted(range(len(jobs)), key=lambda i: jobs[i].b - jobs[i].a, reverse=True)
    results: list[M.WhisperTranscript | None] = [None] * len(jobs)
    ahead = getattr(model, "_features_ahead", None)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        nxt = order[s + batch : s + 2 * batch]
        if ahead is not None and nxt:  # kept beside this batch's, which it has not taken yet
            ahead([_clip(audio, jobs[i].a, jobs[i].b) for i in nxt], _STT_SR, thread=True,
                  keep=True)
        got = _decode_batch(model, audio, [jobs[i] for i in idx], stno, language, beam_size)
        for i, res in zip(idx, got, strict=True):
            results[i] = res
    if ahead is not None and hasattr(model, "forget_encoding"):
        model.forget_encoding()  # features made ahead and not taken (a batch split in halves)
    return results  # type: ignore[return-value]  # every slot filled


def _decode_batch(
    model: Dicow, audio: np.ndarray, jobs: list[_Window], stno: Callable[[_Window], np.ndarray],
    language: str, beam_size: int,
) -> list[M.WhisperTranscript]:
    alone = False
    try:
        return model.transcribe_speakers([_clip(audio, j.a, j.b) for j in jobs], _STT_SR,
                                         [stno(j) for j in jobs], language=language,
                                         beam_size=beam_size)
    except Exception as exc:  # CUDA's out-of-memory and generate's batch cut are handled
        alone = len(jobs) > 1 and M.whisper_batch_cut(exc)
        if not alone and (type(exc).__name__ != "OutOfMemoryError" or len(jobs) == 1):
            raise
    # out of the except block: its traceback, which holds the batch's tensors, is gone
    if alone:
        # a window decoded again from its last timestamp beside a finished one (generate
        # cannot drop that one from a batch given encoder outputs): each window alone, as
        # before the windows were batched
        return [res for j in jobs
                for res in _decode_batch(model, audio, [j], stno, language, beam_size)]
    _empty_cuda_cache()
    h = len(jobs) // 2
    return (_decode_batch(model, audio, jobs[:h], stno, language, beam_size)
            + _decode_batch(model, audio, jobs[h:], stno, language, beam_size))


def _label(model: str) -> str:
    return "dicow:" + model


def _words(segs: list[SttSegment]) -> int:
    return sum(len(s.words) or len(s.text.split()) for s in segs)


def _diarized(seg: SttSegment, diar: list[DiarSegment]) -> bool:
    return any(d.start_sec < seg.end_sec and seg.start_sec < d.end_sec for d in diar)


def _inside(t: float, spans: list[tuple[float, float]]) -> bool:
    i = bisect.bisect_right([s for s, _e in spans], t) - 1
    return i >= 0 and t < spans[i][1]
