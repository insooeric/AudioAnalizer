"""Speech-to-text with word timestamps over every speech region, routed per piece of speech.

Coverage, routing and language are separate decisions:

- Coverage: ``ctx.speech_regions`` are merged into chunks of at most ``stt.max_chunk_sec``
  (the silences between them included), cut only at region boundaries; a region longer
  than that is cut at its quietest points. Every chunk is transcribed; a chunk that cannot
  be is reported with its times (STT_UNTRANSCRIBED).
- Routing: each piece of speech (a region, or part of a long one) is scored by the
  language-ID posteriors of the windows over it (``ctx.language_windows``, overlap-weighted,
  no smoothing; pooled by ``stt.window_pooling``: their mean, or their normalised geometric
  mean, which damps a language only one window gives). With ``stt.file_language_prior``
  > 0 the piece's posterior is multiplied by the whole file's mean posterior to that
  power: a language the file speaks elsewhere keeps its weight, a stray guess the file
  shows nowhere else (the classifier's Welsh on English) loses it. A chunk that only the
  catch-all Whisper takes is checked first (``stt.whisper_route_check``): Whisper's own
  language detection on it, multiplied with the classifier's posterior, routes it again. A route *takes* a piece when its languages hold at least
  ``1 - stt.max_unsupported_mass`` of that posterior; the piece goes to the first route that
  takes it. Routes, in order: ``per_language_models`` entries, then the backend's models
  (``tiered``: ``stt.tiers``, by default IBM Granite Speech -> Qwen3-ASR -> Whisper), then the
  default Whisper model, which takes anything. A piece without windows of its own (too short
  to classify) takes, in this order: the posterior of the same diarized speaker's nearest
  classified piece within ``_FILL_SAME_SPEAKER_SEC``; its language span ({span language:
  1}); the posterior of the nearest classified piece. Consecutive pieces with one
  route form a chunk, so the router leaves a model at every switch and returns at the next:
  en -> ko -> en runs Granite -> Qwen3-ASR -> Granite. Nothing is sticky.
- When no piece of the file has language evidence (language ID did not run) and some route
  is restricted to some languages, Whisper's language detection scores each chunk first.
- Execution: chunks run grouped by route, in route order, with one model loaded at a time
  (``stt.unload_between_tiers``: 8 GB of VRAM holds one). A route whose model cannot be
  loaded passes its chunks to the next route that takes them (BACKEND_FALLBACK); when none
  is left they are untranscribed. Output order is by time, whatever ran first.
- Language: a chunk's language is the one language ID trusts for it (exactly one language
  of ``ctx.language.segments`` overlaps it and covers at least half of it), else None. It is
  passed to the model only by routes with ``force_language`` (Whisper by default);
  Granite and Qwen3-ASR detect the language themselves, which keeps Korean-with-English
  speech intact. For forcing routes a chunk never spans a language switch LID found. A
  language Whisper has no token for (VoxLingua107's sco, ceb, war ...) is detected, not
  forced; one Whisper rejects anyway is retried with detection (STT_LANGUAGE_REJECTED).
  Before a language is forced on Whisper, Whisper's own detection on the chunk must give it
  at least ``stt.min_forced_language_prob``; else the chunk is decoded in the detected
  language (STT_LANGUAGE_OVERRIDDEN): a wrongly forced language makes Whisper translate.
  When the chunk's posterior (or Whisper's own detection on it) gives a second language
  at least ``stt.rescore_language_mass``, Whisper decodes it in that language too and the more probable decoding (mean token
  log-probability) is kept: both detectors can hear Welsh-accented English as Welsh, and
  the English decoding of English is more probable than its Welsh translation.

Backends (``stt_models``, all on Hugging Face transformers, weights from the HF cache
``models_dir/hub``, local files only when ``config.offline``: nothing is downloaded at
runtime):

- ``whisper``: ``stt_models.Whisper`` (WhisperForConditionalGeneration, float16 on CUDA,
  float32 elsewhere). One call per chunk (<= 30 s, one Whisper window): beam search with
  openai-whisper's temperature fallback, keywords as a prompt, word timings from the
  cross-attention of the alignment heads (DTW) with per-word probabilities, avg_logprob
  and no_speech_prob per chunk. DTW starts a word after a pause inside the silence before
  it, so each word is pulled into the VAD speech it overlaps most (``snap_to_speech``).
  In a language the forced aligner covers, the chunk's text is retimed by the aligner
  (``stt.align_whisper``: DTW starts run ~0.1 s early even inside speech), each word
  keeping Whisper's probability (``carry_confidence``); the DTW words are kept when the
  aligner is missing or fails. The chunk's text is split into segments at sentence ends
  and long gaps, like the speech-LLM text below.
- ``granite`` / ``qwen3-asr``: speech-LLM ASR returning text, the language (Qwen3-ASR) and
  token scores; words are timed afterwards by the forced aligner (``stt.aligner``),
  without per-word confidence. An alignment that raises (CUDA out of memory on a small
  GPU) is retried once, then by a CPU copy of the aligner. Text the aligner still cannot
  time keeps ``words=[]`` (STT_NO_WORD_TIMINGS, naming what it raised).
- ``none``: no transcript (acoustic tier only), STT_SKIPPED warning.

A chunk whose model fails on it (CUDA out of memory, a model error) or whose output looks
like a decoding loop (``stt_models.transcript_problem``: text that repeats itself, or a
speech LLM running into ``llm_max_new_tokens``) goes to its next route with warning
BACKEND_FALLBACK; after the last one it is left untranscribed (STT_UNTRANSCRIBED).

When no model can be loaded, the transcript tier is skipped (STT_SKIPPED). When language ID
deferred to us (``ctx.extras["language_from_stt"]``), ``ctx.language`` is built from
Whisper's detection on every chunk it detected. Heavy imports are lazy; loaded models are
cached on the stage instance unless unloaded between routes.
"""

from __future__ import annotations

import bisect
import gc
import sys
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from audioanalizer.config import SttConfig, SttTier
from audioanalizer.pipeline.base import (
    Context,
    DiarSegment,
    LanguageWindow,
    SpeechRegion,
    SttSegment,
    SttWord,
    union_spans,
)
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import (
    Observation,
    build_language_info,
    canonical_lang,
    undetermined_language,
)
from audioanalizer.schema import output as S
from audioanalizer.text.tokenize import sentence_ends

_STT_SR = 16000  # every backend takes 16 kHz mono
# What loading a model raises when the install or its weights are missing or broken:
# ImportError (package missing), OSError (files missing or partial: huggingface_hub's
# LocalEntryNotFoundError and GatedRepoError are OSErrors), RuntimeError (torch: a corrupt
# checkpoint, CUDA out of memory), ValueError (transformers: an unknown model type; a
# Whisper without language tokens). Only loading runs under this catch, never decoding.
_LOAD_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
# A chunk is forced to a language only when that language's LID spans cover this share of it.
_MIN_LANGUAGE_COVER = 0.5
# A region longer than stt.max_chunk_sec is cut at the centre of its quietest frame this long.
_QUIET_FRAME_SEC = 0.02
# An unclassified piece takes the posterior of the same speaker's nearest classified piece
# when that lies within this many seconds; else that of the nearest classified piece.
_FILL_SAME_SPEAKER_SEC = 60.0
# Geometric window pooling: a language a window does not list (LanguageWindow drops
# entries under 0.001) counts as this there.
_POOL_FLOOR = 1e-4
# Whisper language-detection probabilities below this are dropped from a chunk's posterior.
_DETECTION_FLOOR = 1e-3

# Whisper's language tokens (generation_config.lang_to_id of openai/whisper-large-v3).
_WHISPER_LANGS = frozenset({
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn",
    "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si",
    "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl",
    "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh", "yue",
})
# Canonical codes whose Whisper token differs (Whisper still calls Javanese "jw").
_CANONICAL_TO_WHISPER = {"jv": "jw"}
# Route kind -> backend name (config `SttBackendName`, warnings, pipeline_info ModelInfo).
_BACKEND = {"whisper": "whisper", "granite": "granite", "qwen": "qwen3-asr"}


# ---------------------------------------------------------------------- routes


@dataclass(frozen=True)
class Route:
    """One model the router can send a chunk to."""

    kind: str  # "whisper" | "granite" | "qwen"
    model: str
    languages: frozenset[str] | None = None  # canonical codes; None: any language
    force_language: bool = True

    @property
    def label(self) -> str:
        """How the model is named in the output (segment ``stt_model``, language support):
        "granite:<repo>", "qwen3-asr:<repo>", or the Whisper repo id / folder as it is."""
        prefix = {"granite": "granite:", "qwen": "qwen3-asr:"}
        return prefix.get(self.kind, "") + self.model

    def takes(self, posterior: dict[str, float] | None, max_unsupported: float) -> bool:
        """Whether a chunk with this language posterior may go here: at most
        `max_unsupported` of the posterior lies outside the route's languages (posterior
        mass that was dropped or never computed counts as outside)."""
        if self.languages is None:
            return True
        if posterior is None:
            return False
        inside = sum(p for lang, p in posterior.items() if lang in self.languages)
        return inside >= 1.0 - max_unsupported - 1e-9


def resolve_routes(cfg: SttConfig) -> list[Route]:
    """Every route for `cfg`, best first; the default Whisper model is always last."""
    routes = [
        Route("whisper", model_id, frozenset({canonical_lang(lang)}))
        for lang, model_id in cfg.per_language_models.items()
    ]
    if cfg.backend == "tiered":
        routes.extend(_tier_route(t, cfg) for t in cfg.tiers)
    routes.append(Route("whisper", cfg.model))
    unique: list[Route] = []
    for r in routes:
        if r not in unique:
            unique.append(r)
    return unique


def _tier_route(tier: SttTier, cfg: SttConfig) -> Route:
    langs = frozenset(canonical_lang(c) for c in tier.languages) if tier.languages else None
    if tier.backend == "granite":
        return Route(
            "granite",
            tier.model or cfg.granite_model,
            langs or M.GRANITE_SPEECH_LANGUAGES,
            bool(tier.force_language),
        )
    if tier.backend == "qwen3-asr":
        return Route(
            "qwen",
            tier.model or cfg.qwen_asr_model,
            langs or M.QWEN3_ASR_LANGUAGES,
            bool(tier.force_language),
        )
    return Route("whisper", tier.model or cfg.model, langs, tier.force_language is not False)


# ---------------------------------------------------------------------- chunks


@dataclass
class Chunk:
    """Audio sent to the STT in one call: consecutive speech pieces (VAD regions or parts
    of a long one) and the silences between them, all going to one route."""

    start_sec: float
    end_sec: float
    language: str | None  # canonical code LID trusts for the chunk; None: the STT detects it
    pieces: list[tuple[float, float]] = field(default_factory=list)
    route: Route | None = None
    # overlap-weighted language posterior of its pieces (own or inherited); None: no evidence
    posterior: dict[str, float] | None = None
    # Whisper's own language detection on it, when the route check ran one
    heard: dict[str, float] | None = None
    _post_sec: float = 0.0  # seconds of evidence behind `posterior`

    def add_evidence(self, posterior: dict[str, float] | None, sec: float) -> None:
        if posterior is None or sec <= 0:
            return
        total = self._post_sec + sec
        merged = {k: v * self._post_sec / total for k, v in (self.posterior or {}).items()}
        for k, v in posterior.items():
            merged[k] = merged.get(k, 0.0) + v * sec / total
        self.posterior, self._post_sec = merged, total


@dataclass
class _Piece:
    start_sec: float
    end_sec: float
    language: str | None  # span language
    posterior: dict[str, float] | None  # from its own windows; else filled in
    own_evidence: bool  # posterior from its own windows
    speaker: str | None
    route: Route | None = None


@dataclass
class _Job:
    chunk: Chunk
    candidates: list[Route]  # routes that take the chunk, best first


_DETECTION_MIN_COVERAGE = 0.5  # share of the speech Whisper's detections must cover


class SuspectTranscript(Exception):
    """A model's output for a chunk looks like a decoding loop, not speech: the chunk goes
    to its next route like a chunk the model failed on."""


@dataclass
class _Pass:
    """Bookkeeping of one Stt call (not cached across files: each run warns afresh)."""

    load_errors: dict[Route, str] = field(default_factory=dict)
    detections: list[Observation] = field(default_factory=list)  # Whisper detection per piece
    detector: str | None = None  # model whose language detection filled `detections`
    detected: set[int] = field(default_factory=set)  # id() of the chunks in `detections`
    untranscribed: list[tuple[Chunk, str]] = field(default_factory=list)
    used: dict[Route, dict[str, float]] = field(default_factory=dict)  # lang -> seconds
    # chunk text for the forced aligner: speech-LLM text (no words) and Whisper text in the
    # aligner's languages (its DTW words kept as the fallback)
    untimed: list[SttSegment] = field(default_factory=list)
    # chunks Whisper's language detection moved off the catch-all route: (start, end, route)
    rerouted: list[tuple[float, float, str]] = field(default_factory=list)


class Stt:
    name = "stt"
    requires = ("audio", "speech_regions", "language")
    provides = ("stt_segments", "language")  # fills ctx.language when LID deferred to Whisper

    def __init__(self) -> None:
        self._models: dict[tuple[str, ...], object] = {}

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.stt
        if cfg.backend == "none":
            ctx.stt_segments = []
            ctx.pipeline_info.stt = None
            ctx.warn("STT_SKIPPED", "stt backend none: transcript tier unavailable")
            return

        assert ctx.audio is not None, "stt requires ctx.audio"
        audio = _to_stt_rate(ctx.audio, ctx.sample_rate)
        spans = ctx.language.segments if ctx.language is not None else []
        routes = resolve_routes(cfg)
        chunks = plan_chunks(
            ctx.speech_regions, spans, audio, _STT_SR, cfg.max_chunk_sec,
            windows=ctx.language_windows, routes=routes,
            max_unsupported_mass=cfg.max_unsupported_mass, diar=ctx.diar_segments,
            pooling=cfg.window_pooling, file_prior=cfg.file_language_prior,
        )

        state = _Pass()
        if any(r.languages is not None for r in routes):
            unknown = [c for c in chunks if c.posterior is None]
            check = [c for c in chunks if c.posterior is not None and _catch_all(c, routes)
                     ] if cfg.whisper_route_check and cfg.backend == "tiered" else []
            self._detect_unknown(ctx, cfg, unknown, audio, routes, state, check=check)
        segments = self._run_routes(ctx, cfg, chunks, routes, audio, state)
        segments.extend(self._align_untimed(ctx, cfg, audio, state))
        segments.sort(key=lambda s: (s.start_sec, s.end_sec))
        ctx.stt_segments = segments

        self._report_models(ctx, state)
        self._report_coverage(ctx, chunks, state)
        if ctx.extras.get("language_from_stt") or ctx.language is None:
            self._fill_language(ctx, state)

    # ---------------------------------------------------------------- routing

    def _run_routes(
        self, ctx: Context, cfg: SttConfig, chunks: list[Chunk], routes: list[Route],
        audio: np.ndarray, state: _Pass,
    ) -> list[SttSegment]:
        """Every chunk through its best route that loads, one route's model at a time."""
        queue: dict[Route, list[_Job]] = {}
        for chunk in chunks:
            cands = candidate_routes(chunk, routes, cfg.max_unsupported_mass)
            queue.setdefault(cands[0], []).append(_Job(chunk, cands))

        segments: list[SttSegment] = []
        for route in routes:
            batch = queue.pop(route, [])
            if not batch:
                continue
            model = self._model(ctx, cfg, route, state)
            if model is None:
                for job in batch:
                    self._pass_on(job, route, queue, state)
                continue
            for job in batch:
                try:
                    segs = self._transcribe(ctx, cfg, route, model, job.chunk, audio, state)
                except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model bug: one chunk
                    _empty_cuda_cache()
                    why = str(exc) if isinstance(exc, SuspectTranscript) else (
                        f"{type(exc).__name__}: {exc}")
                    reason = f"{route.label}: {why}"
                    nxt = self._pass_on(job, route, queue, state, reason)
                    ctx.warn(
                        "BACKEND_FALLBACK",
                        f"stt: {reason}; "
                        + (f"chunk passed to {nxt.label}" if nxt else "chunk left untranscribed"),
                        job.chunk.start_sec, job.chunk.end_sec,
                    )
                    continue
                segments.extend(segs)
            model = None  # the last reference to it: _release must be able to free it
            if cfg.unload_between_tiers:
                self._release(route)
        return segments

    @staticmethod
    def _pass_on(
        job: _Job, failed: Route, queue: dict[Route, list[_Job]], state: _Pass,
        reason: str | None = None,
    ) -> Route | None:
        """Hand a chunk its route could not load or decode to its next candidate (a later
        route that loads), or record it untranscribed; the route it went to, if any."""
        rest = job.candidates[job.candidates.index(failed) + 1 :]
        nxt = next((r for r in rest if r not in state.load_errors), None)
        if nxt is not None:
            queue.setdefault(nxt, []).append(job)
            return nxt
        reasons = [state.load_errors[r] for r in job.candidates if r in state.load_errors]
        state.untranscribed.append((job.chunk, "; ".join(reasons + ([reason] if reason else []))))
        return None

    def _transcribe(
        self, ctx: Context, cfg: SttConfig, route: Route, model, chunk: Chunk,
        audio: np.ndarray, state: _Pass,
    ) -> list[SttSegment]:
        """The chunk's timed segments (speech-LLM text and Whisper text to retime are
        queued in `state.untimed` instead). Raises what the model raises."""
        clip = _clip(audio, chunk.start_sec, chunk.end_sec)
        if route.kind == "whisper":
            segs = self._whisper_chunk(ctx, model, route, clip, chunk, state)
        else:
            segs = self._llm_chunk(cfg, model, route, clip, chunk)
        out: list[SttSegment] = []
        for seg in segs:
            seg.model = route.label
            used = state.used.setdefault(route, {})
            used[seg.language] = used.get(seg.language, 0.0) + (seg.end_sec - seg.start_sec)
            if route.kind != "whisper" or _retime_whisper(cfg, seg):
                state.untimed.append(seg)  # timed by the aligner after every route ran
            else:
                out.extend(split_timed_segment(seg, seg.words) or [seg])
        return out

    def _model(self, ctx: Context, cfg: SttConfig, route: Route, state: _Pass):
        """The loaded model, or None when it cannot be loaded (warned once per call)."""
        if route in state.load_errors:
            return None
        try:
            return self._load(ctx, route)
        except _LOAD_ERRORS as exc:
            reason = f"{type(exc).__name__}: {exc}"
        state.load_errors[route] = f"{_BACKEND[route.kind]} {route.model!r} unavailable ({reason})"
        if route != Route("whisper", cfg.model):  # the last resort has no fallback to announce
            ctx.warn(
                "BACKEND_FALLBACK",
                f"stt: {state.load_errors[route]}; its speech goes to the next model that "
                f"covers its language (last resort whisper {cfg.model!r})",
            )
        return None

    def _load(self, ctx: Context, route: Route):
        key = (route.kind, route.model, ctx.device)
        if key not in self._models:
            loader = {"whisper": M.Whisper, "granite": M.GraniteSpeech, "qwen": M.QwenAsr}
            self._models[key] = loader[route.kind].load(
                route.model, device=ctx.device, cache_dir=ctx.config.models_dir / "hub",
                offline=ctx.config.offline,
            )
        return self._models[key]

    def _release(self, route: Route) -> None:
        """Drop a route's loaded model (and free CUDA memory) before the next one loads."""
        keys = [k for k in self._models if k[:2] == (route.kind, route.model)]
        if not keys:
            return
        for k in keys:
            del self._models[k]
        gc.collect()
        _empty_cuda_cache()

    # ----------------------------------------------------- language detection

    def _detect_unknown(
        self, ctx: Context, cfg: SttConfig, chunks: list[Chunk], audio: np.ndarray,
        routes: list[Route], state: _Pass, *, check: list[Chunk] | tuple[()] = (),
    ) -> None:
        """Score chunks without language evidence by Whisper's language detection (the
        probability of every language token), so they reach the route for their language.

        `check`: chunks with language-ID evidence that only the catch-all Whisper route
        takes. Their posterior becomes the normalised product of the classifier's and
        Whisper's detection (two independent opinions), which routes them again: English the
        classifier took for Welsh reaches the English tier, Swahili both hear stays."""
        if not chunks and not check:
            return
        whisper_route = Route("whisper", cfg.model)
        model = self._model(ctx, cfg, whisper_route, state)
        if model is None:
            return
        for chunk in chunks:
            clip = _clip(audio, chunk.start_sec, chunk.end_sec)
            try:
                lang, prob, probs = model.detect_language(clip, _STT_SR)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: no detection for it
                _empty_cuda_cache()
                continue
            posterior: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                if float(p) >= _DETECTION_FLOOR:
                    c = canonical_lang(str(code))
                    posterior[c] = posterior.get(c, 0.0) + float(p)
            chunk.add_evidence(posterior, chunk.end_sec - chunk.start_sec)
            chunk.route = next(r for r in routes if r.takes(posterior, cfg.max_unsupported_mass))
            top = canonical_lang(str(lang))
            state.detections.extend((s, e, top, float(prob)) for s, e in chunk.pieces)
            state.detected.add(id(chunk))
            state.detector = state.detector or cfg.model
            if float(prob) >= ctx.config.language_id.min_confidence and chunk.language is None:
                chunk.language = top  # Whisper need not detect it a second time
        for chunk in check:
            clip = _clip(audio, chunk.start_sec, chunk.end_sec)
            try:
                lang, prob, probs = model.detect_language(clip, _STT_SR)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: the route stands
                _empty_cuda_cache()
                continue
            heard: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                c = canonical_lang(str(code))
                heard[c] = heard.get(c, 0.0) + float(p)
            assert chunk.posterior is not None
            chunk.heard = heard
            chunk.posterior = combine_opinions(chunk.posterior, heard)
            route = next(r for r in routes if r.takes(chunk.posterior, cfg.max_unsupported_mass))
            if route != chunk.route:
                state.rerouted.append((chunk.start_sec, chunk.end_sec, route.label))
                chunk.route = route
        model = None  # the last reference to it: _release must be able to free it
        if cfg.unload_between_tiers:  # reloaded later only if a chunk is routed to Whisper
            self._release(whisper_route)

    # ------------------------------------------------------------------ whisper

    def _whisper_chunk(
        self, ctx: Context, model, route: Route, clip: np.ndarray, chunk: Chunk, state: _Pass
    ) -> list[SttSegment]:
        cfg = ctx.config.stt
        language = whisper_language(chunk.language) if route.force_language else None
        overridden = False
        if language is not None and cfg.min_forced_language_prob > 0:
            veto = forced_language_veto(model, clip, language, cfg.min_forced_language_prob)
            if veto is not None:
                top, p_top, p_forced = veto
                ctx.warn(
                    "STT_LANGUAGE_OVERRIDDEN",
                    f"stt: language ID gave {language!r} but {route.model!r} detects {top!r} "
                    f"({p_top:.2f}; {language!r} {p_forced:.3f}); decoded as {top!r}",
                    chunk.start_sec, chunk.end_sec,
                )
                language, overridden = top, True
        try:
            out = _whisper_decode(model, clip, language, cfg)
        except ValueError as exc:
            if language is None:
                raise
            ctx.warn(
                "STT_LANGUAGE_REJECTED",
                f"stt: {route.model!r} rejected language {language!r} ({exc}); detected instead",
                chunk.start_sec, chunk.end_sec,
            )
            language = None
            out = _whisper_decode(model, clip, None, cfg)
        decoded = language or (str(out.language) if out.language else None)
        # the second language of the combined posterior, else of Whisper's own detection:
        # the product of two detectors that both lean Welsh can leave English under 3 %
        # where Whisper alone still gives it 24 %
        alt = (alternative_language(chunk.posterior, decoded, cfg.rescore_language_mass)
               or alternative_language(chunk.heard, decoded, cfg.rescore_language_mass))
        if alt is not None and out.avg_logprob is not None:
            try:
                other = _whisper_decode(model, clip, alt, cfg)
            except ValueError:  # no token for it after all: the first decoding stands
                other = None
            if (other is not None and other.text.strip() and other.avg_logprob is not None
                    and other.avg_logprob > out.avg_logprob):
                ctx.warn(
                    "STT_LANGUAGE_OVERRIDDEN",
                    f"stt: {route.model!r} decoded the chunk as {decoded!r} and as {alt!r}; "
                    f"kept {alt!r} (mean log-probability {other.avg_logprob:.2f} against "
                    f"{out.avg_logprob:.2f})",
                    chunk.start_sec, chunk.end_sec,
                )
                out, language, overridden = other, alt, True

        seg_lang = chunk.language or "und"
        if overridden and out.language:
            seg_lang = canonical_lang(str(out.language))
        if language is None and out.language:
            seg_lang = canonical_lang(str(out.language))
            prob = out.language_probability
            if prob is not None and id(chunk) not in state.detected:  # once per chunk
                state.detections.extend((s, e, seg_lang, float(prob)) for s, e in chunk.pieces)
                state.detector = state.detector or route.model
        problem = M.transcript_problem(out.text)  # still a loop at every temperature
        if problem:
            raise SuspectTranscript(problem)
        return _whisper_segments(out, chunk, seg_lang)

    # ------------------------------------------------------------ speech LLMs

    @staticmethod
    def _llm_chunk(
        cfg: SttConfig, model, route: Route, clip: np.ndarray, chunk: Chunk
    ) -> list[SttSegment]:
        """One untimed SttSegment per chunk from Granite / Qwen3-ASR (timed later)."""
        forced = chunk.language if route.force_language else None
        out = model.transcribe(
            clip, _STT_SR, language=forced, keywords=cfg.keywords,
            max_new_tokens=cfg.llm_max_new_tokens,
        )
        text = out.text.strip()
        if not text:
            return []
        problem = M.transcript_problem(text, out.n_tokens, cfg.llm_max_new_tokens)
        if problem:
            raise SuspectTranscript(problem)
        lang = canonical_lang(out.language) if out.language else None
        return [
            SttSegment(
                start_sec=chunk.start_sec,
                end_sec=chunk.end_sec,
                text=text,
                language=lang or chunk.language or _top_language(chunk.posterior) or "und",
                avg_logprob=out.avg_logprob,
                no_speech_prob=None,
                words=[],
            )
        ]

    def _align_untimed(
        self, ctx: Context, cfg: SttConfig, audio: np.ndarray, state: _Pass
    ) -> list[SttSegment]:
        """Word timings by forced alignment for the speech-LLM segments and the Whisper
        chunks queued for retiming, each then split at sentence ends and long gaps. Whisper
        text the aligner cannot time keeps its DTW words; other unaligned text stays whole."""
        if not state.untimed:
            return []
        aligner, reason = None, "stt.aligner is none"
        if cfg.aligner != "none":
            try:
                key = ("aligner", cfg.aligner_model, ctx.device)
                if key not in self._models:
                    self._models[key] = M.QwenAligner.load(
                        cfg.aligner_model, device=ctx.device,
                        cache_dir=ctx.config.models_dir / "hub", offline=ctx.config.offline,
                    )
                aligner = self._models[key]
            except _LOAD_ERRORS as exc:
                reason = f"aligner {cfg.aligner_model!r} unavailable ({type(exc).__name__}: {exc})"
        out: list[SttSegment] = []
        untimed: list[SttSegment] = []
        failed: dict[str, int] = {}  # what the aligner raised -> segments it left untimed
        for seg in state.untimed:
            timed = None
            if aligner is not None and seg.language in M.ALIGNER_LANGUAGES:
                # NFC: the Japanese word splitter normalises, and its words are looked up in
                # the text to cut the raw tokens
                text = unicodedata.normalize("NFC", seg.text)
                clip = _clip(audio, seg.start_sec, seg.end_sec)
                spans = self._align_one(ctx, cfg, aligner, clip, text, seg.language, failed)
                words = M.words_from_alignment(text, spans, seg.start_sec) if spans else []
                if words:
                    carry_confidence(seg.words, words)
                    seg.text = text
                    timed = split_timed_segment(seg, words)
            if timed:
                out.extend(timed)
            elif seg.words:  # Whisper text: its own DTW timings
                out.extend(split_timed_segment(seg, seg.words))
            else:
                out.append(seg)
                untimed.append(seg)
        loaded, aligner = aligner is not None, None  # drop the last reference before unloading
        if cfg.unload_between_tiers:
            for k in [k for k in self._models if k[0] == "aligner"]:
                del self._models[k]
            gc.collect()
            _empty_cuda_cache()
        if untimed:
            langs = sorted({s.language for s in untimed})
            why = reason if not loaded else (
                f"aligner {cfg.aligner_model!r} does not cover or could not align them"
            )
            if failed:
                why += "; it raised " + ", ".join(f"{k} on {n}" for k, n in sorted(failed.items()))
            ctx.warn(
                "STT_NO_WORD_TIMINGS",
                f"stt: {len(untimed)} segment(s) in {', '.join(langs)} have no word timings "
                f"({why}); word-based delivery metrics skip them",
            )
        return out

    def _align_one(
        self, ctx: Context, cfg: SttConfig, aligner, clip: np.ndarray, text: str,
        language: str, failed: dict[str, int],
    ) -> list[dict] | None:
        """The aligner's word items for one segment. A failure (on a 6 GB GPU mostly CUDA
        running out of memory next to the ASR models' leftovers) is retried after emptying
        the CUDA cache, then, on a GPU, by a copy of the aligner on the CPU (loaded on first
        need, about 10 s per 30 s chunk). None, counted in `failed`, if all of them fail."""
        tries = [aligner, aligner]
        if str(ctx.device).startswith("cuda"):
            tries.append(None)  # the CPU copy
        error = "load error"
        for model in tries:
            if model is None:
                key = ("aligner", cfg.aligner_model, "cpu")
                try:
                    if key not in self._models:
                        self._models[key] = M.QwenAligner.load(
                            cfg.aligner_model, device="cpu",
                            cache_dir=ctx.config.models_dir / "hub", offline=ctx.config.offline,
                        )
                except _LOAD_ERRORS:
                    break
                model = self._models[key]
            try:
                return model.align(clip, _STT_SR, text, language)
            except Exception as exc:  # noqa: BLE001 - CUDA OOM, odd text: next try
                error = type(exc).__name__
                _empty_cuda_cache()
        failed[error] = failed.get(error, 0) + 1
        return None

    # -------------------------------------------------------------- reporting

    @staticmethod
    def _report_models(ctx: Context, state: _Pass) -> None:
        """pipeline_info.stt (the model with the most speech), .stt_models (all, with
        their languages) and, per language, the model that transcribed most of it."""
        if not state.used:
            return
        infos = []
        for route, by_lang in state.used.items():
            info = _model_info(ctx.device, route)
            info.languages = sorted(by_lang)
            infos.append((sum(by_lang.values()), info))
        ctx.pipeline_info.stt_models = [i for _sec, i in infos]
        ctx.pipeline_info.stt = max(infos, key=lambda t: t[0])[1]
        best: dict[str, tuple[float, str]] = {}
        for route, by_lang in state.used.items():
            for lang, sec in by_lang.items():
                if lang not in best or sec > best[lang][0]:
                    best[lang] = (sec, route.label)
        ctx.stt_model_used = {lang: label for lang, (_s, label) in best.items()}

    @staticmethod
    def _report_coverage(ctx: Context, chunks: list[Chunk], state: _Pass) -> None:
        if chunks and len(state.untranscribed) == len(chunks):
            reasons = sorted({reason for _c, reason in state.untranscribed})
            ctx.stt_segments = []
            ctx.pipeline_info.stt = None
            ctx.pipeline_info.stt_models = []
            ctx.warn(
                "STT_SKIPPED",
                f"stt: no speech could be transcribed ({'; '.join(reasons)}); "
                "transcript tier unavailable",
            )
            return
        for chunk, reason in state.untranscribed:
            ctx.warn(
                "STT_UNTRANSCRIBED",
                f"stt: speech {chunk.start_sec:.2f}-{chunk.end_sec:.2f}s not transcribed "
                f"({reason})",
                chunk.start_sec, chunk.end_sec,
            )
        if not ctx.stt_segments:
            what = "no speech regions to transcribe" if not chunks else "no segments produced"
            ctx.warn("STT_EMPTY", f"stt: {what}")

    @staticmethod
    def _fill_language(ctx: Context, state: _Pass) -> None:
        """language_id deferred to us: LanguageInfo from Whisper's per-chunk detection.
        When language ID did classify the file (no window trusted, but a best guess) and
        Whisper detected only a few chunks (the rest went to Granite / Qwen3-ASR, so the
        detections may be a music intro or a fallback), the best guess stands unless the
        detections cover at least _DETECTION_MIN_COVERAGE of the speech."""
        if not state.detections:
            if ctx.language is None:
                ctx.language = undetermined_language()
            return
        guess = ctx.language is not None and ctx.language.primary != "und"
        speech = sum(r.end_sec - r.start_sec for r in ctx.speech_regions)
        detected = sum(e - s for s, e, _lang, _p in state.detections)
        if guess and speech > 0 and detected < _DETECTION_MIN_COVERAGE * speech:
            return
        lid = ctx.config.language_id
        ctx.language = build_language_info(
            state.detections, min_confidence=lid.min_confidence, min_dwell_sec=lid.min_dwell_sec
        )
        ctx.pipeline_info.language_id = S.ModelInfo(
            name="whisper-language-detection", model=state.detector
        )


# ---------------------------------------------------------------- chunk planning


def plan_chunks(
    regions: list[SpeechRegion],
    spans: list[S.LanguageSpan],
    audio: np.ndarray,
    sr: int,
    max_chunk_sec: float,
    *,
    windows: list[LanguageWindow] | tuple[()] = (),
    routes: list[Route] | None = None,
    max_unsupported_mass: float = 0.2,
    diar: list[DiarSegment] | tuple[()] = (),
    pooling: str = "mean",
    file_prior: float = 0.0,
) -> list[Chunk]:
    """Every speech region, in chunks of at most `max_chunk_sec`, each for one route.

    Regions (merged where they overlap, clipped to the audio) longer than `max_chunk_sec`
    are cut into pieces (``split_long_region``). Each piece gets a language posterior and
    the first route that takes it (module docstring). Consecutive pieces are merged
    greedily while the chunk stays within `max_chunk_sec`, they share the route, and their
    span languages agree: equal for a route that forces the language, else either unknown.
    Without `routes` every piece goes to one Whisper route (chunks split at language spans).
    """
    duration = len(audio) / sr
    merged = union_spans(
        [(max(0.0, r.start_sec), min(duration, r.end_sec)) for r in regions]
    )
    routes = routes or [Route("whisper", "")]
    ends = [w.end_sec for w in windows]
    prior = file_posterior(windows) if file_prior > 0 else None
    pieces: list[_Piece] = []
    for start, end in merged:
        for ps, pe in split_long_region(start, end, audio, sr, max_chunk_sec):
            lang = span_language(ps, pe, spans)
            post = piece_posterior(ps, pe, windows, ends, pooling=pooling)
            if post is not None and prior:
                post = with_prior(post, prior, file_prior)
            pieces.append(_Piece(ps, pe, lang, post, post is not None, _speaker_at(ps, pe, diar)))
    _inherit_posteriors(pieces)
    for p in pieces:
        p.route = next((r for r in routes if r.takes(p.posterior, max_unsupported_mass)), None)
        if p.route is None:  # no evidence anywhere: a route that takes any language
            p.route = next((r for r in routes if r.languages is None), routes[-1])

    chunks: list[Chunk] = []
    for p in pieces:
        cur = chunks[-1] if chunks else None
        if (
            cur is not None
            and cur.route == p.route
            and p.end_sec - cur.start_sec <= max_chunk_sec
            and _languages_agree(cur, p)
        ):
            cur.end_sec = p.end_sec
            cur.pieces.append((p.start_sec, p.end_sec))
            cur.language = cur.language or p.language
        else:
            cur = Chunk(p.start_sec, p.end_sec, p.language, [(p.start_sec, p.end_sec)], p.route)
            chunks.append(cur)
        cur.add_evidence(p.posterior, p.end_sec - p.start_sec)
    return chunks


def _languages_agree(chunk: Chunk, piece: _Piece) -> bool:
    assert chunk.route is not None
    if chunk.route.force_language:
        return chunk.language == piece.language
    return chunk.language is None or piece.language is None or chunk.language == piece.language


def piece_posterior(
    start: float, end: float, windows, ends: list[float] | None = None, *,
    pooling: str = "mean",
) -> dict[str, float] | None:
    """The language posterior of [start, end) from the LID windows over it, weighted by
    overlap; None when no window overlaps it. `windows` are in time order and do not
    overlap each other.

    pooling "mean": the weighted mean of the window posteriors. "geometric": their
    weighted geometric mean, normalised (a language missing from a window counts as
    ``_POOL_FLOOR`` there): a language every window gives adds up, one that a single window
    gives is damped, so a classifier's scattered guesses (Welsh in one window, Latin in
    the next) do not add up to an "unsupported" share the way they do in a mean."""
    if not windows:
        return None
    ends = ends if ends is not None else [w.end_sec for w in windows]
    acc: dict[str, float] = {}
    total = 0.0
    for w in windows[bisect.bisect_right(ends, start) :]:
        if w.start_sec >= end:
            break
        ov = min(end, w.end_sec) - max(start, w.start_sec)
        if ov <= 0:
            continue
        total += ov
        for lang, p in w.posterior.items():
            acc[lang] = acc.get(lang, 0.0) + ov * p
    if total <= 0:
        return None
    if pooling == "geometric":
        return _geometric_pool(start, end, windows, ends, set(acc))
    return {k: v / total for k, v in acc.items()}


def _catch_all(chunk: Chunk, routes: list[Route]) -> bool:
    """Whether `chunk` is planned for the last route, the default Whisper that takes any
    language (not a per-language model or a tier chosen for its languages)."""
    return chunk.route is routes[-1] or chunk.route == routes[-1]


def combine_opinions(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """Normalised product of two language posteriors over the languages either names (a
    language one of them leaves out counts as ``_POOL_FLOOR`` there)."""
    langs = set(a) | set(b)
    raw = {k: max(a.get(k, 0.0), _POOL_FLOOR) * max(b.get(k, 0.0), _POOL_FLOOR) for k in langs}
    z = sum(raw.values())
    return {k: v / z for k, v in raw.items() if v / z >= _DETECTION_FLOOR}


def file_posterior(windows) -> dict[str, float]:
    """The time-weighted mean posterior of every LID window of the file."""
    acc: dict[str, float] = {}
    total = sum(w.end_sec - w.start_sec for w in windows)
    for w in windows:
        for lang, p in w.posterior.items():
            acc[lang] = acc.get(lang, 0.0) + (w.end_sec - w.start_sec) * p
    return {k: v / total for k, v in acc.items()} if total > 0 else {}


def with_prior(post: dict[str, float], prior: dict[str, float], power: float) -> dict[str, float]:
    """`post` times prior ** power per language, rescaled to the mass `post` had (so the
    share it leaves unknown stays unknown). A language the file shows nowhere else counts
    as having ``_POOL_FLOOR`` of it."""
    raw = {k: v * max(prior.get(k, 0.0), _POOL_FLOOR) ** power for k, v in post.items()}
    z = sum(raw.values())
    if z <= 0:
        return post
    mass = sum(post.values())
    return {k: v * mass / z for k, v in raw.items()}


def _geometric_pool(start, end, windows, ends, langs: set[str]) -> dict[str, float]:
    logp = dict.fromkeys(langs, 0.0)
    total = 0.0
    for w in windows[bisect.bisect_right(ends, start) :]:
        if w.start_sec >= end:
            break
        ov = min(end, w.end_sec) - max(start, w.start_sec)
        if ov <= 0:
            continue
        total += ov
        for lang in langs:
            logp[lang] += ov * np.log(max(w.posterior.get(lang, 0.0), _POOL_FLOOR))
    top = max(logp.values())
    raw = {lang: float(np.exp((v - top) / total)) for lang, v in logp.items()}
    z = sum(raw.values())
    return {lang: v / z for lang, v in raw.items()}


def _speaker_at(start: float, end: float, diar) -> str | None:
    """The diarized speaker holding most of [start, end), or None."""
    best, best_ov = None, 0.0
    for d in diar:
        ov = min(end, d.end_sec) - max(start, d.start_sec)
        if ov > best_ov:
            best, best_ov = d.speaker_id, ov
    return best


def _inherit_posteriors(pieces: list[_Piece]) -> None:
    """Give each piece without windows of its own, in this order: the posterior of the same
    speaker's nearest classified piece (within _FILL_SAME_SPEAKER_SEC), its span language,
    the posterior of the nearest classified piece; else leave it without evidence."""
    known = [i for i, p in enumerate(pieces) if p.own_evidence]

    def gap(i: int, j: int) -> float:
        a, b = pieces[i], pieces[j]
        return max(0.0, max(a.start_sec, b.start_sec) - min(a.end_sec, b.end_sec))

    for i, p in enumerate(pieces):
        if p.own_evidence:
            continue
        same = [
            j for j in known
            if p.speaker is not None and pieces[j].speaker == p.speaker
            and gap(i, j) <= _FILL_SAME_SPEAKER_SEC
        ]
        if same:
            p.posterior = pieces[min(same, key=lambda j: (gap(i, j), j))].posterior
        elif p.language is not None:
            p.posterior = {p.language: 1.0}
        elif known:
            p.posterior = pieces[min(known, key=lambda j: (gap(i, j), j))].posterior


def candidate_routes(chunk: Chunk, routes: list[Route], max_unsupported: float) -> list[Route]:
    """The routes that take `chunk`, its planned route first."""
    first = chunk.route if chunk.route in routes else routes[-1]
    rest = routes[routes.index(first) + 1 :]
    if chunk.posterior is None:
        return [first] + [r for r in rest if r.languages is None]
    return [first] + [r for r in rest if r.takes(chunk.posterior, max_unsupported)]


def split_long_region(
    start: float, end: float, audio: np.ndarray, sr: int, max_sec: float
) -> list[tuple[float, float]]:
    """[start, end) in pieces of at most `max_sec`: while more than `max_sec` remains, cut
    at the quietest frame between `max_sec`/2 and `max_sec` into what remains."""
    pieces: list[tuple[float, float]] = []
    cur = start
    while end - cur > max_sec:
        cut = _quietest_time(audio, sr, cur + max_sec / 2, cur + max_sec)
        pieces.append((cur, cut))
        cur = cut
    pieces.append((cur, end))
    return pieces


def _quietest_time(audio: np.ndarray, sr: int, lo: float, hi: float) -> float:
    """Centre of the lowest-energy _QUIET_FRAME_SEC frame in [lo, hi] (the first if tied);
    `hi` (a fixed-length cut) when the stretch is shorter than one frame."""
    frame = max(1, round(_QUIET_FRAME_SEC * sr))
    a, b = round(lo * sr), min(round(hi * sr), len(audio))
    n = (b - a) // frame
    if n < 1:
        return hi
    x = audio[a : a + n * frame].astype(np.float64)
    energy = np.square(x).reshape(n, frame).mean(axis=1)
    return (a + (int(np.argmin(energy)) + 0.5) * frame) / sr


def span_language(start: float, end: float, spans: list[S.LanguageSpan]) -> str | None:
    """The language LID trusts for [start, end): the only language whose spans overlap it,
    when they cover at least _MIN_LANGUAGE_COVER of it; else None (the STT detects it)."""
    cover: dict[str, float] = {}
    for sp in spans:
        overlap = min(end, sp.end_sec) - max(start, sp.start_sec)
        if overlap > 0:
            cover[sp.language] = cover.get(sp.language, 0.0) + overlap
    if len(cover) != 1:
        return None
    ((lang, sec),) = cover.items()
    return canonical_lang(lang) if sec >= _MIN_LANGUAGE_COVER * (end - start) else None


# ------------------------------------------------------------ timed segments

# Speech-LLM text is split into segments after a sentence end or before a gap this long.
_SEGMENT_GAP_SEC = 1.0


def split_timed_segment(seg: SttSegment, words: list[SttWord]) -> list[SttSegment]:
    """`seg` with aligned `words`, split like Whisper's segments: after a word ending a
    sentence (tokenize.sentence_ends: not after "Dr.", "U.S." or "3."), and where the
    next word starts `_SEGMENT_GAP_SEC` or more after it."""
    if not words:
        return []
    ends = sentence_ends([w.text for w in words], lang=seg.language)
    groups: list[list[SttWord]] = [[]]
    for i, w in enumerate(words):
        groups[-1].append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is not None and (ends[i] or nxt.start_sec - w.end_sec >= _SEGMENT_GAP_SEC):
            groups.append([])
    return [
        SttSegment(
            start_sec=g[0].start_sec,
            end_sec=g[-1].end_sec,
            text="".join(w.raw or "" for w in g).strip() or " ".join(w.text for w in g),
            language=seg.language,
            avg_logprob=seg.avg_logprob,
            no_speech_prob=seg.no_speech_prob,
            words=g,
            model=seg.model,
        )
        for g in groups
        if g
    ]


# ------------------------------------------------------------------- helpers


def whisper_language(lang: str | None) -> str | None:
    """Whisper's token for a canonical language code; None (Whisper detects the language)
    for 'und' and for languages Whisper has no token for."""
    if lang is None:
        return None
    code = canonical_lang(lang)
    code = _CANONICAL_TO_WHISPER.get(code, code)
    return code if code in _WHISPER_LANGS else None


def forced_language_veto(
    model, clip: np.ndarray, language: str, min_prob: float
) -> tuple[str, float, float] | None:
    """Whisper's own detection on `clip` against the Whisper language code to be forced:
    (detected code, its probability, the forced code's probability) when the forced one
    has less than `min_prob` and the detection is another language Whisper has; None when
    the forced language stands (also when detection fails: language ID's answer is kept)."""
    try:
        top, p_top, ranked = model.detect_language(clip, _STT_SR)
    except Exception:  # noqa: BLE001 - CUDA OOM, odd input: keep the forced language
        _empty_cuda_cache()
        return None
    probs = {str(code): float(p) for code, p in ranked or [(top, p_top)]}
    p_forced = probs.get(language, 0.0)
    if p_forced >= min_prob or str(top) == language or str(top) not in _WHISPER_LANGS:
        return None
    return str(top), float(p_top), p_forced


def alternative_language(
    posterior: dict[str, float] | None, decoded: str | None, min_mass: float
) -> str | None:
    """Whisper's code for the most probable language of `posterior` other than `decoded`
    (a Whisper or canonical code), when it has at least `min_mass` and Whisper has a token
    for it; None otherwise (also for no posterior, or `min_mass` 0)."""
    if not posterior or min_mass <= 0:
        return None
    skip = canonical_lang(decoded) if decoded else None
    rest = [(p, k) for k, p in posterior.items() if canonical_lang(k) != skip]
    if not rest:
        return None
    p, k = max(rest)
    return whisper_language(k) if p >= min_mass else None


def _top_language(posterior: dict[str, float] | None) -> str | None:
    return max(posterior, key=lambda k: posterior[k]) if posterior else None


def _clip(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    return np.ascontiguousarray(
        audio[round(start * _STT_SR) : round(end * _STT_SR)], dtype=np.float32
    )


def _empty_cuda_cache() -> None:
    torch = sys.modules.get("torch")  # only when something already imported it
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        cuda.empty_cache()


def _model_info(device: str, route: Route) -> S.ModelInfo:
    if route.kind == "granite":
        return S.ModelInfo(name="granite-speech", model=route.model,
                           dtype=M.torch_dtype_name(device))
    if route.kind == "qwen":
        return S.ModelInfo(name="qwen3-asr", model=route.model, dtype=M.torch_dtype_name(device))
    return S.ModelInfo(name="whisper", model=route.model, dtype=M.whisper_dtype_name(device))


def _to_stt_rate(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == _STT_SR:
        return np.asarray(audio, dtype=np.float32)
    from scipy.signal import resample_poly

    return resample_poly(audio, _STT_SR, sr).astype(np.float32)


def _whisper_decode(model, clip: np.ndarray, language: str | None, cfg: SttConfig):
    """One chunk through ``stt_models.Whisper.transcribe``."""
    return model.transcribe(
        clip, _STT_SR, language=language, beam_size=cfg.beam_size, keywords=cfg.keywords,
        word_timestamps=cfg.word_timestamps,
    )


def _whisper_segments(out, chunk: Chunk, language: str) -> list[SttSegment]:
    """A Whisper transcript of `chunk` as one segment over the chunk (none for silence),
    its words in file time, clamped to the chunk and pulled into the chunk's speech
    (``snap_to_speech``); split later. Each word keeps its decoded text (leading space
    included) as the raw token; its confidence is the mean probability of its tokens."""
    text = out.text.strip()
    if not text:
        return []

    def t(x: float) -> float:
        return min(chunk.end_sec, max(chunk.start_sec, chunk.start_sec + float(x)))

    words = [
        SttWord(
            text=w.text.strip(), start_sec=t(w.start), end_sec=max(t(w.start), t(w.end)),
            confidence=float(w.probability), raw=w.text,
        )
        for w in out.words
        if w.text and w.text.strip()
    ]
    snap_to_speech(words, chunk.pieces or [(chunk.start_sec, chunk.end_sec)])
    return [SttSegment(
        start_sec=chunk.start_sec,
        end_sec=chunk.end_sec,
        text=text,
        language=language,
        avg_logprob=out.avg_logprob,
        no_speech_prob=out.no_speech_prob,
        words=words,
    )]


def _retime_whisper(cfg: SttConfig, seg: SttSegment) -> bool:
    """Whether a Whisper segment goes to the forced aligner for its word timings."""
    return (
        cfg.align_whisper and cfg.word_timestamps and cfg.aligner != "none"
        and seg.language in M.ALIGNER_LANGUAGES
    )


def snap_to_speech(words: list[SttWord], pieces: list[tuple[float, float]]) -> None:
    """Move each word into the stretch of speech it overlaps most (`pieces`, the VAD
    regions of its chunk, touching ones joined), in place: its start and end are clamped
    to that stretch. Whisper's DTW lets a word after a pause start in the silence before
    it (a word lasts until the next word starts, so the one before it ends there too);
    the heuristics of ``stt_models.align_words`` catch only the longest of these. A word
    overlapping no speech is left alone."""
    spans = union_spans(pieces)
    starts = [a for a, _b in spans]
    for w in words:
        best, most = None, 0.0
        k = max(0, bisect.bisect_right(starts, w.start_sec) - 1)
        while k < len(spans) and spans[k][0] < w.end_sec:
            a, b = spans[k]
            overlap = min(w.end_sec, b) - max(w.start_sec, a)
            if overlap > most:
                best, most = spans[k], overlap
            k += 1
        if best is not None:
            a, b = best
            w.start_sec = min(max(w.start_sec, a), b)
            w.end_sec = max(w.start_sec, min(w.end_sec, b))


def carry_confidence(old: list[SttWord], new: list[SttWord]) -> None:
    """Give each of `new` (aligned words cutting the same text as `old`, Whisper's) the
    mean confidence of the `old` words its raw text overlaps, weighted by the characters
    they share, in place. Characters are counted without whitespace, so a double space
    or a dropped whitespace-only token does not matter. Nothing is carried when the two
    do not rebuild the same text (after NFC, whitespace aside) or `old` has no
    confidences."""

    def cuts(words: list[SttWord]) -> tuple[str, list[tuple[int, int]]]:
        pieces = ["".join(unicodedata.normalize("NFC", w.raw if w.raw is not None else w.text).split())
                  for w in words]
        bounds, pos = [], 0
        for p in pieces:
            bounds.append((pos, pos + len(p)))
            pos += len(p)
        return "".join(pieces), bounds

    if not old or not new or all(w.confidence is None for w in old):
        return
    old_text, old_cuts = cuts(old)
    new_text, new_cuts = cuts(new)
    if old_text != new_text:
        return
    j = 0
    for w, (a, b) in zip(new, new_cuts):
        while j < len(old_cuts) and old_cuts[j][1] <= a:
            j += 1
        total = weight = 0.0
        k = j
        while k < len(old_cuts) and old_cuts[k][0] < b:
            shared = min(b, old_cuts[k][1]) - max(a, old_cuts[k][0])
            conf = old[k].confidence
            if shared > 0 and conf is not None:
                total += shared * conf
                weight += shared
            k += 1
        w.confidence = total / weight if weight else None
