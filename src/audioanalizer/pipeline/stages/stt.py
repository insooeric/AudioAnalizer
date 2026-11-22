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
  language detection on it, multiplied with the classifier's posterior, routes it again.
  So is a chunk too short for a span of its own (``language_id.min_dwell_sec``) whose
  posterior gives the languages of the file's language-ID spans less than half, whatever
  its route: when Whisper's detection gives the language of the span
  it lies in at least ``stt.span_language_share`` of its top language, the chunk takes
  the span language (a 1-2 s piece of German the classifier hears as Afrikaans or
  Czech), failing that the file language Whisper hears most, on the same terms (English
  inside a Korean span the classifier hears as Uzbek); it goes to that language's route,
  or, when that is a speech LLM, to Whisper alone in that language (an LLM leaves out the
  start of a chunk a piece merges into). A longer one left on the catch-all is forced to
  that other language instead of its span's, the veto and the rescoring still weighing
  it. One that takes no language and on which the two detectors' top languages differ
  (``stt.span_doubt_rescore``: German as Tatar and as Russian) goes to Whisper alone,
  forced to its span language; when the veto sets that language aside, it is decoded in
  both and the more probable decoding is kept. With
  the check on, pieces whose posteriors barely overlap (``_MIN_EVIDENCE_OVERLAP``)
  are not merged before it, so English the classifier cannot place is not checked
  together with the Spanish beside it; then neighbouring chunks that one model transcribes the same way (the same route, or a
  Whisper tier and the catch-all Whisper) are merged again up to ``stt.max_chunk_sec``, so
  a stray language guess on one piece does not leave a few seconds of speech to be
  decoded alone; not when their own evidence (Whisper's detection, else the posterior)
  gives two languages, since one decoding would write both in one. A route *takes* a piece when its languages hold at least
  ``1 - stt.max_unsupported_mass`` of that posterior; the piece goes to the first route that
  takes it. Routes, in order: ``per_language_models`` entries, then the backend's models
  (``tiered``: ``stt.tiers``, by default Whisper for Spanish, German, Italian, Japanese, Greek,
  Swedish, Turkish and Macedonian, Qwen3-ASR for Portuguese, IBM Granite
  Speech, Qwen3-ASR, Whisper), then the default Whisper model,
  which takes anything. A piece without windows of its own (too short
  to classify) takes, in this order: the posterior of the same diarized speaker's nearest
  classified piece within ``_FILL_SAME_SPEAKER_SEC``; its language span ({span language:
  1}); the posterior of the nearest classified piece. Consecutive pieces with one
  route form a chunk, so the router leaves a model at every switch and returns at the next:
  en -> ko -> en runs Granite -> Qwen3-ASR -> Granite. Nothing is sticky.
- When no piece of the file has language evidence (language ID did not run) and some route
  is restricted to some languages, Whisper's language detection scores each chunk first.
- Execution: chunks run grouped by route, in route order, with one model loaded at a time
  (``stt.unload_between_tiers``: 8 GB of VRAM holds one); routes that share a model (a
  Whisper tier for some languages and the catch-all Whisper) run back to back, so it loads
  once. A route whose model cannot be loaded passes its chunks to the next route that
  takes them (BACKEND_FALLBACK); when none is left they are untranscribed. Output order is
  by time, whatever ran first.
- Language: a chunk's language is the one language ID trusts for it (exactly one language
  of ``ctx.language.segments`` overlaps it and covers at least half of it), else None. It is
  passed to the model only by routes with ``force_language`` (Whisper by default);
  Granite and Qwen3-ASR detect the language themselves, which keeps Korean-with-English
  speech intact. Qwen3-ASR names one language per call and translates the rest into it:
  when it writes a chunk in a language the chunk's evidence gives less than
  ``_MIN_EVIDENCE_OVERLAP`` and the chunk holds pieces too short to classify (their
  evidence borrowed from a neighbour or a span, which runs over unclassified speech), those
  pieces are most likely another language that came in with the rest, so the chunk is
  decoded again in runs of pieces with and without evidence of their own
  (STT_CHUNK_SPLIT). For forcing routes a chunk never spans a language switch LID found. A
  language Whisper has no token for (VoxLingua107's sco, ceb, war ...) is detected, not
  forced; one Whisper rejects anyway is retried with detection (STT_LANGUAGE_REJECTED).
  Before a language is forced on Whisper, Whisper's own detection on the chunk must give it
  at least ``stt.min_forced_language_prob``; else the chunk is decoded in the detected
  language (STT_LANGUAGE_OVERRIDDEN): a wrongly forced language makes Whisper translate.
  When the chunk's posterior (or Whisper's own detection on it) gives a second language
  at least ``stt.rescore_language_mass``, Whisper decodes it in that language too and the more probable decoding (mean token
  log-probability) is kept: both detectors can hear Welsh-accented English as Welsh, and
  the English decoding of English is more probable than its Welsh translation.
- Labels: a segment's language is the one it was decoded in, then checked against its
  words (``stt.text_language_check``): when another language's own function words clearly
  dominate it (English, Spanish, French, German, Portuguese, Italian; ``text_language``),
  the label moves there and the text stays (STT_LANGUAGE_RELABELLED). Whisper forced to a
  German span writes the English it hears in English. The segments waiting for the forced
  aligner are checked before it runs, so it times them in the language their words show:
  Granite's English on a span the language ID heard as Welsh (which the aligner does not
  cover) is timed as English instead of left without words, and so without a speaker
  when it spans a turn change. The language-ID spans then follow the transcript
  (``relabel_spans``): a span with at least _SPAN_MIN_WORDS transcript words of which
  _SPAN_MIN_SHARE carry one other language's label takes that language
  (LANGUAGE_RELABELLED), and the file's distribution and primary language with it.
- Minority languages (``stt.redecode_minority``): in a file one language holds
  _MINORITY_MAIN_SHARE of the transcribed speech, runs of segments in a language with
  under 10 % of it (``minority_runs``) are decoded again by Whisper forced to the main
  language when its detection on the run still gives that language
  ``stt.min_forced_language_prob`` (STT_MINORITY_REDECODED). Forced to the classifier's
  Dutch, Whisper translated Dutch-accented English ("bestel introduceer mezelf"); its
  hallucinated subtitle credits ("Teksting av Nicolai Winther") came out in Norwegian.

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
  aligner is missing or fails. The aligner's words are pulled into the VAD speech the same
  way: it gives a word after a long pause the silence before it. The chunk's text is split
  into segments at sentence ends and long gaps, like the speech-LLM text below. Whisper
  can skip whole sentences inside its window: a chunk with fewer words per second of speech than
  ``stt.sparse_redecode_ratio`` of the median of its route's chunks in its language is
  decoded again in parts, which are kept when they hold clearly more (STT_SPARSE_REDECODED);
  so is a chunk with a stretch of speech holding fewer words than
  ``stt.sparse_hole_ratio`` of that median, cut there (a short utterance skipped beside a
  long one). The subtitle credits Whisper learned from videos ("ご視聴ありがとうござい
  ました", "Thanks for watching!") are removed from its output (``stt.whisper_drop_fillers``,
  STT_FILLER_REMOVED). The ``per_language_models`` routes (Whisper fine-tunes on Common
  Voice, which write numbers as words) get their spelled numbers turned into digits, the
  words a number spans merged into one (``stt.spelled_numbers``, ``text.numbers``; without
  text2num STT_NUMBERS_NOT_CONVERTED), and a chunk such a route writes with letters outside
  its language's script goes to its next route (``stt.per_language_script_check``,
  BACKEND_FALLBACK).
  Romanian segments are written with s and t comma-below, whichever form the model wrote
  (``stt.standard_letters``, ``text.orthography``).
- ``granite`` / ``qwen3-asr``: speech-LLM ASR returning text, the language (Qwen3-ASR) and
  token scores; words are timed afterwards by the forced aligner (``stt.aligner``),
  without per-word confidence. An alignment that raises (CUDA out of memory on a small
  GPU) is retried once, then by a CPU copy of the aligner. Text the aligner still cannot
  time keeps ``words=[]`` (STT_NO_WORD_TIMINGS, naming what it raised). A speech LLM can
  write a sentence said twice in a row once: its chunks are held to the same rate as
  Whisper's (``stt.sparse_redecode_llm``) and decoded again in parts by the same model.
- ``none``: no transcript (acoustic tier only), STT_SKIPPED warning.

A chunk whose model fails on it (CUDA out of memory, a model error) or whose output looks
like a decoding loop (``stt_models.transcript_problem``: text that repeats itself, or a
speech LLM running into ``llm_max_new_tokens``) goes to its next route with warning
BACKEND_FALLBACK; after the last one it is left untranscribed (STT_UNTRANSCRIBED). The
exception: when the only fault of the outputs is that they repeat themselves, mildly
(``REPEAT_KEEP_MAX_COMPRESSION``: a sentence said twice, not a loop), the least repetitive
one is kept (BACKEND_FALLBACK names it).

When no model can be loaded, the transcript tier is skipped (STT_SKIPPED). When language ID
deferred to us (``ctx.extras["language_from_stt"]``), ``ctx.language`` is built from
Whisper's detection on every chunk it detected. Heavy imports are lazy; loaded models are
cached on the stage instance unless unloaded between routes.
"""

from __future__ import annotations

import bisect
import gc
import math
import re
import sys
import threading
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from audioanalizer.config import SttConfig, SttTier
from audioanalizer.pipeline.base import (
    FRONT_LOADS,
    Context,
    DiarIndex,
    DiarSegment,
    LanguageWindow,
    SpeechRegion,
    SttSegment,
    SttWord,
    union_spans,
)
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import (
    _CODE_SWITCH_MIN_SHARE,
    Observation,
    build_language_info,
    canonical_lang,
    undetermined_language,
)
from audioanalizer.schema import output as S
from audioanalizer.text import numbers, orthography
from audioanalizer.text.lexicons import Lexicons
from audioanalizer.text.tokenize import SCRIPTIO_CONTINUA, sentence_ends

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
# Encodings of detected chunks kept in host memory for the catch-all Whisper's decode of them
# (_Pass.encodings): 3.8 MB each (Whisper's 1500 x 1280 half-precision frames).
_KEPT_ENCODINGS = 32
# Two pieces (or chunks) are decoded together only when their language evidence overlaps
# this much (the sum over languages of the smaller probability): a model writes a chunk in
# one language, so English next to Spanish would come out in Spanish, while German the
# classifier half hears as Luxembourgish still overlaps German.
_MIN_EVIDENCE_OVERLAP = 0.3
# Skipped speech (stt.sparse_redecode_ratio): a chunk is checked when it holds at least
# _SPARSE_MIN_SPEECH_SEC of speech and spans _SPARSE_MIN_CHUNK_SEC, against the median rate
# of its route's chunks in its language that hold at least _SPARSE_MEDIAN_SPEECH_SEC, when
# there are at least _SPARSE_MIN_CHUNKS of those (a few chunks give no rate to hold one
# against). No chunk spanning less than that is decoded again, for its rate or its holes:
# it would be cut into parts of 3 s or less, where Whisper writes its filler phrases
# ("Vielen Dank.", "ご視聴ありがとうございました"): the five chunks of 7.3 s or less decoded
# again on the bench all came out worse, those of 15 s or more better but one.
_SPARSE_MIN_SPEECH_SEC = 3.0
_SPARSE_MIN_CHUNK_SEC = 10.0
_SPARSE_MEDIAN_SPEECH_SEC = 5.0
_SPARSE_MIN_CHUNKS = 5
# stt.sparse_hole_ratio: a stretch of speech (touching VAD pieces joined) this long or
# longer is a hole when it holds too few of the chunk's words.
_HOLE_MIN_SEC = 1.0
# The parts replace the one decoding only when they hold at least this many times its
# units plus one per part (a word at a part boundary can come out in both), and 3 more.
_SPARSE_KEEP_GAIN = 1.15
_SPARSE_MIN_GAIN = 3
# stt.span_language_share: a chunk whose posterior gives the file's span languages less
# than this doubts its span, and Whisper's check runs on it whatever its route.
_SPAN_DOUBT = 0.5
# stt.text_language_check: the languages whose function words are weighed (each by the
# entries of its stopwords.json list that no other of these lists holds); a segment is
# relabelled when it has at least _TEXT_CHECK_MIN_WORDS words, at least
# _TEXT_CHECK_MIN_HITS and _TEXT_CHECK_MIN_SHARE of them another language's own, and
# more than _TEXT_CHECK_RATIO times as many as its label's own. Replayed on 783 segments
# of the German and Spanish bench runs with a dump: 29 of 44 wrong labels fixed, none
# broken; on 1,700 utterances of single-language runs nothing moves.
_TEXT_CHECK_LANGUAGES = ("en", "es", "fr", "de", "pt", "it")
_TEXT_CHECK_MIN_WORDS = 4
_TEXT_CHECK_MIN_HITS = 2
_TEXT_CHECK_MIN_SHARE = 0.2
_TEXT_CHECK_RATIO = 2.0
_TEXT_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
# A language-ID span takes the transcript's language (relabel_spans) when at least
# _SPAN_MIN_WORDS transcript words lie in it and at least _SPAN_MIN_SHARE of them carry one
# other language's label: VoxPopuli speakers' English heard as Welsh or Dutch (0.88-0.95)
# made the report's primary language Welsh for an English session.
_SPAN_MIN_WORDS = 20
_SPAN_MIN_SHARE = 0.8
# minority languages (stt.redecode_minority): the main language's share of the transcribed
# speech, the longest run decoded again as one clip, and the gap that ends a run
_MINORITY_MAIN_SHARE = 0.8
_MINORITY_MAX_SEC = 10.0
_MINORITY_GAP_SEC = 1.0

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
    # its pieces without language-ID windows of their own (too short to classify), whose
    # posterior was borrowed from a neighbour or a language span (``_inherit_posteriors``)
    borrowed: list[tuple[float, float]] = field(default_factory=list)
    # its language is its span's or another of the file's, given by Whisper's check
    # (``_span_choice``): the forced-language veto does not ask the same detection again
    span_trusted: bool = False
    # it doubts its span and the two detectors disagree on it (``stt.span_doubt_rescore``):
    # a veto of its span language is weighed against decoding in that language
    span_doubted: bool = False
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
    # (kind, model) of the models that decoded the chunk and failed: not asked again
    failed: set[tuple[str, str]] = field(default_factory=set)


_DETECTION_MIN_COVERAGE = 0.5  # share of the speech Whisper's detections must cover


class SuspectTranscript(Exception):
    """A model's output for a chunk looks like a decoding loop, not speech: the chunk goes
    to its next route like a chunk the model failed on. It carries the segments the output
    would have made, its compression ratio and whether it ran into the token limit, for
    the case where every route's output repeats itself (Stt._keep_repeated)."""

    def __init__(self, problem: str, segments: list[SttSegment], text: str,
                 truncated: bool = False) -> None:
        super().__init__(problem)
        self.segments = segments
        self.ratio = M.compression_ratio(text)
        self.truncated = truncated


class ForeignScript(Exception):
    """A ``per_language_models`` model wrote letters outside its language's script
    (``stt.per_language_script_check``; the French fine-tune once wrote "deux милли-cinq"
    for 2005): the chunk goes to its next route like a chunk the model failed on."""


class MixedChunk(Exception):
    """A speech LLM wrote a chunk in a language its language evidence barely gives
    (``_MIN_EVIDENCE_OVERLAP``), and the chunk holds pieces whose evidence was borrowed:
    most likely another language's speech, too short to classify, that came in with the
    rest. Qwen3-ASR names one language per call and then translates the rest into it
    ("마다가스카르는 ..." -> "Madagascar is ..."). The chunk is decoded again in parts."""

    def __init__(self, language: str, share: float) -> None:
        super().__init__(f"wrote it in {language!r}, which its evidence gives {share:.2f}")
        self.language, self.share = language, share


@dataclass
class _Pass:
    """Bookkeeping of one Stt call (not cached across files: each run warns afresh)."""

    load_errors: dict[Route, str] = field(default_factory=dict)
    detections: list[Observation] = field(default_factory=list)  # Whisper detection per piece
    detector: str | None = None  # model whose language detection filled `detections`
    detected: set[int] = field(default_factory=set)  # id() of the chunks in `detections`
    untranscribed: list[tuple[Chunk, str]] = field(default_factory=list)
    # id() of a chunk -> (the chunk, the outputs that looked like a loop: (route, segments,
    # compression ratio, ran into the token limit)). The chunk is held so its id is not given
    # to a later one (split_borrowed's parts can be freed midway: review STB-09). Not the
    # exception: its traceback holds the frames that hold the model, which _release could
    # then not free.
    suspects: dict[int, tuple[Chunk, list[tuple[Route, list[SttSegment], float, bool]]]] = field(
        default_factory=dict)
    used: dict[Route, dict[str, float]] = field(default_factory=dict)  # lang -> seconds
    # language -> units per second of speech of the chunks decoded so far (those holding
    # _SPARSE_MEDIAN_SPEECH_SEC or more), every route's: the sparse check's reference for
    # a route with too few chunks of its own
    rates: dict[str, list[float]] = field(default_factory=dict)
    # chunk text for the forced aligner: speech-LLM text (no words) and Whisper text in the
    # aligner's languages (its DTW words kept as the fallback)
    untimed: list[SttSegment] = field(default_factory=list)
    # chunks Whisper's language detection moved off the catch-all route: (start, end, route)
    rerouted: list[tuple[float, float, str]] = field(default_factory=list)
    # segments the aligner left without words, and why: STT_NO_WORD_TIMINGS once the
    # transcript is final (stt.redecode_minority may replace them with timed segments)
    no_timing: list[SttSegment] = field(default_factory=list)
    no_timing_why: str = ""
    # (start, end) of a chunk Whisper's language detection encoded and routed to the catch-all
    # Whisper -> that encoding in host memory (Whisper.kept_encoding): its decode, on the
    # model loaded again after the speech LLMs' turn, starts from it (_KEPT_ENCODINGS at most)
    encodings: dict[tuple[float, float], object] = field(default_factory=dict)


class Stt:
    name = "stt"
    requires = ("audio", "speech_regions", "language")
    provides = ("stt_segments", "language")  # fills ctx.language when LID deferred to Whisper

    def __init__(self) -> None:
        self._models: dict[tuple[str, ...], object] = {}
        # the detection pass's Whisper, kept loaded until _run_routes knows the first model it
        # needs: a Whisper tier that runs first (es de it ja el sv tr mk) reuses it instead of
        # loading the same weights again; any other model releases it first (2026-11-16)
        self._idle: Route | None = None
        self._imports: threading.Thread | None = None  # prefetch's, while it imports

    def prefetch(self, ctx: Context) -> None:
        """Import transformers and Whisper's classes on a thread (the runner calls it once ingest
        has the audio), for this stage's first load (the detection pass's Whisper): once the
        pyannote load Diarization.prefetch started has ended (base.FRONT_LOADS), so beside
        pyannote's run on the GPU instead of beside its import. pyannote's import no longer
        imports transformers for torchmetrics' text metrics (audioanalizer._tmimport), so this
        stage's first load would otherwise import it on the main thread. Only the imports: an
        import that fails here fails again where the stage makes it, and is reported there.
        Nothing when the backend is none, off CUDA, when those classes are imported already or
        an earlier call's thread is still importing."""
        if ctx.config.stt.backend == "none" or not str(ctx.device).startswith("cuda"):
            return
        if M.WHISPER_MODULE in sys.modules or (
                self._imports is not None and self._imports.is_alive()):
            return

        def work() -> None:
            with FRONT_LOADS:
                try:
                    M.import_whisper()
                except Exception:  # noqa: BLE001, S110 - the stage's own import raises it
                    pass

        thread = threading.Thread(target=work, name="stt-imports", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # no thread to be had: the stage imports them itself
            return
        self._imports = thread

    def settle_prefetch(self, timeout: float) -> None:
        """Wait, at most `timeout` seconds, for the imports ``prefetch`` started to end (the
        runner, for a run that ends before this stage)."""
        if self._imports is not None:
            self._imports.join(timeout)

    def _settle_imports(self) -> None:
        """Wait for the imports ``prefetch`` started to end before this stage imports the same
        classes: a `from transformers import ...` on this thread while that one is still inside
        transformers' lazy module can fail (2026-11-19, opt-dyn-n30: with torch._dynamo's import
        moved onto that thread by audioanalizer._dynlazy, its imports ran 9.7 s, into this stage,
        and every chunk's Whisper load raised ImportError for WhisperForConditionalGeneration).
        Only background loads hold base.FRONT_LOADS, which that thread waits for, so this ends."""
        thread, self._imports = self._imports, None
        if thread is not None:
            thread.join()

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.stt
        if cfg.backend == "none":
            ctx.stt_segments = []
            ctx.pipeline_info.stt = None
            ctx.warn("STT_SKIPPED", "stt backend none: transcript tier unavailable")
            return

        self._settle_imports()
        assert ctx.audio is not None, "stt requires ctx.audio"
        self._release_idle()  # left by an earlier file's run that ended early
        audio = _to_stt_rate(ctx.audio, ctx.sample_rate)
        spans = ctx.language.segments if ctx.language is not None else []
        file_langs = frozenset(canonical_lang(sp.language) for sp in spans)
        dwell = ctx.config.language_id.min_dwell_sec  # shorter speech has no span of its own
        routes = resolve_routes(cfg)
        if any(_digit_route(cfg, r) for r in routes) and not numbers.available():
            ctx.warn(
                "STT_NUMBERS_NOT_CONVERTED",
                f"stt: stt.spelled_numbers is {cfg.spelled_numbers!r} but text2num is not "
                "installed; numbers the fine-tuned Whisper models write as words stay words",
            )
        narrowed = any(r.languages is not None for r in routes)
        checking = narrowed and cfg.whisper_route_check and cfg.backend == "tiered"
        chunks = plan_chunks(
            ctx.speech_regions, spans, audio, _STT_SR, cfg.max_chunk_sec,
            windows=ctx.language_windows, routes=routes,
            max_unsupported_mass=cfg.max_unsupported_mass, diar=ctx.diar_segments,
            pooling=cfg.window_pooling, file_prior=cfg.file_language_prior,
            split_on_evidence=checking,
        )

        state = _Pass()
        if narrowed:
            unknown = [c for c in chunks if c.posterior is None]
            check = [c for c in chunks if c.posterior is not None and (
                _catch_all(c, routes)
                or (cfg.span_language_share > 0 and _doubts_span(c, file_langs, dwell)))
                     ] if checking else []
            self._detect_unknown(ctx, cfg, unknown, audio, routes, state, check=check,
                                 file_langs=file_langs, dwell=dwell)
            chunks = coalesce_chunks(chunks, routes, cfg.max_chunk_sec, state.detected)
            spans = {(c.start_sec, c.end_sec) for c in chunks}  # merged ones are other audio
            state.encodings = {k: v for k, v in state.encodings.items() if k in spans}
        segments = self._run_routes(ctx, cfg, chunks, routes, audio, state)
        segments.extend(self._keep_repeated(ctx, cfg, state))
        segments.extend(self._align_untimed(ctx, cfg, audio, state))
        segments.sort(key=lambda s: (s.start_sec, s.end_sec))
        if cfg.text_language_check:
            self._check_labels(ctx, segments, state)
        if cfg.redecode_minority:
            segments = self._redecode_minority(ctx, cfg, audio, segments, state)
        if cfg.standard_letters:
            standard_letters(segments)
        self._warn_untimed(ctx, segments, state)
        ctx.stt_segments = segments
        if cfg.text_language_check and ctx.language is not None and not ctx.extras.get(
                "language_from_stt"):
            ctx.language = self._relabel_spans(ctx, ctx.language, segments)

        self._report_models(ctx, state)
        self._report_coverage(ctx, chunks, state)
        if ctx.extras.get("language_from_stt") or ctx.language is None:
            self._fill_language(ctx, state)
        M.forget_processors()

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
        loaded: Route | None = None  # the route whose model is still loaded
        while queue:
            # the first route with chunks, unless one shares the loaded model: that runs
            # first (a chunk a route passes on goes to a later route, so it is run then)
            pending = [r for r in routes if r in queue] or list(queue)
            route = next((r for r in pending if loaded and _same_model(r, loaded)), pending[0])
            batch = queue.pop(route)
            if self._idle is not None:
                if _same_model(route, self._idle):
                    self._idle = None  # loaded already: used as it is
                else:
                    self._release_idle()  # before another model loads, as before
            model = self._model(ctx, cfg, route, state)
            if model is None:
                for job in batch:
                    self._pass_on(job, route, queue, state)
                continue
            done: list[tuple[_Job, list[SttSegment]]] = []
            ahead: dict[int, M.LlmTranscript] = {}  # id(chunk) -> its decode, made in a batch
            # chunks decoded together; halved for the rest of the route when a batch fails
            size = _batch_size(cfg, route, model)
            i = 0
            while i < len(batch):
                job = batch[i]
                if size > 1 and id(job.chunk) not in ahead:
                    if cfg.llm_batch is None:  # one at a time once the graph decoder turned off
                        size = min(size, _batch_size(cfg, route, model))
                    if size > 1 and not _decode_ahead(
                            cfg, route, model, [j.chunk for j in batch[i:i + size]], audio, ahead):
                        size //= 2
                i += 1
                try:
                    segs = self._decode(ctx, cfg, route, model, job.chunk, audio, state,
                                        ahead.pop(id(job.chunk), None))
                except MixedChunk as mix:  # its parts run next, on the model still loaded
                    parts = split_borrowed(job.chunk)
                    batch[i:i] = [_Job(p, job.candidates, set(job.failed)) for p in parts]
                    ctx.warn(
                        "STT_CHUNK_SPLIT",
                        f"stt: {route.label} {mix}; the chunk holds {len(job.chunk.borrowed)} "
                        f"piece(s) too short to classify, decoded again in {len(parts)} parts",
                        job.chunk.start_sec, job.chunk.end_sec,
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model bug: one chunk
                    _empty_cuda_cache()
                    job.failed.add((route.kind, route.model))
                    if isinstance(exc, SuspectTranscript):
                        state.suspects.setdefault(id(job.chunk), (job.chunk, []))[1].append(
                            (route, exc.segments, exc.ratio, exc.truncated))
                        why = str(exc)
                    else:
                        why = f"{type(exc).__name__}: {exc}"
                    reason = f"{route.label}: {why}"
                    nxt = self._pass_on(job, route, queue, state, reason)
                    ctx.warn(
                        "BACKEND_FALLBACK",
                        f"stt: {reason}; "
                        + (f"chunk passed to {nxt.label}" if nxt else "no model left for the chunk"),
                        job.chunk.start_sec, job.chunk.end_sec,
                    )
                    continue
                done.append((job, segs))
            if (route.kind == "whisper" and (cfg.sparse_redecode_ratio > 0
                                             or cfg.sparse_hole_ratio > 0)
                    or route.kind != "whisper" and cfg.sparse_redecode_llm
                    and cfg.sparse_redecode_ratio > 0):
                self._redecode_sparse(ctx, cfg, route, model, done, audio, state)
            for job, segs in done:
                segments.extend(self._accept(cfg, route, segs, state))
                rate = _chunk_rate(job.chunk, segs)
                if rate is not None and rate[2] >= _SPARSE_MEDIAN_SPEECH_SEC:
                    state.rates.setdefault(rate[0], []).append(rate[1] / rate[2])
            model = None  # the last reference to it: _release must be able to free it
            loaded = route
            if cfg.unload_between_tiers and not any(_same_model(r, route) for r in queue):
                self._release(route)
                loaded = None
        self._release_idle()
        return segments

    def _keep_repeated(self, ctx: Context, cfg: SttConfig, state: _Pass) -> list[SttSegment]:
        """Transcribe the chunks left without a model whose output only repeated itself with
        the least repetitive of those outputs, unless even that one ran into the token limit
        or compresses past REPEAT_KEEP_MAX_COMPRESSION. Every model repeating itself on the
        same audio means the speech repeats (a sentence said twice), not a decoding loop.
        Returns the timed segments; the others go to `state.untimed`."""
        out: list[SttSegment] = []
        left: list[tuple[Chunk, str]] = []
        for chunk, reason in state.untranscribed:
            held, seen = state.suspects.get(id(chunk), (None, []))
            usable = [s for s in (seen if held is chunk else [])
                      if not s[3] and s[2] <= M.REPEAT_KEEP_MAX_COMPRESSION]
            if not usable:
                left.append((chunk, reason))
                continue
            route, segs, ratio, _ = min(usable, key=lambda s: s[2])
            out.extend(self._accept(cfg, route, segs, state))
            ctx.warn(
                "BACKEND_FALLBACK",
                f"stt: every model's output for the chunk repeats itself; kept {route.label}'s "
                f"(compression ratio {ratio:.1f}, a loop compresses past "
                f"{M.REPEAT_KEEP_MAX_COMPRESSION}): speech said more than once",
                chunk.start_sec, chunk.end_sec,
            )
        state.untranscribed = left
        return out

    @staticmethod
    def _next_route(job: _Job, failed: Route, state: _Pass) -> Route | None:
        """The chunk's candidate after `failed`: a later route that loads, of a model that
        has not failed on it already (that one would fail the same way)."""
        rest = job.candidates[job.candidates.index(failed) + 1 :]
        return next((r for r in rest
                     if r not in state.load_errors and (r.kind, r.model) not in job.failed), None)

    @staticmethod
    def _pass_on(
        job: _Job, failed: Route, queue: dict[Route, list[_Job]], state: _Pass,
        reason: str | None = None,
    ) -> Route | None:
        """Hand a chunk its route could not load or decode to its next candidate
        (``_next_route``), or record it untranscribed; the route it went to, if any."""
        nxt = Stt._next_route(job, failed, state)
        if nxt is not None:
            queue.setdefault(nxt, []).append(job)
            return nxt
        reasons = [state.load_errors[r] for r in job.candidates if r in state.load_errors]
        state.untranscribed.append((job.chunk, "; ".join(reasons + ([reason] if reason else []))))
        return None

    def _decode(
        self, ctx: Context, cfg: SttConfig, route: Route, model, chunk: Chunk,
        audio: np.ndarray, state: _Pass, decoded: M.LlmTranscript | None = None,
    ) -> list[SttSegment]:
        """The route's segments for the chunk, before ``_accept``. Raises what the model
        raises. `decoded`: a speech LLM's output for the chunk, decoded ahead in a batch."""
        clip = _clip(audio, chunk.start_sec, chunk.end_sec)
        if route.kind == "whisper":
            return self._whisper_chunk(ctx, model, route, clip, chunk, state)
        return self._llm_chunk(cfg, model, route, clip, chunk, decoded)

    def _redecode_sparse(
        self, ctx: Context, cfg: SttConfig, route: Route, model,
        done: list[tuple[_Job, list[SttSegment]]], audio: np.ndarray, state: _Pass,
    ) -> None:
        """Decode again in parts the chunks of `done` that hold too few units
        (``transcript_units``) for their speech, in place.

        A speech LLM can write a sentence said twice in a row once (FLEURS reads a sentence
        two or three times, one reading after the other; Granite and Qwen3-ASR wrote the
        second reading of 21 of 219 Japanese sentences not at all), and Whisper can do the
        same. The rate check below holds for the speech LLMs as well
        (``stt.sparse_redecode_llm``; the hole check needs Whisper's word times). A route
        with fewer than _SPARSE_MIN_CHUNKS of its own in a language (the catch-all, given
        the chunks every other route set aside) is held against the rates of the chunks the
        routes before it decoded in that language (``state.rates``).

        Whisper can skip whole sentences inside its window (parliament speech: a 22-word
        sentence came out as "Grazie a tutti."; the last word still ends at the chunk's
        end, DTW stretching what is left over the chunk). Such a chunk holds few units per
        second of speech: one under ``stt.sparse_redecode_ratio`` of the median of this
        route's chunks in its language is decoded again in ``sparse_parts``, forced to the
        language it was decoded in, and the parts replace it when they hold clearly more
        (_SPARSE_KEEP_GAIN, _SPARSE_MIN_GAIN; STT_SPARSE_REDECODED). Speech that is only
        slower than the rest comes out the same in parts, and the one decoding stays. A
        sentence skipped beside well-decoded speech leaves the chunk's rate near the
        median, but the stretch it was said in holds next to none of the words
        (``sparse_holes``, ``stt.sparse_hole_ratio``): such a chunk is decoded again in
        parts cut before and after that stretch, kept when they hold _SPARSE_MIN_GAIN
        units more (one short sentence; a hole of noise comes out empty again). A chunk
        spanning less than _SPARSE_MIN_CHUNK_SEC is left as it is: parts that short get
        filler phrases."""
        whisper = route.kind == "whisper"
        rows: dict[str, list[tuple[int, int, float]]] = {}  # language -> (index, units, s)
        for i, (job, segs) in enumerate(done):
            rate = _chunk_rate(job.chunk, segs)
            if rate is not None:
                rows.setdefault(rate[0], []).append((i, *rate[1:]))
        for lang, chunks in rows.items():
            ref = [n / sp for _, n, sp in chunks if sp >= _SPARSE_MEDIAN_SPEECH_SEC]
            source = "its"
            if len(ref) < _SPARSE_MIN_CHUNKS and cfg.sparse_redecode_llm:
                ref += state.rates.get(lang, [])
                source = "the file's"
            if len(ref) < _SPARSE_MIN_CHUNKS:
                continue
            median = float(np.median(ref))
            for i, n, sp in chunks:
                job, segs = done[i]
                if job.chunk.end_sec - job.chunk.start_sec < _SPARSE_MIN_CHUNK_SEC:
                    continue  # its parts would be too short to hear a sentence in
                sparse = (cfg.sparse_redecode_ratio > 0 and sp >= _SPARSE_MIN_SPEECH_SEC
                          and n / sp < cfg.sparse_redecode_ratio * median)
                holes = (sparse_holes(job.chunk, segs, lang, cfg.sparse_hole_ratio * median)
                         if whisper and cfg.sparse_hole_ratio > 0 else [])
                if not sparse and not holes:
                    continue
                parts = sparse_parts(job.chunk, audio, _STT_SR, cfg.sparse_part_sec, cuts=holes)
                if len(parts) < 2:
                    continue
                new = (_whisper_parts(model, cfg, route, parts, audio, lang) if whisper
                       else self._llm_parts(cfg, model, route, parts, audio))
                if new is None:
                    continue
                m = transcript_units(" ".join(s.text for s in new), lang)
                # a hole beside well-decoded speech: a short sentence back is enough
                need = (max(n * _SPARSE_KEEP_GAIN + len(parts), n + _SPARSE_MIN_GAIN)
                        if sparse else n + _SPARSE_MIN_GAIN)
                if m < need:
                    continue
                done[i] = (job, new)
                unit = "characters" if lang in SCRIPTIO_CONTINUA else "words"
                where = "; ".join(f"{a:.1f}-{b:.1f} s" for a, b in holes)
                ctx.warn(
                    "STT_SPARSE_REDECODED",
                    f"stt: {route.label} wrote {n} {unit} for {sp:.1f} s of speech "
                    f"({n / sp:.2f}/s; {source} {lang!r} chunks: median {median:.2f}/s"
                    + (f"; next to nothing in {where}" if holes else "")
                    + f"); decoded again in {len(parts)} parts: {m} {unit}",
                    job.chunk.start_sec, job.chunk.end_sec,
                )

    @staticmethod
    def _accept(cfg: SttConfig, route: Route, segs: list[SttSegment], state: _Pass
                ) -> list[SttSegment]:
        """A route's segments for a chunk, counted as its output: the timed ones, while the
        ones the aligner times later go to `state.untimed`."""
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
        failed = next((err for r, err in state.load_errors.items() if _same_model(r, route)), None)
        if failed is not None:  # loading it again for another route would fail the same way
            state.load_errors[route] = failed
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
            model = loader[route.kind].load(
                route.model, device=ctx.device, cache_dir=ctx.config.models_dir / "hub",
                offline=ctx.config.offline,
            )
            if hasattr(model, "graph_decode"):
                model.graph_decode = ctx.config.stt.graph_decode
            if hasattr(model, "sort_rows"):  # Granite, Qwen3-ASR
                model.sort_rows = ctx.config.stt.llm_sort_rows
            if hasattr(model, "lagged_stop"):  # Whisper
                model.lagged_stop = ctx.config.stt.lagged_stop
            if hasattr(model, "loop_stop"):  # Whisper
                model.loop_stop = ctx.config.stt.loop_stop
                model.loop_ended = ctx.config.stt.loop_stop_ended
            if hasattr(model, "detect_languages"):  # Whisper
                model.detect_batch = ctx.config.stt.detect_batch
                model.detect_sdpa = ctx.config.stt.detect_sdpa
            if hasattr(model, "set_sdpa"):  # Whisper
                model.set_sdpa(ctx.config.stt.whisper_sdpa)
            self._models[key] = model
        return self._models[key]

    def _release_idle(self) -> None:
        if self._idle is not None:
            route, self._idle = self._idle, None
            self._release(route)

    def _release(self, route: Route) -> None:
        """Drop a route's loaded model (and free CUDA memory) before the next one loads."""
        keys = [k for k in self._models if k[:2] == (route.kind, route.model)]
        if not keys:
            return
        for k in keys:
            del self._models[k]
        M.forget_suppress_masks()
        gc.collect()
        _empty_cuda_cache()

    # ----------------------------------------------------- language detection

    def _detect_unknown(
        self, ctx: Context, cfg: SttConfig, chunks: list[Chunk], audio: np.ndarray,
        routes: list[Route], state: _Pass, *, check: list[Chunk] | tuple[()] = (),
        file_langs: frozenset[str] = frozenset(), dwell: float = 0.0,
    ) -> None:
        """Score chunks without language evidence by Whisper's language detection (the
        probability of every language token), so they reach the route for their language.

        `check`: chunks with language-ID evidence that only the catch-all Whisper route
        takes, and chunks whose posterior doubts their language span (``_doubts_span``;
        `file_langs`, the languages of the file's spans; `dwell`, the most speech such a
        chunk holds). One of those takes its span language, or failing that another of
        the file's, when Whisper's detection gives it enough (``_span_choice``): it is
        routed and merged (``coalesce_chunks``) with the speech around it when that
        language's route is a Whisper one, else decoded by the catch-all Whisper alone,
        forced to that language: a speech LLM leaves out the start of a chunk a piece merges into
        (German VoxPopuli on Granite: "Wenn wir das wollen" -> "wir das wollen"). Otherwise a catch-all chunk's posterior becomes the normalised product of
        the classifier's and Whisper's detection (two independent opinions), which routes it
        again: English the classifier took for Welsh reaches the English tier, Swahili both
        hear stays; a chunk a tier took keeps its route. A catch-all chunk too long for
        ``_span_choice`` whose span language fails it while another of the file's languages
        passes is forced to that language instead of the span's (still vetoed and rescored)."""
        if not chunks and not check:
            return
        whisper_route = Route("whisper", cfg.model)
        model = self._model(ctx, cfg, whisper_route, state)
        if model is None:
            return
        asked = [*chunks, *check]  # in the order detected
        ahead = bool(getattr(model, "detects_ahead", False))
        # stt.detect_batch / stt.detect_sdpa: the clips go to detect_languages in groups (the next group's features
        # made while the GPU encodes one); it keeps no encoding, so _keep_encoding keeps none of them
        many = callable(getattr(model, "detect_languages", None))
        size = max(1, int(getattr(model, "detect_batch", 1))) if many else 1
        many = many and (size > 1 or bool(getattr(model, "detect_sdpa", False)))
        found: dict[int, object] = {}  # index in `asked` -> detect_languages' result, or what it raised

        def clips_of(lo: int, hi: int) -> list[np.ndarray]:
            return [_clip(audio, c.start_sec, c.end_sec) for c in asked[lo:hi]]

        def detect_group(k: int) -> None:
            hi = min(k + size, len(asked))
            nxt = clips_of(hi, min(hi + size, len(asked))) or None
            try:
                found.update(zip(range(k, hi), model.detect_languages(clips_of(k, hi), _STT_SR, ahead=nxt)))
                return
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: each clip alone
                _empty_cuda_cache()
            for j in range(k, hi):
                try:
                    found[j] = model.detect_languages(clips_of(j, j + 1), _STT_SR)[0]
                except Exception as exc:  # noqa: BLE001 - no detection for it
                    _empty_cuda_cache()
                    found[j] = exc

        def detect(k: int, chunk: Chunk):
            if many:
                if k not in found:
                    detect_group(k)
                got = found.pop(k)
                if isinstance(got, Exception):
                    raise got
                return got
            # the next chunk's features made while the GPU encodes this one (detects_ahead)
            clip = _clip(audio, chunk.start_sec, chunk.end_sec)
            if not ahead or k + 1 >= len(asked):
                return model.detect_language(clip, _STT_SR)
            nxt = asked[k + 1]
            return model.detect_language(clip, _STT_SR,
                                         ahead=_clip(audio, nxt.start_sec, nxt.end_sec))

        for k, chunk in enumerate(chunks):
            try:
                lang, prob, probs = detect(k, chunk)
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
            _keep_encoding(model, chunk, chunk.route, whisper_route, state)
            top = canonical_lang(str(lang))
            state.detections.extend((s, e, top, float(prob)) for s, e in chunk.pieces)
            state.detected.add(id(chunk))
            state.detector = state.detector or cfg.model
            if float(prob) >= ctx.config.language_id.min_confidence and chunk.language is None:
                chunk.language = top  # Whisper need not detect it a second time
        for k, chunk in enumerate(check, start=len(chunks)):
            try:
                lang, prob, probs = detect(k, chunk)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: the route stands
                _empty_cuda_cache()
                continue
            heard: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                c = canonical_lang(str(code))
                heard[c] = heard.get(c, 0.0) + float(p)
            assert chunk.posterior is not None
            taken = _span_choice(chunk, heard, cfg.span_language_share, file_langs, dwell)
            if taken is not None:
                # the classifier misplaces a piece this short, but Whisper hears the span
                # language (or another of the file's) about as much as any: its evidence
                # becomes that language, so it routes and merges (coalesce_chunks) with
                # the speech around it in that language
                chunk.posterior, chunk.heard = {taken: 1.0}, None
                chunk.language = taken
                chunk.span_trusted = True
                route = next(r for r in routes
                             if r.takes(chunk.posterior, cfg.max_unsupported_mass))
                if route.kind != "whisper" and cfg.span_piece_alone:
                    route = routes[-1]  # Whisper alone, forced to the span language
            elif (cfg.span_doubt_rescore and _doubts_span(chunk, file_langs, dwell)
                  and _top_language(heard) != _top_language(chunk.posterior)):
                # both detectors misplace a piece this short, each its own way (Tatar and
                # Russian on "Denken Sie daran"): Whisper alone decodes it in the span
                # language, and when its detection vetoes that, in both, keeping the more
                # probable (_whisper_chunk); a tier's speech LLM would follow the classifier
                chunk.heard = heard
                chunk.posterior = combine_opinions(chunk.posterior, heard)
                chunk.span_doubted = True
                route = routes[-1]
            elif _catch_all(chunk, routes):
                # longer than the dwell, and so not taken above, a chunk the classifier
                # places outside the file's languages is still not forced to a span
                # language Whisper hears far less than another of the file's (English in
                # a German span, Whisper English 0.27, German 0.12: written in German);
                # the veto and the rescoring weigh it as usual (it can hold two languages)
                other = _span_choice(chunk, heard, cfg.span_language_share, file_langs,
                                     math.inf)
                if other is not None:
                    chunk.language = other
                chunk.heard = heard
                chunk.posterior = combine_opinions(chunk.posterior, heard)
                route = next(r for r in routes
                             if r.takes(chunk.posterior, cfg.max_unsupported_mass))
            else:
                continue  # a tier took it: only its span language could move it
            _keep_encoding(model, chunk, route, whisper_route, state)
            if route != chunk.route:
                state.rerouted.append((chunk.start_sec, chunk.end_sec, route.label))
                chunk.route = route
        if hasattr(model, "forget_encoding"):
            model.forget_encoding()  # idle, or on to other chunks: the last encoding goes
        model = None  # the last reference to it: _release must be able to free it
        if cfg.unload_between_tiers:  # released by _run_routes unless a Whisper tier runs first
            self._idle = whisper_route

    # ------------------------------------------------------------------ whisper

    def _whisper_chunk(
        self, ctx: Context, model, route: Route, clip: np.ndarray, chunk: Chunk, state: _Pass
    ) -> list[SttSegment]:
        cfg = ctx.config.stt
        kept = state.encodings.pop((chunk.start_sec, chunk.end_sec), None)
        if (kept is not None and hasattr(model, "seed_encoding")
                and _same_model(route, Route("whisper", cfg.model))):
            model.seed_encoding(kept)  # detection's encoding of these samples (_keep_encoding)
        digits = _digit_route(cfg, route)
        language = whisper_language(chunk.language) if route.force_language else None
        overridden = False
        vetoed = None  # the span language of a doubted chunk, when the veto set it aside
        if language is not None and cfg.min_forced_language_prob > 0 and not chunk.span_trusted:
            veto = forced_language_veto(model, clip, language, cfg.min_forced_language_prob)
            if veto is not None:
                top, p_top, p_forced = veto
                ctx.warn(
                    "STT_LANGUAGE_OVERRIDDEN",
                    f"stt: language ID gave {language!r} but {route.model!r} detects {top!r} "
                    f"({p_top:.2f}; {language!r} {p_forced:.3f}); decoded as {top!r}",
                    chunk.start_sec, chunk.end_sec,
                )
                if chunk.span_doubted:
                    vetoed = language
                language, overridden = top, True
        try:
            out = _whisper_decode(model, clip, language, cfg, digits)
        except ValueError as exc:
            if language is None:
                raise
            ctx.warn(
                "STT_LANGUAGE_REJECTED",
                f"stt: {route.model!r} rejected language {language!r} ({exc}); detected instead",
                chunk.start_sec, chunk.end_sec,
            )
            language = None
            out = _whisper_decode(model, clip, None, cfg, digits)
        decoded = language or (str(out.language) if out.language else None)
        # the second language of the combined posterior, else of Whisper's own detection:
        # the product of two detectors that both lean Welsh can leave English under 3 %
        # where Whisper alone still gives it 24 %
        # a doubted chunk's vetoed span language comes first: on 1-2 s of German, Whisper
        # finds its German decoding more probable than the Russian or Swedish it detected
        # ("Denken Sie daran." -0.09 against "Денкен зи даран." -0.34)
        alt = (vetoed
               or alternative_language(chunk.posterior, decoded, cfg.rescore_language_mass)
               or alternative_language(chunk.heard, decoded, cfg.rescore_language_mass))
        if alt is not None and out.avg_logprob is not None:
            try:
                # kept below only when more probable than `out`: what cannot be is not
                # finished (stt.alt_sample_floor)
                other = _whisper_decode(model, clip, alt, cfg, digits, beat=out.avg_logprob)
            except ValueError:  # no token for it after all: the first decoding stands
                other = None
            # the span language decoding to the same words as the language Whisper detected
            # says nothing of the speech's language: the detection's label stays (English
            # "We know that they renege on their commitments." decoded alike in German)
            if (other is not None and other.text.strip() and other.avg_logprob is not None
                    and other.avg_logprob > out.avg_logprob
                    and not (alt == vetoed and _same_words(other.text, out.text))):
                ctx.warn(
                    "STT_LANGUAGE_OVERRIDDEN",
                    f"stt: {route.model!r} decoded the chunk as {decoded!r} and as {alt!r}; "
                    f"kept {alt!r} (mean log-probability {other.avg_logprob:.2f} against "
                    f"{out.avg_logprob:.2f})",
                    chunk.start_sec, chunk.end_sec,
                )
                out, language, overridden = other, alt, True

        foreign = _foreign_script(cfg, route, out)
        if foreign:
            raise ForeignScript(foreign)
        if out.fillers:
            ctx.warn(
                "STT_FILLER_REMOVED",
                f"stt: {route.model!r} wrote "
                + ", ".join(repr(f) for f in dict.fromkeys(out.fillers))
                + ", a subtitle credit it learned from videos; removed",
                chunk.start_sec, chunk.end_sec,
            )
        seg_lang = chunk.language or "und"
        if overridden and out.language:
            seg_lang = canonical_lang(str(out.language))
        if language is None and out.language:
            seg_lang = canonical_lang(str(out.language))
            prob = out.language_probability
            if prob is not None and id(chunk) not in state.detected:  # once per chunk
                state.detections.extend((s, e, seg_lang, float(prob)) for s, e in chunk.pieces)
                state.detector = state.detector or route.model
        segs = _whisper_segments(out, chunk, seg_lang)
        problem = M.transcript_problem(out.text)  # still a loop at every temperature
        if problem:
            raise SuspectTranscript(problem, segs, out.text)
        return segs

    # ------------------------------------------------------------ speech LLMs

    def _llm_parts(
        self, cfg: SttConfig, model, route: Route, parts: list[Chunk], audio: np.ndarray
    ) -> list[SttSegment] | None:
        """The parts decoded by a speech LLM, together where the route decodes its chunks
        together (``_batch_size``, ``_decode_ahead``: Granite with the graph decoder; a batch
        that fails leaves its parts to be decoded one by one), each checked as its own chunk;
        None when one fails, looks like a decoding loop or holds another language (the one
        decoding of the chunk stands)."""
        decoded: dict[int, M.LlmTranscript] = {}
        size = _batch_size(cfg, route, model)
        if size > 1:
            for k in range(0, len(parts), size):
                _decode_ahead(cfg, route, model, parts[k:k + size], audio, decoded)
        out: list[SttSegment] = []
        for part in parts:
            try:
                out.extend(self._llm_chunk(
                    cfg, model, route, _clip(audio, part.start_sec, part.end_sec), part,
                    decoded.pop(id(part), None)))
            except Exception:  # noqa: BLE001 - SuspectTranscript, MixedChunk, CUDA OOM
                _empty_cuda_cache()
                return None
        return out

    @staticmethod
    def _llm_chunk(
        cfg: SttConfig, model, route: Route, clip: np.ndarray, chunk: Chunk,
        decoded: M.LlmTranscript | None = None,
    ) -> list[SttSegment]:
        """One untimed SttSegment per chunk from Granite / Qwen3-ASR (timed later).
        `decoded`: the model's output for the chunk when it was decoded ahead in a batch."""
        forced = _llm_language(route, chunk)
        out = decoded if decoded is not None else model.transcribe(
            clip, _STT_SR, language=forced, keywords=cfg.keywords,
            max_new_tokens=cfg.llm_max_new_tokens,
        )
        text = out.text.strip()
        if not text:
            return []
        lang = canonical_lang(out.language) if out.language else None
        evidence = _own_evidence(chunk)
        if forced is None and lang is not None and evidence and _splittable(chunk):
            share = sum(p for k, p in evidence.items() if canonical_lang(k) == lang)
            if share < _MIN_EVIDENCE_OVERLAP:
                raise MixedChunk(lang, share)
        segs = [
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
        problem = M.transcript_problem(text, out.n_tokens, cfg.llm_max_new_tokens)
        if problem:
            truncated = out.n_tokens is not None and out.n_tokens >= cfg.llm_max_new_tokens
            raise SuspectTranscript(problem, segs, text, truncated)
        return segs

    def _align_untimed(
        self, ctx: Context, cfg: SttConfig, audio: np.ndarray, state: _Pass
    ) -> list[SttSegment]:
        """Word timings by forced alignment for the speech-LLM segments and the Whisper
        chunks queued for retiming, each then split at sentence ends and long gaps. Whisper
        text the aligner cannot time keeps its DTW words; other unaligned text stays whole.
        The labels are checked against the words first (stt.text_language_check): the
        aligner times a segment in its label's language."""
        if not state.untimed:
            return []
        if cfg.text_language_check:
            self._check_labels(ctx, state.untimed, state)
        aligner, reason = None, "stt.aligner is none"
        if cfg.aligner != "none" and not any(
            seg.language in M.ALIGNER_LANGUAGES for seg in state.untimed
        ):  # nothing it could time: not loaded (review STB-01), the warning as when it is
            reason = f"aligner {cfg.aligner_model!r} does not cover or could not align them"
        elif cfg.aligner != "none":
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
                    # the aligner gives a word after a long pause the silence before it
                    # (FLEURS ko, 2026-11-22: "스펙트럼의" 417.11-424.31 s across a 6 s pause,
                    # its midpoint in the sentence before): into the VAD speech, as Whisper's
                    snap_to_speech(words, _speech_within(ctx.speech_regions, seg.start_sec,
                                                         seg.end_sec))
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
            why = reason if not loaded else (
                f"aligner {cfg.aligner_model!r} does not cover or could not align them"
            )
            if failed:
                why += "; it raised " + ", ".join(f"{k} on {n}" for k, n in sorted(failed.items()))
            state.no_timing, state.no_timing_why = untimed, why
        return out

    @staticmethod
    def _warn_untimed(ctx: Context, segments: list[SttSegment], state: _Pass) -> None:
        """STT_NO_WORD_TIMINGS for the aligner's untimed segments still in the transcript."""
        final = {id(s) for s in segments}
        left = [s for s in state.no_timing if id(s) in final]
        if left:
            langs = sorted({s.language for s in left})
            ctx.warn(
                "STT_NO_WORD_TIMINGS",
                f"stt: {len(left)} segment(s) in {', '.join(langs)} have no word timings "
                f"({state.no_timing_why}); word-based delivery metrics skip them",
            )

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

    @staticmethod
    def _check_labels(ctx: Context, segments: list[SttSegment], state: _Pass) -> None:
        """stt.text_language_check: a segment whose words are clearly another language's
        takes that language's label (``text_language``); the text is left as it is, and the
        seconds counted for its model move with the label."""
        own = distinctive_function_words(Lexicons(ctx.config.data_dir))
        if not any(own.values()):
            return
        routes = {r.label: r for r in state.used}
        for seg in segments:
            new = text_language(seg.text, seg.language, own)
            if new is None:
                continue
            ctx.warn(
                "STT_LANGUAGE_RELABELLED",
                f"stt: a segment labelled {seg.language!r} reads as {new!r} by its function "
                f"words; label {new!r}, text unchanged",
                seg.start_sec, seg.end_sec,
            )
            used = state.used.get(routes[seg.model]) if seg.model in routes else None
            if used is not None:
                sec = seg.end_sec - seg.start_sec
                left = used.get(seg.language, 0.0) - sec
                if left > 0.05:
                    used[seg.language] = left
                else:
                    used.pop(seg.language, None)
                used[new] = used.get(new, 0.0) + sec
            seg.language = new

    def _redecode_minority(
        self, ctx: Context, cfg: SttConfig, audio: np.ndarray, segments: list[SttSegment],
        state: _Pass,
    ) -> list[SttSegment]:
        """stt.redecode_minority: each run of ``minority_runs`` decoded again by the
        catch-all Whisper forced to the file's main language, when Whisper's detection on
        the run gives it at least ``stt.min_forced_language_prob``; the new segments
        replace the run's. A run whose decoding is empty or a loop stays as it was."""
        plan = minority_runs(segments)
        if plan is None:
            return segments
        main, runs = plan
        language = whisper_language(main)
        if language is None:
            return segments
        route = Route("whisper", cfg.model)
        model = self._model(ctx, cfg, route, state)
        if model is None:
            return segments
        digits = _digit_route(cfg, route)
        labels = {r.label: r for r in state.used}
        new: dict[int, list[SttSegment]] = {}
        for run in runs:
            old = [segments[i] for i in run]
            a, b = old[0].start_sec, old[-1].end_sec
            clip = _clip(audio, a, b)
            try:
                _top, _p, ranked = model.detect_language(clip, _STT_SR)
                heard = sum(float(p) for code, p in ranked if canonical_lang(str(code)) == main)
                if heard < cfg.min_forced_language_prob:
                    continue  # a switch Whisper hears clearly
                out = _whisper_decode(model, clip, language, cfg, digits)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: the run stays
                _empty_cuda_cache()
                continue
            if M.transcript_problem(out.text):
                continue
            chunk = Chunk(a, b, main, pieces=union_spans([(s.start_sec, s.end_sec) for s in old]))
            segs = _whisper_segments(out, chunk, main)
            if not segs:
                continue
            was = " ".join(s.text for s in old)
            ctx.warn(
                "STT_MINORITY_REDECODED",
                f"stt: {a:.1f}-{b:.1f} s was written in {old[0].language!r}, a language with "
                f"under {_CODE_SWITCH_MIN_SHARE:.0%} of the file's speech; decoded again in "
                f"{main!r}, which Whisper hears there at {heard:.2f}: "
                f"{was[:60]!r} -> {segs[0].text[:60]!r}",
                a, b,
            )
            for s in old:  # the seconds counted for the old decoding go with it
                used = state.used.get(labels[s.model]) if s.model in labels else None
                if used is not None:
                    left = used.get(s.language, 0.0) - (s.end_sec - s.start_sec)
                    if left > 0.05:
                        used[s.language] = left
                    else:
                        used.pop(s.language, None)
            new[run[0]] = self._accept_timed(route, segs, state)
        model = None  # the last reference to it: _release must be able to free it
        if cfg.unload_between_tiers:
            self._release(route)
        if not new:
            return segments
        dropped = {i for run in runs if run[0] in new for i in run}
        kept: list[SttSegment] = []
        for i, s in enumerate(segments):
            if i in new:
                kept.extend(new[i])
            elif i not in dropped:
                kept.append(s)
        kept.sort(key=lambda s: (s.start_sec, s.end_sec))
        return kept

    @staticmethod
    def _accept_timed(route: Route, segs: list[SttSegment], state: _Pass) -> list[SttSegment]:
        """A Whisper route's timed segments counted as its output and split (``_accept``
        without the aligner, which has run by then)."""
        out: list[SttSegment] = []
        for seg in segs:
            seg.model = route.label
            used = state.used.setdefault(route, {})
            used[seg.language] = used.get(seg.language, 0.0) + (seg.end_sec - seg.start_sec)
            out.extend(split_timed_segment(seg, seg.words) or [seg])
        return out

    @staticmethod
    def _relabel_spans(ctx: Context, info: S.LanguageInfo, segments: list[SttSegment]
                       ) -> S.LanguageInfo:
        """`relabel_spans`, each move warned (LANGUAGE_RELABELLED)."""
        new, moves = relabel_spans(info, segments)
        for span, lang, share, n in moves:
            ctx.warn(
                "LANGUAGE_RELABELLED",
                f"language: {span.start_sec:.1f}-{span.end_sec:.1f} s was heard as "
                f"{span.language!r} ({span.confidence:.2f}) but {share:.0%} of its {n} transcript "
                f"words are {lang!r}; labelled {lang!r}",
                span.start_sec, span.end_sec,
            )
        return new

    # -------------------------------------------------------------- reporting

    @staticmethod
    def _report_models(ctx: Context, state: _Pass) -> None:
        """pipeline_info.stt (the model with the most speech), .stt_models (all, with
        their languages) and, per language, the model that transcribed most of it."""
        if not state.used:
            return
        by_model: dict[tuple[str, str], tuple[Route, dict[str, float]]] = {}
        for route, by_lang in state.used.items():  # routes sharing a model: one model
            acc = by_model.setdefault((route.kind, route.model), (route, {}))[1]
            for lang, sec in by_lang.items():
                acc[lang] = acc.get(lang, 0.0) + sec
        infos = []
        for route, by_lang in by_model.values():
            info = _model_info(ctx.device, route)
            info.languages = sorted(by_lang)
            infos.append((sum(by_lang.values()), info))
        ctx.pipeline_info.stt_models = [i for _sec, i in infos]
        ctx.pipeline_info.stt = max(infos, key=lambda t: t[0])[1]
        best: dict[str, tuple[float, str]] = {}
        for route, by_lang in by_model.values():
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
    split_on_evidence: bool = False,
) -> list[Chunk]:
    """Every speech region, in chunks of at most `max_chunk_sec`, each for one route.

    Regions (merged where they overlap, clipped to the audio) longer than `max_chunk_sec`
    are cut into pieces (``split_long_region``). Each piece gets a language posterior and
    the first route that takes it (module docstring). Consecutive pieces are merged
    greedily while the chunk stays within `max_chunk_sec`, they share the route, and their
    span languages agree: equal for a route that forces the language, else either unknown.
    With `split_on_evidence` (Whisper's route check runs next) their posteriors must also
    overlap (``_MIN_EVIDENCE_OVERLAP``): speech the classifier cannot place is checked
    piece by piece, not merged with a neighbour in another language first (the check would
    hear the neighbour's language in both), and ``coalesce_chunks`` joins what Whisper heard
    alike. Without `routes` every piece goes to one Whisper route (chunks split at language
    spans).
    """
    duration = len(audio) / sr
    merged = union_spans(
        [(max(0.0, r.start_sec), min(duration, r.end_sec)) for r in regions]
    )
    routes = routes or [Route("whisper", "")]
    ends = [w.end_sec for w in windows]
    prior = file_posterior(windows) if file_prior > 0 else None
    pieces: list[_Piece] = []
    near = DiarIndex(diar)  # _speaker_at's candidates (review STB-03: every piece scanned all)
    for start, end in merged:
        for ps, pe in split_long_region(start, end, audio, sr, max_chunk_sec):
            lang = span_language(ps, pe, spans)
            post = piece_posterior(ps, pe, windows, ends, pooling=pooling)
            if post is not None and prior:
                post = with_prior(post, prior, file_prior)
            spk = _speaker_at(ps, pe, near.overlapping(ps, pe))
            pieces.append(_Piece(ps, pe, lang, post, post is not None, spk))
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
            and (not split_on_evidence or _evidence_agrees(cur.posterior, p.posterior))
        ):
            cur.end_sec = p.end_sec
            cur.pieces.append((p.start_sec, p.end_sec))
            cur.language = cur.language or p.language
        else:
            cur = Chunk(p.start_sec, p.end_sec, p.language, [(p.start_sec, p.end_sec)], p.route)
            chunks.append(cur)
        cur.add_evidence(p.posterior, p.end_sec - p.start_sec)
        if not p.own_evidence:
            cur.borrowed.append((p.start_sec, p.end_sec))
    return chunks


def _same_transcriber(a: Route, b: Route) -> bool:
    """Whether the two routes transcribe a chunk alike: one model, the language forced or not
    by both (they differ only in the languages they take)."""
    return _same_model(a, b) and a.force_language == b.force_language


def coalesce_chunks(
    chunks: list[Chunk], routes: list[Route], max_chunk_sec: float,
    detected: set[int] | frozenset[int] = frozenset(),
) -> list[Chunk]:
    """Neighbouring chunks (time order) merged when one model transcribes both alike, the
    merged chunk stays within `max_chunk_sec`, their languages agree as in ``plan_chunks``
    and their own evidence overlaps (``_own_evidence``, ``_MIN_EVIDENCE_OVERLAP``). The merged chunk
    keeps the earlier of the two routes in `routes` order (the Whisper tier over the
    catch-all) and pools both posteriors and Whisper detections. Chunks whose language
    Whisper detected (`detected`, their id()) stay as they are: their detections are kept
    per chunk."""
    order = {r: i for i, r in enumerate(routes)}
    out: list[Chunk] = []
    for c in chunks:
        cur = out[-1] if out else None
        if (
            cur is not None and cur.route is not None and c.route is not None
            and id(cur) not in detected and id(c) not in detected
            and _same_transcriber(cur.route, c.route)
            and c.end_sec - cur.start_sec <= max_chunk_sec
            and (cur.language == c.language if cur.route.force_language
                 else cur.language is None or c.language is None or cur.language == c.language)
            and _evidence_agrees(_own_evidence(cur), _own_evidence(c))
        ):
            route = min((cur.route, c.route), key=lambda r: order.get(r, len(routes)))
            merged = Chunk(cur.start_sec, c.end_sec, cur.language or c.language,
                           cur.pieces + c.pieces, route)
            merged.add_evidence(cur.posterior, cur._post_sec)
            merged.add_evidence(c.posterior, c._post_sec)
            merged.heard = _pool_heard(cur, c)
            merged.borrowed = cur.borrowed + c.borrowed
            merged.span_trusted = cur.span_trusted and c.span_trusted
            merged.span_doubted = cur.span_doubted and c.span_doubted
            out[-1] = merged
        else:
            out.append(c)
    return out


def _splittable(chunk: Chunk) -> bool:
    """Whether `chunk` holds both pieces with language evidence of their own and pieces whose
    evidence was borrowed (``MixedChunk``)."""
    return bool(chunk.borrowed) and len(chunk.borrowed) < len(chunk.pieces)


def split_borrowed(chunk: Chunk) -> list[Chunk]:
    """`chunk` cut into runs of consecutive pieces, those with language evidence of their
    own and those whose evidence was borrowed, each a chunk for the same route. A run with
    evidence keeps the chunk's language; a borrowed run has none (the model detects it).
    Both keep the chunk's evidence, so neither is split again (``_splittable``)."""
    borrowed = set(chunk.borrowed)
    runs: list[tuple[bool, list[tuple[float, float]]]] = []
    for piece in chunk.pieces:
        lent = piece in borrowed
        if runs and runs[-1][0] == lent:
            runs[-1][1].append(piece)
        else:
            runs.append((lent, [piece]))
    parts = []
    for lent, pieces in runs:
        part = Chunk(pieces[0][0], pieces[-1][1], None if lent else chunk.language, pieces,
                     chunk.route, heard=chunk.heard, borrowed=list(pieces) if lent else [])
        part.add_evidence(chunk.posterior, chunk._post_sec)
        parts.append(part)
    return parts


def _own_evidence(chunk: Chunk) -> dict[str, float] | None:
    """The chunk's own language evidence: Whisper's detection on it, else its language-ID
    posterior. Not its span language: a span runs from its first to its last trusted
    window, over the unclassified speech between, so English the classifier cannot place,
    between two Spanish utterances, is in a Spanish span."""
    return chunk.heard or chunk.posterior


def evidence_overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """The probability mass two language distributions share (1: the same, 0: disjoint)."""
    return sum(min(p, b.get(lang, 0.0)) for lang, p in a.items())


def _evidence_agrees(a: dict[str, float] | None, b: dict[str, float] | None) -> bool:
    return a is None or b is None or evidence_overlap(a, b) >= _MIN_EVIDENCE_OVERLAP


def _pool_heard(a: Chunk, b: Chunk) -> dict[str, float] | None:
    """Whisper's detections on two chunks, weighted by their speech; one alone if only one
    was checked."""
    parts = [(c.heard, sum(e - s for s, e in c.pieces)) for c in (a, b) if c.heard]
    if not parts:
        return None
    total = sum(w for _h, w in parts) or 1.0
    out: dict[str, float] = {}
    for heard, w in parts:
        for k, v in heard.items():
            out[k] = out.get(k, 0.0) + v * w / total
    return out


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
        return _geometric_pool(start, end, windows, ends, list(acc))
    return {k: v / total for k, v in acc.items()}


def _catch_all(chunk: Chunk, routes: list[Route]) -> bool:
    """Whether `chunk` is planned for the last route, the default Whisper that takes any
    language (not a per-language model or a tier chosen for its languages)."""
    return chunk.route is routes[-1] or chunk.route == routes[-1]


def _doubts_span(chunk: Chunk, file_langs: frozenset[str], dwell: float) -> bool:
    """Whether the chunk lies in a language-ID span, holds no more speech than `dwell`
    (``language_id.min_dwell_sec``: too short to have a span of its own) and its posterior
    gives the languages of the file's spans (`file_langs`) less than _SPAN_DOUBT: the
    classifier places a short piece in a language the file shows nowhere else (German as
    Luxembourgish or Yiddish). Not doubted: a chunk placed in another of the file's
    languages (Whisper heard German in English between German utterances, and that
    English came out in German), and a longer one, which can hold two languages of which
    Whisper's detection hears the one that dominates (a German utterance and an English
    one in one 19 s chunk the classifier took for Albanian: Whisper German 0.97)."""
    if chunk.language is None or chunk.posterior is None:
        return False
    if sum(e - s for s, e in chunk.pieces) > dwell:
        return False
    return sum(p for lang, p in chunk.posterior.items() if lang in file_langs) < _SPAN_DOUBT


def _span_choice(chunk: Chunk, heard: dict[str, float], share: float,
                 file_langs: frozenset[str], dwell: float) -> str | None:
    """The language a checked chunk that doubts its span (``_doubts_span``) takes, if any:
    the span language when Whisper's detection on it gives that language at least `share`
    of what it gives its top language (``stt.span_language_share``; 0: never) and more
    than the language the classifier gives the chunk most (both detectors hearing a switch
    keep it); failing that, on the same terms, the language of the file's spans
    (`file_langs`) Whisper gives most. The classifier misplaces 1-2 s of German as
    Luxembourgish, Yiddish or Czech, sure of it, where Whisper hears German, or is unsure
    with German near its top; on English between Spanish utterances Whisper gives Spanish
    a tenth of English or less. English inside a Korean (or German, Italian) span the
    classifier hears as Uzbek or Malay, which Whisper hears as English, a language of the
    file, takes English: by the product of the two opinions it came out in Romanian."""
    if share <= 0 or not heard or not _doubts_span(chunk, file_langs, dwell):
        return None
    assert chunk.language is not None and chunk.posterior is not None
    guess = max(chunk.posterior, key=chunk.posterior.get)
    top = max(heard.values())

    def near_top(lang: str) -> bool:
        p = heard.get(lang, 0.0)
        return p > 0 and p >= share * top and (lang == guess or p > heard.get(guess, 0.0))

    span = canonical_lang(chunk.language)
    if near_top(span):
        return span
    others = sorted(file_langs - {span}, key=lambda lang: -heard.get(lang, 0.0))
    return others[0] if others and near_top(others[0]) else None


def combine_opinions(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """Normalised product of two language posteriors over the languages either names (a
    language one of them leaves out counts as ``_POOL_FLOOR`` there). The languages go in
    a fixed order (a's, then b's new ones) so the sums do not depend on the hash seed."""
    langs = list(dict.fromkeys([*a, *b]))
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


def _geometric_pool(start, end, windows, ends, langs: list[str]) -> dict[str, float]:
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


def _same_model(a: Route, b: Route) -> bool:
    return (a.kind, a.model) == (b.kind, b.model)


def _keep_encoding(model, chunk: Chunk, route: Route, detector: Route, state: _Pass) -> None:
    """Keep the encoding language detection just made of `chunk` (``Whisper.kept_encoding``,
    in host memory) when `route`, the chunk's route, is the detection's own Whisper weights:
    detection's Whisper is released while the speech LLMs decode and loaded again for that
    route, which would encode the same samples again (opt-encrep, 2026-11-17: 5 of the quick
    meeting's 41 encodes, 1.1 s). At most _KEPT_ENCODINGS."""
    if (_same_model(route, detector) and len(state.encodings) < _KEPT_ENCODINGS
            and hasattr(model, "kept_encoding")):
        kept = model.kept_encoding()
        if kept is not None:
            state.encodings[(chunk.start_sec, chunk.end_sec)] = kept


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


def sparse_parts(
    chunk: Chunk, audio: np.ndarray, sr: int, part_sec: float,
    cuts: list[tuple[float, float]] | tuple[()] = (),
) -> list[Chunk]:
    """`chunk` in consecutive parts of at most `part_sec` and half the chunk's length, cut
    between its pieces, and before and after each stretch of `cuts` (``sparse_holes``);
    a piece longer than that is first cut at its quietest points (``split_long_region``).
    Each part keeps the chunk's language, route and evidence."""
    limit = min(part_sec, (chunk.end_sec - chunk.start_sec) / 2)
    pieces = [p for s, e in chunk.pieces for p in split_long_region(s, e, audio, sr, limit)]
    edges = {round(t, 6) for a, b in cuts for t in (a, b)}
    groups: list[list[tuple[float, float]]] = []
    for s, e in pieces:
        if (groups and e - groups[-1][0][0] <= limit
                and round(s, 6) not in edges and round(groups[-1][-1][1], 6) not in edges):
            groups[-1].append((s, e))
        else:
            groups.append([(s, e)])
    return [Chunk(g[0][0], g[-1][1], chunk.language, pieces=g, route=chunk.route,
                  posterior=chunk.posterior, heard=chunk.heard) for g in groups]


def sparse_holes(
    chunk: Chunk, segs: list[SttSegment], language: str, floor: float
) -> list[tuple[float, float]]:
    """The stretches of the chunk's speech (touching pieces joined) of at least
    _HOLE_MIN_SEC that hold fewer than `floor` units per second of the words in `segs`
    (each counted where its midpoint lies, by Whisper's own times). None in a chunk of
    one stretch: its rate is the chunk's, for the sparse check."""
    stretches = union_spans(chunk.pieces)
    if len(stretches) < 2:
        return []
    words = [w for seg in segs for w in seg.words]
    holes = []
    for a, b in stretches:
        if b - a < _HOLE_MIN_SEC:
            continue
        inside = " ".join(w.text for w in words if a <= (w.start_sec + w.end_sec) / 2 < b)
        if transcript_units(inside, language) < floor * (b - a):
            holes.append((a, b))
    return holes


def _chunk_rate(chunk: Chunk, segs: list[SttSegment]) -> tuple[str, int, float] | None:
    """(language, units, seconds of speech) of a decoded chunk, for the sparse check; None
    for a language Whisper does not know."""
    lang = segs[0].language if segs else chunk.language
    if not lang or whisper_language(lang) is None:
        return None
    speech = sum(e - s for s, e in chunk.pieces)
    return lang, transcript_units(" ".join(s.text for s in segs), lang), speech


def transcript_units(text: str, language: str | None) -> int:
    """How much `text` says: its words, or its letters and digits in a language written
    without spaces between words (Japanese, Chinese, Thai ...)."""
    if language in SCRIPTIO_CONTINUA:
        return sum(1 for ch in text if ch.isalnum())
    return len(text.split())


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


def minority_runs(
    segments: list[SttSegment], *, max_share: float = _CODE_SWITCH_MIN_SHARE,
    main_share: float = _MINORITY_MAIN_SHARE, max_sec: float = _MINORITY_MAX_SEC,
    gap: float = _MINORITY_GAP_SEC,
) -> tuple[str, list[list[int]]] | None:
    """(the file's main language, runs of indices into `segments`, sorted by start) to
    decode again in it: one language holds `main_share` of the transcribed speech (segment
    seconds), and a segment's language less than `max_share`. A run is consecutive segments
    in one such language, each less than `gap` after the one before, together at most
    `max_sec` long (a longer one is cut there; a single segment that long is left out).
    None when there is nothing to do."""
    sec: dict[str, float] = {}
    for s in segments:
        if s.text.strip():
            sec[s.language] = sec.get(s.language, 0.0) + max(0.0, s.end_sec - s.start_sec)
    total = sum(sec.values())
    if total <= 0:
        return None
    main = max(sec, key=lambda k: sec[k])
    if main == "und" or sec[main] < main_share * total:
        return None
    minor = {k for k, v in sec.items() if k not in (main, "und") and v < max_share * total}
    runs: list[list[int]] = []
    cur: list[int] = []
    for i, s in enumerate(segments):
        if s.language not in minor or not s.text.strip():
            if cur:
                runs.append(cur)
                cur = []
            continue
        if cur:
            prev = segments[cur[-1]]
            if (s.language != prev.language or s.start_sec - prev.end_sec >= gap
                    or s.end_sec - segments[cur[0]].start_sec > max_sec):
                runs.append(cur)
                cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    runs = [r for r in runs if segments[r[-1]].end_sec - segments[r[0]].start_sec <= max_sec]
    return (main, runs) if runs else None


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


def distinctive_function_words(lex: Lexicons) -> dict[str, frozenset[str]]:
    """Per language of _TEXT_CHECK_LANGUAGES, its function words (stopwords.json) that no
    other of those languages lists ("the", "der", "las"; not "in", "a", "die" / "de")."""
    words = {k: {w.lower() for w in lex.stopwords(k)} for k in _TEXT_CHECK_LANGUAGES}
    return {
        k: frozenset(w - set().union(*(v for j, v in words.items() if j != k)))
        for k, w in words.items()
    }


def _words_by_language(span: S.LanguageSpan, segments: list[SttSegment]) -> dict[str, float]:
    """Transcript words inside `span` per segment language: timed words by their midpoint,
    an untimed segment's words in proportion to its overlap with the span."""
    counts: dict[str, float] = {}
    for seg in segments:
        lang = canonical_lang(seg.language) if seg.language else "und"
        if lang == "und" or seg.end_sec <= span.start_sec or seg.start_sec >= span.end_sec:
            continue
        if seg.words:
            n = float(sum(span.start_sec <= 0.5 * (w.start_sec + w.end_sec) < span.end_sec
                          for w in seg.words))
        else:
            dur = seg.end_sec - seg.start_sec
            ov = min(seg.end_sec, span.end_sec) - max(seg.start_sec, span.start_sec)
            n = len(seg.text.split()) * (ov / dur if dur > 0 else 1.0)
        if n > 0:
            counts[lang] = counts.get(lang, 0.0) + n
    return counts


def relabel_spans(
    info: S.LanguageInfo, segments: list[SttSegment]
) -> tuple[S.LanguageInfo, list[tuple[S.LanguageSpan, str, float, int]]]:
    """`info` with every span whose transcript words are mostly one other language's
    (_SPAN_MIN_WORDS, _SPAN_MIN_SHARE; the labels ``stt.text_language_check`` left) moved to
    that language, its confidence then that share; neighbouring spans of one language joined;
    the span's share of the distribution moved with it (a language's share split over its
    spans by their length); the primary the largest share, its confidence the length-weighted
    mean of its spans' when it changed. Returns it with the moves (the old span, the new
    language, the share, the words); `info` itself when nothing moves."""
    moves: list[tuple[S.LanguageSpan, str, float, int]] = []
    spans: list[S.LanguageSpan] = []
    for sp in info.segments:
        counts = _words_by_language(sp, segments)
        total = sum(counts.values())
        best = max(counts, key=lambda k: counts[k]) if counts else None
        if (best is not None and best != canonical_lang(sp.language) and total >= _SPAN_MIN_WORDS
                and counts[best] >= _SPAN_MIN_SHARE * total):
            moves.append((sp, best, counts[best] / total, round(total)))
            sp = S.LanguageSpan(start_sec=sp.start_sec, end_sec=sp.end_sec, language=best,
                                confidence=counts[best] / total)
        spans.append(sp)
    if not moves:
        return info, []
    length: dict[str, float] = {}
    for sp in info.segments:
        length[canonical_lang(sp.language)] = (
            length.get(canonical_lang(sp.language), 0.0) + max(0.0, sp.end_sec - sp.start_sec))
    dist = {canonical_lang(k): v for k, v in info.distribution.items()}
    for sp, lang, _share, _n in moves:
        old = canonical_lang(sp.language)
        part = dist.get(old, 0.0) * (max(0.0, sp.end_sec - sp.start_sec) / length[old]
                                     if length.get(old) else 1.0)
        dist[old] = dist.get(old, 0.0) - part
        dist[lang] = dist.get(lang, 0.0) + part
    dist = {k: round(v, 4) for k, v in sorted(dist.items(), key=lambda kv: -kv[1]) if v > 5e-5}
    joined: list[S.LanguageSpan] = []
    for sp in spans:
        if joined and joined[-1].language == sp.language:
            a = joined[-1]
            da, db = a.end_sec - a.start_sec, sp.end_sec - sp.start_sec
            conf = (a.confidence * da + sp.confidence * db) / (da + db) if da + db > 0 else a.confidence
            joined[-1] = S.LanguageSpan(start_sec=a.start_sec, end_sec=max(a.end_sec, sp.end_sec),
                                        language=sp.language, confidence=conf)
        else:
            joined.append(sp)
    primary = max(dist, key=lambda k: dist[k]) if dist else info.primary
    confidence = info.primary_confidence
    if primary != canonical_lang(info.primary):
        mine = [(sp.end_sec - sp.start_sec, sp.confidence) for sp in joined if sp.language == primary]
        weight = sum(d for d, _c in mine)
        confidence = sum(d * c for d, c in mine) / weight if weight > 0 else confidence
    return S.LanguageInfo(
        primary=primary,
        primary_confidence=confidence,
        code_switching_detected=sum(v >= _CODE_SWITCH_MIN_SHARE for v in dist.values()) > 1,
        distribution=dist,
        segments=joined,
    ), moves


def text_language(text: str, label: str, own: dict[str, frozenset[str]]) -> str | None:
    """The language a segment's words clearly show when it is not `label`, else None: the
    language with the most of its own function words (`own`), when they are at least
    _TEXT_CHECK_MIN_HITS, _TEXT_CHECK_MIN_SHARE of the segment's _TEXT_CHECK_MIN_WORDS or
    more words, and more than _TEXT_CHECK_RATIO times the label's own."""
    words = [w.lower() for w in _TEXT_WORD.findall(text)]
    if len(words) < _TEXT_CHECK_MIN_WORDS:
        return None
    hits = {k: sum(w in v for w in words) for k, v in own.items()}
    best = max(hits, key=lambda k: hits[k])
    label = canonical_lang(label)
    if (best == label or hits[best] < _TEXT_CHECK_MIN_HITS
            or hits[best] < _TEXT_CHECK_MIN_SHARE * len(words)
            or hits[best] <= _TEXT_CHECK_RATIO * hits.get(label, 0)):
        return None
    return best


def _same_words(a: str, b: str) -> bool:
    """Whether two transcripts hold the same words, case and punctuation aside."""
    return re.findall(r"\w+", a.lower()) == re.findall(r"\w+", b.lower())


def _top_language(posterior: dict[str, float] | None) -> str | None:
    return max(posterior, key=lambda k: posterior[k]) if posterior else None


def _llm_language(route: Route, chunk: Chunk) -> str | None:
    """The language a speech-LLM route is told a chunk is in; None: the model decides."""
    return chunk.language if route.force_language else None


def _batch_size(cfg: SttConfig, route: Route, model) -> int:
    """Chunks of `route` to decode together (``_decode_ahead``): stt.llm_batch when set, else
    what the model asks for (``batch_ahead``: with the graph decoder more than one); 1 for
    Whisper and for a model without ``transcribe_many``."""
    if route.kind == "whisper" or not hasattr(model, "transcribe_many"):
        return 1
    if cfg.llm_batch is not None:
        return cfg.llm_batch
    ahead = getattr(model, "batch_ahead", None)
    return max(1, int(ahead())) if callable(ahead) else 1


def _decode_ahead(
    cfg: SttConfig, route: Route, model, chunks: list[Chunk], audio: np.ndarray,
    ahead: dict[int, M.LlmTranscript],
) -> bool:
    """Decode `chunks` together (the model's ``transcribe_many``) into `ahead`, by id(chunk);
    False when the batch failed (out of GPU memory, a model error), storing nothing: each
    chunk is then decoded alone in its turn, and fails or not as it did before. A single
    chunk is left to its turn (True)."""
    if len(chunks) < 2:
        return True
    try:
        outs = model.transcribe_many(
            [_clip(audio, c.start_sec, c.end_sec) for c in chunks], _STT_SR,
            languages=[_llm_language(route, c) for c in chunks], keywords=cfg.keywords,
            max_new_tokens=cfg.llm_max_new_tokens,
        )
    except Exception:  # noqa: BLE001 - the chunks go one at a time instead
        outs = None
    if outs is None:  # out of the except block: its traceback holds the batch's tensors
        _empty_cuda_cache()
        return False
    for c, out in zip(chunks, outs, strict=True):
        ahead[id(c)] = out
    return True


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


def _whisper_decode(model, clip: np.ndarray, language: str | None, cfg: SttConfig,
                    digits: bool = False, beat: float | None = None):
    """One chunk through ``stt_models.Whisper.transcribe``, without the subtitle credits
    Whisper writes where nobody says them (``stt.whisper_drop_fillers``); with `digits`, its
    spelled numbers as digits (``stt.spelled_numbers``). `beat`: the decoding is kept only
    when its mean log-probability is above this; under ``stt.alt_sample_floor`` one that
    cannot be comes back without text or log-probability."""
    extra = {}
    if beat is not None and cfg.alt_sample_floor and getattr(model, "bounds_alternatives", False):
        extra["beat"] = beat
    out = model.transcribe(
        clip, _STT_SR, language=language, beam_size=cfg.beam_size, keywords=cfg.keywords,
        word_timestamps=cfg.word_timestamps, **extra,
    )
    if cfg.whisper_drop_fillers:
        out = M.strip_whisper_fillers(out)
    return M.whisper_digits(out) if digits else out


def standard_letters(segments: list[SttSegment]) -> None:
    """Each segment in a language of ``orthography.languages()`` with its standard letters, in its
    text and its words' text and raw text (``stt.standard_letters``; one letter for another, so
    lengths and timings stay)."""
    langs = orthography.languages()
    for seg in segments:
        if seg.language not in langs:
            continue
        seg.text = orthography.standard_letters(seg.text, seg.language)
        for w in seg.words:
            w.text = orthography.standard_letters(w.text, seg.language)
            if w.raw is not None:
                w.raw = orthography.standard_letters(w.raw, seg.language)


def _fine_tune_route(cfg: SttConfig, route: Route) -> bool:
    """Whether `route` is one of ``stt.per_language_models`` (a Whisper fine-tune, as a rule)."""
    return route.kind == "whisper" and route.model in cfg.per_language_models.values()


def _digit_route(cfg: SttConfig, route: Route) -> bool:
    """Whether `route`'s spelled numbers become digits (``stt.spelled_numbers``)."""
    if cfg.spelled_numbers == "all":
        return route.kind == "whisper"
    return cfg.spelled_numbers == "per_language_models" and _fine_tune_route(cfg, route)


def _foreign_script(cfg: SttConfig, route: Route, out) -> str:
    """Why a ``per_language_models`` route's transcript `out` is not kept: letters outside its
    language's script (``stt.per_language_script_check``); "" when it is kept."""
    if not (cfg.per_language_script_check and _fine_tune_route(cfg, route) and out.language):
        return ""
    lang = canonical_lang(str(out.language))
    letters = numbers.foreign_letters(out.text, lang)
    return f"wrote letters outside the {lang!r} script ({letters!r})" if letters else ""


def _whisper_parts(
    model, cfg: SttConfig, route: Route, parts: list[Chunk], audio: np.ndarray, language: str
) -> list[SttSegment] | None:
    """The parts decoded one by one in `language` (canonical), as Whisper segments; None
    when one fails, looks like a decoding loop or holds letters outside its script (the one
    decoding of the chunk stands)."""
    out_segs: list[SttSegment] = []
    for part in parts:
        try:
            out = _whisper_decode(model, _clip(audio, part.start_sec, part.end_sec),
                                  whisper_language(language), cfg, _digit_route(cfg, route))
        except Exception:  # noqa: BLE001 - CUDA OOM, a model error: keep the one decoding
            _empty_cuda_cache()
            return None
        if M.transcript_problem(out.text) or _foreign_script(cfg, route, out):
            return None
        out_segs.extend(_whisper_segments(out, part, language))
    return out_segs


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


def _speech_within(regions, start: float, end: float) -> list[tuple[float, float]]:
    """The VAD speech inside [start, end] (each region overlapping it, clipped to it), else
    the span itself."""
    pieces = [(max(r.start_sec, start), min(r.end_sec, end)) for r in regions
              if r.end_sec > start and r.start_sec < end]
    return pieces or [(start, end)]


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
