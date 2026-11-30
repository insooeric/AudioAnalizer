"""Speech-to-text with word timestamps over every speech region, routed per piece of speech.

Coverage, routing and language are separate decisions:

- Coverage: ``ctx.speech_regions`` are merged into chunks of at most ``stt.max_chunk_sec``
  (the silences between them included), cut only at region boundaries; a region longer
  than that is cut at its quietest points. Speech in a language of
  ``stt.max_chunk_sec_by_language`` (one Whisper writes in so many tokens per second that a
  30 s chunk runs out of its decoder's 448) is held to that language's limit. Every chunk is transcribed; a chunk that cannot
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
  (``tiered``: ``stt.tiers``, by default Parakeet for 25 European languages (module
  ``parakeet``; the models of ``stt.second_readers`` read its clips too), a model of their own for
  Danish, Swedish, Norwegian, Georgian, Uzbek, Armenian, Belarusian, Kazakh, Arabic, Japanese and
  thirteen languages of India (module ``fastconformer``), Rumble-2-Flash for Greek, Turkish,
  Macedonian, Malay, Persian, Filipino, Afrikaans, Icelandic, Serbian, Maltese and Galician, then Whisper for Romanian, Swedish, Spanish,
  German, Italian, Japanese, Greek, Turkish and Macedonian, Qwen3-ASR for Portuguese, IBM Granite
  Speech, Qwen3-ASR, Whisper), then the default Whisper model,
  which takes anything. A Parakeet tier is left out when ``stt.keywords`` is set. A piece without windows of its own (too short
  to classify) takes, in this order: the posterior of the same diarized speaker's nearest
  classified piece within ``_FILL_SAME_SPEAKER_SEC``; its language span ({span language:
  1}); the posterior of the nearest classified piece. Consecutive pieces with one
  route form a chunk, so the router leaves a model at every switch and returns at the next:
  en -> ko -> en runs Parakeet -> Qwen3-ASR -> Parakeet. Nothing is sticky. What one language's
  model (Qwen3-ASR, Rumble, or one that knows that language only) writes of a file nearly all in it,
  it writes the short chunks of too that neither detector can place (``stt.short_in_main``,
  ``_in_main``).
- Clips: what Qwen3-ASR or Rumble reads is cut anew at the pauses (``recut_chunks``) and takes in
  a little of the recording beside it (``widen``); a Parakeet's clips are cut so from the start
  (``speech_clips``). The other models read the chunks as they are.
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
  speech intact; so does Parakeet, which names none (a chunk of it is labelled with the
  router's). Qwen3-ASR names one language per call and translates the rest into it:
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
  the English decoding of English is more probable than its Welsh translation. In a file
  whose main language (language ID) is written in an Indic script, neither moves a chunk
  onto another Indic-script language, which Whisper takes for one another
  (``stt.whisper_indic_main``): only toward the main language; likewise in a file whose main
  language is Slavic, Iberian Romance, Scandinavian or Malay (``_SIBLING_GROUPS``,
  ``stt.whisper_main_siblings``), onto another of its group, unless the detection hears
  another language of the group in most of the speech the file's language ID labelled main
  (``_doubted_main``: Spanish heard as Galician; STT_MAIN_LANGUAGE_DOUBTED). A chunk of the
  main language whose veto was set aside so is not decoded a second time, and a second
  decoding in a sibling is skipped only when the first is in the main language (a chunk
  without a label that Whisper decoded in Swahili still gets its Assamese one, which the
  minority redecode then writes in Hindi: probe-im). Nor do they, or Whisper's detection of
  a chunk without a label, move a chunk from the file's one of Hindi and Urdu
  (language ID gives a file one of them: ``language_id.same_speech_by_file``) onto the
  other, which is the same speech in another script.
- Labels: a segment's language is the one it was decoded in, then checked against its
  words (``stt.text_language_check``): when another language's own function words clearly
  dominate it (English, Spanish, French, German, Portuguese, Italian; ``text_language``),
  the label moves there and the text stays (STT_LANGUAGE_RELABELLED). A word usual in the
  label's language (usual_words.json: Danish "der", Dutch "we") is none of theirs. Whisper forced to a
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
  under 10 % of it (``minority_runs``) are decoded again, with the speech that goes on from
  them for up to 1.5 s (``_minority_window``, ``_speech_on``), by Whisper forced to the main
  language when its detection on the run, or on it with the 1.5 s, still gives that language
  ``stt.min_forced_language_prob``, or when both are Indic-script languages, which it takes
  for one another (``stt.minority_indic_siblings``; STT_MINORITY_REDECODED). Forced to the
  classifier's Dutch, Whisper translated Dutch-accented English ("bestel introduceer mezelf"); its
  hallucinated subtitle credits ("Teksting av Nicolai Winther") came out in Norwegian.

Backends (``stt_models``, all on Hugging Face transformers, weights from the HF cache
``models_dir/hub``, local files only when ``config.offline``: nothing is downloaded at
runtime):

- ``whisper``: ``stt_models.Whisper`` (WhisperForConditionalGeneration, float16 on CUDA,
  float32 elsewhere). One call per chunk (<= 30 s, one Whisper window): beam search with
  openai-whisper's temperature fallback, keywords as a prompt, word timings from the
  cross-attention of the alignment heads (DTW) with per-word probabilities, avg_logprob
  and no_speech_prob per chunk. DTW starts a word after a pause inside the silence before
  it, so each word is pulled into the VAD speech (``snap_to_speech``: the stretch it
  overlaps most; one spanning a pause, or mostly in it and within 0.2 s of the speech
  across it, goes to the side its sentence or clause gives, unless it is the only word in
  that stretch and the pause is under 1 s).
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
  Romanian segments are written with s and t comma-below, whichever form the model wrote,
  Indic ones with their own script's letters where the model wrote another Indic script's, and
  Serbian ones in Cyrillic (``stt.standard_letters``, ``text.orthography``); the text of a model
  that writes no sentence marks gets them (``stt.marks_model``, module ``marks``); with
  ``stt.whisper_script_suppress`` (off) a Whisper decode forced to an Indic language leaves
  out the tokens that start another Indic script's letter.
- ``granite`` / ``qwen3-asr``: speech-LLM ASR returning text, the language (Qwen3-ASR) and
  token scores; words are timed afterwards by the forced aligner (``stt.aligner``), or, by a
  model whose encoder carries a CTC head (Rumble-2-Flash, module ``ctc``), as they are read,
  without per-word confidence. Qwen3-ASR goes by what Rumble-2-Flash writes first
  (``stt.draft_model``, module ``drafts``): many tokens a pass, its own text. An alignment that raises (CUDA out of memory on a small
  GPU) is retried once, then by a CPU copy of the aligner. Text the aligner cannot time (a
  language it lacks: Qwen3-ASR's Hindi, Indonesian, Dutch, Finnish ...) is timed by the
  default Whisper model's alignment heads over that text (``stt.whisper_align_untimed``,
  ``stt.whisper_align_batch`` clips per encoder call; a Whisper the last route left loaded
  is used as it is and kept for the minority redecode);
  what neither times keeps ``words=[]`` (STT_NO_WORD_TIMINGS, naming why). A speech LLM can
  write a sentence said twice in a row once: its chunks are held to the same rate as
  Whisper's (``stt.sparse_redecode_llm``) and decoded again in parts by the same model.
  In a file whose main language is Slavic, Iberian Romance, Scandinavian or Malay
  (``_SIBLING_GROUPS``), a chunk Qwen3-ASR writes in another language of that group (Malay
  in an Indonesian file) is decoded again told the main language (by its draft, with
  others, where it has one), and that decoding is
  kept (``stt.llm_main_siblings``, STT_LANGUAGE_OVERRIDDEN); where the main language holds
  under _MINORITY_MAIN_SHARE of the file, only a chunk language ID hears more as the main
  language than as the one written.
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
import logging
import math
import re
import sys
import threading
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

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
from audioanalizer.pipeline.stages import (
    canary,
    ctc,
    fastconformer,
    marks,
    parakeet,
    readings,
    turboctc,
)
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.language_id import (
    _CODE_SWITCH_MIN_SHARE,
    SAME_SPEECH,
    Observation,
    build_language_info,
    canonical_lang,
    heard_as,
    undetermined_language,
)
from audioanalizer.schema import output as S
from audioanalizer.text import numbers, orthography
from audioanalizer.text.lexicons import Lexicons
from audioanalizer.text.tokenize import SCRIPTIO_CONTINUA, break_levels, sentence_ends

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
# snap_to_speech: a word mostly in the silence of a pause also reaches the stretch of
# speech across it when its own edge lies this close to it (the aligner and the VAD
# place the same onset ~0.1 s apart: AMI ES2004d "I" ended 0.09 s before its speech).
_TOUCH_SEC = 0.2
# snap_to_speech: a word alone in the stretch it overlaps most stays there whatever its
# punctuation only across a pause shorter than this (a VAD gap inside a word is short).
_HELD_PAUSE_SEC = 1.0
# stt.span_language_share: a chunk whose posterior gives the file's span languages less
# than this doubts its span, and Whisper's check runs on it whatever its route.
_SPAN_DOUBT = 0.5
# stt.text_language_check: the languages whose function words are weighed (each by the
# entries of its stopwords.json list that no other of these lists holds); a segment is
# relabelled when it has at least _TEXT_CHECK_MIN_WORDS words, at least
# _TEXT_CHECK_MIN_HITS and _TEXT_CHECK_MIN_SHARE of them another language's own, and
# more than _TEXT_CHECK_RATIO times as many as its label's own. Replayed on 783 segments
# of the German and Spanish bench runs with a dump: 29 of 44 wrong labels fixed, none
# broken; on 1,700 utterances of single-language runs nothing moves. A word that is usual in
# the label's language (usual_words.json, 44 languages) is none of another's, and one the
# other's list does not have counts as the label's own: of 8,378 transcripts of 20
# languages beside the six, 118 were relabelled without (Danish 48, Galician 18, Dutch and
# Norwegian 16 each), one with it; English under a wrong label is found in 0.90-0.94 of the
# utterances (0.94 without), German under a Danish one in 0.72 (0.89).
_TEXT_CHECK_LANGUAGES = ("en", "es", "fr", "de", "pt", "it")
_TEXT_CHECK_MIN_WORDS = 4
_TEXT_CHECK_MIN_HITS = 2
_TEXT_CHECK_MIN_SHARE = 0.2
_TEXT_CHECK_RATIO = 2.0
# reading_language: how much of their letters two readings are to share and the mean probability
# of either's words; or the function words either is to hold and that probability (det-short,
# 2026-11-24: of 1,938 pieces of seven English meetings language ID doubts 0.86, 0.92 of their
# seconds, and as English none of 357 pieces of 27 other languages; large-v3's detection hears 0.94
# and one of the 357 as English, 72 of those it hears elsewhere, Welsh or French, read as English).
# Read alike and surely, whatever the words: of 115 English pieces language ID hears as a language
# only a speech LLM has, 105; of 68 pieces in other languages heard so, one ("Venezuela.")
_READ_SAME = 0.7
_READ_SURE = 0.7
_READ_WORDS = 3
_READ_SURE_LONG = 0.6
# chunks to read (of them some _READ_FEW cost Whisper as long as the two models' loads)
_READ_FEW = 16
# ... and a speech LLM's of a file language ID is less sure of, at most this share of the speech
_READ_OTHERS = 0.1
# what Whisper's detection is asked first of a meeting's first pass (_rounds): its longest chunks
# and those this long
_HEARD_FEW = 16
_HEARD_SEC = 2.0
# a meeting language ID doubts is not the first pass's where the two leave more than this share of
# the seconds they read (and more than its other languages may have): English meetings' readings
# leave 5 to 18 % of them, those in other languages all (det-short)
_READ_LEFT = 0.5
# within_sound: digital silence is this long without a sample over 16-bit audio's last bit
_SILENT_SEC = 0.01
_SILENT = 2.0 ** -15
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
_NEARLY_ALL = 0.9  # of a file: a language that is taken for the main one is under 10 % (redecode_minority)
# OwnModel.reads: how long a piece of a file nearly all in its model's language the model reads
# whatever language ID hears in it, how long one in which it is surely (_STRAY_SURE) no other
# model's language, and how sure of one it must be of a longer piece (_STRAY_DIFFUSE). Language ID hears Turkish, Arabic or Albanian (0.92-1.00) in a second or two of
# Maltese, Lithuanian or Swedish; Whisper, asked about them, something else, and wrote them in Hebrew,
# Arabic or Swedish (route99x, 2026-11-25: of 8 FLEURS sets of 100 in Parakeet's languages 157 s in
# 86 pieces went to Whisper, of 9,613 s; the utterances it wrote something of were 460 errors through
# the pipeline, 335 by Parakeet alone). In the longer ones language ID gives no other language
# _STRAY_DIFFUSE (6 s of Czech: Belarusian 0.34, Polish 0.30) Whisper's detection, asked about them, heard
# the file's language in 733 of 799, another at 0.8 in 9 (detect-dump, 43 sets of 200, 2026-11-25).
# English in a piece a speech LLM would read is not its language's: it would write it in its own words
_STRAY_SEC = 2.0
_STRAY_DOUBT_SEC = 4.0
_STRAY_SURE = 0.9
_STRAY_DIFFUSE = 0.6
_STRAY_ENGLISH = 0.5
# stt.whisper_main_siblings' check (_doubted_main): Whisper's detection gives another language
# of the main language's group _MAIN_DOUBT_HEARD or more (and the main language under the veto's
# floor) in over _MAIN_DOUBT_SHARE of the seconds of speech labelled with the main language
_MAIN_DOUBT_SHARE = 0.5
_MAIN_DOUBT_HEARD = 0.5
_MINORITY_MAX_SEC = 10.0
_MINORITY_GAP_SEC = 1.0
# how far outside it, up to the segments around it, a run's clip can reach: its segments end
# with their last word, which a speech LLM's words timed by Whisper (the ones the aligner lacks)
# put short of the speech ("acquisitions operations," cut after "acquisitions", earnings22). The
# clip is the run and the VAD speech that goes on from it, pauses under _MINORITY_PAUSE_SEC
# aside: in silence Whisper writes a sentence of its own ("It doesn't look good at all.", AMI
# ES2004a), and speech before the run is the end of the segment before it (FLEURS ms: "adalah
# sikap" + "Sikap pasifism."). Whisper's detection is asked on the run first, then on the whole
# reach: one or two seconds say little (VoxPopuli German, a Czech run of 1.7 s, redecoded in
# German on the chunk's longer span before the timing came in), but the reach alone would leave
# a Dutch run Whisper hears as English on its own (AMI IHM TS3003c, "Yeah, for loading up the
# batteries."; 2026-11-24)
_MINORITY_REACH_SEC = 1.5
_MINORITY_PAUSE_SEC = 0.3
# Languages written in an Indic script (orthography.INDIC_SCRIPTS, Assamese, Sinhala), which
# Whisper's detection takes for one another: on FLEURS Tamil (arm new63) it heard Tamil speech
# as Kannada (0.70, Tamil 0.025), Malayalam (0.79), Sinhala (0.89) and Telugu (0.26)
_INDIC_SIBLINGS = frozenset(orthography.INDIC_SCRIPTS) | {"as", "si"}
# Other languages Whisper's detection takes for one another (stt.whisper_main_siblings), in
# Whisper's codes. FLEURS mk 200 (probe-tb, arm new73): 26 vetoes of Macedonian chunks onto
# Bulgarian, Russian, Slovak, Croatian, Slovenian, Bosnian or Czech (67 s) and 4 Bulgarian second
# decodings kept (55 s); those paths' words are 66 % errors against 16 % on the routed ones.
_SIBLING_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"be", "bg", "bs", "cs", "hr", "mk", "pl", "ru", "sk", "sl", "sr", "uk"}),
    frozenset({"ca", "es", "gl", "pt"}),
    frozenset({"da", "nn", "no", "sv"}),
    frozenset({"id", "jw", "ms", "su"}),
)
# One language to the classifier, under three names: Parakeet reads Croatian and Bosnian, Rumble Serbian
_SERBO_CROATIAN = frozenset({"bs", "hr", "sr"})
# Languages whose pieces Whisper's detection often takes for their sisters', each with what language ID
# takes it for. FLEURS Belarusian (100 utterances, 60 pieces) is 1.00 Belarusian to language ID and 0.40 to
# Whisper, which hears Russian or Ukrainian in 33 of them: 12, of 291 s, went to Whisper and to Parakeet.
# Russian is 0.48 Belarusian to language ID, and 0.000 to Whisper in each of 41 pieces; Serbian 0.75
# Serbian and 0.99 Serbian, Croatian and Bosnian, and 0.51 Serbian to Whisper.
_TAKEN_FOR_SISTERS = {"be": frozenset({"be"}), "sr": _SERBO_CROATIAN}
_BY_AND_LARGE = 0.2  # of what Whisper hears in a file of one of them
# What it hears less of there, the language's own model and the Parakeet that would read the sister say: how
# sure the one is of a token (log-probability) less how sure the other. FLEURS (conf-be, 2026-11-25):
# Belarusian -0.015 to 0.017 a session (in the two of twelve Whisper hears as Russian, at 0.00 and 0.2
# Belarusian, -0.014 and -0.015), Russian and Ukrainian -0.09 and -0.11; of two utterances together 97 of
# 100 and 1 of 100 are over this, of eight all and none.
_AS_SURE = -0.04
# stt.detect_few: what language ID takes so many of the chunks heard first for, and Whisper never hears, is
# no language of the file's
_ALIKE_LABELS, _NOT_HEARD = 3, 0.01
# The Turkic languages, which both detectors take for one another (``_takes_for``): FLEURS Uzbek heard
# as Kazakh at 1.0, by Whisper at 0.97
_TURKIC = frozenset({"az", "ba", "kk", "ky", "tk", "tr", "tt", "ug", "uz"})
# FLEURS Thai, 54 chunks of 115 s of 200 utterances heard as Lao (0.4-1.0), by Whisper as Thai in all
_TAI = frozenset({"lo", "th"})
# Others both detectors take for one another (route-zi, 2026-11-25, FLEURS 100, files of one language): Shona as
# Swahili (16 pieces; language ID 0.88-1.0, Whisper 0.55-0.99), which Whisper wrote; Sindhi as Punjabi or Urdu
# (13; 0.83-1.0, Whisper Punjabi 0.32-0.97 or Urdu 0.60-0.88), IndicConformer in Gurmukhi letters; Hebrew as
# Arabic (4; 0.94-1.0, Whisper 0.81-0.96), the Arabic FastConformer in Arabic letters.
_KIN = (frozenset({"sn", "sw"}), frozenset({"sd", "pa", "ur"}), frozenset({"ar", "he"}))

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
_BACKEND = {"whisper": "whisper", "granite": "granite", "qwen": "qwen3-asr",
            "parakeet": "parakeet"}
# The kinds of the routes that stand for stt.second_readers' models
_READERS = ("turboctc", "canary")
# Canary writes the language it is told: where less than this of its words and of the Parakeet's
# are the same, it has most likely translated speech in another one (English language ID heard as
# Dutch), or made its text up. Of 1,500 FLEURS utterances in its fifteen languages six fall
# short (45 words of 81 wrong by the Parakeet, 52 as one); from 0.4 to 0.5 the two as one are the
# better (33.9 % wrong, 50.8 % by the Parakeet).
_CANARY_ALIKE = 0.4


# ---------------------------------------------------------------------- routes


@dataclass(frozen=True)
class Route:
    """One model the router can send a chunk to."""

    kind: str  # "whisper" | "granite" | "qwen" | "parakeet" (in no queue: of _READERS, or "marks")
    model: str
    languages: frozenset[str] | None = None  # canonical codes; None: any language
    force_language: bool = True
    beam: int | None = field(default=None, compare=False)  # a Whisper's beams; None: stt.beam_size

    @property
    def label(self) -> str:
        """How the model is named in the output (segment ``stt_model``, language support):
        "granite:<repo>", "qwen3-asr:<repo>", "parakeet:<repo>", or the Whisper repo id /
        folder as it is."""
        prefix = {"granite": "granite:", "qwen": "qwen3-asr:", "parakeet": "parakeet:"}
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


def resolve_routes(cfg: SttConfig, ctx: Context | None = None) -> list[Route]:
    """Every route for `cfg`, best first; the default Whisper model is always last. With `ctx`, of
    its file: without the tiers whose languages language ID gives less of it than their
    ``file_share``."""
    routes = [
        Route("whisper", model_id, frozenset({canonical_lang(lang)}))
        for lang, model_id in cfg.per_language_models.items()
    ]
    if cfg.backend == "tiered":
        # Parakeet takes no keywords: with any, its pieces go to the tiers after it
        routes.extend(_tier_route(t, cfg) for t in cfg.tiers
                      if not (cfg.keywords and t.backend == "parakeet")
                      and (ctx is None or _file_speaks(ctx, t)))
    routes.append(Route("whisper", cfg.model))
    unique: list[Route] = []
    for r in routes:
        if r not in unique:
            unique.append(r)
    return unique


def _file_speaks(ctx: Context, tier: SttTier) -> bool:
    """Whether language ID gives the file ``tier.file_share`` of the tier's languages."""
    if not tier.file_share or tier.languages is None:
        return True
    return ctx.language is not None and _language_id_share(
        ctx, frozenset(map(canonical_lang, tier.languages))) >= tier.file_share


def meeting_route(ctx: Context) -> Route | None:
    """The route of the first pass's speech in stage speaker_stt's languages, for a file it
    will write as far as can be told before any transcript
    (``stt.target_speaker.first_pass_model`` and the settings beside it); None for any other
    file, where the tiers' models transcribe it."""
    from audioanalizer.pipeline.stages import speaker_stt  # it imports this module

    cfg = ctx.config.stt.target_speaker
    if cfg.first_pass_model is None or ctx.config.stt.backend != "tiered" or ctx.language is None:
        return None
    langs = frozenset(canonical_lang(x) for x in cfg.languages)
    least = min(cfg.first_pass_try_share, cfg.first_pass_min_share)
    if _language_id_share(ctx, langs) < max(least, 1e-9) or not speaker_stt.converses(ctx):
        return None
    whisper = cfg.first_pass_backend == "whisper"
    if any(whisper_language(lang) is None if whisper else lang not in parakeet.LANGUAGES
           for lang in langs):
        return None
    if not (speaker_stt.model_here(ctx) and speaker_stt.weights_here(ctx, cfg.first_pass_model)):
        return None
    return Route(cfg.first_pass_backend, cfg.first_pass_model, langs, whisper)


def _language_id_share(ctx: Context, langs: frozenset[str]) -> float:
    """Language ID's share of `langs` in the file."""
    assert ctx.language is not None
    return sum(p for lang, p in ctx.language.distribution.items() if canonical_lang(lang) in langs)


def _route_language(route: Route, posterior: dict[str, float] | None) -> str:
    """The language of `route` the posterior gives most (its first by name without one)."""
    assert route.languages
    return max(sorted(route.languages), key=lambda lang: (posterior or {}).get(lang, 0.0))


def _hears_route(cfg: SttConfig, route: Route, heard: dict[str, float]) -> bool:
    """Whether Whisper's detection gives the languages of `route` (``meeting_route``)
    ``stt.target_speaker.first_pass_min_heard`` or more."""
    assert route.languages
    return (sum(p for lang, p in heard.items() if lang in route.languages)
            >= cfg.target_speaker.first_pass_min_heard)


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
    if tier.backend == "parakeet":  # it cannot be told a language
        model = tier.model or cfg.parakeet_model
        own = fastconformer.language(model)
        return Route("parakeet", model, langs or (
            frozenset({own}) if own else parakeet.LANGUAGES), False)
    return Route("whisper", tier.model or cfg.model, langs, tier.force_language is not False,
                 tier.beam_size)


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


@dataclass
class _Decoded:
    """What a chunk's decode gave before its route's turn (``Stt._decode_on_detection``): its
    segments, or why it failed (`suspect`: what a SuspectTranscript carried), and the warnings it
    gave. Not the exception: its traceback holds the frames that hold the model."""

    segments: list[SttSegment] | None
    why: str = ""
    suspect: tuple[list[SttSegment], float, bool] | None = None
    warnings: list[S.Warning] = field(default_factory=list)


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
    # stt.second_readers' routes -> lang -> the seconds they read too
    second: dict[Route, dict[str, float]] = field(default_factory=dict)
    # the first pass of a file speaker_stt will write (``meeting_route``): its route; None elsewhere
    fast: Route | None = None
    # seconds of its chunks that may be left to other routes (stt.target_speaker.first_pass_min_share
    # of a file language ID doubts; None: any), and whether more are: nothing was decoded
    most_elsewhere: float | None = None
    elsewhere: bool = False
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
    # the file's main language when it is written in an Indic script (stt.whisper_indic_main)
    indic_main: str | None = None
    # stt.whisper_main_siblings: the file's main language and its _SIBLING_GROUPS group
    main_group: tuple[str, frozenset[str]] | None = None
    # stt.llm_main_siblings: the file's main language when it is in a _SIBLING_GROUPS group,
    # whether it holds _MINORITY_MAIN_SHARE of the file (else a chunk needs language ID's word
    # for it too), and id() of the chunks a speech LLM decoded again in it (their parts are
    # told it too)
    llm_main: str | None = None
    llm_main_sure: bool = False
    llm_forced: set[int] = field(default_factory=set)
    # id() of the chunks of a short file (_FEW_SEC) on a model of one language not English's, which
    # go to English's route where Whisper hears English (_short_file); of them those checked only for it
    short_english: set[int] = field(default_factory=set)
    short_only: set[int] = field(default_factory=set)
    # language_id.same_speech_by_file: the other language of a SAME_SPEECH pair -> the file's
    # one of it (Hindi -> Urdu in a file language ID labelled Urdu)
    same_speech: dict[str, str] = field(default_factory=dict)


def _indic_main(info) -> str | None:
    """stt.whisper_indic_main: language ID's primary language when it holds
    _MINORITY_MAIN_SHARE of the file's distribution and is written in an Indic script
    (_INDIC_SIBLINGS); else None."""
    if info is None or not info.distribution:
        return None
    main = canonical_lang(info.primary)
    share = sum(float(p) for k, p in info.distribution.items() if canonical_lang(k) == main)
    return main if main in _INDIC_SIBLINGS and share >= _MINORITY_MAIN_SHARE else None


def _same_speech(info) -> dict[str, str]:
    """language_id.same_speech_by_file: for each SAME_SPEECH pair of which the file's
    distribution holds one language and not the other, the other -> that one."""
    if info is None or not info.distribution:
        return {}
    have = {canonical_lang(k) for k in info.distribution}
    out: dict[str, str] = {}
    for a, b, _share in SAME_SPEECH:
        if a in have and b not in have:
            out[b] = a
        elif b in have and a not in have:
            out[a] = b
    return out


def _fold_same_speech(state: _Pass, posterior: dict[str, float]) -> dict[str, float]:
    """`posterior` with the mass of each language _Pass.same_speech maps moved to the
    file's language of its pair."""
    if not state.same_speech or not any(k in state.same_speech for k in posterior):
        return posterior
    out: dict[str, float] = {}
    for k, v in posterior.items():
        k = state.same_speech.get(k, k)
        out[k] = out.get(k, 0.0) + v
    return out


def _other_script(state: _Pass, language: str | None, of: str | None) -> bool:
    """Whether `language` is the other language of `of`'s SAME_SPEECH pair in this file
    (``_Pass.same_speech``): Whisper is not moved onto it."""
    if not state.same_speech or not language or not of:
        return False
    return state.same_speech.get(canonical_lang(language)) == canonical_lang(of)


def _main_group(info, need: float = _MINORITY_MAIN_SHARE) -> tuple[str, frozenset[str]] | None:
    """stt.whisper_main_siblings: language ID's primary language and its _SIBLING_GROUPS
    group, when it holds `need` of the file's distribution; else None."""
    if info is None or not info.distribution:
        return None
    main = canonical_lang(info.primary)
    share = sum(float(p) for k, p in info.distribution.items() if canonical_lang(k) == main)
    if share < need:
        return None
    group = next((g for g in _SIBLING_GROUPS if whisper_language(main) in g), None)
    return None if group is None else (whisper_language(main) or main, group)


def _alike(ctx: Context, check: Sequence[Chunk], few: int) -> tuple[list[Chunk], list[Chunk]]:
    """stt.detect_few: (the chunks of `check` heard first, those that may be as they are), in a file
    whose question is which of some sister languages (_SIBLING_GROUPS) it is in; else none and none.
    Those heard first are the longest of `few` parts of the file (an eighth of them when that is more);
    all there are, when they are few and of a language of _TAKEN_FOR_SISTERS."""
    info = ctx.language
    main = canonical_lang(info.primary) if few and info is not None and info.distribution else None
    group = next((g for g in _SIBLING_GROUPS if main in g), None)
    if group is None or sum(float(p) for k, p in info.distribution.items()
                            if canonical_lang(k) in group) < _MINORITY_MAIN_SHARE:
        return [], []

    def sec(c: Chunk) -> float:
        return c.end_sec - c.start_sec

    near = sorted((c for c in check if sum(
        p for k, p in (c.posterior or {}).items() if canonical_lang(k) in group) >= _MINORITY_MAIN_SHARE),
        key=lambda c: c.start_sec)
    if len(near) < 2 * few:
        return (near if main in _TAKEN_FOR_SISTERS else []), []
    few = max(few, len(near) // 8)
    first = [max(near[k * len(near) // few: (k + 1) * len(near) // few], key=sec) for k in range(few)]
    ids, others = {id(c) for c in near}, {id(c) for c in first}
    return first, [c for c in check if id(c) not in others and (id(c) in ids or sec(c) <= _STRAY_SEC)]


def _all_alike(main: str, heard: list[dict[str, float]]) -> tuple[str, dict[str, float]] | None:
    """stt.detect_few: the language, `main` or a sister of it, Whisper hears at _UNPLACED or more in
    every chunk heard first (in seven of eight, when it is what language ID hears too), and what it
    hears in those; else None."""
    tops = [max(h, key=h.get) for h in heard if h]
    top = max(dict.fromkeys(tops), key=tops.count) if tops else None
    if top is None or top != main and not _llm_sibling(main, top):
        return None
    of = [h for h in heard if h and max(h, key=h.get) == top and h[top] >= _UNPLACED]
    if len(of) < len(heard) - (len(heard) // 8 if top == main else 0):
        return None
    return top, {k: sum(h.get(k, 0.0) for h in of) / len(of) for k in dict.fromkeys(
        k for h in of for k in h)}


def _taken_for_sister(ctx: Context, main: str) -> bool:
    """Whether language ID gives the file to `main`, a language of _TAKEN_FOR_SISTERS."""
    kin = _TAKEN_FOR_SISTERS.get(main)
    return kin is not None and _language_id_share(ctx, kin) >= _TOLD_APART_SHARE


def _by_and_large(ctx: Context, main: str, heard: list[dict[str, float]]) -> dict[str, float] | None:
    """stt.detect_few, in a file language ID gives to a language of _TAKEN_FOR_SISTERS: what Whisper hears
    in the chunks heard first together, when that language is a fifth of it or more; else None."""
    heard = [h for h in heard if h]
    if not heard or not _taken_for_sister(ctx, main):
        return None
    mean = {k: sum(h.get(k, 0.0) for h in heard) / len(heard) for k in dict.fromkeys(k for h in heard for k in h)}
    return mean if mean.get(main, 0.0) >= _BY_AND_LARGE else None


def _doubted_main(
    main_group: tuple[str, frozenset[str]] | None, chunks: list[Chunk], floor: float,
) -> tuple[str, float, float] | None:
    """Whether Whisper hears the speech of a file of `main_group` (``_main_group``) in another
    of its languages: among `chunks` (``_detect_unknown``'s `check`: Whisper's detection of them
    is ``chunk.heard``) that language ID labels with the main language, those where the main
    language gets under `floor` (``stt.min_forced_language_prob``: the veto would fire) and a
    sibling at least _MAIN_DOUBT_HEARD hold over _MAIN_DOUBT_SHARE of their seconds. Language
    ID takes Spanish for Galician at 0.9 and over (VoxPopuli Spanish, session 0, 2026-11-23:
    292 s written in Galician, told it, the vetoes onto Spanish set aside; Whisper heard
    Spanish in them at 0.85-0.99, Galician under 0.1). (The sibling heard most, the seconds it
    was heard in, the seconds of those chunks), or None."""
    if main_group is None:
        return None
    main, group = main_group
    told = lost = 0.0
    heard_as: dict[str, float] = {}
    for c in chunks:
        if not c.heard or c.language is None:
            continue
        label = canonical_lang(c.language)
        if (whisper_language(label) or label) != main:
            continue
        sec = c.end_sec - c.start_sec
        told += sec
        by: dict[str, float] = {}
        for k, p in c.heard.items():
            code = whisper_language(canonical_lang(k)) or canonical_lang(k)
            by[code] = by.get(code, 0.0) + float(p)
        sib = max((g for g in group if g != main), key=lambda g: by.get(g, 0.0), default=None)
        if sib is not None and by.get(main, 0.0) < floor and by.get(sib, 0.0) >= _MAIN_DOUBT_HEARD:
            lost += sec
            heard_as[sib] = heard_as.get(sib, 0.0) + sec
    if told <= 0 or lost <= _MAIN_DOUBT_SHARE * told:
        return None
    top = max(heard_as, key=lambda k: heard_as[k])
    return top, lost, told


def _llm_main(info, need: float | None) -> str | None:
    """stt.llm_main_siblings: language ID's primary language when it holds `need` of the
    file's distribution and is in a _SIBLING_GROUPS group; else None."""
    if need is None or _main_group(info, need) is None:
        return None
    return canonical_lang(info.primary)


def _sure_of(ctx: Context, main: str) -> bool:
    """Whether language ID gives the file's `main` language half of the distribution or more, and
    _MINORITY_MAIN_SHARE together with the languages taken for it (Indonesian 0.77, Javanese
    0.23)."""
    assert ctx.language is not None
    near = frozenset(canonical_lang(k) for k in ctx.language.distribution if _takes_for(main, canonical_lang(k)))
    own = _language_id_share(ctx, frozenset({main}))
    return own >= 0.5 and own + _language_id_share(ctx, near) >= _MINORITY_MAIN_SHARE


def _sure_main(ctx: Context, routes: list[Route], cfg: SttConfig) -> tuple[str, Route] | None:
    """stt.short_in_main: language ID's primary language when it is sure of it (``_sure_of``) and
    its speech goes to Qwen3-ASR, Rumble, a Parakeet or a model of its own (``_one_language``), with
    that route; else None."""
    if not cfg.short_in_main or ctx.language is None or not ctx.language.distribution:
        return None
    main = canonical_lang(ctx.language.primary)
    if not _sure_of(ctx, main):
        return None
    route = next((r for r in routes if r.takes({main: 1.0}, cfg.max_unsupported_mass)), None)
    if route is None or route.kind not in ("qwen", "parakeet"):
        return None
    return main, route


@dataclass(frozen=True)
class OwnModel:
    """The main language of a file, the model that reads it (told its name, knowing no other, or
    naming what it hears), and whether language ID is sure of the file (``_sure_of``)."""

    language: str
    route: Route
    sure: bool
    max_sec: float  # stt.minority_max_sec
    others: frozenset[str] = frozenset()  # the file's other languages, not taken for it
    nearly: bool = False  # language ID gives it _NEARLY_ALL of the file
    apart: frozenset[str] = frozenset()  # its sisters with a model of their own (Spanish: Galician)
    family: bool = False  # it and the languages taken for it, those aside, hold _NEARLY_ALL of it

    def reads(self, piece: _Piece) -> bool:
        """Whether a piece of speech other routes would take goes to it: one whose posterior is
        half the main language's and, with the languages the classifier takes for it, 0.8 (Malay
        0.5, Indonesian 0.4), or in a file it is sure of a short one that is half theirs (Bengali
        as Assamese or Hindi) and not 0.2 another language's the file speaks; in a file nearly all in
        its language any that is 0.8 theirs (11 s of Tamil: Malayalam 0.97), and in one nearly all in those
        any of _STRAY_SEC, any of _STRAY_DOUBT_SEC that is not surely another's, and any in which no
        other has _STRAY_DIFFUSE (``_STRAY_SEC``). For Parakeet a short
        one that is half the main language's alone (Romanian 0.53, Persian 0.39): 2 s of it would
        load Qwen3-ASR; or, where it is sure of the file, one that is 0.7 its (14 s: Italian 0.72,
        Greek 0.20). A model of its own in Parakeet's place (Danish) reads any that is half its:
        Parakeet, which else would, reads the language worse. In a file nearly all in its language a
        Parakeet reads a longer one 0.8 its and its sisters' without a model of theirs, 0.3 its (12 s
        of Croatian: Bosnian 0.66)."""
        post = piece.posterior or {}
        main = post.get(self.language, 0.0)
        one = self.route.kind == "parakeet" and _one_language(self.route)
        if one:
            main = sum(p for k, p in post.items() if k in self.route.languages)  # no, nn
        both = main + sum(p for k, p in post.items() if _takes_for(self.language, k))
        if sum(p for k, p in post.items() if k in self.others) >= 0.2:
            return False
        sec = piece.end_sec - piece.start_sec
        if (self.nearly or self.family) and (
                self.route.kind == "parakeet" or post.get("en", 0.0) < _STRAY_ENGLISH):
            own = self.route.languages if self.route.kind == "parakeet" else {self.language}
            theirs = self.route.kind != "parakeet" or main >= 0.3 or sec <= _STRAY_DOUBT_SEC
            other = max((p for k, p in post.items() if k not in own and not (
                theirs and k not in self.apart and _takes_for(self.language, k))), default=0.0)
            if sec <= _STRAY_SEC or other < (_STRAY_SURE if sec <= _STRAY_DOUBT_SEC else _STRAY_DIFFUSE):
                return True
        short = self.sure and sec <= self.max_sec
        if self.route.kind == "parakeet" and (not one or _siblings(self.language)):
            least = 0.5 if one and _parakeet_s(self.route.languages) else 0.7
            sisters = sum(p for k, p in post.items()
                          if k not in self.apart and _takes_for(self.language, k))
            return (short and main >= 0.5 or self.sure and main >= least
                    or self.nearly and main >= 0.3 and main + sisters >= 0.8)
        return (main >= 0.5 or self.nearly) and both >= 0.8 or short and both >= 0.5


def _own_model(ctx: Context, routes: list[Route], cfg: SttConfig) -> OwnModel | None:
    """stt.short_in_main: the model of the file's main language (half of language ID's distribution
    or more) when it is told the language, is one of Qwen3-ASR's own or a Parakeet, or the model
    knows only it and it has no sibling Whisper's detection would be asked about (Galician); else
    None. A Whisper only as a tier of one language (``_own_language``: Bitig, ivrit.ai's): in a
    Hebrew file language ID hears Arabic in a few seconds here and there, which went to the Arabic
    FastConformer (Hebrew in Arabic letters) and to Whisper large-v3."""
    if not cfg.short_in_main or ctx.language is None or not ctx.language.distribution:
        return None
    main = canonical_lang(ctx.language.primary)
    share = _language_id_share(ctx, frozenset({main}))
    route = next((r for r in routes if r.takes({main: 1.0}, cfg.max_unsupported_mass)), None)
    if share < 0.5 or route is None or route.kind == "whisper" and not _own_language(route, cfg) or not (
            route.force_language or _own_language(route, cfg) and not _siblings(main)
            or route.kind == "qwen" and main in M.QWEN3_ASR_LANGUAGES
            or route.kind == "parakeet"):
        return None
    others = frozenset(map(canonical_lang, ctx.language.distribution)) - {main}
    if route.kind == "parakeet" and _one_language(route):
        share = _language_id_share(ctx, route.languages)  # no, nn
    apart = frozenset(x for x in _siblings(main) if route.kind == "parakeet" and next(
        r for r in routes if r.takes({x: 1.0}, cfg.max_unsupported_mass)) not in (route, routes[-1])
        and not {main, x} <= _SERBO_CROATIAN)
    kin = frozenset(x for x in others if x not in apart and _takes_for(main, x))
    return OwnModel(main, route, _sure_of(ctx, main), cfg.minority_max_sec,
                    frozenset(x for x in others if not _takes_for(main, x)), share >= _NEARLY_ALL, apart,
                    share >= 0.5 and share + _language_id_share(ctx, kin - (route.languages if _one_language(
                        route) else frozenset())) >= _NEARLY_ALL)


_UNPLACED = 0.5  # Whisper's detection: no language more probable than all the others together


def _in_main(chunk: Chunk, guess: dict[str, float], main: str, route: Route, cfg: SttConfig) -> bool:
    """stt.short_in_main: whether a chunk Whisper would write, or another model, of which Whisper
    is sure of nothing (under _UNPLACED; half a second of Tamil: Indonesian 0.25, for which
    Qwen3-ASR was loaded), (``chunk.heard``, its detection on it; `guess`, the classifier's) is
    taken for the file's `main` language all the same, and
    written by `route` with the speech around it: it holds at most ``stt.minority_max_sec`` of
    speech, the two detectors do not hear the same other languages (siblings of the main one
    aside, and the languages a Parakeet writes), and the route's model is told the language, is the
    language's own or a Parakeet, or Whisper hears it, or a sibling, or no language at _UNPLACED (a
    second of Hindi: Korean 0.24, Turkish 0.26)."""
    if (chunk.route is None or not chunk.heard
            or sum(e - s for s, e in chunk.pieces) > cfg.minority_max_sec
            or chunk.route.kind != "whisper" and (
                chunk.route == route or max(chunk.heard.values()) >= _UNPLACED)):
        return False
    own = {main} | {x for x in (*guess, *chunk.heard) if _takes_for(main, x)}
    if route.kind == "parakeet":
        own |= route.languages or frozenset()
    other = [{k: p for k, p in x.items() if k not in own} for x in (guess, chunk.heard)]
    if evidence_overlap(*other) >= _MIN_EVIDENCE_OVERLAP:
        return False  # a switch
    heard = chunk.heard.get(main, 0.0)
    return (route.force_language or route.kind == "parakeet" or _one_language(route)
            or 0.0 < heard >= cfg.min_forced_language_prob
            or _top_language(chunk.heard) in own or max(chunk.heard.values()) < _UNPLACED)


def _near_main(ctx: Context, routes: list[Route], cfg: SttConfig,
               doubted: tuple[str, float, float] | None) -> tuple[str, Route] | None:
    """stt.short_in_main: language ID's primary language of a file it holds half of, when it has
    sister languages (_SIBLING_GROUPS) (or the one Whisper hears in its place, `doubted`,
    ``_doubted_main``) and its speech does not go to Whisper, with its route; else None."""
    if not cfg.short_in_main:
        return None
    main = doubted[0] if doubted is not None else _llm_main(ctx.language, 0.5)
    main = canonical_lang(main) if main else None
    route = next((r for r in routes if main and r.takes({main: 1.0}, cfg.max_unsupported_mass)), None)
    return None if main is None or route is None or route.kind == "whisper" else (main, route)


def _heard_near(chunk: Chunk, guess: dict[str, float], main: str, lost: str | None = None,
                floor: float = 0.0) -> bool:
    """Whether the classifier places a chunk in a sister language of `main` (``_near_main``), or
    in `main` with a sister's share too large for its route (Spanish 0.75, Catalan 0.21), and
    Whisper, asked about it, hears `main` itself at _UNPLACED or more: Spanish read as Galician
    (VoxPopuli: 26 of 100 utterances, at Spanish 0.85-0.99 by Whisper). In a file doubted to be
    in `lost` (``_doubted_main``), a chunk it places there is `main`'s too where Whisper hears
    `main` most and `lost` under `floor` or half of that (half a second: Spanish 0.15, Dutch 0.14;
    Spanish 0.40, Galician 0.13)."""
    top = _top_language(guess)
    if not chunk.heard or top != main and not _llm_sibling(main, top):
        return False
    heard = chunk.heard.get(main, 0.0)
    if heard >= _UNPLACED or top == main == _top_language(chunk.heard):
        return True
    return (lost is not None and top == lost and _top_language(chunk.heard) == main
            and chunk.heard.get(lost, 0.0) < max(floor, heard / 2))


def _name_own(chunk: Chunk) -> None:
    """A Parakeet writes the languages it knows: a chunk on its route that lies in a span of another
    (Spanish in a span heard as Galician, which it goes to for what its own pieces are) gets the most
    probable of them, in which a second reader reads it and which is no minority to write again; on
    the route of a model of one language, that one (Norwegian is written in its Bokmål)."""
    route = chunk.route
    if route is None or route.kind != "parakeet" or chunk.language is None:
        return
    one = fastconformer.language(route.model)
    if one is not None:
        chunk.language = one
        return
    if not route.languages or not chunk.posterior or chunk.language in route.languages:
        return
    own = {k: p for k, p in chunk.posterior.items() if k in route.languages}
    if own:
        chunk.language = max(own, key=own.get)


def _untold_main(ctx: Context, routes: list[Route], cfg: SttConfig
                 ) -> tuple[str, frozenset[str]] | None:
    """``_main_group`` of a file language ID gives half or more to a language whose model knows no
    other and cannot be told one (Galician, of which Rumble would write Spanish in Galician words):
    whether Whisper hears a sister language in its place (``_doubted_main``) decides there too
    whose its chunks are."""
    group = _main_group(ctx.language, 0.5)
    if group is None:
        return None
    main = canonical_lang(ctx.language.primary)
    route = next((r for r in routes if r.takes({main: 1.0}, cfg.max_unsupported_mass)), None)
    return None if (route is None or route.force_language or not _one_language(route)
                    or _parakeet_s(route.languages)) else group


def _takes_for(main: str, language: str | None) -> bool:
    """Whether the detectors take `main` for `language`: both are written in an Indic script, both
    are Turkic, or Thai and Lao, or they are in one _SIBLING_GROUPS or _KIN group."""
    return language != main and (main in _INDIC_SIBLINGS and language in _INDIC_SIBLINGS
                                 or main in _TURKIC and language in _TURKIC
                                 or main in _TAI and language in _TAI
                                 or any(main in g and language in g for g in _KIN)
                                 or _llm_sibling(main, language))


def _heard_as_main(chunk: Chunk, main: str, named: str) -> bool:
    """Whether language ID gives `chunk` the file's `main` language over the `named` one (a
    speech LLM's): more of its posterior, or, without one, a label that is not `named`."""
    def mass(lang: str) -> float:
        return sum(float(p) for k, p in (chunk.posterior or {}).items()
                   if canonical_lang(k) == canonical_lang(lang))
    if chunk.posterior is None:
        return chunk.language is None or canonical_lang(chunk.language) != canonical_lang(named)
    return mass(main) > mass(named)


def _llm_sibling(main: str | None, language: str | None) -> bool:
    """Whether a speech LLM's `language` is another language of `main`'s _SIBLING_GROUPS
    group (Malay for Indonesian)."""
    if not main or not language or canonical_lang(language) == main:
        return False
    lang = canonical_lang(language)
    own, other = whisper_language(main) or main, whisper_language(lang) or lang
    return any(own in g and other in g for g in _SIBLING_GROUPS)


def _named_a_sibling(route: Route, state: _Pass, chunk: Chunk, segs: list[SttSegment]) -> bool:
    """Whether a speech LLM wrote `segs` of `chunk` in another language of the main one's group and it
    is for the main one it should be told (stt.llm_main_siblings)."""
    named = segs[0].language if segs else None
    return (_llm_sibling(state.llm_main, named) and _llm_knows(route, state.llm_main)
            # (else a file of both languages, and this chunk may be the other's)
            and (state.llm_main_sure or _heard_as_main(chunk, state.llm_main, named)))


def _llm_knows(route: Route, language: str | None) -> bool:
    """Whether a speech-LLM route's model can be told `language` (Qwen3-ASR has no
    Galician: a Galician file's chunks it writes in Portuguese stay as they are)."""
    known = {"qwen": M.QWEN3_ASR_LANGUAGES, "granite": M.GRANITE_SPEECH_LANGUAGES}
    return language is not None and language in known.get(route.kind, ())


def _off_indic_main(state: _Pass, language: str | None) -> bool:
    """Whether `language` is an Indic-script language other than the file's Indic main one
    (``_Pass.indic_main``): Whisper is not moved onto it."""
    if state.indic_main is None or not language:
        return False
    lang = canonical_lang(language)
    return lang in _INDIC_SIBLINGS and lang != state.indic_main


def _off_main_group(state: _Pass, language: str | None) -> bool:
    """Whether `language` is another language of the file's main language's _SIBLING_GROUPS
    group (``_Pass.main_group``): Whisper is not moved onto it."""
    if state.main_group is None or not language:
        return False
    main, group = state.main_group
    lang = whisper_language(canonical_lang(language)) or canonical_lang(language)
    return lang in group and lang != main


def _off_sibling(state: _Pass, language: str | None) -> bool:
    """``_off_indic_main`` or ``_off_main_group``."""
    return _off_indic_main(state, language) or _off_main_group(state, language)


def _sibling_main(state: _Pass, language: str | None) -> bool:
    """Whether `language` is the file's main language of stt.whisper_indic_main or
    stt.whisper_main_siblings (``_Pass.indic_main``, ``_Pass.main_group``)."""
    if not language:
        return False
    lang = canonical_lang(language)
    if state.indic_main is not None and lang == state.indic_main:
        return True
    return (state.main_group is not None
            and (whisper_language(lang) or lang) == state.main_group[0])


class Stt:
    name = "stt"
    requires = ("audio", "speech_regions", "language")
    provides = ("stt_segments", "language")  # fills ctx.language when LID deferred to Whisper

    def __init__(self) -> None:
        self._models: dict[tuple[str, ...], object] = {}
        # the detection pass's Whisper, kept loaded until _run_routes knows the models it needs: the
        # chunks of every route of the same weights are decoded on it (first, or ahead of their
        # routes' turn: _decode_on_detection) instead of on weights loaded again; any other model
        # releases it first (2026-11-16, 2026-11-24)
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
        fast = meeting_route(ctx)
        if fast is not None:
            from audioanalizer.pipeline.stages import speaker_stt  # it imports this module

            info = ctx.pipeline_info
            before = (len(ctx.warnings), ctx.language, info.language_id, ctx.stt_model_used)
            state = self._pass(ctx, cfg, audio, fast)
            lost = state.load_errors.get(fast)
            if lost is None and not state.elsewhere and speaker_stt.takes(ctx):
                return
            # its model is not to be had, or the file is not speaker_stt's after all (too much of it
            # in other languages): the tiers' models, as if this pass had not run
            n, ctx.language, info.language_id, ctx.stt_model_used = before
            info.stt, info.stt_models = None, []
            del ctx.warnings[n:]
            if not state.elsewhere:  # else the detection's Whisper, which the tiers' pass asks again
                self._release_idle()
            if lost is not None:
                ctx.warn("BACKEND_FALLBACK",
                         f"stt: {lost}; the first pass runs on the tiers' models instead")
        self._pass(ctx, cfg, audio)

    def _pass(self, ctx: Context, cfg: SttConfig, audio: np.ndarray, fast: Route | None = None
              ) -> _Pass:
        """The transcript of every speech region into the context. `fast`: the first pass of a
        file speaker_stt will write (``meeting_route``)."""
        spans = ctx.language.segments if ctx.language is not None else []
        file_langs = frozenset(canonical_lang(sp.language) for sp in spans)
        dwell = ctx.config.language_id.min_dwell_sec  # shorter speech has no span of its own
        routes = resolve_routes(cfg, ctx)
        if fast is not None:
            routes.insert(0, fast)
        if any(_digit_route(cfg, r) for r in routes) and not numbers.available():
            ctx.warn(
                "STT_NUMBERS_NOT_CONVERTED",
                f"stt: stt.spelled_numbers is {cfg.spelled_numbers!r} but text2num is not "
                "installed; numbers the fine-tuned Whisper models write as words stay words",
            )
        narrowed = any(r.languages is not None for r in routes)
        checking = narrowed and cfg.whisper_route_check and cfg.backend == "tiered"
        state = _Pass(fast=fast)
        asked = self._hear_unheard(ctx, cfg, routes, audio, state) if fast is None and checking else None
        if asked is not None:
            spans = ctx.language.segments
            file_langs = frozenset(canonical_lang(sp.language) for sp in spans)
        chunks = plan_chunks(
            ctx.speech_regions, spans, audio, _STT_SR, cfg.max_chunk_sec,
            windows=ctx.language_windows, routes=routes,
            max_unsupported_mass=cfg.max_unsupported_mass, diar=ctx.diar_segments,
            pooling=cfg.window_pooling, file_prior=cfg.file_language_prior,
            split_on_evidence=checking, max_sec_by_language=cfg.max_chunk_sec_by_language,
            own=_own_model(ctx, routes, cfg) if fast is None else None,
        )

        if fast is not None:
            assert fast.languages is not None
            least = cfg.target_speaker.first_pass_min_share
            if _language_id_share(ctx, fast.languages) < least:
                state.most_elsewhere = (1 - least) * sum(c.end_sec - c.start_sec for c in chunks)
        if cfg.whisper_indic_main:
            state.indic_main = _indic_main(ctx.language)
        if cfg.whisper_main_siblings:
            state.main_group = _main_group(ctx.language)
        state.llm_main = _llm_main(ctx.language, cfg.llm_main_siblings)
        state.llm_main_sure = _llm_main(ctx.language, _MINORITY_MAIN_SHARE) is not None
        if ctx.config.language_id.same_speech_by_file:
            state.same_speech = _same_speech(ctx.language)
        if narrowed:
            unknown = [c for c in chunks if c.posterior is None]

            def doubted(c: Chunk) -> bool:
                return (c.route != fast if fast is not None else _catch_all(c, routes)
                        or _own_language(c.route, cfg) and not _surely_mostly(ctx, c.route.languages)
                        or (cfg.span_language_share > 0 and _doubts_span(c, file_langs, dwell)))

            short = fast is None and _short_file(ctx)
            check = [c for c in chunks if c.posterior is not None and (
                doubted(c) or short and _not_english_s(c.route, cfg))] if checking else []
            state.short_english = {id(c) for c in check if short and _not_english_s(c.route, cfg)}
            state.short_only = {id(c) for c in check if not doubted(c)}
            others = [] if fast is not None or not checking else [
                c for c in chunks if c.route is not None and c.route.kind == "qwen"
                and c.posterior is not None and not any(c is x for x in check)]
            if asked is not None and (unknown or check or others):  # others take its place
                self._idle = None
                self._release(asked)
            read = self._read_first(ctx, cfg, chunks, [*unknown, *check], routes, audio, state,
                                    file_langs, others)
            if state.elsewhere:
                return state
            unknown = [c for c in unknown if id(c) not in read]
            check = [c for c in check if id(c) not in read]
            guessed = {id(c): c.posterior for c in check}  # the check makes new ones
            for some, doubtful in self._rounds(ctx, unknown, check, state):
                self._detect_unknown(ctx, cfg, some, audio, routes, state, check=doubtful,
                                     file_langs=file_langs, dwell=dwell)
            if state.most_elsewhere is not None and sum(
                    c.end_sec - c.start_sec for c in chunks if c.route != fast) > state.most_elsewhere:
                state.elsewhere = True
                return state
            for c in chunks if fast is not None else ():
                if c.route == fast:
                    c.language = _route_language(fast, c.posterior)
            doubted = _doubted_main(state.main_group, check, cfg.min_forced_language_prob)
            if doubted is not None:
                top, lost, told = doubted
                ctx.warn(
                    "STT_MAIN_LANGUAGE_DOUBTED",
                    f"stt: language ID gives the file {ctx.language.primary!r}, but "
                    f"{cfg.model!r} hears {top!r}, a language of the same group, in {lost:.1f} "
                    f"of the {told:.1f} s of its speech checked; the file's chunks are decoded in "
                    f"the language Whisper hears (stt.whisper_main_siblings is off for it)",
                )
                state.main_group, state.llm_main = None, None
            elif fast is None:
                doubted = _doubted_main(_untold_main(ctx, routes, cfg), check,
                                        cfg.min_forced_language_prob)
            near = _near_main(ctx, routes, cfg, doubted) if fast is None else None
            main = None if fast is not None else near if doubted is not None else _sure_main(
                ctx, routes, cfg)
            lost = None if doubted is None else canonical_lang(ctx.language.primary)
            for c in check if main or near else ():
                if near is not None and _heard_near(c, guessed[id(c)], near[0], lost,
                                                    cfg.min_forced_language_prob):
                    taken = near
                elif main is not None and _in_main(c, guessed[id(c)], *main, cfg):
                    taken = main
                else:
                    continue
                state.encodings.pop((c.start_sec, c.end_sec), None)
                if c.route != taken[1]:
                    state.rerouted.append((c.start_sec, c.end_sec, taken[1].label))
                c.language, c.route = taken
                c.posterior, c.heard, c.span_trusted = {c.language: 1.0}, None, True
            for c in chunks:
                _name_own(c)
            chunks = coalesce_chunks(chunks, routes, cfg.max_chunk_sec, state.detected,
                                     max_sec_by_language=cfg.max_chunk_sec_by_language)
            if fast is not None:
                chunks = merge_route(chunks, fast, cfg.max_chunk_sec)
            spans = {(c.start_sec, c.end_sec) for c in chunks}  # merged ones are other audio
            state.encodings = {k: v for k, v in state.encodings.items() if k in spans}
        if cfg.llm_cut_pause_sec is not None:
            chunks = recut_chunks(chunks, cfg.max_chunk_sec, cfg.llm_cut_pause_sec,
                                  cfg.llm_cut_speech_sec, state.detected,
                                  max_sec_by_language=cfg.max_chunk_sec_by_language)
        if cfg.llm_margin_sec > 0:
            widen([c for c in chunks if c.route is not None and c.route.kind == "qwen"], chunks,
                  audio, cfg.llm_margin_sec, cfg.max_chunk_sec)
        segments = self._run_routes(ctx, cfg, chunks, routes, audio, state)
        segments.extend(self._keep_repeated(ctx, cfg, state))
        segments.extend(self._align_untimed(ctx, cfg, audio, state))
        segments.sort(key=lambda s: (s.start_sec, s.end_sec))
        if cfg.text_language_check:
            self._check_labels(ctx, segments, state)
        if cfg.redecode_minority:
            segments = self._redecode_minority(ctx, cfg, audio, segments, state)
        self._release_idle()  # the Whisper kept for the alignment and the redecode
        if cfg.standard_letters:
            standard_letters(segments)
        if cfg.marks_model:
            segments = self._write_marks(ctx, cfg.marks_model, segments, state)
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
        return state

    # ---------------------------------------------------------------- routing

    def _run_routes(
        self, ctx: Context, cfg: SttConfig, chunks: list[Chunk], routes: list[Route],
        audio: np.ndarray, state: _Pass,
    ) -> list[SttSegment]:
        """Every chunk through its best route that loads, one route's model at a time."""
        queue: dict[Route, list[_Job]] = {}
        for chunk in chunks:
            cands = candidate_routes(chunk, routes, cfg.max_unsupported_mass)
            if state.fast is not None and cands[0] == state.fast:
                cands = [state.fast, routes[-1]]
            queue.setdefault(cands[0], []).append(_Job(chunk, cands))

        segments: list[SttSegment] = []
        loaded: Route | None = None  # the route whose model is still loaded
        if state.fast is not None or (self._idle is not None and self._idle.kind == "parakeet"):
            loaded = self._idle  # detection's model first: its chunks need no second load
        early = self._decode_on_detection(ctx, cfg, queue, routes, audio, state)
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
            done: list[tuple[_Job, list[SttSegment]]] = []
            left: list[_Job] = []  # still to decode
            for job in batch:
                got = early.pop(id(job), None)
                if got is None:
                    left.append(job)
                    continue
                ctx.warnings.extend(got.warnings)
                if got.segments is not None:
                    done.append((job, got.segments))
                else:
                    self._chunk_failed(ctx, job, route, queue, state, got.why, got.suspect)
            batch, model = left, None
            drafts: dict[int, M.Drafted] = {}  # id(chunk) -> what a smaller model writes for it
            heard: dict[int, M.Drafted] = {}  # ... whose frames the words of its parts are timed by
            timer = None  # times words by what that model heard
            if batch:
                drafts, timer = self._drafts(ctx, cfg, route, [j.chunk for j in batch], audio)
                model = self._model(ctx, cfg, route, state)
                if model is None:
                    for job in batch:
                        self._pass_on(job, route, queue, state)
                    if not done:
                        continue
                    batch = []
            ahead: dict[int, M.LlmTranscript] = {}  # id(chunk) -> its decode, made in a batch
            told: dict[int, M.LlmTranscript] = {}  # ... and told the main language (_told_ahead)
            if state.fast is not None and route == state.fast and route.kind == "whisper":
                ahead = _whisper_ahead(cfg, model, [j.chunk for j in batch], audio,
                                       cfg.target_speaker.first_pass_batch)
            elif batch and route.kind == "parakeet":
                mine = [j.chunk for j in batch]
                ahead = _parakeet_ahead(
                    cfg, route, model, mine, chunks, audio,
                    () if route == state.fast else self._readers(ctx, cfg, route, mine, state))
            elif drafts:
                mine = [j.chunk for j in batch]
                ahead = _drafted_ahead(cfg, route, model, mine, audio, drafts)
                told = self._told_ahead(cfg, route, model, mine, audio, drafts, ahead, state)
            # chunks decoded together; halved for the rest of the route when a batch fails
            size = _batch_size(cfg, route, model) if batch else 1
            i = 0
            while i < len(batch):
                job = batch[i]
                if size > 1 and id(job.chunk) not in ahead:
                    if cfg.llm_batch is None:  # one at a time once the graph decoder turned off
                        size = min(size, _batch_size(cfg, route, model))
                    if size > 1 and not _decode_ahead(
                            cfg, route, model,
                            [j.chunk for j in batch[i:i + size] if id(j.chunk) not in ahead],
                            audio, ahead):
                        size //= 2
                i += 1
                drafted = drafts.pop(id(job.chunk), None)
                try:
                    segs = self._decode(ctx, cfg, route, model, job.chunk, audio, state,
                                        ahead.pop(id(job.chunk), None), drafted,
                                        told.pop(id(job.chunk), None))
                    if drafted is not None and timer is not None:
                        _time_by_draft(cfg, timer, segs, drafted, job.chunk)
                        heard[id(job.chunk)] = drafted
                except MixedChunk as mix:  # its parts run next, on the model still loaded
                    parts = split_borrowed(job.chunk)
                    batch[i:i] = [_Job(p, job.candidates, set(job.failed)) for p in parts]
                    if drafted is not None:
                        drafts.update((id(p), x) for p in parts if (x := _part_heard(drafted, job.chunk, p)))
                    ctx.warn(
                        "STT_CHUNK_SPLIT",
                        f"stt: {route.label} {mix}; the chunk holds {len(job.chunk.borrowed)} "
                        f"piece(s) too short to classify, decoded again in {len(parts)} parts",
                        job.chunk.start_sec, job.chunk.end_sec,
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model bug: one chunk
                    _empty_cuda_cache()
                    self._chunk_failed(ctx, job, route, queue, state, *_failure(exc))
                    continue
                done.append((job, segs))
            if route != state.fast and (
                    route.kind == "whisper" and (cfg.sparse_redecode_ratio > 0
                                                 or cfg.sparse_hole_ratio > 0)
                    or route.kind != "whisper" and cfg.sparse_redecode_llm
                    and cfg.sparse_redecode_ratio > 0):
                self._redecode_sparse(ctx, cfg, route, model, done, audio, state, heard, timer)  # loads it if it must
            for job, segs in done:
                segments.extend(self._accept(cfg, route, segs, state))
                rate = _chunk_rate(job.chunk, segs)
                if rate is not None and rate[2] >= _SPARSE_MEDIAN_SPEECH_SEC:
                    state.rates.setdefault(rate[0], []).append(rate[1] / rate[2])
            model = None  # the last reference to it: _release must be able to free it
            loaded = route
            if cfg.unload_between_tiers and not any(_same_model(r, route) for r in queue):
                if not queue and self._keeps_whisper(cfg, route, state):
                    self._idle = route  # for _align_untimed, which releases it
                else:
                    self._release(route)
                loaded = None
        if self._idle is None or not self._keeps_whisper(cfg, self._idle, state):
            self._release_idle()
        return segments

    def _decode_on_detection(
        self, ctx: Context, cfg: SttConfig, queue: dict[Route, list[_Job]], routes: list[Route],
        audio: np.ndarray, state: _Pass,
    ) -> dict[int, _Decoded]:
        """The chunks of every route of detection's Whisper (``_idle``) decoded on it now, before
        the first route's model takes its place (else its 3 GB were released and loaded again for
        them, 1.05 s on the MSI): id() of the job -> what its decode gave. Nothing when the first
        route with chunks is one of them (it runs on that Whisper anyway), or in a meeting's first
        pass. A decode reads nothing that another route's decodes write; everything that does (the
        sparse check, what is passed on, the order of the segments and of the warnings) is left to
        the route's turn."""
        idle = self._idle
        if idle is None or idle.kind != "whisper" or state.fast is not None:
            return {}
        first = next((r for r in routes if r in queue), None)
        mine = [r for r in routes if r in queue and _same_model(r, idle)]
        if not mine or first is None or _same_model(first, idle):
            return {}
        model = self._model(ctx, cfg, mine[0], state)
        if model is None:
            return {}
        out: dict[int, _Decoded] = {}
        for route in mine:
            for job in queue[route]:
                n = len(ctx.warnings)
                try:
                    got = _Decoded(self._decode(ctx, cfg, route, model, job.chunk, audio, state))
                except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model bug: one chunk
                    _empty_cuda_cache()
                    got = _Decoded(None, *_failure(exc))
                got.warnings = ctx.warnings[n:]
                del ctx.warnings[n:]
                out[id(job)] = got
        return out

    def _chunk_failed(
        self, ctx: Context, job: _Job, route: Route, queue: dict[Route, list[_Job]], state: _Pass,
        why: str, suspect: tuple[list[SttSegment], float, bool] | None,
    ) -> None:
        """`route` failed on the job's chunk (``_failure``): on to its next candidate."""
        job.failed.add((route.kind, route.model))
        if suspect is not None:
            state.suspects.setdefault(id(job.chunk), (job.chunk, []))[1].append((route, *suspect))
        reason = f"{route.label}: {why}"
        nxt = self._pass_on(job, route, queue, state, reason)
        ctx.warn(
            "BACKEND_FALLBACK",
            f"stt: {reason}; "
            + (f"chunk passed to {nxt.label}" if nxt else "no model left for the chunk"),
            job.chunk.start_sec, job.chunk.end_sec,
        )

    @staticmethod
    def _keeps_whisper(cfg: SttConfig, route: Route, state: _Pass) -> bool:
        """Whether `route`, the last loaded, stays loaded for ``_align_untimed``: it is the
        default Whisper, which will time some of the text queued for timing (speech-LLM text
        in a Whisper language the forced aligner does not take, stt.whisper_align_untimed);
        unloaded, it would be loaded again for that (probe-wal, 2026-11-23)."""
        if not (cfg.whisper_align_untimed and _same_model(route, Route("whisper", cfg.model))):
            return False
        covered = cfg.aligner != "none"
        return any(not s.words and whisper_language(s.language) is not None
                   and not (covered and s.language in M.ALIGNER_LANGUAGES)
                   for s in state.untimed)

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
        draft: M.Drafted | None = None, told: M.LlmTranscript | None = None,
    ) -> list[SttSegment]:
        """The route's segments for the chunk, before ``_accept``. Raises what the model
        raises. `decoded`: a speech LLM's output for the chunk, decoded ahead in a batch;
        `draft`: a smaller one's, for it to go by (``_drafts``); `told`: its output told the
        file's main language (``_told_ahead``)."""
        clip = _clip(audio, chunk.start_sec, chunk.end_sec)
        if route.kind == "whisper":
            if route == state.fast:
                return self._meeting_chunk(ctx, cfg, model, route, clip, chunk, decoded)
            return self._whisper_chunk(ctx, model, route, clip, chunk, state)
        segs = self._llm_chunk(cfg, model, route, clip, chunk, decoded, draft=draft)
        if not _named_a_sibling(route, state, chunk, segs):
            return segs
        named = segs[0].language
        try:  # stt.llm_main_siblings: told the file's main language, that decoding kept
            again = self._llm_chunk(cfg, model, route, clip, chunk, told, language=state.llm_main)
        except Exception:  # noqa: BLE001 - SuspectTranscript, CUDA OOM: the first decoding stands
            _empty_cuda_cache()
            return segs
        if not again:
            return segs
        state.llm_forced.add(id(chunk))
        ctx.warn(
            "STT_LANGUAGE_OVERRIDDEN",
            f"stt: {route.model!r} wrote {chunk.start_sec:.1f}-{chunk.end_sec:.1f} s in "
            f"{named!r}, another language of the file's main language {state.llm_main!r}'s "
            f"group; decoded again told {state.llm_main!r}: {segs[0].text[:60]!r} -> "
            f"{again[0].text[:60]!r}",
        )
        return again

    def _redecode_sparse(
        self, ctx: Context, cfg: SttConfig, route: Route, model,
        done: list[tuple[_Job, list[SttSegment]]], audio: np.ndarray, state: _Pass,
        heard: dict[int, M.Drafted] | None = None, timer=None,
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
        (_SPARSE_KEEP_GAIN, _SPARSE_MIN_GAIN; STT_SPARSE_REDECODED), letters as well as
        words (``says_more``: words cut in two are no more). Speech that is only
        slower than the rest comes out the same in parts, and the one decoding stays. A
        sentence skipped beside well-decoded speech leaves the chunk's rate near the
        median, but the stretch it was said in holds next to none of the words
        (``sparse_holes``, ``stt.sparse_hole_ratio``): such a chunk is decoded again in
        parts cut before and after that stretch, kept when they hold _SPARSE_MIN_GAIN
        units more (one short sentence; a hole of noise comes out empty again). A chunk
        spanning less than _SPARSE_MIN_CHUNK_SEC is left as it is: parts that short get
        filler phrases. `model` None (its chunks were decoded ahead of the turn): loaded when a
        chunk is decoded again. A model that takes several chunks takes the parts of all of them
        together. `heard`: what `timer` times the parts' words by, by id(chunk)."""
        whisper = route.kind == "whisper"
        rows: dict[str, list[tuple[int, int, float]]] = {}  # language -> (index, units, s)
        again: list[tuple] = []  # the chunks to be decoded again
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
                part_sec = chunk_limit(cfg.sparse_part_sec, cfg.max_chunk_sec_by_language, lang)
                parts = sparse_parts(job.chunk, audio, _STT_SR, part_sec, cuts=holes)
                if len(parts) < 2:
                    continue
                if route.kind == "qwen" and cfg.llm_margin_sec > 0:
                    widen(parts, parts, audio, cfg.llm_margin_sec, cfg.max_chunk_sec,
                          (job.chunk.start_sec, job.chunk.end_sec))
                told = state.llm_main if id(job.chunk) in state.llm_forced else None
                again.append((i, n, sp, sparse, holes, parts, told, lang, median, source))
        if not again:
            return
        if model is None:
            model = self._model(ctx, cfg, route, state)
            if model is None:
                return
        decoded: dict[int, M.LlmTranscript] = {}
        size = _batch_size(cfg, route, model)
        if size > 1:
            for told in dict.fromkeys(x[6] for x in again):
                some = [part for x in again if x[6] == told for part in x[5]]
                for k in range(0, len(some), size):
                    _decode_ahead(cfg, route, model, some[k:k + size], audio, decoded, told)
        for i, n, sp, sparse, holes, parts, told, lang, median, source in again:
            job, segs = done[i]
            new = (_whisper_parts(model, cfg, route, parts, audio, lang) if whisper
                   else self._llm_parts(cfg, model, route, parts, audio, told, decoded))
            if new is None:
                continue
            text = " ".join(s.text for s in new)
            m = transcript_units(text, lang)
            # a hole beside well-decoded speech: a short sentence back is enough
            need = (max(n * _SPARSE_KEEP_GAIN + len(parts), n + _SPARSE_MIN_GAIN)
                    if sparse else n + _SPARSE_MIN_GAIN)
            if not says_more(" ".join(s.text for s in segs), text, lang, need):
                continue
            done[i] = (job, new)
            drafted = (heard or {}).get(id(job.chunk))
            for part in parts if drafted is not None else ():
                mine = _part_heard(drafted, job.chunk, part)
                if mine is not None:
                    _time_by_draft(cfg, timer, [s for s in new if s.start_sec == part.start_sec], mine, part)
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

    def _told_ahead(
        self, cfg: SttConfig, route: Route, model, chunks: list[Chunk], audio: np.ndarray,
        drafts: dict[int, M.Drafted], ahead: dict[int, M.LlmTranscript], state: _Pass,
    ) -> dict[int, M.LlmTranscript]:
        """stt.llm_main_siblings (``_decode``): those of the chunks read by their drafts (`ahead`)
        that come out as another language of the main one's group, read by them once more told the
        main language, several in a pass, by id(chunk); without the ones whose draft was told
        another language."""
        own: dict[int, M.Drafted] = {}
        for chunk in chunks if state.llm_main is not None else ():
            out = ahead.get(id(chunk))
            if out is None or canonical_lang(_drafted_in(route, chunk) or "") != state.llm_main:
                continue
            try:
                segs = self._llm_chunk(cfg, model, route, _clip(audio, chunk.start_sec, chunk.end_sec),
                                       chunk, out)
            except Exception:  # noqa: BLE001, S112 - SuspectTranscript, MixedChunk: not for _decode either
                continue
            if _named_a_sibling(route, state, chunk, segs):
                draft = drafts[id(chunk)]
                own[id(chunk)] = replace(draft, text=draft.text.rpartition("<asr_text>")[2])
        return _drafted_ahead(cfg, route, model, chunks, audio, own, state.llm_main) if own else {}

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
            if route.kind not in ("whisper", "parakeet") or (
                    route.kind == "whisper" and route != state.fast and _retime_whisper(cfg, seg)):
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

    def _drafts(
        self, ctx: Context, cfg: SttConfig, route: Route, chunks: list[Chunk], audio: np.ndarray,
    ) -> tuple[dict[int, M.Drafted], Callable | None]:
        """What stt.draft_model writes for the chunks of a Qwen3-ASR route that is about to load,
        for that model to go by (module ``drafts``), by id(chunk), and what times words by what it
        heard (``ctc.Timer``), in the languages the forced aligner does not cover; nothing for less
        than stt.draft_min_sec of them, without CUDA graphs, or when it cannot be loaded or
        fails: then the route's model writes a token at a time."""
        own = Route("qwen", cfg.draft_model or "")
        sec = sum(b - a for c in chunks for a, b in c.pieces)
        if (route.kind != "qwen" or not cfg.draft_model or route.model == cfg.draft_model
                or ctx.device != "cuda" or not cfg.graph_decode or cfg.llm_batch is not None
                or sec < cfg.draft_min_sec or (route.kind, route.model, ctx.device) in self._models):
            return {}, None
        languages = [_drafted_in(route, c) for c in chunks]
        timer = None
        try:
            small = self._load(ctx, own)
            got = small.drafts(
                [_clip(audio, c.start_sec, c.end_sec) for c in chunks], _STT_SR,
                languages=languages, told=[_llm_language(route, c) is not None for c in chunks],
                max_new_tokens=cfg.llm_max_new_tokens, say=cfg.draft_weight > 0,
                hear=[not _aligner_takes(cfg, lang) for lang in languages])
            timer = small.timer()
        except Exception as exc:  # noqa: BLE001 - not there, out of GPU memory: written without
            logging.getLogger(__name__).info("no drafts from %s: %s", cfg.draft_model, exc)
            got = []
        small = None  # the last reference to it: _release must be able to free it
        self._release(own)
        return {id(c): d for c, d in zip(chunks, got, strict=False) if d.text}, timer

    def _readers(
        self, ctx: Context, cfg: SttConfig, route: Route, chunks: list[Chunk], state: _Pass,
    ) -> Iterator[_Second]:
        """The models of stt.second_readers that read some of the Parakeet's `chunks`, one after
        the other: each is let go before the next one loads. None beside a model of one language
        (pkc-read, 2026-11-25: Canary's words make pianissimo's no better, with any weights)."""
        todo = [r for r in _reader_routes(cfg) if not _one_language(route) and any(
            r.takes(_read_as(r, c), cfg.max_unsupported_mass) for c in chunks)]
        for k, r in enumerate(todo):
            second = self._second_reader(ctx, r, route, state)
            if second is None:
                continue
            yield second
            for lang, sec in second.sec.items():
                read = state.second.setdefault(r, {})
                read[lang] = read.get(lang, 0.0) + sec
            if second.failed:
                ctx.warn("BACKEND_FALLBACK",
                         f"stt: second reader {r.model!r} failed ({second.failed}); "
                         f"{route.label}'s words stand alone there")
            second.model = second = None
            if k + 1 < len(todo) and cfg.unload_between_tiers:
                self._release(r)

    def _write_marks(
        self, ctx: Context, repo: str, segments: list[SttSegment], state: _Pass,
    ) -> list[SttSegment]:
        """`segments` with the sentence marks (module ``marks``) of those whose model writes none,
        split at the ends of the sentences. Where the model of the marks cannot be loaded or fails
        they stay as they are (BACKEND_FALLBACK)."""
        bare = [s for s in segments if marks.wanting(s)]
        if not bare:
            return segments
        route = Route("marks", repo)
        near = DiarIndex(ctx.diar_segments or [])
        why = ""
        try:
            marks.mark(bare, self._load(ctx, route),
                       lambda a, b: _speaker_at(a, b, near.overlapping(a, b)))
        except Exception as exc:  # noqa: BLE001 - not there, out of GPU memory, a model error
            why = f"{type(exc).__name__}: {exc}"
        self._release(route)
        if why:
            ctx.warn("BACKEND_FALLBACK", f"stt: sentence marks by {repo!r} unavailable ({why}); "
                                         "the text of the models that write none has none")
            return segments
        read = state.second.setdefault(route, {})
        for s in bare:
            read[s.language] = read.get(s.language, 0.0) + s.end_sec - s.start_sec
        out: list[SttSegment] = []
        for s in segments:
            out.extend(split_timed_segment(s, s.words) if marks.wanting(s) else [s])
        return out

    def _second_reader(
        self, ctx: Context, second: Route, route: Route, state: _Pass,
    ) -> _Second | None:
        """The model of `second`, one of stt.second_readers, beside the Parakeet of `route`; None
        when it cannot be loaded (warned once)."""
        if second in state.load_errors:
            return None
        try:
            return _Second(self._load(ctx, second), second)
        except _LOAD_ERRORS as exc:
            reason = f"{type(exc).__name__}: {exc}"
        state.load_errors[second] = reason
        ctx.warn("BACKEND_FALLBACK", f"stt: second reader {second.model!r} unavailable ({reason}); "
                                     f"{route.label}'s words stand alone")
        return None

    def _load(self, ctx: Context, route: Route):
        key = (route.kind, route.model, ctx.device)
        if key not in self._models:
            loader = {"whisper": M.Whisper, "granite": M.GraniteSpeech, "qwen": M.QwenAsr,
                      "parakeet": parakeet.Parakeet, "turboctc": turboctc.TurboCtc,
                      "canary": canary.Canary, "marks": marks.Marker}
            model = loader[route.kind].load(
                route.model, device=ctx.device, cache_dir=ctx.config.models_dir / "hub",
                offline=ctx.config.offline,
            )
            if hasattr(model, "graph_decode"):
                model.graph_decode = ctx.config.stt.graph_decode
            if hasattr(model, "sort_rows"):  # Granite, Qwen3-ASR
                model.sort_rows = ctx.config.stt.llm_sort_rows
            if hasattr(model, "draft_weight"):  # Qwen3-ASR
                model.draft_weight = ctx.config.stt.draft_weight
            if hasattr(model, "lagged_stop"):  # Whisper
                model.lagged_stop = ctx.config.stt.lagged_stop
            if hasattr(model, "loop_stop"):  # Whisper
                model.loop_stop = ctx.config.stt.loop_stop
                model.loop_ended = ctx.config.stt.loop_stop_ended
            if hasattr(model, "script_suppress"):  # Whisper
                model.script_suppress = ctx.config.stt.whisper_script_suppress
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
        keys = [k for k in self._models if k[:2] == (route.kind, route.model)
                or k[0] in _READERS and route.kind == "parakeet"]
        if not keys:
            return
        for k in keys:
            del self._models[k]
        M.forget_suppress_masks()
        gc.collect()
        _empty_cuda_cache()

    # ----------------------------------------------------- language detection

    def _hear_unheard(
        self, ctx: Context, cfg: SttConfig, routes: list[Route], audio: np.ndarray, state: _Pass,
    ) -> Route | None:
        """stt.hear_odia: whether a file language ID gives to Odia's neighbours is in Odia
        (``_unheard_among``); then the file's languages and their windows say so. The route of the
        model that was asked, which stays loaded, or None."""
        among = _unheard_among(ctx)
        route = next((r for r in routes if among and r.model == f"{fastconformer.INDIC}#{among[0]}"), None)
        own = next((r for r in routes if r.model == f"{fastconformer.INDIC}#{fastconformer.UNHEARD}"), None)
        if route is None or own is None:
            return None
        model = self._model(ctx, cfg, route, state)
        if not hasattr(model, "language_scores"):
            return None
        try:
            scores = model.language_scores(
                [_clip(audio, a, b) for a, b in _some_speech(ctx.speech_regions)], _STT_SR,
                [*among, fastconformer.UNHEARD])
        except Exception:  # noqa: BLE001 - out of GPU memory, a model error: as it was heard
            _empty_cuda_cache()
            scores = []
        if _surest_of(scores, fastconformer.UNHEARD):
            model.become(fastconformer.UNHEARD)
            self._models[(own.kind, own.model, ctx.device)] = self._models.pop(
                (route.kind, route.model, ctx.device))
            was, lid = ctx.language, ctx.config.language_id
            ctx.language, ctx.language_windows = heard_as(
                ctx.language_windows, _INDIC_HEARD, fastconformer.UNHEARD,
                min_confidence=lid.min_confidence, min_dwell_sec=lid.min_dwell_sec)
            if ctx.language.segments:
                ctx.extras.pop("language_from_stt", None)
            ctx.warn(
                "LANGUAGE_RELABELLED",
                f"language: language ID gives the file {was.primary!r} "
                f"({', '.join(f'{k} {p:.2f}' for k, p in list(was.distribution.items())[:3])}) and knows no "
                f"Odia, whose output layer is the surest of {fastconformer.INDIC!r} "
                f"({', '.join(f'{k} {m:.2f}' for k, m in _means(scores))}); labelled "
                f"{fastconformer.UNHEARD!r}",
            )
            route = own
        model = None
        if cfg.unload_between_tiers:
            self._idle = route
        return route

    def _read_first(
        self, ctx: Context, cfg: SttConfig, chunks: list[Chunk], asked: list[Chunk],
        routes: list[Route], audio: np.ndarray, state: _Pass, file_langs: frozenset[str],
        others: Sequence[Chunk] = (),
    ) -> set[int]:
        """stt.language_by_reading: the chunks of `asked`, which Whisper's detection would hear,
        whose language a Parakeet's and TurboCTC's readings show (``reading_language``),
        with that language as their evidence and on its route; their id(). In a meeting's first
        pass the language is its route's, and where they show too little of it the file is not the
        first pass's (``_Pass.elsewhere``); elsewhere one of the file's spans (`file_langs`) with
        no sibling (_SIBLING_GROUPS) among them or in the chunk's evidence (Galician reads as
        Spanish), in a file with speech on the Parakeet route, and only for a chunk language ID
        has evidence for. Where Whisper will hear some chunk anyway, _READ_FEW or more of them are
        to be read. The models stay loaded for the routes when nothing is left to ask.

        `others`: the chunks of a speech LLM's routes, read too in a file language ID is sure is in
        one of those languages (``_sure_of``), and the file's when the two write the same (with or
        without function words): else the LLM would be loaded for a sentence of English heard
        as Korean. They need not be many; what the readings do not show stays on its route. Of a
        file it is less sure of (English it hears as Welsh or Dutch in part) they are read for
        their function words, when they hold at most _READ_OTHERS of the speech and the Parakeet's
        route half of it, with what the readings put there."""
        route = state.fast or next(
            (r for r in routes if r.kind == "parakeet" and not _one_language(r)), None)
        if (not cfg.language_by_reading or route is None or route.kind != "parakeet"
                or route in state.load_errors):
            return set()
        turbo = next((r for r in _reader_routes(cfg) if r.kind == "turboctc"), None)
        if turbo is None:
            return set()
        own = distinctive_function_words(Lexicons(ctx.config.data_dir))
        langs = {x for x in turbo.languages or () if own.get(x) and x in (route.languages or ())}
        some = asked
        if state.fast is None:
            langs = {x for x in langs & file_langs if not _siblings(x) & file_langs}
            some = [c for c in asked if c.posterior is not None and any(
                _siblings_share(c, x) < cfg.max_unsupported_mass for x in langs)]
            if not any(c.route == route for c in chunks):
                return set()
        if len(asked) > len(some) < _READ_FEW:
            some = []
        main = None
        if others and langs and ctx.language is not None and ctx.language.distribution:
            main = canonical_lang(ctx.language.primary)
            if main not in langs or not _sure_of(ctx, main):
                main = None

        def sec(some):
            return sum(c.end_sec - c.start_sec for c in some)

        if main is not None:
            others = [c for c in others if _siblings_share(c, main) < cfg.max_unsupported_mass]
        elif others:
            may = {id(c) for c in some}
            if (sec(others) > _READ_OTHERS * sec(chunks)
                    or 2 * sec(c for c in chunks if c.route == route or id(c) in may) < sec(chunks)):
                others = []
        some = [*some, *others]
        if not langs or not some:
            return set()
        second = self._second_reader(ctx, turbo, route, state)
        if second is None:
            return set()
        model = self._model(ctx, cfg, route, state)
        if model is None:
            second = None
            self._release(turbo)
            return set()
        only = next(iter(langs)) if len(langs) == 1 else None
        lex = Lexicons(ctx.config.data_dir)
        small = {w for x in [*lex.fillers(only), *lex.backchannels(only)] for w in _read_words(x)
                 } if only else set()
        clips = [_clip(audio, *within_sound(audio, a, c.start_sec, c.end_sec, b))
                 for c, (a, b) in zip(some, with_margins(
                     some, chunks, len(audio) / _STT_SR, cfg.parakeet_margin_sec), strict=True)]
        size = max(1, _batch_size(cfg, route, model))
        try:
            first = [t for k in range(0, len(clips), size) for t in model.transcribe_many(
                clips[k:k + size], _STT_SR, languages=[None] * len(clips[k:k + size]), keywords=[],
                max_new_tokens=cfg.llm_max_new_tokens)]
            words = second.model.read(clips, _STT_SR)
        except Exception:  # noqa: BLE001 - out of GPU memory, a model error: Whisper hears them
            first, words = [], []
            _empty_cuda_cache()
        model = second = None  # the last references: _release must be able to free them
        read: set[int] = set()
        told = {id(c) for c in others}
        for chunk, t, ws in zip(some, first, words, strict=False):
            if (id(chunk) in told and main is None  # the last ones: the asked ones are read
                    and 2 * sec(c for c in chunks if c.route == route) < sec(chunks)):
                break
            lang = reading_language(t.words or [], ws, own, only, small,
                                    main if id(chunk) in told else None)
            if lang not in langs or (state.fast is None
                                     and _siblings_share(chunk, lang) >= cfg.max_unsupported_mass):
                continue
            chunk.language, chunk.heard, chunk.span_trusted = lang, None, True
            chunk.posterior = {lang: 1.0}
            chunk.route = state.fast or next(
                r for r in routes if r.takes(chunk.posterior, cfg.max_unsupported_mass))
            read.add(id(chunk))
        if first and state.most_elsewhere is not None:
            left = sum(c.end_sec - c.start_sec for c in asked if id(c) not in read)
            state.elsewhere = left > max(
                state.most_elsewhere, _READ_LEFT * sum(c.end_sec - c.start_sec for c in asked))
        if cfg.unload_between_tiers:
            if any(id(c) not in read for c in asked):  # Whisper takes their place
                self._release(route)
            else:
                self._idle = route
        return read

    @staticmethod
    def _rounds(ctx: Context, unknown: list[Chunk], check: list[Chunk], state: _Pass):
        """The chunks for ``_detect_unknown``, (without, with) language-ID evidence: all at once,
        or, in a meeting's first pass, the _HEARD_FEW longest and those of _HEARD_SEC or more first
        and the others only when one of those is not the pass's. What the two readings
        (``_read_first``) leave of a meeting is speakers over one another and its "yeah" and "mm":
        of EN2002a 72 pieces of 366, 46 of them under 2 s, and Whisper heard each in English, at
        0.16 s a piece."""
        fast = state.fast
        by_length = sorted([*unknown, *check], key=lambda c: c.start_sec - c.end_sec)
        first = {id(c) for k, c in enumerate(by_length)
                 if k < _HEARD_FEW or c.end_sec - c.start_sec >= _HEARD_SEC}
        if fast is None or len(first) == len(by_length) or ctx.extras.get("language_from_stt"):
            yield unknown, check
            return
        yield ([c for c in unknown if id(c) in first], [c for c in check if id(c) in first])
        asked = [c for c in by_length if id(c) in first]
        left = [c for c in by_length if id(c) not in first]
        if state.most_elsewhere is not None and sum(
                c.end_sec - c.start_sec for c in asked if c.route != fast) > state.most_elsewhere:
            return  # not a meeting of the pass's
        if any(c.route != fast for c in asked):
            yield ([c for c in unknown if id(c) not in first],
                   [c for c in check if id(c) not in first])
            return
        for c in left:
            lang = _route_language(fast, c.posterior)
            if c.posterior is None:
                c.add_evidence({lang: 1.0}, c.end_sec - c.start_sec)
                state.detected.add(id(c))  # as one asked: coalesce_chunks leaves it
            else:
                c.posterior, c.heard, c.span_trusted = {lang: 1.0}, None, True
            c.language, c.route = lang, fast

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
        passes is forced to that language instead of the span's (still vetoed and rescored).

        It stops where ``_Pass.most_elsewhere`` seconds of them went to other routes."""
        if not chunks and not check:
            return
        whisper_route = Route("whisper", cfg.model)
        model = self._model(ctx, cfg, whisper_route, state)
        if model is None:
            return
        ahead = bool(getattr(model, "detects_ahead", False))
        # stt.detect_batch / stt.detect_sdpa: the clips go to detect_languages in groups (the next group's features
        # made while the GPU encodes one); it keeps no encoding, so _keep_encoding keeps none of them
        many = callable(getattr(model, "detect_languages", None))
        size = max(1, int(getattr(model, "detect_batch", 1))) if many else 1
        many = many and (size > 1 or bool(getattr(model, "detect_sdpa", False)))
        found: dict[int, object] = {}  # index in `asked` -> detect_languages' result, or what it raised
        # stt.detect_few: id(chunk) -> its detection, or what is taken for it
        given = (self._heard_first(ctx, cfg, model, check, audio, size, routes, state)
                 if many and state.fast is None else {})
        asked = [c for c in (*chunks, *check) if id(c) not in given]  # in the order detected
        place = {id(c): k for k, c in enumerate(asked)}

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

        def detect(chunk: Chunk):
            if id(chunk) in given:
                return given[id(chunk)]
            k = place[id(chunk)]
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

        elsewhere = 0.0

        def unless_lost(some: list[Chunk] | tuple[()]):
            """`some`, until too much of a meeting is not the first pass's (most_elsewhere)."""
            nonlocal elsewhere
            for c in some:
                if state.most_elsewhere is not None and elsewhere > state.most_elsewhere:
                    return
                yield c
                if c.route != state.fast:
                    elsewhere += c.end_sec - c.start_sec

        for chunk in unless_lost(chunks):
            try:
                lang, prob, probs = detect(chunk)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: no detection for it
                _empty_cuda_cache()
                continue
            posterior: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                if float(p) >= _DETECTION_FLOOR:
                    c = canonical_lang(str(code))
                    posterior[c] = posterior.get(c, 0.0) + float(p)
            if state.fast is not None and _hears_route(cfg, state.fast, posterior):
                posterior = {_route_language(state.fast, posterior): 1.0}
            if state.same_speech:  # language_id.same_speech_by_file: the file's script
                posterior = _fold_same_speech(state, posterior)
                top = state.same_speech.get(canonical_lang(str(lang)))
                if top is not None:
                    lang, prob = top, posterior.get(top, float(prob))
            chunk.add_evidence(posterior, chunk.end_sec - chunk.start_sec)
            chunk.route = next(r for r in routes if r.takes(posterior, cfg.max_unsupported_mass))
            _keep_encoding(model, chunk, chunk.route, whisper_route, state)
            top = canonical_lang(str(lang))
            state.detections.extend((s, e, top, float(prob)) for s, e in chunk.pieces)
            state.detected.add(id(chunk))
            state.detector = state.detector or cfg.model
            if float(prob) >= ctx.config.language_id.min_confidence and chunk.language is None:
                chunk.language = top  # Whisper need not detect it a second time
        for chunk in unless_lost(check):
            try:
                lang, prob, probs = detect(chunk)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: the route stands
                _empty_cuda_cache()
                continue
            heard: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                c = canonical_lang(str(code))
                heard[c] = heard.get(c, 0.0) + float(p)
            heard = _fold_same_speech(state, heard)
            assert chunk.posterior is not None
            if id(chunk) in state.short_english and heard.get("en", 0.0) >= _HEARS_ENGLISH:
                # a file of a few seconds on a model of one language that is not English's
                # (_FEW_SEC): Whisper hears English in it, as it does in a sentence of English
                # the classifier is sure is Luxembourgish or Maltese, or Belarusian or Danish in
                # a piece it is asked about anyway
                chunk.posterior, chunk.heard, chunk.language = {"en": 1.0}, None, "en"
                chunk.span_trusted = True
                route = next(r for r in routes if r.takes(chunk.posterior, cfg.max_unsupported_mass))
                _keep_encoding(model, chunk, route, whisper_route, state)
                state.rerouted.append((chunk.start_sec, chunk.end_sec, route.label))
                chunk.route = route
                continue
            if id(chunk) in state.short_only:
                continue  # checked only for English: its route stands
            if state.fast is not None and _hears_route(cfg, state.fast, heard):
                # a file speaker_stt will write: its language, for all the classifier says
                chunk.language = _route_language(state.fast, heard)
                chunk.posterior, chunk.heard = {chunk.language: 1.0}, None
                chunk.span_trusted = True
                chunk.route = state.fast
                continue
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
            elif _catch_all(chunk, routes) or _own_language(chunk.route, cfg):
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

    def _heard_first(
        self, ctx: Context, cfg: SttConfig, model, check: Sequence[Chunk], audio: np.ndarray, size: int,
        routes: list[Route], state: _Pass,
    ) -> dict[int, tuple[str, float, list[tuple[str, float]]]]:
        """stt.detect_few: what Whisper's detection hears in the few chunks of `check` heard first
        (``_alike``), and, when they are alike (``_all_alike``), what is taken for what it hears in
        the others of the file's language and the one heard, by id(chunk); in a file of a language
        Whisper often mistakes (``_by_and_large``) what it hears in all of them, or that language when
        its own model says so (``_as_sure``), for each that the model of that language would read."""
        first, others = _alike(ctx, check, ctx.config.stt.detect_few)
        clips = [_clip(audio, c.start_sec, c.end_sec) for c in first]
        given: dict[int, tuple[str, float, list[tuple[str, float]]]] = {}
        try:
            for k in range(0, len(first), size):
                given.update(zip(map(id, first[k: k + size]), model.detect_languages(
                    clips[k: k + size], _STT_SR, ahead=clips[k + size: k + 2 * size] or None)))
        except Exception:  # noqa: BLE001 - CUDA OOM, odd input: each chunk is asked about
            _empty_cuda_cache()
            return {}
        if not first:
            return given
        heard = []
        for lang, prob, probs in (given[id(c)] for c in first):
            mass: dict[str, float] = {}
            for code, p in probs or [(lang, prob)]:
                code = canonical_lang(str(code))
                mass[code] = mass.get(code, 0.0) + float(p)
            heard.append(mass)
        main = canonical_lang(ctx.language.primary)
        mean = _by_and_large(ctx, main, heard)
        if mean is None and _taken_for_sister(ctx, main) and self._as_sure(ctx, cfg, main, clips, routes, state):
            mean = {main: 1.0}
        alike = _all_alike(main, heard) if mean is None else None
        if mean is not None:
            taken = main, mean[main], sorted(mean.items(), key=lambda kv: (-kv[1], kv[0]))
            for c in (*first, *others):
                if _one_language(c.route) and main in c.route.languages or c.end_sec - c.start_sec <= _STRAY_SEC:
                    given[id(c)] = taken
        if alike is not None:
            top, mass = alike
            taken = top, mass[top], sorted(mass.items(), key=lambda kv: (-kv[1], kv[0]))
            # Russian language ID hears as Belarusian here and there: as in those heard first
            labels = [_top_language(c.posterior) for c in first]
            same = {main, top} | {k for k in labels if labels.count(k) >= _ALIKE_LABELS
                                  and mass.get(k, 0.0) < _NOT_HEARD}
            for c in others:
                if c.end_sec - c.start_sec <= _STRAY_SEC or _top_language(c.posterior) in same:
                    given[id(c)] = taken
        return given

    def _as_sure(
        self, ctx: Context, cfg: SttConfig, main: str, clips: list[np.ndarray], routes: list[Route], state: _Pass,
    ) -> bool:
        """Whether `main`'s own model is about as sure of what it writes of `clips` (_AS_SURE) as the Parakeet
        that reads `main`'s sisters: the surer of the two stays loaded."""
        own = next((r for r in routes if r.kind == "parakeet" and _one_language(r) and main in r.languages), None)
        general = next((r for r in routes if r.kind == "parakeet" and not _one_language(r)), None)
        if own is None or general is None:
            return False
        means = []
        for route in (own, general):
            reads = self._model(ctx, cfg, route, state)
            if not hasattr(reads, "sureness"):
                return False
            try:
                scores = reads.sureness(clips, _STT_SR)
            except Exception:  # noqa: BLE001 - out of GPU memory, a model error: as Whisper hears it
                _empty_cuda_cache()
                return False
            means.append(sum(lp for lp, _ in scores) / max(1, sum(n for _, n in scores)))
        reads = None  # the last reference to it: _release must be able to free it
        sure = means[0] - means[1] >= _AS_SURE
        self._release(general if sure else own)
        return sure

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
        # the main language's chunk whose veto onto a sibling was set aside: Whisper heard a
        # language it takes for the main one, so no second decoding either (probe-im: Bengali
        # heard as Hindi then decoded in Maori and kept, "Māna te pārene.")
        settled = False
        if language is not None and cfg.min_forced_language_prob > 0 and not chunk.span_trusted:
            veto = forced_language_veto(model, clip, language, cfg.min_forced_language_prob)
            if veto is not None and _off_indic_main(state, veto[0]):
                veto = None  # stt.whisper_indic_main: not onto another Indic language
                settled = _sibling_main(state, language)
            if veto is not None and _off_main_group(state, veto[0]):
                veto = None  # stt.whisper_main_siblings: Macedonian not into Bulgarian
                settled = _sibling_main(state, language)
            if veto is not None and _other_script(state, veto[0], language):
                veto = None  # language_id.same_speech_by_file: Urdu speech not into Hindi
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
            out = _whisper_decode(model, clip, language, cfg, digits, beam=route.beam)
        except ValueError as exc:
            if language is None:
                raise
            ctx.warn(
                "STT_LANGUAGE_REJECTED",
                f"stt: {route.model!r} rejected language {language!r} ({exc}); detected instead",
                chunk.start_sec, chunk.end_sec,
            )
            language = None
            out = _whisper_decode(model, clip, None, cfg, digits, beam=route.beam)
        decoded = language or (str(out.language) if out.language else None)
        # the second language of the combined posterior, else of Whisper's own detection:
        # the product of two detectors that both lean Welsh can leave English under 3 %
        # where Whisper alone still gives it 24 %
        # a doubted chunk's vetoed span language comes first: on 1-2 s of German, Whisper
        # finds its German decoding more probable than the Russian or Swedish it detected
        # ("Denken Sie daran." -0.09 against "Денкен зи даран." -0.34)
        alt = None if settled else (
            vetoed
            or alternative_language(chunk.posterior, decoded, cfg.rescore_language_mass)
            or alternative_language(chunk.heard, decoded, cfg.rescore_language_mass))
        if _off_sibling(state, alt) and _sibling_main(state, decoded):
            # stt.whisper_indic_main: never kept right (probe-dec-ta); stt.whisper_main_siblings:
            # likewise (probe-tb's Bulgarian). From another first decoding (a chunk without a
            # label decoded in Swahili, Korean or Japanese) the sibling stays: the minority
            # redecode writes it in the main language after (probe-im)
            alt = None
        if _other_script(state, alt, decoded):
            alt = None  # language_id.same_speech_by_file: the file's script only
        if alt is not None and out.avg_logprob is not None:
            try:
                # kept below only when more probable than `out`: what cannot be is not
                # finished (stt.alt_sample_floor)
                other = _whisper_decode(model, clip, alt, cfg, digits, beat=out.avg_logprob, beam=route.beam)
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

    @staticmethod
    def _meeting_chunk(
        ctx: Context, cfg: SttConfig, model, route: Route, clip: np.ndarray, chunk: Chunk,
        decoded=None,
    ) -> list[SttSegment]:
        """A chunk of the first pass of a file speaker_stt will write (``meeting_route``): greedy, in
        the route's language, its words by DTW; none of ``_whisper_chunk``'s second opinions on
        the language (detection has weighed it). `decoded`: its decode made in a batch
        (``_whisper_ahead``)."""
        out = decoded
        if out is None:
            out = model.transcribe(clip, _STT_SR, language=whisper_language(chunk.language),
                                   beam_size=1, keywords=cfg.keywords, word_timestamps=True)
        if cfg.whisper_drop_fillers:
            out = M.strip_whisper_fillers(out)
        if _digit_route(cfg, route):
            out = M.whisper_digits(out)
        if out.fillers:
            ctx.warn(
                "STT_FILLER_REMOVED",
                f"stt: {route.model!r} wrote "
                + ", ".join(repr(f) for f in dict.fromkeys(out.fillers))
                + ", a subtitle credit it learned from videos; removed",
                chunk.start_sec, chunk.end_sec,
            )
        segs = _whisper_segments(out, chunk, chunk.language or "und")
        problem = M.transcript_problem(out.text)  # still a loop at every temperature
        if problem:
            raise SuspectTranscript(problem, segs, out.text)
        return segs

    # ------------------------------------------------------------ speech LLMs

    def _llm_parts(
        self, cfg: SttConfig, model, route: Route, parts: list[Chunk], audio: np.ndarray,
        language: str | None, decoded: dict[int, M.LlmTranscript],
    ) -> list[SttSegment] | None:
        """The parts decoded by a speech LLM (`decoded`: what was decoded ahead together, by id; the
        others one by one), each checked as its own chunk; None when one fails, looks like a
        decoding loop or holds another language (the one decoding of the chunk stands).
        `language`: the one the model is told (the chunk's stt.llm_main_siblings decoding), else
        ``_llm_language``."""
        out: list[SttSegment] = []
        for part in parts:
            try:
                out.extend(self._llm_chunk(
                    cfg, model, route, _clip(audio, part.start_sec, part.end_sec), part,
                    decoded.pop(id(part), None), language))
            except Exception:  # noqa: BLE001 - SuspectTranscript, MixedChunk, CUDA OOM
                _empty_cuda_cache()
                return None
        return out

    @staticmethod
    def _llm_chunk(
        cfg: SttConfig, model, route: Route, clip: np.ndarray, chunk: Chunk,
        decoded: M.LlmTranscript | None = None, language: str | None = None,
        draft: M.Drafted | None = None,
    ) -> list[SttSegment]:
        """One SttSegment per chunk from Granite / Qwen3-ASR (timed later) or Parakeet, which
        times its words itself (as a Qwen3-ASR with a CTC head does: module ctc).
        `decoded`: the model's output for the chunk when it was decoded ahead in a batch;
        `language`: the one the model is told, in place of ``_llm_language``'s; `draft`: what a
        smaller model wrote, for it to go by (``_drafts``)."""
        forced = language or _llm_language(route, chunk)
        out = decoded if decoded is not None else model.transcribe(
            clip, _STT_SR, language=forced, keywords=cfg.keywords,
            max_new_tokens=cfg.llm_max_new_tokens, **({"draft": draft} if draft is not None else {}),
        )
        text = out.text.strip()
        if not text:
            return []
        lang = canonical_lang(out.language) if out.language else None
        evidence = _own_evidence(chunk)
        if forced is None and lang is not None:
            lang = written_label(text, lang, evidence)
        if forced is None and lang is not None and evidence and _splittable(chunk):
            share = sum(p for k, p in evidence.items() if canonical_lang(k) == lang)
            if share < _MIN_EVIDENCE_OVERLAP:
                raise MixedChunk(lang, share)
        label = lang or chunk.language or _top_language(chunk.posterior) or "und"
        if cfg.large_numbers and (route.kind == "parakeet" or label in ("ko", "th", "zh")):
            out = M.large_numbers(out, label)
            text = out.text.strip()
        segs = [
            SttSegment(
                start_sec=chunk.start_sec,
                end_sec=chunk.end_sec,
                text=text,
                language=label if forced is not None else written_label(text, label, evidence),
                avg_logprob=out.avg_logprob,
                no_speech_prob=None,
                words=_chunk_words(out.words or [], chunk),
            )
        ]
        problem = M.transcript_problem(text, out.n_tokens, cfg.llm_max_new_tokens)
        if (problem and route.kind == "parakeet"
                and M.compression_ratio(text) <= M.REPEAT_KEEP_MAX_COMPRESSION):
            problem = None  # a transducer writes what it hears: speech said more than once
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
        covered = cfg.aligner != "none"
        queued = state.untimed
        wants_aligner = covered and any(seg.language in M.ALIGNER_LANGUAGES for seg in queued)
        out: list[SttSegment] = []
        early: list[SttSegment] = []  # what Whisper timed first could not time
        early_why = None
        if (cfg.whisper_align_untimed and self._idle is not None
                and _same_model(self._idle, Route("whisper", cfg.model))):
            # the last route's Whisper is still loaded (_keeps_whisper): the text only it can
            # time goes to it first, before the aligner would take its place
            first = [s for s in queued
                     if not s.words and not (covered and s.language in M.ALIGNER_LANGUAGES)]
            if first:
                early, early_why = self._whisper_align(
                    ctx, cfg, audio, first, out, keep=cfg.redecode_minority and not wants_aligner)
                taken = {id(s) for s in first}
                queued = [s for s in queued if id(s) not in taken]
        if wants_aligner:
            self._release_idle()  # one model at a time (stt.unload_between_tiers)
        aligner, reason = None, "stt.aligner is none"
        if covered and not wants_aligner:
            # nothing it could time: not loaded (review STB-01), the warning as when it is
            reason = f"aligner {cfg.aligner_model!r} does not cover or could not align them"
        elif covered:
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
        untimed: list[SttSegment] = []
        failed: dict[str, int] = {}  # what the aligner raised -> segments it left untimed
        together = _aligned_ahead(aligner, queued, audio) if aligner is not None else {}
        for seg in queued:
            timed = None
            if aligner is not None and seg.language in M.ALIGNER_LANGUAGES:
                # NFC: the Japanese word splitter normalises, and its words are looked up in
                # the text to cut the raw tokens
                text = unicodedata.normalize("NFC", seg.text)
                spans = together.get(id(seg))
                if spans is None:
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
                untimed.append(seg)
        loaded, aligner = aligner is not None, None  # drop the last reference before unloading
        if cfg.unload_between_tiers:
            for k in [k for k in self._models if k[0] == "aligner"]:
                del self._models[k]
            gc.collect()
            _empty_cuda_cache()
        whispered = None
        if untimed and cfg.whisper_align_untimed:
            untimed, whispered = self._whisper_align(ctx, cfg, audio, untimed, out,
                                                     keep=cfg.redecode_minority)
        untimed = early + untimed
        whispered = ", ".join(w for w in (early_why, whispered) if w) or None
        out.extend(untimed)
        if untimed:
            why = reason if not loaded else (
                f"aligner {cfg.aligner_model!r} does not cover or could not align them"
            )
            if failed:
                why += "; it raised " + ", ".join(f"{k} on {n}" for k, n in sorted(failed.items()))
            if whispered:
                why += f"; Whisper could not time them ({whispered})"
            state.no_timing, state.no_timing_why = untimed, why
        return out

    def _whisper_align(
        self, ctx: Context, cfg: SttConfig, audio: np.ndarray, segments: list[SttSegment],
        out: list[SttSegment], *, keep: bool = False,
    ) -> tuple[list[SttSegment], str | None]:
        """Word timings by Whisper (stt.whisper_align_untimed) for the segments the forced
        aligner left without them (Qwen3-ASR's text in a language it does not cover): the
        default Whisper model's alignment heads over the segment's own text, one
        teacher-forced pass (``Whisper.align``; ``Whisper.align_many`` encodes
        stt.whisper_align_batch clips at a time); the text stays as it is. Each timed segment
        is pulled into its speech and split as an aligned one, into `out`. Returns the
        segments still untimed and, for the warning, what kept them so (None when nothing
        was tried: a Whisper wrapper without ``align``). The model is the one the last route
        left loaded when it is this one (``_keeps_whisper``). `keep`: it stays loaded after
        (idle) for the minority redecode, which decodes with it; else it is released under
        stt.unload_between_tiers."""
        if not callable(getattr(M.Whisper, "align", None)):
            return segments, None
        route = Route("whisper", cfg.model)
        langs = {id(s): whisper_language(s.language) for s in segments}
        if not any(langs.values()):
            return segments, "no Whisper language"
        try:
            model = self._load(ctx, route)
        except _LOAD_ERRORS as exc:
            return segments, f"{cfg.model!r} unavailable ({type(exc).__name__}: {exc})"
        left: list[SttSegment] = []
        why: dict[str, int] = {}

        def note(reason: str) -> None:
            why[reason] = why.get(reason, 0) + 1

        size = cfg.whisper_align_batch
        many = getattr(model, "align_many", None)
        found: dict[int, list | None] = {}  # index in `segments` -> its words (None: raised)
        todo = [i for i, s in enumerate(segments)
                if langs[id(s)] is not None and langs[id(s)] in model.languages]
        for k in range(0, len(todo), size):
            group = todo[k:k + size]
            clips = [_clip(audio, segments[i].start_sec, segments[i].end_sec) for i in group]
            if callable(many):
                try:
                    found.update(zip(group, many(
                        [(c, segments[i].text, langs[id(segments[i])]) for i, c in zip(group, clips)],
                        _STT_SR, batch=size, sdpa=cfg.whisper_align_sdpa)))
                    continue
                except Exception:  # noqa: BLE001 - CUDA OOM of the batch: each clip alone
                    _empty_cuda_cache()
            for i, clip in zip(group, clips):
                try:
                    found[i] = model.align(clip, _STT_SR, segments[i].text, langs[id(segments[i])])
                except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model error: one segment
                    _empty_cuda_cache()
                    found[i] = None
                    note(type(exc).__name__)
        for i, seg in enumerate(segments):
            if i not in found:
                left.append(seg)
                note("no Whisper language")
                continue
            got = found[i]
            words = [
                SttWord(
                    text=w.text.strip(),
                    start_sec=min(seg.end_sec, seg.start_sec + float(w.start)),
                    end_sec=min(seg.end_sec, seg.start_sec + max(float(w.start), float(w.end))),
                    confidence=None, raw=w.text,
                )
                for w in got or [] if w.text and w.text.strip()
            ]
            if not words:
                left.append(seg)
                if got is not None:
                    note("no alignment (too long, or not one window)")
                continue
            snap_to_speech(words, _speech_within(ctx.speech_regions, seg.start_sec,
                                                 seg.end_sec))
            out.extend(split_timed_segment(seg, words))
        model = many = None  # the last references to it: _release must be able to free it
        if cfg.unload_between_tiers:
            if keep:
                self._idle = route
            else:
                self._idle = None
                self._release(route)
        return left, ", ".join(f"{k} on {n}" for k, n in sorted(why.items())) or None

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
        known = FunctionWords.of(Lexicons(ctx.config.data_dir))
        if not any(known.own.values()):
            return
        routes = {r.label: r for r in state.used}
        for seg in segments:
            new = text_language(seg.text, seg.language, known)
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
        catch-all Whisper forced to the file's main language, with the speech that goes on
        from it (``_speech_on``), when Whisper's detection on the run, or on it with the 1.5 s
        beside it (``_minority_window``), gives that language at least
        ``stt.min_forced_language_prob``, or, with ``stt.minority_indic_siblings``, when both
        languages are written in an Indic script (``_INDIC_SIBLINGS``); the new segments
        replace the run's. A run whose decoding is empty or a loop stays as it was. The main
        language's own model (``_one_language``, or a Whisper of it alone), where it read the
        file, decodes it in the catch-all's place."""
        plan = minority_runs(segments, max_sec=cfg.minority_max_sec)
        if plan is None:
            return segments
        main, runs = plan
        language = whisper_language(main)
        if language is None:
            return segments
        route = Route("whisper", cfg.model)
        own = next((r for r in state.used if main in (r.languages or ()) and (
            r.kind == "parakeet" and _one_language(r)
            or r.kind == "whisper" and r.model != cfg.model and len(r.languages) == 1)), None)
        model = self._model(ctx, cfg, route, state)
        if model is None:
            return segments
        digits = _digit_route(cfg, route)
        labels = {r.label: r for r in state.used}
        new: dict[int, list[SttSegment]] = {}
        in_runs = {i for run in runs for i in run}
        audio_end = len(audio) / _STT_SR

        def heard_in(lo: float, hi: float) -> float:
            _top, _p, ranked = model.detect_language(_clip(audio, lo, hi), _STT_SR)
            return sum(float(p) for code, p in ranked if canonical_lang(str(code)) == main)

        def part(lo: float, hi: float) -> Chunk:
            return Chunk(lo, hi, main, pieces=_speech_within(ctx.speech_regions, lo, hi))

        found: list[tuple[list[int], float, float, float, list[SttSegment]]] = []
        for run in runs:
            old = [segments[i] for i in run]
            a, b = old[0].start_sec, old[-1].end_sec
            wide = _minority_window(segments, run, in_runs, audio_end)
            lo, hi = _speech_on(ctx.speech_regions, a, b, *wide)
            try:
                heard = heard_in(a, b)
                sibling = (cfg.minority_indic_siblings and main in _INDIC_SIBLINGS
                           and old[0].language in _INDIC_SIBLINGS)
                if heard < cfg.min_forced_language_prob and not sibling and wide != (a, b):
                    heard = heard_in(*wide)  # the run alone can say too little
                if heard < cfg.min_forced_language_prob and not sibling:
                    continue  # a switch Whisper hears clearly
                if own is not None:
                    found.append((run, lo, hi, heard, []))
                    continue
                out = _whisper_decode(model, _clip(audio, lo, hi), language, cfg, digits)
            except Exception:  # noqa: BLE001 - CUDA OOM, odd input: the run stays
                _empty_cuda_cache()
                continue
            if not M.transcript_problem(out.text):
                found.append((run, lo, hi, heard, _whisper_segments(out, part(lo, hi), main)))
        model = None  # the last reference to it: _release must be able to free it
        if cfg.unload_between_tiers:
            self._idle = None
            self._release(route)
        if own is not None and found:
            route, model = own, self._model(ctx, cfg, own, state)
            for _run, lo, hi, _heard, segs in found if model is not None else ():
                try:
                    clip, chunk = _clip(audio, lo, hi), part(lo, hi)
                    if own.kind == "whisper":
                        out = _whisper_decode(model, clip, language, cfg, _digit_route(cfg, own), beam=own.beam)
                        segs += [] if M.transcript_problem(out.text) else _whisper_segments(out, chunk, main)
                    else:
                        segs += self._llm_chunk(cfg, model, own, clip, chunk)
                except Exception:  # noqa: BLE001 - SuspectTranscript, CUDA OOM: the run stays
                    _empty_cuda_cache()
            model = None
            if cfg.unload_between_tiers:
                self._release(own)
        for run, _lo, _hi, heard, segs in found:
            if not segs:
                continue
            old = [segments[i] for i in run]
            a, b = old[0].start_sec, old[-1].end_sec
            was = " ".join(s.text for s in old)
            ctx.warn(
                "STT_MINORITY_REDECODED",
                f"stt: {a:.1f}-{b:.1f} s was written in {old[0].language!r}, a language with "
                f"under {_CODE_SWITCH_MIN_SHARE:.0%} of the file's speech; decoded again in "
                f"{main!r}, which Whisper hears there at {heard:.2f}"
                + ("" if heard >= cfg.min_forced_language_prob else
                   " (it takes Indic languages for one another)")
                + f": {was[:60]!r} -> {segs[0].text[:60]!r}",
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
            new[run[0]] = self._accept_timed(route, segs, state, seconds=b - a)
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
    def _accept_timed(route: Route, segs: list[SttSegment], state: _Pass,
                      seconds: float | None = None) -> list[SttSegment]:
        """A route's timed segments counted as its output and split (``_accept``
        without the aligner, which has run by then). `seconds`: what the first segment counts
        as (its clip reached into the silence beside a run), else its own length."""
        out: list[SttSegment] = []
        for seg in segs:
            seg.model = route.label
            used = state.used.setdefault(route, {})
            took = seg.end_sec - seg.start_sec if seconds is None else seconds
            used[seg.language] = used.get(seg.language, 0.0) + took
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
        ctx.pipeline_info.stt = max(infos, key=lambda t: t[0])[1]
        for route, by_lang in state.second.items():
            info = _model_info(ctx.device, route)
            info.languages = sorted(by_lang)
            infos.append((0.0, info))
        ctx.pipeline_info.stt_models = [i for _sec, i in infos]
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
    max_sec_by_language: dict[str, float] | None = None,
    own: OwnModel | None = None,
) -> list[Chunk]:
    """Every speech region, in chunks of at most `max_chunk_sec` (`max_sec_by_language`:
    less for a piece or chunk in one of those span languages, ``chunk_limit``), each for one
    route.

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
    spans). A piece its classifier gives mostly to the file's main language goes to that
    language's own model (`own`, ``OwnModel.reads``).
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
    by_language = max_sec_by_language or {}
    for start, end in merged:
        for qs, qe in split_long_region(start, end, audio, sr, max_chunk_sec):
            limit = chunk_limit(max_chunk_sec, by_language, span_language(qs, qe, spans))
            for ps, pe in (split_long_region(qs, qe, audio, sr, limit) if qe - qs > limit
                           else [(qs, qe)]):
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
        elif own is not None and p.route != own.route and own.reads(p):
            p.route, p.language, p.posterior = own.route, own.language, {own.language: 1.0}

    chunks: list[Chunk] = []
    for p in pieces:
        cur = chunks[-1] if chunks else None
        if (
            cur is not None
            and cur.route == p.route
            and p.end_sec - cur.start_sec <= chunk_limit(max_chunk_sec, by_language,
                                                         cur.language, p.language)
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


def chunk_limit(max_sec: float, by_language: dict[str, float], *languages: str | None) -> float:
    """`max_sec`, or less when one of `languages` (canonical codes) has a shorter limit in
    `by_language` (``stt.max_chunk_sec_by_language``, keyed by any code ``canonical_lang``
    reads)."""
    for lang in languages:
        if lang is not None:
            for code, limit in by_language.items():
                if code == lang or canonical_lang(code) == lang:
                    max_sec = min(max_sec, limit)
    return max_sec


def coalesce_chunks(
    chunks: list[Chunk], routes: list[Route], max_chunk_sec: float,
    detected: set[int] | frozenset[int] = frozenset(),
    max_sec_by_language: dict[str, float] | None = None,
) -> list[Chunk]:
    """Neighbouring chunks (time order) merged when one model transcribes both alike, the
    merged chunk stays within `max_chunk_sec` (``chunk_limit``), their languages agree as in ``plan_chunks``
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
            and c.end_sec - cur.start_sec <= chunk_limit(max_chunk_sec, max_sec_by_language or {},
                                                         cur.language, c.language)
            and _joins(cur, c, cur.language, detected)
        ):
            out[-1] = _joined(cur, c, min((cur.route, c.route),
                                          key=lambda r: order.get(r, len(routes))))
        else:
            out.append(c)
    return out


def _joins(cur: Chunk, c: Chunk, language: str | None, detected: set[int] | frozenset[int]) -> bool:
    """Whether one model transcribes `c` as it does `cur`, the chunk before it, whose speech is in
    `language`, and neither their languages nor their own evidence keep them apart."""
    if cur.route is None or c.route is None or id(cur) in detected or id(c) in detected:
        return False
    return (
        _same_transcriber(cur.route, c.route)
        and (language == c.language if cur.route.force_language
             else language is None or c.language is None or language == c.language)
        and _evidence_agrees(_own_evidence(cur), _own_evidence(c))
    )


def _joined(cur: Chunk, c: Chunk, route: Route | None) -> Chunk:
    """`cur` and `c`, the chunk after it, as one for `route`."""
    merged = Chunk(cur.start_sec, c.end_sec, cur.language or c.language, cur.pieces + c.pieces,
                   route)
    merged.add_evidence(cur.posterior, cur._post_sec)
    merged.add_evidence(c.posterior, c._post_sec)
    merged.heard = _pool_heard(cur, c)
    merged.borrowed = cur.borrowed + c.borrowed
    merged.span_trusted = cur.span_trusted and c.span_trusted
    merged.span_doubted = cur.span_doubted and c.span_doubted
    return merged


def recut_chunks(
    chunks: list[Chunk], max_chunk_sec: float, pause_sec: float, speech_sec: float,
    detected: set[int] | frozenset[int] = frozenset(),
    max_sec_by_language: dict[str, float] | None = None,
) -> list[Chunk]:
    """The chunks (time order) of Qwen3-ASR and Rumble cut anew, at the pauses (``at_pauses``):
    neighbours ``coalesce_chunks`` would merge but for their length are one run of pieces. The
    others stay as they are."""
    out: list[Chunk] = []
    k = 0
    while k < len(chunks):
        run = [chunks[k]]
        route, language = run[0].route, run[0].language
        k += 1
        if route is None or route.kind != "qwen":
            out += run
            continue
        while k < len(chunks) and chunks[k].route == route and _joins(
                run[-1], chunks[k], language, detected):
            run.append(chunks[k])
            language = language or chunks[k].language
            k += 1
        owner = {piece: c for c in run for piece in c.pieces}
        parts = at_pauses([p for c in run for p in c.pieces],
                          chunk_limit(max_chunk_sec, max_sec_by_language or {}, language),
                          pause_sec, speech_sec)
        if parts == [c.pieces for c in run]:
            out += run
            continue
        for part in parts:
            made: Chunk | None = None
            for c in run:
                mine = [p for p in part if owner[p] is c]
                if not mine:
                    continue
                piece = Chunk(mine[0][0], mine[-1][1], c.language, mine, route, heard=c.heard,
                              borrowed=[p for p in c.borrowed if p in mine],
                              span_trusted=c.span_trusted, span_doubted=c.span_doubted)
                piece.add_evidence(c.posterior, sum(e - s for s, e in mine))
                made = piece if made is None else _joined(made, piece, route)
            assert made is not None
            made.language = made.language or language
            out.append(made)
    return out


def at_pauses(
    pieces: list[tuple[float, float]], limit: float, pause_sec: float, speech_sec: float,
) -> list[list[tuple[float, float]]]:
    """A run of speech pieces in parts of at most `limit` seconds, cut where it pauses longest: at
    pauses of at least `pause_sec` with `speech_sec` seconds of speech on both sides, and a part
    over the limit at any (one with that much speech on both sides first)."""
    out: list[list[tuple[float, float]]] = []
    left = [pieces]
    while left:
        run = left.pop()
        before, total = 0.0, sum(e - s for s, e in run)
        best: tuple[bool, float, int] | None = None
        for k in range(1, len(run)):
            before += run[k - 1][1] - run[k - 1][0]
            pause = run[k][0] - run[k - 1][1]
            enough = min(before, total - before) >= speech_sec
            if (pause >= pause_sec and enough or run[-1][1] - run[0][0] > limit) and (
                    best is None or (enough, pause) > best[:2]):
                best = (enough, pause, k)
        if best is None:
            out.append(run)
        else:  # the earlier part first
            left += [run[best[2]:], run[: best[2]]]
    return out


def merge_route(chunks: list[Chunk], route: Route, max_chunk_sec: float) -> list[Chunk]:
    """Neighbouring chunks of `route` in one language merged up to `max_chunk_sec`, whatever
    evidence put them there (``coalesce_chunks`` keeps apart those whose evidence differs)."""
    out: list[Chunk] = []
    for c in chunks:
        cur = out[-1] if out else None
        if (cur is not None and cur.route == route and c.route == route
                and cur.language == c.language and c.end_sec - cur.start_sec <= max_chunk_sec):
            merged = Chunk(cur.start_sec, c.end_sec, cur.language, cur.pieces + c.pieces, route,
                           span_trusted=True)
            merged.add_evidence(cur.posterior, cur._post_sec)
            merged.add_evidence(c.posterior, c._post_sec)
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


def _one_language(route: Route | None) -> bool:
    """Whether the route's model knows one language only (module fastconformer): in another's
    speech it would write words of its own, where Parakeet writes the other's. So do the
    Qwen3-ASRs in what Qwen's own cannot read (Tamil, whose sister languages Rumble cannot)."""
    if route is None or route.languages is None:
        return False
    return (route.kind == "parakeet" and fastconformer.language(route.model) is not None
            or route.kind == "qwen" and not route.languages & M.QWEN3_ASR_LANGUAGES)


def _own_language(route: Route | None, cfg: SttConfig) -> bool:
    """``_one_language``, or a Whisper tier of one language alone (trained further on it)."""
    return _one_language(route) or (
        route is not None and route.kind == "whisper" and route.languages is not None
        and len(route.languages) == 1 and route.model not in (cfg.model, *cfg.per_language_models.values()))


def _parakeet_s(languages: frozenset[str]) -> bool:
    """Whether Parakeet's own model reads them too (Danish): a model of one of them stands in its
    place, and nobody is asked about more pieces than for Parakeet."""
    return languages <= parakeet.LANGUAGES


# A file with less speech than _FEW_SEC that language ID gives to a model of one language (not
# English's) is heard by Whisper's detection, and read as English when it hears English at
# _HEARS_ENGLISH (file-lid, 2026-11-25: FLEURS and the Open ASR sets' utterances each a file of its
# own; English on such a model 43 files of 1,050, 41 of them heard as English at 0.5 or more; the
# languages' own files 3 of 978; new99zk: 34 pieces of English files on such models heard as English first, at
# 0.575 and more but two (0.40, 0.48), the own files' at 0.51 and under but one, 0.70; 0.55 between). Language ID is
# sure of those languages there (posteriors of 0.99 and more), and Whisper's detection alone would move Lao to Thai,
# Hausa and Tajik to Whisper.
_FEW_SEC = 30.0
_HEARS_ENGLISH = 0.55


def _short_file(ctx: Context) -> bool:
    """Whether language ID heard less than _FEW_SEC of speech in the file (its windows tile it)."""
    heard = sum(w.end_sec - w.start_sec for w in ctx.language_windows)
    return 0 < heard < _FEW_SEC


def _not_english_s(route: Route | None, cfg: SttConfig) -> bool:
    """A route of ``_own_language`` that does not take English."""
    return _own_language(route, cfg) and route is not None and "en" not in (route.languages or ())

# The languages language ID tells from their sisters when it gives them nearly all of a file: FLEURS's
# Danish is 1.00 Danish to it, its Swedish 0.98 Swedish, its Norwegian 1.00 one Norwegian or the other.
# (Not Galician: FLEURS's Spanish is 0.85 Galician to it.)
_TOLD_APART = frozenset({"nn", "no"})
_TOLD_APART_SHARE = 0.9


# What language ID hears Odia as: the languages of India it knows
_INDIC_HEARD = frozenset({*fastconformer.INDIC_LANGUAGES, "sa", "sd", "si"}) - {fastconformer.UNHEARD}
_UNHEARD_CLIPS, _UNHEARD_SEC = 8, 15.0  # how much is read to tell


def _unheard_among(ctx: Context) -> list[str]:
    """stt.hear_odia: IndicConformer's languages that language ID hears in a file that may be in
    Odia (the most of it first): all of it (_NEARLY_ALL) is theirs, and it is Assamese more than
    anything else or none of them for _MINORITY_MAIN_SHARE of it; else none."""
    info = ctx.language
    if not ctx.config.stt.hear_odia or info is None or not info.distribution:
        return []
    share: dict[str, float] = {}
    for k, p in info.distribution.items():
        k = canonical_lang(k)
        if k in _INDIC_HEARD:
            share[k] = share.get(k, 0.0) + float(p)
    main = max(share, key=share.get) if share else None
    if sum(share.values()) < _NEARLY_ALL or main != "as" and share[main] >= _MINORITY_MAIN_SHARE:
        return []
    return sorted((k for k in share if k in fastconformer.INDIC_LANGUAGES and share[k] >= 0.05),
                  key=lambda k: -share[k])


def _some_speech(regions: Sequence[SpeechRegion]) -> list[tuple[float, float]]:
    """Of eight parts of the file, as many regions each, the longest region, its first 15 s at most."""
    n = min(_UNHEARD_CLIPS, len(regions))
    parts = [regions[k * len(regions) // n: (k + 1) * len(regions) // n] for k in range(n)]
    longest = [max(p, key=lambda r: r.end_sec - r.start_sec) for p in parts]
    return [(r.start_sec, min(r.end_sec, r.start_sec + _UNHEARD_SEC)) for r in longest]


def _means(scores: Sequence[dict[str, tuple[float, int]]]) -> list[tuple[str, float]]:
    """The mean log-probability of a token over the clips (``Parakeet.language_scores``) by language,
    the surest first."""
    out = {}
    for k in scores[0] if scores else ():
        n = sum(s[k][1] for s in scores)
        out[k] = sum(s[k][0] for s in scores) / n if n else -math.inf
    return sorted(out.items(), key=lambda kv: -kv[1])


def _surest_of(scores: Sequence[dict[str, tuple[float, int]]], lang: str) -> bool:
    """Whether `lang`'s is the surest layer, over all clips and in three of four."""
    if not scores or _means(scores)[0][0] != lang:
        return False
    return 4 * sum(_means([s])[0][0] == lang for s in scores) >= 3 * len(scores)


def _surely_mostly(ctx: Context, languages: frozenset[str]) -> bool:
    """Whether language ID gives half of the file's speech or more to `languages`, none of which
    it takes for a sister language's speech through whole files (Spanish as Galician), or nearly all
    of it to ``_TOLD_APART``."""
    if ctx.language is None:
        return False
    share = _language_id_share(ctx, languages)
    if languages <= _TOLD_APART and share >= _TOLD_APART_SHARE:
        return True
    return share >= 0.5 and (
        _parakeet_s(languages) or not any(languages & group for group in _SIBLING_GROUPS))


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


def _failure(exc: Exception) -> tuple[str, tuple[list[SttSegment], float, bool] | None]:
    """Why a chunk's decode failed, and what a SuspectTranscript carried."""
    if isinstance(exc, SuspectTranscript):
        return str(exc), (exc.segments, exc.ratio, exc.truncated)
    return f"{type(exc).__name__}: {exc}", None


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
        # the end included: a word snapped back across a pause sits there with no length
        inside = " ".join(w.text for w in words if a <= (w.start_sec + w.end_sec) / 2 <= b)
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
        return transcript_letters(text)
    return len(text.split())


def transcript_letters(text: str) -> int:
    """The letters and digits of `text` (``str.isalnum``: vowel signs and other combining
    marks are not counted)."""
    return sum(1 for ch in text if ch.isalnum())


def says_more(old: str, new: str, language: str | None, need: float) -> bool:
    """Whether `new`, a chunk's text decoded again in parts, holds `need` units
    (``transcript_units``) at least and, for each unit more than `old` it needed, a letter
    or digit more: parts that only cut words in two say no more (FLEURS ta, arm new59:
    "வீசத் துவங்குகிறது" came back as "வீசத்து வங்குகிறது", 40 words as 44, 174 letters as
    174). Where the units are letters (``SCRIPTIO_CONTINUA``) the two are one test."""
    n, m = transcript_units(old, language), transcript_units(new, language)
    return m >= need and transcript_letters(new) - transcript_letters(old) >= need - n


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


def _minority_window(
    segments: list[SttSegment], run: list[int], in_runs: set[int], audio_end: float,
    reach: float = _MINORITY_REACH_SEC,
) -> tuple[float, float]:
    """What the clip of a `run` of ``minority_runs`` (indices into `segments`) may take in: its
    first start to its last end, and the audio before and after it up to `reach` seconds and no
    farther than the segments beside it (half-way to one that is itself in a run, `in_runs`).
    A segment outside the run that overlaps an end of it stops it there."""
    a, b = segments[run[0]].start_sec, segments[run[-1]].end_sec
    mine = set(run)
    lo, hi = max(0.0, a - reach), min(audio_end, b + reach)
    for i, s in enumerate(segments):
        if i in mine:
            continue
        shared = i in in_runs
        if s.end_sec <= a:
            edge = (s.end_sec + a) / 2 if shared else s.end_sec
            lo = max(lo, edge)
        elif s.start_sec >= b:
            edge = (s.start_sec + b) / 2 if shared else s.start_sec
            hi = min(hi, edge)
        else:  # overlaps the run
            if s.start_sec < a:
                lo = a
            if s.end_sec > b:
                hi = b
    return lo, hi


def _speech_on(
    regions, a: float, b: float, lo: float, hi: float, gap: float = _MINORITY_PAUSE_SEC,
) -> tuple[float, float]:
    """[a, b] grown over the VAD speech that goes on from it, up to `hi`: each region that
    starts less than `gap` after its end. It starts with the region `a` lies in, unless that
    one starts before `lo` (a segment's end): what is said there without a word's time is the
    end of that segment."""
    ahead = next((r.start_sec for r in regions if r.start_sec <= a < r.end_sec), a)
    for r in sorted(regions, key=lambda r: r.start_sec):
        if r.start_sec < b + gap and min(r.end_sec, hi) > b:
            b = min(r.end_sec, hi)
    return (ahead if ahead >= lo else a), b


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


@dataclass(frozen=True)
class FunctionWords:
    """What ``text_language`` weighs: the function words of each of _TEXT_CHECK_LANGUAGES, those of
    them no other of the six lists (`own`), and the words usual in other languages."""

    every: dict[str, frozenset[str]]
    own: dict[str, frozenset[str]]
    usual: dict[str, frozenset[str]]

    @classmethod
    def of(cls, lex: Lexicons) -> FunctionWords:
        return cls(
            every={k: frozenset(w.lower() for w in lex.stopwords(k)) for k in _TEXT_CHECK_LANGUAGES},
            own=distinctive_function_words(lex),
            usual={k: frozenset(lex.usual_words(k)) for k in lex.languages_of("usual_words")},
        )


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


def text_language(text: str, label: str, known: FunctionWords) -> str | None:
    """The language a segment's words clearly show when it is not `label`, else None: the
    language with the most of its own function words, when they are at least
    _TEXT_CHECK_MIN_HITS, _TEXT_CHECK_MIN_SHARE of the segment's _TEXT_CHECK_MIN_WORDS or
    more words, and more than _TEXT_CHECK_RATIO times the label's own. A word usual in the
    label's language is no other's; it is the label's own if the other has none like it."""
    words = [w.lower() for w in _TEXT_WORD.findall(text)]
    if len(words) < _TEXT_CHECK_MIN_WORDS:
        return None
    label = canonical_lang(label)
    usual = known.usual.get({"nb": "no"}.get(label, label), frozenset())
    hits = {k: sum(w in v and w not in usual for w in words) for k, v in known.own.items()}
    best = max(hits, key=lambda k: hits[k])
    mine = hits[label] if label in hits else sum(w in usual and w not in known.every[best] for w in words)
    if (best == label or hits[best] < _TEXT_CHECK_MIN_HITS
            or hits[best] < _TEXT_CHECK_MIN_SHARE * len(words)
            or hits[best] <= _TEXT_CHECK_RATIO * mine):
        return None
    return best


def written_label(text: str, label: str, evidence: dict[str, float] | None) -> str:
    """The language a speech LLM names for its `text` (or the chunk's span is in), or the one the
    chunk's `evidence` gives most when the text is written in that one's script and not in the
    label's: Qwen3-ASR calls a tenth of the Chinese it writes in Chinese English."""
    top = canonical_lang(_top_language(evidence) or label)
    if numbers.in_script(text, label) is False and numbers.in_script(text, top):
        return top
    return label


def _same_words(a: str, b: str) -> bool:
    """Whether two transcripts hold the same words, case and punctuation aside."""
    return re.findall(r"\w+", a.lower()) == re.findall(r"\w+", b.lower())


def _top_language(posterior: dict[str, float] | None) -> str | None:
    return max(posterior, key=lambda k: posterior[k]) if posterior else None


def _llm_language(route: Route, chunk: Chunk) -> str | None:
    """The language a speech-LLM route is told a chunk is in; None: the model decides."""
    return chunk.language if route.force_language else None


def _drafted_in(route: Route, chunk: Chunk) -> str | None:
    """The language the model of the draft is told (``Stt._drafts``)."""
    return _llm_language(route, chunk) or chunk.language or _top_language(chunk.posterior)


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


def _aligned_ahead(aligner, segments: list[SttSegment], audio: np.ndarray) -> dict[int, list[dict]]:
    """The forced aligner's words for the segments it takes, several in a pass (on the GPU, where
    that is faster), by id(segment); those that are not there are aligned alone."""
    many = getattr(aligner, "align_many", None)
    if many is None or not str(aligner.device).startswith("cuda"):
        return {}
    mine = sorted((s for s in segments if s.language in M.ALIGNER_LANGUAGES),
                  key=lambda s: s.start_sec - s.end_sec)
    out: dict[int, list[dict]] = {}
    for k in range(0, len(mine), aligner.BATCH):
        group = mine[k: k + aligner.BATCH]
        if len(group) < 2:
            break
        try:
            got = many([(_clip(audio, s.start_sec, s.end_sec), unicodedata.normalize("NFC", s.text), s.language)
                        for s in group], _STT_SR)
        except Exception as exc:  # noqa: BLE001 - CUDA OOM, odd text: each alone
            logging.getLogger(__name__).info("aligned one at a time: %s", exc)
            got = None
        if got is None:  # out of the except block, as in ``_drafted_ahead``
            _empty_cuda_cache()
            continue
        out.update((id(s), spans) for s, spans in zip(group, got, strict=True))
    return out


def _aligner_takes(cfg: SttConfig, language: str | None) -> bool:
    """Whether the forced aligner times the words of a text in `language`."""
    return cfg.aligner != "none" and language in M.ALIGNER_LANGUAGES


def _time_by_draft(cfg: SttConfig, timer, segs: list[SttSegment], drafted: M.Drafted, chunk: Chunk) -> None:
    """The words of the chunk's text (`segs`: one segment), timed by what the model that drafted it
    heard, where the forced aligner will not time them."""
    if drafted.heard is None or len(segs) != 1 or segs[0].words or _aligner_takes(cfg, segs[0].language):
        return
    seg = segs[0]
    try:
        timed = timer(seg.text, drafted.heard, unspaced=seg.language in SCRIPTIO_CONTINUA)
    except Exception as exc:  # noqa: BLE001 - a text its tokenizer cannot take: Whisper times it
        logging.getLogger(__name__).info("words not timed by the draft's model: %s", exc)
        return
    for w in timed or []:
        w.start, w.end = w.start + drafted.at, w.end + drafted.at
    seg.words = _chunk_words(M.as_units(timed or [], seg.language), chunk)


def _part_heard(drafted: M.Drafted, chunk: Chunk, part: Chunk) -> M.Drafted | None:
    """What the draft's model heard of a part of the chunk."""
    return ctc.part(drafted, part.start_sec - chunk.start_sec, part.end_sec - chunk.start_sec)


def _drafted_ahead(
    cfg: SttConfig, route: Route, model, chunks: list[Chunk], audio: np.ndarray, drafts: dict[int, M.Drafted],
    language: str | None = None,
) -> dict[int, M.LlmTranscript]:
    """What the model writes for the chunks with a draft (``Stt._drafts``), told `language` or what
    ``_llm_language`` says, several in a pass, by id(chunk); those that are not there are read one at
    a time."""
    mine = [c for c in chunks if id(c) in drafts]
    many = getattr(model, "transcribe_drafted", None)
    if many is None:
        return {}
    try:
        outs = many([_clip(audio, c.start_sec, c.end_sec) for c in mine], _STT_SR,
                    languages=[language or _llm_language(route, c) for c in mine], keywords=cfg.keywords,
                    max_new_tokens=cfg.llm_max_new_tokens, drafted=[drafts[id(c)] for c in mine])
    except Exception as exc:  # noqa: BLE001 - CUDA OOM, a model bug: one at a time
        logging.getLogger(__name__).info("drafts read one at a time: %s", exc)
        outs = None
    if outs is None:  # out of the except block: its traceback holds the pass's tensors
        _empty_cuda_cache()
        return {}
    return {id(c): out for c, out in zip(mine, outs, strict=True) if out is not None}


def _decode_ahead(
    cfg: SttConfig, route: Route, model, chunks: list[Chunk], audio: np.ndarray,
    ahead: dict[int, M.LlmTranscript], language: str | None = None,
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
            languages=[language or _llm_language(route, c) for c in chunks], keywords=cfg.keywords,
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


@dataclass
class SpeechClip:
    """Audio a Parakeet reads in one go (``speech_clips``): `pieces` of speech (start, end, the
    chunk they are of), in time order."""

    start_sec: float
    end_sec: float
    pieces: list[tuple[float, float, Chunk]]

    def parts(self) -> list[tuple[Chunk, float]]:
        """The chunks its speech is of, in order, with where each one's part ends in the clip
        (seconds from its start): halfway to the next one's speech."""
        out: list[tuple[Chunk, float]] = []
        for (_, b, c), (a, _, n) in zip(self.pieces, self.pieces[1:], strict=False):
            if n is not c:
                out.append((c, (a + b) / 2 - self.start_sec))
        return [*out, (self.pieces[-1][2], self.end_sec - self.start_sec)]

    def within_sound(self, audio: np.ndarray) -> SpeechClip:
        start, end = within_sound(
            audio, self.start_sec, self.pieces[0][0], self.pieces[-1][1], self.end_sec)
        return replace(self, start_sec=start, end_sec=end)


def speech_clips(
    chunks: list[Chunk], every: list[Chunk], duration: float, cfg: SttConfig, own: bool = False,
) -> list[SpeechClip]:
    """The speech of `chunks` (one route's; `every`: all chunks of the pass) as the clips a
    Parakeet reads: its pieces in time order, together while no other route's chunk and no pause
    of stt.parakeet_pause_sec or more comes between two of them, whatever language the chunks
    were given. More than stt.max_chunk_sec of it is cut at the longest pause of the second half
    of each max_chunk_sec. A clip begins and ends stt.parakeet_margin_sec beside its speech, at
    most halfway to the speech next to it. `own`: a model's of one language (``_own_clips``), with
    stt.own_pause_sec and stt.own_margin_sec."""
    pause, margin = ((cfg.own_pause_sec, cfg.own_margin_sec) if own
                     else (cfg.parakeet_pause_sec, cfg.parakeet_margin_sec))
    mine = {id(c) for c in chunks}
    pieces = sorted(((a, b, c) for c in {id(c): c for c in [*every, *chunks]}.values()
                     for a, b in c.pieces or [(c.start_sec, c.end_sec)]), key=lambda p: p[:2])
    runs: list[list[int]] = []  # [first, one past the last) of `pieces`
    for i, (a, _, c) in enumerate(pieces):
        if id(c) not in mine:
            continue
        if runs and runs[-1][1] == i and a - pieces[i - 1][1] < pause:
            runs[-1][1] += 1
        else:
            runs.append([i, i + 1])
    out: list[SpeechClip] = []
    for i, n in runs:
        while i < n:
            k = _clip_end(pieces, i, n, cfg.max_chunk_sec)
            a, b = pieces[i][0], pieces[k - 1][1]
            before = (a - pieces[i - 1][1]) / 2 if i else a
            after = (pieces[k][0] - b) / 2 if k < len(pieces) else duration - b
            out.append(SpeechClip(a - max(0.0, min(margin, before)),
                                  b + max(0.0, min(margin, after)), pieces[i:k]))
            i = k
    return out


def _own_clips(route: Route) -> bool:
    """Whether `route`'s model reads clips of its own (stt.own_pause_sec, stt.own_margin_sec): NVIDIA's
    FastConformers, IndicConformer and omniASR, models of one language each."""
    return route.model.startswith((fastconformer.OMNI, fastconformer.INDIC, "nvidia/stt_"))


def _clip_end(pieces: list[tuple[float, float, Chunk]], i: int, n: int, limit: float) -> int:
    """One past the last of the pieces [i, n) of a clip from `i` on: all of them when they end
    within `limit` seconds, else up to the longest pause of the clip's second half (the last one
    of several as long); one piece at least."""
    start = pieces[i][0]
    fits = i + 1
    while fits < n and pieces[fits][1] - start <= limit:
        fits += 1
    if fits == n:
        return n
    late = [k for k in range(i + 1, fits + 1) if pieces[k - 1][1] - start >= limit / 2] or [fits]
    return max(late, key=lambda k: (pieces[k][0] - pieces[k - 1][1], k))


@dataclass
class _Second:
    """A model of stt.second_readers, beside a Parakeet."""

    model: turboctc.TurboCtc | canary.Canary
    route: Route  # its repo and the languages it reads
    sec: dict[str, float] = field(default_factory=dict)  # language -> seconds it has read
    failed: str = ""  # what it raised, when it did (the Parakeet's words are kept there)


def _parakeet_ahead(
    cfg: SttConfig, route: Route, model, chunks: list[Chunk], every: list[Chunk],
    audio: np.ndarray, seconds: Iterable[_Second] = (),
) -> dict[int, M.LlmTranscript]:
    """The chunks of a Parakeet route read as ``speech_clips``, as many at a time as it takes,
    then by each of `seconds` (``_read_twice``): id() of the chunk -> its words, timed from its
    start. Nothing with stt.parakeet_pause_sec 0. A chunk of a clip that fails is left out: it is
    read alone in its turn, and fails or not on its own."""
    read = getattr(model, "transcribe_cut", None)
    if read is None or cfg.parakeet_pause_sec <= 0:
        return {}
    clips = [clip.within_sound(audio) for clip in speech_clips(
        chunks, every, len(audio) / _STT_SR, cfg, _own_clips(route))]
    texts: list[list[M.LlmTranscript]] = []  # of each clip's parts
    failed: set[int] = set()
    full = size = max(1, _batch_size(cfg, route, model))
    while len(texts) < len(clips):
        group = clips[len(texts): len(texts) + size]
        parts = [clip.parts() for clip in group]
        try:
            got = read([_clip(audio, clip.start_sec, clip.end_sec) for clip in group], _STT_SR,
                       cuts=[[end for _, end in p[:-1]] for p in parts])
        except Exception:  # noqa: BLE001 - out of GPU memory, a model error
            got = None
        if got is None:  # out of the except block: its traceback holds the batch's tensors
            _empty_cuda_cache()
            if size > 1:
                size //= 2
                continue
            failed.update(id(c) for c, _ in parts[0])
            got = [[] for _ in group]
        texts.extend(got)
    for second in seconds:
        texts = _read_twice(cfg, second, clips, texts, audio, full)
    heard: dict[int, list[tuple[float, M.LlmTranscript]]] = {id(c): [] for c in chunks}
    for clip, got in zip(clips, texts, strict=True):
        for (c, _), text in zip(clip.parts(), got, strict=False):
            heard[id(c)].append((clip.start_sec - c.start_sec, text))
    return {k: _one_transcript(v) for k, v in heard.items() if k not in failed}


def _read_twice(
    cfg: SttConfig, second: _Second, clips: list[SpeechClip], texts: list[list[M.LlmTranscript]],
    audio: np.ndarray, size: int,
) -> list[list[M.LlmTranscript]]:
    """A Parakeet's `texts` of clips (of each clip's parts) read as one with the second reader's
    (``readings.merged``), in the clips whose speech it reads (``_reads``). TurboCTC hears them
    `size` at a time, as the Parakeet did; Canary, told each one's language, those the Parakeet
    wrote words in. Where a reader fails they stay as they are."""
    out, told = list(texts), second.route.kind == "canary"
    step = max(1, len(clips)) if told else size
    for at in range(0, len(clips), step):
        mine = [(k, langs) for k in range(at, min(at + step, len(clips)))
                if texts[k] and (not told or any(t.words for t in texts[k]))
                and (langs := _reads(cfg, second.route, clips[k]))]
        if not mine:
            continue
        sounds = [_clip(audio, clips[k].start_sec, clips[k].end_sec) for k, _ in mine]
        try:
            read = (second.model.read(sounds, _STT_SR, [langs[0] for _, langs in mine]) if told
                    else second.model.read(sounds, _STT_SR))
        except Exception as exc:  # noqa: BLE001 - out of GPU memory, a model error
            second.failed = second.failed or f"{type(exc).__name__}: {exc}"
            read = None
        if read is None:  # out of the except block: its traceback holds the batch's tensors
            _empty_cuda_cache()
            continue
        for (k, langs), words, sound in zip(mine, read, sounds, strict=True):
            for lang, (a, b, _) in zip(langs, clips[k].pieces, strict=True):
                second.sec[lang] = second.sec.get(lang, 0.0) + b - a
            cuts = [end for _, end in clips[k].parts()[:-1]]
            if told:
                out[k] = _canary_words(texts[k], cuts, words, len(sound) / _STT_SR)
            else:
                out[k] = _second_words(texts[k], cuts, words, readings.ENGLISH
                                       if set(langs) == {"en"} else readings.OTHERS)
    return out


def _reads(cfg: SttConfig, reader: Route, clip: SpeechClip) -> list[str]:
    """The language of each piece of a clip whose speech is the reader's: every piece in its
    languages (for Canary, which is told one, every piece in the same, which holds 1 -
    stt.max_unsupported_mass of them all); [] for any other clip."""
    if not all(reader.takes(_read_as(reader, c), cfg.max_unsupported_mass) for _, _, c in clip.pieces):
        return []
    langs = [c.language or _top_language(c.posterior) or "und" for _, _, c in clip.pieces]
    if reader.kind == "canary":
        if len(set(langs)) > 1 or langs[0] not in (reader.languages or ()):
            return []
        sec = sum(b - a for a, b, _ in clip.pieces)
        sure = sum((b - a) * (_read_as(reader, c) or {}).get(langs[0], 0.0) for a, b, c in clip.pieces)
        if sure < (1 - cfg.max_unsupported_mass) * sec - 1e-9:
            return []
    return langs


def _read_as(reader: Route, chunk: Chunk) -> dict[str, float] | None:
    """A chunk's posterior as `reader` reads it: for Canary, told Croatian, a Croatian chunk's Bosnian
    and Serbian are Croatian, as Bosnian is told to it as Croatian (qw-told2, 2026-11-25, FLEURS bs 100:
    Canary told Croatian 10.71 %, Parakeet 12.84). FLEURS hr in the extra suite, new99zk: language ID
    gives its chunks Bosnian at 0.2-0.3, Croatian under the 0.8 `_reads` asks, and Canary read none of
    them, 9.14 -> 10.67 % with Whisper's detection asked about fewer (stt.detect_few); with this, 8.68
    (new99zm)."""
    post = chunk.posterior
    if (reader.kind != "canary" or not post or "hr" not in (reader.languages or ())
            or (chunk.language or _top_language(post)) != "hr"):
        return post
    out = {k: p for k, p in post.items() if k not in _SERBO_CROATIAN}
    out["hr"] = sum(p for k, p in post.items() if k in _SERBO_CROATIAN)
    return out


def _canary_words(
    texts: list[M.LlmTranscript], cuts: list[float], words: list[M.WhisperWord], sec: float,
) -> list[M.LlmTranscript]:
    """A clip's transcripts by its parts (which end at `cuts`) with Canary's `words` of its `sec`
    seconds in their place, but where the Parakeet is the surer of its own (``readings.merged``):
    each in the part its middle is in. Where Canary wrote nothing, or another text (_CANARY_ALIKE),
    they stay as they are."""
    own = [w for t in texts for w in t.words or []]
    if not words or readings.alike(words, own) < _CANARY_ALIKE:
        return texts
    got = readings.merged(readings.timed(words, own, sec), own, readings.CANARY)
    parts: list[list[M.WhisperWord]] = [[] for _ in texts]
    k = 0
    for w, _ in got:
        k = max(k, min(len(parts) - 1, bisect.bisect_right(cuts, (w.start + w.end) / 2)))
        parts[k].append(w)
    return _with_words(texts, parts)


def _second_words(
    texts: list[M.LlmTranscript], cuts: list[float], words: list[M.WhisperWord],
    weights: readings.Weights,
) -> list[M.LlmTranscript]:
    """A clip's transcripts by its parts (which end at `cuts`) with the words of the second
    reader that ``readings.merged`` takes: one in the place of a part's words is that part's, one
    between two words is where its middle is."""
    own = [(w, k) for k, t in enumerate(texts) for w in t.words or []]
    got = readings.merged([w for w, _ in own], words, weights)
    parts: list[list[M.WhisperWord]] = [[] for _ in texts]
    after = len(texts) - 1  # the part of the word after
    where: list[int] = []
    for w, i in reversed(got):
        after = own[i][1] if i is not None else min(
            after, bisect.bisect_right(cuts, (w.start + w.end) / 2))
        where.append(after)
    k = 0
    for (w, _), part in zip(got, reversed(where), strict=True):
        k = max(k, part)
        parts[k].append(w)
    return _with_words(texts, parts)


def _with_words(
    texts: list[M.LlmTranscript], parts: list[list[M.WhisperWord]],
) -> list[M.LlmTranscript]:
    """`texts` with the words of `parts`, where those are others."""
    return [t if [w.text for w in ws] == [w.text for w in t.words or []] else
            replace(t, text="".join(w.text for w in ws).strip(), words=ws)
            for t, ws in zip(texts, parts, strict=True)]


def _one_transcript(parts: list[tuple[float, M.LlmTranscript]]) -> M.LlmTranscript:
    """A chunk's transcripts, each with the seconds it is timed off by, as one."""
    said = [(at, t) for at, t in parts if t.text]
    if not said:
        return M.LlmTranscript("", None, None, None, words=[])
    words = [replace(w, start=w.start + at, end=w.end + at) for at, t in said for w in t.words or []]
    scored = [(len(t.words or []) or 1, t.avg_logprob) for _, t in said if t.avg_logprob is not None]
    lp = sum(n * x for n, x in scored) / sum(n for n, _ in scored) if scored else None
    return M.LlmTranscript(" ".join(t.text for _, t in said), None, lp, None, words=words)


def _whisper_ahead(
    cfg: SttConfig, model, chunks: list[Chunk], audio: np.ndarray, size: int,
) -> dict[int, M.WhisperTranscript]:
    """The greedy decodes of a meeting's first pass (``meeting_route``), by id(chunk), `size`
    chunks of one language at a time, longest first (a batch decodes until its longest text
    ends); the next batch's log-mel features are made on a worker thread while this one decodes
    (``speaker_stt._decode_windows`` does the same). A batch that fails is left out: its chunks
    decode one at a time in their turn, and fail or not on their own."""
    out: dict[int, M.WhisperTranscript] = {}
    many = getattr(model, "transcribe_many", None)
    if size < 2 or many is None:
        return out
    ahead = getattr(model, "_features_ahead", None)
    groups: list[list[Chunk]] = []
    for lang in dict.fromkeys(c.language for c in chunks):
        if whisper_language(lang) is None:
            continue
        mine = sorted((c for c in chunks if c.language == lang),
                      key=lambda c: c.start_sec - c.end_sec)
        groups += [mine[i : i + size] for i in range(0, len(mine), size)]

    def clips(group: list[Chunk]) -> list[np.ndarray]:
        return [_clip(audio, c.start_sec, c.end_sec) for c in group]

    for i, group in enumerate(groups):
        try:
            if ahead is not None and i + 1 < len(groups):
                ahead(clips(groups[i + 1]), _STT_SR, thread=True, keep=True)
            got = many(clips(group), _STT_SR, language=whisper_language(group[0].language),
                       beam_size=1, keywords=cfg.keywords, word_timestamps=True)
        except Exception:  # noqa: BLE001 - out of GPU memory, a model error: one at a time
            got = None
        if got is None:  # out of the except block: its traceback holds the batch's tensors
            _empty_cuda_cache()
            continue
        out.update((id(c), res) for c, res in zip(group, got, strict=True))
    if hasattr(model, "forget_encoding"):
        model.forget_encoding()  # features made ahead and not taken (a batch that failed)
    return out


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
    if route.kind == "parakeet":
        own = fastconformer.MODELS.get(route.model)
        if route.model.startswith(fastconformer.OMNI):
            return S.ModelInfo(name="omniasr-ctc", model=route.model, dtype=M.whisper_dtype_name(device))
        if own is not None and (not own.half or route.model.startswith(fastconformer.INDIC)):
            return S.ModelInfo(name="fastconformer-rnnt", model=route.model,
                               dtype=M.torch_dtype_name(device) if own.half else "float32")
        return S.ModelInfo(name="parakeet-tdt", model=route.model,
                           dtype=M.torch_dtype_name(device))
    if route.kind == "turboctc":
        return S.ModelInfo(name="granite-speech-turboctc", model=route.model,
                           dtype=M.torch_dtype_name(device))
    if route.kind == "canary":
        return S.ModelInfo(name="canary", model=route.model, dtype=M.whisper_dtype_name(device))
    if route.kind == "marks":
        return S.ModelInfo(name="punctuation", model=route.model, dtype=M.torch_dtype_name(device))
    return S.ModelInfo(name="whisper", model=route.model, dtype=M.whisper_dtype_name(device))


def _to_stt_rate(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == _STT_SR:
        return np.asarray(audio, dtype=np.float32)
    from scipy.signal import resample_poly

    return resample_poly(audio, _STT_SR, sr).astype(np.float32)


def _whisper_decode(model, clip: np.ndarray, language: str | None, cfg: SttConfig,
                    digits: bool = False, beat: float | None = None, beam: int | None = None):
    """One chunk through ``stt_models.Whisper.transcribe``, without the subtitle credits
    Whisper writes where nobody says them (``stt.whisper_drop_fillers``); with `digits`, its
    spelled numbers as digits (``stt.spelled_numbers``). `beat`: the decoding is kept only
    when its mean log-probability is above this; under ``stt.alt_sample_floor`` one that
    cannot be comes back without text or log-probability. `beam`: the beams (None:
    stt.beam_size)."""
    extra = {}
    if beat is not None and cfg.alt_sample_floor and getattr(model, "bounds_alternatives", False):
        extra["beat"] = beat
    out = model.transcribe(
        clip, _STT_SR, language=language, beam_size=beam or cfg.beam_size, keywords=cfg.keywords,
        word_timestamps=cfg.word_timestamps, **extra,
    )
    if cfg.whisper_drop_fillers:
        out = M.strip_whisper_fillers(out)
    return M.whisper_digits(out) if digits else out


def standard_letters(segments: list[SttSegment]) -> None:
    """Each segment in a language of ``orthography.languages()`` with its standard letters, in its
    text and its words' text and raw text (``stt.standard_letters``; a letter for a letter, or
    in an Indic script for the one to three its own writes it with: timings stay). What is heard
    as Serbian in a file with more Croatian and Bosnian stays in their Latin letters."""
    langs = orthography.languages()
    n = {x: sum(len(s.text.split()) for s in segments if s.language == x) for x in ("sr", "hr", "bs")}
    if n["sr"] < n["hr"] + n["bs"]:
        langs -= {"sr"}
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


def _reader_routes(cfg: SttConfig) -> list[Route]:
    """stt.second_readers as routes: their repos and the languages they read."""
    if cfg.parakeet_pause_sec <= 0:
        return []
    return [Route(r.backend, r.model, frozenset(canonical_lang(x) for x in r.languages))
            for r in cfg.second_readers]


def _siblings(language: str) -> frozenset[str]:
    """The other languages of `language`'s _SIBLING_GROUPS group."""
    return frozenset().union(*(g for g in _SIBLING_GROUPS if language in g)) - {language}


def _siblings_share(chunk: Chunk, language: str) -> float:
    near = _siblings(language)
    return sum(p for k, p in (chunk.posterior or {}).items() if canonical_lang(k) in near)


def _read_words(text: str) -> list[str]:
    return [w.lower() for w in _TEXT_WORD.findall(text)]


def reading_language(
    first: list[M.WhisperWord], second: list[M.WhisperWord], own: dict[str, frozenset[str]],
    main: str | None = None, small: set[str] | frozenset[str] = frozenset(),
    alike: str | None = None,
) -> str | None:
    """The language two models' readings of a piece show, else None. They show the one whose
    function words (`own`, ``distinctive_function_words``) they hold, more than _TEXT_CHECK_RATIO
    times any other's: the first's reading, when both write the same (_READ_SAME of their letters)
    and are sure of it (the mean probability of either's words _READ_SURE); or each of them, with
    _READ_WORDS or more of them, when they are less sure (_READ_SURE_LONG) or write other words
    (a long piece, speakers over one another). A piece of nothing but `small` words (fillers,
    backchannels) that both write is the `main` language's, and with `alike` any piece both write the
    same, sure of it, that shows no language (names, "Hello.") is that one's."""
    if not first or not second:
        return None
    said = [[x for w in ws for x in _read_words(w.text)] for ws in (first, second)]
    (lang, n), (lang2, n2) = (_shown(words, own) for words in said)
    sure = min(sum(w.probability for w in ws) / len(ws) for ws in (first, second))
    if lang is not None and lang == lang2 and min(n, n2) >= _READ_WORDS and sure >= _READ_SURE_LONG:
        return lang
    if sure < _READ_SURE:
        return None
    a, b = ("".join(readings.word_key(w.text) for w in ws) for ws in (first, second))
    same = sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    if not a or not b or 2 * same < _READ_SAME * (len(a) + len(b)):
        return None
    if lang is None and main and said[0] and small.issuperset(said[0]):
        return main
    return lang or alike


def _shown(words: list[str], own: dict[str, frozenset[str]]) -> tuple[str | None, int]:
    """The language of which `words` hold more function words (`own`) than _TEXT_CHECK_RATIO times
    any other's, and how many; (None, 0) without one."""
    hits = sorted(((sum(w in v for w in words), k) for k, v in own.items()), reverse=True)
    if hits and hits[0][0] > _TEXT_CHECK_RATIO * (hits[1][0] if len(hits) > 1 else 0):
        return hits[0][1], hits[0][0]
    return None, 0


def with_margins(
    chunks: list[Chunk], every: list[Chunk], duration: float, margin: float,
) -> list[tuple[float, float]]:
    """The seconds of each of `chunks` (some of `every`) with up to `margin` more at either end,
    at most halfway to the chunk beside it."""
    order = sorted(every, key=lambda c: c.start_sec)
    at = {id(c): k for k, c in enumerate(order)}
    out = []
    for c in chunks:
        k = at[id(c)]
        before = (c.start_sec - order[k - 1].end_sec) / 2 if k else c.start_sec
        after = ((order[k + 1].start_sec if k + 1 < len(order) else 2 * duration - c.end_sec)
                 - c.end_sec) / 2
        out.append((c.start_sec - max(0.0, min(margin, before)),
                    c.end_sec + max(0.0, min(margin, after))))
    return out


def widen(
    chunks: list[Chunk], every: list[Chunk], audio: np.ndarray, margin: float, limit: float,
    within: tuple[float, float] | None = None,
) -> None:
    """Each of `chunks` (some of `every`) begins and ends up to `margin` seconds beside its speech
    (``with_margins``): up to the recording's digital silence, not outside `within`, and at most
    `limit` seconds long in all."""
    lo, hi = within or (0.0, len(audio) / _STT_SR)
    for c, (a, b) in zip(chunks, with_margins(chunks, every, len(audio) / _STT_SR, margin), strict=True):
        room = max(0.0, limit - (c.end_sec - c.start_sec)) / 2
        a, b = within_sound(audio, max(a, lo, c.start_sec - room), c.start_sec, c.end_sec,
                            min(b, hi, c.end_sec + room))
        c.start_sec, c.end_sec = min(a, c.start_sec), max(b, c.end_sec)


def within_sound(
    audio: np.ndarray, start: float, a: float, b: float, end: float,
) -> tuple[float, float]:
    """`start` and `end` around the speech from `a` to `b` seconds, moved up to the digital
    silence (_SILENT_SEC of it) between them and the speech: TurboCTC writes "Yeah." into it."""
    n = round(_SILENT_SEC * _STT_SR)

    def reach(x: np.ndarray) -> int:
        loud = np.flatnonzero(np.abs(x) > _SILENT)
        if not len(loud) or loud[0] > n:
            return 0
        gaps = np.flatnonzero(np.diff(loud) > n)
        last = int(loud[gaps[0]] if len(gaps) else loud[-1])
        return len(x) if len(x) - 1 - last <= n and not len(gaps) else last + 1

    i, k = round(a * _STT_SR), round(b * _STT_SR)
    before = reach(audio[max(0, round(start * _STT_SR)):i][::-1])
    after = reach(audio[k:round(end * _STT_SR)])
    return max(start, a - before / _STT_SR), min(end, b + after / _STT_SR)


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
                                  whisper_language(language), cfg, _digit_route(cfg, route),
                                  beam=route.beam)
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
    return [SttSegment(
        start_sec=chunk.start_sec,
        end_sec=chunk.end_sec,
        text=text,
        language=language,
        avg_logprob=out.avg_logprob,
        no_speech_prob=out.no_speech_prob,
        words=_chunk_words(out.words, chunk),
    )]


def _chunk_words(timed: list[M.WhisperWord], chunk: Chunk) -> list[SttWord]:
    """A chunk's timed words in file time, clamped to the chunk and pulled into its speech."""

    def t(x: float) -> float:
        return min(chunk.end_sec, max(chunk.start_sec, chunk.start_sec + float(x)))

    words = [
        SttWord(
            text=w.text.strip(), start_sec=t(w.start), end_sec=max(t(w.start), t(w.end)),
            confidence=None if w.probability is None else float(w.probability), raw=w.text,
        )
        for w in timed
        if w.text and w.text.strip()
    ]
    snap_to_speech(words, chunk.pieces or [(chunk.start_sec, chunk.end_sec)])
    return words


def _retime_whisper(cfg: SttConfig, seg: SttSegment) -> bool:
    """Whether a Whisper segment goes to the forced aligner for its word timings."""
    return (
        cfg.align_whisper and cfg.word_timestamps and cfg.aligner != "none"
        and seg.language in M.ALIGNER_LANGUAGES
    )


def snap_to_speech(words: list[SttWord], pieces: list[tuple[float, float]]) -> None:
    """Move each word into one stretch of speech (`pieces`, the VAD regions of its chunk,
    touching ones joined), in place: its start and end are clamped to that stretch.
    Whisper's DTW lets a word after a pause start in the silence before it (a word lasts
    until the next word starts, so the one before it ends there too); the heuristics of
    ``stt_models.align_words`` catch only the longest of these. The forced aligner gives
    the first word after a long pause the whole silence before it, and the last word
    before one the silence after it. A word over one stretch goes there; one spanning a
    pause goes after it when a stronger break comes before the word than after it (a
    sentence end over a clause end over none: "interpersonnelle. Au", "profitability,
    these", "redonda. Además,"), before it when the stronger break comes after the word,
    else to the stretch it overlaps most. Overlap alone sent a short first word after a
    pause back into the speech before it (FLEURS fr "Au", SPGI "these", 2026-11-22: the
    stretch before it reaches past the last word of its sentence). The punctuation moves
    a word only when the stretch it overlaps most holds another word too: alone there, the
    word is what was said in it (FLEURS ta, arm new59: a sentence's last word after a 0.1 s
    pause, "ஓடிஹென்றனர்." 576.74-577.96 s, went into the speech before it as 0.31 s, and the
    stretch it left, empty, was decoded again as a hole; the pauses were 0.10, 0.20 and
    0.55 s) - unless the pause is _HELD_PAUSE_SEC or longer, which no word holds (arm
    new61: mix_es "Vogel", aligned from its segment's start 32.48 s to 34.64, stayed in a
    0.57 s stretch of its own before a 1.15 s pause, the sentence it begins after it;
    Earnings-22 "Development," likewise across 2.05 s). A word over one stretch but mostly
    in the silence beside it spans the pause too when its edge stops short of the speech
    across it by _TOUCH_SEC or less: the aligner gave AMI ES2004d's first word "I"
    400.02-402.18 s, 0.07 s of it in the speech before the pause, which ends with "Yeah.",
    and the speech after it starts at 402.27; it goes there, at that start, with no
    length. A word overlapping no speech is left alone."""
    spans = union_spans(pieces)
    starts = [a for a, _b in spans]
    levels = break_levels([w.text for w in words]) if len(spans) > 1 else []
    hits_of: list[list[tuple[int, float]]] = []  # per word: (stretch, overlap), in time order
    for w in words:
        hits = []
        k = max(0, bisect.bisect_right(starts, w.start_sec) - 1)
        while k < len(spans) and spans[k][0] < w.end_sec:
            a, b = spans[k]
            overlap = min(w.end_sec, b) - max(w.start_sec, a)
            if overlap > 0:
                hits.append((k, overlap))
            k += 1
        if len(hits) == 1 and 2 * hits[0][1] < w.end_sec - w.start_sec:
            k = hits[0][0]
            if w.start_sec < spans[k][0] and k > 0 and (
                    w.start_sec - spans[k - 1][1] <= _TOUCH_SEC):
                hits.insert(0, (k - 1, 0.0))
            if w.end_sec > spans[k][1] and k + 1 < len(spans) and (
                    spans[k + 1][0] - w.end_sec <= _TOUCH_SEC):
                hits.append((k + 1, 0.0))
        hits_of.append(hits)
    most = [max(hits, key=lambda h: h[1])[0] if hits else None for hits in hits_of]
    held: dict[int, int] = {}  # stretch -> words overlapping it most
    for k in most:
        if k is not None:
            held[k] = held.get(k, 0) + 1
    for i, (w, hits) in enumerate(zip(words, hits_of, strict=True)):
        best = most[i]
        if len(hits) > 1:
            before, after = (levels[i - 1] if i > 0 else 0), levels[i]
            side = hits[-1][0] if before > after else hits[0][0] if after > before else best
            lo, hi = min(best, side), max(best, side)
            if held[best] > 1 or spans[hi][0] - spans[lo][1] >= _HELD_PAUSE_SEC:
                best = side
        if best is not None:
            a, b = spans[best]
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
