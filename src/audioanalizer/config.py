"""Runtime configuration. Everything tunable lives here, not in stage code.

Backends: every model-backed stage has a model-free fallback so the pipeline runs
end-to-end before any weights are downloaded (and in tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR_ENV = "AUDIOANALIZER_MODELS_DIR"


def _hub_follows_env(offline: bool) -> None:
    """huggingface_hub reads its cache folder and offline switch from the environment once,
    when it is imported. In a program that imported it before ``Config.apply_env``, a loader
    that takes no cache_dir (the sentiment model's) looked in the default cache and, online,
    fetched what was not there. Its constants are set to what the environment now says."""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return  # imported later, it reads the environment as set
    constants.HF_HUB_CACHE = os.environ["HF_HUB_CACHE"]
    if hasattr(constants, "HUGGINGFACE_HUB_CACHE"):  # the older name, still read in places
        constants.HUGGINGFACE_HUB_CACHE = os.environ["HF_HUB_CACHE"]
    if offline:
        constants.HF_HUB_OFFLINE = True


def default_models_dir() -> Path:
    """``$AUDIOANALIZER_MODELS_DIR``, else ``~/.cache/audioanalizer/models``.

    Not inside the project: a checkout in a synced folder (OneDrive, Dropbox) would upload
    gigabytes of weights and may evict them to the cloud ("files on demand")."""
    env = os.environ.get(MODELS_DIR_ENV)
    return Path(env).expanduser() if env else Path.home() / ".cache" / "audioanalizer" / "models"


class _Cfg(BaseModel):
    """Base for every config block: a misspelt YAML key is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


SttBackendName = Literal["granite", "qwen3-asr", "whisper"]


class SttTier(_Cfg):
    """One model of the tiered STT router (``stt.backend: tiered``).

    Each piece of speech goes to the first tier that may take its language (see
    ``SttConfig.max_unsupported_mass``); a tier that cannot be loaded hands its pieces to
    the next tier that may take them."""

    backend: SttBackendName
    # None: the backend's default (granite / qwen3-asr: their HF repo id; whisper: stt.model)
    model: str | None = None
    # Canonical ISO 639 codes this tier transcribes. None: the backend's own list
    # (whisper: any language). Narrow it to keep a tier off languages it handles badly.
    languages: list[str] | None = None
    # Pass the language-ID language to the model. Off by default for the speech-LLM tiers:
    # a forced language on mixed speech (Korean with English terms) can transliterate or
    # translate the other language, and both detect the language themselves.
    force_language: bool | None = None  # None: True for whisper, else False


def _default_tiers() -> list[SttTier]:
    # Per language, the model measured best (bench/RESULTS.md, FLEURS, VoxPopuli and the
    # language mixes, 150 utterances per language, moved only where the paired 95 % interval
    # excludes no difference and no set says the opposite): Whisper for Spanish, German and
    # Italian, Qwen3-ASR for Portuguese. Italian went to Whisper once sparse chunks were
    # decoded again (stt.sparse_redecode_ratio): before, Whisper skipped whole sentences of
    # parliament speech (VoxPopuli) and was clearly worse there. German followed once short
    # pieces the classifier misplaces took their span's language (stt.span_language_share)
    # and sentences skipped beside well-decoded speech were decoded again
    # (stt.sparse_hole_ratio): Whisper clearly better on FLEURS, level on VoxPopuli.
    # Japanese followed on 650 FLEURS utterances (2026-11-12): sentences read twice in a row,
    # which the speech LLMs write once, and Whisper clearly ahead of Granite even with their
    # chunks decoded again (stt.sparse_redecode_llm), read once too; the Japanese mixes
    # level or better. On Portuguese Whisper is level with Qwen3-ASR on FLEURS and dropped
    # whole utterances in a session mixed with English. The narrowed tiers come first and
    # take a piece only when 80 % of its posterior is on their languages, so mixed Spanish,
    # Portuguese or Japanese with English still reaches Granite, and mixed Italian and
    # English Qwen3-ASR.
    # Greek followed on 400 FLEURS el_gr utterances through the whole STT path (2026-11-21,
    # bench/RESULTS.md): it had reached Qwen3-ASR as one of its other languages, never
    # measured; Whisper 35.46 -> 15.53 % per utterance (-19.93, CI -21.83 to -18.08), each
    # edit charged where it falls in the session's reference 28.16 -> 14.99 % (-13.17, CI
    # -14.74 to -11.75), and 1.3x faster. Dutch, Swedish, Romanian, Turkish and Macedonian
    # followed the same way (400 FLEURS utterances each, 2026-11-21), assignment-blind against
    # Qwen3-ASR: nl -2.69 points (CI -3.83 to -1.70), sv -11.24 (-12.72 to -9.81), ro -10.99
    # (-12.48 to -9.59), tr -2.78 (-3.81 to -1.63), mk -3.85 (-5.03 to -2.72); Indonesian
    # stays (-0.13, CI -0.87 to +0.62). finetuned.yaml sends them to their fine-tunes.
    # Dutch went back to Qwen3-ASR after the whole A/B suite (arm new55, 2026-11-21): language
    # ID hears Dutch-accented English as Dutch (AMI TS3003a, 16-710 s at 0.94); forced to
    # Dutch, Whisper sent 25 chunks back to English, decoded 8 both ways and kept Dutch, left a
    # Dutch sentence in an English meeting, made its STT 168 -> 197 s, and wrote "Hezbollah
    # en Hamas" in VoxPopuli English. Romanian stays on Qwen3-ASR too: with sv ro tr mk (arm
    # new56) FLEURS Italian was +0.21 (CI -0.08 to +0.50), the same 13 changed utterances as
    # new55 (Italian pieces with part of their posterior on Romanian went to Whisper instead of
    # Qwen3-ASR and lost words at session joins), and VoxPopuli English +0.04 ("legislations");
    # with sv tr mk alone (arm new57, 2026-11-22) every utterance set and meeting is level but
    # AMI EN2002a, 29.08 -> 29.06 (a chunk heard as Swedish loses an inserted "Yes.").
    return [
        SttTier(
            backend="whisper",
            languages=["es", "de", "it", "ja", "el", "sv", "tr", "mk"],
        ),
        SttTier(backend="qwen3-asr", languages=["pt"]),
        SttTier(backend="granite"),  # English, French, and the mixes with English
        SttTier(backend="qwen3-asr"),  # Korean, Chinese and its other languages
        SttTier(backend="whisper"),
    ]


class TargetSpeakerConfig(_Cfg):
    # Speaker-attributed transcription of multi-speaker speech (stage speaker_stt, after stt):
    # DiCoW (BUT-FIT/DiCoW_v3_3, CC-BY-4.0 weights: Whisper large-v3-turbo conditioned on the
    # diarization) writes each diarized speaker's words, overlapped speech included, in place
    # of the first-pass transcript, which lends them its casing and punctuation. With the gate
    # below, on four AMI test meetings speaker-attributed WER (cpWER) 30.9 -> 20.9 % and WER
    # 24.9 -> 24.6 %; on four ICSI meetings (held out) cpWER 24.9 -> 20.1 %, WER 19.9 -> 19.2 %;
    # speeches (VoxPopuli) gated out, unchanged (bench/RESULTS.md, "Speaker-attributed STT").
    # On by default since 2026-11-16. none: the first-pass transcript, each word given the
    # speaker diarized under it (stage align).
    backend: Literal["dicow", "none"] = "dicow"
    model: str = "BUT-FIT/DiCoW_v3_3"  # HF repo id or local folder
    # It runs when the first pass wrote at least `min_language_share` of its words in these
    # languages and diarization found at least `min_speakers` speakers. DiCoW was trained
    # on English only (AMI, NOTSOFAR-1, LibriMix).
    languages: list[str] = Field(default_factory=lambda: ["en"])
    min_language_share: float = Field(0.95, ge=0, le=1)
    min_speakers: int = Field(2, ge=1)
    # ... and the diarized speaker changes per minute of speech (a turn: one speaker's
    # segments less than 0.5 s apart) reach this: conversation, not speeches. The four AMI
    # meetings change speaker 14-24 times a minute (median turn 0.6-0.9 s), where DiCoW was
    # better on every meeting; synthetic sessions of VoxPopuli speeches 3-7 times (median
    # turn 3-16 s), where its words were worse than the first pass's (WER 6.1 -> 10.2 % on
    # the clean ones). Set before ICSI was run and kept: ICSI's Bro021 (7.9) and Bns001 (4.7)
    # fall under it, though DiCoW's cpWER was better there too (its WER on Bns001 0.1 worse).
    # 0: whenever the other conditions hold.
    min_changes_per_min: float = Field(10.0, ge=0)
    # Per speaker, its diarized speech is decoded in windows of at most `max_window_sec`
    # (Whisper's 30 s): segments less than `merge_gap_sec` apart share a window, `pad_sec`
    # of audio is kept on each side, a longer stretch is cut at its quietest frame.
    max_window_sec: float = Field(30.0, gt=1, le=30.0)
    merge_gap_sec: float = Field(2.0, ge=0)
    pad_sec: float = Field(0.3, ge=0, le=2.0)
    beam_size: int = Field(1, ge=1)  # greedy, as in the trial
    # Windows decoded together on the GPU (the encoder and the first decode batched, longest
    # windows first); 1: one window at a time. A batch the GPU has no memory for is halved.
    batch_windows: int = Field(8, ge=1)
    # sdpa attention for the encoder and scoring, eager in the word-timing pass and inside the
    # graph's decode steps (as stt.whisper_sdpa describes). Unlike Whisper's, worth it here:
    # eight windows' encoder attention at once (opt-gfix2, 71 AMI windows at batch 8: eager
    # 28.9 s and 3107 MB, sdpa 21.8 s and 1912 MB).
    sdpa: bool = True
    # Whisper's CUDA-graph decoding steps (stt.graph_decode) for DiCoW's decodes too
    # (opt-gfix2: sdpa + graph 21.0 s, 2303 MB; texts 70/71 and WER 14.55 % as eager's).
    graph_decode: bool = True
    # stt.loop_stop for DiCoW's decodes (with timestamp tokens: the text of a hypothesis's
    # segments is read, the text the fallback's repetition test reads). On in arm new44 for
    # its A/B (2026-11-20).
    loop_stop: bool = True
    # A DiCoW word takes the cased, punctuated text of the first-pass word with the same
    # letters closest in time, within this many seconds; 0: DiCoW's lower-case text.
    format_max_shift_sec: float = Field(1.0, ge=0)


class SttConfig(_Cfg):
    # tiered: Whisper / Qwen3-ASR / IBM Granite Speech, chosen per piece of speech by its
    # language (see `tiers`); whisper: one model for everything.
    backend: Literal["tiered", "whisper", "none"] = "tiered"
    tiers: list[SttTier] = Field(default_factory=_default_tiers, min_length=1)
    # A tier may take a piece of speech when at most this share of the piece's language-ID
    # posterior lies on languages the tier lacks. The error is asymmetric: Korean sent to a
    # model without Korean is lost, English sent to the next tier costs a little accuracy.
    max_unsupported_mass: float = Field(0.2, ge=0, le=1)
    # How the language-ID windows over a piece of speech are pooled into its posterior:
    # mean, or geometric (normalised geometric mean: a language only one window gives is
    # damped, so the classifier's scattered guesses on English do not add up).
    window_pooling: Literal["mean", "geometric"] = "mean"
    # Each piece's posterior times the file's mean language-ID posterior to this power
    # (0: off): languages the file speaks keep their weight, a stray guess on one piece
    # loses it. Measured with bench/route_sim.py.
    file_language_prior: float = Field(0.0, ge=0, le=2)
    # A chunk only the catch-all Whisper route takes gets a second opinion first: Whisper's
    # language detection on it, multiplied with the classifier's posterior, routes it again
    # (the classifier hears much far-field and accented English as Welsh, Latin, Swahili).
    whisper_route_check: bool = True
    # A chunk in a language span, with no more speech than language_id.min_dwell_sec (too
    # short for a span of its own), whose language-ID posterior gives the languages of the
    # file's spans less than half (a language the file shows nowhere else) is checked by
    # Whisper's detection too (with whisper_route_check), whatever route it was planned
    # for; it takes the span language when Whisper gives that language at least this share
    # of what it gives its own top language, and more than the classifier's language,
    # failing that the file's span language Whisper hears most, on the same terms (a
    # longer chunk left to the catch-all Whisper is forced to that language rather than
    # its span's; 0: off). German cut into 1-2 s pieces the classifier is sure are Luxembourgish, Yiddish
    # or Czech, which Whisper hears as German, is then decoded as German, with the speech
    # around it.
    span_language_share: float = Field(0.8, ge=0, le=1)
    # Such a chunk that takes a language a speech LLM transcribes joins that LLM's chunks
    # around it (False), or is decoded by Whisper alone, forced to it (True: Granite left
    # out the start of German chunks a piece merged into, when German went to Granite; on
    # French, cut out of Granite's sentences, 1-3 s pieces lost words: FLEURS French 9.23
    # with it, 8.63 without).
    span_piece_alone: bool = False
    # Such a chunk that takes no language there, and on which the two detectors' top
    # languages differ (the classifier Tatar, Whisper Russian, on 1.3 s of "Denken Sie
    # daran"), is decoded by Whisper alone, forced to its span language; when Whisper's
    # detection vetoes that language (min_forced_language_prob) it is decoded in both and
    # the more probable decoding is kept (as rescore_language_mass does). A short switch
    # both detectors hear stays as it was. False: off.
    span_doubt_rescore: bool = True
    # A segment's language label is checked against its words: when, among English,
    # Spanish, French, German, Portuguese and Italian, another language's own function
    # words (data/lexicons/stopwords.json, those no other of the six lists) clearly
    # dominate it, the label moves to that language; the text stays as it is. Whisper forced
    # to a German span writes the English it hears in English, labelled German. False: off.
    text_language_check: bool = True
    # A language with under 10 % of the transcribed speech (no code switch, as in
    # language.code_switching_detected) in a file one language holds 80 % of is decoded
    # again in that language, run of segments by run, when Whisper's detection on it still
    # gives that language min_forced_language_prob (STT_MINORITY_REDECODED). Forced to the
    # classifier's Dutch or Welsh, Whisper translates accented English ("First I will
    # introduce myself" -> "bestel introduceer mezelf"); all 36 such segments of three AMI
    # meetings were English. A short switch Whisper hears clearly stays. False: off.
    redecode_minority: bool = True
    # Unload a tier's model before the next tier loads (8 GB VRAM holds one at a time).
    unload_between_tiers: bool = True
    # Word timings for tiers that return plain text (granite, qwen3-asr): forced alignment.
    aligner: Literal["qwen3-forced-aligner", "none"] = "qwen3-forced-aligner"
    aligner_model: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    # Names and terms to bias recognition towards (people, products, jargon); passed to every
    # tier that supports biasing (granite keyword list, qwen3-asr context, Whisper prompt).
    keywords: list[str] = Field(default_factory=list)
    granite_model: str = "ibm-granite/granite-speech-5.0-2b"
    # the transformers-native checkpoint (the plain repo is for the qwen-asr package)
    qwen_asr_model: str = "Qwen/Qwen3-ASR-1.7B-hf"
    # speech-LLM decoding cap per chunk (a 30 s chunk is a few hundred tokens)
    llm_max_new_tokens: int = Field(448, ge=16)
    # Speech-LLM chunks (Granite, Qwen3-ASR) decoded together on the GPU: each chunk's audio
    # encoded and its prompt prefilled alone, the steps after the first token batched over the
    # next chunks of the route. None (default): Granite with the CUDA graph decoder the next 12,
    # as many at a time as its step cache budget allows (_GraphGreedy.ROW_BUDGET: 3 at 30 s
    # chunks, 1.5x faster decoding, the same texts as one at a time up to the rounding of
    # batched kernels); Qwen3-ASR, and anything without the graph decoder, one at a time
    # (QwenAsr.BATCH_AHEAD: its batched rows cost a real error on FLEURS Korean). A number: that
    # many for both (without the graph decoder padded into one generate batch); 1: one at a time.
    # A batch that fails is decoded chunk by chunk, as before.
    llm_batch: int | None = Field(None, ge=1)
    # The chunks a batch of those decodes together go longest first (by prompt length, which
    # holds the clip's audio): a group steps until its longest row ends, so rows of about the
    # same length share their steps (opt-loop-probe-n43, EN2002a: Granite's groups of 3 ran 3,371
    # steps; each 12 sorted by the tokens they wrote, 2,601). Each row's text as before up to the rounding of
    # the attention kernel (its group's prompt alignment). False: in the order of the audio. Off
    # (2026-11-20): new47's A/B against new44 changed 17 of about 3,100 utterances' texts, all Granite
    # rows of the same route (rounding: gigaspeech +0.11 points, ls_other +0.08, fleurs_fr_fr -0.07),
    # 6,650 errors on the sets against 6,647, so it fails the A/B rule (a set at most +0.10, the
    # sets' errors not more). With llm_align_rows 128 (arm new49, every row's place in the cache
    # its own) it failed too: 6,653 errors against new48's 6,647, gigaspeech and ls_other +0.11,
    # ICSI WER 18.12 -> 18.21, for 1.01x (2026-11-20).
    llm_sort_rows: bool = False
    # Decoding steps replayed from a CUDA graph (the step's Python and kernel launches
    # skipped; the same tokens up to the attention kernels' rounding): Granite and Qwen3-ASR
    # greedy steps, Whisper's beam search and sampling steps inside generate. Off, or where
    # it cannot run (CPU; for the LLMs no sdpa or adapters loaded): transformers' generate.
    graph_decode: bool = True
    # Whisper's and DiCoW's beam search read their stop condition one step late (the GPU no
    # longer waits while each step's Python runs; the decode ends one step later, which
    # changes no token: stt_models._LaggedStop). False: read after every step, as generate does.
    lagged_stop: bool = True
    # A Whisper decode of a clip (beam search, or a sampling attempt of the fallback; in a
    # batch, each clip on its own) ends once every running hypothesis of it has repeated
    # itself into a loop (gzip ratio over stt_models.LOOP_STOP_RATIO after at least
    # LOOP_STOP_MIN_TOKENS tokens, no hypothesis ended so far): such an attempt fails as the
    # loop run to the token limit fails, so the fallback goes on as before; where the loop's
    # own mean log-probability could decide the result (every attempt a loop, or it may be
    # silence) it is decoded whole (stt_models.decode_with_fallback). Not exact where a loop
    # would have ended in text that passes. DiCoW's: stt.target_speaker.loop_stop. False:
    # every decode runs to <|endoftext|> or the token limit. On in arms new43 (one clip's
    # decodes) and new44 (batches too) for their A/B against new42 (2026-11-20).
    loop_stop: bool = True
    # Under loop_stop, a beam decode is also cut after one of its hypotheses ended (an <|endoftext|>
    # among its best candidates at some step) once every running one loops; where that ended one
    # then scores above the cut loop, the decode runs again whole, since the loop could have
    # overtaken it. opt-loop-probe-n44: Whisper beam decodes of one clip ran to the token limit
    # uncut, loops by their ratio (EN2002a seven of about 7.9 s each, 6.9-31.9; EN2002b six, ES2004a
    # and meet one each). Not with timestamp tokens (DiCoW). False: such a decode runs on as before,
    # to the limit. On in arm new46 for its A/B (2026-11-20).
    loop_stop_ended: bool = True
    # Whisper on transformers (HF repo id or local folder; openai/whisper-large-v3 is
    # Apache-2.0): its tier, language detection when language ID has no answer, last resort.
    # float16 on CUDA, float32 on CPU.
    model: str = "openai/whisper-large-v3"
    beam_size: int = Field(5, ge=1)
    # Whisper's attention kernels. True: sdpa for the encoder, language detection and the
    # scoring pass (the graph's decode steps stay eager), eager only for the pass that reads
    # the alignment heads' cross-attention for the word timings (sdpa gives no weights).
    # False: eager throughout. Off: with the graph decode on, sdpa added only 3 % (opt-gfix2,
    # 39 clips: 65.0 -> 62.8 s) and changed a text, where eager with the graph gives
    # generate's texts, word times and log-probabilities exactly (2.04x).
    whisper_sdpa: bool = False
    # Language detection of the chunks without evidence (and of those the checks doubt) in
    # detect_batch clips per encoder call and decoder step, in sdpa attention when detect_sdpa,
    # whatever whisper_sdpa is (Whisper.detect_languages). Its encodings are not kept for the
    # decodes, which encode as before, so their texts are what they were; a probability moves
    # by batched and sdpa kernels' rounding. opt-det-batch (2026-11-20, 48 ICSI clips of
    # 0.8-9 s): 264.5 -> 182.5 ms a clip at 4 with sdpa (1.45x; sdpa alone 1.31x, eager in
    # fours 1.06x, sdpa in eights 1.47x), peak CUDA 3,151 -> 3,214 MB, no clip's top language
    # nor its ranking of the languages at 0.01 or more changed, every probability within
    # 0.0041. ICSI Bns001's STT ran 1,195 detections (352 s of 982). 1 and False: one clip at a
    # time in eager, as before. On in arm new47 for its A/B (2026-11-20).
    detect_batch: int = Field(4, ge=1)
    detect_sdpa: bool = True
    # A language that language ID trusts is forced on Whisper only when Whisper's own
    # detection on the chunk gives it at least this probability; otherwise the chunk is
    # decoded in the language Whisper detects (STT_LANGUAGE_OVERRIDDEN). A wrongly forced
    # language makes Whisper translate: English that the classifier heard as Welsh comes
    # out in Welsh. 0 forces the language-ID language always.
    min_forced_language_prob: float = Field(0.1, ge=0, le=1)
    # A Whisper chunk whose language posterior (or Whisper's own detection on it) gives a
    # second language at least this share is decoded in that language too, and the decoding Whisper finds more probable (mean
    # token log-probability) is kept (STT_LANGUAGE_OVERRIDDEN when it is the second). Both
    # the classifier and Whisper's detection can hear Welsh-accented English as Welsh, and
    # Whisper decoding English in Welsh translates it. 0: off.
    rescore_language_mass: float = Field(0.1, ge=0, le=1)
    # The second decoding of such a chunk is kept only when it is the more probable, so a
    # sampling attempt of its fallback (temperature above 0) stops as soon as the sum of
    # its tokens' log-probabilities shows that its mean is below both the first decoding's
    # and Whisper's -1 (an attempt that fails and that the comparison could never keep), and
    # that decoding is scored only when it could be kept (review STA-01: the texts the same;
    # stt_models.decode_against). False (default): every attempt runs to its end. Off since
    # 2026-11-19 (opt-floor-n34, fresh processes, the outputs the same both ways): EN2002a's
    # STT 439.5 s off, 453.9 s on (7 attempts stopped, but 2 decodings then needed in full
    # ran again), the quick meeting 50.3 / 51.2 s, mix_de and mix_fr within 0.3 s.
    alt_sample_floor: bool = False
    # Whisper can skip whole sentences inside its 30 s window (parliament speech: a 22-word
    # sentence came out as "Grazie a tutti."). A Whisper chunk with fewer words (characters
    # in languages written without spaces) per second of speech than this share of the
    # median of its route's chunks in that language is decoded again in parts of at most
    # `sparse_part_sec` (and half the chunk), and the parts are kept when they hold clearly
    # more (STT_SPARSE_REDECODED). A chunk spanning less than 10 s is not cut: in parts of
    # 3 s or less Whisper writes its filler phrases ("Vielen Dank."). 0: off.
    sparse_redecode_ratio: float = Field(0.75, ge=0, lt=1)
    sparse_part_sec: float = Field(12.0, gt=0, le=30.0)
    # A sentence skipped beside well-decoded speech leaves the chunk's rate near the median
    # (three short utterances after a long one: only the last was written). So a chunk is
    # decoded again in parts too when one of its stretches of speech of 1 s or more holds
    # fewer words (by Whisper's word times) per second than this share of that median;
    # the parts are then cut before and after such a stretch. 0: off.
    sparse_hole_ratio: float = Field(0.25, ge=0, lt=1)
    # The speech LLMs (Granite, Qwen3-ASR) can write a sentence said twice in a row once:
    # their chunks are held to the same rate (`sparse_redecode_ratio`) and decoded again in
    # parts by the same model (no hole check: their text has no word times until aligned).
    # A route with fewer than five chunks of its own in a language (the catch-all) is held
    # against the rates of the chunks the routes before it decoded in that language.
    # False: Whisper chunks only, each route against its own.
    sparse_redecode_llm: bool = True
    # Whisper writes subtitle credits it learned from videos over a pause or speech it does
    # not make out ("ご視聴ありがとうございました", "Thanks for watching!", "Amara.org"),
    # inside real text too: they are removed from its output (STT_FILLER_REMOVED; the list
    # is stt_models.WHISPER_FILLERS). False keeps them.
    whisper_drop_fillers: bool = True
    word_timestamps: bool = True
    # Whisper text in a language the aligner covers is retimed by it, keeping Whisper's
    # word probabilities: Whisper's own (DTW) word starts run ~0.1 s early. False keeps DTW.
    align_whisper: bool = True
    # Speech regions are merged into chunks up to this long and every chunk is transcribed
    # in one call (Whisper decodes 30 s windows).
    max_chunk_sec: float = Field(30.0, gt=0, le=30.0)
    # language code -> Whisper model (HF repo id or local folder, e.g. a fine-tune) preferred
    # for that language. Tried before the tiers for a piece in that language.
    per_language_models: dict[str, str] = Field(default_factory=dict)
    # Whisper fine-tuned on Common Voice writes numbers as words ("centocinquanta" for
    # "150": Common Voice's sentences hold no digits). Spelled numbers are turned into
    # digits (audioanalizer.text.numbers: text2num for en fr es pt de nl it da, its own rules
    # for ja gl tr) on the routes of `per_language_models` ("per_language_models"), on every
    # Whisper route ("all") or on none ("off"). Without text2num only ja gl tr are converted
    # (STT_NUMBERS_NOT_CONVERTED).
    spelled_numbers: Literal["per_language_models", "all", "off"] = "per_language_models"
    # A chunk a `per_language_models` model writes with letters outside its language's
    # script (the French fine-tune once wrote "deux милли-cinq") goes to the chunk's next
    # route (BACKEND_FALLBACK). False keeps it.
    per_language_script_check: bool = True
    # Segments in a language whose models may write legacy look-alike letters get the
    # standard ones (audioanalizer.text.orthography): Romanian s and t with a comma below
    # (ș ț), not the cedilla (ş ţ) that the Romanian fine-tune writes in most places.
    # In the segment text and its words. False: as the model writes them.
    standard_letters: bool = True
    target_speaker: TargetSpeakerConfig = Field(default_factory=TargetSpeakerConfig)


class DiarizationConfig(_Cfg):
    backend: Literal["pyannote", "nemo", "simple"] = "pyannote"
    # pyannote.audio 4.x pipeline (gated on HF, CC-BY-4.0); 3.1 needs pyannote.audio 3.x
    model: str = "pyannote/speaker-diarization-community-1"
    min_speakers: int | None = Field(None, ge=1)
    max_speakers: int | None = Field(None, ge=1)
    # "simple" backend: MFCC + agglomerative clustering over VAD regions. Used as the
    # upper bound of its speaker-count search when max_speakers is not set.
    simple_max_speakers: int = Field(6, ge=1)
    # pyannote 4.x: run each 10-s chunk through the embedding ResNet once and pool it per
    # local speaker (pyannote runs the same chunk once per speaker, three times), in full
    # batches (a short last batch cost about 38 s on most files: a new batch size for cuDNN).
    # False keeps pyannote's own loop. 2026-11-16 speed work.
    embedding_per_chunk: bool = True
    # With embedding_per_chunk on CUDA: the embedding ResNet's convolution trunk under fp16
    # autocast; the fbank, the statistics pooling and the embedding layer stay fp32, and a
    # batch with a non-finite embedding is run again in fp32. False: all fp32 (TF32 off, as
    # pyannote's fix_reproducibility leaves it). 2026-11-20 speed work (opt-emb-prec, five
    # AMI and four ICSI meetings): the embedding step 1.75-1.8x faster (ICSI Bns001 69 -> 39 s),
    # its peak CUDA 1,629 -> 1,005 MB; embeddings within cosine 0.99993; six meetings' output
    # the same, the other three's DER the same or lower (EN2002a 20.78 -> 20.75, Bmr013
    # 11.01 -> 10.98, EN2002b unchanged; collar 0.25 s).
    embedding_fp16: bool = True
    # pyannote: load the pipeline on a background thread once ingest has the audio, beside
    # the VAD and the audio-quality checks (Silero's VAD call leaves Python free), so
    # the diarization stage finds it loaded; the same pipeline, warnings and fallbacks as
    # loading it in the stage. False: loaded when the stage runs. 2026-11-17 speed work.
    prefetch: bool = True
    # With prefetch on CUDA: that thread also runs the pipeline on the audio once its load has
    # ended, beside the VAD, the audio-quality checks and language ID, and the stage takes what
    # it found when the audio, the speaker bounds, embedding_fp16 and torch's thread count are
    # what the stage itself would run it with (else, or when that run failed, the stage runs it
    # as before). TensorFloat-32 is off for that run as pyannote leaves it. False: pyannote
    # runs in the stage. 2026-11-21 speed work (RUN-01).
    early_run: bool = True

    @model_validator(mode="after")
    def _speaker_bounds(self) -> DiarizationConfig:
        if self.min_speakers and self.max_speakers and self.min_speakers > self.max_speakers:
            raise ValueError("diarization.min_speakers must be <= max_speakers")
        return self


class VadConfig(_Cfg):
    backend: Literal["silero", "energy"] = "silero"
    threshold: float = Field(0.5, gt=0, lt=1)
    min_speech_ms: int = Field(250, ge=0)
    min_silence_ms: int = Field(100, ge=0)
    speech_pad_ms: int = Field(30, ge=0)
    # Silero only: stretches the first pass calls silence, at least this long, are run
    # through the model again on their own (fresh recurrent state). After loud speech it
    # can miss a voice 40 dB quieter, such as a participant far from the microphone
    # (bench/RESULTS.md: FLEURS Japanese CER 14.4 -> 9.7). 0 turns the second pass off.
    rescan_gap_sec: float = Field(2.0, ge=0)


class LanguageIdConfig(_Cfg):
    # ecapa: the VoxLingua107 ECAPA-TDNN classifier run by audioanalizer.ecapa (no
    # SpeechBrain package); whisper: leave it to the STT's language detection.
    backend: Literal["ecapa", "whisper", "none"] = "ecapa"
    model: str = "speechbrain/lang-id-voxlingua107-ecapa"  # Apache-2.0 weights
    # Short windows let the STT router follow a switch within a few seconds (en -> ko -> en).
    window_sec: float = Field(3.0, gt=0)
    min_segment_sec: float = Field(1.0, ge=0)
    # Window labels below this posterior are not trusted: the span is left to the STT's
    # own language detection instead of forcing a guess on it.
    min_confidence: float = Field(0.8, ge=0, le=1)
    # A switch in the reported language segments must last this long (more than one window,
    # so one misheard window is flicker). The STT router does not use this smoothing: it
    # reads each piece's own window posteriors.
    min_dwell_sec: float = Field(4.0, ge=0)
    # On CUDA, the windows of a frame count (window length in 10 ms frames) that at least this
    # many windows of a run share go through the ECAPA head as one CUDA graph from that count's
    # second window (ecapa.FrameGraphs, 2026-11-20): the same kernels, so the same numbers,
    # without the 14 ms of launch-bound host time a window. 0: never (classify_batch).
    graph_min_windows: int = Field(4, ge=0)


class TextConfig(_Cfg):
    sentiment_backend: Literal["laya", "none"] = "laya"
    laya_model: str = "convaiinnovations/laya-multilingual"
    laya_max_len: int = Field(1024, ge=1)
    # A speaker with more utterances than this goes through laya in forward passes of this
    # many (laya's own batch_size, sorted by length inside laya; results keep their order);
    # fewer, or 0: all in one pass. Until 2026-11-19 always one pass, whose rows (utterances
    # x rotations, padded to the longest) took 7.4 GB of CUDA on a 100-minute meeting. 64: an
    # utterance's probabilities within 0.0012 of one pass, 16 moved them by up to 0.013. In the
    # pipeline (opt-cmp-full-n40 / -long-n40): ICSI Bns001 the same, 9 speaker sentiment values of
    # four AMI meetings moved in the 4th decimal (at most 0.0002); that meeting's text_metrics
    # 98 -> 8 s, peak CUDA 7,431 -> 4,765 MB.
    laya_batch_size: int = Field(64, ge=0)
    # Each utterance is asked with this many rotations of the answer-option order and the
    # probabilities are averaged per label (cancels the position bias of the options).
    laya_option_rotations: int = Field(3, ge=1, le=6)
    accent_backend: Literal["ecapa", "none"] = "ecapa"  # audioanalizer.ecapa, no SpeechBrain
    accent_model: str = "Jzuluaga/accent-id-commonaccent_ecapa"  # MIT weights
    accent_languages: list[str] = Field(default_factory=lambda: ["en"])
    # language -> accent model (HF id or a local folder) for that language, ahead of
    # accent_model / accent_languages; e.g. {"fr": "D:/aa-models/finetuned/accent-fr-n1"}
    # (scripts/finetune/ecapa_finetune.py --locale, docs/ACCENT_AFFECT_PLAN.md part A)
    accent_models: dict[str, str] = Field(default_factory=dict)
    # Below this top probability the accent label is "und" (abstained). None: the model's
    # own calibration.json (abstain_below; 0 for a model without one).
    accent_min_confidence: float | None = Field(None, ge=0, le=1)
    # Accent ID classifies fixed windows of a speaker's speech and averages them
    # (bounded memory however long the speaker talks).
    accent_window_sec: float = Field(10.0, gt=0)
    accent_max_windows: int = Field(12, ge=1)
    # speakers[].affect.group_relative: delivery against the accent group's norm
    # (data/norms/prosody_by_accent.json), for an accent label at least this probable
    accent_norms: bool = True
    group_relative_min_confidence: float = Field(0.5, ge=0, le=1)
    # language -> accent label of a listener group, e.g. {"en": "us"}: the same z-scores
    # against that group's norm as well (empty: none)
    listener_groups: dict[str, str] = Field(default_factory=dict)
    keywords_top_k: int = Field(15, ge=0)


class ProsodyConfig(_Cfg):
    frame_sec: float = Field(0.01, gt=0)
    f0_min_hz: float = Field(60.0, gt=0)
    # speech f0 stays far below 2 kHz; the voice analysis needs f0_max < sr / 2 (8 kHz)
    f0_max_hz: float = Field(500.0, gt=0, le=2000.0)
    ema_window_sec: float = Field(60.0, gt=0)
    high_arousal_threshold: float = 1.5
    affect_timeline_sec: float = Field(5.0, gt=0)

    @model_validator(mode="after")
    def _f0_bounds(self) -> ProsodyConfig:
        if self.f0_max_hz <= self.f0_min_hz:
            raise ValueError("prosody.f0_max_hz must be > f0_min_hz")
        return self


def _default_event_types() -> dict[str, list[str]]:
    # AudioSet class names (the AST model's id2label) per reported event type
    return {
        "laughter": ["Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"],
        "applause": ["Applause", "Clapping"],
        "cheering": ["Cheering"],
        "music": ["Music"],
        "cough": ["Cough", "Throat clearing", "Sneeze"],
        "crying": ["Crying, sobbing"],
        "phone": ["Telephone bell ringing", "Ringtone"],
    }


class AudioEventsConfig(_Cfg):
    # Sounds other than speech (stage audio_events): laughter, applause, cheering, music,
    # coughs, crying, phone rings, with their times. ast: the Audio Spectrogram Transformer
    # fine-tuned on AudioSet (527 classes, BSD-3-Clause weights), run on windows of
    # `window_sec` every `hop_sec`; a moment is an event when every window around it scores
    # the type's threshold (a window says whether a sound is in it, not where).
    backend: Literal["ast", "none"] = "ast"
    model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    window_sec: float = Field(10.24, gt=0, le=10.24)  # the model's input is 10.24 s
    # one window costs about 1.3 s on a desktop CPU (the second PC): an hour of audio at a 2 s
    # hop is some 40 min there; a GPU takes a small share of that
    hop_sec: float = Field(2.0, gt=0)
    batch_size: int = Field(8, ge=1)
    types: dict[str, list[str]] = Field(default_factory=_default_event_types)
    # event type -> threshold on its score (the highest sigmoid of its classes); a type
    # missing here uses `threshold`
    thresholds: dict[str, float] = Field(default_factory=dict)
    threshold: float = Field(0.3, gt=0, lt=1)
    # positive moments less than this far apart are one event
    merge_gap_sec: float = Field(2.0, ge=0)
    # speakers[].interaction.events_in_turns: an event in a speaker's turn or starting
    # within this long after it ends
    response_window_sec: float = Field(2.0, ge=0)
    # Laughter also from a conversational-laughter detector (audioanalizer.laughter:
    # jrgillick/laughter-detection, MIT, trained on Switchboard), its events joined with
    # AST's laughter: AST misses a person's short chuckle among others' speech. On AMI's
    # four test meetings (274 laughs) at threshold 0.3: precision 0.64, recall 0.52 (AST
    # at its best 0.93 / 0.20). Off by default: on parliament speeches (VoxPopuli) it
    # reports 232 laughs an hour where there are none (AST: 0), on podcasts (GigaSpeech)
    # 208 and on earnings calls 216, and on ICSI's meetings (held out) its F1 is 0.21.
    # none: AST alone.
    laughter_backend: Literal["jrgillick", "none"] = "none"
    laughter_threshold: float = Field(0.3, gt=0, lt=1)
    laughter_min_sec: float = Field(0.2, ge=0)
    # its 1 s windows every `laughter_stride` frames of 23 ms: 8 (186 ms) scores as 1 does
    # on AMI at an eighth of the cost
    laughter_stride: int = Field(8, ge=1, le=44)
    # its dB reference: None, the file's loudest mel bin (the original: speech in normalised
    # audio then sits close to it and reads as laughter); a number, that many dB over the
    # 99th percentile of the mel power (audioanalizer.laughter.features). Tried against
    # those false laughs, it does not remove them: at 35-60 dB VoxPopuli still gets 238-289
    # an hour and AMI's F1 drops to 0.51-0.55 (laugh-cal-0116a, 2026-11-16)
    laughter_speech_ref_db: float | None = None

    @model_validator(mode="after")
    def _hop_in_window(self) -> AudioEventsConfig:
        if self.hop_sec > self.window_sec:
            raise ValueError("audio_events.hop_sec must be <= window_sec")
        return self


class ThresholdsConfig(_Cfg):
    long_pause_sec: float = Field(2.0, gt=0)
    pause_min_sec: float = Field(0.25, gt=0)
    low_word_confidence: float = Field(0.5, ge=0, le=1)
    backchannel_max_sec: float = Field(1.5, gt=0)
    backchannel_max_words: int = Field(3, ge=1)
    # A short utterance "bridges" another speaker's turn when that speaker resumes
    # within this long after it (listener feedback, not a bid for the floor).
    backchannel_resume_within_sec: float = Field(1.0, ge=0)
    # A reply starting within this long after another speaker's question is an answer,
    # never a backchannel ("Yes." / "네." after a question).
    answer_window_sec: float = Field(2.0, ge=0)
    interruption_overlap_min_sec: float = Field(0.5, ge=0)
    interruption_yield_within_sec: float = Field(2.0, ge=0)
    turn_gap_merge_sec: float = Field(1.0, ge=0)
    # A silence this long ends a turn (and a run of the delivery metrics) even when nobody
    # else speaks in it: a lapse, not a pause.
    turn_lapse_sec: float = Field(10.0, gt=0)
    timeline_resolution_sec: float = Field(1.0, gt=0)


class MainSpeakerWeights(_Cfg):
    speech_share: float = 0.30
    turn_share: float = 0.10
    longest_monologue: float = 0.20
    answer_ratio: float = 0.15
    question_ratio: float = -0.10
    transition_centrality: float = 0.15
    backchannel_ratio: float = -0.10
    spoke_first: float = 0.05
    spoke_last: float = 0.05


class Config(_Cfg):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    offline: bool = True  # sets HF_HUB_OFFLINE=1 so nothing is fetched at runtime
    models_dir: Path = Field(default_factory=default_models_dir)  # cache root for all weights
    data_dir: Path = DATA_DIR
    hf_token_env: str = "HF_TOKEN"

    stt: SttConfig = Field(default_factory=SttConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    language_id: LanguageIdConfig = Field(default_factory=LanguageIdConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    prosody: ProsodyConfig = Field(default_factory=ProsodyConfig)
    audio_events: AudioEventsConfig = Field(default_factory=AudioEventsConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    main_speaker_weights: MainSpeakerWeights = Field(default_factory=MainSpeakerWeights)

    include_timeline: bool = True
    include_words: bool = True
    # Video inputs are converted to a temporary mp3 that is deleted after decoding.
    # Set a path to keep that mp3 (ignored for audio inputs, which are not converted).
    keep_mp3: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        if path is None:
            return cls()
        import yaml

        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})

    @classmethod
    def model_free(cls) -> Config:
        """Everything that runs without any downloaded weights (acoustic tier)."""
        cfg = cls()
        cfg.vad.backend = "energy"
        cfg.diarization.backend = "simple"
        cfg.language_id.backend = "none"
        cfg.stt.backend = "none"
        cfg.text.sentiment_backend = "none"
        cfg.text.accent_backend = "none"
        cfg.audio_events.backend = "none"
        cfg.audio_events.laughter_backend = "none"
        return cfg

    def apply_env(self) -> None:
        """Point every model cache at our models dir and enforce offline mode.

        The cache dirs are assigned, not defaulted: a pre-set HF_HUB_CACHE would send
        runtime lookups somewhere scripts/download_models.py never wrote to. HF_HOME is
        only defaulted, and when we default it the token path keeps pointing at the
        huggingface_hub default home, where `hf auth login` saved the user's token.
        """
        if "HF_HOME" not in os.environ:
            default_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
            os.environ.setdefault("HF_TOKEN_PATH", str(default_home / "huggingface" / "token"))
            os.environ["HF_HOME"] = str(self.models_dir)
        # our own lookups without a Config at hand (the Thai word list) follow it too
        os.environ[MODELS_DIR_ENV] = str(self.models_dir)
        os.environ["HF_HUB_CACHE"] = str(self.models_dir / "hub")
        # pyannote.audio 3.x loads sub-models from here (default ~/.cache/torch/pyannote)
        os.environ["PYANNOTE_CACHE"] = str(self.models_dir / "hub")
        # pyannote.audio 4.x sends usage telemetry by default; nothing leaves this machine.
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("USE_TF", "0")
        _hub_follows_env(self.offline)
