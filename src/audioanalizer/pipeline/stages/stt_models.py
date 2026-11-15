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

import itertools
import re
import string
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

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
ALIGNER_LANGUAGES = frozenset({"zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"})

_GRANITE_LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese",
    "ja": "Japanese",
}
_GRANITE_MAX_KEYWORDS = 2000


@dataclass
class LlmTranscript:
    text: str
    language: str | None  # canonical code the model reported; None when it reports none
    avg_logprob: float | None  # mean log-probability of the generated tokens
    n_tokens: int | None = None  # tokens generated (end-of-text included); None: unknown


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


def _avg_logprob(model, out, n_new: int) -> float | None:
    """Mean log-probability of the generated tokens (None when scores are unavailable)."""
    try:
        scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        row = scores[0][:n_new].float().cpu().numpy()
        row = row[np.isfinite(row)]
        return float(row.mean()) if row.size else None
    except Exception:  # noqa: BLE001 - a missing score is "not computed", never fatal
        return None


class GraniteSpeech:
    """IBM Granite Speech through transformers (AutoModelForSpeechSeq2Seq)."""

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> GraniteSpeech:
        _torch, dtype = _runtime(device)
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        kw = _pretrained_kwargs(cache_dir, offline)
        processor = AutoProcessor.from_pretrained(repo, **kw)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype, **kw).to(device)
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

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, keywords: list[str],
        max_new_tokens: int,
    ) -> LlmTranscript:
        torch, _dtype = _runtime(self.device)
        tok = self.processor.tokenizer
        chat = [{"role": "user", "content": self.prompt(language, keywords)}]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        wav = torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32))[None]
        inputs = self.processor(prompt, wav, device=self.device, return_tensors="pt").to(
            self.device
        )
        n_in = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                output_scores=True, return_dict_in_generate=True,
            )
        new = out.sequences[0, n_in:]
        text = tok.decode(new, skip_special_tokens=True).strip()
        return LlmTranscript(text, None, _avg_logprob(self.model, out, len(new)), len(new))


class QwenAsr:
    """Qwen3-ASR (``-hf`` checkpoint) through transformers."""

    def __init__(self, processor, model, device: str):
        self.processor, self.model, self.device = processor, model, device

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> QwenAsr:
        _torch, dtype = _runtime(device)
        import transformers

        kw = _pretrained_kwargs(cache_dir, offline)
        model_cls = (
            getattr(transformers, "Qwen3ASRForConditionalGeneration", None)
            or transformers.AutoModelForMultimodalLM
        )
        processor = transformers.AutoProcessor.from_pretrained(repo, **kw)
        model = model_cls.from_pretrained(repo, dtype=dtype, **kw).to(device)
        model.eval()
        return cls(processor, model, device)

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, keywords: list[str],
        max_new_tokens: int,
    ) -> LlmTranscript:
        torch, _dtype = _runtime(self.device)
        code = _CODE_ALIASES.get(language or "", language)
        forced = _QWEN_NAMES.get(code or "")
        context = ("Vocabulary: " + ", ".join(keywords) + ".") if keywords else None
        inputs = self.processor.apply_transcription_request(
            audio=np.ascontiguousarray(clip, dtype=np.float32), language=forced, prompt=context
        ).to(self.model.device, self.model.dtype)
        n_in = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )
        new = out.sequences[:, n_in:]
        parsed = self.processor.decode(new, return_format="parsed")
        parsed = parsed[0] if isinstance(parsed, list) else parsed
        reported = parsed.get("language") or forced
        lang = qwen_language_code(reported) if reported else None
        return LlmTranscript(
            str(parsed.get("transcription") or "").strip(), lang,
            _avg_logprob(self.model, out, new.shape[-1]), int(new.shape[-1]),
        )


def qwen_language_code(name: str) -> str | None:
    """Canonical code for a Qwen3-ASR language name ('Korean' -> 'ko'; 'Filipino' -> 'tl')."""
    first = name.split(",")[0].strip().lower()
    code = _QWEN_NAME_TO_CODE.get(first) or (first if first in _QWEN_NAMES else None)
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
_WHISPER_SR = 16000
_WHISPER_HOP = 160  # mel frames are 10 ms
_WHISPER_FRAMES_PER_SEC = 50  # encoder frames (cross-attention columns) are 20 ms
_WHISPER_MAX_MEL_FRAMES = 3000  # one 30 s window
_WHISPER_MAX_PROMPT = 223  # prompt tokens kept after <|startofprev|> (n_text_ctx // 2 - 1)
# Languages whose words are not separated by spaces: tokens are grouped at character
# boundaries instead (openai-whisper's Tokenizer.split_to_word_tokens).
_UNSPACED_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "my", "yue"})
_PREPEND_PUNCTUATION = "\"'“¿([{-"
_APPEND_PUNCTUATION = "\"'.。,，!！?？:：”)]}、"
_SENTENCE_END_MARKS = ".。!！?？"


@dataclass
class WhisperWord:
    text: str  # as decoded, its leading space kept (none in zh / ja / th ...)
    start: float  # seconds from the start of the clip
    end: float
    probability: float  # mean probability of its tokens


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
# 김성현입니다" for a breath before a Korean one). Each is a thanks-for-watching, a
# broadcast sign-off or a captioning credit, which nobody says in a meeting.
WHISPER_FILLERS = re.compile(
    r"(?:ご視聴(?:いただき)?(?:誠に)?ありがとうございま(?:した|す)"
    r"|시청해\s?주셔서\s?감사합니다"
    r"|(?:MBC|KBS|SBS|YTN|JTBC)\s?뉴스\s?[가-힣]{2,4}(?:\s?기자)?입니다|이 시각 세계였습니다"
    r"|thanks? (?:you )?(?:so much |very much )?for watching"
    r"|grazie per la visione|gracias por ver(?:nos)?|obrigad[oa] por assistir"
    r"|merci d'avoir regardé(?: cette vidéo)?"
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
    words: list[WhisperWord] = []
    i = 0
    for a, b, t in groups:
        words.extend(out.words[i:a])
        span = out.words[a:b]
        lead = span[0].text[: len(span[0].text) - len(span[0].text.lstrip())]
        words.append(WhisperWord(lead + t, span[0].start, span[-1].end,
                                 float(np.mean([w.probability for w in span]))))
        i = b
    words.extend(out.words[i:])
    return WhisperTranscript(text, out.language, out.language_probability, out.avg_logprob,
                             out.no_speech_prob, words, out.fillers)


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


def _torch():
    import torch

    return torch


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

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> Whisper:
        torch = _torch()
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        kw = _pretrained_kwargs(cache_dir, offline)
        processor = WhisperProcessor.from_pretrained(repo, **kw)
        # eager: sdpa / flash attention return no attention weights, and the word timings
        # are read from the cross-attention of the alignment heads
        model = WhisperForConditionalGeneration.from_pretrained(
            repo, dtype=dtype, attn_implementation="eager", **kw
        ).to(device)
        model.eval()
        return cls(processor, model, device)

    @property
    def languages(self) -> frozenset[str]:
        return frozenset(self._languages)

    # ------------------------------------------------------------------ public

    def detect_language(
        self, clip: np.ndarray, sr: int
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """(language, its probability, every language token's probability, best first)."""
        torch = _torch()
        with torch.inference_mode():
            ranked = self._language_probs(self._encode(clip, sr))
        return ranked[0][0], ranked[0][1], ranked

    def transcribe(
        self, clip: np.ndarray, sr: int, *, language: str | None, beam_size: int,
        keywords: list[str], word_timestamps: bool,
    ) -> WhisperTranscript:
        """Decode `clip` (<= 30 s at 16 kHz) in `language` (a Whisper language code), or in
        the detected language when None. ValueError for a language the model lacks."""
        if language is not None and language not in self._languages:
            raise ValueError(f"{language!r} is not a language token of this Whisper model")
        torch = _torch()
        with torch.inference_mode():
            enc = self._encode(clip, sr)
            probability = None
            if language is None:
                (language, probability), *_rest = self._language_probs(enc)
            init = [self._sot, self._languages[language], self._transcribe, self._no_timestamps]
            prompt = self._prompt(keywords)
            n_frames = min(_WHISPER_MAX_MEL_FRAMES, len(clip) // _WHISPER_HOP)

            def attempt(temperature: float) -> WhisperScore:
                if self.timestamped:
                    seq = self._generate(enc, language, prompt, beam_size, temperature,
                                         timestamps=True)
                    score = self._score(enc, prompt, init[:-1], seq, n_frames, attention=False)
                    return replace(score, tokens=self._segment_text_tokens(seq),
                                   token_probs=np.zeros(0))
                tokens = self._generate(enc, language, prompt, beam_size, temperature)
                return self._score(enc, prompt, init, tokens, n_frames, attention=False)

            best, silent = decode_with_fallback(attempt, self._decode)
            if silent:
                return WhisperTranscript("", language, probability, best.avg_logprob,
                                         best.no_speech_prob)
            words: list[WhisperWord] = []
            if word_timestamps and self._heads and best.tokens:
                best = self._score(enc, prompt, init, best.tokens, n_frames, attention=True)
                words = align_words(
                    best.tokens, best.weights, n_init=len(init), token_probs=best.token_probs,
                    decode=self._decode, language=language, eot=self._eot,
                    medfilt_width=self._medfilt,
                )
        return WhisperTranscript(self._decode(best.tokens), language, probability,
                                 best.avg_logprob, best.no_speech_prob, words)

    # ----------------------------------------------------------------- helpers

    def _decode(self, ids: list[int]) -> str:
        # no clean-up: "".join of the word texts must give the text back exactly
        return self.processor.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def _encode(self, clip: np.ndarray, sr: int):
        feats = self.processor.feature_extractor(
            np.ascontiguousarray(clip, dtype=np.float32), sampling_rate=sr, return_tensors="pt"
        ).input_features
        feats = feats.to(self.model.device, self.model.dtype)
        return self.model.get_encoder()(feats)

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
        *, timestamps: bool = False,
    ) -> list[int]:
        torch = _torch()
        from transformers.modeling_outputs import BaseModelOutput

        kwargs: dict[str, object] = {}
        if prompt:
            kwargs["prompt_ids"] = torch.tensor(prompt, device=self.model.device)
        if temperature > 0:  # Whisper's generate samples when the temperature is above 0
            kwargs.update(num_beams=1, top_k=0)
        else:
            kwargs["num_beams"] = beam_size
        out = self.model.generate(
            # a fresh container: generate expands encoder outputs for beam search in place
            encoder_outputs=BaseModelOutput(last_hidden_state=enc.last_hidden_state),
            language=f"<|{language}|>", task="transcribe", return_timestamps=timestamps,
            temperature=temperature, **kwargs,
        )
        seq = out["sequences"] if isinstance(out, dict) else getattr(out, "sequences", out)
        ids = [int(t) for t in seq[0].tolist()]
        return self._timestamped_tokens(ids) if timestamps else self._text_tokens(ids)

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

    def _segment_text_tokens(self, seq: list[int]) -> list[int]:
        """The text tokens of a timestamped sequence: its segments' texts, each starting
        with a space (the word boundary the timestamp tokens marked), tokenized again."""
        parts: list[str] = []
        cur: list[int] = []
        for t in [*seq, self._eot]:
            if t < self._eot:
                cur.append(t)
            elif cur:
                parts.append(self._decode(cur))
                cur = []
        text = "".join(p if p[:1].isspace() else " " + p for p in parts if p.strip())
        if not text:
            return []
        return [int(i) for i in self.processor.tokenizer.encode(text, add_special_tokens=False)]

    def _score(
        self, enc, prompt: list[int], init: list[int], tokens: list[int], n_frames: int, *,
        attention: bool,
    ) -> WhisperScore:
        """Teacher-forced pass over prompt + start tokens + `tokens` + <|endoftext|>
        (`tokens` may hold timestamp tokens: their token_probs are meaningless)."""
        torch = _torch()
        room = self._max_tokens - len(init) - 1
        tokens = tokens[:room]  # a runaway decode that never ended
        if len(prompt) + len(tokens) > room:
            prompt = []
        ids = prompt + init + tokens + [self._eot]
        sot = len(prompt)
        first = sot + len(init)  # position of the first text token
        out = self.model(
            encoder_outputs=enc, decoder_input_ids=torch.tensor([ids], device=self.model.device),
            use_cache=False, output_attentions=attention,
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
        cross = getattr(out, "cross_attentions", None) if attention else None
        if cross is not None and self._heads:
            w = torch.stack([cross[lay][0, head] for lay, head in self._heads])
            weights = w[:, sot:, : max(1, n_frames // 2)].float().cpu().numpy()
        return WhisperScore(
            tokens, float(logp.mean()), float(no_speech),
            token_probs.cpu().numpy().astype(np.float64), weights,
        )


def compression_ratio(text: str) -> float:
    """openai-whisper's repetition measure: UTF-8 length over its zlib-compressed length."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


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
    attempt: Callable[[float], WhisperScore], decode: Callable[[list[int]], str]
) -> tuple[WhisperScore, bool]:
    """Decode at each of WHISPER_TEMPERATURES until a result is neither repetitive nor
    improbable; (result, is silence). Silence (no_speech_prob > WHISPER_NO_SPEECH with a
    log-probability under WHISPER_MIN_LOGPROB) stops at once. When every temperature fails,
    the most probable result is kept, preferring results that are not a loop: at most
    REPEAT_KEEP_MAX_COMPRESSION, so a sentence said twice (2.5) still wins over the
    high-temperature samples, which do not repeat because they are noise in many scripts.

    Adapted from openai-whisper (MIT, whisper/transcribe.py decode_with_fallback) and
    faster-whisper (MIT, faster_whisper/transcribe.py generate_with_fallback: the choice of
    the best failed attempt)."""
    tried: list[tuple[bool, WhisperScore]] = []
    for temperature in WHISPER_TEMPERATURES:
        result = attempt(temperature)
        if result.no_speech_prob > WHISPER_NO_SPEECH and result.avg_logprob < WHISPER_MIN_LOGPROB:
            return result, True
        ratio = compression_ratio(decode(result.tokens))
        if ratio <= WHISPER_MAX_COMPRESSION and result.avg_logprob >= WHISPER_MIN_LOGPROB:
            return result, False
        tried.append((ratio <= REPEAT_KEEP_MAX_COMPRESSION, result))
    pool = [r for no_loop, r in tried if no_loop] or [r for _no_loop, r in tried]
    return max(pool, key=lambda r: r.avg_logprob), False


# --------------------------------------------------- Whisper word timings (pure numpy)
#
# Adapted from openai-whisper (MIT): whisper/timing.py (median_filter, dtw_cpu, backtrace,
# find_alignment, merge_punctuations, add_word_timestamps) and whisper/tokenizer.py
# (split_to_word_tokens, split_tokens_on_unicode, split_tokens_on_spaces).


def median_filter(x: np.ndarray, width: int) -> np.ndarray:
    """Median over windows of `width` along the last axis, edges reflected without
    repeating the edge sample (torch's "reflect", scipy's "mirror")."""
    if width <= 1 or x.shape[-1] <= width // 2:
        return x
    from scipy.ndimage import median_filter as _scipy_median

    return _scipy_median(x, size=(1,) * (x.ndim - 1) + (width,), mode="mirror")


def dtw(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cheapest monotonic path through cost matrix `x` (rows: tokens, columns: frames) from
    (0, 0) to the last cell; (row indices, column indices) along it. openai-whisper's
    dtw_cpu + backtrace, same recurrence and tie-breaking, computed one anti-diagonal at a
    time instead of cell by cell."""
    n, m = x.shape
    cost = np.full((n + 1, m + 1), np.inf)
    trace = np.full((n + 1, m + 1), -1, dtype=np.int8)
    cost[0, 0] = 0.0
    for d in range(2, n + m + 1):
        i = np.arange(max(1, d - m), min(n, d - 1) + 1)
        j = d - i
        c0, c1, c2 = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
        t = np.where((c0 < c1) & (c0 < c2), 0, np.where((c1 < c0) & (c1 < c2), 1, 2))
        cost[i, j] = x[i - 1, j - 1] + np.where(t == 0, c0, np.where(t == 1, c1, c2))
        trace[i, j] = t
    trace[0, :] = 2
    trace[:, 0] = 1
    i, j = n, m
    rows: list[int] = []
    cols: list[int] = []
    while i > 0 or j > 0:
        rows.append(i - 1)
        cols.append(j - 1)
        step = trace[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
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
    twice the median word duration; punctuation joins its neighbouring word."""
    if not tokens or weights is None or weights.ndim != 3 or weights.shape[-1] == 0:
        return []
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12)
    std = w.std(axis=-2, keepdims=True)
    w = (w - w.mean(axis=-2, keepdims=True)) / np.where(std > 0, std, 1.0)
    matrix = median_filter(w, medfilt_width).mean(axis=0)[n_init - 1 : -1]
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
        processor = transformers.AutoProcessor.from_pretrained(repo, **kw)
        model = model_cls.from_pretrained(repo, dtype=dtype, **kw).to(device)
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
        units = japanese_units(text) if language == "ja" else None
        if units is not None and not units:
            return []
        inputs, word_lists = self.processor.prepare_forced_aligner_inputs(
            audio=np.ascontiguousarray(clip, dtype=np.float32),
            transcript=" ".join(units) if units else text, language=None,
        )
        if not word_lists or not word_lists[0]:
            return []
        inputs = inputs.to(self.model.device, self.model.dtype)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.decode_forced_alignment(
            logits=outputs.logits, input_ids=inputs["input_ids"], word_lists=word_lists,
            timestamp_token_id=self.model.config.timestamp_token_id,
        )
        items = list(result[0]) if result else []
        return merge_into_units(units, items) if units else items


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
