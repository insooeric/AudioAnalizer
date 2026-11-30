"""Unicode-aware tokenisation, sentence splitting and script detection.

Every function that splits text NFC-normalises it first, so decomposed accents (a + U+0308)
behave like their precomposed forms.

Words (`tokenize`):
- A word is a run of word characters (``\\w``) and combining marks (Unicode category M:
  Devanagari vowel signs and virama, Arabic harakat, Thai and Khmer vowel signs ...) that
  starts with a word character. Python's ``\\w`` alone excludes combining marks and would cut
  "नमस्ते" into fragments. Apostrophes, hyphens, the Catalan middle dot, Hebrew geresh /
  gershayim and ZWNJ / ZWJ may sit inside a word ("don't", "uh-huh", "col·lega", Persian
  می + ZWNJ + خواهم); digits joined by "." or "," stay one number ("12.5", "1,000"); a
  dotted initialism stays one token ("U.S.", "e.g.").
- Korean: whitespace-delimited eojeol tokens with surrounding punctuation stripped.
- Languages written without spaces between words (`SCRIPTIO_CONTINUA`: ja, zh, yue, th, lo,
  my, km): a word segmenter when one is available (fugashi + UniDic for ja, jieba for zh,
  audioanalizer.text.thai over the downloaded CC0 word list for th); otherwise one token
  per grapheme (a base character with its combining
  marks) of those scripts, while runs of other scripts (Latin, digits) stay words.
  Cantonese (yue) always uses the per-grapheme fallback: jieba's dictionary is Mandarin.

Sentences: `sentences` splits text, `sentence_ends` applies the same rules to a token
stream; `ends_with_terminal` says whether a sentence is complete.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from functools import cache
from typing import Any, Literal

Script = Literal[
    "Hangul", "Kana", "Han", "Latin", "Cyrillic", "Arabic", "Devanagari", "Thai", "other"
]

SCRIPTIO_CONTINUA = frozenset({"ja", "zh", "yue", "th", "lo", "my", "km"})
# Withdrawn ISO 639-1 codes some models still emit, as in language_id.canonical_lang.
_LEGACY_LANG_CODES = {"iw": "he", "jw": "jv", "in": "id", "ji": "yi"}

# A segmenter: text -> [(surface, part-of-speech tag or None)], in text order.
Tagger = Callable[[str], list[tuple[str, str | None]]]


def _mark_class_body() -> str:
    """Regex character-class body listing every combining mark (Unicode category M).

    ``re`` has no ``\\p{M}``. Planes 2-13 hold no marks; the Variation Selectors Supplement
    (U+E0100-U+E01EF) in plane 14 does.
    """
    ranges: list[tuple[int, int]] = []
    for block in (range(0x20000), range(0xE0100, 0xE01F0)):
        for cp in block:
            if not unicodedata.category(chr(cp)).startswith("M"):
                continue
            if ranges and cp == ranges[-1][1] + 1:
                ranges[-1] = (ranges[-1][0], cp)
            else:
                ranges.append((cp, cp))
    return "".join(
        f"\\U{lo:08x}" if lo == hi else f"\\U{lo:08x}-\\U{hi:08x}" for lo, hi in ranges
    )


_MARKS = _mark_class_body()
_MARK = f"[{_MARKS}]"
# Characters that may join two word runs: apostrophes, hyphens, Catalan middle dot, Hebrew
# geresh / gershayim, ZWNJ / ZWJ.
_INNER = "['\u2019\\-\u2010\u2011\u00b7\u05f3\u05f4\u200c\u200d]"
_NUMBER = r"\d+(?:[.,]\d+)+"  # 12.5, 1,000, 3.14.1
# Letters of the cased alphabets (Latin, Greek, Cyrillic): initialisms are built from them.
_CASED = "[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0370-\u03ff\u0400-\u04ff]"
_INITIALISM = rf"{_CASED}(?:\.{_CASED})+\.?(?!\w)"  # U.S., e.g., a.m., т.е.
# Scripts written without spaces between words: Han (with 々 〆 〇 〻 and Bopomofo), Kana,
# Thai, Lao, Myanmar, Khmer.
_NOSPACE = (
    "\u3005-\u3007\u303b\u3040-\u30ff\u3100-\u312f\u31a0-\u31bf\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    "\u0e00-\u0eff\u1000-\u109f\ua9e0-\ua9ff\uaa60-\uaa7f\u1780-\u17ff\u19e0-\u19ff"
    "\U00020000-\U000323af"
)


def _word_pattern(base: str, cont: str) -> str:
    """An initialism, or word runs joined by `_INNER` characters. A run starts with a number
    or one `base` character and goes on with numbers, `cont` characters or combining marks."""
    run = rf"(?:{_NUMBER}|{base})(?:{_NUMBER}|{cont}|{_MARK})*"
    return rf"{_INITIALISM}|{run}(?:{_INNER}{run})*"


_WORD_RE = re.compile(_word_pattern(r"\w", r"\w"))
# One grapheme of a no-space script: a base character (not a digit) with its combining
# marks, joiners, the Thai / Lao sara am (spacing, but part of the preceding syllable) and
# the half-width (han)dakuten.
_GRAPHEME = rf"(?=[{_NOSPACE}])(?!\d)\w(?:{_MARK}|[\u200c\u200d\u0e33\u0eb3\uff9e\uff9f])*"
_SPACED_CHAR = rf"(?:(?![{_NOSPACE}])\w|\d)"
_GRAPHEME_FALLBACK_RE = re.compile(rf"{_GRAPHEME}|{_word_pattern(_SPACED_CHAR, _SPACED_CHAR)}")
_NOSPACE_CHAR_RE = re.compile(f"[{_NOSPACE}]")
_EDGE_PUNCT_RE = re.compile(rf"^\W+|[^\w{_MARKS}]+$")

# --- sentence punctuation
# Marks that always end a sentence: ! ? and their full-width / doubled forms, CJK full
# stops, Devanagari danda and double danda, Arabic question mark, Arabic / Urdu full stop,
# Armenian full stop, Ethiopic full stop and question mark, Myanmar section mark, Khmer khan
# and bariyoosan.
_STRONG_TERMINALS = "!?！？。｡．।॥؟۔։።፧။។៕‼⁇⁈⁉‽"
_QUESTION_MARKS = "?？؟፧⁇⁈⁉‽"
# Greek writes its question mark as ";" (U+037E, which NFC turns into U+003B).
_LANG_QUESTION_MARKS = {"el": ";"}
_ELLIPSES = "…‥"
_ELLIPSIS_END_RE = re.compile(r"(?:\.\.|[…‥]|。。)$")
_CLOSERS = "\"'”’»›)]}）」』】〕〉》"
_NON_DECIMAL_PERIOD_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
_INITIALISM_WORD_RE = re.compile(rf"{_CASED}(?:\.{_CASED})*")
# Abbreviations after which a "." never ends a sentence (case-sensitive). "etc." and "Inc."
# are left out on purpose: they often end one, and a following lower-case word already
# keeps the sentence going.
_ABBREVIATIONS = frozenset({
    "Mr", "Mrs", "Ms", "Mx", "Dr", "Prof", "Sr", "Sra", "Srta", "Jr", "St", "Mt", "Ft",
    "Mme", "Mlle", "Mgr", "Dra", "Dott", "Sig", "Sigra", "Ing", "Avv", "Hr", "Hrn", "Fr",
    "Dipl", "Mag", "Gen", "Gov", "Sen", "Rep", "Capt", "Col", "Lt", "Sgt", "Rev", "Hon",
    "Pres", "Ud", "Uds", "Vd", "Vds", "Nr", "vs", "approx", "ca", "cf", "resp", "bzw",
})
_ABBREVIATION_MAX_CHARS = 16  # a longer word before a "." is never an abbreviation
# An ellipsis followed by an upper-case word ends a sentence only after at least this many
# words: "I was going to... Anyway" splits, the hesitation "So... I think" does not.
_ELLIPSIS_SPLIT_MIN_WORDS = 2


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def norm_lang(lang: str | None) -> str:
    """'zh-CN' -> 'zh', 'EN' -> 'en', 'iw' -> 'he', None -> 'und'."""
    if not lang:
        return "und"
    code = lang.strip().lower().split("-")[0].split("_")[0]
    return _LEGACY_LANG_CODES.get(code, code) or "und"


def script_of(token: str) -> Script:
    """Majority script of the alphabetic characters in `token`."""
    counts: dict[str, int] = {}
    for ch in token:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0xAC00 <= cp <= 0xD7A3 or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            s = "Hangul"
        elif 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0xFF66 <= cp <= 0xFF9F:
            s = "Kana"
        elif (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF
            or 0x20000 <= cp <= 0x323AF
            or cp in (0x3005, 0x3006, 0x303B)  # 々 〆 〻: ideographic iteration / closing marks
        ):
            s = "Han"
        elif 0x0400 <= cp <= 0x052F:
            s = "Cyrillic"
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
            s = "Arabic"
        elif 0x0900 <= cp <= 0x097F:
            s = "Devanagari"
        elif 0x0E00 <= cp <= 0x0E7F:
            s = "Thai"
        elif cp < 0x0250 or 0x1E00 <= cp <= 0x1EFF:
            s = "Latin"
        else:
            s = "other"
        counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "other"
    return max(counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[return-value]


def strip_punct(token: str) -> str:
    """Remove leading/trailing punctuation, keep internal characters and trailing combining
    marks ("हूँ।" -> "हूँ")."""
    return _EDGE_PUNCT_RE.sub("", token)


def normalize(token: str) -> str:
    """Matching key for counting / lexicon matching: NFKC, then lower case.

    lower(), not casefold(): casefold maps "ß" to "ss" and would merge distinct German words
    ("Maße" / "Masse").
    """
    return unicodedata.normalize("NFKC", token).lower()


# ----------------------------------------------------------------------------- segmenters


@cache
def _unidic_tagger() -> Any | None:
    """fugashi.Tagger over UniDic (unidic-lite or unidic), or None when fugashi or a UniDic
    dictionary is not installed. Never downloads anything."""
    try:
        import fugashi  # type: ignore[import-not-found]

        return fugashi.Tagger()
    except (ImportError, OSError, RuntimeError):  # no package / no dictionary (MeCab init)
        return None


def _unidic_pos(node: Any) -> str | None:
    """UniDic part of speech, its non-empty levels joined by "-" ("感動詞-フィラー", "連体詞")."""
    feature = node.feature
    levels = [getattr(feature, name, None) for name in ("pos1", "pos2", "pos3", "pos4")]
    tag = "-".join(level for level in levels if level and level != "*")
    return tag or None


def _unidic_pron(node: Any) -> str | None:
    """UniDic katakana pronunciation of one node (falls back to the kana reading)."""
    feature = node.feature
    for name in ("pron", "kana"):
        value = getattr(feature, name, None)
        if value and value != "*":
            return value
    return None


@cache
def _tagger(lang: str) -> Tagger | None:
    """Word segmenter for a language written without spaces, or None when the language has
    none or its package (or dictionary) is not importable."""
    if lang == "ja":
        unidic = _unidic_tagger()
        if unidic is None:
            return None
        return lambda text: [(node.surface, _unidic_pos(node)) for node in unidic(text)]
    try:
        if lang == "zh":
            import jieba  # type: ignore[import-not-found]
            from jieba import posseg  # type: ignore[import-not-found]

            jieba.setLogLevel(60)  # silence the dictionary-loading log
            return lambda text: [(pair.word, pair.flag or None) for pair in posseg.cut(text)]
        if lang == "th":
            from audioanalizer.text import thai

            seg = thai.segmenter()
            if seg is None:  # word list not downloaded
                return None
            return lambda text: [(w, None) for w in seg(text)]
    except (ImportError, OSError, RuntimeError):  # package or its dictionary missing
        return None
    return None


def segmenter_available(lang: str) -> bool:
    """True when `tokenize` uses a real word segmenter for `lang` (ja, zh, th)."""
    return _tagger(norm_lang(lang)) is not None


def ja_reader_available() -> bool:
    """True when fugashi + UniDic can give Japanese pronunciations (`ja_reading`)."""
    return _unidic_tagger() is not None


def ja_reading(text: str) -> str | None:
    """Katakana pronunciation of Japanese `text` from UniDic ("東京" -> "トーキョー"), or None
    when fugashi + UniDic are not importable. Words without a pronunciation in the dictionary
    (Latin words, symbols) keep their surface form."""
    unidic = _unidic_tagger()
    if unidic is None:
        return None
    return "".join(_unidic_pron(node) or node.surface for node in unidic(_nfc(text)))


def _segmented(tagger: Tagger, text: str) -> list[tuple[str, str | None]]:
    """Segmenter output with edge punctuation stripped and punctuation-only tokens dropped."""
    out: list[tuple[str, str | None]] = []
    for surface, pos in tagger(text):
        tok = strip_punct(surface)
        if tok and not tok.isspace():
            out.append((tok, pos))
    return out


# ----------------------------------------------------------------------------- public


def tokenize(text: str, lang: str | None = None, *, use_segmenter: bool = True) -> list[str]:
    """Split `text` into word-like tokens for language `lang` (ISO 639-1).

    Tokens keep their case; callers normalise as needed (see `normalize`).
    """
    lang = norm_lang(lang)
    text = _nfc(text or "")
    if not text.strip():
        return []
    if lang == "ko":
        toks = [strip_punct(t) for t in text.split()]
        return [t for t in toks if t]
    if lang in SCRIPTIO_CONTINUA:
        tagger = _tagger(lang) if use_segmenter else None
        if tagger is not None:
            return [tok for tok, _ in _segmented(tagger, text)]
        return [m.group(0) for m in _GRAPHEME_FALLBACK_RE.finditer(text)]
    return [m.group(0) for m in _WORD_RE.finditer(text)]


def tokenize_tagged(text: str, lang: str | None = None) -> list[tuple[str, str | None]]:
    """Like tokenize(), with a part-of-speech tag per token when the language's segmenter
    provides one (UniDic via fugashi for ja, e.g. "感動詞-フィラー" or "連体詞"; jieba.posseg
    flags for zh, e.g. "r" or "c"); otherwise None."""
    lang = norm_lang(lang)
    tagger = _tagger(lang) if lang in SCRIPTIO_CONTINUA else None
    text = _nfc(text or "")
    if tagger is None or not text.strip():
        return [(t, None) for t in tokenize(text, lang)]
    return _segmented(tagger, text)


def _terminals(lang: str | None) -> str:
    return _STRONG_TERMINALS + _LANG_QUESTION_MARKS.get(norm_lang(lang), "")


@cache
def _terminal_run_re(terminals: str) -> re.Pattern[str]:
    """A run of sentence punctuation (periods, ellipses, `terminals`) with its closers."""
    return re.compile(rf"[{re.escape('.' + _ELLIPSES + terminals)}]+[{re.escape(_CLOSERS)}]*")


def _word_before(text: str, pos: int) -> str:
    """The whitespace-delimited word ending at `pos`, leading punctuation removed; "" when
    it is longer than `_ABBREVIATION_MAX_CHARS` (such a word is never an abbreviation)."""
    i = pos
    while i > 0 and not text[i - 1].isspace():
        i -= 1
        if pos - i > _ABBREVIATION_MAX_CHARS:
            return ""
    return re.sub(r"^\W+", "", text[i:pos])


def _is_abbreviation(word: str) -> bool:
    """Initial ("J"), dotted initialism ("U.S", "e.g") or a listed abbreviation ("Dr")."""
    if word in _ABBREVIATIONS:
        return True
    if _INITIALISM_WORD_RE.fullmatch(word):
        return "." in word or word.isupper()
    return False


def _ends_sentence(run: str, word: str, nxt: str, words_so_far: int, terminals: str) -> bool:
    """Does the punctuation `run` after `word` end a sentence? `nxt`: the next non-space
    character ("" at the end); `words_so_far`: words since the sentence began, `word`
    included. Shared by `sentences` and `sentence_ends`."""
    if any(ch in terminals for ch in run) or not nxt:
        return True
    if any(ch in _ELLIPSES for ch in run) or len(run) > 1:  # "…", "..."
        return nxt.isupper() and words_so_far >= _ELLIPSIS_SPLIT_MIN_WORDS
    if nxt.islower():
        return False  # a single ".": "e.g. this", "approx. five"
    return not _is_abbreviation(word)


def _is_boundary(line: str, m: re.Match[str], terminals: str, start: int) -> bool:
    """Does the punctuation run `m` end the sentence that began at `start`?"""
    run = m.group(0).rstrip(_CLOSERS)
    rest = line[m.end():]
    single_period = run == "."
    if single_period and rest and not rest[0].isspace() and not _NOSPACE_CHAR_RE.match(rest):
        return False  # 12.5, ibm.com, z.B.
    words_so_far = len(line[start:m.start()].split())
    word = _word_before(line, m.start())
    return _ends_sentence(run, word, rest.lstrip()[:1], words_so_far, terminals)


def sentences(text: str, *, lang: str | None = None) -> list[str]:
    """Split `text` into sentences; terminal punctuation stays attached.

    A newline always ends a sentence, and so do ! ? and the other strong terminals
    (。！？ । ॥ ؟ ۔ ...; ";" in Greek). A "." ends one only when followed by whitespace, the
    end of the text or a character of a no-space script, and not when the next word starts in
    lower case or the word before it is an initial ("J."), a dotted initialism ("U.S.") or a
    listed abbreviation ("Dr."): "12.5" and "ibm.com" never split. An ellipsis ("…", "...")
    ends one only when an upper-case word follows and at least `_ELLIPSIS_SPLIT_MIN_WORDS`
    words precede it.
    """
    terminals = _terminals(lang)
    run_re = _terminal_run_re(terminals)
    out: list[str] = []
    for line in _nfc(text or "").splitlines():
        start = 0
        for m in run_re.finditer(line):
            if _is_boundary(line, m, terminals, start):
                _add_sentence(out, line[start:m.end()])
                start = m.end()
        _add_sentence(out, line[start:])
    return out


@cache
def _trailing_run_re(terminals: str) -> re.Pattern[str]:
    """Sentence punctuation at the end of a token surface (closers already stripped)."""
    return re.compile(rf"[{re.escape('.' + _ELLIPSES + terminals)}]+$")


def sentence_ends(surfaces: list[str], *, lang: str | None = None) -> list[bool]:
    """Token-level `sentences`: for the token surfaces of one run of speech, in order (each
    token with the punctuation that follows it: "Dr.", "12.5", "to...", "हूँ।"), whether a
    sentence ends after that token, by the same rules. Whether the sentence is complete is
    `ends_with_terminal(surface)` (False after a final ellipsis)."""
    terminals = _terminals(lang)
    trailing = _trailing_run_re(terminals)
    out: list[bool] = []
    words_so_far = 0
    for i, surface in enumerate(surfaces):
        words_so_far += 1
        s = _strip_end(surface)
        m = trailing.search(s)
        if m is None:
            out.append(False)
            continue
        nxt = surfaces[i + 1].lstrip()[:1] if i + 1 < len(surfaces) else ""
        word = re.sub(r"^\W+", "", s[: m.start()])
        end = _ends_sentence(m.group(0), word, nxt, words_so_far, terminals)
        out.append(end)
        if end:
            words_so_far = 0
    return out


# Marks that close a clause without ending the sentence (comma, semicolon, colon and their
# CJK, Arabic, Ethiopic and Myanmar forms).
_CLAUSE_MARKS = frozenset(",;:、，；：،؛፣፤၊")


def break_levels(surfaces: list[str], *, lang: str | None = None) -> list[int]:
    """For token surfaces in order (as `sentence_ends` takes them), how strong a break follows
    each token: 2 when a sentence ends after it (`sentence_ends`), 1 when a clause does (a
    comma, semicolon or colon of any script at its end, closing quotes / brackets ignored),
    else 0."""
    ends = sentence_ends(surfaces, lang=lang)
    return [2 if end else int(_strip_end(surface)[-1:] in _CLAUSE_MARKS)
            for end, surface in zip(ends, surfaces, strict=True)]


def _add_sentence(out: list[str], piece: str) -> None:
    s = piece.strip()
    if s and any(ch.isalnum() for ch in s):
        out.append(s)


def _strip_end(text: str) -> str:
    """`text` without trailing space, closing quotes / brackets and opening ones (a word
    "た。「" from the STT ends its sentence at 。)."""
    s = _nfc(text).rstrip()
    while s and (s[-1] in _CLOSERS or unicodedata.category(s[-1]) in ("Ps", "Pi")
                 or s[-1].isspace()):
        s = s[:-1]
    return s


def ends_with_terminal(sentence: str, *, lang: str | None = None) -> bool:
    """True when `sentence` ends with terminal punctuation (closing quotes / brackets
    ignored). A final ellipsis ("…", "...") marks an unfinished sentence: False."""
    s = _strip_end(sentence)
    if not s or _ELLIPSIS_END_RE.search(s):
        return False
    return s[-1] == "." or s[-1] in _terminals(lang)


def ends_with_question_mark(text: str, *, lang: str | None = None) -> bool:
    """True when `text` ends with a question mark of any script (? ？ ؟ ፧ ...; ";" in
    Greek), closing quotes / brackets ignored."""
    s = _strip_end(text)
    return bool(s) and s[-1] in _QUESTION_MARKS + _LANG_QUESTION_MARKS.get(norm_lang(lang), "")


def has_terminal_punct(text: str, *, lang: str | None = None) -> bool:
    """True when `text` holds any sentence punctuation: a strong terminal, an ellipsis or a
    "." that is not a decimal point. Tells punctuated STT output from unpunctuated output."""
    t = _nfc(text or "")
    terminals = _terminals(lang) + _ELLIPSES
    return any(ch in terminals for ch in t) or bool(_NON_DECIMAL_PERIOD_RE.search(t))


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
