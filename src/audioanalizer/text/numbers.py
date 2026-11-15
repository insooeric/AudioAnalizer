"""Spelled-out numbers to digits, and letters outside a language's script.

Whisper fine-tuned on Common Voice (``scripts/finetune``) writes numbers as words: Common
Voice's sentences hold no digits, so the fine-tunes learned "centocinquanta" where the base
model writes "150". On FLEURS and VoxPopuli that cost Italian, French and German 4-6 points
on the sentences with a number (``ops/log/2026-11-14/results.md``); turning the words back
into digits takes most of it back. The STT does that on the routes of
``stt.per_language_models`` (``stt.spelled_numbers``).

`digit_groups` runs text2num's ``alpha2digit`` (MIT; en, fr, es, pt, de, nl, it, da) over
whitespace tokens, with two guards against what it got wrong on the bench:

- Scale words stay words: "des millions de personnes" became "des 1000000 de personnes",
  "acht Millionen" "8000000", "due miliardi" "2000000000". The number before a scale word is
  converted on its own ("acht Millionen" -> "8 Millionen", the way the references write it).
- Percent phrases stay words: "pour cent" became "pour 100", "per cento" "per 100", "por
  ciento" "por 100".

Isolated small numbers are left alone (``threshold``, text2num's own: "un", "two", "drei"),
as is any token text2num would split in two. A number cut off by the speaker
("mille-neuf" for 1900-something) still comes out wrong ("1009"); nothing marks it.

`foreign_letters` finds letters outside a language's script: once in 400 FLEURS French
utterances the French fine-tune wrote "deux милли-cinq" for 2005. The STT passes such a
chunk to its next route.

text2num is optional (the ``ml`` extra): without it `available()` is False and nothing is
converted.

Japanese (`ja_digit_spans`, no dependency): the Japanese fine-tune writes kanji numerals
("二十九", "千九百八十四年") where FLEURS and the base model write digits. The rules follow
Japanese newspaper style (算用数字 for quantities, dates and times; 漢数字 in words and idioms),
set before any test output was looked at:

- a run of two or more numeral characters that starts with a digit or with 十 / 百 / 千
  ("二十九" -> "29", "千九百八十四" -> "1984", "二〇二六" -> "2026"); 万 / 億 / 兆 stay
  as words after their own number ("三万" -> "3万", "一億二千万" -> "1億2000万");
- a lone numeral ("三", "十") only before a unit of time or measure ("五月" -> "5月",
  "十キロ" -> "10キロ") or, from 2 up, before a counter ("三人" -> "3人"; "一人", "一回" stay);
- a fraction as a whole ("三分の一" -> "3分の1"; added after one FLEURS test hypothesis
  showed "3分の一");
- never inside a word: "一緒", "一つ", "二酸化", "万一", "千葉", "十分" (enough), "一時"
  (for a while), "七五三", nor after 数 / 何 / 幾 ("数十人") or before 数 ("十数人").
"""

from __future__ import annotations

import difflib
import re
import string
import unicodedata

# The languages text2num 3.1 converts.
SUPPORTED = frozenset({"en", "fr", "es", "pt", "de", "nl", "it", "da"})
# text2num's own default: an isolated number up to this stays a word ("un", "two").
DEFAULT_THRESHOLD = 3.0

# Words that scale the number before them (lower case). Kept as words.
_SCALE = frozenset({
    # en
    "million", "millions", "billion", "billions", "trillion", "trillions",
    # fr
    "milliard", "milliards", "billiard", "billiards",
    # es
    "millón", "millon", "millones", "billón", "billon", "billones",
    # pt
    "milhão", "milhao", "milhões", "milhoes", "bilhão", "bilhao", "bilhões", "bilhoes",
    "bilião", "biliões",
    # de
    "millionen", "milliarde", "milliarden", "billionen",
    # nl
    "miljoen", "miljoenen", "miljard", "miljarden",
    # it
    "milione", "milioni", "miliardo", "miliardi",
    # da
    "millioner", "milliarder", "billioner", "mio", "mia",
})
# Percent phrases: a word, then the word that would read as "100" after it.
_PERCENT = {"pour": {"cent"}, "per": {"cent", "cento"}, "por": {"ciento", "cento"}}

_STRIP = string.punctuation + "«»“”„‘’¿¡…"

# Scripts by the first word of a letter's Unicode name. A language listed here may hold
# Latin letters too (English words in Georgian speech), except the Latin ones, which may
# hold only Latin letters. Languages not listed are not checked.
_LATIN_LANGUAGES = frozenset({
    "en", "fr", "es", "pt", "de", "nl", "it", "da", "sv", "no", "nb", "nn", "is", "fi", "et",
    "lv", "lt", "pl", "cs", "sk", "sl", "hr", "bs", "ro", "hu", "sq", "tr", "az", "uz", "ca",
    "gl", "eu", "oc", "br", "cy", "ga", "mt", "lb", "af", "sw", "id", "ms", "tl", "vi", "ha",
    "yo",
})
_OWN_SCRIPT = {
    "ka": "GEORGIAN", "ta": "TAMIL", "hy": "ARMENIAN", "el": "GREEK", "he": "HEBREW",
    "ru": "CYRILLIC", "uk": "CYRILLIC", "bg": "CYRILLIC", "mk": "CYRILLIC", "sr": "CYRILLIC",
    "be": "CYRILLIC", "kk": "CYRILLIC", "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC",
    "hi": "DEVANAGARI", "mr": "DEVANAGARI", "ne": "DEVANAGARI", "th": "THAI", "ko": "HANGUL",
    "bn": "BENGALI", "te": "TELUGU", "kn": "KANNADA", "ml": "MALAYALAM", "gu": "GUJARATI",
}
# Letters with no script word in their names that Latin text holds.
_LATIN_EXTRA = frozenset("ªºµ")


def available() -> bool:
    """Whether text2num can be imported."""
    try:
        import text_to_num  # noqa: F401
    except ImportError:
        return False
    return True


def _key(token: str) -> str:
    return token.strip(_STRIP).lower()


def _protected(tokens: list[str]) -> set[int]:
    keys = [_key(t) for t in tokens]
    out = {i for i, k in enumerate(keys) if k in _SCALE}
    for i in range(len(keys) - 1):
        if keys[i + 1] in _PERCENT.get(keys[i], ()):
            out |= {i, i + 1}
    return out


def digit_groups(tokens: list[str], lang: str, threshold: float = DEFAULT_THRESHOLD
                 ) -> list[tuple[int, int, str]]:
    """The spelled numbers among `tokens` (words without whitespace), as ``(i, j, text)``:
    ``tokens[i:j]`` read as the one token `text` ("cento", "cinquanta." -> "150."). Sorted,
    not overlapping; empty when `lang` is not in SUPPORTED or text2num is missing. Japanese
    (no text2num needed): `ja_digit_groups`."""
    if lang == "ja":
        return ja_digit_groups(tokens)
    if lang not in SUPPORTED or not tokens or not available():
        return []
    keep = _protected(tokens)
    groups: list[tuple[int, int, str]] = []
    a = 0
    while a < len(tokens):
        if a in keep:
            a += 1
            continue
        b = a
        while b < len(tokens) and b not in keep:
            b += 1
        groups.extend((a + i, a + j, t) for i, j, t in _run_groups(tokens[a:b], lang, threshold))
        a = b
    return groups


def _run_groups(run: list[str], lang: str, threshold: float) -> list[tuple[int, int, str]]:
    from text_to_num import alpha2digit

    out = alpha2digit(" ".join(run), lang, threshold=threshold).split()
    if out == run:
        return []
    groups: list[tuple[int, int, str]] = []
    ops = difflib.SequenceMatcher(None, run, out, autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        n, k = i2 - i1, j2 - j1
        if tag != "replace" or k > n:
            continue  # words dropped or split: left as they were
        for t in range(k):  # n words read as k tokens, in order
            groups.append((i1 + t * n // k, i1 + (t + 1) * n // k, out[j1 + t]))
    return [g for g in groups if g[1] - g[0] > 1 or run[g[0]] != g[2]]


def to_digits(text: str, lang: str, threshold: float = DEFAULT_THRESHOLD) -> str:
    """`text` with its spelled numbers as digits (`digit_groups` over its whitespace tokens,
    joined by single spaces; Japanese: `ja_digit_spans`, spacing kept); `text` itself when
    nothing changes."""
    if lang == "ja":
        return replace_spans(text, ja_digit_spans(text))
    tokens = text.split()
    groups = digit_groups(tokens, lang, threshold)
    if not groups:
        return text
    out: list[str] = []
    i = 0
    for a, b, t in groups:
        out.extend(tokens[i:a])
        out.append(t)
        i = b
    out.extend(tokens[i:])
    lead = text[: len(text) - len(text.lstrip())]
    return lead + " ".join(out)


_JA_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
             "八": 8, "九": 9}
_JA_SMALL = {"十": 10, "百": 100, "千": 1000}
_JA_BIG = {"万": 10**4, "億": 10**8, "兆": 10**12}
_JA_RUN = re.compile("[〇零一二三四五六七八九十百千万億兆]+")
# A lone numeral before these is a date, a time or a measure: converted from 1 up.
_JA_MEASURE = (
    "年代", "年間", "年", "か月", "カ月", "ヶ月", "ヵ月", "月", "日間", "日", "時間", "時",
    "分間", "分", "秒", "週間", "世紀", "歳", "才", "%", "％", "パーセント", "円", "ドル",
    "ユーロ", "キロ", "メートル", "センチ", "ミリ", "グラム", "トン", "リットル", "階", "倍", "割",
)
# A lone numeral before these is a count: converted from 2 up ("一人", "一回" stay words).
_JA_COUNTER = (
    "人", "個", "回", "件", "枚", "台", "冊", "匹", "頭", "羽", "番目", "か国", "カ国", "ヶ国",
    "社", "校", "店", "名", "隻", "機", "戸", "点", "種類", "曲", "試合", "勝", "敗",
)
# Never converted: words and idioms written with numerals (a run's text, then what follows).
_JA_KEEP = ("十分", "一時", "一日中", "一年中", "一倍", "七五三", "八百万", "十二分", "万一")
_JA_QUANT = "数何幾"  # 数十人, 何百年, 幾千: not a number


def _ja_section(chars: str) -> int | None:
    """The value of a run without 万 / 億 / 兆 ("千九百八十四" -> 1984, "二〇二六" -> 2026);
    None when it is not a well-formed number."""
    if not chars:
        return None
    if all(c in _JA_DIGIT for c in chars):
        return int("".join(str(_JA_DIGIT[c]) for c in chars))
    total, cur, last_unit = 0, None, 10**4
    for c in chars:
        if c in _JA_DIGIT:
            if cur is not None:
                return None  # two digits in a row next to units: "二三十"
            cur = _JA_DIGIT[c]
        else:
            u = _JA_SMALL[c]
            if u >= last_unit:
                return None  # units must fall: "十百", "百百"
            total += (1 if cur is None else cur) * u
            cur, last_unit = None, u
    return total + (cur or 0)


def _ja_number(run: str) -> str | None:
    """`run` (numeral characters) as digits, 万 / 億 / 兆 kept after their number ("一億二千万"
    -> "1億2000万"); None when some part is not a well-formed number."""
    out, section = [], ""
    for c in run:
        if c in _JA_BIG:
            v = _ja_section(section)
            if v is None or v == 0:
                return None  # "万一", "〇万"
            out.append(f"{v}{c}")
            section = ""
        else:
            section += c
    if section:
        v = _ja_section(section)
        if v is None:
            return None
        out.append(str(v))
    return "".join(out)


def ja_digit_spans(text: str) -> list[tuple[int, int, str]]:
    """The kanji numbers of Japanese `text` to write as digits, as ``(start, end, digits)``
    character spans (sorted, not overlapping); the rules are in the module docstring."""
    spans: list[tuple[int, int, str]] = []
    second_at = -1  # a fraction "三分の一" (1/3): both numbers, whatever follows them
    for m in _JA_RUN.finditer(text):
        a, b, run = m.start(), m.end(), m.group()
        after = text[b:]
        in_fraction = a == second_at
        if (a > 0 and text[a - 1] in _JA_QUANT) or after.startswith("数"):
            continue
        if after.startswith("分の") and _JA_RUN.match(text, b + 2):
            second_at = b + 2
            in_fraction = True
        rest = run + after
        if not in_fraction and any(
                rest.startswith(k) and not rest.startswith(k + "間") for k in _JA_KEEP):
            continue  # "一時" stays, "一時間" does not
        if in_fraction:
            pass
        elif len(run) == 1:
            if run in _JA_BIG:
                continue
            v = _JA_DIGIT.get(run, _JA_SMALL.get(run))
            if after.startswith(_JA_MEASURE):
                pass
            elif not (after.startswith(_JA_COUNTER) and v >= 2):
                continue
        elif run[0] in _JA_BIG:
            continue
        digits = _ja_number(run)
        if digits is not None and digits != run:
            spans.append((a, b, digits))
    return spans


def ja_digit_groups(tokens: list[str]) -> list[tuple[int, int, str]]:
    """`ja_digit_spans` over the joined `tokens` (Whisper's Japanese words, a character or a
    few each), as `digit_groups` gives them: ``(i, j, text)``, the tokens a number touches
    read as one token, its other characters kept ("二十", "九日" -> "29日")."""
    joined = "".join(tokens)
    spans = ja_digit_spans(joined)
    if not spans:
        return []
    starts, pos = [], 0
    for t in tokens:
        starts.append(pos)
        pos += len(t)
    ends = [s + len(t) for s, t in zip(starts, tokens, strict=True)]
    ranges: list[list[int]] = []  # [i, j) per span, merged where they share a token
    for a, b, _ in spans:
        i = max(k for k in range(len(tokens)) if starts[k] <= a)
        j = min(k for k in range(len(tokens)) if ends[k] >= b) + 1
        if ranges and i < ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], j)
        else:
            ranges.append([i, j])
    out = []
    for i, j in ranges:
        lo, hi = starts[i], ends[j - 1]
        inner = [(a - lo, b - lo, d) for a, b, d in spans if lo <= a and b <= hi]
        out.append((i, j, replace_spans(joined[lo:hi], inner)))
    return out


def replace_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    """`text` with each ``(start, end, new)`` span (sorted, not overlapping) replaced."""
    if not spans:
        return text
    out, i = [], 0
    for a, b, new in spans:
        out += [text[i:a], new]
        i = b
    return "".join(out) + text[i:]


def _script(ch: str) -> str:
    return unicodedata.name(ch, "").split(" ")[0]


def foreign_letters(text: str, lang: str | None) -> str:
    """The letters of `text` outside `lang`'s script, in order of appearance, each once ("" when
    there are none or `lang` is not checked: see _LATIN_LANGUAGES and _OWN_SCRIPT)."""
    if lang in _LATIN_LANGUAGES:
        allowed = {"LATIN"}
    elif lang in _OWN_SCRIPT:
        allowed = {"LATIN", _OWN_SCRIPT[lang]}
    else:
        return ""
    found = dict.fromkeys(
        ch for ch in text
        if unicodedata.category(ch).startswith("L") and ch not in _LATIN_EXTRA
        and _script(ch) not in allowed
    )
    return "".join(found)
