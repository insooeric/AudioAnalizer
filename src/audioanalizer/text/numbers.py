"""Spelled-out numbers to digits, and letters outside a language's script.

Whisper fine-tuned on Common Voice (``scripts/finetune``) writes numbers as words: Common
Voice's sentences hold no digits, so the fine-tunes learned "centocinquanta" where the base
model writes "150". On FLEURS and VoxPopuli that cost Italian, French and German 4-6 points
on the sentences with a number (``ops/log/2026-11-14/results.md``); turning the words back
into digits takes most of it back. The STT does that on the routes of
``stt.per_language_models`` (``stt.spelled_numbers``).

`digit_groups` runs text2num's ``alpha2digit`` (MIT; en, fr, es, pt, de, nl, it, da) over
whitespace tokens, with three guards against what it got wrong:

- Scale words stay words: "des millions de personnes" became "des 1000000 de personnes",
  "acht Millionen" "8000000", "due miliardi" "2000000000". The number before a scale word is
  converted on its own ("acht Millionen" -> "8 Millionen", the way the references write it).
- Percent phrases stay words: "pour cent" became "pour 100", "per cento" "per 100", "por
  ciento" "por 100".
- Ordinals and fractions stay words in Spanish, French, Italian and Portuguese (2026-11-19):
  text2num 3.1 converts every ordinal from 3 up with no way to turn it off, and "cuarto" /
  "quarto" is also a quarter or a room: "un cuarto de hora" became "un 4º de hora", "el
  cuarto de baño" "el 4º de baño", "un quarto d'ora" "un 4º d'ora", and its "3ème" and
  "1/12" ("doceavo") are not how those languages abbreviate either. German keeps them ("am
  vierten Juli" -> "am 4. Juli", its own style).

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

Galician (`gl_digit_groups`, no dependency): text2num has no Galician, and its Spanish and
Portuguese modes misread Galician word order ("vinte e cinco" -> "20 y 5" through Spanish,
"mil novecentos oitenta e catro" -> "1900 84" through Portuguese). The Galician fine-tune
writes "vinte e cinco" where FLEURS writes "25". The rules follow the RAG grammar, set before
any test output was looked at:

- cardinals only: units "un" / "unha" to "nove", "dez" to "dezanove", tens "vinte" to
  "noventa" (+ "e" + a unit: "vinte e un" -> "21"), hundreds "cen" / "cento" to
  "novecentos" / "novecentas" (+ a number below 100: "cento vinte" -> "120"), "mil" after any
  of these ("dous mil vinte e seis" -> "2026", "cen mil" -> "100000"). An "e" where the norm
  has none is read too ("cento e vinte", "mil e un"), but not when what follows is a number
  of its own ("entre mil e dous mil" -> "1000 e 2000");
- a decimal comma: a number, "coma", a number ("dez coma cinco" -> "10,5");
- the guards of the text2num languages: "millón" / "millóns" stay words after their number
  ("catro millóns" -> "4 millóns"), "por cento" stays, one word below ``threshold`` stays
  ("un", "dous") unless "e" / "ou" joins it to another number ("dous e tres" -> "2 e 3");
- "doce" alone stays a word after "auga", "moi", "máis", "tan" and the like ("auga doce" is
  fresh water); ordinals ("primeiro", "cuarto": also a room) are never converted.

Turkish (`tr_digit_groups`, no dependency): text2num has no Turkish, and the Turkish fine-tune
writes "bin dokuz yüz doksanda" where FLEURS writes digits (without a digit in the reference it
was better than base Whisper, with one 6.73 points worse: ops/log/2026-11-20/results.md). The
rules follow Turkish grammar and the TDK spelling rules, set before any Turkish test output was
looked at:

- cardinals written apart, as TDK writes them: units "bir" to "dokuz", tens "on" to "doksan"
  (+ a unit: "yirmi beş" -> "25"), "yüz" after a unit from "iki" ("iki yüz elli" -> "250"; "yüz"
  alone is 100), "bin" after any of these or alone ("bin dokuz yüz doksan" -> "1990", "iki bin
  yirmi altı" -> "2026", "yüz bin" -> "100.000"); from five digits in groups of three with a dot
  (TDK: "326.197"); "milyon", "milyar", "trilyon" stay words after their number;
- a case or plural ending on the number's last word goes after the digits with an apostrophe,
  as TDK writes it ("doksanda" -> "90'da", "dörde" -> "4'e", "doksanlarda" -> "90'larda"):
  the locative, ablative, dative, genitive and instrumental endings and the plural with or
  without them, in the vowel and consonant the word takes ("üçte", "ikiye"; "bina", a
  building, is not "bin" + dative, which is "bine"); never on "bir" ("birden": suddenly), "on" ("ona", "onda": the pronoun) or
  "yüz" ("bu yüzden", "yüzde"), and none of the endings that also make "ikisi", "üçü" (the two
  of them) or ordinals ("ikinci"), which stay words;
- "yüzde" before a number is the percent sign before the digits ("yüzde elli" -> "%50"), and a
  number, "virgül", a number a decimal comma ("üç virgül beş" -> "3,5");
- one word below ``threshold`` stays ("bir", "iki") unless "ve", "veya" or "ila" joins it to
  another number ("iki ila üç" -> "2 ila 3"); fractions stay words ("üçte bir", "binde beş",
  "ikide bir": a number in -de / -te before another), as does a number that goes on into an
  ordinal, possessive or distributive word ("on beşinci", "iki yüz ellisi"); "yedi" and "bin"
  alone before punctuation, a conjunction or the end are the verbs (ate, get on), and
  "yediler" (they ate) and "altının" (the gold's) stay words; "altı" alone after a genitive
  is the noun (underneath), "yüz" alone after "bir" or before "yüze" is a face.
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
    # gl (millón, billón: es)
    "millóns", "millons", "billóns", "billons",
    # da
    "millioner", "milliarder", "billioner", "mio", "mia",
})
# Percent phrases: a word, then the word that would read as "100" after it.
_PERCENT = {"pour": {"cent"}, "per": {"cent", "cento"}, "por": {"ciento", "cento"}}
# Languages whose ordinals and fractions stay words: text2num's output for them is kept only
# when it is a plain number (_PLAIN), not "4º", "3ème", "5ᵒˢ" or "1/12".
_WORD_ORDINALS = frozenset({"es", "fr", "it", "pt"})
_PLAIN = re.compile(r"[+-]?\d+(?:[.,]\d+)*")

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
    not overlapping; empty when `lang` is not in SUPPORTED or text2num is missing. Japanese,
    Galician and Turkish (no text2num needed): `ja_digit_groups`, `gl_digit_groups`,
    `tr_digit_groups`."""
    if lang == "ja":
        return ja_digit_groups(tokens)
    if lang == "gl":
        return gl_digit_groups(tokens, threshold)
    if lang == "tr":
        return tr_digit_groups(tokens, threshold)
    if lang not in SUPPORTED or not tokens or not available():
        return []
    keep = _protected(tokens)
    while True:
        groups = _groups_between(tokens, keep, lang, threshold)
        if lang not in _WORD_ORDINALS:
            return groups
        # an ordinal or a fraction ("4º", "3ème", "1/12"): its words stay, and the words
        # around it are read again without it ("un doceavo" stays, not "1 doceavo")
        words = [g for g in groups if not _PLAIN.fullmatch(g[2].strip(_STRIP))]
        if not words:
            return groups
        for a, b, _ in words:
            keep.update(range(a, b))


def _groups_between(tokens: list[str], keep: set[int], lang: str, threshold: float
                    ) -> list[tuple[int, int, str]]:
    """`_run_groups` over each run of `tokens` between the indices in `keep`."""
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
    groups = _aligned(run, out, lang)
    if groups is None:
        groups = _diffed(run, out)
    return [g for g in groups if g[1] - g[0] > 1 or run[g[0]] != g[2]]


_SPAN = 16  # most words one number token is looked for in
_DIGIT = re.compile(r"\d")


def _aligned(run: list[str], out: list[str], lang: str) -> list[tuple[int, int, str]] | None:
    """Each token of `out` (text2num's reading of `run`) with the words of `run` it came from,
    as ``(i, j, token)``: a token without a digit is its word unchanged; one with a digit is
    its word unchanged or the words that text2num, reading them alone, writes as that token
    ("vinte e nove" -> "29", not "vinte": the joining "e" also follows the number). None when
    no such reading exists."""
    from text_to_num import alpha2digit

    n, m = len(run), len(out)
    reads: dict[tuple[int, int], str] = {}

    def read(i: int, j: int) -> str:
        if (i, j) not in reads:
            reads[(i, j)] = alpha2digit(" ".join(run[i:j]), lang, threshold=0)
        return reads[(i, j)]

    steps: list[dict[int, int]] = []  # per out token: end in run -> start in run
    here = [0]
    for k, tok in enumerate(out):
        nxt: dict[int, int] = {}
        for i in here:
            if i < n and run[i] == tok:
                nxt.setdefault(i + 1, i)
            if not _DIGIT.search(tok):
                continue
            last = min(n, i + _SPAN)
            if k + 1 == m:
                ends = [n] if i < n <= last else []
            elif _DIGIT.search(out[k + 1]):
                ends = list(range(i + 1, last + 1))
            else:
                ends = [j for j in range(i + 1, min(last, n - 1) + 1) if run[j] == out[k + 1]]
            for j in ends:
                if j not in nxt and read(i, j) == tok:
                    nxt[j] = i
        if not nxt:
            return None
        steps.append(nxt)
        here = sorted(nxt)
    if n not in steps[-1]:
        return None
    groups: list[tuple[int, int, str]] = []
    j = n
    for k in range(m - 1, -1, -1):
        i = steps[k][j]
        groups.append((i, j, out[k]))
        j = i
    return groups[::-1] if j == 0 else None


def _diffed(run: list[str], out: list[str]) -> list[tuple[int, int, str]]:
    """The fallback for `_aligned`: difflib's matching of `run` and `out`."""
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
    return groups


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


_GL_UNIT = {"un": 1, "unha": 1, "dous": 2, "dúas": 2, "duas": 2, "tres": 3, "catro": 4,
            "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9}
_GL_TEEN = {"dez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
            "dezaseis": 16, "dezasete": 17, "dezaoito": 18, "dezanove": 19}
_GL_TEN = {"vinte": 20, "trinta": 30, "corenta": 40, "cincuenta": 50, "sesenta": 60,
           "setenta": 70, "oitenta": 80, "noventa": 90}
_GL_HUNDRED = {"cen": 100, "cento": 100, **{
    stem + end: value
    for stem, value in (("dous", 200), ("duas", 200), ("tres", 300), ("catro", 400),
                        ("quiñ", 500), ("seis", 600), ("sete", 700), ("oito", 800), ("nove", 900))
    for end in (("entos", "entas") if stem == "quiñ" else ("centos", "centas"))
}}
_GL_JOIN = frozenset({"e", "ou"})  # a lone small number next to another number via these converts
# "doce" alone after these is sweet or fresh ("auga doce"), not twelve.
_GL_DOCE_AFTER = frozenset({"auga", "augas", "moi", "máis", "mais", "tan", "menos", "pouco",
                            "bastante", "demasiado", "ben"})


def _gl_below_100(keys: list[str], i: int) -> tuple[int, int] | None:
    """The number below 100 at ``keys[i]`` as ``(value, end)``; None when there is none."""
    if i >= len(keys):
        return None
    k = keys[i]
    if k in _GL_TEN:
        if i + 2 < len(keys) and keys[i + 1] == "e" and keys[i + 2] in _GL_UNIT:
            return _GL_TEN[k] + _GL_UNIT[keys[i + 2]], i + 3
        return _GL_TEN[k], i + 1
    if k in _GL_TEEN:
        return _GL_TEEN[k], i + 1
    if k in _GL_UNIT:
        return _GL_UNIT[k], i + 1
    return None


def _gl_below_1000(keys: list[str], i: int) -> tuple[int, int] | None:
    """The number below 1000 at ``keys[i]`` as ``(value, end)``; None when there is none."""
    if i >= len(keys) or keys[i] not in _GL_HUNDRED:
        return _gl_below_100(keys, i)
    value, j = _GL_HUNDRED[keys[i]], i + 1
    if keys[i] == "cen":
        return value, j  # "cen" is 100 itself; "cento" takes the rest
    k = j + 1 if j < len(keys) and keys[j] == "e" else j
    rest = _gl_below_100(keys, k)
    return (value + rest[0], rest[1]) if rest else (value, j)


def _gl_integer(keys: list[str], i: int) -> tuple[int, int] | None:
    """The whole number at ``keys[i]`` (below a million) as ``(value, end)``; None when
    there is none."""
    head = _gl_below_1000(keys, i)
    if head and head[1] < len(keys) and keys[head[1]] == "mil":
        value, j = head[0] * 1000, head[1] + 1
    elif i < len(keys) and keys[i] == "mil":
        value, j = 1000, i + 1
    else:
        return head
    k = j + 1 if j < len(keys) and keys[j] == "e" else j
    rest = _gl_below_1000(keys, k)
    if rest and not (rest[1] < len(keys) and keys[rest[1]] == "mil"):
        return value + rest[0], rest[1]  # "mil e dous mil": the second number is its own
    return value, j


def _gl_segments(tokens: list[str]) -> list[tuple[int, int]]:
    """``[a, b)`` stretches of `tokens` a number may span: a cut after a token that ends in
    punctuation and before one that starts with it ("vinte, cinco" is two numbers)."""
    out, a = [], 0
    for t in range(1, len(tokens) + 1):
        if t == len(tokens) or tokens[t - 1][-1:] in _STRIP or tokens[t][:1] in _STRIP:
            out.append((a, t))
            a = t
    return out


def gl_digit_groups(tokens: list[str], threshold: float = DEFAULT_THRESHOLD
                    ) -> list[tuple[int, int, str]]:
    """The spelled numbers among Galician `tokens` as `digit_groups` gives them: ``(i, j,
    text)``, ``tokens[i:j]`` read as the one token `text` (its first token's leading and its
    last token's trailing punctuation kept); the rules are in the module docstring."""
    if not tokens:
        return []
    keys = [_key(t) for t in tokens]
    keep = _protected(tokens)
    found: list[tuple[int, int, str, int]] = []  # i, j, digits, value
    for a, b in _gl_segments(tokens):
        seg = keys[a:b]
        i = 0
        while i < len(seg):
            num = None if a + i in keep else _gl_integer(seg, i)
            if num is None or keep.intersection(range(a + i, a + num[1])):
                i += 1
                continue
            value, j = num
            digits = str(value)
            if j + 1 < len(seg) and seg[j] == "coma":
                frac = _gl_integer(seg, j + 1)
                if frac and not keep.intersection(range(a + j, a + frac[1])):
                    digits, j = f"{value},{frac[0]}", frac[1]
            found.append((a + i, a + j, digits, value))
            i = j
    out = []
    for n, (i, j, digits, value) in enumerate(found):
        if j - i == 1:
            if keys[i] == "doce" and i > 0 and keys[i - 1] in _GL_DOCE_AFTER:
                continue
            if value < threshold and not _gl_joined(found, n, keys):
                continue
        lead = tokens[i][: len(tokens[i]) - len(tokens[i].lstrip(_STRIP))]
        last = tokens[j - 1]
        trail = last[len(last.rstrip(_STRIP)):]
        out.append((i, j, lead + digits + trail))
    return out


def _gl_joined(found: list[tuple[int, int, str, int]], n: int, keys: list[str]) -> bool:
    """Whether number `n` of `found` sits next to another one with "e" / "ou" between."""
    i, j = found[n][0], found[n][1]
    before = n > 0 and found[n - 1][1] == i - 1 and keys[i - 1] in _GL_JOIN
    after = n + 1 < len(found) and found[n + 1][0] == j + 1 and keys[j] in _GL_JOIN
    return before or after


_TR_UNIT = {"bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8,
            "dokuz": 9}
_TR_TEN = {"on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70,
           "seksen": 80, "doksan": 90}
_TR_WORDS = {**_TR_UNIT, **_TR_TEN, "yüz": 100, "bin": 1000}


def _tr_endings_of(word: str) -> dict[str, frozenset[str]]:
    """The endings `word` may carry, by the stem they go on (lower case): locative, ablative,
    dative, genitive, instrumental, the plural alone and with them, each in the vowel and
    consonant `word` takes ("doksanda", "üçte", "ikiye", "dörde" on "dörd-"; "bina" is not
    "bin" + dative, which is "bine"). Not the accusative / possessive vowels and s-forms
    ("ikisi", "üçü": the two / three of them) nor the ordinal."""
    vowel = [c for c in word if c in "aeıioöuü"][-1]
    a = "a" if vowel in "aıou" else "e"
    i = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[vowel]
    d = "t" if word[-1] in "çfhkpsşt" else "d"
    open_ = word[-1] in "aeıioöuü"
    plural = "l" + a + "r"
    after_plural = ("d" + a, "d" + a + "n", a, ("ı" if a == "a" else "i") + "n", "l" + a)
    consonant = {d + a, d + a + "n", ("y" if open_ else "") + "l" + a, plural,
                 *(plural + e for e in after_plural)}
    vowels = {("y" if open_ else "") + a, ("n" if open_ else "") + i + "n"}
    if word == "dört":  # "dörde", "dördün"; "dörtte", "dörtle"
        return {"dört": frozenset(consonant), "dörd": frozenset(vowels)}
    return {word: frozenset(consonant | vowels)}
_TR_NO_ENDING = frozenset({"bir", "on", "yüz"})  # "birden", "ona" / "onda", "yüzden" / "yüzde"
# Forms that are mostly other words: "yediler" (they ate), "altının" (the gold's; under its).
_TR_OTHER = {"yedi": frozenset({"ler", "lerde", "lerden", "lere", "lerin", "lerle"}),
             "altı": frozenset({"nın"})}
_TR_ENDINGS = {w: {stem: endings - _TR_OTHER.get(w, frozenset()) for stem, endings in _tr_endings_of(w).items()}
               for w in _TR_WORDS if w not in _TR_NO_ENDING}
_TR_LOCATIVE = frozenset({"da", "de", "ta", "te"})  # "üçte bir": a fraction
_TR_JOIN = frozenset({"ve", "veya", "ila"})
_TR_GENITIVE = ("nın", "nin", "nun", "nün", "ın", "in", "un", "ün")


def _tr_key(token: str) -> str:
    """`token` without its edge punctuation in Turkish lower case (İ -> i, I -> ı)."""
    return token.strip(_STRIP).replace("İ", "i").replace("I", "ı").lower()


def _tr_word(key: str) -> tuple[str, str] | None:
    """(number word, ending) of a Turkish token's key; None when it is not one. "dört" takes a
    vowel ending as "dörd-" ("dörde")."""
    if key in _TR_WORDS:
        return key, ""
    for word, stems in _TR_ENDINGS.items():
        for stem, endings in stems.items():
            if key.startswith(stem) and key[len(stem):] in endings:
                return word, key[len(stem):]
    return None


def _tr_number(words: list[tuple[str, str] | None], i: int) -> tuple[int, int, str] | None:
    """The number at ``words[i]`` as ``(value, end, ending)``: the ending of its last word ("" for
    none), which ends it; None when there is none."""
    n = len(words)

    def word(k: int) -> tuple[str, str] | None:
        return words[k] if k < n else None

    def plain(k: int) -> str | None:
        w = word(k)
        return w[0] if w is not None and not w[1] else None

    def below_100(k: int) -> tuple[int, int, str] | None:
        w = word(k)
        if w is None:
            return None
        if w[0] in _TR_TEN and not w[1]:
            u = word(k + 1)
            if u is not None and u[0] in _TR_UNIT:
                return _TR_TEN[w[0]] + _TR_UNIT[u[0]], k + 2, u[1]
            return _TR_TEN[w[0]], k + 1, ""
        if w[0] in _TR_TEN or w[0] in _TR_UNIT:
            return _TR_WORDS[w[0]], k + 1, w[1]
        return None

    def below_1000(k: int) -> tuple[int, int, str] | None:
        head = plain(k)
        if head in _TR_UNIT and head != "bir" and plain(k + 1) == "yüz":
            value, j = 100 * _TR_UNIT[head], k + 2
        elif head == "yüz":
            value, j = 100, k + 1
        else:
            return below_100(k)
        rest = below_100(j)
        return (value + rest[0], rest[1], rest[2]) if rest else (value, j, "")

    head = below_1000(i)
    thousand = word(head[1]) if head and not head[2] else None
    if thousand is not None and thousand[0] == "bin" and (head[1] - i > 1 or plain(i) != "bir"):
        value, j, ending = head[0] * 1000, head[1] + 1, thousand[1]
    elif word(i) is not None and word(i)[0] == "bin":
        value, j, ending = 1000, i + 1, word(i)[1]
    else:
        return head
    if ending:
        return value, j, ending
    rest = below_1000(j)
    if rest and not (word(rest[1]) is not None and word(rest[1])[0] == "bin"):
        return value + rest[0], rest[1], rest[2]  # "bin ... iki bin": the second number is its own
    return value, j, ""


# How an ordinal ("beşinci", "dokuzuncu"), a possessive ("ellisi", "üçü") or a distributive
# ("beşer", "ikişer") goes on after a number word.
_TR_GOES_ON = ("nci", "ncı", "ncu", "ncü", "inci", "ıncı", "uncu", "üncü", "şer", "şar", "er", "ar",
               "si", "sı", "su", "sü", "i", "ı", "u", "ü")


def _tr_stem_of(key: str) -> bool:
    """Whether `key` is a number word going on as an ordinal, possessive or distributive: the
    number before it is part of that word's phrase ("on beşinci")."""
    return any(key.startswith(w) and key[len(w):].startswith(_TR_GOES_ON) for w in (*_TR_WORDS, "dörd"))


def _tr_digits(value: int) -> str:
    """TDK: from five digits in groups of three with a dot ("326.197"); four or fewer as they are."""
    return f"{value:,}".replace(",", ".") if value >= 10000 else str(value)


def tr_digit_groups(tokens: list[str], threshold: float = DEFAULT_THRESHOLD
                    ) -> list[tuple[int, int, str]]:
    """The spelled numbers among Turkish `tokens` as `digit_groups` gives them: ``(i, j, text)``,
    ``tokens[i:j]`` read as the one token `text` (its first token's leading and its last token's
    trailing punctuation kept; after "yüzde", that word and the number as "%" and the digits);
    the rules are in the module docstring."""
    if not tokens:
        return []
    keys = [_tr_key(t) for t in tokens]
    found: list[tuple[int, int, str, int, str]] = []  # i, j, digits, value, ending
    for a, b in _gl_segments(tokens):
        words = [_tr_word(k) for k in keys[a:b]]
        i = 0
        while i < len(words):
            num = _tr_number(words, i)
            if num is None:
                i += 1
                continue
            value, j, ending = num
            if not ending and j < len(words) and words[j] is None and _tr_stem_of(keys[a + j]):
                i = j + 1  # its last word goes on as an ordinal or a possessive ("on beşinci"): words
                continue
            digits = _tr_digits(value)
            if not ending and j + 1 < len(words) and keys[a + j] == "virgül":
                frac = _tr_number(words, j + 1)
                if frac is not None:
                    digits, j, ending = f"{digits},{frac[0]}", frac[1], frac[2]
            if ending in _TR_LOCATIVE and j < len(words) and words[j] is not None:
                after = _tr_number(words, j)  # a fraction ("üçte bir"): both stay words
                i = after[1] if after else j + 1
                continue
            found.append((a + i, a + j, digits, value, ending))
            i = j
    out = []
    for n, (i, j, digits, value, ending) in enumerate(found):
        if j - i == 1 and not _tr_converted_alone(tokens, keys, found, n, threshold):
            continue
        last = tokens[j - 1]
        core = last.rstrip(_STRIP)
        tail = ("'" + core[len(core) - len(ending):] if ending else "") + last[len(core):]
        if i > 0 and keys[i - 1] == "yüzde" and tokens[i - 1][-1:] not in _STRIP:
            first = tokens[i - 1]
            out.append((i - 1, j, first[: len(first) - len(first.lstrip(_STRIP))] + "%" + digits + tail))
        else:
            out.append((i, j, tokens[i][: len(tokens[i]) - len(tokens[i].lstrip(_STRIP))] + digits + tail))
    return out


def _tr_converted_alone(tokens: list[str], keys: list[str], found: list[tuple[int, int, str, int, str]],
                        n: int, threshold: float) -> bool:
    """Whether the one-word number `n` of `found` is converted (the module docstring's guards)."""
    i, value, k = found[n][0], found[n][3], keys[found[n][0]]
    if value < threshold and not _tr_joined(found, n, keys):
        return False  # "iki", "ikiye" ("ikiye böldü")
    if k in ("yedi", "bin") and (i + 1 >= len(keys) or tokens[i][-1:] in _STRIP or keys[i + 1] in _TR_JOIN):
        return False  # the verb: "elmayı yedi.", "otobüse bin."
    if k == "altı" and i > 0 and keys[i - 1].endswith(_TR_GENITIVE):
        return False  # "masanın altı": underneath
    face = (i > 0 and keys[i - 1] == "bir") or (i + 1 < len(keys) and keys[i + 1].startswith("yüz"))
    return not (k == "yüz" and face)  # "bir yüz", "yüz yüze": a face


def _tr_joined(found: list[tuple[int, int, str, int, str]], n: int, keys: list[str]) -> bool:
    """Whether number `n` of `found` sits next to another one with "ve" / "veya" / "ila" between."""
    i, j = found[n][0], found[n][1]
    before = n > 0 and found[n - 1][1] == i - 1 and keys[i - 1] in _TR_JOIN
    after = n + 1 < len(found) and found[n + 1][0] == j + 1 and keys[j] in _TR_JOIN
    return before or after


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
