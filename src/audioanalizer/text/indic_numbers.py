"""Spelled numbers of India's languages as digits (as bn gu hi kn ml mr ne or pa ta te ur).

AI4Bharat's IndicConformer writes every number as words; newspapers and FLEURS's references write
digits (1,289 words of 4,200 references of the thirteen have figures, 107 numbers of two digits or more
are words). The number words and their spellings are data (``indic_numbers.json``: the tables of AI4Bharat's
indic-numtowords, MIT, with the spellings and the endings added there); what is read from them, in every
one of the languages alike:

- cardinals as they are said: below a hundred (a word of its own each in the north, a ten and a unit
  in the south), hundreds ("nineteen hundred" too: উনিশশো ছিয়াত্তর -> 1976), thousands; a word may
  hold several parts (दोनशे, ಅರವತ್ತಾರು, രണ്ടായിരത്തിയഞ്ച്);
- an ending on the number's last word (పదకొండులో, पंधरापर्यंत) goes after the digits as the language
  writes it there (2011లో, 15 पर्यंत); a word that goes on otherwise is no number (ordinals of their
  own, "fifteens"), nor is, alone, one that is another word more often (اسی, "this very"; বার, "times");
- lakh and crore stay words after their number (आठ लाख -> 8 लाख) unless more follows (एक लाख दस हजार
  -> 1,10,000); from five digits on, commas where India puts them;
- a decimal after the language's word for the point (दो पॉइंट चार -> 2.4), digit by digit;
- one number below ``LEAST`` alone stays a word (ones are written so), as do a scale word alone (सौ,
  हज़ार: "hundreds of") and digits said one by one.

FLEURS, IndicConformer 600M, 100 utterances a language, the fifty the rules were not written on:
bn 16.24 -> 14.46 %, gu 17.29 -> 16.45, hi 12.16 -> 10.88, kn 25.65 -> 22.91, ml 30.54 -> 27.20,
ne 27.35 -> 25.77, or 19.64 -> 18.86, pa 19.70 -> 17.80, ta 23.22 -> 22.11, te 26.41 -> 23.96,
as 19.81 -> 19.43, mr 18.79 -> 18.57, ur 16.96 -> 16.35; 88 utterances better, 8 worse."""

from __future__ import annotations

import functools
import json
import unicodedata
from pathlib import Path

LEAST = 10
_STRIP = "।॥.,;:!?\"'“”‘’()[]{}…–—-۔،؟"
# signs spelled both ways: candrabindu and anusvara, nukta, gemination, joiners, Arabic marks
_DROPPED = {0x093C, 0x09BC, 0x0A3C, 0x0ABC, 0x0B3C, 0x0A71, 0x200C, 0x200D, 0x200B,
            *range(0x064B, 0x0653), 0x0670}
_ALIKE = {"ँ": "ं", "ঁ": "ং", "ਁ": "ਂ", "ਂ": "ਂ", "ੰ": "ਂ", "ઁ": "ં", "ଁ": "ଂ", "ঊ": "উ", "ଊ": "ଉ", "ऊ": "उ",
          "ي": "ی", "ى": "ی", "ئ": "ی", "ك": "ک", "ة": "ہ", "ه": "ہ", "ھ": "ھ", "ۂ": "ہ", "ں": "ن",
          "ऱ": "र", "ৰ": "ৰ", "ঢ": "ঢ"}


def _key(word: str) -> str:
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFC", word))
    text = "".join(_ALIKE.get(c, c) for c in text if ord(c) not in _DROPPED)
    return unicodedata.normalize("NFC", text)


@functools.cache
def _tables() -> dict[str, dict]:
    data = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    return {lang: x for lang, x in data.items() if not lang.startswith("_")}


LANGUAGES = frozenset({"as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "ta", "te", "ur"})

# A part of a number: ("n", value below 100), ("H", hundreds), ("h", 100), ("T", thousands), ("t", 1000),
# ("l", 100000), ("c", 10000000); "o" and "O" are n and H of a word that is another one more often
_Part = tuple[str, int]


@functools.cache
def _parts(lang: str) -> dict[str, _Part]:
    x = _tables()[lang]
    out: dict[str, _Part] = {}
    for w in x["crore"]:
        out[_key(w)] = ("c", 10**7)
    for w in x["lakh"]:
        out[_key(w)] = ("l", 10**5)
    for w in x["thousand"]:
        out[_key(w)] = ("t", 1000)
    for w in x["hundred"]:
        out[_key(w)] = ("h", 100)
    for name, kind in (("thousands", "T"), ("hundreds", "H"), ("n", "n")):
        for w, v in x[name].items():
            out.setdefault(_key(w), (kind, v))
    for w in x["other"]:
        kind, v = out.get(_key(w), ("", 0))
        if kind in ("n", "H"):
            out[_key(w)] = ("o" if kind == "n" else "O", v)
    return out


@functools.cache
def _endings(lang: str) -> dict[str, str]:
    return {_key(k): v for k, v in _tables()[lang]["endings"].items()}


# The south joins a number's words to one: the first's last vowel goes before an ending or the next's
# first vowel (இருபத்து + ஐந்து -> இருபத்தைந்து), or a glide comes between (இருபத்தி + ஐந்து ->
# இருபத்தியைந்து)
_VOWEL_LEFT_OUT = {"kn": "ು", "ta": "ு", "te": "ు", "ml": "്"}
_GLIDE = {"kn": "ಯ", "ta": "ய", "te": "య", "ml": "യ"}


def _begun(text: str) -> str | None:
    """`text`, what follows a consonant, as a word that begins with a vowel: its sign as a letter, or
    the vowel no sign is written for; None where there is neither (the consonant's vowel is killed)."""
    c = text[0]
    sign = ord(c) & 0x7F
    if 0x3E <= sign <= 0x4C:
        return chr(ord(c) - 0x38) + text[1:]
    return chr((ord(c) & ~0x7F) + 5) + text if 0x15 <= sign <= 0x39 else None


@functools.lru_cache(maxsize=4096)
def _read(word: str, lang: str) -> tuple[tuple[_Part, ...], str] | None:
    """A word's parts and what stands after the digits for its ending ("" for none); None when it is
    no number."""
    parts, endings = _parts(lang), _endings(lang)
    left_out, glide = _VOWEL_LEFT_OUT.get(lang, ""), _GLIDE.get(lang, "")

    @functools.cache
    def rest(text: str) -> tuple[tuple[_Part, ...], str] | None:
        for end in range(len(text), 0, -1):
            part, after = parts.get(text[:end]), text[end:]
            if part is not None:
                if not after:
                    return (part,), ""
                if after in endings:
                    return (part,), endings[after]
                tail = rest(after)
                if tail is None and glide and after[0] == glide and len(after) > 1:
                    begun = _begun(after[1:])
                    tail = rest(begun) if begun else None
                if tail is not None:
                    return (part, *tail[0]), tail[1]
            if left_out and after:
                part = parts.get(text[:end] + left_out)
                if part is not None:
                    if after in endings:
                        return (part,), endings[after]
                    begun = _begun(after)
                    tail = rest(begun) if begun else None
                    if tail is not None:
                        return (part, *tail[0]), tail[1]
        return None

    got = rest(word) if word else None
    if got is None:
        return None
    kinds = [kind for kind, _ in got[0]]
    if len(kinds) > 1 and not glide and not (len(kinds) == 2 and kinds[0] == "n" and kinds[1] in "htlc"):
        return None  # (in the north only a number and its scale are one word)
    return got


class _Number:
    """A number as its parts come."""

    def __init__(self) -> None:
        self.total, self.hundreds, self.sub = 0, -1, -1
        self.open = False  # a ten that a unit may follow
        self.last = 10**9  # the last scale
        self.parts = 0
        self.scaled = False  # a scale said without its number
        self.other = False  # its first word is another word more often

    def take(self, part: _Part) -> bool:
        kind, v = part
        if self.parts == 0:
            self.other = kind in "oO"
        if kind in "no":
            if self.sub < 0:
                self.sub, self.open = v, 20 <= v < 100 and v % 10 == 0
            elif self.open and 1 <= v <= 9:
                self.sub, self.open = self.sub + v, False
            else:
                return False
        elif kind in "HO":
            if self.hundreds >= 0 or self.sub >= 0:
                return False
            self.hundreds = v
        elif kind == "h":
            if self.hundreds >= 0 or self.sub == 0 or self.total and self.sub > 9:
                return False  # (after a thousand, thirteen hundred is another number)
            self.hundreds, self.sub, self.open = 100 * (self.sub if self.sub > 0 else 1), -1, False
        else:
            scale = {"T": 1000, "t": 1000, "l": 10**5, "c": 10**7}[kind]
            before = max(self.hundreds, 0) + max(self.sub, 0)
            if scale >= self.last or kind == "T" and before:
                return False
            if not before and kind != "T":
                self.scaled = self.scaled or self.parts == 0
            self.total += v if kind == "T" else max(before, 1) * scale
            self.hundreds = self.sub = -1
            self.open, self.last = False, scale
        self.parts += 1
        return True

    @property
    def value(self) -> int:
        return self.total + max(self.hundreds, 0) + max(self.sub, 0)


def _digits(value: int) -> str:
    """As India writes it: 2011, 40,000, 1,10,000."""
    text = str(value)
    if len(text) < 5:
        return text
    head, tail = text[:-3], text[-3:]
    while len(head) > 2:
        tail = head[-2:] + "," + tail
        head = head[:-2]
    return f"{head},{tail}"


def _bare(token: str) -> tuple[str, str, str]:
    """A token's marks before, its word and its marks after."""
    word = token.strip(_STRIP)
    if not word:
        return "", "", token
    at = token.index(word)
    return token[:at], word, token[at + len(word):]


def groups(tokens: list[str], lang: str) -> list[tuple[int, int, str]]:
    """The spelled numbers among `tokens` (words without whitespace), as ``(i, j, text)``:
    ``tokens[i:j]`` read as the one token `text`. Sorted, not overlapping; empty for a language that is
    not one of these."""
    if lang not in LANGUAGES or not tokens:
        return []
    bare = [_bare(t) for t in tokens]
    read = [_read(_key(w), lang) if w and len(w) < 40 else None for _, w, _ in bare]
    table = _tables()[lang]
    linking, point = {_key(w) for w in table["and"]}, {_key(w) for w in table["point"]}
    out: list[tuple[int, int, str]] = []
    i = 0
    while i < len(tokens):
        if read[i] is None:
            i += 1
            continue
        number, j, ending = _Number(), i, ""
        before_scale: tuple[int, int] | None = None  # the tokens up to a lakh or crore, their value
        while j < len(tokens) and read[j] is not None:
            parts, ending = read[j]
            kept = (number.total, number.hundreds, number.sub, number.open, number.last,
                    number.parts, number.scaled)
            value = number.value
            if parts[0][0] in "lc" and number.parts and before_scale is None:
                before_scale = (j, value)
            if not all(number.take(p) for p in parts):
                (number.total, number.hundreds, number.sub, number.open, number.last, number.parts,
                 number.scaled) = kept
                ending = "" if j == i else read[j - 1][1]
                break
            j += 1
            if ending or bare[j - 1][2] or j < len(tokens) and bare[j][0]:
                break
            if j + 1 < len(tokens) and number.hundreds >= 0 and number.sub < 0 and _key(
                    bare[j][1]) in linking and read[j + 1] is not None and read[j + 1][0][0][0] in "no":
                j += 1
                ending = ""
        if j == i:
            i += 1
            continue
        if j > i + 1 and read[j - 1] is None:  # an "and" that nothing followed
            j -= 1
        a, b, text = _written(tokens, bare, read, i, j, number, ending, before_scale, point)
        if text:
            out.append((a, b, text))
            i = max(b, j)
        else:
            i = max(j, i + 1)
    return out


def _written(tokens, bare, read, i, j, number, ending, before_scale, point
             ) -> tuple[int, int, str]:
    """What the number of ``tokens[i:j]`` is written as (the text empty: as it was)."""
    nothing = (i, j, "")
    value = number.value
    lead, trail = bare[i][0], bare[j - 1][2]
    if not trail and not ending and j + 1 < len(tokens) and _key(bare[j][1]) in point and not bare[j][2]:
        k, said = j + 1, ""  # the digits after the point, each said
        while k < len(tokens) and read[k] is not None and not bare[k - 1][2]:
            parts, after = read[k]
            if any(kind not in "no" for kind, _ in parts):
                break
            said += "".join(str(v) for _, v in parts)
            k += 1
            if after:
                break
        if said:
            return i, k, f"{lead}{value}.{said}{read[k - 1][1]}{bare[k - 1][2]}"
    if number.last >= 10**5 and before_scale is not None and number.hundreds < 0 and number.sub < 0:
        at, count = before_scale  # 8 lakh: its number alone
        if at > i and count * number.last == value:
            return i, at, f"{lead}{_digits(count)}"
        return nothing
    if number.scaled and number.parts == 1:
        return nothing  # "thousands"
    if value == 0 or number.parts == 1 and (value < LEAST or value in (100, 1000) or number.other):
        return nothing
    return i, j, f"{lead}{_digits(value)}{ending}{trail}"
