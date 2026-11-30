"""A language's standard letters where models write a legacy look-alike or another script.

Romanian writes s and t with a comma below (ș ț Ș Ț, U+0218-U+021B). Before Unicode 3.0
had those letters, Romanian text used the cedilla forms (ş ţ Ş Ţ, U+015E-U+0163), and much
of it still does. Whisper fine-tuned on Common Voice Romanian (``scripts/finetune``,
full-ro-r32) wrote the cedilla forms in 694 of 1,105 such letters on
400 FLEURS ro utterances, where base Whisper wrote the comma forms throughout, as FLEURS
does. Every word with one of those letters then counted as an error: Whisper alone on FLEURS
ro 9.42 -> 16.09 % (+6.67), 9.23 % (-0.18 against base) with the comma forms
(ops/log/2026-11-20/results.md). The cedilla letters are not Romanian ones (Turkish and
Gagauz use them), so in Romanian text they are always the legacy forms. The STT writes
Romanian segments with the comma forms (``stt.standard_letters``).

Base Whisper writes words of an Indic language in another Indic script now and then, Hindi's
above all: FLEURS bn (100 utterances, 2026-11-23) had Devanagari or Kannada words in 9, FLEURS
ta Telugu, Kannada or Devanagari words in 7 (one utterance wholly in Telugu). Unicode lays the
nine main Indic blocks (Devanagari to Malayalam, U+0900-U+0D7F) out alike, in ISCII's order,
so a letter's counterpart in another script sits at the same offset in its block (Devanagari
क U+0915, Bengali ক U+0995, Tamil க U+0B95). A letter the language's script lacks takes its
nearest one (Bengali writes व as ব, Tamil writes ख, ग and घ as க), signs it has no use for
are left out, and in Tamil a word that came in a script dropping the final vowel (Devanagari,
Bengali, Gurmukhi, Gujarati, Oriya) ends in a pulli, an anusvara becomes the nasal of the
consonant after it, and na inside a word is the alveolar ன. The dandas (U+0964-U+0965),
which every one of these scripts writes, stay. Only the letters of another Indic script
change; the words read as their sounds, not always as the language spells them (FLEURS, each
utterance taken as its set's language: bn 466 -> 350 character errors on the 9 utterances, ta
521 -> 318 on the 7). Through the pipeline (arm new69, 2026-11-23) no score moved: no such word
was in a segment labelled with the set's language (Malayalam and Telugu labels where it
showed), so it stays; the change reaches text decoded again in the set's language.

Serbian is written in Cyrillic and in Latin letters, and models write either, by chance from one
utterance to the next (Reson8's Rumble on FLEURS sr, 100 utterances: 60.9 %, 12.8 with all of it in
Cyrillic, as the set is; Whisper through the pipeline, Latin throughout: 102.9 and 16.3). A file in
Serbian is written in Cyrillic (``serbian``), but for words with letters Serbian does not have
(q, w, x, y), Roman numerals, units and addresses.

Haas, which reads Japanese, has small Latin letters only ("usa", "ph"): ``capitals`` writes them
as Japanese text does (FLEURS ja, 400 utterances: 36 of the references' Latin words are in its
texts, 6 of them small ones; 34 as the references have them with it).
"""

from __future__ import annotations

import re
import unicodedata

# Latin words of Japanese text that are neither all capitals nor a capital and small letters
_CASED = {w.lower(): w for w in [
    "km", "mm", "nm", "kg", "mg", "ml", "dl", "mol", "kcal", "cal", "Hz", "kHz", "MHz", "GHz",
    "kW", "kWh", "kPa", "hPa", "MPa", "pH", "mRNA", "tRNA", "iOS", "iPad", "iPod", "iPhone", "iMac",
    "macOS", "eBay", "Web", "WiFi", "YouTube", "TikTok", "LinkedIn", "PayPal", "GitHub",
    "PowerPoint", "JavaScript", "PlayStation", "NextGen"]}
_AFTER_NUMBER = {"cm": "cm", "m": "m", "g": "g", "l": "l", "t": "t", "s": "s", "w": "W", "v": "V",
                 "db": "dB"}
_LATIN = re.compile(r"[a-z]+(?:[ ][a-z]+)*")
_NUMBER_END = re.compile(r"[0-9０-９〇一二三四五六七八九十百千万億兆数何][ ]?$")

_TABLES = {
    "ro": str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"}),
}

_SERBIAN = {
    "dž": "џ", "lj": "љ", "nj": "њ", "a": "а", "b": "б", "v": "в", "g": "г", "d": "д", "đ": "ђ",
    "e": "е", "ž": "ж", "z": "з", "i": "и", "j": "ј", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
    "p": "п", "r": "р", "s": "с", "t": "т", "ć": "ћ", "u": "у", "f": "ф", "h": "х", "c": "ц", "č": "ч",
    "š": "ш"}
# the n or d of these is a letter of its own (инјекција, конјугација, надживети)
_SERBIAN_APART = re.compile(
    "^(?:(?:i|ko|ta|va)n(?=j(?:ek|ug|unk|ezi))|(?:na|o|po)d(?=ž(?:iv|et|al|anr|nj|up)))")
_SERBIAN_WORDS = re.compile(
    r"(?P<address>\S*(?:@|://|www\.|\w\.(?:com|org|net|rs|ba|hr|eu)\b)\S*)|(?P<word>[^\W\d_]+)")
_SERBIAN_AS_IT_IS = frozenset([
    "km", "cm", "mm", "m", "kg", "g", "mg", "l", "ml", "kW", "kWh", "MW", "Hz", "kHz", "MHz", "GHz", "MB",
    "GB", "TB", "kB", "C", "pH"])
_ROMAN = re.compile("V|(?=..)M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")

# the Indic blocks (each 128 code points, laid out alike) and the languages written in one
INDIC_BLOCKS = {"DEVANAGARI": 0x0900, "BENGALI": 0x0980, "GURMUKHI": 0x0A00, "GUJARATI": 0x0A80,
                "ORIYA": 0x0B00, "TAMIL": 0x0B80, "TELUGU": 0x0C00, "KANNADA": 0x0C80,
                "MALAYALAM": 0x0D00}
INDIC_SCRIPTS = {"hi": "DEVANAGARI", "mr": "DEVANAGARI", "ne": "DEVANAGARI", "sa": "DEVANAGARI",
                 "bn": "BENGALI", "pa": "GURMUKHI", "gu": "GUJARATI", "or": "ORIYA", "ta": "TAMIL",
                 "te": "TELUGU", "kn": "KANNADA", "ml": "MALAYALAM"}
_DANDAS = (0x0964, 0x0965)
# the offsets that hold the same letter or sign in every block that has one
_ALIKE = (set(range(0x01, 0x3A)) | set(range(0x3C, 0x4E)) | set(range(0x50, 0x58))
          | set(range(0x60, 0x64)) | set(range(0x66, 0x70)))
# an offset the language's script leaves empty: the offsets tried next, in order (a tuple: a
# sequence; None: the sign is left out)
_NEXT: dict[int, list] = {
    0x01: [0x02], 0x04: [0x05], 0x0B: [(0x30, 0x41)], 0x0D: [0x0F], 0x0E: [0x0F], 0x0F: [0x0E],
    0x11: [0x13], 0x12: [0x13], 0x13: [0x12],
    0x16: [0x15], 0x17: [0x15], 0x18: [0x17, 0x15], 0x1B: [0x1A], 0x1C: [0x1A], 0x1D: [0x1C, 0x1A],
    0x20: [0x1F], 0x21: [0x1F], 0x22: [0x21, 0x1F], 0x25: [0x24], 0x26: [0x24], 0x27: [0x26, 0x24],
    0x29: [0x28], 0x2B: [0x2A], 0x2C: [0x2A], 0x2D: [0x2C, 0x2A], 0x31: [0x30], 0x33: [0x32],
    0x34: [0x33, 0x32], 0x35: [0x2C, 0x2A], 0x36: [0x38], 0x37: [0x36, 0x38], 0x3C: [None],
    0x3D: [None], 0x43: [(0x4D, 0x30, 0x41)], 0x45: [0x47], 0x46: [0x47], 0x47: [0x46],
    0x49: [0x4B], 0x4A: [0x4B], 0x4B: [0x4A], 0x51: [None], 0x52: [None], 0x53: [None],
    0x54: [None], 0x55: [None], 0x56: [None], 0x57: [None],
}
# offsets whose letter differs between blocks: (script, offset) -> the offsets it is written as
_OWN: dict[tuple[str, int], tuple[int, ...]] = {
    ("BENGALI", 0x4E): (0x24, 0x4D), ("BENGALI", 0x70): (0x30,), ("BENGALI", 0x71): (0x35,),
    ("GURMUKHI", 0x70): (0x02,), ("GURMUKHI", 0x71): (), ("GURMUKHI", 0x75): (),
    ("TELUGU", 0x58): (0x1A,), ("TELUGU", 0x59): (0x1C,), ("TELUGU", 0x5A): (0x30,),
    ("KANNADA", 0x5E): (0x2B,), ("MALAYALAM", 0x54): (0x2E, 0x4D), ("MALAYALAM", 0x55): (0x2F, 0x4D),
    ("MALAYALAM", 0x56): (0x34, 0x4D), ("MALAYALAM", 0x7A): (0x23, 0x4D),
    ("MALAYALAM", 0x7B): (0x28, 0x4D), ("MALAYALAM", 0x7C): (0x30, 0x4D),
    ("MALAYALAM", 0x7D): (0x32, 0x4D), ("MALAYALAM", 0x7E): (0x33, 0x4D),
    ("MALAYALAM", 0x7F): (0x15, 0x4D),
}
_FINAL_VOWEL_DROPPED = frozenset({"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA"})
_INDIC_LETTER = re.compile("[ऀ-ॣ०-ൿ]")
_tables: dict[str, dict[int, str]] = {}


def capitals(text: str) -> str:
    """Japanese text written with small Latin letters only, with the capitals it would have: a
    word of up to four letters in capitals (an abbreviation), a longer one with its first (a
    name), units as they are, three words or more together (a phrase of another language) left
    alone. As many characters as before."""
    def run(m: re.Match) -> str:
        words = m[0].split(" ")
        if len(words) > 2:
            return m[0]
        number = bool(_NUMBER_END.search(text, max(0, m.start() - 2), m.start()))
        out = []
        for k, w in enumerate(words):
            if number and not k and w in _AFTER_NUMBER:
                alone = text[max(0, m.start() - 2): m.start()]
                # 5G, not five grams
                w = "G" if w == "g" and re.fullmatch(r"(?:.*[^0-9])?[2-6]", alone) else _AFTER_NUMBER[w]
            elif w in _CASED:
                w = _CASED[w]
            else:
                w = w.upper() if len(w) <= 4 else w.capitalize()
            out.append(w)
        return " ".join(out)

    return _LATIN.sub(run, text)


def serbian(text: str) -> str:
    """`text`, Serbian, with its Latin letters as Cyrillic ones."""
    def word(m: re.Match) -> str:
        w = m[0]
        if (m["address"] or w in _SERBIAN_AS_IT_IS or _ROMAN.fullmatch(w)
                or any(c in "qwxyQWXY" for c in w)):
            return w
        low, out, i = w.lower(), [], 0
        apart = _SERBIAN_APART.match(low)
        while i < len(w):
            n = 2 if low[i: i + 2] in _SERBIAN and not (apart and i == apart.end() - 1) else 1
            c = _SERBIAN.get(low[i: i + n])
            out.append(w[i] if c is None else c.upper() if w[i].isupper() else c)
            i += n
        return "".join(out)

    return _SERBIAN_WORDS.sub(word, text)


def languages() -> frozenset[str]:
    """The languages `standard_letters` changes."""
    return frozenset(_TABLES) | frozenset(INDIC_SCRIPTS) | {"sr"}


def standard_letters(text: str, lang: str | None) -> str:
    """`text` with `lang`'s legacy look-alike letters as its standard ones, Serbian's Latin letters
    as Cyrillic ones and, in an Indic language, another Indic script's letters as its own
    script's; `text` itself for any other language."""
    lang = str(lang or "")
    if lang == "sr":
        return serbian(text)
    table = _TABLES.get(lang)
    if table is not None:
        return text.translate(table)
    if lang in INDIC_SCRIPTS and _INDIC_LETTER.search(text):
        return re.sub(r"\S+", lambda m: _indic_word(m.group(0), lang), text)
    return text


def foreign_indic_bytes(data: bytes, lang: str) -> bool:
    """Whether `data` (a token's UTF-8 bytes, which may begin or end inside a character) holds
    the start of a letter of an Indic script other than `lang`'s: a lead byte E0 and the byte
    after it, which names the block (two such bytes a block). The dandas, every script's,
    and a token that ends after the two bytes of Devanagari's second half (a danda or not)
    do not count. False for a language not in INDIC_SCRIPTS."""
    script = INDIC_SCRIPTS.get(lang)
    if script is None:
        return False
    own = (INDIC_BLOCKS[script] - 0x0900) // 0x40 + 0xA4  # its first second byte
    for i in range(len(data) - 1):
        second = data[i + 1]
        if data[i] != 0xE0 or not 0xA4 <= second <= 0xB5 or second in (own, own + 1):
            continue
        if second == 0xA5 and (i + 2 >= len(data) or data[i + 2] in (0xA4, 0xA5)):
            continue  # a danda, or not known yet
        return True
    return False


def _table(lang: str) -> dict[int, str]:
    """The other Indic blocks' code points -> their text in `lang`'s script."""
    got = _tables.get(lang)
    if got is not None:
        return got
    target = INDIC_SCRIPTS[lang]
    base = INDIC_BLOCKS[target]
    out: dict[int, str] = {}
    for script, start in INDIC_BLOCKS.items():
        if script == target:
            continue
        for off in range(0x80):
            cp = start + off
            if cp in _DANDAS or not _assigned(cp):
                continue
            if (script, off) in _OWN:
                texts = [_letter(base, o) for o in _OWN[script, off]]
                if None not in texts:
                    out[cp] = "".join(t for t in texts if t is not None)
                continue
            parts = unicodedata.decomposition(chr(cp)).split()
            if off >= 0x58 and parts and not parts[0].startswith("<"):  # a nukta letter
                text = []
                for p in (int(x, 16) for x in parts):
                    t = _letter(base, p - start) if start <= p < start + 0x80 else None
                    text.append(chr(p) if t is None else t)
                out[cp] = "".join(text)
                continue
            if off in _ALIKE:
                t = _letter(base, off)
                if t is not None:
                    out[cp] = t
    _tables[lang] = out
    return out


def _letter(base: int, off: int) -> str | None:
    """The text at `off` in the block at `base`, or its nearest (``_NEXT``); "" for a sign left
    out, None where the block has nothing (the letter stays as it is)."""
    for o in [off, *_NEXT.get(off, [])]:
        if o is None:
            return ""
        seq = o if isinstance(o, tuple) else (o,)
        if all(_assigned(base + x) for x in seq):
            return "".join(chr(base + x) for x in seq)
    return None


def _assigned(cp: int) -> bool:
    return unicodedata.name(chr(cp), None) is not None


def _indic_word(word: str, lang: str) -> str:
    """One whitespace-free piece of text with another Indic script's letters in `lang`'s."""
    if not _INDIC_LETTER.search(word):
        return word
    target = INDIC_SCRIPTS[lang]
    sources = {_script_of(ch) for ch in word} - {None, target}
    if not sources:
        return word
    out = word.translate(_table(lang))
    if target != "TAMIL":
        return out
    # Tamil writes the nasal itself, a pulli where no vowel follows, and na inside a word as ன
    out = re.sub("\u0b82(.?)", lambda m: _tamil_nasal(m.group(1)) + m.group(1), out)
    if sources & _FINAL_VOWEL_DROPPED:  # the last Tamil letter a bare consonant (punctuation after it)
        out = re.sub("([\u0b95-\u0bb9])(?=[^\u0b80-\u0bff]*$)", "\\1\u0bcd", out, count=1)
    return re.sub("(?<=[\u0b80-\u0bff])\u0ba8(?!\u0bcd\u0ba4)", "\u0ba9", out)


def _script_of(ch: str) -> str | None:
    cp = ord(ch)
    if cp in _DANDAS:
        return None
    for script, start in INDIC_BLOCKS.items():
        if start <= cp < start + 0x80:
            return script
    return None


def _tamil_nasal(after: str) -> str:
    """The Tamil nasal (with a pulli) an anusvara stands for before `after`."""
    off = ord(after) - 0x0B80 if after else -1
    nasal = {0x15: 0x19, 0x19: 0x19, 0x1A: 0x1E, 0x1C: 0x1E, 0x1E: 0x1E, 0x1F: 0x23, 0x23: 0x23,
             0x24: 0x28, 0x28: 0x28, 0x2A: 0x2E, 0x2E: 0x2E}.get(off, 0x2E)
    return chr(0x0B80 + nasal) + "்"
