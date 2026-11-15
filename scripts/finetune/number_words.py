"""Spelled-out number words per Common Voice locale, for whisper_lora.py --drop-number-words.

Why (2026-11-14): Common Voice sentences have no digits; numbers are written as words. The Italian pilot LoRA
learned that, so it wrote "duemila e venti" where Whisper writes "2020": on FLEURS Italian (digits in the
references) it lost 3.4 points on the utterances with a number while it gained a little on the rest. Dropping the
training clips whose sentence has a number word from 10 up keeps the LoRA from learning the style; Whisper keeps
its digits. Numbers below 10 stay: Whisper itself mostly writes them as words ("due libri"), and they are most of
the hits (Italian CV train: 7.2 % of the clips with 2-9 counted, mostly due/tre/quattro).

The words come from the ICU number spellout (CLDR rule-based number format) of the ICU that ships with
Windows 10 and later (icu.dll, called through ctypes, Unicode license; nothing to download), for 10-2100, round
thousands, ten-thousands and millions, and 1-9 billion. Per locale, one of:

- "tokens": the words (lower case). A sentence is dropped if one of its words is in the list (a word: a run of
  letters and combining marks, so Devanagari or Tamil vowel signs stay inside it; hyphens, apostrophes, digits
  and punctuation split words). In the list: the first word of the spelling of every number from 10 up (a
  joined compound like "ventuno" or "zweiundzwanzig" is one word), and the last word of the spelling of every
  multiple of 10 ("puluh" of Indonesian "dua puluh", "hundred", "milioni", "тысячи"). Not in it: the words of
  0-9 (articles and homographs in many languages: un, uno, ein, one, Italian sei = "you are", French neuf =
  "new", Vietnamese không = "no"), the "one" of "un milione" or "одна тысяча", the units word at the end of 21,
  35 ... (often a variant of 1-9: Vietnamese mốt, tư), and words only ever found inside a spelling (joining
  words: "et" of "vingt-et-un", "y" of "treinta y cinco"). EXCLUDE takes further words out per locale.
- "runs": for languages written without spaces (ja, zh, th): a sentence is dropped if two pieces of number
  spellings follow each other (二十, 百五十, สามสิบ), so a lone 一 in 一緒 or สาม in สามารถ does not count. The
  pieces are single characters for Chinese and Japanese (ICU writes their spellings without marks between
  pieces), the marked pieces for Thai.
- null: ICU has no spellout rules for the locale (it falls back to English); nothing is dropped.

    python scripts/finetune/number_words.py --out scripts/finetune/number_words.json it fr de ja th gl ...
    python scripts/finetune/number_words.py --check D:/aa-train/data/cv27/it/train.jsonl --locale it
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

ICU_LOCALE = {"zh-CN": "zh", "zh-TW": "zh_Hant", "hy-AM": "hy", "nb-NO": "nb", "nn-NO": "nn", "ne-NP": "ne",
              "pa-IN": "pa", "sv-SE": "sv", "ga-IE": "ga", "es-ES": "es"}
NO_SPACE = {"ja", "zh-CN", "zh-TW", "zh-HK", "yue", "th", "lo", "my", "km"}
CJK = ("ja", "zh", "yue")  # locale prefixes whose number spellings are split into characters
CJK_EXTRA = "两兩〇零"  # Chinese "two" before a measure word or a thousand, and the zeros (二〇二〇)
SEP = "\u00ad\u200b"  # soft hyphen, zero-width space: ICU's marks between the pieces of a compound
# Homographs taken out per locale (a common word that is also a number word from 10 up); none found so far.
EXCLUDE: dict[str, list[str]] = {}


def numbers() -> list[int]:
    """The numbers whose spellings make the lists: 10-2100, round thousands to 100,000, ten-thousands to a
    million, hundred-thousands, millions to 20 million, and 1-9 billion."""
    ns = set(range(10, 2101))
    ns |= {k * 1000 for k in range(1, 101)} | {k * 10_000 for k in range(1, 101)}
    ns |= {k * 100_000 for k in range(1, 11)} | {k * 1_000_000 for k in range(1, 21)}
    ns |= {k * 1_000_000_000 for k in range(1, 10)}
    return sorted(ns)


class Speller:
    """ICU's spellout from the Windows icu.dll (only number_words.py itself needs it; matcher() does not)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise SystemExit("number_words.py uses the ICU of Windows (icu.dll); run it on Windows")
        icu = ctypes.WinDLL("icu.dll")
        icu.unum_open.restype = ctypes.c_void_p
        icu.unum_open.argtypes = [ctypes.c_int, ctypes.c_wchar_p, ctypes.c_int32, ctypes.c_char_p,
                                  ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        icu.unum_formatInt64.restype = ctypes.c_int32
        icu.unum_formatInt64.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_wchar_p, ctypes.c_int32,
                                         ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        icu.unum_close.argtypes = [ctypes.c_void_p]
        self.icu = icu

    def spell(self, locale: str, nums: list[int]) -> list[str]:
        st = ctypes.c_int(0)
        f = self.icu.unum_open(5, None, 0, locale.encode(), None, ctypes.byref(st))  # 5: UNUM_SPELLOUT
        if st.value > 0:
            raise RuntimeError(f"unum_open {locale}: ICU error {st.value}")
        buf = ctypes.create_unicode_buffer(512)
        out = []
        try:
            for n in nums:
                st = ctypes.c_int(0)
                k = self.icu.unum_formatInt64(f, n, buf, 512, None, ctypes.byref(st))
                if st.value > 0:
                    raise RuntimeError(f"unum_formatInt64 {locale} {n}: ICU error {st.value}")
                out.append(buf.value[:k])
        finally:
            self.icu.unum_close(f)
        return out


def joined(s: str) -> str:
    return re.sub(f"[{SEP}]", "", s).lower()


@lru_cache(maxsize=8192)
def _word_char(c: str) -> bool:
    return unicodedata.category(c)[0] in "LM"


def words_of(s: str) -> list[str]:
    """The words of `s`, lower case: runs of letters and combining marks."""
    return "".join(c if _word_char(c) else " " for c in joined(s)).split()


def entry(sp: Speller, locale: str, english: list[str], exclude: list[str]) -> dict | None:
    icu = ICU_LOCALE.get(locale, locale.split("-")[0])
    ns = numbers()
    got = sp.spell(icu, ns)
    if icu.split("_")[0] != "en" and got[:200] == english[:200]:
        return None  # ICU fell back to the root rules (English)
    if locale in NO_SPACE:
        if locale.startswith(CJK):
            pieces = {c for s in got for c in s if unicodedata.category(c)[0] in "LN"} | set(CJK_EXTRA)
        else:
            pieces = {p for s in got for p in re.split(f"[{SEP}\\s]+", s.lower()) if p}
        return {"mode": "runs", "icu": icu, "pieces": sorted(pieces, key=lambda p: (-len(p), p))}
    words = set()
    for n, s in zip(ns, got):
        ws = words_of(s)
        if ws:
            words.add(ws[0])
            if n % 10 == 0:  # not the units word of 21, 35 ...: often a variant of 1-9 (Vietnamese mốt, tư)
                words.add(ws[-1])
    # 0-9, and "one" before a hundred, thousand, million ("un milione", "одна тысяча"; not the "dix" of "dix
    # mille" or the "mil" of "mil millones": those spell numbers on their own)
    alone = {words_of(s)[0] for s in got if len(words_of(s)) == 1}
    ones = {words_of(s)[0] for s in sp.spell(icu, [100, 1000, 10**6]) if len(words_of(s)) > 1}
    words -= set(words_of(" ".join(sp.spell(icu, list(range(10))))))
    words -= ones - alone
    words -= {w.lower() for w in exclude}
    return {"mode": "tokens", "icu": icu, "words": sorted(words)}


def matcher(e: dict | None):
    """text -> the number words found in it (empty: keep the clip)."""
    if e is None:
        return lambda text: []
    if e["mode"] == "runs":
        rx = re.compile("(?:" + "|".join(map(re.escape, e["pieces"])) + "){2,}")
        return lambda text: rx.findall(text.lower())
    ws = set(e["words"])
    return lambda text: [w for w in words_of(text) if w in ws]


def load_matchers(path: Path, locales: list[str]) -> dict:
    """locale -> matcher, from a number_words.json (a locale missing from it: KeyError)."""
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    return {loc: matcher(table[loc]) for loc in locales}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("locales", nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path, nargs="*", help="train.jsonl files: how many clips would be dropped")
    ap.add_argument("--locale", help="with --check: the locale of the files")
    ap.add_argument("--words", type=Path, help="with --check: a number_words.json to use")
    args = ap.parse_args()
    sp = Speller()
    english = sp.spell("en", numbers())
    if args.out:
        table = {}
        for loc in args.locales:
            table[loc] = entry(sp, loc, english, EXCLUDE.get(loc, []))
            e = table[loc]
            print(loc, "none" if e is None else f"{e['mode']} {len(e.get('words') or e.get('pieces'))}")
        args.out.write_text(json.dumps(table, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
        print("unsupported (nothing dropped):", " ".join(k for k, v in table.items() if v is None))
    for path in args.check or []:
        e = (json.loads(args.words.read_text(encoding="utf-8")).get(args.locale) if args.words
             else entry(sp, args.locale, english, EXCLUDE.get(args.locale, [])))
        m = matcher(e)
        n = drop = 0
        hits: Counter = Counter()
        examples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                n += 1
                found = m(json.loads(line)["text"])
                if found:
                    drop += 1
                    hits.update(set(found))
                    if len(examples) < 6:
                        examples.append(json.loads(line)["text"])
        print(f"{args.locale} {path}: {drop} of {n} clips ({100 * drop / max(n, 1):.1f} %) have a number word")
        print("  most common:", ", ".join(f"{w} {c}" for w, c in hits.most_common(25)))
        for x in examples:
            print("  e.g.", x)


if __name__ == "__main__":
    main()
