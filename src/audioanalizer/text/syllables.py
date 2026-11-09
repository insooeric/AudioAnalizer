"""Text-based syllable counting per language.

`count_syllables(token, lang)` returns None when the token holds nothing this module can
count: the language has no counter for the token's script, a letter run no rule covers, or
a digit (a numeral's spoken length depends on how it is read: "2024" is "twenty
twenty-four"). The caller then leaves the token out or falls back to the acoustic
syllable-nucleus rate.

Rules:
- Hangul: one syllable per precomposed block (U+AC00-U+D7A3).
- Kana: one mora per kana, skipping small ya/yu/yo and small vowels (ゃゅょぁぃぅぇぉゎ);
  sokuon っ and the long-vowel mark ー each count as one mora.
- Han: one syllable per character (zh, yue, Korean hanja). Japanese counts morae: from the
  UniDic pronunciation when fugashi + UniDic are importable ("東京" -> トーキョー -> 4),
  otherwise `JA_MORAE_PER_KANJI_ESTIMATE` per kanji (々 repeats the kanji before it);
  `syllable_count_note` reports that estimate.
- Latin acronyms ("IBM", "KPIs", "U.S."): the syllables of the spoken letter names (en, de,
  fr, es, it, pt, ko, ja; English names in zh / yue text), except acronyms read as words
  ("NASA", "COVID").
- Latin-script words in ko / ja / zh / yue text ("meeting", "Python"): the English rules. A
  lower bound there: loanword pronunciation adds vowels (미팅 2, ミーティング 5 morae).
- Latin, English: vowel groups with silent-e (also before suffixes: "time-line",
  "state-ment"), -ed, -es, consonant+le, vowel+ing ("go-ing") and hiatus rules ("vi-de-o",
  "i-de-a", "ac-tu-al"), and a table of frequent exceptions ("people", "every").
- Latin, es/it/pt: vowel groups; adjacent strong vowels (a e o + accented) form a hiatus and
  split, weak vowels (i u) make diphthongs, as do the Portuguese nasal pairs ão ãe õe; y
  before a vowel is a consonant ("a-yer"); an i between two strong vowels starts a syllable
  ("i-dei-a"); it / pt short words of one weak + strong vowel pair are a hiatus ("mi-o",
  "di-a").
- Latin, fr: vowel groups; final silent -e / -es dropped for polysyllables; final -ent
  silent (3rd-person plural verbs) except in -ment words and listed -ent nouns and
  adjectives ("souvent", "client"); i after consonant + l / r before a vowel is a hiatus
  ("cli-ent", "ou-bli-er").
- Latin, de: vowel groups (ie / eu / äu / au / ei / ai are naturally single groups).
- Apostrophes: a vowel-less elided clitic adds nothing ("c'est", "l'uomo", "gibt's");
  English 's 'm 'd 'll 're 've add nothing after a vowel, 'd 'll 're 've and n't add one
  after a consonant ("it'll", "didn't"), 's adds one after a sibilant ("boss's").
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from functools import partial
from itertools import pairwise

from audioanalizer.text.tokenize import (
    ja_reader_available,
    ja_reading,
    norm_lang,
    strip_punct,
)

# Languages for which a text counter exists. Others -> None -> acoustic fallback.
TEXT_SYLLABLE_LANGS = frozenset({"ko", "ja", "zh", "yue", "en", "es", "it", "pt", "de", "fr"})

# Morae per kanji when no UniDic reading is available: Sino-Japanese readings are mostly
# two morae (東 tō, 京 kyō, 学 gaku, 会 kai).
JA_MORAE_PER_KANJI_ESTIMATE = 2

_SMALL_KANA = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ")
_APOSTROPHES = "'’ʼ"
_APOSTROPHE_RE = re.compile(f"[{_APOSTROPHES}]")
_EN_VOWELS = "aeiouy"
_LATIN_VOWELS = "aeiouyáéíóúàèìòùâêîôûäëïöüãõåøæœýÿ"
_STRONG = "aeoáéóàèòâêôäëöãõåæœíúìùî"  # accented i/u count as strong (hiatus)
_LATIN_VOWEL_GROUP_RE = re.compile(f"[{_LATIN_VOWELS}]+")

# --- acronyms
# Syllables (morae for ja) of the spoken name of each letter A..Z.
_LETTER_NAME_SYLLABLES: dict[str, dict[str, int]] = {
    lang: dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", map(int, digits), strict=True))
    for lang, digits in {
        "en": "11111111111111111111113111",  # W dou-ble-u
        "de": "11111111111111111111111131",  # Y Yp-si-lon
        "fr": "11111111111111111111113121",  # W dou-ble-vé, Y i-grec
        "es": "11111212121222111221123212",  # e-fe, ha-che, jo-ta, e-le ... do-ble-u, ze-ta
        "it": "11111212132222111221113132",  # ef-fe, ac-ca, i-lun-ga, cap-pa ... ip-si-lon
        "pt": "11111212121222111221113131",  # e-fe, a-gá, jo-ta ... dá-bli-o, íp-si-lon
        "ko": "21111213222111111121123222",  # 에이 비 씨 디 이 에프 지 에이치 아이 제이 ...
        "ja": "22222223222222222322224423",  # エー ビー シー ... アール ... ダブリュー エックス
    }.items()
}
# All-capital words that are read as words, not spelled out.
_WORD_ACRONYMS = frozenset({
    "AIDS", "ASEAN", "CAPEX", "COVID", "FIFA", "FOMO", "GAAP", "GIF", "LAN", "LASER", "NASA",
    "NATO", "ONU", "OPEC", "OPEX", "OTAN", "PIN", "RADAR", "RAM", "ROM", "SARS", "SCUBA",
    "SIM", "WAN", "YOLO",
})
_ACRONYM_MAX_LETTERS = 5  # longer all-capital runs are read as words
# Languages written in another script whose text often carries Latin-script words
# (loanwords, product names: "meeting", "Python"): those are counted with the English rules.
_LATIN_IN_HOST_LANGS = frozenset({"ko", "ja", "zh", "yue"})
_ACRONYM_RE = re.compile(f"([A-Z]+)(?:[{_APOSTROPHES}]?s)?")  # IBM, KPIs, IBM's
_DOTTED_INITIALISM_RE = re.compile(r"[A-Za-z](?:\.[A-Za-z])+")  # U.S, e.g (edge dot stripped)

# --- English
# Frequent words the rules below miss (CMUdict-style counts).
_EN_SYLLABLES = {
    "anyone": 3, "argue": 2, "behavior": 3, "behaviour": 3, "bluetooth": 2, "business": 2,
    "businesses": 3, "chelsea": 2, "create": 2, "created": 3, "creating": 3, "creation": 3,
    "creative": 3, "creator": 3, "dr": 2, "element": 3, "elsewhere": 2, "etc": 4,
    "european": 4, "evening": 2, "every": 2, "everybody": 4, "everyday": 3,
    "everything": 3, "everywhere": 3, "guinea": 2,
    "homeowner": 3, "ideal": 3, "jr": 2, "korean": 3, "linear": 3, "lion": 2, "maybe": 2,
    "mr": 2, "mrs": 2, "overseas": 3, "people": 2, "persuade": 2, "react": 2, "reacted": 3,
    "reaction": 3,
    "reality": 4, "realize": 3, "realized": 3, "recipe": 3, "science": 2, "scientist": 3,
    "seattle": 3, "someone": 2, "theater": 3, "theatre": 3, "vs": 2, "wednesday": 2,
}
_EN_CLITICS = frozenset({"s", "m", "d", "ll", "re", "ve"})
_EN_SIBILANT_ENDINGS = ("s", "x", "z", "ch", "sh", "ce", "ge", "se", "ze")
_EN_VOWEL_GROUP_RE = re.compile(f"[{_EN_VOWELS}]+")
# A silent e before a suffix or compound tail: time-line, state-ment, use-ful, some-thing.
_EN_MEDIAL_SILENT_E_RE = re.compile(
    r"(?<=[aeiouy][^aeiouy])e(?=(?:ment|ly|ful|fully|less|ness|ty|some|wise|ward|like|line"
    r"|time|work|where|thing|fore|way|day|body|house|land|place|ware|side|site)s?$)"
)
# Patterns that add a syllable to the vowel-group count: two vowel letters in one group
# that are pronounced separately (hiatus).
_EN_HIATUS_RES = tuple(
    re.compile(p)
    for p in (
        r"(?<=[aeiouy])i(?=ngs?$)",  # go-ing, be-ing, see-ing, stu-dy-ing
        r"(?<![aeiouycstxgln])(?<!sh)(?<!ch)i(?=[aou])",  # vi-a, me-di-a, pe-ri-od, ra-di-o
        r"(?<=[ct])i(?=at(?:e[sd]?|ing|ions?)$)",  # ap-pre-ci-ate, ne-go-ti-a-tion
        r"(?<!g)eo",  # vi-de-o, the-o-ry (not George, pigeon)
        r"(?<!g)u(?=[ao])",  # ac-tu-al, u-su-al, du-o (not language, guard)
        r"(?<![gq])ue(?=[nlt])",  # flu-ent, cru-el, fu-el, du-et
        r"ie(?=t)",  # di-et, qui-et, so-ci-e-ty, va-ri-e-ty
        r"(?<![cstx])ie(?=n[ct])",  # cli-ent, au-di-ence, ex-pe-ri-ence (not patient)
        r"oe(?=[tmlr])",  # po-et, po-em
        r"(?<![gqb])ui(?=n(?!gs?$)|d)",  # ru-in, flu-id, gen-u-ine
        r"eums?$",  # mu-se-um
        r"[ia]sms?$",  # ra-cis-m, sar-cas-m
    )
)
# Hiatus patterns that need an earlier vowel group (not tea, sea, pier, tier).
_EN_LATE_HIATUS_RES = tuple(
    re.compile(p)
    for p in (
        r"(?<=[^aeiouy])eas?$",  # i-de-a, ar-e-a, Ko-re-a
        r"(?<=[^aeiouyc])(?<!sh)(?<!ch)i(?=e(?:r|st)s?$)",  # ea-si-er, hap-pi-est
    )
)

# --- Romance
_Y_CONSONANT_RE = re.compile(f"y(?=[{_LATIN_VOWELS}])")  # a-yer, va-ya, yo
_STRONG_I_STRONG_RE = re.compile(f"(?<=[{_STRONG}])i(?=[{_STRONG}])")  # i-dei-a, prai-a
_NASAL_DIPHTHONGS = frozenset({("ã", "o"), ("ã", "e"), ("õ", "e")})  # não, mãe, põe
_SHORT_HIATUS_MAX_LETTERS = 4  # it / pt: mio, zio, via, suo, dia, tia, rio
# French: i after consonant + l / r before a pronounced vowel (cli-ent, ou-bli-er, tri-omphe).
_FR_HIATUS_RE = re.compile(r"(?<=[bcdfgkptv][lr])i(?=[aeouéèêàâô])(?!es?$)")
# -ment words that are 3rd-person plural verbs (final -ent silent).
_FR_MENT_VERBS = frozenset({
    "aiment", "allument", "animent", "affirment", "calment", "confirment", "consomment",
    "dorment", "enferment", "estiment", "expriment", "ferment", "forment", "fument",
    "impriment", "informent", "nomment", "résument", "sèment", "suppriment", "transforment",
})
# -ent words (not -ment) whose final -ent is pronounced: nouns, adjectives, adverbs.
_FR_ENT_WORDS = frozenset({
    "absent", "accent", "accident", "adolescent", "agent", "apparent", "ardent", "argent",
    "client", "cohérent", "compétent", "conscient", "content", "continent", "décent",
    "différent", "efficient", "équivalent", "évident", "excellent", "fréquent", "incident",
    "inconvénient", "ingrédient", "innocent", "intelligent", "occident", "orient", "parent",
    "patient", "permanent", "pertinent", "présent", "président", "prudent", "quotient",
    "récent", "serpent", "souvent", "talent", "torrent", "transparent", "urgent", "violent",
})


def has_text_counter(lang: str | None) -> bool:
    return norm_lang(lang) in TEXT_SYLLABLE_LANGS


def syllable_count_note(lang: str | None) -> str | None:
    """Caveat for language_support when `count_syllables` estimates for `lang`, else None."""
    if norm_lang(lang) == "ja" and not ja_reader_available():
        return (
            "no UniDic reader (fugashi + unidic-lite) installed; kanji morae estimated at "
            f"{JA_MORAE_PER_KANJI_ESTIMATE} per kanji"
        )
    return None


def count_syllables(token: str, lang: str | None = None) -> int | None:
    """Syllable (mora for ja) count of one token, or None when it holds nothing countable."""
    lang = norm_lang(lang)
    tok = strip_punct(unicodedata.normalize("NFKC", token or ""))
    if not tok or any(ch.isdigit() for ch in tok):
        return None
    if _DOTTED_INITIALISM_RE.fullmatch(tok):
        return _letter_names(tok.replace(".", "").upper(), _letter_name_lang(lang))
    if lang == "ja" and any(_is_kanji(ch) for ch in tok):
        reading = ja_reading(tok)
        if reading is not None:
            tok = reading
    return _count_runs(tok, lang)


# ----------------------------------------------------------------------------- scripts


def _is_hangul_syllable(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


def _is_kana(ch: str) -> bool:
    cp = ord(ch)
    return (0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF) and ch.isalpha()


def _is_kanji(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x323AF
        or cp in (0x3005, 0x3006, 0x303B)  # 々 〆 〻 stand for a kanji
    )


def _is_latin_letter(ch: str) -> bool:
    cp = ord(ch)
    return ch.isalpha() and (cp < 0x0250 or 0x1E00 <= cp <= 0x1EFF)


def _count_runs(tok: str, lang: str) -> int | None:
    """Sum the per-script counts over `tok` (NFKC, edge punctuation stripped); None when no
    character was countable or a letter run has no rule (the token would be undercounted)."""
    kanji_units = JA_MORAE_PER_KANJI_ESTIMATE if lang == "ja" else 1
    total = 0
    counted = False
    i, n = 0, len(tok)
    while i < n:
        ch = tok[i]
        if _is_latin_letter(ch):
            j = i + 1
            while j < n and (
                _is_latin_letter(tok[j])
                or tok[j] in _APOSTROPHES
                or unicodedata.category(tok[j]).startswith("M")
            ):
                j += 1
            k = _latin_run(tok[i:j].rstrip(_APOSTROPHES), lang)
            if k is None:
                return None
            total += k
            counted = True
            i = j
            continue
        if _is_hangul_syllable(ch):
            total += 1
        elif _is_kana(ch):
            total += 0 if ch in _SMALL_KANA else 1
        elif _is_kanji(ch):
            total += kanji_units
        elif ch.isalpha():
            return None  # letters of a script without a counter (jamo, Cyrillic ...)
        else:
            i += 1  # punctuation, symbols, stray marks
            continue
        counted = True
        i += 1
    return total if counted else None


# ----------------------------------------------------------------------------- Latin


def _letter_names(letters: str, lang: str) -> int | None:
    names = _LETTER_NAME_SYLLABLES.get(lang)
    return sum(names[c] for c in letters) if names else None


def _letter_name_lang(lang: str) -> str:
    """Language whose letter names spell an acronym in `lang` text: the host's own where
    known (ko 에이아이, ja エーアイ), English in zh / yue text."""
    if lang in _LETTER_NAME_SYLLABLES or lang not in _LATIN_IN_HOST_LANGS:
        return lang
    return "en"


def _is_spelled(caps: str, lang: str) -> bool:
    """Is the all-capital run `caps` an acronym read letter by letter in `lang` text?"""
    if _letter_name_lang(lang) not in _LETTER_NAME_SYLLABLES or caps in _WORD_ACRONYMS:
        return False
    min_letters = 1 if lang in _LATIN_IN_HOST_LANGS else 2  # en "I" / "A" are words
    return min_letters <= len(caps) <= _ACRONYM_MAX_LETTERS


def _latin_run(run: str, lang: str) -> int | None:
    """Count one run of Latin letters (apostrophes inside); None when `lang` has no rule."""
    acronym = _ACRONYM_RE.fullmatch(run)
    if acronym and _is_spelled(acronym.group(1), lang):
        return _letter_names(acronym.group(1), _letter_name_lang(lang))
    word_lang = "en" if lang in _LATIN_IN_HOST_LANGS else lang
    rule = _LATIN_RULES.get(word_lang)
    if rule is None:
        return None
    parts = [p for p in _APOSTROPHE_RE.split(run.lower()) if p]
    if word_lang == "en":
        return _english_with_clitics(parts)
    return _elided(parts, rule)


def _elided(parts: list[str], rule: Callable[[str], int]) -> int:
    """Count apostrophe-joined parts; a vowel-less elided clitic (c' j' l' d' n' s', qu')
    adds nothing: "c'est" 1, "l'uomo" 2, "jusqu'à" 2, "gibt's" 1."""
    total = 0
    for i, part in enumerate(parts):
        if i < len(parts) - 1 and part.endswith("qu"):
            part = part[:-2]  # jus-qu'à, lors-qu'il
        if any(ch in _LATIN_VOWELS for ch in part):
            total += rule(part)
    return max(1, total)


def _english_with_clitics(parts: list[str]) -> int:
    """English word split at apostrophes: clitics 's 'm 'd 'll 're 've and n't add a
    syllable only where they are syllabic ("it'll", "could've", "didn't", "boss's")."""
    extra = 0
    while len(parts) > 1 and (
        parts[-1] in _EN_CLITICS or (parts[-1] == "t" and parts[-2].endswith("n"))
    ):
        clitic = parts.pop()
        if clitic == "t":
            parts[-1] = parts[-1][:-1]  # didn't -> did + n't
        stem = parts[-1]
        if not stem:
            continue
        if clitic == "s":
            extra += int(stem.endswith(_EN_SIBILANT_ENDINGS))
        elif clitic != "m":
            extra += int(_en_ends_in_consonant_sound(stem))
    word = "".join(parts)
    return max(1, (_english(word) if word else 0) + extra)


def _en_ends_in_consonant_sound(stem: str) -> bool:
    """did, could, it, have (silent e after a consonant other than r); not do, are, she."""
    if stem[-1] not in _EN_VOWELS:
        return True
    return (
        stem.endswith("e")
        and len(stem) > 2
        and stem[-2] not in _EN_VOWELS + "r"
        and any(c in _EN_VOWELS for c in stem[:-2])
    )


def _english(w: str) -> int:
    """Syllables of one English word (lower case, no apostrophes)."""
    w = unicodedata.normalize("NFKD", w.replace("é", "ee"))  # café, résumé: e pronounced
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 1
    known = _EN_SYLLABLES.get(w)
    if known is None and w.endswith("s") and not w[:-1].endswith(_EN_SIBILANT_ENDINGS):
        known = _EN_SYLLABLES.get(w[:-1])  # plural / 3rd person of a listed word
    if known is not None:
        return known
    return max(1, _english_rules(w))


def _english_rules(w: str) -> int:
    """Vowel groups, minus silent e's, plus hiatus splits."""
    w = w.replace("qu", "qw")  # u after q is a consonant: quiet, question, unique
    w = re.sub(r"gue(?=s?$)", "gwe", w)  # league, tongue, colleague: silent ue
    w = re.sub(r"(?<=[aeiou])y(?=[aeiou])", "Y", w)  # y between vowels: play-er, em-ploy-ee
    groups = len(_EN_VOWEL_GROUP_RE.findall(w))
    count = groups - _en_silent_e(w)
    count += sum(len(p.findall(w)) for p in _EN_HIATUS_RES)
    if groups >= 2:
        count += sum(len(p.findall(w)) for p in _EN_LATE_HIATUS_RES)
    return count


def _en_silent_e(w: str) -> int:
    """Silent e's: final e (make, there; not consonant + le / re: table, acre), -ed after a
    consonant other than d / t (walked; not handled, hundred), -es after a non-sibilant
    consonant (makes; not tables, acres), and an e before a suffix or compound tail
    (timeline, statement)."""
    # consonant + l / r + e(d|s) is its own syllable: ta-ble(s), han-dled, hun-dred, a-cres
    syllabic_before = len(w) >= 4 and w[-4] not in _EN_VOWELS + "lrw"
    silent = 0
    if w.endswith("e") and not w.endswith(("ee", "ie", "oe", "ye", "ue")):
        if not w.endswith(("le", "re")) or len(w) < 3 or w[-3] in _EN_VOWELS + "lrw":
            silent += 1
    elif w.endswith("ed") and len(w) > 3 and w[-3] not in _EN_VOWELS + "dt":
        if not (w.endswith(("led", "red")) and syllabic_before):
            silent += 1
    elif (
        w.endswith("es")
        and len(w) > 3
        and w[-3] not in _EN_VOWELS + "sxzcg"
        and not w.endswith(("shes", "ches"))
        and not (w.endswith(("les", "res")) and syllabic_before)
    ):
        silent += 1
    return silent + len(_EN_MEDIAL_SILENT_E_RE.findall(w))


def _romance(w: str, lang: str) -> int:
    """Syllables of one Spanish / Italian / Portuguese word (lower case)."""
    w = _Y_CONSONANT_RE.sub("j", w)
    groups = _LATIN_VOWEL_GROUP_RE.findall(w)
    if lang in ("it", "pt") and _is_short_hiatus(w, groups):
        return 2
    count = 0
    for group in groups:
        count += 1 + len(_STRONG_I_STRONG_RE.findall(group))
        for a, b in pairwise(group):
            if a in _STRONG and b in _STRONG and (a, b) not in _NASAL_DIPHTHONGS:
                count += 1  # hiatus: po-e-ta, le-er
    return max(1, count)


def _is_short_hiatus(w: str, groups: list[str]) -> bool:
    """it / pt short words whose only vowels are an unaccented weak + strong pair, the weak
    one stressed: mi-o, zi-o, vi-a, su-o, du-e, di-a, ti-a, ri-o (not qua, già, ciò)."""
    if len(w) > _SHORT_HIATUS_MAX_LETTERS or len(groups) != 1:
        return False
    group = groups[0]
    if len(group) != 2 or group[0] not in "iu" or group[1] not in "aeo":
        return False
    pos = w.index(group)
    return pos == 0 or w[pos - 1] not in "qgc"


def _french(w: str) -> int:
    """Syllables of one French word (lower case)."""
    count = len(_LATIN_VOWEL_GROUP_RE.findall(w)) + len(_FR_HIATUS_RE.findall(w))
    if count > 1:
        if w.endswith(("que", "gue")) or (w.endswith("es") and len(w) > 3):
            count -= 1  # musique, langue, parles
        elif w.endswith("e") and not w.endswith(("ée", "ie", "ue", "oe")):
            count -= 1  # final silent e: parle
        elif w.endswith("ent") and _fr_silent_ent(w):
            count -= 1  # parlent, disent
    return max(1, count)


def _fr_silent_ent(w: str) -> bool:
    """Is the final -ent of `w` the silent 3rd-person plural verb ending? Without context:
    yes for -ent words except listed nouns / adjectives; no for -ment words (comment,
    moment, vraiment) except listed -mer verbs (aiment)."""
    if w.endswith("ment"):
        return w in _FR_MENT_VERBS
    return w not in _FR_ENT_WORDS


def _german(w: str) -> int:
    """Syllables of one German word (lower case): vowel groups."""
    return max(1, len(_LATIN_VOWEL_GROUP_RE.findall(w)))


_LATIN_RULES: dict[str, Callable[[str], int]] = {
    "en": _english,
    "es": partial(_romance, lang="es"),
    "it": partial(_romance, lang="it"),
    "pt": partial(_romance, lang="pt"),
    "fr": _french,
    "de": _german,
}
