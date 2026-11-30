"""Text normalisation before scoring.

- English: Whisper's English normaliser (transformers), as the Open ASR Leaderboard and
  most published English WERs use: numbers spelled as digits, British / American spellings
  unified, fillers ("uh", "um") and bracketed tags dropped.
- Other languages: the rules of Whisper's basic normaliser, written here: lower case,
  bracketed spans dropped, every symbol / punctuation character a space. Combining marks
  stay in their word: Whisper's normaliser makes them spaces too, which cuts the words of
  Indic and other abugida scripts into pieces (Tamil "யாவை" counted as two units, "யா"
  and "வை"; a Tamil CV sentence of 3 words as 9) and so understates their error rate
  (Tamil CV, base Whisper: 17.0 % over pieces, 51.4 % over words; changed 2026-11-16).
  Arabic-script vowel marks (harakat, tanween, shadda, sukun, superscript alef) are optional
  in writing and are dropped, as Arabic ASR evaluations drop them: FLEURS Urdu references
  write some ("بچّے", "جِن", "بُوڑھے") where every model writes the bare word (2026-11-23).
- Languages written without spaces between words (ja, zh, th) and Korean are scored per
  character (CER): word splits there depend on a segmenter, not on what was said.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

# scored per character; Korean too (eojeol spacing varies between transcribers)
CHARACTER_LANGUAGES = frozenset({"ja", "zh", "ko", "th", "yue", "lo", "my", "km"})

_BRACKETS = re.compile(r"[<\[][^>\]]*[>\]]|\([^)]*\)")
# Arabic harakat and tanween, shadda, sukun (U+064B-U+0653), the marks after hamza below
# (U+0656-U+065F) and superscript alef (U+0670); not hamza above / below (U+0654, U+0655),
# which NFKC joins to their letter (heh + hamza above = U+06C2) and which are not optional
_ARABIC_MARKS = re.compile("[\u064b-\u0653\u0656-\u065f\u0670]")
# Uzbek's and Ukrainian's apostrophe is a letter to Unicode in one spelling (o\u02bbzbek), a mark in
# the others (o'zbek, o\u2018zbek): a mark in all
_APOSTROPHES = str.maketrans("\u02bb\u02bc", "''")


def basic_normalize(text: str) -> str:
    """Whisper's basic-normaliser rules, except that combining marks (vowel signs, viramas,
    diacritics NFKC leaves apart) stay in their word; Arabic-script vowel marks are dropped
    (_ARABIC_MARKS), apostrophes that are letters are marks (_APOSTROPHES)."""
    text = _BRACKETS.sub(" ", unicodedata.normalize("NFKC", text).lower()).translate(_APOSTROPHES)
    text = _ARABIC_MARKS.sub("", text)
    text = "".join(" " if unicodedata.category(c)[0] in "SP" else c for c in text)
    return " ".join(text.split())


def english_normalizer(models_dir: Path | None = None) -> Callable[[str], str]:
    """Whisper's English normaliser. Its spelling table (normalizer.json) is read from the
    Whisper large-v3 snapshot under `models_dir/hub` when there is one; without it British
    / American spellings are not unified. Needs transformers."""
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    spelling: dict[str, str] = {}
    if models_dir is not None:
        found = sorted(Path(models_dir).glob(
            "hub/models--openai--whisper-large-v3/snapshots/*/normalizer.json"))
        if found:
            spelling = json.loads(found[0].read_text(encoding="utf-8"))
    return EnglishTextNormalizer(spelling)


def scoring_units(
    text: str, language: str, english: Callable[[str], str] | None = None
) -> list[str]:
    """The units an error rate counts for `language`: normalised words, or characters
    (spaces dropped) for CHARACTER_LANGUAGES. `english` is the English normaliser to use
    (basic rules when None)."""
    lang = language.lower().split("-")[0].split("_")[0]
    if lang in CHARACTER_LANGUAGES:
        return list(basic_normalize(text).replace(" ", ""))
    if lang == "en" and english is not None:
        return english(text).split()
    return basic_normalize(text).split()
