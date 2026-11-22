"""A language's standard letters where models write a legacy look-alike.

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
"""

from __future__ import annotations

_TABLES = {
    "ro": str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"}),
}


def languages() -> frozenset[str]:
    """The languages `standard_letters` changes."""
    return frozenset(_TABLES)


def standard_letters(text: str, lang: str | None) -> str:
    """`text` with `lang`'s legacy look-alike letters as its standard ones; `text` itself for
    any other language."""
    table = _TABLES.get(str(lang or ""))
    return text.translate(table) if table is not None else text
