"""audioanalizer.text.numbers: spelled numbers to digits (text2num) and the script check."""

from __future__ import annotations

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers as N

pytest.importorskip("text_to_num")


@pytest.mark.parametrize(("lang", "text", "want"), [
    ("it", " Ha pagato cento cinquanta euro,", " Ha pagato 150 euro,"),
    ("it", "Ha pagato centocinquanta euro.", "Ha pagato 150 euro."),
    ("fr", "le vingt et un mai mille neuf cent quatre-vingt-dix-neuf.", "le 21 mai 1999."),
    ("de", "im Jahr zweitausendzwanzig.", "im Jahr 2020."),
    ("pt", "cento e cinquenta pessoas", "150 pessoas"),
    ("en", "one hundred and fifty people", "150 people"),
    # isolated small numbers stay words (text2num's threshold)
    ("en", "one of them", "one of them"),
    ("fr", "un ou deux", "un ou deux"),
])
def test_to_digits(lang, text, want):
    assert N.to_digits(text, lang) == want


@pytest.mark.parametrize(("lang", "text", "want"), [
    # scale words stay words; the number before them is converted on its own
    ("fr", "des millions de personnes", "des millions de personnes"),
    ("de", "acht Millionen Menschen", "8 Millionen Menschen"),
    ("es", "tres millones de euros", "3 millones de euros"),
    ("it", "due miliardi di euro", "due miliardi di euro"),
    # percent phrases stay words (text2num alone: "pour 100", "per 100", "por 100")
    ("fr", "deux virgule cinq pour cent", "2,5 pour cent"),
    ("it", "il cinque per cento", "il 5 per cento"),
    ("es", "el tres por ciento", "el 3 por ciento"),
    ("en", "five per cent", "5 per cent"),
])
def test_guards(lang, text, want):
    assert N.to_digits(text, lang) == want


@pytest.mark.parametrize(("lang", "text", "want"), [
    # ordinals and fractions stay words in es / fr / it / pt (text2num: "4º", "3ème", "1/12")
    ("es", "un cuarto de hora", "un cuarto de hora"),
    ("es", "el cuarto de baño", "el cuarto de baño"),
    ("es", "el quinto día", "el quinto día"),
    ("es", "el vigésimo quinto aniversario", "el vigésimo quinto aniversario"),
    ("es", "un doceavo", "un doceavo"),
    ("es", "tres cuartos", "3 cuartos"),
    ("es", "cuarenta y cinco minutos", "45 minutos"),
    ("fr", "la troisième fois", "la troisième fois"),
    ("fr", "le vingtième siècle", "le vingtième siècle"),
    ("it", "un quarto d'ora", "un quarto d'ora"),
    ("it", "il terzo giorno", "il terzo giorno"),
    ("pt", "o quarto de hotel", "o quarto de hotel"),
    # cardinals as before, decimals included
    ("es", "veinte coma cinco", "20,5"),
    ("it", "il quinto di cento", "il quinto di 100"),
    # German keeps its ordinals: its own style
    ("de", "am vierten Juli", "am 4. Juli"),
])
def test_word_ordinals(lang, text, want):
    assert N.to_digits(text, lang) == want


def test_unsupported_language_and_missing_text2num(monkeypatch):
    assert N.to_digits("백오십", "ko") == "백오십"
    assert N.digit_groups(["cento", "cinquanta"], "ko") == []
    monkeypatch.setattr(N, "available", lambda: False)
    assert N.to_digits("cento cinquanta", "it") == "cento cinquanta"


def test_digit_groups_index_the_tokens():
    tokens = ["five", "per", "cent", "of", "one", "hundred", "and", "fifty", "people"]
    assert N.digit_groups(tokens, "en") == [(0, 1, "5"), (4, 8, "150")]


def test_digit_groups_keep_each_numbers_words():
    # the joining "e" inside "vinte e nove" also follows it: "29" is three words, not "vinte"
    tokens = ["ele", "mede", "vinte", "e", "nove", "e", "três", "quartos", "polegadas"]
    assert N.digit_groups(tokens, "pt") == [(2, 5, "29"), (6, 7, "3")]
    assert N.to_digits("vinte e nove e três quartos", "pt") == "29 e 3 quartos"
    tokens = ["one", "hundred", "and", "fifty", "people", "and", "two", "hundred", "and", "five", "cats"]
    assert N.digit_groups(tokens, "en") == [(0, 4, "150"), (6, 10, "205")]
    # no reading that fits: difflib's matching, as before
    assert N._aligned(["cento"], ["x"], "it") is None
    assert N._diffed(["cento", "cinquanta"], ["150"]) == [(0, 2, "150")]


def test_whisper_digits_merges_words():
    words = [M.WhisperWord(" Ha", 0.0, 0.2, 0.9), M.WhisperWord(" pagato", 0.2, 0.6, 0.8),
             M.WhisperWord(" cento", 0.6, 0.9, 0.7), M.WhisperWord(" cinquanta", 0.9, 1.4, 0.5),
             M.WhisperWord(" euro.", 1.4, 1.8, 0.9)]
    out = M.WhisperTranscript(" Ha pagato cento cinquanta euro.", "it", None, -0.2, 0.01, words)
    got = M.whisper_digits(out)
    assert got.text == " Ha pagato 150 euro."
    assert [(w.text, w.start, w.end) for w in got.words] == [
        (" Ha", 0.0, 0.2), (" pagato", 0.2, 0.6), (" 150", 0.6, 1.4), (" euro.", 1.4, 1.8)]
    assert got.words[2].probability == pytest.approx(0.6)
    plain = M.WhisperTranscript(" Ha pagato euro.", "it", None, -0.2, 0.01, words[:2])
    assert M.whisper_digits(plain) is plain


@pytest.mark.parametrize(("text", "lang", "want"), [
    ("En deux милли-cinq.", "fr", "мил"),
    ("Straße, 1º, 5 µs", "de", ""),
    ("გამარჯობა, hello", "ka", ""),
    ("hello Привет", "ka", "Привет"),
    ("anything 東京", "ja", ""),  # not checked
])
def test_foreign_letters(text, lang, want):
    assert N.foreign_letters(text, lang) == want
