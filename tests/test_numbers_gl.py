"""audioanalizer.text.numbers: Galician spelled numbers to digits (no text2num needed)."""

from __future__ import annotations

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers as N


@pytest.mark.parametrize(("text", "want"), [
    # units, teens, tens, tens + e + a unit
    ("tres casas", "3 casas"),
    ("sete días", "7 días"),
    ("quince anos", "15 anos"),
    ("dezaoito persoas", "18 persoas"),
    ("vinte anos", "20 anos"),
    ("vinte e cinco anos", "25 anos"),
    ("trinta e un de decembro", "31 de decembro"),
    ("corenta e dúas", "42"),
    ("noventa e nove", "99"),
    # hundreds
    ("cen persoas", "100 persoas"),
    ("cento vinte e tres", "123"),
    ("cento un", "101"),
    ("cento e vinte", "120"),
    ("douscentos quilómetros", "200 quilómetros"),
    ("duascentas persoas", "200 persoas"),
    ("quiñentos", "500"),
    ("novecentas noventa e nove", "999"),
    # thousands
    ("mil novecentos oitenta e catro", "1984"),
    ("dous mil vinte e seis", "2026"),
    ("dous mil e cinco", "2005"),
    ("mil e unha noites", "1001 noites"),
    ("cen mil", "100000"),
    ("vinte e cinco mil", "25000"),
    ("douscentos cincuenta mil", "250000"),
    ("sete mil cincocentos", "7000 cincocentos"),  # not a word: left as it is
    # a decimal comma
    ("dez coma cinco", "10,5"),
    ("tres coma catorce", "3,14"),
    # scale words and percent stay words after their number
    ("catro millóns de persoas", "4 millóns de persoas"),
    ("dous mil millóns", "2000 millóns"),
    ("un millón", "un millón"),
    ("vinte por cento", "20 por cento"),
    # small numbers alone stay words, unless e / ou joins them to another number
    ("un home", "un home"),
    ("unha casa", "unha casa"),
    ("os dous", "os dous"),
    ("dous e tres", "2 e 3"),
    ("un ou dous anos", "1 ou 2 anos"),
    ("entre mil e dous mil", "entre 1000 e 2000"),
    # punctuation: kept around the number, and a number does not run across it
    ("Vinte e cinco.", "25."),
    ("(cen)", "(100)"),
    ("vinte, cinco", "20, 5"),
    # doce: twelve, except fresh or sweet
    ("as doce", "as 12"),
    ("doce meses", "12 meses"),
    ("auga doce", "auga doce"),
    ("moi doce", "moi doce"),
    ("doce e vinte", "12 e 20"),
])
def test_gl_to_digits(text, want):
    assert N.to_digits(text, "gl") == want


@pytest.mark.parametrize("text", [
    "o primeiro día", "o cuarto de baño", "a quinta parte", "un día", "doces", "nova casa",
    "coma un neno", "e", "",
])
def test_gl_words_stay(text):
    assert N.to_digits(text, "gl") == text


def test_gl_needs_no_text2num(monkeypatch):
    monkeypatch.setattr(N, "available", lambda: False)
    assert N.to_digits("vinte e cinco", "gl") == "25"


def test_gl_digit_groups():
    tokens = ["En", "mil", "novecentos", "oitenta", "e", "catro,", "dixo"]
    assert N.digit_groups(tokens, "gl") == [(1, 6, "1984,")]
    assert N.gl_digit_groups([]) == []
    assert N.gl_digit_groups(["dous"], threshold=2.0) == [(0, 1, "2")]


def test_whisper_digits_galician_words():
    words = [M.WhisperWord(" vinte", 0.0, 0.3, 0.9), M.WhisperWord(" e", 0.3, 0.4, 0.7),
             M.WhisperWord(" cinco", 0.4, 0.7, 0.8), M.WhisperWord(" anos", 0.7, 1.0, 0.9)]
    out = M.WhisperTranscript(" vinte e cinco anos", "gl", None, -0.2, 0.01, words)
    got = M.whisper_digits(out)
    assert got.text == " 25 anos"
    assert [(w.text, w.start, w.end) for w in got.words] == [(" 25", 0.0, 0.7), (" anos", 0.7, 1.0)]
    assert got.words[0].probability == pytest.approx(0.8)
