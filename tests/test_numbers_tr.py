"""audioanalizer.text.numbers: Turkish spelled numbers to digits (no text2num needed)."""

from __future__ import annotations

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers as N


@pytest.mark.parametrize(("text", "want"), [
    # units, tens, tens + a unit
    ("üç ev", "3 ev"),
    ("yedi gün", "7 gün"),
    ("on bir oyuncu", "11 oyuncu"),
    ("kırk yıl", "40 yıl"),
    ("yirmi beş", "25"),
    ("Yirmi İki", "22"),
    # hundreds and thousands, written apart as TDK writes them
    ("yüz kişi", "100 kişi"),
    ("iki yüz elli üç kitap", "253 kitap"),
    ("bin yıl önce", "1000 yıl önce"),
    ("iki bin", "2000"),
    ("İki bin yirmi altı yılında", "2026 yılında"),
    # from five digits in groups of three with a dot
    ("yüz bin kişi", "100.000 kişi"),
    ("beş yüz bin dört yüz", "500.400"),
    # a case or plural ending goes after the digits with an apostrophe, in the word's harmony
    ("Bin dokuz yüz doksanda doğdu.", "1990'da doğdu."),
    ("doksanlarda", "90'larda"),
    ("dörde böldü", "4'e böldü"),
    ("dörtte", "4'te"),
    ("dördün", "4'ün"),
    ("kırkta", "40'ta"),
    ("altmışa", "60'a"),
    ("sekize", "8'e"),
    ("dokuzun", "9'un"),
    ("Saat beşte geldi.", "Saat 5'te geldi."),
    ("elli bine", "50.000'e"),
    ("kırk sekizlerde", "48'lerde"),
    # percent and a decimal comma
    ("yüzde elli arttı", "%50 arttı"),
    ("üç virgül beş metre", "3,5 metre"),
    # scale words stay words after their number
    ("üç milyon dolar", "3 milyon dolar"),
    ("bir milyon", "bir milyon"),
    # small numbers alone stay words, unless ve / veya / ila joins them to another number
    ("bir kitap", "bir kitap"),
    ("ikiye böldü", "ikiye böldü"),
    ("iki ila üç gün", "2 ila 3 gün"),
    ("üç ve dört", "3 ve 4"),
    # "bina" (a building) is not bin + dative
    ("üç bina", "3 bina"),
    ("üç binanın", "3 binanın"),
])
def test_tr_to_digits(text, want):
    assert N.to_digits(text, "tr") == want


@pytest.mark.parametrize("text", [
    # bir, on, yüz take no ending: "suddenly", the pronoun, "because of this"
    "birden fazla", "ona verdi", "bu yüzden geldi",
    # fractions
    "üçte bir", "ikide bir",
    # ordinals, possessives, distributives, and the numbers before them
    "ikinci", "dördüncü", "ikisi de", "on beşinci", "on dokuzuncu yüzyıl", "iki yüz ellisi",
    "yirmi ikişer", "otuzlu yaşlarda", "binlerce kişi", "binada",
    # yedi (ate), bin (get on), altı (underneath), altının (the gold's), yüz (a face)
    "elmayı yedi.", "yemek yediler", "otobüse bin.", "masanın altı", "altının fiyatı",
    "yüz yüze", "bir yüz ifadesi", "",
])
def test_tr_words_stay(text):
    assert N.to_digits(text, "tr") == text


def test_tr_needs_no_text2num(monkeypatch):
    monkeypatch.setattr(N, "available", lambda: False)
    assert N.to_digits("yirmi beş", "tr") == "25"


def test_tr_digit_groups():
    tokens = ["Bin", "dokuz", "yüz", "doksanda,", "dedi"]
    assert N.digit_groups(tokens, "tr") == [(0, 4, "1990'da,")]
    assert N.tr_digit_groups([]) == []
    assert N.tr_digit_groups(["iki"], threshold=2.0) == [(0, 1, "2")]
    assert N.digit_groups(["yüzde", "elli"], "tr") == [(0, 2, "%50")]


def test_whisper_digits_turkish_words():
    words = [M.WhisperWord(" yirmi", 0.0, 0.3, 0.9), M.WhisperWord(" beşte", 0.3, 0.7, 0.7),
             M.WhisperWord(" geldi", 0.7, 1.0, 0.9)]
    out = M.WhisperTranscript(" yirmi beşte geldi", "tr", None, -0.2, 0.01, words)
    got = M.whisper_digits(out)
    assert got.text == " 25'te geldi"
    assert [(w.text, w.start, w.end) for w in got.words] == [(" 25'te", 0.0, 0.7), (" geldi", 0.7, 1.0)]
    assert got.words[0].probability == pytest.approx(0.8)
