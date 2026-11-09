import pytest

from audioanalizer.text import syllables
from audioanalizer.text.syllables import (
    JA_MORAE_PER_KANJI_ESTIMATE,
    count_syllables,
    has_text_counter,
    syllable_count_note,
)
from audioanalizer.text.tokenize import tokenize


@pytest.fixture
def no_ja_reader(monkeypatch):
    """Japanese counting without fugashi + UniDic (the state of this machine)."""
    monkeypatch.setattr(syllables, "ja_reading", lambda text: None)
    monkeypatch.setattr(syllables, "ja_reader_available", lambda: False)


# ---------------------------------------------------------------- Korean


def test_hangul_syllable_blocks():
    assert count_syllables("사람이", "ko") == 3
    assert count_syllables("했나요", "ko") == 3
    assert count_syllables("음", "ko") == 1
    assert count_syllables("ㅋㅋ", "ko") is None  # jamo only, no precomposed block


# ---------------------------------------------------------------- tokens without letters


def test_numerals_and_symbols_are_not_countable():
    # a numeral's spoken length depends on how it is read: never count it as 0 syllables
    for tok in ("35", "2024", "12.5", "%", "35%", "-", "Q1"):
        assert count_syllables(tok, "en") is None, tok
    assert count_syllables("2024년에", "ko") is None  # was 2: "이천이십사년에" is 7
    assert count_syllables("ㅋㅋ네", "ko") is None  # jamo: no counter for that part
    assert count_syllables("привет", "en") is None


def test_latin_words_in_cjk_text_use_english_rules():
    assert count_syllables("meeting", "ko") == 2
    assert count_syllables("iPhone을", "ko") == 3  # i-phone + 을 (was None)
    assert count_syllables("Python", "ja") == 2
    assert count_syllables("meeting", "zh") == 2
    assert count_syllables("NASA", "ko") == 2  # read as a word
    assert count_syllables("API", "zh") == 3  # English letter names
    assert count_syllables("API", "ko") == 5  # 에이피아이: Korean letter names
    assert count_syllables("U.S.", "yue") == 2


def test_rate_input_for_number_heavy_sentence():
    toks = tokenize("We hit 35% growth in 2024 at IBM", "en")
    counts = [count_syllables(t, "en") for t in toks]
    assert counts == [1, 1, None, 1, 1, None, 1, 3]  # IBM by letter name (was 1)


# ---------------------------------------------------------------- acronyms


def test_acronyms_count_letter_names():
    assert count_syllables("IBM", "en") == 3
    assert count_syllables("KPIs", "en") == 3
    assert count_syllables("IBM's", "en") == 3
    assert count_syllables("WWW", "en") == 9  # double-u
    assert count_syllables("OK", "en") == 2
    assert count_syllables("U.S.", "en") == 2
    assert count_syllables("e.g.", "en") == 2
    assert count_syllables("NASA", "en") == 2  # read as a word
    assert count_syllables("COVID", "en") == 2
    assert count_syllables("I", "en") == 1 and count_syllables("A", "en") == 1
    assert count_syllables("IBM", "es") == 4  # i-be-e-me
    assert count_syllables("IBM", "ko") == 4  # 아이비엠
    assert count_syllables("AI가", "ko") == 5  # 에이아이가
    assert count_syllables("AI", "ja") == 4  # エーアイ
    assert count_syllables("IBM", "ru") is None


# ---------------------------------------------------------------- English


def test_english_syllables_incl_silent_e():
    assert count_syllables("make", "en") == 1
    assert count_syllables("there", "en") == 1
    assert count_syllables("table", "en") == 2
    assert count_syllables("whale", "en") == 1
    assert count_syllables("beautiful", "en") == 3
    assert count_syllables("syllable", "en") == 3
    assert count_syllables("walked", "en") == 1
    assert count_syllables("wanted", "en") == 2
    assert count_syllables("takes", "en") == 1
    assert count_syllables("boxes", "en") == 2
    assert count_syllables("the", "en") == 1


def test_english_vowel_ing_and_hiatus():
    two = ["going", "doing", "being", "seeing", "saying", "trying", "playing", "buying",
           "client", "create", "react", "quiet", "science", "maybe", "timeline", "any", "ago"]
    three = ["idea", "area", "video", "media", "period", "theory", "actual", "previous",
             "studying", "easier", "audience"]
    for w in two:
        assert count_syllables(w, "en") == 2, w
    for w in three:
        assert count_syllables(w, "en") == 3, w
    assert count_syllables("society", "en") == 4
    assert count_syllables("actually", "en") == 4
    assert count_syllables("appreciate", "en") == 4
    # palatalised i stays one syllable
    for w, n in [("nation", 2), ("special", 2), ("million", 2), ("patient", 2), ("Asia", 2)]:
        assert count_syllables(w, "en") == n, w


def test_english_silent_e_before_suffix_and_syllabic_consonants():
    for w, n in [("statement", 2), ("management", 3), ("lately", 2), ("useful", 2),
                 ("something", 2), ("sometimes", 2), ("homework", 2), ("therefore", 2),
                 ("tables", 2), ("handled", 2), ("called", 1), ("hundred", 2),
                 ("element", 3), ("people", 2), ("every", 2), ("everything", 3)]:
        assert count_syllables(w, "en") == n, w


def test_english_passage_matches_dictionary_count():
    passage = (
        "So I was going to say that we're doing really well on the project, but the client "
        "is being a bit difficult about the timeline. I think the idea was to create a video "
        "for the area managers, and maybe we can have it ready by Friday. Honestly I'm not "
        "sure what they're expecting, so we should probably ask them before we start working "
        "on anything else."
    )
    total = sum(count_syllables(t, "en") or 0 for t in tokenize(passage, "en"))
    assert abs(total - 99) <= 2  # CMUdict-style count 99; the old rules gave 94


def test_contractions_and_elisions():
    for w, lang, n in [
        ("don't", "en", 1), ("it's", "en", 1), ("I'm", "en", 1), ("can't", "en", 1),
        ("you're", "en", 1), ("we're", "en", 1), ("didn't", "en", 2), ("haven't", "en", 2),
        ("it'll", "en", 2), ("could've", "en", 2), ("boss's", "en", 2), ("o'clock", "en", 2),
        ("don’t", "en", 1),
        ("c'est", "fr", 1), ("j'ai", "fr", 1), ("l'homme", "fr", 1), ("d'accord", "fr", 2),
        ("jusqu'à", "fr", 2), ("aujourd'hui", "fr", 3),
        ("l'uomo", "it", 2), ("c'è", "it", 1), ("dell'anno", "it", 3),
        ("gibt's", "de", 1),
    ]:
        assert count_syllables(w, lang) == n, w


# ---------------------------------------------------------------- Japanese / Chinese


def test_japanese_kana_mora():
    assert count_syllables("きょう", "ja") == 2  # small ょ is not a mora
    assert count_syllables("がっこう", "ja") == 4  # sokuon counts
    assert count_syllables("トーキョー", "ja") == 4  # long vowel mark counts, small ョ does not
    assert count_syllables("ﾄｰｷｮｰ", "ja") == 4  # half-width kana


def test_japanese_kanji_estimated_without_reader(no_ja_reader):
    per = JA_MORAE_PER_KANJI_ESTIMATE
    assert count_syllables("東京", "ja") == 2 * per  # was 2 (one per kanji); to-u-kyo-u is 4
    assert count_syllables("人々", "ja") == 2 * per  # 々 repeats the kanji (was 1)
    sentence = "来週の月曜日に新しいプロジェクトの説明会を開催します"
    assert sum(count_syllables(t, "ja") or 0 for t in tokenize(sentence, "ja")) == 36
    note = syllable_count_note("ja")
    assert note is not None and "estimated" in note
    assert syllable_count_note("en") is None


def test_japanese_morae_from_unidic_reading(monkeypatch):
    readings = {"東京": "トーキョー", "会議": "カイギ", "今日": "キョー", "人々": "ヒトビト"}
    monkeypatch.setattr(syllables, "ja_reading", readings.get)
    assert count_syllables("東京", "ja") == 4
    assert count_syllables("会議", "ja") == 3
    assert count_syllables("今日", "ja") == 2
    assert count_syllables("人々", "ja") == 4


def test_han_is_one_syllable_outside_japanese():
    assert count_syllables("東京", "zh") == 2
    assert has_text_counter("yue")
    assert count_syllables("食咗", "yue") == 2


def test_no_rule_scripts_return_none():
    assert count_syllables("привет", "ru") is None
    assert count_syllables("مرحبا", "ar") is None
    assert count_syllables("hello", "nl") is None  # Latin but no per-language rule
    assert has_text_counter("ko") and has_text_counter("en") and not has_text_counter("ru")


# ---------------------------------------------------------------- romance / german


def test_romance_and_german_syllables():
    assert count_syllables("poeta", "es") == 3  # hiatus o-e
    assert count_syllables("ciudad", "es") == 2  # diphthong iu
    assert count_syllables("país", "es") == 2  # accented weak vowel -> hiatus
    assert count_syllables("Familie", "de") == 3
    assert count_syllables("parle", "fr") == 1  # final silent e
    assert count_syllables("musique", "fr") == 2


def test_french_ent_is_silent_only_for_plural_verbs():
    for w, n in [("comment", 2), ("moment", 2), ("vraiment", 2), ("exactement", 4),
                 ("souvent", 2), ("client", 2), ("différent", 3),
                 ("parlent", 1), ("disent", 1), ("aiment", 1), ("oublient", 2)]:
        assert count_syllables(w, "fr") == n, w


def test_portuguese_nasal_diphthongs_and_hiatus():
    for w, n in [("não", 1), ("mãe", 1), ("então", 2), ("informação", 4), ("põe", 1),
                 ("dia", 2), ("rio", 2), ("ideia", 3), ("praia", 2), ("qual", 1)]:
        assert count_syllables(w, "pt") == n, w


def test_spanish_y_before_vowel_is_a_consonant():
    for w, n in [("ayer", 2), ("vaya", 2), ("oye", 2), ("yo", 1), ("muy", 1), ("hoy", 1),
                 ("dio", 1), ("fue", 1)]:
        assert count_syllables(w, "es") == n, w


def test_italian_short_hiatus_words():
    for w, n in [("mio", 2), ("via", 2), ("suo", 2), ("due", 2), ("più", 1), ("già", 1),
                 ("qua", 1), ("poi", 1), ("gioia", 2)]:
        assert count_syllables(w, "it") == n, w
