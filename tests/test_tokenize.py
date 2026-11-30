import sys
import types

import pytest

from audioanalizer.config import DATA_DIR
from audioanalizer.text import thai
from audioanalizer.text import tokenize as tok
from audioanalizer.text.lexicons import Lexicons, PhraseMatcher
from audioanalizer.text.tokenize import (
    SCRIPTIO_CONTINUA,
    break_levels,
    ends_with_question_mark,
    ends_with_terminal,
    has_terminal_punct,
    ja_reading,
    norm_lang,
    normalize,
    script_of,
    segmenter_available,
    sentence_ends,
    sentences,
    strip_punct,
    tokenize,
    tokenize_tagged,
)

# ---------------------------------------------------------------- fake segmenters


@pytest.fixture
def fresh_segmenters():
    """Forget cached segmenters before and after a test that fakes their packages."""
    tok._tagger.cache_clear()
    tok._unidic_tagger.cache_clear()
    thai.segmenter.cache_clear()
    yield
    tok._tagger.cache_clear()
    tok._unidic_tagger.cache_clear()
    thai.segmenter.cache_clear()


class _UnidicFeature:
    def __init__(self, pos: str, pron: str | None):
        self.pos1, self.pos2, self.pos3, self.pos4 = (pos.split("-") + ["*"] * 4)[:4]
        self.pron = self.kana = pron or "*"


class _UnidicNode:
    def __init__(self, surface: str, pos: str, pron: str | None = None):
        self.surface = surface
        self.feature = _UnidicFeature(pos, pron)


# What fugashi + UniDic return for the test sentences.
_UNIDIC = {
    "えーと、その時は": [
        ("えーと", "感動詞-フィラー", "エート"),
        ("、", "補助記号-読点", None),
        ("その", "連体詞", "ソノ"),
        ("時", "名詞-普通名詞-副詞可能", "トキ"),
        ("は", "助詞-係助詞", "ワ"),
    ],
    "東京でPython": [
        ("東京", "名詞-固有名詞-地名-一般", "トーキョー"),
        ("で", "助詞-格助詞", "デ"),
        ("Python", "名詞-普通名詞-一般", None),
    ],
}


@pytest.fixture
def fake_fugashi(monkeypatch, fresh_segmenters):
    module = types.ModuleType("fugashi")

    class Tagger:
        def __call__(self, text):
            return [_UnidicNode(*node) for node in _UNIDIC[text]]

    module.Tagger = Tagger
    monkeypatch.setitem(sys.modules, "fugashi", module)


@pytest.fixture
def fake_jieba(monkeypatch, fresh_segmenters):
    jieba = types.ModuleType("jieba")
    posseg = types.ModuleType("jieba.posseg")
    tagged = {"这个问题很重要": [("这个", "r"), ("问题", "n"), ("很", "d"), ("重要", "a")]}

    class Pair:
        def __init__(self, word, flag):
            self.word, self.flag = word, flag

    posseg.cut = lambda text: [Pair(w, f) for w, f in tagged[text]]
    jieba.setLogLevel = lambda level: None
    jieba.posseg = posseg
    monkeypatch.setitem(sys.modules, "jieba", jieba)
    monkeypatch.setitem(sys.modules, "jieba.posseg", posseg)


# ---------------------------------------------------------------- Korean


def test_korean_eojeol_tokens_strip_punctuation():
    assert tokenize("음 어 그 그 사람이 했나요?", "ko") == ["음", "어", "그", "그", "사람이", "했나요"]
    assert tokenize("  네,  맞아요.  ", "ko") == ["네", "맞아요"]


# ---------------------------------------------------------------- spaced scripts


def test_english_tokens_keep_apostrophes():
    assert tokenize("Don't do that, uh-huh!", "en") == ["Don't", "do", "that", "uh-huh"]


def test_combining_marks_stay_inside_words():
    # \w alone excludes vowel signs / virama / harakat and cut these into fragments
    assert tokenize("मैं आपको बताना चाहता हूँ", "hi") == ["मैं", "आपको", "बताना", "चाहता", "हूँ"]
    assert tokenize("नमस्ते दोस्तों", "hi") == ["नमस्ते", "दोस्तों"]
    assert tokenize("محمّد", "ar") == ["محمّد"]
    assert tokenize("வணக்கம் நண்பர்களே", "ta") == ["வணக்கம்", "நண்பர்களே"]
    assert tokenize("می\u200cخواهم بروم", "fa") == ["می\u200cخواهم", "بروم"]  # ZWNJ inside
    assert strip_punct("हूँ।") == "हूँ"


def test_text_is_nfc_normalised_first():
    assert tokenize("cafe\u0301 Ma\u0308dchen", "de") == ["café", "Mädchen"]


def test_numbers_and_initialisms_stay_one_token():
    assert tokenize("The margin was 12.5 percent on 1,000 units.", "en") == [
        "The", "margin", "was", "12.5", "percent", "on", "1,000", "units",
    ]
    assert tokenize("U.S. sales, e.g. in Q1", "en") == ["U.S.", "sales", "e.g.", "in", "Q1"]
    assert tokenize("Visit ibm.com", "en") == ["Visit", "ibm", "com"]


# ---------------------------------------------------------------- no-space scripts


def test_cjk_char_fallback_without_segmenter():
    toks = tokenize("我喜欢Python。", "zh", use_segmenter=False)
    assert toks == ["我", "喜", "欢", "Python"]
    toks = tokenize("今日はPythonを書きます", "ja", use_segmenter=False)
    assert "Python" in toks
    assert all(len(t) == 1 for t in toks if t != "Python")


def test_scripts_without_spaces_fall_back_to_graphemes():
    assert {"yue", "lo", "my", "km"} <= SCRIPTIO_CONTINUA
    # Cantonese was one token for the whole clause
    assert tokenize("你今日食咗飯未呀我哋一齊去", "yue") == list("你今日食咗飯未呀我哋一齊去")
    assert not segmenter_available("yue")
    # Thai / Burmese / Khmer: vowel signs and viramas stay with their consonant
    thai = tokenize("สวัสดี ปี2024", "th", use_segmenter=False)
    assert thai == ["ส", "วั", "ส", "ดี", "ปี", "2024"]
    assert tokenize("မင်္ဂလာပါ", "my") == ["မ", "င်္", "ဂ", "လာ", "ပါ"]
    assert tokenize("ជំរាបសួរ", "km") == ["ជំ", "រា", "ប", "សួ", "រ"]
    assert tokenize("ທຳ", "lo") == ["ທຳ"]  # sara am belongs to the syllable


# ---------------------------------------------------------------- segmenters (faked)


def test_tokenize_tagged_gives_unidic_pos(fake_fugashi):
    assert segmenter_available("ja")
    assert tokenize_tagged("えーと、その時は", "ja") == [
        ("えーと", "感動詞-フィラー"),
        ("その", "連体詞"),
        ("時", "名詞-普通名詞-副詞可能"),
        ("は", "助詞-係助詞"),
    ]
    assert tokenize("えーと、その時は", "ja") == ["えーと", "その", "時", "は"]


def test_ja_reading_from_unidic(fake_fugashi):
    assert ja_reading("東京でPython") == "トーキョーデPython"  # no pron: surface kept


def test_tokenize_tagged_gives_jieba_flags(fake_jieba):
    assert segmenter_available("zh")
    assert tokenize_tagged("这个问题很重要", "zh") == [
        ("这个", "r"), ("问题", "n"), ("很", "d"), ("重要", "a"),
    ]
    assert tokenize("这个问题很重要", "zh") == ["这个", "问题", "很", "重要"]


def test_missing_dictionary_falls_back(monkeypatch, fresh_segmenters):
    module = types.ModuleType("fugashi")

    def no_dictionary():
        raise RuntimeError("Failed initializing MeCab")

    module.Tagger = no_dictionary
    monkeypatch.setitem(sys.modules, "fugashi", module)
    assert not segmenter_available("ja")
    assert ja_reading("東京") is None
    assert tokenize_tagged("東京", "ja") == [("東", None), ("京", None)]


THAI_WORDS = {"สวัสดี", "ครับ", "ภาษา", "ไทย", "ภาษาไทย", "ง่าย", "มาก", "เกาะ"}


def test_thai_clusters_keep_vowels_and_marks_with_their_consonant():
    assert thai.cluster_boundaries("เกาะ") == [0, 4]  # leading vowel + consonant + aa + a
    assert thai.cluster_boundaries("สวัสดี") == [0, 1, 3, 4, 6]  # ส | วั | ส | ดี
    assert thai.cluster_boundaries("") == [0]


def test_thai_maximal_matching_merges_unknown_clusters():
    seg = thai.ThaiSegmenter(THAI_WORDS)
    assert seg("สวัสดีครับ") == ["สวัสดี", "ครับ"]
    assert seg("ภาษาไทยง่ายมาก") == ["ภาษาไทย", "ง่าย", "มาก"]  # fewest words wins
    assert seg("สวัสดีสมชายครับ") == ["สวัสดี", "สมชาย", "ครับ"]  # an unknown name stays whole
    assert seg("ภาษาไทย Python 3.12") == ["ภาษาไทย", "Python", "3.12"]


def test_thai_segmenter_uses_the_downloaded_word_list(monkeypatch, tmp_path, fresh_segmenters):
    monkeypatch.setenv("AUDIOANALIZER_MODELS_DIR", str(tmp_path))
    assert not segmenter_available("th")  # no word list yet: per-grapheme fallback
    assert tokenize("สวัสดี", "th") == ["ส", "วั", "ส", "ดี"]
    path = thai.words_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("# header\n" + "\n".join(sorted(THAI_WORDS)) + "\n", encoding="utf-8")
    tok._tagger.cache_clear()
    thai.segmenter.cache_clear()
    assert segmenter_available("th")
    assert tokenize("สวัสดี ครับ", "th") == ["สวัสดี", "ครับ"]
    assert tokenize_tagged("สวัสดีครับ", "th") == [("สวัสดี", None), ("ครับ", None)]


def test_tokenize_tagged_without_segmenter_has_no_pos(fresh_segmenters):
    assert tokenize_tagged("Um, you know", "en") == [("Um", None), ("you", None), ("know", None)]


# ---------------------------------------------------------------- sentences


def test_sentences_and_terminal():
    s = sentences("Hello there. How are you? Fine!\nok\n그래요。")
    assert s == ["Hello there.", "How are you?", "Fine!", "ok", "그래요。"]
    assert ends_with_terminal("How are you?")
    assert not ends_with_terminal("ok")


def test_terminal_marks_of_other_scripts():
    assert sentences("मैं ठीक हूँ। आप कैसे हैं?") == ["मैं ठीक हूँ।", "आप कैसे हैं?"]
    assert ends_with_terminal("मैं ठीक हूँ।") and ends_with_terminal("हम चलें॥")
    assert ends_with_terminal("هل أنت بخير؟") and has_terminal_punct("هل أنت بخير؟")
    assert ends_with_terminal("میں ٹھیک ہوں۔")
    assert sentences("Τι κάνεις; Καλά.", lang="el") == ["Τι κάνεις;", "Καλά."]
    assert ends_with_terminal("Τι κάνεις;", lang="el")
    assert not ends_with_terminal("first; then", lang="en")


def test_period_rules():
    assert sentences("The margin was 12.5 percent last quarter.") == [
        "The margin was 12.5 percent last quarter."
    ]
    assert sentences("U.S. sales grew in Q1. Then J. K. Rowling met Dr. Smith. Done.") == [
        "U.S. sales grew in Q1.", "Then J. K. Rowling met Dr. Smith.", "Done.",
    ]
    assert sentences("We bought apples, etc. and more. Visit ibm.com today.") == [
        "We bought apples, etc. and more.", "Visit ibm.com today.",
    ]
    assert sentences("他走了.我们走吧。好！") == ["他走了.", "我们走吧。", "好！"]


def test_final_ellipsis_marks_incomplete_sentence():
    assert not ends_with_terminal("I was going to...")
    assert not ends_with_terminal("I was going to…")
    assert ends_with_terminal("What...?")
    assert ends_with_terminal("(Yes.)")
    assert sentences("I was going to... Anyway, we should go. So... I think so.") == [
        "I was going to...", "Anyway, we should go.", "So... I think so.",
    ]


def test_sentence_ends_on_token_surfaces():
    surfaces = ["The", "margin", "was", "12.5", "percent.", "Dr.", "Smith", "met", "J.",
                "K.", "Rowling", "in", "the", "U.S.", "today.", "I", "was", "going", "to...",
                "Anyway,", "we", "go", "e.g.", "now", "or", "so..."]
    ends = sentence_ends(surfaces)
    assert [s for s, e in zip(surfaces, ends, strict=True) if e] == [
        "percent.", "today.", "to...", "so...",
    ]
    assert sentence_ends(["मैं", "ठीक", "हूँ।", "आप", "कैसे", "हैं?"]) == [
        False, False, True, False, False, True,
    ]
    assert sentence_ends(["Τι", "κάνεις;", "Καλά."], lang="el") == [False, True, True]
    assert not ends_with_terminal("so...")  # the run's last sentence is unfinished


def test_break_levels_rank_sentence_ends_over_clause_ends():
    surfaces = ["Dr.", "Smith,", "said", "\"hi.\"", "Then", "we", "left;", "目前、", "好"]
    assert break_levels(surfaces) == [0, 1, 0, 2, 0, 0, 1, 1, 0]


def test_has_terminal_punct_ignores_decimal_points():
    assert not has_terminal_punct("the margin was 12.5 percent")
    assert has_terminal_punct("the margin was 12.5 percent.")
    assert has_terminal_punct("well…")


def test_ends_with_question_mark():
    assert ends_with_question_mark("Really?”")
    assert ends_with_question_mark("هل أنت بخير؟")
    assert ends_with_question_mark("你好吗？")
    assert ends_with_question_mark("Τι κάνεις;", lang="el")
    assert not ends_with_question_mark("Τι κάνεις;")
    assert not ends_with_question_mark("Fine.")


# ---------------------------------------------------------------- misc


def test_norm_lang_maps_region_case_and_legacy_codes():
    assert norm_lang("zh-CN") == "zh" and norm_lang("EN") == "en" and norm_lang(None) == "und"
    legacy = ("iw", "jw", "in", "ji", "iw-IL")
    assert [norm_lang(c) for c in legacy] == ["he", "jv", "id", "yi", "he"]


def test_normalize_keeps_sharp_s():
    assert normalize("Maße") != normalize("Masse")
    assert normalize("Straße") == "straße"
    assert normalize("ＩＢＭ") == "ibm"


def test_script_detection():
    assert script_of("사람") == "Hangul"
    assert script_of("きょう") == "Kana"
    assert script_of("東京") == "Han"
    assert script_of("々") == "Han"
    assert script_of("hello") == "Latin"
    assert script_of("привет") == "Cyrillic"
    assert script_of("مرحبا") == "Arabic"
    assert script_of("नमस्ते") == "Devanagari"
    assert script_of("สวัสดี") == "Thai"
    assert script_of("123") == "other"


def test_phrase_matcher_longest_first():
    m = PhraseMatcher(["um", "you know", "know"], "en")
    toks = [normalize(t) for t in tokenize("Um you know I know", "en")]
    hits = m.matches(toks)
    assert [h[2] for h in hits] == ["um", "you know", "know"]


def test_question_markers_lexicon():
    lex = Lexicons(DATA_DIR)
    assert lex.is_question("그거 했나요?", "ko")
    assert lex.is_question("그거 했나요", "ko")  # particle, no '?'
    assert not lex.is_question("그거 했어요.", "ko")
    assert lex.is_question("Did you finish the report", "en")
    assert not lex.is_question("I finished the report.", "en")
    assert lex.fillers("xx") == [] and not lex.has_lexicon("xx")
