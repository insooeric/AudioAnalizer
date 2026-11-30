"""text.orthography: a language's standard letters where models write a legacy look-alike or another
script."""

import pytest

from audioanalizer.text import orthography as O

CEDILLA = "\u015f\u0163\u015e\u0162"  # ş ţ Ş Ţ
COMMA = "\u0219\u021b\u0218\u021a"  # ș ț Ș Ț


def test_romanian_s_and_t_get_the_comma_below():
    assert O.standard_letters(f"a{CEDILLA}b {COMMA}", "ro") == f"a{COMMA}b {COMMA}"
    assert O.standard_letters("\u0219i a\u015fa \u0163ar\u0103", "ro") == "\u0219i a\u0219a \u021bar\u0103"


def test_other_languages_keep_their_letters():
    for lang in ("tr", "az", "en", "", None):  # Turkish and Azerbaijani write the cedilla forms
        assert O.standard_letters(f"ka{CEDILLA}", lang) == f"ka{CEDILLA}"
    assert O.languages() == frozenset({"ro", "hi", "mr", "ne", "sa", "bn", "pa", "gu", "or", "ta", "te",
                                       "kn", "ml", "sr"})
    assert O.standard_letters("माना", "en") == "माना"  # माना


def test_another_indic_scripts_letters_become_the_languages_own():
    # FLEURS bn: Whisper wrote the end of a Bengali sentence in Devanagari, and a place name in Kannada
    assert O.standard_letters("একটি শুচক माना ते पारेन।", "bn") == "একটি শুচক মানা তে পারেন।"  # the danda stays
    assert O.standard_letters("ಕೋಕಾಮ ಉಬತ್ತುಕ", "bn") == "কোকাম উবত্তুক"  # two-part vowel sign as one
    assert O.standard_letters("वर्तमान", "bn") == "বর্তমান"  # Bengali writes va as ba
    assert O.standard_letters("आমি তোমাকে", "hi") == "आमि तोमाके"
    assert O.standard_letters("क़िला", "bn") == "ক়িলা"  # a nukta letter in its two parts
    # the language's own letters, Latin and digits stay
    for text, lang in (("বাংলা ভাষা", "bn"), ("தமிழ் 2.4 GHz", "ta"), ("हिंदी text", "hi")):
        assert O.standard_letters(text, lang) == text


def test_tamil_gets_its_nasals_pulli_and_alveolar_na():
    # FLEURS ta: whole phrases in Devanagari and Telugu; Tamil has no voiced or aspirated letters
    assert O.standard_letters("तावरंगल् मनितरकल्", "ta") == "தாவரங்கல் மனிதரகல்"
    assert O.standard_letters("आगुम,", "ta") == "ஆகும்,"  # Hindi drops the final vowel: a pulli
    assert O.standard_letters("ఆలనుర్ అలవలగు", "ta") == "ஆலனுர் அலவலகு"  # Telugu keeps it: none
    assert O.standard_letters("पंजाब संसद", "ta") == "பஞ்ஜாப் ஸம்ஸத்"
    assert O.standard_letters("नमस्ते", "ta") == "நமஸ்தே"  # na at the start stays dental
    assert O.standard_letters("ಅದೆನು ಮೇಹಳ್.", "ta") == "அதெனு மேஹள்."


def test_a_tokens_bytes_tell_another_indic_script_by_its_first_two():
    assert O.foreign_indic_bytes("क".encode(), "bn") and O.foreign_indic_bytes("्".encode(), "bn")
    assert O.foreign_indic_bytes(bytes([0xE0, 0xA4]), "bn")  # a token ending inside a Devanagari letter
    assert O.foreign_indic_bytes(" ক".encode()[:3], "hi")
    assert O.foreign_indic_bytes("క".encode(), "ta")
    for data, lang in (("ক".encode(), "bn"), ("।".encode(), "bn"), ("॥".encode(), "ta"),
                       (bytes([0xE0]), "bn"), (bytes([0xE0, 0xA5]), "bn"),  # perhaps a danda
                       (bytes([0xA4, 0x95]), "bn"),  # the end of a letter whose block came before
                       ("க".encode(), "ta"), ("क".encode(), "hi"), ("क".encode(), "en")):
        assert not O.foreign_indic_bytes(data, lang), (data, lang)


@pytest.mark.parametrize(("small", "right"), [
    ("usaの選手", "USAの選手"), ("fbiとcia", "FBIとCIA"), ("phは7", "pHは7"), ("f1とm16", "F1とM16"),
    ("5gの電波", "5Gの電波"), ("100gの砂糖", "100gの砂糖"), ("g7とsf", "G7とSF"),
    ("テレビcm", "テレビCM"), ("10cmの穴", "10cmの穴"), ("百kmほど", "百kmほど"), ("50 mです", "50 mです"),
    ("1500 wの電力", "1500 Wの電力"), ("90 dbの音", "90 dBの音"), ("dbに入れる", "DBに入れる"),
    ("google検索", "Google検索"), ("iphoneとyoutube", "iPhoneとYouTube"), ("san parksは", "SAN Parksは"),
    ("thank you very muchと", "thank you very muchと"), ("これは日本語です。", "これは日本語です。"), ("", ""),
])
def test_small_latin_letters_of_japanese_text_get_their_capitals(small, right):
    assert O.capitals(small) == right and len(small) == len(right)


@pytest.mark.parametrize(("latin", "cyrillic"), [
    ("Ljudi možda ne očekuju,", "Људи можда не очекују,"), ("DŽEP, Džep i džep", "ЏЕП, Џеп и џеп"),
    ("NJEGOV đak Šćepan", "ЊЕГОВ ђак Шћепан"), ("injekcija nadživeti konjugacija", "инјекција надживети конјугација"),
    ("budžet, hadži i konj", "буџет, хаџи и коњ"), ("У Beogradu je 20 km i 5 kg", "У Београду је 20 km и 5 kg"),
    ("II svetski rat, XX vek", "II светски рат, XX век"), ("I on je rekao", "И он је рекао"),
    ("pH vrednost, vitamin C", "pH вредност, витамин C"), ("Windows i Twitter", "Windows и Twitter"),
    ("pišite na ana@posta.rs ili www.vlada.rs", "пишите на ana@posta.rs или www.vlada.rs"),
    ("Међутим, функционише слично.", "Међутим, функционише слично."), ("", ""),
])
def test_serbian_is_written_in_cyrillic(latin, cyrillic):
    assert O.standard_letters(latin, "sr") == cyrillic
    assert O.standard_letters(latin, "hr") == latin
