"""text.orthography: a language's standard letters where models write a legacy look-alike."""

from audioanalizer.text import orthography as O

CEDILLA = "\u015f\u0163\u015e\u0162"  # ş ţ Ş Ţ
COMMA = "\u0219\u021b\u0218\u021a"  # ș ț Ș Ț


def test_romanian_s_and_t_get_the_comma_below():
    assert O.standard_letters(f"a{CEDILLA}b {COMMA}", "ro") == f"a{COMMA}b {COMMA}"
    assert O.standard_letters("\u0219i a\u015fa \u0163ar\u0103", "ro") == "\u0219i a\u0219a \u021bar\u0103"


def test_other_languages_keep_their_letters():
    for lang in ("tr", "az", "en", "", None):  # Turkish and Azerbaijani write the cedilla forms
        assert O.standard_letters(f"ka{CEDILLA}", lang) == f"ka{CEDILLA}"
    assert O.languages() == frozenset({"ro"})
