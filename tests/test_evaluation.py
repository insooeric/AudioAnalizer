import itertools
import math
import random

import pytest

from audioanalizer.evaluation import (
    Errors,
    align,
    basic_normalize,
    bootstrap_rate_ci,
    cp_word_errors,
    diarization_errors,
    merge_word_segments,
    paired_rate_difference_ci,
    scoring_units,
    word_errors,
)


def _levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def test_word_errors_counts_each_kind():
    e = word_errors(["one", "two", "three", "four", "five", "six"], ["one", "ten", "three", "five", "six", "seven"])
    assert (e.ref, e.sub, e.dele, e.ins) == (6, 1, 1, 1)
    assert e.rate == pytest.approx(3 / 6)


def test_word_errors_empty_sides():
    assert word_errors([], []) == Errors(0)
    assert word_errors(["a", "b"], []) == Errors(2, dele=2)
    assert word_errors([], ["a"]).rate == math.inf


@pytest.mark.parametrize("seed", range(30))
def test_alignment_total_is_the_edit_distance(seed):
    rnd = random.Random(seed)
    a = [rnd.choice("abcd") for _ in range(rnd.randint(0, 25))]
    b = [rnd.choice("abcd") for _ in range(rnd.randint(0, 25))]
    ops = align(a, b)
    assert sum(op != "ok" for op, _, _ in ops) == _levenshtein(a, b)
    # the alignment walks both sequences in order, every unit once
    assert [i for _, i, _ in ops if i >= 0] == list(range(len(a)))
    assert [j for _, _, j in ops if j >= 0] == list(range(len(b)))
    assert word_errors(a, b).total == _levenshtein(a, b)


def test_errors_add_up_and_rate_is_the_corpus_rate():
    total = Errors.sum([word_errors(["a", "b"], ["a"]), word_errors(["c", "d", "e"], ["c", "x", "e", "f"])])
    assert total == Errors(5, sub=1, dele=1, ins=1)
    assert total.rate == pytest.approx(3 / 5)


def test_cp_word_errors_finds_the_speaker_mapping():
    ref = {"A": ["hello", "there"], "B": ["good", "morning", "to", "you"]}
    hyp = {"s1": ["good", "morning", "to", "you"], "s0": ["hello", "their"], "s2": ["um"]}
    errors, mapping = cp_word_errors(ref, hyp)
    assert mapping == {"s1": "B", "s0": "A"}
    assert errors == Errors(6, sub=1, ins=1)


def test_diarization_errors_split_into_miss_false_alarm_and_confusion():
    ref = [(0.0, 10.0, "A"), (10.0, 20.0, "B"), (15.0, 20.0, "A")]  # 5 s overlap
    hyp = [(0.0, 10.0, "x"), (10.0, 18.0, "y"), (20.0, 22.0, "y")]
    d = diarization_errors(ref, hyp)
    assert d.total == pytest.approx(25.0)
    assert d.mapping == {"x": "A", "y": "B"}
    # missed: the overlapped A (5 s, its second voice) and B's last 2 s
    assert d.miss == pytest.approx(7.0)
    assert d.false_alarm == pytest.approx(2.0)
    assert d.confusion == pytest.approx(0.0)
    assert d.der == pytest.approx(9.0 / 25.0)


def test_diarization_collar_skips_reference_boundaries():
    ref = [(0.0, 10.0, "A")]
    hyp = [(0.2, 10.0, "x")]
    assert diarization_errors(ref, hyp).miss == pytest.approx(0.2)
    assert diarization_errors(ref, hyp, collar=0.25).miss == pytest.approx(0.0)


def test_diarization_confusion_when_speakers_swap():
    ref = [(0.0, 4.0, "A"), (4.0, 6.0, "B")]
    hyp = [(0.0, 6.0, "x")]
    d = diarization_errors(ref, hyp)
    assert d.confusion == pytest.approx(2.0)
    assert d.miss == pytest.approx(0.0)


def test_merge_word_segments_joins_close_words_per_speaker():
    words = [(0.0, 0.3, "A"), (0.4, 0.8, "A"), (1.5, 1.9, "A"), (0.5, 0.9, "B")]
    assert merge_word_segments(words) == [(0.0, 0.8, "A"), (0.5, 0.9, "B"), (1.5, 1.9, "A")]


def test_bootstrap_interval_brackets_the_rate_and_is_reproducible():
    items = [Errors(10, sub=k % 4) for k in range(200)]
    rate = Errors.sum(items).rate
    lo, hi = bootstrap_rate_ci(items, seed=3)
    assert lo <= rate <= hi
    assert (lo, hi) == bootstrap_rate_ci(items, seed=3)
    assert all(math.isnan(x) for x in bootstrap_rate_ci([]))


def test_basic_normalize_drops_punctuation_and_brackets_keeps_letters():
    assert basic_normalize("Hola, ¿qué tal? [risas] (ruido) Él—sí!") == "hola qué tal él sí"
    assert basic_normalize("ＡＢＣ　ｄｅｆ") == "abc def"


def test_basic_normalize_takes_every_apostrophe_for_a_mark():
    assert {basic_normalize(f"O{c}zbek") for c in "'\u2018\u2019\u02bb\u02bc`"} == {"o zbek"}


def test_basic_normalize_keeps_combining_marks_in_the_word():
    # x + combining tilde has no precomposed form: the mark stays on its letter, one word
    assert basic_normalize("ax\u0303a") == "ax\u0303a"
    assert basic_normalize("தமிழ் நாடு") == "தமிழ் நாடு"


@pytest.mark.parametrize(
    ("text", "lang", "units"),
    [
        ("今日は、晴れ。", "ja", list("今日は晴れ")),
        ("안녕 하세요!", "ko", list("안녕하세요")),
        ("Bonjour, le monde !", "fr", ["bonjour", "le", "monde"]),
        ("Hello, World.", "en", ["hello", "world"]),
        # vowel signs and viramas are combining marks: they stay in their word
        ("பகைவனுடைய இயல்புகள் யாவை?", "ta", ["பகைவனுடைய", "இயல்புகள்", "யாவை"]),
        ("हिन्दी भाषा।", "hi", ["हिन्दी", "भाषा"]),
        ("ภาษาไทย", "th", list("ภาษาไทย")),
        ("e\u0301te\u0301", "fr", ["\u00e9t\u00e9"]),  # decomposed accents: NFKC composes them
        # Arabic-script vowel marks are optional: FLEURS Urdu "بچّے" (shadda),
        # "جِن" (kasra) are scored as the bare words models write
        ("\u0628\u0686\u0651\u06d2 \u062c\u0650\u0646", "ur", ["\u0628\u0686\u06d2", "\u062c\u0646"]),
        ("\u0643\u064e\u062a\u064e\u0628\u064e", "ar", ["\u0643\u062a\u0628"]),
        # hamza above stays: NFKC joins heh goal and hamza above into one letter (U+06C2)
        ("\u06c1\u0654", "ur", ["\u06c2"]),
    ],
)
def test_scoring_units_by_language(text, lang, units):
    assert scoring_units(text, lang) == units


def test_scoring_units_uses_the_given_english_normalizer():
    assert scoring_units("Mr. Smith", "en-US", english=lambda t: "mister smith") == ["mister", "smith"]


def test_alignment_of_long_streams_stays_exact():
    rnd = random.Random(7)
    a = [rnd.choice("abcdefgh") for _ in range(1500)]
    b = list(itertools.chain.from_iterable([x] if rnd.random() > 0.1 else [] for x in a))
    e = word_errors(a, b)
    assert e.dele == len(a) - len(b) and e.sub == 0 and e.ins == 0


def test_paired_difference_interval_is_tighter_than_the_rates_and_signed():
    a = [Errors(10, sub=k % 3) for k in range(300)]
    b = [Errors(10, sub=max(0, k % 3 - 1)) for k in range(300)]  # one error fewer where a had any
    diff, lo, hi = paired_rate_difference_ci(a, b, seed=1)
    assert diff == pytest.approx(Errors.sum(b).rate - Errors.sum(a).rate)
    assert lo <= diff <= hi < 0
    lo_a, hi_a = bootstrap_rate_ci(a, seed=1)
    assert hi - lo < hi_a - lo_a
    with pytest.raises(ValueError):
        paired_rate_difference_ci(a, b[:-1])
