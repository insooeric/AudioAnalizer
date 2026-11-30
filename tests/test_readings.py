"""Two readings of the same speech as one (``pipeline.stages.readings``)."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from audioanalizer.pipeline.stages import readings as R
from audioanalizer.pipeline.stages.stt_models import WhisperWord


def _words(text: str, p: float = 0.9, **sure: float) -> list[WhisperWord]:
    """A word a second; `sure`: the probability of single words."""
    return [WhisperWord(" " + w, k, k + 0.5, sure.get(R.word_key(w), p))
            for k, w in enumerate(text.split())]


# The surer reader's words win: the constants of another fit leave the tests as they are
PLAIN = R.Weights(0.0, 1.0, -1.0, -1.0, -1.0)


def _merged(first, second, weights=PLAIN):
    return R.merged(first, second, weights)


def _text(got) -> str:
    return "".join(w.text for w, _ in got).strip()


def test_the_surer_readers_words_stand():
    first = _words("We saw the nuns corner, then left.", corner=0.4, then=0.99)
    got = _merged(first, _words("we saw the nuns coroner than left", coroner=0.95, than=0.6))
    assert _text(got) == "We saw the nuns coroner, then left."  # the first's marks and capitals
    assert [i for _, i in got] == list(range(7))
    assert got[4][0].probability == 0.95 and got[5][0].probability == 0.99
    unsure = _merged(first, _words("we saw the nuns coroner than left", p=0.3))
    assert _text(unsure) == "We saw the nuns corner, then left."
    assert first[4].text == " corner,"  # not changed in place


def test_a_lower_base_needs_more():
    a, b = _words("Das war gut.", gut=0.6), _words("das war wut", wut=0.9)
    assert _text(_merged(a, b)) == "Das war wut."
    assert _text(_merged(a, b, replace(PLAIN, base=-2.0))) == "Das war gut."
    assert R.ENGLISH.base > R.OTHERS.base


@pytest.mark.parametrize(("first", "second"), [
    ("About 34 of them", "About thirty four of them"), ("the bank notes", "the banknotes"),
    ("It's nine-thirty now.", "it's nine thirty now"), ("L’Europe, oui", "l'europe oui")])
def test_figures_and_the_same_letters_stay_the_firsts(first, second):
    assert _text(_merged(_words(first, 0.1), _words(second, 0.999))) == first


def test_many_words_more_or_fewer_are_the_seconds_to_say():
    apart = replace(PLAIN, apart=3, figures=True)
    first = _words("Vi er her, ikke sandt, i dag.", p=0.95)
    short = _words("Vi er i dag.", p=0.3)
    assert _text(_merged(first, short)) == "Vi er her, ikke sandt, i dag."
    assert _text(_merged(first, short, apart)) == "Vi er, i dag."
    assert _text(_merged(short, first, apart)) == "Vi er her, ikke sandt i dag."
    assert _text(_merged(_words("i 1999", p=0.3), _words("i 1998", p=0.9), apart)) == "i 1998"
    assert _text(_merged(_words("i 1999", p=0.3), _words("i 1998", p=0.9))) == "i 1999"


def test_how_many_words_are_the_same():
    a = _words("Vi er her.")
    assert R.alike(a, _words("vi er her")) == 1.0 and R.alike(a, _words("we are here")) == 0.0
    assert R.alike(a, _words("vi er der nu")) == pytest.approx(4 / 7) and R.alike(a, []) == 0.0


def test_a_reading_without_times_gets_the_others():
    by = [WhisperWord(" " + w, s, e, 0.9) for w, s, e in (
        ("det", 1.0, 1.2), ("er", 1.4, 1.5), ("godt", 2.0, 2.4), ("nok", 3.0, 3.3))]

    def times(text, end=5.0):
        words = [WhisperWord(" " + w, 0.0, 0.0, 0.5) for w in text.split()]
        got = R.timed(words, by, end)
        assert [w.text for w in got] == [w.text for w in words] and all(w.probability == 0.5 for w in got)
        for a, b in itertools.pairwise(got):
            assert a.start <= a.end and a.start <= b.start
        return [(round(w.start, 2), round(w.end, 2)) for w in got]

    assert times("Det er godt nok.") == [(1.0, 1.2), (1.4, 1.5), (2.0, 2.4), (3.0, 3.3)]
    assert times("Det var gott nok.") == [(1.0, 1.2), (1.4, 1.5), (2.0, 2.4), (3.0, 3.3)]
    assert times("Det er go dt nok.")[2:4] == [(2.0, 2.2), (2.2, 2.4)]  # shares by letters
    assert times("Det er nok.") == [(1.0, 1.2), (1.4, 1.5), (3.0, 3.3)]
    more = times("Ja det er godt nok nu")
    assert more[0] == (0.86, 1.0) and more[-1] == (3.3, 3.44)  # a guess beside the words around it
    assert times("Ja nej", end=0.1)[-1][1] <= 3.3
    assert R.timed([], by, 5.0) == []
    none = R.timed(_words("ene to"), [], 0.1)
    assert [x for w in none for x in (w.start, w.end)] == pytest.approx([0.0, 0.06, 0.06, 0.1])


def test_words_one_reader_did_not_write():
    first = _words("And I went home.", p=0.8)
    got = _merged(first, _words("and then I went straight home", p=0.8, then=0.97, straight=0.4))
    assert _text(got) == "And then I went home."
    assert [i for _, i in got] == [0, None, 1, 2, 3]
    got = _merged(_words("And so, I went home okay.", p=0.8, so=0.1, okay=0.1),
                  _words("and I went home", p=0.9))
    assert _text(got) == "And, I went home."  # with the marks of what is left out
    assert [i for _, i in got] == [0, 2, 3, 4]


def test_hesitations_the_second_leaves_out_stay():
    first = _words("And uh, I um went Mm-hmm. Ähm so ja.", p=0.1)
    assert _text(_merged(first, _words("and I went", p=0.99))) == "And uh, I um went Mm-hmm. Ähm."
    # and where it wrote another word there
    got = _merged(_words("so um we left uh", p=0.1), _words("so they left now", p=0.99))
    assert _text(got) == "so um they left uh now"
    got = _merged(_words("so um left", p=0.1), _words("so uh left", p=0.99))
    assert _text(got) == "so uh left"  # another hesitation
    heard = _merged(_words("and I went", p=0.9), _words("and uh I went", uh=0.95))
    assert _text(heard) == "and uh I went"


def test_a_sentence_keeps_its_capital():
    # its first word is left out, replaced, or another comes before it
    assert _text(_merged(_words("So, the cat.", so=0.1), _words("the cat"))) == "The cat."
    assert _text(_merged(_words("Yes. A cat.", a=0.1), _words("yes the cat", the=0.95))) == "Yes. The cat."
    assert _text(_merged(_words("Yes. The cat."), _words("yes and the cat", p=0.97))) == "Yes. And the cat."
    assert _text(_merged(_words("Yes. Anna sat."), _words("yes and Anna sat", p=0.97))) == "Yes. And Anna sat."
    # a sentence of the second's only is none; a name's capital is kept
    assert _text(_merged(_words("so the cat sat", cat=0.1), _words("so the. Hat sat", hat=0.95))) == "so the hat sat"
    assert _text(_merged(_words("so an sat", an=0.1), _words("so Ann sat", ann=0.95))) == "so Ann sat"


def test_times_stay_between_the_words_around():
    first = _words("one two four", two=0.1)  # 0-0.5, 1-1.5, 2-2.5
    second = [WhisperWord(" one", 0, 0.5, 0.9), WhisperWord(" too", 0.2, 1.4, 0.95),
              WhisperWord(" much", 1.5, 3.0, 0.95), WhisperWord(" four", 3.0, 3.5, 0.9)]
    got = _merged(first, second)
    assert [(w.text, w.start, w.end) for w, _ in got] == [
        (" one", 0.0, 0.5), (" too", 0.5, 1.4), (" much", 1.5, 2.0), (" four", 2.0, 2.5)]
    assert [i for _, i in got] == [0, 1, 1, 2]


def test_nothing_to_merge():
    assert _merged([], []) == []
    assert _text(_merged([], _words("hello there", p=0.95))) == "Hello there"
    assert _text(_merged([], _words("hello there", p=0.5))) == ""
    assert _text(_merged(_words("Hello there.", p=0.95), [])) == "Hello there."
    assert _merged(_words("Hello there.", p=0.1), []) == []
    assert _text(_merged(_words("Hello there."), [WhisperWord(" ,", 0, 1, 0.9)])) == "Hello there."
