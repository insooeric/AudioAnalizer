"""What NVIDIA's Kazakh model wrote for "т?б".

In the sentences stt_kk_ru_fastconformer_hybrid_large was trained on, the abbreviation "т.б." was written
out (тағы басқа, "and others"), the full stop as any character at all: the letters т and б with one
between them, a space too, are "тағы басқа" to it. It writes "тағы басқаылады" for табылады ("is found",
in every third sentence of FLEURS), "штағы басқа" for штаб, "минутағы басқаойы" for "минут бойы"; 29 times
in a hundred utterances, a fifth of its errors. No Kazakh word is "басқа" with a vowel after it, so what
was said is read back from what stands around."""

from __future__ import annotations

import re

_WRITTEN, _AFTER = "тағы", "басқа"
_VOWELS = "аәеиоөуұүыі"
# the word begins with т: what its second letter is, by what follows the б (first that fits; else таб)
_BEGINS = ((r"ет", "ти"), (r"еркул", "ту"), (r"ек", "тү"), (r"е", "тө"), (r"і", "тү"),
           (r"ы(н|ның|на|нан|нда\w*|мен|ңыз\w*|мыз\w*)?$", "то"))
# ... and words with т?б inside: what stands before and after it, and the letter between
_INSIDE = ((r"^ш\|", "а"), (rf"кі\|[{_VOWELS}]", "а"), (rf"мек\|[{_VOWELS}]", "е"), (rf"тәр\|[{_VOWELS}]", "і"),
           (r"ав\|ус", "о"), (r"ақ\|е", "ө"), (r"(сен|ок)\|р", "я"))


def said(first: str, second: str) -> str | None:
    """What was said where the model wrote `first` and `second` (one word, or two with a space between
    them), None where it was these."""
    if not first.endswith(_WRITTEN) or not second.startswith(_AFTER):
        return None
    x, y = first.removesuffix(_WRITTEN), second.removeprefix(_AFTER)
    for around, letter in _INSIDE:
        if re.search(around, f"{x}|{y}"):
            return f"{x}т{letter}б{y}"
    if not y or y[0] not in _VOWELS:
        return None
    if x:
        return f"{x}т б{y}"
    return next((two for rest, two in _BEGINS if re.match(rest, y)), "та") + "б" + y
