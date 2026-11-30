"""Spelled numbers as digits in Arabic, Armenian, Belarusian, Georgian, Kazakh and Uzbek
(``numbers.large_groups``).

NVIDIA's FastConformer models of these languages write every number as words; newspapers and FLEURS's
references write digits (53 to 78 of 400 sentences a language hold figures, the models' text none). Read
as they are said, each language by a small grammar of its own:

- Armenian, Georgian, Kazakh, Uzbek: numbers below a hundred, hundreds and thousands one after the other, as one
  word or several (հազար ինը հարյուր քառասուն, ათას ცხრაას ორმოცი, bir ming toʻqqiz yuz qirq -> 1940);
  Georgian counts by twenties in one word (ოთხმოცდაცხრა -> 89). An ending goes after the digits (-ին,
  -ზე); Uzbek ordinals and the word after them make one ("yetmish oltinchi yilgacha" -> "76-yilgacha"),
  Armenian and Georgian ones are written 11-րդ, მე-11; Kazakh ones are digits before a year and a month
  ("екі мың он бірінші жылдың" -> "2011 жылдың"), and 21-ғасыр; its cases follow a hyphen (150-ден);
- Belarusian: the same in every case; an ordinal at the end is digits before a year ("трэцім годзе" ->
  "3 годзе"), in the plural "1920-х", and before a month; another ordinal is no number;
- Arabic: thousands, hundreds, the unit, then the ten, joined by و ("ألف وتسعمئة وثمانية وثمانون" ->
  1988), in either gender and case; a و before the number stays before the digits.

One number below ``LEAST`` alone stays a word, as do a lone hundred or thousand and digits said one by
one; millions stay words after their number (25 million), as do round thousands where the language
writes them with a space (``_SPACED``: a word of digits holds none)."""

from __future__ import annotations

import functools
import unicodedata
from typing import NamedTuple

LEAST = 10
LANGUAGES = frozenset({"ar", "be", "hy", "ka", "kk", "uz"})
# the least round thousands whose "thousand" stays a word ("30 ming": "30 000" would be two words)
_SPACED = {"be": 2000, "hy": 10_000, "ka": 10_000, "kk": 10_000, "uz": 10_000}
_STRIP = "«»„“”\"'‘’().,;:!?…–—-،؛؟։՝՞՜"
_APOSTROPHES = dict.fromkeys(map(ord, "'’‘ʻʼ`"))
_SCALES = {"t": 1000, "m": 10**6, "b": 10**9}


class _Word(NamedTuple):
    parts: tuple[tuple[str, int], ...]  # ("n", below 100), ("H", hundreds), ("h", 100) and scales
    ending: str = ""  # what stands after the digits
    ordinal: str = ""  # an ordinal, and which ("y" in the plural, "x" any other)
    before: str = ""  # what stands before the digits


def _key(word: str, lang: str) -> str:
    text = unicodedata.normalize("NFKC", word).lower()
    if lang == "uz":
        text = text.translate(_APOSTROPHES)
    if lang == "ar":
        text = "".join(c for c in text if not unicodedata.combining(c))
        text = text.translate(str.maketrans("أإآٱىة", "ااااىه"))
    return text


# ----------------------------------------------------------------- Uzbek

_UZ = {"bir": 1, "ikki": 2, "uch": 3, "tort": 4, "besh": 5, "olti": 6, "yetti": 7, "sakkiz": 8, "toqqiz": 9,
       "on": 10, "yigirma": 20, "ottiz": 30, "qirq": 40, "ellik": 50, "oltmish": 60, "yetmish": 70,
       "sakson": 80, "toqson": 90}
_UZ_SCALE = {"yuz": ("h", 100), "ming": ("t", 1000), "million": ("m", 10**6), "milliard": ("b", 10**9)}
_UZ_ENDINGS = {x: " " + x for x in ("ta", "tasi", "tadan", "tagacha", "tacha", "dan", "da", "ga", "gacha", "ni", "ning")}


_UZ_DATE = ("yil", "yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust", "sentyabr", "oktyabr", "noyabr",
            "dekabr")


def _uz() -> dict[str, _Word]:
    out: dict[str, _Word] = {}
    for w, part in [*((w, ("n", v)) for w, v in _UZ.items()), *_UZ_SCALE.items()]:
        out[w] = _Word((part,))
        for e, written in _UZ_ENDINGS.items():
            out[w + e] = _Word((part,), written)
        if part[0] in "nht":
            out[w + ("nchi" if w[-1] in "aiou" else "inchi")] = _Word((part,), ordinal="x")
    return out


# ---------------------------------------------------------------- Kazakh

_KK = {"бір": 1, "екі": 2, "үш": 3, "төрт": 4, "бес": 5, "алты": 6, "жеті": 7, "сегіз": 8, "тоғыз": 9, "он": 10,
       "жиырма": 20, "отыз": 30, "қырық": 40, "елу": 50, "алпыс": 60, "жетпіс": 70, "сексен": 80, "тоқсан": 90}
_KK_SCALE = {"жүз": ("h", 100), "мың": ("t", 1000), "миллион": ("m", 10**6), "миллиард": ("b", 10**9)}
_KK_ORDINAL = {"қырық": "қырқыншы", "жиырма": "жиырмасыншы"}
_KK_DATE = ("жыл", "қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым", "шілде", "тамыз", "қыркүйек", "қазан",
            "қараша", "желтоқсан")


_KK_OWN = frozenset("әғқңөұүһі")  # what Russian has not


def _kk_endings(word: str) -> list[str]:
    """The case endings of a number: genitive, dative, accusative, locative, ablative, instrumental, with
    -дай (about) and its third person's possessive."""
    back = word in ("алты", "тоғыз", "он", "жиырма", "отыз", "қырық", "алпыс", "тоқсан", "мың", "миллион", "миллиард")
    vowel, nasal, hard = word[-1] in "ыіа", word[-1] in "нң", word[-1] in "шстқд"
    cases = ["ның" if vowel or nasal else "тың" if hard else "дың", "қа" if hard else "ға",
             "ны" if vowel else "ты" if hard else "ды", "та" if hard else "да",
             "нан" if nasal else "тан" if hard else "дан", "тай" if hard else "дай", "сы" if vowel else "ы"]
    if not back:
        cases = [c.translate(str.maketrans("ыағқ", "іегк")) for c in cases]
    return [*cases, "пен" if hard else "бен" if word[-1] == "з" else "мен"]


def _kk() -> dict[str, _Word]:
    out: dict[str, _Word] = {}
    for w, part in [*((w, ("n", v)) for w, v in _KK.items()), *_KK_SCALE.items()]:
        endings = _kk_endings(w)
        if w == "он":
            endings = ["ға", "нан"]  # "оны", "онда", "оның": him, there, his
        if w == "жүз":
            endings = [e for e in endings if e not in ("ді", "і")]  # "жүзді", "жүзі": swam, its face
        out |= {w + e: _Word((part,), "-" + e) for e in endings}
        out[w] = _Word((part,))
        if part[0] in "nht":
            i = "ы" if endings[0][-2:] in ("ың", "ға") else "і"
            ordinal = f"{w}{'' if w[-1] in 'ыі' else i}нш{i}"
            out[_KK_ORDINAL.get(w, ordinal)] = _Word((part,), ordinal="x")
    out["қырығы"] = out.pop("қырықы")
    return out


# -------------------------------------------------------------- Armenian

_HY_UNIT = {"մեկ": 1, "երկու": 2, "երեք": 3, "չորս": 4, "հինգ": 5, "վեց": 6, "յոթ": 7, "ութ": 8, "ինը": 9, "ինն": 9}
_HY_TEN = {"քսան": 20, "երեսուն": 30, "քառասուն": 40, "հիսուն": 50, "վաթսուն": 60, "յոթանասուն": 70,
           "ութսուն": 80, "իննսուն": 90, "ինսուն": 90}
_HY_SCALE = {"հարյուր": ("h", 100), "հազար": ("t", 1000), "միլիոն": ("m", 10**6), "միլիարդ": ("b", 10**9)}
_HY_ORDINAL = {"երկրորդ": 2, "երրորդ": 3, "չորրորդ": 4, "հինգերորդ": 5, "վեցերորդ": 6, "յոթերորդ": 7,
               "ութերորդ": 8, "իններորդ": 9, "տասներորդ": 10}
_HY_CASES = ("", "ը", "ն", "ի", "ին", "ից", "ով", "ում")
_HY_DECADE = ("ական", "ականներ", "ականները", "ականների", "ականներին", "ականներից", "ականներում")


def _hy() -> dict[str, _Word]:
    number: dict[str, tuple[tuple[str, int], ...]] = {w: (("n", v),) for w, v in _HY_UNIT.items()}
    number |= {w: (("n", 10),) for w in ("տասը", "տաս", "տասն")}
    number |= {"տասն" + w: (("n", 10 + v),) for w, v in _HY_UNIT.items()}
    number |= {w: (("n", v),) for w, v in _HY_TEN.items()}
    number |= {t + w: (("n", a + v),) for t, a in _HY_TEN.items() for w, v in _HY_UNIT.items()}
    number["վաթսուներեք"] = (("n", 63),)
    below = dict(number)
    for w, part in _HY_SCALE.items():
        number[w] = (part,)
    number |= {w + "հարյուր": (*p, ("h", 100)) for w, p in below.items() if p[0][1] < 10}
    number |= {w + h: (*p, ("t", 1000)) for w, p in below.items() for h in ("հազար", "ազար")}
    number |= {w: (("t", 1000), ("n", 9)) for w in ("հազարինը", "հազարինն", "հազայն", "հազային")}
    number |= {"հարյուր" + w: (("h", 100), *p) for w, p in below.items()}
    out = {w: _Word(p) for w, p in number.items()}
    for w, p in number.items():
        for e in _HY_CASES:
            out.setdefault(w + e, _Word(p, "-" + e))
        for e in _HY_DECADE:
            out.setdefault(w + e, _Word(p, "-" + e))
        stem = w if not w.endswith("ը") else w[:-1] + "ն"
        for e in _HY_CASES:
            out.setdefault(stem + "երորդ" + e, _Word(p, "-րդ" + e, "x"))
    heads: dict[str, int] = {"": 0, "տասն": 10, **_HY_TEN}
    for t, a in heads.items():
        for w, v in _HY_ORDINAL.items():
            for e in _HY_CASES:
                out[t + w + e] = _Word((("n", a + v),), "-րդ" + e, "x")
    return out


# -------------------------------------------------------------- Georgian

_KA_BELOW = ["", "ერთ", "ორ", "სამ", "ოთხ", "ხუთ", "ექვს", "შვიდ", "რვა", "ცხრა", "ათ", "თერთმეტ", "თორმეტ",
             "ცამეტ", "თოთხმეტ", "თხუთმეტ", "თექვსმეტ", "ჩვიდმეტ", "თვრამეტ", "ცხრამეტ"]
_KA_TWENTY = {"ოც": 20, "ორმოც": 40, "სამოც": 60, "ოთხმოც": 80}
_KA_ENDINGS = {"": "", "ი": "", **{e: "-" + e for e in (
    "ს", "ის", "ით", "მა", "მ", "ში", "ზე", "მდე", "ამდე", "დან", "იდან", "თან", "თვის", "ისთვის", "ჯერ", "იან",
    "იანი", "იანის", "იანმა", "იანები", "იანებში", "იანების", "იანებიდან", "იანებმა")}}


_KA_SHORT = {"ცხრას": 900, "რვას": 800}  # after a thousand


def _ka() -> dict[str, _Word]:
    stems: dict[str, tuple[tuple[str, int], ...]] = {w: (("n", v),) for v, w in enumerate(_KA_BELOW) if w}
    for w, v in _KA_TWENTY.items():
        stems[w] = (("n", v),)
        stems |= {f"{w}და{u}": (("n", v + k),) for k, u in enumerate(_KA_BELOW) if u}
    hundreds = {"ას": (("h", 100),), **{u + "ას": (("H", 100 * k),) for k, u in enumerate(_KA_BELOW[:10]) if k > 1}}
    thousand = {"ათას": (("t", 1000),)}
    counted = {u + e + "ათას": (*p, ("t", 1000)) for u, p in stems.items() for e in ("", "ი")}
    joined = {t + h: (("t", 1000), *p) for t in ("ათას", "ათასი") for h, p in hundreds.items()}
    joined |= {w: (("t", 1000), ("H", 900)) for w in ("ათასცხრას", "ათასხრას", "ათასცრას", "ათასხრაას")}
    out: dict[str, _Word] = {}
    for w, p in {**stems, **hundreds, **thousand, **counted, **joined,
                 "მილიონ": (("m", 10**6),), "მილიარდ": (("b", 10**9),)}.items():
        for e, written in _KA_ENDINGS.items():
            out.setdefault(w + e, _Word(p, written))
    for w, v in _KA_TWENTY.items():
        out[w + "და"] = _Word((("d", v),))
    for w, p in stems.items():  # მეოცე, მეთხუთმეტე; not ოცდამეერთე
        if "და" not in w:
            for e in ("ე", "ედან", "ემდე", "ეში", "ეზე", "ეს", "ის"):
                out.setdefault(f"მე{w.removesuffix('ა')}{e}", _Word(p, "-" + e if e != "ე" else "", "x", "მე-"))
    return out


# ------------------------------------------------------------ Belarusian

_BE_TEENS = ("адзін", "дван", "трын", "чатырн", "пятн", "шасн", "сямн", "васямн", "дзевятн")
_BE_CARDINAL = {
    1: "адзін адна адно аднаго адной аднаму адным адну адною", 2: "два дзве двух двум двума дзвюх дзвюм дзвюма",
    3: "тры трох тром трыма", 4: "чатыры чатырох чатыром чатырма", 5: "пяць пяці пяццю", 6: "шэсць шасці шасцю",
    7: "сем сямі сямю", 8: "восем васьмі васьмю", 9: "дзевяць дзевяці дзевяццю", 10: "дзесяць дзесяці дзесяццю",
    **{10 + k: f"{w}аццаць {w}аццаці {w}аццаццю" for k, w in enumerate(
        _BE_TEENS, 1)},
    20: "дваццаць дваццаці дваццаццю", 30: "трыццаць трыццаці трыццаццю", 40: "сорак сарака",
    50: "пяцьдзясят пяцьдзесят пяцідзесяці", 60: "шэсцьдзесят шэсцьдзясят шасцідзесяці",
    70: "семдзесят семдзясят сямідзесяці", 80: "восемдзесят восемдзясят васьмідзесяці", 90: "дзевяноста"}
_BE_HUNDREDS = {
    100: "сто ста", 200: "дзвесце двухсот", 300: "трыста трохсот", 400: "чатырыста чатырохсот", 500: "пяцьсот пяцісот",
    600: "шэсцьсот шасцісот", 700: "семсот сямісот", 800: "восемсот васьмісот", 900: "дзевяцьсот дзевяцісот"}
_BE_ORDINAL = {
    1: "перш", 2: "друг", 3: "трэц", 4: "чацвёрт чацверт", 5: "пят", 6: "шост", 7: "сём", 8: "восьм", 9: "дзявят дзевят",
    10: "дзясят дзесят", **{10 + k: f"{w}аццат" for k, w in enumerate(
        _BE_TEENS, 1)},
    20: "дваццат", 30: "трыццат", 40: "саракав", 50: "пяцідзясят пяцідзесят", 60: "шасцідзясят шасцідзесят шэсцьдзясят",
    70: "сямідзясят сямідзесят", 80: "васьмідзясят васьмідзесят", 90: "дзевяност"}
_BE_ORDINAL_HUNDREDS = {100: "сот", 200: "двухсот", 300: "трохсот", 400: "чатырохсот", 500: "пяцісот", 600: "шасцісот",
                        700: "сямісот", 800: "васьмісот", 900: "дзевяцісот"}
_BE_SINGULAR = ("ы", "і", "ага", "яга", "ога", "аму", "яму", "ому", "ым", "ім", "ом", "ая", "яя", "ую", "юю", "ой", "яй", "ае",
                "яе")
_BE_PLURAL = {"ыя": "-я", "ія": "-я", "ых": "-х", "іх": "-х", "ымі": "-мі", "імі": "-мі", "ым": "-м"}
_BE_YEAR = {"год", "года", "годзе", "годам", "году", "гадах", "гады", "гадоў", "гадам", "гадамі"}
_BE_YEARS = {"гады", "гадоў", "гадах", "гадам", "гадамі"}
_BE_MONTH = {"студзеня", "лютага", "сакавіка", "красавіка", "мая", "траўня", "чэрвеня", "ліпеня", "жніўня", "верасня",
             "кастрычніка", "лістапада", "снежня"}
_BE_AGED = ("гадовы", "гадовая", "гадовае", "гадовага", "гадовай", "гадоваму", "гадовым", "гадовую", "гадовыя", "гадовых",
            "гадовымі")


def _be() -> dict[str, _Word]:
    out: dict[str, _Word] = {}
    for v, forms in _BE_CARDINAL.items():
        for w in forms.split():
            out[w] = _Word((("n", v),))
    for v, forms in _BE_HUNDREDS.items():
        for w in forms.split():
            out[w] = _Word((("H", v),))
    for e in ("а", "ы", "", "у", "ай", "амі", "ам", "ах"):
        out["тысяч" + e] = _Word((("t", 1000),))
    out["сот"] = _Word((("h", 100),))
    for e in ("", "а", "у", "ы", "аў", "ам", "амі", "ах"):
        out["мільён" + e] = _Word((("m", 10**6),))
        out["мільярд" + e] = _Word((("b", 10**9),))
    for v, stems in [*_BE_ORDINAL.items(), *_BE_ORDINAL_HUNDREDS.items(), (1000, "тысячн")]:
        part = ("t", 1000) if v == 1000 else ("h", 100) if v == 100 else ("H", v) if v > 100 else ("n", v)
        for stem in stems.split():
            for e in _BE_SINGULAR:
                out.setdefault(stem + e, _Word((part,), ordinal="x"))
            for e, written in _BE_PLURAL.items():
                out[stem + e] = _Word((part,), written, "x" if e == "ым" else "y")
    genitive = {forms.split()[2 if v in (2, 3, 4) else 1 if len(forms.split()) > 1 else 0]: v
                for v, forms in _BE_CARDINAL.items() if v > 1}
    genitive = {{"двум": "двух", "тром": "трох", "чатыром": "чатырох"}.get(w, w): v for w, v in genitive.items()}
    aged = dict(genitive)
    aged |= {a + b: x + y for a, x in genitive.items() if x >= 20 for b, y in genitive.items() if y < 10}
    for w, v in aged.items():
        for e in _BE_AGED:
            out[w + e] = _Word((("n", v),), "-" + e)
    return out


# ---------------------------------------------------------------- Arabic

_AR_UNIT = {1: "واحد واحده احد احدى احدي", 2: "اثنان اثنين اثنتان اثنتين اثنا اثني اثنتا اثنتي", 3: "ثلاث ثلاثه",
            4: "اربع اربعه", 5: "خمس خمسه", 6: "ست سته", 7: "سبع سبعه", 8: "ثمان ثماني ثمانيه", 9: "تسع تسعه"}
_AR_TEN = {20: "عشر", 30: "ثلاث", 40: "اربع", 50: "خمس", 60: "ست", 70: "سبع", 80: "ثمان", 90: "تسع"}
_AR_HUNDRED = ("مئه", "مائه", "مييه")


def _ar() -> dict[str, _Word]:
    out: dict[str, _Word] = {}
    for v, forms in _AR_UNIT.items():
        for w in forms.split():
            out[w] = _Word((("n", v),))
    for w in ("عشر", "عشره"):
        out[w] = _Word((("n", 10),))
    for v, stem in _AR_TEN.items():
        for e in ("ون", "ين"):
            out[stem + e] = _Word((("n", v),))
    for w in _AR_HUNDRED:
        out[w] = _Word((("h", 100),))
        for v in range(3, 10):
            out[_AR_UNIT[v].split()[0] + w] = _Word((("H", 100 * v),))
    out["ثمانمئه"] = out["ثمانيمئه"] = out["ثمانمائه"] = _Word((("H", 800),))
    for w in ("مئتان", "مئتين", "مائتان", "مائتين", "مئتا", "مئتي", "مائتا", "مائتي"):
        out[w] = _Word((("H", 200),))
    for w in ("الف", "الفا", "الاف"):
        out[w] = _Word((("t", 1000),))
    for w in ("الفان", "الفين", "الفي"):
        out[w] = _Word((("T", 2000),))
    for w in ("مليون", "مليونا", "ملايين"):
        out[w] = _Word((("m", 10**6),))
    for w in ("مليار", "مليارا", "مليارات"):
        out[w] = _Word((("b", 10**9),))
    return out


@functools.cache
def _words(lang: str) -> dict[str, _Word]:
    return {"ar": _ar, "be": _be, "hy": _hy, "ka": _ka, "kk": _kk, "uz": _uz}[lang]()


# ------------------------------------------------------------ the number


class _Number:
    """A number as its parts come."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.total, self.hundreds, self.sub = 0, -1, -1
        self.open = 0  # below what number may follow the one below 100
        self.last = 10**12  # the last scale
        self.parts = 0
        self.count = 0  # what the last scale counts

    def copy(self) -> _Number:
        new = _Number(self.lang)
        new.__dict__.update(self.__dict__)
        return new

    def take(self, part: tuple[str, int], joined: bool = True) -> bool:
        """Adds the part where it can follow; `joined`: Arabic's و stands before it."""
        kind, v = part
        if self.lang == "ar" and not self._fits(kind, v, joined):
            return False
        if kind in "nd":
            if self.sub < 0:
                self.sub = v
            elif self.lang == "ar" and self.sub < 10 and (v >= 20 or v == 10) or 0 < v < self.open:
                self.sub += v
            else:
                return False
            self.open = 0
            if kind == "d":
                self.open = 20
            elif self.lang != "ka" and self.sub % 10 == 0 and (
                    self.sub >= 20 or self.lang in ("kk", "uz") and self.sub == 10):
                self.open = 10
        elif kind == "H":
            if self.hundreds >= 0 or self.sub >= 0:
                return False
            self.hundreds = v
        elif kind == "h":
            if self.hundreds >= 0 or self.sub == 0 or self.sub > 9:
                return False
            self.hundreds, self.sub, self.open = 100 * max(self.sub, 1), -1, 0
        else:
            scale = 1000 if kind == "T" else _SCALES[kind]
            before = max(self.hundreds, 0) + max(self.sub, 0)
            if scale >= self.last or kind == "T" and before:
                return False
            self.count = v // 1000 if kind == "T" else max(before, 1)
            self.total += self.count * scale
            self.hundreds = self.sub = -1
            self.open, self.last = 0, scale
        self.parts += 1
        return True

    def _fits(self, kind: str, v: int, joined: bool) -> bool:
        if not self.parts:
            return True
        if kind == "n":
            if self.sub >= 0:  # the ten after the unit: with a و, but for eleven to nineteen
                return not joined if v == 10 else joined and v >= 20
            return joined
        if kind == "h":  # three hundred, in two words; or a hundred more
            return self.sub >= 3 and not joined if self.sub >= 0 else joined
        if kind == "H":
            return joined
        return not joined or self.hundreds < 0 and self.sub < 0

    @property
    def value(self) -> int:
        return self.total + max(self.hundreds, 0) + max(self.sub, 0)

    @property
    def whole_scale(self) -> int:
        """The scale the number is a whole count of; 0 otherwise."""
        return self.last if self.last < 10**12 and self.hundreds < 0 and self.sub < 0 else 0


def _bare(token: str) -> tuple[str, str, str]:
    """A token's marks before, its word and its marks after."""
    word = token.strip(_STRIP)
    if not word:
        return "", "", token
    at = token.index(word)
    return token[:at], word, token[at + len(word):]


def _read(word: str, lang: str) -> tuple[_Word, bool] | None:
    """The word's number, and whether Arabic's و stands before it; None when it is none."""
    key = _key(word, lang)
    table = _words(lang)
    got = table.get(key)
    if lang == "uz" and key.startswith("on") and len(key) == len(word):
        return None  # "on" (the moment) is not oʻn
    if got is not None:
        return got, False
    if lang == "ar" and key.startswith("و") and key[1:] in table:
        return table[key[1:]], True
    return None


def _beside(bare: list[tuple[str, str, str]], read: list[tuple[_Word, bool] | None], lang: str) -> None:
    """Reads again what is another number beside its neighbour."""
    keys = [_key(w, lang) for _, w, _ in bare]
    for k in range(1, len(read)):
        if lang == "ka" and keys[k] in _KA_SHORT and read[k - 1] is not None and (
                read[k - 1][0].parts[-1][0] == "t") and not bare[k - 1][2]:
            read[k] = _Word((("H", _KA_SHORT[keys[k]]),)), False
        if lang == "ar" and keys[k] in ("عشر", "عشره"):
            if keys[k - 1] == "واحد":  # "and eleven", in the spelling of "one"
                read[k - 1] = _Word((("n", 1),)), True
            elif read[k - 1] is None and keys[k - 1].startswith(("ال", "وال", "بال", "لل", "كال")):
                read[k] = None  # the thirteen, the nineteenth
        if lang == "hy" and keys[k] == "քանի":
            read[k - 1] = None  # twenty-some
        if lang == "uz" and keys[k - 1] == "chet":
            read[k] = None  # "chet ellik" (a foreigner; ellik: 50)
        if lang == "kk" and keys[k].startswith("тоқсан") and (
                keys[k - 1] in ("осы", "бұл", "өткен", "келесі") or read[k - 1] is not None and read[k - 1][0].ordinal):
            read[k] = None  # the first quarter of a year
    if lang == "kk":
        for k, key in enumerate(keys):
            alone = not any(read[x] for x in (k - 1, k + 1) if 0 <= x < len(read))
            if key == "он" and alone and not any(_KK_OWN & set(x) for x in (*keys[max(0, k - 2):k], *keys[k + 1:k + 3])):
                read[k] = None  # Russian's "he"


def groups(tokens: list[str], lang: str) -> list[tuple[int, int, str]]:
    """The spelled numbers among `tokens` (words without whitespace), as ``(i, j, text)``:
    ``tokens[i:j]`` read as the one token `text`. Sorted, not overlapping; empty for a language that is
    not one of these."""
    if lang not in LANGUAGES or not tokens:
        return []
    bare = [_bare(t) for t in tokens]
    read = [_read(w, lang) if w and len(w) < 40 else None for _, w, _ in bare]
    _beside(bare, read, lang)
    out: list[tuple[int, int, str]] = []
    i = 0
    while i < len(tokens):
        if read[i] is None:
            i += 1
            continue
        number, j, scale_at = _Number(lang), i, i
        last = read[i][0]
        while j < len(tokens):
            apart = lang == "ar" and tokens[j] == "و" and j > i and j + 1 < len(tokens) and (
                read[j + 1] is not None and not read[j + 1][1])  # the و a word of its own
            if apart:
                j += 1
            if read[j] is None:
                break
            word, joined = read[j][0], read[j][1] or apart
            kept = number.copy()
            if not all(number.take(p, joined if k == 0 else True) for k, p in enumerate(word.parts)):
                number = kept
                j -= apart
                break
            if word.parts[-1][0] in _SCALES and len(word.parts) == 1:
                scale_at = j
            last, j = word, j + 1
            if word.ending or word.ordinal or bare[j - 1][2] or j < len(tokens) and bare[j][0]:
                break
        if j == i:
            i += 1
            continue
        a, b, text = _written(tokens, bare, read, i, j, number, last, scale_at, lang)
        if text:
            out.append((a, b, text))
        i = max(b, j)
    return out


def _written(tokens, bare, read, i, j, number, last, scale_at, lang) -> tuple[int, int, str]:
    """What the number of ``tokens[i:j]`` is written as (the text empty: as it was)."""
    nothing = (i, j, "")
    value = number.value
    lead, trail = bare[i][0], bare[j - 1][2]
    if lang == "ar" and read[i][1] and _key(bare[i][1], lang) != "واحد":
        lead += "و"
    if number.sub >= 0 and number.open == 20 and lang == "ka":
        return nothing  # "სამოცდა" and no unit
    scale = number.whole_scale
    if scale and not last.ordinal and (scale > 1000 or number.count * scale >= _SPACED.get(lang, 10**9)):
        if scale_at > i and number.total == number.count * scale and number.count >= (LEAST if scale > 1000 else 2):
            return i, scale_at, f"{lead}{number.count}"
        return nothing
    if number.parts == 1 and (value < LEAST or value in (100, 1000)) or lang == "hy" and value == 1009 and j == i + 1:
        return nothing
    if last.ordinal:
        return _ordinal(tokens, bare, i, j, value, number, last, lead, trail, lang)
    return i, j, f"{lead}{last.before}{value}{last.ending}{trail}"


_AND = frozenset({"va", "yoki", "ham", "hamda", "bilan", "edi", "uchun",
                  "және", "мен", "бен", "пен", "немесе", "әрі", "еді", "үшін"})  # no noun of an ordinal


def _ordinal(tokens, bare, i, j, value, number, last, lead, trail, lang) -> tuple[int, int, str]:
    nothing = (i, j, "")
    if number.parts == 1 and value <= 20 and not (lang in "be kk uz" and j < len(tokens)):
        return nothing
    following = _key(bare[j][1], lang) if j < len(tokens) and not trail and not bare[j][0] else ""
    if lang in ("kk", "uz"):
        date = following.startswith(_KK_DATE if lang == "kk" else _UZ_DATE)
        if number.parts == 1 and value <= 20 and not date:
            return nothing
        if lang == "kk" and date:
            return i, j, f"{lead}{value}"
        if following in _AND:
            return nothing
        if following and following[0].isalpha() and _read(bare[j][1], lang) is None and bare[j][1][:1].islower():
            return i, j + 1, f"{lead}{value}-{tokens[j]}"
        return nothing
    if lang == "be":
        if last.ordinal == "y":
            return (i, j, f"{lead}{value}{last.ending}") if following in _BE_YEARS else nothing
        if following in _BE_YEAR or following in _BE_MONTH and value < 32:
            return i, j, f"{lead}{value}"
        return nothing
    return i, j, f"{lead}{last.before}{value}{last.ending}{trail}"
