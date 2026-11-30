"""Thai numbers spelled out, as digits (``numbers.large_groups``: Pathumma's Thai transducer spells most of them).

The rules, set on one half of FLEURS's Thai before the other was looked at:

- cardinals of two words or more in their full form ("หนึ่งพันเก้าร้อยหกสิบเจ็ด" -> "1967", "สิบเก้า" -> "19",
  "สามหมื่น" -> "30,000", the commas from five digits on); "ล้าน" stays after its number ("สองล้าน" -> "2 ล้าน"),
  and a number that goes on after it is written out;
- a decimal ("สองจุดสี่" -> "2.4"), and three digits or more one by one ("แปดศูนย์สอง" -> "802"), which counting
  ("หนึ่งสองสาม") is not;
- one word only before a unit of measure or money ("หกนิ้ว" -> "6 นิ้ว"; not "หนึ่ง") or between "วันที่" and a
  month, "สิบ" also before a counter or beside another number ("สิบถึงหกสิบ" -> "10 ถึง 60"), "ร้อย" before
  "เปอร์เซ็นต์";
- never a word that goes on ("สามารถ", "เก้าอี้", "ห้าม", "พันธุ์"), in a fraction ("เศษหนึ่งส่วนสี่"), or two
  numbers side by side ("สองสามสิบ": twenty or thirty)."""

from __future__ import annotations

import itertools
import re

from audioanalizer.text import thai

_DIGIT = {"ศูนย์": 0, "หนึ่ง": 1, "สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5, "หก": 6, "เจ็ด": 7, "แปด": 8, "เก้า": 9}
_UNIT = {"สิบ": 10, "ร้อย": 100, "พัน": 10**3, "หมื่น": 10**4, "แสน": 10**5, "ล้าน": 10**6}
_WORDS = [*_DIGIT, "เอ็ด", "ยี่", *_UNIT, "จุด"]
_WORD = re.compile("|".join(_WORDS))
_RUN = re.compile("(?:{0})(?: ?(?:{0}))*".format("|".join(_WORDS)))
_MONTHS = ("มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน",
           "ตุลาคม", "พฤศจิกายน", "ธันวาคม")
_MEASURED = ("นิ้ว", "ฟุต", "ไมล์", "หลา", "เมตร", "เซนติเมตร", "เซ็นติเมตร", "มิลลิ", "กิโล", "กรัม", "ตัน", "ปอนด์",
             "ลิตร", "องศา", "เปอร์เซ็นต์", "นาฬิกา", "วัตต์", "โวลต์", "แอมป์", "เฮิรตซ์", "กิกะ", "กิ๊กกะ", "เมกะ", "ไร่",
             "เอเคอร์", "ตารางเมตร", "ตารางกิโล", "ดอลลาร์", "บาท", "ยูโร", "เยน", "หยวน")
_COUNTED = (*_MEASURED, "ปี", "วัน", "เดือน", "สัปดาห์", "ชั่วโมง", "นาที", "วินาที", "คน", "ราย", "ตัว", "ครั้ง", "แห่ง",
            "ชนิด", "ประเทศ", "เท่า", "ล้าน")
_JOINS = re.compile(" ?(?:ถึง|หรือ|และ|ต่อ) ?")
# what begins with a number's last word and is another word
_GOES_ON = {"พัน": ("ธ", "ตรี", "โท", "เอก"), "ห้า": ("ม", "ง", "ว"), "เก้า": ("อี้",), "สิบ": ("เอก", "โท", "ตรี"),
            "ร้อย": ("เอก", "โท", "ตรี", "ละ")}
_IDIOMS = ("สิบแปดมงกุฎ", "สิบสองปันนา", "สิบสองนักษัตร")
_NOT_AFTER = ("เศษ", "ส่วน")
_SIGNS = thai.NO_BREAK_BEFORE - {"ๆ", "ฯ"}


def _cut_off(text: str, word: str, end: int) -> bool:
    """Whether what is said at `end` goes on with `word`, the number's last."""
    after = text[end:]
    if after[:1] in _SIGNS:
        return True
    return not after.startswith(_MONTHS) and any(  # a consonant that begins a syllable is another word's
        after.startswith(more) and not (more in ("ม", "ง", "ว") and after[1:2] in _SIGNS)
        for more in _GOES_ON.get(word, ()))


def _cardinal(words: list[str]) -> int | None:
    """The value of `words` as one number in its full form: each unit with a digit before it (but
    "สิบ"), the units falling."""
    if "ล้าน" in words:
        k = len(words) - 1 - words[::-1].index("ล้าน")
        high, low = _cardinal(words[:k]), _cardinal(words[k + 1:]) if words[k + 1:] else 0
        return None if high is None or low is None or low >= 10**6 else high * 10**6 + low
    total, limit, i = 0, 10**6, 0
    while i < len(words):
        w = words[i]
        if w == "สิบ" and limit > 10:
            total, limit, i = total + 10, 10, i + 1
            continue
        if i + 1 < len(words) and words[i + 1] in _UNIT and (w in _DIGIT or w == "ยี่"):
            unit, d = _UNIT[words[i + 1]], 2 if w == "ยี่" else _DIGIT[w]
            if unit >= limit or not d or (w == "ยี่") != (unit == 10 and d == 2) or unit == 10 and d == 1:
                return None
            total, limit, i = total + d * unit, unit, i + 2
            continue
        if w == "เอ็ด" and limit == 10 or w in _DIGIT and _DIGIT[w] and limit > 1:
            total, limit, i = total + (1 if w == "เอ็ด" else _DIGIT[w]), 1, i + 1
            continue
        return None
    return total or None


def _written(value: int) -> str:
    return f"{value:,}" if value >= 10**4 else str(value)


def _one_by_one(words: list[str]) -> str | None:
    if not all(w in _DIGIT for w in words):
        return None
    return "".join(str(_DIGIT[w]) for w in words)


def _counting(digits: str) -> bool:
    steps = {int(b) - int(a) for a, b in itertools.pairwise(digits)}
    return steps in ({1}, {-1})


def spans(text: str) -> list[tuple[int, int, str]]:
    """The numbers of Thai `text` to write as digits, as ``(start, end, digits)`` character spans
    (sorted, not overlapping)."""
    found: list[tuple[int, int, str]] = []
    maybe: list[tuple[int, int, str]] = []  # "สิบ", if the number beside it is found
    for run in _RUN.finditer(text):
        parts = [(m.group(), run.start() + m.start(), run.start() + m.end()) for m in _WORD.finditer(run.group())]
        while parts and _cut_off(text, parts[-1][0], parts[-1][2]):
            parts.pop()
        while parts and parts[-1][0] == "จุด":
            parts.pop()
        while parts and parts[0][0] == "จุด":
            parts.pop(0)
        if not parts or text[: parts[0][1]].rstrip().endswith(_NOT_AFTER) or text.startswith(_IDIOMS, parts[0][1]):
            continue
        a, b = parts[0][1], parts[-1][2]
        words = [w for w, *_ in parts]
        before, after = text[:a].rstrip(), text[b:].lstrip()
        millions = 0
        while words and words[-1] == "ล้าน":
            millions += 1
            words.pop()
        if millions:
            if not words:
                continue
            b = parts[len(words) - 1][2]
        kept = " " if millions and text[b:b + 1] != " " else ""
        if "จุด" in words:
            k = words.index("จุด")
            whole, part = words[:k], _one_by_one(words[k + 1:])
            said = _one_by_one(whole)
            value = said if said and (len(said) == 1 or said[0] != "0") else _cardinal(whole)
            if part and value is not None:
                found.append((a, b, f"{value}.{part}{kept}"))
            continue
        value = _cardinal(words)
        if len(words) > 1:
            digits = _one_by_one(words)
            if value is not None:
                found.append((a, b, _written(value) + kept))
            elif digits and len(digits) > 2 and not _counting(digits) and not millions:
                found.append((a, b, digits))
            continue
        word = words[0]
        date = before.endswith("วันที่") and after.startswith(_MONTHS)
        if word == "ร้อย" and after.startswith("เปอร์เซ็นต์") and not millions and not before.endswith("หลาย"):
            found.append((a, b, "100"))
        elif value is None:
            continue
        elif millions or date or word != "หนึ่ง" and after.startswith(_MEASURED) and not before.endswith("หลาย"):
            found.append((a, b, str(value) + kept))
        elif word == "สิบ" and not before.endswith(("หลาย", "นับ", "เป็น", "กี่")):
            (found if after.startswith(_COUNTED) else maybe).append((a, b, "10"))
    starts, ends = {a for a, _, _ in found}, {b for _, b, _ in found}
    for a, b, digits in maybe:
        join = _JOINS.match(text, b)
        back = re.search(_JOINS.pattern + r"\Z", text[:a])
        if join and (join.end() in starts or text[join.end():join.end() + 1].isdecimal()) or back and (
                back.start() in ends or text[:back.start()][-1:].isdecimal()):
            found.append((a, b, digits))
    return [(a, b, _spaced(text, a, b, digits)) for a, b, digits in sorted(found)]


def _spaced(text: str, a: int, b: int, digits: str) -> str:
    """`digits` with a space to the Thai letters beside them."""
    lead = " " if a and thai.THAI.match(text[a - 1]) else ""
    tail = " " if not digits.endswith(" ") and thai.THAI.match(text[b:b + 1]) else ""
    return lead + digits + tail
