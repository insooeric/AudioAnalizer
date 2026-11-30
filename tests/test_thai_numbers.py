"""Tests for audioanalizer.text.thai_numbers (Thai numbers spelled out, as digits)."""

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers, thai_numbers


@pytest.mark.parametrize(("text", "want"), [
    ("ในปีหนึ่งพันเก้าร้อยหกสิบเจ็ด", "ในปี 1967"),
    ("ในปีพศสองพันห้าร้อยสี่สิบห้าเมือง", "ในปีพศ 2545 เมือง"),
    ("ประมาณสามหมื่นตัว", "ประมาณ 30,000 ตัว"),
    ("ทั้งหมด สามแสนสามหมื่นราย", "ทั้งหมด 330,000 ราย"),
    ("ผู้บาดเจ็บสิบเก้ารายนั้น", "ผู้บาดเจ็บ 19 รายนั้น"),
    ("ช่วงวัยยี่สิบเอ็ดปี", "ช่วงวัย 21 ปี"),
    ("เกิน หนึ่ง ร้อยปี", "เกิน 100 ปี"),
    ("ราวแปดร้อยคน", "ราว 800 คน"),
    ("หนึ่งล้านสองแสนบาท", "1,200,000 บาท"),
    ("สองล้านคน", "2 ล้านคน"),
    ("สองจุดห้าล้านบาท", "2.5 ล้านบาท"),
    ("สามล้านล้านบาท", "3 ล้านล้านบาท"),
    ("มาตรฐาน แปดศูนย์สองจุดหนึ่งหนึ่งเอ็น", "มาตรฐาน 802.11 เอ็น"),
    ("ความถี่ สองจุดสี่กิกะเฮิรตซ์", "ความถี่ 2.4 กิกะเฮิรตซ์"),
    ("ห้องหนึ่งศูนย์สามชั้น", "ห้อง 103 ชั้น"),
    ("ปริมาณหกนิ้ว", "ปริมาณ 6 นิ้ว"),
    ("ร้อยเปอร์เซ็นต์", "100 เปอร์เซ็นต์"),
    ("ภายหลัง สิบถึงหกสิบนาที", "ภายหลัง 10 ถึง 60 นาที"),
    ("ประมาณหนึ่งร้อยห้าสิบถึงสองร้อยฉบับ", "ประมาณ 150 ถึง 200 ฉบับ"),
    ("สิบคน", "10 คน"),
    ("วันที่ห้ามกราคม", "วันที่ 5 มกราคม"),
    ("วันที่สิบห้ามกราคม", "วันที่ 15 มกราคม"),
    ("วันที่หนึ่งเมษายน", "วันที่ 1 เมษายน"),
    ("สิบห้าวัน", "15 วัน"),
    ("เก้าสิบเก้าอันดับ", "99 อันดับ"),
])
def test_numbers_become_digits(text, want):
    assert numbers.to_digits(text, "th", large=True) == want


@pytest.mark.parametrize("text", [
    "สามารถคาดเดาได้", "สายพันธุ์ใหม่", "กองพันรักษาสันติภาพ", "กระแสน้ำ", "จุดไฟ", "ร้อยละของเอ็กซ์", "สามก๊ก",
    "สองนาย", "หมายเลขหนึ่ง", "เซตที่สอง", "หนึ่งเมตร", "หนึ่งในสาม", "เศษหนึ่งส่วนสี่", "เศษหนึ่งส่วนสิบสอง",
    "สองสามสิบคน", "ยี่สิบสามสิบคน", "เจ็ดแปดร้อยคน", "หลายสิบคน", "นับพันคน", "หนึ่งสองสาม", "พันหนึ่งราตรี",
    "สิบแปดมงกุฎ", "สิบเอก", "ล้านคน", "ศูนย์กลาง", "จุด", "", "ไม่มีตัวเลข",
])
def test_what_is_no_number_to_write_stays(text):
    assert thai_numbers.spans(text) == [] and numbers.to_digits(text, "th", large=True) == text


def test_a_word_that_begins_with_a_number():
    assert numbers.to_digits("คนที่ยี่สิบสามารถ", "th", large=True) == "คนที่ 20 สามารถ"
    assert numbers.to_digits("มีสิบเก้าอี้", "th", large=True) == "มีสิบเก้าอี้"  # ten chairs
    assert numbers.to_digits("ยี่สิบห้ามเข้า", "th", large=True) == "20 ห้ามเข้า"


def test_the_words_with_their_numbers():
    """The words of a text without spaces: what they say together is the text."""
    said = ["ใน", "ปี", "หนึ่ง", "พัน", "เก้า", "ร้อย", "หก", "สิบ", "เจ็ด", "เมือง", " นี้", " สิบ", "เก้า", "ราย"]
    words = [M.WhisperWord(w, 0.1 * k, 0.1 * k + 0.1, 0.5) for k, w in enumerate(said)]
    out = M.large_numbers(M.LlmTranscript("".join(said), None, -0.1, None, words=words), "th")
    assert out.text == "ในปี 1967 เมือง นี้ 19 ราย" == "".join(w.text for w in out.words)
    assert [w.text.strip() for w in out.words] == ["ใน", "ปี", "1967", "เมือง", "นี้", "19", "ราย"]
    assert (out.words[2].start, round(out.words[2].end, 1)) == (0.2, 0.9)
    same = M.LlmTranscript("ไม่มี", None, -0.1, None, words=[])
    assert M.large_numbers(same, "th") is same


def test_pieces_as_words(monkeypatch):
    from audioanalizer.text import tokenize as tk

    monkeypatch.setattr(tk, "tokenize", lambda text, lang: ["ข่าว", "ที่", "รู้"])
    pieces = [M.WhisperWord(t, k, k + 1.0, 0.5) for k, t in enumerate(["ข", "่าว", "ที่", "รู้"])]
    assert [(w.text, w.start, w.end) for w in M.as_units(pieces, "th")] == [("ข่าว", 0.0, 2.0), ("ที่", 2.0, 3.0), ("รู้", 3.0, 4.0)]
    assert M.as_units(pieces, "lo") is pieces and M.as_units([], "th") == []
    assert M.goes_on("ข", "่าว") and M.goes_on("N", "H") and not M.goes_on("ข", "ท") and not M.goes_on("N", "今")
    assert not M.goes_on("", "a") and not M.goes_on("a", "")
    assert M.goes_on("ត\u17d2", "រ") and not M.goes_on("ត", "រ")  # Khmer: the letter under the other
