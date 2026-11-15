"""audioanalizer.text.numbers: Japanese kanji numerals to digits (no text2num needed)."""

from __future__ import annotations

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers as N


@pytest.mark.parametrize(("text", "want"), [
    # runs of two or more numerals
    ("二十九日に", "29日に"),
    ("千九百八十四年", "1984年"),
    ("二〇二六年", "2026年"),
    ("百二十三人", "123人"),
    ("十五分間", "15分間"),
    ("三千五百メートル", "3500メートル"),
    # 万 / 億 / 兆 stay words after their own number
    ("三万人", "3万人"),
    ("一億二千万円", "1億2000万円"),
    ("五十万", "50万"),
    ("百万", "100万"),
    # a lone numeral before a unit of time or measure, from 1 up
    ("五月", "5月"),
    ("一月一日", "1月1日"),
    ("十キロ", "10キロ"),
    ("一時間", "1時間"),
    # before a counter from 2 up
    ("三人", "3人"),
    ("十人", "10人"),
    ("一人で", "一人で"),
    ("一回目", "一回目"),
    # a fraction as a whole
    ("三分の一づつ", "3分の1づつ"),
    ("四分の三", "4分の3"),
])
def test_ja_to_digits(text, want):
    assert N.to_digits(text, "ja") == want


@pytest.mark.parametrize("text", [
    "一緒に", "一つ", "二酸化炭素", "一般的", "統一", "唯一の", "万一", "千葉県", "百科事典",
    "十分です", "一時停止", "一日中", "人一倍", "七五三", "数十人", "何百年", "十数人",
    "二三十人",  # 二、三十: not one number
    "第一次世界大戦",
])
def test_ja_words_stay(text):
    assert N.to_digits(text, "ja") == text


def test_ja_needs_no_text2num(monkeypatch):
    monkeypatch.setattr(N, "available", lambda: False)
    assert N.to_digits("二十九", "ja") == "29"


def test_ja_digit_groups_join_the_tokens_a_number_touches():
    tokens = ["それ", "は", "二", "十", "九日", "でした"]
    assert N.digit_groups(tokens, "ja") == [(2, 5, "29日")]
    assert N.ja_digit_groups(["一", "緒", "に"]) == []


def test_whisper_digits_japanese_words():
    words = [M.WhisperWord("二", 0.0, 0.2, 0.9), M.WhisperWord("十", 0.2, 0.4, 0.7),
             M.WhisperWord("人", 0.4, 0.6, 0.8), M.WhisperWord("です", 0.6, 1.0, 0.9)]
    out = M.WhisperTranscript("二十人です", "ja", None, -0.2, 0.01, words)
    got = M.whisper_digits(out)
    assert got.text == "20人です"
    assert [(w.text, w.start, w.end) for w in got.words] == [
        ("20", 0.0, 0.4), ("人", 0.4, 0.6), ("です", 0.6, 1.0)]
    assert got.words[0].probability == pytest.approx(0.8)
