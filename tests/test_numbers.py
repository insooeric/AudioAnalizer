"""audioanalizer.text.numbers: spelled numbers to digits (text2num) and the script check."""

from __future__ import annotations

import pytest

from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.text import numbers as N

pytest.importorskip("text_to_num")


@pytest.mark.parametrize(("lang", "text", "want"), [
    ("it", " Ha pagato cento cinquanta euro,", " Ha pagato 150 euro,"),
    ("it", "Ha pagato centocinquanta euro.", "Ha pagato 150 euro."),
    ("fr", "le vingt et un mai mille neuf cent quatre-vingt-dix-neuf.", "le 21 mai 1999."),
    ("de", "im Jahr zweitausendzwanzig.", "im Jahr 2020."),
    ("pt", "cento e cinquenta pessoas", "150 pessoas"),
    ("en", "one hundred and fifty people", "150 people"),
    # isolated small numbers stay words (text2num's threshold)
    ("en", "one of them", "one of them"),
    ("fr", "un ou deux", "un ou deux"),
])
def test_to_digits(lang, text, want):
    assert N.to_digits(text, lang) == want


@pytest.mark.parametrize(("lang", "text", "want"), [
    # scale words stay words; the number before them is converted on its own
    ("fr", "des millions de personnes", "des millions de personnes"),
    ("de", "acht Millionen Menschen", "8 Millionen Menschen"),
    ("es", "tres millones de euros", "3 millones de euros"),
    ("it", "due miliardi di euro", "due miliardi di euro"),
    # percent phrases stay words (text2num alone: "pour 100", "per 100", "por 100")
    ("fr", "deux virgule cinq pour cent", "2,5 pour cent"),
    ("it", "il cinque per cento", "il 5 per cento"),
    ("es", "el tres por ciento", "el 3 por ciento"),
    ("en", "five per cent", "5 per cent"),
])
def test_guards(lang, text, want):
    assert N.to_digits(text, lang) == want


@pytest.mark.parametrize(("lang", "text", "want"), [
    # ordinals and fractions stay words in es / fr / it / pt (text2num: "4º", "3ème", "1/12")
    ("es", "un cuarto de hora", "un cuarto de hora"),
    ("es", "el cuarto de baño", "el cuarto de baño"),
    ("es", "el quinto día", "el quinto día"),
    ("es", "el vigésimo quinto aniversario", "el vigésimo quinto aniversario"),
    ("es", "un doceavo", "un doceavo"),
    ("es", "tres cuartos", "3 cuartos"),
    ("es", "cuarenta y cinco minutos", "45 minutos"),
    ("fr", "la troisième fois", "la troisième fois"),
    ("fr", "le vingtième siècle", "le vingtième siècle"),
    ("it", "un quarto d'ora", "un quarto d'ora"),
    ("it", "il terzo giorno", "il terzo giorno"),
    ("pt", "o quarto de hotel", "o quarto de hotel"),
    # cardinals as before, decimals included
    ("es", "veinte coma cinco", "20,5"),
    ("it", "il quinto di cento", "il quinto di 100"),
    # German keeps its ordinals: its own style
    ("de", "am vierten Juli", "am 4. Juli"),
])
def test_word_ordinals(lang, text, want):
    assert N.to_digits(text, lang) == want


def test_unsupported_language_and_missing_text2num(monkeypatch):
    assert N.to_digits("백오십", "ko") == "백오십"
    assert N.digit_groups(["cento", "cinquanta"], "ko") == []
    monkeypatch.setattr(N, "available", lambda: False)
    assert N.to_digits("cento cinquanta", "it") == "cento cinquanta"


def test_digit_groups_index_the_tokens():
    tokens = ["five", "per", "cent", "of", "one", "hundred", "and", "fifty", "people"]
    assert N.digit_groups(tokens, "en") == [(0, 1, "5"), (4, 8, "150")]


def test_digit_groups_keep_each_numbers_words():
    # the joining "e" inside "vinte e nove" also follows it: "29" is three words, not "vinte"
    tokens = ["ele", "mede", "vinte", "e", "nove", "e", "três", "quartos", "polegadas"]
    assert N.digit_groups(tokens, "pt") == [(2, 5, "29"), (6, 7, "3")]
    assert N.to_digits("vinte e nove e três quartos", "pt") == "29 e 3 quartos"
    tokens = ["one", "hundred", "and", "fifty", "people", "and", "two", "hundred", "and", "five", "cats"]
    assert N.digit_groups(tokens, "en") == [(0, 4, "150"), (6, 10, "205")]
    # no reading that fits: difflib's matching, as before
    assert N._aligned(["cento"], ["x"], "it") is None
    assert N._diffed(["cento", "cinquanta"], ["150"]) == [(0, 2, "150")]


@pytest.mark.parametrize(("lang", "text", "want"), [
    ("fr", "En deux mille treize, trois cents euros pour vingt et un hommes.", "En 2013, 300 euros pour 21 hommes."),
    ("it", "nel duemilatredici", "nel 2013"),
    ("pt", "cento e cinquenta pessoas", "150 pessoas"),
    ("es", "en mil novecientos treinta y seis", "en 1936"),
    # one word below 100, a round hundred or thousand: references write both
    ("fr", "trente ans, mille ans, quatre skieuses", "trente ans, mille ans, quatre skieuses"),
    ("de", "das Land der tausend Seen, dreizehn Tage", "das Land der tausend Seen, dreizehn Tage"),
    ("nl", "meer dan duizend jaar", "meer dan duizend jaar"),
    # read as two numbers, which text2num makes "18 38"
    ("en", "in eighteen thirty eight", "in eighteen thirty eight"),
    ("ja", "二十九日", "二十九日"),
])
def test_large_numbers(lang, text, want):
    assert N.to_digits(text, lang, large=True) == want


@pytest.mark.parametrize(("text", "want"), [
    ("천구백육십년대에", "1960년대에"),
    ("천구백육십 년대에 시작", "1960 년대에 시작"),
    ("인쇄물이 백오십에서 이백 장 만들어졌다", "인쇄물이 150에서 200 장 만들어졌다"),
    ("무려 삼십 마리에 달하는", "무려 30 마리에 달하는"),
    ("이천십이년에 칠십팔 개", "2012년에 78 개"),
    ("이십여 명이 이십사시간", "20여 명이 24시간"),
    ("십이월 이십일", "12월 20일"),
    ("이십일일에", "21일에"),
    ("천오백원짜리", "1500원짜리"),
    ("삼십 퍼센트가 사십대 여성", "30 퍼센트가 40대 여성"),
    ("백이십 킬로미터", "120 킬로미터"),
])
def test_korean_numbers(text, want):
    assert N.to_digits(text, "ko", large=True) == want
    assert N.to_digits(text, "ko") == text  # not `large`


@pytest.mark.parametrize("text", [
    "이 주 만에", "이삼십 명", "수백 명", "몇백 년", "이십만 명", "오백만 달러", "열세 마리", "십 년", "백 년",  # no such number
    "백일장에서", "이천시에", "천일염", "백사장에", "구천동", "천사가", "이백이 쓴", "사천왕", "백조", "천만에",  # words
    "이천 쌀", "이십 대학", "십이지장", "십자가", "오십보백보", "삼천리", "제이십회", "십오 분의 일", "오십 세기",
    "이백에서 왔다",  # a range needs its second number
])
def test_korean_words_that_hold_numerals_stay(text):
    assert N.to_digits(text, "ko", large=True) == text


def test_korean_number_groups():
    assert N.large_groups(["인쇄물이", "백오십에서", "이백", "장"], "ko") == [(1, 2, "150에서"), (2, 3, "200")]
    assert N.large_groups(["이십일일에", "갔다"], "ko") == [(0, 1, "21일에")]
    assert N.large_groups([], "ko") == N.large_groups(["갔다"], "ko") == []


@pytest.mark.parametrize(("text", "want"), [
    ("布满了七十多颗剃刀", "布满了70多颗剃刀"), ("另外三十四起过热", "另外34起过热"), ("总计三十三万人中只有六千人", "总计33万人中只有6000人"),
    ("一万两千五百元", "12500元"), ("一万零五百人", "10500人"), ("一千零五十人", "1050人"), ("十三亿人", "13亿人"),
    ("数量不足四万。", "数量不足4万。"), ("除以十二，得到", "除以12，得到"), ("二十五到三十个", "25到30个"), ("五到十五岁", "5到15岁"),
    ("两千零二年", "2002年"), ("于二零一一年八月完工", "于2011年8月完工"), ("一九四零年八月十五日", "1940年8月15日"),
    ("始于十月份", "始于10月份"), ("七月一日", "7月1日"), ("二十世纪六十年代", "20世纪60年代"), ("长达六十年的", "长达60年的"),
    ("二十年前", "20年前"), ("天使二零零六将", "天使2006将"), ("一一七名选手", "117名选手"), ("M十六步枪", "M16步枪"),
    ("占百分之二十。", "占20%。"), ("百分之三点五", "3.5%"), ("三点五公里", "3.5公里"), ("零点五米", "0.5米"), ("三点五亿美元", "3.5亿美元"),
    ("晚上十点到十一点之间", "晚上10点到11点之间"), ("十点半", "10点半"), ("三点十五分", "3点15分"), ("三点五分", "3点5分"),
    ("新版五元和一百元纸币", "新版5元和100元纸币"), ("高達百分之五十一", "高達51%"),
])
def test_chinese_numbers(text, want):
    assert N.to_digits(text, "zh", large=True) == want
    assert N.to_digits(text, "zh") == text  # not `large`


@pytest.mark.parametrize("text", [
    "三个人", "六名学生", "十多年", "三四十人", "十五六岁", "二百五", "百姓", "数百人", "几十名", "二十几个", "第十五届",  # no such number
    "十分重要", "万一", "千万不要", "一二三四五", "七七八八", "三三两两", "九一八事变", "二氧化碳", "二元运算", "一点也不",  # words
    "星期三", "周二", "三月里", "二十四节气", "十二指肠", "九十九朵玫瑰", "三点建议", "两点一线", "百分之百", "一公里",
    "三分之二", "二十分之一", "二十九又四分之三英寸", "不怕一万，就怕万一",
    "嘉庆八年八月", "开元二十五年去世", "乾隆二十一年以同知", "正月十五日", "八月十五", "农历四月五日",  # another calendar
])
def test_chinese_words_that_hold_numerals_stay(text):
    assert N.to_digits(text, "zh", large=True) == text


def test_chinese_number_groups():
    assert N.large_groups(["一九四", "零年", "八月", "十五", "日"], "zh") == [(0, 2, "1940年"), (2, 3, "8月"), (3, 4, "15")]
    assert N.large_groups([], "zh") == N.large_groups(["你好"], "zh") == []


def test_whisper_digits_merges_words():
    words = [M.WhisperWord(" Ha", 0.0, 0.2, 0.9), M.WhisperWord(" pagato", 0.2, 0.6, 0.8),
             M.WhisperWord(" cento", 0.6, 0.9, 0.7), M.WhisperWord(" cinquanta", 0.9, 1.4, 0.5),
             M.WhisperWord(" euro.", 1.4, 1.8, 0.9)]
    out = M.WhisperTranscript(" Ha pagato cento cinquanta euro.", "it", None, -0.2, 0.01, words)
    got = M.whisper_digits(out)
    assert got.text == " Ha pagato 150 euro."
    assert [(w.text, w.start, w.end) for w in got.words] == [
        (" Ha", 0.0, 0.2), (" pagato", 0.2, 0.6), (" 150", 0.6, 1.4), (" euro.", 1.4, 1.8)]
    assert got.words[2].probability == pytest.approx(0.6)
    plain = M.WhisperTranscript(" Ha pagato euro.", "it", None, -0.2, 0.01, words[:2])
    assert M.whisper_digits(plain) is plain


@pytest.mark.parametrize(("text", "lang", "want"), [
    ("En deux милли-cinq.", "fr", "мил"),
    ("Straße, 1º, 5 µs", "de", ""),
    ("გამარჯობა, hello", "ka", ""),
    ("hello Привет", "ka", "Привет"),
    ("anything 東京", "ja", ""),  # not checked
])
def test_foreign_letters(text, lang, want):
    assert N.foreign_letters(text, lang) == want


def test_swedish_numbers_nobody_writes_as_words_become_digits():
    for word, value in (("femtiotre", 53), ("tjugoen", 21), ("nittonhundrafyrtio", 1940), ("etthundraen", 101), ("hundrafem", 105),
                        ("trehundrafemtiosju", 357), ("tvåtusentjugosex", 2026), ("tusenfyrahundra", 1400), ("tiotusen", 10_000),
                        ("etthundratjugotusen", 120_000), ("tvåhundraoch", None), ("sex", 6), ("sextio", 60), ("sexa", None), ("", None),
                        ("hundratal", None), ("ettusen", 1000), ("trettiotolv", None), ("hundrahundra", None), ("tusen", 1000)):
        assert N._sv_number(word) == value, word
    tokens = ["Cuomo,", "femtiotre,", "förlorade", "sju", "av", "tjugofem", "matcher", "nittonhundrafyrtio", "och", "åttahundra,", "trettio,", "tusen"]
    assert N.large_groups(tokens, "sv") == [(1, 2, "53,"), (5, 6, "25"), (7, 8, "1940")]
    ages = ["under", "nittonhundratjugotalet", "till", "Trettonhundratalets.", "hundratals", "tusentals", "tjugotalet", "tvåtusentalet", "hundratalet"]
    assert N.large_groups(ages, "sv") == [(1, 2, "1920-talet"), (3, 4, "1300-talets."), (7, 8, "2000-talet")]
    assert N.to_digits("I tjugotre år.", "sv", large=True) == "I 23 år."
    assert N.large_groups([], "sv") == [] == N.large_groups(["tiotusenfemhundra", "tvåhundratalet"], "sv")[1:]
