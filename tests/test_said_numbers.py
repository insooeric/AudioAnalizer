"""Spelled numbers of Arabic, Armenian, Belarusian, Georgian, Kazakh and Uzbek as digits (text.said_numbers)."""

import pytest

from audioanalizer.text import numbers
from audioanalizer.text import said_numbers as N

WRITTEN = {
    "uz": {"oltmish yil": "60 yil", "yigirma beshta Dunlap": "25 ta Dunlap", "Ellik uch yoshli": "53 yoshli",
           "Bir ming toʻqqiz yuz qirqinchi yilning oʻn beshinchi avgustida": "1940-yilning 15-avgustida",
           "bir ming bir yuzinchi yilga": "1100-yilga", "yigirmadan ortiq": "20 dan ortiq", "o'ttiz ming": "30 ming",
           "sakkiz mingdan ortiq": "8000 dan ortiq", "o‘ninchi yilda": "10-yilda", "oʻttiz bir million": "31 million"},
    "kk": {"екі мың он бірінші жылдың": "2011 жылдың", "он бесінші тамызда": "15 тамызда", "жиырма пайызы": "20 пайызы",
           "жүз елуден екі жүзге дейін": "150-ден 200-ге дейін", "қырық мыңнан сәл": "40 мыңнан сәл", "Жетпістен астам": "70-тен астам",
           "бір мың тоғыз жүз алпысыншы жылдары": "1960 жылдары", "жиырма бірінші ғасыр": "21-ғасыр", "он агент бөлуі": "10 агент бөлуі",
           "қырық бесі жарыста": "45-і жарыста", "алты мың адам": "6000 адам", "жүз он жеті": "117", "тоқсан жеті, отыз": "97, 30",
           "жиырма бесінші наурыз": "25 наурыз", "қырқыншы жылы": "40 жылы", "оннан астам": "10-нан астам", "отыз миллион": "30 миллион"},
    "hy": {"յոթանասուն ութ առաջարկություն": "78 առաջարկություն", "չորս հարյուրերեքը պարբերաբար": "403-ը պարբերաբար",
           "հազար ինը հարյուր քառասուն": "1940", "Երկու հազար հինգ": "2005", "երկուազար երկու": "2002",
           "Հազայն հարյուր քառասուն": "1940", "տասնմեկ, տասներեք": "11, 13", "քսանհինգ։": "25։",
           "վաթսունականների ողջ": "60-ականների ողջ", "քսան երկրորդ դար": "22-րդ դար", "տաս հազար տարի": "10 հազար տարի",
           "երեսունից յոթ": "30-ից յոթ"},
    "ka": {"ათას ცხრაას ოთხმოცდაცხრა წელს": "1989 წელს", "ათასცხრას სამოცდაექვსი": "1966", "ოცდახუთი, ოცდაათ": "25, 30",
           "ათას ცხრას ოთხმოცდაცხრა": "1989", "ორი ათას ექვსი": "2006", "ორიათას შვიდი": "2007", "ათას რვა ასიანი": "1800-იანი",
           "სამოცდა შვიდი": "67", "ოცდაათამდე მდედრი": "30-ამდე მდედრი", "ათი ათასი წლის": "10 ათასი წლის",
           "ორას მეთხუთმეტე": "მე-215"},
    "be": {"сто сямнаццаць лыжніц": "117 лыжніц", "у тысяча дзевяцьсот шэсцьдзесят трэцім годзе": "у 1963 годзе",
           "тысяча дзевяцьсот дваццатых гадоў": "1920-х гадоў", "тысяча васьмі сотых гадоў": "1800-х гадоў",
           "пяцідзесяці трохгадовы": "53-гадовы", "шэсць тысяч выпадкаў": "6 тысяч выпадкаў", "пятнаццатага жніўня": "15 жніўня",
           "трыста трыццаць тысяч": "330 тысяч", "восем сот два": "802", "(дваццаць)": "(20)"},
    "ar": {"خمسة وأربعون من": "45 من", "مئة وسبعة عشر متزلجة": "117 متزلجة", "ألف وتسع مئة وثمانية وثمانون، توجب": "1988، توجب",
           "ثلاث مئة وثلاثون ألف": "330000", "ستة الاف": "6000", "ألفان وسبعة عشر.": "2017.", "مئة وخمسون ومئتان": "150 و200",
           "ألفان واحد عشر": "2011", "ثلاثة و عشرون سنة": "23 سنة", "أربع مئة": "400", "ثلاثمائة وخمس": "305",
           "عشرون مليون نسمة": "20 مليون نسمة"},
}
WORDS = {
    "uz": ["bir ikki", "yuz", "shu on ichida", "onda", "chet ellik sayyohlar", "birinchi", "yigirmanchi asrdagi", "besh million"],
    "kk": ["бір", "жүз", "мың теңге", "оны көрді", "онда болды", "бірінші", "бірінші тоқсан", "бесінші наурыз", "он сказал что", "бес миллион",
           "осы тоқсанда", "жиырмасыншы ғасыр", "он екінші және"],
    "hy": ["մեկ", "հարյուր տարի", "հազար", "քսան քանի", "Քսաներորդ դարի", "Հազայն օր", "երկրորդ"],
    "ka": ["ერთი", "ასი წელი", "მეათე ქარიშხალი", "სამოცდა", "ათასი", "ცხრას"],
    "be": ["адзін", "сто", "тысяча", "другога", "дваццатага стагоддзя", "пяць"],
    "ar": ["ثلاثة", "مئة", "الولايات الثلاث عشرة", "القرن التاسع عشر.", "ألف", "خمسة ملايين"],
}


@pytest.mark.parametrize("lang", sorted(WRITTEN))
def test_numbers_as_they_are_said_become_digits(lang):
    for said, written in WRITTEN[lang].items():
        assert numbers.to_digits(said, lang, large=True) == written, said


@pytest.mark.parametrize("lang", sorted(WORDS))
def test_small_numbers_scales_and_ordinals_stay(lang):
    for said in WORDS[lang]:
        assert numbers.to_digits(said, lang, large=True) == said
        assert N.groups(said.split(), lang) == []


def test_groups_are_sorted_and_apart_and_of_these_languages_alone():
    tokens = ["25", "yigirma", "besh", "va", "oʻn", "olti", "bir"]
    assert N.groups(tokens, "uz") == [(1, 3, "25"), (4, 6, "16")]
    assert N.groups(tokens, "tr") == [] == N.groups([], "uz")
    assert set(WRITTEN) == set(N.LANGUAGES)


@pytest.mark.parametrize("lang", sorted(N.LANGUAGES))
def test_no_word_is_read_two_ways_by_accident(lang):
    table = N._words(lang)
    assert all(word == N._key(word, lang) for word in table)
    assert all(kind in "ndHhTtmb" for w in table.values() for kind, _ in w.parts)
