"""Context-aware lexicon matching: the rule engine (one test per rule key / context, on a
synthetic lexicon), the shipped lexicons per language (negative cases from the review
findings) and the data invariants of data/lexicons/*.json."""

from __future__ import annotations

import json
import unicodedata

import pytest

from audioanalizer.config import DATA_DIR
from audioanalizer.text.lexicons import Lexicons, Tok
from audioanalizer.text.tokenize import normalize, tokenize

LEX = Lexicons(DATA_DIR)


def plain(text: str) -> list[Tok]:
    """Whitespace tokens without timings (punctuation stays attached)."""
    return [Tok(w) for w in text.split()]


def timed(*spec: tuple) -> list[Tok]:
    """(text, start_sec, end_sec[, pos]) per token."""
    return [Tok(s[0], s[1], s[2], s[3] if len(s) > 3 else None) for s in spec]


def tagged(*spec: tuple[str, str | None]) -> list[Tok]:
    """(text, pos) per token, no timings: segmenter output for ja / zh."""
    return [Tok(t, pos=p) for t, p in spec]


def fillers(toks: list[Tok], lang: str, lex: Lexicons = LEX, **kw) -> list[str]:
    return [e for _, _, e in lex.find_fillers(toks, lang, **kw)]


def corrections(toks: list[Tok], lang: str, lex: Lexicons = LEX, **kw) -> list[str]:
    return [e for _, _, e in lex.find_corrections(toks, lang, **kw)]


# ============================================================================ rule engine

_RULES = {
    "pb": {"all_of": ["pause_before"]},
    "pa": {"all_of": ["pause_after"]},
    "ci": {"all_of": ["clause_initial"]},
    "uf": {"all_of": ["utterance_final"]},
    "ti": {"all_of": ["turn_initial"]},
    "ai": {"all_of": ["answer_initial"]},
    "q": {"all_of": ["question"]},
    "solo": {"all_of": ["standalone"]},
    "long": {"all_of": ["prolonged"]},
    "rep": {"all_of": ["repeated"]},
    "bf": {"all_of": ["before_filler"]},
    "echo": {"all_of": ["repair_echo"]},
    "na": {"not_after": ["blocker"]},
    "nb": {"not_before": ["blocker"]},
    "tag": {"pos_required": ["感動詞-フィラー"]},
    "npos": {"next_pos_excluded": ["n"]},
    "either": {"any_of": ["utterance_final", "repeated"]},
    "never": {"none_of": ["utterance_final"]},
    "multi word": {"all_of": ["utterance_final"]},
}


def _write(tmp_path, name: str, data: dict) -> Lexicons:
    d = tmp_path / "lexicons"
    d.mkdir(exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return Lexicons(tmp_path)


@pytest.fixture
def rlex(tmp_path) -> Lexicons:
    entries = [*_RULES, "um", "multi"]
    return _write(tmp_path, "fillers", {"en": entries, "_rules": {"en": _RULES}})


def test_flat_lists_keep_every_entry(rlex):
    assert set(rlex.fillers("en")) == {*_RULES, "um", "multi"}
    assert set(LEX.fillers("ko")) >= {"음", "그", "저"}  # rules never hide entries


def test_entry_without_rule_always_counts(rlex):
    assert fillers(plain("a um b"), "en", rlex) == ["um"]


def test_pause_before(rlex):
    assert fillers(timed(("a", 0.0, 0.2), ("pb", 0.5, 0.7), ("b", 0.8, 1.0)), "en", rlex) == ["pb"]
    assert fillers(timed(("a", 0.0, 0.2), ("pb", 0.3, 0.5), ("b", 0.6, 0.8)), "en", rlex) == []
    assert fillers(plain("a, pb b"), "en", rlex) == ["pb"]  # written break, no timings
    assert fillers(plain("a- pb b"), "en", rlex) == ["pb"]  # cut-off
    assert fillers(plain("pb b"), "en", rlex) == ["pb"]  # utterance edge
    assert fillers(plain("a pb b"), "en", rlex) == []
    assert fillers(plain("a' pb b"), "en", rlex) == []  # apostrophes and quotes are no break


def test_pause_threshold_comes_from_the_caller(rlex):
    toks = timed(("a", 0.0, 0.2), ("pb", 0.5, 0.7))
    assert fillers(toks, "en", rlex, pause_min_sec=0.25) == ["pb"]
    assert fillers(toks, "en", rlex, pause_min_sec=0.5) == []


def test_pause_after(rlex):
    assert fillers(timed(("pa", 0.0, 0.2), ("b", 0.6, 0.8)), "en", rlex) == ["pa"]
    assert fillers(timed(("pa", 0.0, 0.2), ("b", 0.3, 0.5)), "en", rlex) == []
    assert fillers(plain("a pa… b"), "en", rlex) == ["pa"]
    assert fillers(plain("a pa"), "en", rlex) == ["pa"]  # utterance edge
    assert fillers(plain("a pa b"), "en", rlex) == []


def test_clause_initial_needs_punctuation_not_a_pause(rlex):
    assert fillers(plain("ci a"), "en", rlex) == ["ci"]
    assert fillers(plain("a. ci b"), "en", rlex) == ["ci"]
    assert fillers(timed(("a", 0.0, 0.2), ("ci", 1.0, 1.2)), "en", rlex) == []


def test_utterance_final(rlex):
    assert fillers(plain("a uf"), "en", rlex) == ["uf"]
    assert fillers(plain("uf a"), "en", rlex) == []


def test_turn_initial(rlex):
    assert fillers(plain("ti a"), "en", rlex, turn_initial=True) == ["ti"]
    assert fillers(plain("ti a"), "en", rlex, turn_initial=False) == []
    assert fillers(plain("a ti"), "en", rlex, turn_initial=True) == []


def test_answer_initial(rlex):
    assert fillers(plain("ai a"), "en", rlex, after_other_question=True) == ["ai"]
    assert fillers(plain("ai a"), "en", rlex, after_other_question=False) == []
    assert fillers(plain("ai a"), "en", rlex, turn_initial=False, after_other_question=True) == []


def test_question(rlex):
    assert fillers(plain("a q"), "en", rlex, is_question=True) == ["q"]
    assert fillers(plain("a q"), "en", rlex, is_question=False) == []


def test_standalone(rlex):
    assert fillers(plain("solo."), "en", rlex) == ["solo"]
    assert fillers(plain("solo solo"), "en", rlex) == ["solo", "solo"]
    assert fillers(plain("solo a"), "en", rlex) == []


def test_prolonged(rlex):
    # "long" has one syllable: prolonged above 2 x 0.2 s
    toks = timed(("a", 0.0, 0.2), ("long", 0.3, 0.8), ("b", 0.85, 1.0))
    assert fillers(toks, "en", rlex, median_syllable_sec=0.2) == ["long"]
    assert fillers(toks, "en", rlex, median_syllable_sec=0.3) == []
    assert fillers(toks, "en", rlex, median_syllable_sec=None) == []  # unknown: cannot fire
    assert fillers(plain("a long b"), "en", rlex, median_syllable_sec=0.2) == []  # no timings


def test_repeated_counts_the_first_of_the_pair(rlex):
    assert rlex.find_fillers(plain("rep rep a"), "en") == [(0, 1, "rep")]
    assert fillers(plain("rep a rep"), "en", rlex) == []


def test_before_filler_sees_counted_hits_only(rlex):
    assert fillers(plain("bf um a"), "en", rlex) == ["bf", "um"]
    assert fillers(plain("bf bf um"), "en", rlex) == ["bf", "bf", "um"]
    assert fillers(plain("bf pb a"), "en", rlex) == []  # pb does not count here


def test_repair_echo(rlex):
    assert fillers(plain("to the echo the store"), "en", rlex) == ["echo"]
    assert fillers(plain("to the echo a store"), "en", rlex) == []


def test_not_after_applies_without_a_break(rlex):
    assert fillers(plain("blocker na"), "en", rlex) == []
    assert fillers(plain("blocker, na"), "en", rlex) == ["na"]
    assert fillers(plain("a na"), "en", rlex) == ["na"]


def test_not_before_applies_without_a_break(rlex):
    assert fillers(plain("nb blocker"), "en", rlex) == []
    assert fillers(plain("nb, blocker"), "en", rlex) == ["nb"]
    assert fillers(plain("nb a"), "en", rlex) == ["nb"]


def test_pos_required(rlex):
    assert fillers(tagged(("tag", "感動詞,フィラー,*,*"), ("a", None)), "en", rlex) == ["tag"]
    assert fillers(tagged(("tag", "感動詞-フィラー"), ("a", None)), "en", rlex) == ["tag"]
    assert fillers(tagged(("tag", "連体詞"), ("a", None)), "en", rlex) == []
    assert fillers(tagged(("tag", None), ("a", None)), "en", rlex) == []  # no tag fails


def test_next_pos_excluded(rlex):
    assert fillers(tagged(("npos", None), ("a", "nr")), "en", rlex) == []  # jieba noun tags
    assert fillers(tagged(("npos", None), ("a", "v")), "en", rlex) == ["npos"]
    assert fillers(tagged(("npos", None), ("a", None)), "en", rlex) == ["npos"]


def test_any_of_and_none_of(rlex):
    assert fillers(plain("a either"), "en", rlex) == ["either"]
    assert fillers(plain("either either a"), "en", rlex) == ["either"]
    assert fillers(plain("either a"), "en", rlex) == []
    assert fillers(plain("never a"), "en", rlex) == ["never"]
    assert fillers(plain("a never"), "en", rlex) == []


def test_rejected_long_entry_falls_back_to_shorter(rlex):
    assert rlex.find_fillers(plain("a multi word"), "en") == [(1, 3, "multi word")]
    assert rlex.find_fillers(plain("multi word a"), "en") == [(0, 1, "multi")]


def test_punctuation_tokens_mark_breaks_and_spans_use_caller_indices(rlex):
    toks = [Tok("a"), Tok("，"), Tok("pb"), Tok("b")]
    assert rlex.find_fillers(toks, "en") == [(2, 3, "pb")]


def test_default_rule_and_repair_merging(tmp_path):
    lex = _write(tmp_path, "correction_markers", {
        "_default_rule": {"all_of": ["pause_before"]},
        "en": ["fix", "redo", "own"],
        "_rules": {"en": {"own": {"all_of": ["utterance_final"]}}},
    })
    assert corrections(plain("a, fix b"), "en", lex) == ["fix"]
    assert corrections(plain("a fix b"), "en", lex) == []  # default rule applies
    assert corrections(plain("a own"), "en", lex) == ["own"]  # own rule replaces it
    # within 2 tokens: one repair, reported by its first marker
    assert lex.find_corrections(plain("a, fix, b c, redo d"), "en") == [(1, 5, "fix")]
    far = plain("a, fix, b c d, redo e")
    assert corrections(far, "en", lex) == ["fix", "redo"]
    close_in_time = timed(("a,", 0.0, 0.2), ("fix,", 0.3, 0.5), ("b", 0.5, 0.6), ("c", 0.6, 0.7),
                          ("d,", 0.7, 0.8), ("redo", 0.9, 1.0))
    assert corrections(close_in_time, "en", lex) == ["fix"]


@pytest.mark.parametrize("rule, message", [
    ({"any_off": ["pause_after"]}, "unknown rule keys"),
    ({"any_of": ["pause"]}, "unknown contexts"),
    ({"not_after": "the"}, "list of strings"),
])
def test_invalid_rules_are_rejected(tmp_path, rule, message):
    lex = _write(tmp_path, "fillers", {"en": ["um"], "_rules": {"en": {"um": rule}}})
    with pytest.raises(ValueError, match=message):
        lex.find_fillers(plain("um"), "en")


def test_rule_for_a_missing_entry_is_rejected(tmp_path):
    lex = _write(tmp_path, "fillers", {"en": ["um"], "_rules": {"en": {"uh": {}}}})
    with pytest.raises(ValueError, match="not entries"):
        lex.find_fillers(plain("um"), "en")


def test_invalid_question_rule_is_rejected(tmp_path):
    lex = _write(tmp_path, "question_markers",
                 {"ko": ["니까"], "_rules": {"ko": {"니까": {"prev_final": ["ᄇ"]}}}})
    with pytest.raises(ValueError, match="final consonants"):
        lex.is_question("합니까", "ko")


def test_no_lexicon_no_hits():
    assert LEX.find_fillers(plain("um uh"), "xx") == []
    assert LEX.find_corrections(plain("I mean"), "xx") == []
    assert LEX.find_fillers([], "en") == []


# ============================================================================ shipped data


def _keys(entries: list[str], lang: str) -> set[tuple[str, ...]]:
    return {tuple(normalize(t) for t in tokenize(e, lang)) for e in entries}


def test_every_shipped_rule_is_valid():
    for name, entries in (("fillers", LEX.fillers), ("correction_markers", LEX.correction_markers)):
        for lang in LEX.languages():
            assert set(LEX.context_rules(name, lang)) == set(entries(lang))
    for lang in LEX.languages():
        LEX.is_question("x", lang)  # parses the question rules


def test_a_phrase_lives_in_one_counted_lexicon():
    for lang in LEX.languages():
        shared = _keys(LEX.fillers(lang), lang) & _keys(LEX.correction_markers(lang), lang)
        assert not shared, (lang, shared)
    assert "I mean" in LEX.correction_markers("en") and "I mean" not in LEX.fillers("en")
    assert "아니" in LEX.correction_markers("ko") and "아니" not in LEX.fillers("ko")


def test_fillers_that_are_also_backchannels_never_count_standalone():
    for lang in LEX.languages():
        rules = LEX.context_rules("fillers", lang)
        for entry in set(LEX.fillers(lang)) & set(LEX.backchannels(lang)):
            assert "standalone" in rules[entry].none_of, (lang, entry)
    assert fillers(plain("음."), "ko") == []
    assert fillers(plain("음 그러니까,"), "ko") == ["음", "그러니까"]
    assert fillers(tagged(("嗯", "e")), "zh") == []
    assert fillers(tagged(("嗯", "e"), ("我", "r")), "zh") == ["嗯"]


def test_stopwords_are_single_normalized_tokens():
    # a multi-token entry would never match: keywords are single tokens
    for lang in ("en", "ko", "es", "fr", "de", "pt", "it"):
        words = LEX.stopwords(lang)
        assert len(words) == len(set(words)) > 50, lang
        for w in words:
            assert tokenize(w, lang) == [w] and normalize(w) == w, (lang, w)
    assert {"the", "you"} <= set(LEX.stopwords("en")) and "그" in LEX.stopwords("ko")


def test_no_compatibility_jamo_endings():
    for entry in LEX.question_markers("ko")["final"]:
        assert not any(0x3131 <= ord(ch) <= 0x318E for ch in entry), entry
        assert unicodedata.normalize("NFKC", entry) == entry


# ============================================================================ fillers


def test_ko_fillers_need_context():
    assert fillers(plain("그 사람이 어제 왔어요"), "ko") == []  # determiner
    assert fillers(plain("저 학생이에요"), "ko") == []  # pronoun
    assert fillers(plain("뭐 먹을래?"), "ko", is_question=True) == []  # wh-word
    assert fillers(plain("이제 시작하겠습니다"), "ko") == []
    assert fillers(plain("끝났어 이제"), "ko") == []  # postposed adverb, not a pause
    assert fillers(plain("국이 약간 짜요"), "ko") == []
    assert fillers(plain("방금 막 도착했어요"), "ko") == []
    assert fillers(plain("비가 와요 그러니까 우산 가져가세요"), "ko") == []  # conjunction
    assert fillers(plain("아니 안 갔어요"), "ko") == []  # 아니 is not a filler at all
    assert fillers(plain("그, 그게요"), "ko") == ["그"]
    assert fillers(plain("뭐, 그냥 그래요"), "ko") == ["뭐"]
    assert fillers(plain("그 음 사람이"), "ko") == ["그", "음"]  # followed by another filler


def test_ko_repeated_determiner_counts_once():
    # the review's fixture: in "그 그 사람이" only the first 그 is a filler
    toks = timed(("음", 0.0, 0.3), ("어", 0.5, 0.7), ("그", 1.0, 1.2), ("그", 1.4, 1.6),
                 ("사람이", 1.8, 2.4), ("어제", 2.6, 3.0), ("회의에", 3.2, 3.8), ("왔어요.", 4.0, 4.6))
    assert LEX.find_fillers(toks, "ko") == [(0, 1, "음"), (1, 2, "어"), (2, 3, "그")]


def test_ko_timing_pause_and_prolongation():
    paused = timed(("그", 0.0, 0.2), ("사람이", 0.6, 1.0))
    assert fillers(paused, "ko") == ["그"]
    drawn_out = timed(("그", 0.0, 0.7), ("사람이", 0.75, 1.1))
    assert fillers(drawn_out, "ko", median_syllable_sec=0.2) == ["그"]
    assert fillers(drawn_out, "ko", median_syllable_sec=None) == []


def test_ko_yeah_answer_is_not_a_filler():
    assert fillers(plain("어, 내일 가"), "ko", after_other_question=True) == []
    assert fillers(plain("어"), "ko") == []  # whole utterance: a backchannel
    assert fillers(plain("그래서 어 내일 가"), "ko") == ["어"]


def test_en_fillers_need_context():
    assert fillers(plain("I like it"), "en") == []
    assert fillers(plain("It looks like rain"), "en") == []
    assert fillers(plain("He was like, no way"), "en") == []  # quotative
    assert fillers(plain("It was, like, 20"), "en") == ["like"]
    assert fillers(plain("You're right"), "en") == []
    assert fillers(plain("Turn right at the light"), "en") == []
    assert fillers(plain("What kind of car is it"), "en") == []
    assert fillers(plain("I'm kind of tired"), "en") == ["kind of"]
    assert fillers(plain("Do you know him"), "en") == []
    assert fillers(plain("It was hard, you know."), "en") == ["you know"]
    assert fillers(plain("That's what I mean"), "en") == []  # a repair marker, not a filler
    assert fillers(plain("Okay so let's start"), "en") == ["okay so"]
    assert fillers(plain("It's okay so we can go"), "en") == []


def test_ja_fillers_use_pos_tags():
    assert fillers(tagged(("その", "連体詞"), ("時", "名詞-普通名詞"), ("は", "助詞")), "ja") == []
    assert fillers(tagged(("あの", "連体詞"), ("人", "名詞-普通名詞")), "ja") == []
    assert fillers(tagged(("あの", "感動詞-フィラー"), ("今日", "名詞")), "ja") == ["あの"]
    assert fillers(tagged(("まあ", "副詞"), ("いい", "形容詞")), "ja") == []
    assert fillers(tagged(("なんか", "感動詞-フィラー"), ("変", "形状詞")), "ja") == ["なんか"]
    assert fillers(tagged(("えっと", "感動詞-フィラー"), ("明日", "名詞")), "ja") == ["えっと"]
    assert fillers(tagged(("えーと", None), ("明日", None)), "ja") == ["えーと"]
    assert fillers(tagged(("うーん", None), ("そう", None)), "ja") == ["うーん"]


def test_zh_fillers_on_segmenter_tokens():
    assert fillers(tagged(("这个", "r"), ("问题", "n"), ("很", "d"), ("重要", "a")), "zh") == []
    assert fillers(tagged(("这个", "r"), ("很", "d"), ("重要", "a")), "zh") == []
    assert fillers(tagged(("这个，", "r"), ("我", "r"), ("觉得", "v")), "zh") == ["这个"]
    assert fillers(tagged(("这个", "r"), ("这个", "r"), ("问题", "n")), "zh") == ["这个"]
    assert fillers(tagged(("先", "d"), ("吃饭", "v"), ("然后", "c"), ("去", "v")), "zh") == []
    assert fillers(tagged(("当然", "d"), ("后来", "t"), ("他", "r"), ("走", "v")), "zh") == []
    assert fillers(tagged(("他", "r"), ("就是", "d"), ("老师", "n")), "zh") == []
    assert fillers(tagged(("就是，", "d"), ("我", "r"), ("觉得", "v")), "zh") == ["就是"]


def test_zh_fillers_never_match_character_ngrams():
    # 成就 + 是 in one-character fallback tokens: no 就是 across the word boundary
    assert fillers(plain("他 的 成 就 是， 很 大"), "zh") == []
    assert fillers(plain("嗯 我 觉得"), "zh") == ["嗯"]  # one-character entries still match


def test_zh_traditional_fillers():
    toks = tagged(("那個，", "r"), ("然後，", "c"), ("這個，", "r"), ("問題", "n"))
    assert fillers(toks, "zh") == ["那個", "然後", "這個"]
    simplified = tagged(("那个，", "r"), ("然后，", "c"), ("这个，", "r"), ("问题", "n"))
    assert fillers(simplified, "zh") == ["那个", "然后", "这个"]


def test_es_fillers_need_context():
    assert fillers(plain("Este libro es bueno"), "es") == []
    assert fillers(plain("Este... no sé"), "es") == ["este"]
    assert fillers(plain("Bueno, vamos"), "es") == ["bueno"]
    assert fillers(plain("Bueno."), "es") == []  # a whole answer
    assert fillers(plain("Digamos la verdad"), "es") == []
    assert fillers(plain("Es, digamos, complicado"), "es") == ["digamos"]
    assert fillers(plain("Pues, no sé"), "es") == ["pues"]


def test_fr_fillers_need_context():
    assert fillers(plain("Ce genre de film"), "fr") == []
    assert fillers(plain("C'est genre trop bien"), "fr") == ["genre"]
    assert fillers(plain("En fait, je crois"), "fr") == ["en fait"]
    assert fillers(plain("Je pense en fait que oui"), "fr") == []


def test_de_fillers_need_context():
    assert fillers(plain("Ich habe also recht"), "de") == []
    assert fillers(plain("Also, ich weiß nicht"), "de") == ["also"]
    assert fillers(plain("Halt!"), "de") == []
    assert fillers(plain("Das ist halt so"), "de") == ["halt"]
    assert fillers(plain("Das ist quasi unmöglich"), "de") == []
    assert fillers(plain("Das ist quasi, ja"), "de") == ["quasi"]


# ============================================================================ corrections


def test_ko_corrections():
    assert corrections(plain("이건 문제가 아니라 기회입니다"), "ko", turn_initial=False) == []
    assert corrections(plain("제가 아니고 팀장님이 하셨어요"), "ko", turn_initial=False) == []
    assert corrections(plain("아니 그게 아니라 내일이에요"), "ko") == []  # opens the turn: an answer
    paused = timed(("월요일이", 0.0, 0.5), ("아니라", 1.0, 1.4), ("화요일이에요", 1.5, 2.2))
    assert corrections(paused, "ko", turn_initial=False) == ["아니라"]
    # one repair, not two ('아니' + '그게 아니라')
    assert corrections(plain("내일요, 아니, 그게 아니라 모레요"), "ko") == ["아니"]


def test_en_corrections():
    assert corrections(plain("Sorry I'm late"), "en") == []
    assert corrections(plain("Sorry I'm late"), "en", turn_initial=False) == []
    assert corrections(plain("I'd rather not"), "en") == []
    assert corrections(plain("We need a correction to the invoice"), "en") == []
    assert corrections(plain("That's what I mean"), "en") == []
    assert corrections(plain("I mean, it's fine"), "en") == []  # opens the turn
    assert corrections(plain("Okay I mean it"), "en") == []
    assert corrections(plain("I went to the, sorry, the store"), "en") == ["sorry"]
    assert corrections(plain("On Monday, I mean Tuesday"), "en") == ["I mean"]


def test_ja_zh_corrections():
    toks = tagged(("いや、", "感動詞"), ("そう", "副詞"), ("じゃない", "助動詞"))
    assert corrections(toks, "ja") == []
    assert corrections(tagged(("明日、", "名詞"), ("いや、", "感動詞"), ("明後日", "名詞")), "ja") == ["いや"]
    assert corrections(tagged(("我", "r"), ("不是", "v"), ("学生", "n")), "zh") == []
    assert corrections(tagged(("明天，", "t"), ("不是，", "v"), ("后天", "t")), "zh") == ["不是"]
    assert corrections(tagged(("明天，", "t"), ("不對，", "v"), ("後天", "t")), "zh") == ["不對"]


def test_romance_german_corrections():
    assert corrections(plain("Digo la verdad"), "es") == []
    assert corrections(plain("El lunes, digo, el martes"), "es") == ["digo"]
    assert corrections(plain("plutôt bien"), "fr") == []
    assert corrections(plain("Lundi, ou plutôt mardi"), "fr") == ["ou plutôt"]
    assert corrections(plain("das heißt Haus"), "de") == []
    assert corrections(plain("Entschuldigung, ich bin spät"), "de", turn_initial=False) == []


# ============================================================================ questions


@pytest.mark.parametrize("text, lang", [
    # explicit statement punctuation wins over every ending
    ("저 지금 회사에 가요.", "ko"), ("그러니까요.", "ko"), ("아니.", "ko"), ("우리 언니.", "ko"),
    ("このスープは温かい。", "ja"), ("我在吃饭呢。", "zh"), ("这是我的嘛。", "zh"),
    ("我不知道为什么。", "zh"), ("就是嘛。", "zh"), ("मैं ठीक हूँ।", "hi"), ("ٹھیک ہے۔", "ur"),
    ("That's it!", "en"), ("So...", "en"),
    # unpunctuated statements whose endings look like question particles
    ("그건 우리 어머니", "ko"), ("생각해 보니", "ko"), ("아니", "ko"), ("제가 어제 했다니까", "ko"),
    ("그러니까", "ko"), ("비가 오니까", "ko"), ("아까", "ko"), ("그러니까요", "ko"),
    ("저는 내일 회사에 가요", "ko"), ("냄새가 나요", "ko"), ("우리 내일 만나요", "ko"),
    ("뭐 그냥 그래요", "ko"), ("뭔가", "ko"),
    ("今日は暖かい", "ja"), ("週末は映画とか", "ja"), ("なんか", "ja"), ("何か", "ja"),
    ("静かな", "ja"), ("何か食べたい", "ja"),
    ("还早呢", "zh"), ("我在吃饭呢", "zh"), ("没什么", "zh"), ("就这么", "zh"), ("就是嘛", "zh"),
    ("Porque eu quero", "pt"), ("Is it ready? I think so", "en"),
])
def test_not_a_question(text, lang):
    assert not LEX.is_question(text, lang)


@pytest.mark.parametrize("text, lang", [
    ("그거 했나요?", "ko"), ("그거 했나요", "ko"), ("언제까지 끝나나요", "ko"),
    ("인원은 충분한가요", "ko"), ("어떻게 생각하십니까", "ko"), ("같이 갈까", "ko"),
    ("뭐 먹을까요", "ko"), ("밥 먹었니", "ko"), ("뭐 하냐", "ko"), ("그런가", "ko"),
    ("왜 안 왔어", "ko"),
    ("そうですか", "ja"), ("行きますか", "ja"), ("明日行くかな", "ja"), ("そうかい", "ja"),
    ("何だっけ", "ja"),
    ("你去吗", "zh"), ("你去嗎", "zh"), ("你在干什么呢", "zh"), ("你在幹什麼呢", "zh"),
    ("为什么不去", "zh"), ("為什麼不去", "zh"),
    ("هل أنت بخير؟", "ar"), ("آپ کیسے ہیں؟", "ur"), ("Τι κάνεις;", "el"), ("Vraiment ?", "fr"),
    ("¿Vienes mañana", "es"), ("Really?!", "en"), ("「本当？」", "ja"),
    ("Did you finish the report", "en"), ("por que você foi", "pt"),
])
def test_a_question(text, lang):
    assert LEX.is_question(text, lang)


def test_greek_semicolon_is_a_question_only_in_greek():
    assert LEX.is_question("Τι κάνεις;", "el")
    assert not LEX.is_question("We stopped; then left", "en")


def test_question_needs_text():
    assert not LEX.is_question("", "ko") and not LEX.is_question("  ", None)
    assert LEX.is_question("Ok?", None)  # punctuation works without a lexicon


# ============================================================================ backchannels


@pytest.mark.parametrize("text, lang", [
    ("Uh-huh.", "en"), ("Uh huh", "en"), ("Uhhuh", "en"), ("Mm-hmm.", "en"), ("Mm hmm", "en"),
    ("I see.", "en"), ("Got it.", "en"), ("Yeah, yeah.", "en"), ("Okay, I see.", "en"),
    ("うんうん", "ja"), ("はい、はい", "ja"), ("对对对", "zh"), ("嗯嗯", "zh"), ("對", "zh"),
    ("네네", "ko"), ("네 네.", "ko"), ("Ja, ja.", "de"), ("D'accord.", "fr"),
])
def test_backchannel_text(text, lang):
    assert LEX.is_backchannel_text(text, lang)


def test_backchannel_segmenter_tokens_repeat_an_entry(monkeypatch):
    import audioanalizer.text.lexicons as lexicons_mod

    def jieba_like(text: str, lang: str | None = None, **kw) -> list[str]:
        return {"对对对": ["对对对"], "对": ["对"]}.get(text, list(text))

    monkeypatch.setattr(lexicons_mod, "tokenize", jieba_like)
    assert Lexicons(DATA_DIR).is_backchannel_text("对对对", "zh")


@pytest.mark.parametrize("text, lang", [
    ("Yes I sent it", "en"), ("I see the problem", "en"), ("好好学习", "zh"), ("", "en"),
    ("네 맞습니다", "ko"), ("uh", "en"),
])
def test_not_backchannel_text(text, lang):
    assert not LEX.is_backchannel_text(text, lang)
