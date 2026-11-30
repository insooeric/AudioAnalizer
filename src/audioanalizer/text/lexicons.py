"""Per-language lexicons (data/lexicons/*.json) and the context-aware matchers every stage
uses for fillers, self-corrections, backchannels and questions.

Files: fillers.json, backchannels.json, question_markers.json, correction_markers.json,
speaking_rate_norms.json. A language key (ISO 639-1) maps to the flat list of entries, which
fillers() / backchannels() / correction_markers() return unchanged. Keys starting with "_" are
meta keys: "_note" (documentation), "_rules" ({lang: {entry: rule}}), "_default_rule" (the
rule of every entry without its own) and, in question_markers.json, "_initial"
(utterance-initial interrogatives). A missing language yields empty lists; the stage then
reports the metric as skipped in `language_support`.

Context rules (fillers.json, correction_markers.json)
-----------------------------------------------------
A lexical hit is a token span whose normalised tokens equal an entry's, longest entry first;
when the rule of a longer entry rejects the hit, shorter entries at the same token are tried.
The hit counts when its rule passes.

A *break* between two tokens is punctuation at that word boundary (comma, full stop, dash,
a cut-off "-", ...; not apostrophes or quotes) or a word gap >= pause_min_sec when both
timings are known. The utterance's edges are breaks too (a segment edge stands in for a pause).
Rule keys (all optional; any other key is an error):

    any_of             [context]  at least one holds (absent: no licensing context needed)
    all_of             [context]  every one holds
    none_of            [context]  none holds
    not_after          [token]    the hit does not directly follow (with no break) one of these
    not_before         [token]    the hit is not directly followed by one of these
    pos_required       [tag]      the hit's first token has a POS tag starting with one of
                                  these ("," and "_" in tags read as "-"); no tag fails
    next_pos_excluded  [tag]      the hit is not directly followed by a token whose POS tag starts
                                  with one of these

Contexts:

    pause_before     a break right before the hit
    pause_after      a break right after the hit
    clause_initial   the hit opens the utterance or follows punctuation
    utterance_final  the hit ends the utterance
    turn_initial     the hit opens the speaker's turn (first token and turn_initial=True)
    answer_initial   turn_initial, and the turn opens right after another speaker's question
    question         the utterance is a question (is_question=True)
    standalone       the utterance is this entry and nothing else, once or repeated (a
                     backchannel such as "음." or "嗯 嗯", not a filler)
    prolonged        the hit's last token lasts more than PROLONGED_FACTOR x the speaker's
                     median one-syllable duration per syllable (needs both timings and
                     median_syllable_sec)
    repeated         the hit is immediately repeated ("그 그 사람": the first 그 only)
    before_filler    another counted hit of the same lexicon starts right after this one
    repair_echo      one of the REPAIR_ECHO_WINDOW_TOKENS tokens before the hit reappears in
                     the REPAIR_ECHO_WINDOW_TOKENS tokens after it (the repair repeats the
                     corrected words)

Question rules (question_markers.json "_rules", one per sentence-final ending)
------------------------------------------------------------------------------
    prev_final         [jamo]  (Hangul) the syllable before the ending has one of these final
                               consonants: 합니까 (ㅂ), 할까 (ㄹ), 했나요 (ㅆ), 인가요 (ㄴ)
    prev               [text]  the text before the ending ends with one of these
    not_suffix         [text]  the final word does not end with one of these
    min_prefix_chars   int     at least this many characters precede the ending
    with_any           [text]  the final sentence contains one of these
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from audioanalizer.text.syllables import count_syllables
from audioanalizer.text.tokenize import (
    SCRIPTIO_CONTINUA,
    norm_lang,
    normalize,
    segmenter_available,
    strip_punct,
    tokenize,
)

# A filler is "prolonged" above this multiple of the speaker's median syllable duration.
PROLONGED_FACTOR = 2.0
# repair_echo compares this many tokens before and after a correction marker.
REPAIR_ECHO_WINDOW_TOKENS = 3
# Correction hits at most this many tokens or seconds apart are one repair.
CORRECTION_MERGE_GAP_TOKENS = 2
CORRECTION_MERGE_GAP_SEC = 1.0

# Terminal punctuation, compared after NFKC (？ ﹖ -> ?, ！ -> !, ｡ -> 。, … -> ...).
_QUESTION_MARKS = frozenset("?؟‽⸮፧")  # Latin / CJK, Arabic-script, interrobang, Ethiopic
_GREEK_QUESTION_MARK = ";"  # U+037E normalises to ';', which ends a Greek question
_STATEMENT_MARKS = frozenset(".。!।॥۔።။։")  # ... danda, Urdu, Ethiopic, Myanmar, Armenian
_TERMINAL_MARKS = _QUESTION_MARKS | _STATEMENT_MARKS
# Punctuation that never marks a break between words.
_NON_BREAK_PUNCT = frozenset("'’‘\"“”„«»‹›")
_TRAILING_NON_WORD_RE = re.compile(r"\W*$")
_LEADING_NON_WORD_RE = re.compile(r"^\W*")
_HYPHENS_RE = re.compile(r"[-‐‑]")
# Hangul final consonants (jongseong) by index (syllable - U+AC00) % 28; 0 = none.
_JONGSEONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
    "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)  # fmt: skip

Span = tuple[int, int, str]


@dataclass
class Tok:
    """One token of an utterance, in time order, for context-aware lexicon matching."""

    text: str  # surface form as transcribed, punctuation attached ("like," / "그")
    start_sec: float | None = None  # word timing when the STT gave one
    end_sec: float | None = None
    pos: str | None = None  # segmenter part-of-speech tag (UniDic / jieba.posseg), else None

    @property
    def norm(self) -> str:
        """Matching key: punctuation stripped, normalised like every lexicon entry."""
        return normalize(strip_punct(self.text))


class Lexicons:
    """Per-language word lists and norms loaded from data/lexicons."""

    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "lexicons"
        self._raw: dict[str, dict] = {}
        self._cache: dict[tuple[str, str, str], object] = {}

    def _load_raw(self, name: str) -> dict:
        if name not in self._raw:
            p = self.dir / f"{name}.json"
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            self._raw[name] = data if isinstance(data, dict) else {}
        return self._raw[name]

    def _load(self, name: str) -> dict:
        """Language-keyed entries only ('_note', '_rules', ... are meta keys)."""
        return {k: v for k, v in self._load_raw(name).items() if not k.startswith("_")}

    def _list(self, name: str, lang: str | None) -> list[str]:
        v = self._load(name).get(norm_lang(lang), [])
        return list(v) if isinstance(v, list) else []

    def _cached(self, kind: str, name: str, lang: str | None, build: Callable[[], object]):
        key = (kind, name, norm_lang(lang))
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # --- word lists -------------------------------------------------------------------

    def fillers(self, lang: str | None) -> list[str]:
        return self._list("fillers", lang)

    def backchannels(self, lang: str | None) -> list[str]:
        return self._list("backchannels", lang)

    def stopwords(self, lang: str | None) -> list[str]:
        """Function words left out of keywords (stopwords.json)."""
        return self._list("stopwords", lang)

    def usual_words(self, lang: str | None) -> list[str]:
        """Words usual in a language that has no stopwords.json list (usual_words.json)."""
        return self._list("usual_words", lang)

    def correction_markers(self, lang: str | None) -> list[str]:
        return self._list("correction_markers", lang)

    def question_markers(self, lang: str | None) -> dict[str, list[str]]:
        """{'final': [...sentence-final endings...], 'initial': [...interrogatives...]}

        The JSON holds the final endings as a flat list per language and the initial
        markers under the meta key '_initial'.
        """
        initial = self._load_raw("question_markers").get("_initial", {})
        initial = initial.get(norm_lang(lang), []) if isinstance(initial, dict) else []
        return {"final": self._list("question_markers", lang), "initial": list(initial)}

    def rate_norms(self, lang: str | None) -> dict:
        v = self._load("speaking_rate_norms").get(norm_lang(lang), {})
        return dict(v) if isinstance(v, dict) else {}

    # --- coverage ---------------------------------------------------------------------

    def has_lexicon(self, lang: str | None) -> bool:
        """True if at least a filler lexicon exists for the language (tier C)."""
        return bool(self.fillers(lang))

    def languages_of(self, name: str) -> list[str]:
        """The languages with an entry in `name`.json."""
        return sorted(self._load(name))

    def languages(self) -> set[str]:
        langs: set[str] = set()
        for name in ("fillers", "backchannels", "question_markers", "correction_markers"):
            langs.update(self._load(name).keys())
        return langs

    # --- rules ------------------------------------------------------------------------

    def _per_lang_rules(self, name: str, lang: str | None) -> dict:
        rules = self._load_raw(name).get("_rules", {})
        rules = rules.get(norm_lang(lang), {}) if isinstance(rules, dict) else {}
        unknown = set(rules) - set(self._list(name, lang))
        if unknown:
            where = f"{name}.json _rules.{norm_lang(lang)}"
            raise ValueError(f"{where}: rules for words that are not entries: {sorted(unknown)}")
        return rules

    def context_rules(self, name: str, lang: str | None) -> dict[str, _Rule]:
        """Entry -> parsed context rule for fillers / correction_markers (validated)."""

        def build() -> dict[str, _Rule]:
            default = self._load_raw(name).get("_default_rule")
            own = self._per_lang_rules(name, lang)
            out = {}
            for entry in self._list(name, lang):
                obj = own.get(entry, default)
                out[entry] = _Rule.parse(obj, f"{name}.json {entry!r}") if obj else _ALWAYS
            return out

        return self._cached("rules", name, lang, build)

    def _question_rules(self, lang: str | None) -> list[tuple[str, _QuestionRule]]:
        def build() -> list[tuple[str, _QuestionRule]]:
            own = self._per_lang_rules("question_markers", lang)
            out = []
            for entry in self._list("question_markers", lang):
                where = f"question_markers.json {entry!r}"
                rule = _QuestionRule.parse(own[entry], where) if entry in own else _QuestionRule()
                if normalize(entry):
                    out.append((normalize(entry), rule))
            return out

        return self._cached("qrules", "question_markers", lang, build)

    def _phrases(
        self, name: str, lang: str | None, *, char_ngrams: bool
    ) -> dict[tuple[str, ...], str]:
        """Matching key -> entry.

        In ja / zh / th an entry also matches as one token, since a segmenter may keep it as
        one word in context ("えっと") while splitting it alone. Without a segmenter the
        entries tokenise into single characters; char_ngrams=False drops those keys, so an
        entry never matches across a word boundary (当然+后来 is not 然后).
        """

        def build() -> dict[tuple[str, ...], str]:
            entries = self._list(name, lang)
            if norm_lang(lang) not in SCRIPTIO_CONTINUA:
                return dict(PhraseMatcher(entries, lang).phrases)
            keep_split = char_ngrams or segmenter_available(norm_lang(lang))
            keys = dict(PhraseMatcher(entries, lang).phrases) if keep_split else {}
            for entry in entries:
                if normalize(entry):
                    keys.setdefault((normalize(entry),), entry)
            return keys

        return self._cached(f"phrases-{char_ngrams}", name, lang, build)

    # --- questions --------------------------------------------------------------------

    def is_question(self, text: str, lang: str | None) -> bool:
        """Whether an utterance ends as a question. The single implementation every stage uses.

        1. Explicit terminal punctuation at the end decides first: a question mark of any
           script (? ？ ؟ ‽; ';' in Greek) means True, a statement mark (. 。 ! … । ۔) False.
        2. Otherwise the final sentence (the text after the last terminal mark) is a question
           when it opens with '¿', ends with an unambiguous sentence-final ending of the
           language (question_markers.json, narrowed by '_rules'), or opens with one of the
           language's '_initial' interrogatives.
        Endings that also close common statements are not in the lexicon; telling those apart
        needs the final F0 contour, which this lexical test does not see.
        """
        lang = norm_lang(lang)
        body = unicodedata.normalize("NFKC", _strip_closers(text))
        if not body:
            return False
        trail = _TRAILING_NON_WORD_RE.search(body).group(0)
        if any(ch in _QUESTION_MARKS for ch in trail):
            return True
        if lang == "el" and _GREEK_QUESTION_MARK in trail:
            return True
        if any(ch in _STATEMENT_MARKS for ch in trail):
            return False
        final = _final_sentence(body).strip()
        if not final:
            return False
        if final.startswith("¿"):
            return True
        return self._has_final_ending(final, lang) or self._has_initial_marker(final, lang)

    def _has_final_ending(self, sentence: str, lang: str) -> bool:
        if lang in SCRIPTIO_CONTINUA:
            word = _compact(sentence)  # no reliable word boundaries: the whole sentence
        else:
            toks = [t for t in (_compact(t) for t in tokenize(sentence, lang)) if t]
            word = toks[-1] if toks else ""
        if not word:
            return False
        flat = _compact(sentence)
        return any(
            word.endswith(ending) and rule.allows(word, ending, flat)
            for ending, rule in self._question_rules(lang)
        )

    def _has_initial_marker(self, sentence: str, lang: str) -> bool:
        toks = [t for t in (normalize(strip_punct(t)) for t in tokenize(sentence, lang)) if t]
        for marker in self.question_markers(lang)["initial"]:
            key = [normalize(t) for t in tokenize(marker, lang)]
            if key and toks[: len(key)] == key:
                return True
        return False

    # --- backchannels -----------------------------------------------------------------

    def _backchannel_keys(self, lang: str | None) -> frozenset[tuple[str, ...]]:
        """Each entry as compact token tuples: as written, and split at internal hyphens."""

        def build() -> frozenset[tuple[str, ...]]:
            keys = set()
            for entry in self.backchannels(lang):
                toks = tokenize(entry, lang)
                whole = tuple(c for c in (_compact(t) for t in toks) if c)
                split = tuple(
                    c for t in toks for c in (_compact(p) for p in _HYPHENS_RE.split(t)) if c
                )
                keys.update(k for k in (whole, split) if k)
            return frozenset(keys)

        return self._cached("bc", "backchannels", lang, build)

    def is_backchannel_text(self, text: str, lang: str | None) -> bool:
        """True when the whole utterance is a sequence of backchannel lexicon entries.

        Tokens and entries are compared in the same compact form (NFKC, casefold, punctuation
        and hyphens removed: "Uh-huh" = "uh huh" = "uhhuh"); multi-word entries match as
        token n-grams ("I see", "got it"), and one token may repeat a one-token entry
        ("네네", "对对对" from a segmenter, "嗯嗯").
        Lexical test only. Whether the utterance really is a backchannel also depends on
        context (inside / bridging another speaker's turn, not right after that speaker's
        question, not itself a question); that is the caller's job.
        """
        toks = [t for t in (_compact(t) for t in tokenize(text, lang)) if t]
        keys = self._backchannel_keys(lang)
        if not toks or not keys:
            return False
        singles = [k[0] for k in keys if len(k) == 1]
        max_n = max(len(k) for k in keys)
        reach = [True] + [False] * len(toks)  # reach[i]: toks[:i] is a sequence of entries
        for i, tok in enumerate(toks):
            if not reach[i]:
                continue
            if any(_is_repetition(tok, s) for s in singles):
                reach[i + 1] = True
            for k in range(2, min(max_n, len(toks) - i) + 1):
                if tuple(toks[i : i + k]) in keys:
                    reach[i + k] = True
        return reach[-1]

    # --- fillers and self-corrections -------------------------------------------------

    def find_fillers(
        self,
        toks: list[Tok],
        lang: str | None,
        *,
        turn_initial: bool = True,
        after_other_question: bool = False,
        is_question: bool = False,
        pause_min_sec: float = 0.25,
        median_syllable_sec: float | None = None,
    ) -> list[tuple[int, int, str]]:
        """Filler spans over one utterance (a transcript segment), context rules applied.

        toks: the utterance's tokens in time order. turn_initial: toks[0] opens the
        speaker's turn. after_other_question: the turn opens right after another
        speaker's question. is_question: the utterance is a question.
        pause_min_sec: a word gap at least this long is a pause (needs both timings).
        median_syllable_sec: the speaker's median duration of one-syllable words, for
        "prolonged" rules (None: unknown, prolongation rules cannot fire).
        Returns non-overlapping (start, end, entry) token spans, end exclusive; entry is
        the lexicon entry as written in data/lexicons/fillers.json.
        ja / zh / th: pass word-segmenter tokens (tokenize_tagged, with POS); multi-character
        entries never match a run of single-character fallback tokens.
        """
        flags = _Flags(
            turn_initial, after_other_question, is_question, pause_min_sec, median_syllable_sec
        )
        scan = _Scan(toks, lang, flags)
        return scan.spans(self._match(scan, "fillers", lang, char_ngrams=False))

    def find_corrections(
        self,
        toks: list[Tok],
        lang: str | None,
        *,
        turn_initial: bool = True,
        after_other_question: bool = False,
        pause_min_sec: float = 0.25,
    ) -> list[tuple[int, int, str]]:
        """Self-correction (repair) marker spans over one utterance, context rules applied.

        Same arguments and return value as find_fillers. Hits at most
        CORRECTION_MERGE_GAP_TOKENS tokens or CORRECTION_MERGE_GAP_SEC apart are one repair:
        the merged span reports the entry of its first marker.
        """
        flags = _Flags(turn_initial, after_other_question, False, pause_min_sec, None)
        scan = _Scan(toks, lang, flags)
        hits = self._match(scan, "correction_markers", lang, char_ngrams=True)
        return scan.spans(scan.merge_repairs(hits))

    def _match(
        self, scan: _Scan, name: str, lang: str | None, *, char_ngrams: bool
    ) -> list[Span]:
        phrases = self._phrases(name, lang, char_ngrams=char_ngrams)
        if not phrases or not scan.norms:
            return []
        return scan.select(phrases, self.context_rules(name, lang))


class PhraseMatcher:
    """Greedy longest-first n-gram matcher over normalised token lists (no context rules)."""

    def __init__(self, phrases: list[str], lang: str | None):
        self.lang = lang
        self.phrases: dict[tuple[str, ...], str] = {}
        for p in phrases:
            toks = tuple(normalize(t) for t in tokenize(p, lang))
            if toks:
                self.phrases.setdefault(toks, p)
        self.max_n = max((len(k) for k in self.phrases), default=0)

    def __bool__(self) -> bool:
        return bool(self.phrases)

    def matches(self, tokens: list[str]) -> list[tuple[int, int, str]]:
        """Return (start, end, phrase) spans over `tokens` (already normalised)."""
        out: list[tuple[int, int, str]] = []
        i, n = 0, len(tokens)
        while i < n:
            hit = None
            for k in range(min(self.max_n, n - i), 0, -1):
                key = tuple(tokens[i : i + k])
                if key in self.phrases:
                    hit = (i, i + k, self.phrases[key])
                    break
            if hit:
                out.append(hit)
                i = hit[1]
            else:
                i += 1
        return out

    def single_tokens(self) -> set[str]:
        return {k[0] for k in self.phrases if len(k) == 1}


# ============================================================================ context rules


@dataclass(frozen=True)
class _Flags:
    turn_initial: bool
    after_other_question: bool
    is_question: bool
    pause_min_sec: float
    median_syllable_sec: float | None


@dataclass(frozen=True)
class _Rule:
    """One entry's context rule (vocabulary in the module docstring)."""

    any_of: tuple[str, ...] = ()
    all_of: tuple[str, ...] = ()
    none_of: tuple[str, ...] = ()
    not_after: frozenset[str] = frozenset()
    not_before: frozenset[str] = frozenset()
    pos_required: tuple[str, ...] = ()
    next_pos_excluded: tuple[str, ...] = ()

    @classmethod
    def parse(cls, obj: object, where: str) -> _Rule:
        if not isinstance(obj, dict):
            raise TypeError(f"{where}: a rule must be an object, got {obj!r}")
        unknown = set(obj) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{where}: unknown rule keys {sorted(unknown)}")
        fields: dict[str, object] = {}
        for key in ("any_of", "all_of", "none_of"):
            names = tuple(_str_list(obj.get(key, []), f"{where} {key}"))
            bad = set(names) - set(_CONTEXT_TESTS)
            if bad:
                raise ValueError(f"{where} {key}: unknown contexts {sorted(bad)}")
            fields[key] = names
        for key in ("not_after", "not_before"):
            fields[key] = frozenset(normalize(t) for t in _str_list(obj.get(key, []), where))
        for key in ("pos_required", "next_pos_excluded"):
            fields[key] = tuple(_norm_pos(t) for t in _str_list(obj.get(key, []), where))
        return cls(**fields)


_ALWAYS = _Rule()


class _Scan:
    """One utterance matched against one lexicon.

    Positions are indices into the content tokens (tokens with a non-empty matching key);
    punctuation-only tokens only mark breaks. `spans` maps results back to the caller's list.
    """

    def __init__(self, toks: list[Tok], lang: str | None, flags: _Flags):
        self.lang = norm_lang(lang)
        self.flags = flags
        self.index = [i for i, t in enumerate(toks) if t.norm]
        self.toks = [toks[i] for i in self.index]
        self.norms = [t.norm for t in self.toks]
        n = len(self.toks)
        self.punct = [True] * (n + 1)  # punct[j]: punctuation between tokens j-1 and j
        self.brk = [True] * (n + 1)  # brk[j]: punctuation or a pause between j-1 and j
        for j in range(1, n):
            ia, ib = self.index[j - 1], self.index[j]
            a, b = toks[ia], toks[ib]
            self.punct[j] = (
                _has_break_punct(_TRAILING_NON_WORD_RE.search(a.text).group(0))
                or _has_break_punct(_LEADING_NON_WORD_RE.match(b.text).group(0))
                or any(_has_break_punct(t.text) for t in toks[ia + 1 : ib])
            )
            gap_known = a.end_sec is not None and b.start_sec is not None
            paused = gap_known and b.start_sec - a.end_sec >= flags.pause_min_sec
            self.brk[j] = self.punct[j] or paused
        self.best: list[Span | None] = [None] * (n + 1)

    # --- contexts: the hit covers content tokens [i, end) -------------------------------

    def pause_before(self, i: int, end: int) -> bool:
        return self.brk[i]

    def pause_after(self, i: int, end: int) -> bool:
        return self.brk[end]

    def clause_initial(self, i: int, end: int) -> bool:
        return self.punct[i]

    def utterance_final(self, i: int, end: int) -> bool:
        return end == len(self.norms)

    def turn_initial(self, i: int, end: int) -> bool:
        return i == 0 and self.flags.turn_initial

    def answer_initial(self, i: int, end: int) -> bool:
        return self.turn_initial(i, end) and self.flags.after_other_question

    def question(self, i: int, end: int) -> bool:
        return self.flags.is_question

    def standalone(self, i: int, end: int) -> bool:
        key, n = self.norms[i:end], len(self.norms)
        k = len(key)
        return n % k == 0 and all(self.norms[j : j + k] == key for j in range(0, n, k))

    def prolonged(self, i: int, end: int) -> bool:
        tok = self.toks[end - 1]
        median = self.flags.median_syllable_sec
        if median is None or median <= 0 or tok.start_sec is None or tok.end_sec is None:
            return False
        syllables = count_syllables(strip_punct(tok.text), self.lang)
        if not syllables:
            return False
        return tok.end_sec - tok.start_sec > PROLONGED_FACTOR * median * syllables

    def repeated(self, i: int, end: int) -> bool:
        return self.norms[end : end + (end - i)] == self.norms[i:end]

    def before_filler(self, i: int, end: int) -> bool:
        return self.best[end] is not None

    def repair_echo(self, i: int, end: int) -> bool:
        w = REPAIR_ECHO_WINDOW_TOKENS
        return bool(set(self.norms[max(0, i - w) : i]) & set(self.norms[end : end + w]))

    # --- matching -------------------------------------------------------------------------

    def passes(self, rule: _Rule, i: int, end: int) -> bool:
        # neighbours joined to the hit without a break (None at a break or an edge)
        before = self.norms[i - 1] if not self.brk[i] else None
        after = end if not self.brk[end] else None
        if before in rule.not_after:
            return False
        if after is not None and (
            self.norms[after] in rule.not_before
            or _pos_matches(self.toks[after].pos, rule.next_pos_excluded)
        ):
            return False
        if rule.pos_required and not _pos_matches(self.toks[i].pos, rule.pos_required):
            return False

        def holds(context: str) -> bool:
            return _CONTEXT_TESTS[context](self, i, end)

        if any(holds(c) for c in rule.none_of) or not all(holds(c) for c in rule.all_of):
            return False
        return not rule.any_of or any(holds(c) for c in rule.any_of)

    def select(self, phrases: dict[tuple[str, ...], str], rules: dict[str, _Rule]) -> list[Span]:
        """Counted hits, left to right, non-overlapping, longest passing entry first.

        best[i] (the hit a scan reaching token i would take) is filled right to left, so
        before_filler can ask whether a hit starts where the current one ends.
        """
        n = len(self.norms)
        max_n = max(len(k) for k in phrases)
        for i in range(n - 1, -1, -1):
            for k in range(min(max_n, n - i), 0, -1):
                entry = phrases.get(tuple(self.norms[i : i + k]))
                if entry is not None and self.passes(rules.get(entry, _ALWAYS), i, i + k):
                    self.best[i] = (i, i + k, entry)
                    break
        hits: list[Span] = []
        i = 0
        while i < n:
            hit = self.best[i]
            if hit is None:
                i += 1
            else:
                hits.append(hit)
                i = hit[1]
        return hits

    def merge_repairs(self, hits: list[Span]) -> list[Span]:
        merged: list[Span] = []
        for start, end, entry in hits:
            if merged and self._close(merged[-1][1], start):
                merged[-1] = (merged[-1][0], end, merged[-1][2])
            else:
                merged.append((start, end, entry))
        return merged

    def _close(self, prev_end: int, start: int) -> bool:
        if start - prev_end <= CORRECTION_MERGE_GAP_TOKENS:
            return True
        a, b = self.toks[prev_end - 1], self.toks[start]
        if a.end_sec is None or b.start_sec is None:
            return False
        return b.start_sec - a.end_sec <= CORRECTION_MERGE_GAP_SEC

    def spans(self, hits: list[Span]) -> list[Span]:
        """Content-token spans -> spans over the caller's token list (end exclusive)."""
        return [(self.index[s], self.index[e - 1] + 1, entry) for s, e, entry in hits]


_CONTEXT_TESTS: dict[str, Callable[[_Scan, int, int], bool]] = {
    name: getattr(_Scan, name)
    for name in (
        "pause_before", "pause_after", "clause_initial", "utterance_final", "turn_initial",
        "answer_initial", "question", "standalone", "prolonged", "repeated", "before_filler",
        "repair_echo",
    )
}  # fmt: skip


# ============================================================================ question rules


@dataclass(frozen=True)
class _QuestionRule:
    """Narrows one sentence-final ending (vocabulary in the module docstring)."""

    prev_final: frozenset[str] = frozenset()
    prev: tuple[str, ...] = ()
    not_suffix: tuple[str, ...] = ()
    min_prefix_chars: int = 0
    with_any: tuple[str, ...] = ()

    @classmethod
    def parse(cls, obj: object, where: str) -> _QuestionRule:
        if not isinstance(obj, dict):
            raise TypeError(f"{where}: a rule must be an object, got {obj!r}")
        unknown = set(obj) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{where}: unknown rule keys {sorted(unknown)}")
        # compatibility jamo stay as written: NFKC would turn ㅂ into a leading consonant
        finals = frozenset(_str_list(obj.get("prev_final", []), where))
        if finals - set(_JONGSEONG[1:]):
            raise ValueError(f"{where} prev_final: not Hangul final consonants {sorted(finals)}")
        min_prefix = obj.get("min_prefix_chars", 0)
        if not isinstance(min_prefix, int) or min_prefix < 0:
            raise ValueError(f"{where} min_prefix_chars: expected an int >= 0")
        return cls(
            prev_final=finals,
            prev=tuple(normalize(t) for t in _str_list(obj.get("prev", []), where)),
            not_suffix=tuple(normalize(t) for t in _str_list(obj.get("not_suffix", []), where)),
            min_prefix_chars=min_prefix,
            with_any=tuple(normalize(t) for t in _str_list(obj.get("with_any", []), where)),
        )

    def allows(self, word: str, ending: str, sentence: str) -> bool:
        """word ends with `ending`; sentence is the final sentence in compact form."""
        prefix = word[: len(word) - len(ending)]
        if len(prefix) < self.min_prefix_chars:
            return False
        if self.prev_final and not (prefix and _final_consonant(prefix[-1]) in self.prev_final):
            return False
        if self.prev and not prefix.endswith(self.prev):
            return False
        if self.not_suffix and word.endswith(self.not_suffix):
            return False
        return not self.with_any or any(w in sentence for w in self.with_any)


# ============================================================================ helpers


def _str_list(value: object, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where}: expected a list of strings, got {value!r}")
    return value


def _norm_pos(tag: str) -> str:
    return tag.replace(",", "-").replace("_", "-")


def _pos_matches(tag: str | None, prefixes: tuple[str, ...]) -> bool:
    return tag is not None and bool(prefixes) and _norm_pos(tag).startswith(prefixes)


def _has_break_punct(s: str) -> bool:
    return any(
        unicodedata.category(ch).startswith("P") and ch not in _NON_BREAK_PUNCT for ch in s
    )


def _compact(text: str) -> str:
    """NFKC + casefold, then whitespace and punctuation removed ("Uh-huh," -> "uhhuh")."""
    return "".join(
        ch for ch in normalize(text)
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def _is_repetition(token: str, unit: str) -> bool:
    """token is `unit` written once or more times in a row ("네네", "对对对")."""
    k = len(unit)
    return k > 0 and len(token) % k == 0 and token == unit * (len(token) // k)


def _strip_closers(text: str) -> str:
    """Drop trailing whitespace, closing quotes and closing brackets."""
    s = text.rstrip()
    while s and (unicodedata.category(s[-1]) in ("Pe", "Pf") or s[-1] in "\"'"):
        s = s[:-1].rstrip()
    return s


def _final_sentence(text: str) -> str:
    """The text after the last terminal mark (a '.' between digits is a decimal point)."""
    for i in range(len(text) - 1, -1, -1):
        if text[i] not in _TERMINAL_MARKS:
            continue
        between_digits = 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
        if not (text[i] == "." and between_digits):
            return text[i + 1 :]
    return text


def _final_consonant(ch: str) -> str | None:
    """Final consonant of a precomposed Hangul syllable ('' if none), None if not Hangul."""
    cp = ord(ch)
    if 0xAC00 <= cp <= 0xD7A3:
        return _JONGSEONG[(cp - 0xAC00) % 28]
    return None
