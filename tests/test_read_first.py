"""stt.language_by_reading: Parakeet and the second reader read what Whisper's detection would
hear (``Stt._read_first``, ``reading_language``). Fakes as in test_stt_router."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest

from audioanalizer.config import Config, SttTier
from audioanalizer.pipeline.stages import parakeet, readings, turboctc
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M
from audioanalizer.pipeline.stages.stt import Chunk, Route, Stt, reading_language, with_margins
from audioanalizer.text.lexicons import Lexicons
from tests.test_meeting_pass import CY, FakeMeetingWhisper, _doubted_ctx, meeting  # noqa: F401 - a fixture
from tests.test_stt import FakeWhisper, fake_whisper  # noqa: F401 - fixture
from tests.test_stt_router import EN, FakeLlm, _codes, _models, _parakeet_ctx, _windows, llms  # noqa: F401

ULTRA = "moondream/parakeet-ultra"
PARAKEET = Route("parakeet", ULTRA, parakeet.LANGUAGES - {"el"}, False)
ENGLISH = "we should go to the shop and see what they have"
FRENCH = "nous avons vu les enfants dans la maison avec leurs parents"


def words(text: str, p: float) -> list[M.WhisperWord]:
    return [M.WhisperWord(" " + w, 0.1 * i, 0.1 * i + 0.1, p) for i, w in enumerate(text.split())]


class Reader:
    """Writes by the clip's length in seconds what `says` has for it, else English."""

    says: ClassVar[dict[float, tuple[str, float]]] = {}
    always: ClassVar[tuple[str, float]] = (ENGLISH, 0.95)
    loads: ClassVar[int] = 0
    lengths: ClassVar[list[float]] = []  # of the clips read together
    fail: ClassVar[str] = ""

    @classmethod
    def load(cls, repo, *, device, cache_dir, offline):
        if cls.fail == "load":
            raise OSError("no weights")
        cls.loads += 1
        return cls()

    def _words(self, clip, sr):
        return words(*self.says.get(round(len(clip) / sr, 1), self.always))

    def _read(self, clips, sr):
        type(self).lengths = [round(len(c) / sr, 2) for c in clips]
        if self.fail == "read":
            raise RuntimeError("CUDA out of memory")
        return [self._words(c, sr) for c in clips]


class Parakeet(Reader):
    says: ClassVar[dict[float, tuple[str, float]]] = {}

    def batch_ahead(self):
        return 64

    def transcribe(self, clip, sr, *, language, keywords, max_new_tokens):
        ws = self._words(clip, sr)
        return M.LlmTranscript("".join(w.text for w in ws).strip(), None, -0.05, None, words=ws)

    def transcribe_many(self, clips, sr, *, languages, keywords, max_new_tokens):
        self._read(clips, sr)
        return [self.transcribe(c, sr, language=None, keywords=[], max_new_tokens=0) for c in clips]


class Second(Reader):
    says: ClassVar[dict[float, tuple[str, float]]] = {}

    def read(self, clips, sr):
        return self._read(clips, sr)


@pytest.fixture
def two(monkeypatch, llms):  # noqa: F811 - the imported fixture
    for cls in (Parakeet, Second):
        cls.says, cls.always, cls.lengths, cls.loads, cls.fail = {}, (ENGLISH, 0.95), [], 0, ""
    monkeypatch.setattr(parakeet, "Parakeet", Parakeet)
    monkeypatch.setattr(turboctc, "TurboCtc", Second)
    return Parakeet, Second


def _doubted():
    ctx = _doubted_ctx("parakeet")
    ctx.config.stt.language_by_reading, ctx.config.stt.parakeet_margin_sec = True, 0.25
    return ctx


def _own():
    return stt_mod.distinctive_function_words(Lexicons(Config().data_dir))


# ------------------------------------------------------------- what two readings show


def test_two_like_readings_with_function_words_show_the_language():
    own = _own()
    en, fr = words(ENGLISH, 0.9), words(FRENCH, 0.9)
    assert reading_language(en, en, own) == "en" and reading_language(fr, fr, own) == "fr"
    assert reading_language(en, [], own) is None and reading_language([], en, own) is None
    assert reading_language(en, fr, own) is None
    unsure = words(ENGLISH, 0.55)
    assert reading_language(en, unsure, own) is None and reading_language(unsure, en, own) is None
    # names and figures alone show nothing; a mixture neither
    assert reading_language(words("Anna Karenina 5", 0.99), words("anna karenina five", 0.99), own) is None
    both = words("they have nous avons", 0.99)
    assert reading_language(both, both, own) is None
    # short, and the second wrote something else
    assert reading_language(words("the shop", 0.99), words("their ship is old", 0.99), own) is None
    assert reading_language(words("the shop", 0.99), words("The shop.", 0.99), own) == "en"


def test_readings_less_alike_or_less_sure_need_more_function_words():
    own = _own()
    a = words("we should go to the shop and see what they have", 0.65)
    b = words("yes should they get the what which there with them", 0.65)
    assert reading_language(a, b, own) == "en"
    assert reading_language(a, words("should shop", 0.65), own) is None
    assert reading_language(a, words("yes should they get the what which there with them", 0.55), own) is None
    assert reading_language(a, words(FRENCH, 0.99), own) is None


def test_fillers_both_write_are_the_main_language_s():
    own = _own()
    um, uhm = words("Mm-hmm.", 0.9), words("mm hmm", 0.9)
    small = {"mm", "hmm", "yeah"}
    assert reading_language(um, uhm, own, "en", small) == "en"
    assert reading_language(um, uhm, own) is None
    assert reading_language(words("Mm Bob", 0.9), words("mm bob", 0.9), own, "en", small) is None


def test_margins_reach_halfway_to_the_next_chunk():
    chunks = [Chunk(a, b, None) for a, b in ((0.1, 5.0), (5.2, 9.0), (12.0, 14.9))]
    assert with_margins([chunks[1], chunks[0], chunks[2]], chunks, 15.0, 0.25) == [
        pytest.approx((5.1, 9.25)), pytest.approx((0.0, 5.1)), pytest.approx((11.75, 15.0))]


# ------------------------------------------------------------- a meeting's first pass


def test_a_doubted_meeting_both_read_as_english_needs_no_whisper(meeting, two):  # noqa: F811
    ctx = _doubted()
    Stt()(ctx)
    assert FakeWhisper.instances == []
    # one load each for the check and the first pass; the pieces with their margins
    assert Parakeet.loads == 1 and Second.loads == 1
    assert sorted(Second.lengths) == [3.5, 3.85, 3.9, 4.5]
    assert {m for _t, m in _models(ctx)} == {f"parakeet:{ULTRA}"}
    assert {s.language for s in ctx.stt_segments} == {"en"} and _codes(ctx) == []


def test_what_the_readings_leave_open_whisper_hears(meeting, two):  # noqa: F811
    ctx = _doubted()
    two[0].says = {3.5: ("mae hen wlad fy nhadau", 0.5)}  # the 3 s piece (17-20 s)
    two[1].says = {3.5: ("my hen will add the dow", 0.4)}
    FakeMeetingWhisper.heard = {3.0: [("cy", 0.95), ("en", 0.02)]}
    Stt()(ctx)
    (large,) = FakeWhisper.instances
    assert set(large.detected) == {3.0}
    assert [m for t, m in _models(ctx) if t == 17] == [large.repo] and large.calls
    assert {m for t, m in _models(ctx) if t != 17} == {f"parakeet:{ULTRA}"}
    assert Parakeet.loads == 2 and Second.loads == 1  # out of memory's way while Whisper is there


@pytest.mark.parametrize(("other", "asked"), [((3.9, 4.5), False), ((3.5, 4.5), True)])
def test_a_meeting_read_in_another_language_is_the_tiers_before_whisper_is_asked(
        meeting, two, other, asked):  # noqa: F811
    """Of the 14 s language ID hears as Welsh the two leave 11 s: more than half of what they read
    and than the 9.9 s (30 %) that may be in other languages. With 7 s left Whisper is asked."""
    def run(first_pass=True):
        FakeWhisper.instances.clear()
        for cls in two:
            cls.says = {s: ("mae hen wlad fy nhadau", 0.4) for s in other}
        FakeMeetingWhisper.heard = {s: [("cy", 0.95), ("en", 0.02)] for s in (3.0, 3.4, 3.6, 4.0)}
        ctx = _doubted()
        ctx.config.stt.target_speaker.min_language_share = 0.99
        if not first_pass:
            ctx.config.stt.target_speaker.first_pass_model = None
        Stt()(ctx)
        return ([(s.start_sec, s.text, s.language, s.model) for s in ctx.stt_segments], _codes(ctx),
                [d for w in FakeWhisper.instances for d in w.detected])

    new, codes, detected = run()
    old, codes_old, before = run(first_pass=False)
    assert new == old and codes == codes_old
    assert (len(detected) > len(before)) is asked


@pytest.mark.parametrize(("reader", "fail"), [
    ("second", "load"), ("second", "read"), ("parakeet", "read"), ("off", "")])
def test_without_the_readings_whisper_hears_them_all(meeting, two, reader, fail):  # noqa: F811
    ctx = _doubted()
    ctx.config.stt.language_by_reading = reader != "off"
    if fail:
        {"second": Second, "parakeet": Parakeet}[reader].fail = fail
    Stt()(ctx)
    assert sorted(FakeWhisper.instances[0].detected) == [3.0, 3.4, 3.6, 4.0]
    assert {s.language for s in ctx.stt_segments} == {"en"}


# --------------------------------------------------------------------- the tiers


WELSH_EN = {"cy": 0.7, "en": 0.3}


def _file(piece, rest=EN):
    """0-30 s of `rest` in three chunks and one of 5 s language ID hears as `piece`."""
    ctx = _parakeet_ctx([(0, 9), (10, 19), (20, 29), (32, 37)], _windows(
        [(i, i + 2, rest) for i in np.arange(0.0, 29.0, 2.0)] + [(32, 34, piece), (34, 36, piece), (36, 37, piece)]))
    ctx.config.stt.parakeet_margin_sec = 0.25
    return ctx


def test_a_piece_of_no_route_read_in_the_files_language_is_on_its_route(two):
    ctx = _file(WELSH_EN)
    Stt()(ctx)
    assert FakeWhisper.instances == [] and Parakeet.loads == 1 and Second.loads == 1
    assert {m for _t, m in _models(ctx)} == {f"parakeet:{ULTRA}"}
    assert {s.language for s in ctx.stt_segments} == {"en"}
    ctx = _file(WELSH_EN)
    ctx.config.stt.language_by_reading = False
    Stt()(ctx)
    assert len(FakeWhisper.instances) == 1


def test_a_one_language_model_before_parakeet_does_not_read_for_it(two):
    ctx = _file(WELSH_EN)
    uz = SttTier(backend="parakeet", model="nvidia/stt_uz_fastconformer_hybrid_large_pc", languages=["uz"])
    ctx.config.stt.tiers = [uz, *ctx.config.stt.tiers]
    Stt()(ctx)
    assert FakeWhisper.instances == [] and Parakeet.loads == 1 and Second.loads == 1
    assert {m for _t, m in _models(ctx)} == {f"parakeet:{ULTRA}"}


def test_a_reading_in_a_language_the_file_has_no_span_of_is_not_taken(two):
    two[0].says = two[1].says = {5.5: (FRENCH, 0.99)}
    ctx = _file(WELSH_EN)
    Stt()(ctx)
    assert len(FakeWhisper.instances) == 1


def test_a_sibling_in_the_evidence_is_for_whisper(two):
    """Galician reads as Spanish."""
    es = {"es": 0.97, "en": 0.01}
    spanish = "pero ellos estaban muy cerca cuando nosotros llegamos hasta donde usted"
    for cls in two:
        cls.always = (spanish, 0.99)
    for piece, n in (({"cy": 0.7, "es": 0.3}, 0), ({"gl": 0.6, "es": 0.4}, 1)):
        FakeWhisper.instances.clear()
        Stt()(_file(piece, es))
        assert len(FakeWhisper.instances) == n, piece


def test_a_few_pieces_are_not_read_when_whisper_hears_another_anyway(two, monkeypatch):
    es = {"es": 0.97, "en": 0.01}
    for reader in two:
        reader.always = ("pero ellos estaban muy cerca cuando nosotros llegamos hasta donde usted", 0.99)

    def file():  # 10-15 s for either, 24-30 s (Galician) for Whisper
        cy, gl = {"cy": 0.7, "es": 0.3}, {"gl": 0.6, "es": 0.4}
        return _parakeet_ctx([(0, 9), (10, 15), (16, 23), (24, 30), (31, 39)], _windows(
            [(0, 9, es), (10, 15, cy), (16, 23, es), (24, 30, gl), (31, 39, es)]))

    Stt()(file())
    (large,) = FakeWhisper.instances
    assert Second.lengths == [] and {5.0, 6.0} <= set(large.detected)
    FakeWhisper.instances.clear()
    monkeypatch.setattr(stt_mod, "_READ_FEW", 1)
    Stt()(file())
    (large,) = FakeWhisper.instances
    assert 5.0 not in large.detected and 6.0 in large.detected and Second.lengths == [6.0]


KO_EN = {"ko": 0.97, "en": 0.01}


@pytest.mark.parametrize(("first", "second", "taken"), [
    ((ENGLISH, 0.95), (ENGLISH, 0.9), True),
    (("Anna Karenina", 0.9), ("anna karenina", 0.9), True),  # no function word, both the same
    (("nay al get some needa", 0.6), ("nagesumida", 0.5), False),
    ((ENGLISH, 0.95), (FRENCH, 0.95), False),
    ((FRENCH, 0.95), (FRENCH, 0.95), False),  # not a language of the file
])
def test_a_speech_llm_s_piece_read_in_the_files_language_is_on_its_route(two, first, second, taken):
    two[0].says, two[1].says = {5.5: first}, {5.5: second}
    ctx = _file(KO_EN)
    Stt()(ctx)
    assert FakeWhisper.instances == [] and ("qwen" in FakeLlm.loads) is not taken
    assert Parakeet.loads == 1 and Second.loads == 1  # they stay for the routes
    assert ({m for _t, m in _models(ctx)} == {f"parakeet:{ULTRA}"}) is taken
    ctx = _file(KO_EN)
    ctx.config.stt.language_by_reading = False
    Stt()(ctx)
    assert "qwen" in FakeLlm.loads


def test_a_file_of_two_languages_keeps_both(two):
    """English 23 s, Korean 10 s (language ID is not sure of one): the Korean is not read."""
    en, ko = {"en": 0.99}, {"ko": 0.98}
    ctx = _parakeet_ctx([(0, 9), (10, 24), (26, 30), (32, 38)], _windows(
        [(0, 9, en), (10, 24, en), (26, 30, ko), (32, 38, ko)]))
    Stt()(ctx)
    assert "qwen" in FakeLlm.loads
    assert all(m.startswith("qwen3-asr") is (t >= 25) for t, m in _models(ctx))


@pytest.mark.parametrize(("words", "end", "taken"), [
    (ENGLISH, 34.0, True),
    ("Anna Karenina", 34.0, False),  # function words only: nobody is sure of the file
    (ENGLISH, 38.0, False),  # more than a tenth of the speech: not read
])
def test_a_few_pieces_of_a_file_language_id_is_less_sure_of_are_read(two, words, end, taken):
    """VoxPopuli English (new99f): a file language ID hears partly as Dutch, 3 s of it as Korean."""
    en, nl, ko = {"en": 0.99}, {"nl": 0.9, "en": 0.05}, {"ko": 0.98}
    ctx = _parakeet_ctx([(0, 9), (10, 24), (25, 30), (31, end)], _windows(
        [(0, 9, en), (10, 24, en), (25, 30, nl), (31, end, ko)]))
    ctx.config.stt.parakeet_margin_sec = 0.25
    ctx.language.distribution = {"en": 0.72, "nl": 0.2, "ko": 0.08}
    for reader in two:
        reader.says = {round(end - 31 + 0.5, 1): (words, 0.95), round(end - 31 + 0.25, 1): (words, 0.95)}
    Stt()(ctx)
    assert ("qwen" in FakeLlm.loads) is not taken


@pytest.mark.parametrize("welsh", [ENGLISH, "dyma ni wedi cael"])
def test_what_is_read_first_counts_for_the_few_pieces_after_it(two, welsh):
    """VoxPopuli English (new99j): more than half of a file is for the readings to show (heard as
    Welsh), and 3 s of it heard as Korean."""
    en, cy, ko = {"en": 0.99}, {"cy": 0.7, "en": 0.3}, {"ko": 0.98}
    ctx = _parakeet_ctx([(0, 9), (10, 17), (18, 25), (26, 33), (34, 37)], _windows(
        [(0, 9, en), (10, 17, cy), (18, 25, cy), (26, 33, cy), (34, 37, ko)]))
    ctx.config.stt.parakeet_margin_sec = 0.25
    ctx.language.distribution = {"en": 0.6, "cy": 0.35, "ko": 0.05}
    for reader in two:
        reader.says = {3.5: (ENGLISH, 0.95), 3.25: (ENGLISH, 0.95)}
        reader.always = (welsh, 0.95)
    Stt()(ctx)
    assert ("qwen" in FakeLlm.loads) is (welsh != ENGLISH)
    assert Second.lengths and 3.5 in Second.lengths  # read with the others either way


def test_a_lone_second_reader_is_let_go(two, llms):  # noqa: F811
    Parakeet.fail = "load"
    ctx = _file(WELSH_EN)
    stage = Stt()
    stage(ctx)
    assert not any(k[0] == "turboctc" for k in stage._models)
    assert FakeWhisper.instances and "granite" in FakeLlm.loads


def test_the_word_key_is_what_is_compared():
    assert readings.word_key("Mm-hmm.") == readings.word_key("mmhmm")
