"""stt.loop_stop (2026-11-20): a Whisper decode of a clip ends once every hypothesis it runs has looped
(stt_models._LoopStop; in a batch, each clip on its own). Such an attempt fails as the loop run to the token limit
fails, so decode_with_fallback and decode_against must give what they give over the attempts run whole wherever a cut
attempt is a loop in truth, the same temperatures tried in the same order, and decode a cut attempt whole only where
its own mean could decide (it may be silence, or no attempt is loop-free). torch and transformers only for the
criterion's own tests (the MSI)."""

from __future__ import annotations

import random
import types
import zlib

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.stages import stt_models as M

SR = 16000
TEMPS = M.WHISPER_TEMPERATURES
LOOP, SAID_TWICE, FINE = "ha " * 60, "lo " * 14, "fine words"  # > 4, in (2.4, 4], <= 2.4
TEXTS = {"loop": LOOP, "twice": SAID_TWICE, "fine": FINE}


def test_the_texts_are_what_they_stand_for():
    assert M.compression_ratio(LOOP) > M.LOOP_STOP_RATIO >= M.REPEAT_KEEP_MAX_COMPRESSION
    assert M.WHISPER_MAX_COMPRESSION < M.compression_ratio(SAID_TWICE) <= M.REPEAT_KEEP_MAX_COMPRESSION
    assert M.compression_ratio(FINE) <= M.WHISPER_MAX_COMPRESSION


def _ladder(rng: random.Random):
    """Per temperature: [avg, no_speech (the beam attempt's, for every attempt), kind, cut (loops only), the mean
    of the cut part]."""
    nsp = rng.choice([0.01, 0.01, 0.3, 0.55, 0.7])
    out = []
    for _t in TEMPS:
        kind = rng.choice(["loop", "loop", "twice", "fine"])
        avg = rng.choice([-0.1, -0.3, -0.6, -0.95, -1.05, -1.4, -2.5])
        out.append([avg, nsp, kind, kind == "loop" and rng.random() < 0.7,
                    rng.choice([-0.05, -0.5, -1.2, -3.0])])
    return out


class _Attempts:
    """The true attempts (each decoded whole) and the attempts as stt.loop_stop and the sample floor give them."""

    def __init__(self, ladder, stops=frozenset()):
        self.ladder, self.stops = ladder, stops
        self.made: dict[float, M.WhisperScore] = {}
        self.calls: list[tuple[str, float]] = []

    def true(self, t):
        k = TEMPS.index(t)
        if t not in self.made:
            avg, nsp, _kind, _cut, _cavg = self.ladder[k]
            self.made[t] = M.WhisperScore([k], avg, nsp, np.ones(1))
        return self.made[t]

    def text(self, tokens):
        return TEXTS[self.ladder[tokens[0]][2]]

    def cutting(self, t):
        self.calls.append(("attempt", t))
        k = TEMPS.index(t)
        _avg, nsp, _kind, cut, cavg = self.ladder[k]
        if t in self.stops:
            return None
        if cut:
            return M.WhisperScore([k], cavg, nsp, np.zeros(0), cut=True)
        return self.true(t)

    def whole(self, t):
        self.calls.append(("whole", t))
        return self.true(t)

    def tried(self):
        return [t for kind, t in self.calls if kind == "attempt"]

    def wholes(self):
        return [t for kind, t in self.calls if kind == "whole"]


@pytest.mark.parametrize("seed", range(400))
def test_decode_with_fallback_gives_what_the_whole_attempts_give(seed):
    ladder = _ladder(random.Random(seed))
    a = _Attempts(ladder)
    plain, plain_silent = M.decode_with_fallback(a.true, a.text)
    got, got_silent = M.decode_with_fallback(a.cutting, a.text, a.whole)
    assert got is plain and got_silent == plain_silent
    tried = a.tried()
    assert tried == list(TEMPS[: len(tried)])
    cut = {TEMPS[k] for k, row in enumerate(ladder) if row[3]}
    assert set(a.wholes()) <= cut & set(tried)
    nsp = ladder[0][1]
    if nsp <= M.WHISPER_NO_SPEECH and any(ladder[TEMPS.index(t)][2] != "loop" for t in tried):
        assert a.wholes() == []  # a loop-free attempt or a pass: the cut ones' means never matter


def test_a_cut_attempt_is_decoded_whole_where_it_may_be_silence():
    ladder = [[-1.5, 0.7, "loop", True, -0.2]] + [[-0.3, 0.7, "fine", False, 0.0]] * 5
    a = _Attempts(ladder)
    got, silent = M.decode_with_fallback(a.cutting, a.text, a.whole)
    assert silent and got is a.true(0.0) and a.wholes() == [0.0] and a.tried() == [0.0]


def test_cut_attempts_are_decoded_whole_where_every_attempt_loops():
    ladder = [[-0.2, 0.01, "loop", True, -2.0], [-3.0, 0.01, "loop", False, 0.0],
              [-0.9, 0.01, "loop", True, -0.1]] + [[-2.0, 0.01, "loop", False, 0.0]] * 3
    a = _Attempts(ladder)
    got, silent = M.decode_with_fallback(a.cutting, a.text, a.whole)
    assert not silent and got is a.true(0.0)  # the whole beam attempt is the most probable loop
    assert a.wholes() == [0.0, 0.4] and a.tried() == list(TEMPS)


def test_a_cut_attempt_needs_something_to_decode_it_whole():
    ladder = [[-0.2, 0.01, "loop", True, -2.0]] + [[-0.3, 0.01, "loop", False, 0.0]] * 5
    a = _Attempts(ladder)
    with pytest.raises(ValueError, match="whole"):
        M.decode_with_fallback(a.cutting, a.text)


def _kept(result, silent, beat) -> bool:
    return (not silent) and result.avg_logprob > beat


@pytest.mark.parametrize("seed", range(400))
def test_decode_against_keeps_what_the_whole_attempts_keep(seed):
    rng = random.Random(seed)
    beat = rng.choice([-0.3, -0.8, -1.0, -1.3, -2.0])
    ladder = _ladder(rng)
    nsp = ladder[0][1]
    stops = frozenset(t for k, t in enumerate(TEMPS) if t > 0 and nsp <= M.SAMPLE_FLOOR_MAX_NO_SPEECH
                      and ladder[k][0] < min(beat, M.WHISPER_MIN_LOGPROB) - 0.05 and rng.random() < 0.8)
    a = _Attempts(ladder, stops)
    plain, plain_silent = M.decode_with_fallback(a.true, a.text)
    got, got_silent = M.decode_against(a.cutting, a.whole, a.text, beat)
    if got is None:
        assert not got_silent and not _kept(plain, plain_silent, beat)
    else:
        assert got is plain and got_silent == plain_silent
    tried = a.tried()
    assert tried == list(TEMPS[: len(tried)])


def test_drop_weights_never_keeps_a_cut_attempt_s():
    w = np.ones(2)
    tried = [(False, M.WhisperScore([0], -0.1, 0.0, np.ones(1), None, cut=True)),
             (False, M.WhisperScore([1], -0.9, 0.0, np.ones(1), w)),
             (False, M.WhisperScore([2], -0.5, 0.0, np.ones(1), w))]
    M._drop_unchosen_weights(tried)
    assert [r.weights is not None for _nl, r in tried] == [False, False, True]
    only_cut = [(False, M.WhisperScore([0], -0.1, 0.0, np.ones(1), None, cut=True))]
    M._drop_unchosen_weights(only_cut)  # nothing to keep: nothing happens
    against = [(None, None), (False, M.WhisperScore([1], -0.1, 0.0, np.ones(1), None, cut=True)),
               (False, M.WhisperScore([2], -0.5, 0.0, np.ones(1), w)),
               (False, M.WhisperScore([3], -0.9, 0.0, np.ones(1), w))]
    M._drop_weights_against(against)
    assert [r is not None and r.weights is not None for _nl, r in against] == [False, False, True, False]


# --------------------------------------------------------------- Whisper._finish with the decoder stood in


def _wrapper():
    gen = types.SimpleNamespace(
        lang_to_id={"<|en|>": 50259, "<|de|>": 50261}, decoder_start_token_id=50258,
        no_timestamps_token_id=50364, task_to_id={"transcribe": 50360, "translate": 50359},
        alignment_heads=[[7, 0]])
    model = types.SimpleNamespace(
        generation_config=gen, config=types.SimpleNamespace(median_filter_width=7, max_target_positions=448))
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=50257))
    return M.Whisper(processor, model, "cpu")


def _stood_in(monkeypatch, avgs, kinds, cut=frozenset({0.0}), nsp=0.01):
    """The attempt at temperature t writes [k] (k its index) and scores avgs[k]; with loop on, the temperatures in
    `cut` come back as a loop cut short, scored -0.05 (their part), without loop the whole attempt."""
    w = _wrapper()
    gens: list[tuple[float, bool]] = []
    scored: list[tuple[list[int], bool]] = []

    def gen(enc, language, prompt, beam_size, temperature, *, timestamps=False, loop=True, **kw):
        gens.append((temperature, loop))
        k = TEMPS.index(temperature)
        return M._LoopCut([k]) if loop and temperature in cut else [k]

    def score(enc, prompt, init, tokens, n_frames, *, attention):
        scored.append((list(tokens), attention))
        return M.WhisperScore(list(tokens), avgs[tokens[0]], nsp, np.full(len(tokens), 0.5),
                              np.ones(1) if attention else None)

    monkeypatch.setattr(M, "align_words", lambda *a, **k: [])
    monkeypatch.setattr(w, "_generate", gen)
    monkeypatch.setattr(w, "_score", score)
    monkeypatch.setattr(w, "_decode", lambda ids: TEXTS[kinds[ids[0]]])
    return w, gens, scored


def test_finish_goes_on_past_a_cut_beam_attempt_as_past_the_whole_loop(monkeypatch):
    w, gens, _scored = _stood_in(monkeypatch, [-0.1, -1.4, -0.4, -2.0, -2.0, -2.0],
                                 ["loop", "fine", "fine", "fine", "fine", "fine"])
    out = w._finish(None, SR, "en", None, 5, [], False)
    assert out.avg_logprob == -0.4 and out.text == FINE  # the pass at 0.4, as with the loop run whole
    assert gens == [(0.0, True), (0.2, True), (0.4, True)]


def test_finish_decodes_the_cut_beam_attempt_whole_where_every_attempt_loops(monkeypatch):
    w, gens, scored = _stood_in(monkeypatch, [-0.1, -1.4, -0.4, -2.0, -2.0, -2.0], ["loop"] * 6)
    out = w._finish(None, SR, "en", None, 5, [], True)
    assert out.avg_logprob == -0.1 and out.text == LOOP
    assert gens == [(t, True) for t in TEMPS] + [(0.0, False)]
    # the cut part's scoring pass keeps no attention weights; the whole attempts' do (eager: the timing pass)
    assert scored[0] == ([0], False) and all(att for _tok, att in scored[1:])


def test_finish_decodes_a_cut_first_decode_whole(monkeypatch):
    w, gens, _scored = _stood_in(monkeypatch, [-0.1, -1.4, -0.4, -2.0, -2.0, -2.0], ["loop"] * 6)
    out = w._finish(None, SR, "en", None, 5, [], False, first=M._LoopCut([0]))
    assert out.avg_logprob == -0.1
    assert gens == [(t, True) for t in TEMPS[1:]] + [(0.0, False)]  # the batch's cut decode, then whole


def test_finish_with_a_beat_goes_on_past_a_cut_beam_attempt(monkeypatch):
    w, gens, _scored = _stood_in(monkeypatch, [-0.1, -1.4, -0.4, -2.0, -2.0, -2.0],
                                 ["loop", "fine", "fine", "fine", "fine", "fine"])
    out = w._finish(None, SR, "de", None, 5, [], False, beat=-0.6)
    assert out.avg_logprob == -0.4 and [t for t, _loop in gens] == [0.0, 0.2, 0.4]


@pytest.mark.parametrize("all_loop", [False, True])
def test_finish_with_timestamp_tokens_treats_a_cut_attempt_as_the_whole_loop(monkeypatch, all_loop):
    """DiCoW's path (timestamp tokens): a cut attempt fails as a loop, the fallback goes on at the next temperature;
    where every attempt loops the cut one is decoded whole, with timestamp tokens, and that is kept."""
    kinds = ["loop"] * 6 if all_loop else ["loop", "fine", "fine", "fine", "fine", "fine"]
    w, gens, scored = _stood_in(monkeypatch, [-0.1, -1.4, -0.4, -2.0, -2.0, -2.0], kinds)
    w.timestamped = True
    inner, stamped = w._generate, []

    def gen(*a, timestamps=False, **k):
        stamped.append(timestamps)
        return inner(*a, timestamps=timestamps, **k)

    monkeypatch.setattr(w, "_generate", gen)
    monkeypatch.setattr(w, "_segment_text_tokens", lambda seq: [t for t in seq if t < 50257])
    out = w._finish(None, SR, "en", None, 5, [], False)
    assert all(stamped) and all(not att for _tok, att in scored)
    if all_loop:
        assert out.avg_logprob == -0.1 and out.text == LOOP
        assert gens == [(t, True) for t in TEMPS] + [(0.0, False)]
    else:
        assert out.avg_logprob == -0.4 and out.text == FINE
        assert gens == [(0.0, True), (0.2, True), (0.4, True)]


def test_loop_text_reads_a_row_as_the_fallback_reads_its_tokens():
    """With timestamp tokens, the text of the row's segments (what the fallback's repetition test decodes from
    _segment_text_tokens); without, that of its text tokens. A character tokenizer, so a text tokenized again gives
    itself back."""
    w = _wrapper()
    w.processor.tokenizer.encode = lambda text, add_special_tokens=False: [ord(c) for c in text]
    w._decode = lambda ids: "".join(chr(t) for t in ids)
    sot, en, tr, nots, eot = 50258, 50259, 50360, 50364, 50257
    stamped = [sot, en, tr, 50365, *map(ord, "hi"), 50400, 50400, *map(ord, " yo"), 50420, eot]
    seq = w._timestamped_tokens(stamped)
    assert w._loop_text(stamped, True) == " hi yo" == w._decode(w._segment_text_tokens(seq))
    assert w._loop_text(stamped[:-1], True) == " hi yo"  # a row still running: no end token yet
    plain = [sot, en, tr, nots, *map(ord, "hi yo"), eot]
    assert w._loop_text(plain, False) == "hi yo" == w._decode(w._text_tokens(plain))


def test_dicow_takes_its_loop_stop_from_the_target_speaker_config(monkeypatch):
    from audioanalizer.pipeline.stages import speaker_stt as T

    made = types.SimpleNamespace(set_sdpa=lambda on: None)
    monkeypatch.setattr(T.Dicow, "load", classmethod(lambda cls, repo, **k: made))
    assert Config().stt.target_speaker.loop_stop is True
    for on in (True, False):
        cfg = Config()
        cfg.stt.target_speaker.backend = "dicow"
        cfg.stt.target_speaker.loop_stop = on
        assert T.SpeakerStt()._load(types.SimpleNamespace(config=cfg, device="cpu")) is made
        assert made.loop_stop is on


def test_loop_stop_is_on_in_the_config_and_off_in_a_wrapper_the_router_did_not_set():
    assert Config().stt.loop_stop is True
    assert M.Whisper.loop_stop is False  # the router sets it from the config at every load


# --------------------------------------------------------------- the criterion (torch, transformers)


def _words(ids, start=3, eot=2):
    out = []
    for t in ids[start:]:
        if t == eot:
            break
        out.append(f"word{t}")
    return " ".join(out)


def test_loop_stop_reads_every_few_tokens_and_holds_once_every_row_loops(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 8)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    eot, keep = 2, 2
    prompt = [1, 5, 6]

    def rows_at(n, tail):
        return torch.tensor([prompt + [10 + (i % 2) for i in range(n - 1)] + [t] for t in tail])

    stop = M._loop_stop_class()(_words, eot, keep)
    fired = None
    for n in range(1, 60):
        rows = rows_at(n, [10, 11, 12, 13])
        out = stop(rows, None)
        texts = [_words(r) for r in rows.tolist()]
        due = (n >= 8 and n % 4 == 0 and all(len(zlib.compress(x.encode())) * M.LOOP_STOP_RATIO < len(x.encode())
                                             for x in texts))
        if fired is None and due:
            fired = n
        assert out.tolist() == [fired is not None] * 4
    assert fired is not None and stop.fired_at == fired
    # an end token among the top rows, ever, keeps it from holding; one below them does not
    for tail_at_3, holds in (([12, eot, 12, 12], False), ([12, 12, eot, 12], True)):
        stop = M._loop_stop_class()(_words, eot, keep)
        for n in range(1, 60):
            stop(rows_at(n, tail_at_3 if n == 3 else [10, 11, 12, 13]), None)
        assert (stop.fired_at is not None) == holds
    # past_ended (stt.loop_stop_ended): a top row that ended no longer keeps a beam clip from it, which it marks
    # unsure, at the same read as a clip without one; sampling (keep 1) is left as it was
    for tail_at_3, k, unsure in (([12, eot, 12, 12], keep, True), ([12, 12, eot, 12], keep, False),
                                 ([eot, 12, 12, 12], 1, None)):
        stop = M._loop_stop_class()(_words, eot, k, past_ended=True)
        for n in range(1, 60):
            stop(rows_at(n, tail_at_3 if n == 3 else [10, 11, 12, 13]), None)
        if unsure is None:
            assert not stop.past_ended and stop.fired_at is None
        else:
            assert stop.fired_at == fired and stop.unsure == [unsure]


@pytest.mark.parametrize("best_is_loop", [True, False])
def test_generate_many_decodes_whole_where_an_ended_hypothesis_beats_the_cut_loop(monkeypatch, best_is_loop):
    """loop_ended: a beam clip whose best candidate ended at its second step is cut once every candidate loops.
    Where generate then gives back the cut loop (its best), it is a _LoopCut as before; where it gives back the ended
    hypothesis (shorter than the cut), the decode runs again whole, without the criterion, and that is the result.
    Off, the clip is not cut."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutput

    from tests.test_stt import _wrapper

    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 8)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    start, eot = [50258, 50259, 50360, 50364], 50257
    loop = [11 + (i % 2) for i in range(80)]
    ended = [40, eot]
    beams = 2
    w = _wrapper()
    w.processor.tokenizer.decode = lambda ids, **k: " ".join(f"w{t}" for t in ids)
    w._wgraph_off, w._lag_off, w.loop_stop, w.loop_ended = True, True, True, True
    calls = []

    def generate(**kw):
        crit = kw.get("stopping_criteria")
        calls.append(crit is not None)
        if crit is None:  # the whole decode: the loop overtook the ended hypothesis, to the limit
            return torch.tensor([start + loop])
        held = None
        for n in range(1, len(loop) + 1):  # the best candidate ends at step 2 ([40, eot]), then every one loops
            top = ended[:n] if n <= len(ended) else loop[:n]
            rows = [start + top] + [start + loop[:n]] * (2 * beams - 1)
            if bool(crit(torch.tensor(rows), None)[0]):
                held = n
                break
        if held is None:  # run on to the limit: the loop overtook the ended one
            return torch.tensor([start + loop])
        best = loop[:held] if best_is_loop else ended[:-1]
        return torch.tensor([start + best + [eot] * (len(loop) - len(best))])

    w.model.generate, w.model.device = generate, "cpu"
    enc = BaseModelOutput(last_hidden_state=torch.zeros(1, 4, 8))
    out = w._generate_many(enc, "en", [], beams, 0.0)
    if best_is_loop:
        assert calls == [True] and isinstance(out[0], M._LoopCut) and len(out[0]) < len(loop)
        assert out[0] == loop[: len(out[0])]
    else:
        assert calls == [True, False] and not isinstance(out[0], M._LoopCut) and out[0] == loop
    w.loop_ended, calls[:] = False, []  # off: the clip with the ended candidate is never cut, and runs once
    out = w._generate_many(enc, "en", [], beams, 0.0)
    assert calls == [True] and not isinstance(out[0], M._LoopCut) and out[0] == loop


def test_loop_stop_ended_is_on_in_the_config_and_reaches_whisper_at_load(monkeypatch):
    assert Config().stt.loop_stop_ended is True and M.Whisper.loop_ended is False

    class Loaded:
        loop_stop = loop_ended = False

        @classmethod
        def load(cls, repo, **kw):
            return cls()

    from audioanalizer.pipeline.stages import stt as stt_mod
    from tests.test_stt import _ctx

    monkeypatch.setattr(M, "Whisper", Loaded)
    ctx = _ctx([(0.0, 1.0)])
    got = stt_mod.Stt()._load(ctx, stt_mod.Route("whisper", "w"))
    assert got.loop_stop is True and got.loop_ended is True
    ctx.config.stt.loop_stop_ended = False
    assert stt_mod.Stt()._load(ctx, stt_mod.Route("whisper", "w2")).loop_ended is False


def test_loop_stop_ends_generate_early_and_the_cut_is_where_the_whole_decode_goes(monkeypatch):
    """A tiny random Whisper (float64, CPU), a logits processor forcing a two-token loop: beam search and seeded
    sampling end at the criterion's step instead of max_new_tokens; sampling's tokens are the whole decode's up to
    there, and beam search's best sequence too (the forced loop leaves no other)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteriaList
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput

    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 12)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=1,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to(torch.float64).eval()
    feats = torch.randn(1, 16, 100, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    with torch.inference_mode():
        hidden = model.get_encoder()(feats).last_hidden_state
    prompt = torch.tensor([[1, 5, 6]])

    class Loop(LogitsProcessor):
        def __call__(self, input_ids, scores):
            nxt = torch.where(input_ids[:, -1] == 10, 11, 10)
            bias = torch.full_like(scores, -8.0)
            bias[:, 2] = -1e4  # no end token: the whole decode runs to max_new_tokens
            bias.scatter_(1, nxt[:, None], 0.0)
            return scores + bias

    def run(beams, sample, cut):
        kw = {"num_beams": beams, "max_new_tokens": 48, "logits_processor": LogitsProcessorList([Loop()])}
        kw.update(do_sample=True, top_k=0, temperature=0.9) if sample else kw.update(do_sample=False)
        if cut is not None:
            kw["stopping_criteria"] = StoppingCriteriaList([cut])
        torch.manual_seed(7)
        with torch.inference_mode():
            out = GenerationMixin.generate(model, encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                                           decoder_input_ids=prompt, **kw)
        return out.tolist()[0] if not hasattr(out, "sequences") else out.sequences.tolist()[0]

    for beams, sample in [(3, False), (1, True)]:
        whole = run(beams, sample, None)
        cut = M._loop_stop_class()(_words, 2, 1 if sample else beams)
        got = run(beams, sample, cut)
        assert len(whole) == 3 + 48 and cut.fired_at is not None
        assert cut.fired_at >= 12 and cut.fired_at % 4 == 0
        assert len(got) == 3 + cut.fired_at
        assert got == whole[: len(got)]


def test_loop_stop_holds_for_each_clip_of_a_batch_on_its_own(monkeypatch):
    """Two clips of two rows kept each (four candidates a clip): the looping one's rows hold from its read on, the
    other's never; a clip whose top candidate ended once is never read as a loop."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 8)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    eot, keep, prompt = 2, 2, [1, 5, 6]

    def rows_at(n, ended_at=None):
        loop = [prompt + [10 + (i % 2) for i in range(n - 1)] + [t] for t in (10, 11, 12, 13)]
        other = [prompt + [20 + (i % 70) for i in range(n - 1)] + [t] for t in (90, 91, 92, 93)]
        if ended_at == n:
            loop[1][-1] = eot
        return torch.tensor(loop + other)

    stop = M._loop_stop_class()(_words, eot, keep, 2)
    first = None
    for n in range(1, 60):
        out = stop(rows_at(n), None).tolist()
        if first is None and stop.fired[0] is not None:
            first = n
        assert out == [first is not None] * 4 + [False] * 4
    assert first is not None and stop.fired == [first, None] and stop.fired_at == first
    assert first % 4 == 0 and first >= 8
    stop = M._loop_stop_class()(_words, eot, keep, 2)
    for n in range(1, 60):
        assert stop(rows_at(n, ended_at=3), None).tolist() == [False] * 8
    assert stop.fired == [None, None]


def test_generate_many_gives_a_cut_clip_its_tokens_to_the_cut_and_the_others_their_own(monkeypatch):
    """The wrapper over generate (stood in: the criterion read on two clips' candidates step by step, then the rows
    returned as generate pads a batch, here with a text token): the looping clip a _LoopCut of its tokens to the read
    that held, the other its own text; loop_stop off, nothing is cut."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutput

    from tests.test_stt import _wrapper

    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 8)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    start, eot, pad = [50258, 50259, 50360, 50364], 50257, 7
    loop = [11 + (i % 2) for i in range(80)]
    other = [100 + i for i in range(39)] + [eot]  # past the cut: the cut row is padded
    beams = 2

    def make(on):
        w = _wrapper()
        w.processor.tokenizer.decode = lambda ids, **k: " ".join(f"w{t}" for t in ids)
        w._wgraph_off, w._lag_off, w.loop_stop = True, True, on
        seen = {}

        def generate(**kw):
            crit = kw.get("stopping_criteria")
            n_loop = len(loop)
            if crit is not None:
                for n in range(1, len(loop) + 1):
                    rows = [start + loop[:n]] * (2 * beams) + [start + (other + [pad] * 80)[:n]] * (2 * beams)
                    held = crit(torch.tensor(rows), None)
                    if bool(held[0]):
                        n_loop = n
                        break
            seen["n"] = n_loop
            width = len(start) + max(n_loop, len(other))
            rows = [start + loop[:n_loop], start + other]
            return torch.tensor([r + [pad] * (width - len(r)) for r in rows])

        w.model.generate, w.model.device = generate, "cpu"
        return w, seen

    enc = BaseModelOutput(last_hidden_state=torch.zeros(2, 4, 8))
    w, seen = make(True)
    out = w._generate_many(enc, "en", [], beams, 0.0)
    n = seen["n"]
    assert isinstance(out[0], M._LoopCut) and out[0] == loop[:n] and n < len(loop)
    assert not isinstance(out[1], M._LoopCut) and out[1] == other[:-1]
    assert M.compression_ratio(w._decode(loop[:n])) > M.LOOP_STOP_RATIO
    assert n == 8 or M.compression_ratio(w._decode(loop[: n - 4])) <= M.LOOP_STOP_RATIO
    w, seen = make(False)
    out = w._generate_many(enc, "en", [], beams, 0.0)
    assert not any(isinstance(r, M._LoopCut) for r in out) and out[1] == other[:-1]
    assert out[0] == loop  # loop_stop off: the decode to its end (the pad is a text token here)


def test_loop_stop_ends_one_clip_of_a_batch_and_leaves_the_other_as_it_was(monkeypatch):
    """The tiny Whisper on two clips at once: clip 0 forced into a two-token loop, clip 1 through 30 distinct tokens
    to an end token. With the criterion, beam search and seeded sampling stop at clip 1's end instead of
    max_new_tokens; clip 1's tokens are the whole decode's, clip 0's those of its decode alone with the criterion
    (the whole decode's first ones: the forced loop leaves no other)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteriaList
    from transformers.generation.utils import GenerationMixin
    from transformers.modeling_outputs import BaseModelOutput

    monkeypatch.setattr(M, "LOOP_STOP_MIN_TOKENS", 12)
    monkeypatch.setattr(M, "LOOP_STOP_EVERY", 4)
    cfg = transformers.WhisperConfig(vocab_size=96, num_mel_bins=16, d_model=32, encoder_layers=1,
                                     decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                                     encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50,
                                     max_target_positions=64, decoder_start_token_id=1, pad_token_id=0,
                                     eos_token_id=2, bos_token_id=1)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.WhisperForConditionalGeneration(cfg).to(torch.float64).eval()
    feats = torch.randn(2, 16, 100, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    with torch.inference_mode():
        hidden = model.get_encoder()(feats).last_hidden_state

    class Forced(LogitsProcessor):
        def __init__(self, items):
            self.items = items

        def __call__(self, input_ids, scores):
            n_rows, length = input_ids.shape
            clip = torch.arange(n_rows) // (n_rows // self.items)
            last = input_ids[:, -1]
            loop = torch.where(last == 10, 11, 10)
            walk = torch.where((last >= 20) & (last < 80), last + 1, 20)
            nxt = torch.where(clip == 0, loop, walk)
            bias = torch.full_like(scores, -8.0)
            bias[:, 2] = -1e4
            if length - 3 >= 30:  # clip 1 ends
                nxt = torch.where(clip == 1, 2, nxt)
                bias[clip == 1, 2] = -8.0
            bias.scatter_(1, nxt[:, None], 0.0)
            return scores + bias

    def run(beams, sample, cut, items):
        kw = {"num_beams": beams, "max_new_tokens": 48, "logits_processor": LogitsProcessorList([Forced(items)])}
        kw.update(do_sample=True, top_k=0, temperature=0.9) if sample else kw.update(do_sample=False)
        if cut is not None:
            kw["stopping_criteria"] = StoppingCriteriaList([cut])
        torch.manual_seed(7)
        with torch.inference_mode():
            out = GenerationMixin.generate(model, encoder_outputs=BaseModelOutput(last_hidden_state=hidden[:items]),
                                           decoder_input_ids=torch.tensor([[1, 5, 6]] * items), **kw)
        return out.tolist() if not hasattr(out, "sequences") else out.sequences.tolist()

    def text(row):
        return [t for t in row[3:] if t not in (0, 2)]

    pad = {0, 2}  # what generate fills an ended row with (its pad token, or the end token standing in for one)
    for beams, sample in [(3, False), (1, True)]:
        keep = 1 if sample else beams
        whole = run(beams, sample, None, 2)
        cut = M._loop_stop_class()(_words, 2, keep, 2)
        got = run(beams, sample, cut, 2)
        assert len(whole[0]) == 3 + 48 and cut.fired[0] is not None and cut.fired[1] is None
        n = cut.fired[0]
        assert 12 <= n < 30 and n % 4 == 0
        assert len(got[0]) < 3 + 48  # ended at clip 1's end
        assert text(got[1]) == text(whole[1]) and len(text(got[1])) == 30 and got[1][3 + 30] == 2
        assert got[0][: 3 + n] == whole[0][: 3 + n] and set(got[0][3 + n:]) <= pad
        if not sample:  # (a sampled clip alone draws other numbers)
            alone_cut = M._loop_stop_class()(_words, 2, keep, 1)
            alone = run(beams, sample, alone_cut, 1)[0]
            assert alone_cut.fired_at == n and alone[: 3 + n] == got[0][: 3 + n] and set(alone[3 + n:]) <= pad
