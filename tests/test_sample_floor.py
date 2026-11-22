"""stt.alt_sample_floor (review STA-01, 2026-11-19): a second-language Whisper decoding is kept only when it is
more probable than the first, so its sampling attempts stop once their log-probabilities show that their mean is
below the floor, and a decoding that cannot be kept is not finished. decode_against must give what
decode_with_fallback gives wherever the result could be kept, the same attempts tried in the same order; the stop
itself (_SampleFloor) only reads the scores. torch and transformers only for the last tests (the MSI)."""

from __future__ import annotations

import itertools
import random
import types

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.stages import stt as stt_mod
from audioanalizer.pipeline.stages import stt_models as M

SR = 16000
TEMPS = M.WHISPER_TEMPERATURES
LOOP, SAID_TWICE, FINE = "ha " * 60, "lo " * 14, "fine words"  # > 4, in (2.4, 4], <= 2.4


def _ratio_text(kind: str) -> str:
    return {"loop": LOOP, "twice": SAID_TWICE, "fine": FINE}[kind]


def _ladder(rng: random.Random, beat: float):
    """One true attempt per temperature: (avg, no_speech, text kind), and whether the floor would stop it (a
    sampling attempt below min(beat, -1) - slack, no silence)."""
    out = []
    for t in TEMPS:
        avg = rng.choice([-0.2, -0.6, -0.95, -1.05, -1.4, -2.5, -4.0, beat + 0.01, beat - 0.01])
        kind = rng.choice(["loop", "twice", "fine"])
        nsp = rng.choice([0.01, 0.01, 0.3, 0.7]) if t == 0.0 else None
        out.append([t, avg, nsp, kind])
    beam_nsp = out[0][2]
    for row in out:
        row[2] = beam_nsp  # every attempt of a decoding has the beam attempt's no_speech_prob
    return out


def _run(ladder, beat: float, slack: float = 0.05):
    """decode_with_fallback over the true attempts and decode_against with the floor's stops."""
    made: dict[float, M.WhisperScore] = {}
    calls: list[tuple[str, float]] = []

    def true(t):
        k = TEMPS.index(t)
        _t, avg, nsp, _kind = ladder[k]
        if t not in made:
            made[t] = M.WhisperScore([k], avg, nsp, np.ones(1))
        return made[t]

    def text(tokens):
        return _ratio_text(ladder[tokens[0]][3])

    plain, plain_silent = M.decode_with_fallback(true, text)

    def bounded(t):
        calls.append(("attempt", t))
        k = TEMPS.index(t)
        _t, avg, nsp, _kind = ladder[k]
        if (t > 0 and nsp <= M.SAMPLE_FLOOR_MAX_NO_SPEECH
                and avg < min(beat, M.WHISPER_MIN_LOGPROB) - slack):
            return None
        return true(t)

    def full(t):
        calls.append(("full", t))
        return true(t)

    got, got_silent = M.decode_against(bounded, full, text, beat)
    return (plain, plain_silent), (got, got_silent), calls


def _kept(result, silent, beat) -> bool:
    return (not silent) and result.avg_logprob > beat


@pytest.mark.parametrize("seed", range(300))
def test_decode_against_keeps_what_decode_with_fallback_keeps(seed):
    rng = random.Random(seed)
    beat = rng.choice([-0.3, -0.8, -1.0, -1.3, -2.0])
    ladder = _ladder(rng, beat)
    (plain, plain_silent), (got, got_silent), calls = _run(ladder, beat)
    if got is None:
        assert not got_silent
        assert not _kept(plain, plain_silent, beat)  # what it left unfinished could not have been kept
    else:
        assert got is plain and got_silent == plain_silent
    # the same temperatures in the same order, up to where decode_with_fallback stopped
    tried = [t for kind, t in calls if kind == "attempt"]
    assert tried == list(TEMPS[: len(tried)])
    fulls = [t for kind, t in calls if kind == "full"]
    assert all(t > 0 for t in fulls)


def test_a_stopped_attempt_is_run_to_its_end_only_where_the_pool_turns_on_it():
    beat = -0.5
    # every finished attempt loops, the beam one above beat: whether the stopped ones loop decides the pool
    ladder = [[0.0, -0.3, 0.01, "loop"]] + [[t, -3.0, 0.01, kind]
                                              for t, kind in zip(TEMPS[1:], ["fine", "loop", "loop", "loop", "loop"],
                                                                 strict=True)]
    (plain, _plain_silent), (got, got_silent), calls = _run(ladder, beat)
    assert ("full", 0.2) in calls and got is plain and not got_silent
    assert plain.avg_logprob == -3.0  # the loop-free stopped attempt is kept (below beat: not kept by stt)
    # all of them loop: the beam attempt, above beat, is kept, as decode_with_fallback keeps it
    ladder[1][3] = "loop"
    (plain, _s), (got, _gs), calls = _run(ladder, beat)
    assert got is plain and plain.avg_logprob == -0.3
    assert [t for kind, t in calls if kind == "full"] == list(TEMPS[1:])


def test_a_loop_free_finished_attempt_decides_without_the_stopped_ones():
    beat = -0.5
    ladder = [[0.0, -0.3, 0.01, "twice"], [0.2, -3.0, 0.01, "loop"], [0.4, -0.2, 0.01, "twice"],
              [0.6, -3.0, 0.01, "fine"], [0.8, -2.0, 0.01, "loop"], [1.0, -3.0, 0.01, "fine"]]
    (plain, _s), (got, _gs), calls = _run(ladder, beat)
    assert got is plain and plain.avg_logprob == -0.2
    assert not [c for c in calls if c[0] == "full"]
    ladder[0][1], ladder[2][1] = -0.7, -0.6  # the loop-free ones at most beat: not kept, nothing more run
    (plain, ps), (got, _gs), calls = _run(ladder, beat)
    assert got is None and not _kept(plain, ps, beat) and not [c for c in calls if c[0] == "full"]


def test_a_pass_or_silence_after_stopped_attempts_is_decode_with_fallback_s():
    beat = -0.5
    ladder = [[0.0, -2.0, 0.01, "fine"], [0.2, -3.0, 0.01, "fine"], [0.4, -0.4, 0.01, "fine"]] + [
        [t, -3.0, 0.01, "fine"] for t in TEMPS[3:]]
    (plain, _s), (got, gs), calls = _run(ladder, beat)
    assert got is plain and plain.avg_logprob == -0.4 and not gs
    assert [t for kind, t in calls if kind == "attempt"] == [0.0, 0.2, 0.4]
    ladder[0][2] = 0.9  # silence: the floor is off (the beam attempt's no_speech_prob), as before
    for row in ladder:
        row[2] = 0.9
    (plain, ps), (got, gs), _calls = _run(ladder, beat)
    assert ps and gs and got is plain


def test_weights_are_let_go_but_for_the_two_that_can_still_be_kept():
    tried = [(False, M.WhisperScore([0], -0.4, 0.0, np.ones(1), np.ones(2))),
             (None, None),
             (True, M.WhisperScore([2], -2.0, 0.0, np.ones(1), np.ones(2))),
             (True, M.WhisperScore([3], -1.5, 0.0, np.ones(1), np.ones(2))),
             (False, M.WhisperScore([4], -0.9, 0.0, np.ones(1), np.ones(2)))]
    M._drop_weights_against(tried)
    held = [r is not None and r.weights is not None for _nl, r in tried]
    assert held == [True, False, False, True, False]  # the most probable of all, the most probable loop-free


# --------------------------------------------------------------- Whisper._finish with a beat


def _wrapper():
    gen = types.SimpleNamespace(
        lang_to_id={"<|en|>": 50259, "<|de|>": 50261}, decoder_start_token_id=50258,
        no_timestamps_token_id=50364, task_to_id={"transcribe": 50360, "translate": 50359},
        alignment_heads=[[7, 0]])
    model = types.SimpleNamespace(
        generation_config=gen, config=types.SimpleNamespace(median_filter_width=7, max_target_positions=448))
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=50257))
    return M.Whisper(processor, model, "cpu")


def _stood_in(monkeypatch, avgs, stops=(), nsp=0.01, kinds=None):
    """A wrapper whose decoder is stood in for: the attempt at temperature t writes [k] (k its index) and scores
    avgs[k]; a bounded generate (floor given) stops the temperatures in `stops` (None)."""
    w = _wrapper()
    gens: list[tuple[float, object]] = []
    kinds = kinds or ["fine"] * len(TEMPS)

    def gen(enc, language, prompt, beam_size, temperature, *, timestamps=False, **kw):
        gens.append((temperature, kw.get("floor")))
        if kw.get("floor") is not None and temperature in stops:
            return None
        return [TEMPS.index(temperature)]

    def score(enc, prompt, init, tokens, n_frames, *, attention):
        return M.WhisperScore(list(tokens), avgs[tokens[0]], nsp, np.full(len(tokens), 0.5))

    monkeypatch.setattr(w, "_generate", gen)
    monkeypatch.setattr(w, "_score", score)
    monkeypatch.setattr(w, "_decode", lambda ids: _ratio_text(kinds[ids[0]]))
    return w, gens


def test_finish_without_a_beat_passes_no_floor(monkeypatch):
    w, gens = _stood_in(monkeypatch, [-1.5, -1.4, -1.3, -1.2, -1.1, -0.5])
    out = w._finish(None, SR, "en", None, 1, [], False)
    assert [f for _t, f in gens] == [None] * 6 and out.avg_logprob == -0.5


def test_finish_with_a_beat_floors_only_the_sampling_attempts(monkeypatch):
    w, gens = _stood_in(monkeypatch, [-1.5, -3.0, -3.0, -0.4, -3.0, -3.0], stops={0.2, 0.4})
    out = w._finish(None, SR, "de", None, 1, [], False, beat=-0.3)
    assert gens[0] == (0.0, None)
    room = 448 - 4 - 1
    floor = (room + 1) * -1.0 * (1 + M.SAMPLE_FLOOR_MARGIN) - M.SAMPLE_FLOOR_SLACK
    assert [t for t, _f in gens] == [0.0, 0.2, 0.4, 0.6]  # stopped attempts fail: the next temperature
    assert all(f == (floor, room) for _t, f in gens[1:])
    assert out.avg_logprob == -0.4 and out.text == FINE  # the pass at 0.6, as without the floor


def test_finish_gives_no_text_where_the_decoding_cannot_be_kept(monkeypatch):
    w, _gens = _stood_in(monkeypatch, [-1.5, -3.0, -3.0, -3.0, -3.0, -3.0], stops=set(TEMPS[1:]))
    out = w._finish(None, SR, "de", 0.4, 1, [], True, beat=-0.3)
    assert (out.text, out.avg_logprob, out.words, out.language) == ("", None, [], "de")


@pytest.mark.parametrize("why", ["prompt", "first", "speech", "beat"])
def test_finish_leaves_the_floor_off(monkeypatch, why):
    w, gens = _stood_in(monkeypatch, [-1.5, -3.0, -3.0, -3.0, -3.0, -0.2], stops=set(TEMPS[1:]),
                        nsp=0.55 if why == "speech" else 0.01)
    kw = {"beat": float("-inf") if why == "beat" else -0.3}
    prompt = [50362, 1000] if why == "prompt" else []
    first = [0] if why == "first" else None
    out = w._finish(None, SR, "de", None, 1, prompt, False, first=first, **kw)
    assert out.avg_logprob == -0.2  # every attempt ran to its end
    assert all(f is None for _t, f in gens)


def test_whisper_decode_passes_the_beat_only_to_a_model_that_takes_it():
    cfg = Config().stt.model_copy(update={"alt_sample_floor": True})  # off by default
    seen = []

    class Plain:
        def transcribe(self, clip, sr, **kw):
            seen.append(kw)
            return M.WhisperTranscript("x", "de", None, -0.5, 0.01)

    class Bounds(Plain):
        bounds_alternatives = True

    stt_mod._whisper_decode(Plain(), np.zeros(SR, np.float32), "de", cfg, beat=-0.3)
    stt_mod._whisper_decode(Bounds(), np.zeros(SR, np.float32), "de", cfg, beat=-0.3)
    stt_mod._whisper_decode(Bounds(), np.zeros(SR, np.float32), "de", cfg)
    off = cfg.model_copy(update={"alt_sample_floor": False})
    stt_mod._whisper_decode(Bounds(), np.zeros(SR, np.float32), "de", off, beat=-0.3)
    stt_mod._whisper_decode(Bounds(), np.zeros(SR, np.float32), "de", Config().stt, beat=-0.3)
    assert ["beat" in kw for kw in seen] == [False, True, False, False, False]
    assert not Config().stt.alt_sample_floor
    assert seen[1]["beat"] == -0.3


# --------------------------------------------------------------- the stop itself (torch, transformers)


def test_sample_floor_sums_the_sampled_tokens_to_the_first_special_one():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    eot, room = 8, 3
    stop = M._sample_floor_class()(-5.0, 0.5, eot, room)
    rng = torch.Generator().manual_seed(0)
    rows = []
    ids = torch.zeros((2, 1), dtype=torch.long)
    for tokens in ([1, 2], [3, eot], [4, 5], [6, 7], [2, 2]):
        raw = torch.randn((2, 10), generator=rng)
        raw[:, 9] = float("-inf")  # a suppressed token
        scores = raw / 0.5  # the temperature, as generate's warper leaves them
        assert stop.processor(ids, scores) is scores
        ids = torch.cat([ids, torch.tensor(tokens)[:, None]], dim=-1)
        done = stop(ids, None)
        rows.append((torch.log_softmax(raw, dim=-1), tokens, done.clone()))
    want = [0.0, 0.0]
    for k, (lp, tokens, done) in enumerate(rows):
        for r in (0, 1):
            open_ = all(rows[j][1][r] < eot for j in range(k + 1)) and k < room
            if open_:
                want[r] += float(lp[r, tokens[r]])
        assert done.tolist() == [w < -5.0 for w in want]
    assert stop.total.tolist() == pytest.approx(want, abs=1e-5)
    assert stop.stopped() == any(w < -5.0 for w in want)


def test_sample_floor_is_at_least_the_full_vocabulary_log_probability():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    raw = torch.randn((1, 50), generator=torch.Generator().manual_seed(1))
    masked = raw.clone()
    masked[0, :10] = float("-inf")  # suppressed: what generate samples from leaves them out
    stop = M._sample_floor_class()(-1e9, 1.0, 49, 100)
    stop.processor(None, masked)
    for tok in range(10, 49):
        assert float(stop.prev[0, tok]) >= float(torch.log_softmax(raw, dim=-1)[0, tok])


def test_the_floor_cannot_stop_an_attempt_that_could_pass_or_be_kept():
    # the mean the scoring pass takes is over at most room + 1 values, each at most 0: a sum below the floor
    # leaves it below min(beat, -1) whatever the tokens after
    room = 443
    for beat, n_done, rest in itertools.product([-0.2, -1.0, -1.7], [50, 200, 443], [0, 100, 393]):
        bound = (room + 1) * min(beat, M.WHISPER_MIN_LOGPROB)
        floor = bound * (1 + M.SAMPLE_FLOOR_MARGIN) - M.SAMPLE_FLOOR_SLACK
        s = floor - 1e-6  # the sum when it stops
        n = min(room, n_done + rest)
        best_mean = s / (n + 1)  # the rest of the tokens at log-probability 0, no end token cost
        assert best_mean < min(beat, M.WHISPER_MIN_LOGPROB)
