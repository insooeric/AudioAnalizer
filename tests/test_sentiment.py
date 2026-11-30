"""Laya sentiment backend, tested with a fake `laya` module (no package, no weights).

The fake agent records every request and answers each choice question from a scripted
`score(state, label, slot)`: the unnormalised score of `label` when it is listed in
`slot` (0 = first). A score that depends on the slot only is pure position bias.
"""

from __future__ import annotations

import itertools
import math
import sys
import types

import pytest

from audioanalizer.config import TextConfig
from audioanalizer.text import sentiment

LABELS = ("negative", "neutral", "positive")
MODEL_ID = TextConfig().laya_model


class FakeAgent:
    """A laya agent with predict() only (no predict_batch)."""

    def __init__(self, score=None):
        self.score = score or (lambda state, label, slot: 1.0)
        self.requests: list[tuple[list[str], dict]] = []  # (states, questions) per call

    def _result(self, state: str, questions: dict) -> dict:
        answers = {}
        for qid, question in questions.items():
            scores = {
                key: self.score(state, label, slot)
                for slot, (key, label) in enumerate(question["criteria"].items())
            }
            total = sum(scores.values())
            probs = {key: s / total for key, s in scores.items()}
            answers[qid] = {"choice": max(probs, key=probs.get), "probabilities": probs}
        return {"answers": answers}

    def predict(self, state, questions):
        self.requests.append(([state], questions))
        return self._result(state, questions)


class FakeBatchAgent(FakeAgent):
    """A laya agent with predict_batch(states, questions) -> one result per state."""

    def predict_batch(self, states, questions):
        self.requests.append((list(states), questions))
        return [self._result(state, questions) for state in states]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, no_network):
    """Fresh model cache per test, and no socket may be opened."""
    monkeypatch.setattr(sentiment, "_AGENTS", {})
    monkeypatch.setattr(sentiment, "_LOAD_ERRORS", {})
    monkeypatch.setattr(sentiment, "_PRELOADS", {})


@pytest.fixture
def install_laya(monkeypatch):
    """Install a fake `laya` module whose load() returns `agent` or raises `load_error`
    (after `gate`, a threading.Event, is set, when one is given)."""

    def install(agent=None, *, load_error: BaseException | None = None, gate=None):
        module = types.ModuleType("laya")
        module.load_calls = []

        def load(model_id, **kwargs):
            module.load_calls.append(model_id)
            if gate is not None:
                gate.wait(10)
            if load_error is not None:
                raise load_error
            return agent

        module.load = load
        monkeypatch.setitem(sys.modules, "laya", module)
        return module

    return install


@pytest.fixture
def laya_package(monkeypatch, tmp_path):
    """Make `import laya` run the given package body (to simulate broken installs)."""

    def write(body: str) -> None:
        (tmp_path / "laya").mkdir()
        (tmp_path / "laya" / "__init__.py").write_text(body, encoding="utf-8")
        monkeypatch.delitem(sys.modules, "laya", raising=False)
        monkeypatch.syspath_prepend(str(tmp_path))

    return write


def _cfg(**kwargs) -> TextConfig:
    return TextConfig(sentiment_backend="laya", **kwargs)


def _slot_bias(state, label, slot):
    return (6.0, 3.0, 1.0)[slot]


def _by_label(table):
    """score() that depends on the utterance and the label only, never on the slot."""
    return lambda state, label, slot: table[state][label]


# ------------------------------------------------------------------ option-order rotations


def test_three_rotations_put_every_label_in_every_slot_in_one_request(install_laya):
    agent = FakeBatchAgent()
    install_laya(agent)
    sentiment.analyze([("fine", 1)], _cfg(laya_option_rotations=3))
    assert len(agent.requests) == 1  # all rotations share one request
    questions = agent.requests[0][1]
    assert len(questions) == 3
    orders = [tuple(q["criteria"].values()) for q in questions.values()]
    for slot in range(3):
        assert {order[slot] for order in orders} == set(LABELS)
    for q in questions.values():
        assert q["type"] == "choice"
        assert list(q["criteria"]) == ["A", "B", "C"]  # neutral slot keys, fixed order


def test_rotations_cancel_pure_position_bias(install_laya):
    # The old single fixed order reported this text-blind model as 60 % negative.
    install_laya(FakeBatchAgent(_slot_bias))
    probs, reason = sentiment.analyze([("fine", 2), ("ok then", 3)], _cfg())
    assert reason is None
    assert probs == {"negative": 0.3333, "neutral": 0.3333, "positive": 0.3333}


def test_answers_are_mapped_back_from_slots_to_labels(install_laya):
    table = {"great": {"negative": 0.05, "neutral": 0.15, "positive": 0.8}}
    install_laya(FakeBatchAgent(_by_label(table)))
    probs, reason = sentiment.analyze([("great", 1)], _cfg(laya_option_rotations=3))
    assert reason is None
    assert probs == {"negative": 0.05, "neutral": 0.15, "positive": 0.8}


def test_six_rotations_are_the_six_permutations(install_laya):
    agent = FakeBatchAgent()
    install_laya(agent)
    sentiment.analyze([("fine", 1)], _cfg(laya_option_rotations=6))
    orders = {tuple(q["criteria"].values()) for q in agent.requests[0][1].values()}
    assert orders == set(itertools.permutations(LABELS))


def test_one_rotation_keeps_the_listed_order(install_laya):
    agent = FakeBatchAgent()
    install_laya(agent)
    sentiment.analyze([("fine", 1)], _cfg(laya_option_rotations=1))
    (question,) = agent.requests[0][1].values()
    assert question["criteria"] == {"A": "negative", "B": "neutral", "C": "positive"}


def test_utterance_with_an_unanswered_rotation_is_left_out(install_laya):
    table = {
        "good": {"negative": 0.1, "neutral": 0.2, "positive": 0.7},
        "bad": {"negative": 0.7, "neutral": 0.2, "positive": 0.1},
    }

    class OneRotationMissing(FakeBatchAgent):
        def _result(self, state, questions):
            result = super()._result(state, questions)
            if state == "bad":
                del result["answers"]["sentiment_r2"]["probabilities"]
            return result

    install_laya(OneRotationMissing(_by_label(table)))
    probs, reason = sentiment.analyze([("good", 1), ("bad", 5)], _cfg())
    assert reason is None
    assert probs == {"negative": 0.1, "neutral": 0.2, "positive": 0.7}


# --------------------------------------------------------------------- weighting, batching


def test_word_count_weighted_mean(install_laya):
    table = {
        "good": {"negative": 0.1, "neutral": 0.2, "positive": 0.7},
        "bad": {"negative": 0.7, "neutral": 0.2, "positive": 0.1},
    }
    install_laya(FakeBatchAgent(_by_label(table)))
    probs, reason = sentiment.analyze([("good", 3), ("bad", 1), ("   ", 9)], _cfg())
    assert reason is None
    assert probs == {"negative": 0.25, "neutral": 0.2, "positive": 0.55}


def test_utterance_without_counted_words_weighs_one_word(install_laya):
    table = {
        "good": {"negative": 0.1, "neutral": 0.2, "positive": 0.7},
        "...": {"negative": 0.7, "neutral": 0.2, "positive": 0.1},
    }
    install_laya(FakeBatchAgent(_by_label(table)))
    probs, _ = sentiment.analyze([("good", 1), ("...", 0)], _cfg())
    assert probs == {"negative": 0.4, "neutral": 0.2, "positive": 0.4}


def test_all_utterances_go_to_one_predict_batch_call(install_laya):
    # A predict_batch that takes no batch_size gets every state in one call, in order.
    states = [f"u{i}" for i in range(40)]
    table = {s: {"negative": 1.0 + i, "neutral": 2.0, "positive": 40.0 - i}
             for i, s in enumerate(states)}
    agent = FakeBatchAgent(_by_label(table))
    install_laya(agent)
    probs, reason = sentiment.analyze([(s, 1) for s in states], _cfg())
    assert reason is None
    assert len(agent.requests) == 1
    batch, questions = agent.requests[0]
    assert batch == states and len(questions) == 3
    expected_negative = sum((1.0 + i) / 43.0 for i in range(40)) / 40
    assert probs["negative"] == round(expected_negative, 4)


class SizedBatchAgent(FakeBatchAgent):
    """laya's predict_batch: batch_size caps the states per forward pass, sort_by_length orders
    them by length inside it, and the results come back in input order."""

    def __init__(self, score=None):
        super().__init__(score)
        self.kwargs: list[dict] = []
        self.passes: list[list[str]] = []

    def predict_batch(self, states, questions, batch_size=None, sort_by_length=False):
        self.requests.append((list(states), questions))
        self.kwargs.append({"batch_size": batch_size, "sort_by_length": sort_by_length})
        order = list(range(len(states)))
        if sort_by_length and batch_size:
            order.sort(key=lambda i: len(states[i]))
        step = batch_size or len(states)
        results = [None] * len(states)
        for k in range(0, len(order), step):
            part = order[k:k + step]
            self.passes.append([states[i] for i in part])
            for i in part:
                results[i] = self._result(states[i], questions)
        return results


def test_a_speaker_past_laya_batch_size_goes_in_bounded_sorted_passes(install_laya):
    # 2026-11-19: one pass over every utterance took 7.4 GB of CUDA on a 100-minute meeting.
    states = [("x" * (i % 7 + 1)) + f"u{i}" for i in range(40)]
    table = {s: {"negative": 1.0 + i, "neutral": 2.0, "positive": 40.0 - i}
             for i, s in enumerate(states)}
    one, sized = FakeBatchAgent(_by_label(table)), SizedBatchAgent(_by_label(table))
    install_laya(one)
    expected = sentiment.analyze([(s, 1) for s in states], _cfg(laya_batch_size=16))
    sentiment._AGENTS.clear()
    install_laya(sized)
    assert sentiment.analyze([(s, 1) for s in states], _cfg(laya_batch_size=16)) == expected
    assert sized.kwargs == [{"batch_size": 16, "sort_by_length": True}]
    assert [len(p) for p in sized.passes] == [16, 16, 8]
    assert sized.requests[0][0] == states  # laya gets them in order; it sorts inside


@pytest.mark.parametrize(("n", "size"), [(16, 16), (5, 16), (40, 0)])
def test_one_pass_when_the_speaker_fits_or_batching_is_off(install_laya, n, size):
    # no more utterances than laya_batch_size, or laya_batch_size 0: one pass, as before
    agent = SizedBatchAgent()
    install_laya(agent)
    sentiment.analyze([(f"u{i}", 1) for i in range(n)], _cfg(laya_batch_size=size))
    assert agent.kwargs == [{"batch_size": None, "sort_by_length": False}]
    assert [len(p) for p in agent.passes] == [n]


def test_agent_without_predict_batch_gets_one_predict_per_utterance(install_laya):
    agent = FakeAgent(_slot_bias)
    install_laya(agent)
    probs, reason = sentiment.analyze([("good", 1), ("fine", 1)], _cfg())
    assert reason is None
    assert [states for states, _ in agent.requests] == [["good"], ["fine"]]
    assert all(len(questions) == 3 for _, questions in agent.requests)
    assert probs == {"negative": 0.3333, "neutral": 0.3333, "positive": 0.3333}


def test_text_is_cut_to_laya_max_len(install_laya):
    agent = FakeBatchAgent()
    install_laya(agent)
    sentiment.analyze([("  hello world  ", 2)], _cfg(laya_max_len=5))
    assert agent.requests[0][0] == ["hello"]


# ------------------------------------------------------------------- unusable answers


def test_answers_without_probabilities_are_not_used(install_laya):
    # A bare choice is not a probability: it must not become a one-hot distribution.
    class ChoiceOnly(FakeBatchAgent):
        def _result(self, state, questions):
            return {"answers": {qid: {"choice": "A"} for qid in questions}}

    install_laya(ChoiceOnly())
    assert sentiment.analyze([("fine", 1)], _cfg()) == (
        None,
        "laya returned no option probabilities",
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, "high", None])
def test_invalid_probabilities_are_not_used(install_laya, bad):
    class BadValue(FakeBatchAgent):
        def _result(self, state, questions):
            result = super()._result(state, questions)
            result["answers"]["sentiment_r0"]["probabilities"]["A"] = bad
            return result

    install_laya(BadValue())
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None and reason == "laya returned no option probabilities"


def test_result_count_mismatch_gives_reason(install_laya):
    class DropsOne(FakeBatchAgent):
        def predict_batch(self, states, questions):
            return super().predict_batch(states, questions)[1:]

    install_laya(DropsOne())
    probs, reason = sentiment.analyze([("a", 1), ("b", 1)], _cfg())
    assert probs is None and reason == "laya returned 1 results for 2 utterances"


def test_inference_errors_propagate(install_laya):
    # Only loading is guarded; a failure inside predict is a bug to surface, not hide.
    class Broken(FakeBatchAgent):
        def predict_batch(self, states, questions):
            raise KeyError("sentiment_r0")

    install_laya(Broken())
    with pytest.raises(KeyError):
        sentiment.analyze([("fine", 1)], _cfg())


# ----------------------------------------------------------------- availability, loading


def test_backend_none_never_loads(install_laya):
    module = install_laya(FakeBatchAgent())
    cfg = TextConfig(sentiment_backend="none")
    assert sentiment.availability(cfg) == (False, "sentiment backend is 'none'")
    assert sentiment.analyze([("fine", 1)], cfg) == (None, "sentiment backend is 'none'")
    assert module.load_calls == []


def test_blank_utterances_do_not_load_the_model(install_laya):
    module = install_laya(FakeBatchAgent())
    assert sentiment.analyze([("  ", 3), ("", 0)], _cfg()) == (None, "no text")
    assert module.load_calls == []


def test_availability_imports_but_does_not_load(install_laya):
    module = install_laya(FakeBatchAgent())
    assert sentiment.availability(_cfg()) == (True, None)
    assert module.load_calls == []


def test_model_is_loaded_once_per_process(install_laya):
    module = install_laya(FakeBatchAgent())
    sentiment.analyze([("fine", 1)], _cfg())
    sentiment.analyze([("ok", 1)], _cfg())
    assert module.load_calls == [MODEL_ID]


def test_missing_package_names_it_and_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "laya", None)  # import laya -> ModuleNotFoundError
    ok, reason = sentiment.availability(_cfg())
    assert not ok
    assert "'laya' is not installed" in reason and "pip install laya" in reason
    assert sentiment.analyze([("fine", 1)], _cfg()) == (None, reason)


def test_missing_dependency_is_named(laya_package):
    laya_package("raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n")
    ok, reason = sentiment.availability(_cfg())
    assert not ok
    assert "dependency 'torch' is missing" in reason and "pip install laya" in reason


def test_broken_install_is_reported_not_raised(laya_package):
    laya_package("raise OSError('[WinError 126] The specified module could not be found')\n")
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None
    assert reason == (
        "Python package 'laya' is installed but cannot be imported "
        "(OSError: [WinError 126] The specified module could not be found)"
    )


class LocalEntryNotFoundError(FileNotFoundError):
    """Stands in for huggingface_hub's offline cache miss (a FileNotFoundError)."""


def test_missing_weights_give_reason_with_download_hint(install_laya):
    error = LocalEntryNotFoundError(
        "Cannot find an appropriate cached snapshot folder for the specified revision\n"
        "on the local disk and outgoing traffic has been disabled."
    )
    module = install_laya(load_error=error)
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None
    assert reason.startswith(
        f"laya model '{MODEL_ID}' is missing or incomplete in the local model cache"
    )
    assert "LocalEntryNotFoundError: Cannot find an appropriate cached snapshot" in reason
    assert "outgoing traffic" not in reason  # first line of the message only
    assert "scripts/download_models.py --only required" in reason
    # the failure is remembered: the next speaker does not retry the load
    assert sentiment.analyze([("ok", 1)], _cfg()) == (None, reason)
    assert module.load_calls == [MODEL_ID]


def test_transformers_offline_oserror_gets_the_download_hint(install_laya):
    # transformers reports files missing offline as a plain OSError, not FileNotFoundError.
    install_laya(load_error=OSError(
        "We couldn't connect to 'https://huggingface.co' to load the files, and couldn't "
        "find them in the cached files."
    ))
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None
    assert "OSError: We couldn't connect" in reason
    assert "scripts/download_models.py --only required" in reason


class GatedRepoError(OSError):
    """Stands in for huggingface_hub's HfHubHTTPError family (OSErrors)."""


@pytest.mark.parametrize(
    "error",
    [
        GatedRepoError("Access to model is restricted"),
        RuntimeError("PytorchStreamReader failed reading zip archive"),
        ImportError("cannot import name 'AutoModel' from 'transformers'"),
    ],
)
def test_other_load_failures_give_reason(install_laya, error):
    install_laya(load_error=error)
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None
    assert type(error).__name__ in reason and str(error) in reason


def test_unexpected_load_errors_propagate(install_laya):
    # Exactly ImportError / OSError / RuntimeError are guarded; anything else is a bug.
    install_laya(load_error=ValueError("bad question schema"))
    with pytest.raises(ValueError):
        sentiment.analyze([("fine", 1)], _cfg())


def test_calibration_note_says_uncalibrated():
    assert isinstance(sentiment.CALIBRATION_NOTE, str)
    assert "uncalibrated" in sentiment.CALIBRATION_NOTE


# ------------------------------------------------------------------ preload (opt-tail)


def test_preload_loads_on_a_thread_and_analyze_waits_for_that_load(install_laya):
    import threading

    gate = threading.Event()
    module = install_laya(FakeBatchAgent(), gate=gate)
    sentiment.preload(_cfg())
    thread = sentiment._PRELOADS[MODEL_ID]
    assert thread.is_alive() and thread is not threading.current_thread()
    threading.Timer(0.05, gate.set).start()
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())  # waits for the preload
    assert reason is None and probs is not None
    assert module.load_calls == [MODEL_ID]  # one load, the preload's
    sentiment.settle()
    assert not thread.is_alive()


def test_preload_starts_nothing_for_another_backend_a_loaded_model_or_twice(install_laya):
    module = install_laya(FakeBatchAgent())
    sentiment.preload(TextConfig(sentiment_backend="none"))
    assert sentiment._PRELOADS == {}
    sentiment.preload(_cfg())
    sentiment.preload(_cfg())
    sentiment.settle()
    assert list(sentiment._PRELOADS) == [MODEL_ID]
    sentiment._PRELOADS.clear()
    sentiment.preload(_cfg())  # loaded already
    assert sentiment._PRELOADS == {}
    assert module.load_calls == [MODEL_ID]


def test_a_guarded_failure_in_preload_is_remembered_as_analyze_would(install_laya):
    module = install_laya(load_error=OSError("no weights in the cache"))
    sentiment.preload(_cfg())
    sentiment.settle()
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert probs is None and "no weights in the cache" in reason
    assert module.load_calls == [MODEL_ID]  # not retried


def test_an_unexpected_failure_in_preload_is_left_to_analyze_to_raise(install_laya):
    module = install_laya(load_error=ValueError("bad question schema"))
    sentiment.preload(_cfg())
    sentiment.settle()
    with pytest.raises(ValueError):
        sentiment.analyze([("fine", 1)], _cfg())
    assert module.load_calls == [MODEL_ID, MODEL_ID]


def test_release_lets_the_models_go_and_the_next_call_loads_again(install_laya):
    module = install_laya(FakeBatchAgent())
    sentiment._LOAD_ERRORS["other"] = "it failed"
    sentiment.preload(_cfg())
    sentiment.release()  # waits for a load in flight
    assert sentiment._AGENTS == {} and sentiment._PRELOADS == {}
    assert sentiment._LOAD_ERRORS.pop("other") == "it failed"  # not tried again
    sentiment.preload(_cfg())
    probs, reason = sentiment.analyze([("fine", 1)], _cfg())
    assert reason is None and probs is not None
    assert module.load_calls == [MODEL_ID, MODEL_ID]


def test_text_metrics_lets_its_loaded_models_go(monkeypatch):
    from audioanalizer.pipeline.stages.text_metrics import TextMetrics

    calls = []
    monkeypatch.setattr(sentiment, "release", lambda: calls.append("sentiment"))
    stage = TextMetrics()
    stage._accent_cache = {("a", "cuda"): (object(), None), ("b", "cuda"): (None, "why")}
    stage.release_late()
    assert calls == ["sentiment"]
    assert stage._accent_cache == {("b", "cuda"): (None, "why")}  # a failed load is not tried again


def test_text_metrics_preloads_only_with_the_laya_backend_and_some_text(monkeypatch):
    from pathlib import Path

    from audioanalizer.config import Config
    from audioanalizer.pipeline.base import Context, SttSegment
    from audioanalizer.pipeline.stages.text_metrics import TextMetrics

    asked = []
    monkeypatch.setattr(sentiment, "preload", lambda tcfg: asked.append(tcfg.laya_model))
    cfg = Config()
    cfg.text.sentiment_backend = "laya"
    ctx = Context(config=cfg, input_path=Path("x.wav"))
    TextMetrics().preload(ctx)  # no transcript
    ctx.stt_segments = [SttSegment(0.0, 1.0, "  ", "en", None, None)]
    TextMetrics().preload(ctx)  # blank text only
    ctx.stt_segments.append(SttSegment(1.0, 2.0, "fine", "en", None, None))
    TextMetrics().preload(ctx)
    cfg.text.sentiment_backend = "none"
    TextMetrics().preload(ctx)
    assert asked == [cfg.text.laya_model]


def test_laya_is_asked_about_its_cpu_path_on_the_cpu_only():
    asked = []
    module = types.SimpleNamespace(
        _can_use_cpu_head=lambda layer, h: asked.append((layer, h)) or True)
    sentiment._off_cpu(module, "_can_use_cpu_head")
    sentiment._off_cpu(module, "_can_use_cpu_windows")  # another laya has no such function
    cpu, cuda = (types.SimpleNamespace(device=types.SimpleNamespace(type=t)) for t in ("cpu", "cuda"))
    assert module._can_use_cpu_head("layer", cuda) is False and not asked
    assert module._can_use_cpu_head("layer", cpu) is True and asked == [("layer", cpu)]
    once = module._can_use_cpu_head
    sentiment._off_cpu(module, "_can_use_cpu_head")
    assert module._can_use_cpu_head is once and not hasattr(module, "_can_use_cpu_windows")
