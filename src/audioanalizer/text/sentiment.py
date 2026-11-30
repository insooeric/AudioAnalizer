"""Text sentiment from the optional Laya typed-decision model (backend "laya").

Definitions:
- utterance question: one Laya "choice" question, "Overall sentiment of this utterance",
  whose options are the labels negative / neutral / positive behind the neutral slot keys
  A, B, C (the model shows label bias when the option keys are the class names).
- option-order rotations: where an option sits changes Laya's answer, so every utterance
  is asked `text.laya_option_rotations` times with the labels in different slots: first
  the cyclic rotations of (negative, neutral, positive), then those of the reverse order.
  With 3 (the default) or 6 rotations every label sits in every slot equally often, so
  position favours no label; other counts only reduce the bias. The rotations go in as
  separate questions of one request, so they share one forward pass.
- utterance probabilities: per label, the mean over the rotations of the probability of
  the slot that label was shown in. An utterance with any rotation unanswered is left out
  (a partial set of rotations would bring the position bias back).
- speaker sentiment: the word-count-weighted mean of the utterance probabilities (an
  utterance weighs at least one word), rounded to 4 decimals.

laya-multilingual ships without fitted temperatures, so these probabilities are
uncalibrated (over-confident); text_metrics adds CALIBRATION_NOTE to the language's notes
whenever sentiment was computed.

The package is imported lazily and the model is loaded once per process, by the first
analyze call or ahead of it by `preload` (on a thread, which analyze then waits for). A missing
package or missing weights give (None, reason with an install / download hint), never an
exception; text_metrics records the reason in `language_support[].skipped_metrics`.
"""

from __future__ import annotations

import functools
import inspect
import math
import threading
from typing import Any

from audioanalizer.config import TextConfig

# Added to language_support notes whenever sentiment was computed (text_metrics does it).
CALIBRATION_NOTE = (
    "sentiment: laya-multilingual probabilities are uncalibrated (no fitted temperature)"
)

_LABELS = ("negative", "neutral", "positive")
_SLOT_KEYS = ("A", "B", "C")  # option keys in slot order: A is listed first
_INSTRUCTIONS = "Overall sentiment of this utterance"
_REASON_DETAIL_MAX_CHARS = 200  # exception text kept in a language_support note
_INSTALL_HINT = "install it with `pip install laya` (Apache-2.0)"
_DOWNLOAD_HINT = "download it once with `python scripts/download_models.py --only required`"

_AGENTS: dict[str, Any] = {}  # model id -> loaded laya agent (one load per process)
_LOAD_ERRORS: dict[str, str] = {}  # model id -> why loading failed (not retried)
_LOADING = threading.Lock()  # one load at a time: a call waits for a preload in flight
_PRELOADS: dict[str, threading.Thread] = {}  # model id -> the thread preload started


def preload(cfg: TextConfig) -> None:
    """Start loading `cfg.laya_model` on a thread, for an analyze call later in the run (the
    runner calls it through TextMetrics.preload from prosody's start, so the load runs beside
    the stages before text_metrics; opt-tail, 2026-11-17). Nothing when the backend is not laya
    or that model is loaded, failed or preloading already. The load is _agent's own: a failure
    it guards is remembered as it remembers it, and anything else is left to analyze's own
    _agent call, which loads again and raises it there."""
    model_id = cfg.laya_model
    if (cfg.sentiment_backend != "laya" or model_id in _AGENTS or model_id in _LOAD_ERRORS
            or model_id in _PRELOADS):
        return

    def load() -> None:
        try:
            if availability(cfg)[0]:
                _agent(model_id)
        except Exception:  # noqa: BLE001, S110 - analyze's own _agent call raises it
            pass

    thread = threading.Thread(target=load, name="laya-preload", daemon=True)
    _PRELOADS[model_id] = thread
    thread.start()


def settle() -> None:
    """Wait for every preload thread (text_metrics calls it at its end, so no load is left
    running when the run is over)."""
    for thread in list(_PRELOADS.values()):
        thread.join()


def release() -> None:
    """Let go of the loaded models (a failed load stays remembered); the next call loads again."""
    settle()
    _AGENTS.clear()
    _PRELOADS.clear()


def availability(cfg: TextConfig) -> tuple[bool, str | None]:
    """(True, None) when the laya backend is selected and its package imports, else
    (False, reason). Imports the package only; never loads the model."""
    if cfg.sentiment_backend != "laya":
        return False, f"sentiment backend is '{cfg.sentiment_backend}'"
    try:
        import laya  # type: ignore[import-not-found]  # noqa: F401
    except (ImportError, OSError, RuntimeError) as e:  # not installed, or a broken install
        return False, _import_failure(e)
    return True, None


def analyze(
    utterances: list[tuple[str, int]], cfg: TextConfig
) -> tuple[dict[str, float] | None, str | None]:
    """Word-count-weighted mean sentiment over (text, word_count) utterances.

    Returns ({'negative', 'neutral', 'positive'} -> probability, None) or (None, reason).
    Errors raised by Laya during inference propagate: only loading is guarded.
    """
    ok, reason = availability(cfg)
    if not ok:
        return None, reason
    items = [(t.strip()[: cfg.laya_max_len], max(1, n)) for t, n in utterances if t.strip()]
    if not items:
        return None, "no text"
    agent, reason = _agent(cfg.laya_model)
    if agent is None:
        return None, reason

    questions = _questions(cfg.laya_option_rotations)
    results = _predict(agent, [text for text, _ in items], questions, cfg.laya_batch_size)
    if len(results) != len(items):
        return None, f"laya returned {len(results)} results for {len(items)} utterances"
    totals = dict.fromkeys(_LABELS, 0.0)
    weight = 0
    for (_, words), result in zip(items, results, strict=True):
        probs = _utterance_probs(result, questions)
        if probs is None:
            continue
        for label in _LABELS:
            totals[label] += probs[label] * words
        weight += words
    if weight == 0:
        return None, "laya returned no option probabilities"
    return {label: round(total / weight, 4) for label, total in totals.items()}, None


def _option_orders(rotations: int) -> list[tuple[int, ...]]:
    """The first `rotations` option orders, each the label index shown in every slot: the
    cyclic rotations of (0, 1, 2), then those of (2, 1, 0). The first three put every label
    in every slot once; all six are the six permutations."""
    n = len(_LABELS)
    bases = (tuple(range(n)), tuple(reversed(range(n))))
    orders = [
        tuple(base[(slot + shift) % n] for slot in range(n))
        for base in bases
        for shift in range(n)
    ]
    return orders[:rotations]


def _questions(rotations: int) -> dict[str, dict[str, Any]]:
    """One Laya choice question per option order, keyed 'sentiment_r<i>'. The slot keys
    stay A, B, C in that order and the labels move between them, so each question's
    `criteria` maps a slot key back to the label it showed."""
    return {
        f"sentiment_r{r}": {
            "type": "choice",
            "instructions": _INSTRUCTIONS,
            "criteria": {key: _LABELS[li] for key, li in zip(_SLOT_KEYS, order, strict=True)},
        }
        for r, order in enumerate(_option_orders(rotations))
    }


def _predict(
    agent: Any, states: list[str], questions: dict[str, dict[str, Any]], batch_size: int = 0
) -> list[Any]:
    """One Laya result per state, in input order; every request carries all the rotation
    questions. Agents with predict_batch get every state in one call: with more states than
    `batch_size` (text.laya_batch_size, > 0) laya runs them in forward passes of that many,
    sorted by length inside each window of passes, when its predict_batch takes batch_size and
    sort_by_length (laya 0.4.30 does); otherwise in ONE forward pass (laya's batch_size None),
    as every call did before 2026-11-19, when this docstring wrongly said laya bounded the
    passes itself. Older agents get one predict call per state."""
    predict_batch = getattr(agent, "predict_batch", None)
    if predict_batch is None:
        return [agent.predict(state, questions) for state in states]
    if 0 < batch_size < len(states) and _takes(predict_batch, "batch_size", "sort_by_length"):
        return list(predict_batch(states, questions, batch_size=batch_size, sort_by_length=True))
    return list(predict_batch(states, questions))


def _takes(fn: Any, *names: str) -> bool:
    """Whether `fn` accepts every one of these keyword arguments."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # no signature to read: do not guess
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(n in params and params[n].kind is not inspect.Parameter.POSITIONAL_ONLY for n in names)


def _utterance_probs(
    result: Any, questions: dict[str, dict[str, Any]]
) -> dict[str, float] | None:
    """Per-label mean over one utterance's rotations; None when any rotation came back
    without usable probabilities."""
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict):
        return None
    per_rotation: list[dict[str, float]] = []
    for qid, question in questions.items():
        probs = _label_probs(answers.get(qid), question["criteria"])
        if probs is None:
            return None
        per_rotation.append(probs)
    return {
        label: math.fsum(probs[label] for probs in per_rotation) / len(per_rotation)
        for label in _LABELS
    }


def _label_probs(answer: Any, criteria: dict[str, str]) -> dict[str, float] | None:
    """{label: probability} from one choice answer's `probabilities` (keyed by slot key),
    renormalised to sum 1; None unless every slot has a finite, non-negative number."""
    probs = answer.get("probabilities") if isinstance(answer, dict) else None
    if not isinstance(probs, dict) or not all(key in probs for key in criteria):
        return None
    try:
        values = {label: float(probs[key]) for key, label in criteria.items()}
    except (TypeError, ValueError):  # a probability that is not a number
        return None
    if not all(math.isfinite(v) and v >= 0.0 for v in values.values()):
        return None
    total = math.fsum(values.values())
    if total <= 0.0:
        return None
    return {label: v / total for label, v in values.items()}


def _agent(model_id: str) -> tuple[Any, str | None]:
    """(agent, None) for `model_id`, loaded once per process, or (None, reason).

    Only loading is guarded, against exactly the failures of a missing or partial install:
    ImportError (a dependency missing), OSError (weights not in the local cache, partial or
    gated: huggingface_hub's LocalEntryNotFoundError and GatedRepoError are OSErrors) and
    RuntimeError (a broken checkpoint or torch). A failure is remembered, so the next
    speaker does not retry the load.
    """
    with _LOADING:  # a preload in flight finishes first
        if model_id not in _AGENTS and model_id not in _LOAD_ERRORS:
            try:
                import laya  # type: ignore[import-not-found]

                _guard_construction()
                _AGENTS[model_id] = laya.load(model_id)
            except ImportError as e:
                _LOAD_ERRORS[model_id] = _import_failure(e)
            except (OSError, RuntimeError) as e:
                _LOAD_ERRORS[model_id] = _load_failure(model_id, e)
    if model_id in _AGENTS:
        return _AGENTS[model_id], None
    return None, _LOAD_ERRORS[model_id]


def _guard_construction() -> None:
    """laya builds its model in torch's default dtype, on the preload thread beside the main
    thread's model loads: its build_model (the encoder through transformers, the decision head
    outside it) under audioanalizer._dtypelock's lock, as transformers' constructions are.
    Its tokenizer's added tokens are read from the head of tokenizer.json instead of the whole
    file in Python (audioanalizer._tokjson: 0.55 s less of the load, most of it with the GIL held).
    Its head is made without torch's Python references (audioanalizer._metainit), and its forward
    asks torch._dynamo nothing off the CPU (``_off_cpu``): either imported it, and sympy, 2 s.
    Anything missing (no transformers, another laya layout) leaves the load as it was."""
    try:
        import laya.agent  # type: ignore[import-not-found]
        import transformers.modeling_utils  # noqa: F401 - laya's build imports it anyway

        from audioanalizer import _dtypelock

        _dtypelock.install()
        _dtypelock.guard(laya.agent, "build_model")
    except Exception:  # noqa: BLE001, S110 - the load goes on unguarded, as before
        pass
    try:
        import laya.agent
        import laya.common  # type: ignore[import-not-found]

        from audioanalizer import _metainit

        _metainit.guard(laya.agent, "build_model")
        for name in ("_can_use_cpu_windows", "_can_use_cpu_head"):
            _off_cpu(laya.common, name)
    except Exception:  # noqa: BLE001, S110 - it imports what it did before
        pass
    try:
        from audioanalizer import _tokjson

        _tokjson.install()
    except Exception:  # noqa: BLE001, S110 - transformers reads the file as before
        pass


def _off_cpu(module: Any, name: str) -> None:
    """``module.<name>(module, tensor, ...)`` (wrapped once), one of laya's two questions whether
    its CPU path may run, answered no for a tensor that is not on the CPU, as laya answers it after
    asking torch._dynamo (an import of 1.7 s) whether something is compiling."""
    real = getattr(module, name, None)
    if not callable(real) or getattr(real, "_audioanalizer_off_cpu", False):
        return

    @functools.wraps(real)
    def asked(part: Any, tensor: Any, *rest: Any) -> Any:
        return False if tensor.device.type != "cpu" else real(part, tensor, *rest)

    asked._audioanalizer_off_cpu = True  # type: ignore[attr-defined]
    setattr(module, name, asked)


def _import_failure(exc: ImportError | OSError | RuntimeError) -> str:
    """Why the laya package cannot be used: the missing package and how to install it."""
    missing = exc.name if isinstance(exc, ModuleNotFoundError) else None
    if missing == "laya":
        return f"Python package 'laya' is not installed; {_INSTALL_HINT}"
    if missing and "." not in missing:
        return (
            f"Python package 'laya' is installed but its dependency '{missing}' is missing; "
            "`pip install laya` installs laya's declared dependencies"
        )
    return f"Python package 'laya' is installed but cannot be imported ({_brief(exc)})"


def _load_failure(model_id: str, exc: OSError | RuntimeError) -> str:
    """Why laya.load failed. An OSError means the weights are missing or incomplete in the
    local cache (huggingface_hub's LocalEntryNotFoundError, transformers' offline "couldn't
    find them in the cached files"), so it gets the download hint."""
    if isinstance(exc, OSError):
        return (
            f"laya model '{model_id}' is missing or incomplete in the local model cache "
            f"({_brief(exc)}); {_DOWNLOAD_HINT}"
        )
    return f"laya model '{model_id}' could not be loaded ({_brief(exc)})"


def _brief(exc: BaseException) -> str:
    """'<ExceptionType>: <first line of its message>', at most _REASON_DETAIL_MAX_CHARS."""
    lines = str(exc).strip().splitlines()
    text = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
    return text[:_REASON_DETAIL_MAX_CHARS]
