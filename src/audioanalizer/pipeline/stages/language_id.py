"""Per-region language identification; labels speech with languages, detects code-switching.

Language ID only labels speech. It never decides what is transcribed: ``stt`` transcribes
every speech region and uses these labels only to choose each chunk's language and model.

Backends (``config.language_id.backend``):

- ``ecapa``: VoxLingua107 ECAPA-TDNN classifier over ``window_sec`` windows of each
  speech region (regions shorter than ``min_segment_sec`` are not classified; one that
  lies inside a language span takes its language). It runs on ``audioanalizer.ecapa``,
  an inference-only port that needs torch but not the SpeechBrain package (lazy import),
  and reads the weights in place from the HF cache (``models_dir/hub``). When the model
  cannot be loaded, or no window gets a trusted label, the language is left to the STT's
  detection.
- ``whisper``: defer to the STT stage. A provisional ``und`` LanguageInfo is set and
  ``ctx.extras["language_from_stt"] = True`` tells ``stt`` to fill it in.
- ``none``: ``und`` with empty distribution and a LANGUAGE_ID_SKIPPED warning.

Window labels are smoothed (``smooth_labels``): a label whose posterior is below
``min_confidence`` is not trusted, and a switch to another language holding less than
``min_dwell_sec`` of speech is flicker, not code-switching. Language codes are the current
ISO 639 codes (``canonical_lang``: VoxLingua107's legacy 'iw' is 'he', 'jw' is 'jv').
Hindi and Urdu are one spoken language written in two scripts (``SAME_SPEECH``): with
``same_speech_by_file`` a file whose windows name both, together half of its windowed
seconds or more, is given one of them for all of it (LANGUAGE_RELABELLED), so it is written
in one script: Urdu when the windows heard as Urdu hold a quarter of the pair's seconds or
more (the classifier hears Urdu speech mostly as Hindi), else Hindi. Below half the windows
stay as they were: stray ones in English speech, which merged would be surer Hindi.

Besides the smoothed summary, every window's full posterior is kept in
``ctx.language_windows``: the STT router picks a model per piece of speech from those, with
no smoothing, so it can switch to another model and back within a few seconds.
"""

from __future__ import annotations

import numpy as np

from audioanalizer.config import LanguageIdConfig
from audioanalizer.pipeline.base import Context, LanguageWindow, SpeechRegion
from audioanalizer.schema import output as S

# One classified window: (start_sec, end_sec, language code, posterior in [0, 1]).
Observation = tuple[float, float, str, float]

# A second language counts as code-switching once it holds this share of speech time.
_CODE_SWITCH_MIN_SHARE = 0.10
# language_id.same_speech_by_file takes a file whose windows hold the pair this much
_SAME_SPEECH_MIN_SHARE = 0.5
# Legacy ISO 639 codes that models still emit (VoxLingua107: iw, jw; Whisper: jw) mapped to
# the current codes the rest of the pipeline uses (lexicons, per_language_models, output).
_LEGACY_LANG_CODES = {"iw": "he", "jw": "jv", "in": "id", "ji": "yi"}
# Languages spoken alike and written in different scripts. The classifier splits one speaker's
# speech between them by accent and vocabulary, a window at a time, and the STT writes each part
# in its own script: FLEURS ur 100 (probe-tb, arm new73) had 353 s of its 855 s transcribed as
# Hindi, in Devanagari, against Urdu references (Qwen3-ASR 182 s, Whisper 172 s); FLEURS hi 100
# (probe-wal) has 8 utterances partly in Urdu letters. (a, b, share): the file is b's when the
# windows whose top label is b hold `share` of the pair's seconds or more, else a's. The
# classifier hears Urdu speech mostly as Hindi: probe-ss (FLEURS, arm new77) had 32-37 % of the
# pair's windows heard as Urdu in each of its four Urdu sessions and 7-17 % in its three Hindi
# ones; the larger posterior mass, the first rule, made all four Urdu sessions Hindi (errors
# 52.4 -> 102.3 %).
SAME_SPEECH: tuple[tuple[str, str, float], ...] = (("hi", "ur", 0.25),)
# What loading the classifier raises when the install or its weights are missing or broken:
# ImportError (torch missing), OSError (model not cached, files missing or partial:
# huggingface_hub's LocalEntryNotFoundError is an OSError), RuntimeError (corrupt checkpoint,
# or hparams the port does not support: ecapa.EcapaLoadError). Only loading runs under this
# catch, never classification.
_LOAD_ERRORS = (ImportError, OSError, RuntimeError)


def canonical_lang(code: str) -> str:
    """Current, lower-case ISO 639 code for a model's language label ('iw' -> 'he')."""
    c = code.strip().lower()
    return _LEGACY_LANG_CODES.get(c, c) or "und"


def undetermined_language() -> S.LanguageInfo:
    """'und' with no confidence: language ID did not run or had nothing to classify."""
    return S.LanguageInfo(
        primary="und",
        primary_confidence=None,
        code_switching_detected=False,
        distribution={},
        segments=[],
    )


class LanguageId:
    name = "language_id"
    requires = ("audio", "speech_regions")
    provides = ("language",)

    def __init__(self) -> None:
        self._classifier = None
        self._classifier_key: tuple[str, str] | None = None

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.language_id
        backend = cfg.backend

        if backend == "ecapa":
            try:
                classifier = self._load(ctx, cfg)
            except _LOAD_ERRORS as exc:
                ctx.warn(
                    "BACKEND_FALLBACK",
                    f"language_id: ecapa model {cfg.model!r} unavailable "
                    f"({type(exc).__name__}: {exc}); deferring to stt language detection",
                )
                backend = "whisper"
            else:
                self._run_ecapa(ctx, cfg, classifier)
                return

        if backend == "whisper":
            _defer_to_stt(ctx)
            ctx.pipeline_info.language_id = S.ModelInfo(name="whisper-language-detection")
            return

        # backend == "none"
        ctx.language = undetermined_language()
        ctx.pipeline_info.language_id = None
        ctx.warn("LANGUAGE_ID_SKIPPED", "language_id backend none: language is 'und'")

    # ------------------------------------------------------------------- ecapa

    def release_front(self) -> None:
        """Let go of the loaded classifier (runner._release_front: no stage after the front
        uses it); a later run of this stage loads it again."""
        self._classifier = None
        self._classifier_key = None

    def _load(self, ctx: Context, cfg: LanguageIdConfig):
        from audioanalizer import ecapa  # no torch import until a model is loaded

        key = (cfg.model, ctx.device)
        if self._classifier is None or self._classifier_key != key:
            self._classifier = ecapa.load_classifier(
                cfg.model, ctx.config.models_dir, ctx.device, offline=ctx.config.offline
            )
            self._classifier_key = key
        return self._classifier

    def _run_ecapa(self, ctx: Context, cfg: LanguageIdConfig, classifier) -> None:
        ctx.pipeline_info.language_id = S.ModelInfo(name="ecapa", model=cfg.model)
        observations, ctx.language_windows = _classify(ctx, cfg, classifier)
        if cfg.same_speech_by_file:
            observations, ctx.language_windows, moved = same_speech(
                observations, ctx.language_windows)
            for drop, keep, sec, (b, got, share) in moved:
                ctx.warn(
                    "LANGUAGE_RELABELLED",
                    f"language_id: {drop!r} and {keep!r} are one spoken language in two "
                    f"scripts; the {sec:.1f} s of windows heard as {drop!r} are labelled "
                    f"{keep!r} ({got:.0%} of the pair's windows heard as {b!r}, which takes "
                    f"the file from {share:.0%})",
                )
        if not observations:
            ctx.warn(
                "LANGUAGE_ID_NO_INPUT",
                "language_id: no speech region long enough to classify; "
                "language left to stt detection",
            )
            _defer_to_stt(ctx)
            return

        ctx.language = build_language_info(
            observations, min_confidence=cfg.min_confidence, min_dwell_sec=cfg.min_dwell_sec
        )
        if not ctx.language.segments:  # no window was trusted: Whisper's detection decides
            ctx.extras["language_from_stt"] = True
            ctx.warn(
                "LANGUAGE_ID_LOW_CONFIDENCE",
                f"language_id: no window reached min_confidence {cfg.min_confidence}; "
                f"best guess {ctx.language.primary!r} "
                f"({ctx.language.primary_confidence:.2f}); language left to stt detection",
            )


def _defer_to_stt(ctx: Context) -> None:
    ctx.language = undetermined_language()
    ctx.extras["language_from_stt"] = True


def _classify(
    ctx: Context, cfg: LanguageIdConfig, classifier
) -> tuple[list[Observation], list[LanguageWindow]]:
    """One observation (top label) and one posterior per window of every speech region of
    at least min_segment_sec."""
    import torch

    assert ctx.audio is not None
    sr = ctx.sample_rate
    audio = ctx.audio
    if sr != 16000:  # VoxLingua107 ECAPA expects 16 kHz
        from scipy.signal import resample_poly

        audio = resample_poly(audio, 16000, sr).astype(np.float32)
        sr = 16000

    cuts: list[tuple[float, float, np.ndarray]] = []
    for region in ctx.speech_regions:
        if region.end_sec - region.start_sec < cfg.min_segment_sec:
            continue
        for ws, we in _windows(region, cfg.window_sec):
            x = audio[int(ws * sr) : int(we * sr)]
            if len(x) >= int(0.5 * sr):
                cuts.append((ws, we, x))

    # Many windows at once on CUDA (EcapaClassifier.classify_windows), else one classify_batch each.
    observations: list[Observation] = []
    windows: list[LanguageWindow] = []
    labels = _label_codes(classifier)
    batched = getattr(classifier, "classify_windows", None)
    if batched is not None and cfg.batch_windows > 1 and str(ctx.device).startswith("cuda"):
        got = batched([x for _, _, x in cuts], cfg.batch_windows) if cuts else ([], [], [], [])
    else:
        got = ([], [], [], [])
        for _ws, _we, x in cuts:
            wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None]
            for into, what in zip(got, classifier.classify_batch(wav), strict=True):
                into.append(None if what is None else what[0])
    for (ws, we, _x), row, score, text_lab in zip(cuts, got[0], got[1], got[3], strict=True):
        # text_lab looks like "ko: Korean"; keep the code before ':'
        code = canonical_lang(str(text_lab).split(":")[0])
        conf = _as_probability(float(score), row)
        observations.append((ws, we, code, conf))
        windows.append(LanguageWindow(ws, we, _posterior(row, labels, code, conf)))
    return observations, windows


def same_speech(
    observations: list[Observation], windows: list[LanguageWindow]
) -> tuple[list[Observation], list[LanguageWindow], list[tuple[str, str, float]]]:
    """``language_id.same_speech_by_file``: a file whose windows' top labels hold both
    languages a, b of a ``SAME_SPEECH`` pair, together ``_SAME_SPEECH_MIN_SHARE`` of the
    windowed seconds or more, takes one of them for all of them: b when the windows labelled
    b hold the pair's share of the seconds labelled a or b, else a. In
    every window holding the other, its mass moves to that one, and the window's top label
    and confidence are read again from the posterior (a window at Hindi 0.55, Urdu 0.40
    becomes Urdu 0.95). `observations` and `windows` are parallel (``_classify``). Returns
    both and, per pair merged, (the language moved, the one kept, the seconds of windows
    whose top label moved, (b, its share of those seconds, the share it needs)))."""
    obs, wins = list(observations), list(windows)
    moved: list[tuple[str, str, float, tuple[str, float, float]]] = []
    whole = sum(o[1] - o[0] for o in obs)
    for a, b, need in SAME_SPEECH:
        held = {a: 0.0, b: 0.0}
        for o in obs:
            if o[2] in held:
                held[o[2]] += o[1] - o[0]
        if held[a] <= 0 or held[b] <= 0:
            continue
        if held[a] + held[b] < _SAME_SPEECH_MIN_SHARE * whole:
            continue
        got = held[b] / (held[a] + held[b])
        keep, drop = (b, a) if got >= need else (a, b)
        sec = held[drop]
        for i, w in enumerate(wins):
            if drop not in w.posterior:
                continue
            post = dict(w.posterior)
            post[keep] = post.get(keep, 0.0) + post.pop(drop)
            wins[i] = LanguageWindow(w.start_sec, w.end_sec, post)
            top = max(post, key=lambda k: post[k])
            if i < len(obs) and (obs[i][2] in (keep, drop) or top == keep):
                obs[i] = (obs[i][0], obs[i][1], top, float(post[top]))
        moved.append((drop, keep, sec, (b, got, need)))
    return obs, wins, moved


def heard_as(
    windows: list[LanguageWindow], of: frozenset[str], language: str, *, min_confidence: float,
    min_dwell_sec: float,
) -> tuple[S.LanguageInfo, list[LanguageWindow]]:
    """The windows with what they give the languages `of` given to `language`, and the file's
    languages as they are then."""
    wins = []
    for w in windows:
        post = {k: p for k, p in w.posterior.items() if k not in of}
        if len(post) < len(w.posterior):
            post[language] = post.get(language, 0.0) + sum(p for k, p in w.posterior.items() if k in of)
        wins.append(LanguageWindow(w.start_sec, w.end_sec, post))
    obs = [(w.start_sec, w.end_sec, top, float(w.posterior[top])) for w in wins if w.posterior
           for top in [max(w.posterior, key=w.posterior.get)]]
    return build_language_info(obs, min_confidence=min_confidence, min_dwell_sec=min_dwell_sec), wins


# Posterior entries below this are dropped (107 languages per window otherwise).
_POSTERIOR_FLOOR = 1e-3


def _label_codes(classifier) -> list[str] | None:
    """Canonical code of each output index ('ko: Korean' -> 'ko'), or None when the
    classifier does not expose its label encoder."""
    try:
        ind2lab = classifier.hparams.label_encoder.ind2lab
        return [canonical_lang(str(ind2lab[i]).split(":")[0]) for i in range(len(ind2lab))]
    except Exception:  # noqa: BLE001 - any shape we do not know means "no labels"
        return None


def _posterior(row, labels: list[str] | None, code: str, conf: float) -> dict[str, float]:
    """The window's posterior over languages, from its row of the classifier's output. The
    VoxLingua107 head gives log-posteriors; raw scores are softmaxed; without a row or labels
    only the top label's confidence is left."""
    if labels is not None and row is not None:
        try:
            row = np.asarray(row.detach().cpu().numpy(), dtype=np.float64).ravel()
        except Exception:  # noqa: BLE001 - not a tensor row
            row = None
        if row is not None and len(row) == len(labels):
            if row.max() <= 0.0 and abs(float(np.exp(row).sum()) - 1.0) <= 0.05:
                p = np.exp(row)  # log-posteriors (this model)
            else:
                p = np.exp(row - row.max())  # raw scores: softmax
            p = p / p.sum()
            post: dict[str, float] = {}
            for lang, v in zip(labels, p, strict=True):
                if v >= _POSTERIOR_FLOOR:
                    post[lang] = post.get(lang, 0.0) + float(v)
            if post:
                return post
    return {code: conf}


def _windows(region: SpeechRegion, win: float) -> list[tuple[float, float]]:
    length = region.end_sec - region.start_sec
    if length <= win:
        return [(region.start_sec, region.end_sec)]
    n = int(np.ceil(length / win))
    edges = np.linspace(region.start_sec, region.end_sec, n + 1)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(n)]


def _as_probability(score: float, row) -> float:
    """The VoxLingua107 head returns log-posteriors; accept a probability too."""
    if score <= 0.0:
        return float(np.clip(np.exp(score), 0.0, 1.0))
    if score <= 1.0:
        return score
    try:  # last resort: softmax over the raw output row
        row = np.asarray(row.detach().cpu().numpy(), dtype=np.float64)
        row = np.exp(row - row.max())
        return float(row.max() / row.sum())
    except Exception:  # noqa: BLE001 - defensive; any failure means "unknown"
        return 0.0


# ------------------------------------------------------------------ smoothing


def smooth_labels(
    observations: list[Observation], *, min_confidence: float, min_dwell_sec: float
) -> list[str | None]:
    """The trusted label of each window (``observations`` in time order); None = untrusted.

    A window is trusted when its confidence is at least ``min_confidence``. Trusted windows
    form runs: maximal sequences of one language in time order (untrusted windows do not
    break a run). While two or more runs remain, the run holding the least speech is
    untrusted too if that is under ``min_dwell_sec`` (ties: lower mean confidence first): a
    switch that short is flicker, not code-switching. Its neighbours then join into one run.
    """
    labels: list[str | None] = [
        lang if conf >= min_confidence else None for _s, _e, lang, conf in observations
    ]
    while True:
        runs = _runs(labels)
        if len(runs) < 2:
            return labels
        speech = [sum(observations[i][1] - observations[i][0] for i in run) for run in runs]
        short = [k for k, sec in enumerate(speech) if sec < min_dwell_sec]
        if not short:
            return labels
        drop = min(
            short,
            key=lambda k: (speech[k], float(np.mean([observations[i][3] for i in runs[k]])), k),
        )
        for i in runs[drop]:
            labels[i] = None


def _runs(labels: list[str | None]) -> list[list[int]]:
    """Window indices of each run of trusted labels (see smooth_labels)."""
    runs: list[list[int]] = []
    last: str | None = None
    for i, lab in enumerate(labels):
        if lab is None:
            continue
        if runs and lab == last:
            runs[-1].append(i)
        else:
            runs.append([i])
        last = lab
    return runs


def build_language_info(
    observations: list[Observation], *, min_confidence: float = 0.0, min_dwell_sec: float = 0.0
) -> S.LanguageInfo:
    """LanguageInfo from classified windows, after ``smooth_labels``.

    segments: one per run, from its first to its last trusted window (so it spans the
    unclassified speech between them), with the mean confidence of its trusted windows.
    distribution: each language's share of trusted window time; primary: the largest share;
    primary_confidence: the mean confidence of the primary's trusted windows. When no window
    is trusted there are no segments, no code-switching, and the raw time-majority label is
    the primary with its own (low) mean confidence.
    """
    if not observations:
        return undetermined_language()
    obs = sorted(
        ((float(s), float(e), canonical_lang(lang), float(c)) for s, e, lang, c in observations),
        key=lambda o: (o[0], o[1]),
    )
    labels = smooth_labels(obs, min_confidence=min_confidence, min_dwell_sec=min_dwell_sec)
    segments = [
        S.LanguageSpan(
            start_sec=obs[run[0]][0],
            end_sec=max(obs[i][1] for i in run),
            language=obs[run[0]][2],
            confidence=float(np.mean([obs[i][3] for i in run])),
        )
        for run in _runs(labels)
    ]
    trusted = [o for o, lab in zip(obs, labels, strict=True) if lab is not None]
    return _summary(trusted or obs, segments)


def _summary(obs: list[Observation], segments: list[S.LanguageSpan]) -> S.LanguageInfo:
    dur_by_lang: dict[str, float] = {}
    conf_by_lang: dict[str, list[float]] = {}
    for ws, we, lang, conf in obs:
        dur_by_lang[lang] = dur_by_lang.get(lang, 0.0) + (we - ws)
        conf_by_lang.setdefault(lang, []).append(conf)
    total = sum(dur_by_lang.values()) or 1.0
    distribution = {k: round(v / total, 4) for k, v in dur_by_lang.items()}
    primary = max(dur_by_lang, key=lambda k: dur_by_lang[k])
    code_switching = bool(segments) and (
        sum(1 for v in distribution.values() if v >= _CODE_SWITCH_MIN_SHARE) > 1
    )
    return S.LanguageInfo(
        primary=primary,
        primary_confidence=float(np.mean(conf_by_lang[primary])),
        code_switching_detected=code_switching,
        distribution=distribution,
        segments=segments,
    )
