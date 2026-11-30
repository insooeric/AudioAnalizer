"""Sounds other than speech: laughter, applause, cheering, music, coughs, crying, phone rings.

Backend ``ast`` (config ``audio_events``): the Audio Spectrogram Transformer fine-tuned on
AudioSet (``MIT/ast-finetuned-audioset-10-10-0.4593``, BSD-3-Clause weights, 527 classes),
on transformers. It classifies windows of ``window_sec`` (its input is 10.24 s; a shorter
window is padded) every ``hop_sec``. A type's score in a window is the highest sigmoid of
its AudioSet classes (``audio_events.types``).

A window says whether a sound is somewhere in it, not where. The grid's cells are
``hop_sec`` long and a cell's score is the lowest score of the windows that contain it: one
window without the sound rules its cells out, so a short laugh is placed to about one hop.
Cells at or above the type's threshold that are at most ``merge_gap_sec`` apart make one
event; its confidence is its highest cell score.

Each event lists the diarized speakers active during it (most overlap first) and the
speaker whose conversation turn it fell in, or who ended a turn at most
``response_window_sec`` before it. ``speakers[].interaction.events_in_turns`` counts the
events per type for each speaker: laughter or applause in or right after their turns,
whoever laughed.

Laughter also comes from a conversational-laughter detector (``laughter_backend``
``jrgillick``, audioanalizer.laughter): AST misses one person's short chuckle among others'
speech, which is most of a meeting's laughter. Its runs over ``laughter_threshold`` join
AST's laughter events (``merge_gap_sec``); either model alone still gives laughter.

Both backends ``none``, or no model that loads (BACKEND_FALLBACK), leave ``audio_events``
null.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from audioanalizer import laughter
from audioanalizer.config import AudioEventsConfig
from audioanalizer.pipeline.base import Context, DiarSegment, Turn
from audioanalizer.schema import output as S

# Loading only (see language_id._LOAD_ERRORS): torch or transformers missing, weights not
# cached or partial, a corrupt checkpoint.
_LOAD_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
_EPS = 1e-9
# The windows are pruned (window_scores) from this many full batches up: below it the
# pruning saves a forward or two at most.
_PRUNE_MIN_BATCHES = 3


class AstTagger:
    """AudioSet tagger: clips in, one sigmoid probability per class out."""

    def __init__(self, extractor, model, device: str) -> None:
        self.extractor = extractor
        self.model = model
        self.device = device
        id2label = model.config.id2label
        self.labels: list[str] = [str(id2label[i]) for i in range(len(id2label))]

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> AstTagger:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        from audioanalizer.pipeline.stages import stt_models as M

        kw = M._pretrained_kwargs(cache_dir, offline)
        extractor = ASTFeatureExtractor.from_pretrained(repo, **kw)
        dtype = torch.float16 if device == "cuda" else torch.float32
        # loaded the way the STT models are (straight onto the GPU, audioanalizer._fastload),
        # not onto the CPU first: the same weights bit for bit (opt-ast-load)
        model = M._from_pretrained(ASTForAudioClassification, repo, device, dtype=dtype, **kw)
        return cls(extractor, model.eval(), device)

    def probabilities(self, clips: Sequence[np.ndarray], sample_rate: int) -> np.ndarray:
        import torch

        feats = self._features(clips, sample_rate)
        x = feats.to(self.device, self.model.dtype)
        with torch.inference_mode():
            logits = self.model(input_values=x).logits
        return torch.sigmoid(logits.float()).cpu().numpy()

    def probabilities_many(self, batches: Iterable[Sequence[np.ndarray]],
                           sample_rate: int) -> Iterator[np.ndarray]:
        """``probabilities`` of each batch of clips in turn, with the next batch's features
        computed on the CPU while the model runs on the current one: each batch gets the
        same features and the same forward as ``probabilities`` gives it, only the wait for
        the result comes after (opt-feat-overlap: bit for bit, the quick meeting's 18
        batches 2.58 -> 2.22 s on the GPU)."""
        import torch

        it = iter(batches)
        clips = next(it, None)
        feats = None if clips is None else self._features(clips, sample_rate)
        while feats is not None:
            x = feats.to(self.device, self.model.dtype)
            with torch.inference_mode():
                probs = torch.sigmoid(self.model(input_values=x).logits.float())
            clips = next(it, None)
            feats = None if clips is None else self._features(clips, sample_rate)
            yield probs.cpu().numpy()

    def _features(self, clips: Sequence[np.ndarray], sample_rate: int):
        return self.extractor(list(clips), sampling_rate=sample_rate,
                              return_tensors="pt")["input_values"]


class AudioEventsStage:
    name = "audio_events"
    requires = ("audio", "diar_segments")
    provides = ("audio_events",)

    def __init__(self) -> None:
        self._tagger: AstTagger | None = None
        self._key: tuple[str, str] | None = None
        self._laughter = None
        self._laughter_device: str | None = None

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config.audio_events
        ctx.audio_events = None
        use_ast, use_laughter = cfg.backend == "ast", cfg.laughter_backend == "jrgillick"
        if not (use_ast or use_laughter) or ctx.audio is None or not len(ctx.audio):
            return
        tagger = detector = None
        if use_ast:
            try:
                tagger = self._load(ctx, cfg)
            except _LOAD_ERRORS as exc:
                ctx.warn("BACKEND_FALLBACK", f"audio_events: model {cfg.model!r} unavailable "
                                             f"({type(exc).__name__}: {exc}); no AST events")
        if use_laughter:
            try:
                detector = self._load_laughter(ctx)
            except _LOAD_ERRORS as exc:
                ctx.warn("BACKEND_FALLBACK", "audio_events: laughter detector unavailable "
                                             f"({type(exc).__name__}: {exc}); laughter from AST alone")
        names: list[str] = []
        columns: list[list[int]] = []
        if tagger is not None:
            names, columns, unknown = type_columns(tagger.labels, cfg.types)
            if unknown:
                ctx.warn("AUDIO_EVENTS_UNKNOWN_CLASS", "audio_events: not classes of the model: "
                         + ", ".join(sorted(unknown)))
            if names:
                ctx.pipeline_info.audio_events = S.ModelInfo(name="ast", model=cfg.model,
                                                             dtype=_dtype_name(tagger))
        extra: dict[str, list[tuple[float, float, float]]] = {}
        if detector is not None:
            probs, times = detector.probabilities(ctx.audio, ctx.sample_rate, cfg.laughter_stride,
                                                  speech_ref_db=cfg.laughter_speech_ref_db)
            dur = ctx.duration_sec
            extra["laughter"] = [(s, min(e, dur), c) for s, e, c in laughter.instances(
                probs, times, cfg.laughter_threshold, cfg.laughter_min_sec) if s < dur]
            ctx.pipeline_info.laughter = S.ModelInfo(
                name="jrgillick-laughter", model=laughter.MODEL_ID,
                dtype="float16" if str(detector.device).startswith("cuda") else "float32")
            if "laughter" not in names:
                names.append("laughter")
        if not names:
            return
        ctx.audio_events = detect(ctx, cfg, tagger, names, columns, extra)
        _count_in_turns(ctx, ctx.audio_events, names)

    def release_late(self) -> None:
        """Let go of the loaded models (runner._make_room); the next file loads them again."""
        self._tagger = self._key = None
        self._laughter = self._laughter_device = None

    def _load(self, ctx: Context, cfg: AudioEventsConfig) -> AstTagger:
        key = (cfg.model, ctx.device)
        if self._tagger is None or self._key != key:
            self._tagger = AstTagger.load(cfg.model, device=ctx.device,
                                          cache_dir=ctx.config.models_dir / "hub",
                                          offline=ctx.config.offline)
            self._key = key
        return self._tagger

    def _load_laughter(self, ctx: Context):
        if self._laughter is None or self._laughter_device != ctx.device:
            self._laughter = laughter.LaughterDetector.load(
                laughter.weights_path(ctx.config.models_dir), device=ctx.device)
            self._laughter_device = ctx.device
        return self._laughter


def _dtype_name(tagger) -> str | None:
    dtype = getattr(getattr(tagger, "model", None), "dtype", None)
    return str(dtype).removeprefix("torch.") if dtype is not None else None


def type_columns(labels: Sequence[str], types: dict[str, list[str]]
                 ) -> tuple[list[str], list[list[int]], set[str]]:
    """Per event type, the model's class indices; types with none are dropped. Also the
    configured class names the model does not have."""
    index = {label: i for i, label in enumerate(labels)}
    names, columns, unknown = [], [], set()
    for name, classes in types.items():
        cols = [index[c] for c in classes if c in index]
        unknown.update(c for c in classes if c not in index)
        if cols:
            names.append(name)
            columns.append(cols)
    return names, columns, unknown


def grid(duration_sec: float, window_sec: float, hop_sec: float) -> tuple[int, int, int]:
    """(cells, cells per window, windows): cell i is [i * hop, (i + 1) * hop), window k starts
    at cell k and covers the cells wholly inside it; the last window reaches the last cell."""
    n_cells = max(1, math.ceil(duration_sec / hop_sec - _EPS))
    per_window = max(1, math.floor(window_sec / hop_sec + _EPS))
    n_windows = max(1, n_cells - per_window + 1)
    return n_cells, per_window, n_windows


def cell_scores(window_scores: np.ndarray, n_cells: int, per_window: int) -> np.ndarray:
    """(windows, types) -> (cells, types): each cell's lowest score over the windows covering it."""
    n_windows = window_scores.shape[0]
    out = np.zeros((n_cells, window_scores.shape[1]), dtype=np.float32)
    for j in range(n_cells):
        lo, hi = max(0, j - per_window + 1), min(j, n_windows - 1)
        if lo <= hi:
            out[j] = window_scores[lo:hi + 1].min(axis=0)
    return out


def window_scores(audio: np.ndarray, sr: int, duration_sec: float, cfg: AudioEventsConfig,
                  tagger, columns: list[list[int]], thresholds: list[float]) -> np.ndarray:
    """(windows, types): each window's score per type (the highest sigmoid of the type's
    classes), +inf where the window was not needed (review EVI-01; a tagger on a CUDA device
    only, ``_prunes``: elsewhere every window is scored, in the batches of before).

    A cell is an event of a type only when every window around it scores the threshold
    (cell_scores, events_from_cells), so one window under it settles the cell. Every cell
    lies in one of the windows k % per_window == 0 or in the last window; those are scored
    first, then only the windows around the cells some type keeps, and the cells come out
    as from every window: the dead ones still under the threshold (the lowest score of the
    windows scored), the live ones with all their windows. A window gets the same scores as
    when every window is scored: in a batch of batch_size like then, or in the same last
    batch (on the GPU a window's scores depend on the batch's size, through the kernels'
    shapes, not on the other clips in it or its place among them). Never more forwards than
    scoring every window."""
    n_cells, per_window, n_windows = grid(duration_sec, cfg.window_sec, cfg.hop_sec)
    win, bs = round(cfg.window_sec * sr), cfg.batch_size
    scores = np.full((n_windows, len(columns)), np.inf, dtype=np.float32)
    many = getattr(tagger, "probabilities_many", None)

    def run(groups: list[list[int]]) -> None:
        batches = [[audio[round(k * cfg.hop_sec * sr):][:win] for k in g]
                   for g in groups]  # views of the audio
        results = (many(batches, sr) if many is not None
                   else (tagger.probabilities(clips, sr) for clips in batches))
        for g, out in zip(groups, results, strict=True):
            probs = np.asarray(out, dtype=np.float32)
            for t, cols in enumerate(columns):
                scores[g, t] = probs[:, cols].max(axis=1)

    head = n_windows // bs * bs  # windows in full batches; the rest in the last batch
    if head // bs < _PRUNE_MIN_BATCHES or not _prunes(tagger):
        run([list(range(b0, min(n_windows, b0 + bs))) for b0 in range(0, n_windows, bs)])
        return scores
    done = np.zeros(n_windows, dtype=bool)

    def full_batches(want: list[int]) -> list[list[int]]:
        # `want` (windows of the full batches not scored yet) in batches of batch_size, the
        # last one filled with other such windows
        want = [k for k in dict.fromkeys(want) if not done[k]]
        if not want:
            return []
        wanted = set(want)
        fill = (-len(want)) % bs
        more = [k for k in range(head) if not done[k] and k not in wanted][:fill]
        assert len(more) == fill  # the windows left are a whole number of batches
        ks = want + more
        done[ks] = True
        return [ks[i:i + bs] for i in range(0, len(ks), bs)]

    anchors = [*range(0, head, per_window), n_windows - 1]  # the last: a full batch's or not
    tail = list(range(head, n_windows))
    done[tail] = True
    run(([tail] if tail else []) + full_batches(anchors))
    cells = cell_scores(scores, n_cells, per_window)
    live = np.zeros(n_cells, dtype=bool)
    for t, threshold in enumerate(thresholds):
        # the comparison events_from_cells makes (a float32 scalar against the threshold)
        live |= np.array([not v < threshold for v in cells[:, t]], dtype=bool)
    need: set[int] = set()
    for j in np.flatnonzero(live):
        need.update(range(max(0, j - per_window + 1), min(j, n_windows - 1) + 1))
    run(full_batches(sorted(need)))
    return scores


def _prunes(tagger) -> bool:
    """Whether window_scores may leave windows out: only for a tagger on a CUDA device, where
    a clip's scores are the same in any batch of one size (test_audio_events' CUDA case; the
    real AST on whole files, opt-evi01). On the CPU they are not: the tiny AST in float32 gave
    other bits for windows scored in other batches of the same size (opt-test-n28), so there
    every window is scored, in the batches of before."""
    return str(getattr(tagger, "device", "")).startswith("cuda")


def events_from_cells(scores: np.ndarray, threshold: float, hop_sec: float, duration_sec: float,
                      merge_gap_sec: float) -> list[tuple[float, float, float]]:
    """One type's cell scores -> (start_sec, end_sec, confidence) runs of cells >= threshold,
    joined across gaps of at most merge_gap_sec."""
    out: list[tuple[float, float, float]] = []
    for i, v in enumerate(scores):
        if v < threshold:
            continue
        s, e = i * hop_sec, min((i + 1) * hop_sec, duration_sec)
        if out and s - out[-1][1] <= merge_gap_sec + _EPS:
            ps, _pe, pc = out[-1]
            out[-1] = (ps, e, max(pc, float(v)))
        else:
            out.append((s, e, float(v)))
    return out


def speakers_active(start: float, end: float, diar: Sequence[DiarSegment]) -> list[str]:
    """Diarized speakers overlapping [start, end], most overlap first."""
    time: dict[str, float] = {}
    for d in diar:
        o = min(end, d.end_sec) - max(start, d.start_sec)
        if o > _EPS:
            time[d.speaker_id] = time.get(d.speaker_id, 0.0) + o
    return [spk for spk, _ in sorted(time.items(), key=lambda kv: (-kv[1], kv[0]))]


def turn_speaker(start: float, turns: Sequence[Turn], response_window_sec: float) -> str | None:
    """The speaker whose turn contains `start` (the latest such turn), else the one whose turn
    ended latest at most response_window_sec before it."""
    inside = [t for t in turns if t.start_sec <= start < t.end_sec]
    if inside:
        return max(inside, key=lambda t: t.start_sec).speaker_id
    before = [t for t in turns if t.end_sec <= start <= t.end_sec + response_window_sec]
    return max(before, key=lambda t: t.end_sec).speaker_id if before else None


def join_spans(spans: Sequence[tuple[float, float, float]], merge_gap_sec: float
               ) -> list[tuple[float, float, float]]:
    """(start, end, confidence) spans of one type, overlapping or at most merge_gap_sec
    apart joined (the highest confidence kept)."""
    out: list[tuple[float, float, float]] = []
    for s, e, c in sorted(spans):
        if out and s - out[-1][1] <= merge_gap_sec + _EPS:
            ps, pe, pc = out[-1]
            out[-1] = (ps, max(pe, e), max(pc, c))
        else:
            out.append((s, e, c))
    return out


def detect(ctx: Context, cfg: AudioEventsConfig, tagger, names: list[str],
           columns: list[list[int]],
           extra: dict[str, list[tuple[float, float, float]]] | None = None) -> S.AudioEvents:
    """Events of `names`: the tagger's (types names[:len(columns)], scored on its windows)
    and the spans of `extra` (per type: the laughter detector's), joined per type."""
    assert ctx.audio is not None
    sr, dur = ctx.sample_rate, ctx.duration_sec
    spans: dict[str, list[tuple[float, float, float]]] = {n: [] for n in names}
    if tagger is not None and columns:
        n_cells, per_window, _n_windows = grid(dur, cfg.window_sec, cfg.hop_sec)
        typed = names[:len(columns)]
        thresholds = [cfg.thresholds.get(name, cfg.threshold) for name in typed]
        scores = window_scores(ctx.audio, sr, dur, cfg, tagger, columns, thresholds)
        cells = cell_scores(scores, n_cells, per_window)
        for t, name in enumerate(typed):
            spans[name] += events_from_cells(cells[:, t], thresholds[t], cfg.hop_sec, dur,
                                             cfg.merge_gap_sec)
    for name, more in (extra or {}).items():
        spans.setdefault(name, []).extend(more)

    events: list[S.AudioEvent] = []
    for name in names:
        for s, e, conf in join_spans(spans[name], cfg.merge_gap_sec):
            events.append(S.AudioEvent(
                type=name, start_sec=round(s, 3), end_sec=round(e, 3), confidence=round(conf, 4),
                speakers_active=speakers_active(s, e, ctx.diar_segments),
                turn_speaker_id=turn_speaker(s, ctx.turns, cfg.response_window_sec),
            ))
    events.sort(key=lambda ev: (ev.start_sec, names.index(ev.type)))
    return S.AudioEvents(
        window_sec=cfg.window_sec,
        hop_sec=cfg.hop_sec,
        events=events,
        count_by_type={n: sum(ev.type == n for ev in events) for n in names},
        total_sec_by_type={n: round(sum(ev.end_sec - ev.start_sec for ev in events if ev.type == n), 3)
                           for n in names},
    )


def _count_in_turns(ctx: Context, found: S.AudioEvents, names: list[str]) -> None:
    """speakers[].interaction.events_in_turns, when the conversation turns were built."""
    if not ctx.turns:
        return
    for spk, inter in ctx.interaction_by_speaker.items():
        inter.events_in_turns = {n: sum(ev.type == n and ev.turn_speaker_id == spk for ev in found.events)
                                 for n in names}
