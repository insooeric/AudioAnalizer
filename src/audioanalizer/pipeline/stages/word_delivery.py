"""How each word was said (transcript.segments[].words[].delivery): its loudness, pitch,
sharpness and length against the speaker's own words, and against accent-group norms.

Prosody alone, no trained model: the whole-file tracks of the Prosody stage
(``ctx.intensity_track_db``, ``ctx.f0_track_hz`` every ``ctx.frame_sec``), the word timings
of align, the speaker baselines of ``speakers[].affect`` and the accent groups text_metrics
chose for ``speakers[].affect.group_relative``. The emotion of the words around a word is
``words[].emotion``; this is the delivery of the word itself.

Definitions (kept in sync with schema/SCHEMA.md "Word delivery"):
- own frames: the track frames inside the word that belong to the word's speaker and that no
  other speaker overlaps (a mix belongs to nobody); voiced: with an f0.
- intensity_peak_db: the highest 30 ms level (dBFS) of the word's own voiced frames, or of its
  own frames that are not digital silence when fewer than MIN_VOICED_FRAMES are voiced.
  intensity_rel_db: minus the speaker's typical syllable peak (affect.baseline.intensity_median_db).
- f0_peak_rel_semitones: the 90th percentile of the word's voiced f0 in semitones minus the
  speaker's median (affect.baseline.f0_median_semitones); the 90th rather than the maximum,
  so one octave error does not make a peak. f0_movement_semitones: 90th minus 10th percentile
  inside the word (a rise or fall on it).
- spectral_tilt_db: the least-squares slope between 100 and 4000 Hz of the Welch spectrum
  (TILT_NPERSEG samples per segment) of the word's own audio, dB per octave; closer to 0 is a
  brighter, more pressed voice. Needs TILT_MIN_SEC of own audio.
- duration_ratio: the word's duration over the speaker's median for words of the same
  character length (at least SAME_LENGTH_MIN_WORDS of them, else all their words), the
  reference of delivery's prolongations.
- contrasts: the word's peak minus the median of the same measure over up to
  prosody.word_context_words of the speaker's words either side in its segment (at least
  MIN_NEIGHBOURS with a value): how far the word stands out from the words around it.
- z-scores: robust z, (x - median) / (1.4826 x MAD), against the same measure over all of the
  speaker's words, with a floor on the MAD (MAD_FLOOR); None when fewer than
  prosody.word_min_words of their words have the measure. duration_z is on log2(duration_ratio).
- emphasis_index: the mean of the available intensity_z, f0_z and tilt_z, given intensity_z or
  f0_z; is_emphasized: emphasis_index >= prosody.word_emphasis_threshold (a starting value,
  not calibrated on listener judgements).
- own_group / listener_group: the groups of speakers[].affect.group_relative (a calibrated,
  confident accent label; text.listener_groups). The word's rise over the speaker's typical
  level (intensity_rel_db, f0_peak_rel_semitones) divided by 1.4826 x the group's median
  within-speaker MAD (data/norms/prosody_by_accent.json: intensity_mad_db, f0_mad_st): how
  far the same rise is for a typical speaker of that group. A speaker whose group speaks with
  wide swings is not read as forceful for a rise that is ordinary there, and a listener group
  with narrower swings shows where the same word may sound stronger to them.
"""

from __future__ import annotations

import bisect
import math
import statistics
from dataclasses import dataclass

import numpy as np

from audioanalizer import dsp
from audioanalizer.pipeline.base import Context, SttWord
from audioanalizer.pipeline.stages.text_metrics import _ACCENT_NORMS_FILE, _read_accent_norms
from audioanalizer.schema import output as S
from audioanalizer.text.tokenize import strip_punct

MIN_VOICED_FRAMES = 3
TILT_NPERSEG = 512  # 32 ms at 16 kHz: a word holds several segments
TILT_MIN_SEC = 0.08
TILT_FMIN_HZ, TILT_FMAX_HZ = 100.0, 4000.0
SAME_LENGTH_MIN_WORDS = 3
MIN_NEIGHBOURS = 2
# Floors on the MAD across a speaker's words, so a very even speaker does not turn
# measurement noise into large z-scores: dB, semitones, dB per octave, log2 of a ratio.
MAD_FLOOR = {"intensity": 1.0, "f0": 0.5, "tilt": 1.0, "duration": 0.15}
# the norms table's feature -> the word measure it scales
_GROUP_FEATURES = {"intensity_mad_db": "intensity", "f0_mad_st": "f0"}


def _r(v: float | None, nd: int = 2) -> float | None:
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


@dataclass
class _Raw:
    """One word's measures before the speaker's statistics."""

    spk: str
    peak_db: float | None = None
    f0_p90_st: float | None = None
    f0_move_st: float | None = None
    tilt: float | None = None
    duration: float = 0.0
    length: int = 0  # characters without edge punctuation

    def value(self, key: str) -> float | None:
        return {"intensity": self.peak_db, "f0": self.f0_p90_st, "tilt": self.tilt}[key]


class WordDelivery:
    name = "word_delivery"
    requires = ("aligned", "intensity_track_db", "affect_by_speaker", "accent_by_speaker")
    provides = ("word_delivery",)

    def __call__(self, ctx: Context) -> None:
        cfg = ctx.config
        if not cfg.prosody.word_delivery or not cfg.include_words:
            return
        if not ctx.intensity_track_db or ctx.audio is None:
            return
        ctx.word_delivery = measure(ctx)


def _tracks(ctx: Context) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inten = np.asarray(ctx.intensity_track_db, dtype=np.float64)
    f0 = np.full(len(inten), np.nan)
    vals = [np.nan if v is None else float(v) for v in ctx.f0_track_hz[: len(inten)]]
    f0[: len(vals)] = vals
    times = np.arange(len(inten)) * ctx.frame_sec
    return times, inten, np.asarray(dsp.hz_to_semitones(f0), dtype=np.float64)


def _own_pieces(spans: list[tuple[float, float]], starts: list[float], a: float, b: float,
                audio: np.ndarray, sr: int) -> list[np.ndarray]:
    """The audio of [a, b] inside the speaker's own (non-overlapped) spans."""
    out = []
    k = max(0, bisect.bisect_right(starts, a) - 1)
    while k < len(spans) and spans[k][0] < b:
        s, e = max(spans[k][0], a), min(spans[k][1], b)
        if e > s:
            out.append(audio[round(s * sr): round(e * sr)])
        k += 1
    return out


def _raw(w: SttWord, spk: str, own: np.ndarray, times: np.ndarray, inten: np.ndarray,
         f0_st: np.ndarray, silent: np.ndarray, pieces: list[np.ndarray], sr: int) -> _Raw:
    r = _Raw(spk=spk, duration=max(0.0, w.end_sec - w.start_sec),
             length=len(strip_punct(w.text.strip())))
    lo = int(np.searchsorted(times, w.start_sec, side="left"))
    hi = int(np.searchsorted(times, w.end_sec, side="right"))
    idx = np.arange(lo, hi)[own[lo:hi]] if hi > lo else np.zeros(0, dtype=int)
    if len(idx):
        voiced = idx[np.isfinite(f0_st[idx])]
        if len(voiced) >= MIN_VOICED_FRAMES:
            r.peak_db = float(inten[voiced].max())
            p90, p10 = np.percentile(f0_st[voiced], [90, 10])
            r.f0_p90_st, r.f0_move_st = float(p90), float(p90 - p10)
        else:
            live = idx[~silent[idx]]
            if len(live):
                r.peak_db = float(inten[live].max())
    if sum(len(p) for p in pieces) >= TILT_MIN_SEC * sr:
        f, psd, n_seg = dsp.welch_psd_pieces(pieces, sr, nperseg=TILT_NPERSEG)
        if n_seg:
            r.tilt = dsp.spectral_tilt_db_per_octave(f, psd, TILT_FMIN_HZ, TILT_FMAX_HZ)
    return r


def _stats(values: list[float], floor: float, min_n: int) -> tuple[float, float] | None:
    """(median, 1.4826 x max(MAD, floor)) of the finite values, None with fewer than min_n."""
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    if len(v) < min_n:
        return None
    med, mad = dsp.median_mad(v)
    return med, 1.4826 * max(mad, floor)


def _z(x: float | None, st: tuple[float, float] | None) -> float | None:
    if x is None or st is None or not math.isfinite(x):
        return None
    return _r((x - st[0]) / st[1])


def _duration_refs(words: list[_Raw]) -> tuple[dict[int, float], float | None]:
    """The speaker's median duration per character length (lengths with enough words) and
    over all their words: delivery's prolongation reference."""
    durs = [(r.length, r.duration) for r in words if r.length > 0]
    if len(durs) < SAME_LENGTH_MIN_WORDS:
        return {}, None
    by_len: dict[int, list[float]] = {}
    for ln, d in durs:
        by_len.setdefault(ln, []).append(d)
    overall = statistics.median(d for _, d in durs)
    return {ln: statistics.median(g) for ln, g in by_len.items()
            if len(g) >= SAME_LENGTH_MIN_WORDS}, overall


def _group_tables(ctx: Context) -> dict[str, dict]:
    if not ctx.config.text.accent_norms:
        return {}
    norms = _read_accent_norms(str(ctx.config.data_dir / _ACCENT_NORMS_FILE))
    return (norms or {}).get("groups", {})


def _group_scales(entry: dict | None) -> dict[str, float]:
    """word measure -> 1.4826 x the group's median within-speaker MAD."""
    out = {}
    for feat, key in _GROUP_FEATURES.items():
        stats = ((entry or {}).get("features") or {}).get(feat) or {}
        med = stats.get("median")
        if med:
            out[key] = 1.4826 * float(med)
    return out


def _word_group(name: str | None, scales: dict[str, float], rel_db: float | None,
                rel_st: float | None) -> S.WordGroupNorm | None:
    if not name or not scales:
        return None
    z_in = rel_db / scales["intensity"] if rel_db is not None and "intensity" in scales else None
    z_f0 = rel_st / scales["f0"] if rel_st is not None and "f0" in scales else None
    return S.WordGroupNorm(group=name, intensity_z=_r(z_in), f0_z=_r(z_f0))


def measure(ctx: Context) -> dict[int, list[S.WordDelivery | None]]:
    """stt segment index -> each word's delivery (None: no speaker for the word)."""
    pcfg = ctx.config.prosody
    assert ctx.audio is not None
    sr = ctx.sample_rate
    times, inten, f0_st = _tracks(ctx)
    silent = dsp.is_digital_silence(inten)
    spans = {spk: ctx.speaker_spans(spk, exclude_overlap=True) for spk in ctx.speaker_ids}
    starts = {spk: [s for s, _ in sp] for spk, sp in spans.items()}
    own = {spk: dsp.mask_from_spans(sp, times) for spk, sp in spans.items()}

    # 1. each word's own measures
    raws: dict[int, list[_Raw | None]] = {}
    by_spk: dict[str, list[_Raw]] = {}
    for i, seg in enumerate(ctx.stt_segments):
        row: list[_Raw | None] = []
        for w in seg.words:
            spk = w.speaker_id or seg.speaker_id
            if spk not in own:
                row.append(None)
                continue
            pieces = _own_pieces(spans[spk], starts[spk], w.start_sec, w.end_sec, ctx.audio, sr)
            r = _raw(w, spk, own[spk], times, inten, f0_st, silent, pieces, sr)
            row.append(r)
            by_spk.setdefault(spk, []).append(r)
        raws[i] = row

    # 2. each speaker's statistics over their words, and their accent groups' scales
    min_n = pcfg.word_min_words
    stats: dict[str, dict[str, tuple[float, float] | None]] = {}
    dur_refs: dict[str, tuple[dict[int, float], float | None]] = {}
    groups = _group_tables(ctx)
    group_of: dict[str, tuple[tuple[str | None, dict], tuple[str | None, dict]]] = {}
    for spk, words in by_spk.items():
        refs = _duration_refs(words)
        dur_refs[spk] = refs
        logs = [math.log2(d) for d in (_ratio(r, refs) for r in words) if d]
        stats[spk] = {
            key: _stats([r.value(key) for r in words], MAD_FLOOR[key], min_n)
            for key in ("intensity", "f0", "tilt")
        }
        stats[spk]["duration"] = _stats(logs, MAD_FLOOR["duration"], min_n)
        gr = getattr(ctx.affect_by_speaker.get(spk), "group_relative", None)
        own_name = gr.own_group.group if gr is not None and gr.own_group is not None else None
        lis_name = (gr.listener_group.group
                    if gr is not None and gr.listener_group is not None else None)
        group_of[spk] = ((own_name, _group_scales(groups.get(own_name or ""))),
                         (lis_name, _group_scales(groups.get(lis_name or ""))))

    # 3. the words, with contrasts against their neighbours in the segment
    k = pcfg.word_context_words
    out: dict[int, list[S.WordDelivery | None]] = {}
    for i, row in raws.items():
        cells: list[S.WordDelivery | None] = []
        for j, r in enumerate(row):
            if r is None:
                cells.append(None)
                continue
            near = [x for x in row[max(0, j - k): j] + row[j + 1: j + 1 + k]
                    if x is not None and x.spk == r.spk]
            cells.append(_cell(ctx, r, near, stats[r.spk], dur_refs[r.spk], group_of[r.spk]))
        out[i] = cells
    return out


def _ratio(r: _Raw, refs: tuple[dict[int, float], float | None]) -> float | None:
    by_len, overall = refs
    ref = by_len.get(r.length, overall) if r.length > 0 else None
    return r.duration / ref if ref and r.duration > 0 else None


def _contrast(x: float | None, near: list[float | None]) -> float | None:
    v = [n for n in near if n is not None]
    if x is None or len(v) < MIN_NEIGHBOURS:
        return None
    return _r(x - statistics.median(v))


def _cell(ctx: Context, r: _Raw, near: list[_Raw], st: dict, refs, groups) -> S.WordDelivery:
    pcfg = ctx.config.prosody
    base = getattr(ctx.affect_by_speaker.get(r.spk), "baseline", None)
    in_med = getattr(base, "intensity_median_db", None)
    f0_med = getattr(base, "f0_median_semitones", None)
    rel_db = r.peak_db - in_med if r.peak_db is not None and in_med is not None else None
    rel_st = r.f0_p90_st - f0_med if r.f0_p90_st is not None and f0_med is not None else None
    ratio = _ratio(r, refs)
    z_in, z_f0 = _z(r.peak_db, st["intensity"]), _z(r.f0_p90_st, st["f0"])
    z_tilt = _z(r.tilt, st["tilt"])
    z_dur = _z(math.log2(ratio), st["duration"]) if ratio else None
    index = None
    if z_in is not None or z_f0 is not None:
        index = _r(statistics.fmean([z for z in (z_in, z_f0, z_tilt) if z is not None]))
    (own_name, own_scales), (lis_name, lis_scales) = groups
    return S.WordDelivery(
        intensity_peak_db=_r(r.peak_db),
        intensity_rel_db=_r(rel_db),
        f0_peak_rel_semitones=_r(rel_st),
        f0_movement_semitones=_r(r.f0_move_st),
        spectral_tilt_db=_r(r.tilt),
        duration_ratio=_r(ratio),
        intensity_contrast_db=_contrast(r.peak_db, [x.peak_db for x in near]),
        f0_contrast_semitones=_contrast(r.f0_p90_st, [x.f0_p90_st for x in near]),
        intensity_z=z_in,
        f0_z=z_f0,
        tilt_z=z_tilt,
        duration_z=z_dur,
        emphasis_index=index,
        is_emphasized=None if index is None else index >= pcfg.word_emphasis_threshold,
        own_group=_word_group(own_name, own_scales, rel_db, rel_st),
        listener_group=_word_group(lis_name, lis_scales, rel_db, rel_st),
    )
