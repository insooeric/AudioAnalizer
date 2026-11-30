"""The 2026-11-16 speed work keeps results exact: each faster version against the code it replaced."""

from __future__ import annotations

import random

import numpy as np
import pytest

from audioanalizer.pipeline.base import subtract_spans, union_spans
from audioanalizer.pipeline.stages.prosody import _bin_slices


def subtract_spans_reference(spans, holes):
    """The implementation before 2026-11-16, kept as the reference."""
    holes = union_spans(holes)
    out = []
    for s, e in union_spans(spans):
        cur = s
        for hs, he in holes:
            if he <= cur or hs >= e:
                continue
            if hs > cur:
                out.append((cur, hs))
            cur = max(cur, he)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return out


def _random_spans(rng: random.Random, n: int, grid: bool) -> list[tuple[float, float]]:
    out = []
    for _ in range(n):
        if grid:  # shared endpoints: touching and identical spans
            s = rng.randrange(0, 60) * 0.5
            e = s + rng.randrange(0, 8) * 0.5
        else:
            s = rng.uniform(0, 30)
            e = s + rng.expovariate(1.0)
        out.append((s, e))
    return out


def test_subtract_spans_matches_the_reference_exactly():
    rng = random.Random(0)
    for trial in range(3000):
        grid = trial % 2 == 0
        spans = _random_spans(rng, rng.randrange(0, 40), grid)
        holes = _random_spans(rng, rng.randrange(0, 40), grid)
        assert subtract_spans(spans, holes) == subtract_spans_reference(spans, holes)


def test_subtract_spans_edges():
    assert subtract_spans([], [(0, 1)]) == []
    assert subtract_spans([(0, 1)], []) == [(0, 1)]
    assert subtract_spans([(0, 10)], [(2, 3), (3, 4), (9, 12)]) == [(0, 2), (4, 9)]
    assert subtract_spans([(0, 1), (2, 3)], [(-5, 50)]) == []
    assert subtract_spans([(0, 2), (3, 5), (6, 8)], [(1, 7)]) == [(0, 1), (7, 8)]


def test_bin_slices_select_what_the_masks_selected():
    rng = np.random.default_rng(0)
    for _ in range(200):
        t = np.sort(rng.uniform(0, 50, rng.integers(0, 400)))
        bins = np.floor(t / rng.choice([0.25, 1.0, 2.5])).astype(int)
        v = rng.normal(size=len(t))
        v[rng.random(len(t)) < 0.1] = np.nan
        got = [(b, v[m]) for b, m in _bin_slices(bins)]
        want = [(int(b), v[bins == b]) for b in np.unique(bins)]
        assert [b for b, _ in got] == [b for b, _ in want]
        for (_, x), (_, y) in zip(got, want):
            assert np.array_equal(x, y, equal_nan=True)
            fx, fy = x[np.isfinite(x)], y[np.isfinite(y)]
            assert (fx.mean() if len(fx) else None) == (fy.mean() if len(fy) else None)
            if len(x):
                assert np.median(x) == np.median(y) or (np.isnan(np.median(x)) and np.isnan(np.median(y)))


def test_dicow_activity_from_nearby_segments_equals_from_all():
    from audioanalizer.pipeline.base import DiarSegment
    from audioanalizer.pipeline.stages.speaker_stt import FPS, activity

    rng = random.Random(1)
    for _ in range(300):
        diar = []
        for _ in range(rng.randrange(0, 60)):
            s = rng.uniform(0, 120)
            diar.append(DiarSegment(start_sec=s, end_sec=s + rng.uniform(0, 8), speaker_id=rng.choice("ABC")))
        speakers = ["A", "B", "C"]
        a = rng.uniform(0, 110)
        b = a + rng.uniform(0.1, 30)
        d_start = np.array([d.start_sec for d in diar], dtype=float)
        d_end = np.array([d.end_sec for d in diar], dtype=float)
        near = np.flatnonzero((d_end > a - 1.0) & (d_start < b + 1.0))
        n = round((b - a) * FPS)
        assert np.array_equal(activity([diar[i] for i in near], speakers, a, n), activity(diar, speakers, a, n))


def _pyannote_get_embeddings_reference(pipe, file, segs, exclude_overlap):
    """pyannote.audio 4.0.7 SpeakerDiarization.get_embeddings, inference path, reduced to
    what it does (one (chunk, speaker) item at a time, batches of embedding_batch_size)."""
    import math

    import torch

    data = segs.data
    num_chunks, num_frames, num_speakers = data.shape
    if exclude_overlap:
        num_samples = segs.sliding_window.duration * pipe._embedding.sample_rate
        min_num_frames = math.ceil(num_frames * pipe._embedding.min_num_samples / num_samples)
        clean = data * (1.0 * (np.sum(data, axis=2, keepdims=True) < 2))
    else:
        min_num_frames, clean = -1, data
    items = []
    for (chunk, masks), clean_masks in zip(segs, clean):
        waveform, _ = pipe._audio.crop(file, chunk, mode="pad")
        masks = np.nan_to_num(masks, nan=0.0).astype(np.float32)
        clean_masks = np.nan_to_num(clean_masks, nan=0.0).astype(np.float32)
        for mask, clean_mask in zip(masks.T, clean_masks.T):
            used = clean_mask if np.sum(clean_mask) > min_num_frames else mask
            items.append((waveform[None], torch.from_numpy(used)[None]))
    out = []
    for i in range(0, len(items), pipe.embedding_batch_size):
        batch = items[i:i + pipe.embedding_batch_size]
        out.append(pipe._embedding(torch.vstack([w for w, _ in batch]), masks=torch.vstack([m for _, m in batch])))
    return np.vstack(out).reshape(num_chunks, num_speakers, -1)


def _fake_pyannote(torch, data: np.ndarray, audio: np.ndarray, F: int, S: int, device: str = "cpu"):
    """A pipeline and segmentation with just what get_embeddings reads; the fake model's
    embedding of a speaker is its mask-weighted sum of the chunk's first F samples."""
    dev = device

    class Window:
        duration = 10.0

    class Segs:
        def __init__(self):
            self.data, self.sliding_window = data, Window()

        def __iter__(self):
            return ((i, self.data[i]) for i in range(len(self.data)))

    class Audio:
        def crop(self, file, chunk, mode):
            return torch.from_numpy(audio[chunk])[None], 16000

    class Model(torch.nn.Module):
        def forward(self, w, weights):  # w (B, 1, N); weights (B, F) or (B, S, F)
            feat = w[:, 0, :F]
            if weights.dim() == 2:
                return torch.stack([(feat * weights).sum(-1), feat.sum(-1)], -1)
            return torch.stack([(feat[:, None] * weights).sum(-1), feat.sum(-1)[:, None].expand(-1, S)], -1)

    class Emb:
        min_num_samples, sample_rate = 2000, 16000
        device = torch.device(dev)
        model_ = Model()

        def __call__(self, w, masks):
            return self.model_(w, weights=masks).numpy()

    class Pipe:
        training, embedding_batch_size, _audio, _embedding = False, 32, Audio(), Emb()

    return Pipe, Segs


def test_pyannote_embeddings_per_chunk_equal_pyannotes_loop():
    import pytest

    torch = pytest.importorskip("torch")
    from audioanalizer.pipeline.stages.diarization import _embeddings_per_chunk

    rng = np.random.default_rng(0)
    for C in (1, 31, 32, 75):
        F, S, N = 20, 3, 64
        data = (rng.random((C, F, S)) < 0.4).astype(np.float32)
        if C > 3:
            data[3, :5] = np.nan  # partial stitching
        audio = rng.integers(-8, 8, size=(C, N)).astype(np.float32)
        Pipe, Segs = _fake_pyannote(torch, data, audio, F, S)
        for excl in (True, False):
            want = _pyannote_get_embeddings_reference(Pipe(), None, Segs(), excl)
            got = _embeddings_per_chunk(Pipe(), None, Segs(), excl)
            assert got.shape == want.shape
            assert np.array_equal(got, want)


def test_pyannote_embeddings_per_chunk_on_cuda_overlap_batches_and_give_the_same_numbers_and_hook_calls():
    """On CUDA a batch's result is read after the next batch is queued: the same embeddings as pyannote's
    loop on the CPU, and the hook gets every batch's call, in order, with that batch's rows."""
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from audioanalizer.pipeline.stages.diarization import _embeddings_per_chunk

    rng = np.random.default_rng(1)
    for C in (1, 32, 33, 75, 96):
        F, S, N = 20, 3, 64
        data = (rng.random((C, F, S)) < 0.4).astype(np.float32)
        audio = rng.integers(-8, 8, size=(C, N)).astype(np.float32)
        Pipe, Segs = _fake_pyannote(torch, data, audio, F, S)
        CudaPipe, _ = _fake_pyannote(torch, data, audio, F, S, device="cuda")
        for excl in (True, False):
            want = _pyannote_get_embeddings_reference(Pipe(), None, Segs(), excl)
            calls: list = []

            def hook(name, art, total=None, completed=None, calls=calls):
                calls.append((name, None if art is None else art.copy(), total, completed))

            got = _embeddings_per_chunk(CudaPipe(), None, Segs(), excl, hook=hook)
            assert np.array_equal(got, want)
            total = -(-C // 32)
            assert [(n, t, c) for n, _, t, c in calls] == [("embeddings", total, k) for k in range(total + 1)]
            assert calls[0][1] is None
            assert np.array_equal(np.concatenate([a for _, a, _, _ in calls[1:]]), got)


def test_silero_regions_under_inference_mode_equal_plain_calls():
    import pytest

    torch = pytest.importorskip("torch")
    silero_vad = pytest.importorskip("silero_vad")
    from audioanalizer.config import VadConfig
    from audioanalizer.pipeline.stages.vad import silero_regions

    model = silero_vad.load_silero_vad()
    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(sr * 24) / sr
    # vowel-like bursts: loud, then a quiet one after a long gap (the second pass's case)
    voice = np.sin(2 * np.pi * 140 * t) * (1 + 0.6 * np.sin(2 * np.pi * 4.5 * t))
    gain = np.zeros_like(t)
    gain[(t > 1) & (t < 4)] = 0.3
    gain[(t > 5) & (t < 7)] = 0.3
    gain[(t > 15) & (t < 19)] = 0.004
    audio = (voice * gain + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)
    cfg = VadConfig()
    got = silero_regions(audio, sr, cfg, model)

    wav = torch.from_numpy(audio)
    opts = {"threshold": cfg.threshold, "sampling_rate": sr, "min_speech_duration_ms": cfg.min_speech_ms,
            "min_silence_duration_ms": cfg.min_silence_ms, "speech_pad_ms": cfg.speech_pad_ms,
            "return_seconds": False}
    spans = [(s["start"], s["end"]) for s in silero_vad.get_speech_timestamps(wav, model, **opts)]
    if cfg.rescan_gap_sec > 0:
        edges = [0] + [x for s, e in sorted(spans) for x in (s, e)] + [len(wav)]
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a >= round(cfg.rescan_gap_sec * sr):
                spans += [(a + s["start"], a + s["end"])
                          for s in silero_vad.get_speech_timestamps(wav[a:b], model, **opts)]
    want = [(max(0.0, s / sr), min(len(audio) / sr, e / sr)) for s, e in sorted(spans) if e > s]
    assert [(r.start_sec, r.end_sec) for r in got] == want
    assert got  # the synthetic voice is heard at all


def _f0_track_reference(x, sr, frame_sec=0.025, hop_sec=0.01, f0_min_hz=60.0, f0_max_hz=500.0,
                        clarity_threshold=0.6, min_db=-60.0, rel_db=50.0, median_frames=5, *,
                        noise_floor_db=None, voicing_margin_db=10.0):
    """dsp.f0_track before 2026-11-16: the NCCF normalised at every lag of the frame."""
    from audioanalizer import dsp

    frames, _ = dsp.frame_signal(x, sr, frame_sec, hop_sec)
    rms, _ = dsp.rms_db_track(x, sr, frame_sec, hop_sec)
    n_frames, frame_len = frames.shape
    lag_min = max(2, int(np.floor(sr / f0_max_hz)))
    lag_max = int(np.ceil(sr / f0_min_hz))
    lag_lo, lag_hi = lag_min - 1, lag_max + 1
    nfft = int(2 ** np.ceil(np.log2(2 * frame_len)))
    taus = np.arange(frame_len)
    f0 = np.full(n_frames, np.nan)
    clarity = np.zeros(n_frames)
    for a in range(0, n_frames, 2048):
        fr = np.asarray(frames[a : a + 2048], dtype=np.float64)
        fr = fr - fr.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(fr, nfft, axis=1)
        r = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, :frame_len]
        sq = np.cumsum(fr * fr, axis=1)
        total = sq[:, -1:]
        e0 = sq[:, frame_len - 1 - taus]
        e1 = total - np.concatenate([np.zeros((len(fr), 1)), sq[:, :-1]], axis=1)
        ncc = r / np.sqrt(e0 * e1 + dsp.EPS)
        seg = ncc[:, lag_lo : lag_hi + 1]
        inner = seg[:, 1:-1]
        is_peak = (inner > seg[:, :-2]) & (inner >= seg[:, 2:])
        best_val = np.where(is_peak, inner, -np.inf).max(axis=1, keepdims=True)
        has = best_val[:, 0] > 0.0
        cand = is_peak & (inner >= dsp.NCCF_CANDIDATE_RATIO * best_val)
        k = np.argmax(cand, axis=1) + 1
        rows = np.arange(len(fr))
        b, am, ap = seg[rows, k], seg[rows, k - 1], seg[rows, k + 1]
        denom = am - 2 * b + ap
        delta = np.where(np.abs(denom) > dsp.EPS, 0.5 * (am - ap) / np.where(denom == 0, 1, denom), 0.0)
        lag = k + np.clip(delta, -0.5, 0.5) + lag_lo
        f0[a : a + 2048] = np.where(has, sr / lag, np.nan)
        clarity[a : a + 2048] = np.where(has, np.clip(b, 0.0, 1.0), 0.0)
    gate = noise_floor_db + voicing_margin_db if noise_floor_db is not None else max(min_db, float(rms.max()) - rel_db)
    voiced = np.isfinite(f0) & (clarity >= clarity_threshold) & (rms >= gate)
    f0 = np.where(voiced, f0, np.nan)
    if median_frames > 1 and n_frames >= median_frames:
        k_med = median_frames if median_frames % 2 else median_frames + 1
        f0 = np.where(voiced, dsp._nan_median_filter(f0, k_med), np.nan)
    return f0, voiced, clarity, rms


def test_f0_track_on_the_searched_lags_equals_every_lag():
    from audioanalizer import dsp

    rng = np.random.default_rng(3)
    sr = 16000
    t = np.arange(sr * 9) / sr
    glide = 2 * np.pi * np.cumsum(110 + 90 * np.sin(2 * np.pi * 0.3 * t)) / sr
    voice = (np.sin(glide) + 0.5 * np.sin(2 * glide) + 0.3 * np.sin(3 * glide)) * (t % 1.0 < 0.7)
    cases = [voice + 0.05 * rng.standard_normal(len(t)), 0.1 * rng.standard_normal(sr * 3),
             np.zeros(sr), np.r_[np.zeros(sr), voice[: sr * 2]]]
    for x in cases:
        for kw in ({}, {"frame_sec": 2.5 / 60.0, "f0_min_hz": 60.0, "noise_floor_db": -70.0},
                   {"frame_sec": 0.04, "hop_sec": 0.005, "f0_min_hz": 75.0, "f0_max_hz": 400.0}):
            want = _f0_track_reference(x, sr, **kw)
            got = dsp.f0_track(x, sr, **kw)
            rms = dsp.rms_db_track(x, sr, kw.get("frame_sec", 0.025), kw.get("hop_sec", 0.01))[0]
            given = dsp.f0_track(x, sr, **kw, rms_db=rms)
            for res in (got, given):
                assert np.array_equal(res.f0_hz, want[0], equal_nan=True)
                assert np.array_equal(res.voiced, want[1])
                assert np.array_equal(res.clarity, want[2])
                assert np.array_equal(res.rms_db, want[3])
    assert np.isfinite(dsp.f0_track(cases[0], sr).f0_hz).sum() > 300  # the voice is tracked at all


def _welch_sum_reference(x, sr, nperseg):
    """dsp._welch_sum before 2026-11-16: scipy.signal.welch on each block of segments."""
    from scipy import signal

    from audioanalizer import dsp

    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    total = np.zeros(len(freqs))
    if len(x) < nperseg:
        return freqs, total, 0
    step = nperseg - nperseg // 2
    n_seg = 1 + (len(x) - nperseg) // step
    for s0 in range(0, n_seg, dsp._WELCH_BLOCK_SEGMENTS):
        k = min(dsp._WELCH_BLOCK_SEGMENTS, n_seg - s0)
        a = s0 * step
        total += signal.welch(x[a : a + (k - 1) * step + nperseg], fs=sr, nperseg=nperseg)[1] * k
    return freqs, total, n_seg


def test_welch_in_whole_blocks_equals_scipy_to_the_last_bits():
    from scipy import signal

    from audioanalizer import dsp

    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(150):
        sr = int(rng.choice([8000, 16000, 44100]))
        nperseg = int(rng.choice([2048, 2048, 16000, 1000, 1001, 37, 8, 9]))
        n = int(rng.integers(max(1, nperseg - 5), nperseg * 300))
        x = rng.standard_normal(n) * rng.uniform(1e-4, 1) + rng.uniform(-0.1, 0.1)
        f0, t0, c0 = _welch_sum_reference(x, sr, nperseg)
        f1, t1, c1 = dsp._welch_sum(x, sr, nperseg)
        assert c0 == c1 and np.array_equal(f0, f1)
        if c0:
            worst = max(worst, float(np.max(np.abs(t1 - t0) / np.abs(t0))))
    assert worst < 1e-12, worst
    x = rng.standard_normal(5000)
    f, p = dsp.welch_psd(x, 16000)
    fs, ps = signal.welch(x, fs=16000, nperseg=2048)
    assert np.array_equal(f, fs) and np.allclose(p, ps, rtol=1e-12, atol=0)


def test_f0_track_threads_change_no_bit(monkeypatch):
    import pytest

    from audioanalizer import dsp

    rng = np.random.default_rng(11)
    sr = 16000
    t = np.arange(sr * 40) / sr
    x = np.sin(2 * np.pi * (120 + 30 * np.sin(t)) * t) * (t % 2 < 1.3) + 0.03 * rng.standard_normal(len(t))
    out = {}
    for n in ("1", "4"):
        monkeypatch.setenv(dsp.CPU_THREADS_ENV, n)
        assert dsp.cpu_threads() == int(n)
        out[n] = dsp.f0_track(x, sr, frame_sec=2.5 / 60.0, f0_min_hz=60.0)
    assert np.array_equal(out["1"].f0_hz, out["4"].f0_hz, equal_nan=True)
    assert np.array_equal(out["1"].clarity, out["4"].clarity)
    monkeypatch.setenv(dsp.CPU_THREADS_ENV, "junk")
    assert 1 <= dsp.cpu_threads() <= 4

    def boom(a):
        if a == 2:
            raise RuntimeError("block 2")

    monkeypatch.setenv(dsp.CPU_THREADS_ENV, "3")
    with pytest.raises(RuntimeError, match="block 2"):
        dsp.run_blocks(boom, range(5))


def test_prosody_threads_change_no_output(monkeypatch):
    from audioanalizer import dsp
    from audioanalizer.pipeline.stages.prosody import Prosody
    from tests.test_prosody import _conversation_ctx

    dumps = []
    for n in ("1", "4"):
        monkeypatch.setenv(dsp.CPU_THREADS_ENV, n)
        ctx, _turns, _dur = _conversation_ctx()
        Prosody()(ctx)
        dumps.append((
            {k: v.model_dump() for k, v in ctx.voice_by_speaker.items()},
            {k: v.model_dump() for k, v in ctx.affect_by_speaker.items()},
            ctx.f0_tracks, ctx.f0_track_hz, ctx.intensity_track_db, ctx.syllable_nuclei_sec,
        ))
    assert dumps[0] == dumps[1]
    assert len(dumps[0][0]) == 2


# ------------------------------------------------- DiCoW windows decoded in batches


def test_dicow_mask_of_one_window_equals_the_old_mask_and_batches_stack_them():
    torch = pytest.importorskip("torch")
    import types

    from audioanalizer.pipeline.stages import speaker_stt as T

    model = object.__new__(T.Dicow)
    model.model = types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    rng = np.random.default_rng(0)
    stnos = [rng.random((4, n)).astype(np.float32) for n in (10, 1500, 1700)]
    for stno in stnos:  # the mask transcribe_speaker built before
        m = np.zeros((T._N_FRAMES, 4), dtype=np.float32)
        m[:, 0] = 1.0
        n = min(T._N_FRAMES, stno.shape[1])
        m[:n] = stno[:, :n].T
        assert torch.equal(model._masks([stno]), torch.from_numpy(m)[None])
    both = model._masks(stnos)
    assert all(torch.equal(both[i: i + 1], model._masks([s])) for i, s in enumerate(stnos))


def test_dicow_fddt_on_a_batch_equals_each_window_alone():
    torch = pytest.importorskip("torch")
    from audioanalizer.pipeline.stages import speaker_stt as T

    g = torch.Generator().manual_seed(0)
    model = object.__new__(T.Dicow)
    model._scale, model._shift = torch.randn(3, 4, 8, generator=g), torch.randn(3, 4, 8, generator=g)
    masks = torch.softmax(torch.randn(5, 20, 4, generator=g), dim=-1)
    x = torch.randn(5, 20, 8, generator=g)
    model._mask = masks
    batch = model._fddt(1, x)
    for i in range(5):
        model._mask = masks[i: i + 1]
        assert torch.allclose(batch[i: i + 1], model._fddt(1, x[i: i + 1]), rtol=1e-6, atol=1e-6)


def _prolongations_reference(words):
    """text_metrics._prolongations before 2026-11-19 (each length's median sorted again for
    every word), kept as the reference."""
    import statistics

    from audioanalizer.pipeline.stages import text_metrics as T

    durs = [(len(T.strip_punct(w.text)), max(0.0, w.end_sec - w.start_sec))
            for w in words if T.strip_punct(w.text)]
    if len(durs) < T._PROLONGATION_MIN_WORDS:
        return None
    by_len: dict[int, list[float]] = {}
    for ln, d in durs:
        by_len.setdefault(ln, []).append(d)
    overall = statistics.median(d for _, d in durs)
    n = 0
    for ln, d in durs:
        group = by_len[ln]
        ref = statistics.median(group) if len(group) >= T._PROLONGATION_MIN_WORDS else overall
        if ref > 0 and d > T._PROLONGATION_FACTOR * ref:
            n += 1
    return n


@pytest.mark.parametrize("seed", range(60))
def test_prolongations_with_each_median_once_equal_the_reference(seed):
    from audioanalizer.pipeline.base import SttWord
    from audioanalizer.pipeline.stages import text_metrics as T

    rng = random.Random(seed)
    letters = "abcdefghij"
    words = []
    for _ in range(rng.choice([0, 1, 2, 3, 5, 40, 400])):
        text = "".join(rng.choice(letters) for _ in range(rng.randrange(1, 12)))
        text = rng.choice(["", ",", ".", "?"]) + text if rng.random() < 0.2 else text
        if rng.random() < 0.05:
            text = "..."  # punctuation only: left out
        a = round(rng.uniform(0, 600), 2)
        d = round(rng.choice([0.0, 0.02, 0.1, 0.3, 0.9, 2.0]) * rng.random(), 2)
        if rng.random() < 0.03:
            d = -0.1  # inverted: counted as 0
        words.append(SttWord(text=text, start_sec=a, end_sec=a + d, confidence=0.9))
    assert T._prolongations(words) == _prolongations_reference(words)


def _odd_spans(rng: random.Random, n: int) -> list[tuple[float, float]]:
    """_random_spans with empty, inverted, NaN and infinite spans among them."""
    out = _random_spans(rng, n, rng.random() < 0.5)
    odd = [(3.0, 3.0), (5.0, 4.0), (float("nan"), 2.0), (1.0, float("nan")),
           (float("-inf"), 0.5), (29.0, float("inf"))]
    for _ in range(rng.randrange(0, 3)):
        out.insert(rng.randrange(len(out) + 1), rng.choice(odd))
    return out


@pytest.mark.parametrize("seed", range(30))
def test_span_index_cut_and_meet_equal_subtract_spans_and_intersect(seed):
    # 2026-11-19, review LXS-03: they read only the index's spans near the other list
    from audioanalizer.pipeline.stages import text_metrics as T

    rng = random.Random(seed)
    for _ in range(100):
        spans = _odd_spans(rng, rng.randrange(0, 60))
        index = T._SpanIndex(spans)
        x = _odd_spans(rng, rng.choice([0, 1, 1, 2, 5, 30]))
        assert index.cut(x) == subtract_spans(x, spans)
        assert index.meet(x) == T._intersect(x, spans)


@pytest.mark.parametrize("seed", range(30))
def test_a_window_s_nearby_spans_give_the_window_what_all_of_them_give(seed):
    from audioanalizer.pipeline.stages import text_metrics as T

    rng = random.Random(seed)
    base = subtract_spans(_odd_spans(rng, rng.randrange(0, 80)), _odd_spans(rng, rng.randrange(0, 20)))
    index = T._SpanIndex(base)
    edges = [t for s in base for t in s if abs(t) != float("inf")]
    for _ in range(60):
        w0 = rng.choice(edges) if edges and rng.random() < 0.5 else rng.randrange(-4, 70) * 0.5
        w1 = w0 + rng.choice([0.5, 1.0, 3.0, 60.0])
        got = T._intersect(index.near(w0, w1), [(w0, w1)])
        assert got == T._intersect(base, [(w0, w1)])
        assert T._length(got) == T._length(T._intersect(base, [(w0, w1)]))


# ------------------------------------------------------------- LevelMeter (2026-11-19)

class _LevelMeterBefore:
    """dsp.LevelMeter's push and true peak before 2026-11-19 (every push measured as it came,
    each loud 2 s block oversampled whole), kept as the reference."""

    @staticmethod
    def make():
        from audioanalizer import dsp

        class Before(dsp.LevelMeter):
            def push(self, block):
                x = np.asarray(block, dtype=np.float64)
                x = x.reshape(len(x), -1)
                if not len(x):
                    return
                self._loudness(x)
                self._clipping(x)
                self._tp_pending.append(x)
                self._tp_pending_n += len(x)
                while self._tp_pending_n >= self._tp_block + dsp._TRUE_PEAK_PAD:
                    self._true_peak(final=False)
                self._frames += len(x)

            def _true_peak(self, final):
                from scipy import signal

                pad = dsp._TRUE_PEAK_PAD
                pending = np.concatenate(self._tp_pending) if len(self._tp_pending) > 1 else self._tp_pending[0]
                n_own = len(pending) if final else min(self._tp_block, len(pending) - pad)
                right = pending[n_own: n_own + pad]
                seg = np.concatenate([self._tp_left, pending[:n_own], right])
                if float(np.abs(seg).max(initial=0.0)) * self._tp_bound > self._peak:
                    up = signal.resample_poly(seg, self.oversample, 1, axis=0)
                    a = len(self._tp_left) * self.oversample
                    self._peak = max(self._peak, float(np.abs(up[a: a + n_own * self.oversample]).max()))
                self._tp_left = np.concatenate([self._tp_left, pending[:n_own]])[-pad:]
                rest = pending[n_own:]
                self._tp_pending = [rest] if len(rest) else []
                self._tp_pending_n = len(rest)

        return Before()


def _speechlike(rng: np.random.Generator, n: int, channels: int, kind: str) -> np.ndarray:
    t = np.arange(n)
    if kind == "speech":  # syllables, pauses and phrase levels: mostly far under the peak
        env = np.abs(np.sin(2 * np.pi * t / rng.uniform(2000, 12000))) ** 2
        env *= np.sin(2 * np.pi * t / rng.uniform(30000, 90000)) > -0.3
        env *= 10 ** (rng.normal(0, 6, n // 4000 + 1).repeat(4000)[:n] / 20)
        x = rng.standard_normal((n, channels)) * env[:, None] * 0.05
    elif kind == "silence":
        x = np.zeros((n, channels))
    else:  # loud noise throughout
        x = rng.uniform(-1, 1, (n, channels))
    return x.astype(np.float32)


def _levels_equal(a, b):
    assert np.array_equal(a.steps.energy, b.steps.energy, equal_nan=True)
    assert np.array_equal(a.steps.frames, b.steps.frames)
    assert (a.true_peak_dbtp is None) == (b.true_peak_dbtp is None)
    if a.true_peak_dbtp is not None:
        assert np.array_equal(a.true_peak_dbtp, b.true_peak_dbtp, equal_nan=True)
    assert a.clipping_ratio == b.clipping_ratio
    assert a.clipping_spans == b.clipping_spans


@pytest.mark.parametrize("seed", range(24))
def test_level_meter_equals_the_one_before_bit_for_bit(seed):
    from audioanalizer import dsp

    rng = np.random.default_rng(seed)
    sr = int(rng.choice([16000, 44100, 48000]))
    channels = int(rng.choice([1, 2]))
    kind = ["speech", "speech", "noise", "silence"][seed % 4]
    x = _speechlike(rng, int(rng.integers(1, 40)) * sr // 4 + int(rng.integers(0, 3000)), channels, kind)
    if seed % 6 == 5:
        x[int(rng.integers(len(x)))] = np.nan  # a NaN leaves its block out, as before
    if seed % 8 == 7:
        x[int(rng.integers(len(x)))] = np.inf
    x[100:140] = 0.995  # a clipped run
    step = dsp._METER_MIN_BLOCK  # what miniaudio hands out: measured as it comes
    new, old = dsp.LevelMeter(threaded=bool(seed % 2)), _LevelMeterBefore.make()
    for m in (new, old):
        m.start(sr, channels)
        for a in range(0, len(x), step):
            m.push(x[a: a + step])
    _levels_equal(new.result(), old.result())


@pytest.mark.parametrize("seed", range(12))
def test_a_threaded_level_meter_equals_one_on_the_callers_thread(seed):
    from audioanalizer import dsp

    rng = np.random.default_rng(100 + seed)
    sr, channels = 48000, int(rng.choice([1, 2]))
    x = _speechlike(rng, int(rng.integers(1, 30)) * sr // 2, channels, "speech")
    sizes = []
    while sum(sizes) < len(x):  # blocks of any length, as Media Foundation hands them out
        sizes.append(int(rng.choice([1024, 1024, 777, 40000, 70000])))
    got = []
    for threaded in (False, True):
        m = dsp.LevelMeter(threaded=threaded)
        m.start(sr, channels)
        a = 0
        for k in sizes:
            m.push(x[a: a + k])
            a += k
        got.append(m.result())
    _levels_equal(*got)
    whole = dsp.loudness_steps(x, sr)  # held pushes are measured together: still the signal's
    np.testing.assert_allclose(got[0].steps.energy, whole.energy, rtol=1e-9)


@pytest.mark.parametrize("seed", range(40))
def test_the_sub_window_true_peak_equals_oversampling_the_block_whole(seed):
    from scipy import signal

    from audioanalizer import dsp

    rng = np.random.default_rng(200 + seed)
    channels = int(rng.choice([1, 2]))
    pad = dsp._TRUE_PEAK_PAD
    n = int(rng.choice([1, 50, 2048, 2049, 5000, 96000]))
    a = int(rng.choice([0, pad]))
    seg = _speechlike(rng, a + n + int(rng.choice([0, pad])), channels,
                      ["speech", "speech", "noise"][seed % 3]).astype(np.float64)
    bound, taps = dsp._true_peak_gain_bound(4), dsp._oversampling_taps(4)
    up = signal.resample_poly(seg, 4, 1, axis=0)
    whole = float(np.abs(up[a * 4: (a + n) * 4]).max())
    for peak in (0.0, whole * 0.3, whole * 0.9, whole, whole * 2):
        want = max(peak, whole) if float(np.abs(seg).max(initial=0.0)) * bound > peak else peak
        assert dsp._oversampled_peak(seg, a, n, 4, taps, bound, peak) == want


def test_a_level_meter_worker_s_error_reaches_the_caller_and_abort_ends_its_threads():
    import threading

    from audioanalizer import dsp

    m = dsp.LevelMeter(threaded=True)
    m.start(16000, 1)

    def broken(x):
        raise RuntimeError("meter broke")

    m._workers[0]._fn = broken
    with pytest.raises(RuntimeError, match="meter broke"):
        for _ in range(20):
            m.push(np.zeros(dsp._METER_MIN_BLOCK, dtype=np.float32))
        m.result()
    m.abort()
    m2 = dsp.LevelMeter(threaded=True)
    m2.start(16000, 1)
    m2.push(np.zeros(100, dtype=np.float32))
    m2.abort()
    assert not [t for t in threading.enumerate() if t.name.startswith("level-meter")]


def _wespeaker(torch):
    """pyannote 4.0's WeSpeakerResNet34 on CUDA, randomly initialised, with random batch-norm
    statistics (so no batch norm is the identity)."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    pytest.importorskip("pyannote.audio")
    from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34

    torch.manual_seed(0)
    model = WeSpeakerResNet34()
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
    return model.eval().cuda()


def _batch(torch, n: int = 4, speakers: int = 3, frames: int = 100):
    gen = torch.Generator().manual_seed(1)
    w = (torch.randn(n, 1, 160000, generator=gen) * 0.1).cuda()
    weights = (torch.rand(n, speakers, frames, generator=gen) < 0.5).float()
    weights[1, 2] = 0.0  # an inactive speaker
    weights[2] = 0.0  # a chunk where nobody speaks
    return w, weights.cuda()


def test_half_trunk_without_autocast_is_the_wespeaker_forward_bit_for_bit():
    import pytest

    torch = pytest.importorskip("torch")
    model = _wespeaker(torch)
    from audioanalizer.pipeline.stages.diarization import _half_trunk

    w, weights = _batch(torch)
    with torch.inference_mode():
        want = model(w, weights=weights)
        got = _half_trunk(torch, model, w, weights, half=False)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want)


def test_half_trunk_in_fp16_is_close_and_an_inactive_speaker_is_exact():
    import pytest

    torch = pytest.importorskip("torch")
    model = _wespeaker(torch)
    from audioanalizer.pipeline.stages.diarization import _half_trunk

    w, weights = _batch(torch)
    with torch.inference_mode():
        want = model(w, weights=weights)
        got = _half_trunk(torch, model, w, weights)
    assert got.dtype == torch.float32 and torch.isfinite(got).all()
    cos = torch.nn.functional.cosine_similarity(got.flatten(0, 1), want.flatten(0, 1), dim=-1)
    assert float(cos.min()) > 0.999
    # a speaker without frames pools zeros whatever the trunk gives: the embedding layer's bias, exactly
    assert torch.equal(got[1, 2], want[1, 2]) and torch.equal(got[2], want[2])
    assert torch.equal(want[2, 0], model.resnet.seg_1.bias)


def test_pyannote_embeddings_in_fp16_rerun_a_non_finite_batch_in_fp32(monkeypatch):
    """With the pipeline's _aa_half on CUDA the batches go through _half_trunk; a batch it returns with a
    non-finite value is read from the model in fp32 instead (here: the fake model, so the result equals
    pyannote's loop), the others are kept as _half_trunk gave them."""
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from audioanalizer.pipeline.stages import diarization as D

    calls = []

    def fake_half(torch_, model, w, weights, half=True):
        calls.append(len(calls))
        e = model(w, weights=weights)
        return torch_.full_like(e, float("inf")) if len(calls) == 2 else e

    monkeypatch.setattr(D, "_half_trunk", fake_half)
    rng = np.random.default_rng(2)
    C, F, S, N = 75, 20, 3, 64
    data = (rng.random((C, F, S)) < 0.4).astype(np.float32)
    audio = rng.integers(-8, 8, size=(C, N)).astype(np.float32)
    Pipe, Segs = _fake_pyannote(torch, data, audio, F, S)
    CudaPipe, _ = _fake_pyannote(torch, data, audio, F, S, device="cuda")
    want = _pyannote_get_embeddings_reference(Pipe(), None, Segs(), True)
    pipe = CudaPipe()
    pipe._aa_half = True
    got = D._embeddings_per_chunk(pipe, None, Segs(), True)
    assert calls == [0, 1, 2]  # three batches through _half_trunk, the second read again in fp32
    assert np.array_equal(got, want)
    pipe._aa_half = False
    calls.clear()
    assert np.array_equal(D._embeddings_per_chunk(pipe, None, Segs(), True), want) and calls == []


def _shared_pipe(torch, model, seconds: float, chunks: int, seed: int = 3):
    """A pipeline, file and segmentation as _embeddings_shared reads them: chunks of 10 s each second."""
    rng = np.random.default_rng(seed)
    data = (rng.random((chunks, 589, 3)) < 0.5).astype(np.float32)
    data[2, :, 1] = 0.0
    data[4, :9] = np.nan

    class Window:
        start, step, duration = 0.0, 1.0, 10.0

    class Segs:
        def __init__(self):
            self.data, self.sliding_window = data, Window()

        def __iter__(self):
            raise AssertionError("a chunk was cut")

    class Emb:
        min_num_samples, sample_rate = 2000, 16000
        device = next(model.parameters()).device
        model_ = model

    class Pipe:
        training, embedding_batch_size, _embedding = False, 4, Emb()
        _aa_half, _aa_share = False, True

    wav = torch.from_numpy((0.1 * rng.standard_normal((1, int(seconds * 16000)))).astype(np.float32))
    return Pipe(), {"waveform": wav, "sample_rate": 16000}, Segs()


def _shared_by_hand(torch, model, file, segs, mean: int):
    """Each chunk alone: its features with 1.6 s of context, the mean of the `mean` frames around each taken
    from it, through the trunk, its 125 frames pooled."""
    import torch.nn.functional as F

    wav = file["waveform"][0]
    real = 1 + (len(wav) - 400) // 160
    need = (len(segs.data) - 1) * 100 + 998
    wav = F.pad(wav, (0, max(0, (need - 1) * 160 + 400 - len(wav))))
    fbank = model._fbank(wav[None].cuda() * (1 << 15))
    out = []
    data = np.nan_to_num(segs.data)
    single = data * (data.sum(2, keepdims=True) < 2)
    r = model.resnet
    for k, (masks, clean) in enumerate(zip(data, single, strict=True)):
        a = max(0, 100 * k - 160) // 8 * 8
        b = min(need, 100 * k + 998 + 160)
        rows = []
        for f in range(a, b):
            lo = min(max(0, f - mean // 2), max(0, real - mean))
            rows.append(fbank[f] - fbank[lo: min(lo + mean, real)].mean(0))
        x = torch.stack(rows)
        y = F.relu(r.bn1(r.conv1(x.T[None, None])))
        y = r.layer4(r.layer3(r.layer2(r.layer1(y))))
        first = int(np.floor((100 * k - a) / 8 + 0.5))
        w = np.stack([c if c.sum() > 8 else m for m, c in zip(masks.T, clean.T, strict=True)])
        out.append(r.seg_1(r.pool(y[..., first: first + 125], weights=torch.from_numpy(w)[None].float().cuda())))
    return torch.cat(out)


def test_shared_embeddings_are_each_chunks_own_frames_pooled(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    model = _wespeaker(torch)
    from audioanalizer.pipeline.stages import diarization as D

    assert D._fbank_is_known(model)
    # a last chunk past the end; 5 s of mean and less audio than 10 s around the middle
    pipe, file, segs = _shared_pipe(torch, model, 17.3, 9)
    with torch.inference_mode():
        want = _shared_by_hand(torch, model, file, segs, D._SHARE_MEAN).cpu().numpy()
    for group in (64, 3):
        monkeypatch.setattr(D, "_SHARE_CHUNKS", group)
        got = D._embeddings_per_chunk(pipe, file, segs, True)
        assert got.shape == want.shape == (9, 3, 256)
        assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()
    pipe._aa_half = True
    half = D._embeddings_per_chunk(pipe, file, segs, True)
    cos = (half * want).sum(-1) / np.linalg.norm(half, axis=-1) / np.linalg.norm(want, axis=-1)
    assert cos.min() > 0.999
    # an overflow in fp16: again in fp32
    with torch.no_grad():
        model.resnet.conv1.weight.mul_(1e4)
        model.resnet.bn1.weight.mul_(1e-4)
        model.resnet.bn1.running_mean.mul_(1e4)
    again = D._embeddings_per_chunk(pipe, file, segs, True)
    assert np.isfinite(again).all() and again.shape == want.shape


def test_embeddings_are_shared_only_where_the_chunks_lie_on_the_features(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from audioanalizer.pipeline.stages import diarization as D

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    assert not D._fbank_is_known(Model())
    pipe, file, segs = _shared_pipe(torch, Model(), 20.0, 9)
    args = (segs, segs.data, 1, False)
    wav = file["waveform"]
    for other in (None, {}, {**file, "sample_rate": 8000}, {**file, "channel": 0}, {**file, "waveform": wav[0]},
                  {**file, "waveform": wav.expand(2, -1)}):
        assert D._embeddings_shared(pipe, other, *args) is None
    segs.sliding_window.step = 0.9995  # not on the 10 ms
    assert D._embeddings_shared(pipe, file, *args) is None
    segs.sliding_window.step = 1.0
    pipe.embedding_batch_size = 9
    assert D._embeddings_shared(pipe, file, *args) is None


def _recon_case(rng, n_chunks, n_local, n_clusters, step=1.0):
    """Segmentations of zeros and ones, clusters with -2 and two local speakers in one, and a count."""
    from pyannote import core

    n_frames = 589
    data = (rng.random((n_chunks, n_frames, n_local)) < 0.4).astype(np.float32)
    quiet = rng.random((n_chunks, n_local)) < 0.2
    data[np.broadcast_to(quiet[:, None], data.shape)] = 0.0
    chunks = core.SlidingWindow(start=0.0, duration=10.0, step=step)
    segs = core.SlidingWindowFeature(data, chunks)
    clusters = rng.integers(0, n_clusters, (n_chunks, n_local)).astype(np.int8)
    clusters[rng.random((n_chunks, n_local)) < 0.25] = -2
    clusters[0] = np.arange(n_local) % n_clusters  # every cluster number is there
    clusters[-1, 0] = n_clusters - 1
    frames = core.SlidingWindow(start=0.0, duration=0.0619375, step=0.016875)
    total = frames.closest_frame(10.0 + (n_chunks - 1) * step + 0.5 * frames.duration) + 1
    count = core.SlidingWindowFeature(rng.integers(0, 4, (total, 1)).astype(np.int8), frames)
    return segs, clusters, count


def test_pyannotes_reconstruction_over_arrays_is_its_own():
    import copy

    import pytest

    pytest.importorskip("torch")
    speaker = pytest.importorskip("pyannote.audio.pipelines.speaker_diarization")
    from audioanalizer.pipeline.stages import diarization as D

    SD = speaker.SpeakerDiarization

    class Pipe:
        reconstruct, to_diarization, to_annotation = SD.reconstruct, staticmethod(SD.to_diarization), staticmethod(SD.to_annotation)

    plain, fast = Pipe(), Pipe()
    from pyannote.audio.pipelines import clustering

    real = clustering.linkage
    if D._arrays_sources(fast) != D._ARRAYS_SOURCES:
        assert D._install_arrays(fast) is False  # another pyannote: its own code
        pytest.skip("another pyannote.audio")
    assert D._install_arrays(fast) is True
    rng = np.random.default_rng(5)
    for n_chunks, n_local, n_clusters in ((1, 3, 2), (2, 3, 3), (40, 3, 4), (97, 4, 9), (60, 3, 1)):
        segs, clusters, count = _recon_case(rng, n_chunks, n_local, n_clusters)
        want = plain.reconstruct(copy.deepcopy(segs), clusters, copy.deepcopy(count))
        given = copy.deepcopy(count)
        got = fast.reconstruct(copy.deepcopy(segs), clusters, given)
        assert got.data.dtype == want.data.dtype and np.array_equal(got.data, want.data)
        a, b = got.sliding_window, want.sliding_window
        assert (a.start, a.step, a.duration) == (b.start, b.step, b.duration)
        for off in (0.0, 0.3):
            a = plain.to_annotation(want, min_duration_on=0.0, min_duration_off=off)
            b = fast.to_annotation(got, min_duration_on=0.0, min_duration_off=off)
            assert list(a.itertracks(yield_label=True)) == list(b.itertracks(yield_label=True))
        # the second time with the same count (the exclusive diarization, which nothing reads): empty
        given.data = np.minimum(given.data, 1).astype(np.int8)
        assert not list(fast.to_annotation(fast.reconstruct(segs, clusters, given)).itertracks())
        # values between zero and one: pyannote's own
        soft = copy.deepcopy(segs)
        soft.data = soft.data * 0.7
        other = copy.deepcopy(count)
        assert np.array_equal(fast.reconstruct(copy.deepcopy(soft), clusters, other).data,
                              plain.reconstruct(copy.deepcopy(soft), clusters, copy.deepcopy(count)).data)
    assert clustering.linkage._aa_real is getattr(real, "_aa_real", real)


def test_the_linkage_s_distances_on_several_threads_are_pdist_s():
    import pytest

    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    from scipy.spatial.distance import pdist

    from audioanalizer.pipeline.stages import diarization as D

    rng = np.random.default_rng(2)
    for n in (2, 63, 64, 65, 700):
        x = rng.standard_normal((n, 256)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        assert np.array_equal(D._distances(x), pdist(x))
    fast = D._linkage(hierarchy.linkage)
    assert np.array_equal(fast(x, method="centroid", metric="euclidean"),
                          hierarchy.linkage(x, method="centroid", metric="euclidean"))
    small = x[:20]
    assert np.array_equal(fast(small, method="centroid"), hierarchy.linkage(small, method="centroid"))


def test_pyannotes_own_reconstruction_stays_where_its_source_is_another():
    from audioanalizer.pipeline.stages import diarization as D

    class Pipe:
        pass

    pipe = Pipe()
    assert D._install_arrays(pipe) is False
    assert not vars(pipe)


def _tiny_pyannet(torch):
    import pytest

    pytest.importorskip("pyannote.audio")
    from pyannote.audio.models.segmentation import PyanNet

    torch.manual_seed(0)
    net = PyanNet(lstm={"num_layers": 4, "bidirectional": True, "monolithic": True, "hidden_size": 128})
    net.classifier = torch.nn.Linear(128, 7)  # what its task would build
    net.activation = torch.nn.LogSoftmax(dim=-1)
    return net.eval()


def test_the_segmentation_s_lstm_in_fp16_is_the_model_but_for_rounding(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    net = _tiny_pyannet(torch)
    from audioanalizer.pipeline.stages import diarization as D

    class Seg:
        model = net

    class Pipe:
        _segmentation, segmentation_batch_size = Seg(), 32

    plain = type(net).forward
    pipe = Pipe()
    if not D._install_half_lstm(pipe):
        pytest.skip("another pyannote.audio")
    assert (pipe._aa_seg_half, pipe._aa_seg_batch) == (False, 32)
    x = 0.1 * torch.randn(5, 1, 160000, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        want = plain(net, x)
        assert torch.equal(net(x), want)  # off
        pipe._aa_seg_half = True
        assert torch.equal(net(x), want)  # on, but not on CUDA
        if not torch.cuda.is_available():
            pytest.skip("CUDA")
        net.cuda()
        want = plain(net, x.cuda())
        monkeypatch.setattr(D, "_SINCNET_BATCH", 2)  # the SincNet's batches of two, two and one
        got = net(x.cuda())
        assert got.dtype == want.dtype and (got - want).abs().max() < 0.02
        # an overflow in fp16: the LSTM again in fp32
        lstm, calls = net.lstm.forward, []

        def overflow(y, *a):
            calls.append(torch.is_autocast_enabled("cuda"))
            out, hn = lstm(y, *a)
            return (out * float("inf") if calls[-1] else out), hn

        net.lstm.forward = overflow
        assert (net(x.cuda()) - want).abs().max() < 1e-3
        assert calls == [True, False]


def test_another_segmentation_model_is_left_alone():
    from audioanalizer.pipeline.stages import diarization as D

    class Net:
        def forward(self, x):
            return x

    class Seg:
        model = Net()

    class Pipe:
        _segmentation, segmentation_batch_size = Seg(), 32

    pipe = Pipe()
    assert D._install_half_lstm(pipe) is False
    assert not vars(pipe) and not vars(Seg.model)
    assert D._install_half_lstm(object()) is False
