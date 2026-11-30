from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, Turn
from audioanalizer.pipeline.stages import audio_events as A
from audioanalizer.pipeline.stages.interaction import InteractionStage
from audioanalizer.schema import output as S

SR = 16000


class _FakeTagger:
    """Scores a clip by the marker values written into its samples: a sample of 0.5 is
    laughter, 0.25 applause; a class scores 0.9 when its marker is in the clip, else 0.05.
    On "cuda" as far as window_scores can tell (it leaves windows out on the GPU only)."""

    device = "cuda"

    def __init__(self):
        self.labels = ["Speech", "Laughter", "Giggle", "Applause"]
        self.clip_lengths = []

    def probabilities(self, clips, sample_rate):
        assert sample_rate == SR
        out = []
        for c in clips:
            self.clip_lengths.append(len(c))
            laugh = bool(np.any(np.isclose(c, 0.5)))
            clap = bool(np.any(np.isclose(c, 0.25)))
            out.append([0.9, 0.9 if laugh else 0.05, 0.05, 0.9 if clap else 0.05])
        return np.array(out)


def _ctx(seconds, marks=(), diar=(), backend="ast"):
    cfg = Config.model_free()
    cfg.audio_events.backend = backend
    ctx = Context(config=cfg, input_path=Path("x.mp3"))
    audio = np.zeros(SR * seconds, dtype=np.float32)
    for value, s, e in marks:
        audio[round(s * SR):round(e * SR)] = value
    ctx.audio = audio
    ctx.diar_segments = [DiarSegment(s, e, spk) for spk, s, e in diar]
    ctx.language = S.LanguageInfo(primary="en", primary_confidence=1.0,
                                  code_switching_detected=False, distribution={"en": 1.0})
    return ctx


def _stage(tagger):
    stage = A.AudioEventsStage()
    stage._tagger = tagger
    stage._key = ("MIT/ast-finetuned-audioset-10-10-0.4593", "cpu")
    return stage


def test_release_late_lets_the_loaded_models_go():
    stage = _stage(object())
    stage._laughter, stage._laughter_device = object(), "cuda"
    stage.release_late()
    assert (stage._tagger, stage._key, stage._laughter, stage._laughter_device) == (None, None, None, None)


def test_grid_covers_the_file_with_windows_one_hop_apart():
    assert A.grid(60.0, 10.24, 2.0) == (30, 5, 26)
    assert A.grid(61.0, 10.0, 2.0) == (31, 5, 27)  # the last cell is a part cell
    assert A.grid(3.0, 10.24, 2.0) == (2, 5, 1)  # shorter than a window: one window


def test_a_cell_takes_the_lowest_score_of_the_windows_around_it():
    # 3 cells a window; window 2 (cells 2-4) is the only one without the sound
    w = np.array([[0.9], [0.8], [0.1], [0.7]])
    cells = A.cell_scores(w, 6, 3)
    assert cells[:, 0].tolist() == pytest.approx([0.9, 0.8, 0.1, 0.1, 0.1, 0.7])


def test_events_are_runs_of_cells_over_the_threshold():
    scores = np.array([0.1, 0.5, 0.6, 0.1, 0.1, 0.4, 0.2])
    assert A.events_from_cells(scores, 0.3, 2.0, 13.0, 0.0) == [
        (2.0, 6.0, pytest.approx(0.6)), (10.0, 12.0, pytest.approx(0.4))]
    # joined across one cell of gap; the last cell ends with the file
    assert A.events_from_cells(scores, 0.3, 2.0, 13.0, 2.0)[-1][1] == 12.0
    assert A.events_from_cells(np.array([0.1, 0.9]), 0.3, 2.0, 3.0, 0.0) == [(2.0, 3.0, pytest.approx(0.9))]
    assert len(A.events_from_cells(scores, 0.3, 2.0, 13.0, 4.0)) == 1


def test_speakers_active_and_the_turn_an_event_falls_in():
    diar = [DiarSegment(0, 10, "A"), DiarSegment(9, 12, "B"), DiarSegment(11.5, 11.6, "A")]
    assert A.speakers_active(9.0, 12.0, diar) == ["B", "A"]
    assert A.speakers_active(20.0, 22.0, diar) == []
    turns = [Turn("A", 0, 10), Turn("B", 13, 20)]
    assert A.turn_speaker(5.0, turns, 2.0) == "A"
    assert A.turn_speaker(11.5, turns, 2.0) == "A"  # right after A's turn
    assert A.turn_speaker(12.5, turns, 2.0) is None
    assert A.turn_speaker(14.0, turns, 2.0) == "B"


def test_type_columns_map_audioset_names_and_report_unknown_ones():
    names, cols, unknown = A.type_columns(
        ["Speech", "Laughter", "Giggle"], {"laughter": ["Laughter", "Giggle"], "music": ["Music"]})
    assert names == ["laughter"] and cols == [[1, 2]] and unknown == {"Music"}


def test_a_laugh_is_placed_to_about_one_hop_and_counted_in_the_turn_it_falls_in():
    # 60 s, A speaks 0-30 s, B 31-60 s; a laugh at 20.5-21.5 s (inside A's turn) and
    # applause at 58-59 s (the last cells have fewer windows around them: placed less tightly)
    diar = [("A", 0.0, 30.0), ("B", 31.0, 60.0)]
    ctx = _ctx(60, marks=[(0.5, 20.5, 21.5), (0.25, 58.0, 59.0)], diar=diar)
    InteractionStage()(ctx)
    tagger = _FakeTagger()
    _stage(tagger)(ctx)
    ev = ctx.audio_events
    assert ev is not None and ev.window_sec == 10.24 and ev.hop_sec == 2.0
    laughs = [e for e in ev.events if e.type == "laughter"]
    assert [(e.start_sec, e.end_sec) for e in laughs] == [(20.0, 22.0)]
    assert laughs[0].confidence == pytest.approx(0.9)
    assert laughs[0].speakers_active == ["A"] and laughs[0].turn_speaker_id == "A"
    claps = [e for e in ev.events if e.type == "applause"]
    assert [(e.start_sec, e.end_sec) for e in claps] == [(56.0, 60.0)]
    assert ev.count_by_type == {"laughter": 1, "applause": 1}  # music etc.: no class in the fake
    assert ev.total_sec_by_type["laughter"] == pytest.approx(2.0)
    assert ctx.interaction_by_speaker["A"].events_in_turns["laughter"] == 1
    assert ctx.interaction_by_speaker["B"].events_in_turns == {
        n: int(n == "applause") for n in ev.count_by_type}
    assert ctx.pipeline_info.audio_events.model == "MIT/ast-finetuned-audioset-10-10-0.4593"
    assert len(tagger.clip_lengths) == 26  # 0, 2, ... 50 s: the last one reaches the end
    assert (max(tagger.clip_lengths), min(tagger.clip_lengths)) == (round(10.24 * SR), 10 * SR)
    codes = {w.code for w in ctx.warnings}
    assert "AUDIO_EVENTS_UNKNOWN_CLASS" in codes  # the fake has no Music, Cough ...


def test_no_turns_no_counts_per_speaker():
    ctx = _ctx(12, marks=[(0.5, 3.0, 4.0)], diar=[("A", 0.0, 12.0)])
    _stage(_FakeTagger())(ctx)
    assert ctx.audio_events.count_by_type["laughter"] == 1
    assert ctx.audio_events.events[0].turn_speaker_id is None


@pytest.mark.parametrize("backend", ["none", "ast"])
def test_off_or_without_the_model_the_section_is_null(monkeypatch, backend):
    def missing(*_a, **_k):
        raise OSError("not cached")

    monkeypatch.setattr(A.AstTagger, "load", classmethod(lambda cls, *a, **k: missing()))
    ctx = _ctx(5, backend=backend)
    A.AudioEventsStage()(ctx)
    assert ctx.audio_events is None
    assert ("BACKEND_FALLBACK" in {w.code for w in ctx.warnings}) == (backend == "ast")


def test_hop_longer_than_the_window_is_rejected():
    with pytest.raises(ValueError, match="hop_sec"):
        Config.model_validate({"audio_events": {"window_sec": 2.0, "hop_sec": 3.0}})


class _FakeLaughter:
    """A laughter detector whose probability is 0.9 wherever the audio holds the laughter
    marker (0.5) and 0.02 elsewhere, one value per window centre."""

    device = "cpu"

    def __init__(self, step=0.186):
        self.step = step
        self.calls = []

    def probabilities(self, audio, sample_rate, stride, speech_ref_db=None):
        self.calls.append(stride)
        times = np.arange(0.51, len(audio) / sample_rate, self.step)
        probs = np.array([0.9 if np.any(np.isclose(audio[max(0, round((t - 0.1) * sample_rate)):
                                                         round((t + 0.1) * sample_rate)], 0.5))
                          else 0.02 for t in times])
        return probs, times


def test_the_laughter_detector_finds_what_ast_misses_and_both_join():
    # a chuckle at 20.5-21.5 s that AST does not score (its fake sees no marker in the clips
    # here: AST is off for laughter), and AST's applause; then both models on one laugh
    diar = [("A", 0.0, 30.0), ("B", 31.0, 60.0)]
    ctx = _ctx(60, marks=[(0.5, 20.5, 21.5), (0.25, 58.0, 59.0)], diar=diar)
    ctx.config.audio_events.laughter_backend = "jrgillick"
    InteractionStage()(ctx)
    stage = _stage(_FakeTagger())
    fake = _FakeLaughter()
    stage._laughter, stage._laughter_device = fake, ctx.device
    stage(ctx)
    ev = ctx.audio_events
    laughs = [e for e in ev.events if e.type == "laughter"]
    # AST's laugh (20-22 s) and the detector's (about 20.3-21.7 s, smoothed) are one event
    assert len(laughs) == 1
    assert 19.0 < laughs[0].start_sec <= 20.0 and laughs[0].end_sec >= 21.5
    assert laughs[0].turn_speaker_id == "A"
    assert fake.calls == [8]  # laughter_stride
    assert ctx.pipeline_info.laughter.name == "jrgillick-laughter"
    assert ev.count_by_type["laughter"] == 1 and ev.count_by_type["applause"] == 1


def test_laughter_alone_when_ast_cannot_load(monkeypatch):
    monkeypatch.setattr(A.AstTagger, "load", classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(OSError("x"))))
    ctx = _ctx(30, marks=[(0.5, 10.0, 11.0)], diar=[("A", 0.0, 30.0)])
    ctx.config.audio_events.laughter_backend = "jrgillick"
    stage = A.AudioEventsStage()
    stage._laughter, stage._laughter_device = _FakeLaughter(), ctx.device
    stage(ctx)
    ev = ctx.audio_events
    assert ev.count_by_type == {"laughter": 1}
    (laugh,) = ev.events
    assert 9.5 < laugh.start_sec < 10.5 and 10.5 < laugh.end_sec < 11.5
    assert ctx.pipeline_info.audio_events is None
    assert "BACKEND_FALLBACK" in {w.code for w in ctx.warnings}


def test_join_spans_merges_overlaps_and_short_gaps():
    spans = [(5.0, 6.0, 0.4), (0.0, 2.0, 0.9), (1.5, 3.0, 0.5), (8.5, 9.0, 0.6)]
    assert A.join_spans(spans, 2.0) == [(0.0, 6.0, 0.9), (8.5, 9.0, 0.6)]  # 3.0 -> 5.0: 2 s
    assert A.join_spans(spans, 0.0) == [(0.0, 3.0, 0.9), (5.0, 6.0, 0.4), (8.5, 9.0, 0.6)]


class _FakeTaggerMany(_FakeTagger):
    """_FakeTagger with probabilities_many (the real tagger overlaps its batches)."""

    def __init__(self):
        super().__init__()
        self.many_calls = 0

    def probabilities_many(self, batches, sample_rate):
        self.many_calls += 1
        for clips in batches:
            yield self.probabilities(clips, sample_rate)


def test_batches_go_through_probabilities_many_when_the_tagger_has_it():
    marks, diar = [(0.5, 20.0, 21.0), (0.25, 40.0, 43.0)], [("SPK_00", 0.0, 60.0)]
    plain, many = _FakeTagger(), _FakeTaggerMany()
    ctx_plain, ctx_many = _ctx(60, marks, diar), _ctx(60, marks, diar)
    _stage(plain)(ctx_plain)
    _stage(many)(ctx_many)
    assert many.many_calls == 2  # the windows k % 5 == 0 and the last batch, then the rest
    assert many.clip_lengths == plain.clip_lengths
    assert ctx_many.audio_events == ctx_plain.audio_events
    assert ctx_plain.audio_events.events  # the marks were found


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_probabilities_many_gives_each_batch_s_probabilities_bit_for_bit(device):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    cfg = transformers.ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                 intermediate_size=64, num_labels=5)
    torch.manual_seed(0)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = transformers.ASTForAudioClassification(cfg).to(device, dtype).eval()
    tagger = A.AstTagger(transformers.ASTFeatureExtractor(), model, device)
    rng = np.random.default_rng(0)
    batches = [[(0.1 * rng.standard_normal(SR * s)).astype(np.float32) for s in sizes]
               for sizes in ((10, 4, 10), (7,), (10, 10))]
    one = [tagger.probabilities(b, SR) for b in batches]
    many = list(tagger.probabilities_many(batches, SR))
    assert len(many) == len(one)
    for a, b in zip(one, many, strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert list(tagger.probabilities_many([], SR)) == []


class _BatchLog(_FakeTaggerMany):
    """_FakeTaggerMany keeping each batch's windows (from where its clips start)."""

    def __init__(self, audio, hop_sec, many=True, device="cuda"):
        super().__init__()
        self.audio, self.hop = audio, round(hop_sec * SR)
        self.batches = []
        self.device = device
        if not many:
            self.probabilities_many = None

    def probabilities(self, clips, sample_rate):
        base = self.audio.ctypes.data
        self.batches.append([(c.ctypes.data - base) // self.audio.itemsize // self.hop
                             for c in clips])
        return super().probabilities(clips, sample_rate)


def _marks(seed):
    rng = np.random.default_rng(seed)
    seconds = int(rng.integers(90, 420))
    marks = []
    for _ in range(int(rng.integers(0, 6))):
        s = float(rng.uniform(0, seconds - 1))
        marks.append((float(rng.choice([0.5, 0.25])), s, min(seconds, s + float(rng.uniform(0.2, 9)))))
    return seconds, marks


@pytest.mark.parametrize("many", [True, False])
@pytest.mark.parametrize("seed", range(8))
def test_pruned_windows_give_the_events_of_every_window(monkeypatch, seed, many):
    seconds, marks = _marks(seed)
    diar = [("SPK_00", 0.0, float(seconds))]
    ctx_all, ctx = _ctx(seconds, marks, diar), _ctx(seconds, marks, diar)
    every, pruned = _BatchLog(ctx_all.audio, 2.0, many), _BatchLog(ctx.audio, 2.0, many)
    _stage(pruned)(ctx)
    monkeypatch.setattr(A, "_PRUNE_MIN_BATCHES", 10 ** 9)
    _stage(every)(ctx_all)
    assert ctx.audio_events == ctx_all.audio_events
    n = A.grid(seconds, 10.24, 2.0)[2]
    head = n // 8 * 8
    assert [len(b) for b in every.batches] == [8] * (n // 8) + ([n - head] if n > head else [])
    tail = every.batches[-1] if n > head else []
    scored = sorted(k for b in pruned.batches for k in b)
    assert len(scored) == len(set(scored)) and set(scored) <= set(range(n))
    assert len(pruned.batches) <= len(every.batches) and len(scored) <= n
    # every batch of batch_size but the one that is the last batch of every window's
    assert all(len(b) == 8 for b in pruned.batches if b != tail)
    assert (tail in pruned.batches) == bool(tail)
    if not marks:  # nothing over a threshold: the windows k % 5 == 0 and the last one only
        anchors = len(range(0, head, 5)) + (n - 1 < head)
        assert len(scored) == len(tail) + -(-anchors // 8) * 8 < n // 3


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_a_tagger_off_the_gpu_scores_every_window_in_the_batches_of_before(monkeypatch, device):
    seconds, marks = 300, [(0.5, 30.0, 31.0)]
    diar = [("SPK_00", 0.0, float(seconds))]
    ctx_all, ctx = _ctx(seconds, marks, diar), _ctx(seconds, marks, diar)
    every, tagger = _BatchLog(ctx_all.audio, 2.0), _BatchLog(ctx.audio, 2.0, device=device)
    _stage(tagger)(ctx)
    monkeypatch.setattr(A, "_PRUNE_MIN_BATCHES", 10 ** 9)
    _stage(every)(ctx_all)
    assert ctx.audio_events == ctx_all.audio_events
    if device == "cpu":
        assert tagger.batches == every.batches  # every window, in the same batches
    else:  # another CUDA device: pruned
        assert len(sorted(k for b in tagger.batches for k in b)) < A.grid(seconds, 10.24, 2.0)[2]


def test_pruning_scores_every_window_when_every_cell_is_live(monkeypatch):
    seconds, marks = 200, [(0.5, 30.0, 31.0)]
    ctx_all, ctx = _ctx(seconds, marks), _ctx(seconds, marks)
    for c in (ctx, ctx_all):
        c.config.audio_events.thresholds = {"laughter": 0.04}  # the fake's 0.05 is over it
    every, pruned = _BatchLog(ctx_all.audio, 2.0), _BatchLog(ctx.audio, 2.0)
    _stage(pruned)(ctx)
    monkeypatch.setattr(A, "_PRUNE_MIN_BATCHES", 10 ** 9)
    _stage(every)(ctx_all)
    assert ctx.audio_events == ctx_all.audio_events
    assert ctx.audio_events.count_by_type["laughter"] == 1  # the whole file, one event
    scored = sorted(k for b in pruned.batches for k in b)
    assert scored == list(range(A.grid(seconds, 10.24, 2.0)[2]))
    assert len(pruned.batches) == len(every.batches)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_tagger_pruned_window_scores_are_those_of_every_window(monkeypatch, device):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    cfg = transformers.ASTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                 intermediate_size=64, num_labels=5)
    torch.manual_seed(0)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = transformers.ASTForAudioClassification(cfg).to(device, dtype).eval()
    tagger = A.AstTagger(transformers.ASTFeatureExtractor(), model, device)
    rng = np.random.default_rng(1)
    seconds = 121
    audio = (0.05 * rng.standard_normal(SR * seconds)).astype(np.float32)
    for s in rng.uniform(0, seconds - 5, 8):  # louder stretches: scores that change
        audio[round(s * SR):round((s + 4) * SR)] *= 8
    ev = Config.model_free().audio_events.model_copy(update={"batch_size": 4})
    columns = [[0], [1, 2], [4]]
    monkeypatch.setattr(A, "_PRUNE_MIN_BATCHES", 10 ** 9)
    full = A.window_scores(audio, SR, seconds, ev, tagger, columns, [0.5, 0.5, 0.5])
    monkeypatch.undo()
    n_cells, per_window, _ = A.grid(seconds, ev.window_sec, ev.hop_sec)
    a = A.cell_scores(full, n_cells, per_window)
    # live: type 0's three best cells, type 1's best, type 2 none (ties may add a few)
    thresholds = [float(np.sort(a[:, 0])[-3]), float(np.sort(a[:, 1])[-1]), 0.999]
    part = A.window_scores(audio, SR, seconds, ev, tagger, columns, thresholds)
    scored = np.isfinite(part[:, 0])
    assert np.isfinite(full).all() and (np.isfinite(part) == scored[:, None]).all()
    assert np.array_equal(part[scored], full[scored])  # bit for bit, in other batches
    if device == "cpu":  # not pruned off the GPU (A._prunes): every window, as before
        assert scored.all()
    else:
        assert scored.sum() < len(part)
    b = A.cell_scores(part, n_cells, per_window)
    for t, th in enumerate(thresholds):
        assert (A.events_from_cells(a[:, t], th, ev.hop_sec, seconds, ev.merge_gap_sec)
                == A.events_from_cells(b[:, t], th, ev.hop_sec, seconds, ev.merge_gap_sec))
