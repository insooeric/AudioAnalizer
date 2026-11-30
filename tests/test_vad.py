import contextlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.stages.vad import Vad, energy_vad
from tests.synth import SR, A, B, SynthTurn, render, two_speaker_conversation

TOL = 0.15


def _ctx(audio, backend="energy", sr=SR):
    cfg = Config.model_free()
    cfg.vad.backend = backend
    ctx = Context(config=cfg, input_path=Path("x.mp3"))
    ctx.audio = audio
    ctx.sample_rate = sr
    return ctx


def _spans(regions):
    return [(r.start_sec, r.end_sec) for r in regions]


def _assert_regions(got, expected):
    assert len(got) == len(expected), got
    for (ea, eb), (ga, gb) in zip(expected, got):
        assert abs(ea - ga) <= TOL, (ea, ga)
        assert abs(eb - gb) <= TOL, (eb, gb)


def _expected_regions(turns):
    """Union of turn intervals (adjacent/overlapping turns merge into one region)."""
    spans = sorted((t.start_sec, t.end_sec) for t in turns)
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def test_energy_vad_finds_all_turns():
    audio, turns, _ = two_speaker_conversation()
    ctx = _ctx(audio)
    Vad()(ctx)

    expected = _expected_regions(turns)
    got = [(r.start_sec, r.end_sec) for r in ctx.speech_regions]
    assert len(got) == len(expected), got
    for (ea, eb), (ga, gb) in zip(expected, got):
        assert abs(ea - ga) <= TOL, (ea, ga)
        assert abs(eb - gb) <= TOL, (eb, gb)
    assert ctx.pipeline_info.vad is not None
    assert ctx.pipeline_info.vad.name == "energy-vad"
    assert not [w for w in ctx.warnings if w.code == "STAGE_STUB"]


def test_energy_vad_regions_are_ordered_and_within_file():
    audio, _, dur = two_speaker_conversation()
    regions = energy_vad(audio, SR, Config.model_free().vad)
    prev_end = -1.0
    for r in regions:
        assert 0.0 <= r.start_sec < r.end_sec <= dur
        assert r.start_sec >= prev_end
        prev_end = r.end_sec


def test_energy_vad_silence_gives_no_regions():
    rng = np.random.default_rng(0)
    audio = (1e-3 * rng.standard_normal(SR * 5)).astype(np.float32)
    ctx = _ctx(audio)
    Vad()(ctx)
    assert ctx.speech_regions == []
    assert any(w.code == "NO_SPEECH" for w in ctx.warnings)


def test_energy_vad_drops_too_short_bursts():
    cfg = Config.model_free().vad
    rng = np.random.default_rng(1)
    audio = (1e-3 * rng.standard_normal(SR * 4)).astype(np.float32)
    t = np.arange(int(0.1 * SR)) / SR
    burst = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)  # 100 ms < min_speech_ms
    audio[SR : SR + len(burst)] += burst
    t2 = np.arange(SR) / SR
    audio[2 * SR : 3 * SR] += 0.3 * np.sin(2 * np.pi * 440 * t2).astype(np.float32)  # 1 s
    regions = energy_vad(audio, SR, cfg)
    assert len(regions) == 1
    assert abs(regions[0].start_sec - 2.0) <= TOL
    assert abs(regions[0].end_sec - 3.0) <= TOL


# ---------------------------------------------------------------- energy VAD: noise floor

_NINE_SEC_OF_SPEECH = [SynthTurn(A, 8.0, 11.0), SynthTurn(B, 15.0, 18.0), SynthTurn(A, 22.0, 25.0)]


def test_energy_vad_digital_silence_does_not_turn_hiss_into_speech():
    """A muted intro (exact zeros) must not drag the threshold below the -60 dBFS hiss."""
    audio, _ = render(_NINE_SEC_OF_SPEECH, 30.0)
    audio[: 5 * SR] = 0.0
    regions = energy_vad(audio, SR, Config.model_free().vad)
    _assert_regions(_spans(regions), [(8.0, 11.0), (15.0, 18.0), (22.0, 25.0)])


def test_energy_vad_finds_sparse_speech():
    """6 s of speech in 120 s: the 90th percentile is still hiss, the speech is found."""
    audio, _ = render([SynthTurn(A, 50.0, 53.0), SynthTurn(B, 90.0, 93.0)], 120.0)
    regions = energy_vad(audio, SR, Config.model_free().vad)
    _assert_regions(_spans(regions), [(50.0, 53.0), (90.0, 93.0)])


def test_energy_vad_noise_gated_recording_keeps_quiet_speaker():
    """Exact zeros between utterances and no audible noise: every audible stretch is
    foreground, including a speaker 16 dB quieter than the other."""
    turns = [SynthTurn(A, 2.0, 8.0), SynthTurn(B, 10.0, 14.0, gain_scale=0.15),
             SynthTurn(A, 16.0, 22.0)]
    audio, _ = render(turns, 25.0, noise_db=-200.0)
    audio[np.abs(audio) < 1e-6] = 0.0
    regions = energy_vad(audio, SR, Config.model_free().vad)
    _assert_regions(_spans(regions), [(2.0, 8.0), (10.0, 14.0), (16.0, 22.0)])


def test_energy_vad_digital_silence_and_steady_hiss_give_no_regions():
    rng = np.random.default_rng(2)
    zeros = np.zeros(SR * 10, dtype=np.float32)
    assert energy_vad(zeros, SR, Config.model_free().vad) == []
    zeros[3 * SR : 5 * SR] = (1e-3 * rng.standard_normal(2 * SR)).astype(np.float32)
    assert energy_vad(zeros, SR, Config.model_free().vad) == []  # hiss burst in a muted file


# ---------------------------------------------------------------- silero backend (faked)


def _install_fake_silero(monkeypatch, *, load=None, stamps=None, error=None):
    """Fake `silero_vad` + `torch`; get_speech_timestamps converts like the real one
    (return_seconds rounds to `time_resolution` decimals). Returns the call log."""
    calls: dict = {"loads": 0}
    state = {"inference_mode": False}

    @contextlib.contextmanager
    def inference_mode():
        state["inference_mode"] = True
        try:
            yield
        finally:
            state["inference_mode"] = False

    def load_silero_vad():
        calls["loads"] += 1
        return load() if load is not None else object()

    def get_speech_timestamps(wav, model, *, sampling_rate, return_seconds=False,
                              time_resolution=1, **kwargs):
        if error is not None:
            raise error
        calls.update(sampling_rate=sampling_rate, n_samples=len(wav),
                     return_seconds=return_seconds)
        calls.setdefault("lengths", []).append(len(wav))
        calls.setdefault("in_inference_mode", []).append(state["inference_mode"])
        found = stamps(wav) if callable(stamps) else stamps
        if return_seconds:
            return [{k: round(v / sampling_rate, time_resolution) for k, v in s.items()}
                    for s in found]
        return [dict(s) for s in found]

    silero = types.ModuleType("silero_vad")
    silero.load_silero_vad = load_silero_vad
    silero.get_speech_timestamps = get_speech_timestamps
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: a
    torch.inference_mode = inference_mode
    torch.Tensor = type("Tensor", (), {})  # scipy's array-API check looks it up
    monkeypatch.setitem(sys.modules, "silero_vad", silero)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return calls


def test_silero_boundaries_keep_sample_precision(monkeypatch):
    # 19984 / 16000 = 1.249 s: the seconds output would round it to 1.2 s
    calls = _install_fake_silero(monkeypatch, stamps=[{"start": 19984, "end": 40000}])
    ctx = _ctx(np.zeros(3 * SR, dtype=np.float32), backend="silero")
    vad = Vad()
    vad(ctx)
    assert calls["return_seconds"] is False
    assert _spans(ctx.speech_regions) == [(pytest.approx(1.249, abs=1e-9), 2.5)]
    assert ctx.pipeline_info.vad.name == "silero-vad"
    vad(ctx)
    assert calls["loads"] == 1  # the model is loaded once per stage instance


def test_silero_other_rates_are_resampled_to_16k(monkeypatch):
    calls = _install_fake_silero(monkeypatch, stamps=[{"start": 8000, "end": 24000}])
    sr = 22050
    ctx = _ctx(np.zeros(3 * sr, dtype=np.float32), backend="silero", sr=sr)
    Vad()(ctx)
    assert calls["sampling_rate"] == 16000
    assert calls["n_samples"] == 3 * 16000
    assert _spans(ctx.speech_regions) == [(0.5, 1.5)]


@pytest.mark.parametrize(
    "error",
    [OSError("weights file unreadable"), RuntimeError("corrupt TorchScript archive"),
     ValueError("The provided filename silero_vad.jit does not exist")],
)
def test_silero_load_failure_falls_back_to_energy(monkeypatch, error):
    def load():
        raise error

    _install_fake_silero(monkeypatch, load=load, stamps=[])
    audio, turns, _ = two_speaker_conversation()
    ctx = _ctx(audio, backend="silero")
    Vad()(ctx)
    assert ctx.pipeline_info.vad.name == "energy-vad"
    assert [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]
    assert len(ctx.speech_regions) == len(_expected_regions(turns))


def test_silero_missing_package_falls_back_to_energy(monkeypatch):
    monkeypatch.setitem(sys.modules, "silero_vad", None)  # import raises ImportError
    audio, _, _ = two_speaker_conversation()
    ctx = _ctx(audio, backend="silero")
    Vad()(ctx)
    assert ctx.pipeline_info.vad.name == "energy-vad"
    assert [w for w in ctx.warnings if w.code == "BACKEND_FALLBACK"]


def _stateful_silero(audio_len):
    """Like Silero after loud speech: on the whole file it hears only the loud voice
    (0-2 s); run on a stretch of its own, it also hears the quiet one (6-8 s)."""
    loud = {"start": 0, "end": 2 * SR}
    quiet = {"start": 6 * SR, "end": 8 * SR}

    def stamps(wav):
        if len(wav) == audio_len:
            return [loud]
        offset = audio_len - len(wav)  # the stretch runs from `offset` to the end
        return [{"start": quiet["start"] - offset, "end": quiet["end"] - offset}]

    return stamps


def test_silero_second_pass_finds_a_quiet_voice_after_a_loud_one(monkeypatch):
    audio = np.zeros(10 * SR, dtype=np.float32)
    calls = _install_fake_silero(monkeypatch, stamps=_stateful_silero(len(audio)))
    ctx = _ctx(audio, backend="silero")
    ctx.config.vad.rescan_gap_sec = 2.0
    Vad()(ctx)
    assert _spans(ctx.speech_regions) == [(0.0, 2.0), (6.0, 8.0)]
    assert calls["lengths"] == [10 * SR, 8 * SR]  # the whole file, then the 2-10 s gap
    assert calls["in_inference_mode"] == [True, True]  # both passes, no autograd bookkeeping


def test_silero_second_pass_skips_short_gaps_and_is_off_at_zero(monkeypatch):
    audio = np.zeros(10 * SR, dtype=np.float32)
    calls = _install_fake_silero(monkeypatch, stamps=_stateful_silero(len(audio)))
    ctx = _ctx(audio, backend="silero")
    ctx.config.vad.rescan_gap_sec = 8.5  # longer than the only gap (8 s)
    Vad()(ctx)
    assert _spans(ctx.speech_regions) == [(0.0, 2.0)]
    assert calls["lengths"] == [10 * SR]
    ctx.config.vad.rescan_gap_sec = 0.0
    calls["lengths"].clear()
    Vad()(ctx)
    assert calls["lengths"] == [10 * SR]


def test_silero_inference_errors_are_not_swallowed(monkeypatch):
    _install_fake_silero(monkeypatch, stamps=[], error=RuntimeError("bad input tensor"))
    ctx = _ctx(np.zeros(SR, dtype=np.float32), backend="silero")
    with pytest.raises(RuntimeError, match="bad input tensor"):
        Vad()(ctx)


# ------------------------------------------- silero: probabilities from one call per stretch


class _OneCallModel:
    """A Silero stand-in with audio_forward: one probability per 512-sample window."""

    def __init__(self):
        self.calls = []

    def audio_forward(self, wav, sr):
        self.calls.append((len(wav), sr))
        window = 512 if sr == 16000 else 256
        return np.full((1, -(-len(wav) // window)), 0.25)


def _install_fake_one_call(monkeypatch, model, stamps):
    """_install_fake_silero plus silero-vad 6.2's get_speech_timestamps_from_probs (and
    torch.zeros for the warm-up); the fake get_speech_timestamps logs to "lengths"."""
    calls = _install_fake_silero(monkeypatch, load=lambda: model, stamps=[])
    sys.modules["torch"].zeros = lambda n: np.zeros(n, dtype=np.float32)

    def from_probs(probs, *, audio_length_samples, sampling_rate, **kwargs):
        calls.setdefault("from_probs", []).append((len(probs), audio_length_samples, sampling_rate))
        found = stamps(np.zeros(audio_length_samples)) if callable(stamps) else stamps
        return [dict(s) for s in found]

    sys.modules["silero_vad"].get_speech_timestamps_from_probs = from_probs
    return calls


def test_silero_probabilities_come_from_one_call_per_stretch_after_a_warm_up(monkeypatch):
    audio = np.zeros(10 * SR, dtype=np.float32)
    model = _OneCallModel()
    calls = _install_fake_one_call(monkeypatch, model, _stateful_silero(len(audio)))
    ctx = _ctx(audio, backend="silero")
    ctx.config.vad.rescan_gap_sec = 2.0
    vad = Vad()
    vad(ctx)
    assert _spans(ctx.speech_regions) == [(0.0, 2.0), (6.0, 8.0)]
    # two tiny warm-up calls, then the whole file and the 2-10 s gap, one call each
    assert model.calls == [(1024, SR), (1024, SR), (10 * SR, SR), (8 * SR, SR)]
    assert calls["from_probs"] == [(313, 10 * SR, SR), (250, 8 * SR, SR)]
    assert "lengths" not in calls  # get_speech_timestamps' loop not used
    vad(ctx)
    assert model.calls[4:] == [(10 * SR, SR), (8 * SR, SR)]  # warmed once per model and rate


def test_silero_without_from_probs_or_audio_forward_keeps_the_loop(monkeypatch):
    model = _OneCallModel()
    calls = _install_fake_silero(monkeypatch, load=lambda: model, stamps=[{"start": 0, "end": SR}])
    ctx = _ctx(np.zeros(3 * SR, dtype=np.float32), backend="silero")
    ctx.config.vad.rescan_gap_sec = 0.0
    Vad()(ctx)  # silero-vad without get_speech_timestamps_from_probs
    assert model.calls == [] and calls["lengths"] == [3 * SR]
    assert _spans(ctx.speech_regions) == [(0.0, 1.0)]


@pytest.mark.parametrize("rate", [16000, 8000])
def test_real_silero_one_call_gives_the_loop_s_probabilities_and_spans(rate):
    torch = pytest.importorskip("torch")
    silero_vad = pytest.importorskip("silero_vad")
    if not hasattr(silero_vad, "get_speech_timestamps_from_probs"):
        pytest.skip("silero-vad without get_speech_timestamps_from_probs")
    from scipy.signal import resample_poly

    from audioanalizer.pipeline.stages import vad as V

    audio, _, _ = two_speaker_conversation()
    rng = np.random.default_rng(3)
    audio = np.concatenate([audio, 0.003 * rng.standard_normal(3 * SR)]).astype(np.float32)
    if rate != SR:
        audio = resample_poly(audio, rate, SR).astype(np.float32)
    wav = torch.from_numpy(audio[: len(audio) - 77])  # a last window that is padded
    model = silero_vad.load_silero_vad()
    window = 512 if rate == 16000 else 256
    options = {"threshold": 0.5, "sampling_rate": rate, "min_speech_duration_ms": 250,
               "min_silence_duration_ms": 100, "speech_pad_ms": 30, "return_seconds": False}
    with torch.inference_mode():
        model.reset_states()
        loop = []
        for start in range(0, len(wav), window):
            chunk = wav[start:start + window]
            if len(chunk) < window:
                chunk = torch.nn.functional.pad(chunk, (0, int(window - len(chunk))))
            loop.append(model(chunk, rate).item())
        one = V._one_call_probs(model, wav, rate)
        if rate == 16000:  # many windows at once (audioanalizer._silero_batch)
            assert len(one) == len(loop) and np.abs(np.subtract(one, loop)).max() < 2e-5
        else:
            assert one == loop  # bit for bit
        lib = [(s["start"], s["end"]) for s in silero_vad.get_speech_timestamps(wav, model, **options)]
        assert V._silero_spans(wav, model, options) == lib
        assert V._one_call_probs(model, wav[:0], rate) == []


# ------------------------------------------------------------ silero, batched


def _real_silero():
    torch = pytest.importorskip("torch")
    silero_vad = pytest.importorskip("silero_vad")
    if not hasattr(torch, "ops"):
        pytest.skip("a stand-in torch")
    return torch, silero_vad, silero_vad.load_silero_vad()


def _speech_and_hiss():
    audio, _, _ = two_speaker_conversation()
    rng = np.random.default_rng(5)
    return np.concatenate([audio, 0.003 * rng.standard_normal(3 * SR)]).astype(np.float32)


_SAME = 2e-5  # the largest difference of a probability the batched form may make here


def test_batched_silero_gives_audio_forward_s_probabilities():
    torch, _, model = _real_silero()
    from audioanalizer._silero_batch import batched

    fast = batched(model)
    assert fast is not None
    wav = torch.from_numpy(_speech_and_hiss())
    with torch.inference_mode():
        for a, b in [(0, len(wav)), (0, 512), (100, 613), (3000, 4023), (7, len(wav) - 77),
                     (SR, 9 * SR + 1)]:
            x = wav[a:b]
            got, want = fast.probs(x), model.audio_forward(x, 16000).squeeze(0)
            assert got.shape == want.shape and (got - want).abs().max() < _SAME, (a, b)
        x = wav[: 3 * SR]
        assert (fast.probs(x, block=7) - fast.probs(x)).abs().max() < _SAME  # blocks of any size
        assert fast.probs(wav[:0]).shape == (0,)


def test_batched_silero_s_front_is_the_network_s_convolutions():
    """Each layer's matrix product is the strided, padded convolution it stands for."""
    torch, _, model = _real_silero()
    from audioanalizer import _silero_batch as SB

    fast = SB.batched(model)
    assert fast is not None
    rng = np.random.default_rng(1)
    frames = torch.from_numpy((0.1 * rng.standard_normal((9, 576))).astype(np.float32))
    net = dict(model._model.named_parameters()) | dict(model._model.named_buffers())
    with torch.inference_mode():
        x = torch.nn.functional.pad(frames, (0, 64), mode="reflect")
        ft = torch.nn.functional.conv1d(x[:, None], net["stft.forward_basis_buffer"], stride=128)
        y = torch.sqrt(ft[:, :129] ** 2 + ft[:, 129:] ** 2)
        for i, s in enumerate((1, 2, 2, 1)):
            y = torch.relu(torch.nn.functional.conv1d(
                y, net[f"encoder.{i}.reparam_conv.weight"], net[f"encoder.{i}.reparam_conv.bias"],
                stride=s, padding=1))
        assert y.shape == (9, 128, 1)
        got = fast._front(frames)
        assert (got - y[:, :, 0]).abs().max() < 1e-4 * y.abs().max()


@pytest.mark.parametrize("threads", ["1", "2", "3", "4"])
def test_batched_silero_gives_the_same_values_on_any_number_of_worker_threads(threads, monkeypatch):
    torch, _, model = _real_silero()
    from audioanalizer import _silero_batch as SB
    from audioanalizer import dsp

    fast = SB.batched(model)
    assert fast is not None
    monkeypatch.setenv(dsp.CPU_THREADS_ENV, threads)
    assert SB._pool()[1] == int(threads)
    wav = torch.from_numpy(_speech_and_hiss())
    with torch.inference_mode():
        want = model.audio_forward(wav, 16000).squeeze(0)
    # blocks split into slices of MIN_ROWS windows or more (200: up to 3 slices), several
    # blocks queued one ahead, a block shorter than a slice, and outside inference mode (the
    # workers enter it themselves, so the LSTM takes their tensors)
    for block in (SB.BLOCK, 200, 130, 7):
        assert (fast.probs(wav, block=block) - want).abs().max() < _SAME, block
    assert not torch.is_inference_mode_enabled()


def test_vad_takes_the_batched_silero_and_finds_the_same_regions(monkeypatch):
    _, _, model = _real_silero()
    from audioanalizer import _silero_batch as SB
    from audioanalizer.pipeline.stages import vad as V

    audio = _speech_and_hiss()
    cfg = Config().vad
    cfg.rescan_gap_sec = 2.0
    assert SB.batched(model) is not None  # its one check (2 s of its own signal) runs here
    used = []
    real = SB.SileroBatch.probs

    def probs(self, wav, block=SB.BLOCK):
        used.append(len(wav))
        return real(self, wav, block)

    monkeypatch.setattr(SB.SileroBatch, "probs", probs)
    fast = V.silero_regions(audio, SR, cfg, model)
    assert used and used[0] == len(audio)  # the whole file, then the stretches left out
    monkeypatch.setattr(SB, "batched", lambda m: None)
    assert _spans(fast) == _spans(V.silero_regions(audio, SR, cfg, model))


def test_a_network_other_than_silero_6_s_keeps_the_model_s_own_call():
    _real_silero()
    from audioanalizer import _silero_batch as SB

    class Other:
        _model = None

        def audio_forward(self, x, sr):
            raise AssertionError("not called for the check")

    assert SB.batched(Other()) is None


def test_a_batched_form_whose_values_differ_is_not_used(monkeypatch):
    _, silero_vad, _ = _real_silero()
    from audioanalizer import _silero_batch as SB

    real = SB.SileroBatch.probs
    monkeypatch.setattr(SB.SileroBatch, "probs",
                        lambda self, wav, block=SB.BLOCK: real(self, wav, block) + 2 * SB.CLOSE)
    assert SB.batched(silero_vad.load_silero_vad()) is None  # a model not checked yet
