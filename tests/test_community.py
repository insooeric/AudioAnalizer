"""audioanalizer.community: speaker-diarization-community-1 without pyannote.audio, against pyannote's own where it is installed."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from audioanalizer import community as C
from audioanalizer.config import Config, default_models_dir
from audioanalizer.pipeline.stages import diarization as D

FRAMES = C.Window(0.0, C.FRAME / C.SAMPLE_RATE, C.FRAME_STEP / C.SAMPLE_RATE)
CHUNKS = C.Window(0.0, C.DURATION, C.STEP)


def _grid(n_chunks: int) -> tuple[np.ndarray, int]:
    at = FRAMES.closest_frame(CHUNKS.starts(n_chunks) + 0.5 * FRAMES.duration)
    total = int(FRAMES.closest_frame(np.float64(C.DURATION + (n_chunks - 1) * C.STEP + 0.5 * FRAMES.duration))) + 1
    return at, total


def _active(n_chunks: int, seed: int = 0) -> np.ndarray:
    """Chunks' local speakers in runs of frames, at most two at once."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_chunks, 589, 3), dtype=np.float32)
    for c in range(n_chunks):
        for s in range(3):
            for _ in range(int(rng.integers(0, 4))):
                a = int(rng.integers(0, 589))
                out[c, a: a + int(rng.integers(5, 200)), s] = 1
        out[c][out[c].sum(1) > 2] = 0
    return out


# ---------------------------------------------------------------------- without torch


def test_the_frames_are_the_segmentation_network_s():
    size = 1
    for kernel, stride in reversed([(251, 10), (3, 3), (5, 1), (3, 3), (5, 1), (3, 3)]):
        size = kernel + (size - 1) * stride
    assert (size, 10 * 3 * 3 * 3) == (C.FRAME, C.FRAME_STEP)
    n = 160000
    for kernel, stride in [(251, 10), (3, 3), (5, 1), (3, 3), (5, 1), (3, 3)]:
        n = 1 + (n - kernel) // stride
    assert n == 589


def test_the_speakers_of_a_frame_are_the_mean_of_the_chunks_that_see_it():
    active = _active(13, 1)
    at, total = _grid(len(active))
    got = C.speaker_count(active, at, total)
    sums, seen = np.zeros(total), np.zeros(total)
    for c, a in enumerate(at):
        for f in range(589):
            sums[a + f] += active[c, f].sum()
            seen[a + f] += 1
    want = np.rint((sums / np.maximum(seen, 1e-12)).astype(np.float32))
    assert got.dtype == np.uint8 and np.array_equal(got, want)


def test_the_turns_are_the_most_active_clusters_of_each_frame():
    active = _active(9, 2)
    at, total = _grid(len(active))
    count = C.speaker_count(active, at, total)
    rng = np.random.default_rng(3)
    clusters = np.stack([rng.permutation(4)[:3] for _ in range(len(active))]).astype(np.int8)
    clusters[active.sum(1) == 0] = -2
    found = C.turns(active, clusters, count.astype(np.int8), at, FRAMES)
    sums = np.zeros((total, 4))
    for c, a in enumerate(at):
        for k in range(4):
            for f in range(589):
                sums[a + f, k] += max([active[c, f, s] for s in range(3) if clusters[c, s] == k], default=0)
    on = np.zeros((total, 4), dtype=bool)
    for f in range(total):
        for k in np.argsort(-sums[f].astype(np.float32))[: int(count[f])]:
            on[f, k] = True
    middle = [f * FRAMES.step + 0.5 * FRAMES.duration for f in range(total)]
    grid = np.zeros_like(on)
    for start, end, k in found:
        grid[[start - 1e-9 <= m < end - 1e-9 for m in middle], k] = True
    last = on.copy()
    last[-1] = grid[-1]  # a run to the last frame ends at its middle
    assert np.array_equal(grid, last)
    runs = np.diff(np.concatenate([np.zeros((1, 4), dtype=int), on[:-1].astype(int)]), axis=0)
    assert len(found) == int((runs == 1).sum())  # one that starts at the last frame has no length


def test_more_speakers_at_once_than_clusters_are_turns_too():
    active = np.zeros((1, 589, 3), dtype=np.float32)
    active[0, 100:200, :2] = 1
    at, total = _grid(1)
    count = C.speaker_count(active, at, total)
    assert count[at[0] + 150] == 2
    found = C.turns(active, np.array([[0, -2, -2]], dtype=np.int8), count, at, FRAMES)
    assert sorted(k for _, _, k in found) == [0, 1]  # the second has no one's frames: pyannote pads the clusters


def test_the_tracks_come_in_pyannote_s_order_and_with_its_names():
    found = [(1.0, 2.0, 10), (1.0, 2.0, 2), (0.5, 3.0, 0), (1.0, 1.5, 30)]
    got = [(t.start, t.end, track, name) for t, track, name in C.Turns(found).itertracks(yield_label=True)]
    # labels sorted as strings: 0, 10, 2, 30; tracks: A.., the 31st AE, between A and B
    assert got == [(0.5, 3.0, "A", "SPEAKER_00"), (1.0, 1.5, "AE", "SPEAKER_03"), (1.0, 2.0, "C", "SPEAKER_02"),
                   (1.0, 2.0, "K", "SPEAKER_01")]
    assert list(C.Turns([]).itertracks(yield_label=True)) == []


def test_a_crop_past_the_end_is_silence():
    torch = pytest.importorskip("torch")
    wav = torch.arange(1.0, 101.0)[None]
    got, rate = C.Audio().crop({"waveform": wav, "sample_rate": 10}, SimpleNamespace(start=9.0, end=12.0))
    assert rate == 10 and got.shape == (1, 30) and got[0, :10].tolist() == list(range(91, 101)) and not got[0, 10:].any()


def test_each_chunk_s_speakers_go_to_different_clusters():
    scores = np.array([[[0.9, 0.8, 0.1], [0.85, 0.2, 0.1], [0.0, 0.0, 0.0]]])
    assert C._assign(scores).tolist() == [[1, 0, 2]]
    assert C._assign(scores[:, :, :1]).tolist() == [[0, -2, -2]]


class _NoPlda:
    """Embeddings as VBx's features (a space of 8, all of its variance between speakers)."""

    phi = np.full(8, 10.0)

    def __call__(self, x):
        return x * 20


def _voices(n_chunks: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.linalg.qr(rng.normal(size=(8, 8)))[0][:4]
    who = np.stack([rng.permutation(4)[:3] for _ in range(n_chunks)])
    emb = centers[who] + 0.05 * rng.normal(size=(n_chunks, 3, 8))
    active = np.zeros((n_chunks, 589, 3), dtype=np.float32)
    for s in range(3):
        active[:, s * 190: s * 190 + 180, s] = 1
    return emb.astype(np.float32), active, who


def test_the_voices_are_found_again():
    emb, active, who = _voices(40)
    got = C.cluster(emb, active, _NoPlda())
    match = {(int(w), int(g)) for w, g in zip(who.ravel(), got.ravel(), strict=True)}
    assert len(match) == 4 and len({g for _, g in match}) == 4


def test_one_voice_to_train_on_is_one_cluster():
    emb, active, _ = _voices(2)
    active[:, :, 1:] = 0
    active[1] = 0
    got = C.cluster(emb, active, _NoPlda())
    assert got.shape == (2, 3) and not got.any()


def test_a_number_of_speakers_that_vbx_does_not_find_is_made():
    pytest.importorskip("sklearn")
    emb, active, _ = _voices(40)
    for kw, want in (({"num_clusters": 2, "min_clusters": 2, "max_clusters": 2}, 2), ({"max_clusters": 3}, 3), ({"min_clusters": 6}, 6)):
        assert len(np.unique(C.cluster(emb, active, _NoPlda(), **kw))) == want
    plain = C.cluster(emb, active, _NoPlda())
    same = C.cluster(emb, active, _NoPlda(), num_clusters=4, min_clusters=4, max_clusters=4)
    assert np.array_equal(plain, same)


def test_vbx_s_fb_is_the_setting_s(monkeypatch):
    emb, active, _ = _voices(40)
    seen = []
    real = C.vbx

    def spy(x, phi, gamma, fa, fb, **kw):
        seen.append((fa, fb))
        return real(x, phi, gamma, fa, fb, **kw)

    monkeypatch.setattr(C, "vbx", spy)
    C.cluster(emb, active, _NoPlda())
    C.cluster(emb, active, _NoPlda(), fb=0.6)
    assert seen == [(C._FA, C._FB), (C._FA, 0.6)]
    assert Config().diarization.vbx_fb == C._FB
    with pytest.raises(ValueError):
        Config().diarization.model_validate({"vbx_fb": 0})


def test_fine_tuned_files_take_the_place_of_community_1_s(tmp_path):
    config = SimpleNamespace(models_dir=tmp_path)
    files = {"embedding/pytorch_model.bin": b"e0", "plda/xvec_transform.npz": b"x0", "plda/plda.npz": b"p0",
             "segmentation/pytorch_model.bin": b"s0"}
    cfg = Config().diarization
    assert C._tuned(config, cfg, files) == (files, [])  # none named
    (tmp_path / "ft").mkdir()
    (tmp_path / "ft" / "emb.bin").write_bytes(b"e1")
    (tmp_path / "ft" / "plda").mkdir()
    (tmp_path / "ft" / "plda" / "xvec_transform.npz").write_bytes(b"x1")
    (tmp_path / "ft" / "plda" / "plda.npz").write_bytes(b"p1")
    got, missing = C._tuned(config, cfg.model_copy(update={"embedding_weights": "ft/emb.bin", "plda_dir": "ft/plda"}), files)
    assert missing == [] and got["embedding/pytorch_model.bin"] == b"e1" and got["plda/plda.npz"] == b"p1"
    assert got["segmentation/pytorch_model.bin"] == b"s0"
    (tmp_path / "ft" / "plda" / "plda.npz").unlink()  # half a PLDA: community-1's whole one stays
    got, missing = C._tuned(config, cfg.model_copy(update={"embedding_weights": "ft/no.bin", "plda_dir": "ft/plda"}), files)
    assert len(missing) == 2 and got == files


def test_another_model_revision_or_setting_is_left_to_pyannote(tmp_path, monkeypatch):
    config = SimpleNamespace(models_dir=tmp_path)
    cfg = Config().diarization
    assert C.load(config, cfg) is None  # no cache
    folder = tmp_path / "hub" / "models--pyannote--speaker-diarization-community-1"
    snap = folder / "snapshots" / "abc"
    for name in C.FILES:
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_bytes(name.encode())
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("abc")
    import hashlib

    import yaml

    (snap / "config.yaml").write_text(yaml.safe_dump({"dependencies": {"pyannote.audio": "4.0.0"}, **C.CONFIG}))
    assert C.snapshot(tmp_path / "hub") == snap
    assert C._files(snap) is None  # other weights
    monkeypatch.setattr(C, "FILES", {n: hashlib.sha256(n.encode()).hexdigest() for n in C.FILES})
    assert set(C._files(snap)) == set(C.FILES)
    made = []
    monkeypatch.setattr(C, "Pipeline", lambda files: made.append(files) or "pipeline")
    assert C.load(config, cfg) == "pipeline" and len(made) == 1
    assert C.load(config, cfg.model_copy(update={"model": "pyannote/speaker-diarization-3.1"})) is None
    assert C.load(config, cfg.model_copy(update={"embedding_per_chunk": False})) is None
    monkeypatch.setattr(C, "Pipeline", lambda files: (_ for _ in ()).throw(RuntimeError("other names")))
    assert C.load(config, cfg) is None
    other = {**C.CONFIG, "params": {"clustering": {"threshold": 0.7, "Fa": 0.07, "Fb": 0.8}, "segmentation": {"min_duration_off": 0.0}}}
    for text in (yaml.safe_dump(other), yaml.safe_dump({**C.CONFIG, "preprocessors": {}}), "- a list", "a: [", ""):
        (snap / "config.yaml").write_text(text)
        assert C._files(snap) is None


def test_the_checkpoint_s_classes_are_not_run():
    class Evil:
        def __reduce__(self):
            return (print, ("ran",))

    import io

    raw = pickle.dumps({"a": [1, 2], "b": Evil()})
    got = C._TensorsOnly(io.BytesIO(raw)).load()
    assert got["a"] == [1, 2] and isinstance(got["b"], C._Stub)


def test_own_code_is_used_where_it_loads_and_pyannote_s_where_not(monkeypatch):
    """_load_pyannote_pipeline's choice, and the name the output gives."""
    pytest.importorskip("torch")

    class Own(C.Pipeline):
        def __init__(self):  # no weights
            self.moved = []

        def to(self, device):
            self.moved.append(str(device))
            return self

    cfg = Config()
    own = Own()
    monkeypatch.setattr(C, "load", lambda config, c: own)
    monkeypatch.setattr(D, "_load_package", lambda config, c: pytest.fail("pyannote's package was loaded"))
    got, used = D._load_pyannote_pipeline(cfg, cfg.diarization, "cpu", [])
    assert got is own and used == "cpu" and own.moved == ["cpu"]
    assert D._backend_of(own)[0] == "audioanalizer.community"
    package = SimpleNamespace(to=lambda device: None)
    monkeypatch.setattr(C, "load", lambda config, c: None)
    monkeypatch.setattr(D, "_load_package", lambda config, c: package)
    assert D._load_pyannote_pipeline(cfg, cfg.diarization, "cpu", [])[0] is package
    cfg.diarization.own_code = False
    monkeypatch.setattr(C, "load", lambda config, c: pytest.fail("not asked for"))
    assert D._load_pyannote_pipeline(cfg, cfg.diarization, "cpu", [])[0] is package


# ---------------------------------------------------------------------- with torch


def test_the_fbank_is_kaldi_s():
    torch = pytest.importorskip("torch")
    kaldi = pytest.importorskip("torchaudio.compliance.kaldi")
    x = torch.randn(1, 16000 * 3, generator=torch.Generator().manual_seed(0)) * 3000

    def theirs(w):
        return kaldi.fbank(w, num_mel_bins=80, frame_length=25.0, frame_shift=10.0, round_to_power_of_two=True, snip_edges=True,
                           dither=0.0, sample_frequency=16000, window_type="hamming", use_energy=False)

    assert torch.equal(C.fbank(x), theirs(x))
    two = torch.stack([x, x.flip(-1)])
    assert torch.equal(torch.vmap(C.fbank)(two), torch.vmap(theirs)(two))
    with pytest.raises(ValueError):
        C.fbank(x[:, :399])
    assert len(C.fbank(x[:, :400])) == 1


def _pyannote():
    pytest.importorskip("torch")
    pytest.importorskip("pyannote.audio")


def test_the_networks_are_pyannote_s():
    _pyannote()
    import torch
    from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34
    from pyannote.audio.models.segmentation import PyanNet

    nets = C._networks()
    torch.manual_seed(0)
    theirs = PyanNet(sincnet={"stride": 10}, lstm={"hidden_size": 128, "num_layers": 4, "bidirectional": True, "monolithic": True},
                     linear={"hidden_size": 128, "num_layers": 2})
    theirs.classifier = torch.nn.Linear(128, 7)
    theirs.activation = torch.nn.LogSoftmax(dim=-1)
    theirs.eval()
    ours = nets.PyanNet().eval()
    ours.load_state_dict(theirs.state_dict(), strict=True)
    x = torch.randn(2, 1, 160000) * 0.1
    with torch.inference_mode():
        a, b = theirs(x), ours(x)
    assert a.shape == (2, 589, 7) and torch.equal(a, b)

    theirs = WeSpeakerResNet34(sample_rate=16000, num_channels=1, num_mel_bins=80, frame_length=25.0, frame_shift=10.0, dither=0.0,
                               window_type="hamming", use_energy=False).eval()
    ours = nets.Embedder().eval()
    ours.load_state_dict({k: v for k, v in theirs.state_dict().items() if not k.startswith("resnet.seg_2")}, strict=True)
    x = torch.randn(2, 1, 48000) * 0.1
    w = (torch.rand(2, 3, 150) > 0.4).float()
    with torch.inference_mode():
        a, b = theirs(x, weights=w), ours(x, w)
    assert a.shape == (2, 3, 256) and torch.equal(a, b)


def _real():
    """The real weights' files, or a skip."""
    pytest.importorskip("torch")
    path = C.snapshot(default_models_dir() / "hub")
    files = C._files(path) if path is not None else None
    if files is None:
        pytest.skip("speaker-diarization-community-1 is not in the models folder")
    return files


def test_the_real_weights_load_and_the_run_is_whole():
    files = _real()
    import torch

    p = C.Pipeline(files)
    rng = np.random.default_rng(0)
    audio = torch.from_numpy((0.05 * rng.normal(size=16000 * 23 + 5000)).astype(np.float32))[None]
    active = p.segmentations(audio)  # 14 windows inside, and the last one past the end
    assert active.shape == (15, 589, 3) and set(np.unique(active)) <= {0.0, 1.0}
    assert p.segmentations(audio[:, :16000 * 23]).shape == (14, 589, 3)
    assert p.segmentations(audio[:, :16000 * 4]).shape == (1, 589, 3)
    assert list(p({"waveform": torch.zeros(1, 16000 * 12), "sample_rate": 16000}).itertracks()) == []
    with pytest.raises(ValueError):
        p({"waveform": audio, "sample_rate": 8000})
    with pytest.raises(ValueError):
        p({"waveform": audio, "sample_rate": 16000}, min_speakers=3, max_speakers=2)
    p._ready.join()
    assert p.plda.phi.shape == (128,) and (np.diff(p.plda.phi) <= 0).all()


def test_the_plda_is_pyannote_s():
    files = _real()
    _pyannote()
    from pyannote.audio.core.plda import PLDA

    path = C.snapshot(default_models_dir() / "hub") / "plda"
    theirs = PLDA(path / "xvec_transform.npz", path / "plda.npz")
    ours = C.Plda(files["plda/xvec_transform.npz"], files["plda/plda.npz"])
    x = np.random.default_rng(0).normal(size=(20, 256)).astype(np.float32)
    assert np.array_equal(theirs(x), ours(x)) and np.array_equal(theirs.phi, ours.phi)


def test_vbx_is_pyannote_s():
    _pyannote()
    from pyannote.audio.utils.vbx import cluster_vbx
    from scipy.special import softmax

    rng = np.random.default_rng(0)
    who = rng.integers(0, 5, 60)
    x = rng.normal(size=(5, 16))[who] * 4 + rng.normal(size=(60, 16))
    phi = np.sort(rng.uniform(0.5, 20, 16))[::-1]
    _, first = np.unique(who, return_inverse=True)
    gamma, pi = cluster_vbx(first, x, phi, Fa=0.07, Fb=0.8, maxIters=20)
    start = np.zeros((60, 5))
    start[range(60), first] = 1.0
    g, p = C.vbx(x, phi, softmax(start * 7.0, axis=1), 0.07, 0.8)
    assert np.array_equal(gamma, g) and np.array_equal(pi, p)
