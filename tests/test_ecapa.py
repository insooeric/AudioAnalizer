"""audioanalizer.ecapa, the inference-only ECAPA-TDNN port.

The hyperparams parser, the label file reader and the cache lookup are pure Python and always
run (the real-model checks use the cached VoxLingua107 / CommonAccent snapshots and skip
when those are not cached). The model tests need torch and are skipped without it; numerical
parity with SpeechBrain is checked by scripts/check_ecapa_parity.py, not here.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

# Imported before any test fakes torch in sys.modules: ecapa binds torch at import.
from audioanalizer import ecapa
from audioanalizer.config import default_models_dir

VOX = "speechbrain/lang-id-voxlingua107-ecapa"
ACCENT = "Jzuluaga/accent-id-commonaccent_ecapa"
_HAS_TORCH = importlib.util.find_spec("torch") is not None

_SYNTH_YAML = """\
pretrained_path: synthetic/ecapa-test
n_mels: 20
emb_dim: 12
n_classes: 5
compute_features: !new:speechbrain.lobes.features.Fbank
  n_mels: !ref <n_mels>
mean_var_norm: !new:speechbrain.processing.features.InputNormalization
  norm_type: sentence
  std_norm: False
embedding_model: !new:speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN
  input_size: !ref <n_mels>
  activation: !name:torch.nn.LeakyReLU
  channels: [32, 32, 32, 32, 96]
  kernel_sizes: [5, 3, 3, 3, 1]
  dilations: [1, 2, 3, 4, 1]
  attention_channels: 8
  se_channels: 8
  lin_neurons: !ref <emb_dim>
HEAD
modules:
  compute_features: !ref <compute_features>
  mean_var_norm: !ref <mean_var_norm>
  embedding_model: !ref <embedding_model>
  classifier: !ref <classifier>
label_encoder: !new:speechbrain.dataio.encoder.CategoricalEncoder
pretrainer: !new:speechbrain.utils.parameter_transfer.Pretrainer
  loadables:
    embedding_model: !ref <embedding_model>
    classifier: !ref <classifier>
    label_encoder: !ref <label_encoder>
  paths:
    embedding_model: !ref <pretrained_path>/embedding_model.ckpt
    classifier: !ref <pretrained_path>/classifier.ckpt
    label_encoder: !ref <pretrained_path>/labels.txt
"""
_HEADS = {
    "xvector": """\
classifier: !new:speechbrain.lobes.models.Xvector.Classifier
  input_shape: [null, null, !ref <emb_dim>]
  activation: !name:torch.nn.LeakyReLU
  lin_blocks: 1
  lin_neurons: 10
  out_neurons: !ref <n_classes>""",
    "cosine": """\
classifier: !new:speechbrain.lobes.models.ECAPA_TDNN.Classifier
  input_size: !ref <emb_dim>
  out_neurons: !ref <n_classes>""",
}
_SYNTH_LABELS = "".join(f"'lab{i}' => {i}\n" for i in range(5)) + (
    "================\n'starting_index' => 0\n"
)


def _synth_yaml(head: str) -> str:
    return _SYNTH_YAML.replace("HEAD", _HEADS[head])


def _cached(repo: str) -> Path:
    try:
        return ecapa.resolve_snapshot(repo, default_models_dir())
    except OSError:
        pytest.skip(f"{repo} is not in the model cache")


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return x.astype(np.float32) / 32768.0, w.getframerate()


# ============================================================ hyperparams (no torch)


def test_voxlingua_hparams():
    hp = ecapa.load_hparams(_cached(VOX) / ecapa.HPARAMS_FILE)
    mods = ecapa.module_entries(hp)
    assert {k: m.target for k, m in mods.items()} == {
        "compute_features": "speechbrain.lobes.features.Fbank",
        "mean_var_norm": "speechbrain.processing.features.InputNormalization",
        "embedding_model": "speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN",
        "classifier": "speechbrain.lobes.models.Xvector.Classifier",
    }
    assert mods["compute_features"].kwargs == {
        "n_mels": 60, "left_frames": 0, "right_frames": 0, "deltas": False
    }
    assert mods["mean_var_norm"].kwargs == {"norm_type": "sentence", "std_norm": False}
    emb = mods["embedding_model"].kwargs
    assert emb["input_size"] == 60 and emb["lin_neurons"] == 256
    assert emb["channels"] == [1024, 1024, 1024, 1024, 3072]
    assert "activation" not in emb  # ReLU, the default
    head = mods["classifier"].kwargs
    assert head["out_neurons"] == 107  # !ref <out_n_neurons>
    assert head["input_shape"] == [None, None, 256]
    assert (head["activation"].kind, head["activation"].target) == ("name", "torch.nn.LeakyReLU")
    assert hp["modules"]["embedding_model"] is hp["embedding_model"]  # a ref is the entry
    assert hp["pretrainer"].kwargs["paths"]["classifier"] == f"{VOX}/classifier.ckpt"
    assert ecapa.checkpoint_files(hp) == {
        "embedding_model": "embedding_model.ckpt",
        "classifier": "classifier.ckpt",
        "label_encoder": "label_encoder.txt",
    }


def test_commonaccent_hparams():
    hp = ecapa.load_hparams(_cached(ACCENT) / ecapa.HPARAMS_FILE)
    mods = ecapa.module_entries(hp)
    assert mods["compute_features"].kwargs == {"n_mels": 80}
    emb = mods["embedding_model"].kwargs
    assert emb["input_size"] == 80 and emb["lin_neurons"] == 192
    assert (emb["activation"].kind, emb["activation"].target) == ("name", "torch.nn.LeakyReLU")
    assert mods["classifier"].target == "speechbrain.lobes.models.ECAPA_TDNN.Classifier"
    assert mods["classifier"].kwargs == {"input_size": 192, "out_neurons": 16}
    assert ecapa.checkpoint_files(hp)["label_encoder"] == "accent_encoder.txt"


@pytest.mark.parametrize("repo", [VOX, ACCENT])
def test_every_file_the_hparams_load_is_in_the_snapshot(repo):
    snap = _cached(repo)
    files = ecapa.checkpoint_files(ecapa.load_hparams(snap / ecapa.HPARAMS_FILE))
    assert set(files) == {"embedding_model", "classifier", "label_encoder"}
    for filename in files.values():
        assert (snap / filename).is_file(), filename


def test_refs_resolve_entries_items_text_and_arithmetic():
    hp = ecapa.parse_hparams(
        """\
early: !ref <late>
late: 3
sr: 16000
half: !ref <sr> // 2
root: some/repo
path: !ref <root>/model.ckpt
sizes: [3, 5]
second: !ref <sizes[1]>
feat: !new:speechbrain.lobes.features.Fbank
  n_mels: 40
  f_max: !ref <half>
feat_mels: !ref <feat[n_mels]>
same_feat: !ref <feat>
act: !name:torch.nn.LeakyReLU
  negative_slope: 0.2
bare: !name:torch.nn.ReLU
placeholder: !PLACEHOLDER
"""
    )
    assert hp["early"] == 3  # forward reference
    assert hp["half"] == 8000
    assert hp["path"] == "some/repo/model.ckpt"
    assert hp["second"] == 5
    assert hp["feat"].kind == "new" and hp["feat"].kwargs == {"n_mels": 40, "f_max": 8000}
    assert hp["feat_mels"] == 40
    assert hp["same_feat"] is hp["feat"]
    assert (hp["act"].target, hp["act"].kwargs) == ("torch.nn.LeakyReLU", {"negative_slope": 0.2})
    assert (hp["bare"].target, hp["bare"].args, hp["bare"].kwargs) == ("torch.nn.ReLU", [], {})
    assert hp["placeholder"].kind == "PLACEHOLDER"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("a: !ref <b>\n", "no such entry"),
        ("a: !ref <b>\nb: !ref <a>\n", "circular"),
        ("a: [1]\nb: !ref <a[3]>\n", "no '3'"),
        ("a: [unclosed\n", "unreadable"),
        ("- a\n- list\n", "not a mapping"),
        # Python tags are refused, never executed
        ("a: !!python/object/apply:os.system ['echo hi']\n", "unreadable"),
    ],
)
def test_bad_hparams_raise_load_error(text, match):
    with pytest.raises(ecapa.EcapaLoadError, match=match):
        ecapa.parse_hparams(text)
    assert issubclass(ecapa.EcapaLoadError, RuntimeError)  # the stages' fallback catches it


def test_module_entries_reject_what_is_not_ported():
    text = _synth_yaml("xvector").replace(
        "speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN", "speechbrain.lobes.models.Xvector.Xvector"
    )
    with pytest.raises(ecapa.EcapaLoadError, match="Xvector.Xvector is not ported"):
        ecapa.module_entries(ecapa.parse_hparams(text))
    with pytest.raises(ecapa.EcapaLoadError, match="no 'modules'"):
        ecapa.module_entries(ecapa.parse_hparams("a: 1\n"))
    text = _synth_yaml("xvector").replace(
        "  classifier: !ref <classifier>\nlabel_encoder:", "label_encoder:"
    )
    with pytest.raises(ecapa.EcapaLoadError, match="modules.classifier"):
        ecapa.module_entries(ecapa.parse_hparams(text))


def test_synthetic_hparams_without_a_pretrainer_use_default_file_names():
    hp = ecapa.parse_hparams(_synth_yaml("cosine"))
    assert ecapa.checkpoint_files(hp)["label_encoder"] == "labels.txt"
    del hp["pretrainer"]
    assert ecapa.checkpoint_files(hp) == {
        "embedding_model": "embedding_model.ckpt",
        "classifier": "classifier.ckpt",
        "label_encoder": "label_encoder.txt",
    }


# ================================================================ labels (no torch)


def test_real_label_files():
    snap = _cached(VOX)
    enc = ecapa.LabelEncoder.from_file(snap / "label_encoder.txt")
    assert len(enc) == 107
    assert enc.ind2lab[0] == "ab: Abkhazian" and enc.ind2lab[106] == "zh: Chinese"
    assert enc.lab2ind["ko: Korean"] == enc.labels.index("ko: Korean")
    assert enc.extras == {"starting_index": 0}
    acc = ecapa.LabelEncoder.from_file(_cached(ACCENT) / "accent_encoder.txt")
    assert acc.labels[:3] == ["england", "us", "canada"] and len(acc) == 16
    assert acc.decode_ndim([0, [1, 15]]) == ["england", ["us", "singapore"]]
    assert acc.decode_ndim(3) == "australia"


def test_label_parse_literals_and_decoding():
    enc = ecapa.LabelEncoder.parse(
        "('a', 1) => 1\n'b' => 0\n\n================\n'starting_index' => 0\n'unk_label' => '<unk>'\n"
    )
    assert enc.ind2lab == {1: ("a", 1), 0: "b"}
    assert enc.labels == ["b", ("a", 1)]
    assert enc.extras == {"starting_index": 0, "unk_label": "<unk>"}
    # decode_torch only needs .ndim and iteration: a numpy array stands in for a tensor
    assert enc.decode_torch(np.array([[0, 1], [1, 0]])) == [["b", ("a", 1)], [("a", 1), "b"]]


@pytest.mark.parametrize("text", ["'a' => x\n", "'a' 0\n", "a => 0\n", "'a' => 0\n====\n"])
def test_malformed_label_files_raise_load_error(text):
    with pytest.raises(ecapa.EcapaLoadError, match="line"):
        ecapa.LabelEncoder.parse(text)


def test_files_that_are_not_text_raise_load_error(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(ecapa.EcapaLoadError, match="not UTF-8"):
        ecapa.LabelEncoder.from_file(bad)
    with pytest.raises(ecapa.EcapaLoadError, match="not UTF-8"):
        ecapa.load_hparams(bad)
    with pytest.raises(FileNotFoundError):
        ecapa.load_hparams(tmp_path / "missing.yaml")


# ========================================================== snapshot lookup (no torch)

_COMMIT_A = "a" * 40
_COMMIT_B = "b" * 40


def _fake_repo(hub: Path, repo: str, commits: list[str], main: str | None = None) -> Path:
    repo_dir = hub / ("models--" + repo.replace("/", "--"))
    for commit in commits:
        snap = repo_dir / "snapshots" / commit
        snap.mkdir(parents=True)
        (snap / ecapa.HPARAMS_FILE).write_text("a: 1\n", encoding="utf-8")
    if main is not None:
        (repo_dir / "refs").mkdir(parents=True)
        (repo_dir / "refs" / "main").write_text(main, encoding="utf-8")
    return repo_dir


def test_snapshot_from_the_hf_cache(tmp_path, no_network):
    pytest.importorskip("huggingface_hub")
    repo_dir = _fake_repo(tmp_path / "hub", "org/model", [_COMMIT_A], main=_COMMIT_A)
    found = ecapa.resolve_snapshot("org/model", tmp_path, offline=True)
    assert found == repo_dir / "snapshots" / _COMMIT_A


def test_snapshot_without_huggingface_hub_follows_refs_main(tmp_path, monkeypatch, no_network):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import raises ImportError
    repo_dir = _fake_repo(tmp_path / "hub", "org/model", [_COMMIT_A, _COMMIT_B], main=_COMMIT_A)
    assert ecapa.resolve_snapshot("org/model", tmp_path) == repo_dir / "snapshots" / _COMMIT_A


def test_snapshot_without_refs_is_the_newest(tmp_path, monkeypatch, no_network):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    repo_dir = _fake_repo(tmp_path / "hub", "org/model", [_COMMIT_A, _COMMIT_B])
    old = repo_dir / "snapshots" / _COMMIT_B / ecapa.HPARAMS_FILE
    os.utime(old, (1_000_000_000, 1_000_000_000))
    assert ecapa.resolve_snapshot("org/model", tmp_path) == repo_dir / "snapshots" / _COMMIT_A


def test_uncached_model_is_a_file_not_found_error(tmp_path, no_network):
    with pytest.raises(FileNotFoundError, match="org/missing"):
        ecapa.resolve_snapshot("org/missing", tmp_path, offline=True)


def test_local_folder_is_used_as_is(tmp_path):
    (tmp_path / ecapa.HPARAMS_FILE).write_text("a: 1\n", encoding="utf-8")
    assert ecapa.resolve_snapshot(str(tmp_path), tmp_path / "unused") == tmp_path


@pytest.mark.skipif(_HAS_TORCH, reason="torch is installed")
def test_loading_without_torch_is_an_import_error(tmp_path):
    with pytest.raises(ImportError, match="torch"):
        ecapa.load_classifier(VOX, tmp_path)
    with pytest.raises(ImportError, match="torch"):
        ecapa.build_modules(ecapa.parse_hparams(_synth_yaml("xvector")))


# ======================================================================== model (torch)


@pytest.fixture
def torch():
    torch = pytest.importorskip("torch")
    assert ecapa.torch is torch, "audioanalizer.ecapa was imported while torch was faked"
    return torch


def _write_snapshot(root: Path, head: str, torch) -> tuple[Path, dict[str, dict]]:
    """A synthetic snapshot (small ECAPA, random weights) and the state dicts it holds."""
    snap = root / "snap"
    snap.mkdir()
    (snap / ecapa.HPARAMS_FILE).write_text(_synth_yaml(head), encoding="utf-8")
    (snap / "labels.txt").write_text(_SYNTH_LABELS, encoding="utf-8")
    mods = ecapa.build_modules(ecapa.load_hparams(snap / ecapa.HPARAMS_FILE))
    gen = torch.Generator().manual_seed(0)
    states = {}
    for name in ("embedding_model", "classifier"):
        state = {}
        for key, value in mods[name].state_dict().items():
            if not value.is_floating_point():  # num_batches_tracked
                state[key] = value.clone()
            elif key.endswith("running_var"):
                state[key] = torch.rand(value.shape, generator=gen) + 0.5
            else:
                state[key] = torch.randn(value.shape, generator=gen) * 0.1
        torch.save(state, snap / f"{name}.ckpt")
        states[name] = state
    return snap, states


@pytest.mark.parametrize("repo", [VOX, ACCENT])
def test_ported_modules_have_the_real_checkpoint_keys(torch, repo):
    snap = _cached(repo)
    hp = ecapa.load_hparams(snap / ecapa.HPARAMS_FILE)
    mods = ecapa.build_modules(hp)
    files = ecapa.checkpoint_files(hp)
    for name in ("embedding_model", "classifier"):
        real = torch.load(snap / files[name], map_location="cpu", weights_only=True)
        ours = mods[name].state_dict()
        assert {k: tuple(v.shape) for k, v in ours.items()} == {
            k: tuple(v.shape) for k, v in real.items()
        }


@pytest.mark.parametrize("head", ["xvector", "cosine"])
def test_synthetic_snapshot_loads_strictly_and_classifies(torch, tmp_path, head):
    snap, states = _write_snapshot(tmp_path, head, torch)
    clf = ecapa.load_from_snapshot(snap, device="cpu")
    for name, state in states.items():
        loaded = clf.mods[name].state_dict()
        assert set(loaded) == set(state)
        assert all(torch.equal(loaded[k], state[k]) for k in state)
    assert not any(p.requires_grad for p in clf.mods.parameters())
    assert not clf.mods.training
    assert clf.labels == [f"lab{i}" for i in range(5)]
    assert clf.hparams.label_encoder.ind2lab == {i: f"lab{i}" for i in range(5)}
    assert clf.sample_rate == 16000

    gen = torch.Generator().manual_seed(1)
    wavs = torch.randn(2, 24000, generator=gen) * 0.1
    wavs[1, 14400:] = 0.0
    lens = torch.tensor([1.0, 0.6])
    out_prob, score, index, text_lab = clf.classify_batch(wavs, lens)
    assert out_prob.shape == (2, 5) and score.shape == (2,) and index.shape == (2,)
    assert torch.equal(score, out_prob.max(dim=-1).values)
    assert torch.equal(index, out_prob.max(dim=-1).indices)
    assert text_lab == [f"lab{int(i)}" for i in index]
    assert out_prob.grad_fn is None
    if head == "xvector":
        assert clf.output_kind == "log_posteriors"
        assert torch.allclose(out_prob.exp().sum(dim=-1), torch.ones(2), atol=1e-5)
    else:
        assert clf.output_kind == "cosine"
        assert bool((out_prob.abs() <= 1.0 + 1e-6).all())
    assert clf.encode_batch(wavs, lens).shape == (2, 1, 12)

    # one waveform [time] (or numpy) is a batch of one; a full-length row ignores the others
    single, _s, _i, labels = clf.classify_batch(wavs[0])
    assert single.shape == (1, 5) and len(labels) == 1
    assert torch.allclose(single, out_prob[:1], rtol=1e-4, atol=1e-4)
    from_numpy, _s, _i, _l = clf.classify_batch(wavs[0].numpy())
    assert torch.allclose(from_numpy, single)


def test_frames_is_the_feature_frame_count(torch, tmp_path):
    snap, _states = _write_snapshot(tmp_path, "xvector", torch)
    clf = ecapa.load_from_snapshot(snap, device="cpu")
    for n in (8000, 15999, 16000, 16159, 16160, 24001, 47999, 48000):
        with torch.no_grad():
            feats = clf.mods["compute_features"](torch.zeros(1, n))
        assert clf.frames(n) == feats.shape[1], n


def _devices(torch) -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _windows(torch, seed: int = 3) -> list:
    """Waveforms [time] of many lengths, in a mixed order: noise; noise that fades out (the dB clip
    at work); and one whose loudest samples lie past its last frame's centre, where the frame
    after it, which is the padding's, would see them."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for n in (8000, 8077, 16000, 16159, 24001, 24001, 30000, 47999, 48000, 48000):
        out.append(0.1 * torch.randn(n, generator=gen))
    out.append(0.1 * torch.randn(20000, generator=gen) * torch.logspace(0, -6, 20000))
    late = 0.01 * torch.randn(160 * 99 + 159, generator=gen)
    late[-10:] = 0.9
    out.append(late)
    return [out[i] for i in torch.randperm(len(out), generator=gen).tolist()]


@pytest.mark.parametrize("head", ["xvector", "cosine"])
def test_windows_at_once_are_each_window_alone(torch, tmp_path, head):
    snap, _states = _write_snapshot(tmp_path, head, torch)
    wavs = _windows(torch)
    for dev in _devices(torch):
        clf = ecapa.load_from_snapshot(snap, device=dev)
        alone = [clf.classify_batch(w) for w in wavs]
        want = torch.cat([o[0] for o in alone]).cpu()
        for batch in (1, 4, 100):
            out_prob, score, index, text_lab = clf.classify_windows(wavs, batch)
            assert clf._many  # the form over many windows, not one window at a time
            assert out_prob.device.type == "cpu" and out_prob.shape == want.shape
            assert (out_prob - want).abs().max() < 1e-4, (dev, batch)
            assert torch.equal(score, out_prob.max(dim=-1).values)
            assert torch.equal(index, out_prob.max(dim=-1).indices)
            assert text_lab == [f"lab{int(i)}" for i in index]
        from_numpy = clf.classify_windows([w.numpy() for w in wavs], 4)[0]
        assert torch.equal(from_numpy, clf.classify_windows(wavs, 4)[0])


def test_a_batch_the_gpu_has_no_memory_for_is_halved(torch, tmp_path):
    snap, _states = _write_snapshot(tmp_path, "xvector", torch)
    wavs = _windows(torch)
    clf = ecapa.load_from_snapshot(snap, device="cpu")
    want = clf.classify_windows(wavs, 3)[0]
    sizes, many = [], clf._many

    def small(wav, counts):
        sizes.append(len(counts))
        if len(counts) > 3:
            raise torch.cuda.OutOfMemoryError("no memory")
        return many(wav, counts)

    clf._many = small
    assert torch.equal(clf.classify_windows(wavs, 12)[0], want)
    assert sizes == [12, 6, 3, 3, 3, 3]
    clf._many = lambda wav, counts: small(wav, range(9))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        clf.classify_windows(wavs[:2], 2)


def test_other_modules_are_classified_one_window_at_a_time(torch, tmp_path):
    snap, _states = _write_snapshot(tmp_path, "xvector", torch)
    clf = ecapa.load_from_snapshot(snap, device="cpu")
    clf.mods["embedding_model"].asp.global_context = False  # not written for it
    with pytest.raises(ValueError, match="pooling"):
        ecapa._ManyWindows(clf.mods)
    clf = ecapa.load_from_snapshot(snap, device="cpu")
    clf.mods["compute_features"].compute_STFT.pad_mode = "reflect"
    wavs = _windows(torch)[:3]
    got = clf.classify_windows(wavs, 4)[0]
    assert clf._many is False
    assert torch.equal(got, torch.cat([clf.classify_batch(w)[0] for w in wavs]))


def test_the_language_classifier_s_windows_at_once_are_each_alone(torch):
    snap = _cached(VOX)
    wavs = _windows(torch)
    for dev in _devices(torch):
        clf = ecapa.load_from_snapshot(snap, device=dev)
        want = torch.cat([clf.classify_batch(w)[0] for w in wavs]).cpu()
        got, _score, _index, labels = clf.classify_windows(wavs, 5)
        assert clf._many
        assert (got - want).abs().max() < 2e-2, dev  # log-posteriors down to -30
        assert (got.exp() - want.exp()).abs().max() < 1e-3, dev
        assert labels == clf.hparams.label_encoder.decode_torch(want.argmax(-1))


def test_checkpoint_that_does_not_fit_is_rejected(torch, tmp_path):
    snap, states = _write_snapshot(tmp_path, "xvector", torch)
    state = dict(states["classifier"])
    del state["out.w.bias"]
    torch.save(state, snap / "classifier.ckpt")
    with pytest.raises(ecapa.EcapaLoadError, match="classifier.ckpt"):
        ecapa.load_from_snapshot(snap)
    (snap / "classifier.ckpt").write_bytes(b"not a checkpoint")
    with pytest.raises(ecapa.EcapaLoadError, match="unreadable checkpoint"):
        ecapa.load_from_snapshot(snap)
    (snap / "classifier.ckpt").unlink()
    with pytest.raises(FileNotFoundError):
        ecapa.load_from_snapshot(snap)


def test_label_count_must_match_the_classifier(torch, tmp_path):
    snap, _states = _write_snapshot(tmp_path, "cosine", torch)
    (snap / "labels.txt").write_text("'a' => 0\n'b' => 1\n", encoding="utf-8")
    with pytest.raises(ecapa.EcapaLoadError, match="2 labels for a 5-way"):
        ecapa.load_from_snapshot(snap)


def test_unsupported_module_arguments_are_load_errors(torch):
    text = _synth_yaml("xvector").replace("  std_norm: False", "  std_norm: False\n  foo: 1")
    with pytest.raises(ecapa.EcapaLoadError, match="InputNormalization"):
        ecapa.build_modules(ecapa.parse_hparams(text))
    text = _synth_yaml("xvector").replace("norm_type: sentence", "norm_type: global")
    with pytest.raises(ecapa.EcapaLoadError, match="not ported"):
        ecapa.build_modules(ecapa.parse_hparams(text))
    text = _synth_yaml("cosine").replace("!name:torch.nn.LeakyReLU", "!name:os.system")
    with pytest.raises(ecapa.EcapaLoadError, match="not a torch.nn module"):
        ecapa.build_modules(ecapa.parse_hparams(text))


def test_voxlingua_identifies_its_thai_sample(torch):
    snap = _cached(VOX)
    from scipy.signal import resample_poly

    x, sr = _read_wav(snap / "udhr_th.wav")
    assert sr == 44100
    x = resample_poly(x, 160, 441).astype(np.float32)
    clf = ecapa.load_classifier(VOX, default_models_dir(), "cpu", offline=True)
    out_prob, score, _index, text_lab = clf.classify_batch(torch.from_numpy(x))
    assert out_prob.shape == (1, 107)
    assert text_lab[0] == "th: Thai"
    assert float(score[0]) <= 0.0  # a log-posterior


def test_commonaccent_classifies_its_samples(torch):
    snap = _cached(ACCENT)
    clf = ecapa.load_classifier(ACCENT, default_models_dir(), "cpu", offline=True)
    wavs = [_read_wav(p)[0] for p in sorted((snap / "data").glob("*.wav"))[:3]]
    longest = max(len(w) for w in wavs)
    batch = np.zeros((len(wavs), longest), dtype=np.float32)
    for k, w in enumerate(wavs):
        batch[k, : len(w)] = w
    lens = torch.tensor([len(w) / longest for w in wavs])
    out_prob, _score, _index, text_lab = clf.classify_batch(torch.from_numpy(batch), lens)
    assert out_prob.shape == (len(wavs), 16)
    assert bool((out_prob.abs() <= 1.0 + 1e-6).all())  # cosine similarities
    assert all(lab in clf.labels for lab in text_lab)


def test_read_calibration(tmp_path):
    assert ecapa.read_calibration(tmp_path) is None  # no file: uncalibrated
    f = tmp_path / ecapa.CALIBRATION_FILE
    f.write_text('{"temperature": 2.5, "abstain_below": 0.5, "source": "dev"}', encoding="utf-8")
    cal = ecapa.read_calibration(tmp_path)
    assert cal["temperature"] == 2.5 and cal["abstain_below"] == 0.5 and cal["source"] == "dev"
    f.write_text('{"temperature": 2}', encoding="utf-8")
    assert ecapa.read_calibration(tmp_path)["abstain_below"] == 0.0
    for bad in ('{"temperature": 0}', '{"temperature": 1, "abstain_below": 1.5}', '{"abstain_below": 0.5}',
                "[1, 2]", "not json"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(ecapa.EcapaLoadError):
            ecapa.read_calibration(tmp_path)
