"""scripts/download_models.py without network: every download library is faked."""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import io
import json
import os
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from audioanalizer.config import Config, SttTier

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_models.py"
# openai/whisper-large-v3 on the Hub (the API's file list): the weights four times over
WHISPER_LARGE_V3_FILES = (
    ".gitattributes", "README.md", "added_tokens.json", "config.json", "flax_model.msgpack",
    "generation_config.json", "merges.txt", "model.fp32-00001-of-00002.safetensors",
    "model.fp32-00002-of-00002.safetensors", "model.safetensors",
    "model.safetensors.index.fp32.json", "normalizer.json", "preprocessor_config.json",
    "pytorch_model.bin", "pytorch_model.bin.index.fp32.json",
    "pytorch_model.fp32-00001-of-00002.bin", "pytorch_model.fp32-00002-of-00002.bin",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)

pytestmark = pytest.mark.usefixtures("no_network")


@pytest.fixture(scope="module")
def dm():
    """The script imported as a module (dataclasses need it in sys.modules meanwhile)."""
    spec = importlib.util.spec_from_file_location("download_models_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture(autouse=True)
def _restore_environ():
    """prepare_env writes os.environ directly; put it back after each test. HF_HUB_OFFLINE
    set by the caller is not seen inside (the fake hub records it: opt-test-n2b, 2026-11-17,
    ran the suite with HF_HUB_OFFLINE=1 and two tests failed on it); a test sets it itself."""
    with patch.dict(os.environ):
        os.environ.pop("HF_HUB_OFFLINE", None)
        yield


def _cfg(tmp_path: Path, **stt) -> Config:
    cfg = Config(models_dir=tmp_path / "models")
    for key, value in stt.items():
        setattr(cfg.stt, key, value)
    return cfg


def _specs(dm, cfg: Config) -> dict:
    return {s.key: s for s in dm.model_specs(cfg)}


def _fake_hf_hub(monkeypatch, *, fail_for=(), token=None, log=None, files=None):
    """Fake huggingface_hub whose snapshot_download lays out a complete cache entry with
    the repo's files (`files`: repo -> names; default one file) that pass allow_patterns."""
    calls = [] if log is None else log
    files = files or {}

    def snapshot_download(repo_id, *, cache_dir, token=None, allow_patterns=None):
        calls.append({"repo": repo_id, "cache_dir": cache_dir, "token": token,
                      "offline": os.environ.get("HF_HUB_OFFLINE"),
                      "allow_patterns": allow_patterns})
        if repo_id in fail_for:
            raise OSError(f"connection reset while fetching {repo_id}")
        repo_dir = Path(cache_dir) / ("models--" + repo_id.replace("/", "--"))
        snapshot = repo_dir / "snapshots" / "c0ffee"
        snapshot.mkdir(parents=True)
        for name in files.get(repo_id, ("hyperparams.yaml",)):
            if allow_patterns is None or any(fnmatch.fnmatchcase(name, p) for p in allow_patterns):
                (snapshot / name).write_text("x", encoding="utf-8")
        (repo_dir / "refs").mkdir()
        (repo_dir / "refs" / "main").write_text("c0ffee", encoding="utf-8")
        return str(snapshot)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    hub.get_token = lambda: token
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return calls


def _fake_urlopen(monkeypatch, dm, body: bytes, log: list):
    def urlopen(url, timeout=None):
        log.append(url)
        return io.BytesIO(body)

    monkeypatch.setattr(dm.urllib.request, "urlopen", urlopen)


# ---------------------------------------------------------------------- specs and config


def test_specs_follow_the_config_defaults(dm, tmp_path):
    cfg = _cfg(tmp_path)
    specs = _specs(dm, cfg)
    diar = specs["diarization"]
    assert diar.repo == cfg.diarization.model == "pyannote/speaker-diarization-community-1"
    assert (diar.kind, diar.group, diar.gated) == ("hf", "required", True)
    # the pyannote 3.x repos are not fetched any more: community-1 bundles all three parts
    assert not [s for s in specs.values() if "3.1" in s.repo or "segmentation-3.0" in s.repo]
    assert specs["lang-id"].repo == cfg.language_id.model
    assert specs["lang-id"].allow_patterns is None  # plain snapshot
    whisper = specs["whisper"]
    assert (whisper.kind, whisper.repo, whisper.group) == (
        "hf", "openai/whisper-large-v3", "required")
    assert whisper.allow_patterns == dm.WHISPER_ALLOW_PATTERNS
    assert specs["laya"].repo == cfg.text.laya_model and specs["laya"].group == "required"
    assert specs["accent"].repo == cfg.text.accent_model and specs["accent"].group == "optional"
    assert (specs["thai-words"].kind, specs["thai-words"].group) == ("file", "optional")
    assert {s.kind for s in specs.values()} == {"bundled", "hf", "file", "external"}
    for spec in specs.values():
        if spec.kind != "external":
            assert spec.approx_mb is not None, spec.key  # every default has a known size
        assert "SpeechBrain" not in spec.note


def test_specs_include_the_models_the_config_routes_to(dm, tmp_path):
    cfg = _cfg(tmp_path, per_language_models={
        "ko": "org/whisper-ko",
        "ja": str(tmp_path),  # a local folder: nothing to download
        "en": "openai/whisper-large-v3",  # the default model again: fetched once
    })
    cfg.stt.tiers = [SttTier(backend="granite"),
                     SttTier(backend="whisper", model="openai/whisper-large-v3-turbo"),
                     SttTier(backend="whisper")]  # None: stt.model
    specs = _specs(dm, cfg)
    assert specs["stt-first-pass"].repo == "moondream/parakeet-ultra"  # no tier of it here
    assert specs["stt-first-pass"].allow_patterns == dm.PARAKEET_ALLOW_PATTERNS
    assert not dm.allowed(specs["stt-first-pass"], "parakeet-tdt-0.6b-v3.nemo")
    whisper = {k: s.repo for k, s in specs.items() if s.allow_patterns == dm.WHISPER_ALLOW_PATTERNS}
    assert whisper == {"whisper": "openai/whisper-large-v3",
                       "stt-whisper-2": "openai/whisper-large-v3-turbo",
                       "whisper-ko": "org/whisper-ko"}
    cfg.stt.target_speaker.backend = "dicow"  # a Whisper too
    assert _specs(dm, cfg)["stt-target-speaker"].allow_patterns == dm.WHISPER_ALLOW_PATTERNS
    assert specs["whisper-ko"].approx_mb is None
    assert specs["stt-whisper-2"].note.endswith("MIT")


def test_specs_include_the_stt_tiers_and_the_aligner(dm, tmp_path):
    specs = _specs(dm, _cfg(tmp_path))
    hf = {k: (s.repo, s.group) for k, s in specs.items() if k.startswith("stt-")}
    assert hf == {
        "stt-parakeet-3": ("ahdrage/norwegian-parakeet", "required"),
        "stt-parakeet": ("moondream/parakeet-ultra", "required"),  # the first pass of meetings too
        "stt-second-reader-turboctc": ("ibm-granite/granite-speech-5.0-470m-turboctc", "required"),
        "stt-second-reader-canary": (dm.canary.url("nvidia/canary-1b-v2"), "required"),
        "stt-fastconformer-sv": (dm.fastconformer.url("KlangAI/pianissimo-sv"), "required"),
        "stt-fastconformer-da": (dm.fastconformer.url("KlangAI/pianissimo-da"), "required"),
        "stt-fastconformer-ka": (dm.fastconformer.url("nvidia/stt_ka_fastconformer_hybrid_large_pc"), "required"),
        "stt-fastconformer-uz": (dm.fastconformer.url("nvidia/stt_uz_fastconformer_hybrid_large_pc"), "required"),
        "stt-fastconformer-hy": (dm.fastconformer.url("nvidia/stt_hy_fastconformer_hybrid_large_pc"), "required"),
        "stt-fastconformer-be": (dm.fastconformer.url("nvidia/stt_be_fastconformer_hybrid_large_pc"), "required"),
        "stt-fastconformer-kk": (dm.fastconformer.url("nvidia/stt_kk_ru_fastconformer_hybrid_large"), "required"),
        "stt-fastconformer-ar": (dm.fastconformer.url("nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0"), "required"),
        "stt-fastconformer-ja": (dm.fastconformer.url("third-intelligence/Haas-ja-v1.0"), "required"),
        "stt-fastconformer-th": (dm.fastconformer.url("nectec/Pathumma-parakeet-rnnt-th-0.6b"), "required"),
        "stt-fastconformer-indic": (dm.fastconformer.url("ai4bharat/indic-conformer-600m-multilingual#te"), "required"),
        "stt-omniasr": (dm.fastconformer.url("hf-audio/omniasr-ctc-1b-v2#mn"), "required"),
        "stt-whisper-4": ("turkish-sa-asr/bitig-large-v1.0", "required"),
        "stt-whisper-5": ("ivrit-ai/whisper-large-v3", "required"),
        "stt-marks": (dm.marks.url("Horizon-Labs/punctuation-restoration-base"), "required"),
        "stt-qwen3-asr-6": ("Reson8/Rumble-2-Flash", "required"),
        "stt-granite": ("ibm-granite/granite-speech-5.0-2b", "required"),
        "stt-qwen3-asr": ("Qwen/Qwen3-ASR-1.7B-hf", "required"),
        "stt-aligner": ("Qwen/Qwen3-ForcedAligner-0.6B-hf", "required"),
        "stt-target-speaker": (dm.pandemonium.CHECKPOINT_URL, "required"),  # on by default
    }
    assert specs["stt-marks"].kind == "file" and specs["stt-marks"].approx_mb == 1270
    other = _cfg(tmp_path)  # not one this script stores its own way
    other.stt.marks_model = "org/marks"
    other = _specs(dm, other)["stt-marks"]
    assert (other.kind, other.repo, other.allow_patterns) == ("hf", "org/marks", dm.MARKS_ALLOW_PATTERNS)
    assert not dm.allowed(other, "onnx/model.onnx") and dm.allowed(other, "NOTICE")
    unmarked = _cfg(tmp_path)
    unmarked.stt.marks_model = None
    assert "stt-marks" not in _specs(dm, unmarked)
    turbo = _cfg(tmp_path)
    turbo.stt.target_speaker.first_pass_backend = "whisper"
    turbo.stt.target_speaker.first_pass_model = "openai/whisper-large-v3-turbo"
    first = _specs(dm, turbo)["stt-first-pass"]
    assert first.repo == "openai/whisper-large-v3-turbo"
    assert first.allow_patterns == dm.WHISPER_ALLOW_PATTERNS
    timed = _cfg(tmp_path)  # Parakeet writes its words timed: no aligner
    timed.stt.tiers = [SttTier(backend="parakeet"), SttTier(backend="whisper")]
    assert not {"stt-aligner", "stt-marks"} & set(_specs(dm, timed))
    assert {"stt-second-reader-turboctc", "stt-second-reader-canary"} <= set(_specs(dm, timed))
    readers, timed.stt.second_readers = timed.stt.second_readers, []
    assert not any("second-reader" in k for k in _specs(dm, timed))
    timed.stt.second_readers, timed.stt.tiers = readers, [SttTier(backend="granite")]
    assert not any("second-reader" in k for k in _specs(dm, timed))  # they read what a Parakeet tier does
    other = _cfg(tmp_path)  # not one this script stores its own way
    other.stt.second_readers[1].model = "org/canary"
    assert _specs(dm, other)["stt-second-reader-canary"].allow_patterns == dm.PARAKEET_ALLOW_PATTERNS
    whisper_only = _specs(dm, _cfg(tmp_path, backend="whisper"))
    assert [k for k in whisper_only if k.startswith("stt-")] == ["stt-target-speaker"]
    assert whisper_only["whisper"].repo == "openai/whisper-large-v3"


def test_whisper_allow_list_fetches_one_copy_of_the_weights(dm, tmp_path):
    spec = _specs(dm, _cfg(tmp_path))["whisper"]
    fetched = {name for name in WHISPER_LARGE_V3_FILES if dm.allowed(spec, name)}
    assert fetched == {
        "added_tokens.json", "config.json", "generation_config.json", "merges.txt",
        "model.safetensors", "normalizer.json", "preprocessor_config.json",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
        # two small index files of the fp32 variant: unused, a few KB
        "model.safetensors.index.fp32.json", "pytorch_model.bin.index.fp32.json",
    }
    # sharded safetensors checkpoints (fine-tunes) are fetched whole
    assert dm.allowed(spec, "model-00001-of-00002.safetensors")
    assert dm.allowed(spec, "model.safetensors.index.json")
    for name in ("model.onnx", "tf_model.h5", "flax_model.msgpack", "pytorch_model.bin"):
        assert not dm.allowed(spec, name)
    lang_id = _specs(dm, _cfg(tmp_path))["lang-id"]
    assert dm.allowed(lang_id, "embedding_model.ckpt")  # no allow-list: everything


def test_old_faster_whisper_folder_is_documented_not_deleted(dm):
    assert "<models_dir>/faster-whisper/" in dm.__doc__
    assert "deletes nothing" in dm.__doc__
    assert not hasattr(dm, "whisper_dir")


def test_models_dir_comes_from_config_or_override(dm, tmp_path):
    assert dm.resolve_config().models_dir == Config().models_dir
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(f"models_dir: {(tmp_path / 'm').as_posix()}\n", encoding="utf-8")
    assert dm.resolve_config(yaml_path).models_dir == tmp_path / "m"
    assert dm.resolve_config(yaml_path, tmp_path / "o").models_dir == tmp_path / "o"

    dm.prepare_env(dm.resolve_config(yaml_path), offline=False)
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path / "m" / "hub")


# ---------------------------------------------------------------------- Whisper


def test_whisper_downloads_into_the_hub_cache_through_the_allow_list(dm, tmp_path,
                                                                     monkeypatch):
    repo = "openai/whisper-large-v3"
    calls = _fake_hf_hub(monkeypatch, files={repo: WHISPER_LARGE_V3_FILES})
    cfg = _cfg(tmp_path)
    spec = _specs(dm, cfg)["whisper"]

    assert dm.download_models([spec], cfg, token=None) == 0
    assert calls == [{"repo": repo, "cache_dir": str(cfg.models_dir / "hub"), "token": None,
                      "offline": None, "allow_patterns": list(dm.WHISPER_ALLOW_PATTERNS)}]
    snapshot = dm.hf_repo_dir(cfg.models_dir, repo) / "snapshots" / "c0ffee"
    assert (snapshot / "model.safetensors").is_file()
    assert not (snapshot / "pytorch_model.bin").exists()
    assert dm.is_cached(spec, cfg.models_dir)
    assert not (cfg.models_dir / "faster-whisper").exists()


def test_whisper_repo_without_safetensors_fails_and_is_not_recorded(dm, tmp_path, monkeypatch,
                                                                    capsys):
    _fake_hf_hub(monkeypatch, files={"org/whisper-ko": ("config.json", "pytorch_model.bin")})
    cfg = _cfg(tmp_path, per_language_models={"ko": "org/whisper-ko"})
    spec = _specs(dm, cfg)["whisper-ko"]

    assert dm.download_models([spec], cfg, token=None) == 1
    out = capsys.readouterr().out
    assert "FAILED       whisper-ko: RuntimeError: org/whisper-ko has no safetensors" in out
    assert dm.model_status(spec, cfg.models_dir) == dm.INCOMPLETE


# ---------------------------------------------------------------------- Hugging Face repos


def test_hf_interrupted_download_is_not_cached(dm, tmp_path):
    cfg = _cfg(tmp_path)
    spec = _specs(dm, cfg)["lang-id"]
    repo_dir = dm.hf_repo_dir(cfg.models_dir, spec.repo)
    assert dm.model_status(spec, cfg.models_dir) == dm.MISSING

    # snapshot_download writes refs/main before it fetches the files
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("abc", encoding="utf-8")
    (repo_dir / "snapshots" / "abc").mkdir(parents=True)
    (repo_dir / "blobs").mkdir()
    (repo_dir / "blobs" / "f00d.incomplete").write_text("", encoding="utf-8")
    assert dm.model_status(spec, cfg.models_dir) == dm.INCOMPLETE  # no completion record

    dm.record_complete(cfg.models_dir, spec, revision="abc")
    assert dm.model_status(spec, cfg.models_dir) == dm.INCOMPLETE  # a partial blob is left
    (repo_dir / "blobs" / "f00d.incomplete").unlink()
    assert dm.model_status(spec, cfg.models_dir) == dm.CACHED

    (repo_dir / "refs" / "main").write_text("def", encoding="utf-8")  # a newer, partial pull
    assert dm.model_status(spec, cfg.models_dir) == dm.INCOMPLETE


def test_hf_download_goes_to_the_hub_cache_and_is_recorded(dm, tmp_path, monkeypatch):
    calls = _fake_hf_hub(monkeypatch)
    cfg = _cfg(tmp_path)
    spec = _specs(dm, cfg)["lang-id"]

    assert dm.download_models([spec], cfg, token="hf_test") == 0
    assert calls == [{"repo": spec.repo, "cache_dir": str(cfg.models_dir / "hub"),
                      "token": "hf_test", "offline": None, "allow_patterns": None}]
    manifest = json.loads((cfg.models_dir / dm.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest == {f"hf:{spec.repo}": {"revision": "c0ffee"}}
    assert dm.is_cached(spec, cfg.models_dir)

    assert dm.download_models([spec], cfg, token=None) == 0
    assert len(calls) == 1  # already complete: not fetched again


def test_gated_model_without_token_is_skipped_and_fails_the_run(dm, tmp_path, monkeypatch,
                                                                capsys):
    calls = _fake_hf_hub(monkeypatch)
    cfg = _cfg(tmp_path)
    specs = _specs(dm, cfg)
    monkeypatch.delenv(cfg.hf_token_env, raising=False)
    token = dm.hf_token(cfg)  # no env token, none saved by `hf auth login`
    assert token is None

    assert dm.download_models([specs["diarization"], specs["lang-id"]], cfg, token=token) == 1
    assert [c["repo"] for c in calls] == [specs["lang-id"].repo]
    out = capsys.readouterr().out
    assert "SKIPPED      diarization: gated" in out
    assert "NOT READY: diarization (skipped)" in out


def test_failed_download_fails_the_run_and_the_rest_still_downloads(dm, tmp_path, monkeypatch,
                                                                    capsys):
    cfg = _cfg(tmp_path)
    specs = _specs(dm, cfg)
    _fake_hf_hub(monkeypatch, fail_for={cfg.language_id.model})

    assert dm.download_models([specs["lang-id"], specs["laya"]], cfg, token=None) == 1
    assert not dm.is_cached(specs["lang-id"], cfg.models_dir)
    assert dm.is_cached(specs["laya"], cfg.models_dir)
    assert "NOT READY: lang-id (failed)" in capsys.readouterr().out


def test_main_downloads_online_into_the_models_dir(dm, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # left over from an analyzer run
    monkeypatch.delenv(Config().hf_token_env, raising=False)
    calls = _fake_hf_hub(monkeypatch)
    urls: list[str] = []
    monkeypatch.setattr(dm.thai, "WORDS_BYTES", 3)
    monkeypatch.setattr(dm.thai, "WORDS_SHA256", hashlib.sha256(b"abc").hexdigest())
    _fake_urlopen(monkeypatch, dm, b"abc", urls)

    assert dm.main(["--only", "optional", "--models-dir", str(tmp_path)]) == 0
    assert calls == [{"repo": Config().text.accent_model, "cache_dir": str(tmp_path / "hub"),
                      "token": None, "offline": None, "allow_patterns": None}]
    assert urls == [dm.thai.WORDS_URL]


# ---------------------------------------------------------------------- Thai word list


def test_thai_word_list_downloads_to_where_the_segmenter_reads_it(dm, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    spec = _specs(dm, cfg)["thai-words"]
    path = dm.thai.words_path(cfg.models_dir)
    assert spec.repo == dm.thai.WORDS_URL and "/v5.4.0/" in spec.repo  # a pinned tag
    assert dm.model_status(spec, cfg.models_dir) == dm.MISSING
    monkeypatch.setattr(dm.thai, "WORDS_BYTES", 6)
    monkeypatch.setattr(dm.thai, "WORDS_SHA256", hashlib.sha256(b"a\nbc\nd").hexdigest())

    urls: list[str] = []
    _fake_urlopen(monkeypatch, dm, b"a\nbc\n", urls)  # 5 bytes: a short read
    assert dm.download_models([spec], cfg, token=None) == 1
    assert not path.exists() and not path.with_name(path.name + ".download").exists()
    _fake_urlopen(monkeypatch, dm, b"a\nbc\nX", urls)  # right size, wrong content
    assert dm.download_models([spec], cfg, token=None) == 1
    assert not path.exists()

    _fake_urlopen(monkeypatch, dm, b"a\nbc\nd", urls)
    assert dm.download_models([spec], cfg, token=None) == 0
    assert path == cfg.models_dir / "lexicons" / "words_th.txt"
    assert path.read_bytes() == b"a\nbc\nd"
    assert dm.is_cached(spec, cfg.models_dir)

    path.write_bytes(b"a\n")  # truncated by hand: not the released size
    assert dm.model_status(spec, cfg.models_dir) == dm.INCOMPLETE


# ---------------------------------------------------------------------- --check and --list


def test_check_reports_packages_and_models(dm, tmp_path, capsys):
    cfg = _cfg(tmp_path)
    dm.prepare_env(cfg, offline=True)
    seen_env = {}

    def importer(name):
        if name == "pyannote.audio":
            seen_env.update(metrics=os.environ.get("PYANNOTE_METRICS_ENABLED"),
                            offline=os.environ.get("HF_HUB_OFFLINE"))
        if name in ("laya", "jieba"):
            raise ModuleNotFoundError(f"No module named '{name}'")
        if name == "torch":
            raise OSError("[WinError 126] error loading c10.dll")
        return types.ModuleType(name)

    assert dm.check(dm.model_specs(cfg), cfg.models_dir, importer) == 1  # nothing cached
    model_part, package_part = capsys.readouterr().out.split("\npackages:\n")
    assert seen_env == {"metrics": "0", "offline": "1"}  # telemetry off before pyannote loads

    def line_for(word, part):
        return next(ln for ln in part.splitlines() if f" {word} " in ln)

    assert line_for("diarization", model_part).startswith("missing")
    laya = line_for("laya", package_part)
    assert "not importable (ModuleNotFoundError" in laya and "[ml]" in laya
    jieba = line_for("jieba", package_part)
    assert "not importable" in jieba and "[cjk]" in jieba
    assert "OSError" in line_for("torch", package_part)
    miniaudio = line_for("miniaudio", package_part)
    assert "(core)" in miniaudio and miniaudio.endswith(" importable")
    for gone in ("speechbrain", "faster-whisper", "faster_whisper", "omnilingual", "nagisa",
                 "pythainlp"):
        assert gone not in package_part


def test_main_check_runs_offline_with_telemetry_off(dm, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    def fake_check(specs, models_dir):
        seen.update(models_dir=models_dir, offline=os.environ.get("HF_HUB_OFFLINE"),
                    metrics=os.environ.get("PYANNOTE_METRICS_ENABLED"),
                    hub=os.environ.get("HF_HUB_CACHE"))
        return 0

    monkeypatch.setattr(dm, "check", fake_check)
    assert dm.main(["--check", "--models-dir", str(tmp_path)]) == 0
    assert seen == {"models_dir": tmp_path, "offline": "1", "metrics": "0",
                    "hub": str(tmp_path / "hub")}


def test_script_runs_as_a_script(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--list", "--models-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "pyannote/speaker-diarization-community-1 (gated)" in out
    assert "openai/whisper-large-v3" in out
    for gone in ("faster-whisper", "Systran"):
        assert gone not in out


def test_token_saved_by_hf_auth_login_is_still_found(tmp_path, monkeypatch):
    """apply_env moves HF_HOME to the models dir; `hf auth login` saved the token under
    the default home, so the token path must keep pointing there."""
    for var in ("HF_HOME", "HF_TOKEN_PATH", "HF_HUB_CACHE", "PYANNOTE_CACHE",
                "PYANNOTE_METRICS_ENABLED", "AUDIOANALIZER_MODELS_DIR", "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE", "USE_TF"):
        monkeypatch.setenv(var, "")  # recorded, so what apply_env sets is undone afterwards
        monkeypatch.delenv(var)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    Config(models_dir=tmp_path / "models").apply_env()
    assert os.environ["HF_HOME"] == str(tmp_path / "models")
    assert os.environ["HF_TOKEN_PATH"] == str(tmp_path / "cache" / "huggingface" / "token")
    # a home the user chose is left alone, token and all
    monkeypatch.setenv("HF_HOME", str(tmp_path / "mine"))
    monkeypatch.delenv("HF_TOKEN_PATH")
    Config(models_dir=tmp_path / "models").apply_env()
    assert os.environ["HF_HOME"] == str(tmp_path / "mine")
    assert "HF_TOKEN_PATH" not in os.environ


def test_huggingface_hub_imported_first_follows_the_models_dir_and_offline(tmp_path, monkeypatch):
    """huggingface_hub reads HF_HUB_CACHE / HF_HUB_OFFLINE at import: when a program imported
    it before apply_env, its constants still end up pointing at the models dir, offline."""
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "default"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    if hasattr(constants, "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setattr(constants, "HUGGINGFACE_HUB_CACHE", str(tmp_path / "default"))
    for var in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME"):
        monkeypatch.setenv(var, "")
    Config(models_dir=tmp_path / "models", offline=False).apply_env()
    assert constants.HF_HUB_CACHE == str(tmp_path / "models" / "hub")
    assert constants.HF_HUB_OFFLINE is False  # online when asked: left as it was
    Config(models_dir=tmp_path / "models").apply_env()
    assert constants.HF_HUB_OFFLINE is True
    assert constants.is_offline_mode()


def test_downloading_turns_an_imported_huggingface_hub_online(dm, tmp_path, monkeypatch):
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    dm.prepare_env(Config(models_dir=tmp_path / "models"), offline=False)
    assert constants.HF_HUB_OFFLINE is False and "HF_HUB_OFFLINE" not in os.environ
    dm.prepare_env(Config(models_dir=tmp_path / "models"), offline=True)
    assert constants.HF_HUB_OFFLINE is True


def test_target_speaker_model_only_when_on(dm, tmp_path):
    cfg = _cfg(tmp_path)
    cfg.stt.target_speaker.backend = "none"
    assert "stt-target-speaker" not in _specs(dm, cfg)
    cfg.stt.target_speaker.backend = "pandemonium"  # the default
    spec = _specs(dm, cfg)["stt-target-speaker"]
    assert (spec.kind, spec.repo, spec.group) == ("file", dm.pandemonium.CHECKPOINT_URL, "required")
    assert "BUT-FIT/Pandemonium/resolve/" in spec.repo and "/main/" not in spec.repo  # a pinned revision
    assert "stt-first-pass" not in _specs(dm, cfg)  # the Parakeet tier's model
    cfg.stt.target_speaker.model = str(tmp_path)  # a local model: nothing to download
    assert "stt-target-speaker" not in _specs(dm, cfg)
    cfg.stt.target_speaker.model = None
    cfg.stt.target_speaker.backend = "dicow"
    spec = _specs(dm, cfg)["stt-target-speaker"]
    assert (spec.repo, spec.group, spec.approx_mb) == ("BUT-FIT/DiCoW_v3_3", "required", 3400)
    assert not dm.allowed(spec, "modeling_dicow.py")  # its model code is never fetched
    assert dm.allowed(spec, "model.safetensors")
    assert "stt-first-pass" not in _specs(dm, cfg)  # the Parakeet tier's model
    cfg.stt.target_speaker.first_pass_backend = "whisper"
    cfg.stt.target_speaker.first_pass_model = "openai/whisper-large-v3-turbo"
    first = _specs(dm, cfg)["stt-first-pass"]
    assert (first.repo, first.group, first.approx_mb) == ("openai/whisper-large-v3-turbo", "required", 1620)
    cfg.stt.target_speaker.first_pass_model = None
    assert "stt-first-pass" not in _specs(dm, cfg)
    cfg.stt.target_speaker.model = str(tmp_path)  # a local folder: nothing to download
    assert "stt-target-speaker" not in _specs(dm, cfg)


def test_audio_event_tagger_only_when_on_and_one_copy_of_its_weights(dm, tmp_path):
    cfg = _cfg(tmp_path)
    spec = _specs(dm, cfg)["audio-events"]
    assert (spec.repo, spec.group, spec.approx_mb) == (
        "MIT/ast-finetuned-audioset-10-10-0.4593", "required", 347)
    assert "BSD-3-Clause" in spec.note
    assert dm.allowed(spec, "model.safetensors") and dm.allowed(spec, "preprocessor_config.json")
    assert not dm.allowed(spec, "pytorch_model.bin")
    cfg.audio_events.backend = "none"
    assert "audio-events" not in _specs(dm, cfg)


def test_emotion_models_only_when_on_and_root_weights_only(dm, tmp_path):
    cfg = _cfg(tmp_path)
    specs = _specs(dm, cfg)
    voice, text = specs["emotion-voice"], specs["emotion-text"]
    assert (voice.repo, voice.group, voice.approx_mb) == (
        "Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual", "required", 1266)
    assert (text.repo, text.group, text.approx_mb) == (
        "Horizon-Labs/multilingual-emotions-base", "required", 1265)
    for spec in (voice, text):
        assert "Apache-2.0" in spec.note
        assert dm.allowed(spec, "model.safetensors") and dm.allowed(spec, "config.json")
        assert not dm.allowed(spec, "int8/model.safetensors")  # quantized copies stay behind
        assert not dm.allowed(spec, "model.onnx") and not dm.allowed(spec, "pytorch_model.bin")
    assert dm.allowed(text, "thresholds.json") and dm.allowed(text, "tokenizer.json")
    cfg.emotion.voice_backend = "none"
    cfg.emotion.text_model = str(tmp_path)  # a local folder: nothing to download
    specs = _specs(dm, cfg)
    assert "emotion-voice" not in specs and "emotion-text" not in specs


def test_laughter_checkpoint_is_pinned_checked_and_converted(dm, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.audio_events.laughter_backend = "jrgillick"  # off by default
    spec = _specs(dm, cfg)["laughter"]
    assert (spec.kind, spec.group) == ("file", "required")
    assert dm.laughter.COMMIT in spec.repo  # a pinned commit, not a branch
    path = dm.file_path(spec, cfg.models_dir)
    assert path == dm.laughter.weights_path(cfg.models_dir) and path.suffix == ".safetensors"
    assert dm.model_status(spec, cfg.models_dir) == dm.MISSING

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda url, timeout: _Resp(b"ckpt"))
    monkeypatch.setattr(dm.laughter, "CHECKPOINT_BYTES", 4)
    monkeypatch.setattr(dm.laughter, "CHECKPOINT_SHA256", hashlib.sha256(b"ckpt").hexdigest())
    seen = []

    def convert(data, dst):
        seen.append(data)
        dst.write_bytes(b"safetensors")

    monkeypatch.setattr(dm.laughter, "convert_checkpoint", convert)
    assert dm.download_models([spec], cfg, token=None) == 0
    assert seen == [b"ckpt"] and dm.model_status(spec, cfg.models_dir) == dm.CACHED
    # a download that does not match the pinned hash is refused before conversion
    path.unlink()
    monkeypatch.setattr(dm.laughter, "CHECKPOINT_SHA256", "0" * 64)
    assert dm.download_models([spec], cfg, token=None) != 0
    assert seen == [b"ckpt"] and not path.exists()


def test_pandemonium_is_pinned_checked_and_converted(dm, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg.stt.target_speaker.backend = "pandemonium"
    spec = _specs(dm, cfg)["stt-target-speaker"]
    path = dm.file_path(spec, cfg.models_dir)
    assert path == dm.pandemonium.weights_path(cfg.models_dir) and path.suffix == ".safetensors"
    assert dm.model_status(spec, cfg.models_dir) == dm.MISSING
    bodies = {dm.pandemonium.CHECKPOINT_URL: b"ckpt", dm.pandemonium.TOKENIZER_URL: b"tok"}
    urls = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(url, timeout):
        urls.append(url)
        return _Resp(bodies[url])

    P = dm.pandemonium
    monkeypatch.setattr(dm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(P, "CHECKPOINT_BYTES", 4)
    monkeypatch.setattr(P, "CHECKPOINT_SHA256", hashlib.sha256(b"ckpt").hexdigest())
    monkeypatch.setattr(P, "TOKENIZER_BYTES", 3)
    monkeypatch.setattr(P, "TOKENIZER_SHA256", hashlib.sha256(b"tok").hexdigest())
    seen = []

    def convert(checkpoint, tokenizer, dst):
        seen.append((checkpoint.read_bytes(), tokenizer))
        if len(seen) == 1:
            raise OSError("disk full")
        dst.write_bytes(b"safetensors")

    monkeypatch.setattr(P, "convert", convert)
    assert dm.download_models([spec], cfg, token=None) != 0  # the converter failed
    assert dm.model_status(spec, cfg.models_dir) == dm.MISSING
    assert dm.download_models([spec], cfg, token=None) == 0  # the files it left are taken
    assert urls == [P.CHECKPOINT_URL, P.TOKENIZER_URL]
    assert seen == [(b"ckpt", b"tok")] * 2 and dm.model_status(spec, cfg.models_dir) == dm.CACHED
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # no download left
    path.unlink()
    monkeypatch.setattr(P, "CHECKPOINT_SHA256", "0" * 64)
    assert dm.download_models([spec], cfg, token=None) != 0
    assert len(seen) == 2 and not list(path.parent.iterdir())


def test_laughter_detector_only_when_on(dm, tmp_path):
    cfg = _cfg(tmp_path)
    cfg.audio_events.laughter_backend = "none"
    assert "laughter" not in _specs(dm, cfg)
