"""Pre-fetch the models the analyzer loads, into the models dir it loads them from.

Run this ON WI-FI once. Afterwards the analyzer runs offline (HF_HUB_OFFLINE=1).

    .venv/Scripts/python scripts/download_models.py --list
    .venv/Scripts/python scripts/download_models.py --check
    .venv/Scripts/python scripts/download_models.py --only required
    .venv/Scripts/python scripts/download_models.py --all
    .venv/Scripts/python scripts/download_models.py --all --config configs/default.yaml
    .venv/Scripts/python scripts/download_models.py --only required --models-dir D:/models

The model ids and the models dir come from the analyzer's own config (`--config`, else the
built-in defaults), so this fetches what `analyze` with that config loads, to the place it
loads it from. `--models-dir` overrides the config's `models_dir`. Layout:

- Hugging Face repos (pyannote, the ECAPA language-ID and accent checkpoints, Granite
  Speech, Qwen3-ASR, the forced aligner, Whisper, laya, the AST audio-event tagger): the HF
  cache `<models_dir>/hub`.
  Whisper repos are fetched through an allow-list (configs, tokenizer files and the
  safetensors weights), so the duplicate pytorch_model.bin, flax, TensorFlow, ONNX and
  fp32-shard copies of the weights are never downloaded.
- The Thai word list (PyThaiNLP's words_th.txt, CC0-1.0, for audioanalizer.text.thai):
  `<models_dir>/lexicons/`.
- The conversational-laughter detector (jrgillick/laughter-detection, MIT, for
  audioanalizer.laughter; only when `audio_events.laughter_backend` is `jrgillick`, off by
  default): its checkpoint from a pinned commit, SHA-256 checked, unpickled
  with torch's weights_only loader and stored as `<models_dir>/laughter/*.safetensors`.

Whisper used to run on faster-whisper, from `<models_dir>/faster-whisper/`. Nothing reads
that folder any more: delete it by hand to reclaim its ~3 GB. This script deletes nothing.

A model counts as cached only when it is complete. A Hugging Face repo needs a completion
record, which this script writes to `<models_dir>/download_manifest.json` once the download
has finished; the repo must also still point at that snapshot, with no partial
(*.incomplete) blob left. Re-running the download over a complete but unrecorded repo only
re-checks its files with the Hub. The Thai word list must have its released size.

Gated models (pyannote) need a Hugging Face token (the config's `hf_token_env` variable,
HF_TOKEN by default, or a token saved with `hf auth login`) and the model terms accepted on
huggingface.co once. Approximate sizes are listed so you can plan the download.

Exit status: 0 when every requested model is ready; 1 when any was skipped or failed
(`--check`: when any required model is not ready).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

try:
    from audioanalizer.config import Config
except ModuleNotFoundError:  # a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from audioanalizer.config import Config
from audioanalizer import laughter
from audioanalizer.text import thai

GROUPS = ("required", "optional", "stage2")
MANIFEST_NAME = "download_manifest.json"

# A Whisper repo on the Hub holds the same weights several times (openai/whisper-large-v3:
# model.safetensors, pytorch_model.bin, flax_model.msgpack, fp32 shards of both). transformers
# loads model.safetensors (or its shards, model-0000x-of-0000n.safetensors + index), the
# configs and the tokenizer files; "model.fp32-*" shards and *.bin / *.msgpack / *.onnx /
# *.h5 / README.md match none of these patterns.
WHISPER_ALLOW_PATTERNS = ("*.json", "*.txt", "model.safetensors", "model-*-of-*.safetensors")

# Model status. Only CACHED is ready; EXTERNAL is expected, not a failure.
CACHED = "cached"
MISSING = "missing"
INCOMPLETE = "incomplete"
NOT_INSTALLED = "package missing"
EXTERNAL = "external"

# Models the shipped configs use, and common alternatives: id -> (approx download MB, note).
# Ids from your own config that are not listed here download all the same; their size
# shows as "?".
KNOWN_MODELS: dict[str, tuple[int, str]] = {
    "pyannote/speaker-diarization-community-1": (
        34,
        (
            "pyannote.audio 4.x pipeline: segmentation, embedding and PLDA in one repo; "
            "CC-BY-4.0; accept its terms on huggingface.co"
        ),
    ),
    "speechbrain/lang-id-voxlingua107-ecapa": (
        86, "spoken language ID, 107 languages, run by audioanalizer.ecapa; Apache-2.0"
    ),
    "ibm-granite/granite-speech-5.0-2b": (
        5050, "STT tier 1: en fr de es pt ja; Apache-2.0"
    ),
    "Qwen/Qwen3-ASR-1.7B-hf": (4090, "STT tier 2: 30 languages incl. ko zh; Apache-2.0"),
    "Qwen/Qwen3-ForcedAligner-0.6B-hf": (
        1850, "word timings for tiers 1-2 (11 languages); Apache-2.0"
    ),
    "openai/whisper-large-v3": (
        3090, "STT tier 3 and last resort, 99 languages (transformers); Apache-2.0"
    ),
    "openai/whisper-large-v3-turbo": (
        1620, "faster Whisper, slightly worse on non-English; MIT"
    ),
    "BUT-FIT/DiCoW_v3_3": (
        3400, "speaker-attributed English STT for conversation (stt.target_speaker); CC-BY-4.0"
    ),
    "convaiinnovations/laya-multilingual": (680, "text sentiment; Apache-2.0"),
    "Jzuluaga/accent-id-commonaccent_ecapa": (
        85, "English accent classifier (16 accents), run by audioanalizer.ecapa; MIT"
    ),
    "MIT/ast-finetuned-audioset-10-10-0.4593": (
        347, "audio events (laughter, applause, music ...): AudioSet tagger; BSD-3-Clause"
    ),
}
# The AST repo holds its weights twice (model.safetensors and pytorch_model.bin): one copy.
AST_ALLOW_PATTERNS = ("*.json", "model.safetensors")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    kind: str  # "hf" | "file" | "bundled" | "external"
    repo: str  # HF repo id, a file URL, a module name or a hint
    group: str  # one of GROUPS
    approx_mb: int | None = None  # None: size unknown
    gated: bool = False
    note: str = ""
    # "hf": fetch only the repo files matching one of these (fnmatch) patterns; None: all
    allow_patterns: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PackageSpec:
    module: str  # import name
    pip_name: str
    extra: str  # "core": a base dependency; else the pyproject extra that declares it
    purpose: str


PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("miniaudio", "miniaudio", "core", "audio decoding (mp3 / wav / flac)"),
    PackageSpec("torch", "torch", "ml", "every model backend"),
    PackageSpec("silero_vad", "silero-vad", "ml", "voice activity detection"),
    PackageSpec("pyannote.audio", "pyannote.audio", "ml", "diarization"),
    PackageSpec("transformers", "transformers", "ml", "Whisper / Granite / Qwen3-ASR / aligner"),
    PackageSpec("laya", "laya", "ml", "text sentiment"),
    PackageSpec("fugashi", "fugashi", "cjk", "Japanese word segmenter"),
    PackageSpec("unidic_lite", "unidic-lite", "cjk", "Japanese dictionary for fugashi"),
    PackageSpec("jieba", "jieba", "cjk", "Chinese word segmenter"),
)


# ---------------------------------------------------------------------- configuration


def resolve_config(config_path: Path | None = None, models_dir: Path | None = None) -> Config:
    """The analyzer config the downloads follow: `config_path` (default: built-in
    defaults), with `models_dir` overriding its models_dir when given."""
    cfg = Config.load(config_path)
    if models_dir is not None:
        cfg = cfg.model_copy(update={"models_dir": models_dir})
    return cfg


def prepare_env(cfg: Config, *, offline: bool) -> None:
    """Point the model caches at cfg.models_dir exactly as the analyzer does
    (Config.apply_env: HF_HUB_CACHE, PYANNOTE_METRICS_ENABLED=0, ...), then allow or forbid
    network access. Call it before huggingface_hub or pyannote is imported: they read these
    variables at import time."""
    cfg.model_copy(update={"offline": offline}).apply_env()
    if not offline:
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.pop(var, None)
        constants = sys.modules.get("huggingface_hub.constants")
        if constants is not None:  # imported already, and maybe set offline by apply_env
            constants.HF_HUB_OFFLINE = False


def _is_local(model_id: str) -> bool:
    """A local model folder (nothing to download), not a Hub repo id."""
    return Path(model_id).is_absolute() or Path(model_id).exists()


def whisper_models(cfg: Config) -> dict[str, str]:
    """Whisper repos `cfg` can load, key -> HF repo id: stt.model (the Whisper tier, the
    last resort and the language-detection fallback), a Whisper tier's own model (tiered
    backend), then the per-language fine-tunes in stt.per_language_models. Local folders
    are left out."""
    stt = cfg.stt
    candidates = [("whisper", stt.model)]
    if stt.backend == "tiered":
        candidates += [
            (f"stt-whisper-{i + 1}", tier.model)
            for i, tier in enumerate(stt.tiers)
            if tier.backend == "whisper" and tier.model
        ]
    candidates += [(f"whisper-{lang}", m) for lang, m in sorted(stt.per_language_models.items())]
    models: dict[str, str] = {}
    for key, model_id in candidates:
        if not _is_local(model_id) and model_id not in models.values():
            models[key] = model_id
    return models


def stt_hf_models(cfg: Config) -> dict[str, str]:
    """Granite / Qwen3-ASR repos the tiered router can load, key -> repo id: each such tier,
    then the forced aligner (only when such a tier exists). Whisper: whisper_models."""
    stt = cfg.stt
    if stt.backend != "tiered":
        return {}
    defaults = {"granite": stt.granite_model, "qwen3-asr": stt.qwen_asr_model}
    models: dict[str, str] = {}
    for i, tier in enumerate(stt.tiers):
        if tier.backend not in defaults:
            continue
        repo = tier.model or defaults[tier.backend]
        key = f"stt-{tier.backend}"
        if repo not in models.values():
            models[key if key not in models else f"{key}-{i + 1}"] = repo
    if models and stt.aligner != "none":
        models["stt-aligner"] = stt.aligner_model
    return models


def _spec(
    key: str, kind: str, repo: str, group: str, allow_patterns: tuple[str, ...] | None = None
) -> ModelSpec:
    """A spec with the size and note of KNOWN_MODELS; pyannote repos are gated on the Hub."""
    approx_mb, note = KNOWN_MODELS.get(repo, (None, ""))
    gated = kind == "hf" and repo.startswith("pyannote/")
    return ModelSpec(key, kind, repo, group, approx_mb, gated, note, allow_patterns)


def model_specs(cfg: Config) -> list[ModelSpec]:
    """Every model `cfg` can load, in download order."""
    specs = [
        ModelSpec("silero-vad", "bundled", "silero_vad", "required", 2,
                  note="weights ship inside the silero-vad pip package; nothing to download"),
        _spec("diarization", "hf", cfg.diarization.model, "required"),
        _spec("lang-id", "hf", cfg.language_id.model, "required"),
    ]
    specs += [_spec(k, "hf", m, "required") for k, m in stt_hf_models(cfg).items()]
    specs += [
        _spec(k, "hf", m, "required", WHISPER_ALLOW_PATTERNS)
        for k, m in whisper_models(cfg).items()
    ]
    ts = cfg.stt.target_speaker
    if cfg.stt.backend != "none" and ts.backend == "dicow" and not _is_local(ts.model):
        # its *.py (model code for transformers 4.55) is never run: not fetched
        specs.append(_spec("stt-target-speaker", "hf", ts.model, "required", WHISPER_ALLOW_PATTERNS))
    specs += [
        _spec("laya", "hf", cfg.text.laya_model, "required"),
        _spec("accent", "hf", cfg.text.accent_model, "optional"),
    ]
    if cfg.audio_events.backend == "ast" and not _is_local(cfg.audio_events.model):
        specs.append(_spec("audio-events", "hf", cfg.audio_events.model, "required", AST_ALLOW_PATTERNS))
    if cfg.audio_events.laughter_backend == "jrgillick":
        specs.append(ModelSpec(
            "laughter", "file", laughter.CHECKPOINT_URL, "required", 10,
            note=("conversational laughter (audio_events): jrgillick/laughter-detection, MIT; "
                  "its checkpoint pinned to a commit and stored as safetensors"),
        ))
    specs += [
        ModelSpec("thai-words", "file", thai.WORDS_URL, "optional", 2,
                  note="Thai word list (PyThaiNLP words_th.txt); CC0-1.0"),
    ]
    specs.append(ModelSpec("stage2-llm", "external", "ollama pull <7-8B Q4 model>", "stage2",
                           4800, note="Stage 2 only; via Ollama, not this script"))
    return specs


# ---------------------------------------------------------------------- cache layout


def hf_repo_dir(models_dir: Path, repo: str) -> Path:
    return models_dir / "hub" / ("models--" + repo.replace("/", "--"))


def pinned_file(spec: ModelSpec) -> tuple[Callable[[Path], Path], int, str,
                                           Callable[[bytes, Path], None] | None]:
    """A "file" spec's (where it is stored, bytes, SHA-256 of the download, converter: the
    downloaded bytes -> the stored file; None: stored as downloaded). Read from the
    modules each time (the tests patch them)."""
    if spec.repo == laughter.CHECKPOINT_URL:
        return (laughter.weights_path, laughter.CHECKPOINT_BYTES, laughter.CHECKPOINT_SHA256,
                laughter.convert_checkpoint)
    return thai.words_path, thai.WORDS_BYTES, thai.WORDS_SHA256, None


def file_path(spec: ModelSpec, models_dir: Path) -> Path:
    """Where a "file" spec is stored."""
    return pinned_file(spec)[0](models_dir)


def allowed(spec: ModelSpec, filename: str) -> bool:
    """Whether the repo file `filename` (a path inside the repo) is fetched for `spec`."""
    patterns = spec.allow_patterns
    return patterns is None or any(fnmatch.fnmatchcase(filename, p) for p in patterns)


def manifest_key(spec: ModelSpec) -> str:
    return f"{spec.kind}:{spec.repo}"


def load_manifest(models_dir: Path) -> dict[str, dict[str, str | None]]:
    """Completion records, manifest_key -> {"revision": HF commit or None}. A missing or
    unreadable manifest is empty (every HF repo then counts as unverified)."""
    path = models_dir / MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def record_complete(models_dir: Path, spec: ModelSpec, revision: str | None = None) -> None:
    """Record that `spec` finished downloading (`revision`: the HF snapshot commit)."""
    manifest = load_manifest(models_dir)
    manifest[manifest_key(spec)] = {"revision": revision}
    path = models_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _hf_status(spec: ModelSpec, models_dir: Path) -> str:
    repo_dir = hf_repo_dir(models_dir, spec.repo)
    if not repo_dir.is_dir():
        return MISSING
    record = load_manifest(models_dir).get(manifest_key(spec))
    revision = record.get("revision") if record else None
    ref = repo_dir / "refs" / "main"
    complete = (
        revision is not None
        and ref.is_file()
        and ref.read_text(encoding="utf-8").strip() == revision
        and (repo_dir / "snapshots" / revision).is_dir()
        and not any((repo_dir / "blobs").glob("*.incomplete"))
    )
    return CACHED if complete else INCOMPLETE


def _file_status(spec: ModelSpec, models_dir: Path) -> str:
    where, nbytes, _sha, convert = pinned_file(spec)
    path = where(models_dir)
    if not path.is_file():
        return MISSING
    if convert is not None:  # written whole through a .part file by the converter
        return CACHED if path.stat().st_size > 0 else INCOMPLETE
    return CACHED if path.stat().st_size == nbytes else INCOMPLETE


def model_status(spec: ModelSpec, models_dir: Path) -> str:
    """CACHED, MISSING, INCOMPLETE, NOT_INSTALLED or EXTERNAL."""
    if spec.kind == "hf":
        return _hf_status(spec, models_dir)
    if spec.kind == "file":
        return _file_status(spec, models_dir)
    if spec.kind == "bundled":
        return CACHED if importlib.util.find_spec(spec.repo) is not None else NOT_INSTALLED
    return EXTERNAL


def is_cached(spec: ModelSpec, models_dir: Path) -> bool:
    return model_status(spec, models_dir) == CACHED


# ---------------------------------------------------------------------- downloads


def hf_token(cfg: Config) -> str | None:
    """The token in cfg.hf_token_env, else one saved with `hf auth login`, else None."""
    token = os.environ.get(cfg.hf_token_env)
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


def _download_hf(spec: ModelSpec, models_dir: Path, token: str | None) -> None:
    from huggingface_hub import snapshot_download

    kwargs = {"cache_dir": str(models_dir / "hub"), "token": token}
    if spec.allow_patterns is not None:
        kwargs["allow_patterns"] = list(spec.allow_patterns)
    snapshot = Path(snapshot_download(spec.repo, **kwargs))
    if spec.allow_patterns is not None and not any(snapshot.glob("*.safetensors")):
        # e.g. an older fine-tune that ships pytorch_model.bin only: not recorded, so it
        # stays "incomplete" instead of failing later when stt loads it offline
        raise RuntimeError(
            f"{spec.repo} has no safetensors weights; this script fetches model.safetensors "
            "only (no pytorch_model.bin pickles). Convert the checkpoint to safetensors and "
            "point the config at that folder"
        )
    # snapshot_download returns only once every file is in place; its folder is the commit.
    record_complete(models_dir, spec, revision=snapshot.name)


def _download_file(spec: ModelSpec, models_dir: Path, token: str | None) -> None:
    """Fetch a pinned file (the Thai word list from a release tag, the laughter detector's
    checkpoint from a commit), check its size and SHA-256, then store it through a .part
    file (or have its converter write the stored file), so an interrupted download never
    looks complete."""
    where, nbytes, sha256, convert = pinned_file(spec)
    path = where(models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(spec.repo, timeout=60) as response:  # a pinned https URL
        data = response.read()
    if len(data) != nbytes:
        raise RuntimeError(f"expected {nbytes} bytes from {spec.repo}, got {len(data)}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"sha256 of {spec.repo} is {digest}, expected {sha256}")
    if convert is not None:
        convert(data, path)
        return
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


# kind -> downloader(spec, models_dir, token); "bundled" and "external" download nothing.
DOWNLOADERS: dict[str, Callable[[ModelSpec, Path, str | None], None]] = {
    "hf": _download_hf,
    "file": _download_file,
}


def _skip_reason(spec: ModelSpec, status: str, token: str | None, cfg: Config) -> str | None:
    """Why `spec` is not downloaded (None: download it)."""
    if status == NOT_INSTALLED:
        return f"the {spec.key} package is not installed: pip install -e \".[ml]\""
    if spec.gated and token is None:
        return (
            f"gated: set ${cfg.hf_token_env} (or run `hf auth login`) and accept the terms "
            f"at https://huggingface.co/{spec.repo}"
        )
    return None


def download_models(specs: list[ModelSpec], cfg: Config, *, token: str | None) -> int:
    """Download every spec that is not ready; print a summary; 0 if all ended ready."""
    models_dir = cfg.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for spec in specs:
        status = model_status(spec, models_dir)
        if status == CACHED:
            print(f"cached       {spec.key}")
            continue
        if status == EXTERNAL:
            print(f"external     {spec.key}: {spec.note}")
            continue
        reason = _skip_reason(spec, status, token, cfg)
        if reason is not None:
            print(f"SKIPPED      {spec.key}: {reason}")
            problems.append(f"{spec.key} (skipped)")
            continue
        size = f"~{spec.approx_mb} MB" if spec.approx_mb is not None else "size unknown"
        print(f"downloading  {spec.key} {spec.repo} ({size})")
        try:
            DOWNLOADERS[spec.kind](spec, models_dir, token)
        # A download can fail in library-specific ways (requests / httpx / urllib transport
        # errors, HfHubHTTPError, a repo without safetensors). Each is reported, the other
        # models still download, and the exit status says the run failed.
        except Exception as e:  # noqa: BLE001
            print(f"FAILED       {spec.key}: {type(e).__name__}: {e}")
            problems.append(f"{spec.key} (failed)")
            continue
        after = model_status(spec, models_dir)
        if after == CACHED:
            print(f"ok           {spec.key}")
        else:
            print(f"FAILED       {spec.key}: download finished but the model is {after}")
            problems.append(f"{spec.key} ({after})")
    if problems:
        print(f"\nNOT READY: {', '.join(problems)}")
        return 1
    print("\ndone: every requested model this script handles is ready")
    return 0


# ---------------------------------------------------------------------- reports


def list_models(specs: list[ModelSpec], only: str | None) -> None:
    total = 0
    print(f"{'key':28} {'group':9} {'~MB':>6}  id")
    for m in specs:
        if only and m.group != only:
            continue
        total += m.approx_mb or 0
        size = str(m.approx_mb) if m.approx_mb is not None else "?"
        flag = " (gated)" if m.gated else ""
        print(f"{m.key:28} {m.group:9} {size:>6}  {m.repo}{flag}")
        if m.note:
            print(f"{'':28} {'':9} {'':6}  - {m.note}")
    print(f"\ntotal ~{total} MB")


def package_status(
    pkg: PackageSpec, importer: Callable[[str], object] = importlib.import_module
) -> str:
    """'importable', or why the package cannot be used (missing or broken)."""
    try:
        importer(pkg.module)
    # A diagnostic: whatever an import raises (ImportError, a torch DLL's OSError, the
    # AttributeError of a version mismatch between packages ...) means the package cannot
    # be used, and is reported, not raised.
    except Exception as e:  # noqa: BLE001
        return f"not importable ({type(e).__name__}: {e})"
    return "importable"


def check(
    specs: list[ModelSpec],
    models_dir: Path,
    importer: Callable[[str], object] = importlib.import_module,
) -> int:
    """Report each model's status and whether each backend package imports. Run after
    prepare_env(offline=True), so that importing a package fetches nothing and pyannote's
    telemetry is off. 0 when every required model is cached."""
    print(f"models dir: {models_dir.resolve()}")
    for m in specs:
        print(f"{model_status(m, models_dir):22} {m.group:9} {m.key}  ({m.repo})")
    print("\npackages:")
    for pkg in PACKAGES:
        where = "(core)" if pkg.extra == "core" else f"[{pkg.extra}]"
        status = package_status(pkg, importer)
        print(f"  {pkg.pip_name:16} {where:7} {pkg.purpose:40} {status}")
    required = [m for m in specs if m.group == "required"]
    return 0 if all(model_status(m, models_dir) == CACHED for m in required) else 1


# ---------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", action="store_true", help="list models and sizes, download nothing")
    ap.add_argument("--only", choices=GROUPS, help="restrict to a group")
    ap.add_argument("--all", action="store_true", help="download required + optional")
    ap.add_argument("--check", action="store_true",
                    help="report which models are cached and which packages import")
    ap.add_argument("--config", type=Path, help="analyzer config YAML (default: built-in)")
    ap.add_argument("--models-dir", type=Path, help="override the config's models_dir")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = resolve_config(args.config, args.models_dir)
    specs = model_specs(cfg)
    if args.check:
        prepare_env(cfg, offline=True)
        return check([m for m in specs if not args.only or m.group == args.only], cfg.models_dir)
    if args.list or not (args.all or args.only):
        list_models(specs, args.only)
        return 0
    groups = {"required", "optional"} if args.all else {args.only}
    prepare_env(cfg, offline=False)
    print(f"models dir: {cfg.models_dir.resolve()}")
    return download_models([m for m in specs if m.group in groups], cfg, token=hf_token(cfg))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
