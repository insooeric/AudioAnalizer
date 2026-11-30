"""Enforce the license policy in LICENSES.md on Python packages and model weights.

Allowed: MIT, MIT-0, Apache-2.0, BSD, ISC, PSF, Zlib, BSL-1.0, HPND / MIT-CMU, CC0,
Unlicense and public domain. Anything with GPL / LGPL / AGPL, a non-commercial or
share-alike clause, or an unknown license fails, except the documented exceptions below.

Usage:
    python scripts/check_licenses.py                    # packages installed in this env
    python scripts/check_licenses.py --report r.json    # a pip resolution, nothing installed
    python scripts/check_licenses.py --models           # also the cached model weights

A report for the full stack without installing anything (wheel metadata only):
    python -m pip install --dry-run --ignore-installed --quiet --report r.json ".[ml,cjk]"

Exit status 1 when something violates the policy.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from importlib import metadata
from pathlib import Path

ALLOWED = {
    "MIT", "MIT-0", "MIT-CMU", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD", "0BSD",
    "ISC", "PSF-2.0", "CNRI-Python", "Zlib", "BSL-1.0", "HPND", "CC0-1.0", "Unlicense",
    "Public-Domain",
}

_ALIASES = [  # (regex on the lowercased text, canonical id); first match wins
    (r"^(mit|mit license|expat|the mit license)$", "MIT"),
    (r"^mit[- ]?0$", "MIT-0"),
    (r"^mit[- ]cmu$", "MIT-CMU"),
    ((r"^(apache[- ]?2(\.0)?( license)?|apache software license|"
      r"apache license[, ]*(version )?2\.0)$"),
     "Apache-2.0"),
    (r"^(apache license|apache)$", "Apache-2.0"),
    (r"^(bsd[- ]?2[- ]clause|simplified bsd|freebsd)$", "BSD-2-Clause"),
    ((r"^(bsd[- ]?3[- ]clause|new bsd|modified bsd|3-clause bsd( license)?|"
      r"bsd 3-clause license)$"),
     "BSD-3-Clause"),
    (r"^(bsd|bsd license|bsd-style)$", "BSD"),
    (r"^0bsd$", "0BSD"),
    (r"^(isc|isc license|isc license \(iscl\))$", "ISC"),
    (r"^(psf|psf-2\.0|psfl|python-2\.0|python software foundation license)$", "PSF-2.0"),
    (r"^(zlib|zlib/libpng|zlib license)$", "Zlib"),
    (r"^cnri-python$", "CNRI-Python"),
    (r"^(bsl-1\.0|boost software license 1\.0 \(bsl-1\.0\))$", "BSL-1.0"),
    (r"^(hpnd|historical permission notice and disclaimer \(hpnd\))$", "HPND"),
    (r"^(cc0|cc0-1\.0|cc0 1\.0 universal \(cc0 1\.0\) public domain dedication)$", "CC0-1.0"),
    (r"^(unlicense|the unlicense \(unlicense\))$", "Unlicense"),
    (r"^(public domain|public-domain)$", "Public-Domain"),
    (r"^(mpl-2\.0|mozilla public license 2\.0 \(mpl 2\.0\))$", "MPL-2.0"),
]
_DENIED = re.compile(
    r"gpl|-nc\b|non-?commercial|cc-by-sa|share-?alike|sspl|commons clause|proprietary|eula",
    re.IGNORECASE,
)
_TEXT_HINTS = [  # full license texts pasted into the License field
    ("permission is hereby granted, free of charge", "MIT"),
    ("redistribution and use in source and binary forms", "BSD"),
    ("apache license", "Apache-2.0"),
]

# name pattern -> (license as published, why it is tolerated)
EXCEPTIONS = {
    "certifi": ("MPL-2.0", "CA bundle shipped unmodified; MPL-2.0 is file-level copyleft only"),
    "tqdm": ("MPL-2.0 AND MIT", "shipped unmodified; MPL-2.0 is file-level copyleft only"),
    "pathspec": ("MPL-2.0", "dev only (mypy); shipped unmodified"),
    "nvidia-*": ("NVIDIA EULA", "CUDA runtime redistributables that torch pulls in on Linux"),
    "mkl": ("Intel Simplified Software License", "math runtime torch pulls in; redistributable"),
    "intel-openmp": ("Intel Simplified Software License", "OpenMP runtime for torch"),
    "intel-cmplr-lib-ur": ("Intel Simplified Software License", "runtime for torch"),
    "tbb": ("Apache-2.0", "metadata lists only the Intel license file"),
    "umf": ("Apache-2.0 WITH LLVM-exception", "runtime for torch"),
    "tcmlib": ("Intel Simplified Software License", "runtime for torch"),
    "audioanalizer": ("Proprietary", "this project"),
}

# Packages whose metadata carries no license; checked against their LICENSE file upstream.
KNOWN_LICENSES = {
    "pyannote-*": "MIT",  # pyannote-audio / -core / -database / -metrics / -pipeline
    "pyannoteai-sdk": "MIT",
    "torchcodec": "BSD-3-Clause",
}

# Permissive metadata, but the wheel ships or needs something that is not.
DENY_CONTENT = {
    "soundfile": "its Windows / macOS wheels bundle libsndfile (LGPL-2.1)",
    "av": "its wheels bundle an FFmpeg build with x264 / x265 (GPL)",
    "pythainlp": "the wheel ships CC-BY-SA-4.0 corpora",
    "nagisa": "the bundled model was trained on BCCWJ (no redistribution grant)",
    "omnilingual-asr": "needs kenlm (LGPL-2.1)",
    "speechbrain": "imports soundfile (libsndfile, LGPL-2.1) at start-up",
    "librosa": "pulls in soxr (LGPL-2.1)",
    "faster-whisper": "pulls in av (FFmpeg, GPL build)",
}

# Hugging Face repo -> license of the weights (as on the model card)
MODELS = {
    "moondream/parakeet-ultra": "CC-BY-4.0",  # attribution: NOTICE.md
    "ibm-granite/granite-speech-5.0-2b": "Apache-2.0",
    "ibm-granite/granite-speech-5.0-470m-turboctc": "Apache-2.0",
    "nvidia/canary-1b-v2": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_be_fastconformer_hybrid_large_pc": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_hy_fastconformer_hybrid_large_pc": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_ka_fastconformer_hybrid_large_pc": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_kk_ru_fastconformer_hybrid_large": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/stt_uz_fastconformer_hybrid_large_pc": "CC-BY-4.0",  # attribution: NOTICE.md
    "third-intelligence/Haas-ja-v1.0": "Apache-2.0",
    "nectec/Pathumma-parakeet-rnnt-th-0.6b": "CC-BY-4.0",  # attribution: NOTICE.md
    "Reson8/Rumble-2-Flash": "Apache-2.0",
    "hf-audio/omniasr-ctc-1b-v2": "Apache-2.0",  # attribution: NOTICE.md
    "Horizon-Labs/punctuation-restoration-base": "Apache-2.0",  # attribution: NOTICE.md
    "Qwen/Qwen3-ASR-1.7B-hf": "Apache-2.0",
    "Qwen/Qwen3-ForcedAligner-0.6B-hf": "Apache-2.0",
    "KlangAI/pianissimo-da": "CC-BY-4.0",  # attribution: NOTICE.md
    "KlangAI/pianissimo-sv": "CC-BY-4.0",  # attribution: NOTICE.md
    "ahdrage/norwegian-parakeet": "CC-BY-4.0",  # attribution: NOTICE.md
    "turkish-sa-asr/bitig-large-v1.0": "Apache-2.0",
    "ivrit-ai/whisper-large-v3": "Apache-2.0",
    "openai/whisper-large-v3": "Apache-2.0",
    "openai/whisper-large-v3-turbo": "MIT",
    "pyannote/speaker-diarization-community-1": "CC-BY-4.0",  # attribution: NOTICE.md
    "BUT-FIT/Pandemonium": "CC-BY-4.0",  # attribution: NOTICE.md
    "nvidia/parakeet-tdt-0.6b-v3": "CC-BY-4.0",  # Pandemonium's pieces; attribution: NOTICE.md
    "BUT-FIT/DiCoW_v3_3": "CC-BY-4.0",  # attribution: NOTICE.md
    "speechbrain/lang-id-voxlingua107-ecapa": "Apache-2.0",
    "Jzuluaga/accent-id-commonaccent_ecapa": "MIT",
    "convaiinnovations/laya-multilingual": "Apache-2.0",
    "MIT/ast-finetuned-audioset-10-10-0.4593": "BSD-3-Clause",  # attribution: NOTICE.md
    "Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual": "Apache-2.0",  # attribution: NOTICE.md
    "Horizon-Labs/multilingual-emotions-base": "Apache-2.0",  # attribution: NOTICE.md
    "facebook/w2v-bert-2.0": "MIT",  # emo-voice-v1/v2's second encoder (local folders); attribution: NOTICE.md
}
MODEL_ALLOWED = ALLOWED | {"CC-BY-4.0"}  # attribution only, recorded in NOTICE.md
# Files fetched from a pinned URL (download_models.py) -> license of the source, read by hand
# (no model card to compare against)
PINNED_FILES = {
    "jrgillick/laughter-detection resnet_with_augmentation": "MIT",  # attribution: NOTICE.md
    "AI4Bharat/IndicConformerASR indicconformer_stt_multi_hybrid_rnnt_600m": "MIT",  # attribution: NOTICE.md
    "PyThaiNLP words_th.txt": "CC0-1.0",
}


def canonical(token: str) -> str | None:
    t = token.strip()
    while t.startswith("(") and t.count("(") > t.count(")"):  # unbalanced: from a split
        t = t[1:].strip()
    while t.endswith(")") and t.count(")") > t.count("("):
        t = t[:-1].strip()
    while t.startswith("(") and t.endswith(")"):  # "(MIT)"
        t = t[1:-1].strip()
    t = re.sub(r"\s+", " ", t).lower()
    t = re.sub(r"^license ?:: ?(osi approved ?:: ?)?", "", t)
    t = t.split(" with ")[0].strip()  # "Apache-2.0 WITH LLVM-exception"
    for pattern, cid in _ALIASES:
        if re.match(pattern, t):
            return cid
    return None


def verdict(expr: str) -> tuple[str, str]:
    """('ok' | 'denied' | 'unknown', explanation) for an SPDX-like expression."""
    if not expr.strip():
        return "unknown", "no license metadata"
    alternatives = re.split(r"\s+OR\s+|\s*;\s*", expr.strip())
    reasons = []
    for alt in alternatives:
        parts = re.split(r"\s+AND\s+", alt)
        ids = [canonical(p) for p in parts]
        if all(i in ALLOWED for i in ids):
            return "ok", " AND ".join(ids)
        reasons.append(alt)
    if _DENIED.search(expr):
        return "denied", expr
    return "unknown", " | ".join(reasons)


def license_of(md: dict) -> str:
    """The best license statement in package metadata: the PEP 639 expression, else the
    classifiers (all of them must hold), else the License field."""
    expr = (md.get("license_expression") or "").strip()
    if expr:
        return expr
    classifiers = [c.split("::")[-1].strip() for c in md.get("classifier") or []
                   if c.startswith("License ::")]
    classifiers = [c for c in classifiers if c != "OSI Approved"]
    text = (md.get("license") or "").strip()
    first = text.splitlines()[0].strip() if text else ""
    if classifiers:
        # a short License field can say more than the classifiers (tqdm: classifier MIT,
        # field "MPL-2.0 AND MIT"); both must hold
        tokens = re.split(r"\s+(?:AND|OR)\s+", first) if first and len(first) <= 80 else []
        if tokens and all(canonical(t) or _DENIED.search(t) for t in tokens):
            classifiers.append(f"({first})")
        return " AND ".join(dict.fromkeys(classifiers))
    if first and len(first) <= 80 and canonical(first):
        return first
    low = (text + "\n" + (md.get("license_text") or "")).lower()
    for hint, cid in _TEXT_HINTS:
        if hint in low:
            return cid
    return first[:80]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lookup(table: dict, name: str):
    for pattern, value in table.items():
        if fnmatch.fnmatch(_norm(name), pattern):
            return value
    return None


def installed() -> list[tuple[str, str, dict]]:
    out = []
    for dist in metadata.distributions():
        m = dist.metadata
        md = {"license_expression": m.get("License-Expression"),
              "classifier": m.get_all("Classifier") or [], "license": m.get("License")}
        texts = []
        for file_name in m.get_all("License-File") or []:
            for candidate in (f"licenses/{file_name}", file_name):
                text = dist.read_text(candidate)
                if text:
                    texts.append(text[:4000])
                    break
        md["license_text"] = "\n".join(texts)
        out.append((m["Name"], dist.version, md))
    return out


def from_report(path: Path) -> list[tuple[str, str, dict]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return [(i["metadata"]["name"], i["metadata"]["version"], i["metadata"])
            for i in report["install"]]


def check_packages(packages: list[tuple[str, str, dict]]) -> int:
    bad = 0
    seen = set()
    rows = []
    for name, version, md in sorted(packages, key=lambda p: _norm(p[0])):
        if _norm(name) in seen:
            continue
        seen.add(_norm(name))
        lic = license_of(md) or _lookup(KNOWN_LICENSES, name) or ""
        status, detail = verdict(lic)
        exc = _lookup(EXCEPTIONS, name)
        if status != "ok" and exc is not None:
            status, detail = "exception", f"{exc[0]}: {exc[1]}"
        content = _lookup(DENY_CONTENT, name)
        if content is not None:
            status, detail = "denied", content
        if status in ("denied", "unknown"):
            bad += 1
        rows.append((status, name, version, detail if status != "ok" else lic))
    width = max((len(r[1]) for r in rows), default=10)
    for status, name, version, detail in rows:
        mark = {"ok": "  ", "exception": "~ ", "denied": "X ", "unknown": "? "}[status]
        print(f"{mark}{name:<{width}} {version:<14} {detail}")
    print(f"\n{len(rows)} packages; {bad} violate the policy"
          + (" (X: denied, ?: unknown — remove it or review and list it in EXCEPTIONS)"
             if bad else ""))
    return bad


def check_models(models_dir: Path) -> int:
    bad = 0
    hub = models_dir / "hub"
    print(f"\nmodel weights (cache: {hub})")
    for repo, expected in MODELS.items():
        ok = expected in MODEL_ALLOWED
        snap = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
        cards = sorted(snap.glob("*/README.md")) if snap.is_dir() else []
        found = None
        if cards:
            m = re.search(r"^license:\s*(\S+)", cards[-1].read_text(encoding="utf-8",
                                                                     errors="replace"), re.MULTILINE)
            found = m.group(1).strip("\"'") if m else None
        if found and found.lower() != expected.lower():
            ok = False
        bad += not ok
        state = "not cached" if not snap.is_dir() else f"card says {found or '?'}"
        print(f"{'  ' if ok else 'X '}{repo:<45} {expected:<11} {state}")
    for name, expected in PINNED_FILES.items():
        ok = expected in MODEL_ALLOWED
        bad += not ok
        print(f"{'  ' if ok else 'X '}{name:<45} {expected:<11} pinned file (license read by hand)")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, action="append",
                    help="pip --report JSON to check instead of this environment")
    ap.add_argument("--models", action="store_true", help="also check the cached model cards")
    ap.add_argument("--models-dir", type=Path, default=None)
    args = ap.parse_args()
    packages = []
    if args.report:
        for r in args.report:
            packages.extend(from_report(r))
    else:
        packages = installed()
    bad = check_packages(packages)
    if args.models:
        if args.models_dir is None:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            from audioanalizer.config import default_models_dir

            args.models_dir = default_models_dir()
        bad += check_models(args.models_dir)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
