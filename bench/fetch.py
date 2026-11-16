"""Download the benchmark data (run on the MSI; about 25 GB with GigaSpeech and SPGISpeech).

    python bench/fetch.py [--data D:\\aa-bench] [--sets librispeech ami fleurs ...]

- ESB test sets (Open ASR Leaderboard): hf-audio/esb-datasets-test-only-sorted parquet
- FLEURS test for the languages the pipeline routes (google/fleurs; --fleurs picks others, e.g.
  ka_ge ta_in gl_es, the out-of-domain set of the Georgian, Tamil and Galician fine-tunes)
- VoxPopuli test in German, Spanish, French and Italian (facebook/voxpopuli parquet, about
  1 GB each): European Parliament speeches, the non-English sets that are not read text
- AMI meetings (Mix-Headset wav) and the AMI manual annotations 1.6.2 (University of
  Edinburgh mirror)
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ESB = ["librispeech", "voxpopuli", "earnings22", "ami", "tedlium", "gigaspeech", "spgispeech"]
FLEURS = ["en_us", "ja_jp", "cmn_hans_cn", "ko_kr", "es_419", "fr_fr", "de_de", "pt_br", "it_it"]
VOXPOPULI = ["de", "es", "fr", "it"]
AMI_MEETINGS = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]
AMI_BASE = "https://groups.inf.ed.ac.uk/ami"


def fetch_esb(data: Path, configs: list[str]) -> None:
    from huggingface_hub import HfApi, snapshot_download

    repo = "hf-audio/esb-datasets-test-only-sorted"
    files = [s.rfilename for s in HfApi().dataset_info(repo).siblings]
    for cfg in configs:
        if not any(f.startswith(cfg + "/") for f in files):
            print(f"esb {cfg}: not in {repo}")
            continue
        snapshot_download(repo, repo_type="dataset", allow_patterns=[cfg + "/*"], local_dir=data / "esb")
        print(f"esb {cfg}: ok")


def fetch_fleurs(data: Path, langs: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    base = data / "fleurs"
    for lang in langs:
        out = base / f"{lang}_test"
        if out.is_dir():
            continue
        for f in (f"data/{lang}/test.tsv", f"data/{lang}/audio/test.tar.gz"):
            hf_hub_download("google/fleurs", f, repo_type="dataset", local_dir=base)
        with tarfile.open(base / "data" / lang / "audio" / "test.tar.gz") as tf:
            tf.extractall(out, filter="data")
        print(f"fleurs {lang}: ok")


def fetch_voxpopuli(data: Path, langs: list[str]) -> None:
    from huggingface_hub import snapshot_download

    for lang in langs:
        snapshot_download("facebook/voxpopuli", repo_type="dataset",
                          allow_patterns=[f"{lang}/test-*.parquet"], local_dir=data / "voxpopuli")
        print(f"voxpopuli {lang}: ok")


def fetch_ami(data: Path, meetings: list[str]) -> None:
    base = data / "ami"
    base.mkdir(parents=True, exist_ok=True)
    for m in meetings:
        wav = base / f"{m}.Mix-Headset.wav"
        if not wav.exists():
            urllib.request.urlretrieve(f"{AMI_BASE}/AMICorpusMirror/amicorpus/{m}/audio/{wav.name}", wav)
        print(f"ami {m}: {wav.stat().st_size / 1e6:.0f} MB")
    zpath = base / "ami_public_manual_1.6.2.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(f"{AMI_BASE}/AMICorpusAnnotations/{zpath.name}", zpath)
    if not (base / "manual").is_dir():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(base / "manual")
    print("ami annotations: ok")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path(r"D:\aa-bench"))
    ap.add_argument("--sets", nargs="*", default=["esb", "fleurs", "voxpopuli", "ami"])
    ap.add_argument("--esb", nargs="*", default=ESB)
    ap.add_argument("--fleurs", nargs="*", default=FLEURS)
    args = ap.parse_args(argv)
    os.environ.pop("HF_HUB_OFFLINE", None)
    if "esb" in args.sets:
        fetch_esb(args.data, args.esb)
    if "fleurs" in args.sets:
        fetch_fleurs(args.data, args.fleurs)
    if "voxpopuli" in args.sets:
        fetch_voxpopuli(args.data, VOXPOPULI)
    if "ami" in args.sets:
        fetch_ami(args.data, AMI_MEETINGS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
