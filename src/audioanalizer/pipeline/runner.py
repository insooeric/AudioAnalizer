"""Runs stages in order and assembles the final AnalysisOutput."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path

from audioanalizer import __version__
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, Stage
from audioanalizer.pipeline.stages import DEFAULT_STAGES, assemble
from audioanalizer.schema import output as S


def _resolve_device(cfg: Config) -> str:
    if cfg.device != "auto":
        return cfg.device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _check_order(stages: list[Stage]) -> None:
    have: set[str] = set()
    for st in stages:
        missing = [r for r in st.requires if r not in have]
        if missing:
            raise ValueError(f"stage '{st.name}' requires {missing} which no earlier stage provides")
        have.update(st.provides)


def run(
    input_path: str | Path,
    config: Config | None = None,
    stages: list[Stage] | None = None,
) -> S.AnalysisOutput:
    cfg = config or Config()
    stages = stages if stages is not None else list(DEFAULT_STAGES)
    _check_order(stages)

    ctx = Context(config=cfg, input_path=Path(input_path))
    ctx.device = _resolve_device(cfg)
    t0 = time.perf_counter()

    for st in stages:
        st(ctx)

    elapsed = time.perf_counter() - t0
    analysis = S.AnalysisInfo(
        analyzer_version=__version__,
        created_at=datetime.now(UTC),
        processing_time_sec=round(elapsed, 3),
        device=ctx.device,  # type: ignore[arg-type]
        pipeline=ctx.pipeline_info,
        warnings=ctx.warnings,
    )
    return assemble.build_output(ctx, analysis)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
