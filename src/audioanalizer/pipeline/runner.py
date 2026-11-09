"""Runs stages in order and assembles the final AnalysisOutput.

Only ingest may abort a run (no audio, no analysis). Any other stage that raises is
reported as STAGE_FAILED and the run goes on: the stage's outputs keep their empty
defaults, which every later stage already handles (a skipped backend looks the same), so
the JSON is still written with everything else that was computed.
"""

from __future__ import annotations

import gc
import sys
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


def _free_memory() -> None:
    """After a failed stage: drop its garbage and, when torch is loaded, cached CUDA blocks
    (an out-of-memory error must not starve the next stage)."""
    gc.collect()
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        cuda.empty_cache()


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

    cfg.apply_env()
    ctx = Context(config=cfg, input_path=Path(input_path))
    ctx.device = _resolve_device(cfg)
    t0 = time.perf_counter()

    stage_times: dict[str, float] = {}
    for st in stages:
        t_stage = time.perf_counter()
        if st.name == "ingest":
            st(ctx)
        else:
            try:
                st(ctx)
            except Exception as exc:  # noqa: BLE001 - one stage must not cost the whole run
                ctx.warn("STAGE_FAILED", f"{st.name}: {type(exc).__name__}: {exc}")
                _free_memory()
        stage_times[st.name] = round(time.perf_counter() - t_stage, 3)

    elapsed = time.perf_counter() - t0
    analysis = S.AnalysisInfo(
        analyzer_version=__version__,
        created_at=datetime.now(UTC),
        processing_time_sec=round(elapsed, 3),
        stage_times_sec=stage_times,
        device=ctx.device,  # type: ignore[arg-type]
        pipeline=ctx.pipeline_info,
        warnings=ctx.warnings,
        thresholds=cfg.thresholds.model_dump(),
        main_speaker_weights=cfg.main_speaker_weights.model_dump(),
        omitted=[name for name, keep in (("timeline", cfg.include_timeline),
                                         ("words", cfg.include_words)) if not keep],
    )
    return assemble.build_output(ctx, analysis)
