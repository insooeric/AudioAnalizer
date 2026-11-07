import pytest

from audioanalizer.pipeline.runner import _check_order
from audioanalizer.pipeline.stages import DEFAULT_STAGES


def test_default_stage_order_is_valid():
    _check_order(list(DEFAULT_STAGES))


def test_missing_dependency_is_rejected():
    stages = [s for s in DEFAULT_STAGES if s.name != "ingest"]
    with pytest.raises(ValueError, match="requires"):
        _check_order(stages)
