"""The runner freezes the collector's objects at the STT stage's start and unfreezes them at the
run's end (runner._freeze_gc)."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline import runner as R
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.stages import DEFAULT_STAGES
from tests.synth import natural_conversation


class _ArrayIngest:
    name = "ingest"
    requires: tuple[str, ...] = ()
    provides = ("audio", "input_info")

    def __init__(self, audio: np.ndarray, sr: int):
        self.audio, self.sr = audio, sr

    def __call__(self, ctx: Context) -> None:
        from audioanalizer.schema import output as S

        ctx.audio = self.audio
        ctx.sample_rate = self.sr
        ctx.input_info = S.InputInfo(
            file_name="synthetic.wav", sha256="0" * 64, format="wav",
            duration_sec=len(self.audio) / self.sr, sample_rate_hz=self.sr, channels=1,
        )


class _Watch:
    """A stage as it is, noting the frozen count when it runs (and raising `stop` if given)."""

    def __init__(self, inner, seen: dict[str, int], stop: BaseException | None = None):
        self._inner, self._seen, self._stop = inner, seen, stop

    def __getattr__(self, key):
        return getattr(self._inner, key)

    def __call__(self, ctx: Context) -> None:
        self._seen[self._inner.name] = gc.get_freeze_count()
        if self._stop is not None:
            raise self._stop
        self._inner(ctx)


class _Thresholds(_Watch):
    """_Watch that notes the collector's thresholds instead."""

    def __call__(self, ctx: Context) -> None:
        self._seen[self._inner.name] = gc.get_threshold()
        if self._stop is not None:
            raise self._stop
        self._inner(ctx)


class _Stop(BaseException):
    """Not an Exception: the runner does not take it as a stage's failure."""


def _stages(seen: dict, stop_at: str | None = None, watch=None) -> list:
    audio, _, _ = natural_conversation()
    names = [st.name for st in DEFAULT_STAGES]
    k = names.index(R._FREEZE_BEFORE)
    out = [_ArrayIngest(audio, 16000)]
    for st in DEFAULT_STAGES[1:]:
        if st.name in (names[k - 1], R._FREEZE_BEFORE):
            out.append((watch or _Watch)(st, seen, _Stop() if st.name == stop_at else None))
        else:
            out.append(st)
    return out


def _comparable(out) -> dict:
    d = out.model_dump(mode="json")
    for key in ("processing_time_sec", "stage_times_sec", "created_at"):
        d["analysis"].pop(key)
    return d


# More than the collector itself holds frozen: from Python 3.12 on it moves the immortal objects it
# meets there (gc.c update_refs; 377 of them on the MSI in a whole test session), the run's are
# tens of thousands
_FEW = 5000


@pytest.fixture
def unfrozen():
    gc.unfreeze()
    yield
    gc.unfreeze()


def test_frozen_from_the_stt_stage_and_unfrozen_after(unfrozen, monkeypatch):
    monkeypatch.delenv(R.GC_FREEZE_ENV, raising=False)
    seen: dict[str, int] = {}
    stages = _stages(seen)
    before = stages[[getattr(s, "name", "") for s in stages].index(R._FREEZE_BEFORE) - 1].name
    out = R.run(Path("synthetic.wav"), Config.model_free(), stages)
    assert seen[before] < _FEW
    assert seen[R._FREEZE_BEFORE] > _FEW  # the run's objects, frozen
    assert gc.get_freeze_count() < _FEW
    assert out.schema_version


def test_off_from_the_environment_leaves_the_collector_alone(unfrozen, monkeypatch):
    monkeypatch.setenv(R.GC_FREEZE_ENV, "0")
    seen: dict[str, int] = {}
    R.run(Path("synthetic.wav"), Config.model_free(), _stages(seen))
    assert seen[R._FREEZE_BEFORE] < _FEW
    assert gc.get_freeze_count() < _FEW


def test_the_output_is_the_same_frozen_or_not(unfrozen, monkeypatch):
    monkeypatch.setenv(R.GC_FREEZE_ENV, "0")
    off = R.run(Path("synthetic.wav"), Config.model_free(), _stages({}))
    monkeypatch.setenv(R.GC_FREEZE_ENV, "1")
    on = R.run(Path("synthetic.wav"), Config.model_free(), _stages({}))
    assert _comparable(on) == _comparable(off)


def test_a_run_that_ends_early_after_the_freeze_still_unfreezes(unfrozen, monkeypatch):
    monkeypatch.delenv(R.GC_FREEZE_ENV, raising=False)
    seen: dict[str, int] = {}
    with pytest.raises(_Stop):
        R.run(Path("synthetic.wav"), Config.model_free(), _stages(seen, stop_at=R._FREEZE_BEFORE))
    assert seen[R._FREEZE_BEFORE] > _FEW
    assert gc.get_freeze_count() < _FEW


def test_full_collections_are_held_off_until_the_freeze_and_restored(unfrozen, monkeypatch):
    monkeypatch.delenv(R.GC_FREEZE_ENV, raising=False)
    old = gc.get_threshold()
    seen: dict = {}
    stages = _stages(seen, watch=_Thresholds)
    before = stages[[getattr(s, "name", "") for s in stages].index(R._FREEZE_BEFORE) - 1].name
    R.run(Path("synthetic.wav"), Config.model_free(), stages)
    assert seen[before] == (*old[:2], R._NO_FULL_GC, *old[3:])  # the front: no full collection
    assert seen[R._FREEZE_BEFORE] == old  # from the freeze on: as before
    assert gc.get_threshold() == old


@pytest.mark.parametrize("stop_at", ["before", R._FREEZE_BEFORE])
def test_a_run_that_ends_early_restores_the_thresholds(unfrozen, monkeypatch, stop_at):
    monkeypatch.delenv(R.GC_FREEZE_ENV, raising=False)
    old = gc.get_threshold()
    names = [st.name for st in DEFAULT_STAGES]
    stop = names[names.index(R._FREEZE_BEFORE) - 1] if stop_at == "before" else stop_at
    with pytest.raises(_Stop):
        R.run(Path("synthetic.wav"), Config.model_free(),
              _stages({}, stop_at=stop, watch=_Thresholds))
    assert gc.get_threshold() == old and gc.get_freeze_count() < _FEW


def test_off_from_the_environment_leaves_the_thresholds_alone(unfrozen, monkeypatch):
    monkeypatch.setenv(R.GC_FREEZE_ENV, "0")
    old = gc.get_threshold()
    seen: dict = {}
    R.run(Path("synthetic.wav"), Config.model_free(), _stages(seen, watch=_Thresholds))
    assert set(seen.values()) == {old}
