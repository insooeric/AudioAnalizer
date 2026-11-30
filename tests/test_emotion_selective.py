"""Selective voice labels (schema 0.9.0): a voice model's tested thresholds per language, and which stretches
reach them. No torch: the helpers and the loader only (the stage's use of them: test_emotion.py)."""

import json

import numpy as np
import pytest

from audioanalizer import emotion as E
from audioanalizer.pipeline.stages import emotion as M
from audioanalizer.schema import output as S

SEL = {
    "format": E.THRESHOLDS_FORMAT, "targets": [0.95, 0.85], "tier_a_not_measurable": ["vi"],
    "languages": {
        "en": {"tier": "A", "test_clips": 120, "test_speakers": 30, "top1": 0.52, "threshold_0.95": 0.9, "threshold_0.85": 0.6,
               "coverage_0.95": 0.07, "precision_0.95": 0.85, "coverage_0.85": 0.13, "precision_0.85": 0.85},
        "am": {"tier": "B", "test_clips": 40, "top1": 0.7, "threshold_0.95": None, "threshold_0.85": 0.5,
               "coverage_0.95": None, "precision_0.95": None, "coverage_0.85": 0.6, "precision_0.85": 0.86},
    },
}


def test_a_stretch_is_sure_at_the_highest_target_its_top_probability_reaches():
    p = lambda top: np.array([top, 1 - top])
    assert M.confident_at(SEL, "en", p(0.95)) == 0.95
    assert M.confident_at(SEL, "en", p(0.9)) == 0.95  # at the threshold counts
    assert M.confident_at(SEL, "en", p(0.7)) == 0.85
    assert M.confident_at(SEL, "en", p(0.55)) is None
    assert M.confident_at(SEL, "am", p(0.99)) == 0.85  # 95 % never reached: its threshold is None
    assert M.confident_at(SEL, "vi", p(0.99)) is None  # no tests
    assert M.confident_at(None, "en", p(0.99)) is None and M.confident_at(SEL, "en", None) is None
    assert M.confident_at(SEL, None, p(0.99)) is None
    assert M._lang("en-US") == "en" and M._lang("pt_BR") == "pt" and M._lang(None) is None


def test_the_overview_lists_each_language_heard_most_speech_first():
    units = [M._Unit(0, "A", 0.0, 2.0), M._Unit(1, "B", 2.0, 7.0), M._Unit(2, "A", 7.0, 8.0), M._Unit(3, "B", 8.0, 9.5)]
    voice = {k: np.array([0.5, 0.5]) for k in range(4)}
    lang = {0: "en", 1: "am", 2: "vi", 3: "xx"}
    rows = M.selective_overview(SEL, units, voice, lang)
    assert [r.language for r in rows] == ["am", "en", "xx", "vi"]
    am, en, xx, vi = rows
    assert am.measured and am.tier == "B" and am.seconds == pytest.approx(5.0) and am.threshold_95 is None
    assert am.threshold_85 == 0.5 and am.coverage_85 == 0.6 and am.precision_85 == 0.86 and am.test_clips == 40
    assert en.test_top1 == 0.52 and en.test_speakers == 30 and en.threshold_95 == 0.9 and en.precision_95 == 0.85
    assert am.test_speakers is None  # an older file without it
    assert not vi.measured and vi.tier == "A" and vi.test_clips is None  # tier A without a test: not measurable
    assert not xx.measured and xx.tier is None
    assert M.selective_overview(None, units, voice, lang) == [] and M.selective_overview(SEL, units, {}, lang) == []
    # only the stretches the voice model heard count
    assert [r.language for r in M.selective_overview(SEL, units, {0: voice[0]}, lang)] == ["en"]
    S.EmotionOverview(voice_selective=rows)  # the schema takes them


def test_a_model_folder_s_thresholds_file_is_read_and_checked(tmp_path):
    assert E.selective_thresholds(str(tmp_path)) is None
    assert E.selective_thresholds("Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual") is None  # a hub id
    f = tmp_path / E.THRESHOLDS_FILE
    f.write_text(json.dumps(SEL), encoding="utf-8")
    assert E.selective_thresholds(str(tmp_path))["languages"]["en"]["threshold_0.95"] == 0.9
    f.write_text(json.dumps({**SEL, "format": "something-else"}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        E.selective_thresholds(str(tmp_path))
    f.write_text(json.dumps({**SEL, "targets": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="languages or targets"):
        E.selective_thresholds(str(tmp_path))
