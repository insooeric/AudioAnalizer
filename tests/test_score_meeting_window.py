"""bench/score_meeting.py --window: an excerpt of a meeting scored against its part of the reference
(2026-11-16, for 5-minute head-to-heads with Scribe)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import score_meeting


def test_window_keeps_words_by_their_middle_and_moves_times_to_zero():
    words = [(9.0, 9.8, "before", "A"), (9.8, 10.4, "edge_in", "A"), (9.4, 10.2, "edge_out", "B"),
             (12.0, 12.5, "inside", "B"), (19.9, 20.3, "end_in", "A"), (20.0, 20.4, "after", "A")]
    segs = [(8.0, 11.0, "A"), (11.5, 13.0, "B"), (19.0, 25.0, "A"), (30.0, 31.0, "B")]
    w, g = score_meeting.window(words, segs, 10.0, 20.2)
    assert [x[2] for x in w] == ["edge_in", "inside", "end_in"]
    assert abs(w[0][0] + 0.2) < 1e-9 and abs(w[0][1] - 0.4) < 1e-9
    assert abs(w[1][0] - 2.0) < 1e-9 and w[1][3] == "B"
    assert [(round(s, 3), round(e, 3), spk) for s, e, spk in g] == [(0.0, 1.0, "A"), (1.5, 3.0, "B"),
                                                                     (9.0, 10.2, "A")]


def test_score_on_a_window_scores_only_its_words(tmp_path):
    ann = tmp_path / "manual"
    (ann / "words").mkdir(parents=True)
    (ann / "segments").mkdir()
    (ann / "words" / "X.A.words.xml").write_text(
        '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        '<w starttime="1.0" endtime="1.4">hello</w><w starttime="61.0" endtime="61.5">good</w>'
        '<w starttime="61.6" endtime="62.0">morning</w><w starttime="130.0" endtime="130.5">bye</w>'
        '</nite:root>', encoding="utf-8")
    (ann / "segments" / "X.A.segments.xml").write_text(
        '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        '<segment transcriber_start="0.8" transcriber_end="1.6"/>'
        '<segment transcriber_start="60.8" transcriber_end="62.2"/>'
        '<segment transcriber_start="129.8" transcriber_end="130.7"/></nite:root>', encoding="utf-8")
    out = {"input": {"duration_sec": 60.0}, "analysis": {"processing_time_sec": 1.0},
           "transcript": {"segments": [{"speaker_id": "S1", "start_sec": 1.0, "end_sec": 2.0, "text": "good morning",
                                        "words": [{"start_sec": 1.0, "end_sec": 1.5, "text": "good"},
                                                  {"start_sec": 1.6, "end_sec": 2.0, "text": "morning"}]}]},
           "speakers": [{"id": "S1", "active_segments": [{"start_sec": 0.8, "end_sec": 2.2}]}]}
    res = score_meeting.score("X", out, ann, str.lower, (60.0, 120.0))
    assert res["wer"] == 0.0 and res["wer_counts"]["ref"] == 2
    assert res["window_sec"] == [60.0, 120.0]
    assert res["der"]["segments_c0"] == 0.0
