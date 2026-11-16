"""whisper_eval.py --rescore: an output scored again from its stored ref / hyp (2026-11-16, after the
scoring units stopped cutting words at combining marks)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "finetune"))

import whisper_eval

# counts as the old units gave them: combining marks were spaces, so 9 reference units for 3 words
ROWS = [
    {"path": "clips/a.mp3", "ref": "பகைவனுடைய இயல்புகள் யாவை?", "hyp": "பகைவனுடைய ஏல்புகள் யாவை ?",
     "units": 9, "sub": 1, "del": 0, "ins": 0},
    {"path": "clips/b.mp3", "ref": "தமிழ் நாடு", "hyp": "தமிழ் நாடு", "units": 4, "sub": 0, "del": 0, "ins": 0},
]


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "ta-base"
    out.mkdir()
    whisper_eval.write_utts(out / "utts.tsv", ROWS)
    summary = {"locale": "ta", "whisper_lang": "ta", "unit": "wer", "rate": 0.0769, "ci95": [0.0, 0.2],
               "sub": 1, "del": 0, "ins": 0, "ref_units": 13}
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return out


def test_rescore_counts_words_and_keeps_the_old_numbers(tmp_path):
    out = _out(tmp_path)
    report = whisper_eval.rescore(out, tmp_path)
    assert report["clips"] == 2 and report["clips_changed"] == 2
    assert report["before"]["ref_units"] == 13 and report["before"]["rate"] == 0.0769
    assert report["after"]["ref_units"] == 5 and report["after"]["sub"] == 1
    assert report["after"]["rate"] == 0.2
    with open(out / "utts.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
    assert [int(r["units"]) for r in rows] == [3, 2]
    assert rows[0]["hyp"] == ROWS[0]["hyp"]
    assert (out / "utts.before_rescore.tsv").is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["ref_units"] == 5 and summary["before_rescore"]["ref_units"] == 13
    assert json.loads((out / "rescored.json").read_text(encoding="utf-8"))["after"]["ref_units"] == 5


def test_rescore_twice_keeps_the_first_numbers(tmp_path):
    out = _out(tmp_path)
    whisper_eval.rescore(out, tmp_path)
    report = whisper_eval.rescore(out, tmp_path)
    assert report["clips_changed"] == 0
    assert report["before"]["ref_units"] == 13
    with open(out / "utts.before_rescore.tsv", encoding="utf-8") as f:
        assert [int(r["units"]) for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)] == [9, 4]


def test_compare_after_rescore_pairs_word_counts(tmp_path):
    base = _out(tmp_path)
    whisper_eval.rescore(base, tmp_path)
    new = tmp_path / "ta-new"
    new.mkdir()
    rows = [dict(r) for r in ROWS]
    rows[0].update(hyp=rows[0]["ref"], units=3, sub=0)
    rows[1].update(units=2)
    whisper_eval.write_utts(new / "utts.tsv", rows)
    whisper_eval.compare(base, new)
    cmp = json.loads((new / "compare_vs_ta-base.json").read_text(encoding="utf-8"))
    assert cmp["rate_a"] == 0.2 and cmp["rate_b"] == 0.0
