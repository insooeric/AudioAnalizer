"""bench/score_asr.py record filters (one language of a mixed run, sentences read once) and
bench/run_asr.py's session dump."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import run_asr
import score_asr

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, SttSegment, SttWord


def _write(tmp_path: Path, recs: list[dict]) -> Path:
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def _rec(uid: str, session: int, language: str = "de") -> dict:
    return {"id": uid, "session": session, "language": language, "reference": "ein satz",
            "hypothesis": "ein satz", "models": [], "duration_sec": 1.0, "sec": 0.5,
            "error": None}


def test_read_once_drops_every_reading_of_a_sentence_read_twice_in_a_session(tmp_path):
    path = _write(tmp_path, [
        _rec("1868:a.wav", 0), _rec("1868:b.wav", 0),  # read twice in session 0: both go
        _rec("1913:c.wav", 0),
        _rec("1913:d.wav", 1),  # the same sentence in another session: kept
        _rec("AMI_EN2002c_H01", 1, "en"),  # not a FLEURS id: its own sentence
    ])
    kept = [r["id"] for r in score_asr.read_records(path, read_once=True)]
    assert kept == ["1913:c.wav", "1913:d.wav", "AMI_EN2002c_H01"]
    assert len(score_asr.read_records(path)) == 5


def test_language_keeps_one_side_of_a_mixed_run(tmp_path):
    path = _write(tmp_path, [_rec("1:a.wav", 0, "it"), _rec("AMI_x", 0, "en"),
                             _rec("2:b.wav", 0, "it")])
    assert [r["id"] for r in score_asr.read_records(path, language="en")] == ["AMI_x"]
    assert score_asr.sentence_id("1868:a.wav@babble10") == "1868"


def test_the_dump_holds_each_segment_with_its_words_and_the_timed_warnings(tmp_path):
    ctx = Context(config=Config(), input_path=Path("session0.wav"))
    ctx.stt_segments = [
        SttSegment(4.0, 5.0, "Null anfangen.", "de", None, None,
                   [SttWord("Null", 4.0, 4.4, None), SttWord("anfangen.", 4.4, 5.0, None)],
                   model="whisper"),
        SttSegment(2.0, 3.5, "Aber wir", "de", None, None, [], model="whisper"),
    ]
    ctx.warn("STT_SPARSE_REDECODED", "decoded again", 2.0, 5.0)
    path = tmp_path / "dump.jsonl"
    group = [("a", "de", "Aber wir", None), ("b", "de", "Null anfangen.", None)]
    run_asr.dump_session(path, 3, group, [(2.0, 3.6), (3.9, 5.1)], ctx)
    run_asr.dump_session(path, 4, group, [(2.0, 3.6), (3.9, 5.1)], ctx)
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["session"] for r in recs] == [3, 4]
    assert recs[0]["utterances"] == [{"id": "a", "start": 2.0, "end": 3.6},
                                     {"id": "b", "start": 3.9, "end": 5.1}]
    assert [sg["start"] for sg in recs[0]["segments"]] == [2.0, 4.0]  # in time order
    assert recs[0]["segments"][1]["words"] == [["Null", 4.0, 4.4], ["anfangen.", 4.4, 5.0]]
    assert recs[0]["warnings"] == [{"code": "STT_SPARSE_REDECODED", "start": 2.0, "end": 5.0,
                                    "message": "decoded again"}]


def test_a_mix_of_a_mix_keeps_every_utterance_s_own_language(monkeypatch):
    def fleurs(data, lang_dir, limit, seed):
        lang = lang_dir.split("_")[0]
        return iter([(f"{lang}{i}", lang, "x", None) for i in range(limit)])

    def esb(data, config, split, limit, seed):
        return iter([(f"en{i}", "en", "x", None) for i in range(limit)])

    monkeypatch.setattr(run_asr, "load_fleurs", fleurs)
    monkeypatch.setattr(run_asr, "load_esb", esb)
    items, langs = run_asr.load_items("mix:ko_kr+mix:ja_jp+esb:voxpopuli:test", Path("."), 2, 0)
    assert [it[0] for it in items] == ["ko0", "ja0", "ko1", "en0"]
    assert {it[1] for it in items} == {"mix"}
    assert langs == {"ko0": "ko", "ja0": "ja", "ko1": "ko", "en0": "en"}
