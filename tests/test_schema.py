import json
from pathlib import Path

from audioanalizer.schema import SCHEMA_VERSION, AnalysisOutput

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "schema" / "analysis_output.example.json"


def test_example_validates():
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    out = AnalysisOutput.model_validate(data)
    assert out.schema_version == SCHEMA_VERSION
    assert out.main_speaker_candidates[0].rank == 1
    assert out.speakers[0].id == "SPK_00"


def test_roundtrip_preserves_aliases():
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    out = AnalysisOutput.model_validate(data)
    dumped = json.loads(out.model_dump_json(by_alias=True))
    assert dumped["conversation"]["turn_transitions"][0]["from"] == "SPK_00"


def test_json_schema_generates():
    schema = AnalysisOutput.model_json_schema(by_alias=True)
    assert "main_speaker_candidates" in schema["properties"]
