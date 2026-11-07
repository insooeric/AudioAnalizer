"""CLI: audioanalizer analyze input.mp3 -o out.json"""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def analyze(
    input: Path = typer.Argument(..., exists=True, readable=True, help="Input mp3"),
    output: Path = typer.Option(None, "-o", "--output", help="Output JSON (default: stdout)"),
    config: Path = typer.Option(None, "-c", "--config", help="YAML config"),
    no_timeline: bool = typer.Option(False, help="Omit the timeline block"),
    no_words: bool = typer.Option(False, help="Omit word-level transcript"),
):
    from audioanalizer.config import Config
    from audioanalizer.pipeline import run

    cfg = Config.load(config)
    if no_timeline:
        cfg.include_timeline = False
    if no_words:
        cfg.include_words = False

    result = run(input, cfg)
    text = result.model_dump_json(indent=2, by_alias=True)
    if output:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {output}")
    else:
        typer.echo(text)


@app.command()
def schema(output: Path = typer.Option(None, "-o", "--output")):
    """Emit the JSON Schema for AnalysisOutput."""
    import json

    from audioanalizer.schema import AnalysisOutput

    text = json.dumps(AnalysisOutput.model_json_schema(by_alias=True), indent=2, ensure_ascii=False)
    if output:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {output}")
    else:
        typer.echo(text)


if __name__ == "__main__":
    app()
