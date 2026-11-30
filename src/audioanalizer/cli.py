"""CLI: audioanalizer analyze input.mp3 -o out.json  (mp4 and other video files work too)"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NoReturn

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def analyze(
    input: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True,
        help="Input audio (mp3, wav, m4a, ...) or video (mp4, mkv, webm, mov). "
        "A video's audio track is converted to mp3 first; its frames are not analyzed.",
    ),
    output: Path = typer.Option(None, "-o", "--output", help="Output JSON (default: stdout)"),
    config: Path = typer.Option(None, "-c", "--config", help="YAML config"),
    no_timeline: bool = typer.Option(False, help="Omit the timeline block"),
    no_words: bool = typer.Option(False, help="Omit word-level transcript"),
    keep_mp3: Path = typer.Option(
        None, "--keep-mp3",
        help="Video input only: save the extracted mp3 here (a *.mp3 file, else a folder)",
    ),
):
    _quiet_libraries()
    if config is not None and not config.is_file():
        _fail(f"config file not found: {config}")
    if output is not None and output.is_dir():  # checked before the analysis, not after it
        _fail(f"-o {output} is a folder; give a file name such as {output / 'out.json'}")
    from audioanalizer import _torchahead

    _torchahead.start()  # beside the imports below and the reading of the audio
    from audioanalizer.config import Config
    from audioanalizer.media import MediaError
    from audioanalizer.pipeline import run

    try:
        cfg = Config.load(config)
    except Exception as exc:  # noqa: BLE001 - YAML syntax, pydantic validation, unreadable file
        _fail(f"bad config {config}: {exc}")
    if no_timeline:
        cfg.include_timeline = False
    if no_words:
        cfg.include_words = False
    if keep_mp3 is not None:
        cfg.keep_mp3 = keep_mp3
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = run(input, cfg, single=True)  # the process's only analysis
    except MediaError as exc:
        _fail(str(exc))
    text = result.model_dump_json(indent=2, by_alias=True)
    if output:
        try:
            _write_whole(output, text)
        except OSError as exc:  # the analysis is not thrown away for a locked file
            fallback = input.with_name(input.stem + ".analysis.json")
            _write_whole(fallback, text)
            _fail(f"could not write {output} ({exc}); the result is in {fallback}")
        typer.echo(f"wrote {output}")
    else:
        # UTF-8 whatever the console code page: Korean text in a redirected stdout
        sys.stdout.buffer.write(text.encode("utf-8") + b"\n")
        sys.stdout.flush()
    # The process ends with this: what is alive at its exit is left out of the full collections
    # the interpreter makes on its way out (review LME-08 / RUN-06: each walks every object of
    # every import, about 600,000 after a GPU run). Nothing is lost: the output is written.
    # At exit (atexit runs before those collections), so a process that calls this command and
    # goes on (a test runner) is not left with its objects frozen.
    import atexit
    import gc

    atexit.register(gc.freeze)


def _write_whole(path: Path, text: str) -> None:
    """Write `text` to `path` whole or not at all (review LOS-14): into a file beside it,
    then renamed over it, so a full disk or a kill midway never leaves half a JSON where a
    reader expects a whole one, and never costs the file that was there. The same bytes as
    Path.write_text (the platform's newlines)."""
    import os

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _quiet_libraries() -> None:
    """Keep the console to this run: the libraries' deprecation and reproducibility notices
    (torch.jit, pyannote's TF32 note, transformers' generation_config) and weight-loading
    progress bars say nothing about the result; the analyzer's own findings are the
    JSON's warnings. -W / PYTHONWARNINGS still take precedence."""
    import logging
    import os
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # read when hub loads
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)  # "triton not found"
    if sys.warnoptions:
        return
    for category in (FutureWarning, DeprecationWarning):
        warnings.filterwarnings("ignore", category=category)
    warnings.filterwarnings("ignore", module=r"pyannote(\.|$)")
    warnings.filterwarnings("ignore", message=r".*TensorFloat-32")


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(2)


@app.command()
def models(check: bool = typer.Option(False, "--check", help="Report which weights are cached")):
    """List the models the pipeline uses (sizes) or check which are already downloaded."""
    import runpy
    import sys

    from audioanalizer.config import PROJECT_ROOT

    script = PROJECT_ROOT / "scripts" / "download_models.py"
    sys.argv = [str(script), "--check" if check else "--list"]
    runpy.run_path(str(script), run_name="__main__")


@app.command()
def schema(output: Path = typer.Option(None, "-o", "--output")):
    """Emit the JSON Schema for AnalysisOutput."""
    import json

    from audioanalizer.schema import AnalysisOutput

    text = json.dumps(AnalysisOutput.model_json_schema(by_alias=True), indent=2, ensure_ascii=False)
    if output:
        _write_whole(output, text)
        typer.echo(f"wrote {output}")
    else:
        typer.echo(text)


@app.command()
def view(
    json_path: Path = typer.Argument(..., help="An analysis JSON (analyze -o)"),
    output: Path = typer.Option(None, "-o", "--output", help="HTML file (default: the JSON's name, .html)"),
    audio: Path = typer.Option(None, "--audio", help="Audio the page plays (default: the analysed file beside the JSON; it can also be opened from the page)"),
):
    """Write an offline HTML view of an analysis: every speaker's, segment's and word's emotion."""
    from audioanalizer import viewer

    if not json_path.is_file():
        _fail(f"no such file: {json_path}")
    out = viewer.write(json_path, output, audio)
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
