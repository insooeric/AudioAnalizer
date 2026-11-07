"""Decode mp3 -> float32 mono 16 kHz, collect file metadata."""

from __future__ import annotations

import subprocess

import numpy as np

from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S

TARGET_SR = 16000


class Ingest:
    name = "ingest"
    requires: tuple[str, ...] = ()
    provides = ("audio", "input_info")

    def __call__(self, ctx: Context) -> None:
        from audioanalizer.pipeline.runner import sha256_of

        path = ctx.input_path
        meta = _probe(path)
        ctx.audio = _decode_mono(path, TARGET_SR)
        ctx.sample_rate = TARGET_SR
        ctx.input_info = S.InputInfo(
            file_name=path.name,
            sha256=sha256_of(path),
            format=meta.get("format_name", path.suffix.lstrip(".")),
            duration_sec=float(meta.get("duration", len(ctx.audio) / TARGET_SR)),
            sample_rate_hz=int(meta.get("sample_rate", TARGET_SR)),
            channels=int(meta.get("channels", 1)),
            bitrate_kbps=int(meta["bit_rate"]) // 1000 if meta.get("bit_rate") else None,
            tags=S.Tags(
                title=meta.get("tags", {}).get("title"),
                artist=meta.get("tags", {}).get("artist"),
                date=meta.get("tags", {}).get("date"),
            ),
        )


def _probe(path) -> dict:
    """ffprobe -> flat dict. Returns {} if ffprobe is unavailable."""
    import json

    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            capture_output=True, text=True, check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}
    j = json.loads(out)
    fmt = j.get("format", {})
    stream = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {
        "format_name": fmt.get("format_name", "").split(",")[0],
        "duration": fmt.get("duration"),
        "bit_rate": fmt.get("bit_rate"),
        "sample_rate": stream.get("sample_rate"),
        "channels": stream.get("channels"),
        "tags": {k.lower(): v for k, v in fmt.get("tags", {}).items()},
    }


def _decode_mono(path, sr: int) -> np.ndarray:
    """Decode with ffmpeg to raw float32 PCM. Avoids librosa/audioread version drift."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()
