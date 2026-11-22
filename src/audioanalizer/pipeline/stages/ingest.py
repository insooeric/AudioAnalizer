"""Ingest: an audio or video file -> float32 mono 16 kHz, plus facts about the file.

Audio files are decoded directly. A file with a video stream (mp4, mkv, webm, mov)
first has its audio track re-encoded to a temporary mp3 with Windows' own MP3 encoder,
and that mp3 is what gets decoded and analyzed (see audioanalizer.media; no FFmpeg).
The mp3 is deleted afterwards unless config.keep_mp3 names a path to keep it at.

Stereo sources are decoded as two channels so the inter-channel correlation can be
measured before the downmix; audio_quality reports it.

Loudness, true peak and clipping are measured on the way (dsp.LevelMeter), at the
file's own sample rate with the channels apart, because the 16 kHz mono analysis signal
would misstate them: a mono mix of stereo reads 3 dB under BS.1770, and resampling
smooths away inter-sample peaks and clipped runs. For a video it is the source track
that is measured, not the mp3 made from it. audio_quality reads ctx.extras["levels"].
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from audioanalizer import dsp, media
from audioanalizer.pipeline.base import Context
from audioanalizer.schema import output as S

TARGET_SR = 16000


class Ingest:
    name = "ingest"
    requires: tuple[str, ...] = ()
    provides = ("audio", "input_info")

    def __call__(self, ctx: Context) -> None:
        src = ctx.input_path
        probe = media.probe(src)
        stream = probe.audio
        if stream is None:
            raise media.MediaError(f"{src.name} has no audio stream")
        if len(probe.audio_streams) > 1:
            which = "flagged default" if stream.default else "the first one"
            ctx.warn(
                "MULTIPLE_AUDIO_STREAMS",
                f"{len(probe.audio_streams)} audio tracks; analyzing stream {stream.index} ({which})",
            )
        if ctx.on_audio_stream is not None:  # the run goes on from here: its loads start
            ctx.on_audio_stream()

        digest = media.Sha256Ahead(src)  # the file's hash, read beside the decoding
        meter = dsp.LevelMeter(threaded=True)  # measures on threads beside the decoding
        try:
            self._read(ctx, src, probe, stream, meter, digest)
        finally:
            meter.abort()  # the threads of a read that failed

    def _read(self, ctx: Context, src: Path, probe: media.MediaProbe, stream: media.AudioStream,
              meter: dsp.LevelMeter, digest: media.Sha256Ahead) -> None:
        extraction: S.AudioExtraction | None = None
        with tempfile.TemporaryDirectory(prefix="audioanalizer-", ignore_cleanup_errors=True) as tmp:
            path, audio_index, channels = src, stream.audio_index, stream.channels
            keep: int | None = None  # the analysis signal's length, for a video's mp3
            if probe.has_video:
                mp3 = Path(tmp) / f"{src.stem}.mp3"
                written = media.extract_mp3(src, mp3, stream, meter=meter)
                extraction = S.AudioExtraction(
                    source_stream_index=stream.index,
                    audio_stream_count=len(probe.audio_streams),
                    bitrate_kbps=round(written.bit_rate / 1000) if written.bit_rate else None,
                    sample_rate_hz=written.sample_rate_hz,
                    channels=written.channels,
                    kept_path=_keep_or_warn(ctx, mp3, src),
                )
                path, audio_index, channels = mp3, 0, written.channels
                # the encoder pads the mp3's last frame: the audio track's own length, as it
                # went into the encoder (review MED-16: the container's duration, which a
                # longer video track leaves untrimmed, only when that is not known)
                if written.frames is not None and written.sample_rate_hz:
                    keep = round(written.frames * TARGET_SR / written.sample_rate_hz)
                elif stream.duration_sec:
                    keep = round(stream.duration_sec * TARGET_SR)
            elif ctx.config.keep_mp3 is not None:
                ctx.warn("KEEP_MP3_IGNORED", f"{src.name} has no video stream, so no mp3 was made")
            # about the frames the decode gives (review MED-03: one array filled, not pieces
            # and their concatenation); the mp3's are the frames written and its last frame
            if keep is not None:
                expect = keep + 2 * 1152 * TARGET_SR // max(1, written.sample_rate_hz or 1)
            elif stream.duration_sec:
                expect = round(stream.duration_sec * TARGET_SR)
            else:
                expect = None
            pcm = media.decode(
                path, TARGET_SR, audio_index=audio_index, channels=2 if (channels or 1) >= 2 else 1,
                skip_frames=media.MP3_ENCODER_DELAY_FRAMES if extraction is not None else 0,
                meter=meter if extraction is None else None, expect_frames=expect,
            )
        if keep is not None:
            pcm = pcm[: max(1, keep)]
        mix = media.downmix(pcm)
        del pcm
        if mix.mono.size == 0:
            raise media.MediaError(f"{src.name}: the audio track decoded to zero samples")
        if mix.note:
            ctx.warn("SINGLE_CHANNEL_ANALYZED", mix.note)

        ctx.audio = mix.mono
        ctx.sample_rate = TARGET_SR
        ctx.extras["stereo_correlation"] = mix.correlation
        ctx.extras["effectively_mono"] = mix.effectively_mono
        ctx.extras["levels"] = meter.result()

        # a container bitrate includes the video, so it only stands in for audio-only files
        bit_rate = stream.bit_rate or (None if probe.has_video else probe.bit_rate)
        ctx.input_info = S.InputInfo(
            file_name=src.name,
            sha256=digest.result(),
            format=media.format_label(probe.format_name, src.suffix),
            duration_sec=round(len(mix.mono) / TARGET_SR, 3),
            sample_rate_hz=stream.sample_rate_hz or TARGET_SR,
            channels=stream.channels or 1,
            bitrate_kbps=round(bit_rate / 1000) if bit_rate else None,
            audio_codec=stream.codec,
            has_video=probe.has_video,
            video_codec=probe.video_codecs[0] if probe.video_codecs else None,
            audio_extraction=extraction,
            tags=S.Tags(
                title=probe.tags.get("title"),
                artist=probe.tags.get("artist"),
                date=probe.tags.get("date"),
            ),
        )


def _keep_or_warn(ctx: Context, mp3: Path, src: Path) -> str | None:
    """_keep, with a failure (locked or read-only target) a warning, not a lost run."""
    try:
        return _keep(mp3, src, ctx.config.keep_mp3)
    except (OSError, ValueError) as exc:
        ctx.warn("KEEP_MP3_FAILED", f"the mp3 was not saved to {ctx.config.keep_mp3}: {exc}")
        return None


def _keep(mp3: Path, src: Path, dst: Path | None) -> str | None:
    """Copy the temporary mp3 to `dst`: a file named *.mp3, else a folder (created when
    missing) to put <stem>.mp3 in."""
    if dst is None:
        return None
    dst = Path(dst)
    if dst.is_dir() or dst.suffix.lower() != ".mp3":
        dst = dst / mp3.name
    if dst.resolve() == src.resolve():
        raise ValueError(f"keep_mp3 path {dst} is the input file itself; refusing to overwrite it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mp3, dst)
    return str(dst)
