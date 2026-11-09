"""Media input without FFmpeg: probe, decode, and turn the audio of a video into an mp3.

Decoders (all permissive or part of the OS; see LICENSES.md):
- miniaudio (dr_mp3 / dr_wav / dr_flac / stb_vorbis, public domain or MIT-0, behind MIT
  bindings) reads mp3, wav, flac and Ogg Vorbis on every platform;
- Windows Media Foundation (audioanalizer.winmf) reads what Windows itself plays:
  mp4 / m4a / mov (AAC, ALAC), wma, and mkv / webm where the codecs are installed. It is
  also the fallback when miniaudio rejects a damaged mp3 or wav.
Off Windows only the miniaudio formats can be read.

Video inputs (an mp4 downloaded from YouTube, say) are never analyzed as video. Their
audio track is re-encoded to an mp3 with Windows' own MP3 encoder and that mp3 goes through
the same pipeline as any mp3 input. The re-encode is a second lossy step on top of the
source's AAC or Opus, so it runs at 320 kbps, where the added artefacts sit far below
anything the 16 kHz analysis can resolve.

"Video" means a real video track. Cover art (an mp3's APIC frame, an mp4's covr atom) is
metadata, not a track, so it never makes a file count as video.

Decoding streams at the source's own rate into StreamResampler, so a long file is never
held at 44.1 / 48 kHz in memory, only at the analysis rate.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import miniaudio
import numpy as np
from scipy.signal import resample_poly

from audioanalizer import mediainfo, winmf

if TYPE_CHECKING:
    from audioanalizer.dsp import LevelMeter

MP3_BITRATE_KBPS = 320
MP3_MONO_MAX_KBPS = 128  # Windows' MP3 encoder refuses mono above 128 kbps
# Windows' MP3 encoder primes every file with this many frames (at the mp3's rate) before the
# first source sample, and miniaudio's decoder does not trim them (no LAME gapless header):
# measured 1201 at 32 / 44.1 / 48 kHz, mono and stereo, every bitrate. decode(skip_frames=)
# drops them so times in an extracted mp3 line up with the video's.
MP3_ENCODER_DELAY_FRAMES = 1201
MP3_SAMPLE_RATES = (32000, 44100, 48000)  # MPEG-1 Layer III, the Windows encoder's rates
MP3_FALLBACK_SR = 48000  # for sources at rates that map to none of them evenly

SILENT_CHANNEL_DB = -40.0  # a channel this far below the other carries no speech
PHASE_INVERTED_CORRELATION = -0.5  # below this, summing the channels cancels speech
MONO_CORRELATION = 0.98  # at or above this the two channels are the same signal

DECODE_BLOCK_FRAMES = 1 << 15  # frames per miniaudio read
RESAMPLE_BLOCK_SEC = 10.0  # input seconds per resampling block

_MINIAUDIO_FAMILIES = ("mp3", "wav", "flac", "ogg")
_SUFFIX_FAMILIES = {".mp3": "mp3", ".wav": "wav", ".flac": "flac", ".ogg": "ogg", ".oga": "ogg"}
_WAV_CODECS = {  # (WAVE format tag, bytes per sample) -> ffprobe's codec name
    (1, 1): "pcm_u8", (1, 2): "pcm_s16le", (1, 3): "pcm_s24le", (1, 4): "pcm_s32le",
    (3, 4): "pcm_f32le", (3, 8): "pcm_f64le", (6, 1): "pcm_alaw", (7, 1): "pcm_mulaw",
    (2, 0): "adpcm_ms", (0x11, 0): "adpcm_ima_wav",
}


class MediaError(RuntimeError):
    """Unreadable file, unsupported format on this platform, or no audio stream."""


@dataclass
class AudioStream:
    index: int  # stream index in the container (0 for mp3 / wav / flac / ogg)
    audio_index: int  # position among the audio streams
    codec: str | None  # ffprobe's codec names: "aac", "mp3", "pcm_s16le", ...
    sample_rate_hz: int | None
    channels: int | None
    bit_rate: int | None  # bits per second
    duration_sec: float | None
    default: bool


@dataclass
class MediaProbe:
    format_name: str  # container family in ffprobe's naming, e.g. "mov,mp4,m4a,3gp,3g2,mj2"
    duration_sec: float | None
    bit_rate: int | None  # whole file over its duration, video included
    tags: dict[str, str]
    audio_streams: list[AudioStream]
    video_codecs: list[str]  # real video tracks only

    @property
    def has_video(self) -> bool:
        return bool(self.video_codecs)

    @property
    def audio(self) -> AudioStream | None:
        """The stream to analyze: the first one flagged default, else the first one."""
        if not self.audio_streams:
            return None
        return next((a for a in self.audio_streams if a.default), self.audio_streams[0])


@dataclass
class Downmix:
    mono: np.ndarray  # float32, shape (n,)
    correlation: float | None  # zero-lag inter-channel correlation; None if not stereo
    effectively_mono: bool
    channel_used: str  # "mono" | "mix" | "left" | "right"
    note: str | None = None  # set when one channel was analyzed alone, and why


def format_label(format_name: str, suffix: str) -> str:
    """Pick one name from a container family, preferring the file extension.

    Every ISO-BMFF file belongs to "mov,mp4,m4a,3gp,3g2,mj2", so a plain first-token
    split would report an mp4 as "mov".
    """
    names = [n.strip() for n in format_name.split(",") if n.strip()]
    ext = suffix.lower().lstrip(".")
    if ext and ext in names:
        return ext
    return names[0] if names else (ext or "unknown")


# ----------------------------------------------------------------------------- probe


def probe(path: Path) -> MediaProbe:
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"{path.name}: no such file")
    family = _family(path)
    if family in _MINIAUDIO_FAMILIES:
        try:
            return _probe_miniaudio(path, family)
        except miniaudio.MiniaudioError:
            pass  # damaged or unusual; Windows' demuxers may still read it
    return _probe_mf(path, family)


def _family(path: Path) -> str:
    return mediainfo.sniff(path) or _SUFFIX_FAMILIES.get(path.suffix.lower(), "")


def _probe_miniaudio(path: Path, family: str) -> MediaProbe:
    bit_rate: int | None = None
    if family == "ogg":
        info = mediainfo.ogg_info(path)
        if info is None or info.codec != "vorbis" or not info.sample_rate:
            raise miniaudio.DecodeError("not Ogg Vorbis")
        codec, sr, ch, duration = "vorbis", info.sample_rate, info.channels, info.duration_sec
        bit_rate = info.bit_rate
    else:
        fn = {"mp3": miniaudio.mp3_get_file_info, "wav": miniaudio.wav_get_file_info,
              "flac": miniaudio.flac_get_file_info}[family]
        info = fn(str(path))
        sr, ch, duration = info.sample_rate, info.nchannels, info.duration
        if family == "mp3":
            codec, bit_rate = "mp3", mediainfo.mp3_bitrate(path)
        elif family == "flac":
            codec = "flac"
        else:
            tag = info.sub_format or 0
            width = info.sample_width if tag in (1, 3, 6, 7) else 0
            codec = _WAV_CODECS.get((tag, width), f"wav_0x{tag:04x}")
            if tag in (1, 3):
                bit_rate = sr * ch * width * 8
    stream = AudioStream(0, 0, codec, sr, ch, bit_rate, duration, True)
    return MediaProbe(
        format_name=family,
        duration_sec=duration,
        bit_rate=_file_bit_rate(path, duration),
        tags=mediainfo.read_tags(path, family).as_dict(),
        audio_streams=[stream],
        video_codecs=[],
    )


def _probe_mf(path: Path, family: str) -> MediaProbe:
    if not winmf.AVAILABLE:
        raise MediaError(_unsupported(path, family))
    try:
        info = winmf.probe(str(path))
    except winmf.MfError as e:
        raise MediaError(str(e)) from e
    audio: list[AudioStream] = []
    video: list[str] = []
    for s in info.streams:
        if s.kind == "audio":
            audio.append(AudioStream(s.index, len(audio), s.codec, s.sample_rate_hz, s.channels,
                                     s.bit_rate, info.duration_sec, s.selected))
        elif s.kind == "video":
            video.append(s.codec or "unknown")
    return MediaProbe(
        format_name=family or path.suffix.lower().lstrip("."),
        duration_sec=info.duration_sec,
        bit_rate=_file_bit_rate(path, info.duration_sec),
        tags=mediainfo.read_tags(path, family).as_dict(),
        audio_streams=audio,
        video_codecs=video,
    )


def _file_bit_rate(path: Path, duration: float | None) -> int | None:
    if not duration or duration <= 0:
        return None
    return round(path.stat().st_size * 8 / duration)


def _unsupported(path: Path, family: str) -> str:
    kind = family or path.suffix.lower().lstrip(".") or "this"
    return (f"{path.name}: {kind} files are read through Windows Media Foundation, which this "
            "platform does not have; convert it to mp3, wav, flac or Ogg Vorbis first")


# ---------------------------------------------------------------------------- decode


def decode(
    path: Path, sr: int, *, audio_index: int = 0, channels: int = 1, skip_frames: int = 0,
    meter: LevelMeter | None = None,
) -> np.ndarray:
    """Decode one audio stream to float32 PCM at `sr`: shape (n,) mono or (n, 2) stereo.
    `skip_frames` frames at the file's own rate are dropped first (encoder priming).
    `meter` (dsp.LevelMeter) is given the same audio at the file's own rate."""
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    pieces: list[np.ndarray] = []
    with _open_audio(Path(path), audio_index, channels) as (native_sr, blocks):
        rs = StreamResampler(native_sr, sr, channels)
        if meter is not None:
            meter.start(native_sr, channels)
        skip = max(0, int(skip_frames))
        for block in blocks:
            if skip:
                drop = min(skip, len(block))
                block, skip = block[drop:], skip - drop
                if not len(block):
                    continue
            if meter is not None:
                meter.push(block)
            pieces.extend(rs.push(block))
        pieces.extend(rs.finish())
    x = np.concatenate(pieces) if pieces else np.zeros((0, channels), dtype=np.float32)
    x = x.astype(np.float32, copy=False)
    return np.ascontiguousarray(x[:, 0] if channels == 1 else x)


@contextmanager
def _open_audio(path: Path, audio_index: int, channels: int):
    """Yields (native sample rate, iterator of float32 (frames, channels) blocks)."""
    family = _family(path)
    if family in _MINIAUDIO_FAMILIES and audio_index == 0:
        opened = _open_miniaudio(path, family)
        if opened is not None:
            sr, native, gen = opened
            yield sr, _miniaudio_blocks(path, gen, native, channels)
            return
    if not winmf.AVAILABLE:
        raise MediaError(_unsupported(path, family))
    try:
        streams = [s for s in winmf.probe(str(path)).streams if s.kind == "audio"]
        if audio_index >= len(streams):
            raise MediaError(f"{path.name} has no audio stream #{audio_index}")
        with winmf.AudioReader(str(path), streams[audio_index].index, channels=channels) as r:
            yield r.sample_rate, r.blocks()
    except winmf.MfError as e:
        raise MediaError(f"could not decode {path.name}: {e}") from e


def _open_miniaudio(path: Path, family: str):
    """(sample rate, native channels, PCM generator), or None when miniaudio cannot open it."""
    try:
        if family == "ogg":
            info = mediainfo.ogg_info(path)
            if info is None or info.codec != "vorbis" or not info.sample_rate or not info.channels:
                return None
            sr, native = info.sample_rate, info.channels
        else:
            fn = {"mp3": miniaudio.mp3_get_file_info, "wav": miniaudio.wav_get_file_info,
                  "flac": miniaudio.flac_get_file_info}[family]
            info = fn(str(path))
            sr, native = info.sample_rate, info.nchannels
        gen = miniaudio.stream_file(str(path), miniaudio.SampleFormat.FLOAT32, nchannels=native,
                                    sample_rate=sr, frames_to_read=DECODE_BLOCK_FRAMES)
    except miniaudio.MiniaudioError:
        return None
    return sr, native, gen


def _miniaudio_blocks(path: Path, gen, native: int, channels: int) -> Iterator[np.ndarray]:
    try:
        for chunk in gen:
            x = np.frombuffer(chunk, dtype=np.float32)
            yield winmf.downmix_channels(x[: len(x) // native * native].reshape(-1, native),
                                         channels)
    except miniaudio.MiniaudioError as e:
        raise MediaError(f"could not decode {path.name}: {e}") from e
    finally:
        gen.close()


class StreamResampler:
    """Polyphase resampling of a signal that arrives in blocks. The output equals one
    scipy.signal.resample_poly call over the whole signal.

    Each block of input (a multiple of `down` frames) is resampled together with `pad`
    frames of context on either side, more than the filter reaches, and only the outputs
    the block owns are kept. Every segment starts at a multiple of `down`, so its filter
    phases line up with those of the whole-signal call."""

    def __init__(self, sr_in: int, sr_out: int, channels: int = 1,
                 block_sec: float = RESAMPLE_BLOCK_SEC):
        if sr_in <= 0 or sr_out <= 0:
            raise ValueError("sample rates must be positive")
        g = math.gcd(sr_in, sr_out)
        self.up, self.down = sr_out // g, sr_in // g
        self.channels = channels
        half_len = 10 * max(self.up, self.down)  # scipy's default filter has 2 * half_len + 1 taps
        reach = half_len // self.up + 2  # input frames one output frame depends on, per side
        self.pad = -(-reach // self.down) * self.down
        self.block = max(1, round(block_sec * sr_in / self.down)) * self.down
        self._buf: list[np.ndarray] = []
        self._start = 0  # input frame index of the buffer's first frame
        self._next = 0  # first input frame of the next block to resample
        self._seen = 0  # input frames received
        self._emitted = 0  # output frames returned

    def push(self, x: np.ndarray) -> list[np.ndarray]:
        x = np.asarray(x, dtype=np.float32).reshape(len(x), -1)
        if not len(x):
            return []
        if self.up == self.down:
            self._seen += len(x)
            self._emitted += len(x)
            return [x.copy()]
        self._buf.append(x)
        self._seen += len(x)
        out = []
        while self._seen >= self._next + self.block + self.pad:
            out.append(self._run(None))
        return out

    def finish(self) -> list[np.ndarray]:
        total = -(-self._seen * self.up // self.down)
        out = []
        while self._emitted < total:
            out.append(self._run(total))
        self._buf = []
        return out

    def _run(self, total: int | None) -> np.ndarray:
        data = self._buf[0] if len(self._buf) == 1 else np.concatenate(self._buf)
        b0, b1 = self._next, self._next + self.block
        s, e = max(0, b0 - self.pad), min(self._seen, b1 + self.pad)
        y = resample_poly(data[s - self._start:e - self._start], self.up, self.down, axis=0)
        m0, m1 = b0 * self.up // self.down, b1 * self.up // self.down
        if total is not None:
            m1 = min(m1, total)
        j0 = m0 - s * self.up // self.down
        piece = y[j0:j0 + (m1 - m0)].astype(np.float32, copy=False)
        self._emitted += len(piece)
        self._next = b1
        keep = max(0, b1 - self.pad)
        self._buf = [data[keep - self._start:]]
        self._start = keep
        return piece


# ------------------------------------------------------------------------ video -> mp3


def mp3_sample_rate(sr: int) -> int:
    """The Layer III rate an mp3 of a `sr` source is written at: `sr` itself when the
    encoder takes it, else one it divides or that divides it, else MP3_FALLBACK_SR."""
    if sr in MP3_SAMPLE_RATES:
        return sr
    for rate in (44100, 48000, 32000):
        if rate % sr == 0 or sr % rate == 0:
            return rate
    return MP3_FALLBACK_SR


def extract_mp3(
    src: Path, dst: Path, stream: AudioStream, bitrate_kbps: int = MP3_BITRATE_KBPS,
    meter: LevelMeter | None = None,
) -> AudioStream:
    """Re-encode one audio stream of `src` to an mp3 at `dst` with Windows' MP3 encoder;
    returns the mp3's real stream.

    The source rate is kept when MPEG-1 Layer III carries it (see mp3_sample_rate).
    More than two channels are downmixed to stereo (ITU-R BS.775). Mono is written at
    no more than MP3_MONO_MAX_KBPS, the most the encoder takes for one channel. The mp3
    starts with MP3_ENCODER_DELAY_FRAMES of priming: decode it with skip_frames.
    `meter` (dsp.LevelMeter) is given the source audio before the encoding."""
    src, dst = Path(src), Path(dst)
    if not winmf.AVAILABLE:
        raise MediaError(f"{src.name}: extracting the audio of a video needs Windows Media "
                         "Foundation; extract it to mp3, wav or flac first")
    channels = 1 if stream.channels == 1 else 2
    if channels == 1:
        bitrate_kbps = min(bitrate_kbps, MP3_MONO_MAX_KBPS)
    with _open_audio(src, stream.audio_index, channels) as (native_sr, blocks):
        out_sr = mp3_sample_rate(native_sr)
        rs = StreamResampler(native_sr, out_sr, channels)
        if meter is not None:
            meter.start(native_sr, channels)

        def pcm() -> Iterator[np.ndarray]:
            for block in blocks:
                if meter is not None:
                    meter.push(block)
                for y in rs.push(block):
                    yield _to_int16(y)
            for y in rs.finish():
                yield _to_int16(y)

        try:
            winmf.write_audio(str(dst), pcm(), out_sr, channels, codec="mp3",
                              bit_rate=bitrate_kbps * 1000)
        except winmf.MfError as e:
            raise MediaError(f"could not write {dst.name}: {e}") from e
    written = probe(dst).audio
    if written is None:
        raise MediaError(f"{dst.name} was written without an audio stream")
    return written


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32767.0), -32768, 32767).astype("<i2")


# ---------------------------------------------------------------------------- downmix


def downmix(x: np.ndarray) -> Downmix:
    """Stereo -> mono, measuring the inter-channel correlation on the way.

    The channels are averaged unless that would damage the speech. A channel at or below
    SILENT_CHANNEL_DB under the other is dropped, because averaging would only cost 6 dB.
    Phase-inverted channels are not summed either, because they cancel. In both cases
    one channel is analyzed alone and `note` says why.
    """
    if x.ndim == 1:
        return Downmix(np.asarray(x, dtype=np.float32), None, True, "mono")
    left, right = x[:, 0], x[:, 1]
    ll, rr, lr = _energies(left, right)
    if ll == 0.0 and rr == 0.0:  # digital silence throughout
        return Downmix(np.ascontiguousarray(left), None, True, "left")
    if min(ll, rr) <= max(ll, rr) * 10 ** (SILENT_CHANNEL_DB / 10):
        use, other = ("left", "right") if ll >= rr else ("right", "left")
        corr = lr / math.sqrt(ll * rr) if ll > 0.0 and rr > 0.0 else None
        mono = np.ascontiguousarray(left if use == "left" else right)
        note = f"{other} channel is silent; analyzing the {use} channel alone"
        return Downmix(mono, corr, True, use, note)
    corr = lr / math.sqrt(ll * rr)
    if corr < PHASE_INVERTED_CORRELATION:
        note = (
            f"channels are phase-inverted (correlation {corr:.2f}) and would cancel when "
            "summed; analyzing the left channel alone"
        )
        return Downmix(np.ascontiguousarray(left), corr, False, "left", note)
    mono = ((left + right) * np.float32(0.5)).astype(np.float32)
    return Downmix(mono, corr, corr >= MONO_CORRELATION, "mix")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _energies(a: np.ndarray, b: np.ndarray, chunk: int = 1 << 20) -> tuple[float, float, float]:
    """sum(a*a), sum(b*b), sum(a*b) accumulated in float64 (float32 sums drift on long files)."""
    aa = bb = ab = 0.0
    for i in range(0, len(a), chunk):
        x = a[i : i + chunk].astype(np.float64)
        y = b[i : i + chunk].astype(np.float64)
        aa += float(x @ x)
        bb += float(y @ y)
        ab += float(x @ y)
    return aa, bb, ab
