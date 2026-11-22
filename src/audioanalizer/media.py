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
held at 44.1 / 48 kHz in memory, only at the analysis rate. The decoder runs on a thread of
its own a few blocks ahead of the resampling, the level meter and the mp3 encoder, and a
stereo signal's two channels are resampled on two threads (each call leaves the GIL); the
blocks, their order and every sample are the same as one thread's.
"""

from __future__ import annotations

import hashlib
import math
import queue
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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
# Frames per sample handed to Windows' MP3 encoder (the last one the rest). Measured 2026-11-19
# (laptop, 48 kHz stereo, 320 kbps): the mp3's bytes are the same for every way of cutting the
# PCM into samples (fixed 2,048 to the whole file, random 500-3,000 or 3,000-60,000) except
# samples of exactly 1,024 or 1,152 frames throughout, where the encoder leaves out the last
# 1,201 frames of the signal: Media Foundation's AAC decoder gives 1,024-frame blocks, so a
# video's mp3 lost its last 25 ms before this. Bigger samples also write faster (0.25 s a
# minute at 2^18 against 1.2 s at 1,024: one IMFSample each).
MP3_WRITE_FRAMES = 1 << 18

SILENT_CHANNEL_DB = -40.0  # a channel this far below the other carries no speech
PHASE_INVERTED_CORRELATION = -0.5  # below this, summing the channels cancels speech
MONO_CORRELATION = 0.98  # at or above this the two channels are the same signal

DECODE_BLOCK_FRAMES = 1 << 15  # frames per miniaudio read
RESAMPLE_BLOCK_SEC = 10.0  # input seconds per resampling block
# The decoding thread hands its blocks over joined to at least this many frames (Media
# Foundation's AAC decoder gives 1,024 a block), at most this many batches ahead of the caller.
# The level meter's own least block (dsp._METER_MIN_BLOCK; tests/test_media.py checks it).
DECODE_AHEAD_FRAMES = 1 << 15
DECODE_AHEAD_BATCHES = 8
_AHEAD_POLL_SEC = 0.2  # a wait on the other thread wakes this often (to stop, or for Ctrl+C)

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
    # the signal's own frames at sample_rate_hz when known exactly: for the mp3 extract_mp3
    # wrote, what went into the encoder (without its priming and its last frame's padding)
    frames: int | None = None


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
    meter: LevelMeter | None = None, expect_frames: int | None = None,
) -> np.ndarray:
    """Decode one audio stream to float32 PCM at `sr`: shape (n,) mono or (n, 2) stereo.
    `skip_frames` frames at the file's own rate are dropped first (encoder priming).
    `meter` (dsp.LevelMeter) is given the same audio at the file's own rate.
    `expect_frames`: about how many frames at `sr` to expect (the probe's duration). The
    samples then go straight into one array of that size and some room (review MED-03: not
    a list of pieces and then their concatenation, two copies of the signal at once), cut to
    the frames decoded at the end; a longer stream goes on in pieces past it. The same
    samples either way."""
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    pieces: list[np.ndarray] = []
    out = _Filled(expect_frames, sr, channels)
    with _open_audio_ahead(Path(path), audio_index, channels) as (native_sr, blocks):
        rs = StreamResampler(native_sr, sr, channels, threaded=True)
        try:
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
                out.add(rs.push(block), pieces)
            out.add(rs.finish(), pieces)
        finally:
            rs.close()
    x = out.result(pieces)
    if x is None:
        x = np.concatenate(pieces) if pieces else np.zeros((0, channels), dtype=np.float32)
    x = x.astype(np.float32, copy=False)
    return np.ascontiguousarray(x[:, 0] if channels == 1 else x)


class _Filled:
    """decode's output array when the frames to expect are known (``expect_frames``): the
    resampler's pieces copied in as they come; past its end, the pieces go to decode's list
    (the part filled first among them) and decode concatenates them as before."""

    ROOM = 0.01  # of the expected frames, and one second more
    MIN_FRAMES = 1 << 16  # below this, the list (nothing to save)

    def __init__(self, expect_frames: int | None, sr: int, channels: int):
        self.buf: np.ndarray | None = None
        self.used = 0
        if expect_frames is not None and expect_frames >= self.MIN_FRAMES:
            cap = int(expect_frames * (1 + self.ROOM)) + sr
            try:  # a header's duration far too long: the list, as before
                self.buf = np.empty((cap, channels), dtype=np.float32)
            except MemoryError:
                self.buf = None

    def add(self, chunks: list[np.ndarray], pieces: list[np.ndarray]) -> None:
        for c in chunks:
            buf = self.buf
            if buf is not None and self.used + len(c) <= len(buf):
                buf[self.used:self.used + len(c)] = c
                self.used += len(c)
                continue
            if buf is not None:  # longer than expected: the rest in pieces
                pieces.append(buf[:self.used])
                self.buf = None
            pieces.append(c)

    def result(self, pieces: list[np.ndarray]) -> np.ndarray | None:
        """The filled array cut to its frames (in place: realloc shrinks it without a second
        copy), or None when decode's pieces hold the signal."""
        buf, self.buf = self.buf, None
        if buf is None or pieces:
            return None
        buf.resize((self.used, buf.shape[1]), refcheck=False)  # no view of it exists
        return buf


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


@contextmanager
def _open_audio_ahead(path: Path, audio_index: int, channels: int):
    """_open_audio with the decoding on a thread of its own, at most DECODE_AHEAD_BATCHES
    batches ahead of the caller: the same native sample rate and the same samples in the same
    order, and the same errors, raised where the caller would meet them (opening, or the block
    it takes next). Its blocks are the decoder's joined until each has DECODE_AHEAD_FRAMES or
    more (the last one the rest): Media Foundation's 1,024-frame blocks cost the caller a
    Python round each. The level meter holds what it is given up to the same size before it
    measures (dsp._METER_MIN_BLOCK), so it measures the same arrays either way, and
    StreamResampler's output does not depend on the blocks. The decoder is opened, read and
    closed on that thread (Media Foundation's reader in a multithreaded apartment of its own).
    Leaving the block early stops the thread and waits for it. Without a thread to be had,
    _open_audio as it is."""
    ahead = _Ahead()
    thread = threading.Thread(target=ahead.work, args=(path, audio_index, channels),
                              name="audioanalizer-decode", daemon=True)
    try:
        thread.start()
    except RuntimeError:  # no thread to be had: decode on the caller's
        with _open_audio(path, audio_index, channels) as opened:
            yield opened
        return
    try:
        yield ahead.take(), ahead.blocks()
    finally:
        ahead.stop.set()
        thread.join()


class _Failed:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


_END = object()


class _Ahead:
    """The decoding thread's side of _open_audio_ahead and the caller's."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self._q: queue.Queue = queue.Queue(DECODE_AHEAD_BATCHES)

    def work(self, path: Path, audio_index: int, channels: int) -> None:
        try:
            with _open_audio(path, audio_index, channels) as (sr, blocks):
                if not self._put(sr):
                    return
                batch: list[np.ndarray] = []
                n = 0
                for block in blocks:
                    batch.append(block)
                    n += len(block)
                    if n >= DECODE_AHEAD_FRAMES:
                        if not self._put(batch):
                            return
                        batch, n = [], 0
                if batch and not self._put(batch):
                    return
        except BaseException as exc:  # noqa: BLE001 - raised on the caller's thread
            self._put(_Failed(exc))
            return
        self._put(_END)

    def _put(self, item) -> bool:
        """False once the caller has stopped taking (the thread then ends)."""
        while not self.stop.is_set():
            try:
                self._q.put(item, timeout=_AHEAD_POLL_SEC)
                return True
            except queue.Full:
                continue
        return False

    def _get(self):
        while True:
            try:
                item = self._q.get(timeout=_AHEAD_POLL_SEC)
            except queue.Empty:
                continue
            if isinstance(item, _Failed):
                raise item.exc
            return item

    def take(self) -> int:
        """The sample rate the thread opened the stream at (or its error)."""
        return self._get()

    def blocks(self) -> Iterator[np.ndarray]:
        while (batch := self._get()) is not _END:
            yield batch[0] if len(batch) == 1 else np.concatenate(batch)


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
    phases line up with those of the whole-signal call.

    `threaded`: a stereo signal's right channel is resampled on a thread of its own beside
    the left (resample_poly leaves the GIL; each channel's samples are those of the
    two-channel call); close() ends that thread."""

    def __init__(self, sr_in: int, sr_out: int, channels: int = 1,
                 block_sec: float = RESAMPLE_BLOCK_SEC, threaded: bool = False):
        if sr_in <= 0 or sr_out <= 0:
            raise ValueError("sample rates must be positive")
        g = math.gcd(sr_in, sr_out)
        self.up, self.down = sr_out // g, sr_in // g
        self.channels = channels
        self._pool = (ThreadPoolExecutor(1, thread_name_prefix="audioanalizer-resample")
                      if threaded and channels == 2 and self.up != self.down else None)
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

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def _resample(self, seg: np.ndarray) -> np.ndarray:
        if self._pool is not None:
            try:
                right = self._pool.submit(resample_poly, seg[:, 1], self.up, self.down)
            except RuntimeError:  # no thread to be had: both channels here
                self._pool = None
            else:
                left = resample_poly(seg[:, 0], self.up, self.down)
                return np.stack([left, right.result()], axis=1)
        return resample_poly(seg, self.up, self.down, axis=0)

    def _run(self, total: int | None) -> np.ndarray:
        data = self._buf[0] if len(self._buf) == 1 else np.concatenate(self._buf)
        b0, b1 = self._next, self._next + self.block
        s, e = max(0, b0 - self.pad), min(self._seen, b1 + self.pad)
        y = self._resample(data[s - self._start:e - self._start])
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
    returns the mp3's real stream, its `frames` the frames of the source's audio written.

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
    # the source decodes on its own thread beside the encoder (_open_audio_ahead)
    with _open_audio_ahead(src, stream.audio_index, channels) as (native_sr, blocks):
        out_sr = mp3_sample_rate(native_sr)
        rs = StreamResampler(native_sr, out_sr, channels, threaded=True)
        if meter is not None:
            meter.start(native_sr, channels)

        def pcm() -> Iterator[np.ndarray]:
            held: list[np.ndarray] = []
            n = 0
            for block in blocks:
                if meter is not None:
                    meter.push(block)
                for y in rs.push(block):
                    held.append(_to_int16(y))
                    n += len(y)
                    if n >= MP3_WRITE_FRAMES:
                        yield np.concatenate(held)
                        held, n = [], 0
            held.extend(_to_int16(y) for y in rs.finish())
            if held:
                yield np.concatenate(held)

        try:
            frames = winmf.write_audio(str(dst), pcm(), out_sr, channels, codec="mp3",
                                       bit_rate=bitrate_kbps * 1000)
        except winmf.MfError as e:
            raise MediaError(f"could not write {dst.name}: {e}") from e
        finally:
            rs.close()
    written = probe(dst).audio
    if written is None:
        raise MediaError(f"{dst.name} was written without an audio stream")
    written.frames = frames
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
    if left.dtype == np.float32 and right.dtype == np.float32:
        # one full-length array, not three (review LME-11): the same float32 sum and product
        mono = left + right
        mono *= np.float32(0.5)
    else:
        mono = ((left + right) * np.float32(0.5)).astype(np.float32)
    return Downmix(mono, corr, corr >= MONO_CORRELATION, "mix")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Sha256Ahead:
    """sha256_of(path) on a thread of its own from now on, beside the decoding (file reads and
    hashlib's updates leave the GIL). result() waits for it and gives what sha256_of gives, or
    raises what it raised; without a thread to be had, result() hashes on the caller's."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._hex: str | None = None
        self._exc: BaseException | None = None
        self._thread: threading.Thread | None = threading.Thread(
            target=self._work, name="audioanalizer-sha256", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:
            self._thread = None

    def _work(self) -> None:
        try:
            self._hex = sha256_of(self._path)
        except BaseException as exc:  # noqa: BLE001 - raised by result()
            self._exc = exc

    def result(self) -> str:
        if self._thread is None:
            return sha256_of(self._path)
        self._thread.join()
        if self._exc is not None:
            raise self._exc
        assert self._hex is not None
        return self._hex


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
