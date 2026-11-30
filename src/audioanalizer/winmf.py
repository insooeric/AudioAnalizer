"""Windows Media Foundation through ctypes: probe, decode and encode media with the codecs
that ship with Windows (AAC, MP3, H.264, ...), so no FFmpeg is needed.

Only the standard library is used (ctypes calls the COM interfaces by vtable index), and
the codecs are the operating system's own, so nothing here carries a license of its own.
Windows "N" editions lack Media Foundation unless the Media Feature Pack is installed;
every entry point then raises MfError.

Interfaces and their vtable slots (mfobjects.h, mfidl.h, mfreadwrite.h):
IUnknown 0-2; IMFAttributes 3-32; IMFMediaType 33-37; IMFSample 33-46 (after IMFAttributes);
IMFMediaBuffer 3-7; IMFSourceReader 3-12; IMFSinkWriter 3-13.
"""

from __future__ import annotations

import ctypes
import sys
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from ctypes import POINTER, byref, c_int64, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass, field
from typing import Self

import numpy as np

AVAILABLE = sys.platform == "win32"


class MfError(RuntimeError):
    """Media Foundation is missing, or it could not open, decode or encode a file."""

    def __init__(self, what: str, hr: int | None = None):
        self.hr = None if hr is None else hr & 0xFFFFFFFF
        super().__init__(f"{what} (HRESULT 0x{self.hr:08X})" if self.hr is not None else what)


# ----------------------------------------------------------------------------- GUIDs


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _guid(s: str) -> GUID:
    return GUID.from_buffer_copy(uuid.UUID(s).bytes_le)


def _guid_str(g: GUID) -> str:
    return str(uuid.UUID(bytes_le=bytes(g)))


MF_MT_MAJOR_TYPE = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
MF_MT_SUBTYPE = _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
MF_MT_ALL_SAMPLES_INDEPENDENT = _guid("c9173739-5e56-461c-b713-46fb995cb95f")
MF_MT_AUDIO_NUM_CHANNELS = _guid("37e48bf5-645e-4c5b-89de-ada9e29b696a")
MF_MT_AUDIO_SAMPLES_PER_SECOND = _guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
MF_MT_AUDIO_AVG_BYTES_PER_SECOND = _guid("1aab75c8-cfef-451c-ab95-ac034b8e1731")
MF_MT_AUDIO_BLOCK_ALIGNMENT = _guid("322de230-9eeb-43bd-ab7a-ff412251541d")
MF_MT_AUDIO_BITS_PER_SAMPLE = _guid("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")
MF_MT_AVG_BITRATE = _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
MF_MT_FRAME_SIZE = _guid("1652c33d-d6b2-4012-b834-72030849a37d")
MF_MT_FRAME_RATE = _guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
MF_MT_PIXEL_ASPECT_RATIO = _guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
MF_MT_INTERLACE_MODE = _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
MF_MT_USER_DATA = _guid("b6bc765f-4c3b-40a4-bd51-2535b66fe09d")
MF_PD_DURATION = _guid("6c990d33-bb8e-477a-8598-0d5d96fcd88a")
MF_TRANSCODE_CONTAINERTYPE = _guid("150ff23f-4abc-478b-ac4f-e1916fba1cca")
CONTAINER_MPEG4 = _guid("dc6cd05d-b9d0-40ef-bd35-fa622c1ab28a")
CONTAINER_MP3 = _guid("e438b912-83f1-4de6-9e3a-9ffbc6dd24d1")

_FORMAT_BASE = "-0000-0010-8000-00aa00389b71"  # FourCC / WAVE_FORMAT_* subtypes share it
MAJOR_AUDIO = _guid("73647561" + _FORMAT_BASE)  # 'auds'
MAJOR_VIDEO = _guid("73646976" + _FORMAT_BASE)  # 'vids'


def _subtype(code: int) -> GUID:
    return _guid(f"{code:08x}{_FORMAT_BASE}")


AUDIO_PCM = _subtype(0x0001)
AUDIO_FLOAT = _subtype(0x0003)
AUDIO_MP3 = _subtype(0x0055)
AUDIO_AAC = _subtype(0x1610)
VIDEO_RGB32 = _subtype(22)  # D3DFMT_X8R8G8B8
VIDEO_H264 = _subtype(int.from_bytes(b"H264", "little"))

# audio subtype -> codec name (ffprobe's names, so reports read the same as before)
_AUDIO_CODECS = {
    0x0001: "pcm_s16le", 0x0003: "pcm_f32le", 0x0006: "pcm_alaw", 0x0007: "pcm_mulaw",
    0x0008: "dts", 0x0050: "mp2", 0x0055: "mp3", 0x0092: "ac3", 0x0161: "wmav2",
    0x0162: "wmapro", 0x0163: "wmalossless", 0x1600: "aac", 0x1610: "aac", 0x6C61: "alac",
    0x704F: "opus", 0x7361: "amr_nb", 0x7362: "amr_wb", 0xF1AC: "flac",
}
_AUDIO_CODECS_BY_GUID = {
    "e06d802c-db46-11cf-b4d1-00805f6cbbea": "ac3",
    "a7fb87af-2d02-42fb-a4d4-05cd93843bdd": "eac3",
}
# video FourCC -> codec name
_VIDEO_CODECS = {
    "H264": "h264", "HEVC": "hevc", "H265": "hevc", "MP4V": "mpeg4", "MP4S": "mpeg4",
    "M4S2": "mpeg4", "MP43": "msmpeg4v3", "MJPG": "mjpeg", "VP80": "vp8", "VP90": "vp9",
    "AV01": "av1", "WMV1": "wmv1", "WMV2": "wmv2", "WMV3": "wmv3", "WVC1": "vc1",
    "H263": "h263", "DVSD": "dvvideo",
}
_VIDEO_CODECS_BY_GUID = {"e06d8026-db46-11cf-b4d1-00805f6cbbea": "mpeg2video"}

# HRESULTs and flags
S_OK, S_FALSE = 0, 1
RPC_E_CHANGED_MODE = 0x80010106
MF_E_INVALIDSTREAMNUMBER = 0xC00D36B3
MF_E_NO_MORE_TYPES = 0xC00D36B9
MF_VERSION = 0x00020070
SOURCE_READER_ALL_STREAMS = 0xFFFFFFFE
SOURCE_READER_MEDIASOURCE = 0xFFFFFFFF
READERF_ERROR = 0x1
READERF_ENDOFSTREAM = 0x2
READERF_CURRENTMEDIATYPECHANGED = 0x20
VT_UI8 = 21
HNS_PER_SEC = 10_000_000  # Media Foundation time unit: 100 ns
GAP_FILL_SEC = 0.02  # a timestamp jump longer than this is filled with silence

# ----------------------------------------------------------------------------- COM calls

_PROTOS: dict[tuple, type] = {}


def _vcall(obj: int, index: int, argtypes: tuple, *args, restype=ctypes.c_long):
    """Call slot `index` of the COM object at address `obj`."""
    key = (index, argtypes, restype)
    proto = _PROTOS.get(key)
    if proto is None:
        proto = _PROTOS[key] = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    vtable = ctypes.cast(c_void_p(obj), POINTER(POINTER(c_void_p))).contents
    return proto(vtable[index])(obj, *args)


def _ok(hr: int, what: str) -> int:
    if hr < 0:
        raise MfError(what, hr)
    return hr


class _Com:
    """An owned interface pointer; released on exit."""

    __slots__ = ("p",)

    def __init__(self, p: int | None):
        if not p:
            raise MfError("Media Foundation returned a null interface")
        self.p = p

    def call(self, index: int, argtypes: tuple, *args, what: str = "COM call") -> int:
        return _ok(_vcall(self.p, index, argtypes, *args), what)

    def release(self) -> None:
        if self.p:
            _vcall(self.p, 2, (), restype=ctypes.c_ulong)
            self.p = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    # IMFAttributes (IMFMediaType, IMFSample and attribute stores derive from it)
    def get_u32(self, key: GUID) -> int | None:
        v = c_uint32()
        hr = _vcall(self.p, 7, (POINTER(GUID), POINTER(c_uint32)), byref(key), byref(v))
        return v.value if hr >= 0 else None

    def get_guid(self, key: GUID) -> GUID | None:
        g = GUID()
        hr = _vcall(self.p, 10, (POINTER(GUID), POINTER(GUID)), byref(key), byref(g))
        return g if hr >= 0 else None

    def get_blob(self, key: GUID) -> bytes | None:
        n = c_uint32()
        if _vcall(self.p, 14, (POINTER(GUID), POINTER(c_uint32)), byref(key), byref(n)) < 0:
            return None
        buf = (ctypes.c_ubyte * max(1, n.value))()
        got = c_uint32()
        hr = _vcall(self.p, 15,
                    (POINTER(GUID), POINTER(ctypes.c_ubyte), c_uint32, POINTER(c_uint32)),
                    byref(key), buf, n.value, byref(got))
        return bytes(buf[:got.value]) if hr >= 0 else None

    def set_u32(self, key: GUID, value: int) -> None:
        self.call(21, (POINTER(GUID), c_uint32), byref(key), value, what="SetUINT32")

    def set_u64(self, key: GUID, value: int) -> None:
        self.call(22, (POINTER(GUID), c_uint64), byref(key), value, what="SetUINT64")

    def set_guid(self, key: GUID, value: GUID) -> None:
        self.call(24, (POINTER(GUID), POINTER(GUID)), byref(key), byref(value), what="SetGUID")


class _PropVariant(ctypes.Structure):  # 24 bytes on 64-bit Windows
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("r1", ctypes.c_ushort),
        ("r2", ctypes.c_ushort),
        ("r3", ctypes.c_ushort),
        ("val", c_uint64),
        ("pad", c_uint64),
    ]


class _Dlls:
    def __init__(self) -> None:
        if not AVAILABLE:
            raise MfError("Windows Media Foundation is only available on Windows")
        try:
            self.mfplat = ctypes.WinDLL("mfplat")
            self.mfreadwrite = ctypes.WinDLL("mfreadwrite")
            self.ole32 = ctypes.WinDLL("ole32")
        except OSError as e:
            raise MfError(
                "Windows Media Foundation is not installed (a Windows N edition needs the "
                f"Media Feature Pack): {e}"
            ) from e
        lp = POINTER(c_void_p)
        for dll, name, args in (
            (self.mfplat, "MFStartup", (ctypes.c_ulong, ctypes.c_ulong)),
            (self.mfplat, "MFShutdown", ()),
            (self.mfplat, "MFCreateAttributes", (lp, c_uint32)),
            (self.mfplat, "MFCreateMediaType", (lp,)),
            (self.mfplat, "MFCreateSample", (lp,)),
            (self.mfplat, "MFCreateMemoryBuffer", (c_uint32, lp)),
            (self.mfreadwrite, "MFCreateSourceReaderFromURL", (ctypes.c_wchar_p, c_void_p, lp)),
            (self.mfreadwrite, "MFCreateSinkWriterFromURL",
             (ctypes.c_wchar_p, c_void_p, c_void_p, lp)),
            (self.ole32, "CoInitializeEx", (c_void_p, ctypes.c_ulong)),
            (self.ole32, "CoUninitialize", ()),
            (self.ole32, "PropVariantClear", (c_void_p,)),
        ):
            fn = getattr(dll, name)
            fn.argtypes = args
            fn.restype = None if name == "CoUninitialize" else ctypes.c_long


_dlls: _Dlls | None = None


def _api() -> _Dlls:
    global _dlls
    if _dlls is None:
        _dlls = _Dlls()
    return _dlls


@contextmanager
def _session():
    """COM (multithreaded apartment) plus MFStartup, balanced on exit."""
    api = _api()
    hr = api.ole32.CoInitializeEx(None, 0)
    co_init = hr in (S_OK, S_FALSE)
    if not co_init and (hr & 0xFFFFFFFF) != RPC_E_CHANGED_MODE:  # STA already set: usable
        raise MfError("CoInitializeEx failed", hr)
    try:
        _ok(api.mfplat.MFStartup(MF_VERSION, 0), "MFStartup")
        try:
            yield api
        finally:
            api.mfplat.MFShutdown()
    finally:
        if co_init:
            api.ole32.CoUninitialize()


def _create(fn, *args, what: str) -> _Com:
    out = c_void_p()
    _ok(fn(*args, byref(out)), what)
    return _Com(out.value)


def _audio_type(api: _Dlls, subtype: GUID, sample_rate: int | None = None,
                channels: int | None = None, bits: int | None = None) -> _Com:
    t = _create(api.mfplat.MFCreateMediaType, what="MFCreateMediaType")
    t.set_guid(MF_MT_MAJOR_TYPE, MAJOR_AUDIO)
    t.set_guid(MF_MT_SUBTYPE, subtype)
    if sample_rate:
        t.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)
    if channels:
        t.set_u32(MF_MT_AUDIO_NUM_CHANNELS, channels)
    if bits:
        t.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, bits)
    return t


def _codec_name(major: GUID | None, sub: GUID | None) -> str | None:
    if sub is None:
        return None
    s = _guid_str(sub)
    if major is not None and _guid_str(major) == _guid_str(MAJOR_AUDIO):
        if s.endswith(_FORMAT_BASE):
            code = int(s[:8], 16)
            return _AUDIO_CODECS.get(code, f"0x{code:04x}")
        return _AUDIO_CODECS_BY_GUID.get(s, s)
    if s in _VIDEO_CODECS_BY_GUID:
        return _VIDEO_CODECS_BY_GUID[s]
    if s.endswith(_FORMAT_BASE):
        fourcc = int(s[:8], 16).to_bytes(4, "little")
        if all(32 <= b < 127 for b in fourcc):
            name = fourcc.decode("ascii")
            return _VIDEO_CODECS.get(name.upper(), name.strip().lower())
    return s


# ----------------------------------------------------------------------------- probe


@dataclass
class MfStream:
    index: int  # Media Foundation stream index (container track order)
    kind: str  # "audio" | "video" | "other"
    codec: str | None
    sample_rate_hz: int | None = None
    channels: int | None = None
    bit_rate: int | None = None  # bits per second (audio: the container's nominal rate)
    selected: bool = False  # selected by default (the container's default track)


@dataclass
class MfInfo:
    duration_sec: float | None
    streams: list[MfStream] = field(default_factory=list)


def _open_reader(api: _Dlls, path: str) -> _Com:
    return _create(api.mfreadwrite.MFCreateSourceReaderFromURL, path, None,
                   what=f"Media Foundation could not open {path}")


def probe(path: str) -> MfInfo:
    with _session() as api, _open_reader(api, path) as reader:
        streams: list[MfStream] = []
        i = 0
        while True:
            mt = c_void_p()
            hr = _vcall(reader.p, 5, (c_uint32, c_uint32, POINTER(c_void_p)), i, 0, byref(mt))
            code = hr & 0xFFFFFFFF
            if code == MF_E_INVALIDSTREAMNUMBER:
                break
            selected = ctypes.c_int(0)
            _vcall(reader.p, 3, (c_uint32, POINTER(ctypes.c_int)), i, byref(selected))
            if code == MF_E_NO_MORE_TYPES:
                streams.append(MfStream(i, "other", None, selected=bool(selected.value)))
                i += 1
                continue
            _ok(hr, "GetNativeMediaType")
            with _Com(mt.value) as t:
                major, sub = t.get_guid(MF_MT_MAJOR_TYPE), t.get_guid(MF_MT_SUBTYPE)
                kind = "other"
                if major is not None and _guid_str(major) == _guid_str(MAJOR_AUDIO):
                    kind = "audio"
                elif major is not None and _guid_str(major) == _guid_str(MAJOR_VIDEO):
                    kind = "video"
                s = MfStream(i, kind, _codec_name(major, sub) if kind != "other" else None,
                             selected=bool(selected.value))
                if kind == "audio":
                    s.sample_rate_hz = t.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND)
                    s.channels = t.get_u32(MF_MT_AUDIO_NUM_CHANNELS)
                    avg = t.get_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND)
                    s.bit_rate = avg * 8 if avg else None
                elif kind == "video":
                    s.bit_rate = t.get_u32(MF_MT_AVG_BITRATE) or None
            streams.append(s)
            i += 1
        return MfInfo(_duration_sec(api, reader), streams)


def _duration_sec(api: _Dlls, reader: _Com) -> float | None:
    """The source's presentation duration, or None when it has none."""
    pv = _PropVariant()
    duration = None
    hr = _vcall(reader.p, 12, (c_uint32, POINTER(GUID), POINTER(_PropVariant)),
                SOURCE_READER_MEDIASOURCE, byref(MF_PD_DURATION), byref(pv))
    if hr >= 0:
        if pv.vt == VT_UI8:
            duration = pv.val / HNS_PER_SEC
        api.ole32.PropVariantClear(byref(pv))
    return duration


def aac_channel_config(user_data: bytes) -> int | None:
    """channelConfiguration of the AudioSpecificConfig in an AAC media type's MF_MT_USER_DATA
    (HEAACWAVEINFO's 12 bytes past WAVEFORMATEX, then the config), or None when it holds none
    (ADTS and LATM payloads carry theirs in the stream). 0 means the layout is in a program
    config element, which Windows' AAC decoder does not read."""
    if len(user_data) < 14 or int.from_bytes(user_data[:2], "little") != 0:  # 0: raw AAC
        return None
    asc = user_data[12:]
    bits, total = int.from_bytes(asc, "big"), 8 * len(asc)
    pos = 0

    def take(n: int) -> int | None:
        nonlocal pos
        pos += n
        return (bits >> (total - pos)) & ((1 << n) - 1) if pos <= total else None

    if take(5) == 31:  # audioObjectTypeExt
        take(6)
    if take(4) == 15:  # an explicit 24-bit sampling rate
        take(24)
    return take(4)


# ----------------------------------------------------------------------------- decode


class AudioReader:
    """Decode one audio stream to float32 at its own sample rate.

        with AudioReader(path, stream_index, channels=2) as r:
            for block in r.blocks():   # (frames, r.channels) float32
                ...

    `channels` asks the decoder for that many channels (AAC 5.1 -> stereo); when the decoder
    cannot, the native layout is decoded and downmixed here. Timestamp gaps longer than
    GAP_FILL_SEC are filled with silence so the timeline stays intact. A stream that ends
    before any audio although the file lasts NOTHING_DECODED_SEC or more raises MfError: Windows'
    AAC decoder reports the end of an AAC stream whose layout is in a program config element
    (channelConfiguration 0, some FFmpeg 6-channel encodes) at once, without an error, and that
    audio must not pass for silence."""

    NOTHING_DECODED_SEC = 0.1

    def __init__(self, path: str, stream_index: int, channels: int | None = None):
        self.path, self.stream_index, self.want_channels = path, stream_index, channels
        self.sample_rate = 0
        self.channels = 0
        self._native_channels = 0
        self.aac_config: int | None = None  # an AAC stream's channelConfiguration
        self._api: _Dlls | None = None
        self._ctx = None
        self._reader: _Com | None = None

    def __enter__(self) -> Self:
        self._ctx = _session()
        api = self._api = self._ctx.__enter__()
        try:
            self._reader = _open_reader(api, self.path)
            self._configure(api)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self._reader is not None:
            self._reader.release()
            self._reader = None
        self._api = None
        if self._ctx is not None:
            ctx, self._ctx = self._ctx, None
            ctx.__exit__(*exc)

    def _configure(self, api: _Dlls) -> None:
        r, idx = self._reader, self.stream_index
        r.call(4, (c_uint32, ctypes.c_int), SOURCE_READER_ALL_STREAMS, 0, what="deselect")
        r.call(4, (c_uint32, ctypes.c_int), idx, 1, what=f"select stream {idx}")
        native = c_void_p()
        if _vcall(r.p, 5, (c_uint32, c_uint32, POINTER(c_void_p)), idx, 0, byref(native)) >= 0:
            with _Com(native.value) as t:
                sub = t.get_guid(MF_MT_SUBTYPE)
                if sub is not None and _guid_str(sub) == _guid_str(AUDIO_AAC):
                    data = t.get_blob(MF_MT_USER_DATA)
                    self.aac_config = None if data is None else aac_channel_config(data)
        attempts = [self.want_channels, None] if self.want_channels else [None]
        last_hr = 0
        for ch in attempts:
            with _audio_type(api, AUDIO_FLOAT, channels=ch, bits=32) as t:
                last_hr = _vcall(r.p, 7, (c_uint32, c_void_p, c_void_p), idx, None, t.p)
            if last_hr >= 0:
                break
        else:
            raise MfError(f"no decoder for audio stream {idx} of {self.path}", last_hr)
        self._read_current_type()

    def _read_current_type(self) -> None:
        mt = c_void_p()
        self._reader.call(6, (c_uint32, POINTER(c_void_p)), self.stream_index, byref(mt),
                          what="GetCurrentMediaType")
        with _Com(mt.value) as t:
            self.sample_rate = t.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) or 0
            self._native_channels = t.get_u32(MF_MT_AUDIO_NUM_CHANNELS) or 0
        if not self.sample_rate or not self._native_channels:
            raise MfError(f"audio stream {self.stream_index} has no sample rate / channels")
        self.channels = self.want_channels or self._native_channels

    def blocks(self) -> Iterator[np.ndarray]:
        r = self._reader
        actual, flags, ts = c_uint32(), c_uint32(), c_int64()
        written = 0  # frames yielded so far (gap filling)
        decoded = 0  # frames the decoder gave
        started = False
        while True:
            sample = c_void_p()
            r.call(9, (c_uint32, c_uint32, POINTER(c_uint32), POINTER(c_uint32),
                       POINTER(c_int64), POINTER(c_void_p)),
                   self.stream_index, 0, byref(actual), byref(flags), byref(ts), byref(sample),
                   what="ReadSample")
            if flags.value & READERF_ERROR:
                raise MfError(f"decoding failed in {self.path}")
            if flags.value & READERF_CURRENTMEDIATYPECHANGED:
                rate, ch = self.sample_rate, self._native_channels
                self._read_current_type()
                if (rate, ch) != (self.sample_rate, self._native_channels):
                    raise MfError(f"the audio format changes mid-stream in {self.path}")
            if sample.value:
                with _Com(sample.value) as s:
                    x = self._samples(s)
                if started:  # fill a timestamp gap (lost packets, an edit) with silence
                    expected = round(ts.value * self.sample_rate / HNS_PER_SEC)
                    gap = expected - written
                    if gap > GAP_FILL_SEC * self.sample_rate:
                        yield np.zeros((gap, self.channels), dtype=np.float32)
                        written += gap
                else:
                    started = True
                    written = round(ts.value * self.sample_rate / HNS_PER_SEC)
                if len(x):
                    yield x
                    written += len(x)
                    decoded += len(x)
            if flags.value & READERF_ENDOFSTREAM:
                if not decoded:
                    self._nothing_decoded()
                return

    def _nothing_decoded(self) -> None:
        """Raise when the stream ended before any audio in a file that lasts (see the class)."""
        sec = _duration_sec(self._api, self._reader) if self._api is not None else None
        if sec is None or sec < self.NOTHING_DECODED_SEC:
            return
        if self.aac_config == 0:
            raise MfError(
                f"Windows' AAC decoder gave no audio for {self.path} ({sec:.1f} s): its AAC "
                "keeps the channel layout in a program config element (channelConfiguration 0), "
                "which that decoder does not read. Convert the audio to mono, stereo or 5.1 "
                "with another program first.")
        raise MfError(f"Media Foundation decoded no audio from audio stream {self.stream_index} "
                      f"of {self.path}, which lasts {sec:.1f} s")

    def _samples(self, sample: _Com) -> np.ndarray:
        buf = c_void_p()
        sample.call(41, (POINTER(c_void_p),), byref(buf), what="ConvertToContiguousBuffer")
        with _Com(buf.value) as b:
            ptr, max_len, cur_len = c_void_p(), c_uint32(), c_uint32()
            b.call(3, (POINTER(c_void_p), POINTER(c_uint32), POINTER(c_uint32)),
                   byref(ptr), byref(max_len), byref(cur_len), what="Lock")
            try:
                raw = ctypes.string_at(ptr.value, cur_len.value) if cur_len.value else b""
            finally:
                b.call(4, (), what="Unlock")
        n = self._native_channels
        x = np.frombuffer(raw, dtype=np.float32)
        x = x[: len(x) // n * n].reshape(-1, n)
        if n != self.channels:
            x = downmix_channels(x, self.channels)
        return x


def downmix_channels(x: np.ndarray, channels: int) -> np.ndarray:
    """(frames, n) -> (frames, channels) for channels 1 or 2. Three or more channels follow
    the ITU-R BS.775 stereo downmix (centre and surrounds at -3 dB, LFE left out), in
    WAVEFORMATEXTENSIBLE order without a channel mask: 3 = FL FR FC, 4 = FL FR FC LFE,
    5 = FL FR FC BL BR, 6+ = FL FR FC LFE BL BR .... The centre is where films and
    broadcasts put the dialogue, so it is never dropped."""
    n = x.shape[1]
    if n == channels:
        return x
    if n >= 3:
        k = np.float32(0.7071)
        left = x[:, 0] + k * x[:, 2]
        right = x[:, 1] + k * x[:, 2]
        surround = (3, 4) if n == 5 else (4, 5) if n >= 6 else None
        if surround is not None:
            left = left + k * x[:, surround[0]]
            right = right + k * x[:, surround[1]]
        gain = 1 + k * (2 if surround is not None else 1)
        stereo = np.stack([left, right], axis=1) / np.float32(gain)
    elif n == 2:
        stereo = x
    else:
        stereo = np.repeat(x, 2, axis=1)
    if channels == 2:
        return np.ascontiguousarray(stereo, dtype=np.float32)
    return stereo.mean(axis=1, keepdims=True).astype(np.float32)


# ----------------------------------------------------------------------------- encode


@dataclass
class VideoSpec:
    """A black H.264 video track (for test media that looks like a downloaded video)."""

    width: int = 128
    height: int = 72
    fps: int = 5
    bit_rate: int = 100_000


def write_audio(
    path: str,
    blocks: Iterable[np.ndarray],
    sample_rate: int,
    channels: int,
    codec: str = "mp3",
    bit_rate: int = 320_000,
    video: VideoSpec | None = None,
) -> int:
    """Encode int16 PCM blocks of shape (frames, channels) to `path` with Windows' own
    encoders. codec "mp3" writes an MP3 file (MPEG-1 Layer III: 32 / 44.1 / 48 kHz,
    32-320 kbps); "aac" writes an MPEG-4 file (.m4a / .mp4; 44.1 / 48 kHz, 96-192 kbps),
    optionally with a black H.264 `video` track. Returns the frames of PCM written."""
    if codec not in ("mp3", "aac"):
        raise ValueError(f"unsupported codec {codec!r}")
    if video is not None and codec != "aac":
        raise ValueError("a video track needs the MPEG-4 container (codec 'aac')")
    with _session() as api:
        out = c_void_p()  # MFCreateAttributes takes its out-pointer first
        _ok(api.mfplat.MFCreateAttributes(byref(out), 1), "MFCreateAttributes")
        with _Com(out.value) as attrs:
            attrs.set_guid(MF_TRANSCODE_CONTAINERTYPE,
                           CONTAINER_MP3 if codec == "mp3" else CONTAINER_MPEG4)
            writer = _create(api.mfreadwrite.MFCreateSinkWriterFromURL, path, None, attrs.p,
                             what=f"cannot create {path}")
        with writer:
            v_idx = _add_video(api, writer, video) if video is not None else None
            a_idx = _add_audio(api, writer, sample_rate, channels, codec, bit_rate)
            writer.call(5, (), what="BeginWriting")
            t = 0  # 100 ns
            frames_total = 0
            vt = 0  # next video frame time; frames are interleaved with the audio, because
            # the MPEG-4 sink stalls a stream that runs far ahead of the other
            frame_hns = HNS_PER_SEC // video.fps if video is not None else 0
            black = bytes(video.width * video.height * 4) if video is not None else b""
            for block in blocks:
                pcm = np.ascontiguousarray(block, dtype="<i2")
                if pcm.ndim == 1:
                    pcm = pcm.reshape(-1, 1)
                if pcm.shape[1] != channels:
                    raise ValueError(f"block has {pcm.shape[1]} channels, expected {channels}")
                if not len(pcm):
                    continue
                frames_total += len(pcm)
                end = frames_total * HNS_PER_SEC // sample_rate
                _write_sample(api, writer, a_idx, pcm.tobytes(), t, end - t)
                t = end
                while v_idx is not None and vt < t:
                    _write_sample(api, writer, v_idx, black, vt, frame_hns)
                    vt += frame_hns
            writer.call(11, (), what=f"finalizing {path}")
    return frames_total


def _add_audio(api: _Dlls, writer: _Com, sr: int, ch: int, codec: str, bit_rate: int) -> int:
    with _audio_type(api, AUDIO_MP3 if codec == "mp3" else AUDIO_AAC, sr, ch) as out:
        out.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bit_rate // 8)
        if codec == "mp3":
            out.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, 1)
        else:
            out.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
        idx = c_uint32()
        writer.call(3, (c_void_p, POINTER(c_uint32)), out.p, byref(idx),
                    what=f"no Windows {codec} encoder for {sr} Hz / {ch} ch / {bit_rate} bps")
    with _audio_type(api, AUDIO_PCM, sr, ch, 16) as inp:
        inp.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, 2 * ch)
        inp.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 2 * ch * sr)
        inp.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1)
        writer.call(4, (c_uint32, c_void_p, c_void_p), idx.value, inp.p, None,
                    what="SetInputMediaType (audio)")
    return idx.value


def _add_video(api: _Dlls, writer: _Com, v: VideoSpec) -> int:
    def video_type(subtype: GUID) -> _Com:
        t = _create(api.mfplat.MFCreateMediaType, what="MFCreateMediaType")
        t.set_guid(MF_MT_MAJOR_TYPE, MAJOR_VIDEO)
        t.set_guid(MF_MT_SUBTYPE, subtype)
        t.set_u32(MF_MT_INTERLACE_MODE, 2)  # progressive
        t.set_u64(MF_MT_FRAME_SIZE, (v.width << 32) | v.height)
        t.set_u64(MF_MT_FRAME_RATE, (v.fps << 32) | 1)
        t.set_u64(MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
        return t

    with video_type(VIDEO_H264) as out:
        out.set_u32(MF_MT_AVG_BITRATE, v.bit_rate)
        idx = c_uint32()
        writer.call(3, (c_void_p, POINTER(c_uint32)), out.p, byref(idx),
                    what="no Windows H.264 encoder")
    with video_type(VIDEO_RGB32) as inp:
        writer.call(4, (c_uint32, c_void_p, c_void_p), idx.value, inp.p, None,
                    what="SetInputMediaType (video)")
    return idx.value


def _write_sample(api: _Dlls, writer: _Com, stream: int, data: bytes, time_hns: int,
                  duration_hns: int) -> None:
    with _create(api.mfplat.MFCreateMemoryBuffer, len(data), what="MFCreateMemoryBuffer") as b:
        ptr, max_len, cur_len = c_void_p(), c_uint32(), c_uint32()
        b.call(3, (POINTER(c_void_p), POINTER(c_uint32), POINTER(c_uint32)),
               byref(ptr), byref(max_len), byref(cur_len), what="Lock")
        ctypes.memmove(ptr.value, data, len(data))
        b.call(4, (), what="Unlock")
        b.call(6, (c_uint32,), len(data), what="SetCurrentLength")
        with _create(api.mfplat.MFCreateSample, what="MFCreateSample") as s:
            s.call(42, (c_void_p,), b.p, what="AddBuffer")
            s.call(36, (c_int64,), time_hns, what="SetSampleTime")
            s.call(38, (c_int64,), duration_hns, what="SetSampleDuration")
            writer.call(6, (c_uint32, c_void_p), stream, s.p, what="WriteSample")
