"""File facts without a media library: container sniffing, title / artist / date tags and
the MP3 bitrate.

Pure Python (no mutagen, which is GPL). Readers cover what the analyzer reports:
- format: the container family from the file's magic bytes;
- tags: ID3v2.2-2.4 and ID3v1 (mp3), the iTunes ``ilst`` atoms of MPEG-4 (mp4 / m4a / mov),
  FLAC Vorbis comments, and WAV ``LIST/INFO``;
- the MP3 bitrate: the first frame header, or the Xing / Info / VBRI header of a VBR file.
Unknown or damaged structures yield None, never an exception.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

# container family names (ffprobe's demuxer names, so existing reports read the same)
MP4_FAMILY = "mov,mp4,m4a,3gp,3g2,mj2"
MATROSKA_FAMILY = "matroska,webm"


def sniff(path: Path) -> str:
    """The container family of `path` from its first bytes ('' when unknown)."""
    try:
        with open(path, "rb") as f:
            head = f.read(64)
    except OSError:
        return ""
    if head[:3] == b"ID3" or _mpeg_audio_header(head, 0) is not None:
        return "mp3"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[4:8] == b"ftyp":
        return MP4_FAMILY
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return MATROSKA_FAMILY
    if head[:8] == b"\x30\x26\xb2\x75\x8e\x66\xcf\x11":
        return "asf"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xF6) == 0xF0:
        return "aac"  # ADTS
    return ""


# ------------------------------------------------------------------------------- tags


@dataclass
class TagValues:
    title: str | None = None
    artist: str | None = None
    date: str | None = None

    def as_dict(self) -> dict[str, str]:
        return {k: v for k, v in (("title", self.title), ("artist", self.artist),
                                  ("date", self.date)) if v}


def read_tags(path: Path, family: str | None = None) -> TagValues:
    family = sniff(path) if family is None else family
    try:
        if family == "mp3":
            return id3_tags(path)
        if family == MP4_FAMILY:
            return mp4_tags(path)
        if family == "flac":
            return flac_tags(path)
        if family == "wav":
            return wav_tags(path)
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        pass
    return TagValues()


def _clean(s: str) -> str | None:
    s = s.replace("\x00", " ").strip()
    return s or None


# ID3 ------------------------------------------------------------------------------

_ID3_FRAMES = {  # frame id -> field (v2.3/2.4 ids, then v2.2 ids)
    "TIT2": "title", "TPE1": "artist", "TDRC": "date", "TYER": "date",
    "TT2": "title", "TP1": "artist", "TYE": "date",
}


def id3v2_size(data: bytes) -> int:
    """Bytes the leading ID3v2 tag occupies (header and footer included); 0 when none."""
    if len(data) < 10 or data[:3] != b"ID3":
        return 0
    size = _syncsafe(data[6:10])
    footer = 10 if data[5] & 0x10 else 0
    return 10 + size + footer


def _syncsafe(b: bytes) -> int:
    return (b[0] & 0x7F) << 21 | (b[1] & 0x7F) << 14 | (b[2] & 0x7F) << 7 | (b[3] & 0x7F)


def _id3_text(payload: bytes) -> str:
    if not payload:
        return ""
    enc, body = payload[0], payload[1:]
    if enc == 0:
        text = body.decode("latin-1")
    elif enc == 1:
        text = body.decode("utf-16")
    elif enc == 2:
        text = body.decode("utf-16-be")
    else:
        text = body.decode("utf-8", errors="replace")
    return text.split("\x00")[0]  # several values: the first


def id3_tags(path: Path) -> TagValues:
    out = TagValues()
    with open(path, "rb") as f:
        head = f.read(10)
        if head[:3] == b"ID3":
            major, flags = head[3], head[5]
            body = f.read(_syncsafe(head[6:10]))
            if flags & 0x80:  # unsynchronisation over the whole tag (v2.2 / v2.3)
                body = body.replace(b"\xff\x00", b"\xff")
            pos = 0
            if flags & 0x40 and major >= 3:  # extended header
                ext = struct.unpack(">I", body[:4])[0]
                pos = _syncsafe(body[:4]) if major == 4 else ext + 4
            id_len, hdr_len = (3, 6) if major == 2 else (4, 10)
            while pos + hdr_len <= len(body):
                fid = body[pos:pos + id_len]
                if not fid.strip(b"\x00"):
                    break  # padding
                if major == 2:
                    size = int.from_bytes(body[pos + 3:pos + 6], "big")
                elif major == 4:
                    size = _syncsafe(body[pos + 4:pos + 8])
                else:
                    size = struct.unpack(">I", body[pos + 4:pos + 8])[0]
                payload = body[pos + hdr_len:pos + hdr_len + size]
                key = _ID3_FRAMES.get(fid.decode("latin-1", errors="replace"))
                if key and getattr(out, key) is None:
                    setattr(out, key, _clean(_id3_text(payload)))
                pos += hdr_len + size
        if out.title is None or out.artist is None:  # ID3v1 at the end
            f.seek(0, 2)
            if f.tell() >= 128:
                f.seek(-128, 2)
                v1 = f.read(128)
                if v1[:3] == b"TAG":
                    out.title = out.title or _clean(v1[3:33].decode("latin-1"))
                    out.artist = out.artist or _clean(v1[33:63].decode("latin-1"))
                    out.date = out.date or _clean(v1[93:97].decode("latin-1"))
    return out


# MPEG-4 ------------------------------------------------------------------------------

_MP4_ITEMS = {b"\xa9nam": "title", b"\xa9ART": "artist", b"\xa9day": "date"}
_MP4_CONTAINERS = {b"moov", b"udta", b"meta", b"ilst"}


def mp4_tags(path: Path) -> TagValues:
    out = TagValues()
    with open(path, "rb") as f:
        f.seek(0, 2)
        _walk_mp4(f, 0, f.tell(), out, depth=0)
    return out


def _walk_mp4(f, start: int, end: int, out: TagValues, depth: int) -> None:
    pos = start
    while pos + 8 <= end and depth < 8:
        f.seek(pos)
        size, kind = struct.unpack(">I4s", f.read(8))
        header = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        body = pos + header
        if kind == b"meta":
            body += 4  # full box: version and flags
        if kind in _MP4_CONTAINERS:
            _walk_mp4(f, body, pos + size, out, depth + 1)
        elif kind in _MP4_ITEMS and depth >= 3:
            f.seek(body)
            item = f.read(min(size - header, 1 << 16))
            if len(item) >= 16 and item[4:8] == b"data":
                dsize = struct.unpack(">I", item[:4])[0]
                value = item[16:dsize]
                key = _MP4_ITEMS[kind]
                if getattr(out, key) is None:
                    setattr(out, key, _clean(value.decode("utf-8", errors="replace")))
        pos += size


# FLAC / WAV -------------------------------------------------------------------------


def _vorbis_comments(block: bytes) -> TagValues:
    out = TagValues()
    vendor_len = struct.unpack("<I", block[:4])[0]
    pos = 4 + vendor_len
    count = struct.unpack("<I", block[pos:pos + 4])[0]
    pos += 4
    for _ in range(count):
        n = struct.unpack("<I", block[pos:pos + 4])[0]
        entry = block[pos + 4:pos + 4 + n].decode("utf-8", errors="replace")
        pos += 4 + n
        key, _, value = entry.partition("=")
        field = {"TITLE": "title", "ARTIST": "artist", "DATE": "date"}.get(key.upper())
        if field and getattr(out, field) is None:
            setattr(out, field, _clean(value))
    return out


def flac_tags(path: Path) -> TagValues:
    with open(path, "rb") as f:
        if f.read(4) != b"fLaC":
            return TagValues()
        while True:
            hdr = f.read(4)
            if len(hdr) < 4:
                return TagValues()
            last, kind, length = hdr[0] & 0x80, hdr[0] & 0x7F, int.from_bytes(hdr[1:4], "big")
            if kind == 4:
                return _vorbis_comments(f.read(length))
            f.seek(length, 1)
            if last:
                return TagValues()


def wav_tags(path: Path) -> TagValues:
    out = TagValues()
    with open(path, "rb") as f:
        if f.read(12)[8:12] != b"WAVE":
            return out
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                return out
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"LIST":
                body = f.read(size)
                f.seek(size & 1, 1)  # an odd chunk's pad byte (review MED-15)
                if body[:4] == b"INFO":
                    pos = 4
                    while pos + 8 <= len(body):
                        sid, n = body[pos:pos + 4], struct.unpack("<I", body[pos + 4:pos + 8])[0]
                        field = {b"INAM": "title", b"IART": "artist", b"ICRD": "date"}.get(sid)
                        if field:
                            text = body[pos + 8:pos + 8 + n].decode("utf-8", errors="replace")
                            setattr(out, field, _clean(text))
                        pos += 8 + n + (n & 1)
            else:
                f.seek(size + (size & 1), 1)


# ------------------------------------------------------------------------------- Ogg


@dataclass
class OggInfo:
    codec: str  # "vorbis" | "opus" | "flac" | "speex" | "unknown"
    channels: int | None = None
    sample_rate: int | None = None
    bit_rate: int | None = None  # Vorbis nominal bitrate
    duration_sec: float | None = None


def ogg_info(path: Path) -> OggInfo | None:
    """Codec, layout and length of an Ogg file from its first packet and last page.

    miniaudio's own Vorbis probe opens files by a narrow path, so a Korean file name
    fails on Windows; this reader has no such limit."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - (1 << 16)))
            tail = f.read()
    except OSError:
        return None
    if head[:4] != b"OggS":
        return None
    granule = None
    last = tail.rfind(b"OggS")
    if last >= 0 and last + 14 <= len(tail):
        g = struct.unpack("<q", tail[last + 6:last + 14])[0]
        granule = g if g >= 0 else None
    i = head.find(b"\x01vorbis")
    if i >= 0 and i + 28 <= len(head):
        channels = head[i + 11]
        rate, _, nominal = struct.unpack("<IiI", head[i + 12:i + 24])
        return OggInfo(
            "vorbis", channels, rate or None, nominal if 0 < nominal < 1 << 31 else None,
            granule / rate if granule is not None and rate else None,
        )
    i = head.find(b"OpusHead")
    if i >= 0 and i + 19 <= len(head):
        channels, pre_skip = head[i + 9], struct.unpack("<H", head[i + 10:i + 12])[0]
        seconds = (granule - pre_skip) / 48000 if granule is not None else None
        return OggInfo("opus", channels, 48000, None, seconds)
    if b"\x7fFLAC" in head:
        return OggInfo("flac")
    if b"Speex   " in head:
        return OggInfo("speex")
    return OggInfo("unknown")


# ------------------------------------------------------------------------------- MP3

_MP3_BITRATES = {  # (version is MPEG-1, layer) -> kbps by index
    (True, 3): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (False, 3): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (True, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (False, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (True, 1): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (False, 1): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
}
_MP3_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


@dataclass
class _MpegHeader:
    mpeg1: bool
    layer: int
    bitrate_kbps: int
    sample_rate: int
    mono: bool

    @property
    def samples_per_frame(self) -> int:
        if self.layer == 1:
            return 384
        return 1152 if self.mpeg1 or self.layer == 2 else 576


def _mpeg_audio_header(data: bytes, pos: int) -> _MpegHeader | None:
    if pos + 4 > len(data):
        return None
    b1, b2, b3 = data[pos + 1], data[pos + 2], data[pos + 3]
    if data[pos] != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version = (b1 >> 3) & 3  # 3: MPEG-1, 2: MPEG-2, 0: MPEG-2.5
    layer = 4 - ((b1 >> 1) & 3)
    bi, si = b2 >> 4, (b2 >> 2) & 3
    if version == 1 or layer == 4 or bi in (0, 15) or si == 3:
        return None
    mpeg1 = version == 3
    return _MpegHeader(mpeg1, layer, _MP3_BITRATES[(mpeg1, layer)][bi],
                       _MP3_RATES[version][si], (b3 >> 6) == 3)


def mp3_bitrate(path: Path, duration_sec: float | None = None) -> int | None:
    """Bits per second of an MP3: the Xing / Info / VBRI average when present, else the
    first frame's bitrate (a CBR file's rate)."""
    try:
        with open(path, "rb") as f:
            head = f.read(10)
            start = id3v2_size(head)
            f.seek(start)
            data = f.read(1 << 16)
    except OSError:
        return None
    pos = next((i for i in range(min(len(data) - 4, 1 << 15))
                if _mpeg_audio_header(data, i) is not None), None)
    if pos is None:
        return None
    h = _mpeg_audio_header(data, pos)
    side = (32 if not h.mono else 17) if h.mpeg1 else (17 if not h.mono else 9)
    xing = pos + 4 + side
    if data[xing:xing + 4] in (b"Xing", b"Info"):
        flags = struct.unpack(">I", data[xing + 4:xing + 8])[0]
        fields, frames, nbytes = xing + 8, None, None
        if flags & 1:
            frames = struct.unpack(">I", data[fields:fields + 4])[0]
            fields += 4
        if flags & 2:
            nbytes = struct.unpack(">I", data[fields:fields + 4])[0]
        if data[xing:xing + 4] == b"Xing" and frames and nbytes:
            seconds = frames * h.samples_per_frame / h.sample_rate
            return round(nbytes * 8 / seconds)
    vbri = pos + 4 + 32
    if data[vbri:vbri + 4] == b"VBRI":
        nbytes, frames = struct.unpack(">II", data[vbri + 10:vbri + 18])
        if frames:
            return round(nbytes * 8 / (frames * h.samples_per_frame / h.sample_rate))
    return h.bitrate_kbps * 1000
