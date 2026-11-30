"""Input handling: video files become an mp3 first, audio files are decoded directly.

No FFmpeg. The media files are written locally: WAV with the standard library, mp3 and
mp4 (black H.264 video + AAC) with Windows' own encoders through audioanalizer.winmf, and
tag structures byte by byte. Nothing is downloaded. Tests that need Media Foundation skip
off Windows.
"""

from __future__ import annotations

import contextlib
import random
import shutil
import struct
import threading
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

from audioanalizer import dsp, media, mediainfo, winmf
from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context
from audioanalizer.pipeline.runner import run
from audioanalizer.pipeline.stages.ingest import Ingest
from tests.synth import natural_conversation

needs_mf = pytest.mark.skipif(not winmf.AVAILABLE, reason="needs Windows Media Foundation")


def _pcm16(audio: np.ndarray) -> np.ndarray:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")


def _write_wav(path: Path, audio: np.ndarray, sr: int = 16000, width: int = 2) -> None:
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    if width == 2:
        raw = _pcm16(audio).tobytes()
    else:  # 24-bit little endian
        v = (np.clip(audio, -1.0, 1.0) * 8388607).astype("<i4").reshape(-1)
        raw = b"".join(int(s).to_bytes(3, "little", signed=True) for s in v)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(raw)


def _blocks(pcm: np.ndarray, n: int = 4096):
    return [pcm[i:i + n] for i in range(0, len(pcm), n)]


def _id3v23(frames: list[tuple[str, bytes]]) -> bytes:
    body = b"".join(fid.encode() + struct.pack(">I", len(p)) + b"\0\0" + p for fid, p in frames)
    body += b"\0" * 64  # padding
    n = len(body)
    size = bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])
    return b"ID3\x03\x00\x00" + size + body


@pytest.fixture(scope="module")
def media_dir(tmp_path_factory) -> Path:
    """speech.wav (16 kHz mono); with Media Foundation also talk.mp4 (black H.264 video +
    48 kHz stereo AAC, what a YouTube download looks like) and cover.mp3 (an ID3 tag with
    a picture and a Korean title in front of a 48 kHz mono mp3)."""
    d = tmp_path_factory.mktemp("media")
    audio, _, _ = natural_conversation()
    _write_wav(d / "speech.wav", audio)
    if winmf.AVAILABLE:
        up = resample_poly(audio, 3, 1).astype(np.float32)  # 16 -> 48 kHz
        stereo = _pcm16(np.stack([up, up], axis=1))
        winmf.write_audio(str(d / "talk.mp4"), _blocks(stereo), 48000, 2, codec="aac",
                          bit_rate=128_000, video=winmf.VideoSpec())
        plain = d / "plain.mp3"
        winmf.write_audio(str(plain), _blocks(_pcm16(up).reshape(-1, 1)), 48000, 1,
                          codec="mp3", bit_rate=128_000)
        tag = _id3v23([
            ("TIT2", b"\x01" + "회의 녹음".encode("utf-16") + b"\0\0"),
            ("TPE1", b"\x00Kim\x00"),
            ("TYER", b"\x002024"),
            ("APIC", b"\x00image/jpeg\x00\x03\x00" + b"\xff\xd8\xff\xe0" + bytes(2000)),
        ])
        (d / "cover.mp3").write_bytes(tag + plain.read_bytes())
    return d


# ------------------------------------------------------------------- pure functions


def test_format_label_prefers_the_extension():
    assert media.format_label("mov,mp4,m4a,3gp,3g2,mj2", ".mp4") == "mp4"
    assert media.format_label("mov,mp4,m4a,3gp,3g2,mj2", ".M4A") == "m4a"
    assert media.format_label("matroska,webm", ".webm") == "webm"
    assert media.format_label("matroska,webm", ".mkv") == "matroska"
    assert media.format_label("mp3", ".mp3") == "mp3"
    assert media.format_label("", ".flac") == "flac"


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, n).astype(np.float32)


def test_downmix_identical_channels_is_mono():
    x = _noise(16000, 0)
    mix = media.downmix(np.stack([x, x], axis=1))
    assert mix.correlation == pytest.approx(1.0)
    assert mix.effectively_mono and mix.channel_used == "mix" and mix.note is None
    np.testing.assert_allclose(mix.mono, x, atol=1e-7)


def test_downmix_independent_channels_is_stereo():
    mix = media.downmix(np.stack([_noise(16000, 1), _noise(16000, 2)], axis=1))
    assert abs(mix.correlation) < 0.05
    assert not mix.effectively_mono and mix.channel_used == "mix"


def test_downmix_drops_a_silent_channel_instead_of_halving_the_level():
    x = _noise(16000, 3)
    mix = media.downmix(np.stack([np.zeros_like(x), x], axis=1))
    assert mix.channel_used == "right" and mix.effectively_mono
    assert mix.correlation is None and "left channel is silent" in mix.note
    np.testing.assert_array_equal(mix.mono, x)


def test_downmix_does_not_sum_phase_inverted_channels():
    x = _noise(16000, 4)
    mix = media.downmix(np.stack([x, -x], axis=1))
    assert mix.correlation == pytest.approx(-1.0)
    assert mix.channel_used == "left" and not mix.effectively_mono and "phase-inverted" in mix.note
    assert np.abs(mix.mono).max() > 0.1  # the plain average would be all zeros


def test_downmix_mono_input_passes_through():
    x = _noise(100, 5)
    mix = media.downmix(x)
    assert mix.channel_used == "mono" and mix.correlation is None and mix.effectively_mono


@pytest.mark.parametrize("sr_in,sr_out", [
    (48000, 16000), (44100, 16000), (22050, 16000), (8000, 16000), (16000, 48000),
    (32000, 44100), (16000, 16000),
])
@pytest.mark.parametrize("channels", [1, 2])
def test_stream_resampler_equals_one_whole_signal_call(sr_in, sr_out, channels):
    rng = np.random.default_rng(sr_in + sr_out + channels)
    x = rng.normal(0, 0.2, (int(sr_in * 1.37) + 7, channels)).astype(np.float32)
    rs = media.StreamResampler(sr_in, sr_out, channels, block_sec=0.05)  # many short blocks
    pieces, i = [], 0
    for n in rng.integers(1, sr_in // 7, 400):  # irregular block sizes, as decoders deliver
        if i >= len(x):
            break
        pieces.extend(rs.push(x[i:i + n]))
        i += n
    pieces.extend(rs.finish())
    got = np.concatenate(pieces)
    want = x if sr_in == sr_out else resample_poly(x, sr_out // np.gcd(sr_in, sr_out),
                                                   sr_in // np.gcd(sr_in, sr_out), axis=0)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_mp3_rate_keeps_layer_iii_rates_and_maps_the_rest_evenly():
    assert [media.mp3_sample_rate(r) for r in (32000, 44100, 48000)] == [32000, 44100, 48000]
    assert media.mp3_sample_rate(22050) == 44100 and media.mp3_sample_rate(11025) == 44100
    assert media.mp3_sample_rate(16000) == 48000 and media.mp3_sample_rate(96000) == 48000
    assert media.mp3_sample_rate(88200) == 44100 and media.mp3_sample_rate(37800) == 48000


def test_sniff_reads_the_magic_bytes_not_the_extension(tmp_path):
    cases = {
        "mp3": b"ID3\x04\x00\x00\x00\x00\x00\x00",
        "wav": b"RIFF\x00\x00\x00\x00WAVEfmt ",
        "flac": b"fLaC\x00\x00\x00\x22",
        "ogg": b"OggS\x00\x02",
        mediainfo.MP4_FAMILY: b"\x00\x00\x00\x18ftypisom",
        mediainfo.MATROSKA_FAMILY: b"\x1a\x45\xdf\xa3\x01",
        "asf": b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9",
        "aac": b"\xff\xf1\x50\x80",
    }
    for family, head in cases.items():
        p = tmp_path / "file.bin"
        p.write_bytes(head + bytes(64))
        assert mediainfo.sniff(p) == family, family
    p.write_bytes(b"plain text, not media")
    assert mediainfo.sniff(p) == ""


def test_id3_tags_v23_utf16_v24_utf8_and_v1_fallback(tmp_path):
    p = tmp_path / "a.mp3"
    p.write_bytes(_id3v23([("TIT2", b"\x01" + "회의".encode("utf-16") + b"\0\0"),
                           ("TPE1", b"\x00Lee"), ("TYER", b"\x001999")]))
    assert mediainfo.read_tags(p).as_dict() == {"title": "회의", "artist": "Lee", "date": "1999"}

    body = b"TIT2" + bytes([0, 0, 0, 7]) + b"\0\0" + b"\x03" + "제목".encode()  # syncsafe size
    p.write_bytes(b"ID3\x04\x00\x00" + bytes([0, 0, 0, len(body)]) + body)
    assert mediainfo.read_tags(p).title == "제목"

    v1 = b"TAG" + b"Old Title".ljust(30, b"\0") + b"Old Artist".ljust(30, b"\0")
    v1 += b"Album".ljust(30, b"\0") + b"1987" + bytes(31)
    p.write_bytes(b"\xff\xfb\x90\x64" + bytes(400) + v1)
    assert mediainfo.read_tags(p).as_dict() == {"title": "Old Title", "artist": "Old Artist",
                                                "date": "1987"}


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def test_mp4_ilst_tags(tmp_path):
    def item(kind: bytes, text: str) -> bytes:
        return _box(kind, _box(b"data", b"\0\0\0\x01\0\0\0\0" + text.encode()))

    ilst = _box(b"ilst", item(b"\xa9nam", "인터뷰") + item(b"\xa9ART", "Park")
                + item(b"\xa9day", "2025-03-01"))
    meta = _box(b"meta", b"\0\0\0\0" + _box(b"hdlr", bytes(25)) + ilst)
    moov = _box(b"moov", _box(b"mvhd", bytes(100)) + _box(b"udta", meta))
    p = tmp_path / "t.m4a"
    p.write_bytes(_box(b"ftyp", b"M4A \0\0\0\0M4A isom") + _box(b"mdat", bytes(64)) + moov)
    assert mediainfo.read_tags(p).as_dict() == {"title": "인터뷰", "artist": "Park",
                                                "date": "2025-03-01"}


def test_flac_vorbis_comment_tags(tmp_path):
    entries = [b"TITLE=Seminar", "ARTIST=최".encode(), b"DATE=2023"]
    vc = struct.pack("<I", 4) + b"test" + struct.pack("<I", len(entries))
    vc += b"".join(struct.pack("<I", len(e)) + e for e in entries)
    data = b"fLaC" + b"\x00" + (34).to_bytes(3, "big") + bytes(34)
    data += bytes([0x80 | 4]) + len(vc).to_bytes(3, "big") + vc
    p = tmp_path / "t.flac"
    p.write_bytes(data)
    assert mediainfo.read_tags(p).as_dict() == {"title": "Seminar", "artist": "최", "date": "2023"}


def test_wav_tags_after_an_odd_sized_list_chunk(tmp_path):
    """Review MED-15: a RIFF chunk of odd size is followed by a pad byte; the INFO list
    after an odd-sized LIST (here an `adtl` one) is still found."""
    p = tmp_path / "odd.wav"
    _write_wav(p, _noise(16000, 6), sr=16000)
    adtl = b"adtl" + b"x" * 5  # 9 bytes
    raw = "강의".encode() + b"\0"  # 7 bytes, padded
    info = b"INFO" + b"INAM" + struct.pack("<I", len(raw)) + raw + b"\0"
    data = bytearray(p.read_bytes() + b"LIST" + struct.pack("<I", len(adtl)) + adtl + b"\0"
                     + b"LIST" + struct.pack("<I", len(info)) + info)
    data[4:8] = struct.pack("<I", len(data) - 8)
    p.write_bytes(bytes(data))
    assert mediainfo.wav_tags(p).title == "강의"


def test_wav_list_info_tags_and_probe(tmp_path):
    p = tmp_path / "t.wav"
    _write_wav(p, _noise(16000, 6), sr=16000)
    info = b"INFO"
    for sid, text in ((b"INAM", "강의"), (b"IART", "Choi")):
        raw = text.encode() + b"\0"
        info += sid + struct.pack("<I", len(raw)) + raw + (b"\0" if len(raw) & 1 else b"")
    data = bytearray(p.read_bytes() + b"LIST" + struct.pack("<I", len(info)) + info)
    data[4:8] = struct.pack("<I", len(data) - 8)
    p.write_bytes(bytes(data))
    pr = media.probe(p)
    assert pr.tags == {"title": "강의", "artist": "Choi"}
    a = pr.audio
    assert pr.format_name == "wav" and a.codec == "pcm_s16le" and a.bit_rate == 256000
    assert a.sample_rate_hz == 16000 and a.channels == 1 and pr.duration_sec == pytest.approx(1.0)


def test_mp3_bitrate_from_a_xing_header(tmp_path):
    # MPEG-1 Layer III, 128 kbps, 44.1 kHz, stereo: Xing sits after 32 bytes of side info
    frames, nbytes = 1000, 2_000_000
    xing = b"Xing" + struct.pack(">III", 3, frames, nbytes)
    p = tmp_path / "vbr.mp3"
    p.write_bytes(b"\xff\xfb\x90\x64" + bytes(32) + xing + bytes(400))
    assert mediainfo.mp3_bitrate(p) == round(nbytes * 8 / (frames * 1152 / 44100))
    p.write_bytes(b"\xff\xfb\x90\x64" + bytes(400))  # no Xing: the frame's own rate
    assert mediainfo.mp3_bitrate(p) == 128000


def test_ogg_vorbis_and_opus_headers(tmp_path):
    def page(granule: int, packet: bytes, kind: int) -> bytes:
        return (b"OggS\x00" + bytes([kind]) + struct.pack("<q", granule) + bytes(12)
                + bytes([1, len(packet)]) + packet)

    vorbis = b"\x01vorbis" + struct.pack("<IBIiIi", 0, 2, 44100, 0, 128000, 0) + b"\xb8\x01"
    p = tmp_path / "t.ogg"
    p.write_bytes(page(0, vorbis, 2) + bytes(100) + page(44100 * 3, b"x" * 10, 4))
    o = mediainfo.ogg_info(p)
    assert (o.codec, o.channels, o.sample_rate, o.bit_rate) == ("vorbis", 2, 44100, 128000)
    assert o.duration_sec == pytest.approx(3.0)

    opus = b"OpusHead\x01\x02" + struct.pack("<HIhB", 312, 48000, 0, 0)
    p.write_bytes(page(0, opus, 2) + page(48000 * 2 + 312, b"x" * 10, 4))
    o = mediainfo.ogg_info(p)
    assert (o.codec, o.channels) == ("opus", 2) and o.duration_sec == pytest.approx(2.0)


# ------------------------------------------------------------- decoding (miniaudio)


def test_wav_44k_stereo_is_resampled_like_one_resample_poly_call(tmp_path):
    x = np.stack([_noise(44100 * 2, 7), _noise(44100 * 2, 8)], axis=1)
    p = tmp_path / "s.wav"
    _write_wav(p, x, sr=44100)
    got = media.decode(p, 16000, channels=2)
    ref = resample_poly(_pcm16(x).astype(np.float32) / 32768, 160, 441, axis=0)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-5)
    mono = media.decode(p, 16000, channels=1)
    np.testing.assert_allclose(mono, ref.mean(axis=1), atol=1e-5)


def test_24_bit_wav_and_a_korean_file_name(tmp_path):
    x = _noise(8000, 9)
    p = tmp_path / "한국어 녹음 파일.wav"
    _write_wav(p, x, sr=8000, width=3)
    pr = media.probe(p)
    assert pr.audio.codec == "pcm_s24le" and pr.audio.bit_rate == 8000 * 24
    got = media.decode(p, 8000)
    np.testing.assert_allclose(got, x, atol=1e-6)


def test_surround_wav_is_downmixed_to_stereo_itu(tmp_path):
    rng = np.random.default_rng(10)
    x = rng.normal(0, 0.05, (4800, 6)).astype(np.float32)  # FL FR FC LFE BL BR
    p = tmp_path / "51.wav"
    _write_wav(p, x, sr=48000)
    got = media.decode(p, 48000, channels=2)
    q = _pcm16(x).astype(np.float32) / 32768
    np.testing.assert_allclose(got, winmf.downmix_channels(q, 2), atol=1e-6)


# ------------------------------------------------------------------- ingest stage


def _ingest(path: Path, cfg: Config | None = None) -> Context:
    ctx = Context(config=cfg or Config.model_free(), input_path=path)
    Ingest()(ctx)
    return ctx


def test_audio_input_is_decoded_directly_and_keep_mp3_is_ignored(media_dir, tmp_path):
    cfg = Config.model_free()
    cfg.keep_mp3 = tmp_path / "unused.mp3"
    ctx = _ingest(media_dir / "speech.wav", cfg)
    assert ctx.input_info.audio_extraction is None
    assert ctx.input_info.format == "wav" and ctx.input_info.audio_codec == "pcm_s16le"
    assert not (tmp_path / "unused.mp3").exists()
    assert any(w.code == "KEEP_MP3_IGNORED" for w in ctx.warnings)
    audio, _, _ = natural_conversation()
    assert len(ctx.audio) == len(audio)
    np.testing.assert_allclose(ctx.audio, audio, atol=2e-4)  # int16 round trip only


def test_unreadable_file_raises_media_error(tmp_path):
    bad = tmp_path / "not_media.mp4"
    bad.write_bytes(b"this is not a media file")
    with pytest.raises(media.MediaError):
        media.probe(bad)
    with pytest.raises(media.MediaError):
        media.probe(tmp_path / "missing.mp3")


@needs_mf
def test_cover_art_is_not_video_and_id3_tags_are_read(media_dir):
    p = media.probe(media_dir / "cover.mp3")
    assert not p.has_video
    assert p.tags == {"title": "회의 녹음", "artist": "Kim", "date": "2024"}
    ctx = _ingest(media_dir / "cover.mp3")
    info = ctx.input_info
    assert info.format == "mp3" and info.audio_codec == "mp3" and info.bitrate_kbps == 128
    assert info.sample_rate_hz == 48000 and info.channels == 1
    assert not info.has_video and info.video_codec is None and info.audio_extraction is None
    assert info.tags.title == "회의 녹음" and info.tags.artist == "Kim"
    assert info.duration_sec == pytest.approx(30.0, abs=0.1)
    assert ctx.extras["effectively_mono"] is True and ctx.extras["stereo_correlation"] is None


@needs_mf
def test_mp4_is_converted_to_mp3_and_analyzed(media_dir, tmp_path, no_network):
    cfg = Config.model_free()
    cfg.keep_mp3 = tmp_path / "kept"  # a folder: the mp3 lands inside as talk.mp3
    cfg.keep_mp3.mkdir()
    out = run(media_dir / "talk.mp4", cfg)

    info = out.input
    assert info.file_name == "talk.mp4" and info.format == "mp4"
    assert info.has_video and info.video_codec == "h264"
    assert info.audio_codec == "aac" and info.sample_rate_hz == 48000 and info.channels == 2
    assert info.bitrate_kbps == 128
    assert info.duration_sec == pytest.approx(30.0, abs=0.1)
    assert info.sha256 == media.sha256_of(media_dir / "talk.mp4")

    ex = info.audio_extraction
    assert ex is not None and ex.codec == "mp3"
    assert ex.bitrate_kbps == 320 and ex.sample_rate_hz == 48000 and ex.channels == 2
    assert ex.source_stream_index == media.probe(media_dir / "talk.mp4").audio.index
    assert ex.audio_stream_count == 1
    kept = Path(ex.kept_path)
    assert kept == tmp_path / "kept" / "talk.mp3" and kept.exists()
    assert media.probe(kept).audio.codec == "mp3"

    # the upmixed mono speech arrives as two identical channels
    assert out.audio_quality.stereo_correlation >= 0.98
    assert out.audio_quality.is_effectively_mono is True
    assert not any(w.code == "SINGLE_CHANNEL_ANALYZED" for w in out.analysis.warnings)

    # same conclusions as the wav pipeline test after AAC -> mp3 -> 16 kHz
    assert out.conversation.speaker_count == 2
    dominant = max(out.conversation.speech_share, key=out.conversation.speech_share.get)
    assert out.main_speaker_candidates[0].speaker_id == dominant


def _clicks_mp4(path: Path, sr: int, channels: int, at_sec: list[float], dur: float = 6.0):
    """An mp4 (AAC + H.264) of silence with short clicks at `at_sec`."""
    x = np.zeros((round(dur * sr), channels), np.float32)
    for t in at_sec:
        i = round(t * sr)
        x[i : i + 48] = 0.8 * np.hanning(48)[:, None]
    winmf.write_audio(str(path), _blocks(_pcm16(x)), sr, channels, codec="aac",
                      bit_rate=128_000 if channels > 1 else 96_000, video=winmf.VideoSpec())


@needs_mf
@pytest.mark.parametrize(("sr", "channels"), [(44100, 2), (48000, 1)])
def test_video_audio_keeps_its_timing_through_the_mp3(tmp_path, sr, channels):
    """The mp3 the analysis runs on must not shift the video's times: Windows' encoder
    primes the mp3 with 1201 frames, which are dropped on decode. Mono video (phone /
    Zoom recordings) must convert too: the encoder takes at most 128 kbps for mono."""
    clicks = [1.0, 2.5, 4.75]
    src = tmp_path / f"clicks_{sr}_{channels}.mp4"
    _clicks_mp4(src, sr, channels, clicks)
    ctx = _ingest(src)
    ex = ctx.input_info.audio_extraction
    assert ex is not None and ex.channels == channels
    assert ex.bitrate_kbps == (320 if channels == 2 else media.MP3_MONO_MAX_KBPS)
    x = np.abs(ctx.audio)
    for t in clicks:
        lo = round((t - 0.1) * 16000)
        peak = (lo + int(np.argmax(x[lo : lo + 3200]))) / 16000
        assert peak == pytest.approx(t + 24 / sr, abs=0.002), t  # the click's centre
    # the encoders drop at most a frame or two at the very end
    assert ctx.input_info.duration_sec == pytest.approx(6.0, abs=0.1)


@needs_mf
def test_temporary_mp3_is_deleted_without_keep(media_dir, monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    ctx = _ingest(media_dir / "talk.mp4")
    assert ctx.input_info.audio_extraction.kept_path is None
    assert list(tmp_path.iterdir()) == []


@needs_mf
def test_keep_mp3_never_touches_the_input_and_a_failure_is_a_warning(media_dir, tmp_path):
    src = tmp_path / "clip.mp4"
    shutil.copyfile(media_dir / "talk.mp4", src)
    cfg = Config.model_free()
    cfg.keep_mp3 = src
    ctx = _ingest(src, cfg)  # the analysis goes on
    assert media.probe(src).has_video  # untouched
    assert ctx.input_info.audio_extraction.kept_path is None
    assert [w.code for w in ctx.warnings].count("KEEP_MP3_FAILED") == 1


@needs_mf
def test_keep_mp3_to_a_folder_that_does_not_exist_yet(media_dir, tmp_path):
    cfg = Config.model_free()
    cfg.keep_mp3 = tmp_path / "out"  # no .mp3 suffix: a folder, created
    ctx = _ingest(media_dir / "talk.mp4", cfg)
    kept = Path(ctx.input_info.audio_extraction.kept_path)
    assert kept == tmp_path / "out" / "talk.mp3" and kept.is_file()


@needs_mf
def test_m4a_audio_only_is_decoded_through_media_foundation(tmp_path):
    x = _noise(48000 * 2, 11) * 3
    p = tmp_path / "voice.m4a"
    winmf.write_audio(str(p), _blocks(_pcm16(np.stack([x, x], axis=1))), 48000, 2,
                      codec="aac", bit_rate=128_000)
    pr = media.probe(p)
    assert pr.format_name == mediainfo.MP4_FAMILY and not pr.has_video
    assert pr.audio.codec == "aac" and pr.audio.channels == 2
    y = media.decode(p, 16000, channels=2)
    assert abs(len(y) - 32000) < 16000 * 0.1  # AAC priming / padding only
    assert np.corrcoef(y[:, 0], y[:, 1])[0, 1] > 0.99


def test_the_aac_channel_configuration_is_read_from_the_media_type_s_user_data():
    head = bytes(12)  # HEAACWAVEINFO past WAVEFORMATEX, payload type 0: raw AAC
    # a MELD clip's (FFmpeg's 6.0 layout, in a program config element), 5.1, stereo
    assert winmf.aac_channel_config(head + bytes.fromhex("1180 04c8 4400 2000 c40d")) == 0
    assert winmf.aac_channel_config(head + bytes.fromhex("11b0 56e5 00")) == 6
    assert winmf.aac_channel_config(head + bytes.fromhex("1210")) == 2
    explicit = ((2 << 32) | (15 << 28) | (48000 << 4) | 1) << 3  # a 24-bit rate, mono
    assert winmf.aac_channel_config(head + explicit.to_bytes(5, "big")) == 1
    adts = (1).to_bytes(2, "little") + bytes(10) + bytes.fromhex("1210")
    assert winmf.aac_channel_config(adts) is None
    assert winmf.aac_channel_config(head) is None


class _EndsAtOnce:
    """A source reader whose ReadSample reports the end of the stream at once."""

    def __init__(self, real):
        self.real, self.p = real, real.p

    def call(self, index, argtypes, *args, what="COM call"):
        if index != 9:
            return self.real.call(index, argtypes, *args, what=what)
        args[3]._obj.value = winmf.READERF_ENDOFSTREAM  # dwStreamFlags
        return 0


@needs_mf
@pytest.mark.parametrize("pce", [False, True])
def test_a_stream_that_ends_before_any_audio_is_an_error_not_silence(tmp_path, pce):
    """1,249 of MELD's 2,610 test clips (6-channel AAC, the layout in a program config element)
    decoded as 0 s without an error: Windows' AAC decoder reports the end of such a stream at
    once."""
    x = _noise(48000 * 2, 12) * 3
    p = tmp_path / "voice.m4a"
    winmf.write_audio(str(p), _blocks(_pcm16(x.reshape(-1, 1))), 48000, 1, codec="aac",
                      bit_rate=96_000)
    with winmf.AudioReader(str(p), 0, channels=1) as r:
        assert r.aac_config == 1  # read from the encoder's own AudioSpecificConfig
        real, r._reader = r._reader, _EndsAtOnce(r._reader)
        if pce:
            r.aac_config = 0
        try:
            with pytest.raises(winmf.MfError,
                               match="program config element" if pce else "decoded no audio"):
                list(r.blocks())
        finally:
            r._reader = real


@pytest.mark.parametrize("n", [3, 4])
def test_dialogue_in_the_centre_channel_survives_the_downmix(tmp_path, n):
    """Review A9: a 3.0 / 3.1 file with the dialogue in FC decoded as digital silence."""
    rng = np.random.default_rng(11)
    x = np.zeros((48000, n), dtype=np.float32)
    x[:, 2] = rng.normal(0, 0.1, 48000)  # FC only
    p = tmp_path / f"c{n}.wav"
    _write_wav(p, x, sr=48000)
    got = media.decode(p, 16000, channels=1)
    assert np.abs(got).max() > 0.05


# --------------------------------------- decoding ahead, threaded resampling (2026-11-19)


def _fake_open(blocks, fail_at=None, opened=None):
    """A stand-in for media._open_audio: yields (48000, the blocks), raising MediaError before
    block `fail_at` (or on opening when fail_at is -1); `opened` logs entry and exit."""
    @contextlib.contextmanager
    def fake(path, audio_index, channels):
        if fail_at == -1:
            raise media.MediaError(f"could not decode {path.name}: unopenable")
        if opened is not None:
            opened.append("open")

        def gen():
            for i, b in enumerate(blocks):
                if i == fail_at:
                    raise media.MediaError(f"could not decode {path.name}: damaged")
                yield b

        try:
            yield 48000, gen()
        finally:
            if opened is not None:
                opened.append("close")
    return fake


def _decoding_threads():
    return [t for t in threading.enumerate() if t.name == "audioanalizer-decode"]


@pytest.mark.parametrize("sizes", ["mf", "miniaudio", "mixed"])
def test_decoding_ahead_gives_the_decoder_s_samples_joined_at_its_block_ends(monkeypatch, sizes):
    rng = random.Random(len(sizes))
    n = {"mf": [1024] * 300, "miniaudio": [media.DECODE_BLOCK_FRAMES] * 7 + [5000],
         "mixed": [rng.randrange(1, 70000) for _ in range(60)]}[sizes]
    blocks = [np.full((k, 2), i, np.float32) for i, k in enumerate(n)]
    ends = set(np.cumsum(n).tolist())
    monkeypatch.setattr(media, "_open_audio", _fake_open(blocks))
    with media._open_audio_ahead(Path("x.m4a"), 0, 2) as (sr, got):
        got = list(got)
    assert sr == 48000
    assert np.array_equal(np.concatenate(got), np.concatenate(blocks))
    assert all(len(g) >= media.DECODE_AHEAD_FRAMES for g in got[:-1])
    assert set(np.cumsum([len(g) for g in got]).tolist()) <= ends  # joined, never cut
    assert not _decoding_threads()


def test_the_decoding_joins_blocks_to_the_level_meter_s_least_block():
    # so the meter measures the same arrays as when it held the decoder's blocks itself
    assert media.DECODE_AHEAD_FRAMES == dsp._METER_MIN_BLOCK


def test_decoding_errors_reach_the_caller_where_it_meets_them(monkeypatch):
    blocks = [np.zeros((40000, 2), np.float32)] * 5
    monkeypatch.setattr(media, "_open_audio", _fake_open(blocks, fail_at=-1))
    with pytest.raises(media.MediaError, match="unopenable"),             media._open_audio_ahead(Path("x.m4a"), 0, 2):
        pass
    opened = []
    monkeypatch.setattr(media, "_open_audio", _fake_open(blocks, fail_at=3, opened=opened))
    took = 0
    with pytest.raises(media.MediaError, match="damaged"),             media._open_audio_ahead(Path("x.m4a"), 0, 2) as (_, got):
        for _ in got:
            took += 1
    assert took == 3 and opened == ["open", "close"]
    assert not _decoding_threads()


def test_leaving_early_stops_the_decoding_thread(monkeypatch):
    opened = []

    def endless():
        while True:
            yield np.zeros((media.DECODE_AHEAD_FRAMES, 2), np.float32)

    @contextlib.contextmanager
    def fake(path, audio_index, channels):
        opened.append("open")
        try:
            yield 48000, endless()
        finally:
            opened.append("close")

    monkeypatch.setattr(media, "_open_audio", fake)
    with pytest.raises(RuntimeError, match="caller"),             media._open_audio_ahead(Path("x.m4a"), 0, 2) as (_, got):
        next(got)
        raise RuntimeError("the caller's own error")
    assert opened == ["open", "close"] and not _decoding_threads()


@pytest.mark.parametrize(("sr_in", "sr_out"), [(44100, 16000), (48000, 16000), (22050, 16000),
                                               (8000, 16000), (32000, 48000)])
def test_a_threaded_stereo_resampler_equals_the_two_channel_call(sr_in, sr_out):
    rng = np.random.default_rng(sr_in)
    x = rng.standard_normal((sr_in * 3 + 17, 2)).astype(np.float32)
    x[:, 1] *= 0.3
    cuts = sorted(random.Random(sr_in).sample(range(1, len(x)), 40))
    outs = []
    for threaded in (False, True):
        rs = media.StreamResampler(sr_in, sr_out, 2, block_sec=0.25, threaded=threaded)
        assert (rs._pool is not None) == threaded
        pieces = [y for a, b in zip([0, *cuts], [*cuts, len(x)], strict=True) for y in rs.push(x[a:b])]
        pieces += rs.finish()
        rs.close()
        outs.append(np.concatenate(pieces))
    assert outs[1].dtype == outs[0].dtype and np.array_equal(outs[1], outs[0])
    assert np.array_equal(outs[0], resample_poly(x, *_ratio(sr_in, sr_out), axis=0).astype(np.float32))


def _ratio(sr_in, sr_out):
    import math

    g = math.gcd(sr_in, sr_out)
    return sr_out // g, sr_in // g


def test_mono_and_unresampled_audio_take_no_resampling_thread():
    assert media.StreamResampler(44100, 16000, 1, threaded=True)._pool is None
    assert media.StreamResampler(16000, 16000, 2, threaded=True)._pool is None


def test_the_hash_read_beside_the_decoding_is_the_file_s(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(bytes(range(256)) * 9000)
    assert media.Sha256Ahead(p).result() == media.sha256_of(p)
    with pytest.raises(FileNotFoundError):
        media.Sha256Ahead(tmp_path / "missing.bin").result()


@needs_mf
@pytest.mark.parametrize(("sr", "channels"), [(48000, 2), (44100, 1)])
def test_a_video_s_mp3_keeps_the_end_of_its_audio(tmp_path, sr, channels):
    """Media Foundation's AAC decoder gives 1,024-frame blocks, and Windows' MP3 encoder fed
    samples of exactly 1,024 frames leaves out the last 1,201 frames of the signal; the
    extraction hands it MP3_WRITE_FRAMES at a time."""
    src = tmp_path / "v.mp4"
    _clicks_mp4(src, sr, channels, [1.0], dur=3.0)
    stream = media.probe(src).audio
    with media._open_audio(src, stream.audio_index, channels) as (_, blocks):
        source = np.concatenate(list(blocks))
    dst = tmp_path / "v.mp3"
    media.extract_mp3(src, dst, stream)
    y = media.decode(dst, sr, channels=channels, skip_frames=media.MP3_ENCODER_DELAY_FRAMES)
    y = y.reshape(len(y), -1)
    assert len(y) >= len(source)
    # the end of the source's audio is there: its last 50 ms of silence-and-AAC-padding
    # decode as such, not as the mp3's own padding cut short
    assert np.max(np.abs(y[len(source) - round(0.05 * sr):len(source)])) < 0.01


@needs_mf
def test_the_mp3_reports_the_frames_of_audio_it_was_given(tmp_path):
    src = tmp_path / "v.mp4"
    _clicks_mp4(src, 48000, 2, [1.0], dur=2.0)
    stream = media.probe(src).audio
    with media._open_audio(src, stream.audio_index, 2) as (_, blocks):
        n = sum(len(b) for b in blocks)
    written = media.extract_mp3(src, tmp_path / "v.mp3", stream)
    assert written.sample_rate_hz == 48000 and written.frames == n


@needs_mf
def test_a_video_longer_than_its_audio_keeps_the_audio_s_length(tmp_path, monkeypatch):
    """Review MED-16: the container's duration is the longest track's; a video track that
    runs on past the audio must not leave the mp3's padding in the analysis signal."""
    src = tmp_path / "long_video.mp4"
    _clicks_mp4(src, 48000, 1, [1.0], dur=3.0)
    exact = _ingest(src).input_info.duration_sec
    real = media.probe

    def longer(path, *a, **k):
        p = real(path, *a, **k)
        if Path(path) == src:
            for s in p.audio_streams:
                s.duration_sec = (s.duration_sec or 0.0) + 5.0
        return p

    monkeypatch.setattr(media, "probe", longer)
    assert media.probe(src).audio.duration_sec > 7.5
    assert _ingest(src).input_info.duration_sec == exact
    assert exact == pytest.approx(3.0, abs=0.05)

# review MED-03: decode into one array when the frames to expect are known -------------


def _decode_both(p: Path, sr: int, channels: int, expect: int | None) -> tuple[np.ndarray, np.ndarray]:
    return (media.decode(p, sr, channels=channels),
            media.decode(p, sr, channels=channels, expect_frames=expect))


@pytest.mark.parametrize("sr_file,channels", [(16000, 1), (44100, 2), (48000, 1), (8000, 2)])
@pytest.mark.parametrize("guess", ["exact", "short", "long", "tiny"])
def test_decode_into_one_array_gives_the_same_samples(tmp_path, sr_file, channels, guess):
    n = sr_file * 7 + 123
    rng = np.random.default_rng(sr_file + channels)
    audio = rng.normal(0, 0.1, (n, channels)).astype(np.float32)
    p = tmp_path / "x.wav"
    _write_wav(p, audio[:, 0] if channels == 1 else audio, sr=sr_file)
    frames = round(n * 16000 / sr_file)
    expect = {"exact": frames, "short": frames * 7 // 10, "long": frames * 2, "tiny": 100}[guess]
    ref, got = _decode_both(p, 16000, channels, expect)
    assert got.dtype == np.float32 and got.shape == ref.shape
    assert got.flags.c_contiguous
    np.testing.assert_array_equal(got, ref)


def test_decode_into_one_array_holds_only_the_frames_decoded(tmp_path):
    n = 16000 * 9
    p = tmp_path / "x.wav"
    _write_wav(p, np.random.default_rng(1).normal(0, 0.1, (n, 2)).astype(np.float32))
    got = media.decode(p, 16000, channels=2, expect_frames=n * 2)
    owner = got if got.base is None else got.base
    assert owner.nbytes == got.nbytes == n * 2 * 4
    mono = media.decode(p, 16000, channels=1, expect_frames=n)
    owner = mono if mono.base is None else mono.base
    assert owner.nbytes == mono.nbytes == n * 4


def test_decode_without_memory_for_the_guess_uses_pieces(tmp_path, monkeypatch):
    n = 16000 * 5
    p = tmp_path / "x.wav"
    _write_wav(p, np.random.default_rng(2).normal(0, 0.1, n).astype(np.float32))
    ref = media.decode(p, 16000)
    real = np.empty

    def empty(shape, *a, **k):
        if isinstance(shape, tuple) and shape and shape[0] > 10**8:
            raise MemoryError
        return real(shape, *a, **k)

    monkeypatch.setattr(media.np, "empty", empty)
    np.testing.assert_array_equal(media.decode(p, 16000, expect_frames=2 * 10**8), ref)


def test_the_ingest_gives_decode_the_probe_s_frames(tmp_path, monkeypatch):
    n = 16000 * 6
    p = tmp_path / "x.wav"
    _write_wav(p, np.random.default_rng(3).normal(0, 0.1, n).astype(np.float32))
    seen = []
    real = media.decode

    def decode(*a, **k):
        seen.append(k.get("expect_frames"))
        return real(*a, **k)

    monkeypatch.setattr(media, "decode", decode)
    ctx = _ingest(p)
    assert seen == [n]
    assert len(ctx.audio) == n


# review LME-11: the float32 mix in place -----------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_downmix_mix_is_the_float32_average(dtype):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.1, (48000, 2)).astype(dtype)
    x[:, 1] = 0.6 * x[:, 0] + 0.4 * x[:, 1]  # correlated: the mix, not one channel
    mix = media.downmix(x)
    assert mix.channel_used == "mix" and mix.mono.dtype == np.float32
    np.testing.assert_array_equal(mix.mono, ((x[:, 0] + x[:, 1]) * np.float32(0.5)).astype(np.float32))
