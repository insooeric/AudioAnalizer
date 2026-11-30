"""Pandemonium (stage speaker_stt's model): masks, windows, CTC words, the converter's unpickler, and
the attention against its definition. The network tests need torch."""

from __future__ import annotations

import io
import itertools
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.pipeline.stages import pandemonium as P
from audioanalizer.pipeline.stages import stt_models as M

PIECES = [""] * P.VOCAB
for _i, _p in ((300, "▁so"), (301, "▁we"), (302, "ll"), (303, "'"), (304, "▁"), (305, "ok")):
    PIECES[_i] = _p
B = P.VOCAB  # the blank


def _model(net=None, device="cpu"):
    return P.Pandemonium(net, None, None, PIECES, device)


# ------------------------------------------------------------------- masks and windows


def test_activity_rasterizes_as_the_training_masks_do():
    act = P.activity([[(0.0, 0.17), (0.4, 0.49)], []], 16000)
    assert act.shape == (2, 13)  # 1 s: 12.5 frames, rounded up
    assert act[0].tolist() == [1, 1, 0, 0, 0, 1] + [0] * 7  # 0.17 / 0.08 -> 2; 0.4 -> 5, 0.49 -> 6
    assert not act[1].any()


def _windows(act, cells):
    return P.windows(act, np.ones(act.shape, dtype=bool), cells)


def test_windows_one_when_the_recording_fits():
    act = np.ones((4, 1000), dtype=np.float32)
    assert _windows(act, 5000) == [(0, 1000)]
    keep = np.zeros((4, 1000), dtype=bool)
    keep[:, :500] = True
    assert P.windows(act, keep, 3000) == [(0, 1000)]


def test_windows_cut_where_fewest_speak_and_stay_within_the_limit():
    n = 20_000
    act = np.ones((2, n), dtype=np.float32)
    # the first window may hold 12000 // 3 - 375 = 3625 frames (no margin before it; two rows and
    # the silent one): a cut in its last fifth
    act[:, 3000:3020] = 0  # silence
    act[0, 3300:3500] = 0  # one speaker only: longer, but not the fewest
    out = _windows(act, 12_000)
    assert out[0] == (0, 3010)
    assert out[0][0] == 0 and out[-1][1] == n
    assert all(a[1] == b[0] for a, b in itertools.pairwise(out))
    assert all((min(n, b + P._MARGIN) - max(0, a - P._MARGIN)) * 3 <= 12_000 for a, b in out)
    assert all(b > a for a, b in out)


def test_windows_count_what_is_kept():
    act = np.ones((2, 20_000), dtype=np.float32)
    keep = np.ones(act.shape, dtype=bool)
    keep[1] = False
    out = P.windows(act, keep, 16_000)
    assert out[0][1] > 5000 and out[-1][1] == 20_000
    assert all((keep.sum(0) + 1)[max(0, a - P._MARGIN): b + P._MARGIN].sum() <= 16_000 for a, b in out)


def test_windows_with_more_speakers_than_the_limit_allows_still_move_on():
    out = _windows(np.ones((50, 3000), dtype=np.float32), 1000)
    assert out[0][0] == 0 and out[-1][1] == 3000 and all(b > a for a, b in out)


def test_near_keeps_the_blocks_around_a_speakers_speech():
    act = np.zeros((2, 5 * P._BLOCK - 3), dtype=np.float32)
    act[0, 2 * P._BLOCK + 2: 3 * P._BLOCK] = 1
    keep = P.near(act, 2)
    assert np.flatnonzero(keep[0]).tolist() == list(range(2 * P._BLOCK, 4 * P._BLOCK))
    keep = P.near(act, 3)
    assert np.flatnonzero(keep[0]).tolist() == list(range(P._BLOCK, 4 * P._BLOCK))
    assert not keep[1].any() and P.near(act, None).all()


# --------------------------------------------------------------------------------- words


def test_words_are_the_greedy_ctc_pieces():
    ids = np.array([B, 300, 300, B, 301, B, 303, 302, 302, B, B, 5, 305])
    probs = np.full(len(ids), 0.5, dtype=np.float32)
    words = _model()._words(ids, probs, 10, 0, 1000)
    assert [w.text for w in words] == [" so", " we'llok"]  # 5 is a control token: no piece
    assert words[0].start == pytest.approx(11 * 0.08)
    assert words[0].end == pytest.approx(12 * 0.08)  # its last new piece is in frame 11
    assert words[1].start == pytest.approx(14 * 0.08) and words[1].end == pytest.approx(23 * 0.08)
    assert all(w.probability == pytest.approx(0.5) for w in words)


def test_words_a_repeated_piece_after_a_blank_is_a_new_one():
    ids = np.array([300, B, 300])
    words = _model()._words(ids, np.ones(3, dtype=np.float32), 0, 0, 3)
    assert [w.text for w in words] == [" so", " so"]


def test_words_outside_the_window_are_dropped_by_their_first_piece():
    ids = np.array([300, B, B, 301, 302, B, 300])  # frames 100 ... 106
    words = _model()._words(ids, np.ones(7, dtype=np.float32), 100, 101, 104)
    assert [(w.text, round(w.start / 0.08)) for w in words] == [(" well", 103)]


def test_words_a_lone_word_start_takes_the_piece_after_it():
    ids = np.array([304, 305, B])
    assert [w.text for w in _model()._words(ids, np.ones(3), 0, 0, 3)] == [" ok"]


def test_extend_ends_stops_at_the_next_word():
    ws = [M.WhisperWord(" a", 0.0, 0.08, 1.0), M.WhisperWord(" b", 0.16, 0.24, 1.0),
          M.WhisperWord(" c", 1.0, 1.08, 1.0), M.WhisperWord(" d", 1.0, 1.2, 1.0)]
    P.extend_ends(ws)
    assert [round(w.end, 2) for w in ws] == [0.16, 0.4, 1.08, 1.36]  # " c" is not shortened
    P.extend_ends([])


# ----------------------------------------------------------------------------- converter


def _tokenizer(n=P.VOCAB):
    vocab = {f"<|c{i}|>" if i < 3 else f"p{i}": i for i in range(n)}
    added = [{"id": i, "content": f"<|c{i}|>"} for i in range(3)] + [{"id": P.VOCAB, "content": "<blank>"}]
    return json.dumps({"model": {"vocab": vocab}, "added_tokens": added}).encode()


def test_pieces_are_the_vocabulary_without_its_control_tokens():
    pieces = P.pieces_of(_tokenizer())
    assert len(pieces) == P.VOCAB and pieces[:4] == ["", "", "", "p3"] and pieces[-1] == f"p{P.VOCAB - 1}"
    with pytest.raises(ValueError, match="not Parakeet"):
        P.pieces_of(_tokenizer(1000))


class _Evil:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_the_unpickler_builds_nothing_but_tensors(tmp_path):
    data = pickle.dumps({"a": 1, "b": _Evil(str(tmp_path / "made"))})
    got = P._TensorsOnly(io.BytesIO(data)).load()
    assert got["a"] == 1 and isinstance(got["b"], P._Stub)
    assert not (tmp_path / "made").exists()


def test_convert_keeps_the_tensors_and_the_pieces(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors")
    state = {"encoder.x": torch.ones(2, 3), "decoder.y": torch.zeros(4), "preprocessor.z": torch.ones(1),
             "loss.w": torch.ones(1)}
    ckpt, dst = tmp_path / "a.ckpt", tmp_path / "m" / "p.safetensors"
    torch.save({"state_dict": state, "hyper": _Evil(str(tmp_path / "made"))}, ckpt)
    P.convert(ckpt, _tokenizer(), dst)
    assert not (tmp_path / "made").exists()
    with st.safe_open(str(dst), framework="pt") as f:
        assert set(f.keys()) == {"encoder.x", "decoder.y", "preprocessor.z"}
        assert torch.equal(f.get_tensor("encoder.x"), state["encoder.x"])
        assert json.loads(f.metadata()["pieces"])[3] == "p3"
    torch.save({"state_dict": {"encoder.x": 3}}, ckpt)
    with pytest.raises(TypeError, match="not a tensor"):
        P.convert(ckpt, _tokenizer(), dst)


def test_load_refuses_a_missing_file_or_one_without_pieces(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    with pytest.raises(FileNotFoundError):
        P.Pandemonium.load(tmp_path / "none.safetensors", device="cpu")
    path = tmp_path / "p.safetensors"
    save_file({"encoder.x": torch.ones(2)}, str(path))
    with pytest.raises(ValueError, match="no pieces"):
        P.Pandemonium.load(path, device="cpu")


def test_weights_path():
    assert P.weights_path(Path("m")) == Path("m") / "pandemonium" / "pandemonium.safetensors"


# ------------------------------------------------------------------------------- network


def test_soft_stno_is_the_mask_of_hard_activity():
    torch = pytest.importorskip("torch")
    act = torch.tensor([[1.0, 1, 0, 0], [0, 1, 1, 0]])
    m = P._soft_stno(act)
    assert m.shape == (2, 4, 4)
    assert torch.equal(m.sum(1), torch.ones(2, 4))
    assert m[0].argmax(0).tolist() == [1, 3, 2, 0]  # target, overlap, others, silence
    assert m[1].argmax(0).tolist() == [2, 3, 1, 0]
    assert P._soft_stno(act[:1])[0].argmax(0).tolist() == [1, 1, 0, 0]
    ghost = P._soft_stno(torch.cat([act, torch.ones(1, 4)]), 2)  # nobody to the two speakers
    assert torch.equal(ghost[:2], m) and ghost[2].argmax(0).tolist() == [3, 3, 3, 1]
    # standing in for a third speaker (0.5 heard), it is not among its own others
    three = torch.cat([act, torch.full((1, 4), 0.5)])
    want = P._soft_stno(torch.cat([three, three[2:]]), 3)[3]
    assert torch.allclose(P._soft_stno(torch.cat([three, three[2:]]), 3, torch.ones(4))[3],
                          P._soft_stno(three)[2])
    assert not torch.allclose(want, P._soft_stno(three)[2])


@pytest.fixture
def tiny(monkeypatch):
    torch = pytest.importorskip("torch")
    for name, value in (("_W", 3), ("_SINKS", 2), ("_D", 16), ("_HEADS", 2), ("_LAYERS", 3), ("_KERNEL", 3),
                        ("_CROSS", (0, 1)), ("_REFINE", (1,)), ("VOCAB", 11), ("_BLOCK", 4),
                        ("_QUERY", 8)):
        monkeypatch.setattr(P, name, value)
    torch.manual_seed(0)
    net = P._net()()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.3)
    net.eval()
    net.encoder.pe = P._positions("cpu")
    return torch, net


def _some(g, t, kept):
    """(rows, frames): all of them, or blocks of them (at most five blocks in a row)."""
    keep = np.ones((g, t), dtype=bool)
    if kept < 1:
        for r in range(g):
            for lo in range((1 + r) * P._BLOCK, t, 3 * P._BLOCK):
                keep[r, lo: lo + P._BLOCK] = False
    return keep


def _packed(torch, g, t, kept):
    """A ``_Packed`` of `g` rows, the last of them whole."""
    keep = _some(g, t, kept)
    keep[-1] = True
    return P._pack(keep, "cpu"), keep


def _sequences(pk, keep):
    """Per row, the positions of its tokens and all its frames, the last row's where it keeps none."""
    out = []
    for r in range(len(keep)):
        own, last = pk.at[r].tolist(), pk.at[-1].tolist()
        out.append([a if a >= 0 else b for a, b in zip(own, last, strict=True)])
    return out


def _brute(torch, att, x, pos):
    """The attention of one row (tokens, frames) position by position."""
    t, d = x.shape
    h, dk = att.h, att.dk
    q, k, v = (m(x).view(t, h, dk) for m in (att.linear_q, att.linear_k, att.linear_v))
    gq, gk, gv = (m(x).view(t, h, dk) for m in (att.global_q, att.global_k, att.global_v))
    p = att.linear_pos(pos)[0].view(-1, h, dk)  # positions W ... -W
    out = torch.zeros(t, h, dk)
    for i in range(t):
        for a in range(h):
            if i < P._SINKS:
                s = torch.stack([gq[i, a] @ gk[j, a] for j in range(t)]) / math.sqrt(dk)
                out[i, a] = torch.softmax(s, 0) @ gv[:, a]
                continue
            s = [gq[i, a] @ gk[j, a] / math.sqrt(dk) + att.sink_gate[a] for j in range(P._SINKS)]
            val = [v[j, a] for j in range(P._SINKS)]
            for j in range(max(0, i - P._W), min(t, i + P._W + 1)):
                rel = p[P._W - (i - j), a]
                s.append(((q[i, a] + att.pos_bias_u[a]) @ k[j, a]
                          + (q[i, a] + att.pos_bias_v[a]) @ rel) / math.sqrt(dk))
                val.append(v[j, a])
            out[i, a] = torch.softmax(torch.stack(s), 0) @ torch.stack(val)
    return att.linear_out(out.reshape(t, d))


@pytest.mark.parametrize(("block", "query"), [(4, 4), (4, 12), (5, 10), (128, 128)])
@pytest.mark.parametrize("kept", [1, 0.6])
def test_attention_is_its_definition_whatever_goes_together(tiny, block, query, kept, monkeypatch):
    torch, net = tiny
    att = net.encoder.layers[0].self_attn
    monkeypatch.setattr(P, "_BLOCK", block)
    monkeypatch.setattr(P, "_QUERY", query)
    monkeypatch.setattr(P, "_QUERIES", 3)
    pk, keep = _packed(torch, 3, 23, kept)
    x = torch.randn(len(pk.frame), 16)
    with torch.inference_mode():
        got = att(x, net.encoder.pe, pk)
        for r, seq in enumerate(_sequences(pk, keep)):
            want = _brute(torch, att, x[seq], net.encoder.pe)
            mine = [i for i, a in enumerate(pk.at[r].tolist()) if a >= 0]
            assert torch.allclose(got[pk.at[r][mine]], want[mine], atol=1e-5)


def test_packing_keeps_every_kept_frame_once(tiny):
    torch, _net = tiny
    pk, keep = _packed(torch, 3, 25, 0.6)
    assert [tuple(divmod(c, 25)) for c in pk.cell[pk.real].tolist()] == list(zip(*np.nonzero(keep), strict=True))
    assert torch.equal(pk.at[:, P._SINKS:] >= 0, torch.from_numpy(keep)) and not pk.full
    assert torch.equal(pk.at[:, : P._SINKS], torch.arange(6).view(3, 2)) and pk.n_tokens == 6 and pk.n_rows == 3
    assert torch.equal(pk.frame[pk.at[2, P._SINKS:]], torch.arange(25))
    assert _packed(torch, 2, 8, 1)[0].full


@pytest.mark.parametrize("kept", [1, 0.6])
def test_convolution_is_each_rows(tiny, kept):
    torch, net = tiny
    conv = net.encoder.layers[0].conv
    pk, keep = _packed(torch, 3, 22, kept)
    x = torch.randn(len(pk.frame), 16)
    with torch.inference_mode():
        got = conv(x, pk)
        for r, seq in enumerate(_sequences(pk, keep)):
            y = torch.nn.functional.glu(conv.pointwise_conv1(x[seq].T[None]), dim=1)
            want = conv.pointwise_conv2(torch.nn.functional.silu(conv.batch_norm(conv.depthwise_conv(y))))[0].T
            mine = [i for i, a in enumerate(pk.at[r].tolist()) if a >= 0]
            assert torch.allclose(got[pk.at[r][mine]], want[mine], atol=1e-5)


def test_the_silent_row_counts_as_often_as_it_stands_in(tiny):
    torch, net = tiny
    cross = net.encoder.cross_speaker["0"]
    keep = np.ones((4, 12), dtype=bool)
    keep[:2, 4:8] = False  # frames 4-7: rows 0 and 1 are left out
    pk = P._pack(keep, "cpu")
    stands = torch.zeros(14)
    stands[6:10] = 2
    pk.stands = torch.log(stands)
    x = torch.randn(len(pk.frame), 16)
    with torch.inference_mode():
        got = x.clone()
        cross(got, pk)
        gate = torch.tanh(cross.gate)
        for f in range(-P._SINKS, 12):
            mine = pk.at[:, f + P._SINKS].tolist()
            seen = [mine[2], mine[3], mine[3]] if 4 <= f < 8 else mine[:3]
            z = cross.norm(x[seen])[None]
            want = x[seen] + gate * cross.attn(z, z, z, need_weights=False)[0][0]
            assert torch.allclose(got[seen], want, atol=1e-5)


@pytest.mark.parametrize("kept", [1, 0.6])
def test_encoder_gives_the_same_whatever_goes_together(tiny, kept, monkeypatch):
    torch, net = tiny
    mel = torch.randn(8 * 25, 128)
    act = (torch.rand(3, 24) > 0.5).float()  # the mel makes a frame more
    keep = _some(3, 24, kept)
    outs = []
    for queries, part in ((2, 10_000), (100, 7)):
        monkeypatch.setattr(P, "_QUERIES", queries)
        monkeypatch.setattr(P, "_PART", part)
        with torch.inference_mode():
            x, pk = net.encoder(mel, act, keep)
        assert pk.full == (kept == 1) and pk.n_rows == (3 if kept == 1 else 4)
        outs.append((pk.cell[pk.real], x[pk.real]))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.allclose(outs[0][1], outs[1][1], atol=1e-4)
    if kept == 1:  # blocks of any size, all kept
        monkeypatch.setattr(P, "_BLOCK", 5)
        monkeypatch.setattr(P, "_QUERY", 10)
        with torch.inference_mode():
            x, pk = net.encoder(mel, act, keep)
            assert net.decoder(x).shape == (len(x), P.VOCAB + 1)
        order = torch.argsort(pk.cell[pk.real])
        assert torch.allclose(x[pk.real][order], outs[0][1], atol=1e-4)


def test_leaving_out_the_rows_that_never_speak_changes_nothing(tiny):
    torch, net = tiny
    mel = torch.randn(8 * 20, 128)
    act = torch.zeros(4, 20)
    act[0, 3:9], act[0, 12:17] = 1, 1
    keep = np.ones((4, 20), dtype=bool)
    with torch.inference_mode():
        whole, pk = net.encoder(mel, act, keep)
        keep[1:] = False
        part, pp = net.encoder(mel, act, keep)
    assert pk.full and not pp.full and len(pp.frame) < len(pk.frame)
    assert torch.allclose(whole[pk.at[0]], part[pp.at[0]], atol=1e-4)


def test_frames_left_out_are_blank(tiny):
    torch, net = tiny
    act = np.zeros((3, 30), dtype=np.float32)
    act[0, 5:9] = act[1, 20:22] = 1  # the third speaker is not heard
    model = P.Pandemonium(net, None, None, PIECES, "cpu")
    with torch.inference_mode():
        rows = model._window_rows(torch.randn(8 * 30, 128), act, P.near(act, 2), 0, 30)
    assert [(k, a) for k, a, _ids, _p in rows] == [(0, 0), (1, 0)]
    for (_k, _a, ids, probs), far in zip(rows, ([*range(12, 30)], [*range(16), *range(24, 30)]),
                                         strict=True):
        assert ids.shape == probs.shape == (30,)
        kept = np.setdiff1d(np.arange(30), far)
        assert (ids[far] == P.VOCAB).all() and (probs[far] == 1).all() and (probs[kept] < 1).all()


def test_a_lone_speaker_has_a_silent_one_beside(tiny):
    torch, net = tiny
    act = np.ones((1, 20), dtype=np.float32)
    model = P.Pandemonium(net, None, None, PIECES, "cpu")
    seen = []
    net.encoder.register_forward_pre_hook(lambda _m, args: seen.append((args[1].clone(), args[2].copy())))
    with torch.inference_mode():
        rows = model._window_rows(torch.randn(160, 128), act, P.near(act, 2), 0, 20)
        assert len(rows) == 1 and seen[0][0].tolist() == [[1.0] * 20] and seen[0][1].all()
        x, pk = net.encoder(torch.randn(160, 128), torch.ones(1, 20), np.ones((1, 20), dtype=bool))
        assert pk.n_rows == 2 and pk.speakers == 2 and pk.full and len(x) == len(pk.frame)
        assert pk.stands.tolist() == [0.0] * 22


def test_pre_encode_in_chunks_gives_the_same(tiny):
    torch, net = tiny
    mel = torch.randn(800, 128)
    with torch.inference_mode():
        assert torch.allclose(net.encoder.pre_encode(mel, chunk=160), net.encoder.pre_encode(mel, chunk=8000),
                              atol=1e-5)


class _Rows:
    """Stands in for the network: says each row's speaker's piece at given frames."""

    def __init__(self, model, hits, limit=None):
        self.hits, self.limit, self.calls = hits, limit, []
        model._window_rows = self
        model._mel = lambda audio: None

    def __call__(self, mel, act, keep, lo, hi):
        torch = M._torch()
        self.calls.append((lo, hi))
        a, b = max(0, lo - P._MARGIN), min(act.shape[1], hi + P._MARGIN)
        if self.limit and (b - a) * act.shape[0] > self.limit:
            raise torch.cuda.OutOfMemoryError("no memory")
        out = []
        for k, frames in enumerate(self.hits):
            ids = np.full(b - a, B)
            for f, piece in frames:
                if a <= f < b:
                    ids[f - a] = piece
            out.append((k, a, ids, np.full(b - a, 0.9)))
        return out


def test_transcribe_writes_each_word_once_whatever_the_windows(monkeypatch):
    pytest.importorskip("torch")
    n = 4000
    spans = [[(0.0, 200.0)], [(100.0, 320.0)]]
    hits = [[(10, 300), (2000, 301), (2001, 302)], [(1500, 300), (3990, 301)]]
    audio = np.zeros(n * 1280, dtype=np.float32)
    model = _model()
    _Rows(model, hits)
    whole = model.transcribe(audio, spans)
    assert [[w.text for w in row] for row in whole] == [[" so", " well"], [" so", " we"]]
    monkeypatch.setattr(P, "MAX_CELLS", 4000)
    model = _model()
    rows = _Rows(model, hits)
    assert [[(w.text, w.start, w.end) for w in r] for r in model.transcribe(audio, spans)] == [
        [(w.text, w.start, w.end) for w in r] for r in whole]
    assert len(rows.calls) > 2


def test_a_window_out_of_gpu_memory_is_cut_in_parts():
    pytest.importorskip("torch")
    spans = [[(0.0, 200.0)], [(100.0, 320.0)]]
    hits = [[(10, 300), (2000, 301)], [(3990, 305)]]
    model = _model()
    rows = _Rows(model, hits, limit=6000)
    got = model.transcribe(np.zeros(4000 * 1280, dtype=np.float32), spans)
    assert [[w.text for w in r] for r in got] == [[" so", " we"], [" ok"]]
    assert rows.calls[0] == (0, 4000) and len(rows.calls) > 2
    model = _model()
    _Rows(model, hits, limit=1)
    with pytest.raises(MemoryError):
        model.transcribe(np.zeros(4000 * 1280, dtype=np.float32), spans)


def test_mel_is_the_feature_extractors():
    torch = pytest.importorskip("torch")
    model = P.Pandemonium(None, torch.rand(128, 257), torch.hann_window(400, periodic=False), PIECES, "cpu")
    audio = np.random.default_rng(0).normal(0, 0.1, 16000 * 65).astype(np.float32)
    got = model._mel(audio).numpy()  # two blocks of 6000 frames
    x = np.concatenate([np.zeros(256), audio[:1], audio[1:] - 0.97 * audio[:-1], np.zeros(256)])
    raw = []
    for i in range(len(audio) // 160):  # 512 samples around the frame, Hann of 400 in the middle
        f = np.zeros(512)
        f[56:456] = x[i * 160 + 56: i * 160 + 456] * np.hanning(400)
        raw.append(np.log(np.abs(np.fft.rfft(f)) ** 2 @ model._filters.numpy().T + 2**-24))
    raw = np.array(raw)
    want = (raw - raw.mean(0)) / (raw.std(0, ddof=1) + 1e-5)
    assert got.shape == want.shape == (6500, 128) and np.allclose(got, want, atol=1e-2)
