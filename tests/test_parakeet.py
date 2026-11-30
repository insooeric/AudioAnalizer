"""The Parakeet backend (``pipeline.stages.parakeet``) without weights: its batches, the words it
builds from token pieces, and (with torch) its features and greedy TDT loop on a scripted model."""

from __future__ import annotations

import types

import numpy as np
import pytest

from audioanalizer.pipeline.stages import parakeet as P

SR = 16000


class FakeTokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def id_to_token(self, i):
        return self.pieces[i] if i < len(self.pieces) else None

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids).replace("▁", " ")


def _bare(pieces) -> P.Parakeet:
    m = object.__new__(P.Parakeet)
    m.tok, m._pieces = FakeTokenizer(pieces), list(pieces)
    m._loops, m._cells, m._graphs = {}, None, False
    return m


def _tokens(m: P.Parakeet, spec):
    """(piece, frame, duration, log-probability) -> (id, ...)"""
    return [(m._pieces.index(p), f, d, lp) for p, f, d, lp in spec]


def test_words_are_the_pieces_between_word_marks_with_their_frames():
    m = _bare(["▁He", "llo", ",", "▁10", "000", "▁world", ".", "<unk>"])
    res = m._transcript(_tokens(m, [
        ("▁He", 2, 1, -0.1), ("llo", 3, 2, -0.3), (",", 5, 1, -0.2), ("<unk>", 6, 1, -9.0),
        ("▁10", 10, 1, 0.0), (",", 11, 1, 0.0), ("000", 11, 3, 0.0), ("▁world", 20, 4, -0.5),
        (".", 24, 0, -0.1),
    ]))
    assert res.text == "Hello, 10,000 world."
    assert res.n_tokens is None and res.language is None
    assert [w.text for w in res.words] == [" Hello,", " 10,000", " world."]
    assert [(round(w.start, 2), round(w.end, 2)) for w in res.words] == [
        (0.16, 0.4), (0.8, 1.12), (1.6, 1.92)]  # a mark moves no time
    assert res.words[0].probability == pytest.approx(np.exp(-0.2))
    assert res.avg_logprob == pytest.approx(-0.15)  # without the <unk>


def test_a_group_without_letters_stays_with_the_word_before_it():
    m = _bare(["▁-", "▁yes", "▁\"", "no", "\"", "▁–", "▁so", "▁"])
    res = m._transcript(_tokens(m, [
        ("▁-", 0, 1, 0.0), ("▁yes", 1, 1, 0.0), ("▁\"", 3, 0, 0.0), ("no", 3, 2, 0.0), ("\"", 5, 0, 0.0),
        ("▁–", 6, 1, 0.0), ("▁so", 8, 1, 0.0), ("▁", 9, 1, 0.0),
    ]))
    assert [w.text for w in res.words] == [" - yes", ' "no" –', " so"]
    assert res.words[0].start == pytest.approx(0.08)  # its letters', not the dash's
    assert res.words[1].end == pytest.approx(0.4)


def test_a_word_ten_times_at_one_frame_is_written_once():
    m = _bare(["▁i", "▁e", ".", "0"])
    spec = [("▁i", 3, 1, 0.0), *[("▁i", 9, 0, -0.5)] * 9, ("▁i", 9, 1, -0.9), ("▁e", 10, 0, 0.0)]
    assert m._unstuck(_tokens(m, spec)) == _tokens(
        m, [("▁i", 3, 1, 0.0), ("▁i", 9, 1, -0.5), ("▁e", 10, 0, 0.0)])
    for same in ([(".", 4, 0, 0.0)] * 5, [("0", 4, 0, 0.0)] * 6, [("▁i", 4, 0, 0.0)] * 3,
                 [("▁i", k, 1, 0.0) for k in range(6)]):  # no word, or as many times as it is said
        assert m._unstuck(_tokens(m, same)) == _tokens(m, same)


def test_nothing_heard():
    res = _bare(["▁a"])._transcript([])
    assert res.text == "" and res.words == [] and res.avg_logprob is None


def test_a_clips_parts_hold_the_words_whose_middle_is_in_them():
    m = _bare(["▁-", "▁one", ",", "▁two", "▁–", "▁three", ".", "▁4"])
    tokens = _tokens(m, [
        ("▁-", 0, 1, 0.0), ("▁one", 1, 4, -0.2), (",", 12, 1, -0.4), ("▁two", 11, 4, -0.1),
        ("▁–", 26, 1, 0.0), ("▁three", 27, 3, -0.3), (".", 60, 1, 0.0), ("▁4", 80, 2, 0.0),
    ])
    cuts = [0.8, 1.5, 2.0, 3.0]  # frames 10, 18.75, 25, 37.5
    parts = [m._transcript(p) for p in m._parts(tokens, cuts)]
    # the marks stay with their word, whatever frame they were read at
    assert [p.text.strip() for p in parts] == ["- one,", "two –", "", "three.", "4"]
    assert [[w.text for w in p.words] for p in parts] == [
        [" - one,"], [" two –"], [], [" three."], [" 4"]]
    assert parts[3].words[0].start == pytest.approx(27 * 0.08)  # from the clip's start
    assert parts[0].avg_logprob == pytest.approx(-0.2) and parts[2].avg_logprob is None
    whole = m._transcript(tokens)
    assert [w for p in parts for w in p.words] == whole.words
    assert m._parts(tokens, []) == [tokens]
    assert m._parts([], [1.0]) == [[], []]
    marks = _tokens(m, [("▁-", 30, 1, 0.0)])
    assert m._parts(marks, [1.0]) == [marks, []]  # nothing said: it goes first


def test_a_part_never_comes_before_the_one_of_the_word_before():
    m = _bare(["▁a", "▁b", "▁c"])  # a long word's middle can come after the next one's
    tokens = _tokens(m, [("▁a", 0, 40, 0.0), ("▁b", 10, 2, 0.0), ("▁c", 40, 2, 0.0)])
    assert [[t[0] for t in p] for p in m._parts(tokens, [1.0, 3.0])] == [[], [0, 1], [2]]


def test_cut_clips_are_read_as_the_whole_ones(monkeypatch):
    m = _bare(["▁a", "▁b"])
    monkeypatch.setattr(m, "_batch", lambda clips: [
        _tokens(m, [("▁a", 1, 2, 0.0), ("▁b", len(c) // SR * 12, 2, 0.0)]) for c in clips])
    clips = [np.zeros(SR * n, dtype=np.float32) for n in (2, 5)]
    got = m.transcribe_cut(clips, SR, [[1.0], []])
    assert [[p.text.strip() for p in parts] for parts in got] == [["a", "b"], ["a b"]]
    assert [p.text for p in m.transcribe_many(
        clips, SR, languages=[None] * 2, keywords=[], max_new_tokens=1)] == ["a b", "a b"]


def test_clips_go_longest_first_in_batches_of_padded_seconds(monkeypatch):
    m = _bare([f"▁{n}" for n in range(71)])
    seen = []

    def batch(clips):
        seen.append([len(c) // SR for c in clips])
        return [[(len(c) // SR, 1, 1, 0.0)] for c in clips]

    monkeypatch.setattr(m, "_batch", batch)
    monkeypatch.setattr(m, "_batch_sec", 60.0)
    secs = [5, 30, 28, 70, 1, 12]
    out = m.transcribe_many([np.zeros(s * SR, np.float32) for s in secs], SR,
                            languages=[None] * len(secs), keywords=[], max_new_tokens=448)
    assert seen == [[70], [30, 28], [12, 5, 1]]
    assert [o.text.strip() for o in out] == [str(s) for s in secs]  # in the caller's order
    assert m.transcribe(np.zeros(3 * SR, np.float32), SR, language="de", keywords=[],
                        max_new_tokens=448).text.strip() == "3"
    with pytest.raises(ValueError, match="16000"):
        m.transcribe_many([np.zeros(10)], 8000, languages=[None], keywords=[], max_new_tokens=1)


# --------------------------------------------------------------------- with torch


def _features_model(torch):
    m = _bare([])
    m.device = "cpu"
    m._window = torch.hann_window(400, periodic=False)
    from transformers.audio_utils import mel_filter_bank

    m._mels = torch.from_numpy(np.asarray(mel_filter_bank(
        num_frequency_bins=257, num_mel_filters=128, min_frequency=0.0, max_frequency=8000.0,
        sampling_rate=SR, norm="slaney", mel_scale="slaney"), dtype=np.float32).T)
    return m


def test_features_are_normalised_over_each_clips_own_frames():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.audio_utils")
    m = _features_model(torch)
    rng = np.random.default_rng(0)
    long, short = (0.1 * rng.standard_normal(n).astype(np.float32) for n in (SR * 2, SR))
    both, mask = m._features([long, short])
    assert both.shape == (2, 201, 128) and mask.sum(1).tolist() == [200, 100]
    for i, n in enumerate((200, 100)):
        own = both[i, :n]
        assert torch.allclose(own.mean(0), torch.zeros(128), atol=1e-4)
        assert torch.allclose(own.std(0), torch.ones(128), atol=1e-2)
        assert both[i, n:].abs().max() == 0
    alone, _mask = m._features([short])
    # the last frames reach past the clip's end, where the batch holds zeros as padding does
    assert torch.allclose(alone[0, :100], both[1, :100], atol=1e-3)


def _scripted(torch, script, vocab, blank, durations):
    """A model whose joint answers (token, duration) by (row, frame) and the last token there."""
    m = _bare([])

    def head(x):
        out = torch.full((x.shape[0], vocab + len(durations)), -5.0)
        for i, v in enumerate(x):
            frame = int(v[-1])  # the encoder part's last column: 100 * row + frame
            last = int(v[:vocab].argmax())  # the prediction network's part: the last token
            k, d = script[divmod(frame, 100)].get(last, (blank, 1))
            out[i, k] = 5.0
            out[i, vocab + durations.index(d)] = 5.0
        return out

    m.model = types.SimpleNamespace(
        decoder=types.SimpleNamespace(lstm=types.SimpleNamespace(num_layers=1, hidden_size=2)),
        joint=types.SimpleNamespace(activation=lambda x: x, head=head))
    m._predict = lambda k, hs, cs: (torch.nn.functional.one_hot(k, vocab + 1).float(), hs, cs)
    m._blank, m._vocab, m._durations = blank, vocab, torch.tensor(durations)
    return m


def _frames(torch, rows, n, vocab):
    h = torch.zeros(rows, n, vocab + 1)
    h[..., -1] = 100 * torch.arange(rows)[:, None] + torch.arange(n)
    return h


def _written(steps, rows):
    tokens, frames, durations, _lp = steps
    return [[(int(k), int(f), int(d))
             for k, f, d in zip(tokens[:, i], frames[:, i], durations[:, i], strict=True) if k >= 0]
            for i in range(rows)]


def test_greedy_reads_rows_of_different_lengths_together():
    torch = pytest.importorskip("torch")
    vocab, blank = 4, 3
    script = {(r, f): {} for r in range(2) for f in range(6)}
    # row 0, frame 0: token 0 and another at once (duration 0), then on by 2; a blank of 0 frames
    # moves on by one all the same
    script[(0, 0)] = {blank: (0, 0), 0: (1, 2)}
    script[(0, 2)] = {1: (blank, 0)}
    script[(0, 3)] = {1: (2, 4)}
    script[(1, 0)] = {blank: (2, 1)}  # row 1 is one frame long: what its second frame holds is not read
    script[(1, 1)] = {2: (0, 1)}
    m = _scripted(torch, script, vocab, blank, [0, 1, 2, 3, 4])
    steps = m._greedy(_frames(torch, 2, 6, vocab), torch.tensor([6, 1]))
    assert _written(steps, 2) == [[(0, 0, 0), (1, 0, 2), (2, 3, 4)], [(2, 0, 1)]]
    assert (steps[3] <= 0).all()


def test_a_frame_holds_ten_tokens_at_most():
    torch = pytest.importorskip("torch")
    vocab, blank = 2, 1
    script = {(0, 0): {blank: (0, 0), 0: (0, 0)}, (0, 1): {}}
    m = _scripted(torch, script, vocab, blank, [0, 1])
    steps = m._greedy(_frames(torch, 1, 2, vocab), torch.tensor([2]))
    assert [f for _k, f, _d in _written(steps, 1)[0]] == [0] * 10


def _small(torch, device="cpu"):
    """A model of the real parts, at random."""
    torch.manual_seed(5)
    vocab, width = 12, 16
    m = _bare([])
    durations = [0, 1, 2, 3, 4]
    dec = types.SimpleNamespace(
        embedding=torch.nn.Embedding(vocab, 8).to(device),
        lstm=torch.nn.LSTM(8, 10, num_layers=2, batch_first=True).to(device),
        decoder_projector=torch.nn.Linear(10, width).to(device))
    head = torch.nn.Linear(width, vocab + len(durations)).to(device)
    with torch.no_grad():
        head.weight.mul_(4)
        dec.decoder_projector.weight.mul_(4)
    m.model = types.SimpleNamespace(
        decoder=dec, joint=types.SimpleNamespace(activation=torch.relu, head=head))
    m._blank, m._vocab, m._durations = vocab - 1, vocab, torch.tensor(durations, device=device)
    return m


def test_the_prediction_network_is_its_lstms():
    torch = pytest.importorskip("torch")
    m = _small(torch)
    dec = m.model.decoder
    k = torch.tensor([3, 0, 11])
    hs, cs = torch.randn(2, 3, 10), torch.randn(2, 3, 10)
    with torch.inference_mode():
        g, hn, cn = m._predict(k, hs, cs)
        out, (hn2, cn2) = dec.lstm(dec.embedding(k[:, None]), (hs, cs))
        assert torch.allclose(g, dec.decoder_projector(out)[:, 0], atol=1e-6)
        assert torch.allclose(hn, hn2, atol=1e-6) and torch.allclose(cn, cn2, atol=1e-6)


def test_a_row_reads_the_same_alone():
    torch = pytest.importorskip("torch")
    m = _small(torch)
    h, lens = 2 * torch.randn(5, 60, 16), torch.tensor([60, 13, 44, 1, 29])
    with torch.inference_mode():
        together = _written(m._greedy(h, lens), 5)
        alone = [_written(m._greedy(h[i: i + 1, : lens[i]], lens[i: i + 1]), 1)[0] for i in range(5)]
    assert together == alone and len({k for row in together for k, *_ in row}) > 3
    assert all(f < n for row, n in zip(together, lens.tolist(), strict=True) for _k, f, _d in row)


def test_the_captured_loop_writes_the_same():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    m = _small(torch, "cuda")
    # a batch that makes the graph, a smaller one that uses it, one past it, and a short one of
    # a size of its own, which does not make one
    shapes = [(8, 200), (3, 40), (70, 30), (20, 50), (20, 150), (9, 12)]
    with torch.inference_mode():
        batches = [(2 * torch.randn(b, n, 16, device="cuda"), torch.randint(1, n + 1, (b,), device="cuda"))
                   for b, n in shapes]
        plain = [m._greedy(h, lens) for h, lens in batches]
        assert m._loops == {}
        m._graphs = True
        seen = []
        for (h, lens), want in zip(batches, plain, strict=True):
            got = m._greedy(h, lens)
            seen.append(sorted(m._loops))
            b = len(lens)
            assert _written(got, b) == _written(want, b)
            keep = want[0] >= 0
            assert np.allclose(got[3][got[0] >= 0], want[3][keep], atol=1e-4)
    assert seen == [[8], [8], [8], [8], [8, 32], [8, 32]] and m._graphs
