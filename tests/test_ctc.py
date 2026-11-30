"""pipeline.stages.ctc: word times by the CTC head of a speech LLM's audio encoder."""

from __future__ import annotations

import itertools
import json
import types

import numpy as np
import pytest

from audioanalizer.pipeline.stages import ctc
from audioanalizer.pipeline.stages import stt_models as M

WIDTH = 5
# Qwen's byte pieces of a few words, by id; 9 is <asr_text>, 10 ends a text
PIECES = ["καλη", " σπερα", " στον", " κοσμο", ".", " -", "日", "本", "は", "<asr_text>", "<end>", " A", "I"]


class Tok:
    all_special_ids = (10,)
    eos_token_id = 10

    def decode(self, ids):
        return "".join(PIECES[i] for i in ids)

    def convert_tokens_to_ids(self, piece):
        return PIECES.index(piece)


def _head(tmp_path, classes=14, seed=0, weight=None, dtype="F32"):
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((classes, WIDTH)).astype("<f4") if weight is None else weight
    bias = np.zeros(len(weight), "<f4")
    info = {"__metadata__": {"format": "pt"},
            "bias": {"dtype": dtype, "shape": [len(bias)], "data_offsets": [0, bias.nbytes]},
            "weight": {"dtype": dtype, "shape": list(weight.shape),
                       "data_offsets": [bias.nbytes, bias.nbytes + weight.nbytes]}}
    raw = json.dumps(info).encode()
    raw += b" " * (-len(raw) % 8)
    path = tmp_path / ctc.FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bias.tobytes() + weight.tobytes())
    return ctc.Head(path)


def _score(path, tokens, blank, ids):
    """A CTC path's score, or None when it does not write `ids`: a frame's class, or None for the blank."""
    written = [c for i, c in enumerate(path) if c is not None and (i == 0 or path[i - 1] != c)]
    if written != list(range(len(ids))):
        return None
    return sum(blank[i] if c is None else tokens[i, c] for i, c in enumerate(path))


@pytest.mark.parametrize("ids", [[3], [3, 4], [3, 3], [3, 4, 4], [3, 4, 3]])
@pytest.mark.parametrize("seed", range(6))
def test_the_path_is_the_best_there_is(ids, seed):
    rng = np.random.default_rng(seed)
    tokens, blank = rng.standard_normal((6, len(ids))).astype(np.float32), rng.standard_normal(6).astype(np.float32)
    best, where = -np.inf, None
    for path in itertools.product([None, *range(len(ids))], repeat=6):
        if any(a is not None and b == a + 1 and ids[a] == ids[b] for a, b in itertools.pairwise(path) if b is not None):
            continue  # two of a token need a blank between them
        score = _score(path, tokens, blank, ids)
        if score is not None and score > best:
            best, where = score, [(path.index(c), 5 - path[::-1].index(c)) for c in range(len(ids))]
    assert ctc._viterbi(tokens, blank, ids) == where


def test_more_tokens_than_frames_cannot_be_aligned():
    assert ctc._viterbi(np.zeros((2, 3), np.float32), np.zeros(2, np.float32), [1, 2, 3]) is None
    assert ctc._viterbi(np.zeros((2, 2), np.float32), np.zeros(2, np.float32), [1, 1]) is None  # a blank between


def _spoken(head, frames):
    """Encoder outputs whose scores are highest for the class of each frame."""
    w = np.asarray(head._weight)
    return np.stack([w[c] / np.linalg.norm(w[c]) * 40 for c in frames]).astype(np.float32)


def _eye(tmp_path, classes=14):
    """A head whose classes are far apart: one-hot over a wider encoder."""
    return _head(tmp_path, weight=np.eye(classes, dtype="<f4"))


def test_words_are_timed_where_the_head_hears_them(tmp_path):
    head = _eye(tmp_path)
    b = head.blank
    assert b == 13
    # frames: 13 to a second, 80 ms each
    frames = [b, 0, 0, 1, b, b, 2, b, b, b, b, b, b, 3, 3, 4, b, b]
    words = ctc.words(head, _spoken(head, frames), [0, 1, 2, 3, 4], Tok(), unspaced=False)
    assert [w.text for w in words] == ["καλη", " σπερα", " στον", " κοσμο."]
    assert [round(w.start, 2) for w in words] == [0.04, 0.2, 0.44, 0.96]
    # 0.16 s more than the last frame's end, or up to the next word; the full stop is no part of it
    assert [round(w.end, 2) for w in words] == [0.2, 0.48 - 0.04, 0.72, 1.32]
    assert all(w.probability is None for w in words)


def test_a_dash_goes_with_the_word_before_it_or_the_first_one(tmp_path):
    head = _eye(tmp_path)
    b = head.blank
    words = ctc.words(head, _spoken(head, [5, b, 0, b, 5, b, 2, b]), [5, 0, 5, 2], Tok(), unspaced=False)
    assert [w.text for w in words] == [" -καλη -", " στον"]
    assert ctc.words(head, _spoken(head, [5, b]), [5], Tok(), unspaced=False) is None
    assert ctc.words(head, _spoken(head, [b, b]), [], Tok(), unspaced=False) is None


def test_a_language_without_spaces_has_a_word_a_token(tmp_path):
    head = _eye(tmp_path)
    b = head.blank
    words = ctc.words(head, _spoken(head, [6, b, 7, 8, b, 11, 12, b]), [6, 7, 8, 11, 12], Tok(), unspaced=True)
    assert [w.text for w in words] == ["日", "本", "は", " AI"]


def test_crowded_tokens_share_frames(tmp_path):
    head = _eye(tmp_path)
    b = head.blank
    spans = head.spans(_spoken(head, [0, 1, 2, b]), [0, 1, 2, 3])
    assert spans is not None and len(spans) == 4 and all(0 <= x <= y <= 3 for x, y in spans)
    assert [x for x, _ in spans] == sorted(x for x, _ in spans)
    assert head.spans(_spoken(head, [0, 1]), [0, 1, 2, 3, 0]) is None  # more than two to a frame


def test_a_token_the_head_does_not_know_goes_where_the_text_is_likeliest(tmp_path):
    head = _eye(tmp_path)
    b = head.blank
    spans = head.spans(_spoken(head, [b, 0, b, 2, 2, b, 1, b]), [0, 99, 1])
    assert spans[0][0] == 1 and spans[2][1] == 6 and spans[0][1] < spans[1][0] <= spans[1][1] < spans[2][0]
    assert head.spans(_spoken(head, [b, b, b]), [99]) is not None  # none of it


def test_seconds_have_thirteen_frames():
    assert [round(ctc.second(k), 2) for k in (0, 1, 12, 13, 14, 26)] == [0.0, 0.08, 0.96, 1.0, 1.08, 2.0]


def test_the_head_is_found_beside_the_weights(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    assert ctc.Head.beside(str(tmp_path), tmp_path) is None
    _head(tmp_path)
    assert ctc.Head.beside(str(tmp_path), tmp_path).blank == 13
    asked = []
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda repo, name, cache_dir: (
        asked.append((repo, name, cache_dir)), str(tmp_path / ctc.FILE) if repo == "a/b" else None)[1])
    assert ctc.Head.beside("a/b", tmp_path).blank == 13 and ctc.Head.beside("c/d", tmp_path) is None
    assert asked == [("a/b", ctc.FILE, tmp_path), ("c/d", ctc.FILE, tmp_path)]
    with pytest.raises(ValueError, match="BF16"):
        _head(tmp_path, dtype="BF16")


def _qwen(tmp_path):
    model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=[10]))
    asr = M.QwenAsr(types.SimpleNamespace(tokenizer=Tok()), model, "cpu")
    asr.ctc = _eye(tmp_path)
    return asr


def test_a_transcript_gets_its_words(tmp_path):
    asr = _qwen(tmp_path)
    b = asr.ctc.blank
    heard = _spoken(asr.ctc, [b, 0, 1, b, b, 2, b, 3, b, b])
    got = asr._timed(M.LlmTranscript("καλη σπερα στον κοσμο", "el", None), [0, 1, 2, 3, 10], heard)
    assert [w.text for w in got.words] == ["καλη", " σπερα", " στον", " κοσμο"]
    # the language it wrote first is no part of the text
    got = asr._timed(M.LlmTranscript("καλη σπερα", "el", None), np.array([[4, 2, 9, 0, 1, 10]]), heard)
    assert [w.text for w in got.words] == ["καλη", " σπερα"]
    # words that are not the transcript's: timed as before
    assert asr._timed(M.LlmTranscript("something else", "el", None), [0, 1, 10], heard).words is None
    assert asr._timed(M.LlmTranscript("", "el", None), [10], heard).words is None
    assert asr._timed(M.LlmTranscript("καλη", "el", None), [0, 10], None).words is None
    asr.ctc = None
    assert asr._timed(M.LlmTranscript("καλη", "el", None), [0, 10], heard).words is None


def test_the_words_of_any_text_are_timed_by_what_was_heard(tmp_path):
    class Writes(Tok):
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {"καλη σπερα στον κοσμο": [0, 1, 2, 3], "κοσμος": [3]}[text]

    head = _eye(tmp_path)
    timer, b = ctc.Timer(head, Writes()), head.blank
    heard = _spoken(head, [b, 0, 1, b, b, 2, b, 3, b, b])
    got = timer("καλη σπερα στον κοσμο", heard.astype(np.float16), unspaced=False)
    assert [w.text for w in got] == ["καλη", " σπερα", " στον", " κοσμο"]
    want = ctc.words(head, heard, [0, 1, 2, 3], Tok(), unspaced=False)
    assert [(w.start, w.end) for w in got] == [(w.start, w.end) for w in want]
    assert timer("κοσμος", heard, unspaced=False) is None  # its tokens are not the text


def test_what_the_head_reads_is_kept_per_prompt(tmp_path):
    torch = pytest.importorskip("torch")

    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln_post = torch.nn.Identity()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_tower = Tower()

        def generate(self, *, input_features, **kw):
            self.audio_tower.ln_post(input_features[0] * 2)
            return kw

    asr = M.QwenAsr(types.SimpleNamespace(tokenizer=Tok()), Net(), "cpu")
    assert asr._heard()[0] == asr.model.generate and asr.BATCH_AHEAD == 1
    asr._listen(_eye(tmp_path))
    generate, join, heard = asr._heard()
    one, two = torch.ones(1, 3, 14), torch.zeros(1, 2, 14)
    assert generate(input_features=one, x=1) == {"x": 1}
    generate(input_features=two)
    assert heard[id(one)].shape == (3, 14) and (heard[id(one)] == 2).all() and heard[id(two)].shape == (2, 14)
    assert asr._post is None and asr.BATCH_AHEAD == M.QwenAsr.SMALL_BATCH_AHEAD > 1
    # several prompts as one batch: the encoder gives their frames one after the other
    ids = torch.tensor([[0, 7, 7, 1], [7, 7, 7, 1]])
    whole = {"input_ids": ids, "input_features": torch.arange(70.0).reshape(1, 5, 14)}
    asr._joined = lambda prompts: (whole, None)
    asr.model.config = types.SimpleNamespace(audio_token_id=7)
    three, four = torch.ones(1, 1, 14), torch.ones(1, 1, 14)
    assert join([({"input_features": three}, None), ({"input_features": four}, None)]) == (whole, None)
    generate(**whole)
    assert heard[id(three)].tolist() == torch.arange(28.0).reshape(2, 14).mul(2).tolist() and heard[id(four)].shape == (3, 14)
    whole["input_ids"] = ids[:1]  # not its frames: nothing to time the words by
    join([({"input_features": one}, None), ({"input_features": two}, None)])
    heard.clear()
    generate(**whole)
    assert not heard
