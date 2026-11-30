"""Sentence marks for models that write none (``pipeline.stages.marks``, ``stt.marks_model``): what is written
where, without weights, and (with torch and transformers) a small model of their kind."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.base import Context, DiarSegment, SttSegment, SttWord
from audioanalizer.pipeline.stages import fastconformer
from audioanalizer.pipeline.stages import marks as K
from audioanalizer.pipeline.stages import stt as stt_mod

IC = f"parakeet:{fastconformer.INDIC}#"


def _seg(text: str, lang: str = "hi", at: float = 0.0, model: str | None = None) -> SttSegment:
    words = [SttWord(w, at + k * 0.5, at + k * 0.5 + 0.4, 0.9, raw=" " + w) for k, w in enumerate(text.split())]
    return SttSegment(at, words[-1].end_sec, text, lang, None, None, words, model=model or IC + lang)


class _Says:
    """A marker that names the marks written after the words of `texts` (those it is asked about)."""

    def __init__(self, after):
        self.after, self.asked = after, []

    def marks(self, texts):
        self.asked += [" ".join(t) for t in texts]
        return [[self.after.get(w, "." if k == len(t) - 1 else "") for k, w in enumerate(t)] for t in texts]


def test_a_mark_is_written_where_the_model_is_sure_enough():
    assert K._named(0.5, 0.1, 0.3, last=False) == "." and K._named(0.3, 0.1, 0.5, last=False) == "?"
    assert K._named(0.4, 0.1, 0.1, last=False) == "," and K._named(0.0, 0.31, 0.0, last=False) == ","
    assert K._named(0.1, 0.1, 0.05, last=False) == ""
    assert K._named(0.0, 0.0, 0.0, last=True) == "." and K._named(0.1, 0.9, 0.2, last=True) == "?"


def test_each_language_has_its_own_signs():
    assert [K.written(".", x) for x in ("hi", "bn", "or", "te", "ta", "gu", "ur", "en")] == list("।।।...۔.")
    assert [K.written(",", x) for x in ("hi", "ur")] == [",", "،"]
    assert [K.written("?", x) for x in ("te", "ur")] == ["?", "؟"] and K.written("", "hi") == ""


def test_texts_end_at_pauses_at_other_speakers_and_at_other_languages():
    a, b, c = _seg("एक दो तीन"), _seg("चार पाँच", at=1.6), _seg("ছয় সাত", "bn", at=2.7)
    d = _seg("আট", "bn", at=2.8 + 0.9 + K._PAUSE_SEC)
    texts = [[w.text for _seg, w in t] for t in K.texts_of([a, b, c, d])]
    assert texts == [["एक", "दो", "तीन", "चार", "पाँच"], ["ছয়", "সাত"], ["আট"]]
    who = K.texts_of([a, b], lambda s, _e: "S1" if s < 0.9 else None if s < 1.5 else "S2")
    assert [[w.text for _seg, w in t] for t in who] == [["एक", "दो", "तीन"], ["चार", "पाँच"]]


def test_a_sentence_of_a_script_with_capitals_begins_with_one():
    kk = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
    a = _seg("ол келді сен ше бардың ба", "kk", model="parakeet:" + kk)
    assert K.wanting(a) and not K.wanting(_seg("ол", "kk", model="openai/whisper-large-v3"))
    K.mark([a], _Says({"келді": ".", "ше": ",", "ба": "?"}))
    assert a.text == "Ол келді. Сен ше, бардың ба?"
    assert [w.text for w in a.words] == ["Ол", "келді.", "Сен", "ше,", "бардың", "ба?"] and a.words[2].raw == " Сен"


def test_marks_go_into_the_words_their_raw_text_and_the_segment():
    a, b = _seg("वह आया तुम कौन हो"), _seg("ہاں نہیں", "ur", at=9.0)
    a.words[1].text += "!"  # a word that has a mark keeps it
    said = _Says({"आया!": ",", "आया": ",", "तुम": ",", "हो": "?", "ہاں": ","})
    assert K.mark([a, b], said) == 4
    assert said.asked == ["वह आया! तुम कौन हो", "ہاں نہیں"]
    assert [w.text for w in a.words] == ["वह", "आया!", "तुम,", "कौन", "हो?"]
    assert a.text == "वह आया तुम, कौन हो?" and a.words[4].raw == " हो?"
    assert b.text == "ہاں، نہیں۔"
    n = _seg("20% 1940ରେ", "or")
    K.mark([n], _Says({"20%": ","}))
    assert n.text == "20%, 1940ରେ।"


class _Tok:
    """Tokens of up to three characters, the space before a word the first one's (as Gemma's are)."""

    def token_to_id(self, name):
        return {"<bos>": 1, "<eos>": 2, "<pad>": 0}[name]

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        offsets, at = [], 0
        for w in text.split(" "):
            start, end = max(0, at - 1), at + len(w)
            offsets += [(k, min(k + 3, end)) for k in range(start, end, 3)]
            at = end + 1
        return types.SimpleNamespace(ids=[100 + a for a, _b in offsets], offsets=offsets)


def _marker(model=None) -> K.Marker:
    config = types.SimpleNamespace(num_labels=4, id2label={0: "0", 1: ",", 2: "?", 3: "."})
    return K.Marker(K.Library(_Tok()), model or types.SimpleNamespace(config=config), "cpu")


def test_every_word_is_named_at_its_last_token_in_the_inside_of_a_window():
    m = _marker()
    ids, ends = m.pieces.tokens(["ab", "cdefgh", "i"])
    assert len(ids) == 5 and ends == {0: 0, 3: 1, 4: 2}  # ab | cd efg h | i
    assert m._starts(400) == [0] and m._starts(401) == [0, 300] and m._starts(900) == [0, 300, 600]
    words = [f"w{k:04d}" for k in range(700)]  # two tokens each
    seen = []

    def probs(rows):
        seen.extend(rows)
        # a full stop after every word that ends in 7, as the token of its last letters says
        return [[((1.0, 0.0, 0.0) if words[(t - 100 + 1) // 6][-1] == "7" else (0.0, 0.0, 0.0))
                 for t in row] for row in rows]

    m._probs = probs
    got, short = m.marks([words, ["ein", "wort"]])
    assert got == ["." if w.endswith("7") else "" for w in words[:-1]] + ["."] and short == ["", "."]
    assert max(map(len, seen)) == K._WINDOW and [len(r) for r in seen] == sorted(map(len, seen), reverse=True)
    assert m.marks([]) == [] and m.marks([[]]) == [[]]


def test_tokens_of_a_vocabulary_alone():
    names = ["<pad>", "<bos>", "<eos>", *(f"<0x{b:02X}>" for b in range(256)), "▁", "a", "b", "c", "ab", "abc", "▁a", "bc", "cc"]
    v = {p: k for k, p in enumerate(names)}
    p = K.Pieces(v)
    said = {"abc": ["abc"], "▁abc": ["▁", "abc"], "▁bc": ["▁", "bc"], "▁a": ["▁a"], "ccc": ["cc", "c"], "cab": ["c", "ab"], "bcc": ["bc", "c"]}
    for word, want in said.items():
        assert [names[k] for k in p._tokens(word)] == want, word
    v["▁abc"] = len(v)
    assert p._tokens("▁abc") == [v["▁abc"]]  # of "ab" and "c" first, whose numbers are lower
    ids, ends = p.tokens(["a", "abc", "é", "bc"])
    assert [[*names, "▁abc"][k] for k in ids] == ["▁a", "▁abc", "▁", "<0xC3>", "<0xA9>", "▁", "bc"]
    assert ends == {0: 0, 1: 1, 4: 2, 6: 3}
    assert p.tokens([]) == ([], {}) and p.token_to_id("<eos>") == 2


def _ctx() -> Context:
    ctx = Context(config=Config(), input_path=Path("x.wav"))
    ctx.diar_segments = [DiarSegment(0.0, 30.0, "S1")]
    return ctx


def test_the_stage_marks_what_indicconformer_wrote_and_splits_it(monkeypatch):
    s, ctx = stt_mod.Stt(), _ctx()
    state = types.SimpleNamespace(second={})
    en = _seg("this stays alone", "en", at=20.0, model="parakeet:moondream/parakeet-ultra")
    loaded = []

    def load(_ctx, route):
        loaded.append(route)
        s._models[route.kind, route.model, "cpu"] = said
        return said

    said = _Says({"आया": "."})
    monkeypatch.setattr(s, "_load", load)
    out = s._write_marks(ctx, "org/marks", [_seg("वह आया तुम कौन हो"), en], state)
    assert [x.text for x in out] == ["वह आया।", "तुम कौन हो।", "this stays alone"]
    assert out[0].end_sec == pytest.approx(0.9) and out[1].start_sec == 1.0 and out[0].model == IC + "hi"
    assert said.asked == ["वह आया तुम कौन हो"] and not s._models  # let go again
    route, = loaded
    assert (route.kind, route.model, route.label) == ("marks", "org/marks", "org/marks")
    assert state.second == {route: {"hi": pytest.approx(2.4)}} and not ctx.warnings
    info = stt_mod._model_info("cpu", route)
    assert (info.name, info.model) == ("punctuation", "org/marks")
    assert s._write_marks(ctx, "org/marks", [en], state) == [en] and len(loaded) == 1  # nothing to mark


def test_without_the_model_the_text_stays_as_it_is(monkeypatch):
    s, ctx = stt_mod.Stt(), _ctx()
    state = types.SimpleNamespace(second={})

    def load(_ctx, _route):
        raise OSError("not here")

    monkeypatch.setattr(s, "_load", load)
    seg = _seg("वह आया तुम कौन हो")
    assert s._write_marks(ctx, "org/marks", [seg], state) == [seg] and seg.text == "वह आया तुम कौन हो"
    assert not state.second
    warning, = ctx.warnings
    assert warning.code == "BACKEND_FALLBACK" and "org/marks" in warning.message


def test_a_small_model_of_their_kind_is_loaded_and_read(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["<pad>", "<bos>", "<eos>", "<unk>", "▁वह", "▁आया", "▁तुम", "▁कौन"]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: k for k, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Metaspace()
    tok.add_special_tokens(["<pad>", "<bos>", "<eos>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    torch.manual_seed(0)
    config = transformers.ModernBertConfig(
        vocab_size=len(words), hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2,
        id2label={0: "0", 1: ".", 2: ",", 3: "?"}, label2id={"0": 0, ".": 1, ",": 2, "?": 3})
    model = transformers.ModernBertForTokenClassification(config).eval()
    model.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))["id2label"]["2"] == ","
    m = K.Marker.load(str(tmp_path), device="cpu", cache_dir=tmp_path / "hub", offline=True)
    ids, ends = m.pieces.tokens(["वह", "आया"])
    assert ids == [4, 5] and ends == {0: 0, 1: 1}
    probs = m._probs([[4, 5, 6], [7]])
    assert [len(p) for p in probs] == [3, 1]
    with torch.inference_mode():
        alone = model(input_ids=torch.tensor([[1, 7, 2]])).logits[0, 1].softmax(-1)
    # padded beside a longer row it is read as it is alone
    assert np.allclose(probs[1][0], alone[[1, 2, 3]].tolist(), atol=2e-3)
    named = m.marks([["वह", "आया", "तुम"], ["कौन"]])
    assert [len(x) for x in named] == [3, 1] and named[0][2] in ".?" and named[1][0] in ".?"


def test_the_converted_file_is_read_as_the_published_ones(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    # a vocabulary in the order its merges are made, as Gemma's is
    chars = [*"abcdefghij", "▁"]
    made = ["ab", "cd", "▁a", "abc", "ef", "▁cd", "abcd", "gh"]
    words = ["<pad>", "<bos>", "<eos>", *(f"<0x{b:02X}>" for b in range(256)), *chars, *made]
    vocab = {w: k for k, w in enumerate(words)}
    merges = [(m[:k], m[k:]) for m in made for k in range(1, len(m)) if m[:k] in vocab and m[k:] in vocab]
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, merges, byte_fallback=True))
    tok.normalizer = tokenizers.normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.add_special_tokens(["<pad>", "<bos>", "<eos>"])
    tok.save(str(tmp_path / "tokenizer.json"))
    torch.manual_seed(0)
    config = transformers.ModernBertConfig(
        vocab_size=len(words), hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2, local_attention=8,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2,
        id2label={0: "0", 1: ".", 2: ",", 3: "?"}, label2id={"0": 0, ".": 1, ",": 2, "?": 3})
    transformers.ModernBertForTokenClassification(config).to(torch.bfloat16).save_pretrained(tmp_path)
    hub = tmp_path / "models" / "hub"
    dst = K.weights_path(hub.parent, "org/marks")
    K.convert(tmp_path / "model.safetensors", (tmp_path / "tokenizer.json").read_bytes(), (tmp_path / "config.json").read_bytes(), dst)
    assert dst.is_file() and not list(dst.parent.glob("*.part"))
    a = K.Marker.load(str(tmp_path), device="cpu", cache_dir=hub, offline=True)
    b = K.Marker.load("org/marks", device="cpu", cache_dir=hub, offline=True)
    assert isinstance(a.pieces, K.Library) and isinstance(b.pieces, K.Pieces)
    rng = np.random.default_rng(0)
    texts = [["".join(rng.choice([*"abcdefghij", "é"], int(rng.integers(1, 9)))) for _ in range(n)] for n in (1, 5, 40)]
    texts.append(["abcd", "cd", "abc", "xabcdef", "q"])
    for t in texts:
        assert a.pieces.tokens(t) == b.pieces.tokens(t), t
    rows = [a.pieces.tokens(t)[0] for t in texts]
    for x, y in zip(a._probs(rows), b._probs(rows), strict=True):
        assert np.allclose(x, y, atol=1e-6)
    assert a.marks(texts) == b.marks(texts)
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 2}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no list"):
        K.convert(tmp_path / "model.safetensors", (tmp_path / "tokenizer.json").read_bytes(), b"{}", dst)
