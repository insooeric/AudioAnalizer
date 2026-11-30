"""Omnilingual ASR (``pipeline.stages.omniasr``): what its frames say, without weights, and (with torch) a small
network of its kind against transformers' own."""

from __future__ import annotations

import json

import numpy as np
import pytest

from audioanalizer.config import Config
from audioanalizer.pipeline.stages import fastconformer as F
from audioanalizer.pipeline.stages import marks, parakeet
from audioanalizer.pipeline.stages import omniasr as O
from audioanalizer.pipeline.stages import stt_models as M

PIECES = ["<s>", "<pad>", "</s>", "<unk>", " ", *"abcdefghijklmnopqrstuvwxyz'"]


def _model(pieces=PIECES) -> O.OmniAsr:
    return O.OmniAsr(None, pieces, "cpu", None)


def _ids(text: str) -> list[int]:
    return [PIECES.index(c) for c in text]


def test_its_languages_are_models_of_one_file():
    mine = [repo for repo in F.MODELS if repo.startswith(F.OMNI)]
    assert mine == [f"{F.OMNI}#{lang}" for lang in F.OMNI_LANGUAGES]
    assert len({F.url(repo) for repo in mine}) == len({F.weights_path(parakeet.Path("m"), repo) for repo in mine}) == 1
    # the marks of a text without spaces nobody writes
    assert {F.MODELS[repo].language for repo in mine if F.MODELS[repo].marks} == O._UNSPACED & set(F.OMNI_LANGUAGES)
    assert O._SCRIPTS.keys() <= set(F.OMNI_LANGUAGES)
    mine_too = [t.languages for t in Config().stt.tiers if t.model and t.model.startswith(F.OMNI)]
    assert mine_too == [[lang] for lang in F.OMNI_LANGUAGES]
    assert not set(F.OMNI_LANGUAGES) & (set(F.INDIC_LANGUAGES) | parakeet.LANGUAGES | M.QWEN3_ASR_LANGUAGES)


def test_a_missing_model_says_what_makes_it(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with pytest.raises(FileNotFoundError, match=r"download_models\.py"):
        parakeet.Parakeet.load(f"{F.OMNI}#{F.OMNI_LANGUAGES[0]}", device="cpu", cache_dir=tmp_path / "hub", offline=True)


def test_a_frame_is_twenty_milliseconds():
    assert O.frames(16000) == 49 and O.frames(16000 * 10) == 499
    assert O.frames(O._MIN_SAMPLES) == 4 and O.frames(100) == 0


def test_a_run_of_one_character_is_one_and_the_blank_parts_two():
    best = np.array([1, 5, 5, 1, 5, 4, 4, 3, 1, 6])
    lp = -np.arange(10) / 10
    got = O._collapsed(best, lp)
    assert [(k, at, n) for k, at, n, _ in got] == [(5, 1, 2), (5, 4, 1), (4, 5, 2), (6, 9, 1)]
    assert [round(x[3], 2) for x in got] == [-0.1, -0.4, -0.5, -0.9]
    assert O._collapsed(np.array([], dtype=int), np.array([])) == []


def test_words_are_timed_by_the_frames_of_their_characters():
    m = _model()
    at = [10, 12, 15, 16, 20, 21, 40, 41]
    t = m._transcript([(k, a, 1, -0.1) for k, a in zip(_ids("it 's on"), at, strict=True)])
    assert t.text == "it 's on" and t.language is None
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in t.words] == [
        ("it", 0.2, 0.3), (" 's", 0.4, 0.46), (" on", 0.8, 0.88)]
    doubled = m._transcript([(k, 5 + i, 1, -0.1) for i, k in enumerate(_ids(" so  we "))])
    assert doubled.text == "so we" and [w.text.strip() for w in doubled.words] == ["so", "we"]
    assert m._transcript([]).text == "" and m._transcript([]).words == []


def test_a_language_without_spaces_is_read_letter_by_letter():
    m = O.OmniAsr(None, ["<s>", "<pad>", "</s>", "<unk>", " ", "က", "ို", "မ"], "cpu", None, "my")
    t = m._transcript([(5, 1, 1, -0.1), (6, 3, 1, -0.1), (7, 6, 1, -0.1)])
    assert t.text == "ကိုမ" and [w.text for w in t.words] == ["ကို", "မ"]
    under = ["<s>", "<pad>", "</s>", "<unk>", " ", "ត", "\u17d2", "រ", "ា"]
    m = O.OmniAsr(None, under, "cpu", None, "km")
    t = m._transcript([(k, 3 * k, 1, -0.1) for k in (5, 6, 7, 8, 5)])
    assert [w.text for w in t.words] == ["ត\u17d2រា", "ត"] and t.text == "ត\u17d2រាត"
    assert not O.OmniAsr(None, under, "cpu", None, "cy")._unspaced


def test_amharics_bound_words_stand_with_the_word_they_belong_to():
    letters = sorted(set("የመስክጉዞንናእሚሄድበትለ"))
    m = O.OmniAsr(None, ["<s>", "<pad>", "</s>", "<unk>", " ", *letters], "cpu", None, "am")

    def said(text):
        ids = [4 if c == " " else 5 + letters.index(c) for c in text]
        return m._transcript([(k, 10 * i, 1, -0.1) for i, k in enumerate(ids)])

    got = said("የ መስክ ጉዞ ን የሚ ሄድ")
    assert got.text == "የመስክ ጉዞን የሚሄድ" and [w.text for w in got.words] == ["የመስክ", " ጉዞን", " የሚሄድ"]
    assert [(round(w.start, 2), round(w.end, 2)) for w in got.words] == [(0.0, 0.86), (1.2, 1.86), (2.2, 3.06)]
    assert said("በ የ መስክ").text == "በየመስክ"  # two of them
    assert said("ን መስክ የ").text == "ን መስክ የ"  # nothing to stand with
    assert said("").words == []
    cy = _model()._transcript([(k, i, 1, -0.1) for i, k in enumerate(_ids("a b"))])
    assert cy.text == "a b"


def test_a_language_is_written_in_its_own_letters():
    def shut(language, pieces):
        return [p for p in pieces if not O._written(p, language)]

    pieces = ["a", "ŵ", "ɓ", "ʼ", "m", "ម", "\u17d2", "មា", "៩", "9", " ", "-", "'", "\u0301", "я", "ӣ", "ပ", "၉", "ل", "۹", "٩", "አ"]
    assert shut("cy", pieces) == shut("", pieces) == ["ម", "\u17d2", "មា", "៩", "я", "ӣ", "ပ", "၉", "ل", "۹", "٩", "አ"]
    assert shut("km", pieces) == ["a", "ŵ", "ɓ", "m", "я", "ӣ", "ပ", "၉", "ل", "۹", "٩", "አ"]
    assert shut("tg", pieces) == [p for p in pieces if p not in ("ʼ", "9", " ", "-", "'", "\u0301", "я", "ӣ")]
    assert shut("ps", pieces) == [p for p in pieces if p not in ("ʼ", "9", " ", "-", "'", "\u0301", "ل", "۹", "٩")]
    m = O.OmniAsr(None, ["<s>", "<pad>", "</s>", "<unk>", " ", "a", "ម", "я"], "cpu", None, "km")
    assert m._shut == [5, 7] and _model()._shut == []


def test_the_marks_of_its_languages_are_their_own():
    assert [marks.written(".", x) for x in ("cy", "sd", "am", "ur")] == [".", ".", "።", "۔"]
    assert [marks.written("?", x) for x in ("sw", "sd")] == ["?", "؟"]


def _small(torch, pieces):
    """The weights of a small network as they are published, and transformers' own with them."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    conf = transformers.Wav2Vec2Config(
        vocab_size=len(pieces), hidden_size=32, num_hidden_layers=2, num_attention_heads=16, intermediate_size=48,
        feat_extract_norm="layer", conv_dim=[24] * 7, conv_stride=list(O._STRIDES), conv_kernel=list(O._KERNELS), conv_bias=True,
        num_conv_pos_embeddings=O._PLACES, num_conv_pos_embedding_groups=O._PLACE_GROUPS, do_stable_layer_norm=True,
        layerdrop=0.0, pad_token_id=1)
    theirs = transformers.Wav2Vec2ForCTC(conf)
    torch.nn.utils.parametrize.remove_parametrizations(
        theirs.wav2vec2.encoder.pos_conv_embed.conv, "weight", leave_parametrized=True)
    state = {}
    for k, v in theirs.eval().state_dict().items():
        if "masked_spec_embed" in k:
            continue
        for a, b in (("wav2vec2.feature_extractor.", "subsampling."), ("wav2vec2.feature_projection.", "subsampling."),
                     ("wav2vec2.encoder.pos_conv_embed.", "encode_positions."), ("wav2vec2.encoder.", "")):
            k = k.replace(a, b)
        state["ctc_head." + k.removeprefix("lm_head.") if k.startswith("lm_head.") else O._PREFIX + k] = v.contiguous().clone()
    return state, theirs


def test_a_small_network_reads_as_transformers_own(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    state, theirs = _small(torch, PIECES)
    save_file(state, str(tmp_path / "model.safetensors"))
    tokenizer = json.dumps({"model": {"vocab": [[p, 0.0] for p in PIECES]}}).encode()
    dst = tmp_path / "made" / "model.safetensors"
    O.convert(tmp_path / "model.safetensors", tokenizer, dst)
    assert not dst.with_name(dst.name + ".part").exists()
    m = O.OmniAsr.load(dst, "lo", device="cpu")
    assert m._unspaced and m._pieces[4] == "▁" and m._pieces[5] == "a"
    assert m._shut == list(range(5, len(PIECES) - 1))  # the letters; the apostrophe is none
    out = m.transcribe_many([np.ones(16000, np.float32)], 16000, languages=[None], keywords=[], max_new_tokens=0)
    assert set(out[0].text) <= {"'", " "}
    m = O.OmniAsr.load(dst, "cy", device="cpu")
    assert not m._unspaced and m._shut == []
    rng = np.random.default_rng(0)
    long, short = (rng.normal(0.1, 0.2, n).astype(np.float32) for n in (16000, 9000))
    mask = torch.zeros(2, 16000, dtype=torch.long)
    wav = np.zeros((2, 16000), dtype=np.float32)
    for k, c in enumerate((long, short)):
        wav[k, : len(c)] = (c - c.mean()) / np.sqrt(c.var() + 1e-7)
        mask[k, : len(c)] = 1
    own = torch.tensor([O.frames(16000), O.frames(9000)])
    with torch.inference_mode():
        mine = m.net(torch.from_numpy(wav), own)
        want = theirs(torch.from_numpy(wav), attention_mask=mask).logits
        alone = m.net(torch.from_numpy(wav[:1]), own[:1])
    assert mine.shape == (2, own[0], len(PIECES))
    # float16 weights against the float32 ones they were
    assert np.allclose(mine[0], want[0], atol=0.02) and np.allclose(mine[1, : own[1]], want[1, : own[1]], atol=0.02)
    assert np.allclose(mine[0], alone[0], atol=1e-4)
    texts = m.transcribe_many([long, short, np.zeros(10, np.float32)], 16000, languages=[None] * 3, keywords=[], max_new_tokens=0)
    best = mine[1, : own[1]].argmax(-1).numpy()
    assert texts[1].text == m.tok.decode([k for k, *_ in O._collapsed(best, best * 0.0)])
    cut = m.transcribe_cut([long], 16000, [[0.5]])[0]
    assert len(cut) == 2 and "".join("".join(t.text.split()) for t in cut) == "".join(texts[0].text.split())


def test_a_file_without_its_characters_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    save_file({"ctc_head.weight": torch.zeros(3, 2)}, str(tmp_path / "x.safetensors"))
    with pytest.raises(ValueError, match="no characters"):
        O.OmniAsr.load(tmp_path / "x.safetensors", "cy", device="cpu")
    with pytest.raises(ValueError, match="3 outputs"):
        O.convert(tmp_path / "x.safetensors", json.dumps({"model": {"vocab": [["a", 0.0]]}}).encode(), tmp_path / "y")
