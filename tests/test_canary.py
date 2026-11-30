"""The Canary backend (``pipeline.stages.canary``) without weights: the words of its tokens, its
batches and (with torch and transformers) its decoding loop against transformers' ``generate``."""

from __future__ import annotations

import types

import numpy as np
import pytest

from audioanalizer.pipeline.stages import canary as C

SR = 16000
PIECES = ["<pad>", "<|da|>", "<|pnc|>", "<|eos|>", "▁Det", "▁er", "▁", "så", "dan", ".", ",", "<unk>", "▁-", "▁nu"]
EOS = 3


def _bare() -> C.Canary:
    m = object.__new__(C.Canary)
    m._pieces, m._eos, m.device = PIECES, EOS, "cpu"
    return m


def _tokens(*spec):
    """(piece, probability) -> the ids and their log-probabilities."""
    return [PIECES.index(p) for p, _ in spec], [float(np.log(x)) for _, x in spec]


def test_words_are_what_the_tokens_spell_up_to_the_end():
    ids, lps = _tokens(("▁Det", 0.9), ("▁er", 0.8), ("▁", 0.9), ("så", 0.4), ("dan", 0.9), (".", 1), ("<|eos|>", 1),
                       ("▁nu", 1))
    words = _bare()._words(ids, lps, 20)
    assert [w.text for w in words] == [" Det", " er", " sådan."]
    assert [w.probability for w in words] == pytest.approx([0.9, 0.8, (0.9 * 0.4 * 0.9) ** 0.25])
    assert all(w.start == w.end == 0.0 for w in words)


def test_marks_go_with_the_words_and_tokens_that_are_no_text_with_none():
    m = _bare()
    ids, lps = _tokens(("▁-", 1), ("▁Det", 1), ("<unk>", 1), ("▁", 1), (",", 1), ("▁er", 1), ("▁-", 1), ("<|eos|>", 1))
    assert [w.text for w in m._words(ids, lps, 20)] == [" - Det ,", " er -"]
    assert m._words(*_tokens(("<|eos|>", 1)), 20) == []


def test_a_clip_not_ended_within_its_room_has_no_words():
    ids, lps = _tokens(("▁Det", 1), ("▁er", 1), ("▁nu", 1), ("<|eos|>", 1))
    assert len(_bare()._words(ids, lps, 3)) == 3
    assert _bare()._words(ids, lps, 2) == [] and _bare()._words(ids[:3], lps[:3], 20) == []
    assert C._room(0.1) == 25 and C._room(10.0) == 124


def test_clips_are_read_longest_first_in_batches_fewer_where_memory_runs_out(monkeypatch):
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None))
    monkeypatch.setattr(C.M, "_torch", lambda: torch)
    monkeypatch.setattr(C, "BATCH_SEC", 200.0)
    m, seen, full = _bare(), [], []

    def batch(clips, languages):
        seen.append([(len(c) // SR, x) for c, x in zip(clips, languages, strict=True)])
        if len(clips) > 1 and full:
            raise MemoryError
        return [[C.M.WhisperWord(f" {len(c) // SR}", 0, 0, 1.0)] for c in clips]

    monkeypatch.setattr(m, "_batch", batch, raising=False)
    sec, langs = [3, 90, 70, 80, 5], ["da", "fi", "da", "sv", "nl"]
    clips = [np.zeros(s * SR, np.float32) for s in sec]
    out = m.read(clips, SR, langs)
    assert [w[0].text for w in out] == [f" {s}" for s in sec]
    assert seen == [[(90, "fi"), (80, "sv")], [(70, "da"), (5, "nl")], [(3, "da")]]
    full.append(True)
    seen.clear()
    assert [w[0].text for w in m.read(clips, SR, langs)] == [f" {s}" for s in sec]
    assert [x[0] for x in seen if len(x) == 1] == [(90, "fi"), (80, "sv"), (70, "da"), (5, "nl"), (3, "da")]
    assert m.read([], SR, []) == []
    with pytest.raises(ValueError, match="16000"):
        m.read([np.zeros(8000, np.float32)], 8000, ["da"])


def test_every_checkpoint_is_pinned_and_has_a_place(tmp_path):
    for repo, c in C.CHECKPOINTS.items():
        assert C.url(repo) == f"https://huggingface.co/{repo}/resolve/{c.revision}/model.safetensors"
        assert len(c.sha256) == 64 and len(c.revision) == 40 and c.nbytes > 1e9
        assert {name for name, _, _ in c.beside} == {"config.json", "tokenizer.json"}
    assert C.weights_path(tmp_path, "nvidia/canary-1b-v2") == tmp_path / "canary" / "canary-1b-v2" / "model.safetensors"


def test_the_stored_copy_is_the_checkpoint_in_bfloat16(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    state = {"a.weight": torch.randn(3, 4), "a.num": torch.tensor([5])}
    st.save_file(state, str(tmp_path / "x.safetensors"))
    dst = C.weights_path(tmp_path, "nvidia/canary-1b-v2")
    C.convert(tmp_path / "x.safetensors", {"config.json": b"{}", "tokenizer.json": b"[]"}, dst)
    got = st.load_file(str(dst))
    assert got["a.weight"].dtype == torch.bfloat16 and torch.equal(got["a.weight"], state["a.weight"].to(torch.bfloat16))
    assert torch.equal(got["a.num"], state["a.num"])
    assert sorted(p.name for p in dst.parent.iterdir()) == ["config.json", "model.safetensors", "tokenizer.json"]


def test_the_prompt_names_the_language_twice():
    m = _bare()
    ids = {p.format("da"): k for k, p in enumerate(C._PROMPT)}
    m.tok = types.SimpleNamespace(token_to_id=ids.get)
    got = m._prompt("da")
    assert len(got) == 9 and got[3] == got[4] == ids["<|da|>"]
    with pytest.raises(ValueError, match="'ko'"):
        m._prompt("ko")


def test_the_loop_writes_what_generate_does(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "CanaryForConditionalGeneration"):
        pytest.skip("transformers without Canary")
    torch.manual_seed(0)
    config = transformers.CanaryConfig(
        encoder_config={"model_type": "parakeet_encoder", "hidden_size": 32, "num_hidden_layers": 1,
                        "num_attention_heads": 2, "intermediate_size": 64, "num_mel_bins": 16,
                        "subsampling_conv_channels": 8, "scale_input": False, "layerdrop": 0.0},
        decoder_config={"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
                        "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 64, "vocab_size": 60,
                        "max_position_embeddings": 64, "pad_token_id": 2, "eos_token_id": EOS, "bos_token_id": 4},
        vocab_size=60, pad_token_id=2, eos_token_id=EOS, bos_token_id=4, decoder_start_token_id=7)
    model = transformers.CanaryForConditionalGeneration(config).eval()
    feats = torch.randn(3, 120, 16)
    mask = torch.arange(120)[None] < torch.tensor([120, 96, 56])[:, None]
    prompts = torch.tensor([[7, 6, 8, 9, 10], [7, 6, 8, 11, 12], [7, 6, 8, 13, 14]])  # from the start token on
    m = _bare()
    m.model = model
    with torch.inference_mode():
        enc = model.model.encoder(input_features=feats, attention_mask=mask)
        C._subsample_in_parts(model.model.encoder.subsampling)
        for sec in (60.0, 2.4, 0.1):  # all the clips, two and one, one at a time
            monkeypatch.setattr(C, "SUBSAMPLED_SEC", sec)
            parts = model.model.encoder(input_features=feats, attention_mask=mask).last_hidden_state
            assert torch.allclose(parts, enc.last_hidden_state, atol=1e-5)
        for alone in (False, True):  # every row alone, and all in one batch
            for rows in ([[0], [1], [2]] if alone else [[0, 1, 2]]):
                ids, lps = m._greedy(enc.last_hidden_state[rows], enc.attention_mask[rows].bool(), prompts[rows], 24)
                want = model.generate(
                    input_features=feats[rows], attention_mask=mask[rows], decoder_input_ids=prompts[rows],
                    do_sample=False, num_beams=1, max_new_tokens=24, return_dict_in_generate=True, output_scores=True)
                steps = min(len(ids), len(want.scores))
                for i in range(len(rows)):
                    row = want.sequences[i, prompts.shape[1]:].tolist()[:steps]
                    n = row.index(EOS) + 1 if EOS in row else len(row)
                    assert ids[:n, i].tolist() == row[:n]
                    score = [want.scores[k][i].log_softmax(-1).max().item() for k in range(n)]
                    assert lps[:n, i].tolist() == pytest.approx(score, abs=1e-4)
