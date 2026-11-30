"""NVIDIA's FastConformer hybrids (``pipeline.stages.fastconformer``): a small NeMo archive made here,
converted, and read as transformers' ParakeetForTDT by the Parakeet backend."""

from __future__ import annotations

import io
import json
import tarfile
import types

import numpy as np
import pytest

from audioanalizer.pipeline.stages import fastconformer as F
from audioanalizer.pipeline.stages import parakeet as P

KA = "nvidia/stt_ka_fastconformer_hybrid_large_pc"
JA = "third-intelligence/Haas-ja-v1.0"
PIECES = ["<unk>", "▁გა", "მარ", "ჯობა", ".", "▁და", "▁"]


def test_every_model_is_pinned_and_has_a_place():
    for repo, c in F.MODELS.items():
        assert F.url(repo) == c.source or F.url(repo) == (
            f"https://huggingface.co/{repo}/resolve/{c.revision}/{repo.split('/')[1]}.nemo")
        assert len(c.sha256) == 64 and (c.source.startswith("https://") or len(c.revision) == 40) and c.nbytes > 4e8
    indic = [repo for repo in F.MODELS if repo.startswith(F.INDIC)]
    assert {F.language(repo) for repo in indic} == set(F.INDIC_LANGUAGES) and len({F.url(repo) for repo in indic}) == 1
    assert {F.weights_path(P.Path("m"), repo) for repo in indic} == {
        P.Path("m/fastconformer/indic-conformer-600m-multilingual/model.safetensors")}
    assert {F.language(x) for x in F.MODELS if x.startswith("nvidia/")} == {"ar", "be", "hy", "ka", "kk", "uz"}
    assert F.weights_path(P.Path("m"), KA) == P.Path("m/fastconformer/stt_ka_fastconformer_hybrid_large_pc/model.safetensors")


def test_a_missing_model_says_what_makes_it(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with pytest.raises(FileNotFoundError, match=r"download_models\.py"):
        P.Parakeet.load(KA, device="cpu", cache_dir=tmp_path / "hub", offline=True)


def test_a_token_without_a_duration_lasts_a_frame():
    m = object.__new__(P.Parakeet)
    m._pieces, m._shortest = PIECES, 1
    m.tok = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "".join(
        PIECES[i] for i in ids).replace("▁", " ").strip())
    t = m._transcript([(1, 10, 0, -0.1), (2, 12, 0, -0.1), (3, 15, 0, -0.1), (4, 18, 0, -0.2), (5, 30, 0, -0.1)])
    assert t.text == "გამარჯობა. და"
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in t.words] == [(" გამარჯობა.", 0.8, 1.28), (" და", 2.4, 2.48)]


def test_the_space_before_belarusian_marks_goes():
    m = object.__new__(P.Parakeet)
    m._pieces, m._shortest, m._apart = ["<unk>", "▁ён", "▁", ",", "▁быў", "▁.", "▁1", ".", "5"], 1, True
    m.tok = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "".join(
        m._pieces[i] for i in ids).replace("▁", " ").strip())
    t = m._transcript([(1, 1, 0, -0.1), (2, 3, 0, -0.1), (3, 4, 0, -0.1), (4, 6, 0, -0.1), (6, 8, 0, -0.1), (7, 9, 0, -0.1),
                       (8, 10, 0, -0.1), (5, 12, 0, -0.1)])
    assert t.text == "ён, быў 1.5." and [w.text for w in t.words] == [" ён,", " быў", " 1.5."]


def test_what_the_kazakh_model_wrote_out_is_read_back():
    from audioanalizer.pipeline.stages.stt_models import WhisperWord
    from audioanalizer.text import kazakh

    said = {"тағы басқаылады": "табылады", "штағы басқа": "штаб", "штағы басқа-пәтерінде": "штаб-пәтерінде",
            "минутағы басқаойы": "минут бойы", "тағы басқаы": "тобы", "тағы басқаындағы": "тобындағы",
            "автағы басқауспен": "автобуспен", "тәртағы басқаіндегі": "тәртібіндегі", "тағы басқаиғатына": "табиғатына",
            "тағы басқааны": "табаны", "кітағы басқаы": "кітабы", "мектағы басқаінің": "мектебінің", "ақтағы басқае": "ақтөбе",
            "тағы басқаіндегі": "түбіндегі", "сентағы басқарь": "сентябрь", "тағы басқаетте": "тибетте", "сағатағы басқаес": "сағат бес"}
    for wrote, was in said.items():
        assert kazakh.said(*wrote.split()) == was, wrote
    for pair in ("тағы басқа", "тағы басқалар", "тағы басқаша", "уақыттағы басқа", "қыстағы басқару", "болып тағы", "тағы бір"):
        assert kazakh.said(*pair.split()) is None
    m = object.__new__(P.Parakeet)
    m._pieces = ["<unk>", "▁қажетағы", "▁басқаолды", "▁тағы", "▁басқаылды", "▁тағы", "▁басқа"]
    m._kazakh = True
    m.tok = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "".join(
        m._pieces[i] for i in ids).replace("▁", " ").strip())
    t = m._transcript([(1, 10, 2, -0.1), (2, 14, 2, -0.1), (3, 20, 2, -0.1), (4, 24, 2, -0.1), (5, 30, 2, -0.1), (6, 34, 2, -0.1)])
    assert t.text == "қажет болды табылды тағы басқа"
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in t.words] == [
        (" қажет", 0.8, 0.96), (" болды", 1.12, 1.28), (" табылды", 1.6, 2.08), (" тағы", 2.4, 2.56), (" басқа", 2.72, 2.88)]
    assert isinstance(t.words[0], WhisperWord)


CFG = """
encoder: {feat_in: 80, n_layers: 2, d_model: 32, subsampling_factor: 8, subsampling_conv_channels: 8,
          ff_expansion_factor: 2, n_heads: 2, xscaling: true, conv_kernel_size: 9}
decoder: {prednet: {pred_hidden: 16, pred_rnn_layers: 1}}
joint: {jointnet: {joint_hidden: 16, activation: relu}}
"""


def _nemo(torch, transformers, path):
    """A NeMo archive of random weights: the tensors of a small ParakeetForTDT under NeMo's names."""
    import yaml

    model = transformers.ParakeetForTDT(F._config(yaml.safe_load(CFG), len(PIECES), [0]))
    back = {"encoder.subsampling.layers.": "encoder.pre_encode.conv.", "encoder.subsampling.linear.": "encoder.pre_encode.out.",
            ".conv.norm.": ".conv.batch_norm.", ".self_attn.q_proj.": ".self_attn.linear_q.", ".self_attn.k_proj.": ".self_attn.linear_k.",
            ".self_attn.v_proj.": ".self_attn.linear_v.", ".self_attn.o_proj.": ".self_attn.linear_out.",
            ".self_attn.relative_k_proj.": ".self_attn.linear_pos.", ".self_attn.bias_u": ".self_attn.pos_bias_u",
            ".self_attn.bias_v": ".self_attn.pos_bias_v", "encoder_projector.": "joint.enc.", "joint.head.": "joint.joint_net.2.",
            "decoder.embedding.": "decoder.prediction.embed.", "decoder.lstm.": "decoder.prediction.dec_rnn.lstm.",
            "decoder.decoder_projector.": "joint.pred."}
    state = {}
    for k, v in model.state_dict().items():
        for new, old in back.items():
            k = k.replace(new, old)
        state[k] = v[:-1] if k.startswith("joint.joint_net.2.") else v  # without the one duration's score
    state["ctc_decoder.decoder_layers.0.weight"] = torch.zeros(8, 32, 1)
    state["preprocessor.featurizer.window"] = torch.zeros(400)
    weights = io.BytesIO()
    torch.save(state, weights)
    with tarfile.open(path, "w") as tar:
        for name, data in (("./model_config.yaml", CFG.encode()), ("./0af_vocab.txt", b"x"), ("./model_weights.ckpt", weights.getvalue()),
                           ("./8d3_tokenizer.vocab", "".join(f"{p}\t{-k}\n" for k, p in enumerate(PIECES)).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return model


def test_an_archive_becomes_the_model_the_parakeet_backend_loads(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    torch.manual_seed(1)
    model = _nemo(torch, transformers, tmp_path / "x.nemo")
    dst = F.weights_path(tmp_path, KA)
    F.convert(tmp_path / "x.nemo", dst)
    assert sorted(p.name for p in dst.parent.iterdir()) == ["config.json", "model.safetensors", "tokenizer.json"]
    config = json.loads((dst.parent / "config.json").read_text(encoding="utf-8"))
    assert config["durations"] == [0] and config["blank_token_id"] == len(PIECES)
    got = P.Parakeet.load(KA, device="cpu", cache_dir=tmp_path / "hub", offline=True)
    assert got._pieces[: len(PIECES)] == PIECES and got._shortest == 1
    assert got.tok.decode([1, 2, 3, 4, 5]) == "გამარჯობა. და"
    want = {k: v for k, v in model.state_dict().items() if not k.startswith("joint.head.")}
    state = got.model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in want.items())
    assert all(v.dtype == torch.float32 for v in state.values() if v.is_floating_point())
    texts = got.transcribe_many([np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1], 16000,
                                languages=[None], keywords=[], max_new_tokens=10)
    assert len(texts) == 1 and isinstance(texts[0].text, str)


def test_an_archive_of_several_languages_is_a_model_of_each(tmp_path):
    """IndicConformer's kind: an encoder and a prediction network for all, pieces and an output layer for each."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    torch.manual_seed(2)
    model = _nemo(torch, transformers, tmp_path / "x.nemo")
    pieces = {"ta": ["<unk>", "▁நான்", "கு", "ள்", "▁", "க", "ம்"], "te": ["<unk>", "▁మీ", "రు", "ల", "▁", "క", "ం"]}
    with tarfile.open(tmp_path / "x.nemo") as tar:
        state = torch.load(io.BytesIO(tar.extractfile("./model_weights.ckpt").read()), weights_only=True)
    n = len(PIECES)
    embed = torch.randn(2 * n + 1, 16)
    heads = {f"joint.joint_net.2.{lang}.{k}": torch.randn(n + 1, *([16] if k == "weight" else []))
             for lang in pieces for k in ("weight", "bias")}
    state = {k: v for k, v in state.items() if not k.startswith("joint.joint_net.2.")} | heads | {
        "decoder.prediction.embed.weight": embed}
    weights = io.BytesIO()
    torch.save(state, weights)
    cfg = CFG.replace("jointnet:", "language_keys: [ta, te], jointnet:") + (
        "tokenizer: {langs: {ta: {spe_tokenizer_vocab: 'nemo:1a_tokenizer.vocab'}, te: {spe_tokenizer_vocab: 'nemo:2b_tokenizer.vocab'}}}\n")
    with tarfile.open(tmp_path / "in.nemo", "w") as tar:
        for name, data in (("./model_config.yaml", cfg.encode()), ("./model_weights.ckpt", weights.getvalue()),
                           *((f"./{h}_tokenizer.vocab", "".join(f"{p}\t0\n" for p in pieces[lang]).encode())
                             for h, lang in (("1a", "ta"), ("2b", "te")))):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    ta, te = f"{F.INDIC}#ta", f"{F.INDIC}#te"
    dst = F.weights_path(tmp_path, te)
    F.convert(tmp_path / "in.nemo", dst)
    assert sorted(p.name for p in dst.parent.iterdir()) == [
        "config.json", "heads.safetensors", "model.safetensors", "tokenizer.ta.json", "tokenizer.te.json"]
    own = model.state_dict()
    for repo, lang in ((ta, "ta"), (te, "te")):
        got = P.Parakeet.load(repo, device="cpu", cache_dir=tmp_path / "hub", offline=True)
        assert got._pieces == [*pieces[lang], ""] and got._blank == n and got._shortest == 1 and not got._unspaced
        now = got.model.state_dict()
        assert torch.equal(now["decoder.embedding.weight"], torch.cat([embed[:n], embed[-1:]]))
        assert torch.equal(now["joint.head.weight"], torch.cat([heads[f"joint.joint_net.2.{lang}.weight"], torch.zeros(1, 16)]))
        assert torch.equal(now["joint.head.bias"], torch.cat([heads[f"joint.joint_net.2.{lang}.bias"], torch.zeros(1)]))
        assert all(torch.equal(now[k], v) for k, v in own.items() if k.startswith(("decoder.lstm.", "decoder.decoder_projector.")))
        assert torch.equal(now["encoder.layers.0.self_attn.q_proj.weight"].bfloat16(), own["encoder.layers.0.self_attn.q_proj.weight"].bfloat16())
        texts = got.transcribe_many([np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1], 16000,
                                    languages=[None], keywords=[], max_new_tokens=10)
        assert len(texts) == 1 and not set(texts[0].text) & set("".join(pieces["ta" if lang == "te" else "te"])) - {"▁"}
    # the same model asked for what each language's layer says, and made the other language's
    clips = [np.random.default_rng(k).standard_normal(16000 + 4000 * k).astype(np.float32) * 0.1 for k in range(2)]
    here = {lang: P.Parakeet.load(f"{F.INDIC}#{lang}", device="cpu", cache_dir=tmp_path / "hub", offline=True) for lang in pieces}
    want = {lang: m._read(clips, 16000) for lang, m in here.items()}
    scores = here["te"].language_scores(clips, 16000, ["ta", "te"])
    for k in range(2):
        assert scores[k] == {lang: (pytest.approx(sum(t[3] for t in want[lang][k]), abs=1e-4), len(want[lang][k])) for lang in pieces}
    assert here["te"]._read(clips, 16000) == want["te"]
    here["te"].become("ta")
    assert here["te"]._read(clips, 16000) == want["ta"] and here["te"]._pieces == here["ta"]._pieces
    assert here["te"].transcribe_many(clips, 16000, languages=[None] * 2, keywords=[], max_new_tokens=9)[0].text == here[
        "ta"].transcribe_many(clips, 16000, languages=[None] * 2, keywords=[], max_new_tokens=9)[0].text


JA_PIECES = ["<unk>", "<0x00>", "<0xE6>", "<0x97>", "<0xA5>", "です", "▁今", "。", "n", "h"]


def test_an_archive_with_a_prediction_network_of_its_own(tmp_path, monkeypatch):
    """Haas-ja's kind: durations, bytes, and a Kimi Delta Attention network transformers does not have."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    import test_kda
    import yaml

    cfg = CFG.replace("pred_hidden: 16, pred_rnn_layers: 1", "pred_hidden: 8, pred_rnn_layers: 2") + (
        "decoding: {model_type: tdt, durations: [0, 1, 2]}\n")
    config = F._config(yaml.safe_load(cfg), len(JA_PIECES), [0, 1, 2], layers=1)
    _nemo(torch, transformers, tmp_path / "x.nemo")  # for its encoder's names
    with tarfile.open(tmp_path / "x.nemo") as tar:
        state = torch.load(io.BytesIO(tar.extractfile("./model_weights.ckpt").read()), weights_only=True)
    state = {k: v for k, v in state.items() if k.startswith("encoder.")}
    own = test_kda.weights(torch)
    state |= {f"decoder.prediction.dec_rnn.{k}": v for k, v in own.items()}
    n = len(JA_PIECES) + 1
    state |= {"decoder.prediction.embed.weight": torch.randn(n, 8), "joint.pred.weight": torch.randn(8, 8), "joint.pred.bias": torch.randn(8),
              "joint.enc.weight": torch.randn(8, 32), "joint.enc.bias": torch.randn(8), "joint.joint_net.2.weight": torch.randn(n + 3, 8),
              "joint.joint_net.2.bias": torch.randn(n + 3)}
    weights = io.BytesIO()
    torch.save(state, weights)
    with tarfile.open(tmp_path / "ja.nemo", "w") as tar:
        for name, data in (("./model_config.yaml", cfg.encode()), ("./model_weights.ckpt", weights.getvalue()),
                           ("./8d3_tokenizer.vocab", "".join(f"{p}\t0\n" for p in JA_PIECES).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    dst = F.weights_path(tmp_path, JA)
    F.convert(tmp_path / "ja.nemo", dst)
    assert sorted(p.name for p in dst.parent.iterdir()) == ["config.json", "model.safetensors", "prediction.safetensors", "tokenizer.json"]
    assert json.loads((dst.parent / "config.json").read_text(encoding="utf-8"))["durations"] == [0, 1, 2] == config.durations
    got = P.Parakeet.load(JA, device="cpu", cache_dir=tmp_path / "hub", offline=True)
    assert got._unspaced and got._shortest == 0 and got.model.decoder.lstm is None
    assert torch.equal(got._net.layers[1].qkv[:6], own["layers.1.q_proj.weight"])
    assert got.tok.decode([6, 2, 3, 4, 5, 7]) == "今日です。"
    monkeypatch.setattr(P.M, "japanese_units", lambda text: ["今日", "です", "NH"])  # with fugashi or without
    t = got._transcript([(6, 1, 1, -0.1), (2, 2, 0, -0.1), (3, 2, 0, -0.1), (4, 2, 2, -0.1), (5, 5, 2, -0.1), (7, 7, 1, -0.1),
                         (8, 9, 1, -0.1), (9, 10, 1, -0.1)])
    assert got._small and t.text == "今日です。NH" and [w.text for w in t.words] == [" 今日", "です。", "NH"]
    assert [(round(w.start, 2), round(w.end, 2)) for w in t.words] == [(0.08, 0.32), (0.4, 0.56), (0.72, 0.88)]
    texts = got.transcribe_many([np.random.default_rng(k).standard_normal(16000 * k).astype(np.float32) * 0.1 for k in (1, 2)], 16000,
                                languages=[None] * 2, keywords=[], max_new_tokens=10)
    assert len(texts) == 2 and all(isinstance(x.text, str) for x in texts)
    clips = [np.random.default_rng(k).standard_normal(16000 * k).astype(np.float32) * 0.1 for k in (1, 2)]
    for (lp, n), tokens in zip(got.sureness(clips, 16000), got._read(clips, 16000), strict=True):
        kept = [t[3] for t in tokens if not P._special(got._pieces[t[0]])]
        assert n == len(kept) and lp == pytest.approx(sum(kept), abs=1e-4)


def test_an_archive_of_another_kind_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    with pytest.raises(ValueError, match="no model_config"):
        F._member({"weights.ckpt": b""}, "model_config.yaml")
    _nemo(torch, transformers, tmp_path / "x.nemo")
    PIECES.append("▁ახალი")
    try:
        with tarfile.open(tmp_path / "x.nemo", "r") as tar, tarfile.open(tmp_path / "y.nemo", "w") as out:
            for m in tar.getmembers():
                data = tar.extractfile(m).read()
                if m.name.endswith("tokenizer.vocab"):
                    data += "▁ახალი\t-9\n".encode()
                info = tarfile.TarInfo(m.name)
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
        with pytest.raises(ValueError, match="8 pieces and 8 outputs"):
            F.convert(tmp_path / "y.nemo", F.weights_path(tmp_path, KA))
    finally:
        PIECES.pop()
    assert not F.weights_path(tmp_path, KA).exists()


def test_an_archive_normalised_over_the_channels(tmp_path):
    """Kazakh's kind: durations, and layer norms where transformers has batch norms."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    torch.manual_seed(3)
    model = _nemo(torch, transformers, tmp_path / "x.nemo")
    with tarfile.open(tmp_path / "x.nemo") as tar:
        state = torch.load(io.BytesIO(tar.extractfile("./model_weights.ckpt").read()), weights_only=True)
        vocab = tar.extractfile(next(m for m in tar.getmembers() if m.name.endswith("tokenizer.vocab"))).read()
    state = {k: v for k, v in state.items() if "running_" not in k and "num_batches" not in k}
    for k in ("weight", "bias"):  # five durations
        head = state[f"joint.joint_net.2.{k}"]
        state[f"joint.joint_net.2.{k}"] = torch.cat([head, head.new_zeros(5, *head.shape[1:])])
    weights = io.BytesIO()
    torch.save(state, weights)
    cfg = CFG.replace("conv_kernel_size:", "conv_norm_type: layer_norm, conv_kernel_size:") + (
        "decoding: {model_type: tdt, durations: [0, 1, 2, 3, 4]}\n")
    with tarfile.open(tmp_path / "kk.nemo", "w") as tar:
        for name, data in (("./model_config.yaml", cfg.encode()), ("./model_weights.ckpt", weights.getvalue()),
                           ("./0a_tokenizer.vocab", vocab)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    repo = "nvidia/stt_kk_ru_fastconformer_hybrid_large"
    F.convert(tmp_path / "kk.nemo", F.weights_path(tmp_path, repo))
    got = P.Parakeet.load(repo, device="cpu", cache_dir=tmp_path / "hub", offline=True)
    assert got._durations.tolist() == [0, 1, 2, 3, 4] and got._shortest == 0
    norm = got.model.encoder.layers[0].conv.norm
    own = model.encoder.layers[0].conv.norm
    assert torch.equal(norm.weight, own.weight) and torch.equal(norm.bias, own.bias)
    x = torch.randn(2, len(norm.weight), 5)
    here = torch.nn.LayerNorm(len(norm.weight))
    here.weight, here.bias = norm.weight, norm.bias
    assert torch.equal(norm(x), here(x.transpose(1, 2)).transpose(1, 2))
    texts = got.transcribe_many([np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1], 16000,
                                languages=[None], keywords=[], max_new_tokens=10)
    assert len(texts) == 1 and isinstance(texts[0].text, str)
