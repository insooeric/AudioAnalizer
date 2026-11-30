"""audioanalizer._qwen_cu: Qwen3-ASR's audio encoder handed its attention windows made on the CPU (2026-11-21).
Needs torch and transformers' Qwen3-ASR module (the MSI); skipped elsewhere."""

from __future__ import annotations

import types
import warnings

import pytest

from audioanalizer import _qwen_cu as Q


@pytest.fixture
def MQ(monkeypatch):
    pytest.importorskip("torch")
    mq = pytest.importorskip("transformers.models.qwen3_asr.modeling_qwen3_asr")
    # whatever install does to the class is undone after the test
    monkeypatch.setattr(mq.Qwen3ASRModel, "get_audio_features", mq.Qwen3ASRModel.get_audio_features)
    monkeypatch.setattr(Q, "_installed", None)
    monkeypatch.setattr(Q, "enabled", True)
    monkeypatch.setattr(Q, "packed", True)
    monkeypatch.setattr(Q, "_CU", {})
    monkeypatch.delenv(Q.ENV, raising=False)
    return mq


def _encoder(mq):
    import torch
    from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig

    torch.manual_seed(0)
    cfg = Qwen3ASREncoderConfig(num_mel_bins=16, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=32,
                                d_model=16, downsample_hidden_size=4, n_window=50, n_window_infer=200,
                                output_dim=16)
    return mq.Qwen3ASREncoder(cfg).eval()


def _inputs():
    import torch

    torch.manual_seed(1)
    feats = torch.randn(2, 16, 300)
    mask = torch.zeros(2, 300, dtype=torch.long)
    mask[0, :300] = 1
    mask[1, :170] = 1
    return feats, mask


def test_the_encoder_given_cpu_windows_gives_the_same_numbers(MQ):
    import torch

    enc = _encoder(MQ)
    feats, mask = _inputs()
    cu = Q.cpu_cu_seqlens(enc, mask)
    assert cu.device.type == "cpu" and cu.dtype == torch.int32
    with torch.inference_mode():
        own = enc(feats, mask).last_hidden_state
        given = enc(feats, mask, cu_seqlens=cu).last_hidden_state
    assert torch.equal(own, given)
    if torch.cuda.is_available():  # on the card: the same numbers, and fewer host syncs
        enc = enc.cuda()
        f, m = feats.cuda(), mask.cuda()

        def run(**kw):
            with torch.inference_mode(), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                torch.cuda.set_sync_debug_mode("warn")
                try:
                    out = enc(f, m, **kw).last_hidden_state
                finally:
                    torch.cuda.set_sync_debug_mode("default")
            return out.cpu(), sum("synchroniz" in str(w.message) for w in seen)

        own, syncs_own = run()
        given, syncs_given = run(cu_seqlens=cu)
        assert torch.equal(own, given)
        assert syncs_given < syncs_own


def test_clips_padded_together_are_given_to_the_encoder_some_at_a_time(MQ, monkeypatch):
    import torch

    assert Q.parts([300, 170, 900], 100) == [(0, 3, 900)]
    monkeypatch.setattr(Q, "FRAMES", 600)
    assert Q.parts([300, 170, 900, 30], 100) == [(0, 2, 300), (2, 3, 900), (3, 4, 100)]
    assert Q.parts([0, 101], 100) == [(0, 2, 200)]
    monkeypatch.setattr(Q, "packed", False)
    Q.install()
    enc = _encoder(MQ)
    model = types.SimpleNamespace(audio_tower=enc, multi_modal_projector=lambda h: h * 2)
    feats, mask = _inputs()
    feats, mask = torch.cat([feats, feats.flip(-1)]), torch.cat([mask, mask])
    dev = mask.clone()
    Q.remember(types.SimpleNamespace(model=model), mask, dev)
    calls, forward = [], enc.forward
    enc.forward = lambda input_features, input_features_mask, **kw: calls.append(
        (tuple(input_features.shape), kw["cu_seqlens"].tolist())) or forward(input_features, input_features_mask, **kw)
    with torch.inference_mode():
        out = MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
        alone = [forward(feats[k:k + 1], mask[k:k + 1]).last_hidden_state for k in range(4)]
    assert [shape for shape, _ in calls] == [(2, 16, 300), (2, 16, 300)]  # 300 + 170 frames, twice
    assert calls[0][1] == calls[1][1] and calls[0][1][-1] == len(alone[0]) + len(alone[1])
    together = torch.cat(alone)
    assert out.last_hidden_state.shape == together.shape
    assert torch.allclose(out.last_hidden_state, together, atol=1e-5)
    assert torch.equal(out.pooler_output, out.last_hidden_state * 2)
    monkeypatch.setattr(Q, "FRAMES", 100)
    calls.clear()
    with torch.inference_mode():
        out = MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
    assert [shape for shape, _ in calls] == [(1, 16, 300), (1, 16, 200), (1, 16, 300), (1, 16, 200)]
    assert torch.allclose(out.last_hidden_state, together, atol=1e-5)


def test_the_encoders_modules_run_over_all_the_clips_give_its_numbers(MQ, monkeypatch):
    import torch

    if not Q.install():
        pytest.skip("another transformers file than the one _qwen_cu was read against")
    enc = _encoder(MQ)
    feats = torch.randn(4, 16, 900, generator=torch.manual_seed(2))
    mask = torch.zeros(4, 900, dtype=torch.long)
    for row, n in enumerate((900, 430, 30, 400)):  # windows of 400 frames: 2 + a rest, 1 + a rest, a rest, 1
        mask[row, :n] = 1
        feats[row, :, n:] = 0
    cu = Q.cpu_cu_seqlens(enc, mask)
    assert len({int(x) for x in cu.diff()}) > 2
    with torch.inference_mode():
        want = enc(feats, mask, cu_seqlens=cu).last_hidden_state
        assert torch.allclose(Q.encode(enc, feats, mask, cu), want, atol=1e-5)
        monkeypatch.setattr(Q, "FRAMES", 300)  # three chunks at a time through the convolutions
        assert torch.allclose(Q.encode(enc, feats, mask, cu), want, atol=1e-5)
        one = enc(feats[:1], mask[:1], cu_seqlens=Q.cpu_cu_seqlens(enc, mask[:1])).last_hidden_state
        assert torch.allclose(Q.encode(enc, feats[:1], mask[:1], Q.cpu_cu_seqlens(enc, mask[:1])), one, atol=1e-5)
        # through get_audio_features: the encoder's own forward is not run, its last norm (the CTC head's) once
        model = types.SimpleNamespace(audio_tower=enc, multi_modal_projector=lambda h: h * 2)
        dev = mask.clone()
        assert Q.remember(types.SimpleNamespace(model=model), mask, dev)
        heard, forward = [], enc.forward
        enc.ln_post.register_forward_hook(lambda _m, _a, out: heard.append(out))
        enc.forward = None
        out = MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
        assert torch.allclose(out.last_hidden_state, want, atol=1e-5) and len(heard) == 1
        assert torch.equal(out.pooler_output, out.last_hidden_state * 2)
        enc.forward = forward
        # asked for more than that, or under another attention, it runs
        ran = []
        monkeypatch.setattr(Q, "FRAMES", 10 ** 6)
        enc.forward = lambda *a, **kw: ran.append(1) or forward(*a, **kw)
        MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True, output_hidden_states=True)
        assert len(ran) == 1
        enc.config._attn_implementation = "eager"
        MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
        assert len(ran) == 2
    if torch.cuda.is_available():
        enc = _encoder(MQ).cuda().to(torch.bfloat16)
        f = feats.cuda().to(torch.bfloat16)
        with torch.inference_mode():
            want = enc(f, mask.cuda(), cu_seqlens=cu).last_hidden_state
            torch.cuda.set_sync_debug_mode("error")
            try:
                got = Q.encode(enc, f, mask, cu)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        assert torch.allclose(got.float(), want.float(), atol=0.05)


def _fake_model(mq, attn="sdpa"):
    """A stand-in Qwen3ASRModel for get_audio_features: its audio tower logs the kwargs it is given."""
    seen = []

    def tower(**kw):
        seen.append(kw)
        return types.SimpleNamespace(last_hidden_state="h")

    tower.config = types.SimpleNamespace(_attn_implementation=attn)
    tower.n_window, tower.n_window_infer = 50, 200
    model = types.SimpleNamespace(audio_tower=tower, multi_modal_projector=lambda h: h + "!")
    return model, seen


def test_get_audio_features_hands_on_the_windows_remembered_for_that_very_mask(MQ):
    import torch

    assert Q.install() is True
    assert getattr(MQ.Qwen3ASRModel.get_audio_features, "_aa_qwen_cu", False)
    model, seen = _fake_model(MQ)
    feats, mask = _inputs()
    dev = mask.clone()  # stands for the mask moved to the card
    assert Q.remember(types.SimpleNamespace(model=model), mask, dev)
    out = MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
    assert out.pooler_output == "h!"
    assert torch.equal(seen[-1]["cu_seqlens"], Q.cpu_cu_seqlens(model.audio_tower, mask))
    MQ.Qwen3ASRModel.get_audio_features(model, feats, dev.clone(), return_dict=True)  # equal values, another tensor
    assert "cu_seqlens" not in seen[-1]
    Q.enabled = False
    MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
    assert "cu_seqlens" not in seen[-1]


def test_nothing_is_handed_on_under_flash_attention(MQ):
    Q.install()
    model, seen = _fake_model(MQ, attn="flash_attention_2")
    feats, mask = _inputs()
    dev = mask.clone()
    Q.remember(types.SimpleNamespace(model=model), mask, dev)
    MQ.Qwen3ASRModel.get_audio_features(model, feats, dev, return_dict=True)
    assert "cu_seqlens" not in seen[-1]


def test_a_remembered_mask_is_forgotten_with_it(MQ):
    import gc

    Q.install()
    model, _ = _fake_model(MQ)
    _feats, mask = _inputs()
    dev = mask.clone()
    assert Q.remember(types.SimpleNamespace(model=model), mask, dev)
    assert len(Q._CU) == 1
    del dev
    gc.collect()
    assert Q._CU == {}


@pytest.mark.parametrize("case", ["float", "same", "shape", "dtype"])
def test_masks_it_cannot_vouch_for_are_not_remembered(MQ, case):
    import torch

    Q.install()
    model, _ = _fake_model(MQ)
    _feats, mask = _inputs()
    dev = {"float": mask.float(), "same": mask, "shape": mask[:, :200].clone(),
           "dtype": mask.to(torch.int32)}[case]
    cpu = mask.float() if case == "float" else mask
    assert not Q.remember(types.SimpleNamespace(model=model), cpu, dev)
    assert Q._CU == {}


def test_not_installed_for_another_file_or_when_switched_off(MQ, monkeypatch):
    before = MQ.Qwen3ASRModel.get_audio_features
    monkeypatch.setattr(Q, "KNOWN_FILES", frozenset())
    assert Q.install() is False
    assert MQ.Qwen3ASRModel.get_audio_features is before
    model, _ = _fake_model(MQ)
    _feats, mask = _inputs()
    assert not Q.remember(types.SimpleNamespace(model=model), mask, mask.clone())
    monkeypatch.setattr(Q, "_installed", None)
    monkeypatch.setattr(Q, "KNOWN_FILES", frozenset({"x"}) | Q.KNOWN_FILES)
    monkeypatch.setenv(Q.ENV, "0")
    assert Q.install() is False
    assert MQ.Qwen3ASRModel.get_audio_features is before


def test_install_wraps_once(MQ):
    if not Q.install():
        pytest.skip("another transformers file than the one _qwen_cu was read against")
    wrapped = MQ.Qwen3ASRModel.get_audio_features
    Q._installed = None  # the state reset (the fixture undoes it), the class still wrapped
    assert Q.install() is True
    assert MQ.Qwen3ASRModel.get_audio_features is wrapped


def test_install_without_transformers_changes_nothing(monkeypatch):
    import sys

    # the module may be imported already (by other tests): a None in sys.modules then stands for it missing
    monkeypatch.setattr(Q, "_installed", None)
    monkeypatch.delenv(Q.ENV, raising=False)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_asr.modeling_qwen3_asr", None)
    assert Q.install() is False
    assert not Q.remember(object(), object(), object())
