"""Models of one language each in Parakeet's form, as models of the STT router's ``parakeet``
backend (``stt.tiers``): Georgian, Uzbek, Armenian, Belarusian, Kazakh, Norwegian and the languages of
India, which Whisper reads slowly and badly or slowly, Japanese, Arabic and Thai, and Danish and Swedish,
which Parakeet itself reads badly; and those of module ``omniasr``, which is no transducer.

NVIDIA's stt_<language>_fastconformer_hybrid_large_pc (CC-BY-4.0; ar be hy ka uz) is Parakeet's encoder, smaller
(17 layers of 512, 80 mels, 115 M parameters), under an RNN transducer: a Parakeet whose only
duration is 0, whose blank moves on one frame. The transducer is read, not the CTC head beside it
(ka 17.15 against 19.89 %, uz 15.55 against 16.06: fc-read-b, 2026-11-24). Its encoder stays
float32: it multiplies its subsampled input (up to some 4,200) by the root of its width, which
float16 does not hold. They write numbers as words, which ``text.said_numbers`` turns into digits.
stt_kk_ru_fastconformer_hybrid_large, of Kazakh (and the Russian said in it), has Parakeet's
durations and writes small letters without marks; its convolutions are normalised over the channels
(``over_channels``), where transformers' are over the batch.

third-intelligence's Haas-ja-v1.0 (Apache-2.0) is a Parakeet TDT of Parakeet's own size whose
prediction network is not an LSTM but two layers of Kimi Delta Attention (module ``kda``),
published in bfloat16.

NECTEC's Pathumma-parakeet-rnnt-th-0.6b (CC-BY-4.0) is a transducer of Thai, its encoder Parakeet's size with
80 mels; it writes the spaces of Thai (between phrases), its words are the dictionary's
(``stt_models.word_units``) and most of its numbers are words, which ``text.thai_numbers`` turns into digits.

KlangAI's pianissimo-da and -sv (CC-BY-4.0) are parakeet-tdt-0.6b-v3 trained further on 70,000 and
50,000 hours of Danish and Swedish; ahdrage's norwegian-parakeet (CC-BY-4.0) is parakeet-ultra
trained further on Norwegian, which parakeet-tdt does not know, published in transformers' form
(``READY``).

AI4Bharat's IndicConformer 600M (MIT) is a transducer of 22 languages: an encoder of Parakeet's size
and an LSTM for all of them, 256 pieces and an output layer for each. A "model" here is one of its
languages, ``<repo>#<language>``: they share the archive and the folder. It writes words alone: no
marks, digits or Latin letters.

The others publish NeMo archives (a tar with a config, a vocabulary and a pickle); ``convert`` makes
the folder transformers' ``ParakeetForTDT`` loads (config.json, tokenizer.json, model.safetensors)
from one when it is downloaded: only tensors are unpickled, nothing of NeMo or of the model's own
code runs. A prediction network transformers does not have goes into a file of its own
(prediction.safetensors) beside an LSTM of zeros that nothing reads; of an archive of several
languages, the prediction network's float32 and every language's output layer go into another
(heads.safetensors), and each has its tokenizer.<language>.json."""

from __future__ import annotations

import io
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

from audioanalizer.pipeline.stages import kda
from audioanalizer.pipeline.stages import stt_models as M


@dataclass(frozen=True)
class Checkpoint:
    language: str
    revision: str
    nbytes: int
    sha256: str
    half: bool = False  # its encoder runs in the 16 bits the GPU's other models run in
    marks: bool = True  # it writes sentence marks (module ``marks`` writes them where not)
    license: str = "CC-BY-4.0"
    source: str = ""  # where the archive is; empty: in the repo, at the revision
    over_channels: bool = False  # a layer norm in its convolutions


INDIC_LANGUAGES = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "ta", "te", "ur")
INDIC = "ai4bharat/indic-conformer-600m-multilingual"
UNHEARD = "or"  # the one of them that neither language ID nor Whisper knows (``stt.Stt._hear_unheard``)
OMNI = "hf-audio/omniasr-ctc-1b-v2"  # module ``omniasr``
OMNI_LANGUAGES = ("am", "ha", "jv", "km", "lb", "ln", "lo", "mi", "mn", "my", "ps", "sd", "sn", "so", "tg", "yo")

MODELS = {
    "nvidia/stt_ka_fastconformer_hybrid_large_pc": Checkpoint(
        "ka", "bdfd7871e0574001e650e741d6201d40205db6bb", 459_304_960,
        "462fb9a0bafabc3cd1cb73c3c551ace290025bbef20eecb1a564607d22bc133a"),
    "nvidia/stt_uz_fastconformer_hybrid_large_pc": Checkpoint(
        "uz", "cd32f63d620a7b0cb461ed00ecfc45c852eb0bef", 459_212_800,
        "882f49511b1ab2b6f7f8b564372c1f121cf983733f0b16cf8d2815515c7213da"),
    "nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0": Checkpoint(
        "ar", "3e748b4d91935672f19fc4d6cba38fff9ef013c5", 424_164_993,
        "d5c50c74ec1860b5f68fce310a89bb9ec2034dfdd818374b2ab2f43f17856d86"),
    "nvidia/stt_hy_fastconformer_hybrid_large_pc": Checkpoint(
        "hy", "353b40909f02cf5b74a577294822d8c73fbb1ca1", 459_243_520,
        "30fac7407cbdff02f77564c11139dd861e933364850d8c60a27c2843d119fdf7"),
    "nvidia/stt_be_fastconformer_hybrid_large_pc": Checkpoint(
        "be", "e580d8364d340af7fc520d79523d06e2703d8a58", 459_274_240,
        "c258e18917b60aa30ec7ed0512b38352b65ffee03164d2479803289e6cbe4156"),
    "third-intelligence/Haas-ja-v1.0": Checkpoint(
        "ja", "660728d39019e5e065046154beca44ac9a66a540", 1_232_384_000,
        "c6ed38698300a371a86eadab4b56d5458f47623f7fc4a5f1e938b5adbe8458aa", half=True,
        license="Apache-2.0"),
    "KlangAI/pianissimo-da": Checkpoint(
        "da", "84b50304ce3c0eb4ca5e97c5ee1d6e6423c6e1a9", 2_509_322_240,
        "6f1e05f618f3495c76fe27b5191471f6cf407d72043e5c7e05b6654a90d9ebd4", half=True),
    "nectec/Pathumma-parakeet-rnnt-th-0.6b": Checkpoint(
        "th", "9df76812e43c5a633c71f3cd3d6802779ec41f49", 2_473_082_880,
        "aae47df52a900cc423ee947fb8d1d7a4c54a4b5c8b9076608a957a3e978d2323", half=True,
        source="https://huggingface.co/nectec/Pathumma-parakeet-rnnt-th-0.6b/resolve/"
               "9df76812e43c5a633c71f3cd3d6802779ec41f49/pathumma-parakeet-rnnt-th-0.6b.nemo"),
    "nvidia/stt_kk_ru_fastconformer_hybrid_large": Checkpoint(
        "kk", "210ec96475d6eea3a0adaeb95d8180c167aadae1", 459_192_320,
        "44268f50f8f1f1fbc11292694516e6e93c5bd660e5994652a6240d0dd653bec7", marks=False, over_channels=True),
    "KlangAI/pianissimo-sv": Checkpoint(
        "sv", "b087ed21fd3d0e8bf8aee4495b7352b03ce23c29", 2_509_322_240,
        "ca340b827dc9e18d2019341fa7b6dc163f00284d84066ce2cbfffcaa129920cd", half=True),
    # the archive of the GitHub README (AI4Bharat/IndicConformerASR); the repo's own files are gated
    **{f"{INDIC}#{lang}": Checkpoint(
        lang, "", 2_519_951_360,
        "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426", half=True, marks=False, license="MIT",
        source="https://objectstore.e2enetworks.net/indicconformer/models/"
               "indicconformer_stt_multi_hybrid_rnnt_600m.nemo") for lang in INDIC_LANGUAGES},
    **{f"{OMNI}#{lang}": Checkpoint(
        lang, "9e5b822cfca5bdbb03d8a0d42ff736189e15f5b2", 3_902_801_784,
        "0e01db42fe37ee6fc60b69652e0c92433ce94b79009a2bf98735f783f3bab897", half=True,
        marks=lang in ("km", "lo", "my"),  # written without spaces: no words for module ``marks``
        license="Apache-2.0",
        source=f"https://huggingface.co/{OMNI}/resolve/9e5b822cfca5bdbb03d8a0d42ff736189e15f5b2/model.safetensors")
       for lang in OMNI_LANGUAGES},
}
# in transformers' form as published: loaded as Parakeet's own models are
READY = {"ahdrage/norwegian-parakeet": "no"}

_OWN = "prediction."  # what is not transformers' to load
_NETWORK = "prediction.safetensors"
_HEADS = "heads.safetensors"

# NeMo's names -> transformers'
_RENAMED = [(re.compile(a), b) for a, b in (
    (r"^encoder\.pre_encode\.conv\.", "encoder.subsampling.layers."),
    (r"^encoder\.pre_encode\.out\.", "encoder.subsampling.linear."),
    (r"\.conv\.batch_norm\.", ".conv.norm."),
    (r"\.self_attn\.linear_([qkv])\.", r".self_attn.\1_proj."),
    (r"\.self_attn\.linear_out\.", ".self_attn.o_proj."),
    (r"\.self_attn\.linear_pos\.", ".self_attn.relative_k_proj."),
    (r"\.self_attn\.pos_bias_([uv])$", r".self_attn.bias_\1"),
    (r"^decoder\.prediction\.embed\.", "decoder.embedding."),
    (r"^decoder\.prediction\.dec_rnn\.lstm\.", "decoder.lstm."),
    (r"^decoder\.prediction\.dec_rnn\.", _OWN),
    (r"^joint\.enc\.", "encoder_projector."),
    (r"^joint\.pred\.", "decoder.decoder_projector."),
    (r"^joint\.joint_net\.2\.", "joint.head."),
)]


def language(repo: str) -> str | None:
    """The one language the model knows (None: not one of these)."""
    own = MODELS.get(repo)
    return own.language if own is not None else READY.get(repo)


def url(repo: str) -> str:
    own = MODELS[repo]
    return own.source or (f"https://huggingface.co/{repo}/resolve/{own.revision}/"
                          f"{repo.split('/')[-1]}.nemo")


def weights_path(models_dir: Path, repo: str) -> Path:
    """The weights ``convert`` wrote; config.json and tokenizer.json are beside them."""
    name = repo.split("/")[-1].split("#")[0]
    return models_dir / "fastconformer" / name / "model.safetensors"


def tokenizer_path(folder: Path, lang: str) -> Path:
    """The folder's tokenizer: the language's, of a model of several."""
    own = folder / f"tokenizer.{lang}.json"
    return own if own.is_file() else folder / "tokenizer.json"


def over_channels(model) -> None:
    """Makes the batch norms of the encoder's convolutions layer norms over the channels, with the
    weights they have."""
    torch = M._torch()

    class OverChannels(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.weight, self.bias = norm.weight, norm.bias

        def forward(self, x):  # (batch, channels, frames)
            return torch.nn.functional.layer_norm(
                x.transpose(1, 2), self.weight.shape, self.weight, self.bias).transpose(1, 2)

    for layer in model.encoder.layers:
        layer.conv.norm = OverChannels(layer.conv.norm)


def speak(folder: Path, model, lang: str) -> None:
    """Makes a model of several languages this one's: its output layer, and the prediction network
    in the 32 bits it was published in."""
    path = folder / _HEADS
    if not path.is_file():
        return
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        model.decoder.load_state_dict({
            k.removeprefix("decoder."): f.get_tensor(k)
            for k in f.keys() if k.startswith("decoder.")})  # noqa: SIM118
        model.joint.head.load_state_dict({k: f.get_tensor(f"{lang}.{k}") for k in ("weight", "bias")})


def network(folder: Path, model, device: str):
    """The folder's own prediction network, in float32 (None: the model's LSTM)."""
    path = folder / _NETWORK
    if not path.is_file():
        return None
    from safetensors.torch import load_file

    model.decoder.lstm = None
    return kda.Network({k: v.float().to(device) for k, v in load_file(str(path)).items()},
                       model.decoder.embedding, model.decoder.decoder_projector)


def convert(nemo: Path, dst: Path) -> None:
    """The NeMo archive as the folder of `dst` (``weights_path``), which is written last."""
    torch = M._torch()
    import yaml
    from safetensors.torch import save_file

    with tarfile.open(nemo) as tar:
        files = {m.name.removeprefix("./"): tar.extractfile(m).read()
                 for m in tar.getmembers() if m.isfile()}
    cfg = yaml.safe_load(_member(files, "model_config.yaml"))
    raw = torch.load(io.BytesIO(_member(files, "model_weights.ckpt")), map_location="cpu",
                     weights_only=True)
    state = {}
    for k, v in raw.items():
        if not k.startswith(("encoder.", "decoder.", "joint.")):
            continue  # the filterbank, the window and the CTC head
        for old, new in _RENAMED:
            k = old.sub(new, k)
        state[k] = v
    spoken = cfg["joint"].get("language_keys") or []  # an output layer for each
    vocabs = [_member(files, cfg["tokenizer"]["langs"][lang]["spe_tokenizer_vocab"].split(":")[-1])
              for lang in spoken] or [_member(files, "tokenizer.vocab")]
    each = [[line.split("\t")[0] for line in v.decode("utf-8").splitlines() if line] for v in vocabs]
    pieces, heads = each[0], _one_of(state, spoken, each) if spoken else {}
    outputs = state["joint.head.weight"].shape[0]
    durations = (cfg.get("decoding") or {}).get("durations") or []
    if outputs != len(pieces) + 1 + len(durations):
        raise ValueError(f"{nemo}: {len(pieces)} pieces and {outputs} outputs")
    if not durations:  # the score of the one duration, 0 wherever it is read
        for some, key in [(state, "joint.head")] + [(heads, lang) for lang in spoken]:
            for k in (f"{key}.weight", f"{key}.bias"):
                some[k] = torch.cat([some[k], some[k].new_zeros(1, *some[k].shape[1:])])
    if cfg["encoder"].get("conv_norm_type") == "layer_norm":  # what a batch norm has besides
        for k in [k for k in state if k.endswith(".conv.norm.weight")]:
            at, one = k.removesuffix("weight"), torch.ones_like(state[k])
            state |= {f"{at}running_mean": one * 0, f"{at}running_var": one,
                      f"{at}num_batches_tracked": torch.tensor(0)}
    own = {k.removeprefix(_OWN): state.pop(k) for k in list(state) if k.startswith(_OWN)}
    config = _config(cfg, len(pieces), durations or [0], layers=1 if own else None)
    if own:
        lstm = torch.nn.LSTM(config.decoder_hidden_size, config.decoder_hidden_size)
        state |= {f"decoder.lstm.{k}": torch.zeros_like(v) for k, v in lstm.state_dict().items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(dst.parent)
    for lang, some in zip(spoken or [""], each, strict=True):
        name = f"tokenizer.{lang}.json" if lang else "tokenizer.json"
        _tokenizer(some).save(str(dst.parent / name))
    for path, tensors in ((dst.with_name(_NETWORK), own), (dst.with_name(_HEADS), heads),
                          (dst, state)):
        if tensors:
            part = path.with_name(path.name + ".part")
            save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, str(part),
                      metadata={"format": "pt", "source": json.dumps(nemo.name)})
            part.replace(path)


def _one_of(state: dict, spoken: list[str], each: list[list[str]]) -> dict:
    """A model of several languages as the first of them, in place: its own pieces (a token goes
    into the prediction network by its number among its language's), its output layer, the encoder
    in 16 bits. What makes it another's (``speak``): the prediction network, an output layer for
    each."""
    torch = M._torch()
    if len({len(p) for p in each}) > 1:
        raise ValueError(f"vocabularies of {sorted({len(p) for p in each})} pieces")
    embedding = state["decoder.embedding.weight"]
    state["decoder.embedding.weight"] = torch.cat([embedding[: len(each[0])], embedding[-1:]])
    heads = {k: v.float() for k, v in state.items() if k.startswith("decoder.")}
    for lang in spoken:
        for k in ("weight", "bias"):
            heads[f"{lang}.{k}"] = state.pop(f"joint.head.{lang}.{k}").float()
    for k in ("weight", "bias"):
        state[f"joint.head.{k}"] = heads[f"{spoken[0]}.{k}"]
    for k in [k for k, v in state.items() if k.startswith("encoder") and v.is_floating_point()]:
        state[k] = state[k].to(torch.bfloat16)
    return heads


def _member(files: dict[str, bytes], end: str) -> bytes:
    """The archive's file of this name (NeMo puts a hash before it)."""
    for name, data in files.items():
        if name.endswith(end):
            return data
    raise ValueError(f"no {end} in the NeMo archive")


def _config(cfg: dict, pieces: int, durations: list[int], layers: int | None = None):
    from transformers import ParakeetEncoderConfig, ParakeetTDTConfig

    e, d, j = cfg["encoder"], cfg["decoder"], cfg["joint"]
    bias = e.get("use_bias", True)
    return ParakeetTDTConfig(
        vocab_size=pieces + 1, blank_token_id=pieces, pad_token_id=0, durations=durations,
        decoder_hidden_size=d["prednet"]["pred_hidden"],
        num_decoder_layers=layers or d["prednet"]["pred_rnn_layers"],
        hidden_act=j["jointnet"]["activation"], architectures=["ParakeetForTDT"],
        encoder_config=ParakeetEncoderConfig(
            hidden_size=e["d_model"], num_hidden_layers=e["n_layers"],
            num_attention_heads=e["n_heads"],
            intermediate_size=e["d_model"] * e["ff_expansion_factor"],
            conv_kernel_size=e["conv_kernel_size"], subsampling_factor=e["subsampling_factor"],
            subsampling_conv_channels=e["subsampling_conv_channels"], num_mel_bins=e["feat_in"],
            scale_input=e.get("xscaling", True), attention_bias=bias, convolution_bias=bias))


def _tokenizer(pieces: list[str]):
    from tokenizers import Tokenizer, decoders, models

    tokenizer = Tokenizer(models.Unigram([(p, -float(k)) for k, p in enumerate(pieces)], unk_id=0))
    tokenizer.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    if "<0x00>" in pieces:  # bytes of the characters the vocabulary has no piece for
        tokenizer.decoder = decoders.Sequence([decoders.ByteFallback(), tokenizer.decoder])
    return tokenizer
