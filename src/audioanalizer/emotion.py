"""Trained emotion models (stage emotion): a speech emotion classifier on the voice, a text
emotion classifier on the words. Weights are read as safetensors; no code of a model's repo
is run: every load passes ``trust_remote_code=False``, so a config's ``auto_map`` is ignored and
the model is transformers' own class for its ``model_type`` (an unknown type is refused).

Voice: a wav2vec2-family encoder (wav2vec2, HuBERT, WavLM, through transformers' AutoModel)
and the classification head its checkpoint holds, read from the checkpoint itself:

- transformers' ``...ForSequenceClassification``: ``projector`` then ``classifier`` on the
  mean of the encoder's frames (the projector is linear, so the mean of the projected frames
  is the projection of the mean frame: the same logits);
- the "speech classification" head of the wav2vec2 emotion notebooks (``classifier.dense``,
  tanh, ``classifier.out_proj``) on the mean of the frames, which transformers' own class
  would not load (it would start that head from random weights);
- our own models (``emotion_head.json`` of format ``audioanalizer-emotion-head-1`` beside the
  encoder: fine-tuned, ops/msi/tests/opt/emo_finetune.py, or a head on a frozen encoder,
  emo_heads.py): a learned softmax mix of all the encoder's hidden states (wav2vec2 family,
  w2v-BERT, or Whisper's encoder run on the clip's own length; a frozen encoder's head first
  standardises each, ``layer_mu`` / ``layer_sd``) as the frames, then LayerNorm, a linear layer,
  GELU and the output layer
  (``head.safetensors``) on their mean; and optionally a second head (``head_spk.safetensors``,
  emotion_head.json's ``speaker_norm``) on the mean minus a centre for the speaker (their own mean
  pulled toward the recording's, pipeline.stages.emotion.voice_probabilities), so a speaker's
  voice (pitch, timbre, how they always sound) is taken out of the emotion. ``speaker_norm``'s
  ``heads`` (a list, instead of ``head``) names several such heads on the same vector: their
  mean log-probability is the model's (emo-voice-v2: one trained on the acted sets, one also on
  conversation), weighted by ``head_weights`` (one positive number per head) when it is given
  (emo-voice-v3: v2's two heads and the newer ones, which weigh more). ``speaker_norm``'s ``fine_heads`` and ``fine_labels`` name further heads of the
  same shape on the same centred vector with finer labels (the stage's fifteen, trained on an
  audio language model's labels): ``fine_probabilities``, the mean of their log-probabilities,
  which the stage reads only to split each family among its finer labels.

A stretch's probabilities are the softmax of the head on the mean of the stretch's frames:
a piece of speech gets the model's own output on it, and a word's window, a mean over some
of the piece's frames, costs a matrix product, not a forward.

Text: transformers' AutoModelForSequenceClassification; a sigmoid per label when its config's
``problem_type`` is ``multi_label_classification``, else a softmax.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# Loading only (see language_id._LOAD_ERRORS): torch or transformers missing, weights not
# cached or partial, a corrupt checkpoint, a head this module does not know.
LOAD_ERRORS = (ImportError, OSError, RuntimeError, ValueError, KeyError)

_PROJECTOR_HEAD = ("projector.weight", "projector.bias", "classifier.weight", "classifier.bias")
_DENSE_HEAD = ("classifier.dense.weight", "classifier.dense.bias",
               "classifier.out_proj.weight", "classifier.out_proj.bias")
_MIX_HEAD = ("mix", "norm.weight", "norm.bias", "fc.weight", "fc.bias", "out.weight", "out.bias")
# optional beside it: each hidden state's mean and spread, (layers, hidden), taken off before the mix
_LAYER_STD = ("layer_mu", "layer_sd")
# a second head beside a layer-mix one: on the pooled vector minus the speaker's mean pooled vector (standardised)
_SPK_HEAD = ("mu", "sd", "norm.weight", "norm.bias", "fc.weight", "fc.bias", "out.weight", "out.bias")
MIX_FORMAT = "audioanalizer-emotion-head-1"
ENSEMBLE_FILE = "emotion_ensemble.json"
ENSEMBLE_FORMAT = "audioanalizer-emotion-ensemble-1"
# per language, the top probability at which the model's labels on human-labelled test clips were 95 % (85 %) right,
# with the cross-fitted coverage and precision (ops/msi/tests/opt/emo_thresholds.py); in a local model folder
THRESHOLDS_FILE = "selective_thresholds.json"
THRESHOLDS_FORMAT = "audioanalizer-emotion-thresholds-1"


def selective_thresholds(folder: str) -> dict | None:
    """A local model folder's ``selective_thresholds.json`` (its ``targets``, ``languages`` and
    ``tier_a_not_measurable``); None when it has none or the model is not a local folder."""
    p = Path(folder) / THRESHOLDS_FILE
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("format") != THRESHOLDS_FORMAT:
        raise ValueError(f"{folder}: {THRESHOLDS_FILE} of format {d.get('format')!r}, not {THRESHOLDS_FORMAT}")
    if not isinstance(d.get("languages"), dict) or not d.get("targets"):
        raise ValueError(f"{folder}: {THRESHOLDS_FILE} lacks languages or targets")
    return d


def _file(repo: str, name: str, cache_dir: Path, offline: bool) -> Path | None:
    """`name` of a local model folder or of a cached HF repo; None when the repo has none."""
    local = Path(repo)
    if local.is_dir():
        p = local / name
        return p if p.is_file() else None
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, name, cache_dir=str(cache_dir), local_files_only=offline))
    except Exception:  # noqa: BLE001 - not in the repo or not cached: the caller decides
        return None


def _labels(config) -> list[str]:
    id2label = config.id2label
    return [str(id2label[i] if i in id2label else id2label[str(i)]) for i in range(len(id2label))]


def _dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _spk_prefix(n: int) -> str:
    """The head dict's prefix of speaker head n: spk. for the first, spk2., spk3. ... after it."""
    return "spk." if n == 0 else f"spk{n + 1}."


def _fine_prefix(n: int) -> str:
    """The head dict's prefix of fine head n: fine. for the first, fine2., fine3. ... after it."""
    return "fine." if n == 0 else f"fine{n + 1}."


class VoiceEmotion:
    """Speech emotion classifier: clips of speech in, the encoder's frames out; any stretch of
    a clip's frames in, softmax probabilities over ``labels`` out."""

    def __init__(self, extractor, encoder, head: dict, labels: list[str], device: str) -> None:
        self.extractor = extractor
        self.encoder = encoder
        self.head = head  # tensor name -> float32 tensor on `device`
        self.labels = labels
        self.fine_labels: list[str] = []  # the fine heads' labels (fine_probabilities), none without them
        self.selective: dict | None = None  # selective_thresholds.json (selective_thresholds), None without it
        self.device = device
        self.dense = "classifier.dense.weight" in head
        self.layer_mix = "mix" in head
        self.whisper = getattr(getattr(encoder, "config", None), "model_type", "") == "whisper"
        # Whisper's input: the clip's own length (as fine-tuned), or padded to 30 s and the clip's
        # frames kept (a head trained on the frozen encoder as Whisper itself was run)
        self.whisper_padded = False

    @property
    def dtype_name(self) -> str:
        return _dtype_name(self.encoder.dtype)

    @property
    def speaker_norm(self) -> bool:
        """Whether the model has a head for speaker-centred vectors (``probabilities(pooled, centre)``)."""
        return "spk.mu" in self.head

    @property
    def speaker_min_sec(self) -> float:
        """The speech a recording needs before anyone's voice is read against a centre (the model's own figure)."""
        return float(self.head.get("spk.min_sec", 10.0))

    @property
    def speaker_shrink_sec(self) -> float:
        """How far a speaker's centre is pulled toward the recording's: their own mean voice
        weighs their seconds of speech, the recording's mean this many (the model's own figure)."""
        return float(self.head.get("spk.shrink_sec", 10.0))

    @property
    def hidden_size(self) -> int:
        """The size of a frame (what `frames` gives and `probabilities` takes)."""
        h = self.head
        if self.layer_mix:
            return int(h["norm.weight"].shape[0])
        return int((h["classifier.dense.weight"] if self.dense else h["projector.weight"]).shape[1])

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> VoiceEmotion | VoiceEnsemble:
        """A model folder or cached repo; a local folder with ``emotion_ensemble.json`` is an ensemble."""
        if (Path(repo) / ENSEMBLE_FILE).is_file():
            return VoiceEnsemble.load(repo, device=device, cache_dir=cache_dir, offline=offline)
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoFeatureExtractor, AutoModel

        from audioanalizer.pipeline.stages import stt_models as M

        kw = {**M._pretrained_kwargs(cache_dir, offline), "trust_remote_code": False}
        config = AutoConfig.from_pretrained(repo, **kw)
        weights = _file(repo, "model.safetensors", cache_dir, offline)
        if weights is None:
            raise OSError(f"{repo}: no model.safetensors (only safetensors weights are read)")
        meta_file = _file(repo, "emotion_head.json", cache_dir, offline)
        meta: dict = {}
        fine_labels: list[str] = []
        if meta_file is not None:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("format") != MIX_FORMAT:
                raise ValueError(f"{repo}: emotion_head.json of format {meta.get('format')!r}, not {MIX_FORMAT}")
            head_file = _file(repo, "head.safetensors", cache_dir, offline)
            if head_file is None:
                raise OSError(f"{repo}: emotion_head.json without head.safetensors")
            with safe_open(str(head_file), framework="pt") as f:
                if not set(_MIX_HEAD) <= set(f.keys()):
                    raise ValueError(f"{repo}: head.safetensors lacks {sorted(set(_MIX_HEAD) - set(f.keys()))}")
                head = {k: f.get_tensor(k).float().to(device) for k in _MIX_HEAD}
                # a head on a frozen encoder standardises each hidden state before the mix
                if set(_LAYER_STD) <= set(f.keys()):
                    head.update({k: f.get_tensor(k).float().to(device) for k in _LAYER_STD})
            labels = [str(x) for x in meta["labels"]]
            if head["out.weight"].shape[0] != len(labels):
                raise ValueError(f"{repo}: {head['out.weight'].shape[0]} outputs for {len(labels)} labels")
            norm = meta.get("speaker_norm") or {}
            # one speaker head ("head"), or several ("heads") whose log-probabilities are averaged
            names = [str(x) for x in (norm.get("heads") or ([norm["head"]] if norm.get("head") else []))]
            found = 0
            for n, name in enumerate(names):
                spk_file = _file(repo, name, cache_dir, offline)
                if spk_file is None:
                    if n == 0:
                        break  # none: the model has no speaker-normalised head
                    raise OSError(f"{repo}: speaker_norm's {name} is missing")
                pre = _spk_prefix(n)
                with safe_open(str(spk_file), framework="pt") as f:
                    if not set(_SPK_HEAD) <= set(f.keys()):
                        raise ValueError(f"{repo}: {spk_file.name} lacks {sorted(set(_SPK_HEAD) - set(f.keys()))}")
                    head.update({pre + k: f.get_tensor(k).float().to(device) for k in _SPK_HEAD})
                found += 1
            if found:
                head["spk.count"] = found
                hw = norm.get("head_weights")
                if hw is not None:
                    hw = [float(x) for x in hw]
                    if len(hw) != found or not all(x > 0 for x in hw):
                        raise ValueError(f"{repo}: speaker_norm's head_weights must be {found} positive numbers, "
                                         f"one per head, not {hw}")
                    head["spk.weights"] = hw
                head["spk.min_sec"] = float(norm.get("min_sec", 10.0))
                head["spk.shrink_sec"] = float(norm.get("shrink_sec", 10.0))
            # fine heads: the same shape on the same centred vector, over fine_labels
            fine_names = [str(x) for x in (norm.get("fine_heads") or [])]
            if fine_names:
                fine_labels = [str(x) for x in (norm.get("fine_labels") or [])]
                if not found or not fine_labels:
                    raise ValueError(f"{repo}: speaker_norm's fine_heads need a speaker head and fine_labels")
                for n, name in enumerate(fine_names):
                    fine_file = _file(repo, name, cache_dir, offline)
                    if fine_file is None:
                        raise OSError(f"{repo}: speaker_norm's {name} is missing")
                    pre = _fine_prefix(n)
                    with safe_open(str(fine_file), framework="pt") as f:
                        if not set(_SPK_HEAD) <= set(f.keys()):
                            raise ValueError(f"{repo}: {fine_file.name} lacks {sorted(set(_SPK_HEAD) - set(f.keys()))}")
                        head.update({pre + k: f.get_tensor(k).float().to(device) for k in _SPK_HEAD})
                    if head[pre + "out.weight"].shape[0] != len(fine_labels):
                        raise ValueError(f"{repo}: {name} has {head[pre + 'out.weight'].shape[0]} outputs "
                                         f"for {len(fine_labels)} fine labels")
                head["fine.count"] = len(fine_names)
        else:
            with safe_open(str(weights), framework="pt") as f:
                names = set(f.keys())
                wanted = next((h for h in (_PROJECTOR_HEAD, _DENSE_HEAD) if set(h) <= names), None)
                if wanted is None:
                    raise ValueError(f"{repo}: no classification head this module knows "
                                     "(projector + classifier, or classifier.dense + out_proj)")
                head = {k: f.get_tensor(k).float().to(device) for k in wanted}
            labels = _labels(config)
        extractor = AutoFeatureExtractor.from_pretrained(repo, **kw)
        dtype = torch.float16 if device == "cuda" else torch.float32
        if config.model_type == "whisper":
            if "mix" not in head:
                raise ValueError(f"{repo}: a Whisper encoder needs a layer-mix head (emotion_head.json)")
            from transformers.models.whisper.modeling_whisper import WhisperEncoder

            encoder = M._from_pretrained(WhisperEncoder, repo, device, dtype=dtype, **kw)
        else:
            encoder = M._from_pretrained(AutoModel, repo, device, dtype=dtype, **kw)
        voice = cls(extractor, encoder.eval(), head, labels, device)
        voice.whisper_padded = voice.whisper and meta.get("whisper_input") == "padded"
        voice.fine_labels = fine_labels
        voice.selective = selective_thresholds(repo)
        return voice

    def _hidden_states(self, clip: np.ndarray, sample_rate: int):
        if self.whisper and self.whisper_padded:
            feats = self.extractor(clip, sampling_rate=sample_rate, return_tensors="pt")
            hs = self.encoder(feats["input_features"].to(self.device, self.encoder.dtype),
                              output_hidden_states=True).hidden_states
            keep = min(hs[0].shape[1], max(1, math.ceil(len(clip) / sample_rate * 50)))  # 50 frames a second
            return [h[:, :keep] for h in hs]
        feats = self.extractor(clip, sampling_rate=sample_rate, return_tensors="pt",
                               **({"padding": "longest"} if self.whisper else {}))
        if self.whisper:
            return whisper_states(self.encoder, feats["input_features"].to(self.device, self.encoder.dtype))
        name = "input_values" if "input_values" in feats else "input_features"
        kw = {name: feats[name].to(self.device, self.encoder.dtype)}
        if "attention_mask" in feats:  # w2v-BERT's extractor pads to an even count and masks the pad
            kw["attention_mask"] = feats["attention_mask"].to(self.device)
        return self.encoder(**kw, output_hidden_states=True).hidden_states

    def frames(self, clip: np.ndarray, sample_rate: int):
        """The encoder's frames for one clip, (frames, hidden) float32 on the device: its last
        hidden states, or for a layer-mix head the head's mix of all of them."""
        import torch

        with torch.inference_mode():
            if not self.layer_mix:
                feats = self.extractor(clip, sampling_rate=sample_rate, return_tensors="pt")
                x = feats["input_values"].to(self.device, self.encoder.dtype)
                return self.encoder(input_values=x).last_hidden_state[0].float()
            hs = self._hidden_states(clip, sample_rate)
            return self._mixed(hs, 0, hs[0].shape[1])

    def _mixed(self, hs, row: int, n: int):
        """The head's mix of the hidden states `hs` (each (batch, frames, hidden)): batch row
        `row`, its first `n` frames, each layer standardised first when the head says so."""
        import torch

        w = torch.softmax(self.head["mix"], 0)
        if len(hs) != len(w):
            raise ValueError(f"the head mixes {len(w)} layers, the encoder has {len(hs)}")
        out = torch.zeros((n, hs[0].shape[-1]), dtype=torch.float32, device=hs[0].device)
        std = "layer_mu" in self.head
        for i, (wi, h) in enumerate(zip(w, hs, strict=True)):
            x = h[row, :n].float()
            if std:
                x = (x - self.head["layer_mu"][i]) / self.head["layer_sd"][i]
            out += wi * x
        return out

    def _batch_kind(self) -> str | None:
        """How several clips can go through the encoder at once with the frames each would get
        alone: "padded" (Whisper padded to 30 s: every clip on its own 30 s), "masked" (w2v-BERT:
        its attention mask covers the pad and its convolutions look only back), "same_length"
        (Whisper at the clip's length: only clips of the same length); None: one at a time."""
        if not self.layer_mix:
            return None
        if self.whisper:
            return "padded" if self.whisper_padded else "same_length"
        if getattr(getattr(self.encoder, "config", None), "model_type", "") == "wav2vec2-bert":
            return "masked"
        return None

    def frames_many(self, clips: Sequence[np.ndarray], sample_rate: int, batch_sec: float = 60.0) -> list:
        """frames() of each clip, in batches where the encoder allows it (`_batch_kind`): clips
        sorted by length, a batch up to `batch_sec` of padded audio ("masked"; a padded Whisper
        clip counts 30 s / 2, so 4 of them for 60 s)."""
        import torch

        kind = self._batch_kind()
        if kind is None or len(clips) < 2:
            return [self.frames(c, sample_rate) for c in clips]
        budget = batch_sec * sample_rate
        groups: list[list[int]] = []
        for i in sorted(range(len(clips)), key=lambda j: len(clips[j])):
            g = groups[-1] if groups else None
            n = len(clips[i])
            if g is None or (
                (kind == "same_length" and n != len(clips[g[0]]))
                or (kind == "padded" and (len(g) + 1) * 15 * sample_rate > budget)
                or (kind == "masked" and (len(g) + 1) * n > budget)
            ):
                groups.append([i])
            else:
                g.append(i)
        out: list = [None] * len(clips)
        with torch.inference_mode():
            for g in groups:
                if len(g) == 1:
                    out[g[0]] = self.frames(clips[g[0]], sample_rate)
                    continue
                batch = [clips[i] for i in g]
                if kind == "padded":
                    feats = self.extractor(batch, sampling_rate=sample_rate, return_tensors="pt")
                    hs = self.encoder(feats["input_features"].to(self.device, self.encoder.dtype),
                                      output_hidden_states=True).hidden_states
                    keep = [min(hs[0].shape[1], max(1, math.ceil(len(clips[i]) / sample_rate * 50))) for i in g]
                elif kind == "same_length":
                    feats = self.extractor(batch, sampling_rate=sample_rate, return_tensors="pt", padding="longest")
                    hs = whisper_states(self.encoder, feats["input_features"].to(self.device, self.encoder.dtype))
                    keep = [hs[0].shape[1]] * len(g)
                else:
                    # each clip's features and mask as it gets them alone (padded to an even count,
                    # the pad masked, a frame frames() keeps), then padded to the longest and masked
                    one = [self.extractor(c, sampling_rate=sample_rate, return_tensors="pt") for c in batch]
                    keep = [int(f["input_features"].shape[1]) for f in one]
                    x = torch.zeros((len(g), max(keep), one[0]["input_features"].shape[2]))
                    mask = torch.zeros((len(g), max(keep)), dtype=torch.long)
                    for r, f in enumerate(one):
                        x[r, :keep[r]] = f["input_features"][0]
                        mask[r, :keep[r]] = f["attention_mask"][0] if "attention_mask" in f else 1
                    hs = self.encoder(input_features=x.to(self.device, self.encoder.dtype),
                                      attention_mask=mask.to(self.device), output_hidden_states=True).hidden_states
                for r, i in enumerate(g):
                    out[i] = self._mixed(hs, r, keep[r])
        return out

    def probabilities(self, pooled, centre=None) -> np.ndarray:
        """(n, hidden) mean frames -> (n, labels) softmax probabilities; with `centre` (a
        speaker's mean pooled vector, (1, hidden)) the speaker-normalised head on pooled - centre."""
        import torch
        import torch.nn.functional as F

        h = self.head
        with torch.inference_mode():
            if centre is not None:
                if not self.speaker_norm:
                    raise ValueError("this model has no speaker-normalised head")
                k = int(h.get("spk.count", 1))
                # several heads: the mean of their log-probabilities, weighted by head_weights if given
                w = h.get("spk.weights") or [1.0] * k
                logits = sum(w[n] * self._centred_logp(_spk_prefix(n), pooled, centre) for n in range(k)) / sum(w)
            elif self.layer_mix:
                x = F.layer_norm(pooled, (pooled.shape[-1],), h["norm.weight"], h["norm.bias"])
                x = F.gelu(F.linear(x, h["fc.weight"], h["fc.bias"]))
                logits = F.linear(x, h["out.weight"], h["out.bias"])
            elif self.dense:
                x = torch.tanh(F.linear(pooled, h["classifier.dense.weight"], h["classifier.dense.bias"]))
                logits = F.linear(x, h["classifier.out_proj.weight"], h["classifier.out_proj.bias"])
            else:
                x = F.linear(pooled, h["projector.weight"], h["projector.bias"])
                logits = F.linear(x, h["classifier.weight"], h["classifier.bias"])
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def _centred_logp(self, pre: str, pooled, centre):
        """Log-softmax of the head under prefix `pre` on the standardised pooled - centre."""
        import torch.nn.functional as F

        h = self.head
        x = (pooled - centre - h[pre + "mu"]) / h[pre + "sd"]
        x = F.layer_norm(x, (x.shape[-1],), h[pre + "norm.weight"], h[pre + "norm.bias"])
        x = F.gelu(F.linear(x, h[pre + "fc.weight"], h[pre + "fc.bias"]))
        return F.log_softmax(F.linear(x, h[pre + "out.weight"], h[pre + "out.bias"]), dim=-1)

    def fine_probabilities(self, pooled, centre) -> np.ndarray | None:
        """(n, hidden) mean frames and a speaker's centre (1, hidden) -> (n, fine_labels) softmax
        of the fine heads' mean log-probability; None when the model has no fine heads or there
        is no centre (they were trained on centred vectors only)."""
        import torch

        k = int(self.head.get("fine.count", 0))
        if not k or centre is None:
            return None
        with torch.inference_mode():
            lp = sum(self._centred_logp(_fine_prefix(n), pooled, centre) for n in range(k)) / k
            return torch.softmax(lp, dim=-1).cpu().numpy()


class VoiceEnsemble:
    """Several voice models heard together, as one (``emotion_ensemble.json`` in a folder: its
    ``members``, each a voice model folder inside it, with a ``weight``). Every member hears the
    clip; their frames, brought to the count of the member with the fewest (each frame the
    member's nearest), go side by side; a stretch's probabilities are the softmax of the members'
    weighted mean log-probabilities on their own parts of the pooled vector. The labels must be
    the same, in the same order."""

    def __init__(self, members: Sequence[VoiceEmotion], weights: Sequence[float]) -> None:
        if not members or len(weights) != len(members):
            raise ValueError("an ensemble needs one weight per member, and a member")
        if any(m.labels != members[0].labels for m in members):
            raise ValueError("the ensemble's members have different labels")
        self.members = list(members)
        self.weights = [float(w) for w in weights]
        self.labels = members[0].labels
        # fine heads only when every member has them, over the same fine labels
        fl = [m.fine_labels for m in members]
        self.fine_labels = list(fl[0]) if fl[0] and all(f == fl[0] for f in fl) else []
        self.device = members[0].device
        self.dims = [m.hidden_size for m in members]
        # the ensemble's own (its folder's) selective_thresholds.json: thresholds of the members' fused output
        self.selective: dict | None = None

    @property
    def dtype_name(self) -> str:
        return self.members[0].dtype_name

    @property
    def hidden_size(self) -> int:
        return sum(self.dims)

    @property
    def speaker_norm(self) -> bool:
        return all(m.speaker_norm for m in self.members)

    @property
    def speaker_min_sec(self) -> float:
        return max(m.speaker_min_sec for m in self.members)

    @property
    def speaker_shrink_sec(self) -> float:
        return max(m.speaker_shrink_sec for m in self.members)

    @classmethod
    def load(cls, folder: str, *, device: str, cache_dir: Path, offline: bool) -> VoiceEnsemble:
        meta = json.loads((Path(folder) / ENSEMBLE_FILE).read_text(encoding="utf-8"))
        if meta.get("format") != ENSEMBLE_FORMAT:
            raise ValueError(f"{folder}: {ENSEMBLE_FILE} of format {meta.get('format')!r}, not {ENSEMBLE_FORMAT}")
        members, weights = [], []
        for m in meta["members"]:
            sub = Path(folder) / str(m["model"])
            if not sub.is_dir() or sub.resolve().parent != Path(folder).resolve():
                raise ValueError(f"{folder}: member {m['model']!r} is not a folder inside the ensemble")
            if (sub / ENSEMBLE_FILE).is_file():
                raise ValueError(f"{folder}: member {m['model']!r} is an ensemble itself")
            member = VoiceEmotion.load(str(sub), device=device, cache_dir=cache_dir, offline=offline)
            assert isinstance(member, VoiceEmotion)
            members.append(member)
            weights.append(float(m.get("weight", 1.0)))
        ens = cls(members, weights)
        ens.selective = selective_thresholds(folder)
        return ens

    def frames(self, clip: np.ndarray, sample_rate: int):
        return self._joined([m.frames(clip, sample_rate) for m in self.members])

    def frames_many(self, clips: Sequence[np.ndarray], sample_rate: int, batch_sec: float = 60.0) -> list:
        per = [m.frames_many(clips, sample_rate, batch_sec) for m in self.members]
        return [self._joined([p[i] for p in per]) for i in range(len(clips))]

    @staticmethod
    def _joined(fs: list):
        """The members' frames of one clip side by side, each brought to the fewest frames."""
        import torch

        n = min(f.shape[0] for f in fs)
        out = []
        for f in fs:
            if f.shape[0] != n:
                idx = ((torch.arange(n, device=f.device) + 0.5) * (f.shape[0] / n)).long().clamp_(max=f.shape[0] - 1)
                f = f[idx]
            out.append(f)
        return torch.cat(out, dim=1)

    def probabilities(self, pooled, centre=None) -> np.ndarray:
        import torch

        parts = torch.split(pooled, self.dims, dim=-1)
        cparts = torch.split(centre, self.dims, dim=-1) if centre is not None else [None] * len(self.members)
        logp = sum(w * np.log(np.maximum(m.probabilities(p, c), 1e-12))
                   for w, m, p, c in zip(self.weights, self.members, parts, cparts, strict=True)) / sum(self.weights)
        e = np.exp(logp - logp.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def fine_probabilities(self, pooled, centre) -> np.ndarray | None:
        """The members' fine heads mixed as `probabilities` mixes theirs; None without them or a centre."""
        import torch

        if not self.fine_labels or centre is None:
            return None
        parts = torch.split(pooled, self.dims, dim=-1)
        cparts = torch.split(centre, self.dims, dim=-1)
        ps = [m.fine_probabilities(p, c) for m, p, c in zip(self.members, parts, cparts, strict=True)]
        logp = sum(w * np.log(np.maximum(p, 1e-12)) for w, p in zip(self.weights, ps, strict=True)) / sum(self.weights)
        e = np.exp(logp - logp.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)


def whisper_states(encoder, feats) -> list:
    """Whisper's encoder on log-mel features of a clip's own length (up to 30 s; its position
    embeddings cut to the input rather than the input padded to 30 s, as the fine-tuning ran it):
    the hidden states transformers' output_hidden_states gives (the embeddings, each layer's
    output, the last through the final LayerNorm)."""
    import torch.nn.functional as F

    x = F.gelu(encoder.conv1(feats))
    x = F.gelu(encoder.conv2(x)).permute(0, 2, 1)
    x = x + encoder.embed_positions.weight[:x.shape[1]].to(x.dtype)
    hs = [x]
    for layer in encoder.layers:
        out = layer(x, None)
        x = out[0] if isinstance(out, tuple) else out
        hs.append(x)
    hs[-1] = encoder.layer_norm(x)
    return hs


def frame_ranges(n_frames: int, start: float, end: float,
                 windows: Sequence[tuple[float, float]]) -> list[tuple[int, int]]:
    """The frames [i0, i1) of a clip of [start, end] (`n_frames` even frames) that each window
    covers, at least one frame each."""
    span = max(end - start, 1e-9)
    out = []
    for a, b in windows:
        i0 = min(n_frames - 1, max(0, math.floor((a - start) / span * n_frames)))
        i1 = max(i0 + 1, min(n_frames, math.ceil((b - start) / span * n_frames)))
        out.append((i0, i1))
    return out


def pooled_windows(frames, ranges: Sequence[tuple[int, int]]):
    """(len(ranges), hidden): the mean of `frames` over each range."""
    import torch

    w = torch.zeros((len(ranges), frames.shape[0]), dtype=frames.dtype, device=frames.device)
    for r, (i0, i1) in enumerate(ranges):
        w[r, i0:i1] = 1.0 / (i1 - i0)
    return w @ frames


class TextEmotion:
    """Text emotion classifier: texts in, one probability per label out."""

    def __init__(self, tokenizer, model, device: str, thresholds: dict[str, float] | None = None) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.labels = _labels(model.config)
        self.multi_label = getattr(model.config, "problem_type", None) == "multi_label_classification"
        self.thresholds = thresholds

    @property
    def dtype_name(self) -> str:
        return _dtype_name(self.model.dtype)

    @classmethod
    def load(cls, repo: str, *, device: str, cache_dir: Path, offline: bool) -> TextEmotion:
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        from audioanalizer.pipeline.stages import stt_models as M

        kw = {**M._pretrained_kwargs(cache_dir, offline), "trust_remote_code": False}
        AutoConfig.from_pretrained(repo, **kw)  # an unknown model_type raises here
        if _file(repo, "model.safetensors", cache_dir, offline) is None:
            raise OSError(f"{repo}: no model.safetensors (only safetensors weights are read)")
        tokenizer = AutoTokenizer.from_pretrained(repo, **kw)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = M._from_pretrained(AutoModelForSequenceClassification, repo, device, dtype=dtype, **kw)
        thresholds = None
        p = _file(repo, "thresholds.json", cache_dir, offline)
        if p is not None:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                thresholds = {str(k): float(v) for k, v in raw.items()}
            except (ValueError, TypeError, AttributeError):
                thresholds = None
        return cls(tokenizer, model.eval(), device, thresholds)

    def probabilities(self, texts: Sequence[str], *, batch_size: int = 64,
                      max_tokens: int = 256) -> np.ndarray:
        """(len(texts), labels), in the order given; batches of similar length."""
        import torch

        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                 max_length=max_tokens, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = self.model(**enc).logits.float()
            probs = torch.sigmoid(logits) if self.multi_label else torch.softmax(logits, dim=-1)
            out[idx] = probs.cpu().numpy()
        return out
