# Notices

Attributions for third-party work used by AudioAnalizer. The license policy and the full
inventory are in `LICENSES.md`.

## Model weights

**pyannote/speaker-diarization-community-1** — speaker diarization pipeline
(segmentation, embedding and PLDA models) by pyannoteAI (Hervé Bredin and
contributors), <https://huggingface.co/pyannote/speaker-diarization-community-1>,
licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used unmodified (`src/audioanalizer/community.py`
or pyannote.audio runs them); the weights are downloaded by the user from the gated repository and
are not redistributed here. Changed in `configs/finetuned.yaml` (from 2026-12-02): its speaker-embedding
network is replaced by `finetuned/spk-ft1/embedding.bin`, the same network fine-tuned by this project
(`ops/msi/tests/opt/spk_train.py`) on the AMI Meeting Corpus's training meetings and the acted emotion sets
credited below, and the VBx clustering's Fb is 0.6 instead of 0.8; the segmentation and PLDA models are
unchanged. The fine-tuned weights stay on the machine that made them and are not redistributed here.

**BUT-FIT/Pandemonium** — long-form target-speaker speech recognition with cross-speaker
interactions, by Brno University of Technology, Speech@FIT,
<https://huggingface.co/BUT-FIT/Pandemonium>, fine-tuned from NVIDIA's parakeet-tdt-0.6b-v3 (below),
licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used by default for English conversation
(`stt.target_speaker`). `scripts/download_models.py` downloads the checkpoint for the user, stores
its weights unmodified in another file format (safetensors) together with the pieces of
parakeet-tdt-0.6b-v3's tokenizer; not redistributed here.

**BUT-FIT/DiCoW_v3_3** — DiCoW, diarization-conditioned Whisper (large-v3-turbo) for
target-speaker speech recognition, by Brno University of Technology, Speech@FIT (Alexander
Polok and co-authors), <https://huggingface.co/BUT-FIT/DiCoW_v3_3>, licensed under the
Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used when `stt.target_speaker.backend` is
`dicow`; used unmodified, loaded as a plain Whisper model plus its FDDT weights, downloaded
by the user and not redistributed here.

**moondream/parakeet-ultra** — Parakeet Ultra speech recognition by Moondream,
<https://huggingface.co/moondream/parakeet-ultra>, post-trained from
**nvidia/parakeet-tdt-0.6b-v3** by NVIDIA,
<https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>; both licensed under the Creative
Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used unmodified (`stt.parakeet_model`),
loaded with transformers; downloaded by the user and not redistributed here.

**KlangAI/pianissimo-da** and **KlangAI/pianissimo-sv** — Danish and Swedish speech recognition by
Klang (Klang AI AB), <https://huggingface.co/KlangAI/pianissimo-da>,
<https://huggingface.co/KlangAI/pianissimo-sv>, fine-tuned from **nvidia/parakeet-tdt-0.6b-v3** by
NVIDIA (above); licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. For Danish and Swedish files:
`scripts/download_models.py` stores the weights of their NeMo archives unmodified in another
file format (safetensors). Downloaded by the user and not redistributed here.

**ahdrage/norwegian-parakeet** — Norwegian (Bokmål) speech recognition by ahdrage,
<https://huggingface.co/ahdrage/norwegian-parakeet>, fine-tuned from **moondream/parakeet-ultra** by
Moondream and **nvidia/parakeet-tdt-0.6b-v3** by NVIDIA (above); licensed under the Creative Commons
Attribution 4.0 International License (CC-BY-4.0), <https://creativecommons.org/licenses/by/4.0/>. Its
card names as training data the Norwegian Parliamentary Speech Corpus, NST, NB Samtale and Stortinget's
recordings (Språkbanken, the National Library of Norway; CC0 and NLOD 2.0), NorGovPCC (NLOD 2.0), Tuva
(Max Manus AS, CC-BY-4.0) and FLEURS (Google, CC-BY-4.0). Used unmodified, for Norwegian files; loaded
with transformers; downloaded by the user and not redistributed here.

**nvidia/canary-1b-v2** — Canary 1B v2 speech recognition by NVIDIA,
<https://huggingface.co/nvidia/canary-1b-v2>, licensed under the Creative Commons Attribution 4.0
International License (CC-BY-4.0), <https://creativecommons.org/licenses/by/4.0/>. It
(`stt.second_readers`) is loaded with transformers; `scripts/download_models.py` stores its weights
rounded to bfloat16 for the user. Downloaded by the user and not redistributed here.

**nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0**, **nvidia/stt_be_fastconformer_hybrid_large_pc**,
**nvidia/stt_hy_fastconformer_hybrid_large_pc**, **nvidia/stt_ka_fastconformer_hybrid_large_pc**,
**nvidia/stt_kk_ru_fastconformer_hybrid_large** and **nvidia/stt_uz_fastconformer_hybrid_large_pc** —
the Arabic, Belarusian, Armenian, Georgian, Kazakh (and Russian) and Uzbek FastConformer Hybrid Large
speech recognition models by NVIDIA, each at `https://huggingface.co/` and its name; licensed under the
Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. `scripts/download_models.py` stores their transducer's
weights unmodified in another file format (safetensors, with their vocabulary and settings as JSON).
Downloaded by the user and not redistributed here.

**nectec/Pathumma-parakeet-rnnt-th-0.6b** — Thai speech recognition by the National Electronics and Computer
Technology Center (NECTEC), <https://huggingface.co/nectec/Pathumma-parakeet-rnnt-th-0.6b>, licensed under
the Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. `scripts/download_models.py` stores its transducer's weights
unmodified in another file format (safetensors, with its vocabulary and settings as JSON). Downloaded by the
user and not redistributed here.

**AI4Bharat's IndicConformer** — `indicconformer_stt_multi_hybrid_rnnt_600m`, speech recognition of 22
languages of India by AI4Bharat, <https://github.com/AI4Bharat/IndicConformerASR>, Copyright (c) 2024
AI4Bhārat, MIT License. `scripts/download_models.py` stores the transducer's weights of the archive
published there in another file format, the encoder's rounded to bfloat16; the output names it after its
page on Hugging Face, <https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual>. Downloaded by the user and not redistributed here.

**hf-audio/omniasr-ctc-1b-v2** — speech recognition of 1,600 languages by Meta's Omnilingual ASR team
(<https://github.com/facebookresearch/omnilingual-asr>), the CTC model of 1 billion parameters, version 2, in
safetensors by Hugging Face's audio team, <https://huggingface.co/hf-audio/omniasr-ctc-1b-v2>, licensed under
the Apache License, Version 2.0. `scripts/download_models.py` stores its weights rounded to float16 with the
characters of its tokenizer. Downloaded by the user and not redistributed here.

**Horizon-Labs/punctuation-restoration-base** — punctuation of 88 languages by Horizon Labs,
<https://huggingface.co/Horizon-Labs/punctuation-restoration-base>, Copyright 2026 Horizon Labs, licensed
under the Apache License, Version 2.0: a fine-tune of **jhu-clsp/mmBERT-base**, Copyright (c) the mmBERT
authors (Johns Hopkins University CLSP), MIT License, whose notice its own NOTICE carries. Used unmodified
(`stt.marks_model`), without the code published beside it; downloaded by the user and not redistributed
here.

**MIT/ast-finetuned-audioset-10-10-0.4593** — Audio Spectrogram Transformer fine-tuned
on AudioSet, by Yuan Gong, Yu-An Chung and James Glass (MIT Computer Science and
Artificial Intelligence Laboratory), <https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593>,
<https://github.com/YuanGongND/ast>, licensed under the BSD 3-Clause License. Used
unmodified for the audio events (`audio_events`); downloaded by the user and not
redistributed here.

**Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual** — speech emotion recognition (7 classes) by the Aniemore
project, <https://huggingface.co/Aniemore/wav2vec2-xlsr-53-emotion-v1-crosslingual>, licensed under the Apache
License, Version 2.0: a fine-tune of Aniemore/wav2vec2-xlsr-53-russian-emotion-recognition, itself made from
**facebook/wav2vec2-large-xlsr-53** (wav2vec 2.0 XLSR-53 by Meta AI, Apache License, Version 2.0). Used
unmodified (`emotion.voice_model`): the encoder through transformers' own Wav2Vec2Model, the classification head
read from the same safetensors, none of its repo's code; downloaded by the user and not redistributed here.

**Horizon-Labs/multilingual-emotions-base** — the 28 GoEmotions emotions in 36 languages by Horizon Labs,
<https://huggingface.co/Horizon-Labs/multilingual-emotions-base>, Copyright 2026 Horizon Labs, licensed under the
Apache License, Version 2.0: a fine-tune of **jhu-clsp/mmBERT-base**, Copyright (c) the mmBERT authors (Johns
Hopkins University CLSP), MIT License, whose notice its own NOTICE carries; trained on GoEmotions (Google,
Apache-2.0) and its translations (Horizon-Labs/go-emotions-multilingual). Used unmodified (`emotion.text_model`)
with its `thresholds.json`, without the code published beside it; downloaded by the user and not redistributed
here.

**Emotion models made here** (`emo-voice-v1`, `emo-voice-v2`, `emo-text-v1`; LICENSES.md, "Fine-tuned here"). The voice models
hold **openai/whisper-large-v3** (Apache License, Version 2.0) and **facebook/w2v-bert-2.0** (w2v-BERT 2.0 by Meta
AI, MIT License) encoders unchanged, as float16 copies, with heads this project trained. The text model is
**Horizon-Labs/multilingual-emotions-base** (above; Apache License, Version 2.0) with all its weights changed by
further training; its `SOURCE.txt` says how. They were trained on these sets, credited to their creators as listed
at each address (CC-BY-4.0 unless said otherwise; no changes to the data other than resampling to 16 kHz mono and
mapping their labels to Ekman's six emotions and neutral):
- BERSt, Rosie Lab, <https://huggingface.co/datasets/Rosie-Lab/BERSt>
- emoUERJ, <https://zenodo.org/records/5427549>
- Hi, KIA, <https://zenodo.org/records/7091465>
- SUBESCO (SUST Bangla Emotional Speech Corpus), <https://zenodo.org/records/4526477>
- MESD (Mexican Emotional Speech Database), Mendeley Data cy34mh68j9 v5, <https://data.mendeley.com/datasets/cy34mh68j9/5>
- Emozionalmente, <https://zenodo.org/records/12616095>
- Oréau, <https://zenodo.org/records/4405783>
- Universal Joy, <https://github.com/sotlampr/universal-joy>
- CSEMOTIONS, ATH-MaaS, <https://huggingface.co/datasets/ATH-MaaS/CSEMOTIONS> (Apache License, Version 2.0)
- Thorsten emotional, Thorsten Müller, <https://zenodo.org/records/5525023> (CC0-1.0); EmoDB, the Berlin Database of
  Emotional Speech, <https://github.com/audeering/emodb> (CC0-1.0)
- GoEmotions, Google Research, <https://github.com/google-research/google-research/tree/master/goemotions>;
  GoEmotions-Korean, <https://github.com/monologg/GoEmotions-Korean>; Horizon-Labs/go-emotions-multilingual,
  <https://huggingface.co/datasets/Horizon-Labs/go-emotions-multilingual> (Apache License, Version 2.0 each)
- KOTE (Korean Online That-gul Emotions), <https://github.com/searle-j/KOTE> (MIT License)
- `emo-voice-v2` only: the AMI Meeting Corpus, the AMI Consortium (University of Edinburgh and partners),
  <https://groups.inf.ed.ac.uk/ami/corpus/>: the Mix-Headset audio of 58 training meetings, cut into utterances by
  its manual segments and words, labelled by `emo-text-v1` on the manual transcript (no labels of the corpus's own)

None of the data is redistributed here.

**`emo-voice-v8b`** (the voice emotion model in use from 2026-12-01) adds speaker heads that were also trained on
Basis Global Emotions. Developed using Basis Global Emotions, published by Basis:
<https://huggingface.co/datasets/basis-ai/basis-global-emotions>, revision 57f26ff90a6240e54df94a2fabaf0f744df02575.
Used under the Basis Data License (free for commercial use; no resale or redistribution): the recordings and anything
made from them (clips, features) stay on the training machine and are not redistributed here.

**jrgillick/laughter-detection** — the `resnet_with_augmentation` laughter detector by
Jon Gillick, Wesley Deng, Kimiko Ryokai and David Bamman ("Robust Laughter Detection in
Noisy Environments", Interspeech 2021), <https://github.com/jrgillick/laughter-detection>,
Copyright (c) 2018 jrgillick, licensed under the MIT License; its weights were trained on
the Switchboard corpus. `src/audioanalizer/laughter.py` re-implements its network
(`ResNetBigger`), feature extraction and smoothing for inference; the checkpoint is
downloaded by the user from a pinned commit, converted to safetensors unchanged, and not
redistributed here.

**turkish-sa-asr/bitig-large-v1.0** — Bitig Large 1.0, Copyright 2026 Cagan Oflazoglu, licensed under
the Apache License, Version 2.0: a fine-tune of openai/whisper-large-v3 (Apache-2.0) on Turkish speech
(ISSAI Turkish Speech Corpus, Voice of America Türkçe, Common Voice 17 and 27, FLEURS). Its NOTICE says
that Common Voice 27 came from the Mozilla Data Collective, whose terms ask that what such models write
be disclosed as machine-generated; every transcript here is one, and the output names the model
(`analysis.pipeline`). Used unmodified for Turkish files, downloaded by the user.

**ivrit-ai/whisper-large-v3** — a fine-tune of openai/whisper-large-v3 on Hebrew speech by ivrit.ai,
<https://huggingface.co/ivrit-ai/whisper-large-v3>, licensed under the Apache License, Version 2.0. Used
unmodified for files in Hebrew, downloaded by the user and not redistributed here.

The other weights (IBM Granite Speech 5.0 2B and Granite Speech 5.0 470M TurboCTC, Qwen3-ASR
1.7B, Qwen3 forced aligner 0.6B, OpenAI Whisper large-v3, Third Intelligence's
Haas-ja, Reson8's Rumble-2-Flash, SpeechBrain VoxLingua107 ECAPA, Laya multilingual: Apache-2.0;
CommonAccent ECAPA by Juan Zuluaga-Gomez and Silero VAD: MIT) are likewise downloaded by
the user and used unmodified. Their licenses travel with the downloaded files.

## Code adapted into this project

**SpeechBrain** v1.1.2, <https://github.com/speechbrain/speechbrain>, Copyright the
SpeechBrain authors, licensed under the Apache License, Version 2.0 (full text:
`licenses/Apache-2.0.txt`). Upstream ships no NOTICE file. `src/audioanalizer/ecapa.py`
ports, for inference only:

- `processing/features.py`: STFT, spectral_magnitude, Filterbank, InputNormalization
  (sentence mode), make_padding_mask
- `lobes/features.py`: Fbank
- `nnet/CNN.py`: Conv1d ("same" reflect padding), get_padding_elem
- `nnet/normalization.py` BatchNorm1d, `nnet/linear.py` Linear, `nnet/activations.py`
  Softmax, `nnet/containers.py` Sequential (forward only)
- `lobes/models/ECAPA_TDNN.py`: TDNNBlock, Res2NetBlock, SEBlock,
  AttentiveStatisticsPooling, SERes2NetBlock, ECAPA_TDNN, Classifier
- `lobes/models/Xvector.py`: Classifier
- `dataio/dataio.py`: length_to_mask; `dataio/encoder.py`: CategoricalEncoder (label
  file format and decoding)
- `inference/classifiers.py`: EncoderClassifier.encode_batch / classify_batch

The changes are listed in the file's header: training-only paths removed, no dependency
on the speechbrain package, the hyperparameter file read as data and never executed,
strict checkpoint loading.

**DiCoW** (BUTSpeechFIT/DiCoW, <https://github.com/BUTSpeechFIT/DiCoW>), Copyright the
Brno University of Technology Speech@FIT authors, licensed under the Apache License, Version
2.0 (full text: `licenses/Apache-2.0.txt`). `src/audioanalizer/pipeline/stages/speaker_stt.py`
re-implements, for inference only, the STNO mask of its `pipeline.py` (silence / target /
non-target / overlap from a diarization) and the diagonal FDDT transform of its model code
(`FDDT.py`, `layers.py`: per-class affine maps mixed by the mask, before the positional
embedding and before every encoder layer). The model's own code is not used or shipped.

**Pandemonium** (BUTSpeechFIT/Pandemonium, <https://github.com/BUTSpeechFIT/Pandemonium>),
Copyright the Brno University of Technology Speech@FIT authors, and **NVIDIA NeMo**
(<https://github.com/NVIDIA/NeMo>), Copyright NVIDIA CORPORATION, both licensed under the Apache
License, Version 2.0 (full text: `licenses/Apache-2.0.txt`).
`src/audioanalizer/pipeline/stages/pandemonium.py` re-implements, for inference only,
Pandemonium's encoder (STNO conditioning, cross-speaker attention, mask refinement, attention
sinks, CTC decoding) and NeMo's FastConformer layers with local relative-position attention and
its log-mel features. Neither project's code is used or shipped.

**Haas-ASR** (third-intelligence, <https://github.com/third-intelligence/Haas-ASR>), licensed under
the Apache License, Version 2.0 (full text: `licenses/Apache-2.0.txt`), and **flash-linear-attention**
(<https://github.com/fla-org/flash-linear-attention>), MIT License.
`src/audioanalizer/pipeline/stages/kda.py` re-implements, for inference only, the prediction network of
Haas-ja (two layers of Kimi Delta Attention). Neither project's code is used or shipped.

**pyannote.audio** 4.0 and **pyannote.core** (<https://github.com/pyannote>), Copyright (c) 2014-2025
CNRS, 2022- Hervé Bredin, 2025- pyannoteAI, MIT License (`licenses/MIT-pyannote.audio.txt`,
`licenses/MIT-pyannote.core.txt`). `src/audioanalizer/community.py` re-implements, for inference only,
the SpeakerDiarization pipeline of speaker-diarization-community-1 (its segmentation and embedding
networks, the sliding windows, the number of speakers, VBxClustering, the turns), and
`src/audioanalizer/pipeline/stages/diarization.py` some of its steps over whole arrays. With it, for the
same pipeline:

- **WeSpeaker** (<https://github.com/wenet-e2e/wespeaker>), Copyright (c) 2021 Shuai Wang, Apache License,
  Version 2.0 (full text: `licenses/Apache-2.0.txt`): the ResNet34 of the speaker embeddings.
- **VBx** (<https://github.com/BUTSpeechFIT/VBx>), by Brno University of Technology, Speech@FIT (the
  file pyannote.audio carries names L. Burget and P. Pálka), Apache License, Version 2.0: the variational
  Bayes clustering and the PLDA transform.
- **asteroid-filterbanks** (<https://github.com/asteroid-team/asteroid-filterbanks>), Copyright (c) 2019
  Pariente Manuel, MIT License (`licenses/MIT-asteroid-filterbanks.txt`): the parametric sinc filters.
- **torchaudio** (<https://github.com/pytorch/audio>), Copyright (c) 2017 Facebook Inc. (Soumith
  Chintala), BSD 2-Clause License (`licenses/BSD-2-Clause-torchaudio.txt`): Kaldi's log-mel filterbank.

The changes: inference only, without the packages themselves; batches and arrays in place of loops; half
precision where `diarization` says so.

## Data

**indic-numtowords** 1.1.0 (<https://github.com/AI4Bharat/indic-numtowords>), Copyright (c) 2022
AI4Bhārat, MIT License (`licenses/MIT-indic-numtowords.txt`): the numbers' words of thirteen languages of
India in `src/audioanalizer/text/indic_numbers.json`, with spellings and endings added there. None of its
code is used.

**PyThaiNLP word list** (`pythainlp/corpus/words_th.txt`, v5.4.0),
<https://github.com/PyThaiNLP/pythainlp>, by the PyThaiNLP project, dedicated to the
public domain under CC0-1.0. No attribution is required; credited with thanks. The Thai
segmenter that reads it (`src/audioanalizer/text/thai.py`) is written for this project
and contains no PyThaiNLP code.

## Libraries

The Python dependencies keep their own license files in their installed distributions.
Of note:

- **miniaudio** by David Reid (public domain or MIT-0), including dr_mp3, dr_wav and
  dr_flac (David Reid) and stb_vorbis (Sean Barrett, public domain or MIT); Python
  bindings **pyminiaudio** by Irmen de Jong (MIT).
- **PyTorch** wheels contain vendor runtimes (NVIDIA CUDA / cuDNN, Intel OpenMP) under
  their vendors' redistribution terms; they are used as distributed.
