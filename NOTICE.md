# Notices

Attributions for third-party work used by AudioAnalizer. The license policy and the full
inventory are in `LICENSES.md`.

## Model weights

**pyannote/speaker-diarization-community-1** — speaker diarization pipeline
(segmentation, embedding and PLDA models) by pyannoteAI (Hervé Bredin and
contributors), <https://huggingface.co/pyannote/speaker-diarization-community-1>,
licensed under the Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used unmodified; the weights are
downloaded by the user from the gated repository and are not redistributed here.

**BUT-FIT/DiCoW_v3_3** — DiCoW, diarization-conditioned Whisper (large-v3-turbo) for
target-speaker speech recognition, by Brno University of Technology, Speech@FIT (Alexander
Polok and co-authors), <https://huggingface.co/BUT-FIT/DiCoW_v3_3>, licensed under the
Creative Commons Attribution 4.0 International License (CC-BY-4.0),
<https://creativecommons.org/licenses/by/4.0/>. Used by default for English conversation
(`stt.target_speaker`); used unmodified, loaded as a plain Whisper model plus its FDDT weights, downloaded
by the user and not redistributed here.

**MIT/ast-finetuned-audioset-10-10-0.4593** — Audio Spectrogram Transformer fine-tuned
on AudioSet, by Yuan Gong, Yu-An Chung and James Glass (MIT Computer Science and
Artificial Intelligence Laboratory), <https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593>,
<https://github.com/YuanGongND/ast>, licensed under the BSD 3-Clause License. Used
unmodified for the audio events (`audio_events`); downloaded by the user and not
redistributed here.

**jrgillick/laughter-detection** — the `resnet_with_augmentation` laughter detector by
Jon Gillick, Wesley Deng, Kimiko Ryokai and David Bamman ("Robust Laughter Detection in
Noisy Environments", Interspeech 2021), <https://github.com/jrgillick/laughter-detection>,
Copyright (c) 2018 jrgillick, licensed under the MIT License; its weights were trained on
the Switchboard corpus. `src/audioanalizer/laughter.py` re-implements its network
(`ResNetBigger`), feature extraction and smoothing for inference; the checkpoint is
downloaded by the user from a pinned commit, converted to safetensors unchanged, and not
redistributed here.

The other weights (IBM Granite Speech 5.0 2B, Qwen3-ASR 1.7B, Qwen3 forced aligner 0.6B,
OpenAI Whisper large-v3, SpeechBrain VoxLingua107 ECAPA, Laya multilingual: Apache-2.0;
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

## Data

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
