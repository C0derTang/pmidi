# Third-party notices

pmidi includes or depends on the work of others, listed here.

## Included in this repository

### online_amt

Real-time piano transcription by Dasaem Jeong and colleagues.

- Source: https://github.com/jdasam/online_amt, commit
  `ad12550909a1d86f699097d11885f427054a5ac2`
- Licence: MIT. Copyright (c) 2025 Dasaem Jeong. Full text in
  `server/pmidi_server/vendor/online_amt/LICENSE`.
- Files: `transcribe.py`, `autoregressive/models.py`, `autoregressive/mel.py`,
  `autoregressive/constants.py`, under `server/pmidi_server/vendor/online_amt/`.
  Our changes are listed in that folder's `__init__.py` and marked `pmidi:` in
  the code.
- The model is described in: Taegyun Kwon, Dasaem Jeong and Juhan Nam,
  "Polyphonic Piano Transcription Using Autoregressive Multi-State Note
  Model", ISMIR 2020 (https://arxiv.org/abs/2010.01104).

The online_amt source itself credits two earlier projects, parts of which it
carries:

- Onsets and Frames in PyTorch by Jong Wook Kim,
  https://github.com/jongwook/onsets-and-frames. MIT. Copyright 2019 Jong
  Wook Kim.
- torch-stft by Prem Seetharaman, https://github.com/pseeth/torch-stft.
  BSD 3-Clause. Copyright (c) 2017, Prem Seetharaman.

`autoregressive/mel.py` as vendored also contains small numpy
reimplementations of functions from librosa (ISC licence,
https://github.com/librosa/librosa) and SciPy (BSD 3-Clause,
https://scipy.org), written to give identical results.

### piano_transcription_inference

Piano transcription with pedals, by Qiuqiang Kong and colleagues at
ByteDance. pmidi uses its sustain-pedal network, and its note network for
the second-pass note detector (`refine_detector.py`).

- Source: https://github.com/qiuqiangkong/piano_transcription_inference,
  commit `566057930a8423aa31b91296e7002c513269446d` (the code of release 0.0.6
  on PyPI).
- Licence: MIT. Copyright (c) 2026 Qiuqiang Kong. Full text in
  `server/pmidi_server/vendor/piano_transcription_inference/LICENSE`.
- Files: parts of `models.py`, `utilities.py` (`RegressionPostProcessor`)
  and `piano_vad.py` (`note_detection_with_onset_offset_regress`), under
  `server/pmidi_server/vendor/piano_transcription_inference/`. Our changes
  are listed in that folder's `__init__.py` and marked `pmidi:` in the code.
- The model is described in: Qiuqiang Kong, Bochen Li, Xuchen Song, Yuan Wan
  and Yuxuan Wang, "High-resolution Piano Transcription with Pedals by
  Regressing Onset and Offset Times", 2020
  (https://arxiv.org/abs/2010.01815).

Upstream computes its spectrogram with torchlibrosa
(https://github.com/qiuqiangkong/torchlibrosa, MIT, Copyright (c) 2018-2021
Qiuqiang Kong), which is not included: `models.py` as vendored has two small
classes that stand in for torchlibrosa's `Spectrogram` and `LogmelFilterBank`,
keeping their parameter names so that the filters stored in the checkpoint
load into them.

## Downloaded, not included

### Model weights: `model-180000.pt`

- Fetched by `scripts/fetch_model.sh` from the online_amt repository (a Git
  LFS object there) into `server/models/`, which is git-ignored.
  SHA-256 `54ab4907b517dbfa2dbbee834db18d31d103ee25d690860595181162d235e3a0`.
- Trained by the online_amt authors on the MAESTRO dataset v2.0.0
  (https://magenta.tensorflow.org/datasets/maestro), according to their
  README. The repository that distributes the weights is MIT licensed and
  does not state separate terms for them. MAESTRO itself is published under
  CC BY-NC-SA 4.0; anyone planning commercial use should look into what that
  means for weights trained on it.

### Pedal model weights: `kong-note-pedal-crnn.pth`

- Fetched by `scripts/fetch_pedal_model.sh` from Zenodo,
  https://zenodo.org/records/4034264 (DOI 10.5281/zenodo.4034264; the file
  is `CRNN_note_F1=0.9677_pedal_F1=0.9186.pth` there), into `server/models/`,
  which is git-ignored. SHA-256
  `c3fa9730725bf4a762f1c14bc80cd5986eacda01b026f5a4a2525cd607876141`.
- Published by Qiuqiang Kong under Creative Commons Attribution 4.0
  International. It is the checkpoint of the paper cited above; pmidi loads
  the pedal network from it and ignores the note network.
- Trained by its authors on the MAESTRO dataset v2.0.0
  (https://magenta.tensorflow.org/datasets/maestro), according to the README
  of their training code (https://github.com/bytedance/piano_transcription).
  MAESTRO is published under CC BY-NC-SA 4.0. As with the note model above, anyone planning
  commercial use should look into what that means for weights trained on it.

### Refine model weights: `kong-edwards-note-crnn.pth`

- Fetched by `scripts/fetch_refine_model.sh` from Zenodo,
  https://zenodo.org/records/10610212 (DOI 10.5281/zenodo.10610212; the file
  is `high_resolution_MAESTRO_augmentations.pth` there), into
  `server/models/`, which is git-ignored. SHA-256
  `b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e`.
- Published by Drew Edwards and colleagues under Creative Commons
  Attribution 4.0 International. It is Kong et al.'s note network (no pedal
  network) retrained with EQ, noise and reverb augmentation, described in:
  Drew Edwards, Simon Dixon, Emmanouil Benetos, Akira Maezawa and Yuta
  Kusaka, "A Data-Driven Analysis of Robust Automatic Piano Transcription",
  IEEE Signal Processing Letters, 2024 (https://arxiv.org/abs/2402.01424).
- Trained on the MAESTRO dataset (CC BY-NC-SA 4.0), according to the
  record. As with the models above, anyone planning commercial use should
  look into what that means for weights trained on it.

### Hand tracking: MediaPipe Hand Landmarker

- The page uses `@mediapipe/tasks-vision` (Google, Apache License 2.0),
  installed by npm. `scripts/fetch_hand_model.sh` copies its WebAssembly
  files from `web/node_modules` into `web/public/mediapipe/wasm/` and
  downloads the model `hand_landmarker.task` (float16, version 1) from
  https://storage.googleapis.com/mediapipe-models/ into `web/public/models/`.
  Both folders are git-ignored; the script pins the model's SHA-256.
- The model is published by Google under the Apache License 2.0; see its
  model card at https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker.

### Evaluation clips (development only)

- `scripts/fetch_eval_data.sh` downloads excerpts of four performances from
  the PianoVAM dataset (KAIST; https://huggingface.co/datasets/PianoVAM/PianoVAM_v1)
  into `data/eval/`, which is git-ignored. PianoVAM is published under
  CC BY-NC 4.0: research and evaluation use only. Nothing from it is
  committed or redistributed here.

### Test assets (development only)

Used by `server/tools/make_fixtures.py` to render the piano audio the tests
run on. Neither the soundfont nor the rendered audio is committed.

- **YDP Grand Piano soundfont**, release 2016-08-04, from the FreePats
  project: https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html.
  Creative Commons Attribution 3.0. Built by roberto@zenvoid.org for FreePats
  from the Zenph Studios Yamaha Disklavier Pro Piano Multisamples for OLPC
  (recorded by Dr. Mikhail Krishtal and his team at Zenph Studios; part of
  the OLPC sound sample library donated to Dr. Richard Boulanger, cSounds.com,
  CC BY).
- **tinysoundfont** (Python package), https://pypi.org/project/tinysoundfont/.
  MIT. Copyright (C) 2024 Nathan Whitehead. It wraps **TinySoundFont**,
  https://github.com/schellingb/TinySoundFont, MIT, Copyright (C) 2017-2023
  Bernhard Schelling (based on SFZero, Copyright (C) 2012 Steve Folta).
