"""Vendored from https://github.com/qiuqiangkong/piano_transcription_inference
(MIT, see LICENSE).

Taken at commit 566057930a8423aa31b91296e7002c513269446d (the code is that of
release 0.0.6 on PyPI):

    piano_transcription_inference/models.py      (in part)
    piano_transcription_inference/utilities.py   (in part)
    piano_transcription_inference/piano_vad.py   (in part)
    LICENSE

This is the inference code for Qiuqiang Kong, Bochen Li, Xuchen Song, Yuan
Wan and Yuxuan Wang, "High-resolution Piano Transcription with Pedals by
Regressing Onset and Offset Times" (https://arxiv.org/abs/2010.01815). pmidi
uses its sustain-pedal network (pedal_detector.py) and its note network
(refine_detector.py, with the weights of Edwards et al. 2024).

Changes from upstream, each marked with a "pmidi:" comment in models.py:

* Of models.py, the pedal network (`Regress_pedal_CRNN`) and the note
  network (`Regress_onset_offset_frame_velocity_CRNN`) are kept, with the
  `AcousticModelCRnn8Dropout` and `ConvBlock` they are made of and the
  initialisers they call. The combined `Note_pedal` model and the imports
  nothing here uses (os, sys, time, numpy, matplotlib,
  `move_data_to_device`) are removed.
* `torchlibrosa.stft.Spectrogram` and `LogmelFilterBank` are replaced by
  small classes of the same names in models.py, with the same parameters
  under the same names and the same arithmetic. Their values, the windowed
  Fourier basis and the mel filterbank that torchlibrosa computes with
  librosa, are in the checkpoint, and are loaded from there with the rest of
  the weights. So neither torchlibrosa nor librosa is needed.
  tests/test_pedal_model.py checks the values are what those libraries build.
* `AcousticModelCRnn8Dropout.forward` is split into `features` (convolutions,
  fc5, bn5: local in time) and `head` (GRU, output layer), with `forward`
  calling one after the other; and the first lines of
  `Regress_pedal_CRNN.forward` are also available as `logmel`. No arithmetic
  is changed: on the same input the output is identical to upstream's, bit
  for bit (checked against upstream running on torchlibrosa when this was
  vendored).
* The first lines of `Regress_onset_offset_frame_velocity_CRNN.forward`
  are also available as `logmel`, and its last lines (the two GRUs that
  combine the four acoustic networks' outputs) as `combine`, with `forward`
  calling them. No arithmetic is changed.
* Of utilities.py only `RegressionPostProcessor` is kept, which turns the
  note network's output into notes, without its pedal methods
  (`output_dict_to_detected_pedals`, `detected_pedals_to_events`; it then
  reports no pedal events) and with `config.begin_note` and
  `config.velocity_scale` written in as the numbers they are (21, 128). The
  rest (reading and writing audio and MIDI, which need librosa, audioread
  and mido) is removed.
* Of piano_vad.py only `note_detection_with_onset_offset_regress` is kept,
  unchanged.
* this file is new.

The rest of upstream (inference.py: loading audio, cutting it into
10-second excerpts) is not vendored; pmidi_server/pedal_detector.py and
refine_detector.py do the streaming equivalent. refine_detector.NoteTracker
runs the same post-processing as `RegressionPostProcessor` one frame at a
time; tests/test_refine_detector.py checks that they agree.

The weights are not vendored; scripts/fetch_pedal_model.sh and
scripts/fetch_refine_model.sh download them.
"""
