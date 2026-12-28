"""Second-pass note detection: the Refiner of refine.py.

The model is the note network of Kong, Li, Song, Wan and Wang,
"High-resolution Piano Transcription with Pedals by Regressing Onset and
Offset Times" (2020), code vendored from piano_transcription_inference
(MIT), with the weights of Edwards, Dixon, Benetos, Maezawa and Kusaka, "A
Data-Driven Analysis of Robust Automatic Piano Transcription" (IEEE SPL
2024): the same network retrained on MAESTRO with EQ, noise and reverb
augmentation, https://zenodo.org/records/10610212 (CC BY 4.0). For every
10 ms frame of 16 kHz audio it gives, for each of the 88 keys, a regression
of how near an onset and an offset are, the probability that the key
sounds, and a velocity; Kong's post-processing turns those into notes with
onset and offset times finer than a frame.

It is an offline model: four acoustic networks (four pairs of convolutions,
then a two-layer bidirectional GRU each), then two more bidirectional GRUs
that combine their outputs. This module makes it follow a live stream, as
pedal_detector.py does the pedal network:

* `NoteStream` runs it over a sliding window of the most recent audio. The
  convolutions see only 8 frames either side of a frame, so their output is
  computed once per frame and kept (run from scratch every hop they would
  be most of the work); only the GRUs are run again over the whole window,
  every `hop_seconds`.
* The network's output for a frame is final once `lookahead_seconds` of
  later audio has been heard: the backward halves of the GRUs need to know
  what comes next. `NoteTracker` then runs Kong's post-processing
  (`RegressionPostProcessor` and `note_detection_with_onset_offset_regress`,
  vendored) over the final frames one at a time, which needs 40 ms more (an
  offset is a peak over 4 frames either side).
* `RefineDetector` owns the worker thread that does the above, turns frame
  times into blocks and hands out `RefinedSpan`s.

Timing. A note is placed in the block that holds its regressed onset time
(frame centre k is sample k * 160 of the stream). A span ends at the first
block that a note not yet found could still fall in, so every note is in
exactly one span, whatever the hop. A note's end is given in the span that
reports its onset if it is known by then, else in a later span's `offsets`;
an end that falls in a block that has already been reported (Kong's
post-processing can place an end at an offset peak well before the frame
where the key is seen to stop sounding) is moved to the first block of the
span that reports it. `flush` decides everything at once and ends notes
still sounding at the last block fed.

What the wait buys, measured on the four clips in data/eval (326 s, 3,080
notes; PianoVAM, a Disklavier recorded in a studio) by streaming each clip
through this class with `synchronous=1` and scoring with tools.eval_clip.
Onsets: precision, recall and F1 within 50 ms, same key, once the median
lag is taken out (it is about -22 ms: a note is stamped with the start of
its block). Ends: share of the matched notes that end between the key
release and the moment the dampers stop the string, give or take 50 ms.
"Whole file" is upstream's own inference (10 s excerpts, half overlapping,
the same post-processing), with onsets put in blocks the same way. Delay is
from the start of a note's block to the block after which its span comes
out, median and 95th percentile, without the time the network takes to
run. CPU is the worker's thread time per second of audio on one clip, one
torch thread, Apple M5 Pro, nothing else running:

    hop 0.5 s, window 3 s (3.5 s for a lookahead of 2 s)
    lookahead_seconds   0      0.1    0.25   0.5    1.0    1.5    2.0    whole file
    onset precision     .9722  .9752  .9774  .9781  .9803  .9793  .9806  .9822
    onset recall        .9308  .9825  .9828  .9844  .9841  .9847  .9838  .9841
    onset F1            .9511  .9788  .9801  .9812  .9822  .9820  .9822  .9831
    ends in range                     .931   .928   .933   .932   .934   .933
    delay, median s     0.38   0.48   0.64   0.86   1.38   1.89   2.37
    delay, p95 s        0.64   0.74   0.86   1.12   1.63   2.14   2.62
    CPU, s per s                      0.16   0.17   0.17   0.16   0.18

At a lookahead of 0.5 s, the hop and the window (CPU at lookahead 1 s):

    hop_seconds     0.25   0.5    1.0        window_seconds  2      3      5      10
    onset F1        .9809  .9812  .9823      onset F1        .9798  .9812  .9814  .9820
    delay, median   0.77   0.86   1.12       CPU, s per s           0.17   0.22
    CPU, s per s    0.27   0.17   0.11

The convolutions are about 0.07 s per second of audio whatever the
settings; the rest is the GRUs, run over the window once per hop. In real
time beside the note and pedal detectors (60 s of debussy-mouvement), the
worker used 19% of a core, a run took 100 ms (119 ms at most), `feed` at
most 0.5 ms, and a note's span came out 1.5 s after its block (median; 95th
percentile 1.73 s) with the run time included.

The streaming defaults use 0.6 s of lookahead, a 0.5 s hop and a 3 s
window. This leaves more time for same-key correction before the recording
deadline. In a replay of the four clips, with the same live notes and
120 ms timestamp compensation, reducing lookahead from 1 s to 0.6 s
recovered four more correct onsets within 50 ms for one extra false
positive after reconciliation. The network is not sensitive to level:
the whole-file F1 changes by under 0.01 with the input 30 dB quieter.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .protocol import BLOCK, MIN_MIDI, SAMPLE_RATE
from .refine import RefinedNote, RefinedSpan
from .vendor.piano_transcription_inference.models import (
    Regress_onset_offset_frame_velocity_CRNN,
)

log = logging.getLogger("pmidi.refine")

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "kong-edwards-note-crnn.pth"
)

#: SHA-256 of high_resolution_MAESTRO_augmentations.pth as published at
#: https://zenodo.org/records/10610212 (whose MD5, as listed there, is
#: cd449c03d690e97dfe5d7c311ac8fa8c).
MODEL_SHA256 = "b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e"

FRAMES_PER_SECOND = 100
HOP = SAMPLE_RATE // FRAMES_PER_SECOND  # samples from one frame to the next
N_FFT = 2048  # samples in a frame's analysis window
N_MELS = 229
N_FEATURES = 768
N_KEYS = 88
#: Frames either side of a frame that its convolutional features depend on.
CONTEXT = 8
#: A block begins on a frame centre if and only if its number is a multiple
#: of this; when audio is dropped the stream resumes on such a block.
BLOCKS_PER_GRID = 5
#: Kong's post-processing: an onset is a peak of the onset regression over 2
#: frames either side, an offset one over 4; a note lasts 600 frames at most.
ONSET_NEIGHBOUR = 2
OFFSET_NEIGHBOUR = 4
MAX_NOTE_FRAMES = 600
#: The order of the four acoustic networks, and of the arrays NoteStream
#: returns.
OUTPUTS = ("frame_output", "reg_onset_output", "reg_offset_output", "velocity_output")
_NETS = ("frame_model", "reg_onset_model", "reg_offset_model", "velocity_model")

assert SAMPLE_RATE == 16000
assert (BLOCKS_PER_GRID * BLOCK) % HOP == 0


# --------------------------------------------------------------------------
# model loading


class RefineModelError(RuntimeError):
    """The weights file is altered, or not what the code expects."""


_model_lock = threading.Lock()
_models: dict[Path, Regress_onset_offset_frame_velocity_CRNN] = {}


def load_model(model_path: Path | str | None = None) -> Regress_onset_offset_frame_velocity_CRNN:
    """Return the note network for `model_path`, loading it on first use.

    The same object is returned to every caller and is never modified after
    this returns (eval mode, gradients off), so any number of detectors, on
    any threads, can run it at once.

    Raises FileNotFoundError if the weights are not there.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    key = path.resolve()
    with _model_lock:
        model = _models.get(key)
        if model is None:
            model = _models[key] = _load_verified(key)
        return model


def _load_verified(path: Path) -> Regress_onset_offset_frame_velocity_CRNN:
    if not path.is_file():
        raise FileNotFoundError(
            f"refine model weights not found at {path}; run scripts/fetch_refine_model.sh"
        )
    # Hash the bytes that are about to be unpickled, not the file a second
    # time, so nothing can change in between.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MODEL_SHA256:
        raise RefineModelError(
            f"{path} has SHA-256 {digest}, expected {MODEL_SHA256}; "
            "refusing to load it. Delete it and run scripts/fetch_refine_model.sh"
        )

    # As the other detectors: one intra-op thread, so that this network
    # occupies one core at most.
    torch.set_num_threads(int(os.environ.get("PMIDI_TORCH_THREADS", "1")))

    # weights_only=True restricts unpickling to tensors and plain containers.
    # Besides the weights the checkpoint holds the training sampler's state,
    # an int64 numpy array, so the few numpy names needed to rebuild a plain
    # numeric array are allowed as well (not object arrays: those would need
    # more names than these).
    from numpy._core.multiarray import _reconstruct

    allowed = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.Int64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    del data
    model = Regress_onset_offset_frame_velocity_CRNN(
        frames_per_second=FRAMES_PER_SECOND, classes_num=N_KEYS
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.eval()
    model.requires_grad_(False)
    return model


# --------------------------------------------------------------------------
# the network over a stream


class NoteStream:
    """The note network over the newest `window_frames` frames.

    Frame k is centred on sample k * HOP of the stream. `absorb` takes in the
    audio that has arrived and computes the convolutional features of the
    frames it completes; `run` runs the rest of the network over the window
    and returns its four outputs. Not thread-safe; has no idea of blocks or
    notes.
    """

    def __init__(
        self, model: Regress_onset_offset_frame_velocity_CRNN, window_frames: int = 300
    ) -> None:
        if window_frames < 4 * CONTEXT:
            raise ValueError(f"window_frames must be at least {4 * CONTEXT}")
        self._model = model
        self._nets = [getattr(model, name) for name in _NETS]
        bn0 = model.bn0
        # bn0 in eval mode, written out: one scale and offset per mel band.
        self._mel_scale = bn0.weight / torch.sqrt(bn0.running_var + bn0.eps)
        self._mel_offset = bn0.bias - bn0.running_mean * self._mel_scale
        self.window_frames = int(window_frames)
        self.restart()

    def restart(self, sample: int = 0) -> None:
        """Forget everything; the next audio absorbed begins at `sample`,
        which must lie on a frame centre. What came before is taken to be
        silence."""
        if sample % HOP:
            raise ValueError("a stream can only restart on a frame centre")
        #: Frames computed so far; the next one will be number `n_frames`.
        self.n_frames = sample // HOP
        # Audio from the start of the next frame's analysis window on.
        self._audio = np.zeros(N_FFT // 2, dtype=np.float32)
        # The newest 2 * CONTEXT frames of the (normalised) mel spectrogram.
        self._mel = torch.zeros(0, N_MELS)
        # Convolutional features of frames _feat_start .. n_frames - 1, for
        # each of the four networks.
        self._feat = torch.zeros(len(self._nets), 0, N_FEATURES)
        self._feat_start = self.n_frames

    @property
    def first_frame(self) -> int:
        """The oldest frame in the window."""
        return self._feat_start

    @torch.no_grad()
    def absorb(self, audio: np.ndarray) -> int:
        """Take in `audio` (float32, any length). Returns how many frames it
        completed."""
        self._audio = np.concatenate([self._audio, np.asarray(audio, dtype=np.float32)])
        if len(self._audio) < N_FFT:
            return 0
        new = (len(self._audio) - N_FFT) // HOP + 1
        used = torch.from_numpy(self._audio[: (new - 1) * HOP + N_FFT])
        self._audio = self._audio[new * HOP :]

        # As Regress_onset_offset_frame_velocity_CRNN.logmel, without padding
        # the ends: only frames whose whole window has arrived are computed.
        model = self._model
        stft = model.spectrogram_extractor.stft
        signal = used[None, None]
        power = stft.conv_real(signal) ** 2 + stft.conv_imag(signal) ** 2
        mel = model.logmel_extractor(power.transpose(1, 2))[0]  # (new, N_MELS), dB
        mel = mel * self._mel_scale + self._mel_offset

        # Convolutions over the new frames and the 2 * CONTEXT before them.
        # The first CONTEXT frames of the result are spoilt by the missing
        # context to their left and are dropped (they were already final);
        # the next CONTEXT replace features computed last time with nothing
        # to their right.
        chunk = torch.cat([self._mel, mel])
        chunk_start = self.n_frames - len(self._mel)
        features = torch.stack([net.features(chunk[None, None])[0] for net in self._nets])
        redo = max(self.n_frames - CONTEXT, self._feat_start)
        self._feat = torch.cat(
            [self._feat[:, : redo - self._feat_start], features[:, redo - chunk_start :]], dim=1
        )
        self._mel = chunk[-2 * CONTEXT :]
        self.n_frames += new

        excess = self._feat.shape[1] - self.window_frames
        if excess > 0:
            self._feat = self._feat[:, excess:]
            self._feat_start += excess
        return new

    @torch.no_grad()
    def run(self) -> dict[str, np.ndarray]:
        """The network's four outputs for the frames of the window,
        `first_frame` .. `n_frames - 1`: each (frames, 88), float32."""
        heads = [net.head(self._feat[i : i + 1]) for i, net in enumerate(self._nets)]
        out = self._model.combine(*heads)
        return {key: out[key][0].numpy() for key in OUTPUTS}


# --------------------------------------------------------------------------
# frame outputs -> notes


def binarize(x: np.ndarray, threshold: float, neighbour: int, start: int, stop: int):
    """RegressionPostProcessor.get_binarized_output_from_regression for rows
    `start` .. `stop - 1` of `x` (frames, keys), vectorised; rows within
    `neighbour` of either end of `x` are never peaks. Returns (peaks, shifts),
    each (stop - start, keys)."""
    n = np.arange(start, stop)
    rows = len(x)
    ok = (n >= neighbour) & (n < rows - neighbour)
    n = np.clip(n, neighbour, max(rows - neighbour - 1, neighbour))
    if rows <= 2 * neighbour:
        zeros = np.zeros((stop - start, x.shape[1]), dtype=x.dtype)
        return zeros.astype(bool), zeros
    centre = x[n]
    peak = centre > threshold
    for i in range(neighbour):
        peak &= x[n - i] >= x[n - i - 1]
        peak &= x[n + i] >= x[n + i + 1]
    peak &= ok[:, None]
    before, after = x[n - 1], x[n + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(
            before > after,
            (after - before) / (centre - after) / 2,
            (after - before) / (centre - before) / 2,
        )
    shift = np.where(peak & np.isfinite(shift), shift, 0.0).astype(x.dtype)
    return peak, shift


@dataclass
class _Open:
    """A note whose end is being looked for (one key)."""

    id: int
    bgn: int
    frame_disappear: int | None = None
    offset_occur: int | None = None
    offset_shift: float = 0.0  # at offset_occur


class NoteTracker:
    """Kong's post-processing, one frame at a time.

    `commit` takes the network's final output for the next frames; `advance`
    runs `note_detection_with_onset_offset_regress` (vendored in
    vendor/piano_transcription_inference/piano_vad.py) over the frames whose
    neighbours are all committed, and returns what happened:
    ("on", id, midi, time, velocity) and ("off", id, midi, time), times in
    frames (frame k is centred on sample k * HOP), velocity 0..127.

    It is the same procedure as upstream's except that a note can begin on
    the first frame (upstream tests `if bgn:`, which is false for frame 0).
    The default reproduces upstream's six-second safety cap. In continuous
    use the detector allows the same 30 seconds as the live note tracker.
    """

    def __init__(
        self, onset_threshold: float = 0.3, offset_threshold: float = 0.3, frame_threshold: float = 0.1,
        *, max_note_frames: int = MAX_NOTE_FRAMES,
    ) -> None:
        self.max_note_frames = max_note_frames
        self.onset_threshold = float(onset_threshold)
        self.offset_threshold = float(offset_threshold)
        self.frame_threshold = float(frame_threshold)
        self.reset()

    def reset(self, frame: int = 0) -> None:
        #: Frame numbers start here (a restart); frames before do not exist.
        self.origin = frame
        #: Frames before this have been through the state machine.
        self.processed = frame
        #: Frames before this have been committed.
        self.committed = frame
        self._buf_start = frame  # frame of row 0 of _buf
        self._buf = {key: np.zeros((0, N_KEYS), dtype=np.float32) for key in OUTPUTS}
        self._open: dict[int, _Open] = {}  # key index -> note
        self._next_id = 0

    def commit(self, first: int, outputs: dict[str, np.ndarray], upto: int) -> None:
        """Frames `committed` .. `upto - 1` are final: take their rows from
        `outputs`, whose row 0 is frame `first`."""
        if upto <= self.committed:
            return
        a, b = self.committed - first, upto - first
        if a < 0 or b > len(outputs[OUTPUTS[0]]):
            raise ValueError("committing frames that are not in the window")
        for key in OUTPUTS:
            self._buf[key] = np.concatenate([self._buf[key], outputs[key][a:b]])
        self.committed = upto

    def advance(self, final: bool = False) -> list[tuple]:
        """Run the state machine as far as the committed frames allow; with
        `final`, to the last committed frame, and end every open note there
        (as upstream does at the end of its input)."""
        stop = self.committed if final else self.committed - OFFSET_NEIGHBOUR
        if stop <= self.processed:
            return self._close_all() if final else []
        # Rows of _buf are frames _buf_start .. committed - 1. binarize never
        # finds a peak within `neighbour` rows of either end: at the start of
        # the stream (origin) and at the end of a final advance that is
        # upstream's rule; otherwise enough rows are kept before `processed`
        # (see the trimming below) and after it (the `stop` above) for that
        # never to matter.
        buf = self._buf
        base = self._buf_start
        start, end = self.processed - base, stop - base
        onset, onset_shift = binarize(
            buf["reg_onset_output"], self.onset_threshold, ONSET_NEIGHBOUR, start, end
        )
        offset, offset_shift = binarize(
            buf["reg_offset_output"], self.offset_threshold, OFFSET_NEIGHBOUR, start, end
        )
        frame = buf["frame_output"][start:end]
        velocity = buf["velocity_output"][start:end]
        events: list[tuple] = []
        keys = set(self._open) | set(np.nonzero(onset.any(axis=0))[0].tolist())
        last = self.committed - 1
        for k in sorted(keys):
            events += self._run_key(
                k, onset[:, k], onset_shift[:, k], offset[:, k], offset_shift[:, k],
                frame[:, k], velocity[:, k], self.processed, final, last,
            )
        self.processed = stop
        # Keep OFFSET_NEIGHBOUR rows before the next frame to process, which
        # is all the next binarize can look back to.
        keep_from = max(self.processed - OFFSET_NEIGHBOUR - 1, self.origin)
        drop = keep_from - self._buf_start
        if drop > 0:
            for key in OUTPUTS:
                buf[key] = buf[key][drop:]
            self._buf_start = keep_from
        if final:
            events += self._close_all()
        return events

    def _run_key(self, k, onset, onset_shift, offset, offset_shift, frame, velocity, first, final, last):
        events: list[tuple] = []
        midi = MIN_MIDI + k
        note = self._open.get(k)
        for j in range(len(onset)):
            i = first + j
            if onset[j]:
                if note is not None:
                    # Consecutive onsets: the earlier note ends the frame before.
                    events.append(("off", note.id, midi, float(max(i - 1, 0))))
                note = _Open(self._next_id, i)
                self._next_id += 1
                events.append(
                    ("on", note.id, midi, i + float(onset_shift[j]), _velocity(velocity[j]))
                )
            if note is not None and i > note.bgn:
                if frame[j] <= self.frame_threshold and note.frame_disappear is None:
                    note.frame_disappear = i
                if offset[j] and note.offset_occur is None:
                    note.offset_occur = i
                    note.offset_shift = float(offset_shift[j])
                if note.frame_disappear is not None:
                    if (
                        note.offset_occur is not None
                        and note.offset_occur - note.bgn > note.frame_disappear - note.offset_occur
                    ):
                        end = note.offset_occur + note.offset_shift
                    else:
                        end = note.frame_disappear + float(offset_shift[j])
                    events.append(("off", note.id, midi, end))
                    note = None
                elif i - note.bgn >= self.max_note_frames or (final and i == last):
                    events.append(("off", note.id, midi, i + float(offset_shift[j])))
                    note = None
        if note is None:
            self._open.pop(k, None)
        else:
            self._open[k] = note
        return events

    def _close_all(self) -> list[tuple]:
        last = float(max(self.committed - 1, self.origin))
        events = [("off", note.id, MIN_MIDI + k, last) for k, note in sorted(self._open.items())]
        self._open.clear()
        return events


def _velocity(value: float) -> int:
    # RegressionPostProcessor: int(velocity * 128), here kept within MIDI.
    return max(0, min(127, int(value * 128)))


# --------------------------------------------------------------------------
# the detector


class RefineSettingError(TypeError, ValueError):
    """A setting has a value that makes no sense. A TypeError as well as a
    ValueError, as PedalSettingError, so app.py reports it as a mistake on
    the command line."""


def _number(name: str, value, minimum: float, maximum: float | None = None) -> float:
    try:
        ok = value is not None and value >= minimum and (maximum is None or value <= maximum)
    except TypeError:
        ok = False
    if not ok:
        within = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise RefineSettingError(f"{name} must be a number {within}; got {value!r}")
    return float(value)


def _frame_to_block(time_frames: float) -> int:
    """The block holding the moment `time_frames` (frame centres)."""
    return int(np.floor(time_frames * HOP / BLOCK))


@dataclass
class _Note:
    id: int
    midi: int
    onset: int  # block
    velocity: int
    offset: int | None = None  # block, once known


class RefineDetector:
    """Streaming second-pass note detector (refine.Refiner). One instance per
    audio stream. Tunables are keyword arguments (`--set refine.<name>=...`).

    lookahead_seconds
        How much later audio the network must have heard before its output
        for a frame is taken as final (40 ms more go to the post-processing).
        Larger is more accurate and later by as much; see the table at the
        top of this module.
    hop_seconds
        The network is run (on a worker thread) each time this much new audio
        has arrived, rounded to whole blocks, and each run gives one span.
        Each run costs about the same whatever the hop, so CPU is nearly
        inversely proportional to it, and a span is on average half a hop
        later than with a hop of 0.
    window_seconds
        Length of the stretch of recent audio the GRUs are run over: the
        lookahead, the hop and some history for the forward GRUs. The time a
        run takes is nearly proportional to it. At least lookahead + hop +
        0.5 s.
    onset_threshold, offset_threshold, frame_threshold
        Kong's post-processing thresholds (upstream's defaults: 0.3, 0.3,
        0.1). An onset is a peak of the onset regression above
        `onset_threshold`; a note ends at a peak of the offset regression
        above `offset_threshold` or where the frame probability falls to
        `frame_threshold`.
    input_gain
        Linear gain applied to the audio first, clipped to [-1, 1].
    max_backlog_seconds
        If the worker falls this far behind (the machine stalls), the audio
        it has not yet got to is dropped, the notes it had found are ended
        where the gap begins and the gap is reported as a skipped span (no
        notes), and the stream starts again after it.
    synchronous
        Non-zero runs the network inside `feed` instead of on a worker
        thread: the output depends only on the audio, not on timing. For
        tests and offline tools; do not use it in the server.
    """

    name = "kong-edwards"

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        lookahead_seconds: float = 0.6,
        hop_seconds: float = 0.5,
        window_seconds: float = 3.0,
        onset_threshold: float = 0.3,
        offset_threshold: float = 0.3,
        frame_threshold: float = 0.1,
        input_gain: float = 1.0,
        max_backlog_seconds: float = 5.0,
        synchronous: bool | int = False,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        lookahead = _number("lookahead_seconds", lookahead_seconds, 0.0, 10.0)
        hop = _number("hop_seconds", hop_seconds, BLOCK / SAMPLE_RATE / 2, 10.0)
        window = _number("window_seconds", window_seconds, 1.0, 30.0)
        if window < lookahead + hop + 0.5 - 1e-9:
            raise RefineSettingError(
                "window_seconds must be at least lookahead_seconds + hop_seconds + 0.5"
            )
        self.lookahead_frames = round(lookahead * FRAMES_PER_SECOND)
        self.hop_blocks = max(1, round(hop * SAMPLE_RATE / BLOCK))
        self.window_frames = round(window * FRAMES_PER_SECOND)
        thresholds = {
            name: _number(name, value, 0.0, 1.0)
            for name, value in (
                ("onset_threshold", onset_threshold),
                ("offset_threshold", offset_threshold),
                ("frame_threshold", frame_threshold),
            )
        }
        self.input_gain = _number("input_gain", input_gain, 0.0)
        backlog = _number("max_backlog_seconds", max_backlog_seconds, 0.0)
        self.synchronous = bool(synchronous)

        # Blocks given to one run of the network at most, so that the frames
        # it decides all lie in the window, with some history before them.
        room = (self.window_frames - self.lookahead_frames - 2 * OFFSET_NEIGHBOUR) // 2
        self._chunk_blocks = max(self.hop_blocks, room * HOP // BLOCK)
        grid = BLOCKS_PER_GRID
        self._max_pending = max(
            round(backlog * SAMPLE_RATE / BLOCK) // grid * grid, self.hop_blocks + grid
        )

        self._stream = NoteStream(load_model(self.model_path), self.window_frames)
        self._tracker = NoteTracker(**thresholds, max_note_frames=30 * FRAMES_PER_SECOND)

        # Serialises feed/flush/reset/close.
        self._api_lock = threading.Lock()
        # Guards what `feed` and the worker share: _pending, _spans, _busy,
        # _stop, stats. Never held while the network runs.
        self._handoff = threading.Condition()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._start_stream()

    # ---- state ----------------------------------------------------------

    def _start_stream(self) -> None:
        """Fresh streaming state. The worker must not be running."""
        self._n_blocks = 0
        self._pending: list[np.ndarray] = []
        self._pending_first = 0
        self._spans: list[RefinedSpan] = []
        self._busy = False
        self._stop = False
        self._failed = False
        self._flushed = False
        # Worker-side state.
        self._stream.restart()
        self._tracker.reset()
        self._next_block = 0  # the block the worker expects next
        self._span_start = 0  # first block of the next span
        self._unreported: dict[int, _Note] = {}  # found, onset not yet in a span
        self._open: dict[int, _Note] = {}  # in a span with offset None, end unknown
        self._ending: dict[int, _Note] = {}  # in a span with offset None, end known
        #: For benchmarks and tests.
        self.stats = {
            "runs": 0,
            "run_seconds": 0.0,
            "cpu_seconds": 0.0,
            "longest_run_seconds": 0.0,
            "most_blocks_in_a_run": 0,
            "dropped_blocks": 0,
        }

    @property
    def failed(self) -> bool:
        """True after a worker exception. No further spans arrive until reset."""
        return self._failed

    def reset(self) -> None:
        with self._api_lock:
            self._stop_worker()
            self._start_stream()

    def close(self) -> None:
        with self._api_lock:
            self._closed = True
            self._stop_worker()

    def _stop_worker(self) -> None:
        thread = self._thread
        if thread is None:
            return
        with self._handoff:
            self._stop = True
            self._handoff.notify_all()
        thread.join()
        self._thread = None

    # ---- feeding --------------------------------------------------------

    def feed(self, block: np.ndarray) -> list[RefinedSpan]:
        audio = np.asarray(block, dtype=np.float32)
        if audio.shape != (BLOCK,):
            raise ValueError(f"expected {BLOCK} samples, got shape {audio.shape}")
        audio = np.clip(np.nan_to_num(audio * self.input_gain), -1.0, 1.0).astype(np.float32)

        with self._api_lock:
            if self._closed or self._failed:
                return []
            if self._flushed:
                raise RuntimeError("feed after flush: call reset() first")
            self._n_blocks += 1
            with self._handoff:
                self._pending.append(audio)
                excess = len(self._pending) - self._max_pending
                if excess > 0:
                    # The worker has fallen far behind: drop the oldest audio,
                    # up to a block that begins on a frame centre.
                    grid = BLOCKS_PER_GRID
                    resume = -(-(self._pending_first + excess) // grid) * grid
                    drop = resume - self._pending_first
                    del self._pending[:drop]
                    self._pending_first += drop
                    self.stats["dropped_blocks"] += drop
                ready = len(self._pending) >= self.hop_blocks
                if ready and not self.synchronous:
                    if self._thread is None:
                        self._thread = threading.Thread(
                            target=self._work, name="pmidi-refine", daemon=True
                        )
                        self._thread.start()
                    self._handoff.notify_all()
            if ready and self.synchronous:
                first, blocks = self._take_pending()
                self._spans += self._absorb(first, blocks)
            with self._handoff:
                spans, self._spans = self._spans, []
            return spans

    def flush(self) -> list[RefinedSpan]:
        with self._api_lock:
            if self._closed or self._flushed:
                return []
            self._stop_worker()  # finishes the run in progress, if any
            spans, self._spans = self._spans, []
            if self._failed:
                return spans
            first, blocks = self._take_pending()
            try:
                if blocks:
                    spans += self._absorb(first, blocks)
                spans += self._finish(self._n_blocks, pad=True)
            except Exception:
                log.exception("refine flush failed")
                self._failed = True
            self._flushed = True
            return spans

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until the worker has dealt with every whole hop fed so far.
        False if `timeout` seconds pass first. For tests and tools."""
        with self._handoff:
            return self._handoff.wait_for(
                lambda: not self._busy
                and (len(self._pending) < self.hop_blocks or self._stop or self._failed),
                timeout,
            )

    # ---- the worker -----------------------------------------------------

    def _take_pending(self) -> tuple[int, list[np.ndarray]]:
        with self._handoff:
            first, blocks = self._pending_first, self._pending
            self._pending = []
            self._pending_first = first + len(blocks)
            return first, blocks

    def _work(self) -> None:
        handoff = self._handoff
        while True:
            with handoff:
                while not self._stop and len(self._pending) < self.hop_blocks:
                    handoff.wait()
                if self._stop:
                    return
                first, blocks = self._pending_first, self._pending
                self._pending = []
                self._pending_first = first + len(blocks)
                self._busy = True
            spans: list[RefinedSpan] = []
            try:
                spans = self._absorb(first, blocks)
            except Exception:
                log.exception("note refinement failed and is switched off")
                self._failed = True
            finally:
                with handoff:
                    self._busy = False
                    # Even when stopping: flush stops the worker and must
                    # still hand out what its last run decided. (reset
                    # discards them with the rest of the state.)
                    self._spans += spans
                    handoff.notify_all()
            if self._failed:
                return

    def _absorb(self, first: int, blocks: list[np.ndarray]) -> list[RefinedSpan]:
        """Run the network over `blocks` (the first is block `first`) and
        return the spans that can now be decided."""
        spans: list[RefinedSpan] = []
        if first != self._next_block:
            # Audio was dropped: decide what was heard before the gap, report
            # the gap as skipped (nothing heard, nothing to judge by), and
            # start again after it.
            spans += self._finish(self._next_block, pad=False)
            if first > self._span_start:
                spans.append(RefinedSpan(self._span_start, first, skipped=True))
                self._span_start = first
            self._stream.restart(first * BLOCK)
            self._tracker.reset(self._stream.n_frames)
        self._next_block = first + len(blocks)
        for at in range(0, len(blocks), self._chunk_blocks):
            chunk = blocks[at : at + self._chunk_blocks]
            started, cpu = time.perf_counter(), time.thread_time()
            self._stream.absorb(np.concatenate(chunk))
            upto = self._stream.n_frames - self.lookahead_frames
            if upto - OFFSET_NEIGHBOUR > self._tracker.processed:
                outputs = self._stream.run()
                self._tracker.commit(self._stream.first_frame, outputs, upto)
                spans += self._decide(self._tracker.advance(), self._tracker.processed)
            self._count(started, cpu, len(chunk))
        return spans

    def _finish(self, end_block: int, pad: bool) -> list[RefinedSpan]:
        """Decide everything heard so far with no more lookahead, end every
        note, and report blocks up to `end_block`."""
        started, cpu = time.perf_counter(), time.thread_time()
        stream, tracker = self._stream, self._tracker
        if pad:
            # As upstream pads the end of its input: frames centred up to the
            # last sample.
            stream.absorb(np.zeros(N_FFT // 2, dtype=np.float32))
        events: list[tuple] = []
        if stream.n_frames > tracker.committed:
            outputs = stream.run()
            tracker.commit(stream.first_frame, outputs, stream.n_frames)
        events = tracker.advance(final=True)
        spans = self._decide(events, None, end_block)
        self._count(started, cpu, 0)
        return spans

    def _count(self, started: float, cpu: float, blocks: int) -> None:
        elapsed = time.perf_counter() - started
        stats = self.stats
        stats["runs"] += 1
        stats["run_seconds"] += elapsed
        stats["cpu_seconds"] += time.thread_time() - cpu
        stats["longest_run_seconds"] = max(stats["longest_run_seconds"], elapsed)
        stats["most_blocks_in_a_run"] = max(stats["most_blocks_in_a_run"], blocks)

    # ---- notes -> spans -------------------------------------------------

    def _decide(
        self, events: list[tuple], processed: int | None, end_block: int | None = None
    ) -> list[RefinedSpan]:
        """Take the tracker's events; return the span that ends at the first
        block a note not yet found could still begin in (`processed`: frames
        before it have been through the tracker), or at `end_block` when
        everything is final."""
        last_block = None if end_block is None else end_block - 1
        for event in events:
            if event[0] == "on":
                _, note_id, midi, when, velocity = event
                onset = max(_frame_to_block(when), self._span_start)
                if last_block is not None:
                    onset = min(onset, last_block)
                self._unreported[note_id] = _Note(note_id, midi, onset, velocity)
            else:
                _, note_id, midi, when = event
                block = _frame_to_block(when)
                if last_block is not None:
                    block = min(block, last_block)
                note = (
                    self._unreported.get(note_id)
                    or self._open.pop(note_id, None)
                )
                if note is None:
                    continue
                note.offset = max(block, note.onset)
                if note_id not in self._unreported:
                    self._ending[note_id] = note

        if end_block is None:
            # A note found later has its onset at frame `processed` or after,
            # minus at most half a frame.
            end_block = (2 * processed - 1) * HOP // (2 * BLOCK)
        start = self._span_start
        if end_block <= start:
            return []

        onsets: list[RefinedNote] = []
        for note_id, note in sorted(self._unreported.items(), key=lambda x: (x[1].onset, x[1].midi)):
            if note.onset >= end_block:
                continue
            del self._unreported[note_id]
            if note.offset is not None and note.offset < end_block:
                onsets.append(RefinedNote(note.midi, note.onset, note.offset, note.velocity))
            else:
                onsets.append(RefinedNote(note.midi, note.onset, None, note.velocity))
                (self._ending if note.offset is not None else self._open)[note_id] = note
        offsets: list[tuple[int, int]] = []
        for note_id, note in sorted(self._ending.items(), key=lambda x: (x[1].offset, x[1].midi)):
            if note.offset < end_block:
                del self._ending[note_id]
                offsets.append((note.midi, max(note.offset, start)))
        self._span_start = end_block
        return [RefinedSpan(start, end_block, tuple(onsets), tuple(offsets))]
