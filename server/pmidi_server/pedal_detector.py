"""Sustain-pedal detection from audio.

The class name, the constructor's first argument and the PedalDetector
methods are the contract with app.py. Tuning parameters are keyword
arguments, set from the command line with `--set pedal.<name>=<value>`.

The model is the pedal network of Kong, Li, Song, Wan and Wang,
"High-resolution Piano Transcription with Pedals by Regressing Onset and
Offset Times" (2020): code vendored from piano_transcription_inference (MIT),
weights from https://zenodo.org/records/4034264 (CC BY 4.0, trained on
MAESTRO). Of its three sub-networks only the frame-wise one is used: for
every 10 ms of 16 kHz audio it gives the probability that the pedal is down.

It is an offline model: four pairs of convolutions, then a bidirectional GRU
over a 10-second excerpt. This module makes it follow a live stream:

* `PedalStream` runs it over a sliding window of the most recent audio. The
  convolutions see only 8 frames either side of a frame, so their output is
  computed once per frame and kept; only the GRU is run again over the whole
  window each time. Away from the newest 8 frames this gives the same
  numbers as running the network on the window from scratch.
* `PedalTracker` turns frame probabilities into pedal down/up changes, with
  two thresholds and minimum durations so that the state does not flicker.
* `AudioPedalDetector` owns the worker thread that does the above every
  `hop_blocks` blocks, and hands the changes to `feed` with the number of
  blocks that have gone by since each one happened.

The newest frames of a window are where the network knows least: the
backward half of the GRU has heard nothing of what comes next. So the state
at a given moment is decided only once `lookahead_seconds` of later audio
is in the window. The page therefore learns of a change about
0.064 + lookahead_seconds + hop_blocks * 0.016 + (time to run the network)
seconds after it happened on average (the first term is half of the
spectrogram's analysis window), and is told when it happened to the block.

What the wait buys, measured with `tools.pedal_eval`. F1 is over 10 ms
frames of "pedal down" against the recorded pedal, on eight MAESTRO test
recordings (20 minutes, 783 presses). False presses are those reported on 13
minutes of piano played without pedal and on 14 minutes of speech. The delay
is from a change to the block that reports it, without the time the network
takes to run (45 ms a run on an Apple M5 Pro, alongside the note detector;
`tools.bench_pedal` measures the whole of it):

    lookahead_seconds          0      0.1    0.2    0.3    0.5    whole file
    F1                         0.930  0.944  0.950  0.952  0.954  0.963
    presses reported (of 783)  827    800    794    785    784
    false presses, piano       72     63     45     38     37     40
    false presses, speech      373    176    81     61     33     2
    median delay, ms           176    240    336    464    656

At a lookahead of 0.1 s, the hop and the window:

    hop_blocks          2      5      10        window_seconds   3      5      10
    F1                  0.941  0.944  0.946     F1               0.944  0.944  0.945
    median delay, ms    208    240    336

The network is sensitive to the level of its input (see `level_target`), so
the level of the playing is followed and evened out before the network
hears it.

When nothing sounds the pedal has no audible effect and the network's
output means nothing, so after `silence_seconds` of quiet the pedal is
reported up, and stays up until there is sound again. Background hiss and
low hum can also fool the network. Only blocks with pitched energy above
the hum band wake the detector and set the recording level. This cannot
distinguish a piano from other pitched instruments or speech.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .pedal import PedalEvent
from .protocol import BLOCK, SAMPLE_RATE, NoteKind
from .vendor.piano_transcription_inference.models import Regress_pedal_CRNN

log = logging.getLogger("pmidi.pedal")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "kong-note-pedal-crnn.pth"

#: SHA-256 of the checkpoint published at https://zenodo.org/records/4034264
#: (whose MD5, as listed there, is 22b961b77c1878239fec963362097045).
MODEL_SHA256 = "c3fa9730725bf4a762f1c14bc80cd5986eacda01b026f5a4a2525cd607876141"

FRAMES_PER_SECOND = 100
HOP = SAMPLE_RATE // FRAMES_PER_SECOND  # samples from one frame to the next
N_FFT = 2048  # samples in a frame's analysis window
N_MELS = 229
N_FEATURES = 768
#: The mel spectrum is in dB of power and clamped below at 1e-10.
MEL_FLOOR_DB = -100.0
#: The most that automatic levelling will turn the audio up or down.
MAX_LEVEL_GAIN_DB = 30.0
#: Frames either side of a frame that its convolutional features depend on:
#: eight 3x3 convolutions, none of them strided or pooled in time.
CONTEXT = 8
#: The smallest number of blocks that is a whole number of frames: a block
#: begins on a frame centre if and only if its number is a multiple of this.
#: When audio has to be dropped the stream resumes on such a block, so that
#: frames stay on their grid.
BLOCKS_PER_GRID = 5

# The frame arithmetic below relies on these.
assert SAMPLE_RATE == 16000
assert (BLOCKS_PER_GRID * BLOCK) % HOP == 0


# --------------------------------------------------------------------------
# model loading


class PedalModelError(RuntimeError):
    """The weights file is altered, or not what the code expects."""


_model_lock = threading.Lock()
_models: dict[Path, Regress_pedal_CRNN] = {}


def load_model(model_path: Path | str | None = None) -> Regress_pedal_CRNN:
    """Return the pedal network for `model_path`, loading it on first use.

    The same object is returned to every caller. It is never modified after
    this function returns (eval mode, gradients off), so any number of
    detectors, on any threads, can run it at once.

    Raises FileNotFoundError if the weights are not there.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    key = path.resolve()
    with _model_lock:
        model = _models.get(key)
        if model is None:
            model = _models[key] = _load_verified(key)
        return model


def _load_verified(path: Path) -> Regress_pedal_CRNN:
    if not path.is_file():
        raise FileNotFoundError(
            f"pedal model weights not found at {path}; run scripts/fetch_pedal_model.sh"
        )

    # Hash the bytes that are about to be unpickled, not the file a second
    # time, so nothing can change in between.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MODEL_SHA256:
        raise PedalModelError(
            f"{path} has SHA-256 {digest}, expected {MODEL_SHA256}; "
            "refusing to load it. Delete it and run scripts/fetch_pedal_model.sh"
        )

    # The same process-wide setting the note detector makes, and for the same
    # reason: one intra-op thread, so that the pedal network occupies one
    # core at most and the note detector's blocks are not held up by a pool
    # of workers being woken for every operation.
    torch.set_num_threads(int(os.environ.get("PMIDI_TORCH_THREADS", "1")))

    # weights_only=True restricts unpickling to tensors and plain containers.
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    del data
    model = Regress_pedal_CRNN(frames_per_second=FRAMES_PER_SECOND, classes_num=88)
    # The checkpoint also holds the note network, which is not used.
    model.load_state_dict(checkpoint["model"]["pedal_model"], strict=True)
    del checkpoint
    # Nor are the networks that regress the exact times of pedal onsets and
    # offsets: the frame-wise output is what a live decision can be read from.
    del model.reg_pedal_onset_model, model.reg_pedal_offset_model
    model.eval()
    model.requires_grad_(False)
    return model


# --------------------------------------------------------------------------
# the network over a stream


class PedalStream:
    """The frame-wise pedal network over the newest `window_frames` frames.

    Frame k is centred on sample k * HOP of the stream. `absorb` takes the
    audio that has arrived since the last call and returns the probability
    of "pedal down" for every frame of the window. Not thread-safe; has no
    idea of blocks or events.
    """

    def __init__(self, model: Regress_pedal_CRNN, window_frames: int = 1000) -> None:
        if window_frames < 4 * CONTEXT:
            raise ValueError(f"window_frames must be at least {4 * CONTEXT}")
        self._model = model
        self._net = model.reg_pedal_frame_model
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
        # Convolutional features of frames _feat_start .. n_frames - 1.
        self._feat = torch.zeros(0, N_FEATURES)
        self._feat_start = self.n_frames

    @torch.no_grad()
    def absorb(
        self, audio: np.ndarray, gain_db: float = 0.0
    ) -> tuple[int, np.ndarray, np.ndarray] | None:
        """Take in `audio` (float32, any length). Returns None if it did not
        complete a frame, else `(first, probabilities, levels)`:
        `probabilities[i]` is for frame `first + i`, up to frame
        `n_frames - 1`, and `levels[j]` is the peak-to-peak amplitude within
        the analysis window of the j-th of the new frames (the last
        `len(levels)` frames).

        The network hears the frames completed by this call as if the audio
        had been `gain_db` louder; `levels` are of the audio as given."""
        self._audio = np.concatenate([self._audio, audio])
        if len(self._audio) < N_FFT:
            return None
        new = (len(self._audio) - N_FFT) // HOP + 1
        used = torch.from_numpy(self._audio[: (new - 1) * HOP + N_FFT])
        self._audio = self._audio[new * HOP :]

        windows = used.unfold(0, N_FFT, HOP)  # (new, N_FFT), a view
        levels = (windows.amax(dim=1) - windows.amin(dim=1)).numpy()

        # As Regress_pedal_CRNN.logmel, but without padding the ends: only
        # frames whose whole window has arrived are computed.
        model = self._model
        stft = model.spectrogram_extractor.stft
        signal = used[None, None]
        power = stft.conv_real(signal) ** 2 + stft.conv_imag(signal) ** 2
        mel = model.logmel_extractor(power.transpose(1, 2))[0]  # (new, N_MELS), dB
        if gain_db:
            # Scaling the audio adds a constant to its spectrum in dB, down
            # to the floor that the spectrum is clamped at.
            mel = torch.where(mel > MEL_FLOOR_DB, (mel + gain_db).clamp(min=MEL_FLOOR_DB), mel)
        mel = mel * self._mel_scale + self._mel_offset

        # Convolutions over the new frames and the 2 * CONTEXT before them.
        # Of the result, the first CONTEXT frames are spoilt by the missing
        # context to their left and are dropped; they were already final.
        # The next CONTEXT replace features that were computed last time
        # with nothing to their right (as the newest CONTEXT are now, just
        # as they would be at the end of an excerpt given to the network
        # whole).
        chunk = torch.cat([self._mel, mel])
        chunk_start = self.n_frames - len(self._mel)
        features = self._net.features(chunk[None, None])[0]
        redo = max(self.n_frames - CONTEXT, self._feat_start)
        self._feat = torch.cat([self._feat[: redo - self._feat_start], features[redo - chunk_start :]])
        self._mel = chunk[-2 * CONTEXT :]
        self.n_frames += new

        excess = len(self._feat) - self.window_frames
        if excess > 0:
            self._feat = self._feat[excess:]
            self._feat_start += excess

        probabilities = self._net.head(self._feat[None])[0, :, 0].numpy()
        return self._feat_start, probabilities, levels


# --------------------------------------------------------------------------
# input level


_HANN = np.hanning(BLOCK)


def _pitched(blocks: list[np.ndarray]) -> np.ndarray:
    """Which blocks contain resolved tones above low-frequency room noise?

    A bass note can qualify through its overtones. Require a spectral peak
    above 375 Hz carrying at least 0.1% of total power (reject hum), and low
    spectral flatness (reject hiss and bursts of broadband noise). This runs
    on the worker, before automatic gain can amplify the background.
    """
    power = np.abs(np.fft.rfft(np.asarray(blocks) * _HANN)) ** 2
    band = power[:, 375 * BLOCK // SAMPLE_RATE : 4500 * BLOCK // SAMPLE_RATE]
    geometric = np.exp(np.log(band + 1e-20).mean(axis=1))
    return (band.max(axis=1) > 0.001 * power.sum(axis=1)) & (geometric < 0.17 * band.mean(axis=1))


class LevelFollower:
    """How loud the playing has been lately: the RMS level of its louder
    stretches, in the units of the audio.

    The mean power of each block is followed quickly upwards (over
    `attack_seconds`) and slowly downwards (over `release_seconds`), and not
    at all through blocks whose peak-to-peak amplitude is below `quiet`. On
    piano recordings this settles at about twice the RMS level of the whole
    recording.
    """

    def __init__(
        self, quiet: float = 0.0, attack_seconds: float = 1.0, release_seconds: float = 60.0
    ) -> None:
        self.quiet = quiet
        self._up = 1.0 - float(np.exp(-BLOCK / SAMPLE_RATE / attack_seconds))
        self._down = 1.0 - float(np.exp(-BLOCK / SAMPLE_RATE / release_seconds))
        self.reset()

    def reset(self) -> None:
        self._power: float | None = None

    def update(self, block: np.ndarray) -> None:
        if float(block.max() - block.min()) < self.quiet:
            return
        power = float(np.mean(np.square(block, dtype=np.float64)))
        if self._power is None:
            self._power = power
        else:
            self._power += (power - self._power) * (self._up if power > self._power else self._down)

    @property
    def rms(self) -> float | None:
        """None until something has been heard."""
        return None if self._power is None else float(np.sqrt(self._power))

    def gain_db(self, target: float) -> float:
        """The gain, within +-MAX_LEVEL_GAIN_DB, that brings the level to `target`."""
        if self._power is None or self._power <= 0.0 or target <= 0.0:
            return 0.0
        gain = 20.0 * float(np.log10(target)) - 10.0 * float(np.log10(self._power))
        return max(-MAX_LEVEL_GAIN_DB, min(MAX_LEVEL_GAIN_DB, gain))


# --------------------------------------------------------------------------
# probabilities -> pedal changes


class PedalTracker:
    """Turns one frame's probability at a time into pedal down/up changes.

    Whatever the input, changes alternate, starting with "on".

    The pedal goes down when the probability reaches `on_threshold` and comes
    up when it falls below `off_threshold`. After going down it stays down
    for at least `min_down_frames`, and after coming up it stays up for at
    least `min_up_frames`: a change that the probabilities ask for sooner
    happens when that time has passed, if they still ask for it then. A frame
    in which nothing sounds brings the pedal up at once.
    """

    def __init__(
        self,
        *,
        on_threshold: float = 0.6,
        off_threshold: float = 0.4,
        min_down_frames: int = 0,
        min_up_frames: int = 0,
    ) -> None:
        if not 0.0 < off_threshold <= on_threshold < 1.0:
            raise ValueError("need 0 < off_threshold <= on_threshold < 1")
        if min_down_frames < 0 or min_up_frames < 0:
            raise ValueError("minimum durations cannot be negative")
        self.on_threshold = float(on_threshold)
        self.off_threshold = float(off_threshold)
        self.min_down_frames = int(min_down_frames)
        self.min_up_frames = int(min_up_frames)
        self.reset()

    def reset(self) -> None:
        self.down = False
        self._frames_in_state: int | None = None  # None: since the beginning

    def update(self, probability: float, sounding: bool = True) -> NoteKind | None:
        """Consume one frame. Returns "on" or "off" if the pedal moved in it."""
        held = self._frames_in_state
        if self.down:
            if not sounding or (probability < self.off_threshold and held >= self.min_down_frames):
                self.down = False
                self._frames_in_state = 1
                return "off"
        elif (
            sounding
            and probability >= self.on_threshold
            and (held is None or held >= self.min_up_frames)
        ):
            self.down = True
            self._frames_in_state = 1
            return "on"
        if held is not None:
            self._frames_in_state = held + 1
        return None


# --------------------------------------------------------------------------
# the detector


class PedalSettingError(TypeError, ValueError):
    """A setting has a value that makes no sense.

    A ValueError, which is what it is; and a TypeError as well, because that
    is what app.py reports as a mistake on the command line (as it does an
    unknown setting) rather than as a crash.
    """


def _whole_number(name: str, value: float | None, minimum: int) -> int:
    if value is None or int(value) != value or value < minimum:
        raise PedalSettingError(
            f"{name} must be a whole number, at least {minimum}; got {value!r}"
        )
    return int(value)


def _number(name: str, value: float | None, minimum: float) -> float:
    if value is None or not value >= minimum:
        raise PedalSettingError(f"{name} must be a number, at least {minimum}; got {value!r}")
    return float(value)


class AudioPedalDetector:
    """Streaming sustain-pedal detector. One instance per audio stream.

    All tunables are keyword arguments (`--set pedal.<name>=<value>`).

    hop_blocks
        The network is run each time this many new blocks (32 ms each) have
        arrived, on a worker thread. Smaller reports changes sooner and costs
        proportionally more CPU (one run takes about the same time whatever
        the hop). If a run takes longer than the hop, the
        next one simply covers all the audio that has arrived by then.
    lookahead_seconds
        How much later audio the network must have heard before the pedal
        state at a moment is decided. Larger is more accurate, steadier, and
        later by as much; see the table at the top of this module. 0 decides
        on the newest frame.
    window_seconds
        Length of the stretch of recent audio the network is run over. It was
        trained on 10 s; down to 3 s made no difference to accuracy on the
        recordings tried, and the time a run takes is nearly proportional
        to it.
    on_threshold, off_threshold
        The pedal is taken to go down when the network's probability reaches
        `on_threshold` and to come up when it falls below `off_threshold`.
        Raise both for fewer false "down"s, lower both to miss fewer.
    min_down_seconds, min_up_seconds
        Once down the pedal is kept down at least this long, and once up, up
        at least this long. Real pedalling has gaps of 50 ms and less between
        one press and the next, so keep `min_up_seconds` small.
    silence_threshold
        Peak-to-peak amplitude (full scale is 2.0) below which a 128 ms
        stretch of audio counts as quiet. It applies to the audio after
        levelling (see `level_target`), which puts loud playing at an RMS
        level of 0.1: the default of 0.01 is about 35 dB below that. (With
        levelling off it applies to the audio times `input_gain`, like the
        note detector's setting of the same name.) A block with no pitched
        energy also counts as quiet. 0 disables both checks.
    silence_seconds
        After this long without anything but quiet the pedal is reported up,
        and it stays up until there is sound again.
    level_target
        The network was trained on recordings at a healthy level and is
        markedly worse on quiet input (and the note detector wants its input
        quieter than this network does). So the level of the playing is
        followed (see LevelFollower) and the network hears the audio scaled,
        by up to 30 dB either way, to bring that level to this value; 0.1 is
        typical of the recordings it was trained on. 0 or `none` switches
        this off; the network then hears the audio as it comes (times
        `input_gain`).
    input_gain
        Linear gain applied to the audio before anything else. The result is
        clipped to [-1, 1]. With levelling on it hardly matters: it only
        moves `level_floor`.
    level_floor
        Blocks whose peak-to-peak amplitude (after `input_gain`) is below
        this are not counted when the level is followed, so that the noise
        of an empty room is not mistaken for quiet playing and turned up.
    synchronous
        Non-zero runs the network inside `feed` instead of on a worker
        thread: every `hop_blocks`-th call takes tens of milliseconds, and
        the output depends only on the audio, not on timing. For tests and
        offline tools; do not use it in the server.
    """

    name = "kong_pedal"

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        hop_blocks: int = 2,
        lookahead_seconds: float = 0.16,
        window_seconds: float = 3.0,
        on_threshold: float = 0.6,
        off_threshold: float = 0.4,
        min_down_seconds: float = 0.05,
        min_up_seconds: float = 0.03,
        silence_threshold: float = 0.01,
        silence_seconds: float = 3.0,
        level_target: float | None = 0.1,
        input_gain: float = 1.0,
        level_floor: float = 0.01,
        synchronous: bool | int = False,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.hop_blocks = _whole_number("hop_blocks", hop_blocks, 1)
        self.lookahead_frames = round(
            _number("lookahead_seconds", lookahead_seconds, 0.0) * FRAMES_PER_SECOND
        )
        window_frames = round(_number("window_seconds", window_seconds, 1.0) * FRAMES_PER_SECOND)
        self.silence_threshold = _number("silence_threshold", silence_threshold, 0.0)
        self.silence_frames = round(
            _number("silence_seconds", silence_seconds, 0.0) * FRAMES_PER_SECOND
        )
        self.level_target = 0.0 if level_target is None else _number("level_target", level_target, 0.0)
        self.input_gain = _number("input_gain", input_gain, 0.0)
        self._level = LevelFollower(quiet=_number("level_floor", level_floor, 0.0))
        self.synchronous = bool(synchronous)
        on_threshold = _number("on_threshold", on_threshold, 0.0)
        off_threshold = _number("off_threshold", off_threshold, 0.0)
        if not 0.0 < off_threshold <= on_threshold < 1.0:
            raise PedalSettingError("need 0 < off_threshold <= on_threshold < 1")
        self._tracker = PedalTracker(
            on_threshold=on_threshold,
            off_threshold=off_threshold,
            min_down_frames=round(
                _number("min_down_seconds", min_down_seconds, 0.0) * FRAMES_PER_SECOND
            ),
            min_up_frames=round(_number("min_up_seconds", min_up_seconds, 0.0) * FRAMES_PER_SECOND),
        )
        if self.lookahead_frames > window_frames // 2:
            raise PedalSettingError(
                "lookahead_seconds cannot be more than half of window_seconds"
            )
        # Audio waiting for the worker is never allowed to pile up beyond
        # this; see `feed`. Half a window, so that a run can always still
        # see the frames it has to decide.
        grid = BLOCKS_PER_GRID
        self._max_pending = max(
            (window_frames // 2 * HOP // BLOCK) // grid * grid, self.hop_blocks + grid
        )

        self._stream = PedalStream(load_model(self.model_path), window_frames)

        # Serialises feed/reset/close. One stream's calls arrive one at a
        # time anyway; the lock makes that an invariant.
        self._api_lock = threading.Lock()
        # Guards what `feed` and the worker share: _pending, _changes, _busy,
        # _stop, stats. Never held while the network runs.
        self._handoff = threading.Condition()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._start_stream()

    # ---- state ----------------------------------------------------------

    def _start_stream(self) -> None:
        """Fresh streaming state. The worker must not be running."""
        self._n_blocks = 0  # blocks fed so far
        self._pending: list[np.ndarray] = []  # blocks not yet given to the network
        self._pending_first = 0  # block number of _pending[0]
        self._changes: list[tuple[NoteKind, int]] = []  # (kind, block it happened in)
        self._busy = False
        self._stop = False
        self._failed = False  # the worker hit an error; see `_work`
        # Worker-side state: touched only by whoever runs `_absorb`.
        self._stream.restart()
        self._tracker.reset()
        self._next_block = 0  # the block `_absorb` expects next
        self._decided = 0  # frames before this one have been decided
        self._sounding: list[bool] = []  # for frames _decided .. n_frames - 1
        # Quiet frames in a row up to the newest. A stream starts out as if
        # it had been quiet for ever.
        self._quiet_run = self.silence_frames + 1
        self._level.reset()
        #: For benchmarks and tests: how the worker has been doing.
        self.stats = {
            "runs": 0,
            "run_seconds": 0.0,
            "longest_run_seconds": 0.0,
            "most_blocks_in_a_run": 0,
            "dropped_blocks": 0,
            "gain_db": 0.0,  # what automatic levelling applied last
        }

    @property
    def failed(self) -> bool:
        """The worker stopped producing decisions. Cleared by reset()."""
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
        thread.join()  # at most one run of the network away
        self._thread = None

    # ---- feeding --------------------------------------------------------

    def feed(self, block: np.ndarray) -> list[PedalEvent]:
        audio = np.asarray(block, dtype=np.float32)
        if audio.shape != (BLOCK,):
            raise ValueError(f"expected {BLOCK} samples, got shape {audio.shape}")
        audio = np.clip(np.nan_to_num(audio * self.input_gain), -1.0, 1.0)

        with self._api_lock:
            if self._closed or self._failed:
                return []
            current = self._n_blocks
            self._n_blocks += 1
            with self._handoff:
                self._pending.append(audio)
                excess = len(self._pending) - self._max_pending
                if excess > 0:
                    # The worker has fallen far behind (it never does unless
                    # the machine stalls). Old audio is of no use to a live
                    # display: drop it, up to the next block that begins on a
                    # frame centre. The worker restarts the network there.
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
                            target=self._work, name="pmidi-pedal", daemon=True
                        )
                        self._thread.start()
                    self._handoff.notify_all()
            if ready and self.synchronous:
                first, blocks = self._take_pending()
                self._changes += self._absorb(first, blocks)
            with self._handoff:
                changes, self._changes = self._changes, []
            return [PedalEvent(kind, current - happened) for kind, happened in changes]

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until the worker has dealt with every whole hop fed so far,
        so that the next `feed` returns all there is to return. False if
        `timeout` seconds pass first. For tests and tools."""
        with self._handoff:
            return self._handoff.wait_for(
                lambda: not self._busy
                and (len(self._pending) < self.hop_blocks or self._stop or self._failed),
                timeout,
            )

    # ---- the worker -----------------------------------------------------

    def _take_pending(self) -> tuple[int, list[np.ndarray]]:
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
                # Everything that has arrived, however much: the network is
                # always run up to the newest audio, never on a queue of
                # stale windows.
                first, blocks = self._take_pending()
                self._busy = True
            changes: list[tuple[NoteKind, int]] = []
            try:
                changes = self._absorb(first, blocks)
            except Exception:
                # Nothing sensible can be reported after this, and the notes
                # must go on: say so once and stop detecting.
                log.exception("pedal detection failed and is switched off")
                self._failed = True
            finally:
                with handoff:
                    self._busy = False
                    if not self._stop:
                        self._changes += changes
                    handoff.notify_all()
            if self._failed:
                return

    def _absorb(self, first: int, blocks: list[np.ndarray]) -> list[tuple[NoteKind, int]]:
        """Run the network over `blocks`, the first of which is block number
        `first`, and decide what can be decided. Returns the pedal changes as
        (kind, number of the block in which it happened)."""
        started = time.perf_counter()
        stream = self._stream
        if first != self._next_block:
            # Keep the tracker so a pending "down" gets a matching "up",
            # but never let pitch or gain from before the gap qualify noise.
            stream.restart(first * BLOCK)
            self._decided = stream.n_frames
            self._sounding = []
            self._quiet_run = self.silence_frames + 1
            self._level.reset()
        self._next_block = first + len(blocks)

        pitched = _pitched(blocks) if self.silence_threshold else None
        gain_db = 0.0
        if self.level_target:
            for i, block in enumerate(blocks):
                if pitched is None or pitched[i]:
                    self._level.update(block)
            gain_db = self._level.gain_db(self.level_target)
        self.stats["gain_db"] = gain_db

        result = stream.absorb(np.concatenate(blocks), gain_db)
        changes: list[tuple[NoteKind, int]] = []
        if result is not None:
            start, probabilities, levels = result
            # Quiet is judged on the audio as the network hears it.
            threshold = self.silence_threshold / 10.0 ** (gain_db / 20.0)
            for frame, level in enumerate(levels, stream.n_frames - len(levels)):
                # Judge tone in the block completing this analysis window.
                # Even when the worker catches up in one big batch, later
                # attacks cannot make earlier background count as music.
                i = (frame * HOP + N_FFT // 2 - 1) // BLOCK - first
                quiet = level < threshold or (pitched is not None and not pitched[i])
                self._quiet_run = min(self._quiet_run + 1, self.silence_frames + 1) if quiet else 0
                self._sounding.append(self._quiet_run <= self.silence_frames)

            upto = stream.n_frames - self.lookahead_frames
            # (`start` can only be past `_decided` with a hop of more than
            # half the window; those frames then go undecided.)
            for frame in range(max(self._decided, start), upto):
                kind = self._tracker.update(
                    float(probabilities[frame - start]), self._sounding[frame - self._decided]
                )
                if kind is not None:
                    changes.append((kind, frame * HOP // BLOCK))
            if upto > self._decided:
                del self._sounding[: upto - self._decided]
                self._decided = upto

        elapsed = time.perf_counter() - started
        stats = self.stats
        stats["runs"] += 1
        stats["run_seconds"] += elapsed
        stats["longest_run_seconds"] = max(stats["longest_run_seconds"], elapsed)
        stats["most_blocks_in_a_run"] = max(stats["most_blocks_in_a_run"], len(blocks))
        return changes
