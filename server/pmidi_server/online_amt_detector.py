"""Detector backed by the vendored online_amt streaming piano transcriber.

The model (Kwon, Jeong and Nam, "Polyphonic Piano Transcription Using
Autoregressive Multi-State Note Model", ISMIR 2020; code and weights from
https://github.com/jdasam/online_amt, MIT) takes one 512-sample hop of 16 kHz
audio at a time and labels each of the 88 keys with one of five states:

    0 off        the key is not sounding
    1 offset     the note ended in this frame
    2 sustain    the note is still sounding
    3 onset      the key was struck in this frame
    4 re-onset   the key was struck again while its note was still sounding

The model looks three frames ahead, so the state it reports after block n
describes the audio of roughly four blocks earlier; a note-on therefore comes
out about 150 ms after the key was struck.

This module has three parts:

* `load_model` reads the checkpoint once per process, after checking its
  SHA-256, and shares the read-only network between detectors.
* `NoteTracker` turns the per-block key states into note on/off events that
  satisfy the `Detector` contract. It has no dependency on the model.
* `OnlineAmtDetector` owns the per-connection streaming state and wires the
  two together.

The model is good at onsets and less reliable at note ends: it can keep a key
in `sustain` long after the sound has gone, most of all when nothing else is
being played. Because the page draws each bar for as long as the note is on,
three safety nets end notes the model does not end itself:

* release by energy: a note is ended once the sound at its own pitch has
  faded `release_drop_db` below the level of its attack, or has fallen back
  to within `release_floor_db` of what was there just before the key was
  struck;
* the model's own silence gate: after `silence_patience` quiet blocks all
  notes are ended and the model is put to sleep until sound returns;
* a hard limit of `max_note_seconds` per note.

The opposite fault also occurs: the model sometimes ends a note a frame or
two after its onset although the key is held. With `keep_db` set, a note the
model ends while its pitch is still at nearly full strength stays on until
release by energy ends it.

Both uses of energy are heuristics added here, not part of online_amt. They
read the model's own mel spectrum, so they cost almost nothing, and each can
be switched off (`release_drop_db=None`, `keep_db=None`).

Most wrong notes on real recordings are of two kinds, and two more heuristics
go after them using the model's own confidence, which online_amt computes
and then discards (it keeps only the most likely state, after doubling the
odds of onset and re-onset):

* re-triggers: the model reports a re-onset on a key that is sounding,
  without a new strike, nearly always in the frame another key is struck.
  Such a strike is ignored when the model gives it a low probability
  (`restrike_min_prob`), another key is struck with it, and the key's own
  partials show no sharp rise (`restrike_attack_db`). Consecutive doubtful
  hits or a doubtful hit just after a rescued offset are also merged;
* overtones: the model reports an onset on the key an octave or a twelfth
  above a key struck in the same moment, whose second or third partial is
  at that key's pitch. Such a strike is ignored when the model gives it a
  low probability (`harmonic_min_prob`). The mel bands are too coarse up
  there to tell a real octave from an overtone by energy; the model's
  doubt is what separates them.

On the four evaluation clips these removed 69 of 161 wrong notes and lost
22 of about 3,000 real notes (onsets within 50 ms); with the audio made
worse (tools/eval_clip.py --degrade) they removed two to three wrong notes
for each real note lost. Both can be switched off
(`restrike_min_prob=None`, `harmonic_min_prob=None`).

Input level matters. On rendered piano the model did best with single notes
peaking around 0.03 to 0.1 of full scale. At 0.25 and above it produced more
phantom notes and dropped more held notes right after their onset. Exact
digital silence between notes also produced phantom notes; any real
microphone hiss avoids that.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

from .protocol import BLOCK, MIN_MIDI, NUM_KEYS, SAMPLE_RATE, NoteEvent
from .vendor.online_amt.autoregressive import constants as amt_constants
from .vendor.online_amt.autoregressive.models import AR_Transcriber
from .vendor.online_amt.transcribe import OnlineTranscriber

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model-180000.pt"

#: SHA-256 of model-180000.pt as recorded in the online_amt Git LFS pointer.
MODEL_SHA256 = "54ab4907b517dbfa2dbbee834db18d31d103ee25d690860595181162d235e3a0"

STATE_OFF = 0
STATE_OFFSET = 1
STATE_SUSTAIN = 2
STATE_ONSET = 3
STATE_REONSET = 4

BLOCK_SECONDS = BLOCK / SAMPLE_RATE

# The detector relies on these matching the wire protocol.
assert amt_constants.SAMPLE_RATE == SAMPLE_RATE
assert amt_constants.HOP_LENGTH == BLOCK
assert amt_constants.MIN_MIDI == MIN_MIDI
assert amt_constants.MAX_MIDI - amt_constants.MIN_MIDI + 1 == NUM_KEYS


# --------------------------------------------------------------------------
# model loading


class ModelError(RuntimeError):
    """The weights file is missing, altered, or not what the code expects."""


_model_lock = threading.Lock()
_models: dict[Path, AR_Transcriber] = {}
_torch_configured = False


def _configure_torch() -> None:
    """One intra-op thread. The network is small (about 1 ms a block on one
    core) and `feed` is called from whichever executor thread is free;
    letting every calling thread spin up its own pool of workers only adds
    jitter. Override with PMIDI_TORCH_THREADS if needed."""
    global _torch_configured
    if not _torch_configured:
        torch.set_num_threads(int(os.environ.get("PMIDI_TORCH_THREADS", "1")))
        _torch_configured = True


def load_model(model_path: Path | str | None = None) -> AR_Transcriber:
    """Return the network for `model_path`, loading it on first use.

    The same object is returned to every caller. It is never modified after
    this function returns (eval mode, gradients off), so any number of
    detectors, on any threads, can run it at once.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    key = path.resolve()
    with _model_lock:
        model = _models.get(key)
        if model is None:
            _configure_torch()
            model = _models[key] = _load_verified(key)
        return model


def _load_verified(path: Path) -> AR_Transcriber:
    if not path.is_file():
        raise ModelError(f"model weights not found at {path}; run scripts/fetch_model.sh")

    # Hash the bytes that are about to be unpickled, not the file a second
    # time, so nothing can change in between.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MODEL_SHA256:
        raise ModelError(
            f"{path} has SHA-256 {digest}, expected {MODEL_SHA256}; "
            "refusing to load it. Delete it and run scripts/fetch_model.sh"
        )

    # weights_only=True restricts unpickling to tensors and plain containers.
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    del data
    model = AR_Transcriber(
        amt_constants.N_MELS,
        NUM_KEYS,
        int(checkpoint["model_complexity_conv"]),
        int(checkpoint["model_complexity_lstm"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(False)

    # OnlineTranscriber.__init__ switches the shared network to streaming
    # mode: no time padding in the three convolutions, no padding in the
    # STFT. Doing that here, once and under the lock, means every later
    # OnlineTranscriber only rewrites values that are already in place, so
    # constructing one detector cannot disturb another that is mid-inference.
    OnlineTranscriber(model, return_roll=True)
    return model


# --------------------------------------------------------------------------
# key states -> note events


# How many of the newest energy frames can contain the attack of a strike the
# model has just reported, and how many frames before those are averaged for
# the level the key's pitch had before it was struck.
_ATTACK_FRAMES = 5
_BEFORE_FRAMES = 4
# A partial is only followed for a note if its attack stood at least this far
# above what was there before. The "back to the level before the strike" test
# also waits until the partial is this far below its attack.
_PROMINENCE_DB = 20.0
# Once the attack is over, a partial rising more than this far above its
# original peak is evidence of another strike sharing this frequency.
_MAX_DECAY_RISE_DB = 8.0
# A fresh attack on a key is measured against the lowest level of each
# partial over this many frames before.
_FLUX_FRAMES = 3
# Semitones from a struck key up to keys whose fundamental is one of its
# partials: the octave and the twelfth. (Two octaves up removed no more false
# notes on the evaluation clips and cost real ones.)
_HARMONIC_STEPS = (12, 19)


class NoteTracker:
    """Turns one frame of key states at a time into note on/off events.

    Guarantees, whatever the input: `on` is only emitted for a note that is
    off, `off` only for a note that is on, and `all_off` ends every note that
    is on.

    A strike (onset or re-onset) on a key that is already on ends the old
    note and starts a new one in the same frame, `off` first. `sustain` only
    continues a note this tracker has started; it never starts one.

    Energy, when supplied, is the level of each key's first few partials. It
    is used in two ways (see OnlineAmtDetector for the parameters). A note the
    model keeps sustaining is ended once every partial that sounded at its
    attack has faded. A note the model ends while one of its partials is
    still near full strength is kept instead; having lost the model's support
    it is then ended as soon as any one of its partials has faded, which
    stops another note that shares one partial from holding it up.

    The model's strike probabilities, when supplied, let two kinds of
    doubtful strike be ignored (see OnlineAmtDetector for the parameters).
    A strike on a key that is already on, which the model is unsure of,
    made while another key is being struck, and with no sharp rise in the
    key's own partials, is taken for a disturbance and the note simply goes
    on. A strike on a key that is off, which the model is unsure of, made
    while the key an octave or a twelfth below is being struck, is taken
    for that key's overtone and no note is started.
    """

    def __init__(
        self,
        *,
        min_note_blocks: int = 1,
        max_note_blocks: int | None = None,
        release_drop_db: float | None = None,
        release_floor_db: float | None = None,
        release_hold_blocks: int = 3,
        keep_db: float | None = None,
        restrike_min_prob: float | None = None,
        restrike_attack_db: float = 15.0,
        harmonic_min_prob: float | None = None,
    ) -> None:
        if min_note_blocks < 1:
            raise ValueError("min_note_blocks must be at least 1")
        if release_hold_blocks < 1:
            raise ValueError("release_hold_blocks must be at least 1")
        self.min_note_blocks = min_note_blocks
        self.max_note_blocks = max_note_blocks
        self.release_drop_db = release_drop_db
        self.release_floor_db = release_floor_db
        self.release_hold_blocks = release_hold_blocks
        self.keep_db = keep_db
        self.restrike_min_prob = restrike_min_prob
        self.restrike_attack_db = restrike_attack_db
        self.harmonic_min_prob = harmonic_min_prob
        self.reset()

    def reset(self) -> None:
        self._on = np.zeros(NUM_KEYS, dtype=bool)
        # Struck, but not yet sounding for min_note_blocks: no `on` sent yet.
        self._pending = np.zeros(NUM_KEYS, dtype=bool)
        self._age = np.zeros(NUM_KEYS, dtype=np.int64)  # frames since the strike
        # On, although the model has ended the note: see `keep_db`.
        self._kept = np.zeros(NUM_KEYS, dtype=bool)
        # Per key, per partial; allocated with the first energy frame.
        self._peak_db: np.ndarray | None = None  # level of the attack
        self._base_db: np.ndarray | None = None  # level just before the strike
        self._tracked: np.ndarray | None = None  # partials that sounded at the attack
        self._faded = np.zeros(NUM_KEYS, dtype=np.int64)  # consecutive faded frames
        # Energies of the last few frames, oldest first. The model reports a
        # strike about four frames after it shows in the newest energies, so
        # the attack and the moment before it are found by looking back.
        self._recent_db: deque[np.ndarray] = deque(maxlen=_ATTACK_FRAMES + _BEFORE_FRAMES)
        # Keys the model reported struck in the previous frame.
        self._struck_before = np.zeros(NUM_KEYS, dtype=bool)
        #: Strikes ignored so far: "restrike" (no new attack on a key that
        #: is on) and "harmonic" (a partial of a key struck with it).
        self.ignored: Counter[str] = Counter()
        #: Why notes were ended so far: "model", "restrike", "energy",
        #: "timeout" or "silence". For tuning and tests.
        self.off_reasons: Counter[str] = Counter()

    @property
    def notes_on(self) -> list[int]:
        return [int(k) + MIN_MIDI for k in np.flatnonzero(self._on)]

    def update(
        self,
        states: np.ndarray,
        energy_db: np.ndarray | None = None,
        strike_prob: np.ndarray | None = None,
    ) -> list[NoteEvent]:
        """Consume the states of all keys for one frame.

        `energy_db`, if given, is the level in dB of each key's partials in
        the newest audio: shape (partials, NUM_KEYS), or (NUM_KEYS,) for one.
        Give the same shape every time.

        `strike_prob`, if given, is the model's probability, per key, that
        the key was struck in this frame (onset plus re-onset). Without it
        no strike is ever ignored.
        """
        energy = None
        if energy_db is not None and self.release_drop_db is not None:
            energy = np.atleast_2d(energy_db)
            self._recent_db.append(energy)
            if self._tracked is None:
                self._peak_db = np.full(energy.shape, -np.inf)
                self._base_db = np.full(energy.shape, -np.inf)
                self._tracked = np.zeros(energy.shape, dtype=bool)

        events: list[NoteEvent] = []
        struck = (states == STATE_ONSET) | (states == STATE_REONSET)
        struck_lately = struck | self._struck_before
        self._struck_before = struck
        active = (states != STATE_OFF) | self._on | self._pending
        for k in np.flatnonzero(active):
            state = int(states[k])
            midi = int(k) + MIN_MIDI

            if state == STATE_ONSET or state == STATE_REONSET:
                reason = self._doubtful_strike(k, strike_prob, struck_lately)
                if reason:
                    self.ignored[reason] += 1
                    if self._on[k] or self._pending[k]:
                        self._age[k] += 1  # the note goes on as if sustained
                        if self._pending[k] and self._age[k] >= self.min_note_blocks:
                            self._pending[k] = False
                            self._on[k] = True
                            events.append(NoteEvent("on", midi))
                    continue
                restruck = bool(self._on[k])
                if restruck:
                    self._on[k] = False
                    events.append(NoteEvent("off", midi))
                    self.off_reasons["restrike"] += 1
                self._age[k] = 1
                self._faded[k] = 0
                self._kept[k] = False
                self._measure_strike(k, restruck)
                if self.min_note_blocks <= 1:
                    self._on[k] = True
                    events.append(NoteEvent("on", midi))
                else:
                    self._pending[k] = True
                continue

            if not (self._on[k] or self._pending[k]):
                continue  # sustain/offset of a note already ended here
            if state != STATE_SUSTAIN and not self._kept[k]:
                # The model says the note is over. Believe it unless the
                # note is still about as loud as when it was struck.
                self._kept[k] = self._still_strong(k, energy)
                if not self._kept[k]:
                    if self._on[k]:
                        self._on[k] = False
                        events.append(NoteEvent("off", midi))
                        self.off_reasons["model"] += 1
                    self._pending[k] = False
                    continue

            self._age[k] += 1
            if self._pending[k]:
                if self._age[k] >= self.min_note_blocks:
                    self._pending[k] = False
                    self._on[k] = True
                    events.append(NoteEvent("on", midi))
                continue
            reason = self._release_reason(k, energy)
            if reason:
                self._on[k] = False
                events.append(NoteEvent("off", midi))
                self.off_reasons[reason] += 1
        return events

    def _doubtful_strike(
        self, k: int, strike_prob: np.ndarray | None, struck_lately: np.ndarray
    ) -> str | None:
        """Why the model's strike on key k should be ignored, if it should."""
        if strike_prob is None:
            return None
        p = float(strike_prob[k])
        if self._on[k] or self._pending[k]:
            # The network can split one attack across consecutive blocks,
            # even putting an offset between its two guesses. The flux
            # window still contains the original attack at that point.
            if (
                self.restrike_min_prob is not None
                and p < self.restrike_min_prob
                and self._tracked is not None
                and (self._age[k] == 1 or (self._kept[k] and self._age[k] <= 3))
            ):
                self._kept[k] = False  # the model has resumed support
                return "restrike"
            if (
                self.restrike_min_prob is not None
                and p < self.restrike_min_prob
                and (struck_lately[:k].any() or struck_lately[k + 1 :].any())
                and self._attack_db(k) < self.restrike_attack_db
            ):
                return "restrike"
            return None
        if self.harmonic_min_prob is not None and p < self.harmonic_min_prob:
            for step in _HARMONIC_STEPS:
                if k - step >= 0 and struck_lately[k - step]:
                    return "harmonic"
        return None

    def _attack_db(self, k: int) -> float:
        """How sharply key k's partials rose in the newest frames: for each
        of the newest _ATTACK_FRAMES frames, the rise of each partial above
        its lowest level in the _FLUX_FRAMES frames before, summed over the
        partials; the largest such sum. Infinite when there is nothing to
        measure with."""
        if self._tracked is None or len(self._recent_db) < _FLUX_FRAMES + 1:
            return np.inf
        frames = np.stack(self._recent_db)[:, :, k]  # (frames, partials)
        frames = frames[:, np.isfinite(frames).all(axis=0)]
        if frames.shape[1] == 0:
            return np.inf
        best = 0.0
        for t in range(max(_FLUX_FRAMES, len(frames) - _ATTACK_FRAMES), len(frames)):
            rise = frames[t] - frames[t - _FLUX_FRAMES : t].min(axis=0)
            best = max(best, float(rise.clip(min=0.0).sum()))
        return best

    def _measure_strike(self, k: int, restruck: bool) -> None:
        if self._tracked is None:
            return  # no energy has been supplied
        if not self._recent_db:
            self._tracked[:, k] = False
            return
        frames = np.stack(self._recent_db)[:, :, k]  # (frames, partials)
        attack = frames[-_ATTACK_FRAMES:]
        before = frames[:-_ATTACK_FRAMES]
        peaks = attack.max(axis=0)
        if restruck and self._tracked[:, k].any():
            # Struck again while on: the key was ringing just before, so the
            # floor measured before its first strike still stands.
            self._peak_db[:, k] = peaks
            return
        bases = before.mean(axis=0) if len(before) else np.full(len(peaks), -np.inf)
        self._peak_db[:, k] = peaks
        self._base_db[:, k] = bases
        with np.errstate(invalid="ignore"):
            self._tracked[:, k] = np.isfinite(peaks) & (peaks - bases >= _PROMINENCE_DB)

    def _still_strong(self, k: int, energy: np.ndarray | None) -> bool:
        if energy is None or self.keep_db is None:
            return False
        tracked = self._tracked[:, k]
        change = energy[tracked, k] - self._peak_db[tracked, k]
        # A brief offset during the attack often catches the transient
        # settling. Allow another 3 dB through the first 96 ms only.
        margin = self.keep_db + (3.0 if self._age[k] <= 3 else 0.0)
        strong = change > -margin
        if self._age[k] > _ATTACK_FRAMES:
            strong &= change <= _MAX_DECAY_RISE_DB
        return bool(strong.any())

    def _release_reason(self, k: int, energy: np.ndarray | None) -> str | None:
        if self.max_note_blocks is not None and self._age[k] > self.max_note_blocks:
            return "timeout"
        if energy is None:
            return None
        tracked = self._tracked[:, k]
        if not tracked.any():
            return None  # the attack did not show; nothing to go by
        peak = self._peak_db[tracked, k]
        threshold = peak - self.release_drop_db
        if self.release_floor_db is not None:
            # During early decay, ringing from earlier notes can
            # inflate the pre-strike floor. While the model agrees, wait
            # until closer to that floor before overriding its sustain.
            floor = self.release_floor_db
            if not self._kept[k] and self._age[k] * BLOCK_SECONDS <= 0.8:
                floor = min(floor, 4.0)
            near_floor = np.minimum(self._base_db[tracked, k] + floor, peak - _PROMINENCE_DB)
            threshold = np.maximum(threshold, near_floor)
        gone = energy[tracked, k] < threshold
        if self._kept[k] and self._age[k] > _ATTACK_FRAMES:
            # Recheck support after a rescue. A different key can take
            # over the same band later, keeping a bar up for seconds.
            change = energy[tracked, k] - peak
            if (change > _MAX_DECAY_RISE_DB).any():
                return "energy"
            if (change < -16.0).all():
                gone[:] = True
        if gone.any() if self._kept[k] else gone.all():
            self._faded[k] += 1
        else:
            self._faded[k] = 0
        return "energy" if self._faded[k] >= self.release_hold_blocks else None

    def all_off(self) -> list[NoteEvent]:
        """End every note that is on and forget pending strikes.

        The recent energies are kept: they are from the quiet that led here,
        which is the right "before" for the first strike after waking up.
        """
        events = [NoteEvent("off", midi) for midi in self.notes_on]
        self.off_reasons["silence"] += len(events)
        self._on[:] = False
        self._pending[:] = False
        self._struck_before[:] = False
        return events


def key_band_masks(n_partials: int = 3, cents: float = 60.0) -> np.ndarray:
    """(n_partials, NUM_KEYS, N_MELS) masks: the mel bands of each key's partials.

    Partial p of a key selects the mel band nearest to p times the key's
    frequency, plus any band whose centre is within `cents` of it. Partials
    above the mel range select nothing.
    """

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    n_mels = amt_constants.N_MELS
    edges = mel_to_hz(
        np.linspace(hz_to_mel(amt_constants.MEL_FMIN), hz_to_mel(amt_constants.MEL_FMAX), n_mels + 2)
    )
    centres = edges[1:-1]
    masks = np.zeros((n_partials, NUM_KEYS, n_mels), dtype=bool)
    for k in range(NUM_KEYS):
        f0 = 440.0 * 2.0 ** ((k + MIN_MIDI - 69) / 12.0)
        for p in range(n_partials):
            f = f0 * (p + 1)
            if f > centres[-1]:
                break
            masks[p, k, int(np.argmin(np.abs(centres - f)))] = True
            masks[p, k] |= np.abs(1200.0 * np.log2(centres / f)) <= cents
    return masks


_KEY_BANDS = key_band_masks()
_NEPER_TO_DB = 20.0 / np.log(10.0)


def _tonal_attack(mel: np.ndarray) -> bool:
    """Reject flat broadband hiss mistaken for a strike at stream startup.

    The model's input is log magnitude. Peak above the median in any one
    attack frame works across input gains, including near digital silence.
    """
    attack = mel[:, -_ATTACK_FRAMES:]
    contrast = attack.max(axis=0) - np.median(attack, axis=0)
    return bool(contrast.max() * _NEPER_TO_DB >= 12.0)


# --------------------------------------------------------------------------
# the detector


class OnlineAmtDetector:
    """Streaming piano note detector. One instance per audio stream.

    All tunables are keyword arguments, to be set against the real
    microphone. See the module docstring for what they are up against.

    silence_threshold
        The model's silence gate. Peak-to-peak amplitude (full scale is 2.0)
        of the last 320 ms of audio, after `input_gain`, below which a block
        counts as quiet. 0 disables the gate. online_amt itself uses 0.05,
        which can cut held notes short on quiet input.
    silence_patience
        How many quiet blocks in a row (32 ms each) put the model to sleep.
        While it sleeps every note is off and no inference runs; it wakes
        with the first block that is not quiet, or a quiet attack well
        above the preceding background.
    preview_min_prob
        Offer a one-block preview for strikes this probable. The preview
        does not advance the model or change the confirmed events returned
        by feed. None disables it, as does requiring multiple note blocks.
    max_note_seconds
        A note still on after this long is ended regardless. None disables.
    min_note_blocks
        Blocks a struck key must keep sounding before its `on` is sent. 1
        sends it at once. Each extra block delays every note-on by 32 ms and
        suppresses notes the model drops within that time.
    release_drop_db
        A partial of a note (the mel bands at 1, 2 and 3 times the key's
        frequency are followed) counts as faded once it is this far below
        its level at the attack. A note the model is still sustaining is
        ended when all its partials have faded. None turns all use of energy
        off (`keep_db` too) and leaves note ends to the model, the silence
        gate and `max_note_seconds`.
    release_floor_db
        A partial also counts as faded once it is back within this many dB
        of what was in its band just before the key was struck (and at least
        20 dB below its attack). This is what ends notes when the noise floor
        is less than `release_drop_db` below the note. For the first 800 ms
        of model sustain this margin is capped at 4 dB. None disables it.
    release_hold_blocks
        How many blocks in a row the partials must stay faded.
    keep_db
        If the model ends a note while one of its partials is still within
        this many dB of its level at the attack, the note is kept on, and
        ended when the first of its partials fades. The first 96 ms get an
        extra 3 dB of leeway. After the attack a rescue ends if another
        sound pushes a partial over 8 dB above its peak or all partials
        stay 16 dB below their peaks. None always takes the model's word.
    restrike_min_prob
        A strike the model reports on a key that is already on is ignored,
        and the note goes on, when all of these hold: the model gives the
        strike (onset plus re-onset) a probability below this; another key
        is struck in the same or the previous block; and the key's partials
        rose by less than `restrike_attack_db` in the last few blocks. Such
        strikes are mostly the model reacting to another key's attack.
        Consecutive doubtful hits and doubtful repeats within 96 ms of a
        strike rescued from a premature offset are also ignored. None
        disables, and so does `release_drop_db=None` (no energy to measure
        the rise with).
    restrike_attack_db
        The rise, in dB summed over the key's partials, that counts as a new
        attack: each partial's level in a block minus its lowest level in the
        three blocks before, the largest sum over the last five blocks.
    harmonic_min_prob
        A strike the model reports on a key that is off is ignored, and no
        note started, when the model gives it a probability below this and
        the key an octave or a twelfth below is struck in the same or the
        previous block: the new key's pitch is then most likely an overtone
        of the lower one. A real octave played together also comes with a
        doubt-free strike nearly always. None disables.
    input_gain
        Linear gain applied to the audio before anything else. The result is
        clipped to [-1, 1].
    """

    name = "online_amt"

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        silence_threshold: float = 0.01,
        silence_patience: int = 100,
        preview_min_prob: float | None = 0.9,
        max_note_seconds: float | None = 30.0,
        min_note_blocks: int = 1,
        release_drop_db: float | None = 40.0,
        release_floor_db: float | None = 10.0,
        release_hold_blocks: int = 3,
        keep_db: float | None = 3.0,
        restrike_min_prob: float | None = 0.6,
        restrike_attack_db: float = 15.0,
        harmonic_min_prob: float | None = 0.7,
        input_gain: float = 1.0,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.silence_threshold = float(silence_threshold)
        self.silence_patience = int(silence_patience)
        if preview_min_prob is not None and not 0 < preview_min_prob <= 1:
            raise ValueError("preview_min_prob must be in (0, 1] or None")
        self.preview_min_prob = preview_min_prob if min_note_blocks == 1 else None
        self.input_gain = float(input_gain)

        self._model = load_model(self.model_path)
        self._tracker = NoteTracker(
            min_note_blocks=min_note_blocks,
            max_note_blocks=(
                None if max_note_seconds is None else max(1, round(max_note_seconds / BLOCK_SECONDS))
            ),
            release_drop_db=release_drop_db,
            release_floor_db=release_floor_db,
            release_hold_blocks=release_hold_blocks,
            keep_db=keep_db,
            restrike_min_prob=restrike_min_prob,
            restrike_attack_db=restrike_attack_db,
            harmonic_min_prob=harmonic_min_prob,
        )
        # `feed` is called from executor threads. Calls for one stream arrive
        # one at a time, but not always on the same thread; the lock makes
        # that an invariant rather than an assumption about the caller.
        self._lock = threading.Lock()
        self._start_stream()

    def _start_stream(self) -> None:
        # All streaming state (audio and mel buffers, cached CNN activations,
        # LSTM state, previous output) lives in this per-instance object.
        transcriber = OnlineTranscriber(self._model, return_roll=True)
        transcriber.inten_threshold = self.silence_threshold
        transcriber.patience = self.silence_patience
        self._transcriber = transcriber
        self._tracker.reset()
        self._blocks_seen = 0
        self.preview_midis: list[int] = []

    def reset(self) -> None:
        with self._lock:
            self._start_stream()

    @property
    def off_reasons(self) -> dict[str, int]:
        """How many notes each mechanism has ended since the last reset."""
        return dict(self._tracker.off_reasons)

    def feed(self, block: np.ndarray) -> list[NoteEvent]:
        audio = np.asarray(block, dtype=np.float32)
        if audio.shape != (BLOCK,):
            raise ValueError(f"expected {BLOCK} samples, got shape {audio.shape}")
        # The model asserts its input lies in [-1, 1].
        audio = np.clip(np.nan_to_num(audio * self.input_gain), -1.0, 1.0)

        with self._lock:
            transcriber = self._transcriber
            self.preview_midis = []
            self._blocks_seen += 1
            strike_prob = self._step(audio)

            if strike_prob is None:
                # Silence gate: the model did not run for this block. Its
                # state is left as it was, as online_amt does. (Zeroing the
                # LSTM state here was tried and made things worse: the first
                # strike after waking came with phantom notes.) Keys it still
                # holds in `sustain` on waking are ignored by the tracker
                # until they are struck again.
                return self._tracker.all_off()

            states = transcriber.prev_output[0, 0].numpy()
            mel = transcriber.mel_buffer[0].numpy()
            if (states >= STATE_ONSET).any() and not _tonal_attack(mel):
                # Keep the actual recurrent state intact. The tracker should
                # neither start a new note nor break an existing one here.
                states = np.where(states >= STATE_ONSET, STATE_SUSTAIN, states)
            if self.preview_min_prob is not None:
                self.preview_midis = self._preview(self.preview_min_prob)
            newest_mel = mel[:, -1]
            energy_db = np.where(_KEY_BANDS, newest_mel, -np.inf).max(axis=2) * _NEPER_TO_DB
            # At startup the zero-padded history makes even weak room
            # noise look like an attack. Reject doubtful strikes near the
            # noise floor only until the audio buffer has filled.
            if self._blocks_seen * BLOCK <= transcriber.audio_buffer.shape[1]:
                weak = (energy_db.max(axis=0) < -40.0) & (strike_prob < 0.7)
                states = np.where((states >= STATE_ONSET) & weak, STATE_SUSTAIN, states)
            return self._tracker.update(states, energy_db, strike_prob)

    @torch.no_grad()
    def _preview(self, threshold: float) -> list[int]:
        """Estimate the next model frame without consuming any future audio.

        Repeat the most recent mel frame in place of the missing one. Run
        the full convolution on this short window to leave the streaming
        caches untouched and discard the speculative recurrent state.
        """
        t = self._transcriber
        mel = t.mel_buffer.transpose(-1, -2)
        window = torch.cat((mel[:, 1:], mel[:, -1:]), dim=1)
        features = t.model.acoustic_model(window)
        probs, _ = t.model.lm_model_step(features, t.hidden, t.prev_output)
        strike = probs[0, 0, :, STATE_ONSET : STATE_REONSET + 1].sum(-1).numpy()
        keys = np.flatnonzero(strike >= threshold)
        if not keys.size or not _tonal_attack(t.mel_buffer[0].numpy()):
            return []
        return (keys + MIN_MIDI).tolist()

    def _step(self, audio: np.ndarray) -> np.ndarray | None:
        """Run one block through the model as OnlineTranscriber.inference
        does, but keep the probabilities it throws away.

        Returns, per key, the probability that it was struck in this frame
        (onset plus re-onset, before online_amt doubles both to favour
        strikes), or None when the silence gate kept the model from running.
        """
        t = self._transcriber
        with torch.no_grad():
            t.update_buffer(audio)
            t.switch_on_or_off()
            if t.num_under_thr > t.patience:
                # A soft attack after a rest may be below the absolute sleep
                # threshold throughout. Wake on a 12 dB rise over the prior
                # 288 ms, with a floor to ignore quantisation noise.
                before = t.audio_buffer[0, :-BLOCK].numpy()
                if np.mean(audio**2) <= max(1e-8, 16 * np.mean(before**2)):
                    return None
                t.num_under_thr = 0
            t.update_mel_buffer()
            acoustic_out = t.update_acoustic_out(t.mel_buffer.transpose(-1, -2))
            probs, t.hidden = t.model.lm_model_step(acoustic_out, t.hidden, t.prev_output)
            strike = (probs[0, 0, :, STATE_ONSET] + probs[0, 0, :, STATE_REONSET]).numpy()
            probs[0, 0, :, STATE_ONSET : STATE_REONSET + 1] *= 2
            t.prev_output = probs.argmax(dim=3)
        return strike
