"""Wire protocol between the web page and the note-detection server.

FROZEN CONTRACT. Mirrored by web/src/protocol.ts; change both or neither.

Page -> server (binary frame):
    uint32 little-endian sequence number, then BLOCK float32 little-endian
    samples of mono audio at SAMPLE_RATE.

Server -> page (text frame, JSON):
    {"type": "hello", "sampleRate": 16000, "block": 512, "detector": "<name>",
     "pedal": "<name>" | null, "refine": "<name>" | null}
    {"type": "note", "kind": "on" | "off", "midi": 21..108, "seq": <uint32>}
    {"type": "retract", "midi": 21..108, "seq": <uint32>}
    {"type": "pedal", "kind": "on" | "off", "seq": <uint32>}

`seq` on a note message is the sequence number of the audio block the event
is dated at. For notes from the live detector that is the block whose
processing produced the event. When the server runs a refiner (`refine` in
hello names it; null when there is none), it also corrects what it said
earlier, a second or two late:

* when the client requests /ws?predict=1, an early note-on may name
  the next block. Its 'early' flag is true and 'decisionSeq' is the block
  actually processed. The next block confirms it silently or retracts it.
  A historical note may also carry decisionSeq for latency measurements.
* a late add is an ordinary "on" and later "off" whose seq is a past block
  (where the refiner places the note);
* a late end is an ordinary "off" whose seq is a past block;
* "retract" means the note-on of key `midi` with this `seq` never happened:
  remove its bar, whether it is still on or has already ended. No "off"
  follows a retracted note-on. `seq` is the one the "on" carried.

Stream invariants, per key: "on" only while the key is off, "off" only while
it is on, every "on" eventually followed by "off" or "retract", and
"retract" only for an "on" that was sent and not already retracted. A
retracted (midi, seq) can be sent "on" again afterwards: that is a new note
(the server does this to redraw a bar cut short where a missed re-strike
begins).

`seq` on a pedal message is the block during which the sustain pedal went
down ("on") or came up ("off"), which is usually some blocks before the one
that was being processed when it was noticed.
`pedal` in hello names the pedal detector, or is null when there is none.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Literal

import numpy as np

SAMPLE_RATE = 16000
BLOCK = 512
MIN_MIDI = 21  # A0
MAX_MIDI = 108  # C8
NUM_KEYS = MAX_MIDI - MIN_MIDI + 1

_HEADER = struct.Struct("<I")
BLOCK_BYTES = _HEADER.size + BLOCK * 4

NoteKind = Literal["on", "off"]


@dataclass(frozen=True)
class NoteEvent:
    kind: NoteKind
    midi: int


def encode_block(seq: int, samples: np.ndarray) -> bytes:
    """Pack one audio block the way the page does. Used by tests and tools."""
    samples = np.asarray(samples, dtype="<f4")
    if samples.shape != (BLOCK,):
        raise ValueError(f"expected {BLOCK} samples, got shape {samples.shape}")
    return _HEADER.pack(seq & 0xFFFFFFFF) + samples.tobytes()


def decode_block(data: bytes) -> tuple[int, np.ndarray]:
    """Unpack a binary frame into (seq, float32 samples of length BLOCK)."""
    if len(data) != BLOCK_BYTES:
        raise ValueError(f"expected {BLOCK_BYTES} bytes, got {len(data)}")
    (seq,) = _HEADER.unpack_from(data, 0)
    samples = np.frombuffer(data, dtype="<f4", offset=_HEADER.size).astype(np.float32)
    return seq, samples


def hello_message(detector: str, pedal: str | None = None, refine: str | None = None) -> str:
    return json.dumps(
        {
            "type": "hello",
            "sampleRate": SAMPLE_RATE,
            "block": BLOCK,
            "detector": detector,
            "pedal": pedal,
            "refine": refine,
        }
    )


def note_message(
    event: NoteEvent, seq: int, *, decision_seq: int | None = None, early: bool = False
) -> str:
    message = {"type": "note", "kind": event.kind, "midi": event.midi, "seq": seq}
    if decision_seq is not None:
        message["decisionSeq"] = decision_seq
    if early:
        message["early"] = True
    return json.dumps(message)


def retract_message(midi: int, seq: int) -> str:
    """The note-on of `midi` sent with `seq` never happened."""
    return json.dumps({"type": "retract", "midi": midi, "seq": seq & 0xFFFFFFFF})


def pedal_message(kind: NoteKind, seq: int) -> str:
    return json.dumps({"type": "pedal", "kind": kind, "seq": seq & 0xFFFFFFFF})
