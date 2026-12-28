"""Scripted detector that ignores the audio. For building and testing the page
without the model.

The script loops every PERIOD blocks (about 2 s):
    C4, E4, G4 one after another, then a C major chord with C3 in the bass.
"""

from __future__ import annotations

import numpy as np

from .protocol import NoteEvent

PERIOD = 64

# block index within the period -> events
SCRIPT: dict[int, list[NoteEvent]] = {
    0: [NoteEvent("on", 60)],
    12: [NoteEvent("off", 60)],
    16: [NoteEvent("on", 64)],
    28: [NoteEvent("off", 64)],
    32: [NoteEvent("on", 67)],
    44: [NoteEvent("off", 67)],
    48: [NoteEvent("on", m) for m in (48, 60, 64, 67)],
    60: [NoteEvent("off", m) for m in (48, 60, 64, 67)],
}


class FakeDetector:
    name = "fake"

    def __init__(self) -> None:
        self._count = 0

    def feed(self, block: np.ndarray) -> list[NoteEvent]:
        events = SCRIPT.get(self._count % PERIOD, [])
        self._count += 1
        return list(events)

    def reset(self) -> None:
        self._count = 0
