"""Scripted pedal that ignores the audio. Goes with FakeDetector: the pedal is
down for the chord at the end of each loop.
"""

from __future__ import annotations

import numpy as np

from .fake_detector import PERIOD
from .pedal import PedalEvent

# block index within the period -> event. The "on" is noticed two blocks
# late on purpose, to exercise `blocks_ago`.
SCRIPT: dict[int, PedalEvent] = {
    50: PedalEvent("on", blocks_ago=2),
    62: PedalEvent("off"),
}


class FakePedalDetector:
    name = "fake"

    def __init__(self) -> None:
        self._count = 0

    def feed(self, block: np.ndarray) -> list[PedalEvent]:
        event = SCRIPT.get(self._count % PERIOD)
        self._count += 1
        return [event] if event else []

    def reset(self) -> None:
        self._count = 0

    def close(self) -> None:
        pass
