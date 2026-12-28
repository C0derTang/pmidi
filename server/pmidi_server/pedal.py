"""Sustain-pedal detector interface. FROZEN CONTRACT.

A pedal detector is fed the same consecutive audio blocks as the note
detector and reports when the sustain pedal goes down and comes up. One
instance serves one WebSocket connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .protocol import NoteKind


@dataclass(frozen=True)
class PedalEvent:
    #: "on" = the pedal went down, "off" = it came up.
    kind: NoteKind
    #: How many blocks before the block being fed the change happened in the
    #: audio. The server reports it to the page as `seq - blocks_ago`.
    blocks_ago: int = 0


class PedalDetector(Protocol):
    #: Short identifier reported to the page in the hello message.
    name: str

    def feed(self, block: np.ndarray) -> list[PedalEvent]:
        """Consume one block (float32, shape (BLOCK,), mono, SAMPLE_RATE Hz).

        Must return within a couple of milliseconds: it is called in line
        with note detection, once per 32 ms block. An implementation whose
        model is slower than that does the heavy work on its own thread and
        returns here whatever has been decided since the last call.

        Events alternate, starting with "on": "on" is never reported while
        the pedal is already down, nor "off" while it is up.
        """
        ...

    def reset(self) -> None:
        """Forget all streaming state, as if freshly constructed."""
        ...

    def close(self) -> None:
        """Release threads and other resources. The instance is not used again."""
        ...
