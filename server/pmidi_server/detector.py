"""Detector interface. FROZEN CONTRACT.

A detector is a stateful stream processor: it is fed consecutive audio blocks
and returns the note events that those blocks caused. One detector instance
serves one WebSocket connection.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .protocol import NoteEvent


class Detector(Protocol):
    #: Short identifier reported to the page in the hello message.
    name: str

    def feed(self, block: np.ndarray) -> list[NoteEvent]:
        """Consume one block (float32, shape (BLOCK,), mono, SAMPLE_RATE Hz).

        Returns the note-on / note-off events produced by this block, in
        order. A note that is on must eventually be turned off, and `on` is
        never emitted for a note that is already on.
        """
        ...

    def reset(self) -> None:
        """Forget all streaming state, as if freshly constructed."""
        ...
