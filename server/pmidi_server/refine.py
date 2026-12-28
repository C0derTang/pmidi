"""Second-pass note refinement interface. SHARED CONTRACT.

The live detector (online_amt) decides each note about 160 ms after its key
is struck and is wrong now and then. A refine detector runs a slower, more
accurate offline model (the Kong et al. note network with the weights of
Edwards et al. 2024, trained with room, noise and EQ augmentation) over a
sliding window of the same audio, and some seconds later says what was
really played. A reconciler compares the two and corrects what the page was
told: it retracts live notes the refiner does not confirm, adds notes the
live detector missed, and ends notes the live detector let hang on.

Positions. Every position here is a block index: the number of blocks fed to
the refine detector since it was constructed or last reset, counting from 0.
Block i covers samples [i * BLOCK, (i + 1) * BLOCK) of that stream. The
server maps block indices back to the page's sequence numbers.

Implemented by `refine_detector.RefineDetector` (the model) and consumed by
`reconcile.Reconciler`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class RefinedNote:
    midi: int
    #: Block in which the refiner places the onset.
    onset: int
    #: Block in which the note ends, or None if it is still sounding at the
    #: end of the span that reported it (a later span will give its end).
    offset: int | None = None
    #: MIDI velocity estimate, 0..127, or None if not available.
    velocity: int | None = None


@dataclass(frozen=True)
class RefinedSpan:
    """The refiner's final word on blocks [start, end).

    Spans arrive in order and tile the stream without gaps or overlaps
    (each span's `start` is the previous span's `end`; the first starts at
    0), except that after `reset` numbering starts again at 0.

    `onsets`: every note whose onset lies in [start, end), with its offset if
    that is also known by `end`.
    `offsets`: (midi, block) for notes reported in an EARLIER span with
    offset None, whose end now lies in [start, end).
    Anything the refiner reports is final; it never revises a span.

    `skipped`: the refiner did not hear these blocks (it fell behind and
    dropped audio). Such a span has no onsets and says nothing about what
    was played: live notes struck in it are neither confirmed nor retracted.
    """

    start: int
    end: int
    onsets: tuple[RefinedNote, ...] = ()
    offsets: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    skipped: bool = False


class Refiner(Protocol):
    #: Short identifier, e.g. "kong-edwards".
    name: str

    def feed(self, block: np.ndarray) -> list[RefinedSpan]:
        """Consume one block (float32, shape (BLOCK,), mono, SAMPLE_RATE Hz).

        Must return within a couple of milliseconds: the model runs on the
        refiner's own thread, and this returns whatever spans have been
        decided since the last call (often none).
        """
        ...

    def flush(self) -> list[RefinedSpan]:
        """End of stream (offline tools only): decide everything fed so far,
        blocking until done, and close notes still sounding at the end."""
        ...

    def reset(self) -> None:
        """Forget all streaming state; block numbering restarts at 0."""
        ...

    def close(self) -> None:
        """Release threads and other resources. The instance is not used again."""
        ...
