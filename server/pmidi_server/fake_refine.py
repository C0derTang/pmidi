"""Scripted refiner that ignores the audio. Goes with FakeDetector (which has
no detection lag, so its reconciler runs with lag=0).

Every PERIOD blocks it reports what FakeDetector plays, except that it
corrects two things, so that the page sees both kinds of correction:

* E4 in the closing chord was not played: the page is told to retract it;
* C5 was played between E4 and G4 and the live detector missed it: the page
  is sent it about a second late.

Spans are SPAN blocks long and reported DELAY blocks after they end. Notes
that cross a span boundary get their end in a later span, as a real refiner
reports them.
"""

from __future__ import annotations

import numpy as np

from .fake_detector import PERIOD
from .refine import RefinedNote, RefinedSpan

SPAN = 8
DELAY = 32

#: (midi, onset, offset) within each period.
SCRIPT: tuple[tuple[int, int, int], ...] = (
    (60, 0, 12),
    (64, 16, 28),
    (72, 20, 26),  # missed live: added late
    (67, 32, 44),
    (48, 48, 60),
    (60, 48, 60),
    (67, 48, 60),
    # (64, 48, 60) was played live but not here: retracted
)


def span_of(start: int, end: int, final: bool = False) -> RefinedSpan:
    """The scripted span [start, end). `final` closes notes still sounding."""
    onsets: list[RefinedNote] = []
    offsets: list[tuple[int, int]] = []
    for base in range((start // PERIOD) * PERIOD, end, PERIOD):
        for midi, a, z in SCRIPT:
            onset, offset = base + a, base + z
            if start <= onset < end:
                known = offset if offset < end else (end if final else None)
                onsets.append(RefinedNote(midi, onset, known, velocity=64))
            elif onset < start and start <= offset < end:
                offsets.append((midi, offset))
            elif final and onset < start and offset >= end:
                offsets.append((midi, max(start, end - 1)))
    onsets.sort(key=lambda n: (n.onset, n.midi))
    offsets.sort(key=lambda o: (o[1], o[0]))
    return RefinedSpan(start, end, tuple(onsets), tuple(offsets))


class FakeRefiner:
    name = "fake"

    def __init__(self) -> None:
        self.reset()

    def feed(self, block: np.ndarray) -> list[RefinedSpan]:
        self._count += 1
        spans = []
        while self._decided + SPAN + DELAY <= self._count:
            spans.append(span_of(self._decided, self._decided + SPAN))
            self._decided += SPAN
        return spans

    def flush(self) -> list[RefinedSpan]:
        spans = []
        while self._decided + SPAN < self._count:
            spans.append(span_of(self._decided, self._decided + SPAN))
            self._decided += SPAN
        if self._decided < self._count:
            spans.append(span_of(self._decided, self._count, final=True))
            self._decided = self._count
        return spans

    def reset(self) -> None:
        self._count = 0
        self._decided = 0

    def close(self) -> None:
        pass
