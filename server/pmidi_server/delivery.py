"""Speculative display without feeding predictions back into either detector."""

from __future__ import annotations

from collections.abc import Iterable

from .protocol import NoteEvent, note_message, retract_message
from .reconcile import OutEvent


class NoteDelivery:
    """Own the provisional events for exactly one connection and one hop.

    The refiner sees only the regular output. Its original (key, seq) pairs
    therefore still identify notes that first appeared as predictions.
    """

    def __init__(self) -> None:
        self._active: dict[int, int] = {}
        self._pending: dict[int, int] = {}

    def send(
        self, seq: int, events: list[OutEvent], previews: Iterable[int]
    ) -> list[str]:
        """Here OutEvent.block has already been mapped to the page's seq."""
        messages = []
        # Resolve the preceding prediction before replaying any other event
        # for its key. A gap cannot confirm a prediction for the missing seq.
        confirmations = {
            e.midi for e in events
            if e.kind == "on" and e.block == seq and self._pending.get(e.midi) == seq
        }
        for midi, expected in self._pending.items():
            if midi not in confirmations:
                messages.append(retract_message(midi, expected))
                del self._active[midi]
        self._pending.clear()

        for event in events:
            midi, at = event.midi, event.block
            if event.kind == "retract":
                if self._active.get(midi) == at:
                    del self._active[midi]
                messages.append(retract_message(midi, at))
                continue
            if event.kind == "on":
                if at == seq and midi in confirmations:
                    confirmations.remove(midi)
                    continue
                self._active[midi] = at
            else:
                self._active.pop(midi, None)
            messages.append(note_message(NoteEvent(event.kind, midi), at, decision_seq=seq))

        # Never speculate a re-strike. It would require ending a real bar
        # before the detector had confirmed a second attack.
        next_seq = (seq + 1) & 0xFFFFFFFF
        for midi in previews:
            if midi not in self._active:
                self._active[midi] = self._pending[midi] = next_seq
                messages.append(note_message(NoteEvent("on", midi), next_seq, decision_seq=seq, early=True))
        return messages
