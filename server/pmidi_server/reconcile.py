"""Reconcile the live note stream with the refiner's later, better word.

The live detector (online_amt) reports a note-on some blocks after the key
was struck (`lag`, about 4.5 blocks) and is wrong now and then. A refiner
(see refine.py) reports, a second or two behind, final `RefinedSpan`s saying
what was really played. The `Reconciler` merges the two into the one stream
the page is sent:

* live events pass straight through, at once: live bars are never delayed;
* a live note-on whose strike (its block minus `lag`) lies in a decided span
  and that matches no refined onset (same key, onset within
  `onset_tolerance` blocks; one refined note confirms at most one live note)
  is retracted; its later live note-off is swallowed (`retract`);
* a refined note that no live note matched is added late: a note-on dated at
  its refined onset and a note-off at its refined offset, both in the past
  (`add`);
* a confirmed live note still on when its refined offset has passed is
  ended, dated at the refined offset, and its later live note-off swallowed
  (`end`). A recently closed bar with a substantial overrun can be redrawn
  shorter when its key is idle. A dropped soft note in the bass or middle
  register can be restored at its original onset if the refiner hears it
  continue and no newer bar intervenes.

Positions are block indices counted from 0 by both the live detector and the
refiner, which are fed the same blocks. The caller maps them to whatever the
page uses (app.py: the page's sequence numbers).

Matching is decided for an onset only once every possible partner on the
other side is known: all refined onsets up to `onset + tolerance` (the
refiner has decided that far) and all live notes whose strike could be that
early (the live detector has been fed `lag` blocks beyond it). Among those,
the ordered assignment pairs as many as possible, breaking ties by the
smallest total timing error. Corrections expire before the recording
deadline. A stalled refiner cannot build an unbounded queue or retract
live notes long after they were shown.

The output stream keeps these invariants, whatever the input:

* "on" only for a key that is off, "off" only for a key that is on, and a
  key left on is turned off by a later "off" or "retract" (once both inputs
  have ended it);
* "retract" only for a note-on that was passed (still on, or already ended)
  and not already retracted; no "off" follows a retract for that note-on.

A late add for a key that is on in the output waits until the key is off; an
added note is trimmed so as not to overlap another bar of its key, and left
out if nothing of it remains (or, with `add_max_delay`, if it is by then too
old to be worth showing). The exception (`split`) is an add that begins
inside a bar that has ended, most often a re-strike the live detector did
not hear: that bar is retracted and sent again cut short, so the same
(key, block) is sent "on" a second time, after its retract, as a new note.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from .protocol import NoteEvent
from .refine import RefinedNote, RefinedSpan

OutKind = Literal["on", "off", "retract"]


@dataclass(frozen=True)
class OutEvent:
    """One message for the page. `block` is the block index it is dated at:
    for "retract" the block of the note-on being retracted."""

    kind: OutKind
    midi: int
    block: int


@dataclass(eq=False)
class _Live:
    midi: int
    on: int  # block of the live note-on
    strike: float  # estimated block of the key strike: on - lag
    off: int | None = None  # block of the live note-off
    status: str = "pending"  # pending | confirmed | unconfirmed | retracted
    shown: bool = True  # on in the output stream now
    ended: bool = False  # the output ended it; swallow the live off
    ref: _Ref | None = None
    bar: list | None = None


@dataclass(eq=False)
class _Ref:
    midi: int
    onset: int
    offset: int | None
    velocity: int | None
    status: str = "pending"  # pending | matched | queued | added | dropped
    live: _Live | None = None
    shown: bool = False  # an added note, on in the output now
    bar: list | None = None


@dataclass
class _Key:
    """Per-key state of both inputs and the output."""

    live_open: _Live | None = None  # on in the live stream
    shown: _Live | _Ref | None = None  # on in the output
    pending_live: list[_Live] = field(default_factory=list)
    pending_ref: list[_Ref] = field(default_factory=list)
    open_refs: list[_Ref] = field(default_factory=list)  # refined, offset not yet known
    queue: list[_Ref] = field(default_factory=list)  # adds waiting for the key to be off
    watch: list[_Live] = field(default_factory=list)  # confirmed bars whose ends may change
    bars: list[list] = field(default_factory=list)  # [on, off | None, owner] of what was shown


def _forget_bar(key: _Key, bar: list | None) -> None:
    for i, b in enumerate(key.bars):
        if b is bar:
            del key.bars[i]
            return


def _settled(owner: _Live | _Ref) -> bool:
    """Whether a shown note's fate is decided, so that it can be redrawn
    without being retracted again later."""
    if isinstance(owner, _Live):
        return owner.status in ("confirmed", "unconfirmed")
    return owner.status == "added"


#: Bars older than this many blocks are forgotten (they only serve to trim
#: late adds, which are never this late).
_BAR_MEMORY = 1000


def _matches(key: _Key, tol: float) -> list[tuple[_Live, _Ref]]:
    """Ordered alignment of the few pending onsets of one key.

    Maximize the number of pairs, then minimize the sum of timing
    errors. Looking only at the nearest strike can steal the only possible
    match for the next onset. Keep the previous row and the current row.
    """
    if not key.pending_live or not key.pending_ref:
        return []
    previous = [(0, 0.0, [])] * (len(key.pending_ref) + 1)
    for live in key.pending_live:
        row = [previous[0]]
        for j, ref in enumerate(key.pending_ref):
            best = max(previous[j + 1], row[j], key=lambda score: score[:2])
            error = abs(live.strike - ref.onset)
            if error <= tol:
                count, score, pairs = previous[j]
                if (count + 1, score - error) > best[:2]:
                    best = (count + 1, score - error, pairs + [(live, ref)])
            row.append(best)
        previous = row
    return previous[-1][2]


class Reconciler:
    """Merge live note events with refined spans; see the module docstring.

    retract
        Retract live notes the refiner does not confirm.
    add
        Add refined notes no live note matched.
    end
        End confirmed live notes that are still on after their refined offset.
    lag
        Typical blocks from a key strike to the live note-on (online_amt:
        about 4.5). A live note's strike is taken to be its block minus this.
    onset_tolerance
        Blocks within which a live strike and a refined onset of the same key
        are the same note.
    shift
        Blocks added to every refined position before it is sent (late adds
        and ends). 0 dates them where the refiner puts the sound; `lag` dates
        them as the live detector would have.
    add_min_velocity
        Refined notes with a velocity below this are not added.
    add_min_blocks
        Refined notes shorter than this (when their end is known) are not
        added, nor added notes trimmed to shorter than this.
    add_max_delay
        A late add is left out if, when it could be sent, its end (or, while
        that is unknown, its start) is more than this many blocks in the past.
        None: no limit.
    correction_blocks
        Maximum age of an onset to add, retract or redraw. 70 blocks leave
        260 ms of the 2.5 s recording buffer for strike-time compensation,
        block completion and transport. None disables this deadline.
    split
        A late add that begins inside a bar that has already ended (most
        often a re-strike the live detector missed while it held the key's
        note on) retracts that bar and sends it again, ending where the
        added note begins, followed by the added note. Off: the added note
        begins where that bar ends instead (and is left out if nothing of it
        is left).
    """

    def __init__(
        self,
        *,
        retract: bool = True,
        add: bool = True,
        end: bool = True,
        lag: float = 4.5,
        onset_tolerance: float = 3.0,
        shift: int = 4,
        add_min_velocity: int | None = None,
        add_min_blocks: int = 2,
        add_max_delay: int | None = None,
        correction_blocks: int | None = 70,
        split: bool = True,
    ) -> None:
        if onset_tolerance < 0:
            raise ValueError("onset_tolerance must not be negative")
        if add_min_blocks < 1:
            raise ValueError("add_min_blocks must be at least 1")
        self.retract = bool(retract)
        self.add = bool(add)
        self.end = bool(end)
        self.lag = float(lag)
        self.onset_tolerance = float(onset_tolerance)
        self.shift = int(shift)
        self.add_min_velocity = add_min_velocity
        self.add_min_blocks = int(add_min_blocks)
        self.add_max_delay = add_max_delay
        if correction_blocks is not None and not 0 <= correction_blocks < math.inf:
            raise ValueError("correction_blocks must be finite and nonnegative")
        self.correction_blocks = correction_blocks
        self.split = bool(split)
        self.reset()

    def reset(self) -> None:
        self._keys: dict[int, _Key] = {}
        self._decided = 0  # the refiner has decided blocks [0, _decided)
        #: Block ranges the refiner did not hear: live notes there are kept.
        self._skipped: list[tuple[int, int]] = []
        self._block = -1
        #: What happened so far, for tuning and tests: confirmed, retracted,
        #: unconfirmed (would have been retracted), added, added_open (added
        #: with its end not yet known), not_added, dropped_add, ended, split,
        #: swallowed_off.
        self.stats: Counter[str] = Counter()

    # ------------------------------------------------------------------
    # the stream

    def step(
        self,
        block: int,
        live: list[NoteEvent] = (),
        spans: list[RefinedSpan] = (),
    ) -> list[OutEvent]:
        """Take the live events and refined spans that came out of feeding
        block `block`, and return what to send, in order."""
        if block < self._block:
            raise ValueError(f"block {block} comes before {self._block}")
        self._block = block
        out: list[OutEvent] = []
        for event in live:
            self._live_event(event, block, out)
        for span in spans:
            self._span(span, block, out)
        self._judge(block, self._decided, block + 1 - self.lag, out)
        self._settle(block, out)
        return out

    def finish(self, block: int, spans: list[RefinedSpan] = ()) -> list[OutEvent]:
        """End of stream (offline tools): take the refiner's last spans
        (`Refiner.flush`) and judge everything, at block `block`. Notes still
        on in the live stream stay on."""
        self._block = max(self._block, block)
        out: list[OutEvent] = []
        for span in spans:
            self._span(span, self._block, out)
        self._judge(self._block, math.inf, math.inf, out)
        self._settle(self._block, out)
        return out

    @property
    def notes_on(self) -> list[int]:
        """Keys on in the output stream."""
        return sorted(m for m, key in self._keys.items() if key.shown is not None)

    # ------------------------------------------------------------------

    def _key(self, midi: int) -> _Key:
        key = self._keys.get(midi)
        if key is None:
            key = self._keys[midi] = _Key()
        return key

    def _show_on(self, key: _Key, owner: _Live | _Ref, midi: int, at: int, out: list[OutEvent]) -> None:
        key.shown = owner
        owner.bar = [at, None, owner]
        key.bars.append(owner.bar)
        out.append(OutEvent("on", midi, at))

    def _show_off(self, key: _Key, owner: _Live | _Ref, midi: int, at: int, out: list[OutEvent]) -> None:
        assert key.shown is owner
        key.shown = None
        owner.shown = False
        at = max(at, owner.bar[0])
        owner.bar[1] = at
        out.append(OutEvent("off", midi, at))

    def _live_event(self, event: NoteEvent, block: int, out: list[OutEvent]) -> None:
        midi = event.midi
        key = self._key(midi)
        if event.kind == "on":
            if key.live_open is not None:
                # Not allowed by the Detector contract; end it as if it were.
                self._live_event(NoteEvent("off", midi), block, out)
            if isinstance(key.shown, _Ref):
                # An added note still open: a new strike ends it.
                ref = key.shown
                at = min(block, max(ref.bar[0] + 1, round(block - self.lag) + self.shift))
                self._show_off(key, ref, midi, at, out)
            elif isinstance(key.shown, _Live):  # cannot happen; keep the stream valid
                self._show_off(key, key.shown, midi, block, out)
            note = _Live(midi, block, block - self.lag)
            key.live_open = note
            key.pending_live.append(note)
            self._show_on(key, note, midi, block, out)
            return

        note = key.live_open
        if note is None:
            return  # an off for a note the live stream never turned on
        key.live_open = None
        note.off = block
        if note.shown:
            self._show_off(key, note, midi, block, out)
            # A repeated key can have off and on in the very same block.
            # Use the gap to deliver completed historical notes, before
            # the next live on would block them for another entire hold.
            if key.queue and key.queue[0].onset + self.shift < note.on:
                self._flush_adds(key, midi, block, out, before=note.on)
        else:
            self.stats["swallowed_off"] += 1

    def _span(self, span: RefinedSpan, block: int, out: list[OutEvent]) -> None:
        if span.skipped:
            self._skipped.append((span.start, span.end))
        for note in span.onsets:
            self._refined_onset(note)
        for midi, offset in span.offsets:
            key = self._key(midi)
            if not key.open_refs:
                continue
            ref = key.open_refs.pop(0)
            ref.offset = offset
            if ref.shown:
                at = min(block, max(ref.bar[0] + 1, offset + self.shift))
                self._show_off(key, ref, midi, at, out)
        self._decided = max(self._decided, span.end)

    def _refined_onset(self, note: RefinedNote) -> None:
        key = self._key(note.midi)
        ref = _Ref(note.midi, note.onset, note.offset, note.velocity)
        key.pending_ref.append(ref)
        if note.offset is None:
            key.open_refs.append(ref)

    # ------------------------------------------------------------------
    # matching

    def _judge(self, block: int, decided: float, live_known: float, out: list[OutEvent]) -> None:
        """Pair, retract and queue adds for every onset whose partners are all known.

        Refined onsets before `decided` are all known, and so are live notes
        whose strike is before `live_known`."""
        horizon = min(decided, live_known) - self.onset_tolerance
        extra = max(0.0, self.onset_tolerance + self.shift - self.lag)
        for key in self._keys.values():
            if not key.pending_live and not key.pending_ref:
                continue
            # At the deadline a matching refined onset can still have a
            # slightly newer stamp. Keep the live note as a match candidate
            # until even that stamp would be too old to add.
            while key.pending_live and self._expired(block, key.pending_live[0].on + extra):
                stale = key.pending_live.pop(0)
                stale.status = "unconfirmed"
                self.stats["unconfirmed"] += 1
            if not (
                (key.pending_live and key.pending_live[0].strike < horizon)
                or (key.pending_ref and key.pending_ref[0].onset < horizon)
            ):
                continue
            for live, ref in _matches(key, self.onset_tolerance):
                if min(live.strike, ref.onset) < horizon:
                    self._pair(key, live, ref)
            for live in key.pending_live:
                if live.status == "pending" and live.strike < horizon:
                    self._unconfirmed(key, live, out)
            for ref in key.pending_ref:
                if ref.status == "pending" and ref.onset < horizon:
                    self._unmatched_ref(key, ref)
            key.pending_live = [n for n in key.pending_live if n.status == "pending"]
            key.pending_ref = [r for r in key.pending_ref if r.status == "pending"]

    def _expired(self, block: int, onset: float) -> bool:
        return self.correction_blocks is not None and block - onset > self.correction_blocks

    def _pair(self, key: _Key, note: _Live, ref: _Ref) -> None:
        note.status = "confirmed"
        note.ref = ref
        ref.status = "matched"
        ref.live = note
        self.stats["confirmed"] += 1
        if self.end:
            key.watch.append(note)

    def _unheard(self, strike: float) -> bool:
        tol = self.onset_tolerance
        return any(start - tol <= strike < end + tol for start, end in self._skipped)

    def _unconfirmed(self, key: _Key, note: _Live, out: list[OutEvent]) -> None:
        if not self.retract or self._expired(self._block, note.on) or self._unheard(note.strike):
            note.status = "unconfirmed"
            self.stats["unconfirmed"] += 1
            return
        note.status = "retracted"
        self.stats["retracted"] += 1
        if note.shown:
            key.shown = None
            note.shown = False
        _forget_bar(key, note.bar)
        out.append(OutEvent("retract", note.midi, note.on))

    def _unmatched_ref(self, key: _Key, ref: _Ref) -> None:
        too_soft = (
            self.add_min_velocity is not None
            and ref.velocity is not None
            and ref.velocity < self.add_min_velocity
        )
        too_short = ref.offset is not None and ref.offset - ref.onset < self.add_min_blocks
        if not self.add or too_soft or too_short:
            ref.status = "dropped"
            self.stats["not_added"] += 1
            return
        ref.status = "queued"
        key.queue.append(ref)

    # ------------------------------------------------------------------
    # ends and late adds

    def _settle(self, block: int, out: list[OutEvent]) -> None:
        for midi, key in self._keys.items():
            if isinstance(key.shown, _Ref) and self._expired(block, self._decided):
                # An open correction relies entirely on subsequent spans.
                # If the worker stalls, close at the last supported time.
                self._show_off(key, key.shown, midi, min(block, self._decided + self.shift), out)
                self.stats["stalled_off"] += 1
            if key.watch:
                self._end_notes(key, midi, block, out)
            while key.queue and self._expired(block, key.queue[0].onset + self.shift):
                key.queue.pop(0).status = "dropped"
                self.stats["dropped_add"] += 1
            if key.queue and key.shown is None:
                self._flush_adds(key, midi, block, out)
            if key.bars and key.bars[0][1] is not None and key.bars[0][1] < block - _BAR_MEMORY:
                key.bars = [b for b in key.bars if b[1] is None or b[1] >= block - _BAR_MEMORY]

    def _end_notes(self, key: _Key, midi: int, block: int, out: list[OutEvent]) -> None:
        keep = []
        for note in key.watch:
            if not note.shown and self._expired(block, note.on):
                continue
            ref = note.ref
            offset = ref.offset
            if (
                self.retract and not note.shown and key.shown is None
                and ref.velocity is not None and ref.velocity <= 64 and midi <= 72
                and not any(bar[0] > note.on for bar in key.bars)
            ):
                # A soft strike can drop out almost immediately, including
                # when a false retrigger cut the first bar into two. Require
                # 160 ms of continued support. Loud and high notes often
                # leave long resonances here even after a real release.
                through = (offset if offset is not None else self._decided) + self.shift
                if min(block, through) - note.bar[1] >= 5:
                    # Transfer the original attack to the refined note.
                    # An open one ends on its offset or the next live strike,
                    # exactly like a late addition.
                    out.append(OutEvent("retract", midi, note.on))
                    _forget_bar(key, note.bar)
                    self._show_on(key, ref, midi, note.on, out)
                    ref.shown = True
                    if offset is not None:
                        self._show_off(key, ref, midi, min(block, through), out)
                    self.stats["extended"] += 1
                    continue
            if offset is None:
                keep.append(note)
                continue
            at = max(note.on + 1, offset + self.shift)
            if at > block:
                keep.append(note)
                continue
            if note.shown:
                note.ended = True
                self.stats["ended"] += 1
                self._show_off(key, note, midi, at, out)
            elif (
                self.retract and key.shown is None
                and note.bar[1] - at >= 3 + max(0, round(self.lag) - self.shift)
                and all(ref.onset + self.shift != at for ref in key.queue)
            ):
                # A clear overrun (96 ms beyond timestamp bias). Avoid double redraws
                # when an added restrike will already split this bar.
                self._shorten(key, note.bar, at, out)
                self.stats["shortened"] += 1
        key.watch = keep

    def _shorten(self, key: _Key, bar: list, stop: int, out: list[OutEvent]) -> None:
        owner = bar[2]
        out.append(OutEvent("retract", owner.midi, bar[0]))
        _forget_bar(key, bar)
        self._show_on(key, owner, owner.midi, bar[0], out)
        self._show_off(key, owner, owner.midi, stop, out)

    def _flush_adds(
        self, key: _Key, midi: int, block: int, out: list[OutEvent], before: int | None = None,
    ) -> None:
        key.queue.sort(key=lambda r: r.onset)
        while key.queue and key.shown is None:
            if before is not None and key.queue[0].onset + self.shift >= before:
                break
            ref = key.queue.pop(0)
            start = min(block, ref.onset + self.shift)
            stop = None if ref.offset is None else min(block, ref.offset + self.shift)
            if before is not None:
                stop = before if stop is None else min(before, stop)
            newest = start if stop is None else stop
            if self._expired(block, start) or (
                self.add_max_delay is not None and block - newest > self.add_max_delay
            ):
                ref.status = "dropped"
                self.stats["dropped_add"] += 1
                continue
            # Keep clear of the bars already drawn on this key: begin after
            # one it would start inside (or, with `split`, cut that one short
            # where it begins), and end where the next one begins.
            split = None
            for bar in sorted(key.bars, key=lambda b: b[0]):
                bar_on, bar_off = bar[0], bar[1]
                if bar_off is not None and bar_on <= start < bar_off:
                    if (
                        self.split and not self._expired(block, bar_on)
                        and start - bar_on >= self.add_min_blocks and _settled(bar[2])
                    ):
                        split = bar
                    else:
                        start = bar_off
                elif bar_on >= start and (stop is None or bar_on < stop):
                    stop = bar_on
                    break
            # A trim can push an open add past all the evidence for it.
            # Wait for enough of the tail to be heard, otherwise its next
            # span may immediately close a phantom one-block retrigger.
            if stop is None and start > ref.onset + self.shift and (
                self._decided + self.shift - start < self.add_min_blocks
            ):
                key.queue.insert(0, ref)
                break
            if stop is not None and stop - start < self.add_min_blocks:
                ref.status = "dropped"
                self.stats["dropped_add"] += 1
                continue
            if split is not None:
                # The page cannot shorten a bar that has ended; take it back
                # and draw it again, ending where this note is struck.
                self._shorten(key, split, start, out)
                self.stats["split"] += 1
            ref.status = "added"
            self.stats["added"] += 1
            self._show_on(key, ref, midi, start, out)
            ref.shown = True
            if stop is not None:
                self._show_off(key, ref, midi, stop, out)
            else:
                # Its end is not known yet: it comes with a later span (or
                # a new live strike of the key ends it first).
                self.stats["added_open"] += 1
