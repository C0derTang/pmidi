"""Ground truth for the real-performance evaluation clips.

Two halves:

* building `truth.json` for an excerpt of a recording from its MIDI file
  (needs `mido`, which is not a server dependency: run the caller with
  `uv run --with mido`);
* reading `truth.json` back, which needs nothing beyond the standard library
  and is what the scorers use.

`truth.json`:

    {"notes": [{"midi": 60, "onset": 1.234, "offset": 2.345,
                "sounding_offset": 3.2, "velocity": 64, "hand": "R"}, ...],
     "pedal": [{"on": 0.5, "off": 3.2}, ...],
     "cc64": [[0.0, 0], [0.48, 31], [0.5, 70], ...],
     "duration": 75.0, "source": "...", "licence": "...", ...}

All times are seconds from the start of the excerpt, on the clock of the
excerpt's audio. `offset` is the key release. `sounding_offset` is when the
dampers stop the string: the key release, or if the sustain pedal is down at
that moment, the next time the pedal comes up, or the next strike of the same
key if that comes first. It is an upper bound on how long the note is
audible; a note held on the pedal may well have decayed to nothing earlier.
`pedal` is where CC64 is 64 or more; `cc64` is the pedal's recorded position
(time, value 0..127), starting with the value in force at time 0.

A note that was already sounding when the excerpt starts has `onset` 0 and
`"clippedStart": true`; one still sounding at the end has its offsets set to
`duration` and `"clippedEnd": true`.
"""

from __future__ import annotations

import json
import os
import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

PEDAL_DOWN_VALUE = 64  # CC64 at or above this counts as "down"

REPO = Path(__file__).resolve().parents[2]


def default_eval_dir() -> Path:
    """Where the clips live: $PMIDI_EVAL_DIR, else data/eval of this checkout,
    else (in a git worktree) data/eval of the main checkout, which all
    worktrees share."""
    if os.environ.get("PMIDI_EVAL_DIR"):
        return Path(os.environ["PMIDI_EVAL_DIR"])
    here = REPO / "data" / "eval"
    if here.is_dir():
        return here
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return here
    main = Path(common).parent / "data" / "eval"
    return main if main.is_dir() else here


@dataclass(frozen=True)
class Note:
    midi: int
    onset: float
    offset: float  # key release
    sounding_offset: float  # dampers down: key release or later pedal release
    velocity: int = 0
    hand: str | None = None  # "L", "R" or unknown
    clipped_start: bool = False
    clipped_end: bool = False


@dataclass(frozen=True)
class Truth:
    notes: list[Note]
    pedal: list[tuple[float, float]]  # (down, up)
    duration: float
    meta: dict
    cc64: list[tuple[float, int]] | None = None  # (time, value), if recorded

    def with_pedal_threshold(self, threshold: int) -> Truth:
        """The same truth with "down" meaning CC64 >= `threshold` in place of
        64. Only the pedal spans change; `sounding_offset` stays as written."""
        if self.cc64 is None:
            raise ValueError("this truth.json has no cc64 curve")
        spans: list[tuple[float, float]] = []
        since: float | None = None
        for time, value in self.cc64:
            if value >= threshold and since is None:
                since = time
            elif value < threshold and since is not None:
                spans.append((since, time))
                since = None
        if since is not None:
            spans.append((since, self.duration))
        return Truth(self.notes, spans, self.duration, self.meta, self.cc64)

    def pedal_down_at(self, t: float) -> bool:
        return any(on <= t < off for on, off in self.pedal)


# --------------------------------------------------------------------------
# reading


def load_truth(path: Path | str) -> Truth:
    raw = json.loads(Path(path).read_text())
    notes = [
        Note(
            midi=int(n["midi"]),
            onset=float(n["onset"]),
            offset=float(n["offset"]),
            sounding_offset=float(n.get("sounding_offset", n["offset"])),
            velocity=int(n.get("velocity", 0)),
            hand=n.get("hand"),
            clipped_start=bool(n.get("clippedStart", False)),
            clipped_end=bool(n.get("clippedEnd", False)),
        )
        for n in raw["notes"]
    ]
    notes.sort(key=lambda n: (n.onset, n.midi))
    pedal = [(float(p["on"]), float(p["off"])) for p in raw.get("pedal", [])]
    meta = {k: v for k, v in raw.items() if k not in ("notes", "pedal", "cc64")}
    curve = [(float(t), int(v)) for t, v in raw["cc64"]] if "cc64" in raw else None
    return Truth(notes, pedal, float(raw["duration"]), meta, curve)


# --------------------------------------------------------------------------
# building from MIDI


@dataclass(frozen=True)
class MidiPerformance:
    #: (midi, onset, key release, velocity), by onset
    notes: list[tuple[int, float, float, int]]
    #: (time, value) of every CC64 message, in order
    cc64: list[tuple[float, int]]
    length: float


def read_midi(path: Path | str) -> MidiPerformance:
    import mido  # deliberately local: only the builders need it

    midi = mido.MidiFile(str(path))
    now = 0.0
    open_notes: dict[int, list[tuple[float, int]]] = {}
    notes: list[tuple[int, float, float, int]] = []
    cc64: list[tuple[float, int]] = []
    for message in midi:  # merged tracks, delta times in seconds
        now += message.time
        if message.type == "note_on" and message.velocity > 0:
            open_notes.setdefault(message.note, []).append((now, message.velocity))
        elif message.type in ("note_off", "note_on"):
            pending = open_notes.get(message.note)
            if pending:
                onset, velocity = pending.pop(0)
                notes.append((message.note, onset, now, velocity))
        elif message.type == "control_change" and message.control == 64:
            cc64.append((now, message.value))
    for pitch, pending in open_notes.items():
        for onset, velocity in pending:  # never released: ends with the file
            notes.append((pitch, onset, now, velocity))
    notes.sort(key=lambda n: (n[1], n[0]))
    return MidiPerformance(notes, cc64, now)


def pedal_intervals(cc64: list[tuple[float, int]], end: float) -> list[tuple[float, float]]:
    """(down, up) spans of the sustain pedal; one still down at `end` ends there."""
    spans: list[tuple[float, float]] = []
    down_since: float | None = None
    for time, value in cc64:
        if value >= PEDAL_DOWN_VALUE and down_since is None:
            down_since = time
        elif value < PEDAL_DOWN_VALUE and down_since is not None:
            spans.append((down_since, time))
            down_since = None
    if down_since is not None and end > down_since:
        spans.append((down_since, end))
    return spans


def sounding_offsets(
    notes: list[tuple[int, float, float, int]], pedal: list[tuple[float, float]]
) -> list[float]:
    """Per note: when the dampers end it (see the module docstring)."""
    downs = [p[0] for p in pedal]
    onsets_by_pitch: dict[int, list[float]] = {}
    for pitch, onset, _, _ in notes:
        onsets_by_pitch.setdefault(pitch, []).append(onset)
    result = []
    for pitch, onset, release, _ in notes:
        end = release
        i = bisect_right(downs, release) - 1
        if i >= 0 and pedal[i][0] <= release < pedal[i][1]:
            end = pedal[i][1]
        same = onsets_by_pitch[pitch]
        j = bisect_right(same, onset)
        if j < len(same) and release <= same[j] < end:
            end = same[j]  # struck again while held on the pedal
        result.append(end)
    return result


def build_truth(
    performance: MidiPerformance,
    start: float,
    duration: float,
    shift: float = 0.0,
) -> dict:
    """Notes and pedal of `performance` between `start` and `start + duration`
    on the audio clock, where audio time = MIDI time + `shift`.

    Returns the `notes`, `pedal` and `duration` entries of truth.json.
    """
    pedal_all = pedal_intervals(performance.cc64, performance.length)
    sounding_all = sounding_offsets(performance.notes, pedal_all)
    t0 = start - shift  # excerpt start on the MIDI clock

    notes = []
    for (pitch, onset, release, velocity), sounding in zip(performance.notes, sounding_all):
        onset, release, sounding = onset - t0, release - t0, sounding - t0
        if onset >= duration or sounding <= 0:
            continue
        entry = {
            "midi": pitch,
            "onset": round(max(0.0, onset), 4),
            "offset": round(min(max(0.0, release), duration), 4),
            "sounding_offset": round(min(sounding, duration), 4),
            "velocity": velocity,
        }
        if onset < 0:
            entry["clippedStart"] = True
        if sounding > duration:
            entry["clippedEnd"] = True
        notes.append(entry)
    notes.sort(key=lambda n: (n["onset"], n["midi"]))

    pedal = []
    for down, up in pedal_all:
        down, up = down - t0, up - t0
        if down >= duration or up <= 0:
            continue
        pedal.append({"on": round(max(0.0, down), 4), "off": round(min(up, duration), 4)})

    # The pedal's position as recorded, for anyone who wants another threshold.
    curve: list[list[float]] = []
    before = [value for time, value in performance.cc64 if time - t0 <= 0]
    curve.append([0.0, before[-1] if before else 0])
    curve += [[round(time - t0, 4), value] for time, value in performance.cc64 if 0 < time - t0 < duration]
    return {"notes": notes, "pedal": pedal, "cc64": curve, "duration": float(duration)}
