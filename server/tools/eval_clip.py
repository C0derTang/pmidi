"""Measure the note detector, and the pedal detector when there is one, on
the real-performance clips in data/eval/ (scripts/fetch_eval_data.sh).

    cd server
    uv run python -m tools.eval_clip                       # every clip, defaults
    uv run python -m tools.eval_clip bach-italian --set input_gain=0.5
    uv run python -m tools.eval_clip --level 0.25 --degrade phone --json out.json

Each clip's audio16k.wav is fed to OnlineAmtDetector block by block, as the
server feeds it, and the events are scored against truth.json.

Times. An event from `feed` for block b is dated at the first sample of that
block, b * 32 ms, before the page compensates for model lookahead. The basic
detector cannot decide until the block ends 32 ms later. The median onset lag
is removed for recognition scores only. Use tools.eval_browser to measure
availability including previews, transport and late corrections.

What is reported per clip:

* onsets: precision, recall and F1 with the detected onset within 50 ms and
  within 100 ms of the true one, same key; recall by octave, by how many
  notes were sounding, and by key velocity;
* note ends: detected end minus the key release, and minus the moment the
  dampers stop the string (`sounding_offset`, later than the key release when
  the pedal is down); notes never ended;
* false positives, each put in one class: a re-trigger of a key that is
  sounding, an octave or other harmonic of a sounding note, or unrelated;
* what a hand-position gate could do: how far, in white keys, each false
  positive and each true note is from the nearest key held at that moment
  and from where the hands are, and so how many of each a gate with a margin
  of N keys would remove. The true notes stand in for the hands: a hand is
  taken to cover the span of the keys it holds, has released within the last
  second, or strikes in the next 150 ms;
* pedal, when AudioPedalDetector can be built: precision, recall and F1 of
  "down" in 10 ms frames, and the timing of the changes.

With `--refine` (settings as `--set refine.NAME=VALUE`, see app.py), the
refiner (RefineDetector, run synchronously) and the Reconciler are run beside
a second copy of the live detector, as the server runs them, and each clip
also reports:

* the corrected stream, as the notes finally stand (retracted notes gone,
  late adds in), scored like the live one and with the live one's delay;
* what the live view showed on the way: notes shown and then retracted
  (how many were false, how many true, and how long they were on screen
  first), late adds (how many true, how late) and live notes ended early;
* the refiner alone, with its own delay taken out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pmidi_server.protocol import BLOCK, MAX_MIDI, MIN_MIDI, SAMPLE_RATE

from .eval_truth import Note, Truth, default_eval_dir, load_truth
from .harness import blocks_of, read_wav

BLOCK_SECONDS = BLOCK / SAMPLE_RATE
TOLERANCES = (0.05, 0.10)
GATE_MARGINS = (2, 4, 6, 8, 12)
#: A hand is where it holds keys, where it let go of one this long ago, and
#: where it strikes one this soon.
HAND_RECENT_S = 1.0
HAND_AHEAD_S = 0.15


@dataclass
class Detected:
    midi: int
    on: float
    off: float | None = None  # None: still on when the audio ended


# --------------------------------------------------------------------------
# audio


def degrade(audio: np.ndarray, kind: str, seed: int = 1) -> np.ndarray:
    """A rough stand-in for worse listening conditions than a studio
    recording. Same length and timing as the input.

    bandlimit  small microphone: nothing below 150 Hz, rolled off above 5 kHz
    reverb     a room: 0.6 s reverberation at the level of the direct sound
    noise      steady background noise 30 dB below the music
    phone      all three, milder reverb (direct sound 3 dB above it)
    far        all three, stronger: reverberation 4 dB above the direct
               sound and 0.9 s long, noise 22 dB below the music
    """
    rng = np.random.default_rng(seed)
    n = len(audio)
    out = audio.astype(np.float64)

    def band(x: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
        gain = (f / 150.0) ** 2 / np.sqrt(1 + (f / 150.0) ** 4)  # 2nd-order high-pass
        gain *= 1 / np.sqrt(1 + (f / 5000.0) ** 4)  # 2nd-order low-pass
        return np.fft.irfft(spectrum * gain, len(x))

    def reverb(x: np.ndarray, rt60: float, direct_db: float) -> np.ndarray:
        length = int(rt60 * SAMPLE_RATE)
        tail = rng.standard_normal(length) * np.exp(-6.91 * np.arange(length) / length)
        tail[: int(0.005 * SAMPLE_RATE)] = 0  # the first reflections come later
        tail /= np.linalg.norm(tail)
        size = 1 << int(np.ceil(np.log2(len(x) + length)))
        wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(tail, size), size)[: len(x)]
        return x + wet * 10 ** (-direct_db / 20)

    def noise(x: np.ndarray, snr_db: float) -> np.ndarray:
        spectrum = np.fft.rfft(rng.standard_normal(len(x)))
        f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
        spectrum[1:] /= np.sqrt(f[1:])  # pink
        spectrum[0] = 0
        hiss = np.fft.irfft(spectrum, len(x))
        hiss *= np.sqrt(np.mean(x**2)) / np.sqrt(np.mean(hiss**2)) * 10 ** (-snr_db / 20)
        return x + hiss

    level = np.sqrt(np.mean(out**2))
    if kind == "bandlimit":
        out = band(out)
    elif kind == "reverb":
        out = reverb(out, 0.6, 0.0)
    elif kind == "noise":
        out = noise(out, 30.0)
    elif kind == "phone":
        out = noise(band(reverb(out, 0.6, 3.0)), 30.0)
    elif kind == "far":
        out = noise(band(reverb(out, 0.9, -4.0)), 22.0)
    else:
        raise ValueError(f"unknown degradation {kind!r}")
    # Keep the loudness, so that level and degradation are separate knobs.
    out *= level / np.sqrt(np.mean(out**2))
    return out[:n].astype(np.float32)


DEGRADATIONS = ("bandlimit", "reverb", "noise", "phone", "far")


# --------------------------------------------------------------------------
# running the detectors


def run_notes(audio: np.ndarray, settings: dict | None = None) -> tuple[list[Detected], dict]:
    """Feed the audio to a fresh OnlineAmtDetector, one block at a time."""
    from pmidi_server.online_amt_detector import OnlineAmtDetector

    detector = OnlineAmtDetector(**(settings or {}))
    notes: list[Detected] = []
    open_notes: dict[int, Detected] = {}
    violations = 0
    started = time.perf_counter()
    blocks = blocks_of(audio)
    for b, block in enumerate(blocks):
        now = b * BLOCK_SECONDS
        for event in detector.feed(block):
            if event.kind == "on":
                if event.midi in open_notes:
                    violations += 1
                    continue
                note = Detected(event.midi, now)
                open_notes[event.midi] = note
                notes.append(note)
            else:
                note = open_notes.pop(event.midi, None)
                if note is None:
                    violations += 1
                else:
                    note.off = now
    info = {
        "name": detector.name,
        "offReasons": detector.off_reasons,
        "contractViolations": violations,
        "msPerBlock": round((time.perf_counter() - started) / len(blocks) * 1000, 2),
    }
    return notes, info


def run_pedal(
    audio: np.ndarray, settings: dict | None = None, realtime: bool = False
) -> tuple[list[tuple[float, float]], dict] | None:
    """Feed the audio to AudioPedalDetector, if it can be built here.

    Returns the (down, up) spans it reported and some facts about the run, or
    None when there is no pedal detector (the stub, or missing weights).
    A change is timed at the start of block `b - blocks_ago`, as the server
    reports it. Offline runs are synchronous to avoid outrunning the worker.
    `realtime` paces the blocks 32 ms apart and defaults to threaded inference.
    """
    options = {"synchronous": not realtime, **(settings or {})}
    if not realtime and not options["synchronous"]:
        raise ValueError("threaded pedal evaluation requires --realtime-pedal")
    try:
        from pmidi_server.pedal_detector import AudioPedalDetector

        detector = AudioPedalDetector(None, **options)
    except (ImportError, FileNotFoundError) as exc:
        return None if not settings else _pedal_unavailable(exc)

    changes: list[tuple[float, str]] = []
    violations = 0
    down = False
    blocks = blocks_of(audio)
    # Some silence after the music, so that a detector that decides late
    # still gets to report the end of the clip.
    tail = [np.zeros(BLOCK, dtype=np.float32)] * int(2.0 / BLOCK_SECONDS)
    started = time.perf_counter()
    worst = 0.0
    try:
        for b, block in enumerate(blocks + tail):
            if realtime:
                time.sleep(max(0.0, started + b * BLOCK_SECONDS - time.perf_counter()))
            before = time.perf_counter()
            events = detector.feed(block)
            worst = max(worst, time.perf_counter() - before)
            for event in events:
                if (event.kind == "on") == down:
                    violations += 1
                    continue
                down = event.kind == "on"
                changes.append((max(0, b - event.blocks_ago) * BLOCK_SECONDS, event.kind))
    finally:
        detector.close()
    if detector.failed:
        raise RuntimeError("pedal detector failed during evaluation")

    duration = len(audio) / SAMPLE_RATE
    spans: list[tuple[float, float]] = []
    since: float | None = None
    for when, kind in sorted(changes):
        if kind == "on":
            since = when
        elif since is not None:
            spans.append((since, when))
            since = None
    if since is not None:
        spans.append((since, duration))
    spans = [(a, min(b, duration)) for a, b in spans if a < duration]
    info = {
        "name": getattr(detector, "name", "?"),
        "contractViolations": violations,
        "worstFeedMs": round(worst * 1000, 2),
        "realtime": realtime,
        "synchronous": detector.synchronous,
        "droppedBlocks": detector.stats["dropped_blocks"],
    }
    return spans, info


def run_refined(
    audio: np.ndarray,
    note_settings: dict | None = None,
    refine_settings: dict | None = None,
    reconcile_settings: dict | None = None,
) -> dict:
    """Feed the audio to a fresh live detector and refiner in step, through a
    Reconciler, as app.py does. The refiner runs synchronously, so what it
    decides comes out when the audio allows, not when a busy CPU does.

    Returns the reconciler's output as (block it was sent at, OutEvent), the
    events sent by `finish` after the last block with None for the block,
    and the refiner's own notes."""
    from pmidi_server.online_amt_detector import OnlineAmtDetector
    from pmidi_server.reconcile import Reconciler
    from pmidi_server.refine_detector import RefineDetector

    detector = OnlineAmtDetector(**(note_settings or {}))
    reconciler = Reconciler(**(reconcile_settings or {}))
    refiner = RefineDetector(**{"synchronous": True, **(refine_settings or {})})
    sent: list[tuple[int | None, object]] = []
    spans_all = []
    started = time.perf_counter()
    blocks = blocks_of(audio)
    try:
        for b, block in enumerate(blocks):
            events = detector.feed(block)
            spans = refiner.feed(block)
            spans_all += spans
            sent += [(b, e) for e in reconciler.step(b, events, spans)]
        spans = refiner.flush()
        spans_all += spans
        sent += [(None, e) for e in reconciler.finish(len(blocks) - 1, spans)]
    finally:
        refiner.close()

    refined: list[Detected] = []
    still_open: dict[int, list[Detected]] = {}
    for span in spans_all:
        for note in span.onsets:
            found = Detected(note.midi, note.onset * BLOCK_SECONDS,
                             None if note.offset is None else note.offset * BLOCK_SECONDS)
            refined.append(found)
            if note.offset is None:
                still_open.setdefault(note.midi, []).append(found)
        for midi, offset in span.offsets:
            if still_open.get(midi):
                still_open[midi].pop(0).off = offset * BLOCK_SECONDS
    return {
        "sent": sent,
        "refined": refined,
        "info": {
            "name": getattr(refiner, "name", "?"),
            "spans": len(spans_all),
            "reconcileStats": dict(reconciler.stats),
            "settings": {**dict(refine_settings or {}), **dict(reconcile_settings or {})},
            "msPerBlock": round((time.perf_counter() - started) / len(blocks) * 1000, 2),
        },
    }


@dataclass
class Shown:
    """A note as the page was told about it."""

    note: Detected
    on_block: int
    sent_at: int | None  # block the "on" was sent at; None: after the last block
    retracted_at: int | None = None
    retracted: bool = False

    @property
    def late(self) -> bool:
        return self.sent_at is None or self.sent_at > self.on_block


def replay(sent: list[tuple[int | None, object]]) -> list[Shown]:
    """Every note the page was told of, in the order of their "on"."""
    shown: list[Shown] = []
    by_on: dict[tuple[int, int], Shown] = {}
    open_notes: dict[int, Shown] = {}
    for at, event in sent:
        if event.kind == "on":
            item = by_on.get((event.midi, event.block))
            if item is not None and item.retracted:
                # Retracted and sent again (cut short where a re-strike the
                # live detector missed begins): the same note, redrawn.
                item.retracted, item.retracted_at, item.note.off = False, None, None
                open_notes[event.midi] = item
                continue
            item = Shown(Detected(event.midi, event.block * BLOCK_SECONDS), event.block, at)
            shown.append(item)
            by_on[(event.midi, event.block)] = item
            open_notes[event.midi] = item
        elif event.kind == "off":
            item = open_notes.pop(event.midi, None)
            if item is not None:
                item.note.off = event.block * BLOCK_SECONDS
        else:
            item = by_on[(event.midi, event.block)]
            item.retracted, item.retracted_at = True, at
            if open_notes.get(event.midi) is item:
                del open_notes[event.midi]
    return shown


def score_refine(truth: Truth, ran: dict, live_delay: float, hand_recent: float) -> dict:
    """The corrected stream, what the live view showed, and the refiner alone."""
    shown = replay(ran["sent"])
    final = [s.note for s in shown if not s.retracted]
    corrected = score_notes(truth, final, delay=live_delay, hand_recent=hand_recent)
    # Which of everything shown were real notes (100 ms, same delay as live)
    everything = [s.note for s in shown]
    pairs, _, _ = match_onsets(truth.notes, everything, live_delay, TOLERANCES[-1])
    real = {j for _, j in pairs}
    retracted = [j for j, s in enumerate(shown) if s.retracted]
    added = [j for j, s in enumerate(shown) if s.late]
    on_screen = [(shown[j].retracted_at - shown[j].on_block) * BLOCK_SECONDS
                 for j in retracted if shown[j].retracted_at is not None]
    lateness = [(shown[j].sent_at - shown[j].on_block) * BLOCK_SECONDS
                for j in added if shown[j].sent_at is not None]
    stats = ran["info"]["reconcileStats"]
    view = {
        "retracted": len(retracted),
        "retractedFalse": sum(1 for j in retracted if j not in real),
        "retractedTrue": sum(1 for j in retracted if j in real),
        "onScreenBeforeRetractS": _spread(on_screen),
        "added": len(added),
        "addedTrue": sum(1 for j in added if j in real),
        "addedFalse": sum(1 for j in added if j not in real),
        "addedLateS": _spread(lateness),
        "ended": stats.get("ended", 0),
    }
    alone = score_notes(truth, ran["refined"], hand_recent=hand_recent)
    keep = ("trueNotes", "detectedNotes", "delayMs", "onset50ms", "onset100ms", "onsetLagMs", "ends", "falsePositives")
    return {
        "refiner": ran["info"],
        "corrected": {k: corrected[k] for k in keep},
        "liveView": view,
        "refinerAlone": {k: alone[k] for k in keep},
    }


def _pedal_unavailable(exc: Exception):
    raise SystemExit(f"pedal settings were given but there is no pedal detector: {exc}")


# --------------------------------------------------------------------------
# keyboard geometry, in white-key widths from the left edge of A0


def key_position(midi: int) -> float:
    """Centre of a key along the keyboard, in white-key widths."""
    whites_below = sum(1 for m in range(MIN_MIDI, midi) if m % 12 not in (1, 3, 6, 8, 10))
    black = midi % 12 in (1, 3, 6, 8, 10)
    return float(whites_below) if black else whites_below + 0.5


_KEY_X = {m: key_position(m) for m in range(MIN_MIDI, MAX_MIDI + 1)}


def octave_name(midi: int) -> str:
    return "A0-B0" if midi < 24 else "C8" if midi >= 108 else f"C{midi // 12 - 1}-B{midi // 12 - 1}"


# --------------------------------------------------------------------------
# matching onsets


def match_onsets(
    truth: list[Note], detected: list[Detected], delay: float, tolerance: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pair true and detected onsets of the same key that are within
    `tolerance` of each other once `delay` is taken off the detected times.

    Returns (pairs of indices, indices of missed true notes, indices of
    unpaired detected notes). Notes already sounding when the clip starts are
    not expected to be detected and are left out of all three.
    """
    by_key_truth: dict[int, list[int]] = {}
    for i, note in enumerate(truth):
        if not note.clipped_start:
            by_key_truth.setdefault(note.midi, []).append(i)
    by_key_detected: dict[int, list[int]] = {}
    for j, note in enumerate(detected):
        by_key_detected.setdefault(note.midi, []).append(j)

    pairs: list[tuple[int, int]] = []
    missed: list[int] = []
    extra: list[int] = []
    for midi in set(by_key_truth) | set(by_key_detected):
        wanted = sorted(by_key_truth.get(midi, []), key=lambda i: truth[i].onset)
        found = sorted(by_key_detected.get(midi, []), key=lambda j: detected[j].on)
        i = j = 0
        while i < len(wanted) and j < len(found):
            gap = detected[found[j]].on - delay - truth[wanted[i]].onset
            if abs(gap) <= tolerance:
                pairs.append((wanted[i], found[j]))
                i += 1
                j += 1
            elif gap < 0:
                extra.append(found[j])
                j += 1
            else:
                missed.append(wanted[i])
                i += 1
        missed += wanted[i:]
        extra += found[j:]
    return pairs, sorted(missed), sorted(extra)


def detection_delay(truth: list[Note], detected: list[Detected], initial: float = 0.13) -> float:
    """Median lag of the detected onsets behind the true ones."""
    delay = initial
    for tolerance in (0.20, 0.10, 0.10):
        pairs, _, _ = match_onsets(truth, detected, delay, tolerance)
        if len(pairs) < 5:
            break
        delay = statistics.median(detected[j].on - truth[i].onset for i, j in pairs)
    return delay


def prf(hits: int, extra: int, missed: int) -> dict:
    precision = hits / (hits + extra) if hits + extra else 1.0
    recall = hits / (hits + missed) if hits + missed else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "hits": hits, "extra": extra, "missed": missed,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
    }


# --------------------------------------------------------------------------
# hands, from the truth


def fill_hands(truth: list[Note]) -> list[str]:
    """A hand for every note: the dataset's label where it has one, else the
    hand whose labelled notes around that time are nearest on the keyboard."""
    hands: list[str] = []
    labelled = [(n.onset, _KEY_X[n.midi], n.hand) for n in truth if n.hand in ("L", "R")]
    for note in truth:
        if note.hand in ("L", "R"):
            hands.append(note.hand)
            continue
        x = _KEY_X[note.midi]
        near = [(abs(kx - x), hand) for onset, kx, hand in labelled if abs(onset - note.onset) <= 1.5]
        if near:
            hands.append(min(near)[1])
        else:
            hands.append("L" if note.midi < 60 else "R")
    return hands


class HandModel:
    """Where the hands are, going by the notes they play."""

    def __init__(self, truth: list[Note], recent: float = HAND_RECENT_S) -> None:
        self.truth = truth
        self.recent = recent
        self.hands = fill_hands(truth)
        self.x = [_KEY_X[n.midi] for n in truth]

    def held_distance(self, x: float, t: float, exclude: int | None = None) -> float | None:
        """White keys from `x` to the nearest key held down at `t`, or None
        when no key is held."""
        best = None
        for i, note in enumerate(self.truth):
            if i != exclude and note.onset - 0.05 <= t <= note.offset + 0.05:
                d = abs(self.x[i] - x)
                best = d if best is None else min(best, d)
        return best

    def hand_distance(self, x: float, t: float, exclude: int | None = None) -> float:
        """White keys from `x` to the nearer hand at `t`: 0 inside the span
        of the keys a hand holds, has let go of in the last `recent` seconds
        or strikes within HAND_AHEAD_S; else the distance to the span's nearer
        end. A hand doing none of that is taken to be where it last played
        or where it plays next, whichever is nearer to `x`."""
        best = float("inf")
        for hand in ("L", "R"):
            span: list[float] = []
            last: tuple[float, float] | None = None
            following: tuple[float, float] | None = None
            for i, note in enumerate(self.truth):
                if i == exclude or self.hands[i] != hand:
                    continue
                if note.onset <= t + HAND_AHEAD_S and note.offset >= t - self.recent:
                    span.append(self.x[i])
                elif note.offset < t:
                    if last is None or note.offset > last[0]:
                        last = (note.offset, self.x[i])
                elif following is None or note.onset < following[0]:
                    following = (note.onset, self.x[i])
            if span:
                low, high = min(span), max(span)
                distance = 0.0 if low <= x <= high else min(abs(x - low), abs(x - high))
            else:
                places = [p[1] for p in (last, following) if p is not None]
                if not places:
                    continue
                distance = min(abs(x - p) for p in places)
            best = min(best, distance)
        return best


# --------------------------------------------------------------------------
# scoring notes

_HARMONIC_STEPS = {
    12: "octave", 24: "octave", 36: "octave", -12: "octave", -24: "octave",
    19: "harmonic", 28: "harmonic", 31: "harmonic", 34: "harmonic", -19: "harmonic", 7: "harmonic",
}


def classify_false_positive(truth: list[Note], midi: int, t: float) -> tuple[str, str]:
    """(class, detail) of a detected onset at `t` that matches no true onset.

    retrigger  the same key is sounding (held, or held on the pedal)
    harmonic   a sounding note is an octave (or two, three) away, or the
               detected key is another low partial of it (a twelfth, two
               octaves and a third, ...), or the fifth above it
    unrelated  anything else; the detail is how many semitones away the
               nearest sounding note is
    """
    sounding = [n for n in truth if n.onset - 0.05 <= t <= n.sounding_offset + 0.05]
    if any(n.midi == midi for n in sounding):
        return "retrigger", "same key sounding"
    for n in sounding:
        kind = _HARMONIC_STEPS.get(midi - n.midi)
        if kind == "octave":
            return "harmonic", "octave"
    for n in sounding:
        if _HARMONIC_STEPS.get(midi - n.midi) == "harmonic":
            return "harmonic", "other partial"
    just_ended = [n for n in truth if n.midi == midi and 0 < t - n.sounding_offset <= 0.3]
    if just_ended:
        return "unrelated", "same key, just released"
    if not sounding:
        return "unrelated", "nothing sounding"
    nearest = min(abs(midi - n.midi) for n in sounding)
    return "unrelated", "semitone neighbour" if nearest == 1 else f"{nearest} semitones off"


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    q = np.percentile(values, [10, 25, 50, 75, 90, 95])
    return {"n": len(values), "p10": round(float(q[0]), 3), "p25": round(float(q[1]), 3),
            "median": round(float(q[2]), 3), "p75": round(float(q[3]), 3), "p90": round(float(q[4]), 3),
            "p95": round(float(q[5]), 3)}


def _polyphony_bin(count: int) -> str:
    return str(count) if count <= 3 else "4-5" if count <= 5 else "6-8" if count <= 8 else "9+"


def _velocity_bin(velocity: int) -> str:
    return "<40" if velocity < 40 else "40-59" if velocity < 60 else "60-79" if velocity < 80 else "80+"


def score_notes(
    truth_all: Truth,
    detected: list[Detected],
    delay: float | None = None,
    hand_recent: float = HAND_RECENT_S,
) -> dict:
    """Everything this module reports about notes. `delay` is measured from
    the notes themselves unless given. `hand_recent` is how long a hand is
    taken to stay over a key it has let go of."""
    truth = truth_all.notes
    duration = truth_all.duration
    if delay is None:
        delay = detection_delay(truth, detected)
    result: dict = {
        "trueNotes": sum(1 for n in truth if not n.clipped_start),
        "detectedNotes": len(detected),
        "delayMs": round(delay * 1000, 1),
    }

    pairs_by_tolerance = {}
    for tolerance in TOLERANCES:
        pairs, missed, extra = match_onsets(truth, detected, delay, tolerance)
        pairs_by_tolerance[tolerance] = (pairs, missed, extra)
        result[f"onset{round(tolerance * 1000)}ms"] = prf(len(pairs), len(extra), len(missed))
    pairs, missed, extra = pairs_by_tolerance[TOLERANCES[-1]]
    lags = [detected[j].on - truth[i].onset for i, j in pairs]
    result["onsetLagMs"] = _spread([lag * 1000 for lag in lags])

    # recall by register, polyphony and velocity; false positives by register
    hit = {i for i, _ in pairs}
    sounding_count = [
        sum(1 for m in truth if m.onset <= n.onset < m.sounding_offset or m is n) for n in truth
    ]
    groups: dict[str, dict[str, list[int]]] = {"octave": {}, "polyphony": {}, "velocity": {}}
    for i, note in enumerate(truth):
        if note.clipped_start:
            continue
        for kind, label in (
            ("octave", octave_name(note.midi)),
            ("polyphony", _polyphony_bin(sounding_count[i])),
            ("velocity", _velocity_bin(note.velocity)),
        ):
            cell = groups[kind].setdefault(label, [0, 0])
            cell[0] += 1
            cell[1] += i in hit
    extra_by_octave = Counter(octave_name(detected[j].midi) for j in extra)
    order = {
        "octave": ["A0-B0"] + [f"C{k}-B{k}" for k in range(1, 8)] + ["C8"],
        "polyphony": ["1", "2", "3", "4-5", "6-8", "9+"],
        "velocity": ["<40", "40-59", "60-79", "80+"],
    }
    for kind, cells in groups.items():
        rows = []
        for label in order[kind]:
            if label not in cells and not (kind == "octave" and extra_by_octave[label]):
                continue
            notes, hits = cells.get(label, [0, 0])
            row = {"group": label, "notes": notes, "hits": hits,
                   "recall": round(hits / notes, 3) if notes else None}
            if kind == "octave":
                row["falsePositives"] = extra_by_octave[label]
            rows.append(row)
        result[f"by{kind.capitalize()}"] = rows

    # note ends
    end_vs_release, end_vs_sounding = [], []
    early = late = between = 0
    for i, j in pairs:
        note, found = truth[i], detected[j]
        if found.off is None or note.clipped_end:
            continue
        end = found.off - delay
        end_vs_release.append(end - note.offset)
        end_vs_sounding.append(end - note.sounding_offset)
        if end < note.offset - 0.1:
            early += 1
        elif end > note.sounding_offset + 0.3:
            late += 1
        else:
            between += 1
    measured = early + late + between
    # Bar time that is wrong, in seconds: missing while the key was down,
    # and in excess after the dampers had stopped the string.
    missing = excess = held = sounding = 0.0
    missing_sustain = 0.0
    sustain_cuts = 0
    for i, j in pairs:
        note, found = truth[i], detected[j]
        if note.clipped_end:
            continue
        end = (found.off if found.off is not None else duration + delay) - delay
        held += note.offset - note.onset
        sounding += note.sounding_offset - note.onset
        missing += max(0.0, note.offset - max(end, note.onset))
        excess += max(0.0, end - note.sounding_offset)
        # CC64 gives an upper bound on extension, not a guarantee of audibility.
        gap = max(0.0, note.sounding_offset - max(end, note.offset))
        missing_sustain += gap
        sustain_cuts += gap > 0.1
    overhang = [
        (detected[j].off if detected[j].off is not None else duration + delay) - delay
        - truth[i].sounding_offset
        for i, j in pairs
    ]
    result["ends"] = {
        "measured": measured,
        "endMinusKeyReleaseS": _spread(end_vs_release),
        "endMinusSoundingOffsetS": _spread(end_vs_sounding),
        # more than 100 ms before the key came up: the bar stops while the key is down
        "endedEarly": early,
        # between the key release and 300 ms after the dampers: defensible
        "endedInTime": between,
        # more than 300 ms after the dampers stopped the string
        "endedLate": late,
        "endedEarlyFraction": round(early / measured, 3) if measured else None,
        "endedLateFraction": round(late / measured, 3) if measured else None,
        "over2sLate": sum(1 for o in overhang if o > 2.0),
        "neverEnded": sorted(d.midi for d in detected if d.off is None),
        # of matched notes: seconds the keys were down, and of those the
        # seconds with no bar; seconds from strike to dampers, and the
        # seconds of bar after the dampers
        "keyDownS": round(held, 2),
        "missingBarS": round(missing, 2),
        "potentialSustainS": round(sounding - held, 2),
        "missingSustainS": round(missing_sustain, 2),
        "possibleSustainCuts": sustain_cuts,
        "soundingS": round(sounding, 2),
        "excessBarS": round(excess, 2),
    }

    # false positives
    hands = HandModel(truth, hand_recent)
    false_positives = []
    for j in extra:
        found = detected[j]
        t = found.on - delay
        x = _KEY_X[found.midi]
        kind, detail = classify_false_positive(truth, found.midi, t)
        held = hands.held_distance(x, t)
        false_positives.append({
            "midi": found.midi,
            "time": round(t, 3),
            "lengthS": round(found.off - found.on, 3) if found.off is not None else None,
            "class": kind,
            "detail": detail,
            "keysFromHeld": None if held is None else round(held, 1),
            "keysFromHand": round(hands.hand_distance(x, t), 1),
        })
    classes = Counter(fp["class"] for fp in false_positives)
    false_bar = sum(
        (detected[j].off if detected[j].off is not None else duration + delay) - detected[j].on
        for j in extra
    )
    details = Counter(f"{fp['class']}: {fp['detail']}" for fp in false_positives)
    result["falsePositives"] = {
        "count": len(false_positives),
        "byClass": {k: classes.get(k, 0) for k in ("retrigger", "harmonic", "unrelated")},
        "byDetail": dict(details.most_common()),
        "barS": round(false_bar, 2),  # seconds of bar drawn for notes nobody played
        "lengthS": _spread([fp["lengthS"] for fp in false_positives if fp["lengthS"] is not None]),
        "keysFromHand": _spread([fp["keysFromHand"] for fp in false_positives]),
        "list": false_positives,
    }

    # the hand gate
    true_from_hand = []
    true_from_held = []
    for i, j in pairs:
        note = truth[i]
        x = _KEY_X[note.midi]
        true_from_hand.append(hands.hand_distance(x, note.onset, exclude=i))
        true_from_held.append(hands.held_distance(x, note.onset, exclude=i))
    rows = []
    hits, n_extra, n_missed = len(pairs), len(extra), len(missed)
    for margin in GATE_MARGINS:
        gone = [fp for fp in false_positives if fp["keysFromHand"] > margin]
        gone_held = [fp for fp in false_positives
                     if fp["keysFromHeld"] is None or fp["keysFromHeld"] > margin]
        lost = sum(1 for d in true_from_hand if d > margin)
        lost_held = sum(1 for d in true_from_held if d is None or d > margin)
        after = prf(hits - lost, n_extra - len(gone), n_missed + lost)
        rows.append({
            "marginKeys": margin,
            "falsePositivesRemoved": len(gone),
            "falsePositivesRemovedFraction": round(len(gone) / n_extra, 3) if n_extra else None,
            "removedByClass": dict(Counter(fp["class"] for fp in gone)),
            "trueNotesRemoved": lost,
            "trueNotesRemovedFraction": round(lost / hits, 4) if hits else None,
            "after": after,
            # the same, measuring from the nearest held key instead of the hands
            "falsePositivesRemovedByHeldKey": len(gone_held),
            "trueNotesRemovedByHeldKey": lost_held,
        })
    result["handGate"] = {
        "tolerance": f"{round(TOLERANCES[-1] * 1000)} ms",
        "handRecentS": hand_recent,
        "before": prf(hits, n_extra, n_missed),
        "margins": rows,
    }
    return result


# --------------------------------------------------------------------------
# scoring the pedal


def score_pedal(truth: Truth, spans: list[tuple[float, float]]) -> dict:
    step = 0.01
    frames = int(round(truth.duration / step))
    times = (np.arange(frames) + 0.5) * step

    def mask(intervals) -> np.ndarray:
        down = np.zeros(frames, dtype=bool)
        for a, b in intervals:
            down |= (times >= a) & (times < b)
        return down

    want, got = mask(truth.pedal), mask(spans)
    hits = int((want & got).sum())
    result = prf(hits, int((got & ~want).sum()), int((want & ~got).sum()))
    result = {
        "frameMs": 10,
        "trueDownFraction": round(float(want.mean()), 3),
        "detectedDownFraction": round(float(got.mean()), 3),
        "accuracy": round(float((want == got).mean()), 4),
        **{k: result[k] for k in ("precision", "recall", "f1")},
        "trueSpans": len(truth.pedal),
        "detectedSpans": len(spans),
    }
    for name, index in (("down", 0), ("up", 1)):
        wanted = [p[index] for p in truth.pedal if 0 < p[index] < truth.duration]
        found = sorted(p[index] for p in spans if 0 < p[index] < truth.duration)
        errors, used = [], set()
        for t in wanted:
            best = min(
                (k for k in range(len(found)) if k not in used),
                key=lambda k: abs(found[k] - t), default=None,
            )
            if best is not None and abs(found[best] - t) <= 0.5:
                used.add(best)
                errors.append(found[best] - t)
        result[name] = {
            "true": len(wanted),
            "detected": len(found),
            "matchedWithin500ms": len(errors),
            "errorMs": _spread([e * 1000 for e in errors]),
            "medianAbsErrorMs": round(float(np.median(np.abs(errors))) * 1000, 1) if errors else None,
        }
    return result


# --------------------------------------------------------------------------
# one clip, and the report


def evaluate(
    clip_dir: Path,
    note_settings: dict | None = None,
    pedal_settings: dict | None = None,
    level: float = 1.0,
    degradation: str | None = None,
    pedal: bool = True,
    realtime_pedal: bool = False,
    hand_recent: float = HAND_RECENT_S,
    pedal_threshold: int | None = None,
    refine: tuple[dict, dict] | None = None,
) -> dict:
    """`refine`: (refiner settings, Reconciler settings) to run the refiner
    as well; None not to."""
    truth = load_truth(clip_dir / "truth.json")
    if pedal_threshold is not None:
        truth = truth.with_pedal_threshold(pedal_threshold)
    audio, rate = read_wav(clip_dir / "audio16k.wav")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{clip_dir / 'audio16k.wav'} is {rate} Hz")
    if degradation:
        audio = degrade(audio, degradation)
    audio = np.clip(audio * level, -1.0, 1.0).astype(np.float32)

    detected, info = run_notes(audio, note_settings)
    result = {
        "clip": clip_dir.name,
        "piece": truth.meta.get("piece"),
        "durationS": truth.duration,
        "input": {
            "level": level,
            "degradation": degradation,
            "peak": round(float(np.abs(audio).max()), 4),
            "rms": round(float(np.sqrt(np.mean(audio**2))), 4),
        },
        "noteSettings": dict(note_settings or {}),
        "pedalSettings": dict(pedal_settings or {}),
        "detector": info,
        "notes": score_notes(truth, detected, hand_recent=hand_recent),
        "pedal": None,
    }
    if pedal:
        ran = run_pedal(audio, pedal_settings, realtime_pedal)
        if ran is not None:
            spans, pedal_info = ran
            result["pedal"] = {"detector": pedal_info, **score_pedal(truth, spans),
                               "spans": [[round(a, 3), round(b, 3)] for a, b in spans]}
    if refine is not None:
        ran = run_refined(audio, note_settings, *refine)
        live_delay = result["notes"]["delayMs"] / 1000
        result["refine"] = score_refine(truth, ran, live_delay, hand_recent)
    return result


def combine(results: list[dict]) -> dict:
    """Counts added up over clips (every note counts once)."""
    total: dict = {"clip": "ALL", "clips": [r["clip"] for r in results]}
    for tolerance in TOLERANCES:
        key = f"onset{round(tolerance * 1000)}ms"
        total[key] = prf(*(sum(r["notes"][key][k] for r in results) for k in ("hits", "extra", "missed")))
    ends = [r["notes"]["ends"] for r in results]
    measured = sum(e["measured"] for e in ends)
    total["ends"] = {
        "measured": measured,
        "endedEarlyFraction": round(sum(e["endedEarly"] for e in ends) / measured, 3) if measured else None,
        "endedLateFraction": round(sum(e["endedLate"] for e in ends) / measured, 3) if measured else None,
        "over2sLate": sum(e["over2sLate"] for e in ends),
        "neverEnded": sum(len(e["neverEnded"]) for e in ends),
        **{k: round(sum(e[k] for e in ends), 2) for k in (
            "keyDownS", "missingBarS", "soundingS", "excessBarS",
            "potentialSustainS", "missingSustainS", "possibleSustainCuts",
        )},
    }
    classes = Counter()
    for r in results:
        classes.update(r["notes"]["falsePositives"]["byClass"])
    total["falsePositives"] = {
        "count": sum(classes.values()),
        "byClass": dict(classes),
        "barS": round(sum(r["notes"]["falsePositives"]["barS"] for r in results), 2),
    }
    rows = []
    for index, margin in enumerate(GATE_MARGINS):
        cells = [r["notes"]["handGate"]["margins"][index] for r in results]
        n_extra = sum(r["notes"]["handGate"]["before"]["extra"] for r in results)
        hits = sum(r["notes"]["handGate"]["before"]["hits"] for r in results)
        removed = sum(c["falsePositivesRemoved"] for c in cells)
        lost = sum(c["trueNotesRemoved"] for c in cells)
        rows.append({
            "marginKeys": margin,
            "falsePositivesRemoved": removed,
            "falsePositivesRemovedFraction": round(removed / n_extra, 3) if n_extra else None,
            "trueNotesRemoved": lost,
            "trueNotesRemovedFraction": round(lost / hits, 4) if hits else None,
            "after": prf(*(sum(c["after"][k] for c in cells) for k in ("hits", "extra", "missed"))),
            "falsePositivesRemovedByHeldKey": sum(c["falsePositivesRemovedByHeldKey"] for c in cells),
            "trueNotesRemovedByHeldKey": sum(c["trueNotesRemovedByHeldKey"] for c in cells),
        })
    total["handGate"] = {"margins": rows}
    if all(r.get("refine") for r in results):
        total["refine"] = combine_refine(results, total)
    return total


def combine_refine(results: list[dict], total: dict) -> dict:
    def summed(part: str, key: str) -> dict:
        return prf(*(sum(r["refine"][part][key][k] for r in results) for k in ("hits", "extra", "missed")))

    def ends(part: str) -> dict:
        return {k: round(sum(r["refine"][part]["ends"][k] for r in results), 2)
                for k in ("keyDownS", "missingBarS", "soundingS", "excessBarS")}

    views = [r["refine"]["liveView"] for r in results]
    view = {k: sum(v[k] for v in views)
            for k in ("retracted", "retractedFalse", "retractedTrue", "added", "addedTrue", "addedFalse", "ended")}
    # Medians over clips are not medians over notes; weight by count instead.
    for key, count in (("onScreenBeforeRetractS", "retracted"), ("addedLateS", "added")):
        cells = [(v[key]["median"], v[key]["n"]) for v in views if v[key]]
        view[key + "Median"] = (
            round(sum(m * n for m, n in cells) / sum(n for _, n in cells), 3) if cells else None
        )
    return {
        "corrected": {f"onset{round(t * 1000)}ms": summed("corrected", f"onset{round(t * 1000)}ms") for t in TOLERANCES}
        | {"ends": ends("corrected"),
           "falsePositiveBarS": round(sum(r["refine"]["corrected"]["falsePositives"]["barS"] for r in results), 2)},
        "liveView": view,
        "refinerAlone": {f"onset{round(t * 1000)}ms": summed("refinerAlone", f"onset{round(t * 1000)}ms")
                         for t in TOLERANCES} | {"ends": ends("refinerAlone")},
        "live": {f"onset{round(t * 1000)}ms": total[f"onset{round(t * 1000)}ms"] for t in TOLERANCES}
        | {"ends": {k: total["ends"][k] for k in ("keyDownS", "missingBarS", "soundingS", "excessBarS")},
           "falsePositiveBarS": total["falsePositives"]["barS"]},
    }


def _pct(value: float | None) -> str:
    return "  -  " if value is None else f"{value * 100:5.1f}"


def print_report(result: dict) -> None:
    notes = result["notes"]
    source = result["input"]
    print(f"\n=== {result['clip']}: {result['piece']} ({result['durationS']:.0f} s)")
    print(f"input: level x{source['level']:g}, peak {source['peak']:.2f}, rms {source['rms']:.3f}"
          + (f", degraded: {source['degradation']}" if source["degradation"] else "")
          + (f"; settings {result['noteSettings']}" if result["noteSettings"] else ""))
    print(f"notes: {notes['trueNotes']} played, {notes['detectedNotes']} detected; "
          f"detection delay {notes['delayMs']:.0f} ms (taken out below)")
    for tolerance in TOLERANCES:
        s = notes[f"onset{round(tolerance * 1000)}ms"]
        print(f"  onsets within {round(tolerance * 1000):3d} ms: precision {_pct(s['precision'])}  "
              f"recall {_pct(s['recall'])}  F1 {_pct(s['f1'])}   "
              f"({s['hits']} hit, {s['missed']} missed, {s['extra']} extra)")
    lag = notes["onsetLagMs"]
    if lag:
        print(f"  block start lag: median {lag['median']:.0f} ms; block end (before compute, no previews): "
              f"median {lag['median'] + BLOCK_SECONDS * 1000:.0f} ms, p95 {lag['p95'] + BLOCK_SECONDS * 1000:.0f} ms")
    for kind, title in (("byOctave", "by octave"), ("byPolyphony", "by notes sounding"), ("byVelocity", "by velocity")):
        cells = []
        for row in notes[kind]:
            text = f"{row['group']} {_pct(row['recall']).strip()}% of {row['notes']}"
            if kind == "byOctave" and row["falsePositives"]:
                text += f" (+{row['falsePositives']} extra)"
            cells.append(text)
        print(f"  recall {title}: " + "; ".join(cells))
    ends = notes["ends"]
    if ends["measured"]:
        a, b = ends["endMinusKeyReleaseS"], ends["endMinusSoundingOffsetS"]
        print(f"  note ends ({ends['measured']} notes): end minus key release: median {a['median']:+.2f} s "
              f"({a['p10']:+.2f}..{a['p90']:+.2f}); end minus dampers: median {b['median']:+.2f} s "
              f"({b['p10']:+.2f}..{b['p90']:+.2f})")
        print(f"    ended >100 ms before the key release: {_pct(ends['endedEarlyFraction']).strip()}%; "
              f">300 ms after the dampers: {_pct(ends['endedLateFraction']).strip()}%; "
              f">2 s after: {ends['over2sLate']}; never ended: {len(ends['neverEnded'])}")
        print(f"    bar time: {ends['missingBarS']:.1f} s missing of {ends['keyDownS']:.0f} s with the key down "
              f"({_pct(ends['missingBarS'] / ends['keyDownS']).strip()}%); {ends['excessBarS']:.1f} s in excess "
              f"after the dampers, against {ends['soundingS']:.0f} s of sounding notes "
              f"({_pct(ends['excessBarS'] / ends['soundingS']).strip()}%)")
    print(f"  notes ended by: {result['detector']['offReasons']}")
    fps = notes["falsePositives"]
    print(f"  false positives (100 ms): {fps['count']}: " + ", ".join(f"{k} {v}" for k, v in fps["byClass"].items())
          + f"; {fps['barS']:.1f} s of bar")
    if fps["count"]:
        print("    " + "; ".join(f"{k} {v}" for k, v in list(fps["byDetail"].items())[:8]))
        if fps["lengthS"]:
            print(f"    length: median {fps['lengthS']['median']:.2f} s, 90th percentile {fps['lengthS']['p90']:.2f} s; "
                  f"white keys from the nearer hand: median {fps['keysFromHand']['median']:.1f}, "
                  f"90th percentile {fps['keysFromHand']['p90']:.1f}")
    print_gate(notes["handGate"]["margins"], notes["handGate"]["before"])
    pedal = result.get("pedal")
    if pedal is None:
        print("  pedal: no pedal detector here")
    else:
        print(f"  pedal ({pedal['detector']['name']}): down {_pct(pedal['trueDownFraction']).strip()}% of the time, "
              f"detected {_pct(pedal['detectedDownFraction']).strip()}%; frames: precision {_pct(pedal['precision'])} "
              f"recall {_pct(pedal['recall'])} F1 {_pct(pedal['f1'])} accuracy {_pct(pedal['accuracy'])}; "
              f"{pedal['detector']['droppedBlocks']} blocks dropped")
        for name in ("down", "up"):
            t = pedal[name]
            err = t["errorMs"]
            print(f"    {name}: {t['true']} true, {t['detected']} detected, {t['matchedWithin500ms']} within 500 ms"
                  + (f"; error median {err['median']:+.0f} ms ({err['p10']:+.0f}..{err['p90']:+.0f}), "
                     f"median |error| {t['medianAbsErrorMs']:.0f} ms" if err else ""))
    if result.get("refine"):
        refine = result["refine"]
        delay = refine["refinerAlone"]["delayMs"]
        print(f"  (refiner alone: delay {delay:.0f} ms taken out; corrected: the live delay)")
        print_refine(refine, notes)


def _prf_line(s: dict) -> str:
    return (f"precision {_pct(s['precision'])}  recall {_pct(s['recall'])}  F1 {_pct(s['f1'])}   "
            f"({s['hits']} hit, {s['missed']} missed, {s['extra']} extra)")


def _bar_line(ends: dict) -> str:
    return (f"bar time missing {_pct(ends['missingBarS'] / ends['keyDownS']).strip()}% of key-down, "
            f"in excess {_pct(ends['excessBarS'] / ends['soundingS']).strip()}% of sounding"
            if ends["keyDownS"] and ends["soundingS"] else "bar time: -")


def print_refine(refine: dict, live: dict) -> None:
    """`live`: the live stream's figures (a clip's "notes", or the totals)."""
    info = refine.get("refiner")
    print("  refine" + (f" ({info['name']}, {info['msPerBlock']} ms a block; {info['reconcileStats']}"
                        + (f"; settings {info['settings']}" if info["settings"] else "") + ")" if info else "") + ":")
    for tolerance in TOLERANCES:
        key = f"onset{round(tolerance * 1000)}ms"
        print(f"    {round(tolerance * 1000):3d} ms  live:      {_prf_line(live[key])}")
        print(f"            corrected: {_prf_line(refine['corrected'][key])}")
        print(f"            refiner:   {_prf_line(refine['refinerAlone'][key])}")
    print(f"    live:      {_bar_line(live['ends'])}")
    print(f"    corrected: {_bar_line(refine['corrected']['ends'])}")
    print(f"    refiner:   {_bar_line(refine['refinerAlone']['ends'])}")
    view = refine["liveView"]
    screen = view.get("onScreenBeforeRetractSMedian", (view.get("onScreenBeforeRetractS") or {}).get("median"))
    late = view.get("addedLateSMedian", (view.get("addedLateS") or {}).get("median"))
    print(f"    live view: {view['retracted']} shown then retracted ({view['retractedFalse']} false, "
          f"{view['retractedTrue']} true)" + (f", on screen median {screen:.2f} s first" if screen is not None else "")
          + f"; {view['added']} added late ({view['addedTrue']} true, {view['addedFalse']} false)"
          + (f", median {late:.2f} s late" if late is not None else "")
          + f"; {view['ended']} live notes ended early")


def print_gate(rows: list[dict], before: dict | None = None) -> None:
    print("  hand gate, by margin in white keys (100 ms onsets):")
    if before:
        print(f"    none: precision {_pct(before['precision'])} recall {_pct(before['recall'])} F1 {_pct(before['f1'])}")
    for row in rows:
        after = row["after"]
        print(f"    {row['marginKeys']:4d}: removes {row['falsePositivesRemoved']:4d} false "
              f"({_pct(row['falsePositivesRemovedFraction']).strip()}%) and {row['trueNotesRemoved']:3d} true "
              f"({_pct(row['trueNotesRemovedFraction']).strip()}%) -> precision {_pct(after['precision'])} "
              f"recall {_pct(after['recall'])} F1 {_pct(after['f1'])}   "
              f"[from held keys: {row['falsePositivesRemovedByHeldKey']} false, {row['trueNotesRemovedByHeldKey']} true]")


def print_total(total: dict) -> None:
    print(f"\n=== ALL ({', '.join(total['clips'])})")
    for tolerance in TOLERANCES:
        s = total[f"onset{round(tolerance * 1000)}ms"]
        print(f"  onsets within {round(tolerance * 1000):3d} ms: precision {_pct(s['precision'])}  "
              f"recall {_pct(s['recall'])}  F1 {_pct(s['f1'])}   "
              f"({s['hits']} hit, {s['missed']} missed, {s['extra']} extra)")
    ends = total["ends"]
    print(f"  possible sustain cuts >100 ms: {ends['possibleSustainCuts']}, "
          f"{ends['missingSustainS']:.1f} s missing of {ends['potentialSustainS']:.1f} s possible extension")
    print(f"  note ends: >100 ms before the key release {_pct(ends['endedEarlyFraction']).strip()}%; "
          f">300 ms after the dampers {_pct(ends['endedLateFraction']).strip()}%; "
          f">2 s after: {ends['over2sLate']}; never ended: {ends['neverEnded']}")
    print(f"    bar time: {ends['missingBarS']:.1f} s missing of {ends['keyDownS']:.0f} s with the key down "
          f"({_pct(ends['missingBarS'] / ends['keyDownS']).strip()}%); {ends['excessBarS']:.1f} s in excess "
          f"after the dampers, against {ends['soundingS']:.0f} s of sounding notes "
          f"({_pct(ends['excessBarS'] / ends['soundingS']).strip()}%)")
    fps = total["falsePositives"]
    print(f"  false positives: {fps['count']}: " + ", ".join(f"{k} {v}" for k, v in fps["byClass"].items())
          + f"; {fps['barS']:.1f} s of bar")
    print_gate(total["handGate"]["margins"])
    if total.get("refine"):
        print_refine(total["refine"], total["refine"]["live"])


def clip_dirs(root: Path, names: list[str]) -> list[Path]:
    if names:
        found = [root / name for name in names]
    else:
        found = sorted(p.parent for p in root.glob("*/truth.json"))
    for path in found:
        if not (path / "truth.json").is_file() or not (path / "audio16k.wav").is_file():
            raise SystemExit(f"{path} has no truth.json and audio16k.wav: run scripts/fetch_eval_data.sh")
    if not found:
        raise SystemExit(f"no clips in {root}: run scripts/fetch_eval_data.sh")
    return found


def main() -> None:
    from pmidi_server.app import parse_setting, split_refine_settings, split_settings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="*", help="clip names (default: every clip in --dir)")
    parser.add_argument("--dir", type=Path, default=None, help="folder of clips (default: data/eval)")
    parser.add_argument(
        "--set", dest="settings", metavar="NAME=VALUE", type=parse_setting, action="append", default=[],
        help="detector setting as for the server, e.g. input_gain=0.5 or pedal.NAME=VALUE (repeatable)",
    )
    parser.add_argument("--level", type=float, default=1.0, help="multiply the audio by this first")
    parser.add_argument("--degrade", choices=DEGRADATIONS, default=None, help="worsen the audio first")
    parser.add_argument("--no-pedal", action="store_true", help="do not run the pedal detector")
    parser.add_argument("--realtime-pedal", action="store_true",
                        help="feed the pedal detector at real-time pace (for one that works on a thread)")
    parser.add_argument("--hand-recent", type=float, default=HAND_RECENT_S, metavar="SECONDS",
                        help="for the hand gate: how long a hand stays over a key it has let go of")
    parser.add_argument("--pedal-threshold", type=int, default=None, metavar="CC",
                        help="score the pedal against CC64 >= this in place of 64")
    parser.add_argument("--refine", action="store_true",
                        help="also run the refiner and reconciler (settings: --set refine.NAME=VALUE)")
    parser.add_argument("--json", type=Path, default=None, help="write everything measured to this file")
    parser.add_argument("--quiet", action="store_true", help="print only the totals")
    args = parser.parse_args()

    rest, refine_settings, reconcile_settings = split_refine_settings(dict(args.settings))
    if (refine_settings or reconcile_settings) and not args.refine:
        parser.error("refine.* settings need --refine")
    note_settings, pedal_settings = split_settings(rest)
    refine = (refine_settings, reconcile_settings) if args.refine else None
    results = []
    for clip in clip_dirs(args.dir or default_eval_dir(), args.clips):
        result = evaluate(clip, note_settings, pedal_settings, args.level, args.degrade,
                          pedal=not args.no_pedal, realtime_pedal=args.realtime_pedal,
                          hand_recent=args.hand_recent, pedal_threshold=args.pedal_threshold,
                          refine=refine)
        results.append(result)
        if not args.quiet:
            print_report(result)
    total = combine(results)
    if len(results) > 1 or args.quiet:
        print_total(total)
    if args.json:
        args.json.write_text(json.dumps({"clips": results, "total": total}, indent=1) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
