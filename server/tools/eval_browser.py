"""Score what the page logged while playing the evaluation clips.

    cd web && PMIDI_EVAL=1 PMIDI_WEB_PORT=5176 npx playwright test e2e/eval.spec.ts
    cd server && uv run python -m tools.eval_browser ../web/test-results/eval/*.json

web/e2e/eval.spec.ts plays each clip's video.mp4 through the page and writes
one JSON file per clip: the notes as the detector reported them
(`rawNoteLog`), the notes as drawn after the hand check (`noteLog`), the
raw pedal changes (`pedalLog`), combined hand/audio sustain (`sustainLog`),
and when the video was at time zero on the
page's clock. This scores all three against the clip's truth.json with the
same code as tools.eval_clip, and says what the hand check did: which of the
detector's notes it dropped, and how many of those were really played.

Times. A note stamp includes audio path skew and the residual detector lag
after the page compensates for model lookahead (zero compensation for old
dumps). Measure and remove the combined lag for recognition scores. For
pedal stamps remove only audio path skew, estimated by subtracting the
residual detector lag. The offline reference lag comes from audio16k.wav
or --detector-delay-ms. Arrival times are measured against video directly.

Corrections. With a second-pass detector on the server, the logs also hold
'retract' events (the earlier 'on' with the same midi and timeMs never
happened) and late notes dated in the past. Notes are scored in their final
state: retracted notes removed, late ones in. `drawnAsShown` scores what was
on screen before the retracts (a retracted bar that was still held is taken
to end when its retract was logged), and `corrections` counts how many drawn
notes were later retracted, how many of those were really played, and how
many notes arrived late. `live` uses only prompt onsets, including subsequently
retracted ones. Browser arrival is the log callback, before painting.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from .eval_clip import (
    Detected,
    _spread,
    detection_delay,
    match_onsets,
    print_gate,
    prf,
    read_wav,
    run_notes,
    score_notes,
    score_pedal,
)
from .eval_truth import Truth, load_truth

#: A note that reached the page this much after its own time came late (a
#: correction from the second-pass detector, not the live detector's usual
#: delay), seconds. Matches LATE_NOTE_MS in web/src/render/barModel.ts.
LATE_NOTE_S = 0.3


@dataclass
class NoteLog:
    """A note log read in order, corrections applied."""

    #: The notes in their final state: retracted ones left out.
    final: list[Detected] = field(default_factory=list)
    #: Every note that was shown, retracted ones included.
    shown: list[Detected] = field(default_factory=list)
    #: The notes that were later retracted (also in `shown`).
    retracted: list[Detected] = field(default_factory=list)
    #: Notes that reached the page more than LATE_NOTE_S after their onset.
    late: list[Detected] = field(default_factory=list)
    #: How long after its note's onset each retract arrived, seconds.
    retract_delays: list[float] = field(default_factory=list)


def read_log(events: list[dict], zero_ms: float, shift_ms: float = 0.0) -> NoteLog:
    """Pair the page's on/off events into notes, in seconds from the start of
    the clip, and apply its retracts. A retract takes back the 'on' of the
    same midi and timeMs; no 'off' follows it."""
    log = NoteLog()
    open_notes: dict[int, Detected] = {}
    by_onset: dict[tuple[int, float], Detected] = {}
    gone: set[int] = set()

    def seconds(ms: float) -> float:
        return (ms - zero_ms - shift_ms) / 1000.0

    for event in events:
        midi = event["midi"]
        t = seconds(event["timeMs"])
        kind = event["kind"]
        if kind == "on":
            if midi in open_notes:
                continue
            note = Detected(midi, t)
            open_notes[midi] = note
            by_onset[(midi, event["timeMs"])] = note
            log.shown.append(note)
            logged = event.get("loggedMs")
            if logged is not None and (logged - event["timeMs"] + shift_ms) / 1000.0 > LATE_NOTE_S:
                log.late.append(note)
        elif kind == "retract":
            note = by_onset.pop((midi, event["timeMs"]), None)
            if note is None:
                continue
            gone.add(id(note))
            log.retracted.append(note)
            logged = event.get("loggedMs")
            if logged is not None:
                log.retract_delays.append((logged - event["timeMs"] + shift_ms) / 1000.0)
            if open_notes.get(midi) is note:
                del open_notes[midi]
                # As shown: the bar went when the retract came.
                if logged is not None:
                    note.off = max(note.on, seconds(logged))
        else:
            note = open_notes.pop(midi, None)
            if note is not None:
                note.off = max(note.on, t)
    log.final = [note for note in log.shown if id(note) not in gone]
    return log


def notes_from_log(events: list[dict], zero_ms: float, shift_ms: float = 0.0) -> list[Detected]:
    """The notes of a log in their final state, in seconds from the start of the clip."""
    return read_log(events, zero_ms, shift_ms).final


def spans_from_log(events: list[dict], zero_ms: float, shift_ms: float, duration: float,
                   clock: str = "timeMs"):
    spans: list[tuple[float, float]] = []
    since: float | None = None
    for event in events:
        t = (event[clock] - zero_ms - shift_ms) / 1000.0
        if event["kind"] == "on":
            if since is None:
                since = t
        elif since is not None:
            spans.append((since, t))
            since = None
    if since is not None:
        spans.append((since, duration))
    return [(max(a, 0.0), min(b, duration)) for a, b in spans if a < duration and b > 0]


def score_live(truth: Truth, events: list[dict], zero_ms: float, delay: float, shift_ms: float = 0) -> dict | None:
    """Match by musical timestamp, then measure receipt against MIDI on the video clock.

    An onset more than 300 ms behind its audio stamp is late whether caused
    by correction, hand rescue or a stall. Never give these live credit.
    """
    ons = [e for e in events if e["kind"] == "on"]
    if any("loggedMs" not in e for e in ons):
        return None  # Legacy log without arrival timestamps.
    live = [e for e in ons if e["loggedMs"] - e["timeMs"] + shift_ms <= LATE_NOTE_S * 1000]
    notes = [Detected(e["midi"], (e["timeMs"] - zero_ms - shift_ms) / 1000) for e in live]
    pairs, missed, extra = match_onsets(truth.notes, notes, delay, 0.05)
    arrivals = [live[j]["loggedMs"] - zero_ms - truth.notes[i].onset * 1000 for i, j in pairs]
    count = len(pairs) + len(missed)
    return {
        "onset50ms": prf(len(pairs), len(extra), len(missed)),
        "lateOnsets": len(ons) - len(live),
        "arrivalVsVideoMs": _spread(arrivals),
        "arrivalVsAudioStampMs": _spread([live[j]["loggedMs"] - live[j]["timeMs"] + shift_ms
                                          for _, j in pairs]),
        "recallBy200ms": round(sum(t <= 200 for t in arrivals) / count, 4) if count else None,
    }


def score_dump(dump: dict, detector_delay_ms: float | None) -> dict:
    clip_dir = Path(dump["clipDir"])
    truth = load_truth(clip_dir / "truth.json")
    zero = dump["videoZeroMs"]
    bar_offset = float(dump.get("config", {}).get("barOffsetMs", 0.0))

    raw_log = read_log(dump["rawNoteLog"], zero)
    raw = raw_log.final
    # Drawn notes are on the video clock: the audio clock plus barOffsetMs.
    drawn_log = read_log(dump["noteLog"], zero, bar_offset)
    drawn = drawn_log.final
    compensated_ms = float(dump.get("noteTimestampCompensationMs", 0))
    delay = detection_delay(truth.notes, raw, initial=0.13 - compensated_ms / 1000)
    result = {
        "clip": dump["clip"],
        "url": dump.get("url"),
        "serverSettings": dump.get("serverSettings"),
        "refine": dump.get("refine"),
        "fusionStats": dump.get("fusionStats"),
        "handsStatus": dump.get("handsStatus"),
        "pageErrors": dump.get("pageErrors"),
        "videoZeroSpreadMs": dump.get("videoZeroSpreadMs"),
        "raw": score_notes(truth, raw, delay),
        "drawn": score_notes(truth, drawn, delay),
        "live": {
            "raw": score_live(truth, dump["rawNoteLog"], zero, delay),
            "drawn": score_live(truth, dump["noteLog"], zero, delay, bar_offset),
        },
        "drawnAsShown": None,
    }

    # What the second-pass detector changed.
    corrections = {
        "detectorRetracted": len(raw_log.retracted),
        "detectorLate": len(raw_log.late),
        "drawnRetracted": len(drawn_log.retracted),
        "drawnRetractedPlayed": 0,
        "drawnLate": 0,
        "drawnLatePlayed": 0,
        "retractDelayS": None,
    }
    if drawn_log.retracted:
        result["drawnAsShown"] = score_notes(truth, drawn_log.shown, delay)
        pairs, _, _ = match_onsets(truth.notes, drawn_log.retracted, delay, 0.10)
        corrections["drawnRetractedPlayed"] = len(pairs)
    # Late among the drawn: those the detector sent late (the hand check also
    # passes notes on late, when it brings one back).
    late_raw = {(note.midi, round(note.on, 3)) for note in raw_log.late}
    drawn_late = [note for note in drawn_log.final if (note.midi, round(note.on, 3)) in late_raw]
    corrections["drawnLate"] = len(drawn_late)
    if drawn_late:
        pairs, _, _ = match_onsets(truth.notes, drawn_late, delay, 0.10)
        corrections["drawnLatePlayed"] = len(pairs)
    if drawn_log.retract_delays:
        ordered = sorted(drawn_log.retract_delays)
        corrections["retractDelayS"] = {
            "median": round(ordered[len(ordered) // 2], 3),
            "max": round(ordered[-1], 3),
        }
    result["corrections"] = corrections
    # A past-view frame can only include changes that arrived before its
    # recording delay elapsed. Use the actual display stamp (including offset).
    budget = dump.get("recordingDelayMs", 2500 if dump.get("refine") else 500)
    if all("loggedMs" in event for event in dump["noteLog"]):
        result["recording"] = {
            "budgetMs": budget,
            "overBudget": {
                kind: sum(e["loggedMs"] - e["timeMs"] > budget for e in dump["noteLog"] if e["kind"] == kind)
                for kind in ("on", "off", "retract")
            },
        }

    # What the hand check did to the detector's notes.
    pairs, _, _ = match_onsets(truth.notes, raw, delay, 0.10)
    real = {j: truth.notes[i] for i, j in pairs}
    drawn_by_key: dict[int, list[Detected]] = {}
    for note in drawn:
        drawn_by_key.setdefault(note.midi, []).append(note)
    dropped_true = dropped_false = shortened = sustain_cuts = 0
    dropped = []
    for j, note in enumerate(raw):
        same = [d for d in drawn_by_key.get(note.midi, []) if abs(d.on - note.on) <= 0.02]
        if not same:
            dropped_true += j in real
            dropped_false += j not in real
            dropped.append({"midi": note.midi, "time": round(note.on - delay, 3), "played": j in real})
        elif note.off is not None and same[0].off is not None and same[0].off < note.off - 0.02:
            shortened += 1
            ref = real.get(j)
            # Hand-frame offs are already on the video clock. Undo read_log's
            # offset removal, without applying audio-path delay to a hand frame.
            end = same[0].off + bar_offset / 1000
            if ref and not ref.clipped_end and ref.offset <= end < ref.sounding_offset - 0.1:
                sustain_cuts += 1
    result["handCheck"] = {
        "detectorNotes": len(raw),
        "drawnNotes": len(drawn),
        "droppedFalse": dropped_false,
        "droppedTrue": dropped_true,
        "endedEarlier": shortened,
        "possibleSustainCuts": sustain_cuts,
        "dropped": dropped,
    }

    # The pedal.
    result["pedal"] = None
    if "pedalLog" in dump:
        events = dump["pedalLog"]
        if detector_delay_ms is None and events:
            audio, _ = read_wav(clip_dir / "audio16k.wav")
            # Previews do not change the nominal decision block.
            offline, _ = run_notes(audio, {"preview_min_prob": None})
            detector_delay_ms = detection_delay(truth.notes, offline) * 1000
        path_ms = delay * 1000 - detector_delay_ms + compensated_ms if detector_delay_ms is not None else None
        spans = spans_from_log(events, zero, path_ms or 0, truth.duration)
        result["pedal"] = {
            "audioPathDelayMs": round(path_ms, 1) if path_ms is not None else None,
            "detectorDelayMs": round(detector_delay_ms, 1) if detector_delay_ms is not None else None,
            "noteTimestampCompensationMs": compensated_ms,
            **score_pedal(truth, spans),
        }
        if all("loggedMs" in e for e in events):
            result["pedal"]["arrivalVsStampMs"] = _spread([e["loggedMs"] - e["timeMs"] for e in events])
            result["pedal"]["atReceipt"] = score_pedal(
                truth, spans_from_log(events, zero, 0, truth.duration, clock="loggedMs")
            )
    if "sustainLog" in dump:
        # Fused events mix video hand frames and already shifted pedal
        # stamps. Score the actual display timeline, without another shift.
        fused = dump["sustainLog"]
        result["sustain"] = score_pedal(truth, spans_from_log(fused, zero, 0, truth.duration))
        if all("loggedMs" in e for e in fused):
            result["sustain"]["atReceipt"] = score_pedal(
                truth, spans_from_log(fused, zero, 0, truth.duration, clock="loggedMs")
            )
    return result


def print_result(result: dict) -> None:
    print(f"\n=== {result['clip']} in the browser  ({result['url']})")
    if result["pageErrors"]:
        print(f"  page errors: {result['pageErrors']}")
    print(f"  hands: {result['handsStatus']}; fusion: {result['fusionStats']}")
    for name, live in result["live"].items():
        if live is None:
            continue
        arrival = live["arrivalVsVideoMs"]
        print(f"  live {name}: 50 ms F1 {live['onset50ms']['f1'] * 100:.1f}, "
              f"{live['lateOnsets']} late onsets excluded"
              + (f", receipt vs video median {arrival['median']:.0f} ms, p95 {arrival['p95']:.0f} ms"
                 if arrival else ""))
    if recording := result.get("recording"):
        print(f"  messages beyond {recording['budgetMs']} ms recording delay: {recording['overBudget']}")
    rows = [("raw", "detector"), ("drawn", "drawn   ")]
    if result.get("drawnAsShown"):
        rows.append(("drawnAsShown", "as shown"))
    for name, title in rows:
        notes = result[name]
        a, b = notes["onset50ms"], notes["onset100ms"]
        ends = notes["ends"]
        fps = notes["falsePositives"]
        print(f"  {title}: {notes['detectedNotes']} notes, delay {notes['delayMs']:.0f} ms; "
              f"50 ms: P {a['precision'] * 100:.1f} R {a['recall'] * 100:.1f} F1 {a['f1'] * 100:.1f}; "
              f"100 ms: P {b['precision'] * 100:.1f} R {b['recall'] * 100:.1f} F1 {b['f1'] * 100:.1f}; "
              f"false {fps['count']} ({'/'.join(str(v) for v in fps['byClass'].values())} retrigger/harmonic/unrelated, "
              f"{fps['barS']:.1f} s of bar); bar missing {ends['missingBarS']:.1f} s of {ends['keyDownS']:.0f} s, "
              f"excess {ends['excessBarS']:.1f} s")
    fixes = result.get("corrections")
    if fixes and (result.get("refine") or fixes["detectorRetracted"] or fixes["detectorLate"]):
        delays = fixes["retractDelayS"]
        print(f"  corrections ({result.get('refine') or 'refiner'}): detector {fixes['detectorRetracted']} retracted, "
              f"{fixes['detectorLate']} late; drawn {fixes['drawnRetracted']} later retracted "
              f"({fixes['drawnRetractedPlayed']} of them really played), {fixes['drawnLate']} late "
              f"({fixes['drawnLatePlayed']} played)"
              + (f"; retracts came {delays['median']:.2f} s after onset (max {delays['max']:.2f})" if delays else ""))
    check = result["handCheck"]
    print(f"  hand check: dropped {check['droppedFalse']} false and {check['droppedTrue']} true notes "
          f"of {check['detectorNotes']}, ended {check['endedEarlier']} earlier "
          f"({check['possibleSustainCuts']} possible sustain cuts)")
    print("  what a gate on the true hands could do to the detector's notes:")
    print_gate(result["raw"]["handGate"]["margins"], result["raw"]["handGate"]["before"])
    if "atReceipt" in result.get("sustain", {}):
        fused = result["sustain"]
        print(f"  combined sustain: F1 {fused['f1'] * 100:.1f} on video timeline, "
              f"{fused['atReceipt']['f1'] * 100:.1f} at receipt")
    pedal = result["pedal"]
    if pedal is None:
        print("  pedal: the page logged no pedal events")
    else:
        print(f"  pedal: frames P {pedal['precision'] * 100:.1f} R {pedal['recall'] * 100:.1f} "
              f"F1 {pedal['f1'] * 100:.1f} (down {pedal['trueDownFraction'] * 100:.0f}% of the time, "
              f"detected {pedal['detectedDownFraction'] * 100:.0f}%)"
              + (f"; audio path {pedal['audioPathDelayMs']:.0f} ms taken out"
                 if pedal["audioPathDelayMs"] is not None else "; no pedal events"))
        if "atReceipt" in pedal:
            age = pedal["arrivalVsStampMs"]
            print(f"    pedal at receipt: F1 {pedal['atReceipt']['f1'] * 100:.1f}"
                  + (f"; stamp to receipt median {age['median']:.0f} ms, p95 {age['p95']:.0f} ms"
                     if age else ""))
        for name in ("down", "up"):
            t = pedal[name]
            err = t["errorMs"]
            print(f"    {name}: {t['true']} true, {t['detected']} detected, {t['matchedWithin500ms']} within 500 ms"
                  + (f"; error median {err['median']:+.0f} ms, median |error| {t['medianAbsErrorMs']:.0f} ms" if err else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dumps", nargs="+", type=Path, help="files written by web/e2e/eval.spec.ts")
    parser.add_argument("--detector-delay-ms", type=float, default=None,
                        help="the note detector's own delay (default: measured offline per clip)")
    parser.add_argument("--json", type=Path, default=None, help="write the scores here")
    args = parser.parse_args()

    results = []
    for path in args.dumps:
        result = score_dump(json.loads(path.read_text()), args.detector_delay_ms)
        results.append(result)
        print_result(result)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
