"""Live delivery, historical correction and sustain are separate scoring targets."""

import json

import numpy as np
import pytest

from pmidi_server.protocol import BLOCK
from tools.eval_browser import score_dump
from tools.eval_clip import run_pedal


@pytest.fixture
def dump(tmp_path):
    notes = [
        {"midi": 60 + i, "onset": 1 + i, "offset": 1.1 + i,
         "sounding_offset": 1.5 if i == 0 else 1.1 + i}
        for i in range(6)
    ]
    truth = {"notes": notes, "pedal": [{"on": 1, "off": 1.5}], "duration": 8}
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    zero = 500
    events = []
    for note in notes:
        for kind, field in [("on", "onset"), ("off", "sounding_offset")]:
            stamp = zero + note[field] * 1000
            events.append({"midi": note["midi"], "kind": kind, "timeMs": stamp, "loggedMs": stamp + 150})
    return {
        "clipDir": str(tmp_path), "clip": "test", "videoZeroMs": zero,
        "rawNoteLog": events, "noteLog": [e.copy() for e in events],
        "pedalLog": [
            {"kind": "on", "timeMs": zero + 1000, "loggedMs": zero + 1400},
            {"kind": "off", "timeMs": zero + 1500, "loggedMs": zero + 1900},
        ],
        "noteTimestampCompensationMs": 120,
        "refine": "test",
    }


def test_delayed_log_changes_live_scores_but_not_final(dump):
    result = score_dump(dump, 120)
    live = result["live"]["drawn"]
    assert live["arrivalVsVideoMs"]["median"] == 150
    assert live["arrivalVsAudioStampMs"]["p95"] == 150
    assert live["recallBy200ms"] == 1
    assert result["pedal"]["f1"] == 1
    assert result["pedal"]["atReceipt"]["f1"] == 0.2
    assert result["pedal"]["arrivalVsStampMs"]["median"] == 400

    # One correction is backdated past the recording deadline; a second
    # arrived quickly, but missed the 200 ms deadline.
    dump["noteLog"][0]["loggedMs"] += 2500
    dump["noteLog"][2]["loggedMs"] += 100
    result = score_dump(dump, 120)
    assert result["drawn"]["onset50ms"]["hits"] == 6
    assert result["live"]["drawn"]["onset50ms"]["hits"] == 5
    assert result["live"]["drawn"]["recallBy200ms"] == pytest.approx(4 / 6, abs=0.0001)
    assert result["recording"]["overBudget"] == {"on": 1, "off": 0, "retract": 0}


def test_corrected_onset_does_not_hide_live_false_note_or_late_retraction(dump):
    dump["recordingDelayMs"] = 600
    dump["noteLog"] += [
        {"kind": "on", "midi": 61, "timeMs": 7600, "loggedMs": 7720},
        {"kind": "retract", "midi": 61, "timeMs": 7600, "loggedMs": 8300},
    ]
    result = score_dump(dump, 120)
    assert result["drawn"]["onset50ms"]["extra"] == 0
    assert result["live"]["drawn"]["onset50ms"]["extra"] == 1
    assert result["recording"]["overBudget"]["retract"] == 1


@pytest.mark.parametrize("compensated", [True, False])
def test_pedal_alignment_uses_residual_note_delay_and_preserves_legacy_dumps(dump, compensated):
    # Video can run well behind audio on browser playback.
    skew = -160
    if not compensated:
        dump.pop("noteTimestampCompensationMs")
    for log in ("noteLog", "rawNoteLog", "pedalLog"):
        for e in dump[log]:
            e["timeMs"] += skew
            if not compensated and log != "pedalLog":
                e["timeMs"] += 120
    result = score_dump(dump, 120)
    assert result["pedal"]["audioPathDelayMs"] == skew
    assert result["pedal"]["f1"] == 1
    assert result["drawn"]["onset50ms"]["hits"] == 6


def test_empty_pedal_output_is_a_miss_and_hand_release_can_lose_sustain(dump):
    dump["pedalLog"] = []
    # Release precisely with the physical key, losing all the extension.
    dump["noteLog"][1]["timeMs"] = dump["videoZeroMs"] + 1100
    result = score_dump(dump, None)
    assert result["pedal"]["atReceipt"]["recall"] == result["pedal"]["recall"] == 0
    assert result["handCheck"]["possibleSustainCuts"] == 1
    assert result["drawn"]["ends"]["missingBarS"] == 0
    assert result["drawn"]["ends"]["missingSustainS"] == 0.4
    assert result["drawn"]["ends"]["possibleSustainCuts"] == 1


def test_combined_sustain_is_already_on_the_video_clock(dump):
    dump["config"] = {"barOffsetMs": 100}
    for event in dump["noteLog"]:
        event["timeMs"] += 100
    dump["sustainLog"] = [
        {"kind": "on", "timeMs": 1500, "loggedMs": 1600},
        {"kind": "off", "timeMs": 2000, "loggedMs": 2100},
    ]
    result = score_dump(dump, 120)
    assert result["sustain"]["f1"] == 1
    assert result["sustain"]["atReceipt"]["f1"] == 0.8
    assert result["pedal"]["atReceipt"]["f1"] == 0.2
    assert result["live"]["drawn"]["arrivalVsVideoMs"]["median"] == 150
    assert result["live"]["drawn"]["arrivalVsAudioStampMs"]["median"] == 150


def test_offline_pedal_defaults_to_synchronous(monkeypatch):
    class Probe:
        failed = False
        stats = {"dropped_blocks": 0}

        def __init__(self, path, *, synchronous):
            self.synchronous = synchronous

        def feed(self, block):
            return []

        def close(self):
            pass

    monkeypatch.setattr("pmidi_server.pedal_detector.AudioPedalDetector", Probe)
    audio = np.zeros(BLOCK, dtype=np.float32)
    spans, info = run_pedal(audio)
    assert spans == [] and info["synchronous"] and info["droppedBlocks"] == 0
    with pytest.raises(ValueError, match="--realtime-pedal"):
        run_pedal(audio, {"synchronous": 0})
