import json

from pmidi_server.delivery import NoteDelivery
from pmidi_server.reconcile import OutEvent


def test_hold_until_actual_release_without_double_strike():
    stream = NoteDelivery()
    early, = stream.send(9, [], [60, 60])
    assert json.loads(early) == {
        "type": "note", "kind": "on", "midi": 60, "early": True, "seq": 10, "decisionSeq": 9
    }
    assert stream.send(10, [OutEvent("on", 60, 10)], [60]) == []
    ended, = stream.send(12, [OutEvent("off", 60, 12)], [])
    assert json.loads(ended)["kind"] == "off"
    assert json.loads(ended)["decisionSeq"] == 12


def test_unconfirmed_prediction_is_retracted_before_any_late_add():
    stream = NoteDelivery()
    stream.send(8, [], [51])
    result = stream.send(9, [OutEvent("on", 51, 2), OutEvent("off", 51, 4)], [])
    assert [json.loads(m) for m in result] == [
        {"type": "retract", "midi": 51, "seq": 9},
        {"type": "note", "midi": 51, "kind": "on", "seq": 2, "decisionSeq": 9},
        {"type": "note", "midi": 51, "kind": "off", "seq": 4, "decisionSeq": 9},
    ]


def test_retraction_of_old_note_leaves_newer_attack_active():
    stream = NoteDelivery()
    stream.send(0, [], [72])
    stream.send(1, [OutEvent("on", 72, 1)], [])
    stream.send(5, [OutEvent("off", 72, 5), OutEvent("on", 72, 5)], [])
    retract, = stream.send(20, [OutEvent("retract", 72, 1)], [72])
    assert json.loads(retract) == {"type": "retract", "midi": 72, "seq": 1}


def test_future_sequence_wrap_and_gap():
    stream = NoteDelivery()
    early, = stream.send(0xFFFFFFFF, [], [60])
    assert json.loads(early)["seq"] == 0
    lost, confirmed = stream.send(1, [OutEvent("on", 60, 1)], [])
    assert json.loads(lost)["type"] == "retract"
    assert json.loads(confirmed)["seq"] == 1
