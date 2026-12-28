import json

import numpy as np
import pytest

from pmidi_server.protocol import (
    BLOCK,
    BLOCK_BYTES,
    NoteEvent,
    decode_block,
    encode_block,
    hello_message,
    note_message,
    pedal_message,
    retract_message,
)


def test_block_round_trip():
    samples = np.linspace(-1, 1, BLOCK, dtype=np.float32)
    data = encode_block(123456, samples)
    assert len(data) == BLOCK_BYTES
    seq, decoded = decode_block(data)
    assert seq == 123456
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, samples)


def test_decode_rejects_wrong_size():
    with pytest.raises(ValueError):
        decode_block(b"\x00" * (BLOCK_BYTES - 1))


def test_encode_rejects_wrong_length():
    with pytest.raises(ValueError):
        encode_block(0, np.zeros(BLOCK + 1, dtype=np.float32))


def test_messages_are_json_with_expected_fields():
    hello = json.loads(hello_message("fake"))
    assert hello == {
        "type": "hello",
        "sampleRate": 16000,
        "block": 512,
        "detector": "fake",
        "pedal": None,
        "refine": None,
    }
    assert json.loads(hello_message("fake", "p"))["pedal"] == "p"
    assert json.loads(pedal_message("on", 9)) == {"type": "pedal", "kind": "on", "seq": 9}
    note = json.loads(note_message(NoteEvent("on", 60), 7))
    assert note == {"type": "note", "kind": "on", "midi": 60, "seq": 7}


def test_retract_message_and_refine_in_hello():
    assert json.loads(retract_message(64, 1234)) == {"type": "retract", "midi": 64, "seq": 1234}
    assert json.loads(hello_message("d", "p", "kong")) == {
        "type": "hello", "sampleRate": 16000, "block": 512,
        "detector": "d", "pedal": "p", "refine": "kong",
    }
    assert json.loads(hello_message("d"))["refine"] is None
