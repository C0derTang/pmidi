"""End-to-end over a real socket with the scripted detector."""

import asyncio
import json

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from pmidi_server import fake_pedal
from pmidi_server.app import (
    ALLOWED_ORIGINS,
    WS_PATH,
    handle,
    make_detector_factory,
    make_pedal_factory,
    split_settings,
)
from pmidi_server.fake_detector import PERIOD, SCRIPT
from pmidi_server.protocol import BLOCK, encode_block


async def _run_session(n_blocks: int, pedal: bool = False) -> list[dict]:
    factory = make_detector_factory(fake=True)
    pedal_factory = make_pedal_factory(fake=True) if pedal else None
    async with serve(
        lambda ws: handle(ws, factory, pedal_factory), "127.0.0.1", 0, origins=ALLOWED_ORIGINS
    ) as server:
        port = server.sockets[0].getsockname()[1]
        messages: list[dict] = []
        async with connect(f"ws://127.0.0.1:{port}{WS_PATH}") as ws:
            silence = np.zeros(BLOCK, dtype=np.float32)
            for seq in range(n_blocks):
                await ws.send(encode_block(seq, silence))
            expected_notes = sum(len(SCRIPT.get(i % PERIOD, [])) for i in range(n_blocks))
            if pedal:
                expected_notes += sum(1 for i in range(n_blocks) if i % PERIOD in fake_pedal.SCRIPT)
            for _ in range(1 + expected_notes):
                messages.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=5)))
        return messages


def test_fake_session_emits_scripted_notes_in_order():
    messages = asyncio.run(_run_session(PERIOD))
    assert messages[0] == {
        "type": "hello",
        "sampleRate": 16000,
        "block": 512,
        "detector": "fake",
        "pedal": None,
        "refine": None,
    }

    notes = messages[1:]
    expected = [
        {"type": "note", "kind": ev.kind, "midi": ev.midi, "seq": seq}
        for seq in range(PERIOD)
        for ev in SCRIPT.get(seq, [])
    ]
    assert notes == expected
    # Every note that turned on was turned off.
    on = sorted(n["midi"] for n in notes if n["kind"] == "on")
    off = sorted(n["midi"] for n in notes if n["kind"] == "off")
    assert on == off


def test_fake_session_reports_the_pedal_at_the_block_it_moved():
    messages = asyncio.run(_run_session(PERIOD, pedal=True))
    assert messages[0]["pedal"] == "fake"
    pedal = [m for m in messages if m["type"] == "pedal"]
    # "on" is noticed at block 50 but happened two blocks earlier.
    assert pedal == [
        {"type": "pedal", "kind": "on", "seq": 48},
        {"type": "pedal", "kind": "off", "seq": 62},
    ]
    # Notes are unaffected and still in order.
    notes = [m for m in messages if m["type"] == "note"]
    assert len(notes) == sum(len(SCRIPT.get(i, [])) for i in range(PERIOD))


def test_pedal_settings_are_split_off_by_prefix():
    notes, pedal = split_settings({"input_gain": 2, "pedal.threshold": 0.4})
    assert notes == {"input_gain": 2}
    assert pedal == {"threshold": 0.4}


def test_missing_pedal_model_means_no_pedal_not_a_crash():
    # The stub (and later, a missing weights file) raises FileNotFoundError.
    from pmidi_server import pedal_detector

    try:
        pedal_detector.AudioPedalDetector(None)
    except FileNotFoundError:
        assert make_pedal_factory(fake=False) is None


def test_unknown_path_is_refused():
    async def run() -> int:
        factory = make_detector_factory(fake=True)
        async with serve(lambda ws: handle(ws, factory), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}/nope") as ws:
                try:
                    await asyncio.wait_for(ws.recv(), timeout=5)
                except Exception:
                    pass
                return ws.close_code or 0

    assert asyncio.run(run()) == 1008
