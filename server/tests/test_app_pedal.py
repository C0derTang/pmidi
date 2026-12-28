"""The real pedal detector behind a real socket, the way the page talks to it.

Needs the pedal weights and the fixtures (see conftest.py); skips without.

Over a socket the detector runs on its worker thread, and which audio each
run of the network covers depends on timing, so this test checks what must
hold whatever the timing. That changes are dated to the right block is shown
in test_pedal_detector.py, and that the threaded detector agrees with the
synchronous one when it keeps up, in test_pedal_model.py.
"""

import asyncio
import json
import threading

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from pmidi_server.app import (
    ALLOWED_ORIGINS,
    WS_PATH,
    handle,
    make_detector_factory,
    make_pedal_factory,
)
from pmidi_server.fake_detector import PERIOD, SCRIPT
from pmidi_server.pedal_detector import AudioPedalDetector
from pmidi_server.protocol import BLOCK, SAMPLE_RATE, encode_block
from tools.harness import blocks_of
from tools.pedal_harness import run_pedal

BLOCK_SECONDS = BLOCK / SAMPLE_RATE


async def _stream(pedal_model_path, audio: np.ndarray, settings: dict) -> list[dict]:
    """Send `audio` at the pace of a microphone; return everything received."""
    factory = make_detector_factory(fake=True)  # scripted notes: only the pedal is under test
    pedal_factory = make_pedal_factory(fake=False, model_path=pedal_model_path, settings=settings)
    assert pedal_factory is not None
    async with serve(
        lambda ws: handle(ws, factory, pedal_factory), "127.0.0.1", 0, origins=ALLOWED_ORIGINS
    ) as server:
        port = server.sockets[0].getsockname()[1]
        messages: list[dict] = []
        async with connect(f"ws://127.0.0.1:{port}{WS_PATH}") as ws:

            async def receive() -> None:
                async for message in ws:
                    messages.append(json.loads(message))

            receiver = asyncio.create_task(receive())
            loop = asyncio.get_running_loop()
            start = loop.time()
            for seq, block in enumerate(blocks_of(audio)):
                await asyncio.sleep(max(0.0, start + seq * BLOCK_SECONDS - loop.time()))
                await ws.send(encode_block(seq, block))
            await asyncio.sleep(0.3)
            receiver.cancel()
        return messages


def test_pedal_changes_come_back_over_the_socket(pedal_model_path, piano):
    # Rendered piano, played without pedal. With thresholds this low the
    # detector reports presses on it all the same, which is all that is
    # wanted here: something to send.
    audio, _ = piano("overlap")
    # A second of faint hiss at the end: a change is reported with the block
    # that follows its being decided, so the stream has to go on a little.
    hiss = np.random.default_rng(0).normal(0, 0.0005, SAMPLE_RATE).astype(np.float32)
    audio = np.concatenate([audio, hiss])
    n_blocks = len(blocks_of(audio))
    settings = {"on_threshold": 0.3, "off_threshold": 0.2}

    expected = run_pedal(AudioPedalDetector(pedal_model_path, synchronous=True, **settings), audio)
    assert len(expected.changes("on")) >= 2, "fixture should make the detector report presses"

    messages = asyncio.run(_stream(pedal_model_path, audio, settings))
    assert messages[0] == {
        "type": "hello",
        "sampleRate": 16000,
        "block": 512,
        "detector": "fake",
        "pedal": "kong_pedal",
        "refine": None,
    }
    pedal = [m for m in messages if m["type"] == "pedal"]
    assert all(set(m) == {"type", "kind", "seq"} for m in pedal)
    kinds = [m["kind"] for m in pedal]
    assert kinds == (["on", "off"] * len(kinds))[: len(kinds)], "changes must alternate, on first"
    seqs = [m["seq"] for m in pedal]
    assert seqs == sorted(seqs), "changes must be dated in the order they happened"
    assert all(0 <= seq < n_blocks for seq in seqs)
    # Each change is dated to a block before the one that was being processed
    # when it was sent: every message that follows it belongs to a later block.
    for at, message in enumerate(messages):
        if message["type"] == "pedal":
            later = [m["seq"] for m in messages[at + 1 :] if m["type"] == "note"]
            assert all(seq >= message["seq"] for seq in later)
    # Much the same as with the network run in step with the audio.
    assert abs(len(pedal) - len(expected.events)) <= 2

    # The notes are untouched by all this.
    notes = [m for m in messages if m["type"] == "note"]
    assert notes == [
        {"type": "note", "kind": event.kind, "midi": event.midi, "seq": seq}
        for seq in range(n_blocks)
        for event in SCRIPT.get(seq % PERIOD, [])
    ]
    # The connection is closed: its worker thread is gone.
    assert [t for t in threading.enumerate() if t.name == "pmidi-pedal"] == []
