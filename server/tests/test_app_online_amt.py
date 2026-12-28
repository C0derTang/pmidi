"""The real detector behind a real socket, the way the page talks to it."""

import asyncio
import json

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from pmidi_server.app import ALLOWED_ORIGINS, WS_PATH, handle, make_detector_factory
from pmidi_server.online_amt_detector import OnlineAmtDetector
from pmidi_server.protocol import encode_block
from tools.harness import blocks_of, run_detector


async def _stream(model_path, audio, n_notes: int, *, predict=False) -> list[dict]:
    """Send `audio` block by block; return the hello and `n_notes` note
    messages, plus anything else that arrives shortly after."""
    factory = make_detector_factory(fake=False, model_path=model_path)
    async with serve(lambda ws: handle(ws, factory), "127.0.0.1", 0, origins=ALLOWED_ORIGINS) as server:
        port = server.sockets[0].getsockname()[1]
        messages: list[dict] = []
        url = f"ws://127.0.0.1:{port}{WS_PATH}"
        async with connect(url + ("?predict=1" if predict else "")) as ws:
            for seq, block in enumerate(blocks_of(audio)):
                await ws.send(encode_block(seq, block))
            while len(messages) < 1 + n_notes:
                messages.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=20)))
            try:
                while True:
                    messages.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5)))
            except TimeoutError:
                pass
        return messages


def test_notes_come_back_over_the_socket(model_path, piano):
    audio, _ = piano("single_mid")
    expected = run_detector(OnlineAmtDetector(model_path), audio).events
    assert expected, "fixture should produce notes"

    messages = asyncio.run(_stream(model_path, audio, len(expected)))
    assert messages[0] == {
        "type": "hello",
        "sampleRate": 16000,
        "block": 512,
        "detector": "online_amt",
        "pedal": None,
        "refine": None,
    }
    notes = messages[1:]
    # Exactly what the detector gives when fed directly, each event tagged
    # with the sequence number of the block that produced it.
    assert notes == [
        {"type": "note", "kind": event.kind, "midi": event.midi, "seq": block}
        for block, event in expected
    ]
    seqs = [n["seq"] for n in notes]
    assert seqs == sorted(seqs)


def test_previews_arrive_a_block_early_and_preserve_confirmed_note_identities(model_path, piano):
    audio, _ = piano("single_mid")
    expected = run_detector(OnlineAmtDetector(model_path, preview_min_prob=None), audio).events
    notes = asyncio.run(_stream(model_path, audio, len(expected), predict=True))[1:]
    assert any(note.get("early") for note in notes)
    for note in notes:
        assert note["type"] == "note"
        ahead = note["seq"] - note["decisionSeq"]
        assert ahead == (1 if note.get("early") else 0)
        if ahead:
            assert note["kind"] == "on"
    assert [(n["seq"], n["kind"], n["midi"]) for n in notes] == [
        (block, event.kind, event.midi) for block, event in expected
    ]
