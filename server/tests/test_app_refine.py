"""The server with a refiner: scripted detector and refiner over a real socket,
and the pieces app.py uses to wire them in."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from pmidi_server import fake_refine
from pmidi_server.app import (
    ALLOWED_ORIGINS,
    WS_PATH,
    SeqMap,
    handle,
    make_detector_factory,
    make_refine_factory,
    split_refine_settings,
    split_settings,
)
from pmidi_server.fake_detector import PERIOD, SCRIPT
from pmidi_server.protocol import BLOCK, encode_block

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_reconcile import check_invariants  # noqa: E402
from pmidi_server.reconcile import OutEvent  # noqa: E402


async def _run_session(seqs: list[int], settings: dict | None = None) -> list[dict]:
    factory = make_detector_factory(fake=True)
    refine_factory = make_refine_factory(fake=True, reconcile_settings=settings)
    async with serve(
        lambda ws: handle(ws, factory, None, refine_factory), "127.0.0.1", 0, origins=ALLOWED_ORIGINS
    ) as server:
        port = server.sockets[0].getsockname()[1]
        messages: list[dict] = []
        async with connect(f"ws://127.0.0.1:{port}{WS_PATH}") as ws:
            silence = np.zeros(BLOCK, dtype=np.float32)
            for seq in seqs:
                await ws.send(encode_block(seq, silence))
            # Then wait until nothing more comes.
            while True:
                try:
                    messages.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5)))
                except TimeoutError:
                    break
        return messages


def _as_events(messages: list[dict]) -> list[tuple[int, OutEvent]]:
    """For check_invariants: each message dated by its seq; 'sent at' is not
    known over the socket, so it is taken as the largest seq seen so far."""
    out, newest = [], 0
    for m in messages:
        if m["type"] == "note":
            event = OutEvent(m["kind"], m["midi"], m["seq"])
        elif m["type"] == "retract":
            event = OutEvent("retract", m["midi"], m["seq"])
        else:
            continue
        newest = max(newest, m["seq"])
        out.append((newest, event))
    return out


def test_scripted_corrections_reach_the_page():
    n = 3 * PERIOD
    messages = asyncio.run(_run_session(list(range(n))))
    assert messages[0] == {
        "type": "hello", "sampleRate": 16000, "block": 512,
        "detector": "fake", "pedal": None, "refine": "fake",
    }
    body = messages[1:]
    assert all(set(m) == ({"type", "midi", "seq"} | ({"kind"} if m["type"] == "note" else set()))
               for m in body)

    # Every live event is passed, in order, at its own block.
    live = [
        {"type": "note", "kind": ev.kind, "midi": ev.midi, "seq": seq}
        for seq in range(n)
        for ev in SCRIPT.get(seq % PERIOD, [])
    ]
    assert [m for m in body if m["type"] == "note" and m in live] == live

    # E4 in each closing chord is retracted (those decided within n blocks).
    retracts = [m for m in body if m["type"] == "retract"]
    decided = n - fake_refine.DELAY
    assert retracts == [
        {"type": "retract", "midi": 64, "seq": p * PERIOD + 48}
        for p in range(3) if p * PERIOD + 48 + 2 < decided
    ]
    # C5 is added late, dated where it was played.
    added = [m for m in body if m["type"] == "note" and m["midi"] == 72]
    assert added == [
        {"type": "note", "kind": kind, "midi": 72, "seq": p * PERIOD + at}
        for p in range(3) if p * PERIOD + 26 < decided
        for kind, at in (("on", 20), ("off", 26))
    ]
    assert len(retracts) == 2 and len(added) == 6
    check_invariants(_as_events(body), ended=False)


def test_corrections_are_dated_by_the_page_seq_when_blocks_were_dropped():
    # The page dropped every other block: seq goes 1000, 1002, 1004, ...
    n = 2 * PERIOD
    messages = asyncio.run(_run_session([1000 + 2 * i for i in range(n)]))
    retracts = [m for m in messages if m["type"] == "retract"]
    assert retracts == [{"type": "retract", "midi": 64, "seq": 1000 + 2 * 48}]
    added = [m["seq"] for m in messages if m["type"] == "note" and m["midi"] == 72]
    assert added == [1000 + 2 * at for at in (20, 26, PERIOD + 20, PERIOD + 26)]
    # The retract names the seq its "on" carried.
    on = [m for m in messages if m["type"] == "note" and m["midi"] == 64 and m["kind"] == "on"]
    assert retracts[0]["seq"] in [m["seq"] for m in on]


def test_corrections_can_be_switched_off():
    n = 2 * PERIOD
    messages = asyncio.run(_run_session(list(range(n)), {"retract": False, "add": False, "end": False}))
    assert messages[0]["refine"] == "fake"
    assert messages[1:] == [
        {"type": "note", "kind": ev.kind, "midi": ev.midi, "seq": seq}
        for seq in range(n)
        for ev in SCRIPT.get(seq % PERIOD, [])
    ]


def test_refine_settings_go_to_the_reconciler_or_the_refiner():
    rest, refiner, reconcile = split_refine_settings(
        {"input_gain": 2, "pedal.on_threshold": 0.7, "refine.retract": 0,
         "refine.onset_tolerance": 3, "refine.threshold": 0.4}
    )
    assert rest == {"input_gain": 2, "pedal.on_threshold": 0.7}
    assert reconcile == {"retract": 0, "onset_tolerance": 3}
    assert refiner == {"threshold": 0.4}
    assert split_settings(rest) == ({"input_gain": 2}, {"on_threshold": 0.7})


def test_bad_refine_settings_fail_at_startup():
    with pytest.raises(TypeError):
        make_refine_factory(fake=True, reconcile_settings={"no_such_thing": 1})
    with pytest.raises(TypeError):
        make_refine_factory(fake=True, settings={"no_such_thing": 1})


def test_seq_map():
    seqs = SeqMap(capacity=4)
    assert seqs.seq(0) == 0
    for i, seq in enumerate([10, 11, 13, 20, 21, 22]):
        assert seqs.record(seq) == i
    # Remembered: blocks 2..5.
    assert [seqs.seq(b) for b in (2, 3, 4, 5)] == [13, 20, 21, 22]
    # Older: counted back from the oldest remembered.
    assert seqs.seq(1) == 12 and seqs.seq(0) == 11
    assert seqs.seq(-3) == 11
    # Not yet fed: the newest.
    assert seqs.seq(9) == 22


# --------------------------------------------------------------------------
# the real refiner (weights from scripts/fetch_refine_model.sh)


@pytest.fixture(scope="module")
def refine_model_path():
    from pmidi_server.refine_detector import DEFAULT_MODEL_PATH as path

    if not path.is_file():
        pytest.skip(f"refiner weights missing at {path}: run scripts/fetch_refine_model.sh")
    return path


def test_real_refiner_behind_a_real_socket(model_path, refine_model_path, piano):
    """Rendered piano at the pace of a microphone, through the real live
    detector and refiner. What is corrected depends on timing; what must
    hold is the shape of the stream."""
    import threading

    from tools.harness import blocks_of

    audio, _ = piano("restrike")
    hiss = np.random.default_rng(0).normal(0, 0.0005, 3 * 16000).astype(np.float32)
    audio = np.concatenate([audio, hiss])
    factory = make_detector_factory(fake=False, model_path=model_path)
    refine_factory = make_refine_factory(fake=False, model_path=refine_model_path)
    assert refine_factory is not None
    seq0 = 5000

    async def stream() -> list[dict]:
        async with serve(
            lambda ws: handle(ws, factory, None, refine_factory), "127.0.0.1", 0, origins=ALLOWED_ORIGINS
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
                for i, block in enumerate(blocks_of(audio)):
                    await asyncio.sleep(max(0.0, start + i * BLOCK / 16000 - loop.time()))
                    await ws.send(encode_block(seq0 + i, block))
                await asyncio.sleep(0.3)
                receiver.cancel()
            return messages

    messages = asyncio.run(stream())
    assert messages[0]["refine"] == "kong-edwards"
    body = messages[1:]
    assert any(m["type"] == "note" for m in body)
    n = len(blocks_of(audio))
    assert all(seq0 <= m["seq"] < seq0 + n for m in body)
    check_invariants(_as_events(body), ended=False)
    # The connection is closed: the refiner's worker thread is gone.
    assert [t for t in threading.enumerate() if t.name == "pmidi-refine"] == []
