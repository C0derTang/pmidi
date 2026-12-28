"""Play a fixture to a running pmidi server at real-time pace, the way the
page does, and check what comes back.

    cd server && uv run python -m pmidi_server.app --port 8767 &
    cd server && uv run python -m tools.stream_fixture piano_e2e --port 8767

Prints every note message as it arrives, then a summary: notes matched
against the fixture's ground truth, whether `seq` values are in order, and
how long after sending a block its events arrived. Exits non-zero if the
stream breaks the protocol (events out of order, a note left on, an `on` for
a note that is on).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np
from websockets.asyncio.client import connect

from pmidi_server.protocol import NoteEvent, encode_block

from .harness import BLOCK_SECONDS, blocks_of, load_fixture, score, transcript_from_events


async def stream(name: str, host: str, port: int, tail_seconds: float) -> int:
    audio, truth = load_fixture(name)
    blocks = blocks_of(audio)
    # Hiss, not zeros, after the recording, so the last notes can end.
    rng = np.random.default_rng(0)
    for _ in range(round(tail_seconds / BLOCK_SECONDS)):
        blocks.append((rng.standard_normal(len(blocks[0])) * 1e-3).astype(np.float32))

    sent_at: dict[int, float] = {}
    notes: list[dict] = []
    turnaround: list[float] = []

    async with connect(f"ws://{host}:{port}/ws") as ws:
        hello = json.loads(await ws.recv())
        print("hello:", hello)

        async def receive() -> None:
            async for message in ws:
                msg = json.loads(message)
                now = time.perf_counter()
                if msg.get("type") != "note":
                    continue
                notes.append(msg)
                turnaround.append(now - sent_at[msg["seq"]])
                print(
                    f"  t={(msg['seq'] + 1) * BLOCK_SECONDS:6.2f}s seq={msg['seq']:4d} "
                    f"{msg['kind']:3s} {msg['midi']:3d}  (+{turnaround[-1] * 1000:.1f} ms after send)"
                )

        receiver = asyncio.create_task(receive())
        start = time.perf_counter()
        for seq, block in enumerate(blocks):
            await asyncio.sleep(max(0.0, start + seq * BLOCK_SECONDS - time.perf_counter()))
            sent_at[seq] = time.perf_counter()
            await ws.send(encode_block(seq, block))
        elapsed = time.perf_counter() - start
        await asyncio.sleep(0.5)
        receiver.cancel()

    print(f"sent {len(blocks)} blocks in {elapsed:.2f} s ({len(blocks) * BLOCK_SECONDS:.2f} s of audio)")
    seqs = [n["seq"] for n in notes]
    in_order = seqs == sorted(seqs)
    transcript = transcript_from_events(
        [(n["seq"], NoteEvent(n["kind"], n["midi"])) for n in notes], len(blocks)
    )
    result = score(truth, transcript.notes)
    print(
        f"notes: {len(result.matched)}/{len(truth)} found, {len(result.extra)} extra, "
        f"left on {transcript.left_on or 'none'}, seq in order: {in_order}, "
        f"contract violations: {transcript.violations or 'none'}"
    )
    if result.onset_delays:
        print(
            f"on delay vs truth: {min(result.onset_delays) * 1000:.0f}..{max(result.onset_delays) * 1000:.0f} ms; "
            f"off error: {min(result.offset_errors) * 1000:+.0f}..{max(result.offset_errors) * 1000:+.0f} ms"
        )
    if turnaround:
        ms = np.array(turnaround) * 1000
        print(
            f"server turnaround (block sent -> its events received): "
            f"mean {ms.mean():.1f} ms, max {ms.max():.1f} ms"
        )
    ok = in_order and not transcript.violations and not transcript.left_on
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fixture", nargs="?", default="piano_e2e")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--tail", type=float, default=1.5, help="seconds of hiss sent after the audio")
    args = parser.parse_args()
    sys.exit(asyncio.run(stream(args.fixture, args.host, args.port, args.tail)))


if __name__ == "__main__":
    main()
