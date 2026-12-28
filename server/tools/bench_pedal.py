"""What the pedal detector costs the note detector, in real time.

    cd server && uv run python -m tools.bench_pedal
    cd server && uv run python -m tools.bench_pedal --seconds 120 --rounds 3 --set hop_blocks=2
    cd server && uv run python -m tools.bench_pedal --audio ../data/eval/reminiscence/audio16k.wav

Feeds audio block by block at the pace a microphone would (one 32 ms block
every 32 ms) to the note detector and the pedal detector, called the way
app.py calls them: the note detector's `feed` through the event loop's
thread pool, then the pedal detector's `feed` on the event loop. Passes
without and with the pedal detector alternate, so that whatever else the
machine is doing affects both alike. Reports, per configuration:

* how long the note detector's `feed` took (this is what must not get worse);
* how long the pedal detector's `feed` took (it must stay negligible);
* how late the loop was in getting to each block;
* how the pedal worker did: time per run of the network, blocks per run;
* how long after a change the page would be told of it, with the network's
  run time included;
* CPU time used by the whole process, as a share of one core.

Needs both models (scripts/fetch_model.sh, scripts/fetch_pedal_model.sh) and,
unless --audio is given, the fixtures (uv run python -m tools.make_fixtures).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

import numpy as np
import torch

from pmidi_server.app import parse_setting
from pmidi_server.online_amt_detector import OnlineAmtDetector
from pmidi_server.pedal_detector import AudioPedalDetector

from .bench_detector import ACCURACY_FIXTURES
from .harness import BLOCK_SECONDS, blocks_of, load_fixture, read_wav


def _line(label: str, seconds: list[float]) -> str:
    ms = np.array(seconds) * 1000
    return (
        f"  {label:26s} mean {ms.mean():6.2f}  p50 {np.percentile(ms, 50):6.2f}  "
        f"p95 {np.percentile(ms, 95):6.2f}  p99 {np.percentile(ms, 99):6.2f}  max {ms.max():6.2f} ms"
    )


async def one_pass(blocks: list[np.ndarray], pedal_settings: dict | None, note_gain: float) -> dict:
    """Stream `blocks` in real time. `pedal_settings` None: no pedal detector."""
    loop = asyncio.get_running_loop()
    detector = OnlineAmtDetector(input_gain=note_gain)
    pedal = AudioPedalDetector(**pedal_settings) if pedal_settings is not None else None
    note_times, pedal_times, late, reported = [], [], [], []
    cpu_start = time.process_time()
    start = time.perf_counter()
    for i, block in enumerate(blocks):
        due = start + i * BLOCK_SECONDS
        wait = due - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        late.append(max(0.0, time.perf_counter() - due))
        t0 = time.perf_counter()
        await loop.run_in_executor(None, detector.feed, block)
        t1 = time.perf_counter()
        note_times.append(t1 - t0)
        if pedal is not None:
            for change in pedal.feed(block):
                # From the middle of the block the change is dated to, to now.
                since = (i - change.blocks_ago + 0.5) * BLOCK_SECONDS
                reported.append(time.perf_counter() - start - since)
            pedal_times.append(time.perf_counter() - t1)
    wall = time.perf_counter() - start
    result = {
        "note": note_times,
        "pedal": pedal_times,
        "late": late,
        "reported": reported,
        "cpu_share": (time.process_time() - cpu_start) / wall,
        "stats": dict(pedal.stats) if pedal is not None else None,
    }
    if pedal is not None:
        pedal.close()
    return result


def summarise(label: str, passes: list[dict]) -> None:
    print(f"{label} ({len(passes)} passes, {len(passes[0]['note'])} blocks each)")
    print(_line("note feed", [t for p in passes for t in p["note"]]))
    print("  " + " " * 26 + " worst note feed per pass: " + ", ".join(f"{max(p['note']) * 1000:.1f}" for p in passes) + " ms")
    over = sum(t > BLOCK_SECONDS for p in passes for t in p["note"])
    print(f"  {'':26s} note feeds longer than a block (32 ms): {over}")
    print(_line("loop late for a block by", [t for p in passes for t in p["late"]]))
    if passes[0]["stats"] is not None:
        print(_line("pedal feed", [t for p in passes for t in p["pedal"]]))
        runs = sum(p["stats"]["runs"] for p in passes)
        spent = sum(p["stats"]["run_seconds"] for p in passes)
        print(
            f"  {'pedal worker':26s} {runs} runs, mean {spent / runs * 1000:.1f} ms, "
            f"longest {max(p['stats']['longest_run_seconds'] for p in passes) * 1000:.1f} ms, "
            f"most blocks in one run {max(p['stats']['most_blocks_in_a_run'] for p in passes)}, "
            f"blocks dropped {sum(p['stats']['dropped_blocks'] for p in passes)}"
        )
        reported = [t for p in passes for t in p["reported"]]
        if reported:
            print(_line(f"change reported after ({len(reported)})", reported))
    print(f"  {'process CPU':26s} {np.mean([p['cpu_share'] for p in passes]) * 100:.1f}% of one core")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", type=Path, default=None, help="16 kHz mono 16-bit WAV to stream")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of each pass")
    parser.add_argument("--rounds", type=int, default=2, help="passes per configuration")
    parser.add_argument("--note-gain", type=float, default=1.0, help="input_gain of the note detector")
    parser.add_argument(
        "--set",
        dest="settings",
        metavar="NAME=VALUE",
        type=parse_setting,
        action="append",
        default=[],
        help="AudioPedalDetector setting (repeatable)",
    )
    args = parser.parse_args()

    if args.audio is not None:
        audio, rate = read_wav(args.audio)
        assert rate == 16000, f"{args.audio} is {rate} Hz"
        blocks = blocks_of(audio)
    else:
        blocks = []
        for name in ACCURACY_FIXTURES:
            blocks += blocks_of(load_fixture(name)[0])
    wanted = round(args.seconds / BLOCK_SECONDS)
    blocks = (blocks * (wanted // len(blocks) + 1))[:wanted]
    settings = dict(args.settings)

    # Load both models and warm them up before anything is timed.
    warm = OnlineAmtDetector()
    warm_pedal = AudioPedalDetector(synchronous=True, **settings)
    for block in blocks[:60]:
        warm.feed(block)
        warm_pedal.feed(block)
    warm_pedal.close()
    print(
        f"torch {torch.__version__}, {torch.get_num_threads()} intra-op thread(s); "
        f"{args.seconds:.0f} s per pass; pedal settings: {settings or 'defaults'}"
    )

    # What else the machine is doing decides the worst cases: put it on record.
    cores = os.cpu_count() or 1
    print(f"load average at the start: {os.getloadavg()[0]:.1f} ({cores} cores)")

    without, with_pedal = [], []
    for _ in range(args.rounds):
        without.append(asyncio.run(one_pass(blocks, None, args.note_gain)))
        with_pedal.append(asyncio.run(one_pass(blocks, settings, args.note_gain)))
    print(f"load average at the end: {os.getloadavg()[0]:.1f}")
    summarise("notes only", without)
    summarise("notes and pedal", with_pedal)


if __name__ == "__main__":
    main()
