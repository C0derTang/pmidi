"""Measure the detector on the generated piano fixtures: accuracy, detection
delay, and time spent per block.

    cd server && uv run python -m tools.bench_detector
    cd server && uv run python -m tools.bench_detector --release-drop-db none

Needs the model (scripts/fetch_model.sh) and the fixtures
(uv run python -m tools.make_fixtures).
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import Counter

import numpy as np
import torch

from pmidi_server.online_amt_detector import OnlineAmtDetector

from .harness import BLOCK_SECONDS, Score, blocks_of, load_fixture, run_detector, score

ACCURACY_FIXTURES = [
    "single_low",
    "single_mid",
    "single_high",
    "extreme_low",
    "extreme_high",
    "chord",
    "overlap",
    "repeat",
    "restrike",
    "long_decay",
    "silence",
    "after_silence",
    "piano_e2e",
    "chromatic",
]


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:+.0f}"


def _spread(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{_ms(statistics.median(values))} ({_ms(min(values))}..{_ms(max(values))})"


def accuracy(detector_kwargs: dict) -> None:
    print("accuracy (delays and errors in ms: median (min..max))")
    print(
        f"{'fixture':13s} {'notes':>5s} {'hit':>4s} {'miss':>4s} {'extra':>5s}  "
        f"{'on delay':>18s}  {'off error':>20s}  left on"
    )
    total = Score()
    reasons: Counter[str] = Counter()
    for name in ACCURACY_FIXTURES:
        audio, truth = load_fixture(name)
        detector = OnlineAmtDetector(**detector_kwargs)
        transcript = run_detector(detector, audio)
        reasons.update(detector.off_reasons)
        assert not transcript.violations, transcript.violations
        result = score(truth, transcript.notes)
        if name != "chromatic":  # its keys are already covered above
            total.merge(result)
        print(
            f"{name:13s} {len(truth):5d} {len(result.matched):4d} {len(result.missed):4d} "
            f"{len(result.extra):5d}  {_spread(result.onset_delays):>18s}  "
            f"{_spread(result.offset_errors):>20s}  {transcript.left_on or '-'}"
        )
        if result.missed:
            print(f"{'':13s} missed: {sorted((n.midi, n.onset) for n in result.missed)}")
        if result.extra:
            print(f"{'':13s} extra:  {sorted((n.midi, round(n.on_time, 2)) for n in result.extra)}")
    print(
        f"{'all but chromatic':19s} precision {total.precision:.3f}  recall {total.recall:.3f}  "
        f"on delay {_spread(total.onset_delays)}  off error {_spread(total.offset_errors)}"
    )
    print(f"{'':19s} notes ended by: {dict(reasons)} (all fixtures)")
    late = [e for e in total.offset_errors if e > 0.5]
    early = [e for e in total.offset_errors if e < -0.2]
    print(
        f"{'':19s} offs more than 500 ms late: {len(late)}/{len(total.offset_errors)}, "
        f"more than 200 ms early: {len(early)}/{len(total.offset_errors)}"
    )


def _report_times(label: str, seconds: list[float]) -> None:
    ms = np.array(seconds) * 1000
    print(
        f"{label}: {len(ms)} blocks, mean {ms.mean():.2f} ms, p50 {np.percentile(ms, 50):.2f}, "
        f"p95 {np.percentile(ms, 95):.2f}, p99 {np.percentile(ms, 99):.2f}, max {ms.max():.2f} "
        f"(block period {BLOCK_SECONDS * 1000:.0f} ms)"
    )


def latency(detector_kwargs: dict, repeat: int) -> None:
    blocks: list[np.ndarray] = []
    for name in ACCURACY_FIXTURES:
        blocks += blocks_of(load_fixture(name)[0])
    blocks *= repeat

    detector = OnlineAmtDetector(**detector_kwargs)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} intra-op thread(s)")
    for block in blocks[:50]:  # warm-up
        detector.feed(block)
    detector.reset()

    direct: list[float] = []
    for block in blocks:
        start = time.perf_counter()
        detector.feed(block)
        direct.append(time.perf_counter() - start)
    _report_times("feed, called directly      ", direct)

    # The way app.py calls it: from the event loop's default thread pool.
    async def through_executor() -> list[float]:
        loop = asyncio.get_running_loop()
        detector.reset()
        times = []
        for block in blocks:
            start = time.perf_counter()
            await loop.run_in_executor(None, detector.feed, block)
            times.append(time.perf_counter() - start)
        return times

    _report_times("feed, via run_in_executor  ", asyncio.run(through_executor()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--release-drop-db",
        default="default",
        help="override release_drop_db; 'none' leaves note ends to the model",
    )
    parser.add_argument("--min-note-blocks", type=int, default=None)
    parser.add_argument("--input-gain", type=float, default=None)
    parser.add_argument("--keep-db", type=float, default=None)
    parser.add_argument("--silence-threshold", type=float, default=None)
    parser.add_argument("--repeat", type=int, default=1, help="passes over the audio for timing")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    kwargs: dict = {}
    if args.release_drop_db != "default":
        kwargs["release_drop_db"] = (
            None if args.release_drop_db == "none" else float(args.release_drop_db)
        )
    for option in ("min_note_blocks", "input_gain", "silence_threshold", "keep_db"):
        if getattr(args, option) is not None:
            kwargs[option] = getattr(args, option)
    print(f"detector options: {kwargs or 'defaults'}")

    if not args.skip_accuracy:
        accuracy(kwargs)
    if not args.skip_latency:
        latency(kwargs, args.repeat)


if __name__ == "__main__":
    main()
