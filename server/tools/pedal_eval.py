"""Measure the pedal detector on recordings with known pedalling.

    cd server && uv run python -m tools.pedal_eval ../data/eval
    cd server && uv run python -m tools.pedal_eval CLIP_FOLDER... --set lookahead_seconds=0.1

Each argument is a clip folder (`audio16k.wav` and `truth.json`, as in
data/eval/) or a folder of them. For every clip this reports, against the
true pedalling:

* the network run offline over the whole recording (probability >= 0.5),
  which is the best the streaming detector could hope to match;
* the streaming detector: precision, recall and F1 of "pedal down" over 10 ms
  frames, how often it agrees with the offline run, how many changes it
  reports, how far they are from the true ones, and how long after a change
  the page is told (not counting the time the network takes to run, which
  tools.bench_pedal measures).

The detector is run in its synchronous mode, so the numbers depend only on
the audio and the settings. Needs the weights (scripts/fetch_pedal_model.sh).

`--level` and `--room` change the audio first: scaled to a given RMS level,
or put in a simulated room. The clips at hand are close-miked studio
recordings; these two options are how to ask what a quieter or more distant
microphone might do to the detector, short of recording one.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pmidi_server.app import parse_setting
from pmidi_server.pedal_detector import AudioPedalDetector

from .pedal_harness import (
    FRAME_SECONDS,
    ChangeScore,
    FrameScore,
    find_clips,
    frames_to_spans,
    in_a_room,
    load_clip,
    match_changes,
    offline_probabilities,
    run_pedal,
    spans_to_frames,
)


@dataclass
class ClipResult:
    name: str
    seconds: float
    down_share: float  # of the time, truly
    offline: FrameScore  # offline run against the truth
    stream: FrameScore  # streaming detector against the truth
    stream_vs_offline: FrameScore
    offline_down: ChangeScore
    offline_up: ChangeScore
    down: ChangeScore
    up: ChangeScore
    report_delays: list[float]
    violations: list[str]


def evaluate(folder: Path, settings: dict, level: float | None, room: float | None) -> ClipResult:
    clip = load_clip(folder)
    audio = clip.audio
    if room is not None:
        audio = in_a_room(audio, rt60=room)
    if level is not None:
        audio = audio * (level / max(float(np.sqrt(np.mean(audio**2))), 1e-9))
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    n_frames = len(audio) // 160 + 1
    truth = spans_to_frames(clip.pedal, n_frames)
    true_down = np.array([s[0] for s in clip.pedal])
    true_up = np.array([s[1] for s in clip.pedal])

    offline = offline_probabilities(audio) >= 0.5
    offline_spans = frames_to_spans(offline)

    detector = AudioPedalDetector(synchronous=True, **settings)
    run = run_pedal(detector, audio)
    detector.close()
    stream = spans_to_frames(run.spans(), n_frames)

    return ClipResult(
        name=clip.name,
        seconds=clip.seconds,
        down_share=float(truth.mean()),
        offline=FrameScore.of(offline, truth),
        stream=FrameScore.of(stream, truth),
        stream_vs_offline=FrameScore.of(stream, offline),
        offline_down=match_changes(true_down, np.array([s[0] for s in offline_spans])),
        offline_up=match_changes(true_up, np.array([s[1] for s in offline_spans])),
        down=match_changes(true_down, run.changes("on")),
        up=match_changes(true_up, run.changes("off")),
        report_delays=list(run.report_delays()),
        violations=run.violations,
    )


def _f(value: float) -> str:
    return "  -  " if np.isnan(value) else f"{value:5.3f}"


def _timing(score: ChangeScore) -> str:
    """found/true, then the error in ms: median signed, median and 90th
    percentile of its size."""
    if not score.errors:
        return f"{0:4d}/{score.n_true:<4d} {'-':>15s}"
    ms = np.array(score.errors) * 1000
    return (
        f"{len(ms):4d}/{score.n_true:<4d} {np.median(ms):+4.0f} "
        f"{np.median(np.abs(ms)):4.0f} {np.percentile(np.abs(ms), 90):4.0f}"
    )


def report(results: list[ClipResult]) -> None:
    print(
        f"{'clip':22s} {'sec':>4s} {'down':>5s} | {'offline':^17s} | {'streaming, against the truth':^35s} | "
        f"{'=offl':>5s} | {'changes':>7s} | {'down: found/true, error ms':^26s} | {'up: found/true, error ms':^26s}"
    )
    print(
        f"{'':22s} {'':4s} {'share':>5s} | {'P':>5s} {'R':>5s} {'F1':>5s} | {'P':>5s} {'R':>5s} {'F1':>5s} "
        f"{'false-down':>10s} {'missed':>6s} | {'':5s} | {'det/true':>7s} | "
        f"{'':9s} {'med':>4s} {'|med|':>4s} {'p90':>4s}  | {'':9s} {'med':>4s} {'|med|':>4s} {'p90':>4s}"
    )

    def row(name, seconds, share, offline, stream, versus, down, up) -> None:
        missed = 1 - stream.recall if stream.recall == stream.recall else float("nan")
        print(
            f"{name:22s} {seconds:4.0f} {share:5.2f} | {_f(offline.precision)} {_f(offline.recall)} "
            f"{_f(offline.f1)} | {_f(stream.precision)} {_f(stream.recall)} {_f(stream.f1)} "
            f"{_f(stream.false_down_rate):>10s} {_f(missed):>6s} | {_f(versus.agreement)} | "
            f"{down.n_detected:3d}/{down.n_true:<3d} | {_timing(down)}  | {_timing(up)}"
        )

    for r in results:
        row(r.name, r.seconds, r.down_share, r.offline, r.stream, r.stream_vs_offline, r.down, r.up)
        for violation in r.violations:
            print(f"{'':22s} CONTRACT VIOLATION: {violation}")

    total = lambda attr: sum((getattr(r, attr) for r in results[1:]), getattr(results[0], attr))
    seconds = sum(r.seconds for r in results)
    share = sum(r.down_share * r.seconds for r in results) / seconds
    row(
        f"ALL {len(results)} (pooled)",
        seconds,
        share,
        total("offline"),
        total("stream"),
        total("stream_vs_offline"),
        total("down"),
        total("up"),
    )
    off_down, off_up = total("offline_down"), total("offline_up")
    print(
        f"{'':22s} offline run, changes found/true and error ms: down {_timing(off_down)}, "
        f"up {_timing(off_up)}; it reports {off_down.n_detected} downs"
    )
    delays = np.array([d for r in results for d in r.report_delays]) * 1000
    if len(delays):
        print(
            f"{'':22s} reporting delay (change, as dated, to the end of the block that reports it; "
            f"network run time not included): median {np.median(delays):.0f} ms, "
            f"90th percentile {np.percentile(delays, 90):.0f} ms, longest {delays.max():.0f} ms"
        )
    without = [r for r in results if r.down_share == 0]
    if without:
        shown = sum(r.stream.fp for r in without) * FRAME_SECONDS
        print(
            f"{'':22s} clips played without pedal: {len(without)}, {sum(r.seconds for r in without):.0f} s; "
            f"pedal shown down for {shown:.1f} s in {sum(r.down.n_detected for r in without)} false presses"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="+", type=Path, help="clip folders, or folders of them")
    parser.add_argument(
        "--set",
        dest="settings",
        metavar="NAME=VALUE",
        type=parse_setting,
        action="append",
        default=[],
        help="AudioPedalDetector setting, e.g. --set lookahead_seconds=0.1 (repeatable)",
    )
    parser.add_argument(
        "--level",
        type=float,
        default=None,
        help="scale each clip to this RMS level (of full scale) first, e.g. 0.02",
    )
    parser.add_argument(
        "--room",
        type=float,
        default=None,
        metavar="RT60",
        help="first put each clip in a simulated room with this reverberation time in "
        "seconds, plus background noise (see tools.pedal_harness.in_a_room)",
    )
    parser.add_argument("--only", default=None, help="comma-separated clip names to keep")
    parser.add_argument("--jobs", type=int, default=4, help="clips evaluated at once")
    args = parser.parse_args()

    folders = find_clips(args.clips)
    if args.only:
        keep = set(args.only.split(","))
        folders = [f for f in folders if f.name in keep]
    if not folders:
        parser.error("no clips found (a clip is a folder with audio16k.wav and truth.json)")
    settings = dict(args.settings)
    print(
        f"detector settings: {settings or 'defaults'}"
        + (f"; clips scaled to RMS {args.level}" if args.level else "")
        + (f"; simulated room, RT60 {args.room} s" if args.room else "")
    )

    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(folders)))) as pool:
        futures = [
            pool.submit(evaluate, folder, settings, args.level, args.room) for folder in folders
        ]
        results = [future.result() for future in futures]
    report(results)


if __name__ == "__main__":
    main()
