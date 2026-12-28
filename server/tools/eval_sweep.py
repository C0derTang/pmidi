"""Try detector settings, input levels and degradations on the evaluation
clips and print one line per combination.

    cd server
    uv run python -m tools.eval_sweep --level 0.03,0.1,0.3,1
    uv run python -m tools.eval_sweep --vary keep_db=none,3,6,9 --vary release_drop_db=30,40,50
    uv run python -m tools.eval_sweep --degrade none,phone,far --level 0.1,1
    uv run python -m tools.eval_sweep --grid --vary input_gain=0.5,1 --vary min_note_blocks=1,2

Without --grid each --vary is tried on its own, the other settings staying
at their defaults (or at --set); with --grid every combination is tried.
--level and --degrade always multiply. The first line is the baseline.

Columns: F1 of onsets within 50 ms per clip, then over all clips precision,
recall and F1 (50 ms), the share of matched notes ended more than 100 ms
before the key release ("early") and more than 300 ms after the dampers
("late"), notes that outlive the dampers by more than 2 s or never end
("stuck"), the bar time missing while keys were down as a share of the time
keys were down ("miss%"), the bar time drawn after the dampers as a share of
the time notes sounded ("exc%"), the seconds of bar drawn for notes nobody
played ("falseS"), and the number of false positives by class.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .eval_clip import DEGRADATIONS, clip_dirs, combine, evaluate
from .eval_truth import default_eval_dir


def _run(job: tuple) -> dict:
    clip, settings, level, degradation = job
    result = evaluate(Path(clip), settings, None, level, degradation, pedal=False)
    result["notes"]["falsePositives"].pop("list")  # keep what crosses processes small
    return result


def _values(text: str) -> list:
    from pmidi_server.app import parse_setting

    name, _, raw = text.partition("=")
    return [parse_setting(f"{name}={value}") for value in raw.split(",")]


def main() -> None:
    from pmidi_server.app import parse_setting

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--set", dest="settings", type=parse_setting, action="append", default=[],
                        metavar="NAME=VALUE", help="a setting for every run")
    parser.add_argument("--vary", action="append", default=[], metavar="NAME=V1,V2,...")
    parser.add_argument("--grid", action="store_true", help="every combination of the --vary values")
    parser.add_argument("--level", default="1", help="input levels, comma-separated")
    parser.add_argument("--degrade", default="none", help=f"none and/or {', '.join(DEGRADATIONS)}")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    clips = clip_dirs(args.dir or default_eval_dir(), args.clips)
    base = dict(args.settings)
    varied = [_values(text) for text in args.vary]
    if args.grid:
        variants = [dict(combo) for combo in itertools.product(*varied)] if varied else [{}]
    else:
        variants = [{}] + [dict([pair]) for values in varied for pair in values]
    levels = [float(x) for x in args.level.split(",")]
    degradations = [None if d == "none" else d for d in args.degrade.split(",")]

    rows = []
    for degradation in degradations:
        for level in levels:
            for variant in variants:
                rows.append((degradation, level, variant))
    jobs = [
        (str(clip), {**base, **variant}, level, degradation)
        for degradation, level, variant in rows
        for clip in clips
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(_run, jobs))

    names = [clip.name for clip in clips]
    print(f"{'degrade':9s} {'level':>6s}  {'settings':34s} "
          + " ".join(f"{name[:8]:>8s}" for name in names)
          + "  |  prec   rec    F1  early  late stuck  miss%  exc%  falseS   FP (retrig/harm/unrel)")
    dump = []
    for index, (degradation, level, variant) in enumerate(rows):
        chunk = results[index * len(clips) : (index + 1) * len(clips)]
        total = combine(chunk)
        s = total["onset50ms"]
        ends = total["ends"]
        fps = total["falsePositives"]["byClass"]
        label = ", ".join(f"{k}={v}" for k, v in variant.items()) or "(baseline)"
        print(
            f"{degradation or 'none':9s} {level:6g}  {label:34s} "
            + " ".join(f"{r['notes']['onset50ms']['f1'] * 100:8.1f}" for r in chunk)
            + f"  | {s['precision'] * 100:5.1f} {s['recall'] * 100:5.1f} {s['f1'] * 100:5.1f} "
            f"{(ends['endedEarlyFraction'] or 0) * 100:5.1f} {(ends['endedLateFraction'] or 0) * 100:5.1f} "
            f"{ends['over2sLate'] + ends['neverEnded']:5d} "
            f"{ends['missingBarS'] / max(ends['keyDownS'], 1e-9) * 100:6.2f} "
            f"{ends['excessBarS'] / max(ends['soundingS'], 1e-9) * 100:5.1f} "
            f"{total['falsePositives']['barS']:7.1f}   "
            f"{sum(fps.values()):4d} ({fps.get('retrigger', 0)}/{fps.get('harmonic', 0)}/{fps.get('unrelated', 0)})"
        )
        dump.append({"degradation": degradation, "level": level, "settings": {**base, **variant},
                     "total": total, "clips": chunk})
    if args.json:
        args.json.write_text(json.dumps(dump, indent=1) + "\n")


if __name__ == "__main__":
    main()
