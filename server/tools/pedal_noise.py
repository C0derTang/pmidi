"""What the pedal detector does when there is no piano to hear.

    cd server && uv run python -m tools.pedal_noise
    cd server && uv run python -m tools.pedal_noise --set silence_threshold=0

Runs the detector (synchronously, default settings unless --set) over made-up
sounds at several levels and prints how often it reports the pedal going
down and for what share of the time it shows it down. None of this is a
recording of a room; it shows which kinds of sound the network takes for a
sustaining piano when nothing stops it:

* digital silence, and steady hiss (white and pink noise);
* a steady hum with harmonics, as from mains or a fan;
* bursts of noise three times a second, standing in for speech or clatter.

RMS levels are of full scale. For comparison, the detector takes sound whose
peak-to-peak amplitude stays under 0.01 (an RMS level of roughly 0.002 for
noise) for no sound at all.

Needs the weights (scripts/fetch_pedal_model.sh).
"""

from __future__ import annotations

import argparse

import numpy as np

from pmidi_server.app import parse_setting
from pmidi_server.pedal_detector import AudioPedalDetector
from pmidi_server.protocol import SAMPLE_RATE

from .pedal_harness import run_pedal


def sounds(seconds: float) -> dict[str, np.ndarray]:
    """Unit-RMS test sounds."""
    rng = np.random.default_rng(0)
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    white = rng.normal(0.0, 1.0, n)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(np.arange(n // 2 + 1), 1)), n)
    hum = sum(np.sin(2 * np.pi * 50 * h * t) / h for h in (1, 2, 3, 5))
    bursts = pink * (np.sin(2 * np.pi * 3 * t) > 0)
    made = {"hiss (white)": white, "hiss (pink)": pink, "hum, 50 Hz": hum, "noise bursts": bursts}
    return {name: x / np.sqrt(np.mean(x**2)) for name, x in made.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=30.0, help="length of each sound")
    parser.add_argument(
        "--levels", default="0.0005,0.005,0.05", help="comma-separated RMS levels to try"
    )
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
    settings = dict(args.settings)
    levels = [float(x) for x in args.levels.split(",")]
    print(f"detector settings: {settings or 'defaults'}; {args.seconds:.0f} s of each sound")
    print(f"{'sound':16s} {'RMS':>7s} | {'presses':>7s} {'time shown down':>16s} {'levelling':>10s}")

    def row(name: str, rms: float, audio: np.ndarray) -> None:
        detector = AudioPedalDetector(synchronous=True, **settings)
        run = run_pedal(detector, np.clip(audio, -1.0, 1.0).astype(np.float32))
        assert not run.violations, run.violations
        down = sum(up - down for down, up in run.spans()) / args.seconds
        print(
            f"{name:16s} {rms:7.4f} | {len(run.changes('on')):7d} {down:15.1%} "
            f"{detector.stats['gain_db']:+7.0f} dB"
        )

    row("digital silence", 0.0, np.zeros(round(args.seconds * SAMPLE_RATE)))
    for name, sound in sounds(args.seconds).items():
        for level in levels:
            row(name, level, sound * level)


if __name__ == "__main__":
    main()
