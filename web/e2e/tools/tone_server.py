"""Test-only note server that reports what pitch it actually hears.

Used by e2e/capture.spec.ts to prove that the audio reaching the server is
the microphone's audio at the right sample rate, not merely the right number
of blocks. It is the real server (pmidi_server.app: same handshake, origin
check and frame checks) with the model swapped for a detector that takes the
spectrum of what it receives:

  - every WINDOW blocks it finds the dominant frequency, and prints one JSON
    line with the frequency, level and spectral purity to stdout;
  - while a clear tone is present it holds a note-on for the nearest MIDI
    pitch, so a 440 Hz microphone signal comes back to the page as MIDI 69.
    Audio sent at the wrong rate would land on a different note: 48 kHz
    audio labelled as 16 kHz would read as 1320 Hz, MIDI 88.

Run from web/:

    uv run --project ../server python e2e/tools/tone_server.py --port 8768
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "server"))

from pmidi_server.app import serve_forever  # noqa: E402
from pmidi_server.protocol import BLOCK, MAX_MIDI, MIN_MIDI, SAMPLE_RATE, NoteEvent  # noqa: E402

WINDOW = 8  # blocks per analysis: 4096 samples, 256 ms, 3.9 Hz per bin
MIN_RMS = 0.01
MIN_PURITY = 0.9


def analyse(samples: np.ndarray) -> dict:
    """Dominant frequency (Hz), RMS level and purity of one window."""
    n = len(samples)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(n)))
    spectrum[0] = 0.0
    peak = int(np.argmax(spectrum))
    freq = 0.0
    purity = 0.0
    total = float(np.sum(spectrum**2))
    if total > 0 and 0 < peak < len(spectrum) - 1:
        # Parabolic interpolation on the log spectrum around the peak bin.
        a, b, c = (math.log(max(float(v), 1e-20)) for v in spectrum[peak - 1 : peak + 2])
        denom = a - 2 * b + c
        offset = 0.5 * (a - c) / denom if denom != 0 else 0.0
        freq = (peak + offset) * SAMPLE_RATE / n
        lo, hi = max(1, peak - 4), min(len(spectrum), peak + 5)
        purity = float(np.sum(spectrum[lo:hi] ** 2)) / total
    return {"freq": freq, "rms": rms, "purity": purity}


class ToneDetector:
    name = "tone"

    def __init__(self) -> None:
        self._blocks: list[np.ndarray] = []
        self._count = 0
        self._note: int | None = None

    def feed(self, block: np.ndarray) -> list[NoteEvent]:
        assert block.shape == (BLOCK,)
        self._blocks.append(block)
        self._count += 1
        if len(self._blocks) < WINDOW:
            return []
        result = analyse(np.concatenate(self._blocks))
        self._blocks.clear()

        midi: int | None = None
        if result["rms"] >= MIN_RMS and result["purity"] >= MIN_PURITY and result["freq"] > 0:
            nearest = round(69 + 12 * math.log2(result["freq"] / 440.0))
            if MIN_MIDI <= nearest <= MAX_MIDI:
                midi = nearest
        print(json.dumps({"blocks": self._count, "midi": midi, **result}), flush=True)

        events: list[NoteEvent] = []
        if midi != self._note:
            if self._note is not None:
                events.append(NoteEvent("off", self._note))
            if midi is not None:
                events.append(NoteEvent("on", midi))
            self._note = midi
        return events

    def reset(self) -> None:
        self.__init__()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    # The server's own log (connects and disconnects) goes to stderr.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        asyncio.run(serve_forever(args.host, args.port, ToneDetector))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
