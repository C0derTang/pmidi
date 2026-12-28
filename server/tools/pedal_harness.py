"""Helpers for measuring the pedal detector on recordings with known
pedalling: loading a clip, running the detector over it, running the same
network offline over the whole recording, and scoring.

A clip is a folder holding `audio16k.wav` (mono, 16 kHz, 16-bit) and
`truth.json` with at least `{"pedal": [{"on": seconds, "off": seconds}, ...]}`,
the layout of `data/eval/<clip>/`.

Time conventions. The detector says in which 32 ms block the pedal moved;
that is all the page is told, so a change is scored at the middle of its
block. An event returned by `feed` for block number b is known at the end of
that block, (b + 1) * 32 ms, as in tools/harness.py; the reporting delay of
an event is that moment minus the middle of the block it is dated to. It
leaves out the time the network takes to run, which only a real-time run
shows (tools/bench_pedal.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from pmidi_server.pedal import PedalDetector
from pmidi_server.pedal_detector import FRAMES_PER_SECOND, HOP, load_model
from pmidi_server.protocol import BLOCK, SAMPLE_RATE

from .harness import blocks_of, read_wav

BLOCK_SECONDS = BLOCK / SAMPLE_RATE
FRAME_SECONDS = 1.0 / FRAMES_PER_SECOND


# --------------------------------------------------------------------------
# clips


@dataclass(frozen=True)
class Clip:
    name: str
    audio: np.ndarray  # float32, 16 kHz
    pedal: list[tuple[float, float]]  # (down, up) in seconds

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE


def load_clip(folder: Path) -> Clip:
    audio, rate = read_wav(folder / "audio16k.wav")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{folder}/audio16k.wav is {rate} Hz, expected {SAMPLE_RATE}")
    truth = json.loads((folder / "truth.json").read_text())
    spans = [(float(s["on"]), float(s["off"])) for s in truth["pedal"]]
    return Clip(folder.name, audio, spans)


def find_clips(paths: list[Path]) -> list[Path]:
    """Each path is a clip folder or a folder of clip folders."""
    found: list[Path] = []
    for path in paths:
        if (path / "truth.json").is_file():
            found.append(path)
        else:
            found += sorted(p.parent for p in path.glob("*/truth.json"))
    return [p for p in found if (p / "audio16k.wav").is_file()]


def in_a_room(
    audio: np.ndarray,
    rt60: float = 0.5,
    direct_to_reverberant_db: float = 3.0,
    snr_db: float = 35.0,
    seed: int = 0,
) -> np.ndarray:
    """A crude stand-in for a microphone a little way from the piano in a
    room, made from a close-miked recording: reverberation (decaying noise
    as the impulse response, falling 60 dB in `rt60` seconds, with the given
    ratio of direct to reverberant energy) and steady background noise. The
    result has the RMS level of the input. It is no substitute for a real
    recording: no early reflections, no room modes, no phone signal chain.
    """
    rng = np.random.default_rng(seed)
    n = int(1.5 * rt60 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    response = rng.normal(size=n) * 10.0 ** (-3.0 * t / rt60)
    response[: int(0.005 * SAMPLE_RATE)] = 0.0
    response *= 10.0 ** (-direct_to_reverberant_db / 20.0) / np.sqrt(np.sum(response**2))
    response[0] = 1.0
    size = len(audio) + n - 1
    wet = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(response, size), size)[: len(audio)]
    rms = float(np.sqrt(np.mean(wet**2)))
    wet = wet + rng.normal(0.0, rms * 10.0 ** (-snr_db / 20.0), len(wet))
    wet *= float(np.sqrt(np.mean(audio**2))) / max(float(np.sqrt(np.mean(wet**2))), 1e-12)
    return np.clip(wet, -1.0, 1.0).astype(np.float32)


def spans_to_frames(spans: list[tuple[float, float]], n_frames: int) -> np.ndarray:
    """Pedal state at each 10 ms frame instant (frame k is at k / 100 s)."""
    state = np.zeros(n_frames, dtype=bool)
    for down, up in spans:
        state[int(np.ceil(down * FRAMES_PER_SECOND)) : int(np.ceil(up * FRAMES_PER_SECOND))] = True
    return state


# --------------------------------------------------------------------------
# running the detector


@dataclass
class PedalRun:
    #: (number of the block whose feed returned it, kind, blocks_ago)
    events: list[tuple[int, str, int]]
    violations: list[str]  # breaches of the PedalDetector contract
    n_blocks: int

    def changes(self, kind: str) -> np.ndarray:
        """Times, in seconds, at which the pedal is said to have gone down
        ("on") or come up ("off")."""
        return np.array(
            [(b - ago + 0.5) * BLOCK_SECONDS for b, k, ago in self.events if k == kind]
        )

    def report_delays(self, kind: str | None = None) -> np.ndarray:
        """Seconds from the moment a change is dated to, to its being reported."""
        return np.array(
            [(ago + 0.5) * BLOCK_SECONDS for _, k, ago in self.events if kind in (None, k)]
        )

    def spans(self) -> list[tuple[float, float]]:
        downs, ups = list(self.changes("on")), list(self.changes("off"))
        ups += [self.n_blocks * BLOCK_SECONDS] * (len(downs) - len(ups))
        return list(zip(downs, ups))


def run_pedal(detector: PedalDetector, audio: np.ndarray, wait: bool = False) -> PedalRun:
    """Feed `audio` block by block. With `wait`, a threaded
    AudioPedalDetector is given time to finish after every block, which makes
    its output repeatable (but says nothing about real-time behaviour)."""
    events: list[tuple[int, str, int]] = []
    violations: list[str] = []
    down = False
    blocks = blocks_of(audio)
    for b, block in enumerate(blocks):
        if wait:
            detector.wait_until_idle()
        for event in detector.feed(block):
            if (event.kind == "on") == down:
                violations.append(f"block {b}: {event.kind} while {'down' if down else 'up'}")
            if not 0 <= event.blocks_ago <= b:
                violations.append(f"block {b}: blocks_ago {event.blocks_ago}")
            down = event.kind == "on"
            events.append((b, event.kind, event.blocks_ago))
    happened = [b - ago for b, _, ago in events]
    if happened != sorted(happened):
        violations.append("changes are not in the order they happened")
    return PedalRun(events, violations, len(blocks))


@torch.no_grad()
def offline_probabilities(audio: np.ndarray, model_path: Path | None = None) -> np.ndarray:
    """The network's frame-wise "pedal down" probability with the whole
    recording to look at, computed the way piano_transcription_inference
    does: 10-second excerpts every 5 seconds, the middle half of each kept."""
    model = load_model(model_path)
    excerpt = 10 * SAMPLE_RATE
    frames = excerpt // HOP
    padded = np.concatenate([audio, np.zeros((-len(audio)) % excerpt, dtype=np.float32)])
    parts = []
    for start in range(0, len(padded) - excerpt + 1, excerpt // 2):
        mel = model.logmel(torch.from_numpy(padded[start : start + excerpt])[None])
        parts.append(model.reg_pedal_frame_model(mel)[0, :frames, 0].numpy())
    if len(parts) > 1:
        q = frames // 4
        parts = [parts[0][: 3 * q]] + [p[q : 3 * q] for p in parts[1:-1]] + [parts[-1][q:]]
    return np.concatenate(parts)[: len(audio) // HOP + 1]


# --------------------------------------------------------------------------
# scoring


@dataclass
class FrameScore:
    """Counts of 10 ms frames, with "pedal down" as the positive class."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @classmethod
    def of(cls, estimate: np.ndarray, truth: np.ndarray) -> FrameScore:
        n = min(len(estimate), len(truth))
        e, t = estimate[:n], truth[:n]
        return cls(int((e & t).sum()), int((e & ~t).sum()), int((~e & t).sum()), int((~e & ~t).sum()))

    def __add__(self, other: FrameScore) -> FrameScore:
        return FrameScore(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn
        )

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn) if self.tp else float("nan")

    @property
    def agreement(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total else float("nan")

    @property
    def false_down_rate(self) -> float:
        """Share of the time the pedal is really up that it is shown down."""
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else float("nan")


@dataclass
class ChangeScore:
    """Detected changes of one kind paired with true ones."""

    errors: list[float] = field(default_factory=list)  # detected - true, seconds
    n_true: int = 0
    n_detected: int = 0

    def __add__(self, other: ChangeScore) -> ChangeScore:
        return ChangeScore(
            self.errors + other.errors,
            self.n_true + other.n_true,
            self.n_detected + other.n_detected,
        )


def match_changes(true: np.ndarray, detected: np.ndarray, tolerance: float = 0.5) -> ChangeScore:
    """Pair true and detected changes one to one, closest pairs first, no
    pair further apart than `tolerance` seconds."""
    pairs = sorted(
        (abs(d - t), i, j)
        for i, t in enumerate(true)
        for j, d in enumerate(detected)
        if abs(d - t) <= tolerance
    )
    used_true: set[int] = set()
    used_detected: set[int] = set()
    errors = []
    for _, i, j in pairs:
        if i in used_true or j in used_detected:
            continue
        used_true.add(i)
        used_detected.add(j)
        errors.append(float(detected[j] - true[i]))
    return ChangeScore(errors, len(true), len(detected))


def frames_to_spans(state: np.ndarray) -> list[tuple[float, float]]:
    edges = np.diff(np.concatenate([[0], state.astype(np.int8), [0]]))
    downs, ups = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(d * FRAME_SECONDS, u * FRAME_SECONDS) for d, u in zip(downs, ups)]
