"""Shared helpers for the fixture generator, the detector tests and the
benchmark: WAV I/O, running a detector over a recording, and scoring its
events against ground truth.

Timing convention: an event returned by `feed` for block number b (0-based)
is stamped with the time the last sample of that block was captured,
(b + 1) * BLOCK / SAMPLE_RATE. That is the earliest moment the event could
have been known, so `stamp - true onset` is the detection delay, excluding
compute and transport time.
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pmidi_server.detector import Detector
from pmidi_server.protocol import BLOCK, SAMPLE_RATE, NoteEvent

GENERATED_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "generated"
BLOCK_SECONDS = BLOCK / SAMPLE_RATE


# --------------------------------------------------------------------------
# audio files


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    """Write mono float audio in [-1, 1] as 16-bit PCM."""
    pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV as float32 in [-1, 1)."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit PCM")
        rate = wav.getframerate()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0), rate


@dataclass(frozen=True)
class TruthNote:
    midi: int
    onset: float
    offset: float


def decimate3(audio: np.ndarray) -> np.ndarray:
    """48 kHz -> 16 kHz: windowed-sinc low-pass at 7.2 kHz, keep every 3rd."""
    taps = 255
    n = np.arange(taps) - (taps - 1) / 2
    cutoff = 7200 / 48000  # cycles per sample
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.blackman(taps)
    h /= h.sum()
    return np.convolve(audio, h, mode="same")[::3].astype(np.float32)


def load_fixture(name: str, directory: Path = GENERATED_DIR) -> tuple[np.ndarray, list[TruthNote]]:
    """Load a fixture as 16 kHz audio, with its ground-truth notes."""
    audio, rate = read_wav(directory / f"{name}.wav")
    if rate == 3 * SAMPLE_RATE:
        audio = decimate3(audio)
    elif rate != SAMPLE_RATE:
        raise ValueError(f"{name}.wav is {rate} Hz, expected {SAMPLE_RATE}")
    meta = json.loads((directory / f"{name}.json").read_text())
    notes = [TruthNote(n["midi"], n["onset"], n["offset"]) for n in meta["notes"]]
    return audio, notes


def blocks_of(audio: np.ndarray) -> list[np.ndarray]:
    """Split into BLOCK-sample float32 blocks, zero-padding the last one."""
    n_blocks = -(-len(audio) // BLOCK)
    padded = np.zeros(n_blocks * BLOCK, dtype=np.float32)
    padded[: len(audio)] = audio
    return list(padded.reshape(n_blocks, BLOCK))


# --------------------------------------------------------------------------
# running a detector


@dataclass
class DetectedNote:
    midi: int
    on_time: float
    off_time: float | None = None  # None: still on when the audio ended


@dataclass
class Transcript:
    events: list[tuple[int, NoteEvent]]  # (block number, event)
    notes: list[DetectedNote]
    violations: list[str]  # breaches of the Detector contract
    n_blocks: int

    @property
    def left_on(self) -> list[int]:
        return sorted(n.midi for n in self.notes if n.off_time is None)


def stamp(block_number: int) -> float:
    return (block_number + 1) * BLOCK_SECONDS


def run_detector(detector: Detector, audio: np.ndarray) -> Transcript:
    events: list[tuple[int, NoteEvent]] = []
    blocks = blocks_of(audio)
    for b, block in enumerate(blocks):
        for event in detector.feed(block):
            events.append((b, event))
    return transcript_from_events(events, len(blocks))


def transcript_from_events(events: list[tuple[int, NoteEvent]], n_blocks: int) -> Transcript:
    notes: list[DetectedNote] = []
    open_notes: dict[int, DetectedNote] = {}
    violations: list[str] = []
    for b, event in events:
        if event.kind == "on":
            if event.midi in open_notes:
                violations.append(f"block {b}: on for {event.midi}, which is already on")
                continue
            note = DetectedNote(event.midi, stamp(b))
            open_notes[event.midi] = note
            notes.append(note)
        else:
            note = open_notes.pop(event.midi, None)
            if note is None:
                violations.append(f"block {b}: off for {event.midi}, which is not on")
                continue
            note.off_time = stamp(b)
    return Transcript(events, notes, violations, n_blocks)


# --------------------------------------------------------------------------
# scoring


@dataclass
class Score:
    matched: list[tuple[TruthNote, DetectedNote]] = field(default_factory=list)
    missed: list[TruthNote] = field(default_factory=list)
    extra: list[DetectedNote] = field(default_factory=list)

    @property
    def precision(self) -> float:
        found = len(self.matched) + len(self.extra)
        return len(self.matched) / found if found else 1.0

    @property
    def recall(self) -> float:
        wanted = len(self.matched) + len(self.missed)
        return len(self.matched) / wanted if wanted else 1.0

    @property
    def onset_delays(self) -> list[float]:
        """Seconds from true key-down to the stamp of the `on` event."""
        return [d.on_time - t.onset for t, d in self.matched]

    @property
    def offset_errors(self) -> list[float]:
        """Seconds from true key-up to the stamp of the `off` event."""
        return [d.off_time - t.offset for t, d in self.matched if d.off_time is not None]

    def merge(self, other: "Score") -> None:
        self.matched += other.matched
        self.missed += other.missed
        self.extra += other.extra


def score(
    truth: list[TruthNote],
    detected: list[DetectedNote],
    min_delay: float = 0.0,
    max_delay: float = 0.30,
) -> Score:
    """Pair each true note with a detected note of the same key whose `on`
    stamp falls between `min_delay` and `max_delay` after the true onset.
    Each detected note is used at most once; earliest candidates win."""
    result = Score()
    unused = sorted(detected, key=lambda n: n.on_time)
    for note in sorted(truth, key=lambda n: n.onset):
        for candidate in unused:
            delay = candidate.on_time - note.onset
            if candidate.midi == note.midi and min_delay <= delay <= max_delay:
                result.matched.append((note, candidate))
                unused.remove(candidate)
                break
        else:
            result.missed.append(note)
    result.extra = unused
    return result
