"""Render the piano audio fixtures used by the detector tests.

    cd server && uv run python -m tools.make_fixtures

Known note sequences are rendered through a sampled grand piano, so every
fixture comes with exact ground truth (which key, when it went down, when it
came up). Synthetic tones would not do: the model was trained on real pianos.

Synth:      tinysoundfont (MIT), a wrapper around TinySoundFont.
Soundfont:  FreePats "YDP Grand Piano" 2016-08-04 (CC BY 3.0), samples of a
            Yamaha Disklavier Pro. Downloaded on first run, SHA-256 checked.

Everything is written to tests/fixtures/generated/ (git-ignored):

    <name>.wav        16 kHz mono 16-bit, what the detector tests are fed
    <name>.json       {"sample_rate", "duration", "notes": [{"midi", "onset",
                      "offset", "velocity"}, ...]}, times in seconds
    piano_e2e.wav     48 kHz mono 16-bit, for the browser end-to-end test
    piano_e2e.json    same JSON layout

`onset` is when the key goes down and `offset` when it comes up. A key struck
again while it is still held (as under the sustain pedal) is listed as two
notes, the first ending where the second begins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .harness import GENERATED_DIR, decimate3, write_wav

SOUNDFONT_URL = (
    "https://freepats.zenvoid.org/Piano/YDP-GrandPiano/YDP-GrandPiano-SF2-20160804.tar.bz2"
)
SOUNDFONT_ARCHIVE_SHA256 = "d243dc3e182a60df2a16e92828c1821cf3eb5748b45e2e2bdcfa9cf7af056026"
SOUNDFONT_MEMBER = "YDP-GrandPiano-SF2-20160804/YDP-GrandPiano-20160804.sf2"
SOUNDFONT_SHA256 = "8757076aecf80abdad1e8f8f6168370399b06f94481796986e6e75ceca09ad21"
SOUNDFONT_PATH = GENERATED_DIR / "soundfont" / "YDP-GrandPiano-20160804.sf2"

RENDER_RATE = 48000
DETECTOR_RATE = 16000
# Single notes peak near 0.06 of full scale and chords near 0.15: a moderate
# recording level, and the range in which the model was found to work best.
SYNTH_GAIN_DB = -18.0
# Every fixture gets a faint hiss (white noise, about -60 dBFS RMS), as any
# microphone signal has. Without it the gaps between notes are exact zeros,
# which the model never met in training and answers with phantom notes.
NOISE_RMS = 1e-3


@dataclass(frozen=True)
class Note:
    midi: int
    onset: float
    offset: float
    velocity: int = 90


# --------------------------------------------------------------------------
# soundfont


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_soundfont() -> Path:
    """Return the soundfont path, downloading and verifying it if needed."""
    if SOUNDFONT_PATH.is_file() and _sha256(SOUNDFONT_PATH) == SOUNDFONT_SHA256:
        return SOUNDFONT_PATH

    SOUNDFONT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SOUNDFONT_PATH.parent) as tmp:
        archive = Path(tmp) / "soundfont.tar.bz2"
        print(f"downloading {SOUNDFONT_URL}", file=sys.stderr)
        with urllib.request.urlopen(SOUNDFONT_URL, timeout=60) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        got = _sha256(archive)
        if got != SOUNDFONT_ARCHIVE_SHA256:
            raise SystemExit(
                f"soundfont archive SHA-256 mismatch: expected {SOUNDFONT_ARCHIVE_SHA256}, got {got}"
            )
        # Copy out the one member we want instead of unpacking the archive.
        extracted = Path(tmp) / "soundfont.sf2"
        with tarfile.open(archive, "r:bz2") as tar:
            member = tar.extractfile(SOUNDFONT_MEMBER)
            if member is None:
                raise SystemExit(f"{SOUNDFONT_MEMBER} not found in the soundfont archive")
            with extracted.open("wb") as out:
                shutil.copyfileobj(member, out)
        got = _sha256(extracted)
        if got != SOUNDFONT_SHA256:
            raise SystemExit(
                f"soundfont SHA-256 mismatch: expected {SOUNDFONT_SHA256}, got {got}"
            )
        extracted.replace(SOUNDFONT_PATH)
    return SOUNDFONT_PATH


# --------------------------------------------------------------------------
# rendering


def render(notes: list[Note], duration: float, soundfont: Path) -> np.ndarray:
    """Render `notes` to mono float32 at RENDER_RATE, exactly `duration` long."""
    import tinysoundfont

    synth = tinysoundfont.Synth(gain=SYNTH_GAIN_DB, samplerate=RENDER_RATE)
    sfid = synth.sfload(str(soundfont))
    synth.program_select(0, sfid, 0, 0)

    # (sample position, order, midi, velocity). At equal times a key-up sorts
    # before a key-down. velocity 0 means key-up.
    events: list[tuple[int, int, int, int]] = []
    by_onset = sorted(notes, key=lambda n: n.onset)
    ringing: dict[int, int] = {}  # strikes of a key not yet released
    for i, note in enumerate(by_onset):
        events.append((round(note.onset * RENDER_RATE), 1, note.midi, note.velocity))
        ringing[note.midi] = ringing.get(note.midi, 0) + 1
        restruck = any(
            later.midi == note.midi and abs(later.onset - note.offset) < 1e-9
            for later in by_onset[i + 1 :]
        )
        if not restruck:
            # A re-struck key kept ringing, as under the pedal. The synth
            # holds one voice per strike and a key-up releases only one.
            events += [(round(note.offset * RENDER_RATE), 0, note.midi, 0)] * ringing.pop(note.midi)
    events.sort()

    total = round(duration * RENDER_RATE)
    chunks: list[np.ndarray] = []
    pos = 0
    for when, _, midi, velocity in events:
        when = min(when, total)
        if when > pos:
            chunks.append(_generate(synth, when - pos))
            pos = when
        if velocity:
            synth.noteon(0, midi, velocity)
        else:
            synth.noteoff(0, midi)
    if total > pos:
        chunks.append(_generate(synth, total - pos))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _generate(synth, n: int) -> np.ndarray:
    stereo = np.frombuffer(synth.generate(n), dtype=np.float32).reshape(-1, 2)
    return stereo.mean(axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# the fixtures


def _seq(midis: list[int], start: float, length: float, gap: float, velocity: int = 90) -> list[Note]:
    return [
        Note(m, start + i * (length + gap), start + i * (length + gap) + length, velocity)
        for i, m in enumerate(midis)
    ]


def fixtures() -> dict[str, tuple[list[Note], float]]:
    """name -> (notes, duration in seconds)."""
    out: dict[str, tuple[list[Note], float]] = {}

    def add(name: str, notes: list[Note], tail: float = 2.0) -> None:
        out[name] = (notes, max(n.offset for n in notes) + tail if notes else tail)

    # Single notes across the range, 0.8 s each with 0.7 s between them.
    add("single_low", _seq([28, 33, 36, 40, 43], 0.5, 0.8, 0.7))  # E1 A1 C2 E2 G2
    add("single_mid", _seq([48, 55, 60, 64, 69, 72], 0.5, 0.8, 0.7))  # C3 .. C5
    add("single_high", _seq([79, 84, 88, 91, 96], 0.5, 0.8, 0.7))  # G5 .. C7
    # The very ends of the keyboard, reported separately from the above.
    add("extreme_low", _seq([21, 22, 23, 24, 26], 0.5, 0.8, 0.7))  # A0 .. D1
    add("extreme_high", _seq([100, 103, 105, 107, 108], 0.5, 0.8, 0.7))  # E7 .. C8
    # Every key once, for a per-key picture of what the model hears.
    add("chromatic", _seq(list(range(21, 109)), 0.5, 0.5, 0.25))

    # C major with a bass note, then F major, all keys down and up together.
    add(
        "chord",
        [Note(m, 0.5, 2.0) for m in (48, 60, 64, 67)]
        + [Note(m, 2.8, 4.3) for m in (53, 60, 65, 69)],
    )
    # Each note starts while the previous one is still held.
    add(
        "overlap",
        [
            Note(60, 0.5, 1.7),
            Note(64, 1.1, 2.3),
            Note(67, 1.7, 2.9),
            Note(72, 2.3, 3.5),
            Note(55, 2.9, 4.4),
            Note(62, 3.2, 4.4),
        ],
    )
    # One key struck four times with the key released in between ...
    add("repeat", _seq([60, 60, 60, 60], 0.5, 0.35, 0.15) + _seq([72, 72, 72], 3.0, 0.2, 0.1))
    # ... and one key struck again while still ringing (pedal style).
    add(
        "restrike",
        [Note(60, 0.5, 1.2), Note(60, 1.2, 1.9), Note(60, 1.9, 3.0)]
        + [Note(67, 3.8, 4.4), Note(67, 4.4, 5.4)],
    )
    # A key held for 15 s while the string dies away.
    add("long_decay", [Note(48, 0.5, 15.5), Note(72, 0.5, 15.5)])
    # No notes at all.
    add("silence", [], tail=6.0)
    # Five seconds of nothing, long enough for the silence gate to put the
    # model to sleep, and then notes it has to wake up for.
    add("after_silence", _seq([57, 64, 72], 5.0, 0.6, 0.4))

    # For the browser end-to-end test: well separated notes and one chord.
    out["piano_e2e"] = (
        [
            Note(60, 1.0, 1.8),  # C4
            Note(64, 2.5, 3.3),  # E4
            Note(67, 4.0, 4.8),  # G4
            Note(72, 5.5, 6.3),  # C5
            Note(48, 7.0, 8.0),  # C3
            Note(55, 8.7, 9.5),  # G3
            Note(76, 10.2, 11.0),  # E5
            Note(84, 11.7, 12.5),  # C6
            Note(48, 13.2, 14.8),  # C major chord
            Note(60, 13.2, 14.8),
            Note(64, 13.2, 14.8),
            Note(67, 13.2, 14.8),
        ],
        17.0,
    )
    return out


E2E_NAME = "piano_e2e"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=GENERATED_DIR)
    args = parser.parse_args()

    soundfont = ensure_soundfont()
    args.out.mkdir(parents=True, exist_ok=True)

    for name, (notes, duration) in fixtures().items():
        audio48 = render(notes, duration, soundfont)
        peak = float(np.max(np.abs(audio48))) if len(audio48) else 0.0
        if peak >= 0.98:
            raise SystemExit(f"{name}: rendered audio clips (peak {peak:.2f}); lower SYNTH_GAIN_DB")

        if name == E2E_NAME:
            rate, audio = RENDER_RATE, audio48
        else:
            rate, audio = DETECTOR_RATE, decimate3(audio48)
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        audio = audio + (rng.standard_normal(len(audio)) * NOISE_RMS).astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        write_wav(args.out / f"{name}.wav", audio, rate)
        meta = {
            "sample_rate": rate,
            "duration": len(audio) / rate,
            "notes": [asdict(n) for n in sorted(notes, key=lambda n: (n.onset, n.midi))],
        }
        (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{name:13s} {len(notes):3d} notes  {duration:6.2f} s  {rate} Hz  peak {peak:.3f}")


if __name__ == "__main__":
    main()
