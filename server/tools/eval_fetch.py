"""Download and normalise the real-performance evaluation clips.

    scripts/fetch_eval_data.sh                  # all clips into data/eval/
    cd server && uv run --with mido --with pillow python -m tools.eval_fetch --only bach-italian

Source: PianoVAM (Kim et al., ISMIR 2025), a Disklavier grand filmed from
above, with the instrument's own MIDI (notes and pedals), on Hugging Face at
PianoVAM/PianoVAM_v1, CC BY-NC 4.0. Nothing fetched here is committed.

Per clip this writes, under <out>/<name>/:

    video.mp4            H.264 + AAC, 30 fps constant, a keyframe every second
    audio16k.wav         the same sound, mono 16 kHz PCM
    truth.json           notes, pedal, duration, provenance (tools/eval_truth.py)
    calibration.json     the four corners of the key area, as the page wants them
    calibration_check.png the corners and key boundaries drawn on a frame
    source/              the recording's MIDI file and the video's own sound track

Only the excerpt is transferred: ffmpeg seeks in the remote files with HTTP
range requests. Requests carry a generic user agent and nothing else.

The picture comes from the dataset's video and the sound from its WAV file
(the video's own sound track is the same recording, 25 dB quieter and on the
left channel only; the two are checked to be sample-aligned). Three checks
are made and recorded in truth.json under "alignment":

* audio against MIDI: the onset strength of the audio is cross-correlated
  with that of a plain synthesis of the MIDI notes; the lag found is added to
  every MIDI time ("audioOffsetS") and the residual is measured again;
* the video's sound track against the WAV file, by waveform correlation;
* picture against MIDI, roughly: for strikes of keys that nothing else is
  near, when the picture over the key changes most, relative to the strike.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eval_truth import build_truth, default_eval_dir, read_midi

USER_AGENT = "Mozilla/5.0"
DATASET = "PianoVAM/PianoVAM_v1"
REVISION = "bf69587774aa67d034664eed8f27fde33d7943ac"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
LICENCE = "CC BY-NC 4.0 (research and evaluation only; do not redistribute or commit)"
CITATION = (
    "Kim, Park, Bae, Kim, Kwon, Lerch and Nam, 'PianoVAM: A Multimodal Piano "
    "Performance Dataset', ISMIR 2025"
)

VIDEO_FPS = 30
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Clip:
    name: str
    record: str  # PianoVAM recording id
    start: float  # seconds into the recording
    duration: float
    piece: str
    character: str  # what the excerpt is like, for the README
    #: back-left, back-right, front-right, front-left of the key area in
    #: pixels of the 1920x1080 picture. Placed by eye on the corners of the
    #: keys, then the two sides slid a few pixels by `--fit` (see fit_quad);
    #: checked with calibration_check.png and check_quad.
    quad: tuple[tuple[float, float], ...]
    #: anything known to be doubtful about the pedal truth
    pedal_note: str = ""


CLIPS = [
    Clip(
        name="bach-italian",
        record="2024-09-02_12-45-12",
        start=0.0,
        duration=75.0,
        piece="J. S. Bach, Italian Concerto, 1st movement (opening)",
        character="fast, two to four voices, middle of the keyboard, no pedal at all",
        quad=((249.0, 447), (1650.8, 447), (1654.8, 604), (246.0, 602)),
    ),
    Clip(
        name="reminiscence",
        record="2024-09-02_15-05-42",
        start=6.0,
        duration=84.0,
        piece="Nam Ku Min, Reminiscence (opening)",
        character="slow ballad, pedal down most of the time and changed with every harmony",
        quad=((248.5, 447), (1651.8, 446), (1653.8, 603), (245.5, 602)),
    ),
    Clip(
        name="kapustin-etude",
        record="2024-02-14_19-44-26",
        start=0.0,
        duration=77.0,
        piece="N. Kapustin, Concert Etude Op. 40 No. 6 (opening)",
        character="very fast and dense, wide range, short dabs of pedal (about a third of the time)",
        quad=((121.8, 356), (1848.5, 343), (1848.5, 559), (123.8, 565)),
        pedal_note=(
            "In this recording the pedal value rests near 45 and the dampers seem to lift "
            "only around 75: notes let go with CC64 at 60-69 die away as fast as with the "
            "pedal up (17 dB in 0.4 s; 6 dB at 80 and above). `pedal` (CC64 >= 64) therefore "
            "counts some light touches that sustained nothing; use `cc64` for another threshold."
        ),
    ),
    Clip(
        name="debussy-mouvement",
        record="2024-09-02_23-22-31",
        start=0.0,
        duration=90.0,
        piece="C. Debussy, Images I, 3. Mouvement (opening)",
        character="fast triplets in the middle, then both ends of the keyboard, long pedals",
        quad=((246.8, 446), (1649.2, 445), (1652.2, 602), (243.8, 602)),
    ),
]


# --------------------------------------------------------------------------
# small helpers


def run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}): {result.stderr.strip()[-2000:]}")


def download(url: str, target: Path) -> None:
    if target.is_file() and target.stat().st_size > 0:
        return
    partial = target.with_suffix(target.suffix + ".part")
    run(["curl", "-sSfL", "--retry", "3", "-A", USER_AGENT, "-o", str(partial), url])
    partial.replace(target)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path}: expected mono 16-bit {SAMPLE_RATE} Hz")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def source_input(record: str, kind: str, cache: Path | None) -> tuple[list[str], str]:
    """ffmpeg input options and location of a recording's video or audio:
    a whole file in `cache` if there is one, else the remote file."""
    folder, ext = {"video": ("Video", "mp4"), "audio": ("Audio", "wav")}[kind]
    if cache is not None and (cache / f"{record}.{ext}").is_file():
        return [], str(cache / f"{record}.{ext}")
    return ["-user_agent", USER_AGENT], f"{BASE_URL}/{folder}/{record}.{ext}"


# --------------------------------------------------------------------------
# cutting and encoding


def cut(clip: Clip, folder: Path, cache: Path | None) -> None:
    """One ffmpeg run: the excerpt's picture with the WAV's sound, the 16 kHz
    WAV, and the video's own sound track for the sync check."""
    video_opts, video = source_input(clip.record, "video", cache)
    audio_opts, audio = source_input(clip.record, "audio", cache)
    span = ["-ss", f"{clip.start:.3f}", "-t", f"{clip.duration:.3f}"]
    run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        + video_opts + span + ["-i", video]
        + audio_opts + span + ["-i", audio]
        + [
            # 1. video.mp4
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", f"fps={VIDEO_FPS},scale='min(1920,iw)':-2",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-g", str(VIDEO_FPS), "-keyint_min", str(VIDEO_FPS), "-sc_threshold", "0",
            # One channel: the page mixes to mono, and the source's sound
            # track has a silent right channel that would halve the level.
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "1",
            "-movflags", "+faststart", "-t", f"{clip.duration:.3f}",
            str(folder / "video.mp4"),
            # 2. audio16k.wav
            "-map", "1:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            "-t", f"{clip.duration:.3f}", str(folder / "audio16k.wav"),
            # 3. the video's own sound track
            "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            "-t", f"{clip.duration:.3f}", str(folder / "source" / "video_audio16k.wav"),
        ]
    )


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


# --------------------------------------------------------------------------
# audio against MIDI


def onset_strength(audio: np.ndarray, hop: int = 32, size: int = 512) -> np.ndarray:
    """Spectral flux, one value per `hop` samples (2 ms)."""
    frames = (len(audio) - size) // hop
    window = np.hanning(size).astype(np.float32)
    flux = np.zeros(frames, dtype=np.float32)
    previous = None
    step = 4096
    for first in range(0, frames, step):
        index = np.arange(size)[None, :] + hop * np.arange(first, min(first + step, frames))[:, None]
        level = np.log1p(100.0 * np.abs(np.fft.rfft(audio[index] * window, axis=1)))
        stacked = level if previous is None else np.vstack([previous[None, :], level])
        rise = np.maximum(np.diff(stacked, axis=0), 0.0).sum(axis=1)
        flux[first + (0 if previous is not None else 1) : first + len(level)] = rise
        previous = level[-1]
    return flux


def synthesise(notes: list[dict], duration: float) -> np.ndarray:
    """A plain rendering of the notes, each starting exactly at its onset:
    what the onset strength of perfectly aligned audio would look like."""
    out = np.zeros(int(duration * SAMPLE_RATE) + SAMPLE_RATE, dtype=np.float32)
    for note in notes:
        if note.get("clippedStart"):
            continue
        f0 = 440.0 * 2.0 ** ((note["midi"] - 69) / 12.0)
        length = min(max(note["sounding_offset"] - note["onset"], 0.05), 2.0)
        t = np.arange(int(length * SAMPLE_RATE)) / SAMPLE_RATE
        tone = np.zeros_like(t)
        for harmonic in range(1, 6):
            if f0 * harmonic < 0.45 * SAMPLE_RATE:
                tone += np.sin(2 * np.pi * f0 * harmonic * t) / harmonic
        tone *= np.exp(-t / 0.5) * (0.2 + note.get("velocity", 64) / 127.0)
        tone[-80:] *= np.linspace(1.0, 0.0, 80)
        first = int(round(note["onset"] * SAMPLE_RATE))
        out[first : first + len(tone)] += tone[: len(out) - first].astype(np.float32)
    return out[: int(duration * SAMPLE_RATE)] * 0.05


def best_lag(reference: np.ndarray, other: np.ndarray, max_lag: int) -> tuple[float, float]:
    """Lag, in samples of the inputs, at which `other` best matches
    `reference` (positive: `other` is later), and the correlation there."""
    n = min(len(reference), len(other))
    a = reference[:n] - reference[:n].mean()
    b = other[:n] - other[:n].mean()
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    lags = np.arange(-max_lag, max_lag + 1)
    scores = np.array(
        [np.dot(a[: n - lag], b[lag:]) if lag >= 0 else np.dot(a[-lag:], b[: n + lag]) for lag in lags]
    )
    i = int(scores.argmax())
    fraction = 0.0
    if 0 < i < len(scores) - 1:
        left, mid, right = scores[i - 1], scores[i], scores[i + 1]
        if mid - left > 0 and mid - right > 0:
            fraction = 0.5 * (left - right) / (left - 2 * mid + right)
    return float(lags[i] + fraction), float(scores[i])


def audio_lag_vs_notes(audio: np.ndarray, notes: list[dict], duration: float) -> tuple[float, float]:
    """Seconds by which the audio is later than the notes, and the correlation."""
    hop = 32
    lag, score = best_lag(
        onset_strength(synthesise(notes, duration), hop), onset_strength(audio, hop), max_lag=250
    )
    return lag * hop / SAMPLE_RATE, score


# --------------------------------------------------------------------------
# keyboard geometry (mirrors web/src/keyboard: layout.ts and homography.ts)

NUM_WHITE = 52
BLACK_WIDTH = 0.6 / NUM_WHITE
BLACK_LENGTH_V = 0.63


def key_spans() -> list[tuple[int, bool, float, float]]:
    """(midi, is_black, u0, u1) for the 88 keys."""
    keys = []
    white = 0
    for midi in range(21, 109):
        if midi % 12 in (1, 3, 6, 8, 10):
            centre = white / NUM_WHITE
            keys.append((midi, True, centre - BLACK_WIDTH / 2, centre + BLACK_WIDTH / 2))
        else:
            keys.append((midi, False, white / NUM_WHITE, (white + 1) / NUM_WHITE))
            white += 1
    return keys


def homography(quad) -> np.ndarray:
    """3x3 matrix taking keyboard (u, v) in the unit square to pixels."""
    src = [(0, 0), (1, 0), (1, 1), (0, 1)]
    rows, rhs = [], []
    for (u, v), (x, y) in zip(src, quad):
        rows.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        rows.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        rhs += [x, y]
    h = np.linalg.solve(np.array(rows, dtype=float), np.array(rhs, dtype=float))
    return np.append(h, 1.0).reshape(3, 3)


def project(matrix: np.ndarray, u: float, v: float) -> tuple[float, float]:
    x, y, w = matrix @ np.array([u, v, 1.0])
    return float(x / w), float(y / w)


# --------------------------------------------------------------------------
# picture against MIDI


def key_motion_lag(video: Path, quad, notes: list[dict]) -> dict:
    """Roughly when the picture over a key changes most, relative to the
    strike of that key, over strikes with nothing else nearby.

    A finger lands on a key and pushes it down some tens of milliseconds
    before the hammer reaches the string, so a small negative median is what
    a picture in sync looks like. This only catches gross errors.
    """
    info = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    scale = 960 / info["width"]
    width, height = 960, int(round(info["height"] * scale / 2) * 2)
    matrix = homography([(x * scale, y * scale) for x, y in quad])

    yy, xx = np.mgrid[0:height, 0:width]
    inverse = np.linalg.inv(matrix)
    w = inverse[2, 0] * xx + inverse[2, 1] * yy + inverse[2, 2]
    u = (inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]) / w
    v = (inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]) / w
    regions = {}
    for midi, black, u0, u1 in key_spans():
        pad = (u1 - u0) * 0.2
        rows = (v > 0.1) & (v < 0.55) if black else (v > 0.68) & (v < 0.97)
        regions[midi] = np.flatnonzero((rows & (u > u0 + pad) & (u < u1 - pad)).ravel())

    process = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf",
         f"scale={width}:{height},format=gray", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE,
    )
    means = []
    size = width * height
    while True:
        data = process.stdout.read(size)
        if len(data) < size:
            break
        frame = np.frombuffer(data, dtype=np.uint8)
        means.append([frame[index].mean() if len(index) else 0.0 for index in regions.values()])
    process.wait()
    series = np.array(means)  # (frames, keys)
    change = np.abs(np.diff(series, axis=0))  # between frame i and i + 1
    column = {midi: i for i, midi in enumerate(regions)}

    struck = [n for n in notes if not n.get("clippedStart")]
    lags = []
    reach = int(0.4 * VIDEO_FPS)
    for note in struck:
        near = [
            m for m in struck
            if m is not note and abs(m["midi"] - note["midi"]) <= 4 and abs(m["onset"] - note["onset"]) < 0.6
        ]
        if near:
            continue
        centre = int(round(note["onset"] * VIDEO_FPS - 0.5))
        if centre - reach < 0 or centre + reach >= len(change):
            continue
        window = change[centre - reach : centre + reach + 1, column[note["midi"]]]
        peak = int(window.argmax())
        if window[peak] < 4 * (np.median(window) + 0.05):
            continue  # nothing stands out: hand already resting there, or hidden
        # change[i] happens between frames i and i + 1, i.e. at (i + 1) / fps
        lags.append((centre - reach + peak + 1) / VIDEO_FPS - note["onset"])
    if not lags:
        return {"strikes": 0}
    return {
        "strikes": len(lags),
        "medianMs": round(float(np.median(lags)) * 1000),
        "quartilesMs": [round(float(q) * 1000) for q in np.percentile(lags, [25, 75])],
    }


# --------------------------------------------------------------------------
# calibration


def clear_views(video: Path, samples: int = 24):
    """The keyboard with the hands taken out: per pixel, the brightest value
    seen in `samples` frames spread over the clip (hands are darker than
    white keys), as RGB and as grey. Also the first frame as it is."""
    info = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    width, height = info["width"], info["height"]
    every = max(1, int(info["nb_frames"]) // samples)
    result = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf", f"select='not(mod(n,{every}))'",
         "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    )
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)
    grey = frames.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    brightest = np.take_along_axis(frames, grey.argmax(axis=0)[None, :, :, None], axis=0)[0]
    return brightest, grey.max(axis=0), frames[0]


def row_profile(image: np.ndarray, matrix: np.ndarray, u: np.ndarray, rows) -> np.ndarray:
    """Mean grey level of `image` along the keyboard at each `u`, over `rows` of v."""
    profile = np.zeros(len(u))
    for v in rows:
        x, y, w = matrix @ np.array([u, np.full_like(u, v), np.ones_like(u)])
        x, y = x / w, y / w
        x0 = np.clip(np.floor(x).astype(int), 0, image.shape[1] - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, image.shape[0] - 2)
        fx, fy = x - x0, y - y0
        profile += (
            image[y0, x0] * (1 - fx) * (1 - fy) + image[y0, x0 + 1] * fx * (1 - fy)
            + image[y0 + 1, x0] * (1 - fx) * fy + image[y0 + 1, x0 + 1] * fx * fy
        )
    return profile / len(rows)


_PER_KEY = 40  # profile samples per white key
_FRONT_V = (0.74, 0.95)  # rows in front of the black keys


def find_key_features(bright: np.ndarray, quad) -> list[dict]:
    """White-key boundaries found in the picture, along the front of the
    keys, near where `quad` says they are: the dark line between two white
    keys ("gap", index 1..51) and the outer edge of the first and of the
    last key ("end", index 0 and 52). Each is {"kind", "index", "u", "v",
    "x": pixel x where it was found}.

    The black keys are not used: they stand above the white keys, so from a
    camera overhead they are seen shifted outwards.
    """
    matrix = homography(quad)
    per = _PER_KEY
    u = np.arange(-per, NUM_WHITE * per + per + 1) / (NUM_WHITE * per)
    v = sum(_FRONT_V) / 2
    front = row_profile(bright, matrix, u, np.linspace(*_FRONT_V, 12))

    def feature(kind: str, boundary: int, position: float) -> dict:
        x = project(matrix, (position - per) / (NUM_WHITE * per), v)[0]
        return {"kind": kind, "index": boundary, "u": boundary / NUM_WHITE, "v": v, "x": x}

    features: list[dict] = []
    reach = int(0.45 * per)
    for boundary in range(1, NUM_WHITE):
        centre = boundary * per + per
        segment = front[centre - reach : centre + reach + 1]
        depth = np.median(segment) - segment.min()
        if depth < 12:  # no dark line here (grey levels out of 255)
            continue
        weight = np.maximum(np.median(segment) - segment - 0.5 * depth, 0)
        found = centre - reach + (weight * np.arange(len(segment))).sum() / weight.sum()
        features.append(feature("gap", boundary, found))

    for boundary, outward in ((0, -1), (NUM_WHITE, 1)):
        centre = boundary * per + per
        inside = np.median(front[np.arange(8, 33) * -outward + centre])
        outside = front[np.arange(8, 33) * outward + centre].min()
        if inside - outside < 40:
            continue
        threshold = (inside + outside) / 2
        for step in range(-per // 2, per // 2):
            a, b = centre + outward * step, centre + outward * (step + 1)
            if front[a] >= threshold > front[b]:
                found = a + outward * (front[a] - threshold) / (front[a] - front[b])
                features.append(feature("end", boundary, found))
                break
    return features


def feature_errors(features: list[dict], quad) -> np.ndarray:
    """Found minus drawn pixel x of each feature under `quad`."""
    matrix = homography(quad)
    return np.array([f["x"] - project(matrix, f["u"], f["v"])[0] for f in features])


def fit_quad(bright: np.ndarray, quad) -> list[tuple[float, float]]:
    """Slide the left and the right side of the quad sideways until the
    largest error of any white-key boundary, ends included, is as small as
    it can be. This is what dragging the corners "until the outline sits on
    the keys" amounts to when the lens bows the picture: a small error at
    the two ends buys a smaller one a quarter of the way in."""
    quad = [tuple(map(float, p)) for p in quad]
    features = find_key_features(bright, quad)
    best = (np.inf, 0.0, 0.0)
    shifts = np.arange(-10.0, 10.01, 0.25)
    for left in shifts:
        for right in shifts:
            moved = [(quad[0][0] + left, quad[0][1]), (quad[1][0] + right, quad[1][1]),
                     (quad[2][0] + right, quad[2][1]), (quad[3][0] + left, quad[3][1])]
            worst = float(np.abs(feature_errors(features, moved)).max())
            if worst < best[0] - 1e-9:
                best = (worst, left, right)
    _, left, right = best
    return [(round(float(x + shift), 1), y) for (x, y), shift in zip(quad, (left, right, right, left))]


def check_quad(bright: np.ndarray, quad) -> dict:
    """How far the quad's white-key boundaries are from the real ones, in
    pixels, along the front of the keys.

    A lens that bows the picture leaves an S-shaped error along the keyboard
    that no four corners can remove. The quads in CLIPS spread it evenly
    (see fit_quad), so the two ends are off by about as much as the worst
    boundary in between.
    """
    features = find_key_features(bright, quad)
    errors = dict(zip([f["index"] for f in features], feature_errors(features, quad)))
    key_px = float(np.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1])) / NUM_WHITE
    values = np.array(list(errors.values()))
    return {
        "whiteKeyWidthPx": round(key_px, 1),
        "boundariesFound": len(values),  # of 53
        "maxErrorPx": round(float(np.abs(values).max()), 1),
        "rmsErrorPx": round(float(np.sqrt(np.mean(values**2))), 1),
        "maxErrorKeys": round(float(np.abs(values).max()) / key_px, 2),
        # found minus drawn, boundary 0 (left edge of A0) to 52 (right edge of C8)
        "errorsPx": [round(float(errors[i]), 1) if i in errors else None for i in range(NUM_WHITE + 1)],
    }


def draw_keys(picture, quad, factor: int = 2):
    """`picture` enlarged by `factor`, with the quad (amber = back edge), the
    white-key boundaries (red) and the black keys (cyan) drawn on it."""
    from PIL import Image, ImageDraw

    matrix = homography(quad)
    big = picture.resize((picture.width * factor, picture.height * factor), Image.LANCZOS)
    draw = ImageDraw.Draw(big)

    def at(u: float, v: float) -> tuple[float, float]:
        x, y = project(matrix, u, v)
        return x * factor, y * factor

    for i in range(NUM_WHITE + 1):
        draw.line([at(i / NUM_WHITE, 0), at(i / NUM_WHITE, 1)], fill=(255, 40, 40), width=1)
    for _, black, u0, u1 in key_spans():
        if black:
            draw.line([at(u0, 0), at(u0, BLACK_LENGTH_V), at(u1, BLACK_LENGTH_V), at(u1, 0)],
                      fill=(0, 200, 255), width=1)
    draw.line([at(0, 1), at(1, 1), at(1, 0)], fill=(60, 255, 60), width=1)
    draw.line([at(0, 1), at(0, 0)], fill=(60, 255, 60), width=1)
    draw.line([at(0, 0), at(1, 0)], fill=(255, 190, 0), width=2)
    return big


def write_calibration(clip: Clip, folder: Path) -> dict:
    from PIL import Image

    brightest, bright, first = clear_views(folder / "video.mp4")
    height, width = bright.shape
    check = check_quad(bright, clip.quad)
    (folder / "calibration.json").write_text(
        json.dumps(
            {
                "videoWidth": width,
                "videoHeight": height,
                "quad": [{"x": float(x), "y": float(y)} for x, y in clip.quad],
                "check": check,  # see check_quad in server/tools/eval_fetch.py
            },
            indent=2,
        )
        + "\n"
    )

    # The first frame whole, then the left end, the middle and the right end
    # enlarged, from the picture with the hands taken out.
    factor = 2
    overview = draw_keys(Image.fromarray(first), clip.quad, factor).resize((width, height), Image.LANCZOS)
    clear = draw_keys(Image.fromarray(brightest), clip.quad, factor)
    xs = [p[0] for p in clip.quad]
    ys = [p[1] for p in clip.quad]
    top, bottom = min(ys) - 25, max(ys) + 25
    span = 430
    strips = []
    for left in (min(xs) - 25, (min(xs) + max(xs)) / 2 - span / 2, max(xs) + 25 - span):
        box = tuple(int(round(c * factor)) for c in (left, top, left + span, bottom))
        crop = clear.crop(box)
        strips.append(crop.resize((width, round(crop.height * width / crop.width)), Image.LANCZOS))
    sheet = Image.new("RGB", (width, height + sum(s.height for s in strips)))
    y = 0
    for part in [overview] + strips:
        sheet.paste(part, (0, y))
        y += part.height
    sheet.save(folder / "calibration_check.png")
    return check


# --------------------------------------------------------------------------
# which hand played each note


def label_hands(notes: list[dict], labels: Path, clip_start_in_midi: float) -> dict:
    """Add `"hand": "L" | "R"` and `"finger": 1..5` to the notes the dataset
    has a label for, and return how many got one.

    The labels are PianoVAM's `Fingering/` files: the hand and finger whose
    tracked fingertip stayed on the key, found automatically from the video
    (the dataset card says the hand is correct for 99% of the notes that
    have a label; 9 to 19% of the notes in these clips have none). Rows are matched on pitch and onset.
    """
    rows: dict[int, list[tuple[float, str, str]]] = {}
    for line in labels.read_text().splitlines()[1:]:
        onset, _, _, pitch, _, hand, finger = line.split("\t")
        rows.setdefault(int(float(pitch)), []).append((float(onset), hand, finger))
    counts = {"L": 0, "R": 0, "none": 0}
    for note in notes:
        if note.get("clippedStart"):
            continue
        onset = note["onset"] + clip_start_in_midi
        match = min(rows.get(note["midi"], []), key=lambda row: abs(row[0] - onset), default=None)
        if match is None or abs(match[0] - onset) > 0.01 or match[1] not in ("L", "R"):
            counts["none"] += 1
            continue
        note["hand"] = match[1]
        if match[2].isdigit():
            note["finger"] = int(match[2])
        counts[match[1]] += 1
    return counts


# --------------------------------------------------------------------------
# one clip


def prepare(clip: Clip, out: Path, cache: Path | None, force: bool = False, log=print) -> dict:
    folder = out / clip.name
    (folder / "source").mkdir(parents=True, exist_ok=True)

    log(f"{clip.name}: MIDI")
    midi_path = folder / "source" / f"{clip.record}.mid"
    if cache is not None and (cache / midi_path.name).is_file():
        shutil.copyfile(cache / midi_path.name, midi_path)
    download(f"{BASE_URL}/MIDI/{clip.record}.mid", midi_path)
    performance = read_midi(midi_path)
    labels_path = folder / "source" / f"{clip.record}.fingering.tsv"
    if cache is not None and (cache / labels_path.name).is_file():
        shutil.copyfile(cache / labels_path.name, labels_path)
    download(f"{BASE_URL}/Fingering/{clip.record}.tsv", labels_path)

    made = [folder / "video.mp4", folder / "audio16k.wav", folder / "source" / "video_audio16k.wav"]
    if force or not all(path.is_file() for path in made):
        log(f"{clip.name}: cutting {clip.duration:.0f} s from {clip.start:.0f} s")
        cut(clip, folder, cache)
    else:
        log(f"{clip.name}: video and audio are already there (--force fetches them again)")
    audio = read_wav(folder / "audio16k.wav")
    duration = round(len(audio) / SAMPLE_RATE, 3)

    log(f"{clip.name}: alignment")
    unshifted = build_truth(performance, clip.start, duration)
    measured, strength = audio_lag_vs_notes(audio, unshifted["notes"], duration)
    offset = round(measured, 3)
    truth = build_truth(performance, clip.start, duration, shift=offset)
    residual, _ = audio_lag_vs_notes(audio, truth["notes"], duration)
    hands = label_hands(truth["notes"], labels_path, clip.start - offset)

    own_track = read_wav(folder / "source" / "video_audio16k.wav")
    track_lag, track_match = best_lag(audio, own_track, max_lag=SAMPLE_RATE // 4)

    motion = key_motion_lag(folder / "video.mp4", clip.quad, truth["notes"])

    stream = next(s for s in probe(folder / "video.mp4")["streams"] if s["codec_type"] == "video")
    truth.update(
        {
            "source": (
                f"PianoVAM v1.2 ({DATASET} on Hugging Face, revision {REVISION[:8]}), recording "
                f"{clip.record}, {clip.start:.0f} s to {clip.start + clip.duration:.0f} s. {CITATION}."
            ),
            "licence": LICENCE,
            "piece": clip.piece,
            **({"pedalNote": clip.pedal_note} if clip.pedal_note else {}),
            "character": clip.character,
            "record": clip.record,
            "startInRecordingS": clip.start,
            # Added to every MIDI time to put it on the audio's clock.
            "audioOffsetS": offset,
            "alignment": {
                "audioVsMidiMeasuredMs": round(measured * 1000, 1),
                "audioVsMidiCorrelation": round(strength, 3),
                "audioVsMidiResidualMs": round(residual * 1000, 1),
                "videoSoundTrackVsWavMs": round(track_lag / SAMPLE_RATE * 1000, 2),
                "videoSoundTrackVsWavCorrelation": round(track_match, 3),
                "pictureChangeAtStrike": motion,
            },
            "handLabels": hands,
            "audio": {
                "peak": round(float(np.abs(audio).max()), 4),
                "rms": round(float(np.sqrt(np.mean(audio**2))), 4),
            },
            "video": {
                "width": stream["width"],
                "height": stream["height"],
                "fps": VIDEO_FPS,
            },
        }
    )
    (folder / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")

    log(f"{clip.name}: calibration")
    check = write_calibration(clip, folder)

    summary = {
        "notes": len(truth["notes"]),
        "pedalSpans": len(truth["pedal"]),
        "pedalDownFraction": round(sum(p["off"] - p["on"] for p in truth["pedal"]) / duration, 2),
        "duration": duration,
        **truth["alignment"],
        "audioOffsetS": offset,
        "calibration": {k: v for k, v in check.items() if k != "errorsPx"},
    }
    log(f"{clip.name}: {json.dumps(summary)}")
    return summary


# --------------------------------------------------------------------------
# README


def write_readme(out: Path) -> None:
    lines = [
        "# Real-performance evaluation clips",
        "",
        "Short excerpts of real piano performances with video from above, audio and",
        "the instrument's own MIDI (notes and sustain pedal), for measuring pmidi on",
        "something other than a soundfont. Made by `scripts/fetch_eval_data.sh`",
        "(`server/tools/eval_fetch.py`); delete this folder and run it again to rebuild.",
        "",
        f"Source: PianoVAM v1.2, https://huggingface.co/datasets/{DATASET} (revision",
        f"`{REVISION[:8]}`). {CITATION}.",
        "A Yamaha Disklavier grand in a studio, filmed from directly above at",
        "1920x1080, 60 fps; amateur pianists practising.",
        "",
        f"Licence: **{LICENCE}**. Git ignores this folder.",
        "",
        "## Clips",
        "",
        "| Folder | What | Notes | Pedal down | Audio vs MIDI (corrected) | Peak / RMS level |",
        "|---|---|---|---|---|---|",
    ]
    present = []
    for clip in CLIPS:
        path = out / clip.name / "truth.json"
        if not path.is_file() or not (out / clip.name / "calibration.json").is_file():
            continue
        truth = json.loads(path.read_text())
        present.append(clip.name)
        down = sum(p["off"] - p["on"] for p in truth["pedal"]) / truth["duration"]
        align = truth["alignment"]
        lines.append(
            f"| `{clip.name}/` | {clip.piece}. {truth['duration']:.0f} s from {clip.start:.0f} s of "
            f"recording `{clip.record}`. {clip.character[0].upper()}{clip.character[1:]}. "
            f"| {len(truth['notes'])} | {down:.0%} in {len(truth['pedal'])} spans "
            f"| {align['audioVsMidiMeasuredMs']:+.0f} ms (residual {align['audioVsMidiResidualMs']:+.0f} ms) "
            f"| {truth['audio']['peak']:.2f} / {truth['audio']['rms']:.3f} |"
        )
    missing = [clip.name for clip in CLIPS if clip.name not in present]
    if missing:
        lines += ["", f"Still to come: {', '.join(missing)}."]
    lines += [
        "",
        "## Files in each folder",
        "",
        "- `video.mp4`: H.264 + AAC, 1920x1080, 30 fps constant, a keyframe every second.",
        "  The picture is the dataset's video (re-encoded from 60 fps); the sound is the",
        "  dataset's WAV file, mono. The camera is fixed, directly above the keyboard, with",
        "  the player at the bottom of the picture; all 88 keys and both hands are in view.",
        "- `audio16k.wav`: the same sound, mono 16 kHz 16-bit PCM, at the level of the",
        "  source.",
        "- `truth.json`: what was played, from the Disklavier's MIDI:",
        "  ```",
        '  {"notes": [{"midi": 60, "onset": 1.234, "offset": 2.345, "sounding_offset": 3.2, "velocity": 64,',
        '             "hand": "R", "finger": 1}, ...],',
        '   "pedal": [{"on": 0.5, "off": 3.2}, ...], "cc64": [[0.0, 0], [0.48, 31], [0.5, 70], ...],',
        '   "duration": 75.0, "source": "...", "licence": "...", "audioOffsetS": 0.004, "alignment": {...}, ...}',
        "  ```",
        "  Times are seconds from the start of the clip, on the clock of the clip's audio.",
        "  `offset` is the key release. `sounding_offset` is when the dampers end the note:",
        "  the key release, or if the sustain pedal is down then, the next time it comes up",
        "  (or the next strike of the same key, if sooner). It is an upper bound on how long",
        "  the note is audible. `pedal` spans are CC64 >= 64, clipped to the clip; `cc64` is",
        "  the pedal's recorded position, `[time, value]`, starting with the value at time 0. A note",
        '  already sounding at the start has `onset` 0 and `"clippedStart": true`; one still',
        '  sounding at the end has `"clippedEnd": true`. `audioOffsetS` is the lag of the',
        "  audio behind the MIDI that was measured and has already been added to every time.",
        "  `hand` (`L`/`R`) and `finger` (1 = thumb) are PianoVAM's automatic labels from its",
        "  own hand tracking, present on 81 to 91% of the notes here; the dataset card says the",
        "  hand is correct for 99% of the notes that have a label. Notes without one have neither field.",
        "- `calibration.json`: `{\"videoWidth\", \"videoHeight\", \"quad\": [back-left, back-right,",
        "  front-right, front-left], \"check\": {...}}`, `{x, y}` in video pixels: the playing",
        "  surface from the left edge of A0 to the right edge of C8. Back is the fallboard end",
        "  of the keys, which is the TOP edge in these pictures. Pass `quad` to",
        "  `window.__pmidi.applyCalibration(quad)`. `check` says how far the 53 white-key",
        "  boundaries the quad implies are from the real ones (`maxErrorPx`, `errorsPx`).",
        "- `calibration_check.png`: the quad (amber = back edge), the white-key boundaries",
        "  (red) and the black keys (cyan) drawn on the first frame, and enlarged at the left",
        "  end, the middle and the right end on a picture with the hands taken out.",
        "- `source/`: the recording's whole MIDI file and the video's own sound track",
        "  (16 kHz), kept for the alignment checks.",
        "",
        "## Calibration accuracy",
        "",
        "The camera's lens bows the picture a little, so the keys are not evenly spaced in",
        "it and no four corners put every boundary on its gap: the error runs in an S along",
        "the keyboard. The quads were placed by eye on the corners of the keys and their left",
        "and right sides then slid a few pixels to make the largest error as small as possible",
        "(`eval_fetch.py --fit`). What is left is at most 0.14 to 0.19 of a white key (4 px in",
        "the September recordings, 6 px in `kapustin-etude`, whose camera sat closer), largest",
        "at the two ends and a quarter of the way in, near zero in the middle.",
        "The black keys stand about 12 mm above the white ones, so away from the middle of",
        "the picture they are seen shifted outwards by a few pixels more than the quad says.",
        "",
        "## Alignment",
        "",
        "- Audio and MIDI: the onset strength of the audio is cross-correlated with that of a",
        "  plain synthesis of the MIDI. The lag found (a few ms, `audioOffsetS`) is added to the",
        "  MIDI times; `alignment.audioVsMidiResidualMs` is what is left. Good to a few ms.",
        "- Picture and sound: the dataset's video carries the same recording as its WAV file",
        "  on its sound track; the two match sample for sample",
        "  (`alignment.videoSoundTrackVsWavMs`), so muxing the WAV keeps the source's sync.",
        "- Picture and MIDI, checked by eye on the 60 fps source for one isolated strike in",
        "  `bach-italian` (F2 at 43.82 s) and one in `kapustin-etude` (G2 at 5.62 s): the key",
        "  is seen to go down between the frame 17 ms before the MIDI onset and the frame at",
        "  it, so the picture is within about a frame of the MIDI. The other two clips come",
        "  from the same session and camera as `bach-italian` and were not looked at this way.",
        "  `alignment.pictureChangeAtStrike` is a cruder automatic check on every clip: for",
        "  strikes with nothing else nearby, when the picture over that key changes most,",
        "  relative to the strike. Fingers arrive before the sound and leave after it, so the",
        "  spread is wide; a median within a frame or two of zero is what in-sync looks like.",
        "",
        "## Things to know",
        "",
        "- Level: nothing has been normalised. The clips are loud (RMS 0.05 to 0.11 of full",
        "  scale, peaks up to 0.97). The note detector does best at this level and down to",
        "  about a fifth of it; `--level` in `tools.eval_clip` scales the input to try others.",
        "- These are close-miked studio recordings of a grand piano, not a phone in a room.",
        "- The pianists are amateurs practising: wrong notes and restarts are in the MIDI as",
        "  played, so the truth is still exact.",
        "- The Disklavier's MIDI has continuous pedal values; `pedal` is where the value is",
        "  64 or more. Checked against the sound (how fast a note dies after its key is let",
        "  go, by pedal value) on two recordings: in `debussy-mouvement` (September, like",
        "  `bach-italian` and `reminiscence`) the dampers lift at about 60, so 64 is right.",
        "  In the February recording (`kapustin-etude`) the value rests near 45 and the",
        "  dampers lift only at 70 to 80, so there `pedal` counts some light touches",
        "  that sustained nothing, and a few `sounding_offset`s are late for the same reason.",
        "  `cc64` is in truth.json for trying another threshold",
        "  (`tools.eval_clip --pedal-threshold 76`).",
        "- `sounding_offset` says when the dampers would stop a note, not that it is still",
        "  audible: under a long pedal, high notes have died away long before.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=default_eval_dir())
    parser.add_argument("--only", action="append", help="clip name; may be repeated")
    parser.add_argument(
        "--cache", type=Path, default=None,
        help="folder of whole source files (<record>.mp4/.wav/.mid) to use instead of the network",
    )
    parser.add_argument("--force", action="store_true",
                        help="fetch and encode again what is already there")
    parser.add_argument(
        "--fit", action="store_true",
        help="do not fetch: print the least-squares quad for each clip already in --out",
    )
    args = parser.parse_args()

    for tool in ("ffmpeg", "ffprobe", "curl"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} is needed and was not found")
    names = args.only or [clip.name for clip in CLIPS]
    unknown = set(names) - {clip.name for clip in CLIPS}
    if unknown:
        sys.exit(f"unknown clip(s): {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.fit:
        for clip in CLIPS:
            if clip.name in names:
                _, bright, _ = clear_views(args.out / clip.name / "video.mp4")
                fitted = fit_quad(bright, clip.quad)
                print(f"{clip.name}: quad={tuple(fitted)}")
                for label, quad in (("now", clip.quad), ("fitted", fitted)):
                    c = check_quad(bright, quad)
                    print(f"  {label:6s} found {c['boundariesFound']}/53, max {c['maxErrorPx']} px "
                          f"({c['maxErrorKeys']} key), rms {c['rmsErrorPx']} px, "
                          f"ends {c['errorsPx'][0]} {c['errorsPx'][-1]}")
        return
    for clip in CLIPS:
        if clip.name in names:
            prepare(clip, args.out, args.cache, args.force)
            write_readme(args.out)


if __name__ == "__main__":
    main()
