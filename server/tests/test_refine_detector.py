"""The refine detector (refine_detector.RefineDetector): the vendored note
network and checkpoint, the streaming arithmetic around them, Kong's
post-processing run one frame at a time, and the refine.Refiner contract.

The post-processing tests need nothing downloaded. The rest need the weights
(scripts/fetch_refine_model.sh), and some the rendered piano fixtures
(`uv run python -m tools.make_fixtures`) or the evaluation clips
(scripts/fetch_eval_data.sh); each skips without them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading

import numpy as np
import pytest
import torch

from pmidi_server import refine_detector
from pmidi_server.protocol import BLOCK, SAMPLE_RATE
from pmidi_server.refine import RefinedSpan
from pmidi_server.refine_detector import (
    CONTEXT,
    DEFAULT_MODEL_PATH,
    HOP,
    MODEL_SHA256,
    OUTPUTS,
    NoteStream,
    NoteTracker,
    RefineDetector,
    RefineSettingError,
    load_model,
)
from pmidi_server.vendor.piano_transcription_inference.models import (
    Regress_onset_offset_frame_velocity_CRNN,
)
from pmidi_server.vendor.piano_transcription_inference.utilities import (
    RegressionPostProcessor,
)
from tools.harness import blocks_of

BLOCK_S = BLOCK / SAMPLE_RATE


@pytest.fixture(scope="session")
def refine_model_path():
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip(
            f"refine model weights missing at {DEFAULT_MODEL_PATH}: run scripts/fetch_refine_model.sh"
        )
    return DEFAULT_MODEL_PATH


@pytest.fixture(scope="module")
def model(refine_model_path):
    return load_model(refine_model_path)


def music(seconds: float, seed: int = 0) -> np.ndarray:
    """Something with onsets, decays and a noise floor."""
    rng = np.random.default_rng(seed)
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    audio = rng.normal(0, 0.001, n)
    for onset in np.arange(0.1, seconds, 0.23):
        f0 = 110 * 2 ** (rng.integers(0, 36) / 12)
        age = np.clip(t - onset, 0, None)
        note = sum(np.sin(2 * np.pi * f0 * h * age) / h for h in (1, 2, 3, 4))
        audio += 0.08 * note * np.exp(-3 * age) * (t >= onset)
    return audio.astype(np.float32)


# --------------------------------------------------------------------------
# post-processing: NoteTracker against the vendored upstream code


def synthetic_outputs(frames: int, seed: int) -> dict[str, np.ndarray]:
    """Network-like output: triangular onset and offset regressions, frame
    probabilities that rise at onsets and fall at offsets, a few spurious
    bumps, and noise."""
    rng = np.random.default_rng(seed)
    out = {key: rng.uniform(0, 0.02, (frames, 88)).astype(np.float32) for key in OUTPUTS}
    out["velocity_output"] = rng.uniform(0.2, 0.9, (frames, 88)).astype(np.float32)

    def bump(key, k, at, height):
        for d in range(-5, 6):
            if 0 <= at + d < frames:
                out[key][at + d, k] = max(out[key][at + d, k], height * (1 - abs(d + rng.uniform(-0.5, 0.5)) / 5))

    for k in rng.choice(88, 30, replace=False):
        t = int(rng.integers(3, 60))
        while t < frames:
            length = int(rng.integers(3, 700))
            bump("reg_onset_output", k, t, rng.uniform(0.2, 1.0))
            end = t + length
            if rng.random() < 0.7:
                bump("reg_offset_output", k, min(end, frames - 1), rng.uniform(0.2, 1.0))
            sounding = int(rng.integers(length // 2 + 1, length + 50))
            out["frame_output"][t : t + sounding, k] = rng.uniform(0.3, 1.0)
            t = end + int(rng.integers(-5, 200))
            t = max(t, 3)
    return out


def upstream_notes(out: dict[str, np.ndarray]) -> list[tuple]:
    processor = RegressionPostProcessor(100, 88, 0.3, 0.3, 0.1, 0.2)
    events, _ = processor.output_dict_to_midi_events({k: v.copy() for k, v in out.items()})
    return sorted(
        (e["midi_note"], float(e["onset_time"]) * 100, float(e["offset_time"]) * 100, e["velocity"])
        for e in events
    )


def tracker_notes(out: dict[str, np.ndarray], chunks) -> list[tuple]:
    tracker = NoteTracker(0.3, 0.3, 0.1)
    frames = len(out["frame_output"])
    notes: dict[int, list] = {}
    at = 0
    while at < frames:
        upto = min(frames, at + next(chunks))
        # Hand over a window of rows around the frames being committed, as
        # the detector does from the network's sliding window.
        first = max(0, at - 37)
        tracker.commit(first, {k: v[first : upto + 11] for k, v in out.items()}, upto)
        at = upto
        events = tracker.advance(final=at == frames)
        for event in events:
            if event[0] == "on":
                notes[event[1]] = [event[2], event[3], None, event[4]]
            else:
                assert notes[event[1]][2] is None
                notes[event[1]][2] = event[3]
    assert all(n[2] is not None for n in notes.values())
    return sorted((m, on, off, v) for m, on, off, v in notes.values())


def same_notes(a: list[tuple], b: list[tuple]) -> bool:
    """Equal up to float32 rounding (upstream divides by 100 in float32)."""
    return len(a) == len(b) and all(
        x[0] == y[0] and x[3] == y[3] and abs(x[1] - y[1]) < 1e-3 and abs(x[2] - y[2]) < 1e-3
        for x, y in zip(a, b)
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tracker_is_upstreams_post_processing(seed):
    out = synthetic_outputs(2500, seed)
    expected = upstream_notes(out)
    assert len(expected) > 100
    rng = np.random.default_rng(seed)
    assert same_notes(tracker_notes(out, iter(lambda: int(rng.integers(1, 120)), None)), expected)
    assert same_notes(tracker_notes(out, iter(lambda: 50, None)), expected)
    assert same_notes(tracker_notes(out, iter([2500])), expected)


def test_tracker_refuses_frames_outside_the_window():
    tracker = NoteTracker()
    out = synthetic_outputs(100, 0)
    tracker.commit(0, out, 50)
    with pytest.raises(ValueError):
        tracker.commit(60, {k: v[60:] for k, v in out.items()}, 90)


# --------------------------------------------------------------------------
# the checkpoint and the vendored network


def test_checkpoint_is_the_pinned_one_and_loads_strictly(refine_model_path, model):
    assert hashlib.sha256(refine_model_path.read_bytes()).hexdigest() == MODEL_SHA256
    assert isinstance(model, Regress_onset_offset_frame_velocity_CRNN)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert load_model(refine_model_path) is model  # shared


def test_altered_weights_are_refused(tmp_path):
    fake = tmp_path / "weights.pth"
    fake.write_bytes(b"not the checkpoint")
    with pytest.raises(refine_detector.RefineModelError):
        load_model(fake)
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pth")


def test_split_network_is_forward(model):
    audio = torch.from_numpy(music(3.0))[None]
    with torch.no_grad():
        whole = model(audio)
        mel = model.logmel(audio)
        heads = [getattr(model, n).head(getattr(model, n).features(mel)) for n in
                 ("frame_model", "reg_onset_model", "reg_offset_model", "velocity_model")]
        parts = model.combine(*heads)
    for key in OUTPUTS:
        assert whole[key].shape == (1, 301, 88)
        torch.testing.assert_close(parts[key], whole[key])


# --------------------------------------------------------------------------
# NoteStream


def stream_in(stream: NoteStream, audio: np.ndarray, sizes) -> dict[str, np.ndarray]:
    at = 0
    while at < len(audio):
        size = next(sizes)
        stream.absorb(audio[at : at + size])
        at += size
    return stream.run()


def test_stream_gives_the_same_however_the_audio_arrives(model):
    audio = music(5.0)
    rng = np.random.default_rng(5)
    a = NoteStream(model, 1000)
    b = NoteStream(model, 1000)
    c = NoteStream(model, 1000)
    at_once = stream_in(a, audio, iter([len(audio)]))
    in_hops = stream_in(b, audio, iter(lambda: 16 * BLOCK, None))
    ragged = stream_in(c, audio, iter(lambda: int(rng.integers(1, 9000)), None))
    assert a.n_frames == b.n_frames == c.n_frames == (len(audio) - 1024) // HOP + 1
    torch.testing.assert_close(b._feat, a._feat, atol=2e-4, rtol=0)
    torch.testing.assert_close(c._feat, a._feat, atol=2e-4, rtol=0)
    for key in OUTPUTS:
        np.testing.assert_allclose(in_hops[key], at_once[key], atol=2e-3)
        np.testing.assert_allclose(ragged[key], at_once[key], atol=2e-3)


def test_cached_features_match_the_network_from_scratch(model):
    # The cached convolutions equal those of the network run on the whole
    # recording wherever a frame and its CONTEXT either side lie inside the
    # audio heard so far (upstream pads the ends by reflection; the stream
    # does not, and the newest CONTEXT frames have no right context yet).
    # Then the window's output is upstream's GRUs and output layers run on
    # those features.
    #
    # (The outputs are not compared with upstream's from the audio alone:
    # the newest frames of any excerpt are computed from audio that is cut
    # off or reflected, and the backward GRUs carry that a long way back, by
    # up to 0.3 in a probability a second and a half earlier on piano. That
    # is what `lookahead_seconds` waits out.)
    audio = music(8.0, seed=1)
    nets = [model.frame_model, model.reg_onset_model, model.reg_offset_model, model.velocity_model]
    with torch.no_grad():
        mel = model.logmel(torch.from_numpy(audio)[None])
        features = torch.stack([net.features(mel)[0] for net in nets])
    stream = NoteStream(model, window_frames=300)
    outputs = stream_in(stream, audio, iter(lambda: 16 * BLOCK, None))
    first, n = stream.first_frame, stream.n_frames
    assert stream._feat.shape[1] == 300 and first == n - 300
    torch.testing.assert_close(
        stream._feat[:, : 300 - CONTEXT], features[:, first : n - CONTEXT], atol=2e-4, rtol=0
    )
    scratch = torch.cat([features[:, first : n - CONTEXT], stream._feat[:, 300 - CONTEXT :]], dim=1)
    with torch.no_grad():
        expected = model.combine(*[net.head(scratch[i : i + 1]) for i, net in enumerate(nets)])
    for key in OUTPUTS:
        np.testing.assert_allclose(outputs[key], expected[key][0].numpy(), atol=2e-3)


def test_stream_restarts_on_a_frame_centre_only(model):
    stream = NoteStream(model)
    stream.restart(5 * BLOCK * 3)
    assert stream.n_frames == 48 and stream.first_frame == 48
    with pytest.raises(ValueError):
        stream.restart(BLOCK)


# --------------------------------------------------------------------------
# the detector and the Refiner contract


def run(detector: RefineDetector, audio: np.ndarray, idle: bool = False) -> list[tuple[RefinedSpan, int | None]]:
    """(span, blocks fed when it came out; None from flush)."""
    spans = []
    for n, block in enumerate(blocks_of(audio), start=1):
        if idle:
            assert detector.wait_until_idle(10)
        spans += [(s, n) for s in detector.feed(block)]
    spans += [(s, None) for s in detector.flush()]
    return spans


def check_contract(spans: list[RefinedSpan], n_blocks: int) -> list[tuple[int, int, int]]:
    """Asserts refine.py's rules; returns the notes, (midi, onset, offset)."""
    at = 0
    notes: list[list[int]] = []
    open_: dict[int, list[list[int]]] = {}
    for span in spans:
        assert span.start == at and span.end > span.start
        for note in span.onsets:
            assert span.start <= note.onset < span.end
            assert 0 <= note.velocity <= 127
            entry = [note.midi, note.onset, note.offset]
            notes.append(entry)
            if note.offset is None:
                open_.setdefault(note.midi, []).append(entry)
            else:
                assert note.onset <= note.offset < span.end
        for midi, block in span.offsets:
            assert span.start <= block < span.end
            entry = open_[midi].pop(0)
            assert block >= entry[1]
            entry[2] = block
        at = span.end
    assert at == n_blocks
    assert not any(open_.values())
    return [tuple(n) for n in notes]


def test_settings_are_checked(refine_model_path):
    for bad in (
        {"lookahead_seconds": -1},
        {"hop_seconds": 0},
        {"window_seconds": 2, "lookahead_seconds": 1.5},
        {"onset_threshold": 1.5},
        {"input_gain": "loud"},
    ):
        with pytest.raises(RefineSettingError):
            RefineDetector(refine_model_path, **bad)
    with pytest.raises(TypeError):
        RefineDetector(refine_model_path, no_such_setting=1)
    with pytest.raises(FileNotFoundError):
        RefineDetector("/nonexistent/weights.pth")
    detector = RefineDetector(refine_model_path)
    assert detector.name == "kong-edwards"
    detector.close()


def test_piano_is_transcribed_once_each_within_the_contract(refine_model_path, piano):
    audio, truth = piano("piano_e2e")
    detector = RefineDetector(refine_model_path, synchronous=True, lookahead_seconds=1.0)
    spans = run(detector, audio)
    n_blocks = len(blocks_of(audio))
    notes = check_contract([s for s, _ in spans], n_blocks)
    # Every note heard, at its block, once; nothing else.
    expected = sorted((n.midi, int(n.onset / BLOCK_S)) for n in truth)
    found = sorted((m, on) for m, on, _ in notes)
    assert len(found) == len(expected)
    for (m, on), (tm, ton) in zip(found, expected):
        assert m == tm and abs(on - ton) <= 1
    # and ended when the key was let go, or as the soundfont's release dies
    # away (the fixtures have no pedal)
    by_onset = {(m, on): off for m, on, off in notes}
    lates = []
    for note in truth:
        key = min(((m, on) for m, on in by_onset if m == note.midi), key=lambda k: abs(k[1] - note.onset / BLOCK_S))
        lates.append(by_onset[key] * BLOCK_S - note.offset)
    assert -0.1 < min(lates) and max(lates) < 1.0 and np.median(np.abs(lates)) < 0.2, lates
    # Spans come out once the lookahead and the post-processing have passed.
    for span, fed in spans:
        if fed is not None:
            assert fed - span.end >= 1.0 / BLOCK_S
    detector.close()


def test_streaming_matches_the_whole_excerpt(refine_model_path, model, piano):
    # The network on the whole recording (68 s, a chromatic scale) at
    # once, post-processed by the vendored upstream code, against the
    # stream, in blocks.
    audio, _ = piano("chromatic")
    with torch.no_grad():
        out = model(torch.from_numpy(audio)[None])
    whole = upstream_notes({k: v[0].numpy() for k, v in out.items()})
    whole = sorted((m, int(np.floor(on * HOP / BLOCK))) for m, on, _, _ in whole)
    detector = RefineDetector(refine_model_path, synchronous=True)
    spans = [s for s, _ in run(detector, audio)]
    ours = sorted((m, on) for m, on, _ in check_contract(spans, len(blocks_of(audio))))
    assert len(whole) > 20
    unmatched = list(whole)
    extra = []
    for midi, onset in ours:
        near = [w for w in unmatched if w[0] == midi and abs(w[1] - onset) <= 1]
        if near:
            unmatched.remove(near[0])
        else:
            extra.append((midi, onset))
    # The GRUs see different stretches of audio (all of it, or a window
    # that ends 0.6–1.1 s after the frame), so a note on the edge of being
    # heard can go either way: here the lowest A, at the very start.
    assert len(extra) + len(unmatched) <= 0.03 * len(whole), (extra, unmatched)
    detector.close()


def test_threaded_is_synchronous(refine_model_path, piano):
    audio, _ = piano("overlap")
    sync = RefineDetector(refine_model_path, synchronous=True, hop_seconds=0.3)
    threaded = RefineDetector(refine_model_path, hop_seconds=0.3)
    a = [s for s, _ in run(sync, audio)]
    b = [s for s, _ in run(threaded, audio, idle=True)]
    assert a == b
    assert threaded.stats["runs"] > 5 and threaded.stats["dropped_blocks"] == 0
    sync.close()
    threaded.close()


def test_reset_restarts_numbering_and_flush_ends_everything(refine_model_path):
    audio = music(4.0, seed=4)
    detector = RefineDetector(refine_model_path, synchronous=True)
    first = [s for s, _ in run(detector, audio)]
    with pytest.raises(RuntimeError):
        detector.feed(np.zeros(BLOCK, np.float32))
    detector.reset()
    again = [s for s, _ in run(detector, audio)]
    assert first == again and first[0].start == 0
    check_contract(again, len(blocks_of(audio)))
    detector.reset()
    assert detector.flush() == []  # nothing fed
    detector.close()
    assert detector.feed(np.zeros(BLOCK, np.float32)) == []


def test_a_stalled_worker_drops_audio_and_reports_the_gap(refine_model_path, monkeypatch):
    gate = threading.Event()
    entered = threading.Event()
    real_run = NoteStream.run

    def slow_run(self):
        entered.set()
        gate.wait(30)
        return real_run(self)

    monkeypatch.setattr(NoteStream, "run", slow_run)
    audio = music(8.0, seed=6)
    blocks = blocks_of(audio)
    detector = RefineDetector(refine_model_path, lookahead_seconds=0.25, max_backlog_seconds=1.0)
    spans = []
    for n, block in enumerate(blocks):
        spans += detector.feed(block)
        if n == 40:
            assert entered.wait(30)  # the worker is now stuck in a run
    gate.set()
    spans += detector.flush()
    assert detector.stats["dropped_blocks"] > 0
    check_contract(spans, len(blocks))
    gaps = [s for s in spans if s.skipped]
    assert gaps and all(not s.onsets and not s.offsets for s in gaps)
    assert sum(s.end - s.start for s in gaps) == detector.stats["dropped_blocks"]
    detector.close()


def test_feed_is_cheap(refine_model_path):
    import time

    detector = RefineDetector(refine_model_path)
    longest = 0.0
    for block in blocks_of(music(4.0, seed=7)):
        started = time.perf_counter()
        detector.feed(block)
        longest = max(longest, time.perf_counter() - started)
    detector.close()
    assert longest < 0.01


def test_eval_clip_is_transcribed_well(refine_model_path):
    # 30 s of a real recording (scripts/fetch_eval_data.sh).
    from tools.eval_clip import Detected, score_notes
    from tools.eval_truth import default_eval_dir, load_truth
    from tools.harness import read_wav

    folder = default_eval_dir() / "bach-italian"
    if not (folder / "truth.json").is_file() or not (folder / "audio16k.wav").is_file():
        pytest.skip(f"evaluation clip missing in {folder.parent}")
    audio, _ = read_wav(folder / "audio16k.wav")
    audio = audio[: 30 * SAMPLE_RATE]
    detector = RefineDetector(refine_model_path, synchronous=True)
    spans = [s for s, _ in run(detector, audio)]
    detector.close()
    notes = check_contract(spans, len(blocks_of(audio)))
    truth = load_truth(folder / "truth.json")
    truth = dataclasses.replace(truth, notes=[n for n in truth.notes if n.onset < 29.0], duration=30.0)
    detected = [Detected(m, on * BLOCK_S, off * BLOCK_S) for m, on, off in notes if on * BLOCK_S < 29.0]
    result = score_notes(truth, detected)
    assert result["onset50ms"]["f1"] > 0.97


def test_streaming_pedal_note_can_outlast_six_seconds():
    tracker = NoteTracker(max_note_frames=3000)
    out = {key: np.zeros((810, 88), dtype=np.float32) for key in OUTPUTS}
    out["reg_onset_output"][10, 40] = 1
    out["frame_output"][10:800, 40] = 1
    tracker.commit(0, out, 810)
    on, off = tracker.advance(final=True)
    assert on[3] == 10
    assert off[3] == 800


def test_worker_failure_is_observable_and_resettable(refine_model_path, monkeypatch):
    d = RefineDetector(refine_model_path)
    try:
        assert not d.failed

        def broken(*args):
            raise RuntimeError("simulated failure")

        monkeypatch.setattr(d, "_absorb", broken)
        for _ in range(d.hop_blocks):
            d.feed(np.zeros(BLOCK, dtype=np.float32))
        assert d.wait_until_idle(5)
        assert d.failed
        d.reset()
        assert not d.failed
    finally:
        d.close()
