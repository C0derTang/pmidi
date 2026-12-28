"""AudioPedalDetector around a stand-in for the network: the PedalDetector
contract, the dating of changes (`blocks_ago`), threads, and what happens
when the worker cannot keep up. None of this needs the weights.

The stand-in "hears" the pedal perfectly: the test audio is a tone that is
loud while the pedal is down and soft while it is up, and the stand-in's
probability for a frame is 1 or 0 according to the loudness at the frame's
centre (so the test audio changes loudness on frame centres). It becomes aware of a frame when the real network would, once the
frame's whole analysis window has arrived. So the block a change must be
dated to is known exactly, whatever the hop, the lookahead and the timing of
the worker thread.
"""

import threading
import time

import numpy as np
import pytest

from pmidi_server import pedal_detector
from pmidi_server.app import make_pedal_factory
from pmidi_server.pedal_detector import (
    HOP,
    N_FFT,
    AudioPedalDetector,
    LevelFollower,
    PedalModelError,
    PedalTracker,
)
from pmidi_server.protocol import BLOCK, SAMPLE_RATE
from tools.harness import blocks_of
from tools.pedal_harness import run_pedal
from tools.pedal_noise import sounds

DOWN, UP = 0.9, 0.2  # amplitude of the tone while the pedal is down / up


def tone(seconds: float, down_spans=(), silent_spans=()) -> np.ndarray:
    """A 1 kHz tone; spans are (start, end) in samples."""
    n = round(seconds * SAMPLE_RATE)
    amplitude = np.full(n, UP, dtype=np.float32)
    for a, b in down_spans:
        amplitude[a:b] = DOWN
    for a, b in silent_spans:
        amplitude[a:b] = 0.0
    return (amplitude * np.sin(2 * np.pi * 1000 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


class FakeStream:
    """Same interface as PedalStream. See the module docstring."""

    always_down = False
    #: When set, `absorb` waits for it: a network that takes for ever.
    gate: threading.Event | None = None
    entered = threading.Event()
    gains: list[float] = []  # the gain_db of every call

    def __init__(self, model, window_frames: int) -> None:
        self.window_frames = window_frames
        self.restart()

    def restart(self, sample: int = 0) -> None:
        assert sample % HOP == 0
        self.n_frames = sample // HOP
        self._first_frame = self.n_frames
        self._origin = sample - N_FFT // 2  # stream position of _audio[0]
        self._audio = np.zeros(N_FFT // 2, dtype=np.float32)
        self._probabilities: list[float] = []

    def absorb(self, audio: np.ndarray, gain_db: float = 0.0):
        type(self).entered.set()
        type(self).gains.append(gain_db)
        if self.gate is not None:
            assert self.gate.wait(30)
        self._audio = np.concatenate([self._audio, audio])
        end = self._origin + len(self._audio)
        levels = []
        while self.n_frames * HOP + N_FFT // 2 <= end:
            centre = self.n_frames * HOP - self._origin
            window = self._audio[centre - N_FFT // 2 : centre + N_FFT // 2]
            levels.append(float(window.max() - window.min()))
            # One period of the tone, from the frame's centre on.
            loud = np.abs(self._audio[centre : centre + 16]).max() > (DOWN + UP) / 2
            self._probabilities.append(1.0 if loud or self.always_down else 0.0)
            self.n_frames += 1
        if not levels:
            return None
        window = np.array(self._probabilities[-self.window_frames :], dtype=np.float32)
        return self.n_frames - len(window), window, np.array(levels, dtype=np.float32)


@pytest.fixture
def fake(monkeypatch):
    """AudioPedalDetector with FakeStream in place of the network."""
    monkeypatch.setattr(pedal_detector, "load_model", lambda path=None: None)
    monkeypatch.setattr(pedal_detector, "PedalStream", FakeStream)
    monkeypatch.setattr(FakeStream, "always_down", False)
    monkeypatch.setattr(FakeStream, "gate", None)
    FakeStream.entered.clear()
    FakeStream.gains.clear()
    made: list[AudioPedalDetector] = []

    def make(**settings) -> AudioPedalDetector:
        made.append(AudioPedalDetector(**settings))
        return made[-1]

    yield make
    if FakeStream.gate is not None:
        FakeStream.gate.set()
    for detector in made:
        detector.close()
    assert pedal_threads() == []


def pedal_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "pmidi-pedal"]


def dated(run) -> list[tuple[str, int]]:
    """(kind, block the change is dated to), as the page would be told."""
    return [(kind, b - ago) for b, kind, ago in run.events]


# Pedal down from 1.0 s to 2.5 s and from 2.6 s to 4.0 s; all on frame centres.
SPANS = [(16000, 40000), (41600, 64000)]
AUDIO = tone(5.0, SPANS)
TRUE = [("on", 16000 // BLOCK), ("off", 40000 // BLOCK), ("on", 41600 // BLOCK), ("off", 64000 // BLOCK)]


# --------------------------------------------------------------------------
# construction


def test_missing_weights_raise_file_not_found_naming_the_fetch_script(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"scripts/fetch_pedal_model\.sh"):
        AudioPedalDetector(tmp_path / "absent.pth")
    # ... which app.py takes to mean "run without a pedal".
    assert make_pedal_factory(fake=False, model_path=tmp_path / "absent.pth") is None


def test_weights_with_the_wrong_checksum_are_not_loaded(tmp_path):
    path = tmp_path / "tampered.pth"
    path.write_bytes(b"not the checkpoint")
    with pytest.raises(PedalModelError, match="SHA-256"):
        AudioPedalDetector(path)


def test_unknown_setting_is_a_type_error(tmp_path, fake):
    with pytest.raises(TypeError):
        fake(hop=3)
    with pytest.raises(TypeError):  # also when the weights are missing
        AudioPedalDetector(tmp_path / "absent.pth", lookahead=0.1)


@pytest.mark.parametrize(
    "settings",
    [
        {"hop_blocks": 0},
        {"hop_blocks": 2.5},
        {"lookahead_seconds": -0.1},
        {"lookahead_seconds": 6.0},
        {"window_seconds": 0.5},
        {"on_threshold": 0.3, "off_threshold": 0.5},
        {"on_threshold": 1.5},
        {"min_up_seconds": -1},
        {"silence_threshold": None},
        {"input_gain": -1},
        {"level_target": -0.1},
        {"level_floor": -0.1},
    ],
)
def test_nonsense_settings_are_rejected(fake, settings):
    with pytest.raises(ValueError):
        fake(**settings)
    # app.py reports a TypeError from the constructor as a bad --set, and
    # anything else as a crash: these are both.
    with pytest.raises(TypeError):
        fake(**settings)


def test_constructing_and_closing_starts_no_thread(fake):
    detector = fake()
    assert detector.name == "kong_pedal"
    assert pedal_threads() == []
    detector.close()
    detector.close()  # harmless twice
    assert pedal_threads() == []


def test_wrong_block_size_is_rejected(fake):
    with pytest.raises(ValueError):
        fake(synchronous=True).feed(np.zeros(BLOCK + 1, dtype=np.float32))


# --------------------------------------------------------------------------
# dating of changes


@pytest.mark.parametrize("hop_blocks", [1, 2, 5, 10])
@pytest.mark.parametrize("lookahead_seconds", [0.0, 0.1, 0.3])
def test_changes_are_dated_to_the_block_they_happened_in(fake, hop_blocks, lookahead_seconds):
    detector = fake(synchronous=True, hop_blocks=hop_blocks, lookahead_seconds=lookahead_seconds)
    run = run_pedal(detector, AUDIO)
    assert run.violations == []
    assert dated(run) == TRUE

    # Reported no sooner than the network could know (its analysis window
    # and the lookahead), and no later than one hop and one frame after that.
    soonest = N_FFT // 2 + round(lookahead_seconds * 100) * HOP
    changes = [s for span in SPANS for s in span]
    for (b, _, _), sample in zip(run.events, changes):
        waited = (b + 1) * BLOCK - sample
        assert soonest <= waited < soonest + HOP + hop_blocks * BLOCK


def test_events_alternate_starting_with_on_whatever_the_audio(fake):
    rng = np.random.default_rng(1)
    edges = np.sort(rng.choice(np.arange(1, 1000), size=120, replace=False)) * HOP
    spans = list(zip(edges[::2], edges[1::2]))
    detector = fake(synchronous=True, hop_blocks=3, lookahead_seconds=0.05)
    run = run_pedal(detector, tone(10.5, spans))
    assert run.violations == []
    kinds = [kind for _, kind, _ in run.events]
    assert kinds[:2] == ["on", "off"]
    assert kinds == ["on", "off"] * (len(kinds) // 2)
    assert len(kinds) > 40  # (some presses are shorter than the minimum durations)


def test_minimum_durations_delay_a_change_rather_than_drop_it(fake):
    # Up for 10 ms inside a long press: with min_up_seconds=0.1 the pedal is
    # reported up for 100 ms.
    detector = fake(synchronous=True, min_up_seconds=0.1, min_down_seconds=0.0)
    run = run_pedal(detector, tone(3.0, [(16000, 24000), (24160, 40000)]))
    assert dated(run) == [
        ("on", 16000 // BLOCK),
        ("off", 24000 // BLOCK),
        ("on", (24000 + 1600) // BLOCK),
        ("off", 40000 // BLOCK),
    ]


def test_input_gain_is_applied_and_clipped(fake):
    quiet = AUDIO * 0.5  # "down" is now 0.45: below what the stand-in takes for down
    assert dated(run_pedal(fake(synchronous=True), quiet)) == []
    assert dated(run_pedal(fake(synchronous=True, input_gain=2.0), quiet)) == TRUE
    assert run_pedal(fake(synchronous=True, input_gain=1000.0), quiet).violations == []


# --------------------------------------------------------------------------
# input level


def test_quiet_playing_is_turned_up_and_loud_playing_down(fake):
    quiet = fake(synchronous=True)
    run_pedal(quiet, AUDIO * 0.02)
    # A tone of amplitude 0.9 * 0.02 has an RMS level of 0.013: 18 dB below 0.1.
    assert FakeStream.gains[0] == 0.0 or FakeStream.gains[0] > 10  # (nothing heard yet, or the first block)
    assert 17.5 < FakeStream.gains[-1] < 19.5
    assert quiet.stats["gain_db"] == FakeStream.gains[-1]

    FakeStream.gains.clear()
    run_pedal(fake(synchronous=True), np.clip(AUDIO * 1.1, -1, 1))
    assert -17 < FakeStream.gains[-1] < -15

    FakeStream.gains.clear()
    run_pedal(fake(synchronous=True, level_target=0.03), AUDIO * 0.02)
    assert 7 < FakeStream.gains[-1] < 9


def test_levelling_can_be_switched_off(fake):
    for off in (0, None):
        FakeStream.gains.clear()
        run_pedal(fake(synchronous=True, level_target=off), AUDIO * 0.02)
        assert set(FakeStream.gains) == {0.0}


def test_level_is_held_through_silence_and_limited(fake):
    # Two seconds of playing, then nothing for half a minute.
    audio = tone(32.0, down_spans=[(0, 32000)], silent_spans=[(32000, 32 * SAMPLE_RATE)])
    detector = fake(synchronous=True)
    run_pedal(detector, audio)
    after_playing = FakeStream.gains[2 * SAMPLE_RATE // (detector.hop_blocks * BLOCK) + 1]
    assert FakeStream.gains[-1] == after_playing
    # However faint the playing, the gain stops at 30 dB.
    FakeStream.gains.clear()
    run_pedal(fake(synchronous=True, level_floor=0), AUDIO * 0.0001)
    assert FakeStream.gains[-1] == 30.0


def test_level_follower_rises_fast_and_falls_slowly():
    follower = LevelFollower(quiet=0.01)
    assert follower.rms is None and follower.gain_db(0.1) == 0.0
    loud = blocks_of(tone(3.0) * 4)  # amplitude 0.8
    soft = blocks_of(tone(3.0) * 0.4)  # amplitude 0.08
    for block in soft:
        follower.update(block)
    assert follower.rms == pytest.approx(0.08 / np.sqrt(2), rel=0.02)
    for block in loud:  # three seconds: three time constants up
        follower.update(block)
    assert follower.rms > 0.9 * 0.8 / np.sqrt(2)
    for block in soft:  # three seconds are nothing on the way down
        follower.update(block)
    assert follower.rms > 0.9 * 0.8 / np.sqrt(2)
    before = follower.rms
    follower.update(np.zeros(BLOCK, dtype=np.float32))  # quiet: ignored
    assert follower.rms == before


# --------------------------------------------------------------------------
# silence


def test_silence_gives_no_events(fake):
    FakeStream.always_down = True  # a network that says "down" no matter what
    detector = fake(synchronous=True)
    assert run_pedal(detector, np.zeros(10 * SAMPLE_RATE, dtype=np.float32)).events == []
    # Faint noise, below the threshold, is silence too.
    hiss = np.random.default_rng(0).normal(0, 0.0005, 10 * SAMPLE_RATE).astype(np.float32)
    detector.reset()
    assert run_pedal(detector, hiss).events == []


def test_room_noise_does_not_enable_pedal_or_increase_gain(fake):
    FakeStream.always_down = True
    # Well above the amplitude gate, even on the bursts of colored noise.
    for name, signal in sounds(8.0).items():
        detector = fake(synchronous=True)
        noise = (0.005 * signal).astype(np.float32)
        run = run_pedal(detector, noise)
        assert run.events == [], name
        assert detector.stats["gain_db"] == 0.0, name
        # A quiet note played over the same background still wakes it.
        music = tone(2.0) * 0.05 + noise[: 2 * SAMPLE_RATE]
        assert run_pedal(detector, music).changes("on").size == 1, name


def test_default_pedal_reporting_budget(fake):
    run = run_pedal(fake(synchronous=True), AUDIO)
    assert dated(run) == TRUE
    # Block start as sent to the page, through the end of the deciding
    # block. The worker and its handoff to the next feed cost extra.
    assert all((ago + 1) * BLOCK / SAMPLE_RATE <= 0.32 for _, _, ago in run.events)


def test_worker_gap_does_not_carry_pitched_evidence_into_room_noise(fake):
    FakeStream.always_down = True
    detector = fake(synchronous=True)
    assert detector._absorb(0, blocks_of(tone(1.0))) == [("on", 0)]
    assert detector.stats["gain_db"] != 0.0
    # The worker resumes at a grid boundary after it has dropped a backlog.
    noise = 0.005 * sounds(1.0)["hum, 50 Hz"]
    assert detector._absorb(100, blocks_of(noise.astype(np.float32))) == [("off", 100)]
    assert detector.stats["gain_db"] == 0.0


def test_pedal_comes_up_when_the_sound_has_gone_and_stays_up_until_it_returns(fake):
    FakeStream.always_down = True
    # Sound for 2 s, nothing for 6 s, sound again.
    audio = tone(10.0, silent_spans=[(32000, 128000)])
    detector = fake(synchronous=True, silence_seconds=3.0)
    run = run_pedal(detector, audio)
    assert run.violations == []
    kinds = [kind for kind, _ in dated(run)]
    assert kinds == ["on", "off", "on"]
    _, off, on_again = (block * BLOCK / SAMPLE_RATE for _, block in dated(run))
    # Up 3 s after the last sound (give or take the 128 ms analysis window),
    # down again as soon as sound is back.
    assert 4.9 <= off <= 5.2
    assert 7.9 <= on_again <= 8.1

    # With the gate off, a network that says "down" is believed throughout.
    detector = fake(synchronous=True, silence_threshold=0)
    assert [kind for kind, _ in dated(run_pedal(detector, audio))] == ["on"]


def test_quiet_is_judged_after_levelling(fake):
    FakeStream.always_down = True
    # A faint recording: 2 s at an amplitude of 0.02, then 8 s at 0.002,
    # which is under the silence threshold as it stands, and well over it
    # once the level of the opening has been brought up to the target.
    audio = tone(10.0) * 0.1
    audio[2 * SAMPLE_RATE :] *= 0.1
    assert [kind for kind, _ in dated(run_pedal(fake(synchronous=True), audio))] == ["on"]
    # Without levelling the rest is silence.
    unlevelled = run_pedal(fake(synchronous=True, level_target=0), audio)
    assert [kind for kind, _ in dated(unlevelled)] == ["on", "off"]
    # Fainter than `level_floor` altogether, it is not taken for playing at all.
    assert run_pedal(fake(synchronous=True), audio * 0.1).events == []


# --------------------------------------------------------------------------
# the worker thread


def test_threaded_dates_changes_exactly_as_synchronous_does(fake):
    detector = fake()
    run = run_pedal(detector, AUDIO, wait=True)
    assert run.violations == []
    assert dated(run) == TRUE
    assert len(pedal_threads()) == 1


def test_dating_does_not_depend_on_how_the_worker_keeps_up(fake):
    # Blocks arrive in bursts of up to 60 while the network is busy, so each
    # run of the worker covers a different amount of audio.
    rng = np.random.default_rng(7)
    detector = fake(hop_blocks=3, window_seconds=5)  # 60 blocks fit in half the window
    events = []
    blocks = blocks_of(AUDIO) + [np.zeros(BLOCK, dtype=np.float32)]
    b = 0
    while b < len(blocks) - 1:
        FakeStream.gate = threading.Event()
        for _ in range(int(rng.integers(1, 60))):
            if b == len(blocks) - 1:
                break
            events += [(event.kind, b - event.blocks_ago) for event in detector.feed(blocks[b])]
            b += 1
        FakeStream.gate.set()
        assert detector.wait_until_idle(10)
    events += [(event.kind, b - event.blocks_ago) for event in detector.feed(blocks[b])]
    assert events == TRUE
    assert detector.stats["dropped_blocks"] == 0
    assert detector.stats["most_blocks_in_a_run"] > 3


def test_feed_does_not_wait_for_the_network(fake):
    FakeStream.gate = threading.Event()  # the network hangs until this is set
    detector = fake(hop_blocks=5)
    blocks = blocks_of(AUDIO)
    started = time.perf_counter()
    for block in blocks[:100]:
        assert detector.feed(block) == []
    assert time.perf_counter() - started < 2.0  # 100 feeds; one stuck run would be 30 s
    assert FakeStream.entered.wait(5)
    FakeStream.gate.set()
    assert detector.wait_until_idle(10)


@pytest.mark.parametrize("hop_blocks", [5, 3, 1])
def test_a_stalled_worker_does_not_let_audio_pile_up(fake, hop_blocks):
    FakeStream.gate = threading.Event()
    detector = fake(hop_blocks=hop_blocks, window_seconds=10)  # at most 155 blocks (5 s) may wait
    # Pedal down from block 100 on.
    blocks = blocks_of(tone(30.0, [(100 * BLOCK, 30 * SAMPLE_RATE)]))
    for block in blocks[:hop_blocks]:
        detector.feed(block)
    assert FakeStream.entered.wait(5)  # the worker has taken those and is stuck
    for block in blocks[hop_blocks:600]:
        assert detector.feed(block) == []
        assert len(detector._pending) <= 155
    dropped = detector.stats["dropped_blocks"]
    assert dropped >= 600 - hop_blocks - 155
    # The audio that is left begins on a frame centre, as every fifth block
    # does, wherever the worker had got to.
    resumed = hop_blocks + dropped
    assert resumed % 5 == 0

    FakeStream.gate.set()
    events = []
    for b in range(600, len(blocks)):
        assert detector.wait_until_idle(10)
        events += [(event.kind, b - event.blocks_ago) for event in detector.feed(blocks[b])]
    # The press happened in audio that was thrown away. It is noticed where
    # the network picked the stream up again, and dated there.
    assert events == [("on", resumed)]


def test_reset_starts_afresh_and_leaves_no_thread(fake):
    detector = fake()
    first = dated(run_pedal(detector, AUDIO[: 3 * SAMPLE_RATE], wait=True))
    assert first == TRUE[:3]  # left down
    assert len(pedal_threads()) == 1

    detector.reset()
    assert pedal_threads() == []
    # Block numbers start again from 0 and the pedal is up again.
    assert dated(run_pedal(detector, AUDIO, wait=True)) == TRUE


def test_reset_discards_what_the_worker_has_not_reported(fake):
    detector = fake()
    for block in blocks_of(AUDIO[: 2 * SAMPLE_RATE]):
        detector.feed(block)
    detector.wait_until_idle(10)  # an "on" is waiting to be collected
    detector.reset()
    assert run_pedal(detector, tone(2.0), wait=True).events == []


def test_close_stops_the_thread_and_nothing_is_reported_afterwards(fake):
    detector = fake()
    for block in blocks_of(AUDIO[: 2 * SAMPLE_RATE]):
        detector.feed(block)
    assert len(pedal_threads()) == 1
    detector.close()
    assert pedal_threads() == []
    assert detector.feed(np.zeros(BLOCK, dtype=np.float32)) == []
    assert pedal_threads() == []


def test_a_failing_network_switches_detection_off_quietly(fake, monkeypatch, caplog):
    def broken(self, audio, gain_db=0.0):
        raise RuntimeError("boom")

    monkeypatch.setattr(FakeStream, "absorb", broken)
    detector = fake()
    assert not detector.failed
    for block in blocks_of(AUDIO):
        assert detector.feed(block) == []  # and never raises into the note path
    detector._thread.join(10)
    assert detector.failed
    assert "pedal detection failed" in caplog.text
    waiting = len(detector._pending)
    for block in blocks_of(AUDIO):
        assert detector.feed(block) == []
    assert len(detector._pending) == waiting  # nothing piles up either
    detector.reset()
    assert not detector.failed


# --------------------------------------------------------------------------
# PedalTracker


def states(tracker: PedalTracker, probabilities, sounding=None) -> list[str | None]:
    sounding = [True] * len(probabilities) if sounding is None else sounding
    return [tracker.update(p, s) for p, s in zip(probabilities, sounding)]


def test_tracker_has_two_thresholds():
    tracker = PedalTracker(on_threshold=0.6, off_threshold=0.4)
    #                         not yet  down  stays  stays  up    not again  down
    assert states(tracker, [0.5, 0.6, 0.5, 0.41, 0.39, 0.5, 0.7]) == [
        None, "on", None, None, "off", None, "on",
    ]  # fmt: skip


def test_tracker_minimum_durations():
    tracker = PedalTracker(on_threshold=0.5, off_threshold=0.5, min_down_frames=3, min_up_frames=2)
    assert states(tracker, [1, 0, 0, 0, 1, 1, 0]) == ["on", None, None, "off", None, "on", None]
    # A dip that is over before the minimum has passed leaves no trace.
    tracker.reset()
    assert states(tracker, [1, 0, 1, 1, 1]) == ["on", None, None, None, None]


def test_tracker_goes_up_at_once_when_nothing_sounds():
    tracker = PedalTracker(min_down_frames=50)
    assert states(tracker, [1, 1, 1, 1], [True, False, False, True]) == ["on", "off", None, "on"]


def test_tracker_alternates_on_random_input():
    rng = np.random.default_rng(3)
    tracker = PedalTracker(min_down_frames=2, min_up_frames=1)
    out = states(tracker, rng.random(5000), rng.random(5000) > 0.1)
    changes = [kind for kind in out if kind]
    assert changes == (["on", "off"] * len(changes))[: len(changes)]
    assert len(changes) > 100


def test_tracker_rejects_thresholds_the_wrong_way_round():
    with pytest.raises(ValueError):
        PedalTracker(on_threshold=0.4, off_threshold=0.6)
