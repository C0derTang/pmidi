"""The real model on rendered piano audio with known notes.

Needs the weights and the fixtures (see conftest.py); skips without them.

Stated tolerances, all relative to the true key-down / key-up times and
measured at the end of the block whose `feed` returned the event:

* note-on:  between 100 and 250 ms after the key goes down. The model itself
            needs about 150 ms (it looks three 32 ms frames ahead).
* note-off: between 200 ms before and 600 ms after the key comes up.
* nothing is left on when the audio ends, and the Detector contract holds.

Known exceptions are asserted explicitly below rather than hidden.
"""

import threading

import numpy as np
import pytest

from pmidi_server.online_amt_detector import ModelError, OnlineAmtDetector, load_model
from pmidi_server.protocol import BLOCK
from tools.harness import Score, Transcript, blocks_of, run_detector, score

ON_DELAY = (0.10, 0.25)
OFF_ERROR = (-0.20, 0.60)

# fixture -> how many of its notes must be found. No extra notes are allowed
# in any of these.
CORE = {
    "single_low": (5, 5),
    "single_mid": (6, 6),
    "single_high": (5, 5),
    "chord": (7, 8),  # F4 inside the second chord is not heard
    "overlap": (6, 6),
    "repeat": (7, 7),
    "restrike": (5, 5),
    "after_silence": (3, 3),
    "piano_e2e": (12, 12),
}

_cache: dict[str, tuple[Transcript, Score, dict]] = {}


@pytest.fixture
def transcribe(model_path, piano):
    """transcribe(name) -> (transcript, score, off_reasons), default settings."""

    def run(name: str):
        if name not in _cache:
            audio, truth = piano(name)
            detector = OnlineAmtDetector(model_path)
            transcript = run_detector(detector, audio)
            _cache[name] = (transcript, score(truth, transcript.notes), detector.off_reasons)
        return _cache[name]

    return run


@pytest.mark.parametrize("name", CORE)
def test_right_notes_on_and_off(name, transcribe):
    transcript, result, _ = transcribe(name)
    want, total = CORE[name]

    assert transcript.violations == []
    assert transcript.left_on == []
    assert len(result.matched) + len(result.missed) == total
    assert len(result.matched) >= want, f"missed {result.missed}"
    assert result.extra == [], "notes that were never played"

    for truth, found in result.matched:
        delay = found.on_time - truth.onset
        assert ON_DELAY[0] <= delay <= ON_DELAY[1], f"{truth}: on after {delay * 1000:.0f} ms"

    errors = {t: d.off_time - t.offset for t, d in result.matched}
    outside = {t: e for t, e in errors.items() if not OFF_ERROR[0] <= e <= OFF_ERROR[1]}
    if name == "overlap":
        # G4 is held on by the G3 played after it: G3's overtones cover every
        # partial of G4, the model never ends G4, and release by energy cannot
        # tell. It ends when G3 does.
        assert [t.midi for t in outside] in ([], [67])
        assert all(e < 2.0 for e in outside.values())
    else:
        assert outside == {}, "note-off outside tolerance"


def test_accuracy_over_core_fixtures(transcribe):
    total = Score()
    for name in CORE:
        total.merge(transcribe(name)[1])
    # Measured: 56 of 57 notes, no extras; note-off median about +0.3 s.
    assert total.precision >= 0.97
    assert total.recall >= 0.97
    assert 0.12 <= float(np.median(total.onset_delays)) <= 0.19
    assert float(np.median(total.offset_errors)) <= 0.40


def test_hiss_alone_gives_no_notes(transcribe):
    transcript, _, _ = transcribe("silence")
    assert transcript.events == []


@pytest.mark.parametrize("gain", [0.04, 0.08, 3.0])
def test_quiet_attack_wakes_from_hiss_without_a_startup_ghost(model_path, piano, gain):
    # At 0.08 and below even the loudest strike is below the fixed sleep
    # threshold. Changing the hiss level can also fool the first model step.
    audio, truth = piano("after_silence")
    detector = OnlineAmtDetector(model_path)
    transcript = run_detector(detector, audio * gain)
    assert not transcript.violations and not transcript.left_on
    result = score(truth, transcript.notes)
    assert not result.extra and not result.missed


def test_previews_anticipate_strikes_without_changing_stream_state(model_path, piano):
    audio, _ = piano("piano_e2e")
    normal = OnlineAmtDetector(model_path, preview_min_prob=None)
    fast = OnlineAmtDetector(model_path, preview_min_prob=0.9)
    previews = []
    confirmed = []
    for b, block in enumerate(blocks_of(audio)):
        events = fast.feed(block)
        assert events == normal.feed(block)
        assert normal.preview_midis == []
        confirmed.extend((b, e.midi) for e in events if e.kind == "on")
        previews.extend((b + 1, midi) for midi in fast.preview_midis)
    assert previews and set(previews) <= set(confirmed)
    assert fast.off_reasons == normal.off_reasons


def test_preview_not_reused_after_reset_or_sleep(model_path, piano):
    audio, _ = piano("single_mid")
    detector = OnlineAmtDetector(model_path)
    for block in blocks_of(audio):
        detector.feed(block)
        if detector.preview_midis:
            break
    assert detector.preview_midis
    detector.reset()
    assert detector.preview_midis == []
    for _ in range(detector.silence_patience + 1):
        detector.feed(np.zeros(BLOCK, dtype=np.float32))
    assert detector.preview_midis == []


def test_long_held_note_is_on_while_audible_and_off_by_key_up(transcribe, piano):
    # Two keys held for 15 s while the strings die away. The notes are ended
    # (by energy or the silence gate) once they have faded into the hiss,
    # which is well before the keys come up.
    transcript, result, reasons = transcribe("long_decay")
    _, truth = piano("long_decay")
    assert transcript.violations == [] and transcript.left_on == []
    assert len(result.matched) == 2 and result.extra == []
    assert reasons.get("model", 0) == 0
    for note, found in result.matched:
        assert ON_DELAY[0] <= found.on_time - note.onset <= ON_DELAY[1]
        assert found.off_time - found.on_time >= 4.0, "bar ended while clearly audible"
        assert found.off_time <= note.offset + OFF_ERROR[1]


def test_every_key_once(transcribe):
    # The whole keyboard, one key at a time. The model does not hear the
    # lowest four keys or the highest five of this piano; everything between
    # is found.
    transcript, result, _ = transcribe("chromatic")
    assert transcript.violations == [] and transcript.left_on == []
    missed = sorted(n.midi for n in result.missed)
    assert all(m <= 24 or m >= 104 for m in missed), missed
    assert len(result.matched) >= 79
    assert len(result.extra) <= 5
    for truth, found in result.matched:
        assert ON_DELAY[0] <= found.on_time - truth.onset <= ON_DELAY[1]


@pytest.mark.parametrize("name", ["extreme_low", "extreme_high"])
def test_ends_of_the_keyboard_do_not_break_anything(name, transcribe):
    # Accuracy out here is poor (see test_every_key_once); what must still
    # hold is the contract.
    transcript, _, _ = transcribe(name)
    assert transcript.violations == []
    assert transcript.left_on == []


# --- the safety nets, one at a time ------------------------------------------


def test_stuck_note_timeout(model_path, piano):
    audio, truth = piano("long_decay")
    detector = OnlineAmtDetector(
        model_path, max_note_seconds=1.0, release_drop_db=None, silence_threshold=0.0
    )
    transcript = run_detector(detector, audio)
    assert transcript.left_on == []
    assert detector.off_reasons.get("timeout") == 2
    for note in transcript.notes:
        assert note.off_time - note.on_time == pytest.approx(1.0, abs=0.05)


def test_silence_gate_turns_notes_off(model_path, piano):
    # With release by energy off, the last note of this fixture is one the
    # model keeps sustaining after its sound has gone. The gate ends it.
    audio, _ = piano("after_silence")
    without = OnlineAmtDetector(model_path, release_drop_db=None, silence_threshold=0.0)
    assert run_detector(without, audio).left_on == [72]

    gated = OnlineAmtDetector(
        model_path, release_drop_db=None, silence_threshold=0.02, silence_patience=10
    )
    transcript = run_detector(gated, audio)
    assert transcript.left_on == []
    assert gated.off_reasons.get("silence", 0) >= 1
    assert sorted(n.midi for n in transcript.notes) == [57, 64, 72]


def test_min_note_blocks_delays_note_on(model_path, piano):
    audio, truth = piano("single_mid")
    base = score(truth, run_detector(OnlineAmtDetector(model_path), audio).notes)
    slow = score(truth, run_detector(OnlineAmtDetector(model_path, min_note_blocks=3), audio).notes)
    assert len(slow.matched) == len(base.matched) == 6
    for (_, a), (_, b) in zip(base.matched, slow.matched):
        assert b.on_time - a.on_time == pytest.approx(2 * BLOCK / 16000)


# --- stream handling -----------------------------------------------------------


def test_reset_forgets_everything(model_path, piano):
    audio, _ = piano("chord")
    detector = OnlineAmtDetector(model_path)
    first = run_detector(detector, audio).events
    # Stop mid-note, reset, and play it again from the top.
    for block in blocks_of(audio)[:40]:
        detector.feed(block)
    detector.reset()
    assert run_detector(detector, audio).events == first


def test_detectors_share_the_model_but_not_their_state(model_path, piano):
    a_audio, _ = piano("chord")
    b_audio, _ = piano("single_high")
    alone_a = run_detector(OnlineAmtDetector(model_path), a_audio).events
    alone_b = run_detector(OnlineAmtDetector(model_path), b_audio).events

    a, b = OnlineAmtDetector(model_path), OnlineAmtDetector(model_path)
    assert a._model is b._model is load_model(model_path)

    # Interleaved block by block on one thread ...
    events_a, events_b = [], []
    blocks_a, blocks_b = blocks_of(a_audio), blocks_of(b_audio)
    for i in range(max(len(blocks_a), len(blocks_b))):
        if i < len(blocks_a):
            events_a += [(i, e) for e in a.feed(blocks_a[i])]
        if i < len(blocks_b):
            events_b += [(i, e) for e in b.feed(blocks_b[i])]
    assert events_a == alone_a
    assert events_b == alone_b

    # ... and at the same time on two threads, with a third detector being
    # constructed over and over meanwhile.
    results: dict[str, list] = {}

    def work(label: str, audio: np.ndarray) -> None:
        results[label] = run_detector(OnlineAmtDetector(model_path), audio).events

    threads = [
        threading.Thread(target=work, args=("a", a_audio)),
        threading.Thread(target=work, args=("b", b_audio)),
        threading.Thread(target=lambda: [OnlineAmtDetector(model_path) for _ in range(50)]),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results["a"] == alone_a
    assert results["b"] == alone_b


def test_model_step_matches_online_amt(model_path, piano):
    """The detector runs the model itself to keep its probabilities; the
    states must be exactly what OnlineTranscriber.inference gives."""
    from pmidi_server.vendor.online_amt.transcribe import OnlineTranscriber

    audio, _ = piano("chord")
    detector = OnlineAmtDetector(model_path)
    reference = OnlineTranscriber(load_model(model_path), return_roll=True)
    reference.inten_threshold = detector.silence_threshold
    reference.patience = detector.silence_patience
    ran = 0
    for block in blocks_of(audio):
        strike = detector._step(block)
        reference.inference(block)
        mine = detector._transcriber
        assert (strike is None) == (reference.num_under_thr > reference.patience)
        assert np.array_equal(mine.prev_output, reference.prev_output)
        if strike is not None:
            ran += 1
            assert strike.shape == (88,)
            assert np.all((strike >= 0) & (strike <= 1 + 1e-6))
    assert ran > 0


def test_doubtful_strike_checks_can_be_switched_off(model_path, piano):
    audio, _ = piano("piano_e2e")
    on = OnlineAmtDetector(model_path)
    off = OnlineAmtDetector(model_path, restrike_min_prob=None, harmonic_min_prob=None)
    # Clean rendered piano has nothing for them to remove.
    assert run_detector(on, audio).events == run_detector(off, audio).events


def test_feed_rejects_wrong_block_size(model_path):
    detector = OnlineAmtDetector(model_path)
    with pytest.raises(ValueError):
        detector.feed(np.zeros(BLOCK + 1, dtype=np.float32))


def test_feed_survives_out_of_range_samples(model_path):
    detector = OnlineAmtDetector(model_path)
    block = np.full(BLOCK, 3.0, dtype=np.float32)
    block[::7] = np.nan
    block[::11] = -np.inf
    assert isinstance(detector.feed(block), list)


# --- the weights file ----------------------------------------------------------


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(ModelError, match="fetch_model.sh"):
        OnlineAmtDetector(tmp_path / "nope.pt")


def test_weights_with_the_wrong_hash_are_not_loaded(tmp_path):
    bogus = tmp_path / "model-180000.pt"
    bogus.write_bytes(b"not the model")
    with pytest.raises(ModelError, match="SHA-256"):
        OnlineAmtDetector(bogus)
