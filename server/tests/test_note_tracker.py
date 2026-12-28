"""NoteTracker: key states in, note events out. No model needed."""

import numpy as np
import pytest

from pmidi_server.online_amt_detector import (
    STATE_OFF,
    STATE_OFFSET,
    STATE_ONSET,
    STATE_REONSET,
    STATE_SUSTAIN,
    NoteTracker,
)
from pmidi_server.protocol import MIN_MIDI, NUM_KEYS, NoteEvent

OFF, OFFSET, SUSTAIN, ONSET, REONSET = (
    STATE_OFF,
    STATE_OFFSET,
    STATE_SUSTAIN,
    STATE_ONSET,
    STATE_REONSET,
)
C4 = 60
ON = NoteEvent("on", C4)
OFF_EVENT = NoteEvent("off", C4)


def frame(**keys: int) -> np.ndarray:
    """All keys off except e.g. frame(k60=ONSET)."""
    states = np.zeros(NUM_KEYS, dtype=np.int64)
    for name, state in keys.items():
        states[int(name[1:]) - MIN_MIDI] = state
    return states


def run(tracker: NoteTracker, c4_states: list[int], c4_levels: list[float] | None = None):
    """Feed a sequence of states (and levels in dB) for C4; return events per frame."""
    out = []
    for i, state in enumerate(c4_states):
        energy = None
        if c4_levels is not None:
            energy = np.full(NUM_KEYS, -60.0)
            energy[C4 - MIN_MIDI] = c4_levels[i]
        out.append(tracker.update(frame(k60=state), energy))
    return out


def test_onset_sustain_offset():
    events = run(NoteTracker(), [OFF, ONSET, SUSTAIN, SUSTAIN, OFFSET, OFF])
    assert events == [[], [ON], [], [], [OFF_EVENT], []]


def test_note_ends_when_state_goes_straight_to_off():
    events = run(NoteTracker(), [ONSET, SUSTAIN, OFF, OFF])
    assert events == [[ON], [], [OFF_EVENT], []]


def test_reonset_while_on_is_off_then_on_in_the_same_frame():
    events = run(NoteTracker(), [ONSET, SUSTAIN, REONSET, SUSTAIN, OFFSET])
    assert events == [[ON], [], [OFF_EVENT, ON], [], [OFF_EVENT]]


def test_second_onset_while_on_never_repeats_on():
    events = run(NoteTracker(), [ONSET, ONSET, SUSTAIN, ONSET, OFF])
    assert events == [[ON], [OFF_EVENT, ON], [], [OFF_EVENT, ON], [OFF_EVENT]]


def test_reonset_on_a_key_that_is_off_starts_a_note():
    events = run(NoteTracker(), [REONSET, SUSTAIN, OFFSET])
    assert events == [[ON], [], [OFF_EVENT]]


def test_sustain_or_offset_without_a_strike_is_ignored():
    events = run(NoteTracker(), [SUSTAIN, SUSTAIN, OFFSET, OFF])
    assert events == [[], [], [], []]


def test_keys_are_independent_and_reported_in_key_order():
    tracker = NoteTracker()
    assert tracker.update(frame(k64=ONSET, k60=ONSET, k67=ONSET)) == [
        NoteEvent("on", 60),
        NoteEvent("on", 64),
        NoteEvent("on", 67),
    ]
    assert tracker.update(frame(k64=SUSTAIN, k60=OFFSET, k67=REONSET)) == [
        NoteEvent("off", 60),
        NoteEvent("off", 67),
        NoteEvent("on", 67),
    ]
    assert tracker.notes_on == [64, 67]


def test_all_off_ends_every_note_and_they_stay_off_until_struck_again():
    tracker = NoteTracker()
    tracker.update(frame(k60=ONSET, k72=ONSET))
    assert tracker.all_off() == [NoteEvent("off", 60), NoteEvent("off", 72)]
    assert tracker.all_off() == []
    # The model may still say `sustain` for them when it wakes up.
    assert tracker.update(frame(k60=SUSTAIN, k72=SUSTAIN)) == []
    assert tracker.update(frame(k60=OFFSET, k72=ONSET)) == [NoteEvent("on", 72)]
    assert tracker.off_reasons["silence"] == 2


def test_stuck_note_times_out():
    tracker = NoteTracker(max_note_blocks=5)
    events = run(tracker, [ONSET] + [SUSTAIN] * 10)
    assert events[0] == [ON]
    assert events[1:5] == [[], [], [], []]
    assert events[5] == [OFF_EVENT]  # the sixth frame of the note
    assert all(e == [] for e in events[6:])  # and it does not come back
    assert tracker.off_reasons["timeout"] == 1


def test_min_note_blocks_delays_on_and_drops_short_notes():
    tracker = NoteTracker(min_note_blocks=3)
    # A blip the model drops after two frames is never reported ...
    assert run(tracker, [ONSET, SUSTAIN, OFFSET, OFF]) == [[], [], [], []]
    # ... a note that lasts is reported on its third frame.
    assert run(tracker, [ONSET, SUSTAIN, SUSTAIN, SUSTAIN, OFFSET]) == [[], [], [ON], [], [OFF_EVENT]]


def test_min_note_blocks_validation():
    with pytest.raises(ValueError):
        NoteTracker(min_note_blocks=0)


# --- energy ----------------------------------------------------------------

QUIET = -60.0
LOUD = 0.0


def test_release_by_energy_ends_a_note_the_model_keeps_sustaining():
    tracker = NoteTracker(release_drop_db=40.0, release_hold_blocks=3)
    states = [OFF] * 9 + [ONSET] + [SUSTAIN] * 12 + [OFFSET, OFF]
    # Quiet, attack shows 4 frames before the model reports it, rings for a
    # while, then the sound is gone although the model says sustain.
    levels = [QUIET] * 5 + [LOUD] * 9 + [-50.0] * 10
    events = run(tracker, states, levels)
    assert events[9] == [ON]
    faded_from = 14
    assert events[10 : faded_from + 2] == [[]] * (faded_from + 2 - 10)
    assert events[faded_from + 2] == [OFF_EVENT]  # third faded frame in a row
    # No second `off` when the model finally lets go.
    assert all(e == [] for e in events[faded_from + 3 :])
    assert tracker.off_reasons == {"energy": 1}


def test_release_by_energy_when_noise_floor_is_close():
    # The note is only 30 dB above the floor, so "40 dB below the attack"
    # never happens; "back at the level before the strike" does.
    states = [OFF] * 9 + [ONSET] + [SUSTAIN] * 14
    levels = [-30.0] * 5 + [LOUD] * 9 + [-28.0] * 10
    without_floor = NoteTracker(release_drop_db=40.0)
    assert sum(run(without_floor, states, levels), []) == [ON]
    with_floor = NoteTracker(release_drop_db=40.0, release_floor_db=6.0)
    assert sum(run(with_floor, states, levels), []) == [ON, OFF_EVENT]


def test_energy_never_ends_a_note_whose_attack_did_not_show():
    tracker = NoteTracker(release_drop_db=40.0, release_floor_db=6.0)
    states = [OFF] * 9 + [ONSET] + [SUSTAIN] * 14
    levels = [QUIET] * 24  # nothing at this pitch at all
    assert sum(run(tracker, states, levels), []) == [ON]


def test_keep_holds_a_note_the_model_drops_at_full_strength():
    tracker = NoteTracker(release_drop_db=40.0, release_hold_blocks=3, keep_db=6.0)
    # The model reports the strike, then ends the note two frames later ...
    states = [OFF] * 9 + [ONSET, SUSTAIN, OFFSET] + [OFF] * 14
    # ... while the sound carries on at full strength for ten more frames.
    levels = [QUIET] * 5 + [LOUD] * 15 + [-50.0] * 6
    events = run(tracker, states, levels)
    assert events[9] == [ON]
    assert events[10:22] == [[]] * 12  # kept through the model's offset
    assert events[22] == [OFF_EVENT]  # third faded frame
    assert tracker.off_reasons == {"energy": 1}


def test_keep_does_not_hold_a_note_that_really_ended():
    tracker = NoteTracker(release_drop_db=40.0, keep_db=6.0)
    states = [OFF] * 9 + [ONSET, SUSTAIN, OFFSET, OFF]
    levels = [QUIET] * 5 + [LOUD] * 4 + [-5.0, -12.0, -25.0, -40.0]
    events = run(tracker, states, levels)
    assert events[9] == [ON]
    assert events[11] == [OFF_EVENT]
    assert tracker.off_reasons == {"model": 1}


def test_louder_overlapping_pitch_cannot_hold_an_old_note_open():
    states = [OFF] * 9 + [ONSET] + [SUSTAIN] * 12 + [OFFSET]
    levels = [QUIET] * 9 + [LOUD] * 13
    for end_db, expected in [(LOUD, []), (LOUD + 12, [OFF_EVENT])]:
        tracker = NoteTracker(release_drop_db=40.0, keep_db=3.0)
        events = run(tracker, states, levels + [end_db])
        assert events[9] == [ON]
        assert events[-1] == expected


def test_keep_also_rescues_a_note_still_waiting_for_min_note_blocks():
    states = [OFF] * 9 + [ONSET, SUSTAIN, OFFSET] + [OFF] * 14
    levels = [QUIET] * 5 + [LOUD] * 15 + [-50.0] * 6
    dropped = NoteTracker(min_note_blocks=4, release_drop_db=40.0, keep_db=None)
    assert sum(run(dropped, states, levels), []) == []
    kept = NoteTracker(min_note_blocks=4, release_drop_db=40.0, keep_db=6.0)
    events = run(kept, states, levels)
    assert events[12] == [ON]  # fourth frame of the note
    assert sum(events, []) == [ON, OFF_EVENT]


def test_kept_note_ends_as_soon_as_one_partial_fades():
    # Two partials. The first dies with the note; the second is held up by
    # some other note. A note the model sustains waits for both; a kept note
    # does not.
    def levels(i: int) -> np.ndarray:
        energy = np.full((2, NUM_KEYS), QUIET)
        if 5 <= i:
            energy[1, C4 - MIN_MIDI] = LOUD
        if 5 <= i < 16:
            energy[0, C4 - MIN_MIDI] = LOUD
        return energy

    def events_for(states: list[int]) -> list[NoteEvent]:
        tracker = NoteTracker(release_drop_db=40.0, release_hold_blocks=3, keep_db=6.0)
        out = []
        for i, state in enumerate(states):
            out += tracker.update(frame(k60=state), levels(i))
        return out

    sustained = [OFF] * 9 + [ONSET] + [SUSTAIN] * 20
    assert events_for(sustained) == [ON]
    dropped = [OFF] * 9 + [ONSET, SUSTAIN, OFFSET] + [OFF] * 18
    assert events_for(dropped) == [ON, OFF_EVENT]


# --- doubtful strikes --------------------------------------------------------

C3, G3 = 48, 55  # an octave and a fifth below C4
F2 = 41  # a twelfth below C4


def probs(**keys: float) -> np.ndarray:
    """Strike probability 1 for every key except e.g. probs(k60=0.3)."""
    out = np.ones(NUM_KEYS)
    for name, p in keys.items():
        out[int(name[1:]) - MIN_MIDI] = p
    return out


def held_c4(tracker: NoteTracker, c4_level: float = LOUD) -> None:
    """Strike C4 out of quiet and let it ring at `c4_level`."""
    for i in range(14):
        energy = np.full(NUM_KEYS, QUIET)
        if i >= 5:
            energy[C4 - MIN_MIDI] = c4_level
        tracker.update(frame(k60=ONSET if i == 9 else SUSTAIN if i > 9 else OFF), energy)
    assert tracker.notes_on == [C4]


def ringing(c4_level: float = LOUD) -> np.ndarray:
    energy = np.full(NUM_KEYS, QUIET)
    energy[C4 - MIN_MIDI] = c4_level
    return energy


def restrike_tracker(**kw) -> NoteTracker:
    return NoteTracker(release_drop_db=40.0, restrike_min_prob=0.6, restrike_attack_db=15.0, **kw)


def test_doubtful_restrike_while_another_key_is_struck_is_ignored():
    tracker = restrike_tracker()
    held_c4(tracker)
    events = tracker.update(frame(k60=REONSET, k64=ONSET), ringing(), probs(k60=0.4))
    assert events == [NoteEvent("on", 64)]  # C4 goes on, not ended and restarted
    assert tracker.notes_on == [C4, 64]
    assert tracker.ignored == {"restrike": 1}
    assert tracker.off_reasons == {}
    # The note carries on as before and ends when the model ends it.
    assert tracker.update(frame(k60=SUSTAIN, k64=SUSTAIN), ringing(), probs()) == []
    assert tracker.update(frame(k60=OFFSET, k64=SUSTAIN), ringing(-60.0), probs()) == [OFF_EVENT]


def test_restrike_the_model_is_sure_of_is_kept():
    tracker = restrike_tracker()
    held_c4(tracker)
    events = tracker.update(frame(k60=REONSET, k64=ONSET), ringing(), probs(k60=0.9))
    assert events == [OFF_EVENT, ON, NoteEvent("on", 64)]
    assert tracker.ignored == {}


def test_restrike_on_its_own_is_kept_however_unsure():
    tracker = restrike_tracker()
    held_c4(tracker)
    events = tracker.update(frame(k60=REONSET), ringing(), probs(k60=0.1))
    assert events == [OFF_EVENT, ON]


def test_restrike_with_a_new_attack_is_kept_however_unsure():
    tracker = restrike_tracker()
    held_c4(tracker, c4_level=-30.0)
    # The key's pitch jumps 30 dB in the newest frame: a real new strike.
    events = tracker.update(frame(k60=REONSET, k64=ONSET), ringing(LOUD), probs(k60=0.1))
    assert events == [OFF_EVENT, ON, NoteEvent("on", 64)]


def test_restrike_check_needs_energy_and_probabilities():
    # Without energy there is no attack to measure: never ignored.
    tracker = NoteTracker(restrike_min_prob=0.6)
    tracker.update(frame(k60=ONSET))
    assert tracker.update(frame(k60=REONSET, k64=ONSET), None, probs(k60=0.1)) == [
        OFF_EVENT, ON, NoteEvent("on", 64)
    ]
    # Without probabilities nothing is ever ignored.
    tracker = restrike_tracker()
    held_c4(tracker)
    assert tracker.update(frame(k60=REONSET, k64=ONSET), ringing()) == [OFF_EVENT, ON, NoteEvent("on", 64)]
    # And None switches it off.
    tracker = NoteTracker(release_drop_db=40.0, restrike_min_prob=None)
    held_c4(tracker)
    assert tracker.update(frame(k60=REONSET, k64=ONSET), ringing(), probs(k60=0.1)) == [
        OFF_EVENT, ON, NoteEvent("on", 64)
    ]


def test_doubtful_octave_of_a_key_struck_with_it_is_ignored():
    tracker = NoteTracker(harmonic_min_prob=0.7)
    events = tracker.update(frame(k48=ONSET, k60=ONSET), None, probs(k60=0.5))
    assert events == [NoteEvent("on", C3)]
    assert tracker.ignored == {"harmonic": 1}
    # The model's sustain on C4 that follows starts nothing.
    assert tracker.update(frame(k48=SUSTAIN, k60=SUSTAIN), None, probs()) == []
    assert tracker.notes_on == [C3]


def test_doubtful_twelfth_of_a_key_struck_a_frame_before_is_ignored():
    tracker = NoteTracker(harmonic_min_prob=0.7)
    assert tracker.update(frame(k41=ONSET), None, probs()) == [NoteEvent("on", F2)]
    assert tracker.update(frame(k41=SUSTAIN, k60=ONSET), None, probs(k60=0.5)) == []
    # Two frames later it is no longer taken for F2's overtone.
    tracker = NoteTracker(harmonic_min_prob=0.7)
    tracker.update(frame(k41=ONSET), None, probs())
    tracker.update(frame(k41=SUSTAIN), None, probs())
    assert tracker.update(frame(k41=SUSTAIN, k60=ONSET), None, probs(k60=0.5)) == [ON]


def test_octave_the_model_is_sure_of_is_kept():
    tracker = NoteTracker(harmonic_min_prob=0.7)
    events = tracker.update(frame(k48=ONSET, k60=ONSET), None, probs(k60=0.9))
    assert events == [NoteEvent("on", C3), ON]


def test_doubtful_strike_not_above_a_struck_key_is_kept():
    tracker = NoteTracker(harmonic_min_prob=0.7)
    # A fifth above G3 is not one of its partials; and C4 is below C5.
    events = tracker.update(frame(k55=ONSET, k60=ONSET, k72=ONSET), None, probs(k60=0.3, k72=0.9))
    assert events == [NoteEvent("on", G3), ON, NoteEvent("on", 72)]


def test_harmonic_check_off():
    for tracker, p in (
        (NoteTracker(harmonic_min_prob=None), probs(k60=0.1)),
        (NoteTracker(harmonic_min_prob=0.7), None),
    ):
        assert tracker.update(frame(k48=ONSET, k60=ONSET), None, p) == [NoteEvent("on", C3), ON]


def test_contract_holds_for_arbitrary_input():
    rng = np.random.default_rng(0)
    for trial in range(20):
        tracker = NoteTracker(
            min_note_blocks=int(rng.integers(1, 4)),
            max_note_blocks=int(rng.integers(3, 40)),
            release_drop_db=[None, 40.0][trial % 2],
            release_floor_db=6.0,
            keep_db=[None, 6.0][(trial // 2) % 2],
            restrike_min_prob=[None, 0.6][(trial // 4) % 2],
            harmonic_min_prob=[None, 0.7][(trial // 8) % 2],
        )
        on: set[int] = set()

        def apply(events: list[NoteEvent]) -> None:
            for event in events:
                if event.kind == "on":
                    assert event.midi not in on, "on for a note that is already on"
                    on.add(event.midi)
                else:
                    assert event.midi in on, "off for a note that is not on"
                    on.remove(event.midi)

        for _ in range(400):
            if rng.random() < 0.02:
                apply(tracker.all_off())
                assert not on
                continue
            states = rng.choice(5, size=NUM_KEYS, p=[0.6, 0.05, 0.25, 0.07, 0.03])
            energy = rng.uniform(-80, 0, size=(3, NUM_KEYS))
            apply(tracker.update(states, energy, rng.uniform(0, 1, size=NUM_KEYS)))
            assert sorted(on) == tracker.notes_on
        apply(tracker.all_off())
        assert not on


def test_split_attack_after_brief_model_offset_keeps_one_continuous_note():
    # The attack settles 4 dB. Two blocks after onset the model calls an
    # offset, then gives a second, doubtful onset for the same attack.
    tracker = restrike_tracker(keep_db=3.0)
    for _ in range(6):
        tracker.update(frame(), ringing(QUIET))
    assert tracker.update(frame(k60=ONSET), ringing(), probs()) == [ON]
    assert tracker.update(frame(k60=SUSTAIN), ringing(-4), probs()) == []
    assert tracker.update(frame(k60=OFFSET), ringing(-4), probs()) == []
    assert tracker.update(frame(k60=ONSET), ringing(-4), probs(k60=0.49)) == []
    assert tracker.notes_on == [C4]
    # A real re-strike still produces a fresh event.
    assert tracker.update(frame(k60=REONSET), ringing(), probs()) == [OFF_EVENT, ON]


def test_rescue_expires_when_another_note_takes_over_or_all_partials_fade():
    tracker = NoteTracker(keep_db=3.0, release_drop_db=40.0)
    states = [ONSET, OFFSET] + [OFF] * 8
    settled = [LOUD] + [-5.0] * 6
    events = run(tracker, states, settled + [-18.0] * 3)
    assert events == [[ON]] + [[]] * 8 + [[OFF_EVENT]]
    tracker.reset()
    events = run(tracker, states, settled + [12.0] * 3)
    assert events == [[ON]] + [[]] * 6 + [[OFF_EVENT], [], []]


def test_early_decay_above_previous_ringing_is_not_a_release():
    tracker = NoteTracker(release_drop_db=40.0, release_floor_db=10.0)
    levels = [-30.0] * 5 + [LOUD] * 5 + [-23.0] * 6 + [-29.0] * 3
    events = run(tracker, [OFF] * 9 + [ONSET] + [SUSTAIN] * 9, levels)
    assert events[9:] == [[ON]] + [[]] * 8 + [[OFF_EVENT]]
