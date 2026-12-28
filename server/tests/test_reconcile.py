"""Reconciler: pure logic, with refined spans written by hand."""

from __future__ import annotations

import random

import pytest

from pmidi_server.protocol import NoteEvent
from pmidi_server.reconcile import OutEvent, Reconciler
from pmidi_server.refine import RefinedNote, RefinedSpan

ON = lambda m: NoteEvent("on", m)  # noqa: E731
OFF = lambda m: NoteEvent("off", m)  # noqa: E731


def R(**settings) -> Reconciler:
    """A Reconciler with round numbers, refined positions sent unshifted."""
    return Reconciler(**{"lag": 4, "onset_tolerance": 2, "shift": 0, "add_min_blocks": 1, **settings})


def span(start, end, notes=(), offsets=()):
    return RefinedSpan(start, end, tuple(RefinedNote(*n) for n in notes), tuple(offsets))


def run(rec: Reconciler, live: dict, spans: dict, blocks: int, finish=None) -> list[tuple[int, OutEvent]]:
    """Feed blocks 0..blocks-1; returns (block sent at, event)."""
    out = []
    for b in range(blocks):
        for event in rec.step(b, live.get(b, []), spans.get(b, [])):
            out.append((b, event))
    if finish is not None:
        for event in rec.finish(blocks - 1, finish):
            out.append((blocks - 1, event))
    return out


def check_invariants(sent: list[tuple[int, OutEvent]], ended: bool = True) -> None:
    on: dict[int, int] = {}  # midi -> seq of the "on" that is on
    passed: set[tuple[int, int]] = set()  # (midi, seq) of every on sent
    retracted: set[tuple[int, int]] = set()
    closed: set[tuple[int, int]] = set()
    for at, e in sent:
        assert e.block <= at, f"{e} is dated after block {at}, when it was sent"
        assert e.block >= 0
        if e.kind == "on":
            assert e.midi not in on, f"on for a key already on: {e}"
            assert (e.midi, e.block) not in passed or (e.midi, e.block) in retracted, f"seq reused: {e}"
            on[e.midi] = e.block
            passed.add((e.midi, e.block))
            retracted.discard((e.midi, e.block))  # sent again after its retract: a new note
        elif e.kind == "off":
            assert e.midi in on, f"off for a key that is off: {e}"
            assert e.block >= on[e.midi], f"off before its on: {e}"
            closed.add((e.midi, on.pop(e.midi)))
        else:
            key = (e.midi, e.block)
            assert key in passed and key not in retracted, f"bad retract: {e}"
            retracted.add(key)
            if on.get(e.midi) == e.block:
                del on[e.midi]
    if ended:
        assert on == {}, f"left on: {on}"


def kinds(sent):
    return [(e.kind, e.midi, e.block) for _, e in sent]


def test_live_events_pass_straight_through_at_once():
    rec = R()
    live = {10: [ON(60)], 20: [OFF(60)], 25: [ON(62), ON(64)], 30: [OFF(62), OFF(64)]}
    sent = run(rec, live, {}, 40)
    assert [(at, e) for at, e in sent] == [
        (10, OutEvent("on", 60, 10)), (20, OutEvent("off", 60, 20)),
        (25, OutEvent("on", 62, 25)), (25, OutEvent("on", 64, 25)),
        (30, OutEvent("off", 62, 30)), (30, OutEvent("off", 64, 30)),
    ]


def test_confirmed_note_is_left_alone():
    rec = R()
    live = {10: [ON(60)], 20: [OFF(60)]}
    spans = {40: [span(0, 32, [(60, 7, 18)])]}
    sent = run(rec, live, spans, 60)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 20)]
    assert rec.stats["confirmed"] == 1
    check_invariants(sent)


def test_unconfirmed_note_still_on_is_retracted_and_its_off_swallowed():
    rec = R()
    live = {10: [ON(60)], 80: [OFF(60)]}
    spans = {40: [span(0, 32)]}
    sent = run(rec, live, spans, 100)
    assert sent == [(10, OutEvent("on", 60, 10)), (40, OutEvent("retract", 60, 10))]
    assert rec.stats["retracted"] == 1 and rec.stats["swallowed_off"] == 1
    check_invariants(sent)


def test_unconfirmed_note_already_ended_is_retracted():
    rec = R()
    live = {10: [ON(60)], 15: [OFF(60)]}
    spans = {40: [span(0, 32)]}
    sent = run(rec, live, spans, 50)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 15), ("retract", 60, 10)]
    check_invariants(sent)


def test_nothing_is_judged_before_its_span_is_decided():
    rec = R()
    # strike 6, tolerance 2: refined onsets up to 8 must be known
    live = {10: [ON(60)]}
    spans = {30: [span(0, 8)], 31: [span(8, 9)], 60: [span(9, 40)]}
    sent = run(rec, live, spans, 70)
    retracts = [at for at, e in sent if e.kind == "retract"]
    assert retracts == [31]


def test_nothing_is_judged_before_the_live_detector_could_have_reported_it():
    rec = R()
    # A refined note at 10 can be matched by a live note-on up to block
    # 10 + 2 + 4 = 16. The refiner is unusually quick here.
    spans = {11: [span(0, 11, [(60, 10, None)])], 30: [span(11, 30, offsets=[(60, 20)])]}
    live = {16: [ON(60)], 22: [OFF(60)]}
    sent = run(rec, live, spans, 40)
    assert kinds(sent) == [("on", 60, 16), ("off", 60, 22)]
    assert rec.stats["confirmed"] == 1


def test_missed_note_is_added_late_with_its_end():
    rec = R()
    spans = {40: [span(0, 32, [(67, 12, 20, 80)])]}
    sent = run(rec, {}, spans, 50)
    assert sent == [(40, OutEvent("on", 67, 12)), (40, OutEvent("off", 67, 20))]
    assert rec.stats["added"] == 1
    check_invariants(sent)


def test_added_note_whose_end_comes_later():
    rec = R()
    spans = {40: [span(0, 32, [(67, 12, None)])], 70: [span(32, 64, offsets=[(67, 50)])]}
    sent = run(rec, {}, spans, 80)
    assert sent == [(40, OutEvent("on", 67, 12)), (70, OutEvent("off", 67, 50))]
    check_invariants(sent)


def test_added_open_note_is_ended_by_a_new_live_strike():
    rec = R()
    spans = {40: [span(0, 32, [(67, 12, None)])], 90: [span(32, 80, [(67, 46, 60)], offsets=[(67, 45)])]}
    live = {50: [ON(67)], 60: [OFF(67)]}
    sent = run(rec, live, spans, 100)
    assert kinds(sent) == [("on", 67, 12), ("off", 67, 46), ("on", 67, 50), ("off", 67, 60)]
    check_invariants(sent)


def test_hanging_confirmed_note_is_ended_at_its_refined_offset():
    rec = R()
    live = {10: [ON(60)], 200: [OFF(60)]}
    spans = {40: [span(0, 32, [(60, 6, None)])], 80: [span(32, 64, offsets=[(60, 40)])]}
    sent = run(rec, live, spans, 220)
    assert sent == [(10, OutEvent("on", 60, 10)), (80, OutEvent("off", 60, 40))]
    assert rec.stats["ended"] == 1 and rec.stats["swallowed_off"] == 1
    check_invariants(sent)


def test_end_is_never_before_the_live_on():
    rec = R()
    live = {10: [ON(60)], 200: [OFF(60)]}
    spans = {40: [span(0, 32, [(60, 7, 8)])]}
    sent = run(rec, live, spans, 220)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 11)]


def test_notes_the_live_detector_ended_early_are_not_extended():
    rec = R()
    live = {10: [ON(60)], 14: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 40)])]}
    sent = run(rec, live, spans, 70)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 14)]


def test_each_behaviour_can_be_switched_off():
    live = {10: [ON(60)], 30: [OFF(60)], 12: [ON(62)], 200: [OFF(62)]}
    spans = {60: [span(0, 50, [(62, 8, 20), (64, 30, 40)])]}
    passthrough = [("on", 60, 10), ("on", 62, 12), ("off", 60, 30), ("off", 62, 200)]
    rec = R(retract=False, add=False, end=False)
    assert kinds(run(rec, live, spans, 210)) == passthrough
    assert rec.stats["unconfirmed"] == 1 and rec.stats["not_added"] == 1

    full = kinds(run(R(), live, spans, 210))
    assert full == [("on", 60, 10), ("on", 62, 12), ("off", 60, 30),
                    ("retract", 60, 10), ("off", 62, 20), ("on", 64, 30), ("off", 64, 40)]
    only_retract = kinds(run(R(add=False, end=False), live, spans, 210))
    assert only_retract == passthrough[:3] + [("retract", 60, 10), ("off", 62, 200)]


def test_restrike_matching_one_refined_note_retracts_the_second():
    rec = R()
    # Live: a strike at 6 and a phantom re-strike at 16. Refined: one note.
    live = {10: [ON(60)], 20: [OFF(60), ON(60)], 30: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 28)])]}
    sent = run(rec, live, spans, 70)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 20), ("on", 60, 20), ("off", 60, 30),
                           ("retract", 60, 20)]
    check_invariants(sent)


def test_two_refined_notes_confirm_a_quick_restrike():
    rec = R()
    live = {10: [ON(60)], 14: [OFF(60), ON(60)], 30: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 10), (60, 10, 26)])]}
    sent = run(rec, live, spans, 70)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 14), ("on", 60, 14), ("off", 60, 30)]
    assert rec.stats["confirmed"] == 2


def test_restrike_the_live_detector_missed_is_added_after_the_first_is_ended():
    rec = R()
    # One long live note; the refiner hears it struck again at 20.
    live = {10: [ON(60)], 200: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 20), (60, 20, 40)])]}
    sent = run(rec, live, spans, 210)
    assert sent == [
        (10, OutEvent("on", 60, 10)),
        (60, OutEvent("off", 60, 20)),
        (60, OutEvent("on", 60, 20)),
        (60, OutEvent("off", 60, 40)),
    ]
    check_invariants(sent)


def test_add_waits_while_its_key_is_on_and_keeps_clear_of_its_bars():
    # end=False: the live note hangs on, so the add waits, then is trimmed
    # to start after the live bar.
    rec = R(end=False, split=False)
    live = {10: [ON(60)], 70: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 20), (60, 30, None)])], 100: [span(50, 90, offsets=[(60, 80)])]}
    sent = run(rec, live, spans, 110)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 70), ("on", 60, 70), ("off", 60, 80)]
    check_invariants(sent)
    # ... and is left out when nothing of it is left.
    rec = R(end=False, split=False)
    spans = {60: [span(0, 50, [(60, 6, 20), (60, 30, 40)])]}
    sent = run(rec, live, spans, 110)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 70)]
    assert rec.stats["dropped_add"] == 1


def test_restrike_inside_an_ended_bar_splits_it():
    # The live note ran 10..70 (end=False keeps it); the refiner heard the
    # key struck again at 30. The live bar is taken back and drawn again
    # ending at 30, then the re-strike is added from 30.
    rec = R(end=False)
    live = {10: [ON(60)], 70: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 20), (60, 30, None)])], 100: [span(50, 90, offsets=[(60, 80)])]}
    sent = run(rec, live, spans, 110)
    assert sent == [
        (10, OutEvent("on", 60, 10)),
        (70, OutEvent("off", 60, 70)),
        (70, OutEvent("retract", 60, 10)),
        (70, OutEvent("on", 60, 10)),
        (70, OutEvent("off", 60, 30)),
        (70, OutEvent("on", 60, 30)),
        (100, OutEvent("off", 60, 80)),
    ]
    assert rec.stats["split"] == 1
    check_invariants(sent)


def test_restrike_after_the_live_note_ended_splits_it():
    # With `end`, but the live detector ended the note itself (at 40),
    # before the refiner had decided the re-strike at 25.
    rec = R()
    live = {10: [ON(60)], 40: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 25), (60, 25, 36)])]}
    sent = run(rec, live, spans, 70)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 40), ("retract", 60, 10), ("on", 60, 10),
                           ("off", 60, 25), ("on", 60, 25), ("off", 60, 36)]
    check_invariants(sent)


def test_add_before_a_live_bar_is_trimmed_to_end_where_it_begins():
    rec = R()
    # The refiner hears 64 from 20 to 40; live, 64 was heard (late) from 34.
    live = {34: [ON(64)], 44: [OFF(64)]}
    spans = {80: [span(0, 64, [(64, 20, 40), (64, 30, 40)])]}
    sent = run(rec, live, spans, 90)
    assert kinds(sent) == [("on", 64, 34), ("off", 64, 44), ("on", 64, 20), ("off", 64, 34)]
    check_invariants(sent)


def test_min_velocity_min_length_and_max_delay():
    spans = {40: [span(0, 32, [(60, 5, 20, 10), (62, 5, 6, 90), (64, 5, 20, 90)])]}
    rec = R(add_min_velocity=20, add_min_blocks=2)
    assert kinds(run(rec, {}, spans, 50)) == [("on", 64, 5), ("off", 64, 20)]
    rec = R(add_max_delay=10)
    assert kinds(run(rec, {}, spans, 50)) == []
    assert rec.stats["dropped_add"] == 3


def test_shift_dates_refined_positions_later():
    rec = R(shift=4)
    live = {10: [ON(60)], 200: [OFF(60)]}
    spans = {60: [span(0, 50, [(60, 6, 30), (62, 12, 20)])]}
    assert kinds(run(rec, live, spans, 210)) == [
        ("on", 60, 10), ("off", 60, 34), ("on", 62, 16), ("off", 62, 24)]


def test_finish_judges_what_is_left():
    rec = R()
    live = {10: [ON(60)], 20: [OFF(60)], 46: [ON(62)], 48: [OFF(62)]}
    spans = {40: [span(0, 32, [(60, 6, 16)])]}
    sent = run(rec, live, spans, 50, finish=[span(32, 50, [(64, 45, 49)])])
    assert kinds(sent)[-3:] == [("retract", 62, 46), ("on", 64, 45), ("off", 64, 49)]
    check_invariants(sent)


def test_blocks_must_not_go_back():
    rec = Reconciler()
    rec.step(5)
    with pytest.raises(ValueError):
        rec.step(4)


@pytest.mark.parametrize("seed", range(40))
def test_random_streams_keep_the_invariants(seed):
    rng = random.Random(seed)
    keys = [60, 61, 62]
    n = 400
    lag = rng.choice([0, 3, 4.5])
    rec = Reconciler(
        lag=lag,
        onset_tolerance=rng.choice([0, 1, 2, 3]),
        shift=rng.choice([0, 4]),
        end=rng.random() < 0.7,
        add=rng.random() < 0.8,
        retract=rng.random() < 0.8,
        add_max_delay=rng.choice([None, 40]),
        split=rng.random() < 0.7,
    )
    # Live stream: valid per key, re-strikes (off and on in one block) included.
    live: dict[int, list[NoteEvent]] = {}
    on = set()
    for b in range(n - 30):
        events = []
        for m in keys:
            r = rng.random()
            if m in on and r < 0.08:
                events.append(OFF(m))
                on.discard(m)
                if rng.random() < 0.4:
                    events.append(ON(m))
                    on.add(m)
            elif m not in on and r < 0.05:
                events.append(ON(m))
                on.add(m)
        if events:
            live[b] = events
    live.setdefault(n - 30, []).extend(OFF(m) for m in sorted(on))
    # Refined notes: per key, non-overlapping, some ends in later spans.
    notes = []
    for m in keys:
        t = rng.randrange(0, 10)
        while t < n - 40:
            length = rng.randrange(1, 30)
            notes.append((m, t, t + length))
            t += length + rng.randrange(0, 20)
    # Spans in order, each reported no earlier than the one before.
    spans: dict[int, list[RefinedSpan]] = {}
    start = at = 0
    while start < n - 20:
        end = start + rng.randrange(1, 20)
        onsets = tuple(
            RefinedNote(m, a, z if z < end else None, rng.randrange(1, 127))
            for m, a, z in notes if start <= a < end
        )
        offsets = tuple((m, z) for m, a, z in notes if a < start and start <= z < end)
        at = max(at, min(n - 1, end + rng.randrange(0, 50)))
        spans.setdefault(at, []).append(RefinedSpan(start, end, onsets, offsets))
        start = end
    final = [RefinedSpan(start, n, (), tuple((m, z) for m, a, z in notes if a < start <= z))]
    sent = run(rec, live, spans, n, finish=final)
    check_invariants(sent)
    if not (rec.retract or rec.add or rec.end):
        assert sent == [(b, OutEvent(e.kind, e.midi, b)) for b in sorted(live) for e in live[b]]


def test_with_every_correction_off_the_live_stream_is_unchanged():
    for seed in range(10):
        rng = random.Random(seed)
        live = {}
        on = set()
        for b in range(300):
            m = rng.choice([60, 61])
            if rng.random() < 0.1:
                live[b] = [OFF(m)] if m in on else [ON(m)]
                on ^= {m}
        live.setdefault(300, []).extend(OFF(m) for m in sorted(on))
        spans = {100: [span(0, 90, [(60, 5, 9), (61, 30, None)])], 200: [span(90, 190, offsets=[(61, 100)])]}
        rec = Reconciler(retract=False, add=False, end=False)
        sent = run(rec, live, spans, 310)
        assert sent == [(b, OutEvent(e.kind, e.midi, b)) for b in sorted(live) for e in live[b]]


def test_defaults_fit_the_live_detector_lag():
    # online_amt reports a note-on 4 or 5 blocks after the block the
    # refiner puts its onset in; refined positions are sent 4 blocks later,
    # as the live detector would have dated them.
    rec = Reconciler()
    live = {10: [ON(60)], 20: [OFF(60)], 31: [ON(62)], 40: [OFF(62)]}
    spans = {80: [span(0, 64, [(60, 6, 16), (62, 26, 36), (64, 40, 50)])]}
    sent = run(rec, live, spans, 90)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 20), ("on", 62, 31), ("off", 62, 40),
                           ("on", 64, 44), ("off", 64, 54)]


def test_live_notes_in_a_skipped_span_are_kept():
    # The refiner fell behind and did not hear blocks 10..30: a live note
    # struck there is neither confirmed nor retracted; one outside is judged.
    rec = R()
    live = {14: [ON(60)], 20: [OFF(60)], 44: [ON(62)], 50: [OFF(62)]}
    spans = {35: [span(0, 10), RefinedSpan(10, 30, skipped=True), span(30, 40)], 60: [span(40, 60)]}
    sent = run(rec, live, spans, 70)
    check_invariants(sent)
    assert [k for k in kinds(sent) if k[0] == "retract"] == [("retract", 62, 44)]
    assert rec.stats["unconfirmed"] == 1


def test_nearer_live_strike_wins_when_only_one_can_be_confirmed():
    # The first strike is in tolerance but the second fits much better.
    live = {10: [ON(60)], 13: [OFF(60), ON(60)], 24: [OFF(60)]}
    sent = run(Reconciler(), live, {54: [span(0, 32, [(60, 8, 20)])]}, 60)
    assert kinds(sent)[-1] == ("retract", 60, 10)
    check_invariants(sent)


def test_matching_preserves_both_strikes_even_when_second_closer_to_first_onset():
    live = {10: [ON(60)], 13: [OFF(60), ON(60)], 24: [OFF(60)]}
    sent = run(Reconciler(), live, {54: [span(0, 32, [(60, 8, 9), (60, 11, 20)])]}, 60)
    assert all(e.kind != "retract" for _, e in sent)
    check_invariants(sent)


def test_expired_add_never_interrupts_or_reappears_after_a_long_hold():
    rec = Reconciler()
    live = {45: [ON(60)], 300: [OFF(60)]}
    spans = {62: [span(0, 32, [(60, 6, 15)])], 100: [span(32, 60, [(60, 41, None)])]}
    sent = run(rec, live, spans, 305)
    assert kinds(sent) == [("on", 60, 45), ("off", 60, 300)]
    assert rec.stats["dropped_add"] == 1
    check_invariants(sent)


def test_queued_add_fits_between_consecutive_live_strikes():
    rec = Reconciler()
    live = {45: [ON(60)], 65: [OFF(60), ON(60)], 300: [OFF(60)]}
    spans = {62: [span(0, 32, [(60, 6, 15)])]}
    sent = run(rec, live, spans, 305)
    assert kinds(sent) == [
        ("on", 60, 45), ("off", 60, 65), ("on", 60, 10), ("off", 60, 19),
        ("on", 60, 65), ("off", 60, 300),
    ]
    check_invariants(sent)


def test_already_ended_bar_with_large_overrun_is_shortened_while_still_correctable():
    rec = Reconciler()
    live = {10: [ON(60)], 40: [OFF(60)]}
    sent = run(rec, live, {60: [span(0, 32, [(60, 6, 15)])]}, 70)
    assert kinds(sent)[2:] == [("retract", 60, 10), ("on", 60, 10), ("off", 60, 19)]
    check_invariants(sent)


def test_hung_refiner_does_not_keep_pending_notes_or_retract_them_when_it_recovers():
    rec = Reconciler()
    live = {10: [ON(60)], 40: [OFF(60)]}
    sent = run(rec, live, {}, 500)
    assert not rec._keys[60].pending_live
    assert rec.step(500, [], [span(0, 410)]) == []
    check_invariants(sent)


def test_stalled_refiner_does_not_duplicate_strike_at_the_deadline():
    live = {10: [ON(60)], 13: [OFF(60)]}
    # At 81, the live stamp (10) has expired, but the refiner's stamp
    # (8 + 4) has not. It is still the same strike.
    for notes in ([], [(60, 8, 20)]):
        sent = run(Reconciler(), live, {81: [span(0, 32, notes)]}, 90)
        assert kinds(sent) == [("on", 60, 10), ("off", 60, 13)]


def test_deadline_covers_old_split_owner_even_if_new_onset_is_recent():
    rec = Reconciler()
    # Late restrike at 55 sits inside the 10..80 bar. Redrawing its
    # original onset at block 100 would miss the recording deadline.
    live = {10: [ON(60)], 80: [OFF(60)]}
    spans = {45: [span(0, 25, [(60, 6, None)])],
             100: [span(25, 90, [(60, 51, 70)], offsets=[(60, 51)])]}
    sent = run(rec, live, spans, 105)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 80)]
    check_invariants(sent)


def test_deadline_can_be_extended_for_offline_reconciliation():
    rec = Reconciler(correction_blocks=None)
    live = {45: [ON(60)], 300: [OFF(60)]}
    spans = {62: [span(0, 32, [(60, 6, 15)])], 100: [span(32, 60, [(60, 41, None)])]}
    sent = run(rec, live, spans, 305)
    assert kinds(sent)[-2:] == [("on", 60, 10), ("off", 60, 19)]
    check_invariants(sent)
    with pytest.raises(ValueError):
        Reconciler(correction_blocks=-1)


def test_soft_sustain_survives_retraction_of_a_false_restrike():
    rec = Reconciler()
    live = {136: [ON(44)], 139: [OFF(44), ON(44)], 200: [OFF(44)]}
    spans = {
        175: [span(0, 150, [(44, 132, None, 32)])],
        207: [span(150, 182)],
        240: [span(182, 218, offsets=[(44, 203)])],
    }
    sent = run(rec, live, spans, 245)
    assert kinds(sent)[3:] == [
        ("retract", 44, 139), ("retract", 44, 136), ("on", 44, 136), ("off", 44, 207)
    ]
    assert rec.stats["extended"] == 1
    check_invariants(sent)


def test_restored_note_cannot_survive_a_new_live_attack_or_a_stalled_worker():
    for restrike in (True, False):
        rec = Reconciler()
        live = {10: [ON(68)], 12: [OFF(68)]}
        if restrike:
            live.update({60: [ON(68)], 80: [OFF(68)]})
        sent = run(rec, live, {44: [span(0, 22, [(68, 6, None, 55)])]}, 110)
        check_invariants(sent)
        assert rec.stats["extended"] == 1
        assert rec.stats["stalled_off"] == int(not restrike)
        assert all(at - e.block <= 70 for at, e in sent)


def test_no_extension_across_a_newer_bar_or_after_recording_deadline():
    for at in (55, 81):
        rec = Reconciler()
        live = {10: [ON(60)], 15: [OFF(60)]}
        if at == 55:
            live.update({40: [ON(60)], 50: [OFF(60)]})
        sent = run(rec, live, {at: [span(0, 30, [(60, 6, 29, 48)])]}, 90)
        assert rec.stats["extended"] == 0
        check_invariants(sent)


def test_open_add_trimmed_past_decided_audio_waits_instead_of_flashing():
    rec = Reconciler(end=False, split=False)
    live = {10: [ON(60)], 50: [OFF(60)]}
    spans = {
        65: [span(0, 42, [(60, 6, 30), (60, 32, None)])],
        78: [span(42, 57, offsets=[(60, 47)])],
    }
    sent = run(rec, live, spans, 80)
    assert kinds(sent) == [("on", 60, 10), ("off", 60, 50)]
    check_invariants(sent)
