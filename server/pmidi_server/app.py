"""WebSocket server: audio blocks in, note events out.

    uv run python -m pmidi_server.app            # real model
    uv run python -m pmidi_server.app --fake     # scripted notes, no model
    uv run python -m pmidi_server.app --set input_gain=2 --set keep_db=none

`--set name=value` passes a tuning parameter to the note detector (see the
keyword arguments of OnlineAmtDetector), and `--set pedal.name=value` one to
the pedal detector (AudioPedalDetector). Values are numbers, or `none`.
`--no-pedal` runs without pedal detection.

When its weights are installed, a refiner (refine_detector.RefineDetector)
runs beside the live detector and, a second or two later, corrects what the
page was told: see reconcile.py. `--set refine.name=value` passes a setting
to it, or to the Reconciler when `name` is one of the Reconciler's keyword
arguments (retract, add, end, lag, onset_tolerance, ...). `--no-refine` runs
without it.

Listens on ws://127.0.0.1:8765/ws by default.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import re
from collections import deque
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from .delivery import NoteDelivery
from .detector import Detector
from .pedal import PedalDetector
from .protocol import (
    NoteEvent,
    decode_block,
    hello_message,
    note_message,
    pedal_message,
    retract_message,
)
from .reconcile import OutEvent, Reconciler
from .refine import Refiner

log = logging.getLogger("pmidi")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
WS_PATH = "/ws"

# Only pages served from this machine may connect. `None` admits non-browser
# clients (tests, scripts), which send no Origin header.
ALLOWED_ORIGINS = [re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"), None]

DetectorFactory = Callable[[], Detector]
PedalFactory = Callable[[], PedalDetector]

RefineFactory = Callable[[], tuple[Refiner, Reconciler]]

PEDAL_PREFIX = "pedal."
REFINE_PREFIX = "refine."


DetectorSettings = dict[str, float | int | None]


def parse_setting(text: str) -> tuple[str, float | int | None]:
    """Parse one `name=value` from the command line."""
    name, sep, raw = text.partition("=")
    name = name.strip().replace("-", "_")
    raw = raw.strip().lower()
    if not sep or not name or not raw:
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    if raw == "none":
        return name, None
    try:
        return name, int(raw)
    except ValueError:
        pass
    try:
        return name, float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{name}: {raw!r} is not a number or 'none'") from None


def make_detector_factory(
    fake: bool,
    model_path: Path | None = None,
    settings: DetectorSettings | None = None,
) -> DetectorFactory:
    if fake:
        from .fake_detector import FakeDetector

        return FakeDetector

    from .online_amt_detector import OnlineAmtDetector

    settings = dict(settings or {})
    # Construct one up front so a missing or broken model, or a misspelt
    # setting, fails at startup and not on the first connection.
    OnlineAmtDetector(model_path, **settings)
    return lambda: OnlineAmtDetector(model_path, **settings)


def split_settings(settings: DetectorSettings) -> tuple[DetectorSettings, DetectorSettings]:
    """Separate `pedal.x` settings (returned without the prefix) from the rest."""
    notes = {k: v for k, v in settings.items() if not k.startswith(PEDAL_PREFIX)}
    pedal = {k[len(PEDAL_PREFIX) :]: v for k, v in settings.items() if k.startswith(PEDAL_PREFIX)}
    return notes, pedal


def split_refine_settings(
    settings: DetectorSettings,
) -> tuple[DetectorSettings, DetectorSettings, DetectorSettings]:
    """Separate `refine.x` settings from the rest: returns (the rest, the
    refiner's, the Reconciler's), the last two without the prefix. A name
    that is a keyword argument of Reconciler goes to the Reconciler."""
    rest = {k: v for k, v in settings.items() if not k.startswith(REFINE_PREFIX)}
    refine = {k[len(REFINE_PREFIX) :]: v for k, v in settings.items() if k.startswith(REFINE_PREFIX)}
    known = set(inspect.signature(Reconciler).parameters)
    reconcile = {k: v for k, v in refine.items() if k in known}
    refiner = {k: v for k, v in refine.items() if k not in known}
    return rest, refiner, reconcile


def make_refine_factory(
    fake: bool,
    model_path: Path | None = None,
    settings: DetectorSettings | None = None,
    reconcile_settings: DetectorSettings | None = None,
) -> RefineFactory | None:
    """A factory for (refiner, reconciler) pairs, or None when the refiner's
    weights (or its module) are not installed."""
    reconcile_settings = dict(reconcile_settings or {})
    if fake:
        from .fake_refine import FakeRefiner

        # FakeDetector reports notes at the block they are scripted for, and
        # FakeRefiner places them there too.
        reconcile_settings.setdefault("lag", 0)
        reconcile_settings.setdefault("shift", 0)
        Reconciler(**reconcile_settings)
        FakeRefiner(**dict(settings or {}))
        return lambda: (FakeRefiner(**dict(settings or {})), Reconciler(**reconcile_settings))

    try:
        from .refine_detector import RefineDetector
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.refine_detector":
            raise
        log.warning("running without note refinement: no refine_detector module")
        return None

    settings = dict(settings or {})
    Reconciler(**reconcile_settings)  # a misspelt setting fails here
    try:
        # As with notes: fail at startup, not on the first connection.
        RefineDetector(model_path, **settings).close()
    except FileNotFoundError as exc:
        log.warning("running without note refinement: %s", exc)
        return None
    return lambda: (RefineDetector(model_path, **settings), Reconciler(**reconcile_settings))


class SeqMap:
    """Block index (blocks fed since the connection opened) -> the page's
    sequence number for that block. The page numbers every block it makes,
    sent or not, so its numbers skip where blocks were dropped; positions
    reported in blocks fed have to be mapped back through this."""

    def __init__(self, capacity: int = 1 << 13) -> None:
        self._seqs: deque[int] = deque(maxlen=capacity)
        self._first = 0  # block index of _seqs[0]

    def record(self, seq: int) -> int:
        """Note the seq of the next block fed; returns that block's index."""
        if len(self._seqs) == self._seqs.maxlen:
            self._first += 1
        self._seqs.append(seq)
        return self._first + len(self._seqs) - 1

    def seq(self, block: int) -> int:
        """The seq of block `block`. Blocks too old to remember are counted
        back from the oldest one remembered, as if none had been dropped."""
        if not self._seqs:
            return 0
        i = min(max(block, 0) - self._first, len(self._seqs) - 1)
        if i >= 0:
            return self._seqs[i]
        return max(0, self._seqs[0] + i) & 0xFFFFFFFF


def make_pedal_factory(
    fake: bool,
    model_path: Path | None = None,
    settings: DetectorSettings | None = None,
) -> PedalFactory | None:
    """A factory for pedal detectors, or None when the pedal model is not installed."""
    if fake:
        from .fake_pedal import FakePedalDetector

        return FakePedalDetector

    from .pedal_detector import AudioPedalDetector

    settings = dict(settings or {})
    try:
        # As with notes: fail at startup, not on the first connection.
        AudioPedalDetector(model_path, **settings).close()
    except FileNotFoundError as exc:
        log.warning("running without pedal detection: %s", exc)
        return None
    return lambda: AudioPedalDetector(model_path, **settings)


async def handle(
    ws: ServerConnection,
    factory: DetectorFactory,
    pedal_factory: PedalFactory | None = None,
    refine_factory: RefineFactory | None = None,
) -> None:
    if ws.request is None or ws.request.path.split("?")[0] != WS_PATH:
        await ws.close(code=1008, reason="unknown path")
        return

    detector = factory()
    pedal = refiner = None
    try:
        pedal = pedal_factory() if pedal_factory else None
        refiner, reconciler = refine_factory() if refine_factory else (None, None)
    except BaseException:
        if pedal is not None:
            pedal.close()
        raise
    seqs = SeqMap()
    query = parse_qs(urlsplit(ws.request.path).query)
    delivery = NoteDelivery() if query.get("predict") == ["1"] and detector.name == "online_amt" else None
    if delivery is None and hasattr(detector, "preview_min_prob"):
        detector.preview_min_prob = None
    loop = asyncio.get_running_loop()
    log.info(
        "client connected, detector=%s pedal=%s refine=%s",
        detector.name, pedal.name if pedal else None, refiner.name if refiner else None,
    )
    try:
        await ws.send(
            hello_message(detector.name, pedal.name if pedal else None, refiner.name if refiner else None)
        )
        async for message in ws:
            if not isinstance(message, (bytes, bytearray)):
                continue
            try:
                seq, block = decode_block(bytes(message))
            except ValueError as exc:
                await ws.close(code=1003, reason=str(exc))
                return
            index = seqs.record(seq)
            # Inference is CPU-bound; keep it off the event loop. Awaiting
            # each block before reading the next keeps the stream in order.
            events = await loop.run_in_executor(None, detector.feed, block)
            if refiner is None:
                dated = [OutEvent(e.kind, e.midi, seq) for e in events]
            else:
                spans = refiner.feed(block)
                dated = [
                    OutEvent(e.kind, e.midi, seqs.seq(e.block))
                    for e in reconciler.step(index, events, spans)
                ]
            if delivery is not None:
                for message in delivery.send(seq, dated, getattr(detector, "preview_midis", ())):
                    await ws.send(message)
            else:
                for out in dated:
                    if out.kind == "retract":
                        await ws.send(retract_message(out.midi, out.block))
                    else:
                        await ws.send(note_message(NoteEvent(out.kind, out.midi), out.block))
            if pedal is not None:
                # Cheap by contract (see PedalDetector.feed), so it runs here.
                for change in pedal.feed(block):
                    await ws.send(pedal_message(change.kind, seqs.seq(index - change.blocks_ago)))
            # A silently dead worker leaves the last pedal state frozen or
            # the refiner accumulating undecided notes. Reconnect with fresh
            # per-stream workers and drain any held notes on the client.
            if getattr(refiner, "failed", False) or getattr(pedal, "failed", False):
                await ws.close(code=1011, reason="Audio analysis worker failed")
                return
    except ConnectionClosed:
        pass
    finally:
        if pedal is not None:
            pedal.close()
        if refiner is not None:
            refiner.close()
        log.info("client disconnected")


async def serve_forever(
    host: str,
    port: int,
    factory: DetectorFactory,
    pedal_factory: PedalFactory | None = None,
    refine_factory: RefineFactory | None = None,
) -> None:
    async with serve(
        lambda ws: handle(ws, factory, pedal_factory, refine_factory),
        host,
        port,
        origins=ALLOWED_ORIGINS,
        max_size=1 << 16,
    ) as server:
        for sock in server.sockets:
            log.info("listening on ws://%s:%d%s", *sock.getsockname()[:2], WS_PATH)
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--fake", action="store_true", help="scripted notes, no model")
    parser.add_argument("--model", type=Path, default=None, help="path to model weights")
    parser.add_argument("--no-pedal", action="store_true", help="no sustain-pedal detection")
    parser.add_argument("--pedal-model", type=Path, default=None, help="path to pedal model weights")
    parser.add_argument("--no-refine", action="store_true", help="no second-pass note correction")
    parser.add_argument("--refine-model", type=Path, default=None, help="path to refiner weights")
    parser.add_argument(
        "--set",
        dest="settings",
        metavar="NAME=VALUE",
        type=parse_setting,
        action="append",
        default=[],
        help="tuning parameter, e.g. --set input_gain=2, --set pedal.NAME=VALUE "
        "or --set refine.NAME=VALUE (repeatable)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rest, refine_settings, reconcile_settings = split_refine_settings(dict(args.settings))
    note_settings, pedal_settings = split_settings(rest)
    try:
        factory = make_detector_factory(args.fake, args.model, note_settings)
        pedal_factory = (
            None
            if args.no_pedal
            else make_pedal_factory(args.fake, args.pedal_model, pedal_settings)
        )
        refine_factory = (
            None
            if args.no_refine
            else make_refine_factory(args.fake, args.refine_model, refine_settings, reconcile_settings)
        )
    except TypeError as exc:
        parser.error(f"bad --set: {exc}")
    try:
        asyncio.run(serve_forever(args.host, args.port, factory, pedal_factory, refine_factory))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
