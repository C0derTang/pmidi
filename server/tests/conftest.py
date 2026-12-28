"""Shared fixtures for the tests that need the real model or rendered audio.

Both are downloaded/generated artefacts that are not in git:

    scripts/fetch_model.sh                          # the weights
    cd server && uv run python -m tools.make_fixtures   # the piano audio

Tests that need one of them skip, saying which command to run, when it is
missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pmidi_server.online_amt_detector import DEFAULT_MODEL_PATH
from tools.harness import GENERATED_DIR, load_fixture


@pytest.fixture(scope="session")
def model_path() -> Path:
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip(f"model weights missing at {DEFAULT_MODEL_PATH}: run scripts/fetch_model.sh")
    return DEFAULT_MODEL_PATH


@pytest.fixture(scope="session")
def piano():
    """Loader for a rendered fixture: piano(name) -> (16 kHz audio, true notes)."""

    def load(name: str) -> tuple:
        if not (GENERATED_DIR / f"{name}.wav").is_file():
            pytest.skip(
                f"fixture {name}.wav missing in {GENERATED_DIR}: "
                "run `uv run python -m tools.make_fixtures` in server/"
            )
        return load_fixture(name)

    return load


# --------------------------------------------------------------------------
# pedal detection (scripts/fetch_pedal_model.sh)


@pytest.fixture(scope="session")
def pedal_model_path() -> Path:
    from pmidi_server.pedal_detector import DEFAULT_MODEL_PATH as path

    if not path.is_file():
        pytest.skip(f"pedal model weights missing at {path}: run scripts/fetch_pedal_model.sh")
    return path


@pytest.fixture(scope="session")
def eval_clip():
    """Loader for a real recording with known pedalling:
    eval_clip(name) -> tools.pedal_harness.Clip, from data/eval/<name>/ (or
    $PMIDI_EVAL_DIR/<name>/). Those are downloaded, not in git; skips without."""
    import os

    from tools.pedal_harness import load_clip

    root = Path(os.environ.get("PMIDI_EVAL_DIR") or Path(__file__).resolve().parents[2] / "data" / "eval")

    def load(name: str):
        folder = root / name
        if not (folder / "truth.json").is_file() or not (folder / "audio16k.wav").is_file():
            pytest.skip(f"evaluation clip {name} missing in {root}")
        return load_clip(folder)

    return load
