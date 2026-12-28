#!/usr/bin/env bash
# Download and normalise the real-performance evaluation clips (video, audio,
# ground-truth MIDI with pedal) into data/eval/. Only the excerpts are read
# from the source, by HTTP range, not the whole recordings; the result is
# about 200 MB. None of it is committed. What is already there is kept
# (--force fetches it again).
#
#   scripts/fetch_eval_data.sh                       # every clip
#   scripts/fetch_eval_data.sh --only bach-italian   # one clip
#   scripts/fetch_eval_data.sh --out /some/where
#
# Source: PianoVAM (CC BY-NC 4.0), see server/tools/eval_fetch.py. Needs
# ffmpeg, curl and uv. The destination is $PMIDI_EVAL_DIR, else data/eval of
# this checkout, else (in a git worktree) data/eval of the main checkout.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

for tool in ffmpeg ffprobe curl uv; do
  command -v "$tool" >/dev/null || { echo "$tool is needed and was not found" >&2; exit 1; }
done

cd "$root/server"
# mido reads the MIDI files and pillow draws the calibration check; neither
# is a dependency of the server.
exec uv run --with mido --with pillow python -m tools.eval_fetch "$@"
