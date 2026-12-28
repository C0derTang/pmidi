#!/usr/bin/env bash
# Start the note server and the web page together. Ctrl-C stops both.
#   scripts/dev.sh          real model
#   scripts/dev.sh --fake   scripted notes, no model needed
#   Other flags go to the server (python -m pmidi_server.app --help), e.g.
#   --no-pedal, --no-refine, --set input_gain=2, --set refine.retract=0
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cleanup() {
  trap - INT TERM EXIT
  kill 0 2>/dev/null || true
}
trap cleanup INT TERM EXIT

(cd "$root/server" && exec uv run python -m pmidi_server.app "$@") &
(cd "$root/web" && exec npm run dev) &

wait
