#!/usr/bin/env bash
# Download the piano transcription checkpoint whose pedal network pmidi uses
# into server/models/.
#
# It is the checkpoint of Kong et al., "High-resolution Piano Transcription
# with Pedals by Regressing Onset and Offset Times", published by its first
# author on Zenodo under CC BY 4.0: https://zenodo.org/records/4034264
# (DOI 10.5281/zenodo.4034264). A Zenodo record's files cannot change once
# published; all the same, nothing is installed unless its SHA-256 is the one
# below, which was computed from a download whose MD5 matched the one Zenodo
# lists (22b961b77c1878239fec963362097045).
#
# Safe to run repeatedly: a verified copy is left alone.
set -euo pipefail

URL="https://zenodo.org/records/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
SHA256="c3fa9730725bf4a762f1c14bc80cd5986eacda01b026f5a4a2525cd607876141"
SIZE=171966578

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="$ROOT/server/models"
DEST="$DEST_DIR/kong-note-pedal-crnn.pth"
PART="$DEST.part"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch_pedal_model: need sha256sum or shasum to verify the download" >&2
        exit 1
    fi
}

if [ -f "$DEST" ]; then
    have="$(sha256_of "$DEST")"
    if [ "$have" = "$SHA256" ]; then
        echo "fetch_pedal_model: $DEST already present and verified"
        exit 0
    fi
    echo "fetch_pedal_model: existing $DEST has the wrong SHA-256 ($have); downloading again" >&2
fi

mkdir -p "$DEST_DIR"
trap 'rm -f "$PART"' EXIT

echo "fetch_pedal_model: downloading $SIZE bytes from $URL"
if [ -t 2 ]; then progress=(--progress-bar); else progress=(--silent --show-error); fi
curl --fail --location --retry 3 "${progress[@]}" --output "$PART" "$URL"

got="$(sha256_of "$PART")"
if [ "$got" != "$SHA256" ]; then
    echo "fetch_pedal_model: SHA-256 MISMATCH, refusing to install the download" >&2
    echo "  expected $SHA256" >&2
    echo "  got      $got" >&2
    exit 1
fi

mv -f "$PART" "$DEST"
trap - EXIT
echo "fetch_pedal_model: verified and installed $DEST"
