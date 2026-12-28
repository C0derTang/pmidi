#!/usr/bin/env bash
# Download the note transcription checkpoint that pmidi's second-pass
# (refine) detector uses into server/models/.
#
# It is the note network of Kong et al., "High-resolution Piano Transcription
# with Pedals by Regressing Onset and Offset Times", retrained with EQ, noise
# and reverb augmentation by Edwards et al., "A Data-Driven Analysis of
# Robust Automatic Piano Transcription" (IEEE SPL 2024, arXiv 2402.01424),
# published by them on Zenodo under CC BY 4.0:
# https://zenodo.org/records/10610212 (DOI 10.5281/zenodo.10610212). A Zenodo
# record's files cannot change once published; all the same, nothing is
# installed unless its SHA-256 is the one below, which was computed from a
# download whose MD5 matched the one Zenodo lists
# (cd449c03d690e97dfe5d7c311ac8fa8c).
#
# Safe to run repeatedly: a verified copy is left alone.
set -euo pipefail

URL="https://zenodo.org/records/10610212/files/high_resolution_MAESTRO_augmentations.pth?download=1"
SHA256="b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e"
SIZE=103815845

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="$ROOT/server/models"
DEST="$DEST_DIR/kong-edwards-note-crnn.pth"
PART="$DEST.part"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch_refine_model: need sha256sum or shasum to verify the download" >&2
        exit 1
    fi
}

if [ -f "$DEST" ]; then
    have="$(sha256_of "$DEST")"
    if [ "$have" = "$SHA256" ]; then
        echo "fetch_refine_model: $DEST already present and verified"
        exit 0
    fi
    echo "fetch_refine_model: existing $DEST has the wrong SHA-256 ($have); downloading again" >&2
fi

mkdir -p "$DEST_DIR"
trap 'rm -f "$PART"' EXIT

echo "fetch_refine_model: downloading $SIZE bytes from $URL"
if [ -t 2 ]; then progress=(--progress-bar); else progress=(--silent --show-error); fi
curl --fail --location --retry 3 "${progress[@]}" --output "$PART" "$URL"

got="$(sha256_of "$PART")"
if [ "$got" != "$SHA256" ]; then
    echo "fetch_refine_model: SHA-256 MISMATCH, refusing to install the download" >&2
    echo "  expected $SHA256" >&2
    echo "  got      $got" >&2
    exit 1
fi

mv -f "$PART" "$DEST"
trap - EXIT
echo "fetch_refine_model: verified and installed $DEST"
