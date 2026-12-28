#!/usr/bin/env bash
# Download the online_amt piano transcription weights into server/models/.
#
# The weights are a Git LFS object in https://github.com/jdasam/online_amt
# (MIT). This fetches them from GitHub's LFS media endpoint, pinned to the
# commit the vendored code was taken from, and refuses to install anything
# whose SHA-256 differs from the one recorded in that repo's LFS pointer.
#
# Safe to run repeatedly: a verified copy is left alone.
set -euo pipefail

COMMIT="ad12550909a1d86f699097d11885f427054a5ac2"
URL="https://media.githubusercontent.com/media/jdasam/online_amt/${COMMIT}/model-180000.pt"
SHA256="54ab4907b517dbfa2dbbee834db18d31d103ee25d690860595181162d235e3a0"
SIZE=178804960

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="$ROOT/server/models"
DEST="$DEST_DIR/model-180000.pt"
PART="$DEST.part"

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch_model: need sha256sum or shasum to verify the download" >&2
        exit 1
    fi
}

if [ -f "$DEST" ]; then
    have="$(sha256_of "$DEST")"
    if [ "$have" = "$SHA256" ]; then
        echo "fetch_model: $DEST already present and verified"
        exit 0
    fi
    echo "fetch_model: existing $DEST has the wrong SHA-256 ($have); downloading again" >&2
fi

mkdir -p "$DEST_DIR"
trap 'rm -f "$PART"' EXIT

echo "fetch_model: downloading $SIZE bytes from $URL"
if [ -t 2 ]; then progress=(--progress-bar); else progress=(--silent --show-error); fi
curl --fail --location --retry 3 "${progress[@]}" --output "$PART" "$URL"

got="$(sha256_of "$PART")"
if [ "$got" != "$SHA256" ]; then
    echo "fetch_model: SHA-256 MISMATCH, refusing to install the download" >&2
    echo "  expected $SHA256" >&2
    echo "  got      $got" >&2
    exit 1
fi

mv -f "$PART" "$DEST"
trap - EXIT
echo "fetch_model: verified and installed $DEST"
