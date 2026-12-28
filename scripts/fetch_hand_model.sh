#!/usr/bin/env bash
# Install what hand tracking needs to run with nothing fetched at run time:
#
#   web/public/models/hand_landmarker.task   MediaPipe Hand Landmarker model
#   web/public/models/selfie_multiclass_256x256.tflite
#                                            MediaPipe multiclass selfie segmenter
#   web/public/mediapipe/wasm/               MediaPipe's WebAssembly runtime
#
# The models (Apache-2.0) come from Google's public MediaPipe model storage,
# pinned to version 1, and each is refused unless its SHA-256 matches. The runtime is copied from the @mediapipe/tasks-vision package in
# web/node_modules, so run `npm install` (or `npm ci`) in web/ first.
#
# Safe to run repeatedly: verified, up-to-date copies are left alone.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT/web/public/models"
WASM_SRC="$ROOT/web/node_modules/@mediapipe/tasks-vision/wasm"
WASM_DEST="$ROOT/web/public/mediapipe/wasm"
# The ES-module build of the runtime: the one a module Worker can load. See
# web/src/hands/detector.ts.
WASM_FILES=(vision_wasm_module_internal.js vision_wasm_module_internal.wasm)

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch_hand_model: need sha256sum or shasum to verify the download" >&2
        exit 1
    fi
}

# --- WebAssembly runtime -----------------------------------------------------

for name in "${WASM_FILES[@]}"; do
    if [ ! -f "$WASM_SRC/$name" ]; then
        echo "fetch_hand_model: $WASM_SRC/$name is missing; run 'npm install' in web/ first" >&2
        exit 1
    fi
done
mkdir -p "$WASM_DEST"
for name in "${WASM_FILES[@]}"; do
    if [ -f "$WASM_DEST/$name" ] && cmp -s "$WASM_SRC/$name" "$WASM_DEST/$name"; then
        echo "fetch_hand_model: $WASM_DEST/$name already up to date"
    else
        cp -f "$WASM_SRC/$name" "$WASM_DEST/$name.part"
        mv -f "$WASM_DEST/$name.part" "$WASM_DEST/$name"
        echo "fetch_hand_model: installed $WASM_DEST/$name"
    fi
done

# --- Models ------------------------------------------------------------------

# fetch_model <file name> <url> <sha256> <size>
fetch_model() {
    local model="$MODEL_DIR/$1" url="$2" sha="$3" size="$4"
    local part="$model.part"
    if [ -f "$model" ]; then
        have="$(sha256_of "$model")"
        if [ "$have" = "$sha" ]; then
            echo "fetch_hand_model: $model already present and verified"
            return 0
        fi
        echo "fetch_hand_model: existing $model has the wrong SHA-256 ($have); downloading again" >&2
    fi

    mkdir -p "$MODEL_DIR"
    trap 'rm -f "$part"' EXIT

    echo "fetch_hand_model: downloading $size bytes from $url"
    if [ -t 2 ]; then progress=(--progress-bar); else progress=(--silent --show-error); fi
    curl --fail --location --retry 3 "${progress[@]}" --output "$part" "$url"

    got="$(sha256_of "$part")"
    if [ "$got" != "$sha" ]; then
        echo "fetch_hand_model: SHA-256 MISMATCH, refusing to install the download" >&2
        echo "  expected $sha" >&2
        echo "  got      $got" >&2
        exit 1
    fi

    mv -f "$part" "$model"
    trap - EXIT
    echo "fetch_hand_model: verified and installed $model"
}

fetch_model hand_landmarker.task \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
    fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 7819105

# Finds the player, so the bars can rise behind them (web/src/person/).
fetch_model selfie_multiclass_256x256.tflite \
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite" \
    c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0 16371837
