#!/usr/bin/env bash
# Downloads the Khronos glTF sample asset "Sponza" (glTF + textures + licence files)
# into data/assets/Sponza. Idempotent.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO/data/assets/Sponza"
if [ -f "$DEST/glTF/Sponza.gltf" ]; then echo "already present: $DEST"; exit 0; fi

tmp="$(mktemp -d)"
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/KhronosGroup/glTF-Sample-Assets.git "$tmp/assets"
git -C "$tmp/assets" sparse-checkout set Models/Sponza
git -C "$tmp/assets" rev-parse HEAD > "$tmp/commit.txt"
mkdir -p "$DEST"
cp -r "$tmp/assets/Models/Sponza/." "$DEST/"
cp "$tmp/commit.txt" "$DEST/SOURCE_COMMIT.txt"
rm -rf "$tmp"
ls "$DEST"; du -sh "$DEST"
