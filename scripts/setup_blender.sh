#!/usr/bin/env bash
# Installs a portable Blender 4.2 LTS into ~/blender (no sudo). Idempotent.
set -euo pipefail
VER="${BLENDER_VERSION:-4.2.3}"
DEST="$HOME/blender"
if [ ! -x "$DEST/blender" ]; then
  tmp="$(mktemp -d)"
  curl -fL --retry 5 -o "$tmp/blender.tar.xz" \
    "https://download.blender.org/release/Blender${VER%.*}/blender-${VER}-linux-x64.tar.xz"
  mkdir -p "$DEST"
  tar -xJf "$tmp/blender.tar.xz" -C "$DEST" --strip-components=1
  rm -rf "$tmp"
fi
"$DEST/blender" --background --version | head -3
