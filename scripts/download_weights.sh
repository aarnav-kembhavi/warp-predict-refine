#!/usr/bin/env bash
# Downloads FrameDiffuser weights for the listed environments into $WPR_MODELS (default ~/wpr_models).
# Usage: download_weights.sh Hillside DowntownWest
set -euo pipefail
DEST="${WPR_MODELS:-$HOME/wpr_models}"
BASE="https://huggingface.co/Obeisswenger/FrameDiffuser-Models/resolve/main"

# The LoRA file name differs between environments in the upstream repo.
lora_name() {
  case "$1" in
    Hillside|CityPark) echo "controllora.safetensors" ;;
    *) echo "pytorch_lora_weights.safetensors" ;;
  esac
}

for env in "$@"; do
  mkdir -p "$DEST/$env/controlnet"
  for f in "controlnet/config.json" "controlnet/diffusion_pytorch_model.safetensors" "$(lora_name "$env")"; do
    out="$DEST/$env/$f"
    echo "-> $out"
    curl -fL --retry 5 -C - -o "$out" "$BASE/$env/$f"
  done
done
ls -lR "$DEST"
