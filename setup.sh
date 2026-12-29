#!/usr/bin/env bash
# Pull the image, download Meta's checkpoint and drafter (pinned revisions, checksums), and prepare the weights.
# Safe to run again: finished steps are only checked. Nothing is installed on the host.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); . "$ROOT/settings.env"
[ "$(uname -m)" = aarch64 ] || { echo "This recipe is for the Jetson AGX Thor (aarch64)." >&2; exit 1; }
mkdir -p "$MODELS_DIR" "$ROOT/cache"
free=$(df -BG --output=avail "$MODELS_DIR" | tail -1 | tr -dc 0-9)
[ -f "$MODEL/config.json" ] || [ "$free" -ge 35 ] || { echo "Only $free GB free in $MODELS_DIR, 35 needed." >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

# The image's own Python does the work; no GPU needed.
py(){ docker run --rm --runtime runc --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN -v "$MODELS_DIR:/models" -v "$ROOT:/recipe:ro" "$@"; }
echo "== downloading (about 19 GB)"
py --entrypoint python3 "$IMAGE" /recipe/scripts/download.py "$MODEL_REPO" "$MODEL_REV" "$DRAFTER_REPO" "$DRAFTER_REV"
echo "== checking"
(cd "$MODELS_DIR" && sha256sum -c "$ROOT/SHA256SUMS")
echo "== preparing the weights"
if [ -f "$MODEL/.done" ]; then echo "already done: $MODEL"
else py --network none --entrypoint python3 "$IMAGE" /recipe/scripts/prepare_weights.py "/models/${MODEL_SRC##*/}" "/models/${MODEL##*/}" && touch "$MODEL/.done"; fi
echo "Ready. Start the server with ./run.sh start"
