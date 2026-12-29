#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on the Jetson AGX Thor:  ./run.sh start | stop | status | logs      Settings: settings.env
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); . "$ROOT/settings.env"
avail(){ awk '/MemAvailable/{printf "%.1f", $2/2^20}' /proc/meminfo; }
running(){ [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ]; }
port(){ docker port "$NAME" 8000/tcp 2>/dev/null | head -1 | sed 's/.*://'; }
# After a server stops, the driver keeps its memory until the page cache is dropped. Needs root; skipped without it.
drop(){ sudo -n sysctl -w vm.drop_caches=3 >/dev/null 2>&1; }
ask(){ curl -s -m "$1" "http://127.0.0.1:$(port)/v1/chat/completions" -H 'Content-Type: application/json' \
    -H "Authorization: Bearer ${VLLM_API_KEY:-none}" \
    -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":200}' \
    | python3 -c 'import json,sys
t = sys.stdin.read()
try: print(repr((json.loads(t)["choices"][0]["message"]["content"] or "").strip()[:40]))
except Exception: print("FAILED", t[:200])'; }

start(){
  running && { echo "$NAME is already running." >&2; exit 1; }
  [ -f "$MODEL/.done" ] && [ -f "$DRAFTER/config.json" ] || { echo "No prepared weights in $MODELS_DIR: run ./setup.sh first." >&2; exit 1; }
  ss -Hltn "sport = :$PORT" | grep -q . && { echo "Port $PORT is in use." >&2; exit 1; }
  local need a hum spec=() key=()
  drop; a=$(avail); need=$(awk -v u="$UTIL" '/MemTotal/{printf "%d", u*$2/2^20 + 10}' /proc/meminfo)
  if awk -v a="$a" -v n="$need" 'BEGIN{exit !(a < n)}'; then
    echo "Only $a GiB available, about $need needed for UTIL=$UTIL." >&2
    echo "If a model server ran before: sudo sysctl -w vm.drop_caches=3. Otherwise stop other programs or lower UTIL." >&2; exit 1
  fi
  mkdir -p "$ROOT/cache"
  # humming picks its kernels by the GPU's memory bandwidth, and the Thor driver reports 0 (ZeroDivisionError). Mount a copy of
  # that one file from the image that falls back to the T5000's 273 GB/s.
  hum=/usr/local/lib/python3.14/dist-packages/humming/device.py
  docker run --rm --runtime runc --network none --entrypoint cat "$IMAGE" $hum \
    | sed 's/return self._get_value().memory_bandwidth_gbps$/return self._get_value().memory_bandwidth_gbps or 273.0/' > "$ROOT/humming_device.py"
  [ "$(grep -c 'or 273.0' "$ROOT/humming_device.py")" = 1 ] || { echo "humming/device.py in this image is not the expected one." >&2; exit 1; }
  [ "$DRAFT" = 0 ] || spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/drafter\",\"num_speculative_tokens\":$DRAFT}")
  [ -z "${VLLM_API_KEY:-}" ] || key=(-e VLLM_API_KEY)
  docker rm "$NAME" >/dev/null 2>&1   # a stopped container of this name
  # No --memory limit: on unified memory, GPU allocations count towards it.
  # NVIDIA_FORWARD_COMPAT=0 and LD_LIBRARY_PATH: use the host's libcuda, not the newer one in the image (CUDA error 803).
  # --no-enable-extensible-kv-cache: with it, the start dies with "illegal memory access".
  # KV cache in BF16: fp8 fails together with the drafter in this build (AssertionError in page_size_bytes).
  docker run -d --name "$NAME" --runtime nvidia --ipc host --ulimit memlock=-1 -p "$BIND:$PORT:8000" "${key[@]}" \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e NVIDIA_DISABLE_REQUIRE=1 -e NVIDIA_FORWARD_COMPAT=0 \
    -e LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/nvidia:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -v "$ROOT/cache:/root/.cache" -v "$MODEL:/model:ro" -v "$DRAFTER:/drafter:ro" \
    -v "$ROOT/humming_device.py:$hum:ro" --entrypoint vllm "$IMAGE" serve /model \
    --served-model-name muse-glimmer-1.5-30b --host 0.0.0.0 --port 8000 \
    --max-model-len "$CTX" --max-num-seqs "$SEQS" --max-num-batched-tokens "$BATCH" --gpu-memory-utilization "$UTIL" \
    --kernel-config "{\"linear_backend\":\"$W4A4\",\"linear_backend_per_quant\":{\"nvfp4_w4a16\":\"$W4A16\"}}" \
    --enable-flashinfer-autotune --no-enable-extensible-kv-cache --mm-encoder-attn-backend TORCH_SDPA \
    --limit-mm-per-prompt '{"image":{"count":4,"width":1792,"height":1200},"video":0}' \
    --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice --enable-prompt-tokens-details \
    --default-chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}" "${spec[@]}" $EXTRA >/dev/null || exit 1
  nohup setsid "$ROOT/scripts/memguard.sh" "$NAME" 5 3 3 "$ROOT/memguard.log" >/dev/null 2>&1 < /dev/null &
  echo "Starting (about 3 minutes, longer the first time) ..."; local t0=$SECONDS
  until curl -fs -m 3 -o /dev/null "http://127.0.0.1:$PORT/health"; do
    running || { echo "The container has exited. Last lines:" >&2; docker logs --tail 30 "$NAME" 2>&1 | cut -c1-300 >&2; exit 1; }
    [ $((SECONDS - t0)) -lt 1800 ] || { echo "Not ready after 30 minutes, see ./run.sh logs" >&2; exit 1; }
    sleep 2
  done
  echo "Ready after $((SECONDS - t0)) s: http://$BIND:$PORT/v1, model muse-glimmer-1.5-30b"
  echo "Test reply: $(ask 300); $(avail) GiB of memory still available"
}

case "${1:-}" in
  start) start ;;
  stop) if running; then docker stop -t 30 "$NAME" >/dev/null && echo "stopped"; else echo "$NAME is not running"; fi
    drop || echo "The driver may hold on to the memory; to free it: sudo sysctl -w vm.drop_caches=3"
    echo "$(avail) GiB of memory available" ;;
  status) running || { echo "$NAME is not running"; exit 3; }
    docker ps --filter "name=^${NAME}$" --format '{{.Status}}, {{.Ports}}'; echo "Test reply: $(ask 120); $(avail) GiB available" ;;
  logs) exec docker logs -f --tail 100 "$NAME" ;;
  *) sed -n 2p "$0"; exit 2 ;;
esac
