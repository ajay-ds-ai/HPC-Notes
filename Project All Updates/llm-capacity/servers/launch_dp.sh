#!/usr/bin/env bash
# Scale-out: one vLLM replica per GPU behind servers/router.py, as a single "server" for run_matrix.
#   bash servers/launch_dp.sh MODEL PORT POLICY [extra vllm serve args...]
# Replicas listen on PORT+1, PORT+2; the router listens on PORT and starts only when both are ready.
# run_matrix stops a run by signalling the process group, so the trap takes every child down with it.
# STRAGGLER_GPU / STRAGGLER_DUTY (optional): slow one replica's GPU with scripts/gpu_burn.py (M5).
set -u
MODEL=$1; PORT=$2; POLICY=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
trap 'kill 0 2>/dev/null' EXIT INT TERM
PIDS=()
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i vllm serve "$MODEL" --dtype half --max-model-len 2048 \
      --gpu-memory-utilization 0.85 --port $((PORT + 1 + i)) "$@" 2>&1 | sed -u "s/^/[replica$i] /" &
  PIDS+=($!)
done
for i in 0 1; do
  until curl -s -m 2 "http://127.0.0.1:$((PORT + 1 + i))/v1/models" > /dev/null; do sleep 3; done
  echo "[launch_dp] replica$i ready"
done
# M5: an optional straggler. STRAGGLER_GPU=1 STRAGGLER_DUTY=0.5 time-shares that GPU with a matmul loop.
if [ -n "${STRAGGLER_GPU:-}" ]; then
  CUDA_VISIBLE_DEVICES=$STRAGGLER_GPU python "$HERE/../scripts/gpu_burn.py" --duty "${STRAGGLER_DUTY:-0.5}" &
  echo "[launch_dp] straggler on GPU $STRAGGLER_GPU at duty ${STRAGGLER_DUTY:-0.5}"
fi
python "$HERE/router.py" --backends "http://127.0.0.1:$((PORT + 1))" "http://127.0.0.1:$((PORT + 2))" \
    --policy "$POLICY" --port "$PORT" &
wait
