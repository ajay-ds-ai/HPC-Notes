#!/usr/bin/env bash
# G5: a torch-profiler trace of vLLM's engine while it serves N closed-loop chat users.
#   bash scripts/profile_served.sh <out_dir> <users> [extra vllm serve args...]
# Starts the server with the profiler enabled, drives the load, records a few seconds in the middle of the
# measurement window (POST /start_profile, /stop_profile), then summarises the trace with timeline_patterns.py.
set -eu
OUT=$1; USERS=$2; shift 2
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}; PORT=${PORT:-8034}; PROF_S=${PROF_S:-3}
mkdir -p "$OUT/prof"
VLLM_SERVER_DEV_MODE=1 vllm serve "$MODEL" --dtype half --max-model-len 2048 --gpu-memory-utilization 0.80 \
  --port "$PORT" --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$(realpath "$OUT/prof")\", \"torch_profiler_with_stack\": false}" \
  "$@" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s -m 2 "localhost:$PORT/v1/models" > /dev/null && break; sleep 5; done
python -m capbench.loadgen --base-url "http://localhost:$PORT" --model "$MODEL" --mix chat-varlen:1.0 --think-s 2 \
  --levels "$USERS" --warmup-s 20 --measure-s 40 --out "$OUT/load" > "$OUT/loadgen.log" 2>&1 &
LOAD=$!
sleep 35
curl -s -X POST "localhost:$PORT/start_profile" > /dev/null
sleep "$PROF_S"
curl -s -X POST "localhost:$PORT/stop_profile" > /dev/null
wait $LOAD
sleep 15   # traces are written asynchronously
python scripts/timeline_patterns.py trace "$OUT"/prof/*.json* --label "$(basename "$OUT")" --out "$OUT/timeline_patterns.csv"
