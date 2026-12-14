#!/bin/bash
# Launch Qwen4-35B-A3B (TP=1, FULL_DECODE_ONLY ACLGraph) on single-card Ascend A5
# (Ascend950PR, 128 GiB HBM) using unmodified upstream vLLM with this vllm-ascend repo.
#
# Usage:
#   STATETIER=0 NAME=qwen4-a5-base bash tools/statetier/run_qwen4_a5.sh
#   STATETIER=1 NAME=qwen4-a5-st   bash tools/statetier/run_qwen4_a5.sh
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PY_BIN=${PY_BIN:-/usr/local/python3.12.13/bin/python3}
SRC=${SRC:-/workspace/q4_a5_e2e/Qwen4-35B-A3B}
NAME=${NAME:-qwen4-a5-st}
PORT=${PORT:-8035}
DEVICE=${DEVICE:-0}
MLEN=${MLEN:-32768}
MAX_SEQS=${MAX_SEQS:-64}
MAX_BATCHED=${MAX_BATCHED:-4096}
UTIL=${UTIL:-0.90}
EAGER=${EAGER:-0}
STATETIER=${STATETIER:-1}
EXTRA_ARGS=${EXTRA_ARGS:-""}
LOG_DIR=${LOG_DIR:-/workspace/statetier_a5/logs}
CACHE_DIR=${CACHE_DIR:-/workspace/statetier_a5/cache}
LOG="${LOG_DIR}/${NAME}.log"

mkdir -p "$LOG_DIR" "$CACHE_DIR/vllm" "$CACHE_DIR/triton" "$CACHE_DIR/torchinductor" "$CACHE_DIR/tmp"

export PATH="/usr/local/python3.12.13/bin:${PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 2>/dev/null || true
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}:/usr/local/lib"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
export VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/torchinductor"
export XDG_CACHE_HOME="${CACHE_DIR}"
export TMPDIR="${CACHE_DIR}/tmp"
export OMP_NUM_THREADS=1
export OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_SERVER_DEV_MODE=1

# Stop any previous vLLM processes on this host cleanly
for p in $(ps -eo pid,comm | grep -E "VLLM::" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
pkill -f "vllm.entrypoints.openai.api_server.*--port ${PORT}" 2>/dev/null || true
sleep 2

ARGS=(
  -m vllm.entrypoints.openai.api_server
  --model "$SRC"
  --served-model-name qwen4-35b-a3b
  --trust-remote-code
  --tokenizer-mode qwen4
  --reasoning-parser qwen4
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --tensor-parallel-size 1
  --max-model-len "$MLEN"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED"
  --gpu-memory-utilization "$UTIL"
  --enable-prefix-caching
  --language-model-only
  --host 0.0.0.0
  --port "$PORT"
)

if [ "$STATETIER" = "1" ]; then
  ARGS+=(--additional-config '{"statetier_config":{"enabled":true}}')
fi

if [ "$EAGER" = "1" ]; then
  ARGS+=(--enforce-eager)
else
  ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}')
fi

# shellcheck disable=SC2086
nohup "$PY_BIN" "${ARGS[@]}" $EXTRA_ARGS > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "${LOG_DIR}/${NAME}.pid"
echo "Launched $NAME (PID=$PID STATETIER=$STATETIER EAGER=$EAGER UTIL=$UTIL MAX_SEQS=$MAX_SEQS PORT=$PORT DEVICE=$DEVICE)"
echo "PYTHONPATH=$PYTHONPATH"
echo "Log: $LOG"
