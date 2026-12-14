#!/bin/bash
# Launch Qwen4-35B-A3B (TP=2, FULL_DECODE_ONLY ACLGraph) on Ascend 910B4-1
# using unmodified upstream vLLM inside quay.io/ascend/vllm-ascend:nightly-main
# with ONLY this vllm-ascend repository mounted.
#
# Usage:
#   # Baseline (align mode, FP32 checkpoints):
#   STATETIER=0 NAME=qwen4-bl DEVICES=4,5 bash tools/statetier/run_qwen4.sh
#   # StateTier (Run Exact FP32, Rest Compressed 4:1 INT8):
#   STATETIER=1 NAME=qwen4-st DEVICES=4,5 bash tools/statetier/run_qwen4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

IMG=${IMG:-quay.io/ascend/vllm-ascend:nightly-main}
SRC=${SRC:-/data2/Qwen4-35B-A3B}
NAME=${NAME:-qwen4-st}
PORT=${PORT:-8035}
DEVICES=${DEVICES:-4,5}
MLEN=${MLEN:-32768}
MAX_SEQS=${MAX_SEQS:-64}
MAX_BATCHED=${MAX_BATCHED:-4096}
UTIL=${UTIL:-0.90}
EAGER=${EAGER:-0}
MTP=${MTP:-0}
STATETIER=${STATETIER:-1}
EXTRA_ARGS=${EXTRA_ARGS:-""}
LOG_DIR=${LOG_DIR:-/data2/statetier_work/logs}
CACHE_DIR=${CACHE_DIR:-/data2/statetier_work/cache}
LOG="${LOG_DIR}/${NAME}.log"

mkdir -p "$LOG_DIR" "${CACHE_DIR}/root_cache" "${CACHE_DIR}/root_triton"

CMD="vllm serve $SRC --served-model-name qwen4-35b-a3b --trust-remote-code \
  --tokenizer-mode qwen4 --reasoning-parser qwen4 \
  --enable-auto-tool-choice --tool-call-parser qwen4 \
  --tensor-parallel-size 2 --max-model-len $MLEN --max-num-seqs $MAX_SEQS \
  --max-num-batched-tokens $MAX_BATCHED --gpu-memory-utilization $UTIL \
  --enable-prefix-caching --language-model-only --host 0.0.0.0 --port $PORT"

if [ "$STATETIER" = "1" ]; then
  CMD="$CMD --additional-config '{\"statetier_config\":{\"enabled\":true}}'"
fi

if [ "$EAGER" = "1" ]; then
  CMD="$CMD --enforce-eager"
else
  CMD="$CMD --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"
fi

if [ "$MTP" = "1" ]; then
  CMD="$CMD --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}'"
fi

if [ -n "$EXTRA_ARGS" ]; then
  CMD="$CMD $EXTRA_ARGS"
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --net=host --ipc=host --runtime ascend \
  -e ASCEND_VISIBLE_DEVICES="$DEVICES" \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /data2:/data2 \
  -v "${REPO_ROOT}:/vllm-workspace/vllm-ascend" \
  -v "${CACHE_DIR}/root_cache:/root/.cache" \
  -v "${CACHE_DIR}/root_triton:/root/.triton" \
  -e HCCL_IF_IP=127.0.0.1 \
  -e OMP_NUM_THREADS=1 \
  -e OMP_PROC_BIND=false \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e HCCL_BUFFSIZE=1024 \
  -e HCCL_OP_EXPANSION_MODE=AIV \
  -e TASK_QUEUE_ENABLE=1 \
  -e VLLM_SERVER_DEV_MODE=1 \
  "$IMG" \
  bash -lc "$CMD > $LOG 2>&1"

echo "Launched $NAME (STATETIER=$STATETIER EAGER=$EAGER MTP=$MTP UTIL=$UTIL MAX_SEQS=$MAX_SEQS PORT=$PORT DEVICES=$DEVICES)"
echo "Mounted vllm-ascend: $REPO_ROOT (upstream vLLM unmodified)"
echo "Log: $LOG"
