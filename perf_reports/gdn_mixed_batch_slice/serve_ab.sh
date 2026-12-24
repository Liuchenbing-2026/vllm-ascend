#!/usr/bin/env bash
# A/B server for the GDN mixed-batch slicing change.
# Mirrors /data01/models/start_qwen4_tp2_c45.sh (Qwen4-35B-A3B BF16 TP2 + MTP-3),
# with a shorter context so both servers start quickly.
set -e
export VLLM_USE_MODELSCOPE=True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=${CARDS}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

CUSTOM=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom
OPS_RUN=/vllm-workspace/vllm-ascend/csrc/build/cann-ops-transformer-custom_linux-aarch64.run
if [ ! -f "$CUSTOM/vendors/custom_transformer/op_api/lib/libcust_opapi.so" ]; then
    echo "[start] installing custom ops from $OPS_RUN"
    find "$CUSTOM" -mindepth 1 -maxdepth 1 ! -name '.gitkeep' -exec rm -rf -- {} +
    bash "$OPS_RUN" --install-path="$CUSTOM" --install-for-all
fi
source "$CUSTOM/vendors/custom_transformer/bin/set_env.bash"

exec vllm serve /data01/models/Qwen4-35B-A3B \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --served-model-name qwen4-35b \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --max-model-len 32768 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}'
