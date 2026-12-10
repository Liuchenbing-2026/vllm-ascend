# Small-M UB-Resident MoE Routing & Token Unpermute

## Overview

`vllm_ascend/ops/triton/moe_small_m_routing.py` provides two zero-atomic, UB-resident Triton kernels for `EP == 1` (`TokenDispatcherWithAllGather`) small-batch MoE decode across Atlas A2 and Atlas A5:

- `small_m_moe_init_routing`: replaces `torch_npu.npu_moe_init_routing_v2` using a token-vectorized rank-and-scatter kernel that loads and quantizes each token once before scattering across its `top_k` expert destinations. Supports unquantized BF16/FP16 (`quant_mode == -1`), fused per-token symmetric dynamic INT8 quantization (`quant_mode == 1`, `hidden_size <= 2048`), and bit-exact fused OCP MXFP8 (`float8_e4m3fn` + `float8_e8m0fnu`, `quant_mode == 3`, `hidden_size % 64 == 0` on MXFP8-capable devices).
- `small_m_moe_token_unpermute`: replaces `torch_npu.npu_moe_token_unpermute` on Atlas A5 (`M <= 16`) with contiguous 2048-element hidden-row DMA and FP32 accumulation.

## Motivation

During small-batch MoE decode (e.g., Qwen4-35B-A3B `E=256, top_k=8, H=2048`), `aclnnMoeInitRoutingV3` launches a full-chip multi-core sort with cross-core synchronization barriers (`~10.8–17.4 us/layer` across `M=1..32`, accounting for `~4.6%–5.6%` of total decode time on W4A8MXFP). Eliminating global sort barriers via vectorized UB rank counting and quantizing each token once cuts routing latency by `2.49x–3.70x` on Atlas A5 across `quant_mode in (-1, 1, 3)` and `1.82x–3.01x` on Atlas A2, while contiguous-row unpermute speeds up `M=1..16` by `1.26x–1.77x` on Atlas A5.

## Hardware-Profile-Driven Asymmetric Caps & Guards

Dispatched only when **all** guards pass:

1. `HAS_TRITON` is True, `VLLM_BATCH_INVARIANT` is False, and `enable_super_kernel` is False.
2. `EP == 1` AllGather path: `expert_map is None`, `global_redundant_expert_num == 0`, `num_local_experts == num_experts <= 512`, `quant_mode in (-1, 1, 3)`, `dynamic_scale is None`, `not has_lora_active`, `bias is None`, `hidden_size <= 2048` for `quant_mode == 1`, and `WeightFormat.MXFP8 in profile.native_weight_formats`, `act_quant_type in (None, torch.float8_e4m3fn)`, `hidden_size % 64 == 0` (even E8M0 scale column count for `maybe_normalize_mxfp_scale_layout`) for `quant_mode == 3`.
3. Measured hardware-profile caps (`0` disables the fast path on unvalidated chips such as A3 / A6 / Atlas 300I DUO):
   - **Atlas A5**: `small_m_moe_init_routing_max_tokens = 16`, `small_m_moe_unpermute_max_tokens = 16`.
   - **Atlas A2**: `small_m_moe_init_routing_max_tokens = 8`, `small_m_moe_unpermute_max_tokens = 0` (`aclnnMoeTokenUnpermute` is faster at `M >= 2` on A2).

## Dynamic Shapes & Zero Recompilation

`num_pairs`, `num_experts`, `hidden_size`, `num_permuted_rows`, and all row strides are marked `do_not_specialize`. Compile-time constants (`TOP_K`, `BLOCK_K`, `QUANT_MODE`, `BLOCK_H`, and tensor dtypes) are fixed per model configuration; once compiled during startup ACLGraph capture (or the first small-M decode step in eager mode), varying decode batch sizes incur `0` additional JIT recompilations and preserve full `NPUGraph` capture/replay compatibility.

## Verification

- **Unit tests**: `tests/ut/ops/fused_moe/test_moe_small_m_routing.py`, `tests/ut/device/test_hardware_profile.py`.
- **NPU nightly tests**: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_small_m_routing_npu.py` (bit-exact `quant_mode=-1`, `quant_mode=1` dynamic INT8 parity, bit-exact `quant_mode=3` MXFP8 BF16/FP16 parity, NPUGraph replay, and `serving_recompiles == 0` on A2 and A5).
