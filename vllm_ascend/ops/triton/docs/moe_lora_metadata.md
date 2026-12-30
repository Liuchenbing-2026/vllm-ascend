# moe_lora_metadata

## Description

- **Function**: Fuses per-layer Ascend MoE LoRA routing metadata and active-row quantized MoE LoRA compute (`dynamic_quant`, `w13 LoRA + SwiGLU + dynamic_quant`, and `w2 LoRA expand+add`) into persistent 48-AIV-core Triton kernels.
- **Formulas**:
    - `build_allgather_moe_lora_indices`: For every flat `(token, k)` index `i` with `0 <= dst = expanded_row_idx[i] < num_rows`:
    - `expert_out[dst] = topk_ids[i] - ep_offset`
    - `lora_out[dst] = token_lora_indices[i // top_k]` when `i // top_k < num_token_lora`, else `-1`
    - `active = (0 <= lora_id < num_slots) & (0 <= expert_id < num_experts) & (adapter_enabled[lora_id] != 0)`
    - `per_expert_out[dst] = lora_id * num_experts + expert_id` if `active` else `-1`
    - Optional `shared_out[dst] = lora_id` if `active` else `-1`
    - Optional `expand_2x_out[2*dst] = 2 * base`, `expand_2x_out[2*dst + 1] = 2 * base + 1` if `active` else `-1`
    - `build_moe_lora_indices_inplace`: Sequential 1D version for AlltoAll EP and direct `add_lora_fused_moe` calls (no prior `fill_(-1)` needed).
    - `scatter_permute_lora_indices`: For `0 <= dst = rev_perm[i] < num_rows`, `out[dst] = src[i // top_k]` when `i // top_k < num_src`, else `-1` (replaces `repeat_interleave + argsort + gather`).
    - `moe_lora_active_dynamic_quant`: Persistent 1-pass UB per-row dynamic INT8 quantization over `0 <= row < active_rows = sum(group_list)` for `hidden_size <= 8192` (with multi-tile fallback for `> 8192`), skipping inactive off-rank AllGather EP tail rows.
    - `moe_lora_active_swiglu_dynamic_quant`: Persistent 1-pass UB SwiGLU + dynamic INT8 quantization over `0 <= row < active_rows` for `inter_size <= 4096` (with multi-tile fallback for `> 4096`), returning `(act_out, q_out, scale_out)` without reloading `act_out` from HBM.
    - `moe_lora_w13_shrink_expand_swiglu_dynamic_quant`: Single-launch persistent 48-core decode kernel fusing 2-slice `w13` LoRA shrink (`s0 = x @ A0[slot]^T`, `s1 = x @ A1[slot]^T` in FP32), `w13` LoRA expand (`gate += s0 @ B0[slot]^T`, `up += s1 @ B1[slot]^T` rounded to `gate_up.dtype` before SwiGLU to match unfused semantics), optional `swiglu_limit` clamping, SwiGLU, and dynamic INT8 quantization with zero HBM writeback/reload of `gate_up`.
    - `moe_lora_w13_expand_swiglu_dynamic_quant`: Single-pass UB prefill kernel consuming FP32 AI Cube `npu_grouped_matmul` `w13` shrink output `[active_rows, 2*rank]` and fusing 2-slice `w13` LoRA expand (with `gate_up.dtype` rounding boundary) + SwiGLU + dynamic INT8 quantization with zero `gate_up` HBM writeback.
    - `moe_lora_w2_expand_add`: Persistent 48-core 2D-parallel (`row x N-tile`) active-row `w2` LoRA expand + in-place residual add consuming FP32 AI Cube `npu_grouped_matmul` `w2` shrink output `[active_rows, rank]`.
    - `moe_lora_w2_shrink_expand_add`: Single-launch persistent 48-core active-row decode kernel fusing `w2` LoRA shrink + expand + in-place residual add with zero FP32 HBM round-trip and zero inactive-row scanning for `est_tokens < 128` or multi-LoRA batches.
- **Supported modes**: Atlas A3 in both Eager and ACLGraph capture/replay (`FULL_DECODE_ONLY`).

## Parameters

| Parameter | Input/Output | Description | Data type |
| --- | --- | --- | --- |
| `expanded_row_idx` / `rev_perm` | Input | Original-to-sorted row destination indices `[num_rows]` | int32 / int64 |
| `topk_ids` / `expert_ids` | Input | Routed expert IDs `[num_rows]` | int32 / int64 |
| `token_lora_indices` / `token_lora_mapping` | Input | Per-token or per-row LoRA slot IDs (`-1` inactive) | int32 / int64 |
| `adapter_enabled` | Input | Per-slot adapter enable flags `[num_slots]` | int32 / int64 / bool |
| `group_list` | Input | Per-expert token counts (`group_list_type=1`) or prefix sums (`group_list_type=0`) bounding `active_rows` | int32 / int64 |
| `expert_out`, `lora_out`, `per_expert_out`, `shared_out`, `expand_2x_out` | Output (in-place) | Preallocated fixed-address int64 workspace slices | int64 |
| `hidden_states`, `gate_up` | Input | Routed activations `[num_rows, D]` | float16 / bfloat16 |
| `shrink_out` | Input | Grouped FP32 shrink activations `[active_rows, K]` | float32 |
| `lora_a0`, `lora_a1`, `lora_b0`, `lora_b1`, `lora_b` | Input | 3D/4D LoRA weight slices (strided views over packed `w13` weights supported) | float16 / bfloat16 |
| `act_out`, `q_out`, `scale_out`, `down_out` | Output | Activated BF16/FP16 `[num_rows, I]`, quantized INT8 `[num_rows, D]`, FP32 scale `[num_rows]`, or in-place `down_out` | float16 / bfloat16 / int8 / float32 |

## Origin and Differences

- **Origin**: Ascend-native persistent 48-AIV-core Triton kernels authored for Atlas A3 MoE LoRA routing metadata and active-row quantized MoE LoRA execution (`vllm_ascend/lora/fused_moe.py`, `vllm_ascend/lora/quant_moe.py`).
- **Differences from unfused path**: Replaces multi-launch index scatter/sort, full-buffer dynamic quantization over inactive off-rank EP tail rows, and separate `w13`/`w2` LoRA shrink+expand+SwiGLU+quant launches with active-row-bounded persistent Triton kernels that keep intermediate activations in AI Vector UB.

## Constraints

- When `group_list` is omitted, callers of `build_allgather_moe_lora_indices` must pre-fill output slices with `-1` so off-rank EP tail rows remain `-1`; when `group_list` (`<= 512` local experts) is supplied, the kernel clears the disjoint tail `[active_rows, num_rows)` directly in the same launch.
- Index inputs must be `int32` or `int64` on the same NPU device; `adapter_enabled` must be `int32`, `int64`, or `bool`.
- Direct calls to `moe_lora_w13_*` validate `rank in {1, 2, 4, 8, 16}`, `inter_size <= 2048`, and `next_power_of_2(inter_size) * rank <= 16384` (verified on Atlas A3 for DeepSeek-V4.1 `inter_size=2048, rank=8`) and raise `ValueError` for unsupported shapes. Production callers in `vllm_ascend/lora/quant_moe.py` check eligibility up front and fall back automatically to unfused `moe_lora_apply_w13` + `moe_lora_active_swiglu_dynamic_quant`.

## Warmup

- `register_moe_lora_triton_warmup(model_runner)` registers the active `AscendTritonJitKernel` compile keys into the shared `JitWarmupRegistry` inside `vllm_ascend/model_executor/warmup/kernel_warmup.py` before ACLGraph capture when `lora_config` is enabled on Atlas A3.

## Test Cases

```bash
# CPU unit tests
pytest -sv tests/ut/ops/triton/test_moe_lora_metadata.py
# Single-card NPU E2E precision, dispatch, warmup & NPUGraph tests
pytest -sv tests/e2e/pull_request/one_card/lora/test_moe_lora_triton_ops.py
```
