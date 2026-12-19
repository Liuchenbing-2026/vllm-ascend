# moe_lora_metadata

## Description

- **Function**: Fuses per-layer Ascend MoE LoRA routing and combined `(lora_slot, expert_id)` index construction into single-launch 1D-DMA Triton kernels writing directly into preallocated fixed-address workspaces.
- **Formulas**:
  - `build_allgather_moe_lora_indices`: For every flat `(token, k)` index `i` with `0 <= dst = expanded_row_idx[i] < num_rows`:
    - `expert_out[dst] = topk_ids[i] - ep_offset`
    - `lora_out[dst] = token_lora_indices[min(i // top_k, num_token_lora - 1)]` (or `-1` when empty)
    - `active = (0 <= lora_id < num_slots) & (0 <= expert_id < num_experts) & (adapter_enabled[lora_id] != 0)`
    - `per_expert_out[dst] = lora_id * num_experts + expert_id` if `active` else `-1`
    - Optional `shared_out[dst] = lora_id` if `active` else `-1`
    - Optional `expand_2x_out[2*dst] = 2 * base`, `expand_2x_out[2*dst + 1] = 2 * base + 1` if `active` else `-1`
  - `build_moe_lora_indices_inplace`: Sequential 1D version for AlltoAll EP and direct `add_lora_fused_moe` calls (no prior `fill_(-1)` needed).
  - `scatter_permute_lora_indices`: For `0 <= dst = rev_perm[i] < num_rows`, `out[dst] = src[min(i // top_k, num_src - 1)]` (replaces `repeat_interleave + argsort + gather`).
- **Supported modes**: Atlas A2, Atlas A3, and Atlas A5 in both Eager and ACLGraph capture/replay (`FULL_DECODE_ONLY`).

## Parameters

| Parameter | Input/Output | Description | Data type |
| --- | --- | --- | --- |
| `expanded_row_idx` / `rev_perm` | Input | Original-to-sorted row destination indices `[num_rows]` | int32 / int64 |
| `topk_ids` / `expert_ids` | Input | Routed expert IDs `[num_rows]` | int32 / int64 |
| `token_lora_indices` / `token_lora_mapping` | Input | Per-token or per-row LoRA slot IDs (`-1` inactive) | int32 / int64 |
| `adapter_enabled` | Input | Per-slot adapter enable flags `[num_slots]` | int32 / int64 / bool |
| `group_list` | Input (optional) | Per-expert token counts (`group_list_type=1`) or prefix sums (`group_list_type=0`); enables disjoint in-kernel tail `-1` clearing so callers skip `meta_buf.fill_(-1)` | int32 / int64 |
| `expert_out`, `lora_out`, `per_expert_out`, `shared_out`, `expand_2x_out` | Output (in-place) | Preallocated fixed-address int64 workspace slices | int64 |
| `top_k`, `ep_offset`, `num_experts`, `num_slots` | Runtime scalars (`do_not_specialize`) | Dynamic routing parameters (0 runtime recompilations) | int |
| `WRITE_SHARED`, `WRITE_EXPAND_2X`, `EXPAND_2X_SHARED`, `USE_TAIL_CLEAR`, `BLOCK_SIZE` | Compile-time attributes | Output switches and tile size (`BLOCK_SIZE = 64`) | bool / int |

## Constraints

- When `group_list` is omitted, callers of `build_allgather_moe_lora_indices` must pre-fill output slices with `-1` so off-rank EP tail rows remain `-1`; when `group_list` (`<= 512` local experts) is supplied, the kernel clears the disjoint tail `[active_rows, num_rows)` directly in the same launch.
- Index inputs must be `int32` or `int64` on the same NPU device.
- `BLOCK_SIZE = 64` keeps UB usage compact (`<< 192 KiB`) while exposing high AI Vector core parallelism for small-M decode.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_lora_metadata.py
```
