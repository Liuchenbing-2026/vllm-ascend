# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import random
from collections import Counter
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.config import CUDAGraphMode

from vllm_ascend.lora import fused_moe as fm_mod
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoEWithLoRA,
    _recover_moe_lora_routing_allgather,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    postprocess_lora_indices,
    preprocess_lora_indices,
)
from vllm_ascend.lora.punica_npu import (
    PunicaWrapperNPU,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
)
from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod


def _make_wrapper(
    *,
    max_num_batched_tokens: int = 128,
    max_loras: int = 1,
    max_lora_rank: int = 8,
    lora_dtype: torch.dtype = torch.bfloat16,
    is_prefill: bool = False,
    no_lora: bool = False,
) -> PunicaWrapperNPU:
    wrapper = PunicaWrapperNPU.__new__(PunicaWrapperNPU)
    wrapper._max_num_batched_tokens = max_num_batched_tokens
    wrapper.device = torch.device("cpu")
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper._use_torch_ops = False
    wrapper._lora_delta_buffers = {}
    wrapper.lora_config = SimpleNamespace(
        max_loras=max_loras,
        max_lora_rank=max_lora_rank,
        fully_sharded_loras=False,
        lora_dtype=lora_dtype,
    )
    wrapper._single_lora_slot = max_loras == 1
    wrapper._single_lora_mask = torch.ones((max_num_batched_tokens, 1), dtype=lora_dtype) if max_loras == 1 else None
    wrapper._single_lora_all_active_tokens = 0
    wrapper._lora_shrink_buffers = {}
    wrapper._lora_triton_workspaces = {}
    wrapper._moe_lora_shrink_buffers = {}
    wrapper._moe_lora_meta_buffers = {}
    wrapper._dense_lora_shrink_buffers = {}
    wrapper._graph_pinned_buffers = set()
    wrapper._replay_token_lora_indices = None
    wrapper._replay_single_lora_mask = None
    wrapper._token_lora_indices = torch.zeros(max_num_batched_tokens, dtype=torch.long)
    wrapper._sampler_indices = torch.zeros(max_num_batched_tokens, dtype=torch.long)
    wrapper._seq_start_locs = torch.zeros(8, dtype=torch.long)
    wrapper._seq_lengths = torch.zeros(8, dtype=torch.long)
    wrapper._lora_indices_per_batch = torch.zeros(8, dtype=torch.long)
    wrapper.indices_len = [0, 0, 0, 0]
    wrapper.batch_size = -1
    wrapper.max_length = 0
    wrapper.token_nums = 0
    wrapper.active_lora_slots = None
    wrapper.bgmv_shrink = lora_ops.bgmv_shrink
    wrapper.bgmv_expand = lora_ops.bgmv_expand
    wrapper.bgmv_expand_slice = lora_ops.bgmv_expand_slice
    wrapper.sgmv_shrink = lora_ops.sgmv_shrink
    wrapper.sgmv_expand = lora_ops.sgmv_expand
    wrapper.sgmv_expand_slice = lora_ops.sgmv_expand_slice
    if max_loras == 1:
        wrapper._init_preallocated_dense_workspaces(torch.device("cpu"), lora_dtype)
    return wrapper


def _ascendc_bgmv_shrink_sim(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    scaling: float = 1.0,
):
    """Exact CPU simulator of AscendC bgmv_shrink (overwrites active rows, skips < 0)."""
    for row in range(inputs.size(0)):
        idx = int(lora_indices_tensor[row].item())
        if idx < 0:
            continue
        w = lora_a_weights[idx]
        if w.ndim == 3:
            w = w[0]
        output_tensor[row] = (inputs[row].float() @ w.float().T) * scaling
    return output_tensor


def _ascendc_bgmv_expand_slice_sim(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    slice_offset: int,
    slice_size: int,
    add_inputs: bool = True,
):
    """Exact CPU simulator of AscendC bgmv_expand (skips < 0 rows without reading inputs)."""
    for row in range(inputs.size(0)):
        idx = int(lora_indices_tensor[row].item())
        if idx < 0:
            continue
        w = lora_b_weights[idx]
        if w.ndim == 3:
            w = w[0]
        delta = (inputs[row].float() @ w[:slice_size].float().T).to(output_tensor.dtype)
        if add_inputs:
            output_tensor[row, slice_offset : slice_offset + slice_size] += delta
        else:
            output_tensor[row, slice_offset : slice_offset + slice_size] = delta
    return output_tensor


class _OpCounterMode(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[func._overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


def test_hbm_workspace_bound_formula_for_dsv41() -> None:
    # Exact DeepSeek-V4.1 TP=8, EP=8, top_k=6, local_experts=48, rank=8, 2 slices.
    rows = compute_moe_lora_workspace_rows(
        max_num_batched_tokens=4096,
        top_k=6,
        local_num_experts=48,
        tp_size=8,
        ep_size=8,
        pcp_size=1,
        rank=8,
        num_slices=2,
    )
    assert rows == 4096 * 8 * 6  # 196,608 rows
    shrink_b, meta_b = estimate_moe_lora_workspace_bytes(rows, rank=8, num_slices=2)
    assert shrink_b == 196_608 * 16 * 4  # 12.00 MiB
    assert meta_b == 196_608 * 6 * 8  # 9.00 MiB

    # Huge max_num_batched_tokens caps conservative EP scaling and falls back to exact DP=1 bound.
    huge_rows = compute_moe_lora_workspace_rows(
        max_num_batched_tokens=131072,
        top_k=6,
        local_num_experts=48,
        tp_size=8,
        ep_size=8,
        rank=8,
        num_slices=2,
    )
    assert huge_rows == 131072 * 6


def test_graph_capture_replay_workspace_address_stability_and_dirty_row_isolation() -> None:
    wrapper = _make_wrapper(max_num_batched_tokens=32, max_loras=1, max_lora_rank=8)
    shrink_bytes, meta_bytes = wrapper.preallocate_moe_lora_workspace(max_rows=64, rank=8, num_slices=2)
    assert shrink_bytes == 64 * 16 * 4
    assert meta_bytes == 64 * 6 * 8

    pinned_shrink_ptr = wrapper._moe_lora_shrink_buffers[torch.device("cpu")].data_ptr()
    pinned_meta_ptr = wrapper._moe_lora_meta_buffers[torch.device("cpu")].data_ptr()
    pinned_dense_ptr = wrapper._dense_lora_shrink_buffers[(torch.device("cpu"), torch.bfloat16)].data_ptr()
    pinned_triton_ptr = wrapper._lora_triton_workspaces[8].data_ptr()

    # Capture + multiple replays must preserve exact data_ptr() with zero realloc.
    with patch.object(wrapper, "_is_capturing", return_value=True):
        s1 = wrapper._get_moe_lora_shrink_buffer(12, 16, torch.device("cpu"))
        s2 = wrapper._get_moe_lora_shrink_buffer(24, 8, torch.device("cpu"))
        m1 = wrapper._get_moe_lora_meta_buffer(64 * 6, torch.device("cpu"))
        d1 = wrapper._get_dense_shrink_buffer(16, 8, torch.bfloat16, torch.device("cpu"))
        t1 = lora_ops._get_lora_triton_workspace(wrapper, 8, torch.device("cpu"))
        assert s1.data_ptr() == pinned_shrink_ptr
        assert s2.data_ptr() == pinned_shrink_ptr
        assert m1.data_ptr() == pinned_meta_ptr
        assert d1.data_ptr() == pinned_dense_ptr
        assert t1.data_ptr() == pinned_triton_ptr

    # Oversized eager batch AFTER capture must NEVER replace or free graph-pinned buffers.
    with patch.object(wrapper, "_is_capturing", return_value=False):
        overflow = wrapper._get_moe_lora_shrink_buffer(128, 16, torch.device("cpu"))
        assert overflow.shape == (128, 16)
        assert wrapper._moe_lora_shrink_buffers[torch.device("cpu")].data_ptr() == pinned_shrink_ptr

    # Dirty-row isolation: poison entire shrink workspace with NaN, then run AscendC semantics
    # on a mixed active/inactive batch; inactive rows must stay bit-exact without zero_().
    wrapper._moe_lora_shrink_buffers[torch.device("cpu")].fill_(float("nan"))
    torch.manual_seed(17)
    num_rows, hidden, inter, rank, experts = 10, 32, 12, 8, 4
    packed_a = torch.randn(1, experts, 2, rank, hidden, dtype=torch.bfloat16)
    packed_b = torch.randn(1, experts, 2, inter, rank, dtype=torch.bfloat16)
    w13_a = (packed_a[:, :, 0], packed_a[:, :, 1])
    w13_b = (packed_b[:, :, 0], packed_b[:, :, 1])
    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16)
    y_base = torch.randn(num_rows, 2 * inter, dtype=torch.bfloat16)
    y = y_base.clone()
    eids = torch.tensor([0, 3, 1, 2, 0, -1, 3, 1, 2, 0], dtype=torch.long)
    mapping = torch.tensor([0, -1, 0, -1, 0, 0, -1, 0, 0, -1], dtype=torch.long)
    enabled = torch.tensor([1], dtype=torch.int32)

    with (
        patch.object(lora_ops, "bgmv_shrink", side_effect=_ascendc_bgmv_shrink_sim),
        patch.object(lora_ops, "bgmv_expand_slice", side_effect=_ascendc_bgmv_expand_slice_sim),
    ):
        wrapper.bgmv_shrink = lora_ops.bgmv_shrink
        wrapper.bgmv_expand_slice = lora_ops.bgmv_expand_slice
        wrapper.add_lora_fused_moe(
            y,
            x,
            w13_a,
            w13_b,
            expert_ids=eids,
            adapter_enabled=enabled,
            token_lora_mapping=mapping,
            lora_a_packed=packed_a,
            lora_b_packed=packed_b,
        )

    assert not torch.isnan(y).any() and not torch.isinf(y).any()
    for r in range(num_rows):
        if mapping[r].item() < 0 or eids[r].item() < 0:
            torch.testing.assert_close(y[r], y_base[r], atol=0.0, rtol=0.0)
        else:
            e = int(eids[r].item())
            d0 = (x[r].float() @ w13_a[0][0, e].float().T) @ w13_b[0][0, e].float().T
            d1 = (x[r].float() @ w13_a[1][0, e].float().T) @ w13_b[1][0, e].float().T
            expected = y_base[r].float() + torch.cat((d0, d1), dim=0)
            torch.testing.assert_close(y[r].float(), expected, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("shared_a", [False, True])
@pytest.mark.parametrize("max_loras", [1, 3])
@pytest.mark.parametrize("mul_routed_weight", [False, True])
def test_fused_2slice_w13_matches_unfused_reference(shared_a: bool, max_loras: int, mul_routed_weight: bool) -> None:
    torch.manual_seed(23 + int(shared_a) + max_loras * 10 + int(mul_routed_weight) * 100)
    num_rows, hidden, inter, rank, num_experts = 18, 48, 16, 8, 6
    a_experts = 1 if shared_a else num_experts
    packed_a = torch.randn(max_loras, a_experts, 2, rank, hidden, dtype=torch.bfloat16)
    packed_b = torch.randn(max_loras, num_experts, 2, inter, rank, dtype=torch.bfloat16)
    # Zero out upper half of rank to also exercise partial-rank adapters (r=4 inside max_rank=8).
    packed_a[..., 4:, :] = 0
    packed_b[..., :, 4:] = 0
    w13_a = (packed_a[:, :, 0], packed_a[:, :, 1])
    w13_b = (packed_b[:, :, 0], packed_b[:, :, 1])
    assert w13_a[0].data_ptr() == packed_a.data_ptr()
    assert w13_b[0].data_ptr() == packed_b.data_ptr()

    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16)
    y_init = torch.randn(num_rows, 2 * inter, dtype=torch.bfloat16)
    eids = torch.randint(-1, num_experts + 1, (num_rows,), dtype=torch.long)
    mapping = torch.randint(-1, max_loras + 1, (num_rows,), dtype=torch.long)
    enabled = torch.tensor([1 if i != 1 else 0 for i in range(max_loras)], dtype=torch.int32)
    weights = torch.rand(num_rows, dtype=torch.float32) if mul_routed_weight else None

    w_fused = _make_wrapper(max_loras=max_loras, max_lora_rank=rank)
    w_unfused = _make_wrapper(max_loras=max_loras, max_lora_rank=rank)
    shrink_calls = {"fused": 0, "unfused": 0}
    expand_calls = {"fused": 0, "unfused": 0}

    def _make_counted(tag: str):
        def _s(*args, **kwargs):
            shrink_calls[tag] += 1
            return _ascendc_bgmv_shrink_sim(*args, **kwargs)

        def _e(*args, **kwargs):
            expand_calls[tag] += 1
            return _ascendc_bgmv_expand_slice_sim(*args, **kwargs)

        return _s, _e

    w_fused.bgmv_shrink, w_fused.bgmv_expand_slice = _make_counted("fused")
    w_unfused.bgmv_shrink, w_unfused.bgmv_expand_slice = _make_counted("unfused")

    y_fused = y_init.clone()
    y_unfused = y_init.clone()
    w_fused.add_lora_fused_moe(
        y_fused,
        x,
        w13_a,
        w13_b,
        topk_weights=weights,
        expert_ids=eids,
        adapter_enabled=enabled,
        mul_routed_weight=mul_routed_weight,
        token_lora_mapping=mapping,
        lora_a_packed=packed_a,
        lora_b_packed=packed_b,
    )
    w_unfused.add_lora_fused_moe(
        y_unfused,
        x,
        w13_a,
        w13_b,
        topk_weights=weights,
        expert_ids=eids,
        adapter_enabled=enabled,
        mul_routed_weight=mul_routed_weight,
        token_lora_mapping=mapping,
    )

    # Fused 2-slice w13 cuts BOTH bgmv_shrink AND bgmv_expand launches exactly in half (2 -> 1).
    assert shrink_calls == {"fused": 1, "unfused": 2}
    assert expand_calls == {"fused": 1, "unfused": 2}
    torch.testing.assert_close(y_fused, y_unfused, atol=0.0, rtol=0.0)


def test_allgather_and_all2all_scatter_routing_400_randomized_equivalence() -> None:
    rng = random.Random(20261215)
    for case in range(400):
        num_tokens = rng.randint(1, 24)
        top_k = rng.choice([1, 2, 4, 6])
        ep_size = rng.choice([1, 2, 4, 8])
        local_experts = rng.choice([2, 4, 8, 16])
        ep_rank = rng.randrange(ep_size)
        ep_offset = ep_rank * local_experts
        num_rows = num_tokens * top_k
        total_experts = ep_size * local_experts

        topk_ids = torch.tensor(
            [[rng.randrange(total_experts) for _ in range(top_k)] for _ in range(num_tokens)],
            dtype=torch.long,
        )
        # Simulate npu_moe_init_routing: local expert entries get dense dst [0..n_active-1], off-rank get -1.
        local_positions = [
            i for i in range(num_rows) if ep_offset <= int(topk_ids.reshape(-1)[i].item()) < ep_offset + local_experts
        ]
        perm_dst = list(range(len(local_positions)))
        rng.shuffle(perm_dst)
        expanded_list = [-1] * num_rows
        for flat_i, dst_i in zip(local_positions, perm_dst, strict=True):
            expanded_list[flat_i] = dst_i
        expanded_row_idx = torch.tensor(expanded_list, dtype=torch.int32)

        if case % 25 == 0 and ep_size == 1:
            token_lora = torch.empty((0,), dtype=torch.long)
        else:
            token_lora = torch.tensor([rng.choice([-1, 0, 1, 2]) for _ in range(num_tokens)], dtype=torch.long)

        ctx = SimpleNamespace(
            use_ep=ep_size > 1,
            ep_rank=ep_rank,
            local_num_experts=local_experts,
            top_k=top_k,
            replicated_batch=True,
            gathered_lora_indices=token_lora,
            punica_wrapper=SimpleNamespace(token_lora_indices=token_lora),
        )

        # Reference legacy argsort implementation.
        flat_exp = expanded_row_idx.reshape(-1)
        exp_f = torch.where(flat_exp >= 0, flat_exp, torch.full_like(flat_exp, num_rows)).to(torch.float32)
        inv_perm = torch.argsort(exp_f)
        active_ref = flat_exp[inv_perm] >= 0
        e_ref = topk_ids.reshape(-1)[inv_perm].to(torch.long) - (ep_offset if ep_size > 1 else 0)
        orig_tok = inv_perm // top_k
        if token_lora.numel() == 0:
            l_ref = torch.full_like(orig_tok, -1)
        else:
            l_ref = token_lora[orig_tok.clamp(max=token_lora.numel() - 1)]
        l_ref = torch.where(active_ref, l_ref, torch.full_like(l_ref, -1))

        with patch.object(fm_mod.torch, "argsort", side_effect=AssertionError("argsort must not be called")):
            e_got, l_got = _recover_moe_lora_routing_allgather(ctx, expanded_row_idx, topk_ids)

        n_active = len(local_positions)
        assert torch.equal(e_got[:n_active], e_ref[:n_active])
        assert torch.equal(l_got[:n_active], l_ref[:n_active])
        if n_active < num_rows:
            expected_tail_expert = 0 if ep_size > 1 else -1
            assert (e_got[n_active:] == expected_tail_expert).all()
            assert (l_got[n_active:] == -1).all()

        # Also validate AlltoAll preprocess/postprocess collision-free scatter equivalence.
        if token_lora.numel() > 0:
            perm = list(range(num_rows))
            rng.shuffle(perm)
            rev_perm = torch.tensor(perm, dtype=torch.int32)
            a2a_ctx = SimpleNamespace(split_lora_indices=token_lora)
            with patch.object(fm_mod.torch, "argsort", side_effect=AssertionError("argsort must not be called")):
                preprocess_lora_indices(a2a_ctx, topk_ids=topk_ids, reversed_permutation_mapping=rev_perm)
            ref_perm = token_lora.repeat_interleave(top_k)[torch.argsort(rev_perm.long())]
            assert torch.equal(a2a_ctx.permuted_lora_indices, ref_perm)

            perm2 = list(range(num_rows))
            rng.shuffle(perm2)
            rev_perm2 = torch.tensor(perm2, dtype=torch.int32)
            a2a_ctx.exchanged_lora_indices = ref_perm
            with patch.object(fm_mod.torch, "argsort", side_effect=AssertionError("argsort must not be called")):
                postprocess_lora_indices(a2a_ctx, reversed_permutation_mapping=rev_perm2)
            assert torch.equal(a2a_ctx.exchanged_lora_indices, ref_perm[torch.argsort(rev_perm2.long())])


@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("all_active", [True, False])
def test_dense_lora_matmul_2op_addmm_and_packed_b_equivalence(add_inputs: bool, all_active: bool) -> None:
    torch.manual_seed(31 + int(add_inputs) + 2 * int(all_active))
    m, k, n, r = 82, 64, 48, 8
    wrapper = _make_wrapper(max_num_batched_tokens=128, max_loras=1, max_lora_rank=r)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    y_init = torch.randn(m, n, dtype=torch.bfloat16)
    a = torch.randn(1, 1, r, k, dtype=torch.bfloat16)
    b = torch.randn(1, 1, n, r, dtype=torch.bfloat16)
    packed_b = b.transpose(-1, -2).contiguous()

    assert wrapper._single_lora_mask is not None
    if all_active:
        wrapper._single_lora_mask[:m].fill_(1)
        wrapper._single_lora_all_active_tokens = m
        mask_vec = torch.ones((m, 1), dtype=torch.bool)
    else:
        mask_vec = (torch.arange(m) % 3 != 0).unsqueeze(1)
        wrapper._single_lora_mask[:m].copy_(mask_vec.to(torch.bfloat16))
        wrapper._single_lora_all_active_tokens = 0

    y = y_init.clone()
    with _OpCounterMode() as counter:
        wrapper._lora_linear_matmul(y, x, (a,), (b,), 1.0, (n,), None, packed_b, add_inputs)

    # Compare against exact baseline 9ceb1e1a2c BF16 path (bit-exact or <= 1 BF16 ULP).
    x_ref = torch.where(mask_vec, x, x.new_zeros(()))
    shrink_ref = torch.matmul(x_ref, a[0, 0].transpose(0, 1))
    delta_ref = torch.matmul(shrink_ref, b[0, 0].transpose(0, 1))
    delta_ref = torch.where(mask_vec, delta_ref, delta_ref.new_zeros(()))
    expected = (y_init + delta_ref) if add_inputs else delta_ref
    torch.testing.assert_close(y, expected, atol=1e-2, rtol=1e-2)
    if not all_active:
        inactive_rows = ~mask_vec.squeeze(1)
        if add_inputs:
            torch.testing.assert_close(y[inactive_rows], y_init[inactive_rows], atol=0.0, rtol=0.0)
        else:
            assert (y[inactive_rows] == 0).all()

    if all_active:
        # All-active fast path: zero where/fill allocations!
        assert counter.counts["where"] == 0
    else:
        # Partial-active path: single x_masked where, ZERO second [M, N] delta where!
        assert counter.counts["where"] == 1
    assert counter.counts["mm"] == 2

    # Also verify NPU 2-op in-place mm/addmm dispatch path directly with mock NPU device property.
    class _NpuTagTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    y_npu = y_init.clone().as_subclass(_NpuTagTensor)
    shrink_npu = torch.empty((m, r), dtype=torch.bfloat16)
    with (
        patch.object(torch, "mm", wraps=torch.mm) as mock_mm,
        patch.object(torch, "addmm", wraps=torch.addmm) as mock_addmm,
    ):
        from vllm_ascend.lora.punica_npu import _apply_matmul_lora_slice

        _apply_matmul_lora_slice(
            y_npu,
            x if all_active else x_ref,
            a[0, 0],
            packed_b[0, 0],
            1.0,
            add_inputs,
            shrink_npu,
        )
    if add_inputs:
        assert mock_mm.call_count == 1
        assert mock_addmm.call_count == 1
    else:
        assert mock_mm.call_count == 2
        assert mock_addmm.call_count == 0


def test_bounded_decoder_replay_enabled_with_lora_and_restores_state() -> None:
    buffers = [torch.arange(6) + offset for offset in (0, 10, 20, 30)]
    wrapper = _make_wrapper(max_num_batched_tokens=16, max_loras=1, max_lora_rank=8, is_prefill=True)
    assert wrapper._single_lora_mask is not None
    wrapper._token_lora_indices[:6].copy_(torch.tensor([0, -1, 0, -1, 0, 0], dtype=torch.long))
    wrapper._single_lora_mask[:6].copy_(torch.tensor([[1], [0], [1], [0], [1], [1]], dtype=torch.bfloat16))
    wrapper.indices_len[0] = 6
    wrapper._single_lora_all_active_tokens = 0

    seen_in_replay: list[tuple[list[int], list[float], int | None]] = []

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(kv_source_layer_ids=[2], engram_layer_ids=[1], sliding_window=2)
            self.end_layer = 5
            self.use_sequence_parallel = False
            self.topk_indices_buffer = buffers[0]
            self.candidate_indices_buffer = buffers[1]
            self.candidate_lengths_buffer = buffers[2]
            self.topk_lengths_buffer = buffers[3]
            self.lora_holder = torch.nn.Module()
            self.lora_holder.punica_wrapper = wrapper

        def _run_replay_layers(self, hidden, optional, positions):
            assert wrapper._single_lora_mask is not None
            seen_in_replay.append(
                (
                    wrapper._token_lora_indices[:4].tolist(),
                    wrapper._single_lora_mask[:4, 0].float().tolist(),
                    wrapper.indices_len[0],
                )
            )
            return (hidden,)

    model = _FakeModel()
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=None,
        lora_config=SimpleNamespace(max_loras=1),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
    )

    replay = replay_mod.make_decoder_replay(model, config)
    assert replay is not None
    replay.rows = torch.tensor([1, 4, 5])
    replay.num_actual_rows = 3
    replay.num_padded_rows = 4
    replay.context_factory = nullcontext
    replay(torch.arange(6), None, torch.arange(6))

    # Inside replay: rows [1, 4, 5] -> [-1, 0, 0] + padded row 3 -> -1!
    assert seen_in_replay == [([-1, 0, 0, -1], [0.0, 1.0, 1.0, 0.0], 4)]
    # Outside replay: original state restored cleanly.
    assert wrapper._token_lora_indices[:6].tolist() == [0, -1, 0, -1, 0, 0]
    assert wrapper.indices_len[0] == 6

    # Verify exception safety restores original state too.
    def _boom(*args):
        raise RuntimeError("boom")

    replay.run_layers = _boom
    with pytest.raises(RuntimeError, match="boom"):
        replay(torch.arange(6), None, torch.arange(6))
    assert wrapper._token_lora_indices[:6].tolist() == [0, -1, 0, -1, 0, 0]
    assert wrapper.indices_len[0] == 6


def test_40_layer_op_launch_and_allocation_accounting() -> None:
    """Quantify before vs after ops, launches, and allocations across 40 layers."""
    num_layers = 40
    m, hidden, inter, rank, experts, top_k = 82, 64, 32, 8, 8, 6
    num_routed = m * top_k

    wrapper = _make_wrapper(max_num_batched_tokens=128, max_loras=1, max_lora_rank=rank)
    wrapper.preallocate_moe_lora_workspace(max_rows=num_routed, rank=rank, num_slices=2)
    assert wrapper._single_lora_mask is not None
    wrapper._single_lora_mask[:m].fill_(1)
    wrapper._single_lora_all_active_tokens = m

    x_dense = torch.randn(m, hidden, dtype=torch.bfloat16)
    y_dense = torch.randn(m, hidden, dtype=torch.bfloat16)
    da = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16)
    db = torch.randn(1, 1, hidden, rank, dtype=torch.bfloat16)
    db_packed = db.transpose(-1, -2).contiguous()

    x_moe = torch.randn(num_routed, hidden, dtype=torch.bfloat16)
    y_w13 = torch.randn(num_routed, 2 * inter, dtype=torch.bfloat16)
    x_w2 = torch.randn(num_routed, inter, dtype=torch.bfloat16)
    y_w2 = torch.randn(num_routed, hidden, dtype=torch.bfloat16)
    w13_a_p = torch.randn(1, experts, 2, rank, hidden, dtype=torch.bfloat16)
    w13_b_p = torch.randn(1, experts, 2, inter, rank, dtype=torch.bfloat16)
    w2_a = (torch.randn(1, experts, rank, inter, dtype=torch.bfloat16),)
    w2_b = (torch.randn(1, experts, hidden, rank, dtype=torch.bfloat16),)
    enabled = torch.tensor([1], dtype=torch.int32)
    eids = torch.arange(num_routed, dtype=torch.long) % experts
    mapping = torch.zeros(num_routed, dtype=torch.long)

    # Use no-op AscendC mocks so TorchDispatchMode counts only Python/ATen overhead & launch counts.
    launches = Counter[str]()

    def _noop_shrink(*args, **kwargs):
        launches["bgmv_shrink"] += 1

    def _noop_expand(*args, **kwargs):
        launches["bgmv_expand_slice"] += 1

    with (
        patch.object(lora_ops, "bgmv_shrink", side_effect=_noop_shrink),
        patch.object(lora_ops, "bgmv_expand_slice", side_effect=_noop_expand),
    ):
        wrapper.bgmv_shrink = lora_ops.bgmv_shrink
        wrapper.bgmv_expand_slice = lora_ops.bgmv_expand_slice

        with _OpCounterMode() as after_counts:
            for _ in range(num_layers):
                # 6 dense single-slice projections per layer (wq_a, wq_b, wkv, wo_a, wo_b, shared_down)
                for _ in range(6):
                    wrapper._lora_linear_matmul(y_dense, x_dense, (da,), (db,), 1.0, (hidden,), None, db_packed, True)
                ctx = SimpleNamespace(
                    punica_wrapper=wrapper,
                    w13_lora_a_stacked=(w13_a_p[:, :, 0], w13_a_p[:, :, 1]),
                    w13_lora_b_stacked=(w13_b_p[:, :, 0], w13_b_p[:, :, 1]),
                    w13_lora_a_packed=w13_a_p,
                    w13_lora_b_packed=w13_b_p,
                    w2_lora_a_stacked=w2_a,
                    w2_lora_b_stacked=w2_b,
                    adapter_enabled=enabled,
                )
                moe_lora_apply_w13(ctx, gate_up_out=y_w13, hidden_states=x_moe, lora_routing=(eids, mapping))
                moe_lora_apply_w2(ctx, down_out=y_w2, silu_out=x_w2, lora_routing=(eids, mapping))

    # Across 40 layers:
    # - w13 + w2 bgmv_shrink: 120 -> 80 (-33.3%), bgmv_expand_slice: 120 -> 80 (-33.3%)
    assert launches["bgmv_shrink"] == 80
    assert launches["bgmv_expand_slice"] == 80
    # - Zero torch.zeros / zero_ calls for MoE shrink workspaces (was 80/rank/step)!
    assert after_counts.counts["zeros"] == 0
    assert after_counts.counts["zero_"] == 0
    # - Zero argsort calls and zero index calls across all 40 layers!
    assert after_counts.counts["argsort"] == 0
    assert after_counts.counts["index"] == 0
    # - Dense all-active matmuls run zero dense where (240*2=480 dense where eliminated)!
    # - MoE metadata built only once per layer (w2 reuses w13's cached indices): 40 where (not 80)!
    assert after_counts.counts["where"] <= 120


def test_ascend_fused_moe_zero_copy_w13_packing_and_prealloc() -> None:
    """Verify zero-duplication w13 packing across create_lora_weights/set_lora/reset_lora/set_mapping."""
    from vllm.config import LoRAConfig

    moe_parallel = SimpleNamespace(tp_size=1, tp_rank=0, ep_size=8, ep_rank=0)
    moe_config = SimpleNamespace(
        is_act_and_mul=True,
        dp_size=1,
        pcp_size=1,
        enable_eplb=False,
        experts_per_token=6,
        moe_parallel_config=moe_parallel,
    )

    class _FakeBaseMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe_config = moe_config
            self.hidden_size = 32
            self.intermediate_size_per_partition = 16
            self.local_num_experts = 4
            self.top_k = 6
            self.use_ep = False
            self.expert_placement_strategy = "linear"
            self._shared_experts = None
            self.set_lora_context = Mock()
            self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    base_layer = _FakeBaseMoE()
    layer = AscendFusedMoEWithLoRA.__new__(AscendFusedMoEWithLoRA)
    with (
        patch.object(fm_mod, "_assert_ascend_moe_lora_supported"),
        patch.object(fm_mod, "_get_lora_device", return_value=torch.device("cpu")),
    ):
        AscendFusedMoEWithLoRA.__init__(layer, base_layer)

    lora_cfg = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16)
    layer.create_lora_weights(max_loras=2, lora_config=lora_cfg)

    assert layer._w13_lora_a_packed is not None
    assert layer._w13_lora_b_packed is not None
    assert layer._w13_lora_a_packed.shape == (2, 4, 2, 8, 32)
    assert layer._w13_lora_b_packed.shape == (2, 4, 2, 16, 8)
    # Zero HBM duplication: w13_lora_a/b_stacked slices alias the packed backing storage directly!
    w13_a_stacked: tuple[torch.Tensor, ...] = layer.w13_lora_a_stacked
    w13_b_stacked: tuple[torch.Tensor, ...] = layer.w13_lora_b_stacked
    assert w13_a_stacked[0].data_ptr() == layer._w13_lora_a_packed.data_ptr()
    assert w13_b_stacked[0].data_ptr() == layer._w13_lora_b_packed.data_ptr()

    torch.manual_seed(42)
    w1_a = torch.randn(4, 8, 32, dtype=torch.bfloat16)
    w2_a = torch.randn(4, 8, 16, dtype=torch.bfloat16)
    w3_a = torch.randn(4, 8, 32, dtype=torch.bfloat16)
    w1_b = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    w2_b = torch.randn(4, 32, 8, dtype=torch.bfloat16)
    w3_b = torch.randn(4, 16, 8, dtype=torch.bfloat16)

    layer.set_lora(0, [w1_a, w2_a, w3_a], [w1_b, w2_b, w3_b])
    torch.testing.assert_close(layer._w13_lora_a_packed[0, :, 0], w1_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(layer._w13_lora_a_packed[0, :, 1], w3_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(layer._w13_lora_b_packed[0, :, 0], w1_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(layer._w13_lora_b_packed[0, :, 1], w3_b, atol=0.0, rtol=0.0)

    wrapper = _make_wrapper(max_num_batched_tokens=64, max_loras=2, max_lora_rank=8)
    layer.set_mapping(wrapper)
    ctx = base_layer.set_lora_context.call_args.args[0]
    assert ctx.w13_lora_a_packed is layer._w13_lora_a_packed
    assert ctx.w13_lora_b_packed is layer._w13_lora_b_packed
    # set_mapping must automatically preallocate fixed-address workspaces outside capture!
    assert torch.device("cpu") in wrapper._moe_lora_shrink_buffers
    assert torch.device("cpu") in wrapper._moe_lora_meta_buffers

    layer.reset_lora(0)
    assert layer._w13_lora_a_packed[0].count_nonzero() == 0
    assert layer._w13_lora_b_packed[0].count_nonzero() == 0


def test_optd_compact_allgather_metadata_and_capture_guard() -> None:
    """optD P1: 3D MoE need_raw_routing=False cuts meta_buf 3xN -> 1xN and guards capture."""
    wrapper = _make_wrapper(max_num_batched_tokens=64, max_loras=1, max_lora_rank=8)
    wrapper._single_lora_all_active_tokens = 16
    num_rows = 24  # 4 tokens * top_k=6
    experts = 8
    w13_a = (torch.randn(1, experts, 8, 32, dtype=torch.bfloat16),)
    w13_b = (torch.randn(1, experts, 32, 8, dtype=torch.bfloat16),)
    w2_a = (torch.randn(1, experts, 8, 16, dtype=torch.bfloat16),)
    w2_b = (torch.randn(1, experts, 32, 8, dtype=torch.bfloat16),)
    ctx = SimpleNamespace(
        punica_wrapper=wrapper,
        w13_lora_a_stacked=w13_a,
        w13_lora_b_stacked=w13_b,
        w2_lora_a_stacked=w2_a,
        w2_lora_b_stacked=w2_b,
        adapter_enabled=torch.tensor([1], dtype=torch.int32),
        top_k=6,
        replicated_batch=True,
    )
    flat_exp = Mock()
    flat_exp.device = SimpleNamespace(type="npu")
    flat_exp.numel.return_value = num_rows
    topk_flat = torch.zeros(num_rows, dtype=torch.int32)
    tok_lora = torch.zeros(4, dtype=torch.long)

    meta_sizes: list[int] = []
    op_calls: list[tuple] = []

    def _fake_meta_buf(n: int, dev):
        meta_sizes.append(n)
        return torch.empty(n, dtype=torch.long)

    def _fake_build_op(*args):
        op_calls.append(args)

    # Ensure the custom op module is already registered before swapping fm_mod.torch.ops.
    import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

    with (
        patch.object(fm_mod, "HAS_TRITON", True),
        patch.object(wrapper, "_get_moe_lora_meta_buffer", side_effect=_fake_meta_buf),
        patch.object(
            fm_mod.torch,
            "ops",
            SimpleNamespace(vllm=SimpleNamespace(build_allgather_moe_lora_indices=_fake_build_op)),
        ),
    ):
        # 1) Eager + need_raw_routing=False -> 1xN slot, write_expert_lora=False, all_slot0_active=True
        with patch.object(wrapper, "_is_capturing", return_value=False):
            fm_mod._try_fused_allgather_moe_lora_indices(
                ctx, flat_exp, topk_flat, tok_lora, ep_offset=0, need_raw_routing=False
            )
        assert meta_sizes[-1] == num_rows
        assert op_calls[-1][15] is False  # write_expert_lora
        assert op_calls[-1][16] is True  # all_slot0_active
        assert op_calls[-1][17] is None  # group_list

        # 2) Capture + need_raw_routing=False -> MUST disable all_slot0_active for replay safety!
        with patch.object(wrapper, "_is_capturing", return_value=True):
            fm_mod._try_fused_allgather_moe_lora_indices(
                ctx, flat_exp, topk_flat, tok_lora, ep_offset=0, need_raw_routing=False
            )
        assert meta_sizes[-1] == num_rows
        assert op_calls[-1][15] is False
        assert op_calls[-1][16] is False

        # 3) Legacy need_raw_routing=True -> preserves 3xN slots and write_expert_lora=True.
        with patch.object(wrapper, "_is_capturing", return_value=False):
            fm_mod._try_fused_allgather_moe_lora_indices(
                ctx, flat_exp, topk_flat, tok_lora, ep_offset=0, need_raw_routing=True
            )
        assert meta_sizes[-1] == 3 * num_rows
        assert op_calls[-1][15] is True


def test_optd_ep_sp_lora_indices_step_cache_and_invalidation() -> None:
    """optD P2: _prepare_with_ep_group caches gathered_lora_indices per step and invalidates on replay."""
    from vllm_ascend.ops.fused_moe import prepare_finalize as pf_mod

    wrapper = _make_wrapper(max_num_batched_tokens=16, max_loras=1, max_lora_rank=8)
    wrapper._token_lora_indices[:4].fill_(0)
    wrapper.indices_len[0] = 4
    wrapper._token_lora_indices_version = 1

    moe_cfg = SimpleNamespace(is_sequence_parallel=True, dp_size=1)
    with patch.object(pf_mod, "get_dynamic_mx_quant_scale_alg", return_value=0):
        pf = pf_mod.PrepareAndFinalizeWithAllGather(moe_cfg)
    ctx = SimpleNamespace(
        punica_wrapper=wrapper,
        ep_lora_slots={0},
        layer_lora_slots={0},
        replicated_batch=True,
    )
    pf.set_lora_context(ctx)

    fwd_ctx = SimpleNamespace(additional_kwargs={}, dp_metadata=None, capturing=False)
    lora_gather_calls = 0

    def _fake_all_gather(tensor: torch.Tensor):
        nonlocal lora_gather_calls
        if tensor.dtype == torch.long:
            lora_gather_calls += 1
        return tensor

    h = torch.randn(4, 16, dtype=torch.bfloat16)
    r = torch.randn(4, 8, dtype=torch.bfloat16)

    with (
        patch.object(pf_mod, "is_forward_context_available", return_value=True),
        patch.object(pf_mod, "get_forward_context", return_value=fwd_ctx),
        patch.object(pf_mod, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(pf_mod, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(pf_mod, "should_gather_allgather_lora_indices", return_value=True),
        patch.object(pf_mod, "should_use_unfused_quant_moe_for_lora", return_value=True),
        patch.object(
            pf_mod,
            "slice_local_lora_indices",
            side_effect=lambda c, num_tokens, device: wrapper.token_lora_indices[:num_tokens],
        ),
        patch.object(torch.ops.vllm, "maybe_all_gather_and_maybe_unpad", side_effect=_fake_all_gather, create=True),
    ):
        # 3 MoE layers in the same step -> only 1 AllGather!
        pf._prepare_with_ep_group(h, r)
        first = ctx.gathered_lora_indices
        pf._prepare_with_ep_group(h, r)
        pf._prepare_with_ep_group(h, r)
        assert lora_gather_calls == 1
        assert ctx.gathered_lora_indices is first

        # Inside compact_for_replay -> version/data_ptr changes -> cache MUST miss!
        with wrapper.compact_for_replay(torch.tensor([0, 2]), num_actual_rows=2, num_padded_rows=4):
            pf._prepare_with_ep_group(h, r)
            assert lora_gather_calls == 2
            assert ctx.gathered_lora_indices is not first


def test_optd_decode_graph_triton_threshold_and_3d_flat_views() -> None:
    """optD P2: Close c=8+DSpark5 token_count=48 graph escape and reuse 3D flat weight views."""
    wrapper = _make_wrapper(max_num_batched_tokens=128, max_loras=1, max_lora_rank=8)
    # Use a fake NPU-tagged tensor wrapper only for shape/threshold check via _try_lora_linear_triton.
    fake_npu = SimpleNamespace(type="npu")
    a = torch.randn(1, 1, 8, 64, dtype=torch.bfloat16)
    b = torch.randn(1, 1, 8192, 8, dtype=torch.bfloat16)

    def _run_triton_probe(tokens: int) -> bool:
        x_t = torch.randn(tokens, 64, dtype=torch.bfloat16)
        y_t = torch.randn(tokens, 8192, dtype=torch.bfloat16)
        x_mock = Mock(wraps=x_t)
        x_mock.device = fake_npu
        x_mock.dtype = torch.bfloat16
        x_mock.shape = x_t.shape
        x_mock.view.return_value = x_t
        y_mock = Mock(wraps=y_t)
        y_mock.device = fake_npu
        y_mock.dtype = torch.bfloat16
        y_mock.shape = y_t.shape
        y_mock.view.return_value = y_t
        with (
            patch.object(lora_ops, "_HAS_TRITON", True),
            patch.object(
                lora_ops,
                "triton",
                SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
                create=True,
            ),
            patch.object(lora_ops, "_lora_is_capturing", return_value=True),
            patch.object(lora_ops, "_lora_shrink_splitk_kernel", create=True) as shrink_k,
            patch.object(lora_ops, "_lora_expand_kernel", create=True) as expand_k,
        ):
            shrink_k.__getitem__.return_value = Mock()
            expand_k.__getitem__.return_value = Mock()
            return lora_ops._try_lora_linear_triton(wrapper, y_mock, x_mock, [a], [b], 1.0, [8192], None, None, True)

    # token_count=48 (c=8 * 6 DSpark) at output_size=8192 MUST stay on Triton path; 65 MUST reject.
    assert _run_triton_probe(48) is True
    assert _run_triton_probe(65) is False

    # Verify _apply_unfused_moe_slices reuses pre-cached flat views and bypasses _expand_with_dtype_guard.
    num_rows, hidden, inter, rank, experts = 6, 32, 16, 8, 4
    w_a = torch.randn(1, experts, rank, hidden, dtype=torch.bfloat16)
    w_b = torch.randn(1, experts, inter, rank, dtype=torch.bfloat16)
    a_flat = w_a.reshape(-1, rank, hidden).contiguous()
    b_flat = w_b.reshape(-1, inter, rank).contiguous()
    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16)
    y = torch.randn(num_rows, inter, dtype=torch.bfloat16)
    eids = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    mapping = torch.zeros(num_rows, dtype=torch.long)
    enabled = torch.tensor([1], dtype=torch.int32)
    seen_a_ptrs: list[int] = []
    seen_b_ptrs: list[int] = []

    def _rec_shrink(inp, w, out, idx, scale):
        seen_a_ptrs.append(w.data_ptr())
        return _ascendc_bgmv_shrink_sim(inp, w, out, idx, scale)

    def _rec_expand(inp, w, out, idx, off, sz, add_inputs=True):
        seen_b_ptrs.append(w.data_ptr())
        return _ascendc_bgmv_expand_slice_sim(inp, w, out, idx, off, sz, add_inputs)

    with (
        patch.object(wrapper, "bgmv_shrink", side_effect=_rec_shrink),
        patch.object(wrapper, "bgmv_expand_slice", side_effect=_rec_expand),
        patch.object(wrapper, "_expand_with_dtype_guard") as guard_mock,
    ):
        wrapper.add_lora_fused_moe(
            y,
            x,
            (w_a,),
            (w_b,),
            expert_ids=eids,
            adapter_enabled=enabled,
            token_lora_mapping=mapping,
            lora_a_flat=(a_flat,),
            lora_b_flat=(b_flat,),
        )
    assert seen_a_ptrs == [a_flat.data_ptr()]
    assert seen_b_ptrs == [b_flat.data_ptr()]
    guard_mock.assert_not_called()


def _ascendc_bgmv_fused_sim(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    lora_b_weights: torch.Tensor,
    indices_a: torch.Tensor,
    indices_b: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_weights: torch.Tensor | None = None,
    scaling: float = 1.0,
    slice_offset: int = 0,
    slice_size: int | None = None,
    add_inputs: bool = True,
) -> torch.Tensor:
    """Exact CPU simulator of AscendC bgmv_fused_shrink_expand."""
    actual_slice = output_tensor.size(1) if slice_size is None else slice_size
    for row in range(inputs.size(0)):
        ia = int(indices_a[row].item())
        ib = int(indices_b[row].item())
        if ia < 0 or ib < 0:
            continue
        wa = lora_a_weights[ia]
        wb = lora_b_weights[ib]
        if wa.ndim == 3:
            wa = wa[0]
        if wb.ndim == 3:
            wb = wb[0]
        eff_scale = scaling * (float(routed_weights[row].item()) if routed_weights is not None else 1.0)
        shrink = (inputs[row].float() @ wa.float().T) * eff_scale
        delta = (shrink @ wb[:actual_slice].float().T).to(output_tensor.dtype)
        if add_inputs:
            output_tensor[row, slice_offset : slice_offset + actual_slice] += delta
        else:
            output_tensor[row, slice_offset : slice_offset + actual_slice] = delta
    return output_tensor


def test_optd_fused_bgmv_moe_and_dense_dispatch_and_parity() -> None:
    """optD P0: 1-launch fused BGMV handles MoE w13/w2 (+routed_weights), shared factors, and decode dense."""
    torch.manual_seed(2026)
    wrapper = _make_wrapper(max_num_batched_tokens=64, max_loras=1, max_lora_rank=8)
    calls = Counter[str]()

    def _sim_fused(*args, **kwargs):
        calls["fused"] += 1
        return _ascendc_bgmv_fused_sim(*args, **kwargs)

    def _forbid(*args, **kwargs):
        raise AssertionError("unfused path must not run when fused BGMV is eligible")

    wrapper.bgmv_fused_shrink_expand = _sim_fused
    wrapper.bgmv_shrink = _forbid
    wrapper.bgmv_expand_slice = _forbid

    # 1) 3D MoE w2 with mul_routed_weight=True and mixed active/inactive rows
    num_rows, hidden, out_dim, rank, experts = 12, 32, 48, 8, 4
    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16)
    y_base = torch.randn(num_rows, out_dim, dtype=torch.bfloat16)
    y = y_base.clone()
    w2_a = torch.randn(1, experts, rank, hidden, dtype=torch.bfloat16)
    w2_b = torch.randn(1, experts, out_dim, rank, dtype=torch.bfloat16)
    eids = torch.tensor([0, 2, 1, 3, 0, -1, 1, 2, 3, 0, 1, 2], dtype=torch.long)
    mapping = torch.tensor([0, -1, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0], dtype=torch.long)
    topk_w = torch.rand(num_rows, dtype=torch.float32)
    enabled = torch.tensor([1], dtype=torch.int32)

    with patch.object(wrapper, "_get_moe_lora_shrink_buffer", side_effect=_forbid):
        wrapper.add_lora_fused_moe(
            y,
            x,
            (w2_a,),
            (w2_b,),
            topk_weights=topk_w,
            expert_ids=eids,
            adapter_enabled=enabled,
            mul_routed_weight=True,
            token_lora_mapping=mapping,
        )
    assert calls["fused"] == 1
    for r in range(num_rows):
        if mapping[r].item() < 0 or eids[r].item() < 0:
            torch.testing.assert_close(y[r], y_base[r], atol=0.0, rtol=0.0)
        else:
            e = int(eids[r].item())
            w_scale = float(topk_w[r].item())
            exp = y_base[r].float() + ((x[r].float() @ w2_a[0, e].float().T) * w_scale) @ w2_b[0, e].float().T
            torch.testing.assert_close(y[r].float(), exp, atol=5e-2, rtol=5e-2)

    # 2) Shared-factor MoE (a has shape[1]==1, b has shape[1]==experts) -> distinct indices_a & indices_b
    y_sh = y_base.clone()
    w_a_shared = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16)
    wrapper.add_lora_fused_moe(
        y_sh,
        x,
        (w_a_shared,),
        (w2_b,),
        expert_ids=eids,
        adapter_enabled=enabled,
        mul_routed_weight=False,
        token_lora_mapping=mapping,
    )
    assert calls["fused"] == 2
    for r in range(num_rows):
        if mapping[r].item() < 0 or eids[r].item() < 0:
            torch.testing.assert_close(y_sh[r], y_base[r], atol=0.0, rtol=0.0)
        else:
            e = int(eids[r].item())
            exp = y_base[r].float() + (x[r].float() @ w_a_shared[0, 0].float().T) @ w2_b[0, e].float().T
            torch.testing.assert_close(y_sh[r].float(), exp, atol=5e-2, rtol=5e-2)

    # 3) Dense decode _lora_linear_kernel with 2 slices (slice_offset=0 and slice_offset=32)
    wrapper._token_lora_indices[:6] = torch.tensor([0, -1, 0, 0, -1, 0], dtype=torch.long)
    wrapper.indices_len[0] = 6
    x_d = torch.randn(6, 32, dtype=torch.bfloat16)
    y_d_base = torch.randn(6, 64, dtype=torch.bfloat16)
    y_d = y_d_base.clone()
    da0 = torch.randn(1, 1, 8, 32, dtype=torch.bfloat16)
    da1 = torch.randn(1, 1, 8, 32, dtype=torch.bfloat16)
    db0 = torch.randn(1, 1, 32, 8, dtype=torch.bfloat16)
    db1 = torch.randn(1, 1, 32, 8, dtype=torch.bfloat16)
    wrapper._lora_linear_kernel(y_d, x_d, (da0, da1), (db0, db1), 0.5, (32, 32))
    assert calls["fused"] == 4
    for r in range(6):
        if wrapper._token_lora_indices[r].item() < 0:
            torch.testing.assert_close(y_d[r], y_d_base[r], atol=0.0, rtol=0.0)
        else:
            d0 = ((x_d[r].float() @ da0[0, 0].float().T) * 0.5) @ db0[0, 0].float().T
            d1 = ((x_d[r].float() @ da1[0, 0].float().T) * 0.5) @ db1[0, 0].float().T
            torch.testing.assert_close(y_d[r].float(), y_d_base[r].float() + torch.cat((d0, d1)), atol=5e-2, rtol=5e-2)


def test_optd_fused_bgmv_fallback_guards_and_contracts() -> None:
    """optD P0: Contract validation rejects unsafe shapes/dtypes and falls back cleanly."""
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    wa = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    wb = torch.randn(4, 32, 16, dtype=torch.bfloat16)
    idx = torch.zeros(8, dtype=torch.long)
    y = torch.randn(8, 64, dtype=torch.bfloat16)
    rw = torch.ones(8, dtype=torch.float32)

    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, wa, wb, idx, idx, y, rw, 16, 32, True) is True
    # Reject unsupported rank (12), unaligned hidden/slice/offset, add_inputs=False, fp32 x, bf16 rw, non-contig
    bad_wa_r12 = torch.randn(4, 12, 64, dtype=torch.bfloat16)
    bad_wb_r12 = torch.randn(4, 32, 12, dtype=torch.bfloat16)
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, bad_wa_r12, bad_wb_r12, idx, idx, y, None, 0, 32, True) is False
    bad_x_40 = torch.randn(8, 40, dtype=torch.bfloat16)
    bad_wa_40 = torch.randn(4, 8, 40, dtype=torch.bfloat16)
    bad_wb_40 = torch.randn(4, 32, 8, dtype=torch.bfloat16)
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand(bad_x_40, bad_wa_40, bad_wb_40, idx, idx, y, None, 0, 32, True)
        is False
    )
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, wa, wb, idx, idx, y, None, 8, 32, True) is False
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, wa, wb, idx, idx, y, None, 0, 24, True) is False
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, wa, wb, idx, idx, y, None, 0, 32, False) is False
    rw_bf16 = rw.to(torch.bfloat16)
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x, wa, wb, idx, idx, y, rw_bf16, 0, 32, True) is False
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x.t().t(), wa, wb, idx, idx, y, None, 0, 32, True) is True
    wa_half_k = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    assert lora_ops.can_use_bgmv_fused_shrink_expand(x[:, ::2], wa_half_k, wb, idx, idx, y, None, 0, 32, True) is False

    # Non-fp32 topk_weights MUST fall back to unfused shrink + mul_ + expand (never drop weights!).
    wrapper = _make_wrapper(max_num_batched_tokens=32, max_loras=1, max_lora_rank=8)
    fused_called = False

    def _should_not_fuse(*args, **kwargs):
        nonlocal fused_called
        fused_called = True

    wrapper.bgmv_fused_shrink_expand = _should_not_fuse
    wrapper.bgmv_shrink = _ascendc_bgmv_shrink_sim
    wrapper.bgmv_expand_slice = _ascendc_bgmv_expand_slice_sim

    x_m = torch.randn(4, 32, dtype=torch.bfloat16)
    y_m = torch.zeros(4, 32, dtype=torch.bfloat16)
    w_a = torch.randn(1, 2, 8, 32, dtype=torch.bfloat16)
    w_b = torch.randn(1, 2, 32, 8, dtype=torch.bfloat16)
    tw_bf16 = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.bfloat16)
    wrapper.add_lora_fused_moe(
        y_m,
        x_m,
        (w_a,),
        (w_b,),
        topk_weights=tw_bf16,
        expert_ids=torch.tensor([0, 1, 0, 1], dtype=torch.long),
        adapter_enabled=torch.tensor([1], dtype=torch.int32),
        mul_routed_weight=True,
        token_lora_mapping=torch.zeros(4, dtype=torch.long),
    )
    assert fused_called is False
    for r in range(4):
        e = r % 2
        exp = ((x_m[r].float() @ w_a[0, e].float().T) * float(tw_bf16[r].item())) @ w_b[0, e].float().T
        torch.testing.assert_close(y_m[r].float(), exp, atol=5e-2, rtol=5e-2)


def test_stage_d_bounded_replay_zero_copy_fixed_address_and_dirty_tail() -> None:
    """Verify Stage D Commit 1: zero-copy single-LoRA replay, fixed-address reuse, bounds & dirty-tail scrubbing."""
    # 1. Single-LoRA all-active fast path (unpadded): 0 index_select/copy_/clone ops, identical tensor identity.
    w = _make_wrapper(max_num_batched_tokens=16, max_loras=1, max_lora_rank=8, is_prefill=True)
    assert w._single_lora_mask is not None
    w._token_lora_indices[:8].zero_()
    w._single_lora_mask[:8].fill_(1)
    w._single_lora_mask_bool_buf = torch.ones((16, 1), dtype=torch.bool)
    w._single_lora_mask_bool = w._single_lora_mask_bool_buf
    w.indices_len[0] = 8
    w._single_lora_all_active_tokens = 8
    orig_tok_ptr = w._token_lora_indices.data_ptr()
    orig_mask_ptr = w._single_lora_mask.data_ptr()

    # 1a. Single-LoRA all-active with default rows_in_bounds=False MUST still mask OOB/negative rows to -1
    #     (both unpadded and padded) while avoiding index_select gathers on orig_token_lora/orig_mask.
    with _OpCounterMode() as ops_oob, w.compact_for_replay(torch.tensor([4, -1, 8, 7]), num_actual_rows=4):
        assert w._token_lora_indices[:4].tolist() == [0, -1, -1, 0]
        assert w._single_lora_mask is not None
        assert w._single_lora_mask[:4].view(-1).tolist() == [1.0, 0.0, 0.0, 1.0]
        assert w._single_lora_mask_bool is not None
        assert w._single_lora_mask_bool[:4].view(-1).tolist() == [True, False, False, True]
        assert w._single_lora_all_active_tokens == 0
    assert ops_oob.counts["index_select"] == 0

    with w.compact_for_replay(torch.tensor([1, 8]), num_actual_rows=2, num_padded_rows=3):
        assert w._token_lora_indices[:3].tolist() == [0, -1, -1]
        assert w._single_lora_mask[:3].view(-1).tolist() == [1.0, 0.0, 0.0]
        assert w._single_lora_mask_bool[:3].view(-1).tolist() == [True, False, False]

    # 1a-empty. Empty logical source (orig_len=0) MUST NOT borrow physical buffer capacity.
    w.indices_len[0] = 0
    w._single_lora_all_active_tokens = 0
    with w.compact_for_replay(torch.tensor([0, 1]), num_actual_rows=2, num_padded_rows=3):
        assert w._token_lora_indices[:3].tolist() == [-1, -1, -1]
        assert w._single_lora_mask[:3].view(-1).tolist() == [0.0, 0.0, 0.0]
        assert w._single_lora_mask_bool[:3].view(-1).tolist() == [False, False, False]
    w.indices_len[0] = 8
    w._single_lora_all_active_tokens = 8

    # 1a-short. Short-batch update_metadata after long-batch MUST scrub stale tail to -1 / 0 / False.
    w_wm = _make_wrapper(max_num_batched_tokens=8, max_loras=1, max_lora_rank=8, is_prefill=False)
    w_wm._token_lora_indices.fill_(-1)
    w_wm._token_lora_dirty_watermark = 0
    w_wm._single_lora_mask = torch.zeros((8, 1), dtype=torch.bfloat16)
    w_wm._single_lora_mask_bool_buf = torch.zeros((8, 1), dtype=torch.bool)
    w_wm._single_lora_mask_bool = w_wm._single_lora_mask_bool_buf

    def _fake_super_update(mapping, lora_index_to_id, max_loras, vocab_size, **kwargs):
        n = len(mapping.index_mapping)
        w_wm._token_lora_indices[:n].fill_(0)
        w_wm.indices_len[0] = n

    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

    with patch.object(PunicaWrapperBase, "update_metadata", side_effect=_fake_super_update):
        w_wm.update_metadata(SimpleNamespace(index_mapping=(1, 1, 1, 1, 1, 1)), [1], 1, 32)
        assert w_wm._token_lora_indices[:8].tolist() == [0, 0, 0, 0, 0, 0, -1, -1]
        assert w_wm._single_lora_mask[:8].view(-1).tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        w_wm.update_metadata(SimpleNamespace(index_mapping=(1, 1)), [1], 1, 32)
        assert w_wm._token_lora_indices[:8].tolist() == [0, 0, -1, -1, -1, -1, -1, -1]
        assert w_wm._single_lora_mask[:8].view(-1).tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert w_wm._single_lora_mask_bool_buf[:8].view(-1).tolist() == [
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ]

    # 1b. Single-LoRA all-active with explicit rows_in_bounds=True: 0 index_select/copy_/clone, identical ptrs.
    with (
        _OpCounterMode() as ops,
        w.compact_for_replay(torch.tensor([4, 5, 6, 7]), num_actual_rows=4, rows_in_bounds=True),
    ):
        assert w._token_lora_indices.data_ptr() == orig_tok_ptr
        assert w._single_lora_mask.data_ptr() == orig_mask_ptr
        assert w.indices_len[0] == 4
        assert w._single_lora_all_active_tokens == 4
        assert w.batch_size == 1 and w.token_nums == 4 and w.no_lora is False
    assert ops.counts["index_select"] == 0
    assert w.indices_len[0] == 8 and w._single_lora_all_active_tokens == 8

    # 2. Decode (non-prefill) replay: 0 .clone() calls on SGMV buffers, fixed-address buffer across calls,
    #    dirty-tail scrubbing when replay shrinks, and OOB/negative row sentinel protection.
    w_multi = _make_wrapper(max_num_batched_tokens=16, max_loras=2, max_lora_rank=8, is_prefill=False)
    w_multi._replay_token_lora_indices = torch.full((16,), -1, dtype=torch.long)
    w_multi._replay_dirty_watermark = 0
    w_multi._token_lora_indices[:6].copy_(torch.tensor([0, 1, -1, 1, 0, -1], dtype=torch.long))
    w_multi.indices_len[0] = 6
    pinned_ptr = w_multi._replay_token_lora_indices.data_ptr()

    with (
        _OpCounterMode() as ops_dec,
        w_multi.compact_for_replay(torch.tensor([0, 1, 3, -5, 99]), num_actual_rows=5, num_padded_rows=6),
    ):
        assert w_multi._token_lora_indices.data_ptr() == pinned_ptr
        assert w_multi._token_lora_indices[:6].tolist() == [0, 1, 1, -1, -1, -1]
        assert w_multi.indices_len[0] == 6
    assert ops_dec.counts["clone"] == 0

    # Shrink replay to 2 actual rows: stale rows [2:5] from previous larger step MUST be scrubbed to -1.
    with w_multi.compact_for_replay(torch.tensor([1, 4]), num_actual_rows=2, num_padded_rows=2):
        assert w_multi._token_lora_indices.data_ptr() == pinned_ptr
        assert w_multi._token_lora_indices[:6].tolist() == [1, 0, -1, -1, -1, -1]

    # Empty actual rows (e.g. empty PCP rank): sets no_lora=True inside replay and restores on exit.
    with w_multi.compact_for_replay(torch.empty((0,), dtype=torch.long), num_actual_rows=0, num_padded_rows=4):
        assert w_multi.no_lora is True
        assert w_multi._token_lora_indices[:4].tolist() == [-1, -1, -1, -1]
    assert w_multi.no_lora is False
    assert w_multi._token_lora_indices[:6].tolist() == [0, 1, -1, 1, 0, -1]

    # 3. Graph capture pinning: capturing pins shared replay buffer and oversized capture allocates locally.
    w_cap = _make_wrapper(max_num_batched_tokens=4, max_loras=1, max_lora_rank=8, is_prefill=False)
    w_cap._replay_token_lora_indices = torch.full((4,), -1, dtype=torch.long)
    w_cap._replay_single_lora_mask = torch.zeros((4, 1), dtype=torch.bfloat16)
    w_cap._replay_single_lora_mask_bool = torch.zeros((4, 1), dtype=torch.bool)
    w_cap._token_lora_indices[:4].copy_(torch.tensor([0, -1, 0, -1], dtype=torch.long))
    w_cap.indices_len[0] = 4
    cap_ptr = w_cap._replay_token_lora_indices.data_ptr()
    with patch.object(w_cap, "_is_capturing", return_value=True):
        with w_cap.compact_for_replay(torch.tensor([0, 2]), num_actual_rows=2, num_padded_rows=4):
            assert w_cap._token_lora_indices.data_ptr() == cap_ptr
            assert id(w_cap._replay_token_lora_indices) in w_cap._graph_pinned_buffers
        with w_cap.compact_for_replay(torch.tensor([0, 1, 2, 3]), num_actual_rows=4, num_padded_rows=6):
            assert w_cap._token_lora_indices.data_ptr() != cap_ptr
            assert w_cap._replay_token_lora_indices.data_ptr() == cap_ptr
            assert w_cap._token_lora_indices[:6].tolist() == [0, -1, 0, -1, -1, -1]


def _ascendc_bgmv_fused_2slice_sim(
    inputs: torch.Tensor,
    lora_a0: torch.Tensor,
    lora_a1: torch.Tensor,
    lora_b0: torch.Tensor,
    lora_b1: torch.Tensor,
    indices_a: torch.Tensor,
    indices_b: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_weights: torch.Tensor | None = None,
    scaling: float = 1.0,
    slice_offset: int = 0,
    slice_size0: int | None = None,
    slice_size1: int | None = None,
    add_inputs: bool = True,
) -> torch.Tensor:
    """Exact CPU simulator of bgmv_fused_shrink_expand_2slice (strided 3D/4D views, -1 skip, fp32 acc)."""
    s0 = lora_b0.size(-2) if slice_size0 is None else slice_size0
    s1 = lora_b1.size(-2) if slice_size1 is None else slice_size1
    for row in range(inputs.size(0)):
        ia = int(indices_a[row].item())
        ib = int(indices_b[row].item())
        if ia < 0 or ib < 0:
            continue
        eff_scale = scaling * (float(routed_weights[row].item()) if routed_weights is not None else 1.0)
        wa0 = lora_a0[ia, 0] if lora_a0.ndim == 4 else lora_a0[ia]
        wa1 = lora_a1[ia, 0] if lora_a1.ndim == 4 else lora_a1[ia]
        wb0 = (lora_b0[ib, 0] if lora_b0.ndim == 4 else lora_b0[ib])[:s0]
        wb1 = (lora_b1[ib, 0] if lora_b1.ndim == 4 else lora_b1[ib])[:s1]
        d0 = ((inputs[row].float() @ wa0.float().T) * eff_scale) @ wb0.float().T
        d1 = ((inputs[row].float() @ wa1.float().T) * eff_scale) @ wb1.float().T
        if add_inputs:
            output_tensor[row, slice_offset : slice_offset + s0] = (
                output_tensor[row, slice_offset : slice_offset + s0].float() + d0
            ).to(output_tensor.dtype)
            output_tensor[row, slice_offset + s0 : slice_offset + s0 + s1] = (
                output_tensor[row, slice_offset + s0 : slice_offset + s0 + s1].float() + d1
            ).to(output_tensor.dtype)
        else:
            output_tensor[row, slice_offset : slice_offset + s0] = d0.to(output_tensor.dtype)
            output_tensor[row, slice_offset + s0 : slice_offset + s0 + s1] = d1.to(output_tensor.dtype)
    return output_tensor


def test_stage_d_fused_2slice_moe_w13_and_dense_dispatch_and_parity() -> None:
    """Verify Stage D Commit 2: 1-launch 2-slice fused BGMV for MoE w13 + dense gate_up_proj + Attention priority."""
    torch.manual_seed(2026)
    num_rows, hidden, inter, rank, experts = 12, 64, 32, 8, 4
    w = _make_wrapper(max_num_batched_tokens=64, max_loras=1, max_lora_rank=rank)
    calls_2slice = 0
    calls_1slice = 0
    calls_unfused_shrink = 0

    def _rec_2slice(*args, **kwargs):
        nonlocal calls_2slice
        calls_2slice += 1
        return _ascendc_bgmv_fused_2slice_sim(*args, **kwargs)

    def _rec_1slice(x, wa, wb, ia, ib, y, rw, scale, off, size, add_in):
        nonlocal calls_1slice
        calls_1slice += 1
        for r in range(x.size(0)):
            a_i, b_i = int(ia[r].item()), int(ib[r].item())
            if a_i < 0 or b_i < 0:
                continue
            w_a = wa[a_i, 0] if wa.ndim == 4 else wa[a_i]
            w_b = (wb[b_i, 0] if wb.ndim == 4 else wb[b_i])[:size]
            d = ((x[r].float() @ w_a.float().T) * scale) @ w_b.float().T
            y[r, off : off + size] = (y[r, off : off + size].float() + d).to(y.dtype)
        return y

    def _rec_shrink(*args, **kwargs):
        nonlocal calls_unfused_shrink
        calls_unfused_shrink += 1
        return _ascendc_bgmv_shrink_sim(*args, **kwargs)

    w.bgmv_fused_shrink_expand_2slice = _rec_2slice
    w.bgmv_fused_shrink_expand = _rec_1slice
    w.bgmv_shrink = _rec_shrink
    w.bgmv_expand_slice = _ascendc_bgmv_expand_slice_sim

    # 1. MoE w13 2-slice: 1 fused launch, 0 unfused shrink/expand, 0 expand_2x_idx built, exact parity vs golden.
    x_moe = torch.randn(num_rows, hidden, dtype=torch.bfloat16)
    y_fused = torch.randn(num_rows, 2 * inter, dtype=torch.bfloat16)
    y_ref = y_fused.clone()
    w13_a_p = torch.randn(1, experts, 2, rank, hidden, dtype=torch.bfloat16)
    w13_b_p = torch.randn(1, experts, 2, inter, rank, dtype=torch.bfloat16)
    w13_a_s = (w13_a_p[:, :, 0], w13_a_p[:, :, 1])
    w13_b_s = (w13_b_p[:, :, 0], w13_b_p[:, :, 1])
    expert_ids = torch.tensor([0, 1, 2, 3, 1, 0, 2, 3, -1, 0, 1, 2], dtype=torch.long)
    tok_map = torch.tensor([0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0], dtype=torch.long)
    enabled = torch.tensor([1], dtype=torch.int32)
    rw = torch.rand(num_rows, dtype=torch.float32)

    built = w.add_lora_fused_moe(
        y_fused,
        x_moe,
        w13_a_s,
        w13_b_s,
        topk_weights=rw,
        expert_ids=expert_ids,
        adapter_enabled=enabled,
        mul_routed_weight=True,
        token_lora_mapping=tok_map,
        lora_a_packed=w13_a_p,
        lora_b_packed=w13_b_p,
    )
    assert calls_2slice == 1
    assert calls_unfused_shrink == 0
    assert built is not None and built[2] is None  # expand_2x_idx skipped!

    # Compare against reference unfused 2-slice path.
    w.bgmv_fused_shrink_expand_2slice = None
    w.add_lora_fused_moe(
        y_ref,
        x_moe,
        w13_a_s,
        w13_b_s,
        topk_weights=rw,
        expert_ids=expert_ids,
        adapter_enabled=enabled,
        mul_routed_weight=True,
        token_lora_mapping=tok_map,
        lora_a_packed=w13_a_p,
        lora_b_packed=w13_b_p,
    )
    assert calls_unfused_shrink == 1
    torch.testing.assert_close(y_fused.float(), y_ref.float(), atol=2e-2, rtol=2e-2)

    # 2. Dense 2-slice (shared_experts.gate_up_proj): 1 fused 2-slice launch, exact parity with matmul.
    w.bgmv_fused_shrink_expand_2slice = _rec_2slice
    w._token_lora_indices[:6].copy_(torch.tensor([0, -1, 0, 0, -1, 0], dtype=torch.long))
    x_d = torch.randn(6, hidden, dtype=torch.bfloat16)
    y_d = torch.randn(6, 2 * inter, dtype=torch.bfloat16)
    y_d_ref = y_d.clone()
    da0 = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16)
    da1 = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16)
    db0 = torch.randn(1, 1, inter, rank, dtype=torch.bfloat16)
    db1 = torch.randn(1, 1, inter, rank, dtype=torch.bfloat16)
    ok = w._try_lora_linear_fused_bgmv(y_d, x_d, (da0, da1), (db0, db1), 0.5, (inter, inter), add_inputs=True)
    assert ok is True and calls_2slice == 2
    for r in range(6):
        if int(w._token_lora_indices[r].item()) >= 0:
            d0 = ((x_d[r].float() @ da0[0, 0].float().T) * 0.5) @ db0[0, 0].float().T
            d1 = ((x_d[r].float() @ da1[0, 0].float().T) * 0.5) @ db1[0, 0].float().T
            y_d_ref[r, :inter] = (y_d_ref[r, :inter].float() + d0).to(torch.bfloat16)
            y_d_ref[r, inter:] = (y_d_ref[r, inter:].float() + d1).to(torch.bfloat16)
    torch.testing.assert_close(y_d.float(), y_d_ref.float(), atol=2e-2, rtol=2e-2)

    # 3. 2-slice validator rejects misaligned slice_size1, bad inner stride, and mismatched/zero slot capacities.
    idx = torch.zeros(6, dtype=torch.long)
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_d, da0, da1, db0, db1, idx, idx, y_d, None, 0, inter, 24, True
        )
        is False
    )
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_d, da0.transpose(-1, -2), da1, db0, db1, idx, idx, y_d, None, 0, inter, inter, True
        )
        is False
    )
    da1_extra = torch.randn(2, 1, rank, hidden, dtype=torch.bfloat16)
    db1_extra = torch.randn(2, 1, inter, rank, dtype=torch.bfloat16)
    da0_empty = torch.empty(0, 1, rank, hidden, dtype=torch.bfloat16)
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_d, da0, da1_extra, db0, db1, idx, idx, y_d, None, 0, inter, inter, True
        )
        is False
    )
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_d, da0, da1, db0, db1_extra, idx, idx, y_d, None, 0, inter, inter, True
        )
        is False
    )
    assert (
        lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_d, da0_empty, da0_empty, db0, db1, idx, idx, y_d, None, 0, inter, inter, True
        )
        is False
    )

    # 4. 2-slice dense capture crossover: M=12 hits AscendC 2-slice; M=24 capture defers to Triton, eager uses AscendC.
    class _FakeNPUDev:
        type = "npu"

    class _NPUTensorProxy(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return _FakeNPUDev()

    w._single_lora_slot = True
    w._single_lora_mask = torch.ones((64, 1), dtype=torch.bfloat16)
    fused_calls: list[int] = []
    triton_calls: list[int] = []

    def _rec_fused(_y, x_in, *_a, **_kw) -> bool:
        fused_calls.append(x_in.shape[0])
        return True

    def _rec_triton(_w, _y, x_in, *_a, **_kw) -> bool:
        triton_calls.append(x_in.shape[0])
        return True

    x12 = torch.zeros(12, hidden, dtype=torch.bfloat16).as_subclass(_NPUTensorProxy)
    y12 = torch.zeros(12, 2 * inter, dtype=torch.bfloat16).as_subclass(_NPUTensorProxy)
    x24 = torch.zeros(24, hidden, dtype=torch.bfloat16).as_subclass(_NPUTensorProxy)
    y24 = torch.zeros(24, 2 * inter, dtype=torch.bfloat16).as_subclass(_NPUTensorProxy)
    pa = torch.zeros(1, 1, 2 * rank, hidden, dtype=torch.bfloat16)
    pb = torch.zeros(1, 1, 2 * rank, 2 * inter, dtype=torch.bfloat16)
    wid = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wid] = w
    with (
        patch.object(w, "_try_lora_linear_fused_bgmv", side_effect=_rec_fused),
        patch.object(lora_ops, "_try_lora_linear_triton", side_effect=_rec_triton),
    ):
        with patch.object(lora_ops, "_lora_is_capturing", return_value=True):
            lora_ops.lora_linear(wid, y12, x12, [da0, da1], [db0, db1], 1.0, [inter, inter], pa, pb, True)
            lora_ops.lora_linear(wid, y24, x24, [da0, da1], [db0, db1], 1.0, [inter, inter], pa, pb, True)
        with patch.object(lora_ops, "_lora_is_capturing", return_value=False):
            lora_ops.lora_linear(wid, y24, x24, [da0, da1], [db0, db1], 1.0, [inter, inter], pa, pb, True)
    assert fused_calls == [12, 24]
    assert triton_calls == [24]


def test_stage_d_moe_metadata_drops_expand_2x_and_skips_fill_with_group_list() -> None:
    """Verify Stage D Commit 3: 3xN -> 1xN meta buffer shrink + 0 fill_(-1) when group_list tail-clear is active."""
    num_rows, hidden, inter, rank, experts = 24, 64, 32, 8, 4
    w = _make_wrapper(max_num_batched_tokens=64, max_loras=1, max_lora_rank=rank)
    w13_a_p = torch.randn(1, experts, 2, rank, hidden, dtype=torch.bfloat16)
    w13_b_p = torch.randn(1, experts, 2, inter, rank, dtype=torch.bfloat16)
    w2_a = (torch.randn(1, experts, rank, inter, dtype=torch.bfloat16),)
    w2_b = (torch.randn(1, experts, hidden, rank, dtype=torch.bfloat16),)
    ctx = SimpleNamespace(
        punica_wrapper=w,
        adapter_enabled=torch.tensor([1], dtype=torch.int32),
        w13_lora_a_stacked=(w13_a_p[:, :, 0], w13_a_p[:, :, 1]),
        w13_lora_b_stacked=(w13_b_p[:, :, 0], w13_b_p[:, :, 1]),
        w13_lora_a_packed=w13_a_p,
        w13_lora_b_packed=w13_b_p,
        w2_lora_a_stacked=w2_a,
        w2_lora_b_stacked=w2_b,
        top_k=6,
        replicated_batch=True,
    )

    class _FakeNPUDevice:
        type = "npu"

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeNPUDevice)

    fake_dev = _FakeNPUDevice()
    real_expanded = torch.arange(num_rows, dtype=torch.int64)
    real_topk = torch.zeros(num_rows, dtype=torch.int64)
    real_tok = torch.zeros(4, dtype=torch.int64)
    real_gl = torch.tensor([6, 6, 6, 6], dtype=torch.int64)
    real_meta = torch.full((num_rows * 6,), 77, dtype=torch.int64)

    fill_calls: list[int] = []
    meta_sizes: list[int] = []
    op_calls: list[tuple] = []

    class _DevProxy(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return fake_dev

        def fill_(self, val):  # type: ignore[override]
            fill_calls.append(int(val))
            return super().fill_(val)

    def _fake_build_op(*args):
        op_calls.append(args)

    def _run_case(gl: torch.Tensor | None, gl_type: int, enable_2slice: bool):
        fill_calls.clear()
        meta_sizes.clear()
        op_calls.clear()
        w.bgmv_fused_shrink_expand_2slice = _ascendc_bgmv_fused_2slice_sim if enable_2slice else None
        exp_p = real_expanded.as_subclass(_DevProxy)
        gl_p = gl.as_subclass(_DevProxy) if gl is not None else None

        def _get_meta_buf(total_elems: int, device: object) -> torch.Tensor:
            meta_sizes.append(total_elems)
            return real_meta[:total_elems].as_subclass(_DevProxy)

        with patch.object(w, "_get_moe_lora_meta_buffer", side_effect=_get_meta_buf):
            fm_mod._try_fused_allgather_moe_lora_indices(
                ctx,
                exp_p,
                real_topk,
                real_tok,
                0,
                group_list=gl_p,
                group_list_type=gl_type,
            )
        return list(meta_sizes), list(fill_calls), list(op_calls)

    with (
        patch.object(fm_mod, "HAS_TRITON", True),
        patch.object(torch.ops.vllm, "build_allgather_moe_lora_indices", _fake_build_op, create=True),
    ):
        # Case 1: 2-slice enabled + group_list provided -> 1*N meta buf, 0 fill_(-1), write_expand_2x=False!
        ms, fc, oc = _run_case(real_gl, 1, enable_2slice=True)
        assert ms == [num_rows]
        assert fc == []
        assert len(oc) == 1
        assert oc[0][13] is False  # write_expand_2x
        assert oc[0][17] is not None and oc[0][18] == 1  # group_list forwarded, count mode

        # Case 2: 2-slice disabled + group_list=None -> legacy 3*N meta buf, 1 fill_(-1), write_expand_2x=True!
        ms2, fc2, oc2 = _run_case(None, 1, enable_2slice=False)
        assert ms2 == [3 * num_rows]
        assert fc2 == [-1]
        assert len(oc2) == 1
        assert oc2[0][13] is True  # write_expand_2x
        assert oc2[0][17] is None  # group_list omitted

        # Case 3: abnormal group_list (2D or mismatched length != num_experts) -> falls back to fill_(-1)!
        ms3, fc3, oc3 = _run_case(torch.tensor([12, 12], dtype=torch.int64), 1, enable_2slice=True)
        assert ms3 == [num_rows] and fc3 == [-1] and oc3[0][17] is None
        ms4, fc4, oc4 = _run_case(real_gl.view(2, 2), 1, enable_2slice=True)
        assert ms4 == [num_rows] and fc4 == [-1] and oc4[0][17] is None

    # Case 4: omitted expand_2x + late 2-slice gate failure -> rebuilds interleaved 2x with -1 preserved & exact parity.
    per_exp = torch.tensor([0, -1, 2, 1, -1, 3], dtype=torch.long)
    x_fb = torch.randn(6, hidden, dtype=torch.bfloat16) * 0.2
    y_fb = torch.randn(6, 2 * inter, dtype=torch.bfloat16) * 0.2
    y_fb_ref = y_fb.clone()
    tw_bf16 = torch.rand(6, dtype=torch.bfloat16)  # non-float32 triggers late 2-slice gate fallback!
    shrink_seen: list[torch.Tensor] = []
    expand_seen: list[torch.Tensor] = []

    def _sim_shrink(inp, wa, out, idx, scale):
        shrink_seen.append(idx.clone())
        wa3 = wa.reshape(-1, wa.shape[-2], wa.shape[-1])
        out.zero_()
        for i in range(inp.shape[0]):
            s = int(idx[i].item())
            if s >= 0:
                out[i] = (inp[i].float() @ wa3[s].float().T) * scale

    def _sim_expand(inp, wb, out, idx, off, sz, add_inputs=True):
        expand_seen.append(idx.clone())
        wb3 = wb.reshape(-1, wb.shape[-2], wb.shape[-1])
        for i in range(inp.shape[0]):
            s = int(idx[i].item())
            if s >= 0:
                d = (inp[i].float() @ wb3[s, :sz].float().T).to(out.dtype)
                out[i, off : off + sz] = (out[i, off : off + sz].float() + d.float()).to(out.dtype) if add_inputs else d

    w.bgmv_fused_shrink_expand_2slice = _ascendc_bgmv_fused_2slice_sim
    w.bgmv_shrink = _sim_shrink
    w.bgmv_expand_slice = _sim_expand
    w.add_lora_fused_moe(
        y_fb,
        x_fb,
        ctx.w13_lora_a_stacked,
        ctx.w13_lora_b_stacked,
        topk_weights=tw_bf16,
        expert_ids=None,
        adapter_enabled=ctx.adapter_enabled,
        mul_routed_weight=True,
        token_lora_mapping=torch.zeros(6, dtype=torch.long),
        lora_a_packed=w13_a_p,
        lora_b_packed=w13_b_p,
        precomputed_indices=(per_exp, None, None, experts),
    )
    assert len(shrink_seen) == 1 and len(expand_seen) == 1
    assert expand_seen[0].tolist() == [0, 1, -1, -1, 4, 5, 2, 3, -1, -1, 6, 7]
    for i in range(6):
        e = int(per_exp[i].item())
        if e < 0:
            torch.testing.assert_close(y_fb[i], y_fb_ref[i], atol=0.0, rtol=0.0)
        else:
            sc = float(tw_bf16[i].item())
            d0 = ((x_fb[i].float() @ w13_a_p[0, e, 0].float().T) * sc) @ w13_b_p[0, e, 0].float().T
            d1 = ((x_fb[i].float() @ w13_a_p[0, e, 1].float().T) * sc) @ w13_b_p[0, e, 1].float().T
            torch.testing.assert_close(y_fb[i, :inter].float(), y_fb_ref[i, :inter].float() + d0, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(y_fb[i, inter:].float(), y_fb_ref[i, inter:].float() + d1, atol=5e-2, rtol=5e-2)

    # Case 5: pre-check passes (mul_routed_weight=False, fused_2slice_enabled=True) and _try_fused_moe_2slice_w13_bgmv
    #         rejects late (can_use_bgmv_fused_shrink_expand_2slice returns False) -> rebuilds expand_2x at fallback.
    shrink_seen.clear()
    expand_seen.clear()
    y_late = torch.randn(6, 2 * inter, dtype=torch.bfloat16) * 0.2
    y_late_ref = y_late.clone()
    with patch.object(lora_ops, "can_use_bgmv_fused_shrink_expand_2slice", return_value=False):
        w.add_lora_fused_moe(
            y_late,
            x_fb,
            ctx.w13_lora_a_stacked,
            ctx.w13_lora_b_stacked,
            expert_ids=None,
            adapter_enabled=ctx.adapter_enabled,
            mul_routed_weight=False,
            token_lora_mapping=torch.zeros(6, dtype=torch.long),
            lora_a_packed=w13_a_p,
            lora_b_packed=w13_b_p,
            precomputed_indices=(per_exp, None, None, experts),
        )
    assert len(shrink_seen) == 1 and len(expand_seen) == 1
    assert expand_seen[0].tolist() == [0, 1, -1, -1, 4, 5, 2, 3, -1, -1, 6, 7]
    for i in range(6):
        e = int(per_exp[i].item())
        if e < 0:
            torch.testing.assert_close(y_late[i], y_late_ref[i], atol=0.0, rtol=0.0)
        else:
            d0 = (x_fb[i].float() @ w13_a_p[0, e, 0].float().T) @ w13_b_p[0, e, 0].float().T
            d1 = (x_fb[i].float() @ w13_a_p[0, e, 1].float().T) @ w13_b_p[0, e, 1].float().T
            torch.testing.assert_close(
                y_late[i, :inter].float(), y_late_ref[i, :inter].float() + d0, atol=5e-2, rtol=5e-2
            )
            torch.testing.assert_close(
                y_late[i, inter:].float(), y_late_ref[i, inter:].float() + d1, atol=5e-2, rtol=5e-2
            )


def test_stage_d_prefill_replay_overflows_max_batches_safely() -> None:
    """Prefill replay with max_batches=1 safely handles >1 SGMV runs, invalid rows, exceptions, and reuse."""
    w_pf = _make_wrapper(max_num_batched_tokens=8, max_loras=2, max_lora_rank=8, is_prefill=True)
    w_pf._seq_start_locs = torch.tensor([0], dtype=torch.long)
    w_pf._seq_lengths = torch.tensor([2], dtype=torch.long)
    w_pf._lora_indices_per_batch = torch.tensor([0], dtype=torch.long)
    w_pf.batch_size = 1
    w_pf.max_length = 2
    w_pf.token_nums = 2
    w_pf.no_lora = False
    w_pf._token_lora_indices[:2].copy_(torch.tensor([0, 0], dtype=torch.long))
    w_pf._single_lora_mask = torch.ones((8, 1), dtype=torch.bfloat16)
    w_pf._single_lora_mask_bool_buf = torch.ones((8, 1), dtype=torch.bool)
    w_pf._single_lora_mask_bool = w_pf._single_lora_mask_bool_buf
    w_pf.indices_len[0] = 2
    w_pf._single_lora_all_active_tokens = 2
    orig_start_ptr = w_pf._seq_start_locs.data_ptr()
    orig_len_ptr = w_pf._seq_lengths.data_ptr()
    orig_lora_ptr = w_pf._lora_indices_per_batch.data_ptr()

    def _apply_sgmv_ref(wrapper_obj: PunicaWrapperNPU, x_in: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor):
        seq_start, seq_len, lora_idx, bsz, _max_len, _tok_nums = wrapper_obj.prefill_metadata
        y_out = torch.zeros((x_in.shape[0], wb.shape[1]), dtype=torch.float32)
        for seg in range(bsz):
            s = int(seq_start[seg].item())
            ln = int(seq_len[seg].item())
            slot = int(lora_idx[seg].item())
            if slot >= 0:
                y_out[s : s + ln] += (x_in[s : s + ln].float() @ wa[slot].float().T) @ wb[slot].float().T
        return y_out

    wa_pf = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    wb_pf = torch.randn(2, 16, 8, dtype=torch.bfloat16)

    # Case A: valid rows=[1], num_actual_rows=1, num_padded_rows=2 -> [0, -1] (2 runs > max_batches=1)
    with w_pf.compact_for_replay(torch.tensor([1]), num_actual_rows=1, num_padded_rows=2):
        ss, sl, li, bs, ml, tn = w_pf.prefill_metadata
        assert (bs, ml, tn) == (2, 1, 2)
        assert ss.tolist() == [0, 1] and sl.tolist() == [1, 1] and li.tolist() == [0, -1]
        x2 = torch.randn(2, 16, dtype=torch.bfloat16)
        y2 = _apply_sgmv_ref(w_pf, x2, wa_pf, wb_pf)
        torch.testing.assert_close(y2[0], (x2[0].float() @ wa_pf[0].float().T) @ wb_pf[0].float().T)
        torch.testing.assert_close(y2[1], torch.zeros_like(y2[1]), atol=0.0, rtol=0.0)
    assert w_pf._seq_start_locs.data_ptr() == orig_start_ptr
    assert w_pf._seq_lengths.data_ptr() == orig_len_ptr
    assert w_pf._lora_indices_per_batch.data_ptr() == orig_lora_ptr
    assert (w_pf.batch_size, w_pf.max_length, w_pf.token_nums, w_pf.no_lora) == (1, 2, 2, False)

    # Case B: default rows_in_bounds=False with OOB rows=[1, 2] -> [0, -1] (2 runs > max_batches=1)
    with w_pf.compact_for_replay(torch.tensor([1, 2]), num_actual_rows=2):
        ss, sl, li, bs, ml, tn = w_pf.prefill_metadata
        assert (bs, ml, tn) == (2, 1, 2)
        assert ss.tolist() == [0, 1] and sl.tolist() == [1, 1] and li.tolist() == [0, -1]

    # Case C: interleaved multi-run (6 runs > max_batches=1) + exception restoration + short-batch reuse
    w_pf._token_lora_indices[:4].copy_(torch.tensor([0, 1, 0, 1], dtype=torch.long))
    w_pf.indices_len[0] = 4
    w_pf._single_lora_all_active_tokens = 0
    try:
        with w_pf.compact_for_replay(torch.tensor([0, -1, 1, 99, 2, -2]), num_actual_rows=6, num_padded_rows=7):
            ss, sl, li, bs, ml, tn = w_pf.prefill_metadata
            assert bs == 6 and tn == 7 and ml == 2
            assert li.tolist() == [0, -1, 1, -1, 0, -1]
            x7 = torch.randn(7, 16, dtype=torch.bfloat16)
            y7 = _apply_sgmv_ref(w_pf, x7, wa_pf, wb_pf)
            for idx_row, expected_slot in [(0, 0), (1, -1), (2, 1), (3, -1), (4, 0), (5, -1), (6, -1)]:
                if expected_slot < 0:
                    torch.testing.assert_close(y7[idx_row], torch.zeros_like(y7[idx_row]), atol=0.0, rtol=0.0)
                else:
                    exp_row = (x7[idx_row].float() @ wa_pf[expected_slot].float().T) @ wb_pf[expected_slot].float().T
                    torch.testing.assert_close(y7[idx_row], exp_row)
            raise RuntimeError("forced replay failure")
    except RuntimeError as exc:
        assert "forced replay failure" in str(exc)
    assert w_pf._seq_start_locs.data_ptr() == orig_start_ptr
    assert w_pf._seq_start_locs.tolist() == [0]
    assert w_pf._seq_lengths.tolist() == [2]
    assert w_pf._lora_indices_per_batch.tolist() == [0]
    assert (w_pf.batch_size, w_pf.max_length, w_pf.token_nums, w_pf.no_lora) == (1, 2, 2, False)

    # Short-batch reuse right after 6-run interleaved prefill replay
    with w_pf.compact_for_replay(torch.tensor([1]), num_actual_rows=1):
        ss, sl, li, bs, ml, tn = w_pf.prefill_metadata
        assert (bs, ml, tn) == (1, 1, 1)
        assert ss.tolist() == [0] and sl.tolist() == [1] and li.tolist() == [1]


def test_stage_d_a3_triton_lora_enables_fused_bgmv_dense_and_moe() -> None:
    """Atlas A3 (_use_triton_lora=True) enables & invokes fused 1-slice and 2-slice AscendC BGMV."""
    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.lora import punica_npu as pn_mod
    from vllm_ascend.lora import triton_ops
    from vllm_ascend.utils import AscendDeviceType

    fake_profile = SimpleNamespace(supports=lambda cap: cap == HardwareCapability.LORA_CUSTOM_OPS)
    lora_cfg = SimpleNamespace(max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16)

    with (
        patch.object(pn_mod, "refresh_all_lora_classes"),
        patch.object(pn_mod, "get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(pn_mod, "get_current_hardware_profile", return_value=fake_profile),
    ):
        wrapper = PunicaWrapperNPU(max_num_batched_tokens=32, max_batches=4, device="cpu", lora_config=lora_cfg)

    assert wrapper._use_triton_lora is True
    assert wrapper._single_lora_slot is True
    assert wrapper.bgmv_shrink is triton_ops.bgmv_shrink
    assert wrapper.bgmv_expand_slice is triton_ops.bgmv_expand_slice
    assert wrapper.bgmv_fused_shrink_expand is lora_ops.bgmv_fused_shrink_expand
    assert wrapper.bgmv_fused_shrink_expand_2slice is lora_ops.bgmv_fused_shrink_expand_2slice

    wrapper.is_prefill = False
    wrapper.no_lora = False
    wrapper._token_lora_indices[:6].copy_(torch.tensor([0, -1, 0, 0, -1, 0], dtype=torch.long))
    wrapper.indices_len[0] = 6

    fused_1s_calls: list[tuple] = []
    fused_2s_calls: list[tuple] = []

    def _sim_1s(*args):
        fused_1s_calls.append(args)
        return _ascendc_bgmv_fused_sim(*args)

    def _sim_2s(*args):
        fused_2s_calls.append(args)
        return _ascendc_bgmv_fused_2slice_sim(*args)

    fake_c_ascend = SimpleNamespace(
        bgmv_fused_shrink_expand=_sim_1s,
        bgmv_fused_shrink_expand_2slice=_sim_2s,
    )
    torch.manual_seed(2026)
    hidden, inter, rank, experts = 64, 32, 8, 4

    with patch.object(torch.ops, "_C_ascend", fake_c_ascend, create=True):
        assert wrapper._fused_bgmv_enabled(torch.bfloat16) is True
        assert wrapper._fused_bgmv_2slice_enabled(torch.bfloat16) is True

        # 1) Dense 1-slice via _lora_linear_kernel
        x_d = torch.randn(6, hidden, dtype=torch.bfloat16) * 0.2
        y_d1 = torch.randn(6, inter, dtype=torch.bfloat16) * 0.2
        a_d1 = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16) * 0.2
        b_d1 = torch.randn(1, 1, inter, rank, dtype=torch.bfloat16) * 0.2
        wrapper._lora_linear_kernel(y_d1, x_d, (a_d1,), (b_d1,), 1.0, (inter,), add_inputs=True)
        assert len(fused_1s_calls) == 1

        # 2) Dense 2-slice via _lora_linear_kernel
        y_d2 = torch.randn(6, 2 * inter, dtype=torch.bfloat16) * 0.2
        a_d2 = torch.randn(1, 1, rank, hidden, dtype=torch.bfloat16) * 0.2
        b_d2 = torch.randn(1, 1, inter, rank, dtype=torch.bfloat16) * 0.2
        wrapper._lora_linear_kernel(y_d2, x_d, (a_d1, a_d2), (b_d1, b_d2), 1.0, (inter, inter), add_inputs=True)
        assert len(fused_2s_calls) == 1

        # 2b) Dense _lora_linear_kernel with add_inputs=False must NOT hit fused BGMV
        triton_linear_mock = Mock()
        with patch.object(triton_ops, "lora_linear", triton_linear_mock):
            wrapper._lora_linear_kernel(y_d1.clone(), x_d, (a_d1,), (b_d1,), 1.0, (inter,), add_inputs=False)
        assert len(fused_1s_calls) == 1
        assert triton_linear_mock.call_count == 1

        # 3) MoE w13 2-slice -> hits bgmv_fused_shrink_expand_2slice
        w13_a_p = torch.randn(1, experts, 2, rank, hidden, dtype=torch.bfloat16) * 0.2
        w13_b_p = torch.randn(1, experts, 2, inter, rank, dtype=torch.bfloat16) * 0.2
        y_w13 = torch.randn(6, 2 * inter, dtype=torch.bfloat16) * 0.2
        expert_ids = torch.tensor([0, 1, 2, 3, 1, 0], dtype=torch.long)
        adapter_enabled = torch.tensor([1], dtype=torch.int64)
        wrapper.add_lora_fused_moe(
            y=y_w13,
            x=x_d,
            lora_a_stacked=(w13_a_p[:, :, 0], w13_a_p[:, :, 1]),
            lora_b_stacked=(w13_b_p[:, :, 0], w13_b_p[:, :, 1]),
            expert_ids=expert_ids,
            adapter_enabled=adapter_enabled,
            token_lora_mapping=wrapper._token_lora_indices[:6],
            lora_a_packed=w13_a_p,
            lora_b_packed=w13_b_p,
        )
        assert len(fused_2s_calls) == 2

        # 4) MoE w2 1-slice -> hits bgmv_fused_shrink_expand
        w2_a = torch.randn(1, experts, rank, inter, dtype=torch.bfloat16) * 0.2
        w2_b = torch.randn(1, experts, hidden, rank, dtype=torch.bfloat16) * 0.2
        x_w2 = torch.randn(6, inter, dtype=torch.bfloat16) * 0.2
        y_w2 = torch.randn(6, hidden, dtype=torch.bfloat16) * 0.2
        wrapper.add_lora_fused_moe(
            y=y_w2,
            x=x_w2,
            lora_a_stacked=(w2_a,),
            lora_b_stacked=(w2_b,),
            expert_ids=expert_ids,
            adapter_enabled=adapter_enabled,
            token_lora_mapping=wrapper._token_lora_indices[:6],
        )
        assert len(fused_1s_calls) == 2

        # 5) Monkeypatching bgmv_shrink cleanly disables fused BGMV (unit-test compatibility)
        orig_shrink = wrapper.bgmv_shrink
        wrapper.bgmv_shrink = lambda *a, **kw: None
        assert wrapper._fused_bgmv_enabled(torch.bfloat16) is False
        assert wrapper._fused_bgmv_2slice_enabled(torch.bfloat16) is False
        wrapper.bgmv_shrink = orig_shrink
        assert wrapper._fused_bgmv_enabled(torch.bfloat16) is True
        assert wrapper._fused_bgmv_2slice_enabled(torch.bfloat16) is True


def test_stage_d_ep_allgather_linear_expert_map_hits_fused_triton_and_caches() -> None:
    """Linear non-None EP expert_map routes into fused Triton AllGather metadata with 0 sync during capture."""
    global_experts, ep_size, ep_rank = 256, 8, 3
    local_experts = global_experts // ep_size  # 32
    expected_offset = ep_rank * local_experts  # 96

    linear_map = torch.full((global_experts,), -1, dtype=torch.int32)
    linear_map[expected_offset : expected_offset + local_experts] = torch.arange(local_experts, dtype=torch.int32)

    wrapper = _make_wrapper(max_num_batched_tokens=16, max_loras=1, max_lora_rank=8)
    wrapper._token_lora_indices[:4].copy_(torch.tensor([0, -1, 0, 0], dtype=torch.long))
    wrapper.indices_len[0] = 4

    ctx = SimpleNamespace(
        punica_wrapper=wrapper,
        use_ep=True,
        ep_rank=ep_rank,
        ep_size=ep_size,
        dp_size=1,
        global_num_experts=global_experts,
        local_num_experts=local_experts,
        top_k=2,
        replicated_batch=True,
        expert_map=linear_map,
        gathered_lora_indices=None,
    )
    topk_ids = torch.tensor([[96, 12], [127, 97], [200, 100], [98, 255]], dtype=torch.int32)
    expanded_row_idx = torch.tensor([0, -1, 1, 2, -1, 3, 4, -1], dtype=torch.int32)

    fused_calls: list[int] = []
    sentinel = (torch.zeros(8, dtype=torch.long), torch.zeros(8, dtype=torch.long))

    def _fake_fused(lora_ctx, exp, topk, slots, ep_offset, **kwargs):
        fused_calls.append(ep_offset)
        return sentinel

    with (
        patch.object(fm_mod, "_try_fused_allgather_moe_lora_indices", side_effect=_fake_fused),
        patch.object(
            fm_mod, "_detect_linear_expert_map_offset", wraps=fm_mod._detect_linear_expert_map_offset
        ) as detect_spy,
    ):
        # First call outside capture: detects linear offset once & caches it.
        out1 = _recover_moe_lora_routing_allgather(ctx, expanded_row_idx, topk_ids)
        assert out1 is sentinel
        assert fused_calls == [expected_offset]
        assert detect_spy.call_count == 1

        # Second call inside graph capture: cache hit with ZERO calls to _detect_linear_expert_map_offset!
        with patch.object(fm_mod, "_is_lora_graph_capturing", return_value=True):
            out2 = _recover_moe_lora_routing_allgather(ctx, expanded_row_idx, topk_ids)
        assert out2 is sentinel
        assert fused_calls == [expected_offset, expected_offset]
        assert detect_spy.call_count == 1

        # In-place mutation increments _version and invalidates the cache -> non-linear fallback.
        linear_map[0] = 0
        out3 = _recover_moe_lora_routing_allgather(ctx, expanded_row_idx, topk_ids)
        assert out3 is not sentinel
        assert fused_calls == [expected_offset, expected_offset]
        assert detect_spy.call_count == 2

    # Uncached linear map during graph capture must NOT call _detect_linear_expert_map_offset (no host sync).
    fresh_linear_map = torch.full((global_experts,), -1, dtype=torch.int32)
    fresh_linear_map[expected_offset : expected_offset + local_experts] = torch.arange(local_experts, dtype=torch.int32)
    uncached_ctx = SimpleNamespace(**{**ctx.__dict__, "expert_map": fresh_linear_map})
    uncached_ctx.__dict__.pop("_linear_expert_map_cache", None)
    with (
        patch.object(fm_mod, "_is_lora_graph_capturing", return_value=True),
        patch.object(
            fm_mod, "_detect_linear_expert_map_offset", side_effect=AssertionError("host sync during capture!")
        ),
        patch.object(fm_mod, "_try_fused_allgather_moe_lora_indices", side_effect=_fake_fused),
    ):
        exp_cap, lora_cap = _recover_moe_lora_routing_allgather(uncached_ctx, expanded_row_idx, topk_ids)
    assert exp_cap[:5].tolist() == [0, 31, 1, 4, 2]
    assert lora_cap.tolist() == [0, -1, -1, 0, 0, -1, -1, -1]

    # Non-linear (round-robin) expert_map falls back to general scatter with exact parity.
    rr_map = torch.full((global_experts,), -1, dtype=torch.int32)
    for local_id in range(local_experts):
        rr_map[local_id * ep_size + ep_rank] = local_id
    rr_ctx = SimpleNamespace(**{**ctx.__dict__, "expert_map": rr_map})
    rr_ctx.__dict__.pop("_linear_expert_map_cache", None)
    rr_topk = torch.tensor([[3, 0], [11, 19], [1, 27], [35, 2]], dtype=torch.int32)
    rr_exp_idx = torch.tensor([0, -1, 1, 2, -1, 3, 4, -1], dtype=torch.int32)
    with patch.object(
        fm_mod, "_try_fused_allgather_moe_lora_indices", side_effect=AssertionError("must not call fused on non-linear")
    ):
        exp_rr, lora_rr = _recover_moe_lora_routing_allgather(rr_ctx, rr_exp_idx, rr_topk)
    assert exp_rr[:5].tolist() == [0, 1, 2, 3, 4]
    assert lora_rr.tolist() == [0, -1, -1, 0, 0, -1, -1, -1]

    # AscendFusedMoEWithLoRA._build_lora_context pre-populates _linear_expert_map_cache eagerly before capture.
    from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

    fake_base_ctx = MoELoRAContext(
        punica_wrapper=wrapper,
        w13_lora_a_stacked=(torch.zeros(1, local_experts, 8, 16, dtype=torch.bfloat16),),
        w13_lora_b_stacked=(torch.zeros(1, local_experts, 16, 8, dtype=torch.bfloat16),),
        w2_lora_a_stacked=(torch.zeros(1, local_experts, 8, 16, dtype=torch.bfloat16),),
        w2_lora_b_stacked=(torch.zeros(1, local_experts, 16, 8, dtype=torch.bfloat16),),
        adapter_enabled=torch.tensor([1], dtype=torch.int64),
        max_loras=1,
        top_k=2,
        w13_num_slices=1,
        fully_sharded=False,
        tp_rank=0,
        tp_size=1,
        local_num_experts=local_experts,
        use_tuned_config=False,
    )
    stub_moe = AscendFusedMoEWithLoRA.__new__(AscendFusedMoEWithLoRA)
    torch.nn.Module.__init__(stub_moe)
    stub_moe.base_layer = SimpleNamespace(routed_experts=SimpleNamespace(ascend_expert_map=fresh_linear_map))
    stub_moe.moe_config = SimpleNamespace(
        num_experts=global_experts,
        dp_size=1,
        moe_parallel_config=SimpleNamespace(use_ep=True, ep_rank=ep_rank, ep_size=ep_size, dp_size=1),
    )
    stub_moe._lora_slots = {0}
    stub_moe._ep_lora_slots = {0}
    stub_moe._w13_lora_a_packed = None
    stub_moe._w13_lora_b_packed = None
    with patch.object(fm_mod.FusedMoEWithLoRA, "_build_lora_context", return_value=fake_base_ctx):
        built_ctx = stub_moe._build_lora_context()
    assert built_ctx._linear_expert_map_cache == (
        fresh_linear_map,
        int(fresh_linear_map._version),
        local_experts,
        expected_offset,
    )


def test_stage_e1_zero_sync_compute_meta_parity_and_no_unique_consecutive() -> None:
    """Stage E-1: pure-Python compute_meta matches upstream bit-for-bit with 0 unique_consecutive syncs."""
    import numpy as np
    from vllm.lora.punica_wrapper import utils as punica_utils
    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

    from vllm_ascend.lora import punica_npu as pn_mod

    def _host_copy(data, device=None, dtype=None, **kwargs):
        return torch.tensor(data, dtype=dtype, device=device)

    cases = [
        # (max_loras, lora_index_to_id, index_mapping, prompt_mapping, is_prefill)
        (1, [7], (7,) * 48, (7,) * 8, True),  # DSpark K=5 c=8 all-active slot0
        (1, [7], (0,) * 16, (0,) * 4, True),  # all base -> no_lora=True
        (1, [7], (7,), (7,), True),  # single-token prefill
        (1, [7], (7,), (7,), False),  # single-token decode
        (1, [7], (0, -1, 7, 7, 0, -1, 7), (0, 7, 0, 7), True),  # adjacent 0 & -1 merge
        (3, [10, 20, 30], tuple(np.array([10, 20, 0, 30], dtype=np.int32).repeat([3, 2, 4, 5])), (10, 20, 0, 30), True),
        (3, [10, 20, 30], (20, 20, 20, 20), (20, 20), True),  # uniform non-zero slot (slot 1)
        (3, [10, 20, 30], (30, 10, 30, 0, 20, -1, 10), (30, 10, 30, 0, 20, 0, 10), True),
    ]

    class _RefPunica(PunicaWrapperBase):
        def add_shrink(self, *args, **kwargs):
            return None

        def add_expand(self, *args, **kwargs):
            return None

        def add_lora_embedding(self, *args, **kwargs):
            return None

        def add_lora_linear(self, *args, **kwargs):
            return None

        def add_lora_logits(self, *args, **kwargs):
            return None

        def apply_lora_full_linear(self, *args, **kwargs):
            return None

    with (
        patch.object(pn_mod, "refresh_all_lora_classes"),
        patch.object(punica_utils, "async_tensor_h2d", side_effect=_host_copy),
    ):
        for max_loras, lora_index_to_id, index_mapping, prompt_mapping, is_prefill in cases:
            lora_cfg = SimpleNamespace(
                max_loras=max_loras, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            )
            npu_w = PunicaWrapperNPU(64, 16, torch.device("cpu"), lora_config=lora_cfg)
            ref_w = _RefPunica(64, 16, torch.device("cpu"))
            mapping = SimpleNamespace(
                index_mapping=index_mapping,
                prompt_mapping=prompt_mapping,
                is_prefill=is_prefill,
            )
            # Compute upstream reference first (calls torch.unique_consecutive).
            ref_w.update_metadata(mapping, lora_index_to_id, max_loras, 32000)

            # Now forbid torch.unique_consecutive completely during PunicaWrapperNPU.update_metadata!
            with patch.object(
                torch, "unique_consecutive", side_effect=AssertionError("NPU unique_consecutive sync forbidden!")
            ):
                npu_w.update_metadata(mapping, lora_index_to_id, max_loras, 32000)

            assert npu_w.indices_len == ref_w.indices_len
            assert npu_w.is_prefill == ref_w.is_prefill
            torch.testing.assert_close(npu_w.token_lora_indices, ref_w.token_lora_indices, atol=0, rtol=0)
            torch.testing.assert_close(npu_w.sampler_indices, ref_w.sampler_indices, atol=0, rtol=0)
            torch.testing.assert_close(npu_w.sampler_indices_padded, ref_w.sampler_indices_padded, atol=0, rtol=0)
            emb_len = ref_w.indices_len[3]
            torch.testing.assert_close(
                npu_w._embeddings_indices[:emb_len], ref_w._embeddings_indices[:emb_len], atol=0, rtol=0
            )
            if is_prefill:
                n_ss, n_sl, n_li, n_bs, n_ml, n_tn = npu_w.prefill_metadata
                r_ss, r_sl, r_li, r_bs, r_ml, r_tn = ref_w.prefill_metadata
                assert (n_bs, n_ml, n_tn, npu_w.no_lora) == (r_bs, r_ml, r_tn, ref_w.no_lora)
                torch.testing.assert_close(n_ss, r_ss, atol=0, rtol=0)
                torch.testing.assert_close(n_sl, r_sl, atol=0, rtol=0)
                torch.testing.assert_close(n_li, r_li, atol=0, rtol=0)

        # Empty batch (num_tokens == 0) completes cleanly with 0 syncs instead of crashing on max().item().
        w_empty = PunicaWrapperNPU(
            16,
            4,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            ),
        )
        with patch.object(torch, "unique_consecutive", side_effect=AssertionError("sync forbidden!")):
            w_empty.update_metadata(
                SimpleNamespace(index_mapping=(), prompt_mapping=(), is_prefill=True), [1], 1, 32000
            )
        assert (w_empty.batch_size, w_empty.max_length, w_empty.token_nums, w_empty.no_lora) == (0, 0, 0, True)

        # Steady-state cache hit + mutation anti-proof + capture bypass on non-CPU H2D path.
        h2d_calls: list[list[list[int]]] = []

        def _spy_h2d(data, device=None, dtype=None, **kwargs):
            h2d_calls.append(data)
            return torch.tensor(data, dtype=dtype, device="cpu")

        class _FakeNpuBuf:
            """Minimal proxy exposing device.type == 'npu' while delegating tensor ops to CPU."""

            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.device = SimpleNamespace(type="npu")
                self.dtype = t.dtype

            @property
            def _version(self) -> int:
                return self._t._version

            def __getitem__(self, key):
                return self._t[key]

        w_cache = _make_wrapper(max_num_batched_tokens=16, max_loras=1, max_lora_rank=8, is_prefill=True)
        raw_ss = torch.zeros(4, dtype=torch.long)
        raw_sl = torch.zeros(4, dtype=torch.long)
        raw_li = torch.zeros(4, dtype=torch.long)
        w_cache._seq_start_locs = _FakeNpuBuf(raw_ss)  # type: ignore[assignment]
        w_cache._seq_lengths = _FakeNpuBuf(raw_sl)  # type: ignore[assignment]
        w_cache._lora_indices_per_batch = _FakeNpuBuf(raw_li)  # type: ignore[assignment]
        with patch.object(punica_utils, "async_tensor_h2d", side_effect=_spy_h2d):
            w_cache._write_prefill_metadata([0], [48], [0], 1, 48, 48, False)
            assert len(h2d_calls) == 1 and h2d_calls[0] == [[0], [48], [0]]
            # Identical steady-state decode step -> cache hit, 0 H2D copies!
            w_cache._write_prefill_metadata([0], [48], [0], 1, 48, 48, False)
            assert len(h2d_calls) == 1
            # Mutation anti-proof: external in-place write increments _version -> cache MUST miss and rewrite!
            raw_sl[0] = 999
            w_cache._write_prefill_metadata([0], [48], [0], 1, 48, 48, False)
            assert len(h2d_calls) == 2 and int(raw_sl[0].item()) == 48
            # During graph capture, cache skip is disabled so writes are always recorded.
            with patch.object(w_cache, "_is_capturing", return_value=True):
                w_cache._write_prefill_metadata([0], [48], [0], 1, 48, 48, False)
            assert len(h2d_calls) == 3


def test_stage_e1_decoder_replay_zero_sync_prefill_metadata() -> None:
    """Stage E-1: AscendDecoderReplayLayers + compact_for_replay never call unique_consecutive."""
    from vllm.lora.punica_wrapper import utils as punica_utils

    from vllm_ascend.lora import punica_npu as pn_mod

    def _host_copy(data, device=None, dtype=None, **kwargs):
        return torch.tensor(data, dtype=dtype, device=device)

    with (
        patch.object(pn_mod, "refresh_all_lora_classes"),
        patch.object(punica_utils, "async_tensor_h2d", side_effect=_host_copy),
        patch.object(torch, "unique_consecutive", side_effect=AssertionError("NPU unique_consecutive sync forbidden!")),
    ):
        # 1) Uniform slot-0 prefill through AscendDecoderReplayLayers (unpadded + padded): 0 unique_consecutive.
        w1 = PunicaWrapperNPU(
            16,
            4,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            ),
        )
        w1.update_metadata(SimpleNamespace(index_mapping=(5,) * 6, prompt_mapping=(5,), is_prefill=True), [5], 1, 100)
        orig_ptr = w1._token_lora_indices.data_ptr()
        observed: list[tuple[int, list[int], list[int], list[int], int, int]] = []

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(kv_source_layer_ids=[2], engram_layer_ids=[], sliding_window=2)
                self.end_layer = 4
                self.use_sequence_parallel = False
                self.topk_indices_buffer = torch.arange(6)
                self.candidate_indices_buffer = torch.arange(6)
                self.candidate_lengths_buffer = torch.arange(6)
                self.topk_lengths_buffer = torch.arange(6)
                self.holder = torch.nn.Module()
                self.holder.punica_wrapper = w1

            def _run_replay_layers(self, hidden, optional, positions):
                ss, sl, li, bs, ml, tn = w1.prefill_metadata
                observed.append((w1._token_lora_indices.data_ptr(), ss.tolist(), sl.tolist(), li.tolist(), bs, tn))
                return (hidden,)

        cfg = SimpleNamespace(
            cache_config=SimpleNamespace(swa_bounded_replay=True),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            speculative_config=None,
            lora_config=SimpleNamespace(max_loras=1),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        )
        replay = replay_mod.make_decoder_replay(_FakeModel(), cfg)
        assert replay is not None
        replay.context_factory = nullcontext

        # 1a) Unpadded uniform slot-0 -> rows_in_bounds=True, zero-copy ptr, 1 segment [0],[3],[0].
        replay.rows = torch.tensor([3, 4, 5])
        replay.num_actual_rows = 3
        replay.num_padded_rows = None
        replay(torch.arange(6), None, torch.arange(6))
        assert observed[-1] == (orig_ptr, [0], [3], [0], 1, 3)

        # 1b) Padded uniform slot-0 -> rows_in_bounds=True, 2 segments [0, 3], [3, 2], [0, -1], 0 syncs!
        replay.num_padded_rows = 5
        replay(torch.arange(6), None, torch.arange(6))
        assert observed[-1][1:] == ([0, 3], [3, 2], [0, -1], 2, 5)

        # 2) Uniform non-zero slot (max_loras=2, slot 1) padded replay -> [0, 3], [3, 1], [1, -1].
        w2 = PunicaWrapperNPU(
            16,
            8,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_loras=2, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            ),
        )
        w2.update_metadata(
            SimpleNamespace(index_mapping=(20,) * 6, prompt_mapping=(20,), is_prefill=True), [10, 20], 2, 100
        )
        with w2.compact_for_replay(torch.tensor([1, 3, 5]), num_actual_rows=3, num_padded_rows=4, rows_in_bounds=True):
            ss, sl, li, bs, ml, tn = w2.prefill_metadata
            assert (bs, ml, tn) == (2, 3, 4)
            assert ss.tolist() == [0, 3] and sl.tolist() == [3, 1] and li.tolist() == [1, -1]
        assert w2.batch_size == 1 and w2.token_nums == 6 and w2._lora_indices_per_batch[0].item() == 1

        # 3) Mixed multi-LoRA direct _update_prefill_metadata / replay still avoids torch.unique_consecutive.
        w2.update_metadata(
            SimpleNamespace(index_mapping=(10, 20, 0, 20, 10, 10), prompt_mapping=(10, 20), is_prefill=True),
            [10, 20],
            2,
            100,
        )
        with w2.compact_for_replay(torch.tensor([0, 2, 3, 5]), num_actual_rows=4, num_padded_rows=5):
            ss, sl, li, bs, ml, tn = w2.prefill_metadata
            assert (bs, ml, tn) == (5, 1, 5)
            assert ss.tolist() == [0, 1, 2, 3, 4] and sl.tolist() == [1, 1, 1, 1, 1]
            assert li.tolist() == [0, -1, 1, 0, -1]


def test_stage_e2_inference_mode_version_guard_and_in_place_mutation_safety() -> None:
    """Verify inference_mode never hits tensor._version and never serves stale prefill metadata."""
    from vllm.lora.punica_wrapper import utils as punica_utils

    from vllm_ascend.lora import punica_npu as pn_mod

    def _host_copy(data, device=None, dtype=None, **kwargs):
        return torch.tensor(data, dtype=dtype, device=device)

    with (
        patch.object(pn_mod, "refresh_all_lora_classes"),
        patch.object(punica_utils, "async_tensor_h2d", side_effect=_host_copy),
        patch.object(torch, "unique_consecutive", side_effect=AssertionError("must not call unique_consecutive")),
        torch.inference_mode(),
    ):
        w = PunicaWrapperNPU(
            16,
            8,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            ),
        )
        assert w._token_lora_indices.is_inference()
        assert w._seq_start_locs.is_inference()

        m_pre = SimpleNamespace(index_mapping=(7,) * 6, prompt_mapping=(7,), is_prefill=True)
        w.update_metadata(m_pre, [7], 1, 100)
        assert w.prefill_metadata[0].tolist() == [0]
        assert w.prefill_metadata[1].tolist() == [6]
        assert w.prefill_metadata[2].tolist() == [0]

        # Mutation anti-proof: under inference_mode, _prefill_meta_cache is bypassed so direct
        # external mutation of _seq_lengths cannot return stale values on the next write.
        w._seq_lengths[0] = 99
        w.update_metadata(m_pre, [7], 1, 100)
        assert w.prefill_metadata[1].tolist() == [6]

        with w.compact_for_replay(torch.tensor([1, 2, 3]), num_actual_rows=3, num_padded_rows=5, rows_in_bounds=True):
            ss, sl, li, bs, ml, tn = w.prefill_metadata
            assert (bs, ml, tn) == (2, 3, 5)
            assert ss.tolist() == [0, 3] and sl.tolist() == [3, 2] and li.tolist() == [0, -1]

        # Decode steady-state under inference_mode also succeeds without reading ._version.
        m_dec = SimpleNamespace(index_mapping=(7,) * 4, prompt_mapping=(7,) * 4, is_prefill=False)
        w.update_metadata(m_dec, [7], 1, 100)
        w.update_metadata(m_dec, [7], 1, 100)
        assert w.token_lora_indices.tolist() == [0, 0, 0, 0]

        # expert_map._version guard under inference_mode.
        emap = torch.tensor([-1, -1, 0, 1, -1, -1], dtype=torch.int32)
        assert emap.is_inference()
        ctx = SimpleNamespace(punica_wrapper=w)
        assert fm_mod._get_linear_expert_map_offset(ctx, emap, 2) == 2
        assert fm_mod._get_linear_expert_map_offset(ctx, emap, 2) == 2


def test_stage_e2_decode_metadata_steady_state_cache_and_invalidation() -> None:
    """Steady-state decode update_metadata skips convert_mapping across replays and invalidates safely."""
    from vllm.lora.punica_wrapper import utils as punica_utils
    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

    from vllm_ascend.lora import punica_npu as pn_mod

    def _host_copy(data, device=None, dtype=None, **kwargs):
        return torch.tensor(data, dtype=dtype, device=device)

    with (
        patch.object(pn_mod, "refresh_all_lora_classes"),
        patch.object(punica_utils, "async_tensor_h2d", side_effect=_host_copy),
    ):
        w = PunicaWrapperNPU(
            16,
            8,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16
            ),
        )
        m1 = SimpleNamespace(index_mapping=(3,) * 6, prompt_mapping=(3,) * 6, is_prefill=False)
        calls = 0
        orig_update_base = PunicaWrapperBase._update_base_metadata

        def _counting_update_base(self_w, *args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_update_base(self_w, *args, **kwargs)

        with patch.object(PunicaWrapperBase, "_update_base_metadata", _counting_update_base):
            w.update_metadata(m1, [3], 1, 100)
            assert calls == 1
            # Repeat identical decode step -> 0 _update_base_metadata calls!
            w.update_metadata(m1, [3], 1, 100)
            assert calls == 1
            # Replay enter/exit preserves original buffers -> next identical decode still hits cache!
            with w.compact_for_replay(torch.tensor([0, 1, 2]), num_actual_rows=3, rows_in_bounds=True):
                assert w.token_lora_indices.tolist() == [0, 0, 0]
            w.update_metadata(m1, [3], 1, 100)
            assert calls == 1
            # Direct external in-place mutation of _token_lora_indices busts cache via ._version!
            w._token_lora_indices[0] = -1
            w.update_metadata(m1, [3], 1, 100)
            assert calls == 2
            assert w.token_lora_indices.tolist() == [0] * 6
            # Mapping change busts cache immediately.
            m2 = SimpleNamespace(index_mapping=(3, 0, 3, 3, 3, 3), prompt_mapping=(3,) * 6, is_prefill=False)
            w.update_metadata(m2, [3], 1, 100)
            assert calls == 3
            assert w.token_lora_indices.tolist() == [0, -1, 0, 0, 0, 0]


def test_stage_e2_all2all_repeat_interleave_uses_explicit_output_size() -> None:
    """Ensure AlltoAll routing recovery passes output_size to avoid device->host stream sync."""
    ctx = SimpleNamespace(
        replicated_batch=True,
        local_num_experts=3,
        exchanged_lora_indices=torch.tensor([0, 0, -1, 0], dtype=torch.long),
    )
    gl = torch.tensor([1, 2, 1], dtype=torch.long)
    seen_output_sizes: list[int | None] = []
    orig_ri = torch.repeat_interleave

    def _spy_ri(*args, **kwargs):
        seen_output_sizes.append(kwargs.get("output_size"))
        return orig_ri(*args, **kwargs)

    with patch.object(torch, "repeat_interleave", side_effect=_spy_ri):
        exp_rows, lora_rows = fm_mod._recover_moe_lora_routing_all2all(ctx, gl)
    assert seen_output_sizes == [4]
    assert exp_rows.tolist() == [0, 1, 1, 2]
    assert lora_rows.tolist() == [0, 0, -1, 0]

    bad_gl = torch.tensor([1, 1, 1], dtype=torch.long)
    with pytest.raises(AssertionError, match="misaligned"):
        fm_mod._recover_moe_lora_routing_all2all(ctx, bad_gl)


def test_stage_e2_active_quant_custom_ops_and_w4a8_group_list_cache() -> None:
    """Verify active-row Triton fake ops, quant_moe NPU dispatch gates, and W4A8 group_list cache."""
    import vllm_ascend.lora.quant_moe as qm_mod
    import vllm_ascend.ops.triton.moe_lora_metadata as meta_mod
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicLinearMethod

    assert hasattr(torch.ops.vllm, "moe_lora_active_dynamic_quant")
    assert hasattr(torch.ops.vllm, "moe_lora_active_swiglu_dynamic_quant")

    x_fake = torch.empty((16, 64), dtype=torch.bfloat16)
    gl_fake = torch.tensor([4, 4], dtype=torch.int64)
    q_f, s_f = meta_mod._moe_lora_active_dynamic_quant_fake(x_fake, gl_fake, 1)
    assert q_f.shape == (16, 64) and q_f.dtype == torch.int8
    assert s_f.shape == (16,) and s_f.dtype == torch.float32

    gu_fake = torch.empty((16, 128), dtype=torch.bfloat16)
    act_f, q2_f, s2_f = meta_mod._moe_lora_active_swiglu_dynamic_quant_fake(gu_fake, gl_fake, 1, 0.0)
    assert act_f.shape == (16, 64) and act_f.dtype == torch.bfloat16
    assert q2_f.shape == (16, 64) and q2_f.dtype == torch.int8
    assert s2_f.shape == (16,) and s2_f.dtype == torch.float32

    # CPU tensors must stay on fallback path.
    assert qm_mod._can_use_active_row_group_list(x_fake, gl_fake, 1) is False
    assert qm_mod._is_standard_silu_activation(None) is True
    assert qm_mod._is_standard_silu_activation("silu") is True
    assert qm_mod._is_standard_silu_activation("situ") is False

    # W4A8 linear group_list scalar cache: reuses tensor outside capture, does not mutate cache during capture.
    qcfg = SimpleNamespace(quant_description={}, get_name=lambda: "ascend")
    with patch(
        "vllm_ascend.quantization.methods.w4a8.w4a8.get_current_vllm_config",
        return_value=SimpleNamespace(quant_config=qcfg),
    ):
        method = AscendW4A8DynamicLinearMethod()

    layer = SimpleNamespace(
        weight=torch.zeros((1, 16, 8), dtype=torch.int32),
        weight_scale=torch.ones(64, dtype=torch.int64),
        scale_bias=torch.zeros(64, dtype=torch.float32),
    )
    seen_gl: list[torch.Tensor] = []

    def _fake_gmm(**kwargs):
        seen_gl.append(kwargs["group_list"])
        return [torch.zeros((kwargs["x"][0].shape[0], 64), dtype=torch.bfloat16)]

    with (
        patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_dynamic_quant",
            side_effect=lambda t, **_: (torch.zeros_like(t, dtype=torch.int8), torch.ones(t.shape[0])),
            create=True,
        ),
        patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_grouped_matmul",
            side_effect=_fake_gmm,
            create=True,
        ),
        patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch.npu.is_current_stream_capturing", return_value=False),
    ):
        method.apply(layer, torch.randn(4, 16, dtype=torch.bfloat16))
        method.apply(layer, torch.randn(4, 16, dtype=torch.bfloat16))
        assert len(seen_gl) == 2 and seen_gl[0] is seen_gl[1] and seen_gl[0].tolist() == [4]

    with (
        patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_dynamic_quant",
            side_effect=lambda t, **_: (torch.zeros_like(t, dtype=torch.int8), torch.ones(t.shape[0])),
            create=True,
        ),
        patch(
            "vllm_ascend.quantization.methods.w4a8.w4a8.torch_npu.npu_grouped_matmul",
            side_effect=_fake_gmm,
            create=True,
        ),
        patch("vllm_ascend.quantization.methods.w4a8.w4a8.torch.npu.is_current_stream_capturing", return_value=True),
    ):
        method.apply(layer, torch.randn(6, 16, dtype=torch.bfloat16))
        assert (torch.device("cpu"), 6) not in method._group_list_cache


def test_stage_e2_dsa_v41_multistream_lora_qkv_overlap_parity() -> None:
    """Verify DSA V4.1 LoRA KV overlap runs KV norm/RoPE/cache on aux stream with exact numeric parity."""
    from vllm_ascend.attention import dsa_v41

    stream_log: list[tuple[str, str]] = []
    cur_stream = ["main"]

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def record_event(self):
            stream_log.append(("record", self.name))
            return f"evt-{self.name}"

        def wait_event(self, evt) -> None:
            stream_log.append(("wait_event", f"{self.name}:{evt}"))

        def wait_stream(self, other) -> None:
            stream_log.append(("wait_stream", f"{self.name}:{other.name}"))

    main_s, aux_s = _FakeStream("main"), _FakeStream("aux")

    @contextmanager
    def _fake_switch(stream, enabled=True):
        prev = cur_stream[0]
        if enabled:
            cur_stream[0] = stream.name
        try:
            yield
        finally:
            cur_stream[0] = prev

    def _logged(tag: str, fn):
        def _inner(x):
            stream_log.append((tag, cur_stream[0]))
            return fn(x)

        return _inner

    torch.manual_seed(0)
    hs = torch.randn(4, 8, dtype=torch.bfloat16)
    wq_a_l = torch.nn.Linear(8, 6, bias=False, dtype=torch.bfloat16)
    wq_b_l = torch.nn.Linear(6, 8, bias=False, dtype=torch.bfloat16)
    wkv_l = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    written: list[torch.Tensor] = []

    attn = SimpleNamespace(
        wq_a=_logged("wq_a", wq_a_l),
        wq_b=_logged("wq_b", wq_b_l),
        wkv=_logged("wkv", wkv_l),
        q_norm=_logged("q_norm", lambda x: x * 1.1),
        kv_norm=_logged("kv_norm", lambda x: x * 0.9),
        head_dim=4,
        nope_head_dim=2,
        packed_cache_ops=None,
    )
    swa = SimpleNamespace(global_metadata=None, num_prefills=0, num_decodes=4, num_reqs=4)
    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = True

    with (
        patch.object(dsa_v41.torch.npu, "current_stream", return_value=main_s),
        patch.object(dsa_v41, "dsv4_dsa_overlap_stream", return_value=aux_s),
        patch.object(dsa_v41, "npu_stream_switch", _fake_switch),
        patch.object(
            impl,
            "_apply_rotary",
            side_effect=lambda _a, t, _c, _s: stream_log.append(("rope", cur_stream[0])),
        ),
        patch.object(
            impl,
            "_write_swa_cache",
            side_effect=lambda _a, _m, kv: (
                stream_log.append(("write_cache", cur_stream[0])),
                written.append(kv.clone()),
            ),
        ),
    ):
        q, qr, fin = impl._multistream_lora_qkv(attn, hs, None, None, swa)

    assert fin is None
    # All 3 LoRA linears stay serialized on main stream; KV Vector + cache write overlap on aux stream.
    assert ("wq_a", "main") in stream_log
    assert ("wkv", "main") in stream_log
    assert ("wq_b", "main") in stream_log
    assert ("kv_norm", "aux") in stream_log
    assert ("rope", "aux") in stream_log
    assert ("write_cache", "aux") in stream_log
    assert ("wait_stream", "main:aux") in stream_log

    ref_qr = wq_a_l(hs) * 1.1
    ref_q = wq_b_l(ref_qr).unflatten(-1, (-1, 4))
    ref_kv = wkv_l(hs) * 0.9
    torch.testing.assert_close(qr, ref_qr)
    torch.testing.assert_close(q, ref_q)
    torch.testing.assert_close(written[0], ref_kv)
