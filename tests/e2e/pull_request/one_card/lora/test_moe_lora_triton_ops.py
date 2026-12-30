# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU E2E tests for fused MoE LoRA Triton metadata and compute ops."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.triton import moe_lora_metadata as mlm
from vllm_ascend.utils import AscendDeviceType

pytestmark = pytest.mark.skipif(
    not (mlm.HAS_TRITON and hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Requires Triton and an available Ascend NPU",
)


def _a3_patch():
    return patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A3)


def _ref_dynamic_quant(x: torch.Tensor, active_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x[:active_rows].float()
    scale = xf.abs().amax(dim=-1) / 127.0
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(xf / safe_scale[:, None]).clamp(-128, 127).to(torch.int8)
    return q, scale


def _ref_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    inter = gate_up.shape[1] // 2
    g = gate_up[:, :inter].float()
    u = gate_up[:, inter:].float()
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (F.silu(g) * u).to(gate_up.dtype)


def _clear_triton_jit_caches() -> None:
    """Clear in-process Triton JIT caches on the 4 warmed kernels so warmup is tested cold."""
    for jit_fn in (
        mlm._moe_lora_active_dynamic_quant_1pass_kernel,
        mlm._moe_lora_active_swiglu_dynamic_quant_1pass_kernel,
        mlm._moe_lora_w13_shrink_expand_swiglu_dynamic_quant_kernel,
        mlm._moe_lora_w2_shrink_expand_add_kernel,
    ):
        for entry in getattr(jit_fn, "device_caches", {}).values():
            if isinstance(entry, tuple) and entry and hasattr(entry[0], "clear"):
                entry[0].clear()
        cache = getattr(jit_fn, "cache", None)
        if cache is not None and hasattr(cache, "clear"):
            cache.clear()


@pytest.mark.parametrize("limit", [0.0, 7.0])
def test_npu_graph_capture_replay_and_zero_recompile(limit: float) -> None:
    """Verify cold-cache JitWarmupRegistry.warmup() + NPUGraph capture + 3x replay bit-exact and 0 recompiles."""
    dev = torch.device("npu:0")
    torch.manual_seed(7)
    num_rows, active_rows, hidden, inter, rank = 8, 6, 512, 256, 8
    num_local_experts = 2
    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16, device=dev) * 0.3
    gu = torch.randn(num_rows, 2 * inter, dtype=torch.bfloat16, device=dev) * 0.3
    a_pack = torch.randn(2, 2, rank, hidden, dtype=torch.bfloat16, device=dev) * 0.1
    b_pack = torch.randn(2, 2, inter, rank, dtype=torch.bfloat16, device=dev) * 0.1
    w2_a = torch.randn(2, rank, inter, dtype=torch.bfloat16, device=dev) * 0.1
    w2_b = torch.randn(2, hidden, rank, dtype=torch.bfloat16, device=dev) * 0.1
    s_idx = torch.tensor([0, 1, -1, 0, 1, 0, -1, -1], dtype=torch.int64, device=dev)
    gl = torch.tensor([3, 3], dtype=torch.int64, device=dev)
    down = torch.randn(num_rows, hidden, dtype=torch.bfloat16, device=dev) * 0.3

    layer = SimpleNamespace(
        local_num_experts=num_local_experts,
        w13_lora_a_stacked=(torch.empty(1, num_local_experts, rank, hidden, dtype=torch.bfloat16),),
        w13_lora_b_stacked=(torch.empty(1, num_local_experts, inter, rank, dtype=torch.bfloat16),),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            lora_config=SimpleNamespace(max_lora_rank=rank),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        model=SimpleNamespace(modules=lambda: [layer]),
    )

    with _a3_patch():
        # Clear in-process JIT caches so this test proves independently that registry.warmup() compiles all variants.
        _clear_triton_jit_caches()
        registry = JitWarmupRegistry(runner.vllm_config)
        with registry.activate():
            assert mlm.register_moe_lora_triton_warmup(runner) == 4
        registry.warmup()
        torch.npu.synchronize()

        compile_count = 0
        orig_compile = mlm.triton.compile

        def _counting_compile(*args, **kwargs):
            nonlocal compile_count
            compile_count += 1
            return orig_compile(*args, **kwargs)

        with patch.object(mlm.triton, "compile", side_effect=_counting_compile):
            g_down = down.clone()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                g_act, _, _ = torch.ops.vllm.moe_lora_w13_shrink_expand_swiglu_dynamic_quant(
                    x, gu, a_pack[:, 0], a_pack[:, 1], b_pack[:, 0], b_pack[:, 1], s_idx, s_idx, gl, 1, limit
                )
                torch.ops.vllm.moe_lora_w2_shrink_expand_add(g_down, g_act, w2_a, w2_b, s_idx, s_idx, gl, 1)

            for _ in range(3):
                x.normal_(0, 0.3)
                gu.normal_(0, 0.3)
                ref_down = down.clone()
                g_down.copy_(ref_down)
                graph.replay()
                torch.npu.synchronize()
                e_act, _, _ = torch.ops.vllm.moe_lora_w13_shrink_expand_swiglu_dynamic_quant(
                    x, gu, a_pack[:, 0], a_pack[:, 1], b_pack[:, 0], b_pack[:, 1], s_idx, s_idx, gl, 1, limit
                )
                torch.ops.vllm.moe_lora_w2_shrink_expand_add(ref_down, e_act, w2_a, w2_b, s_idx, s_idx, gl, 1)
                torch.npu.synchronize()
                assert torch.equal(g_act[:active_rows], e_act[:active_rows])
                assert torch.equal(g_down[:active_rows], ref_down[:active_rows])

        assert compile_count == 0


def test_w2_rank32_tile_warmup_and_golden() -> None:
    """Verify W2 rank=32 (BLOCK_H=128, BLOCK_N=128) warms through JitWarmupRegistry with 0 recompiles and parity."""
    dev = torch.device("npu:0")
    torch.manual_seed(11)
    num_rows, active_rows, hidden, inter, rank = 8, 6, 512, 256, 32
    num_local_experts = 2
    act = torch.randn(num_rows, inter, dtype=torch.bfloat16, device=dev) * 0.2
    w2_a = torch.randn(2, rank, inter, dtype=torch.bfloat16, device=dev) * 0.1
    w2_b = torch.randn(2, hidden, rank, dtype=torch.bfloat16, device=dev) * 0.1
    s_idx = torch.tensor([0, 1, -1, 0, 1, 0, -1, -1], dtype=torch.int64, device=dev)
    gl = torch.tensor([3, 3], dtype=torch.int64, device=dev)
    down_base = torch.randn(num_rows, hidden, dtype=torch.bfloat16, device=dev) * 0.2

    layer = SimpleNamespace(
        local_num_experts=num_local_experts,
        w13_lora_a_stacked=(torch.empty(1, num_local_experts, rank, hidden, dtype=torch.bfloat16),),
        w13_lora_b_stacked=(torch.empty(1, num_local_experts, inter, rank, dtype=torch.bfloat16),),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            lora_config=SimpleNamespace(max_lora_rank=rank),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        model=SimpleNamespace(modules=lambda: [layer]),
    )
    with _a3_patch():
        _clear_triton_jit_caches()
        registry = JitWarmupRegistry(runner.vllm_config)
        with registry.activate():
            assert mlm.register_moe_lora_triton_warmup(runner) == 4
        registry.warmup()
        torch.npu.synchronize()

        compile_count = 0
        orig_compile = mlm.triton.compile

        def _counting_compile(*args, **kwargs):
            nonlocal compile_count
            compile_count += 1
            return orig_compile(*args, **kwargs)

        down = down_base.clone()
        with patch.object(mlm.triton, "compile", side_effect=_counting_compile):
            torch.ops.vllm.moe_lora_w2_shrink_expand_add(down, act, w2_a, w2_b, s_idx, s_idx, gl, 1)
            torch.npu.synchronize()
        assert compile_count == 0

        ref = down_base.clone()
        for r in range(active_rows):
            slot = int(s_idx[r].item())
            if slot >= 0:
                sh = act[r].float() @ w2_a[slot].float().T
                ref[r] = (ref[r].float() + sh @ w2_b[slot].float().T).to(torch.bfloat16)
        torch.testing.assert_close(down[:active_rows], ref[:active_rows], rtol=3e-2, atol=3e-2)
        assert torch.equal(down[active_rows:], down_base[active_rows:])


def test_metadata_ops_golden_and_tail_clear() -> None:
    """Verify build_allgather_moe_lora_indices, build_moe_lora_indices_inplace, and scatter_permute."""
    dev = torch.device("npu:0")
    num_tokens, top_k, num_experts, ep_offset = 4, 2, 4, 4
    num_rows = num_tokens * top_k
    # Active rows = 5, inactive EP tail rows = 3 (indices 5..7).
    expanded_row_idx = torch.tensor([0, 4, 1, 99, 2, -1, 3, 99], dtype=torch.int32, device=dev)
    topk_ids = torch.tensor([4, 5, 6, 1, 7, 2, 4, 3], dtype=torch.int32, device=dev)
    token_lora = torch.tensor([0, -1, 1, 0], dtype=torch.int64, device=dev)
    adapter_enabled = torch.tensor([1, 1], dtype=torch.int32, device=dev)
    group_list = torch.tensor([2, 1, 1, 1], dtype=torch.int64, device=dev)

    expert_out = torch.full((num_rows,), 77, dtype=torch.int64, device=dev)
    lora_out = torch.full((num_rows,), 77, dtype=torch.int64, device=dev)
    per_expert_out = torch.full((num_rows,), 77, dtype=torch.int64, device=dev)
    shared_out = torch.full((num_rows,), 77, dtype=torch.int64, device=dev)
    expand_2x_out = torch.full((2 * num_rows,), 77, dtype=torch.int64, device=dev)

    with _a3_patch():
        torch.ops.vllm.build_allgather_moe_lora_indices(
            expanded_row_idx,
            topk_ids,
            token_lora,
            adapter_enabled,
            expert_out,
            lora_out,
            per_expert_out,
            shared_out,
            expand_2x_out,
            top_k,
            ep_offset,
            num_experts,
            True,
            True,
            False,
            True,
            group_list,
            1,
        )
    # Tail rows [5..7] must be cleared to -1.
    assert torch.equal(per_expert_out[5:].cpu(), torch.tensor([-1, -1, -1]))
    assert torch.equal(shared_out[5:].cpu(), torch.tensor([-1, -1, -1]))
    assert torch.equal(expand_2x_out[10:].cpu(), torch.full((6,), -1))
    # Row 0: token 0 -> lora 0, expert 4-4=0 -> per_expert=0; Row 1: token 1 -> lora -1 -> -1.
    assert per_expert_out[0].item() == 0 and shared_out[0].item() == 0
    assert per_expert_out[1].item() == -1 and shared_out[1].item() == -1
    # Row 2: token 2 -> lora 1, expert 7-4=3 -> per_expert=1*4+3=7.
    assert per_expert_out[2].item() == 7 and shared_out[2].item() == 1
    assert expand_2x_out[4].item() == 14 and expand_2x_out[5].item() == 15

    # build_moe_lora_indices_inplace golden parity.
    pe2 = torch.empty((num_rows,), dtype=torch.int64, device=dev)
    sh2 = torch.empty((num_rows,), dtype=torch.int64, device=dev)
    e2x2 = torch.empty((2 * num_rows,), dtype=torch.int64, device=dev)
    row_lora = torch.tensor([0, -1, 1, 0, 1, -1, 0, 1], dtype=torch.int64, device=dev)
    row_exp = torch.tensor([0, 1, 3, 2, 1, 0, 3, 2], dtype=torch.int64, device=dev)
    with _a3_patch():
        torch.ops.vllm.build_moe_lora_indices_inplace(
            row_lora, row_exp, adapter_enabled, pe2, sh2, e2x2, num_experts, True, True, False
        )
    exp_pe = torch.tensor([0, -1, 7, 2, 5, -1, 3, 6], dtype=torch.int64)
    assert torch.equal(pe2.cpu(), exp_pe)

    # scatter_permute_lora_indices golden parity.
    rev_perm = torch.tensor([3, 1, 0, 2, 5, 4, 7, 6], dtype=torch.int32, device=dev)
    with _a3_patch():
        perm_out = torch.ops.vllm.scatter_permute_lora_indices(token_lora, rev_perm, top_k)
    expected_perm = torch.tensor([-1, 0, -1, 0, 1, 1, 0, 0], dtype=torch.int64)
    assert torch.equal(perm_out.cpu(), expected_perm)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gl_type", [0, 1])
@pytest.mark.parametrize("limit", [0.0, 7.0])
def test_active_quant_swiglu_w13_w2_golden_and_dispatch(dtype: torch.dtype, gl_type: int, limit: float) -> None:
    """Verify active quant, SwiGLU+quant, fused w13 (decode+prefill), and fused w2 (1-launch+2D) vs FP32 golden."""
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    num_rows, active_rows, hidden, inter, rank = 12, 8, 512, 256, 8
    num_slots = 4
    counts = torch.tensor([3, 2, 3, 0], dtype=torch.int64, device=dev)
    gl = torch.cumsum(counts, dim=0) if gl_type == 0 else counts

    x = torch.randn(num_rows, hidden, dtype=dtype, device=dev) * 0.5
    gu = torch.randn(num_rows, 2 * inter, dtype=dtype, device=dev) * 0.5
    # Packed strided w13 weights [slots, 2, rank, hidden] & [slots, 2, inter, rank].
    a_pack = torch.randn(num_slots, 2, rank, hidden, dtype=dtype, device=dev) * 0.1
    b_pack = torch.randn(num_slots, 2, inter, rank, dtype=dtype, device=dev) * 0.1
    a0, a1 = a_pack[:, 0], a_pack[:, 1]
    b0, b1 = b_pack[:, 0], b_pack[:, 1]
    # Multi-LoRA + inactive (-1) rows in active region.
    s_idx = torch.tensor([0, -1, 1, 2, -1, 3, 0, 1, -1, -1, -1, -1], dtype=torch.int64, device=dev)
    e_idx = s_idx.clone()

    with _a3_patch():
        # 1. Active dynamic quant.
        q_out, sc_out = torch.ops.vllm.moe_lora_active_dynamic_quant(x, gl, gl_type)
        ref_q, ref_sc = _ref_dynamic_quant(x, active_rows)
        torch.testing.assert_close(sc_out[:active_rows], ref_sc, rtol=1e-2, atol=1e-3)
        assert (q_out[:active_rows].float() - ref_q.float()).abs().max().item() <= 1.0

        # 2. Active SwiGLU + dynamic quant.
        act_sw, q_sw, sc_sw = torch.ops.vllm.moe_lora_active_swiglu_dynamic_quant(gu, gl, gl_type, limit)
        ref_act = _ref_swiglu(gu[:active_rows], limit)
        ref_q_sw, ref_sc_sw = _ref_dynamic_quant(ref_act, active_rows)
        torch.testing.assert_close(act_sw[:active_rows], ref_act, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(sc_sw[:active_rows], ref_sc_sw, rtol=2e-2, atol=2e-3)
        assert (q_sw[:active_rows].float() - ref_q_sw.float()).abs().max().item() <= 2.0

        # 3. Fused 1-launch w13 shrink+expand+SwiGLU+quant.
        act_w13, q_w13, sc_w13 = torch.ops.vllm.moe_lora_w13_shrink_expand_swiglu_dynamic_quant(
            x, gu, a0, a1, b0, b1, s_idx, e_idx, gl, gl_type, limit
        )
        # Golden FP32 reference with gate_up.dtype rounding boundary.
        gu_ref = gu[:active_rows].clone()
        shrink_ref = torch.zeros(active_rows, 2 * rank, dtype=torch.float32, device=dev)
        for r in range(active_rows):
            slot = int(s_idx[r].item())
            if slot >= 0:
                s0 = x[r].float() @ a0[slot].float().T
                s1 = x[r].float() @ a1[slot].float().T
                shrink_ref[r, :rank] = s0
                shrink_ref[r, rank:] = s1
                gu_ref[r, :inter] = (gu_ref[r, :inter].float() + s0 @ b0[slot].float().T).to(dtype)
                gu_ref[r, inter:] = (gu_ref[r, inter:].float() + s1 @ b1[slot].float().T).to(dtype)
        ref_act_w13 = _ref_swiglu(gu_ref, limit)
        torch.testing.assert_close(act_w13[:active_rows], ref_act_w13, rtol=3e-2, atol=3e-2)

        # 4. Fused prefill w13 expand+SwiGLU+quant consuming FP32 shrink_out.
        act_exp, _, sc_exp = torch.ops.vllm.moe_lora_w13_expand_swiglu_dynamic_quant(
            gu, shrink_ref, b0, b1, e_idx, gl, gl_type, limit
        )
        torch.testing.assert_close(act_exp[:active_rows], ref_act_w13, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(sc_w13[:active_rows], sc_exp[:active_rows], rtol=2e-2, atol=2e-3)

        # 5. Fused w2 shrink+expand+add (1-launch) and w2 expand+add (2D-parallel).
        w2_a = torch.randn(num_slots, rank, inter, dtype=dtype, device=dev) * 0.1
        w2_b = torch.randn(num_slots, hidden, rank, dtype=dtype, device=dev) * 0.1
        down_base = torch.randn(num_rows, hidden, dtype=dtype, device=dev) * 0.5
        down_1l = down_base.clone()
        down_2d = down_base.clone()
        down_ref = down_base.clone()
        w2_shrink = torch.zeros(active_rows, rank, dtype=torch.float32, device=dev)
        for r in range(active_rows):
            slot = int(s_idx[r].item())
            if slot >= 0:
                sh = act_w13[r].float() @ w2_a[slot].float().T
                w2_shrink[r] = sh
                down_ref[r] = (down_ref[r].float() + sh @ w2_b[slot].float().T).to(dtype)

        torch.ops.vllm.moe_lora_w2_shrink_expand_add(down_1l, act_w13, w2_a, w2_b, s_idx, e_idx, gl, gl_type)
        torch.ops.vllm.moe_lora_w2_expand_add(down_2d, w2_shrink, w2_b, e_idx, gl, gl_type)
        torch.testing.assert_close(down_1l[:active_rows], down_ref[:active_rows], rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(down_2d[:active_rows], down_ref[:active_rows], rtol=3e-2, atol=3e-2)
        # Tail rows must remain untouched.
        assert torch.equal(down_1l[active_rows:], down_base[active_rows:])
        assert torch.equal(down_2d[active_rows:], down_base[active_rows:])
