# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU unit tests for DeepSeek V4.1 Atlas A2 optimization helpers."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mega_mhc_a2
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer
from vllm_ascend.ops import linear as linear_ops
from vllm_ascend.ops.fused_moe import token_dispatcher as td_mod
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.cpu_test
def test_pack_hc_fn_a2_layout_and_values():
    raw = torch.arange(24 * 20480, dtype=torch.bfloat16).reshape(24, 20480)
    packed = mega_mhc_a2.pack_hc_fn_a2(raw)
    assert packed.shape == (40, 4, 24, 128)
    assert packed.dtype == torch.float32
    assert packed.is_contiguous()
    expected = raw.float().view(24, 4, 40, 128).permute(2, 1, 0, 3).contiguous()
    assert torch.equal(packed, expected)


@pytest.mark.cpu_test
@pytest.mark.parametrize("do_hc_post", [True, False])
def test_fake_mega_mhc_a2_dispatch_shapes(do_hc_post):
    num_tokens = 4
    residual = torch.empty((num_tokens, 4, 5120), dtype=torch.bfloat16, device="meta")
    x = torch.empty((num_tokens, 5120), dtype=torch.bfloat16, device="meta")
    pre = torch.empty((num_tokens, 4), dtype=torch.float32, device="meta")
    post = torch.empty((num_tokens, 4), dtype=torch.float32, device="meta")
    comb = torch.empty((num_tokens, 4, 4), dtype=torch.float32, device="meta")
    hc_fn = torch.empty((24, 20480), dtype=torch.float32, device="meta")
    hc_packed = torch.empty((40, 4, 24, 128), dtype=torch.float32, device="meta")
    scale = torch.empty((3,), dtype=torch.float32, device="meta")
    base = torch.empty((24,), dtype=torch.float32, device="meta")
    gamma = torch.empty((5120,), dtype=torch.bfloat16, device="meta")

    new_res, y_norm, new_post, new_comb, new_pre = mega_mhc_a2.mega_mhc_a2_dispatch(
        x,
        residual,
        pre,
        post,
        comb,
        hc_fn,
        hc_packed,
        scale,
        base,
        gamma,
        1e-6,
        1e-6,
        20,
        do_hc_post,
    )
    expected_res_shape = (num_tokens, 4, 5120) if do_hc_post else (1,)
    assert new_res.shape == expected_res_shape
    assert new_res.dtype == torch.bfloat16
    assert y_norm.shape == (num_tokens, 5120)
    assert y_norm.dtype == torch.bfloat16
    assert new_post.shape == (num_tokens, 4)
    assert new_comb.shape == (num_tokens, 4, 4)
    assert new_pre.shape == (num_tokens, 4)


@pytest.mark.cpu_test
def test_indexer_project_query_accepts_prepared_linear_input():
    indexer = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    indexer.n_heads = 8
    indexer.width = 16
    fake_out = torch.randn(3, 8 * 16)
    quant_method = MagicMock()
    quant_method.apply.return_value = fake_out
    indexer.wq_b = SimpleNamespace(quant_method=quant_method, bias=None)
    prepared = PreparedLinearInput(torch.zeros((3, 32), dtype=torch.int8), torch.ones((3,)), torch.bfloat16)

    out = indexer.project_query(prepared)
    quant_method.apply.assert_called_once_with(indexer.wq_b, prepared, None)
    assert out.shape == (3, 8, 16)
    assert torch.equal(out, fake_out.unflatten(-1, (8, 16)))


@pytest.mark.cpu_test
@pytest.mark.parametrize("contiguous", [True, False])
def test_token_dispatcher_contiguous_expert_map_mask(contiguous):
    dispatcher = td_mod.TokenDispatcherWithAllGather.__new__(td_mod.TokenDispatcherWithAllGather)
    dispatcher.num_experts_local = 4
    dispatcher.top_k = 2
    dispatcher.max_num_tokens = 16
    dispatcher.lora_context = None

    num_global = 8
    rank = 1
    first = rank * dispatcher.num_experts_local
    last = first + dispatcher.num_experts_local
    if contiguous:
        expert_map = torch.full((num_global,), -1, dtype=torch.int32)
        expert_map[first:last] = torch.arange(dispatcher.num_experts_local, dtype=torch.int32)
    else:
        expert_map = torch.tensor([-1, 0, -1, 1, 2, -1, 3, -1], dtype=torch.int32)

    hidden = torch.randn(4, 16, dtype=torch.bfloat16)
    topk_weights = torch.rand(4, 2, dtype=torch.float32)
    topk_ids = torch.tensor([[0, 4], [1, 5], [3, 6], [7, 2]], dtype=torch.int32)
    expected_weights = topk_weights * (expert_map[topk_ids] != -1)

    def fake_init_routing(hs, tids, **kwargs):
        return hs, torch.zeros(8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), None

    fake_ep_group = SimpleNamespace(
        rank_in_group=rank,
        world_size=2,
        all_gather=lambda t, dim=0: t,
        reduce_scatter=lambda t, dim=0: t,
    )
    routing = SimpleNamespace(
        expert_map=expert_map,
        global_redundant_expert_num=0,
        pertoken_scale=None,
        apply_router_weight_on_input=False,
    )
    quant = SimpleNamespace(
        quant_type=QuantType.NONE,
        dispatch_with_quant=False,
        is_quant=False,
        is_mxfp=False,
        mxfp=None,
    )
    dispatch_input = MoETokenDispatchInput(
        hidden_states=hidden,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing=routing,
        quant=quant,
    )
    with (
        patch.object(td_mod, "get_ep_group", return_value=fake_ep_group),
        patch.object(td_mod.DeviceOperator, "npu_moe_init_routing", side_effect=fake_init_routing),
    ):
        result = dispatcher.token_dispatch(dispatch_input)

    assert dispatcher._contiguous_expert_map_cache[1] is contiguous
    assert torch.equal(result.combine_metadata.topk_weights, expected_weights)


@pytest.mark.cpu_test
def test_unquantized_linear_wo_a_3d_nz_uses_contiguous_tensor():
    method = linear_ops.AscendUnquantizedLinearMethod()
    raw_2d = torch.randn(2 * 3, 4, dtype=torch.bfloat16)
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.wo_a"
    layer.n_local_groups = 2
    layer.o_lora_rank = 3
    layer.weight = torch.nn.Parameter(raw_2d, requires_grad=False)

    seen_arg = {}

    def fake_maybe_trans_nz(tensor):
        seen_arg["shape"] = tuple(tensor.shape)
        seen_arg["is_contiguous"] = tensor.is_contiguous()
        return tensor

    with (
        patch.object(linear_ops, "_should_reshape_wo_a_to_3d", return_value=True),
        patch.object(linear_ops, "_should_keep_nd_for_compatibility_weight", return_value=False),
        patch.object(linear_ops, "_should_trans_nz", return_value=True),
        patch.object(linear_ops, "maybe_trans_nz", side_effect=fake_maybe_trans_nz),
    ):
        method.process_weights_after_loading(layer)

    assert seen_arg["shape"] == (2, 4, 3)
    assert seen_arg["is_contiguous"] is True
