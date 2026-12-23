import functools
import os
import subprocess
import sys
import textwrap
import threading
from contextlib import ExitStack, nullcontext
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import LoRAConfig, set_current_vllm_config
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import AdapterLRUCache, LoRAModelManager, LRUCacheLoRAModelManager
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager, WorkerLoRAManager
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from tests.ut.lora.lora_test_utils import make_lora_ctx
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    AscendMoELoRAContext,
    _assert_ascend_moe_lora_supported,
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    all2all_lora_indices,
    has_collective_moe_lora,
    has_lora,
    has_moe_lora,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    postprocess_lora_indices,
    prepare_lora_indices,
    preprocess_lora_indices,
    reset_lora_indices,
    should_gather_allgather_lora_indices,
    should_use_unfused_quant_moe_for_lora,
    slice_local_lora_indices,
    sync_lora_context,
)
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.lora.utils import install_dp_moe_lora_load_guard
from vllm_ascend.quantization.quant_type import QuantType


def _make_base_layer(*, num_local_experts=256, is_act_and_mul=True, shared_experts=None, use_ep=False, dp_size=1):
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            dp_size=dp_size,
            hidden_dim=4096,
            num_local_experts=num_local_experts,
            num_experts=num_local_experts,
            intermediate_size_per_partition=256,
            experts_per_token=8,
            moe_parallel_config=SimpleNamespace(
                tp_size=8,
                tp_rank=3,
                ep_rank=0,
                ep_size=2 if use_ep else 1,
                dp_size=dp_size,
                use_ep=use_ep,
                all2all_backend="flashinfer_all2allv",
            ),
            is_act_and_mul=is_act_and_mul,
        ),
        _shared_experts=shared_experts,
        expert_placement_strategy="linear",
    )


def test_ascend_fused_moe_lora_initializes_skipped_upstream_fields() -> None:
    shared_experts = torch.nn.Module()
    base_layer = _make_base_layer(shared_experts=shared_experts)

    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)

    assert wrapper._lora_stream is None
    assert wrapper._events is None
    assert wrapper.enable_moe_shared_loras is False
    assert wrapper._shared_experts is shared_experts
    assert wrapper.n_slices == 256 * 3

    wrapper.fully_sharded = False
    wrapper.max_loras = 1
    wrapper.w13_lora_a_stacked = wrapper.w13_lora_b_stacked = ()
    wrapper.w2_lora_a_stacked = wrapper.w2_lora_b_stacked = ()
    wrapper.adapter_enabled = torch.zeros(2, dtype=torch.int)
    wrapper.punica_wrapper = Mock(spec=PunicaWrapperBase)
    context = wrapper._build_lora_context()
    assert context.aux_stream is None
    assert context.events is None


def test_ascend_fused_moe_lora_omits_shared_experts_attr_when_absent() -> None:
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(_make_base_layer(is_act_and_mul=False))

    assert not hasattr(wrapper, "_shared_experts")
    assert wrapper._w13_slices == 1
    assert wrapper.n_slices == 256 * 2


def test_set_mapping_publishes_context_on_base_layer() -> None:
    base_layer = _make_base_layer()
    base_layer.set_lora_context = Mock()
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)
    context = object()
    with (
        patch.object(BaseLayerWithLoRA, "set_mapping") as set_mapping,
        patch.object(wrapper, "_build_lora_context", return_value=context),
    ):
        wrapper.set_mapping("punica")

    set_mapping.assert_called_once_with(wrapper, "punica")
    base_layer.set_lora_context.assert_called_once_with(context)


def _make_upstream_lora_context() -> MoELoRAContext:
    return MoELoRAContext(**{field.name: Mock() for field in fields(MoELoRAContext) if field.init})


def test_build_lora_context_propagates_ep_flag() -> None:
    base_layer = _make_base_layer(use_ep=True)
    base_layer.moe_config.moe_parallel_config.ep_rank = 3
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        base_layer.moe_config.moe_parallel_config.dp_size = 2
        wrapper = AscendFusedMoEWithLoRA(base_layer)
    context = _make_upstream_lora_context()
    with patch.object(FusedMoEWithLoRA, "_build_lora_context", return_value=context):
        out = wrapper._build_lora_context()
    assert isinstance(out, AscendMoELoRAContext)
    assert all(getattr(out, field.name) is getattr(context, field.name) for field in fields(MoELoRAContext))
    assert out.use_ep is True and (out.ep_rank, out.dp_size) == (3, 2) and out.replicated_batch is False
    assert out.layer_lora_slots is wrapper._lora_slots and out.ep_lora_slots is wrapper._ep_lora_slots
    idx_fields = ("split_lora_indices", "permuted_lora_indices", "exchanged_lora_indices", "gathered_lora_indices")
    for field in idx_fields:
        setattr(out, field, torch.tensor([0]))
    reset_lora_indices(out)
    assert all(not hasattr(out, field) for field in idx_fields)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
@pytest.mark.parametrize(
    "use_ep",
    [False, True],
    ids=["without_ep", "with_ep"],
)
def test_moe_lora_rejects_round_robin_with_ep(wrapper_cls, use_ep) -> None:
    base_layer = _make_base_layer(use_ep=use_ep)
    base_layer.expert_placement_strategy = "round_robin"
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(ValueError, match=r"expert_placement_strategy='linear'.*--expert-placement-strategy linear")
        if use_ep
        else nullcontext(),
    ):
        wrapper_cls(base_layer)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
def test_moe_lora_allows_round_robin_resolved_to_linear(wrapper_cls) -> None:
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(expert_placement_strategy="round_robin"))
    base_layer = _make_base_layer()
    moe_config = base_layer.moe_config
    moe_config.moe_parallel_config = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=2, all2all_backend="flashinfer_all2allv"
    )
    expert_map = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=moe_config.experts_per_token,
        global_num_experts=moe_config.num_experts,
        num_redundant_experts=0,
        num_expert_group=1,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy=vllm_config.parallel_config.expert_placement_strategy,
        enable_eplb=False,
    )
    assert expert_map.placement_strategy == "linear"

    moe_config.num_local_experts = expert_map.local_num_experts
    base_layer.expert_placement_strategy = expert_map.placement_strategy
    base_layer.routed_experts = SimpleNamespace(ascend_expert_map=expert_map.expert_map)
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
        patch.object(FusedMoEWithLoRA, "_build_lora_context", return_value=_make_upstream_lora_context()),
    ):
        wrapper = wrapper_cls(base_layer)
        assert wrapper._build_lora_context().expert_map is expert_map.expert_map


def test_moe_lora_apply_uses_adapter_enabled() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(
        punica_wrapper=punica_wrapper,
        w13_lora_a_stacked="w13_a",
        w13_lora_b_stacked="w13_b",
        w2_lora_a_stacked="w2_a",
        w2_lora_b_stacked="w2_b",
        adapter_enabled="all_enabled",
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.tensor([0]),
    )
    routing = (torch.tensor([0]), torch.tensor([0]))

    moe_lora_apply_w13(
        context,
        gate_up_out="gate_up_out",
        hidden_states="hidden_states",
        lora_routing=routing,
    )
    moe_lora_apply_w2(
        context,
        down_out="down_out",
        silu_out="silu_out",
        lora_routing=routing,
    )

    calls = punica_wrapper.add_lora_fused_moe.call_args_list
    assert calls[0].kwargs["adapter_enabled"] == "all_enabled"
    assert calls[1].kwargs["adapter_enabled"] == "all_enabled"
    assert not hasattr(context, "split_lora_indices")
    assert not hasattr(context, "permuted_lora_indices")
    assert not hasattr(context, "exchanged_lora_indices")


def test_moe_lora_apply_skips_empty_ep_rank() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(punica_wrapper=punica_wrapper)
    empty = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))

    moe_lora_apply_w13(context, gate_up_out="g", hidden_states="h", lora_routing=empty)
    moe_lora_apply_w2(context, down_out="d", silu_out="s", lora_routing=empty)

    punica_wrapper.add_lora_fused_moe.assert_not_called()


def test_allgather_routing_preserves_multi_adapter_and_base_mapping() -> None:
    context = SimpleNamespace(
        top_k=2,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([0, -1, 1])),
    )
    topk_ids = torch.tensor([[1, 0], [0, 1], [1, 1]])
    # Original flat rows [0..5] land at these expert-sorted positions.
    expanded_row_idx = torch.tensor([2, 0, 1, 3, 4, 5])

    expert_ids, lora_slots = _recover_moe_lora_routing_allgather(context, expanded_row_idx, topk_ids)

    assert torch.equal(expert_ids, torch.tensor([0, 0, 1, 1, 1, 1]))
    assert torch.equal(lora_slots, torch.tensor([0, -1, 0, -1, 1, 1]))


def test_allgather_ep_replay_masks_stale_slots() -> None:
    wrapper = SimpleNamespace(token_lora_indices=torch.tensor([1, 0]))
    ctx = SimpleNamespace(use_ep=True, top_k=1, ep_rank=1, local_num_experts=2, dp_size=1, punica_wrapper=wrapper)
    padding = torch.tensor([False, False])
    rows = torch.tensor([1, 0])
    experts = torch.tensor([[3], [2]])
    with (
        patch("vllm_ascend.lora.fused_moe.is_forward_context_available", return_value=True),
        patch("vllm_ascend.lora.fused_moe.get_forward_context", return_value=SimpleNamespace(is_padding=padding)),
    ):
        local, slots = _recover_moe_lora_routing_allgather(ctx, rows, experts)
        assert local.tolist() == [0, 1]
        assert slots.tolist() == [0, 1]
        # The shorter batch reuses the captured buffer with slot 0 still in its tail.
        padding[1] = True
        _, slots = _recover_moe_lora_routing_allgather(ctx, rows, experts)
        assert slots.tolist() == [-1, 1]
        assert wrapper.token_lora_indices.tolist() == [1, 0]


def test_allgather_ep_lora_skips_all_remote_routes() -> None:
    context = SimpleNamespace(
        use_ep=True,
        top_k=2,
        ep_rank=1,
        local_num_experts=2,
        dp_size=1,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([1, 0])),
    )
    experts, slots = _recover_moe_lora_routing_allgather(
        context, torch.tensor([-1, -1, 0, 1]), torch.tensor([[0, 1], [1, 4]])
    )
    assert experts.tolist() == [0] * 4
    assert slots.tolist() == [-1] * 4


@pytest.mark.parametrize("dp_size", [1, 2])
def test_allgather_ep_rank_local_routing(dp_size: int) -> None:
    ctx = AscendMoELoRAContext(
        **{field.name: Mock() for field in fields(MoELoRAContext) if field.init},
        use_ep=True,
        ep_rank=1,
        dp_size=dp_size,
    )
    ctx.top_k = 2
    ctx.local_num_experts = 2
    ctx.punica_wrapper = Mock(
        spec_set=PunicaWrapperNPU, token_lora_indices=torch.tensor([1, 0] if dp_size == 1 else [1])
    )
    rows = torch.tensor([1, -1, 0, -1])
    routes = torch.tensor([[3, 0], [2, 1]], dtype=torch.int32)
    if dp_size > 1:
        # Local slots alone cannot identify the adapter for a token from another DP rank.
        with pytest.raises(ValueError, match="cross-DP"):
            _recover_moe_lora_routing_allgather(ctx, rows, routes)
        return

    experts, slots = _recover_moe_lora_routing_allgather(ctx, rows, routes)
    assert experts.tolist() == [0, 1, 0, 0]
    assert slots.tolist() == [0, 1, -1, -1]
    assert routes.tolist() == [[3, 0], [2, 1]]


def test_all2all_routing_uses_local_experts_and_exchanged_adapters() -> None:
    context = SimpleNamespace(
        local_num_experts=3,
        exchanged_lora_indices=torch.tensor([1, -1, 0, 2]),
    )

    expert_ids, lora_slots = _recover_moe_lora_routing_all2all(
        context,
        group_list=torch.tensor([2, 0, 2]),
    )

    assert torch.equal(expert_ids, torch.tensor([0, 0, 2, 2]))
    assert torch.equal(lora_slots, torch.tensor([1, -1, 0, 2]))


def test_all2all_routing_requires_exchanged_indices() -> None:
    with pytest.raises(AssertionError, match="exchanged_lora_indices"):
        _recover_moe_lora_routing_all2all(SimpleNamespace(local_num_experts=1), group_list=torch.tensor([1]))


def test_all2all_routing_rejects_misaligned_metadata() -> None:
    context = SimpleNamespace(
        local_num_experts=2,
        exchanged_lora_indices=torch.tensor([0]),
    )
    with pytest.raises(AssertionError, match="misaligned"):
        _recover_moe_lora_routing_all2all(context, group_list=torch.tensor([1, 1]))


def test_has_lora_follows_batch_metadata() -> None:
    assert not has_lora(None)
    assert not has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=True)))
    assert has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False)))


def test_reset_lora_indices_drops_only_present_fields() -> None:
    context = SimpleNamespace(split_lora_indices=1, gathered_lora_indices=2, extra=3)
    reset_lora_indices(context)
    assert not hasattr(context, "split_lora_indices")
    assert not hasattr(context, "gathered_lora_indices")
    assert context.extra == 3


def test_prepare_lora_indices_pads_inactive_slots() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([3, 1, 0, 9, 9])))
    prepare_lora_indices(context, num_tokens=3, pad_size=2, tp_size=1, tp_rank=0)
    assert torch.equal(context.split_lora_indices, torch.tensor([3, 1, 0, -1, -1]))


def test_prepare_lora_indices_tp_splits_local_rank() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.arange(8)))
    prepare_lora_indices(context, num_tokens=8, pad_size=0, tp_size=4, tp_rank=2)
    assert torch.equal(context.split_lora_indices, torch.tensor([4, 5]))


def test_preprocess_lora_indices_skips_missing_split() -> None:
    context = SimpleNamespace()
    preprocess_lora_indices(
        context,
        topk_ids=torch.zeros(2, 2, dtype=torch.long),
        reversed_permutation_mapping=torch.arange(4),
    )
    assert not hasattr(context, "permuted_lora_indices")


def test_preprocess_lora_indices_repeats_and_permutes() -> None:
    context = SimpleNamespace(split_lora_indices=torch.tensor([0, 1]))
    reversed_mapping = torch.tensor([2, 0, 3, 1])
    preprocess_lora_indices(context, topk_ids=torch.zeros(2, 2), reversed_permutation_mapping=reversed_mapping)
    assert torch.equal(context.permuted_lora_indices, torch.tensor([0, 1, 0, 1]))


def test_postprocess_lora_indices_skips_missing_exchange() -> None:
    context = SimpleNamespace()
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.arange(2))
    assert not hasattr(context, "exchanged_lora_indices")


def test_postprocess_lora_indices_reorders_exchanged_slots() -> None:
    context = SimpleNamespace(exchanged_lora_indices=torch.tensor([10, 20, 30, 40]))
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.tensor([2, 0, 3, 1]))
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([20, 40, 10, 30]))


def test_all2all_lora_indices_skips_missing_permuted() -> None:
    context = SimpleNamespace()
    all2all_lora_indices(context, output_splits=None, input_splits=None, ep_group=None)
    assert not hasattr(context, "exchanged_lora_indices")


def test_all2all_lora_indices_restores_dtype_after_exchange() -> None:
    context = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
    exchanged = torch.tensor([7, 8], dtype=torch.int64)
    handle = Mock()
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, exchanged, handle),
    ) as all_to_all:
        all2all_lora_indices(context, output_splits="out", input_splits="in", ep_group="ep")

    all_to_all.assert_called_once_with(context.permuted_lora_indices, "out", "in", "ep")
    handle.wait.assert_called_once()
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))
    assert context.exchanged_lora_indices.dtype == torch.int32


def test_sync_lora_context_updates_available_setters() -> None:
    comm = SimpleNamespace()
    comm.set_lora_context = Mock()
    quant = SimpleNamespace()
    quant.set_lora_context = Mock()
    extra = SimpleNamespace(moe_comm_method=object())
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(object(), "ctx")
    extra.moe_comm_method = comm
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(quant, "ctx")
    comm.set_lora_context.assert_called_once_with("ctx")
    quant.set_lora_context.assert_called_once_with("ctx")


def test_assert_rejects_eplb_and_fused_mc2() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none",
            return_value=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True)),
        ),
        pytest.raises(AssertionError, match="incompatible with EPLB"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))
    with (
        patch("vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none", return_value=None),
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=1),
        ),
        pytest.raises(AssertionError, match="FusedMC2"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))


def test_assert_warns_once_for_shared_experts() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=0),
        ),
        patch("vllm_ascend.lora.fused_moe.logger.warning_once") as warn,
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=object()))
    warn.assert_called_once()
    assert "shared_experts" in warn.call_args.args[0]


@pytest.mark.parametrize(
    ("index_mapping", "expected_no_lora"),
    [((0, 0), True), ((0, 1), False), ((2, 0), False)],
)
def test_decode_metadata_refreshes_no_lora(index_mapping, expected_no_lora) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.indices_len = [None] * 4
    mapping = SimpleNamespace(index_mapping=index_mapping)
    wrapper._single_lora_mask = None
    with patch.object(PunicaWrapperBase, "update_metadata"):
        wrapper.update_metadata(mapping, [], 2, 100)
    assert wrapper.no_lora is expected_no_lora


def test_single_lora_mask_follows_token_mapping() -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._token_lora_indices = torch.tensor([0, -1, 0, -1])
    wrapper._single_lora_mask = torch.empty(4, 1, dtype=torch.bfloat16)
    wrapper.indices_len = [4, 0, 0, 0]
    mapping = SimpleNamespace(is_prefill=False, index_mapping=[1, 0, 1, 0])
    with patch.object(PunicaWrapperBase, "_update_base_metadata"):
        wrapper.update_metadata(mapping, [], 1, 100)
    torch.testing.assert_close(
        wrapper._single_lora_mask,
        torch.tensor([[1], [0], [1], [0]], dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("use_buffer", [False, True])
def test_add_lora_linear_skips_no_lora_batch(use_buffer: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.no_lora = True
    wrapper._wrapper_id = 0
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    y = torch.randn(2, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = (torch.randn(1, 1, 2, 4, dtype=torch.bfloat16),)
    lora_b = (torch.randn(1, 1, 5, 2, dtype=torch.bfloat16),)
    buffer = (torch.empty(2, 2, dtype=torch.float32),) if use_buffer else None

    with patch("vllm_ascend.lora.punica_npu.lora_linear") as linear:
        wrapper.add_lora_linear(y, x, lora_a, lora_b, 1.0, (5,), buffer=buffer)

    linear.assert_not_called()
    wrapper.add_shrink.assert_not_called()
    wrapper.add_expand.assert_not_called()
    torch.testing.assert_close(y, original)


@pytest.mark.parametrize("add_inputs", [True, False])
def test_packed_single_lora_matmul(add_inputs: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._single_lora_mask = torch.tensor([[1], [0], [1]], dtype=torch.bfloat16)
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    y = torch.randn(3, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = tuple(torch.randn(1, 1, 2, 4, dtype=torch.bfloat16) for _ in range(2))
    lora_b = (
        torch.randn(1, 1, 3, 2, dtype=torch.bfloat16),
        torch.randn(1, 1, 2, 2, dtype=torch.bfloat16),
    )
    packed_a = torch.cat(lora_a, dim=2)
    packed_b = torch.zeros(1, 1, 4, 5, dtype=torch.bfloat16)
    packed_b[0, 0, :2, :3] = lora_b[0][0, 0].T
    packed_b[0, 0, 2:, 3:] = lora_b[1][0, 0].T

    wrapper._lora_linear_matmul(y, x, lora_a, lora_b, 0.5, (3, 2), packed_a, packed_b, add_inputs)
    delta = (x @ packed_a[0, 0].T).mul(wrapper._single_lora_mask)
    expected = delta.mul(0.5) @ packed_b[0, 0]
    if add_inputs:
        expected.add_(original)
    torch.testing.assert_close(y, expected)


_LORA_MODULES = (
    "vllm_ascend.lora.deepseek_v41",
    "vllm_ascend.lora.dsa",
    "vllm_ascend.lora.lora_ops",
    "vllm_ascend.lora.fused_moe",
    "vllm_ascend.lora.utils",
    "vllm_ascend.lora.punica_npu",
    "vllm_ascend.lora.quant_moe",
)


def _run_fresh_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


@functools.lru_cache(maxsize=1)
def _has_importable_real_torch_npu() -> bool:
    result = _run_fresh_python("import torch_npu")
    return result.returncode == 0


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_cpu_stub(module_name: str) -> None:
    """CPU-stubbed fresh-process import must not cycle through vllm_ascend.ops."""
    code = """
        import importlib, importlib.util, sys, types

        stub = types.ModuleType("torch_npu")
        stub.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
        stub.__path__ = []
        sys.modules["torch_npu"] = stub

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with CPU stub:\n{result.stderr}"


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_real_torch_npu(module_name: str) -> None:
    """Real-torch_npu fresh-process import must not cycle through vllm_ascend.ops."""
    if not _has_importable_real_torch_npu():
        pytest.skip("real torch_npu runtime is unavailable")
    code = """
        import importlib, sys

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with real torch_npu:\n{result.stderr}"


def test_lora_deferred_imports_usable_after_standalone_import_and_ops_init() -> None:
    """Standalone LoRA import -> ops init -> deferred-import entry points stay usable."""
    code = """
        import importlib.util, sys, types
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch

        def _stub_mod(name, is_pkg=False):
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
            if is_pkg:
                mod.__path__ = []
            sys.modules[name] = mod
            return mod

        torch_npu = _stub_mod("torch_npu", is_pkg=True)
        torch_npu.npu = MagicMock()
        torch_npu._C = MagicMock()
        torch_npu.float4_e2m1fn_x2 = 296
        torch_npu.hifloat8 = 290
        torch_npu.float8_e8m0fnu = 293
        sys.modules["torch_npu._C"] = torch_npu._C
        sys.modules["torch_npu._C._distributed_c10d"] = torch_npu._C._distributed_c10d

        acl = _stub_mod("acl", is_pkg=True)
        acl.rt = _stub_mod("acl.rt")
        acl.rt.memcpy = MagicMock()

        for mod_name in ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc"):
            _stub_mod(mod_name, is_pkg=True)

        triton_runtime = MagicMock()
        triton_runtime.driver.active.utils.get_device_properties.return_value = {
            "num_aic": 8,
            "num_vectorcore": 8,
        }
        sys.modules["triton.runtime"] = triton_runtime

        build_info = _stub_mod("vllm_ascend._build_info")
        build_info.__device_type__ = "A2"

        import torch

        torch.npu = MagicMock()
        torch.npu.is_available = MagicMock(return_value=False)
        torch.npu.current_device = MagicMock(return_value="cpu")
        torch.npu.current_stream = MagicMock(return_value=SimpleNamespace(record_event=Mock(return_value=object())))
        sys.modules["torch.npu"] = torch.npu
        torch.version.cann = None

        assert "vllm_ascend.ops" not in sys.modules

        # 1. Standalone LoRA imports must not pull in vllm_ascend.ops.
        import vllm_ascend.lora.fused_moe as lora_fused_moe
        import vllm_ascend.lora.punica_npu  # noqa: F401
        import vllm_ascend.lora.quant_moe as lora_quant_moe
        import vllm_ascend.lora.utils as lora_utils

        assert "vllm_ascend.ops" not in sys.modules

        # 2. Initialize vllm_ascend.ops after standalone LoRA imports.
        import vllm_ascend.ops  # noqa: F401

        assert "vllm_ascend.ops" in sys.modules

        # 3. Exercise deferred-import entry points with device kernels mocked.
        ctx = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
        exchanged = torch.tensor([7, 8], dtype=torch.int64)
        handle = Mock()
        with patch(
            "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
            return_value=(None, exchanged, handle),
        ) as mock_a2a:
            lora_fused_moe.all2all_lora_indices(ctx, output_splits="out", input_splits="in", ep_group="ep")
        mock_a2a.assert_called_once()
        handle.wait.assert_called_once()
        assert torch.equal(ctx.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))

        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        fake_qkv = object.__new__(AscendQKVParallelLinear)
        assert (
            lora_utils.AscendMergedQKVParallelLinearWithLoRA.can_replace_layer(
                source_layer=fake_qkv,
                lora_config=SimpleNamespace(max_loras=1, fully_sharded_loras=False),
                packed_modules_list=["q_proj", "k_proj", "v_proj"],
                model_config=None,
            )
            is True
        )

        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        gate_up = torch.randn(2, 6)
        with patch("vllm_ascend.ops.activation.AscendSwigluOAIAndMul.swiglu_oai_forward", return_value="oai") as oai:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUOAI, 0.0, 1.0, 0.0) == "oai"
            oai.assert_called_once_with(gate_up)
        with patch(
            "vllm_ascend.ops.activation.AscendSwigluStepAndMul.swiglustep_forward",
            return_value="step",
        ) as step:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUSTEP, 0.0, 1.0, 0.0) == "step"
            step.assert_called_once()

        from vllm_ascend.ascend_forward_context import MoECommType
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
        from vllm_ascend.quantization.quant_type import QuantType

        mlp_input = MoEMlpComputeInput(
            hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
            group_list=torch.tensor([1, 1], dtype=torch.int64),
            group_list_type=1,
            dynamic_scale=None,
            topk_scales=None,
            weights=MoEWeights(
                w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
                w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
                w1_scale=[torch.ones(1, 6)],
                w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
            ),
            quant=MoEQuantParams(quant_type=QuantType.W8A8),
            fusion=True,
            activation="silu",
            expanded_row_idx=torch.tensor([0, 1], dtype=torch.int32),
            topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
            lora_context=SimpleNamespace(use_ep=False),
        )
        down_out = torch.randn(2, 4, dtype=torch.bfloat16)
        with (
            patch("vllm_ascend.lora.quant_moe._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
            patch.object(
                DeviceOperator,
                "npu_dynamic_quant",
                side_effect=[
                    (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                    (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
                ],
            ) as mock_dq,
            patch(
                "vllm_ascend.lora.quant_moe.torch_npu.npu_grouped_matmul",
                return_value=[torch.randn(2, 6, dtype=torch.bfloat16)],
                create=True,
            ),
            patch(
                "vllm_ascend.lora.quant_moe._apply_moe_activation",
                return_value=torch.randn(2, 3, dtype=torch.bfloat16),
            ),
            patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as mock_gmm2,
            patch(
                "vllm_ascend.lora.quant_moe._recover_moe_lora_routing_allgather",
                return_value=(torch.tensor([0, 1]), torch.tensor([0, 1])),
            ),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w13"),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w2"),
        ):
            out, _ = lora_quant_moe.quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)
        assert out is down_out
        assert mock_dq.call_count == 2
        mock_gmm2.assert_called_once()
    """
    result = _run_fresh_python(code)
    assert result.returncode == 0, f"Deferred-import transition failed:\n{result.stderr}"


_FM = "vllm_ascend.lora.fused_moe"


class _TwoRankEP:
    """Two-thread MAX all_reduce harness asserting op, shape agreement, and no deadlock."""

    def __init__(self) -> None:
        self._bar, self._lock, self.calls = threading.Barrier(2, timeout=5.0), threading.Lock(), 0
        self._pending: list[torch.Tensor] = []
        self.ep_group = SimpleNamespace(world_size=2, cpu_group="ep_cpu", device_group=None)

    def all_reduce(self, tensor: torch.Tensor, op=None, group=None) -> None:
        assert op in (None, torch.distributed.ReduceOp.MAX)
        with self._lock:
            self._pending.append(tensor)
            self.calls += 1
        if self._bar.wait() == 0:
            assert self._pending[0].shape == self._pending[1].shape
            merged = torch.maximum(self._pending[0], self._pending[1])
            for t in self._pending:
                t.copy_(merged)
            self._pending.clear()
        self._bar.wait()

    def run(self, fn0, fn1) -> list[Exception | None]:
        errs: list[Exception | None] = [None, None]

        def _go(i: int, fn) -> None:
            try:
                fn()
            except Exception as exc:
                errs[i] = exc

        ts = [threading.Thread(target=_go, args=(i, fn)) for i, fn in enumerate((fn0, fn1))]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
            assert not t.is_alive(), "EP collective deadlocked"
        return errs

    def add(self, ws, req):
        return self.run(lambda: ws[0].add_adapter(req), lambda: ws[1].add_adapter(req))

    def apply(self, ws, r0, r1=None):
        return self.run(lambda: ws[0]._apply_adapters(r0), lambda: ws[1]._apply_adapters(r0 if r1 is None else r1))

    def patch_dist(self) -> ExitStack:
        stack = ExitStack()
        stack.enter_context(patch(f"{_FM}.torch.distributed.is_initialized", return_value=True))
        stack.enter_context(patch(f"{_FM}.get_ep_group", return_value=self.ep_group))
        stack.enter_context(patch(f"{_FM}.torch.distributed.all_reduce", side_effect=self.all_reduce))
        return stack


def _ep_workers(*, use_lru=True, ml=1, mcpu=2, linears=False, fail_load=None, fail_lin=None):
    moes, fail_ids, plan = [], fail_load or set(), fail_lin or {}
    m_cls = LRUCacheLoRAModelManager if use_lru else LoRAModelManager
    w_cls = LRUCacheWorkerLoRAManager if use_lru else WorkerLoRAManager
    ws, lin_pairs = [], []
    with (
        patch(f"{_FM}._assert_ascend_moe_lora_supported"),
        patch(f"{_FM}._get_lora_device", return_value=torch.device("cpu")),
    ):
        for rank in (0, 1):
            base = _make_base_layer(use_ep=True)
            base.moe_config.moe_parallel_config.ep_rank, base.set_lora_context = rank, Mock()
            moe = AscendFusedMoEWithLoRA(base)
            moe.adapter_enabled = torch.zeros(ml + 1, dtype=torch.int)
            moes.append(moe)
            mgr = object.__new__(m_cls)
            mods: dict = {"model.layers.0.mlp.experts": moe}
            if linears:

                def _mk_lin(nm: str, r: int = rank):
                    sl = [0] * ml

                    def _s(idx, a, _b):
                        v = int(a[0, 0].item())
                        if r == 1 and v in plan.get(nm, set()):
                            raise RuntimeError(f"{nm} boom {v}")
                        sl[idx] = v

                    return SimpleNamespace(slots=sl, set_lora=_s, reset_lora=lambda i: sl.__setitem__(i, 0))

                pre, post = _mk_lin("pre"), _mk_lin("post")
                lin_pairs.append((pre, post))
                mods = {"model.layers.0.self_attn.wq_a": pre, **mods, "model.layers.0.self_attn.wo_b": post}
            lcfg = SimpleNamespace(
                max_expert_lora_rank=None, fully_sharded_loras=False, max_cpu_loras=mcpu, max_loras=ml
            )
            md = {"model": SimpleNamespace(named_modules=lambda: [], modules=lambda: []), "modules": mods}
            md |= {"packed_modules": {}, "is_pooling_model": False, "lora_index_to_id": [None] * ml}
            md |= {"_enable_mixed_moe_lora_format": False, "_enable_moe_shared_loras": False, "lora_config": lcfg}
            md |= {"_is_non_gated_moe": False, "_registered_adapters": AdapterLRUCache(mcpu, mgr.deactivate_adapter)}
            md |= {"_active_adapters": AdapterLRUCache(ml, mgr._deactivate_adapter)}
            md |= {"_validate_moe_lora_format": lambda _l: None, "_slice_moe_lora_ep": lambda *_a: None}
            mgr.__dict__.update(md, _get_lora_layer_weights=lambda lm, n: lm.loras.get(n))

            class _W(w_cls):  # type: ignore[valid-type,misc]
                def __init__(self, r, am):
                    self.rank, self._adapter_manager, self.device = r, am, torch.device("cpu")

                def _load_adapter(self, req):
                    if self.rank == 1 and req.lora_int_id in fail_ids:
                        raise ValueError(f"load failed {req.lora_int_id}")
                    v = float(req.lora_int_id)
                    mk = lambda: SimpleNamespace(
                        lora_a=torch.full((2, 2), v), lora_b=torch.ones(2, 2), optimize=lambda: 0
                    )
                    loras = (
                        {"model.layers.0.self_attn.wq_a": mk(), "model.layers.0.self_attn.wo_b": mk()}
                        if linears
                        else {}
                    )
                    if self.rank == 0:
                        loras["model.layers.0.mlp.experts"] = mk()
                    return LoRAModel(req.lora_int_id, 2, loras)

            wm = _W(rank, mgr)
            install_dp_moe_lora_load_guard(wm)
            ws.append(wm)
    return ws, moes, lin_pairs


def test_moe_lora_predicates_eligibility_and_routing() -> None:
    for act, load, exp in (({0}, {0}, True), ({1}, {0}, False), ({1}, set(), False)):
        assert has_moe_lora(make_lora_ctx(active=act, loaded=load)) is exp
    assert not has_moe_lora(make_lora_ctx(no_lora=True, loaded={0}))
    with (
        patch(f"{_FM}.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        patch(f"{_FM}._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(NotImplementedError, match="data_parallel_size > 1"),
    ):
        AscendFusedMoEWithLoRA(_make_base_layer(dp_size=2, use_ep=True))
    with (
        patch(f"{_FM}.is_forward_context_available", return_value=True),
        patch(f"{_FM}.get_forward_context", return_value=SimpleNamespace(capturing=True)),
    ):
        ec = make_lora_ctx(no_lora=True)
        assert should_use_unfused_quant_moe_for_lora(ec, QuantType.W4A8) and should_gather_allgather_lora_indices(ec)
    r1 = make_lora_ctx(active={0}, ep_slots={0}, tokens=[0, -1])
    assert not has_moe_lora(r1) and has_collective_moe_lora(r1)
    assert slice_local_lora_indices(r1, num_tokens=2).tolist() == [0, -1]
    for emap in (torch.tensor([-1, -1, -1, 0, 1], dtype=torch.int32), None):
        cu = make_lora_ctx(
            ep_rank=1, ep_size=2, global_num_experts=5, local_num_experts=2, expert_map=emap, top_k=2, tokens=[0, 1]
        )
        uneven_exp, uneven_lora = _recover_moe_lora_routing_allgather(
            cu, torch.tensor([-1, 0, 1, -1], dtype=torch.int32), torch.tensor([[2, 3], [4, 0]])
        )
        assert uneven_exp[:2].tolist() == [0, 1] and uneven_lora.tolist() == [0, 1, -1, -1]
    z, o1, e2 = torch.zeros(2, 4), torch.ones(1, dtype=torch.bool), torch.zeros(2, dtype=torch.long)
    a2, b2 = (torch.zeros(1, 2, 2, 4),), (torch.zeros(1, 2, 4, 2),)
    with pytest.raises(NotImplementedError, match="fully_sharded_loras"):
        object.__new__(PunicaWrapperNPU).add_lora_fused_moe(
            z, z, a2, b2, expert_ids=e2, adapter_enabled=o1, fully_sharded=True
        )
    un = _make_base_layer(num_local_experts=2, use_ep=True)
    un.moe_config.num_experts, un.moe_config.moe_parallel_config.ep_size = 5, 2
    cfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16)
    with patch.object(FusedMoEWithLoRA, "can_replace_layer", return_value=True):
        assert not AscendFusedMoEWithLoRA.can_replace_layer(un, cfg, [], None)
    from vllm.model_executor.custom_op import maybe_get_oot_by_class
    from vllm.model_executor.layers.fused_moe import MoERunner

    for dp, ok in ((1, True), (2, False)):
        lyr = object.__new__(maybe_get_oot_by_class(MoERunner))
        torch.nn.Module.__init__(lyr)
        lyr.moe_config = SimpleNamespace(dp_size=dp)
        assert AscendFusedMoEWithLoRA.can_replace_layer(lyr, cfg, ["w1", "w3"], None) is ok
        assert AscendFusedMoE3DWithLoRA.can_replace_layer(lyr, cfg, ["w13"], None) is ok
    tp2 = _make_base_layer()
    tp2.moe_config.moe_parallel_config.tp_size = 2
    with (
        patch(f"{_FM}._assert_ascend_moe_lora_supported"),
        patch(f"{_FM}._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(NotImplementedError, match="fully-sharded-loras"),
    ):
        fs_cfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, fully_sharded_loras=True)
        AscendFusedMoEWithLoRA(tp2)._verify_lora_config(fs_cfg)
    with pytest.raises(NotImplementedError, match="evenly divisible by ep_size"):
        _assert_ascend_moe_lora_supported(un)


def test_ep_slot_sync_worker_lifecycle_rollback_ordering_and_pinning() -> None:
    ep, fail_moe = _TwoRankEP(), False

    def _set(self, i, a, _b):
        self.reset_lora(i)
        self.adapter_enabled[i] = 1
        if a == "corrupt" or (fail_moe and self.base_layer.moe_config.moe_parallel_config.ep_rank == 0):
            raise ValueError("rank 0 boom")

    r1, r2, r3, r4 = (LoRARequest(f"a{i}", i, f"/t/{i}") for i in (1, 2, 3, 4))
    r1_in = LoRARequest("a1", 1, "/t/1_new", load_inplace=True)
    rst = lambda s, i: s.adapter_enabled.__setitem__(i, 0)
    ids = lambda ws: [w._adapter_manager.lora_index_to_id for w in ws]
    with (
        patch.object(FusedMoEWithLoRA, "set_lora", autospec=True, side_effect=_set),
        patch.object(FusedMoEWithLoRA, "reset_lora", autospec=True, side_effect=rst),
        ep.patch_dist(),
    ):
        # 1. Direct set/reset EP slot sync, failure rollback & recovery.
        _, dm, _ = _ep_workers(ml=1)
        assert ep.run(lambda: dm[0].set_lora(0, "ok", []), lambda: dm[1].reset_lora(0)) == [None, None]
        assert ep.calls == 2 and dm[0]._lora_slots == {0} and not dm[1]._lora_slots and dm[1]._ep_lora_slots == {0}
        for peer_op in (lambda: dm[1].reset_lora(0), lambda: dm[1].set_lora(0, "ok", [])):
            errs = ep.run(lambda: dm[0].set_lora(0, "corrupt", []), peer_op)
            assert isinstance(errs[0], ValueError) and isinstance(errs[1], RuntimeError)
            assert all(
                not w._lora_slots and not w._ep_lora_slots and not w._in_set_lora and w.adapter_enabled[0] == 0
                for w in dm
            )
        assert ep.run(lambda: dm[0].set_lora(0, "ok", []), lambda: dm[1].reset_lora(0)) == [None, None]
        assert dm[0].adapter_enabled[0] == 1 and dm[1].adapter_enabled[0] == 0 and dm[0]._ep_lora_slots == {0}

        # 2. Worker lifecycle: empty rank sync, peer load/load_inplace failure, MoE/linear rollback.
        fail_ld = {2}
        ws, moes, _ = _ep_workers(ml=1, mcpu=1, fail_load=fail_ld)
        assert ep.add(ws, r1) == [None, None] and moes[0]._lora_slots == {0} and moes[1]._ep_lora_slots == {0}
        for req, fid in ((r2, 2), (r1_in, 1)):
            fail_ld.add(fid)
            errs = ep.add(ws, req)
            assert isinstance(errs[0], RuntimeError) and isinstance(errs[1], ValueError) and ids(ws) == [[1], [1]]
        fail_ld.clear()
        fail_moe = True
        em = ep.add(ws, r2)
        assert isinstance(em[0], ValueError) and isinstance(em[1], RuntimeError) and ids(ws) == [[None], [None]]
        fail_moe = False
        for lru, layer in ((True, "pre"), (True, "post"), (False, "post")):
            plan: dict[str, set[int]] = {layer: {2}}
            wx, mx, lx = _ep_workers(use_lru=lru, ml=1, mcpu=2, linears=True, fail_lin=plan)
            assert ep.add(wx, r1) == [None, None]
            if not lru:
                for w in wx:
                    w.remove_adapter(1)
            assert all(isinstance(e, RuntimeError) for e in ep.add(wx, r2)) and ids(wx) == [[None], [None]]
            assert all(set(w.list_adapters()) == ({1} if lru else set()) for w in wx)
            assert all(not m._ep_lora_slots and m.adapter_enabled[0] == 0 for m in mx)
            assert all(lp[0].slots == [0] and lp[1].slots == [0] for lp in lx)
            if lru and layer == "post":
                for req in (r1, r1_in):
                    plan[layer].add(1)
                    assert all(isinstance(e, RuntimeError) for e in ep.add(wx, req)) and not mx[0]._ep_lora_slots
                    assert ids(wx) == [[None], [None]] and all((1 in w.list_adapters()) is (req is r1) for w in wx)
                    plan[layer].discard(1)
                    assert ep.add(wx, r1) == [None, None]
                assert ep.add(wx, r3) == [None, None] and ids(wx) == [[3], [3]]

        # 3. Deterministic ordering + pinned slot fail-fast, partial eviction/rollback & batch capacity.
        wo, _, _ = _ep_workers(ml=2, mcpu=3)
        assert ep.apply(wo, [r1, r2], [r2, r1]) == [None, None] and ids(wo) == [[1, 2], [1, 2]]
        assert ep.apply(wo, [r1, r3], [r3, r1]) == [None, None] and ids(wo)[0] == ids(wo)[1]
        wp, mp, lp = _ep_workers(ml=2, mcpu=4, linears=True, fail_lin={"post": {4}})
        assert ep.add(wp, r1) == [None, None] and ep.add(wp, r2) == [None, None]
        for w in wp:
            w._adapter_manager.pin_adapter(1)
            w._adapter_manager.pin_adapter(2)
        assert all(isinstance(e, RuntimeError) for e in ep.add(wp, r3)) and ids(wp) == [[1, 2], [1, 2]]
        assert all(ln[1].slots == [1, 2] and m._ep_lora_slots == {0, 1} for ln, m in zip(lp, mp))
        for w in wp:
            w._adapter_manager._active_adapters._unpin(2)
        assert ep.add(wp, r3) == [None, None] and ids(wp) == [[1, 3], [1, 3]]
        assert all(isinstance(e, RuntimeError) for e in ep.add(wp, r4)) and ids(wp) == [[1, None], [1, None]]
        assert all(m._ep_lora_slots == {0} and ln[1].slots == [1, 0] for m, ln in zip(mp, lp))
        assert ep.add(wp, r3) == [None, None] and all(isinstance(e, RuntimeError) for e in ep.apply(wp, {r2, r3}))
        assert ep.apply(wp, {r1, r3}) == [None, None] and ep.apply(wp, {r3}) == [None, None]
        assert ids(wp) == [[1, 3], [1, 3]]
