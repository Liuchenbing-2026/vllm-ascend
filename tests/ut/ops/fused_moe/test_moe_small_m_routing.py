# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for small-M UB-resident MoE routing guards and AllGather dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoEAllGatherCombineMetadata
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton import moe_small_m_routing as mod


def _fake_tensor(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_type: str = "npu",
    contiguous: bool = True,
) -> MagicMock:
    t = MagicMock(spec=torch.Tensor)
    t.shape = torch.Size(shape)
    t.ndim = len(shape)
    t.dtype = dtype
    t.device = SimpleNamespace(type=device_type)
    t.stride.return_value = 1 if contiguous else 2
    t.is_contiguous.return_value = contiguous
    return t


def test_init_routing_guards_dual_chip_and_quant_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "HAS_TRITON", True)
    monkeypatch.setattr(mod, "_is_super_kernel_enabled", lambda: False)
    monkeypatch.setattr(mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))

    x16 = _fake_tensor((16, 2048), dtype=torch.bfloat16)
    ids16 = _fake_tensor((16, 8), dtype=torch.int32)
    ids16.device = x16.device
    base_kwargs = {
        "expert_map": None,
        "global_redundant_expert_num": 0,
        "num_experts": 256,
        "num_local_experts": 256,
        "expected_top_k": 8,
        "quant_mode": -1,
        "dynamic_scale": None,
        "has_lora_active": False,
    }
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **base_kwargs) is True
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **{**base_kwargs, "quant_mode": 1}) is True

    # Rejects unsupported quant_mode=3, hidden_size > 2048 for quant_mode=1, LoRA, EP > 1
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **{**base_kwargs, "quant_mode": 3}) is False
    x_wide = _fake_tensor((4, 4096), dtype=torch.bfloat16)
    ids_wide = _fake_tensor((4, 8), dtype=torch.int32)
    ids_wide.device = x_wide.device
    assert mod.can_use_small_m_moe_init_routing(x_wide, ids_wide, **{**base_kwargs, "quant_mode": 1}) is False
    assert mod.can_use_small_m_moe_init_routing(x_wide, ids_wide, **{**base_kwargs, "quant_mode": -1}) is True
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **{**base_kwargs, "has_lora_active": True}) is False
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **{**base_kwargs, "num_local_experts": 128}) is False

    # A2 profile: init cap is M <= 8 (supports both quant_mode=-1 and quant_mode=1)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    assert mod.can_use_small_m_moe_init_routing(x16, ids16, **base_kwargs) is False
    x8 = _fake_tensor((8, 2048), dtype=torch.bfloat16)
    ids8 = _fake_tensor((8, 8), dtype=torch.int32)
    ids8.device = x8.device
    assert mod.can_use_small_m_moe_init_routing(x8, ids8, **base_kwargs) is True
    assert mod.can_use_small_m_moe_init_routing(x8, ids8, **{**base_kwargs, "quant_mode": 1}) is True

    # Atlas 300I DUO & VLLM_BATCH_INVARIANT must disable fast path
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType._310P))
    assert mod.can_use_small_m_moe_init_routing(x8, ids8, **base_kwargs) is False

    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(mod.envs, "VLLM_BATCH_INVARIANT", True)
    assert mod.can_use_small_m_moe_init_routing(x8, ids8, **base_kwargs) is False


def test_unpermute_guards_a5_m8_and_disabled_on_a2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mod, "HAS_TRITON", True)
    monkeypatch.setattr(mod, "_is_super_kernel_enabled", lambda: False)
    monkeypatch.setattr(mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))

    perm8 = _fake_tensor((64, 2048), dtype=torch.bfloat16)
    idx8 = _fake_tensor((64,), dtype=torch.int32)
    probs8 = _fake_tensor((8, 8), dtype=torch.bfloat16)
    idx8.device = probs8.device = perm8.device
    assert (
        mod.can_use_small_m_moe_token_unpermute(
            perm8,
            idx8,
            probs8,
            num_experts=256,
            num_local_experts=256,
            restore_shape=torch.Size((8, 2048)),
            has_lora_active=False,
        )
        is True
    )

    # Disabled on A2 (aclnnMoeTokenUnpermute is faster at M >= 2 on A2)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    assert (
        mod.can_use_small_m_moe_token_unpermute(
            perm8,
            idx8,
            probs8,
            num_experts=256,
            num_local_experts=256,
            restore_shape=torch.Size((8, 2048)),
            has_lora_active=False,
        )
        is False
    )


def test_allgather_token_combine_routes_to_small_m_triton_when_eligible() -> None:
    dispatcher = object.__new__(TokenDispatcherWithAllGather)
    dispatcher.num_experts = 256
    dispatcher.num_experts_local = 256
    dispatcher.lora_context = None

    hidden = torch.randn((8, 16), dtype=torch.bfloat16)
    idx = torch.arange(8, dtype=torch.int32)
    weights = torch.ones((1, 8), dtype=torch.float32)
    meta = MoEAllGatherCombineMetadata(
        topk_weights=weights,
        expanded_row_idx=idx,
        restore_shape=torch.Size((1, 16)),
    )
    expected = torch.randn((1, 16), dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.can_use_small_m_moe_token_unpermute", return_value=True),
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.small_m_moe_token_unpermute", return_value=expected
        ) as mock_triton,
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_token_unpermute") as mock_aclnn,
    ):
        out = dispatcher.token_combine(hidden, meta)

    assert out is expected
    mock_triton.assert_called_once()
    mock_aclnn.assert_not_called()


def test_kernel_cache_count_counts_compiled_variants_in_triton_device_caches() -> None:
    """Verify _kernel_cache_count reads entry[0] on Triton 3.6.0.post2 5-tuple caches."""
    import importlib
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    with patch.dict(sys.modules, {"torch_npu": MagicMock()}):
        npu_test_mod = importlib.import_module(
            "tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_moe_small_m_routing_npu"
        )

    compiled = {"v0": object()}
    kernel_v36 = SimpleNamespace(device_caches={0: (compiled, None, None, None, None)})
    before = npu_test_mod._kernel_cache_count(kernel_v36)
    assert before == 1 and before > 0

    compiled["v1"] = object()
    after = npu_test_mod._kernel_cache_count(kernel_v36)
    assert after == 2 and after != before

    kernel_legacy = SimpleNamespace(cache={0: {"a": object(), "b": object()}})
    assert npu_test_mod._kernel_cache_count(kernel_legacy) == 2
