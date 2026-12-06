# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4Exp LoRA inference support on Ascend."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.interfaces import supports_lora

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.lora.utils import (
    AscendMergedColumnParallelLinearVariableSliceWithLoRA,
    AscendReplicatedMergedVariableSliceWithLoRA,
)
from vllm_ascend.models.qwen4_exp.hc_fused import (
    AscendTextGatedResidual,
    bind_model_textgr_chain,
    prepare_model_textgr_weights,
)
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import get_draft_prefill_cudagraph_mode


class _DummyLoRALinear(BaseLayerWithLoRA):
    """Minimal BaseLayerWithLoRA wrapper that forwards base attributes like real vLLM wrappers."""

    def __init__(self, base_layer: torch.nn.Linear, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + x @ self._delta.t()


def _install_fake_textgr(monkeypatch, call_log: list[str]) -> None:
    def fake_op(hidden, w_down, w_up, *, w_gate, gamma, **_kwargs):
        del w_down, w_up, gamma
        call_log.append("textgr")
        bsz, rows, dim = hidden.shape
        return (
            torch.zeros((bsz, rows, dim // 2), dtype=hidden.dtype),
            torch.ones((bsz, rows, 2), dtype=hidden.dtype) if w_gate is not None else torch.empty(0),
        )

    parts = ("cann_ops_transformer", "ops", "mhc", "text_gated_residual", "text_gated_residual")
    for idx in range(1, len(parts) + 1):
        mod = ModuleType(".".join(parts[:idx]))
        if idx == len(parts):
            mod.text_gated_residual_op_builder = object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=fake_op), raising=False)


def _make_hc_module(use_combine: bool) -> AscendTextGatedResidual:
    down: torch.nn.Module
    if use_combine:
        with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
            down = MergedColumnParallelLinear(
                16,
                [4, 2, 10] if vllm_version_is("0.34.0") else [4, 2],
                bias=False,
                params_dtype=torch.bfloat16,
                disable_tp=True,
                **({} if vllm_version_is("0.34.0") else {"padding_size": 10}),
            )
    else:
        down = torch.nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)
    torch.nn.init.ones_(down.weight)
    torch.nn.init.ones_(up.weight)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, use_combine
        self.pad_size = 10 if use_combine else 0
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        self.hc_norm.weight.data.zero_()
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        return AscendTextGatedResidual()


def test_hc_lora_wrap_disables_entire_chain_and_preserves_reload_and_mtp(monkeypatch) -> None:
    calls: list[str] = []
    _install_fake_textgr(monkeypatch, calls)

    target = torch.nn.Module()
    target.attn_hc = _make_hc_module(use_combine=True)
    target.mlp_hc = _make_hc_module(use_combine=True)
    target.final_hc = _make_hc_module(use_combine=False)
    mtp = torch.nn.Module()
    mtp.hc = _make_hc_module(use_combine=True)

    bind_model_textgr_chain(target)
    prepare_model_textgr_weights(target)
    prepare_model_textgr_weights(mtp)

    # Before LoRA wrap, target and MTP both execute TextGatedResidual.
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    target.attn_hc.mix(x)
    mtp.hc.mix(x)
    assert calls == ["textgr", "textgr"]
    calls.clear()

    # Post-load LoRA wrap on ONLY ONE projection disables TextGR across the entire target chain
    # (preventing silent LoRA drop and cross-stage double/missing-sigmoid corruption), while
    # leaving the separate MTP module on TextGR.
    delta = torch.full((16, 4), 0.25, dtype=torch.bfloat16)
    target.mlp_hc.input_mix_weight_up = _DummyLoRALinear(target.mlp_hc.input_mix_weight_up, delta)
    assert target.attn_hc._textgr_enabled is False
    assert target.mlp_hc._textgr_enabled is False
    assert target.final_hc._textgr_enabled is False
    assert mtp.hc._textgr_enabled is True

    # Reloading weights must keep TextGR disabled while LoRA wrapper remains attached.
    prepare_model_textgr_weights(target)
    assert target.attn_hc._textgr_enabled is False
    assert target.final_hc._textgr_enabled is False

    # Unwrapped MTP still calls TextGR; wrapped target routes through super() (raw logits).
    mtp.hc.mix(x)
    assert calls == ["textgr"]
    calls.clear()
    with patch.object(AscendTextGatedResidual.__bases__[0], "mix", return_value=(x, x[:, :8], torch.zeros(2, 2))) as m:
        target.attn_hc.mix(x)
        m.assert_called_once()
    assert calls == []


@pytest.mark.parametrize(
    ("output_slices", "rank", "expect_fallback_slices"),
    [
        ((256, 4, 12), 16, [False, True, True]),  # Qwen4 HC down+inject+pad
        ((8, 8), 16, [True, True]),  # Qwen4 GDN in_proj_ba at TP=4
        ((8, 8), 8, [True, True]),  # Unaligned 16B DataCopy on offset=8/size=8
        ((1,), 8, [True]),  # MoE shared_expert_gate
    ],
)
@pytest.mark.parametrize("is_prefill", [False, True])
def test_punica_apply_expand_falls_back_for_small_and_unaligned_slices(
    monkeypatch,
    output_slices: tuple[int, ...],
    rank: int,
    expect_fallback_slices: list[bool],
    is_prefill: bool,
) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._uses_ascend_lora_ops = True
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = False
    wrapper.ascend_device_type = AscendDeviceType.A2
    monkeypatch.setattr(wrapper, "_in_graph_mode", lambda: False)
    wrapper._token_lora_indices = torch.tensor([0, -1], dtype=torch.int64)
    wrapper._seq_start_locs = torch.tensor([0, 1], dtype=torch.int64)
    wrapper._seq_lengths = torch.tensor([1, 1], dtype=torch.int64)
    wrapper._lora_indices_per_batch = torch.tensor([0, -1], dtype=torch.int64)
    wrapper.batch_size = 2
    wrapper.max_length = 1
    wrapper.token_nums = 2
    wrapper.bgmv_expand_slice = Mock()
    wrapper.sgmv_expand_slice = Mock()

    total_out = sum(output_slices)
    y = torch.zeros((2, total_out), dtype=torch.bfloat16)
    x = torch.randn((2, rank), dtype=torch.bfloat16)
    offset = 0
    for slice_size, expect_fb in zip(output_slices, expect_fallback_slices):
        w_t_all = torch.randn((1, slice_size, rank), dtype=torch.bfloat16)
        wrapper.bgmv_expand_slice.reset_mock()
        wrapper.sgmv_expand_slice.reset_mock()
        wrapper._apply_expand(y, x, w_t_all, offset, slice_size, add_inputs=True)
        if expect_fb:
            wrapper.bgmv_expand_slice.assert_not_called()
            wrapper.sgmv_expand_slice.assert_not_called()
            expected = (x[0:1].float() @ w_t_all[0].float().t()).to(torch.bfloat16)
            torch.testing.assert_close(y[0:1, offset : offset + slice_size], expected, atol=1e-2, rtol=1e-2)
            assert torch.equal(y[1:2, offset : offset + slice_size], torch.zeros((1, slice_size), dtype=torch.bfloat16))
        else:
            called = wrapper.sgmv_expand_slice if is_prefill else wrapper.bgmv_expand_slice
            called.assert_called_once()
        offset += slice_size


def test_variable_slice_3_slice_hc_wrapper_selection(monkeypatch) -> None:
    class _FakeMerged(MergedColumnParallelLinear):
        def __init__(self, tp_size: int) -> None:
            torch.nn.Module.__init__(self)
            self.output_sizes = [256, 4, 12]
            self.tp_size = tp_size

    monkeypatch.setattr("vllm_ascend.lora.utils.maybe_get_oot_by_class", lambda _cls: _FakeMerged)
    monkeypatch.setattr("vllm.lora.layers.column_parallel_linear.maybe_get_oot_by_class", lambda _cls: _FakeMerged)

    layer = _FakeMerged(tp_size=1)
    packed = ["input_mix_weight_down", "block_inject_weight", "_input_mix_padding"]

    cfg_single = SimpleNamespace(max_loras=1, fully_sharded_loras=False)
    assert AscendMergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_single,
        packed_modules_list=packed,
        model_config=None,
    )
    assert not AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_single,
        packed_modules_list=packed,
        model_config=None,
    )

    cfg_sharded = SimpleNamespace(max_loras=2, fully_sharded_loras=True)
    assert not AscendMergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_sharded,
        packed_modules_list=packed,
        model_config=None,
    )
    assert AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer,
        lora_config=cfg_sharded,
        packed_modules_list=packed,
        model_config=None,
    )
    assert not AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
        source_layer=_FakeMerged(tp_size=4),
        lora_config=cfg_sharded,
        packed_modules_list=packed,
        model_config=None,
    )


def test_shared_expert_lora_bypasses_fused_quant_and_overlap_prep_without_routed_lora() -> None:
    base_gu = torch.nn.Linear(16, 32, bias=False)
    base_gu.weight_scale = torch.ones(32)  # type: ignore[attr-defined]
    base_gu.output_size_per_partition = 128  # type: ignore[attr-defined]
    base_down = torch.nn.Linear(16, 16, bias=False)
    base_down.weight_scale = torch.ones(16)  # type: ignore[attr-defined]

    se = object.__new__(AscendSharedExperts)
    se.lora_context = None
    se.quant_type = QuantType.W8A8
    se.multistream_overlap = True
    se._a8_int_fused_activation_supported = True
    se.layer = SimpleNamespace(
        gate_up_proj=_DummyLoRALinear(base_gu, torch.zeros(32, 16)),
        down_proj=base_down,
    )

    assert se._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    x = torch.randn(2, 16)
    assert se._prepare_linear_input_for_overlap(se.layer.gate_up_proj, x) is x
    se.quant_type = QuantType.W8A8MXFP
    assert se._can_fuse_w8a8_mxfp_activation(torch.randn(2, 32, dtype=torch.bfloat16)) is False


def test_router_gate_lora_bypasses_weight_fp32_shortcut() -> None:
    base_gate = torch.nn.Linear(8, 4, bias=False)
    base_gate.weight_fp32 = base_gate.weight.detach().float()  # type: ignore[attr-defined]
    delta = torch.ones((4, 8))

    runner = object.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    runner.gate = _DummyLoRALinear(base_gate, delta)
    x = torch.ones((2, 8))

    out = runner._apply_router_linear(x)
    expected = base_gate(x) + x @ delta.t()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(runner._compute_router_logits(x, x), expected)


def test_prepare_allgather_ep_group_skips_dynamic_quant_under_lora(monkeypatch) -> None:
    prep = object.__new__(PrepareAndFinalizeWithAllGather)
    monkeypatch.setattr(prep, "lora_context", object(), raising=False)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    logits = torch.randn(2, 4, dtype=torch.bfloat16)
    with (
        patch("vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu") as mock_npu,
        patch(
            "vllm_ascend.ops.fused_moe.prepare_finalize.torch.ops.vllm.maybe_all_gather_and_maybe_unpad",
            side_effect=lambda t: t,
        ),
    ):
        out = prep._prepare_with_ep_group(x, logits, QuantType.W8A8)
    mock_npu.npu_dynamic_quant.assert_not_called()
    assert out.pertoken_scale is None


def test_ep_lora_downgrades_draft_graph_to_none_while_tp_and_pcp_preserved() -> None:
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager

    ep_cfg = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, enable_expert_parallel=True),
    )
    tp_cfg = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, enable_expert_parallel=False),
    )
    pcp_cfg = SimpleNamespace(
        lora_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2, enable_expert_parallel=False),
    )
    seen_draft_modes: list[CUDAGraphMode] = []

    def fake_spec_super_init(self, vllm_config, device, cudagraph_mode, *args, **kwargs):
        del vllm_config, device, args, kwargs
        seen_draft_modes.append(cudagraph_mode)
        self._capture_descs = {}

    with (
        patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph.is_drafter_moe_model",
            return_value=True,
        ),
        patch.object(AutoRegressiveAclGraphManager.__bases__[1], "__init__", fake_spec_super_init),
        patch.object(AutoRegressiveAclGraphManager.__bases__[1], "needs_capture", return_value=False),
    ):
        for mode in (
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.PIECEWISE,
            CUDAGraphMode.FULL,
        ):
            assert get_draft_prefill_cudagraph_mode(ep_cfg, mode) is CUDAGraphMode.NONE  # type: ignore[arg-type]
        assert (
            get_draft_prefill_cudagraph_mode(tp_cfg, CUDAGraphMode.FULL_DECODE_ONLY)  # type: ignore[arg-type]
            is CUDAGraphMode.FULL_DECODE_ONLY
        )
        assert (
            get_draft_prefill_cudagraph_mode(pcp_cfg, CUDAGraphMode.FULL_AND_PIECEWISE)  # type: ignore[arg-type]
            is CUDAGraphMode.PIECEWISE
        )
        # Both draft decode (query_len=1) and draft prefill (query_len>1) must
        # downgrade to NONE under EP + LoRA so PIECEWISE never captures All2AllV.
        AutoRegressiveAclGraphManager(
            ep_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.FULL_AND_PIECEWISE,
            {1: 1},
        )
        AutoRegressiveAclGraphManager(
            ep_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.PIECEWISE,
            {4: 4},
        )
        AutoRegressiveAclGraphManager(
            tp_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            {1: 1},
        )

    assert seen_draft_modes == [CUDAGraphMode.NONE, CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY]


def test_qwen4_models_preserve_lora_interface_and_skip_mtp() -> None:
    from vllm_ascend.models.qwen4_exp.model import (
        AscendQwen4ExpForCausalLM,
        AscendQwen4ExpForConditionalGeneration,
    )

    for cls in (AscendQwen4ExpForCausalLM, AscendQwen4ExpForConditionalGeneration):
        assert supports_lora(cls)
        assert "mtp." in cls.lora_skip_prefixes
        for key in (
            "qkv_proj",
            "gate_up_proj",
            "kv_proj",
            "in_proj_qkvz",
            "in_proj_ba",
            "input_mix_weight_down_block_inject",
        ):
            assert key in cls.packed_modules_mapping


def test_model_aclgraph_manager_downgrades_all_capture_modes_under_ep_lora() -> None:
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    seen_modes: list[CUDAGraphMode] = []

    def fake_super_init(self, vllm_config, device, cudagraph_mode, *args, **kwargs):
        del vllm_config, device, args, kwargs
        seen_modes.append(cudagraph_mode)
        self._capture_descs = {}

    ep_cfg = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(enable_expert_parallel=True),
        model_config=SimpleNamespace(is_moe=True),
    )
    tp_cfg = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        model_config=SimpleNamespace(is_moe=True),
    )
    runner = SimpleNamespace(update_stream=None)
    with (
        patch.object(ModelAclGraphManager.__bases__[1], "__init__", fake_super_init),
        patch.object(ModelAclGraphManager.__bases__[1], "needs_capture", return_value=False),
        patch("vllm_ascend.worker.v2.aclgraph_utils.is_moe_model", return_value=True),
        patch("vllm_ascend.worker.v2.aclgraph_utils.expert_offload.prepare_graph_capture"),
    ):
        for mode in (
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.PIECEWISE,
            CUDAGraphMode.FULL,
        ):
            ModelAclGraphManager(ep_cfg, torch.device("cpu"), mode, {1: 1}, runner)  # type: ignore[arg-type]
        ModelAclGraphManager(
            tp_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            {1: 1},
            runner,
        )
        ModelAclGraphManager(
            tp_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.FULL_AND_PIECEWISE,
            {1: 1},
            runner,
        )

    assert seen_modes == [
        CUDAGraphMode.NONE,
        CUDAGraphMode.NONE,
        CUDAGraphMode.NONE,
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ]
