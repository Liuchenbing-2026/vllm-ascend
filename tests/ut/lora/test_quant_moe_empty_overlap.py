# SPDX-License-Identifier: Apache-2.0
"""Check empty-rank LoRA milestones and index cleanup."""

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call, patch

import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.lora.quant_moe import _apply_dynamic_int8_moe_lora
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


class TestQuantMoELoRAEmptyOverlap(unittest.TestCase):
    def test_empty_routed_rank_preserves_gmm2_milestone(self):
        for comm_type in (MoECommType.ALLTOALL, MoECommType.ALLGATHER):
            with self.subTest(comm_type=comm_type):
                event = object()
                stream = Mock()
                stream.record_event.return_value = event
                quant_method = Mock()
                hidden_states = torch.empty((0, 4), dtype=torch.bfloat16)
                lora_context = SimpleNamespace(
                    split_lora_indices=torch.tensor([0]),
                    permuted_lora_indices=torch.tensor([0]),
                    exchanged_lora_indices=torch.tensor([0]),
                    gathered_lora_indices=torch.tensor([0]),
                )
                mlp_input = SimpleNamespace(
                    hidden_states=hidden_states,
                    dynamic_scale=None,
                    lora_context=lora_context,
                    expanded_row_idx=object() if comm_type is MoECommType.ALLGATHER else None,
                    topk_ids=object() if comm_type is MoECommType.ALLGATHER else None,
                )
                with (
                    patch("vllm_ascend.lora.quant_moe._EXTRA_CTX", SimpleNamespace(moe_comm_type=comm_type)),
                    patch("vllm_ascend.lora.quant_moe.get_current_vllm_config_or_none", return_value=None),
                    patch(
                        "vllm_ascend.ops.fused_moe.moe_mlp.get_ascend_config",
                        return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
                    ),
                    patch(
                        "vllm_ascend.ops.fused_moe.moe_mlp.torch.npu.current_stream",
                        return_value=stream,
                    ) as current_stream,
                    patch.object(DeviceOperator, "npu_dynamic_quant") as mock_dynamic_quant,
                    patch.object(DeviceOperator, "npu_grouped_matmul_gmm2") as mock_gmm2,
                    patch("vllm_ascend.lora.quant_moe.torch_npu.npu_grouped_matmul", create=True) as mock_gmm,
                ):
                    output, output_event = _apply_dynamic_int8_moe_lora(cast(Any, mlp_input), quant_method)

                self.assertIs(output, hidden_states)
                self.assertIs(output_event, event)
                current_stream.assert_called_once_with()
                self.assertEqual(stream.mock_calls, [call.record_event()])
                self.assertFalse(hasattr(lora_context, "split_lora_indices"))
                self.assertFalse(hasattr(lora_context, "permuted_lora_indices"))
                self.assertFalse(hasattr(lora_context, "exchanged_lora_indices"))
                self.assertFalse(hasattr(lora_context, "gathered_lora_indices"))
                mock_dynamic_quant.assert_not_called()
                mock_gmm2.assert_not_called()
                mock_gmm.assert_not_called()
                self.assertEqual(quant_method.mock_calls, [])

    def test_mixed_dtype_ep_output_dtype_matches_across_all_quadrants(self):
        """Active/inactive x empty/nonempty EP ranks must emit identical dtype before AlltoAllV."""

        def _fake_gmm(*, x, weight, output_dtype=None, **_kwargs):
            rows = x[0].shape[0]
            out_cols = weight[0].shape[-1]
            dtype = output_dtype if output_dtype is not None else x[0].dtype
            return [torch.zeros((rows, out_cols), dtype=dtype)]

        def _fake_dyn_quant(hidden_states, *_args, **_kwargs):
            return (
                torch.zeros(hidden_states.shape, dtype=torch.int8),
                torch.ones(hidden_states.shape[0], dtype=torch.float32),
            )

        def _fake_swiglu(x):
            return x[:, : x.shape[-1] // 2]

        w8a8_method = AscendW8A8DynamicFusedMoEMethod.__new__(AscendW8A8DynamicFusedMoEMethod)
        w8a8_method.use_expert_weight_list = False
        w4a8_method = AscendW4A8DynamicFusedMoEMethod.__new__(AscendW4A8DynamicFusedMoEMethod)
        w4a8_method.use_expert_weight_list = False
        w4a8_method.is_per_channel_weight = True

        cases = (
            ("w8a8_fp16_act_bf16_scale", QuantType.W8A8, w8a8_method, torch.float16, torch.bfloat16, torch.bfloat16),
            ("w8a8_bf16_act_fp16_scale", QuantType.W8A8, w8a8_method, torch.bfloat16, torch.float16, torch.float16),
            ("w4a8_fp16_act_fp32_scale", QuantType.W4A8, w4a8_method, torch.float16, torch.float32, torch.bfloat16),
        )

        for label, quant_type, quant_method, act_dtype, scale_dtype, expected_dtype in cases:
            if quant_type == QuantType.W8A8:
                layer = SimpleNamespace(
                    w13_weight=torch.ones(1, 4, 8, dtype=torch.int8),
                    w13_weight_scale_fp32=torch.ones(1, 8, dtype=torch.float32),
                    w2_weight=torch.ones(1, 4, 4, dtype=torch.int8),
                    w2_weight_scale=torch.ones(1, 4, dtype=scale_dtype),
                    activation="silu",
                )
            else:
                layer = SimpleNamespace(
                    w13_weight=torch.ones(1, 4, 8, dtype=torch.int8),
                    w13_weight_scale=torch.ones(1, 8, dtype=scale_dtype),
                    w13_scale_bias=torch.zeros(1, 8, dtype=torch.float32),
                    w2_weight=torch.ones(1, 4, 4, dtype=torch.int8),
                    w2_weight_scale=torch.ones(1, 1, 4, dtype=scale_dtype),
                    w2_scale_bias=torch.zeros(1, 4, dtype=torch.float32),
                    activation="silu",
                )

            for is_active in (True, False):
                for num_tokens in (2, 0):
                    with self.subTest(case=label, active=is_active, num_tokens=num_tokens):
                        lora_context = SimpleNamespace(
                            punica_wrapper=SimpleNamespace(
                                no_lora=not is_active,
                                active_lora_slots={0} if is_active else set(),
                            ),
                            layer_lora_slots={0},
                            ep_lora_slots={0},
                            use_ep=True,
                            replicated_batch=True,
                            exchanged_lora_indices=torch.zeros((num_tokens,), dtype=torch.long),
                        )
                        mlp_input = MoEMlpComputeInput(
                            hidden_states=torch.zeros((num_tokens, 4), dtype=act_dtype),
                            group_list=torch.tensor([num_tokens], dtype=torch.int64),
                            group_list_type=1,
                            dynamic_scale=None,
                            topk_scales=None,
                            weights=MoEWeights(w1=None, w2=None),
                            quant=MoEQuantParams(
                                quant_type=quant_type,
                                is_per_channel_weight=(quant_type == QuantType.W4A8),
                            ),
                            fusion=False,
                            activation="silu",
                            layer=layer,
                            lora_context=lora_context,
                        )
                        routing = (torch.zeros(num_tokens, dtype=torch.long), torch.zeros(num_tokens, dtype=torch.long))
                        with (
                            patch(
                                "vllm_ascend.lora.quant_moe._EXTRA_CTX",
                                SimpleNamespace(moe_comm_type=MoECommType.ALLTOALL),
                            ),
                            patch("vllm_ascend.lora.quant_moe.get_current_vllm_config_or_none", return_value=None),
                            patch("vllm_ascend.ops.fused_moe.moe_mlp.maybe_record_event", return_value="evt"),
                            patch("torch_npu.npu_dynamic_quant", side_effect=_fake_dyn_quant, create=True),
                            patch("torch_npu.npu_grouped_matmul", side_effect=_fake_gmm, create=True),
                            patch("torch_npu.npu_swiglu", side_effect=_fake_swiglu, create=True),
                            patch("vllm_ascend.lora.quant_moe._recover_moe_lora_routing_all2all", return_value=routing),
                            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w13"),
                            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w2"),
                        ):
                            out, evt = apply_moe_mlp(mlp_input, quant_method)

                        self.assertEqual(evt, "evt")
                        self.assertEqual(out.shape, (num_tokens, 4))
                        self.assertEqual(out.dtype, expected_dtype)


if __name__ == "__main__":
    unittest.main()
