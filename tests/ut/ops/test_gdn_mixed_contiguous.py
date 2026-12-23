# SPDX-License-Identifier: Apache-2.0

"""Contiguous rows of mixed speculative batches: slice instead of gather."""

import sys
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _make_builder,
    create_common_attn_metadata,
)
from tests.ut.ops.test_gdn_mixed_batch import _make_layer, _make_mixed_metadata
from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _merge_mixed_batch_rows,
    _mixed_batch_rows,
)
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    AscendGDNHostMetadataBuilder,
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile

# Sequence lengths, query lengths and draft counts of three requests. A
# non-negative draft count marks a speculative request; the other one is a
# prefill. The speculative requests hold 7 tokens and the prefill 7.
LAYOUTS = {
    "prefix": ([24, 32, 16], [4, 3, 7], [3, 2, -1]),
    "suffix": ([16, 24, 32], [7, 4, 3], [-1, 3, 2]),
    "interleaved": ([24, 16, 32], [4, 7, 3], [3, -1, 2]),
}
SLICES = {
    "prefix": (slice(0, 7), slice(7, 14)),
    "suffix": (slice(7, 14), slice(0, 7)),
    "interleaved": (None, None),
}


def _build(layout, builder_cls):
    seq_lens, query_lens, draft_tokens = LAYOUTS[layout]
    device = torch.device("cpu")
    common = create_common_attn_metadata(BatchSpec(seq_lens, query_lens), 16, device)
    # Align mode needs room for the speculative state slots of each request.
    common.block_table_tensor = (torch.arange(len(seq_lens) * 16, dtype=torch.int32) + 10).view(-1, 16)
    builder = _make_builder(
        device=device,
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        mamba_cache_mode="align",
        builder_cls=builder_cls,
    )
    accepted = torch.tensor([2, 1, 0], dtype=torch.int32)
    drafts = torch.tensor(draft_tokens, dtype=torch.int32)
    return builder.build(0, common, accepted, drafts, num_actual_reqs=3)


@pytest.mark.parametrize("layout", ["prefix", "suffix"])
@pytest.mark.parametrize("dim", [0, 1])
def test_mixed_batch_rows_slice_matches_gather(layout, dim):
    torch.manual_seed(0)
    spec_slice, non_spec_slice = SLICES[layout]
    x = torch.randn(14, 3) if dim == 0 else torch.randn(1, 14, 3)
    for rows in (spec_slice, non_spec_slice):
        index = torch.arange(rows.start, rows.stop)
        view = _mixed_batch_rows(x, dim, rows=rows, index=index)
        assert torch.equal(view, x.index_select(dim, index))
        assert view.data_ptr() == x.narrow(dim, rows.start, rows.stop - rows.start).data_ptr()


def test_mixed_batch_rows_gather_without_a_slice():
    x = torch.randn(5, 2)
    index = torch.tensor([4, 0, 2])
    rows = _mixed_batch_rows(x, rows=None, index=index)
    assert torch.equal(rows, x[[4, 0, 2]])
    assert rows.data_ptr() != x.data_ptr()


@pytest.mark.parametrize("layout", ["prefix", "suffix"])
def test_merge_mixed_batch_rows_writes_contiguous_groups_in_place(layout):
    torch.manual_seed(0)
    spec_out = torch.randn(1, 2, 3)
    non_spec_out = torch.randn(1, 3, 3)
    spec_slice, non_spec_slice = (slice(0, 2), slice(2, 5)) if layout == "prefix" else (slice(3, 5), slice(0, 3))
    spec_index = torch.arange(spec_slice.start, spec_slice.stop)
    non_spec_index = torch.arange(non_spec_slice.start, non_spec_slice.stop)
    gathered = _merge_mixed_batch_rows(spec_out, non_spec_out, spec_index, non_spec_index)

    out = torch.full((5, 3), -99.0)
    merged = _merge_mixed_batch_rows(
        spec_out,
        non_spec_out,
        spec_index,
        non_spec_index,
        out=out,
        spec_slice=spec_slice,
        non_spec_slice=non_spec_slice,
    )
    assert merged.data_ptr() == out.data_ptr()
    assert torch.equal(out, gathered)

    # A gated norm needs a buffer that is not the layer output.
    allocated = _merge_mixed_batch_rows(
        spec_out, non_spec_out, spec_index, non_spec_index, spec_slice=spec_slice, non_spec_slice=non_spec_slice
    )
    assert torch.equal(allocated, gathered)
    assert allocated.data_ptr() not in (spec_out.data_ptr(), non_spec_out.data_ptr())


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder], ids=["generic", "host"]
)
def test_builder_reports_contiguous_speculative_rows(builder_cls, layout):
    metadata = _build(layout, builder_cls)
    assert metadata.num_spec_decodes == 2
    assert metadata.num_spec_decode_tokens == 7
    spec_slice, non_spec_slice = SLICES[layout]
    assert (metadata.spec_token_slice, metadata.non_spec_token_slice) == (spec_slice, non_spec_slice)
    if spec_slice is not None:
        # The slices stand in for the token indices, so both must name the same rows.
        assert metadata.spec_token_indx.tolist() == list(range(spec_slice.start, spec_slice.stop))
        assert metadata.non_spec_token_indx.tolist() == list(range(non_spec_slice.start, non_spec_slice.stop))


def _spec_prefill_metadata(prefix: bool, recover: bool = False) -> GDNAttentionMetadata:
    """Two speculative rows and a three-token prefill in one batch."""
    metadata = _make_mixed_metadata()
    metadata.num_decodes = metadata.num_decode_tokens = 0
    metadata.spec_sequence_masks = torch.tensor([True, False])
    if prefix:
        metadata.spec_token_indx, metadata.non_spec_token_indx = torch.tensor([0, 1]), torch.tensor([2, 3, 4])
        metadata.spec_token_slice, metadata.non_spec_token_slice = slice(0, 2), slice(2, 5)
    else:
        metadata.spec_token_indx, metadata.non_spec_token_indx = torch.tensor([3, 4]), torch.tensor([0, 1, 2])
        metadata.spec_token_slice, metadata.non_spec_token_slice = slice(3, 5), slice(0, 3)
    state_indices = torch.tensor([0, 0], dtype=torch.int32)
    metadata.spec_state_indices_tensor = state_indices.unsqueeze(0) if recover else state_indices
    metadata.num_spec_decodes = 1
    metadata.num_spec_decode_tokens = 2
    metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
        spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([1], dtype=torch.int32),
        ),
        actual_seq_lengths=torch.tensor([0, 2], dtype=torch.int32),
    )
    metadata.non_spec_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    metadata.non_spec_state_indices_tensor = torch.tensor([1], dtype=torch.int32)
    metadata.prefill_query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    conv_meta = metadata.non_spec_prefill_metadata.causal_conv1d
    conv_meta.query_start_loc = metadata.prefill_query_start_loc
    conv_meta.cache_indices = torch.tensor([1], dtype=torch.int32)
    conv_meta.initial_state_mode = torch.tensor([1], dtype=torch.int32)
    metadata.num_actual_tokens = 5
    metadata.num_prefill_tokens = 3
    return metadata


def _run_forward(metadata: GDNAttentionMetadata, packed: torch.Tensor, b: torch.Tensor, a: torch.Tensor, recover=False):
    """Run one GDN layer on CPU; every kernel is replaced by a copy of its input.

    With ``recover`` the TileLang verify is active. Its stand-in copies the
    result into the output buffer it was given, if any, and records that
    buffer's address.
    """
    layer = _make_layer()
    layer.dt_bias.fill_(1.75)
    layer.A_log.fill_(0.5)
    if recover:
        layer.use_gdn_recoverssm = True
        layer.num_spec = 1
        layer.kv_cache = (*layer.kv_cache, torch.empty(1))
    verify_outputs = []
    output = torch.full((6, 1, 2), -99, dtype=packed.dtype)
    context = ForwardContext(
        no_compile_layers={layer.prefix: layer}, attn_metadata={layer.prefix: metadata}, slot_mapping={}
    )
    profile = get_hardware_profile(AscendDeviceType.A3)

    def gating(A_log, gate_a, gate_b, dt_bias, output_raw_beta=False):
        gate_g = -A_log.exp() * torch.nn.functional.softplus(gate_a.float() + dt_bias)
        gate_beta = gate_b.float().sigmoid().to(gate_b.dtype)
        return gate_g.unsqueeze(0), gate_beta.unsqueeze(0)

    def prefill(**kwargs):
        return kwargs["v"].clone(), kwargs["initial_state"].clone()

    def verify(*args, out=None, **kwargs):
        verify_outputs.append(None if out is None else out.data_ptr())
        result = args[6].clone()
        if out is not None:
            out.copy_(result)
            return out
        return result

    replacements = {
        "get_pcp_group": {"return_value": SimpleNamespace(world_size=1)},
        "get_current_hardware_profile": {"return_value": profile},
        "DeviceOperator.fused_gdn_gating": {"side_effect": gating},
        "DeviceOperator.fla_gdn_prefill": {"side_effect": prefill},
        "chunk_gated_delta_rule": {"side_effect": prefill},
        "gdn_recoverssm_verify": {"side_effect": verify},
        "uses_tilelang_gdn_recovery": {"return_value": True},
        "recurrent_gated_delta_rule": {"side_effect": lambda q, k, v, state, **kwargs: v.clone()},
        "causal_conv1d_fn": {"side_effect": lambda x, *args, **kwargs: x.clone()},
        "causal_conv1d_update": {"side_effect": lambda x, *args, **kwargs: x.clone()},
        "l2norm_fwd": {"side_effect": lambda x: x},
        "gather_ssm_states": {"side_effect": lambda state, indices, *args: state[indices].clone()},
        "scatter_ssm_states_": {},
        "clear_ssm_states": {},
        "wait_for_kv_layer_from_connector": {},
        "maybe_save_kv_layer_to_connector": {},
    }
    with ExitStack() as stack:
        stack.enter_context(patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=profile))
        fla_module = ModuleType("fla_npu.ops.ascendc")
        fla_module.__dict__["chunk_gated_delta_rule_fwd"] = Mock()
        stack.enter_context(patch.dict(sys.modules, {fla_module.__name__: fla_module}))
        stack.enter_context(patch("importlib.metadata.version", side_effect=AssertionError("FLA version queried")))
        stack.enter_context(override_forward_context(context))
        for name, kwargs in replacements.items():
            stack.enter_context(patch(f"vllm_ascend.attention.gdn.{name}", **kwargs))
        AscendGatedDeltaNetAttention._forward_core(layer, packed, b, a, output)
    return output, verify_outputs


@pytest.mark.parametrize("prefix", [True, False])
def test_forward_contiguous_rows_match_indexed_rows(prefix):
    torch.manual_seed(1)
    packed = torch.arange(36, dtype=torch.bfloat16).reshape(6, 6)
    b = torch.linspace(-2, 2, 6, dtype=torch.bfloat16).unsqueeze(1)
    a = torch.linspace(0.25, 1.5, 6, dtype=torch.bfloat16).unsqueeze(1)

    # The same rows, once split by token index and once by contiguous slice.
    indexed_metadata = _spec_prefill_metadata(prefix)
    indexed_metadata.spec_token_slice = indexed_metadata.non_spec_token_slice = None
    indexed, _ = _run_forward(indexed_metadata, packed, b, a)
    sliced, _ = _run_forward(_spec_prefill_metadata(prefix), packed, b, a)

    assert torch.equal(sliced, indexed)
    assert not torch.equal(sliced[:5], torch.full_like(sliced[:5], -99))


@pytest.mark.parametrize("prefix", [True, False])
def test_recover_verify_writes_contiguous_rows_into_the_output(prefix):
    torch.manual_seed(2)
    packed = torch.arange(36, dtype=torch.bfloat16).reshape(6, 6)
    b = torch.linspace(-2, 2, 6, dtype=torch.bfloat16).unsqueeze(1)
    a = torch.linspace(0.25, 1.5, 6, dtype=torch.bfloat16).unsqueeze(1)

    indexed_metadata = _spec_prefill_metadata(prefix, recover=True)
    indexed_metadata.spec_token_slice = indexed_metadata.non_spec_token_slice = None
    indexed, indexed_outputs = _run_forward(indexed_metadata, packed, b, a, recover=True)
    metadata = _spec_prefill_metadata(prefix, recover=True)
    sliced, sliced_outputs = _run_forward(metadata, packed, b, a, recover=True)

    # Gathered rows still need a buffer of their own; contiguous rows do not.
    assert indexed_outputs == [None]
    assert sliced_outputs == [sliced[metadata.spec_token_slice].data_ptr()]
    assert torch.equal(sliced, indexed)
