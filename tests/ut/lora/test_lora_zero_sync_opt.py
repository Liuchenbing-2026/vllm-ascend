# SPDX-License-Identifier: Apache-2.0
import inspect
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.lora import fused_moe, lora_ops, punica_npu
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather


def _w(mp: pytest.MonkeyPatch, n: int = 8, m: int = 1) -> punica_npu.PunicaWrapperNPU:
    mp.setattr(punica_npu, "get_ascend_device_type", lambda: punica_npu.AscendDeviceType.A3)
    mp.setattr(punica_npu, "refresh_all_lora_classes", lambda: None)
    cfg = SimpleNamespace(max_loras=m, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16)
    return punica_npu.PunicaWrapperNPU(n, 8, "cpu", lora_config=cfg)


def test_cpu_rle_zero_sync_and_replay_no_d2h(monkeypatch: pytest.MonkeyPatch) -> None:
    exp = ([0, 2, 4, 5], [2, 2, 1, 1], [-1, 0, -1, 1], 4, 2, 6, False)
    assert punica_npu._compute_prefill_meta_from_index_mapping([0, -1, 7, 7, 0, 9], [7, 9, 7]) == exp
    with torch.inference_mode():
        assert punica_npu._tensor_version_token(torch.zeros(2)) is None

    w = _w(monkeypatch, n=8, m=2)
    pf = SimpleNamespace(index_mapping=(7, 7, 0, 9), prompt_mapping=(7, 9), is_prefill=True)
    with patch.object(torch, "unique_consecutive", side_effect=AssertionError("sync")):
        w.update_metadata(pf, [7, 9], 2, 32)
    assert (w.batch_size, w.max_length, w.token_nums, w.no_lora) == (3, 2, 4, False)
    assert w._seq_start_locs[:3].tolist() == [0, 2, 3] and w._lora_indices_per_batch[:3].tolist() == [0, -1, 1]
    w1 = _w(monkeypatch, n=8, m=1)
    w1.update_metadata(SimpleNamespace(index_mapping=(5, 5, 5, 5), prompt_mapping=(5,), is_prefill=True), [5], 1, 32)
    orig = w1._token_lora_indices
    with w1.compact_for_replay(torch.tensor([1, 3]), num_actual_rows=2, num_padded_rows=2, rows_in_bounds=True):
        assert w1._token_lora_indices is orig and (w1.batch_size, w1.token_nums) == (1, 2)
    # P1-04: mixed replay switches to per-token BGMV with zero D2H (.cpu/.tolist) syncs.
    w1.update_metadata(SimpleNamespace(index_mapping=(5, 0, 5, 0), prompt_mapping=(5, 0), is_prefill=True), [5], 1, 32)
    with (
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("D2H")),
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("D2H")),
        w1.compact_for_replay(torch.tensor([2, 1, 9]), num_actual_rows=3, num_padded_rows=4, rows_in_bounds=False),
    ):
        assert w1.is_prefill is False and w1._use_sgmv() is False
    assert w1.is_prefill is True and w1._token_lora_indices[:4].tolist() == [0, -1, 0, -1]

    seen: list[int] = []
    root = SimpleNamespace(modules=lambda: [SimpleNamespace(punica_wrapper=w1)])
    rep = AscendDecoderReplayLayers(
        2, lambda *s: (seen.append(int(w1.indices_len[0] or 0)), (s[0], s[1]))[1], [], lora_module_root=lambda: root
    )
    rep.context_factory, rep.rows, rep.num_actual_rows, rep.num_padded_rows = nullcontext, torch.tensor([0, 2]), 2, 2
    assert rep(torch.ones(4, 2), torch.ones(4, 2), torch.arange(4), None)[0].shape == (4, 2) and seen == [2]


def test_packed_w13_combined_rank_guard_and_zero_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    can_pack = lora_ops.can_pack_fused_moe_2slice_w13
    for r, ok in ((8, True), (16, True), (32, True), (64, False)):
        assert can_pack(r, 256, torch.bfloat16, use_triton_lora=True, out_size=128) is ok
    assert not can_pack(16, 256, torch.bfloat16, use_triton_lora=False, use_torch_ops=True)

    # P1-03: pack both banks only when rank, out_size, and expected output dtype all match.
    monkeypatch.setattr(fused_moe, "get_ascend_device_type", lambda: fused_moe.AscendDeviceType.A3)
    bf16, fp16 = torch.bfloat16, torch.float16
    cases = (
        (32, 128, bf16, bf16, True),
        (64, 128, bf16, bf16, False),
        (32, 128, bf16, fp16, False),
        (32, 16, bf16, bf16, False),
    )
    for r, out_sz, in_dt, lora_dt, ok in cases:
        moe = object.__new__(fused_moe.AscendFusedMoEWithLoRA)
        moe._w13_slices, moe.moe_config = 2, SimpleNamespace(in_dtype=in_dt)
        moe.w13_lora_a_stacked = (torch.zeros(1, 2, r, 256, dtype=lora_dt), torch.zeros(1, 2, r, 256, dtype=lora_dt))
        b_o = (torch.zeros(1, 2, out_sz, r, dtype=lora_dt), torch.zeros(1, 2, out_sz, r, dtype=lora_dt))
        set_b = lambda s, *_, v=b_o: setattr(s, "w13_lora_b_stacked", v)  # noqa: E731
        with patch.object(fused_moe.FusedMoEWithLoRA, "_create_lora_b_weights", set_b):
            moe._create_lora_b_weights(1, SimpleNamespace(max_lora_rank=r))  # type: ignore[arg-type]
        assert (moe._w13_lora_a_packed is not None) is ok and (moe._w13_lora_b_packed is not None) is ok
        assert ok or all(t.is_contiguous() for t in (*moe.w13_lora_a_stacked, *moe.w13_lora_b_stacked))

    # P2: numerical parity for packed vs unfused W13 with distinct gate/up weights & inactive rows.
    w = _w(monkeypatch)
    ranks: list[int] = []

    def _mv(x: torch.Tensor, m: torch.Tensor, out: torch.Tensor, idx: torch.Tensor, sc: float, add: bool) -> None:
        for i, k in enumerate(idx.tolist()):
            if k >= 0:
                d = ((x[i].float() @ m[k].float().T) * sc).to(out.dtype)
                out[i] = out[i] + d if add else d

    def _sh(x: torch.Tensor, a: torch.Tensor, o: torch.Tensor, idx: torch.Tensor, sc: float) -> None:
        ranks.append(int(a.shape[-2]))
        o.zero_()
        _mv(x, a, o, idx, sc, False)

    def _es(x, b, o, idx, off, sz, add_inputs=True):
        _mv(x, b, o[:, off : off + sz], idx, 1.0, add_inputs)

    monkeypatch.setattr(w, "bgmv_shrink", _sh)
    monkeypatch.setattr(w, "bgmv_expand", lambda x, b, o, idx, add_inputs=True: _mv(x, b, o, idx, 1.0, add_inputs))
    monkeypatch.setattr(w, "bgmv_expand_slice", _es)
    torch.manual_seed(0)
    x, y0 = torch.randn(4, 32, dtype=bf16), torch.randn(4, 32, dtype=bf16)
    a_p, b_p = torch.randn(1, 2, 2, 8, 32, dtype=bf16) * 0.2, torch.randn(1, 2, 2, 16, 8, dtype=bf16) * 0.2
    a_s, b_s = (a_p[:, :, 0], a_p[:, :, 1]), (b_p[:, :, 0], b_p[:, :, 1])
    a_u, b_u = tuple(t.contiguous() for t in a_s), tuple(t.contiguous() for t in b_s)
    e4, en, m4 = torch.tensor([0, 1, 1, 0]), torch.tensor([1, 0]), torch.tensor([0, -1, 0, -1])
    y_u, y_p = y0.clone(), y0.clone()
    w.add_lora_fused_moe(y_u, x, a_u, b_u, expert_ids=e4, adapter_enabled=en, token_lora_mapping=m4)
    w.add_lora_fused_moe(
        y_p, x, a_s, b_s, expert_ids=e4, adapter_enabled=en, token_lora_mapping=m4, lora_a_packed=a_p, lora_b_packed=b_p
    )
    torch.testing.assert_close(y_p, y_u, rtol=1e-2, atol=1e-2)
    assert not torch.equal(y_p[0], y0[0]) and torch.equal(y_p[1], y0[1]) and torch.equal(y_p[3], y0[3])
    assert ranks == [8, 8, 16]


def test_padding_triton_mask_dp_cache_and_dsa_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _w(monkeypatch)
    w.update_metadata(SimpleNamespace(index_mapping=(5,), prompt_mapping=(5,), is_prefill=True), [5], 1, 32)
    ctx = object.__new__(fused_moe.AscendMoELoRAContext)
    ctx.punica_wrapper, ctx.top_k, ctx.use_ep, ctx.ep_rank, ctx.dp_size = w, 1, False, 0, 1
    ctx.local_num_experts, ctx.gathered_lora_indices = 2, None
    _, slots = fused_moe._recover_moe_lora_routing_allgather(ctx, torch.tensor([[0], [1]]), torch.tensor([[0], [1]]))
    assert slots.tolist() == [0, -1]

    # P1-05: both Triton expand kernels predicate shrink & store_mask on active_row.
    src = inspect.getsource(lora_ops)
    assert src.count("active_row = adapter_mask != 0.0") == 2 and src.count("& active_row[:, None] &") == 2
    x_inf, y_inf = torch.randn(2, 8, dtype=torch.bfloat16), torch.zeros(2, 6, dtype=torch.bfloat16)
    x_inf[1] = float("inf")
    a_d, b_d = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16), torch.randn(1, 1, 6, 4, dtype=torch.bfloat16)
    w._lora_linear_matmul(y_inf, x_inf, (a_d,), (b_d,), 1.0, (6,), None, None, True)
    assert torch.isfinite(y_inf[1]).all() and (y_inf[1] == 0).all()

    # P1-06: DSA _multistream_lora_qkv joins aux_stream in finally when wq_b raises.
    ms, aux, id_fn = MagicMock(), MagicMock(), lambda x: x
    impl = object.__new__(dsa_v41.AscendDSAV41Impl)
    for fn, rv in (("_write_swa_cache_on_main_stream", False), ("_apply_rotary", None), ("_write_swa_cache", None)):
        monkeypatch.setattr(impl, fn, lambda *_a, r=rv: r)
    monkeypatch.setattr(dsa_v41.torch.npu, "current_stream", lambda: ms, raising=False)
    monkeypatch.setattr(dsa_v41, "dsv4_dsa_overlap_stream", lambda: aux)
    monkeypatch.setattr(dsa_v41, "npu_stream_switch", lambda _s: nullcontext())
    attn = SimpleNamespace(
        head_dim=4, wq_a=id_fn, wkv=id_fn, kv_norm=id_fn, q_norm=id_fn, wq_b=MagicMock(side_effect=RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        impl._multistream_lora_qkv(attn, torch.zeros(2, 4), None, None, None)
    ms.wait_stream.assert_called_once_with(aux)

    ctx.use_ep, ctx.dp_size = True, 2
    pf = PrepareAndFinalizeWithAllGather(SimpleNamespace(is_sequence_parallel=False, dp_size=2, pcp_size=1))
    pf.num_tokens, pf.flat_ep = 2, False
    pf.set_lora_context(ctx)
    fctx = SimpleNamespace(additional_kwargs={}, capturing=False, is_padding=None)
    ag = MagicMock(return_value=torch.tensor([0, -1, 0, -1]))
    monkeypatch.setattr(pf, "_prepare_with_dp_group", lambda *_a, **_k: SimpleNamespace())
    monkeypatch.setattr(pf, "_all_gather_token_metadata", ag)
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", lambda: True)
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.get_forward_context", lambda: fctx)
    for _ in range(2):
        pf.prepare(torch.zeros(2, 4), torch.zeros(2, 2))
    assert ag.call_count == 1

    # Steady-state decode update_metadata cache skips redundant H2D copies and invalidates on mutation.
    wd = _w(monkeypatch, n=8, m=1)
    dm = SimpleNamespace(index_mapping=(5, 5), prompt_mapping=(5, 5), is_prefill=False)
    wd.update_metadata(dm, [5], 1, 32)
    with patch.object(punica_npu.PunicaWrapperBase, "update_metadata", side_effect=AssertionError("cache miss")):
        wd.update_metadata(dm, [5], 1, 32)
    wd._token_lora_indices[0] = -1
    base_upd = punica_npu.PunicaWrapperBase.update_metadata
    with patch.object(punica_npu.PunicaWrapperBase, "update_metadata", autospec=True, side_effect=base_upd) as sp:
        wd.update_metadata(dm, [5], 1, 32)
        assert sp.call_count == 1 and wd._token_lora_indices[:2].tolist() == [0, 0]


def test_p1_dp_pcp_metadata_capture_failfast_and_replay_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for DP/PCP metadata gather, capture-time fail-fast, and replay source-row bounds."""
    # P1-1: DP=2 heterogeneous (rank0 active vs rank1 no_lora) & DP=1 PCP=2 gather local_num_tokens.
    for dp_size, pcp_size, no_lora in ((2, 1, False), (2, 1, True), (1, 2, False)):
        w = _w(monkeypatch, n=8, m=1)
        w.no_lora = no_lora
        w._token_lora_indices[:3] = torch.tensor([-1, -1, -1] if no_lora else [0, -1, 0])
        ctx: Any = SimpleNamespace(punica_wrapper=w, use_ep=True, dp_size=dp_size, pcp_size=pcp_size)
        moe_cfg = SimpleNamespace(is_sequence_parallel=False, dp_size=dp_size, pcp_size=pcp_size)
        pf = PrepareAndFinalizeWithAllGather(moe_cfg)
        pf.num_tokens, pf.num_tokens_pcp, pf.flat_ep = 3, 3, False
        pf.set_lora_context(ctx)
        fctx = SimpleNamespace(additional_kwargs={}, capturing=False, is_padding=None)
        seen_lens: list[int] = []
        mult = dp_size * pcp_size

        def _ag(slots: torch.Tensor, *, padding_value: int = -1, _s=seen_lens, _m=mult) -> torch.Tensor:
            _s.append(int(slots.numel()))
            return slots.repeat(_m)

        def _prep_dp(h: torch.Tensor, *_a, _m=mult, **_k) -> SimpleNamespace:
            return SimpleNamespace(hidden_states=h.repeat(_m, 1))

        monkeypatch.setattr(pf, "_prepare_with_dp_group", _prep_dp)
        monkeypatch.setattr(pf, "_all_gather_token_metadata", _ag)
        monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", lambda: True)
        monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.get_forward_context", lambda _c=fctx: _c)
        for _ in range(2):
            pf.prepare(torch.zeros(3, 4), torch.zeros(3, 2))
        assert seen_lens == [3] and ctx.gathered_lora_indices.numel() == 3 * dp_size * pcp_size
        # _recover_ep_allgather_rows must require gathered_lora_indices when pcp_size > 1 as well.
        if pcp_size > 1:
            ctx.gathered_lora_indices = None
            with pytest.raises(ValueError, match="cross-DP/PCP"):
                fused_moe._recover_ep_allgather_rows(ctx, torch.arange(6), torch.zeros(6, 1, dtype=torch.long))

    # P1-2: Capture-time fail-fast on under-allocated workspaces & prefill H2D staging; full DP/EP row capacity.
    assert (
        lora_ops.compute_moe_lora_workspace_rows(4096, 8, 32, ep_size=16, pcp_size=2, rank=8, num_slices=2)
        == 4096 * 8 * 2 * 16
    )
    wc = _w(monkeypatch, n=4, m=1)
    monkeypatch.setattr(wc, "_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="preallocated MoE LoRA shrink"):
        wc._get_moe_lora_shrink_buffer(16, 16, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="preallocated MoE LoRA metadata"):
        wc._get_moe_lora_meta_buffer(64, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="preallocated dense LoRA shrink"):
        wc._get_dense_shrink_buffer(16, 16, torch.bfloat16, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="preallocated LoRA delta buffer"):
        wc.get_lora_delta_buffer(16, 32, torch.bfloat16, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="ACLGraph capture"):
        wc._write_prefill_metadata([0], [2], [0], 1, 2, 2, False)

    # P1-3: Replay never infers rows_in_bounds=True from positions.shape[0] <= token_lora_len; OOB rows clamp to -1.
    wr = _w(monkeypatch, n=4, m=1)
    wr.update_metadata(SimpleNamespace(index_mapping=(5, 5, 5, 5), prompt_mapping=(5,), is_prefill=True), [5], 1, 32)
    observed: list[list[int]] = []
    root = SimpleNamespace(modules=lambda: [SimpleNamespace(punica_wrapper=wr)])

    def _run_replay(*s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        observed.append(wr._token_lora_indices[:2].tolist())
        return (s[0], s[1])

    rep = AscendDecoderReplayLayers(2, _run_replay, [], lora_module_root=lambda: root)
    rep.context_factory, rep.rows, rep.num_actual_rows, rep.num_padded_rows = nullcontext, torch.tensor([0, 5]), 2, 2
    rep(torch.ones(6, 2), torch.ones(6, 2), torch.arange(6), None)
    assert observed == [[0, -1]]

    # Regression: multi-element ACLGraph pinned tensors must not raise Tensor.__bool__().
    wp = _w(monkeypatch, n=8, m=1)
    buf = wp._get_moe_lora_meta_buffer(24, torch.device("cpu"))
    backing = wp._moe_lora_meta_buffers[torch.device("cpu")]
    assert buf.numel() >= 24
    monkeypatch.setattr(wp, "_is_capturing", lambda: True)
    view = wp._get_moe_lora_meta_buffer(24, torch.device("cpu"))
    assert view.data_ptr() == buf.data_ptr()
    assert backing in wp._graph_pinned_buffers
    monkeypatch.setattr(wp, "_is_capturing", lambda: False)
    larger = wp._get_moe_lora_meta_buffer(backing.numel() + 16, torch.device("cpu"))
    assert larger.numel() == backing.numel() + 16
    assert wp._moe_lora_meta_buffers[torch.device("cpu")] is backing

    # Regression: _scatter_permute_torch pads expanded src when shorter than num_rows.
    permuted = fused_moe._scatter_permute_torch(
        torch.tensor([3], dtype=torch.long),
        torch.tensor([2, 0, 1, 3], dtype=torch.long),
        top_k=2,
    )
    assert permuted.tolist() == [3, -1, 3, -1]
