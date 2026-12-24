# SPDX-License-Identifier: Apache-2.0

import itertools
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from types import ModuleType

import torch
from vllm.lora.punica_wrapper import utils as _punica_utils
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora import lora_ops as _ascend_lora_ops
from vllm_ascend.lora.lora_ops import (
    _LORA_WRAPPER_IDS,
    _LORA_WRAPPERS,
    _MOE_LORA_META_SLOTS_PER_ROW,
    _lora_is_capturing,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
    lora_linear,
)
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_MAX_FUSED_MOE_SLICE_RANK = 64
__all__ = ["PunicaWrapperNPU", "compute_moe_lora_workspace_rows", "estimate_moe_lora_workspace_bytes"]


def _tensor_version_token(tensor: torch.Tensor) -> int | None:
    """Return tensor version counter, or None for inference tensors without version tracking."""
    is_inf = getattr(tensor, "is_inference", None)
    return None if (callable(is_inf) and is_inf()) else int(tensor._version)


def _interleave_expand_indices_2x(indices: torch.Tensor) -> torch.Tensor:
    """Expand per-row indices ``[N]`` to interleaved 2-slice indices ``[2*N]``."""
    active = indices >= 0
    doubled = indices * 2
    even = torch.where(active, doubled, -1)
    odd = torch.where(active, doubled + 1, -1)
    return torch.stack((even, odd), dim=1).reshape(-1).contiguous()


def _compute_prefill_meta_from_index_mapping(
    index_mapping: Sequence[int],
    lora_index_to_id: Sequence[int | None],
) -> tuple[list[int], list[int], list[int], int, int, int, bool]:
    """Compute SGMV run-length metadata on CPU directly from request LoRA IDs.

    Matches upstream ``vllm.lora.punica_wrapper.utils.compute_meta`` element-for-element
    while eliminating NPU ``aclnnUniqueConsecutive`` and ``aclrtSynchronizeStream`` syncs.
    """
    if not index_mapping:
        return [], [], [], 0, 0, 0, True
    lora_id_to_index = {lora_id: index for index, lora_id in enumerate(lora_index_to_id) if lora_id is not None}
    starts: list[int] = []
    lengths: list[int] = []
    loras: list[int] = []
    pos = 0
    max_length = 0
    for raw_id, group in itertools.groupby(index_mapping):
        slot = lora_id_to_index[raw_id] if raw_id > 0 else -1
        run_len = len(list(group))
        if loras and loras[-1] == slot:
            # Merge adjacent non-positive IDs (e.g. 0 and -1) that resolve to slot -1.
            new_len = lengths[-1] + run_len
            lengths[-1] = new_len
            if new_len > max_length:
                max_length = new_len
        else:
            starts.append(pos)
            lengths.append(run_len)
            loras.append(slot)
            if run_len > max_length:
                max_length = run_len
        pos += run_len
    batch_size = len(loras)
    no_lora = batch_size == 1 and loras[0] == -1
    return starts, lengths, loras, batch_size, max_length, pos, no_lora


def _compute_prefill_meta_from_slots(
    slots: Sequence[int],
) -> tuple[list[int], list[int], list[int], int, int, int, bool]:
    """Compute SGMV run-length metadata on CPU from already-resolved slot indices."""
    if not slots:
        return [], [], [], 0, 0, 0, True
    starts: list[int] = []
    lengths: list[int] = []
    loras: list[int] = []
    pos = 0
    max_length = 0
    for slot, group in itertools.groupby(slots):
        run_len = len(list(group))
        starts.append(pos)
        lengths.append(run_len)
        loras.append(int(slot))
        if run_len > max_length:
            max_length = run_len
        pos += run_len
    batch_size = len(loras)
    no_lora = batch_size == 1 and loras[0] == -1
    return starts, lengths, loras, batch_size, max_length, pos, no_lora


def _apply_matmul_lora_slice(
    target: torch.Tensor,
    x_in: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    scale: float,
    add_inputs: bool,
    shrink_buf: torch.Tensor | None = None,
) -> None:
    """Apply one dense single-LoRA matmul slice using 2-op NPU in-place addmm/mm when eligible."""
    if target.device.type == "npu" and shrink_buf is not None and shrink_buf.dtype == x_in.dtype:
        shrink = torch.mm(x_in, a_mat.transpose(0, 1), out=shrink_buf)
    else:
        shrink = torch.matmul(x_in, a_mat.transpose(0, 1))
    if scale != 1.0:
        shrink.mul_(scale)
    if target.device.type == "npu" and target.is_contiguous() and shrink.dtype == b_mat.dtype == target.dtype:
        if add_inputs:
            torch.addmm(target, shrink, b_mat, out=target)
        else:
            torch.mm(shrink, b_mat, out=target)
        return
    delta = torch.matmul(shrink, b_mat)
    if delta.dtype != target.dtype:
        delta = delta.to(target.dtype)
    if add_inputs:
        target.add_(delta)
    else:
        target.copy_(delta)


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    _use_triton_lora = False

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self._max_num_batched_tokens = max_num_batched_tokens
        self._lora_shrink_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._lora_delta_buffers: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._lora_triton_workspaces: dict[int, torch.Tensor] = {}
        self._moe_lora_shrink_buffers: dict[torch.device, torch.Tensor] = {}
        self._moe_lora_meta_buffers: dict[torch.device, torch.Tensor] = {}
        self._dense_lora_shrink_buffers: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._graph_pinned_buffers: set[int] = set()
        self._single_lora_all_active_tokens: int = 0
        self._uniform_token_lora_info: tuple[int, int, int, int, int | None] | None = None
        self._pending_prefill_mapping: tuple[Sequence[int], Sequence[int | None]] | None = None
        self._prefill_meta_cache: tuple[object, ...] | None = None
        self._base_meta_cache: tuple[object, ...] | None = None
        self._base_token_lora_epoch: int = 0
        self._token_lora_indices_version: int = 0
        # PunicaWrapperBase allocates _token_lora_indices via torch.empty; initialize
        # to -1 so padded rows in captured decode graphs never expose stale/garbage slots.
        self._token_lora_indices.fill_(-1)
        self._token_lora_dirty_watermark: int = 0
        replay_cap = max(max_num_batched_tokens, 1)
        self._replay_token_lora_indices: torch.Tensor | None = torch.full(
            (replay_cap,),
            -1,
            dtype=self._token_lora_indices.dtype,
            device=self._token_lora_indices.device,
        )
        self._replay_dirty_watermark: int = 0
        self._replay_single_lora_mask: torch.Tensor | None = None
        self._replay_single_lora_mask_bool: torch.Tensor | None = None
        self._seq_start_locs: torch.Tensor
        self._seq_lengths: torch.Tensor
        self._lora_indices_per_batch: torch.Tensor
        self._replay_seq_start_locs: torch.Tensor | None = None
        self._replay_seq_lengths: torch.Tensor | None = None
        self._replay_lora_indices_per_batch: torch.Tensor | None = None
        self._single_lora_mask_bool: torch.Tensor | None = None
        self.lora_config = kwargs.get("lora_config")
        ascend_device_type = get_ascend_device_type()
        self._use_triton_lora = ascend_device_type in (AscendDeviceType.A3, AscendDeviceType.A5)
        self._use_torch_ops = not self._use_triton_lora and (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            or (self.lora_config is not None and self.lora_config.max_lora_rank >= 128)
        )
        ops: ModuleType
        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            ops = triton_ops
            self._profiled_lora_shapes: set[tuple] = set()
            # Graph buckets can include rows that have never held a request.
            self._token_lora_indices.fill_(-1)
            self._sampler_indices.fill_(-1)
        elif self._use_torch_ops:
            from vllm.lora.ops import torch_ops

            ops = torch_ops
        else:
            from vllm_ascend.lora import lora_ops

            ops = lora_ops

        self.bgmv_fused_shrink_expand: Callable[..., torch.Tensor] | None = None
        self.bgmv_fused_shrink_expand_2slice: Callable[..., torch.Tensor] | None = None
        if not self._use_torch_ops and get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS):
            from vllm_ascend.lora.lora_ops import (
                bgmv_fused_shrink_expand,
                bgmv_fused_shrink_expand_2slice,
            )

            self.bgmv_fused_shrink_expand = bgmv_fused_shrink_expand
            self.bgmv_fused_shrink_expand_2slice = bgmv_fused_shrink_expand_2slice

        self.bgmv_expand = ops.bgmv_expand
        self.bgmv_expand_slice = ops.bgmv_expand_slice
        self.bgmv_shrink = ops.bgmv_shrink
        self._default_bgmv_shrink = self.bgmv_shrink
        self._default_bgmv_expand_slice = self.bgmv_expand_slice
        self.sgmv_expand = ops.sgmv_expand
        self.sgmv_expand_slice = ops.sgmv_expand_slice
        self.sgmv_shrink = ops.sgmv_shrink
        single_lora_slot = (
            self.lora_config is not None
            and self.lora_config.max_loras == 1
            and not self.lora_config.fully_sharded_loras
        )
        # The existing single-slot packed optimization is separate from
        # the general BGMV / SGMV backend.
        self._single_lora_slot = ascend_device_type in {AscendDeviceType.A2, AscendDeviceType.A3} and single_lora_slot
        self._fused_bgmv_bf16_supported = ascend_device_type != AscendDeviceType._310P
        self._single_lora_mask = None
        self.active_lora_slots: set[int] | None = None
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self
        if single_lora_slot:
            assert self.lora_config is not None
            lora_dtype = self.lora_config.lora_dtype
            if not isinstance(lora_dtype, torch.dtype):
                raise ValueError(f"LoRA dtype must be resolved before creating the Punica wrapper, got {lora_dtype!r}")
            self._single_lora_mask = torch.zeros(
                (max_num_batched_tokens, 1),
                dtype=lora_dtype,
                device=device,
            )
            self._single_lora_mask_bool_buf: torch.Tensor | None = torch.zeros(
                (max_num_batched_tokens, 1),
                dtype=torch.bool,
                device=device,
            )
            self._replay_single_lora_mask = torch.zeros(
                (replay_cap, 1),
                dtype=lora_dtype,
                device=device,
            )
            self._replay_single_lora_mask_bool = torch.zeros(
                (replay_cap, 1),
                dtype=torch.bool,
                device=device,
            )
            self._init_preallocated_dense_workspaces(torch.device(device), lora_dtype)

    def _init_preallocated_dense_workspaces(self, device: torch.device, lora_dtype: torch.dtype) -> None:
        """Preallocate fixed-address dense shrink and Triton split-K workspaces outside capture."""
        if self.lora_config is None:
            return
        base_rank = getattr(self.lora_config, "max_lora_rank", 0)
        if base_rank <= 0:
            return
        max_packed_rank = base_rank * 3
        self._dense_lora_shrink_buffers[(device, lora_dtype)] = torch.empty(
            (max(self._max_num_batched_tokens, 1) * max_packed_rank,),
            dtype=lora_dtype,
            device=device,
        )
        if self._single_lora_slot and base_rank in _ascend_lora_ops._LORA_TRITON_RANKS:
            for packed_rank in (base_rank, base_rank * 2, base_rank * 3):
                self._lora_triton_workspaces[packed_rank] = torch.empty(
                    (_ascend_lora_ops._LORA_TRITON_K_SPLIT, _ascend_lora_ops._LORA_TRITON_MAX_TOKENS, packed_rank),
                    dtype=torch.float32,
                    device=device,
                )

    def _is_capturing(self) -> bool:
        return self._in_graph_mode() or _ascend_lora_ops._lora_is_capturing()

    def preallocate_moe_lora_workspace(
        self,
        *,
        max_rows: int,
        rank: int,
        num_slices: int = 2,
        device: torch.device | None = None,
    ) -> tuple[int, int]:
        """Preallocate fixed-address MoE shrink and metadata workspaces outside graph capture."""
        if max_rows <= 0 or rank <= 0 or self._is_capturing():
            return (0, 0)
        dev = torch.device(device if device is not None else self.device)
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        shrink_buffers = getattr(self, "_moe_lora_shrink_buffers", None)
        if shrink_buffers is None:
            shrink_buffers = {}
            self._moe_lora_shrink_buffers = shrink_buffers
        shrink_elems = max_rows * rank * max(num_slices, 1)
        cur_shrink = shrink_buffers.get(dev)
        if cur_shrink is None or (cur_shrink.numel() < shrink_elems and id(cur_shrink) not in pinned):
            shrink_buffers[dev] = torch.zeros((shrink_elems,), dtype=torch.float32, device=dev)

        meta_buffers = getattr(self, "_moe_lora_meta_buffers", None)
        if meta_buffers is None:
            meta_buffers = {}
            self._moe_lora_meta_buffers = meta_buffers
        meta_elems = max_rows * _MOE_LORA_META_SLOTS_PER_ROW
        cur_meta = meta_buffers.get(dev)
        if cur_meta is None or (cur_meta.numel() < meta_elems and id(cur_meta) not in pinned):
            meta_buffers[dev] = torch.full((meta_elems,), -1, dtype=torch.int64, device=dev)

        return (
            shrink_buffers[dev].numel() * shrink_buffers[dev].element_size(),
            meta_buffers[dev].numel() * meta_buffers[dev].element_size(),
        )

    def _get_moe_lora_shrink_buffer(self, num_rows: int, cols: int, device: torch.device) -> torch.Tensor:
        """Return a Graph-safe fixed-address fp32 shrink workspace ``[num_rows, cols]``."""
        needed = num_rows * cols
        is_ascend_shrink = self.bgmv_shrink is _ascend_lora_ops.bgmv_shrink
        capturing = self._is_capturing()
        buffers = getattr(self, "_moe_lora_shrink_buffers", None)
        if buffers is None:
            buffers = {}
            self._moe_lora_shrink_buffers = buffers
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        buf = buffers.get(device)
        if buf is not None and buf.numel() >= needed:
            if capturing:
                pinned.add(id(buf))
            view = buf[:needed].view(num_rows, cols)
            if not is_ascend_shrink:
                view.zero_()
            return view
        if capturing:
            # Capture-local allocation when workspace was not preallocated;
            # never mutate the shared eager cache during capture.
            alloc = torch.empty if is_ascend_shrink else torch.zeros
            return alloc((num_rows, cols), dtype=torch.float32, device=device)
        alloc_elems = max(needed, getattr(self, "_max_num_batched_tokens", num_rows) * cols)
        new_buf = torch.zeros((alloc_elems,), dtype=torch.float32, device=device)
        if buf is None or id(buf) not in pinned:
            buffers[device] = new_buf
        return new_buf[:needed].view(num_rows, cols)

    def _get_moe_lora_meta_buffer(self, total_elems: int, device: torch.device) -> torch.Tensor:
        """Return a Graph-safe fixed-address int64 metadata workspace ``[total_elems]``."""
        capturing = self._is_capturing()
        buffers = getattr(self, "_moe_lora_meta_buffers", None)
        if buffers is None:
            buffers = {}
            self._moe_lora_meta_buffers = buffers
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        buf = buffers.get(device)
        if buf is not None and buf.numel() >= total_elems:
            if capturing:
                pinned.add(id(buf))
            return buf[:total_elems]
        if capturing:
            return torch.empty((total_elems,), dtype=torch.int64, device=device)
        alloc_elems = max(total_elems, getattr(self, "_max_num_batched_tokens", 1) * _MOE_LORA_META_SLOTS_PER_ROW)
        new_buf = torch.full((alloc_elems,), -1, dtype=torch.int64, device=device)
        if buf is None or id(buf) not in pinned:
            buffers[device] = new_buf
        return new_buf[:total_elems]

    def _get_dense_shrink_buffer(
        self,
        num_tokens: int,
        cols: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a fixed-address shrink buffer ``[num_tokens, cols]`` for dense LoRA matmul."""
        needed = num_tokens * cols
        capturing = self._is_capturing()
        buffers = getattr(self, "_dense_lora_shrink_buffers", None)
        if buffers is None:
            buffers = {}
            self._dense_lora_shrink_buffers = buffers
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        key = (device, dtype)
        buf = buffers.get(key)
        if buf is not None and buf.numel() >= needed:
            if capturing:
                pinned.add(id(buf))
            return buf[:needed].view(num_tokens, cols)
        if capturing:
            return torch.empty((num_tokens, cols), dtype=dtype, device=device)
        alloc_elems = max(needed, getattr(self, "_max_num_batched_tokens", num_tokens) * cols)
        new_buf = torch.empty((alloc_elems,), dtype=dtype, device=device)
        if buf is None or id(buf) not in pinned:
            buffers[key] = new_buf
        return new_buf[:needed].view(num_tokens, cols)

    def _get_replay_lora_buffers(
        self,
        needed_rows: int,
        orig_token_lora: torch.Tensor,
        orig_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, bool]:
        """Return fixed-address Graph-safe replay buffers without mutating pinned state during capture."""
        capturing = self._is_capturing()
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        cap = max(needed_rows, getattr(self, "_max_num_batched_tokens", needed_rows), 1)
        replay_token_lora = getattr(self, "_replay_token_lora_indices", None)
        reused_shared = True
        if replay_token_lora is not None and replay_token_lora.shape[0] >= needed_rows:
            if capturing:
                pinned.add(id(replay_token_lora))
        elif capturing:
            reused_shared = False
            replay_token_lora = torch.full(
                (needed_rows,), -1, dtype=orig_token_lora.dtype, device=orig_token_lora.device
            )
        else:
            new_tok = torch.full((cap,), -1, dtype=orig_token_lora.dtype, device=orig_token_lora.device)
            if replay_token_lora is None or id(replay_token_lora) not in pinned:
                self._replay_token_lora_indices = new_tok
                self._replay_dirty_watermark = 0
            else:
                reused_shared = False
            replay_token_lora = new_tok

        if orig_mask is None:
            return replay_token_lora, None, None, reused_shared

        replay_mask = getattr(self, "_replay_single_lora_mask", None)
        replay_mask_bool = getattr(self, "_replay_single_lora_mask_bool", None)
        if replay_mask is not None and replay_mask.shape[0] >= needed_rows:
            if capturing:
                pinned.add(id(replay_mask))
        elif capturing:
            replay_mask = torch.zeros((needed_rows, 1), dtype=orig_mask.dtype, device=orig_mask.device)
        else:
            new_mask = torch.zeros((cap, 1), dtype=orig_mask.dtype, device=orig_mask.device)
            if replay_mask is None or id(replay_mask) not in pinned:
                self._replay_single_lora_mask = new_mask
            replay_mask = new_mask

        if replay_mask_bool is not None and replay_mask_bool.shape[0] >= needed_rows:
            if capturing:
                pinned.add(id(replay_mask_bool))
        elif capturing:
            replay_mask_bool = torch.zeros((needed_rows, 1), dtype=torch.bool, device=orig_mask.device)
        else:
            new_mask_bool = torch.zeros((cap, 1), dtype=torch.bool, device=orig_mask.device)
            if replay_mask_bool is None or id(replay_mask_bool) not in pinned:
                self._replay_single_lora_mask_bool = new_mask_bool
            replay_mask_bool = new_mask_bool

        return replay_token_lora, replay_mask, replay_mask_bool, reused_shared

    def _get_replay_prefill_buffers(self, needed_runs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return SGMV prefill metadata buffers able to hold up to ``needed_runs`` segments."""
        needed = max(needed_runs, 1)
        capturing = self._is_capturing()
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned

        start_buf = getattr(self, "_replay_seq_start_locs", None)
        len_buf = getattr(self, "_replay_seq_lengths", None)
        lora_buf = getattr(self, "_replay_lora_indices_per_batch", None)
        if (
            start_buf is not None
            and len_buf is not None
            and lora_buf is not None
            and start_buf.shape[0] >= needed
            and len_buf.shape[0] >= needed
            and lora_buf.shape[0] >= needed
        ):
            if capturing:
                pinned.add(id(start_buf))
                pinned.add(id(len_buf))
                pinned.add(id(lora_buf))
            return start_buf, len_buf, lora_buf

        dtype = self._seq_start_locs.dtype
        device = self._seq_start_locs.device
        cap = needed if capturing else max(needed, getattr(self, "_max_num_batched_tokens", needed), 1)
        new_start = torch.empty((cap,), dtype=dtype, device=device)
        new_len = torch.empty((cap,), dtype=self._seq_lengths.dtype, device=self._seq_lengths.device)
        new_lora = torch.empty(
            (cap,),
            dtype=self._lora_indices_per_batch.dtype,
            device=self._lora_indices_per_batch.device,
        )
        if not capturing and (start_buf is None or id(start_buf) not in pinned):
            self._replay_seq_start_locs = new_start
            self._replay_seq_lengths = new_len
            self._replay_lora_indices_per_batch = new_lora
        return new_start, new_len, new_lora

    def _write_prefill_metadata(
        self,
        starts: list[int],
        lengths: list[int],
        loras: list[int],
        batch_size: int,
        max_length: int,
        token_nums: int,
        no_lora: bool,
    ) -> None:
        """Write CPU-computed SGMV metadata to device buffers with a single async H2D copy."""
        if batch_size > 0:
            start_buf = self._seq_start_locs
            len_buf = self._seq_lengths
            lora_buf = self._lora_indices_per_batch
            v_start = _tensor_version_token(start_buf)
            v_len = _tensor_version_token(len_buf)
            v_lora = _tensor_version_token(lora_buf)
            use_cache = (
                batch_size <= 8
                and not self._is_capturing()
                and v_start is not None
                and v_len is not None
                and v_lora is not None
            )
            cache_key = (
                (
                    id(start_buf),
                    v_start,
                    id(len_buf),
                    v_len,
                    id(lora_buf),
                    v_lora,
                    tuple(starts),
                    tuple(lengths),
                    tuple(loras),
                )
                if use_cache
                else None
            )
            if cache_key is None or getattr(self, "_prefill_meta_cache", None) != cache_key:
                device = start_buf.device
                dtype = start_buf.dtype
                packed_meta = [starts, lengths, loras]
                if device.type == "cpu":
                    meta = torch.tensor(packed_meta, dtype=dtype, device=device)
                else:
                    meta = _punica_utils.async_tensor_h2d(packed_meta, dtype=dtype, device=device)
                start_buf[:batch_size].copy_(meta[0], non_blocking=True)
                len_buf[:batch_size].copy_(meta[1], non_blocking=True)
                lora_buf[:batch_size].copy_(meta[2], non_blocking=True)
                if use_cache:
                    self._prefill_meta_cache = (
                        id(start_buf),
                        _tensor_version_token(start_buf),
                        id(len_buf),
                        _tensor_version_token(len_buf),
                        id(lora_buf),
                        _tensor_version_token(lora_buf),
                        tuple(starts),
                        tuple(lengths),
                        tuple(loras),
                    )
                else:
                    self._prefill_meta_cache = None
        self.batch_size = batch_size
        self.max_length = max_length
        self.token_nums = token_nums
        self.no_lora = no_lora

    def _update_prefill_metadata(self, token_lora_tensor: torch.Tensor) -> None:
        """Compute SGMV prefill metadata on CPU to eliminate NPU unique_consecutive host syncs."""
        pending = getattr(self, "_pending_prefill_mapping", None)
        if pending is not None:
            index_mapping, lora_index_to_id = pending
            if len(index_mapping) == token_lora_tensor.numel():
                self._write_prefill_metadata(*_compute_prefill_meta_from_index_mapping(index_mapping, lora_index_to_id))
                return
        if token_lora_tensor.numel() == 0:
            self._write_prefill_metadata([], [], [], 0, 0, 0, True)
            return
        slots = token_lora_tensor.detach().cpu().tolist()
        self._write_prefill_metadata(*_compute_prefill_meta_from_slots(slots))

    def _activate_replay_prefill_metadata(
        self,
        replay_token_lora: torch.Tensor,
        total_rows: int,
        num_actual: int,
        uniform_actual_slot: int | None,
    ) -> None:
        """Align SGMV prefill metadata with the compacted replay sub-batch without redundant syncs."""
        if num_actual == 0 or total_rows == 0:
            self._write_prefill_metadata([], [], [], 0, 0, 0, True)
            return
        if uniform_actual_slot is not None and uniform_actual_slot >= 0:
            if total_rows == num_actual:
                self._write_prefill_metadata(
                    [0],
                    [total_rows],
                    [uniform_actual_slot],
                    1,
                    total_rows,
                    total_rows,
                    False,
                )
            else:
                pad_rows = total_rows - num_actual
                self._write_prefill_metadata(
                    [0, num_actual],
                    [num_actual, pad_rows],
                    [uniform_actual_slot, -1],
                    2,
                    max(num_actual, pad_rows),
                    total_rows,
                    False,
                )
            return
        self._update_prefill_metadata(replay_token_lora[:total_rows])

    def _populate_replay_lora_buffers(
        self,
        actual_rows: torch.Tensor,
        *,
        num_actual: int,
        total_rows: int,
        bound: int,
        all_slot0_src: bool,
        rows_in_bounds: bool,
        orig_token_lora: torch.Tensor,
        orig_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Fill fixed-address replay buffers with bounds checks and dirty-tail scrubbing."""
        needed_rows = max(total_rows, 1)
        replay_token_lora, replay_mask, replay_mask_bool, reused_shared = self._get_replay_lora_buffers(
            needed_rows, orig_token_lora, orig_mask
        )
        prev_watermark = getattr(self, "_replay_dirty_watermark", 0) if reused_shared else 0
        clear_end = min(replay_token_lora.shape[0], max(total_rows, prev_watermark))

        if all_slot0_src and num_actual > 0 and not self._is_capturing():
            if rows_in_bounds:
                replay_token_lora[:num_actual].fill_(0)
                if replay_mask is not None:
                    replay_mask[:num_actual].fill_(1)
                if replay_mask_bool is not None:
                    replay_mask_bool[:num_actual].fill_(True)
            else:
                idx = actual_rows.to(torch.long)
                valid = (idx >= 0) & (idx < bound)
                replay_token_lora[:num_actual].copy_(torch.where(valid, 0, -1))
                if replay_mask is not None:
                    valid_col = valid.unsqueeze(1)
                    replay_mask[:num_actual].copy_(valid_col.to(replay_mask.dtype))
                    if replay_mask_bool is not None:
                        replay_mask_bool[:num_actual].copy_(valid_col)
        elif num_actual > 0 and bound > 0:
            idx = actual_rows.to(torch.long)
            valid = (idx >= 0) & (idx < bound)
            safe_idx = idx.clamp(0, bound - 1)
            gathered_lora = orig_token_lora.index_select(0, safe_idx)
            replay_token_lora[:num_actual].copy_(torch.where(valid, gathered_lora, -1))
            if orig_mask is not None and replay_mask is not None:
                gathered_mask = orig_mask.index_select(0, safe_idx)
                valid_col = valid.unsqueeze(1)
                replay_mask[:num_actual].copy_(torch.where(valid_col, gathered_mask, 0))
                if replay_mask_bool is not None:
                    replay_mask_bool[:num_actual].copy_(valid_col & gathered_mask.bool())

        clear_start = num_actual if (num_actual > 0 and bound > 0) else 0
        if clear_end > clear_start:
            replay_token_lora[clear_start:clear_end].fill_(-1)
            if replay_mask is not None:
                replay_mask[clear_start:clear_end].zero_()
            if replay_mask_bool is not None:
                replay_mask_bool[clear_start:clear_end].fill_(False)
        if reused_shared:
            self._replay_dirty_watermark = clear_start
        return replay_token_lora, replay_mask, replay_mask_bool

    @contextmanager
    def compact_for_replay(
        self,
        rows: torch.Tensor,
        *,
        num_actual_rows: int,
        num_padded_rows: int | None = None,
        rows_in_bounds: bool = False,
    ):
        """Temporarily align fixed-address LoRA token mappings with a compacted replay sub-batch."""
        total_rows = int(num_padded_rows) if num_padded_rows is not None else int(rows.numel())
        num_actual = max(0, min(int(num_actual_rows), total_rows, int(rows.numel())))
        actual_rows = rows[:num_actual]
        if self.no_lora:
            orig_len = self.indices_len[0]
            self.indices_len[0] = total_rows
            try:
                yield
            finally:
                self.indices_len[0] = orig_len
            return

        self._token_lora_indices: torch.Tensor
        orig_token_lora: torch.Tensor = self._token_lora_indices
        orig_mask = self._single_lora_mask
        orig_mask_bool = getattr(self, "_single_lora_mask_bool", None)
        orig_len = self.indices_len[0]
        orig_all_active = getattr(self, "_single_lora_all_active_tokens", 0)
        orig_uniform_info = getattr(self, "_uniform_token_lora_info", None)
        orig_is_prefill = self.is_prefill
        orig_no_lora = self.no_lora
        orig_prefill_state = (
            (
                self._seq_start_locs,
                self._seq_lengths,
                self._lora_indices_per_batch,
                self.batch_size,
                self.max_length,
                self.token_nums,
                self.no_lora,
                getattr(self, "_prefill_meta_cache", None),
            )
            if orig_is_prefill
            else None
        )

        bound = int(orig_len) if orig_len is not None else int(orig_token_lora.shape[0])
        all_slot0_src = orig_len is not None and orig_all_active >= orig_len > 0
        orig_tok_ver = _tensor_version_token(orig_token_lora)
        cur_epoch = getattr(self, "_base_token_lora_epoch", 0)
        if (
            isinstance(orig_uniform_info, tuple)
            and len(orig_uniform_info) == 5
            and orig_uniform_info[1] == bound
            and orig_uniform_info[2] == cur_epoch
            and orig_uniform_info[3] == id(orig_token_lora)
            and orig_uniform_info[4] == orig_tok_ver
        ):
            uniform_src_slot: int | None = orig_uniform_info[0]
        elif all_slot0_src:
            uniform_src_slot = 0
        else:
            uniform_src_slot = None
        uniform_actual_slot = (
            uniform_src_slot
            if (
                uniform_src_slot is not None
                and uniform_src_slot >= 0
                and rows_in_bounds
                and num_actual > 0
                and bound > 0
            )
            else None
        )
        all_active_kept = all_slot0_src and rows_in_bounds and total_rows == num_actual > 0 and num_actual <= bound
        if all_active_kept and not self._is_capturing():
            replay_token_lora = orig_token_lora
            replay_mask = orig_mask
            replay_mask_bool = orig_mask_bool
        else:
            replay_token_lora, replay_mask, replay_mask_bool = self._populate_replay_lora_buffers(
                actual_rows,
                num_actual=num_actual,
                total_rows=total_rows,
                bound=bound,
                all_slot0_src=all_slot0_src,
                rows_in_bounds=rows_in_bounds,
                orig_token_lora=orig_token_lora,
                orig_mask=orig_mask,
            )

        try:
            self._token_lora_indices = replay_token_lora
            if orig_mask is not None:
                self._single_lora_mask = replay_mask
                self._single_lora_mask_bool = replay_mask_bool if orig_mask_bool is not None else None
            self.indices_len[0] = total_rows
            self._token_lora_indices_version = getattr(self, "_token_lora_indices_version", 0) + 1
            self._single_lora_all_active_tokens = num_actual if all_active_kept else 0
            self._uniform_token_lora_info = (
                (
                    uniform_actual_slot,
                    total_rows,
                    cur_epoch,
                    id(replay_token_lora),
                    _tensor_version_token(replay_token_lora),
                )
                if uniform_actual_slot is not None and total_rows == num_actual
                else None
            )
            if num_actual == 0:
                self.no_lora = True
            if orig_is_prefill:
                # Rebind SGMV buffers sized for up to total_rows consecutive runs so
                # sentinel/interleaved replay batches never overflow max_batches.
                (
                    self._seq_start_locs,
                    self._seq_lengths,
                    self._lora_indices_per_batch,
                ) = self._get_replay_prefill_buffers(max(total_rows, 1))
                self._activate_replay_prefill_metadata(replay_token_lora, total_rows, num_actual, uniform_actual_slot)
            yield
        finally:
            self._token_lora_indices = orig_token_lora
            self._single_lora_mask = orig_mask
            self._single_lora_mask_bool = orig_mask_bool
            self.indices_len[0] = orig_len
            self._single_lora_all_active_tokens = orig_all_active
            self._uniform_token_lora_info = orig_uniform_info
            self.no_lora = orig_no_lora
            self._token_lora_indices_version = getattr(self, "_token_lora_indices_version", 0) + 1
            if orig_prefill_state is not None:
                (
                    self._seq_start_locs,
                    self._seq_lengths,
                    self._lora_indices_per_batch,
                    self.batch_size,
                    self.max_length,
                    self.token_nums,
                    self.no_lora,
                    self._prefill_meta_cache,
                ) = orig_prefill_state

    def _build_decode_meta_cache_key(
        self,
        index_mapping: Sequence[int],
        prompt_mapping: Sequence[int],
        lora_index_to_id: Sequence[int | None],
        max_loras: int,
        vocab_size: int,
    ) -> tuple[object, ...] | None:
        """Build a mutation-safe cache key for steady-state decode metadata updates."""
        if len(index_mapping) > 256 or len(prompt_mapping) > 256:
            return None
        tok_buf = getattr(self, "_token_lora_indices", None)
        samp_buf = getattr(self, "_sampler_indices", None)
        samp_pad_buf = getattr(self, "_sampler_indices_padded", None)
        emb_buf = getattr(self, "_embeddings_indices", None)
        if not all(isinstance(b, torch.Tensor) for b in (tok_buf, samp_buf, samp_pad_buf, emb_buf)):
            return None
        assert isinstance(tok_buf, torch.Tensor)
        assert isinstance(samp_buf, torch.Tensor)
        assert isinstance(samp_pad_buf, torch.Tensor)
        assert isinstance(emb_buf, torch.Tensor)
        mask = self._single_lora_mask
        mask_bool = getattr(self, "_single_lora_mask_bool_buf", None)
        return (
            tuple(index_mapping),
            tuple(prompt_mapping),
            tuple(lora_index_to_id),
            int(max_loras),
            int(vocab_size),
            tuple(self.indices_len),
            getattr(self, "_base_token_lora_epoch", 0),
            id(tok_buf),
            _tensor_version_token(tok_buf),
            id(samp_buf),
            _tensor_version_token(samp_buf),
            id(samp_pad_buf),
            _tensor_version_token(samp_pad_buf),
            id(emb_buf),
            _tensor_version_token(emb_buf),
            id(mask) if mask is not None else 0,
            _tensor_version_token(mask) if isinstance(mask, torch.Tensor) else None,
            id(mask_bool) if mask_bool is not None else 0,
            _tensor_version_token(mask_bool) if isinstance(mask_bool, torch.Tensor) else None,
        )

    def update_metadata(
        self,
        mapping,
        lora_index_to_id,
        max_loras,
        vocab_size,
        **kwargs,
    ) -> None:
        index_mapping = getattr(mapping, "index_mapping", ())
        prompt_mapping = getattr(mapping, "prompt_mapping", ())
        is_prefill = bool(getattr(mapping, "is_prefill", False))
        capturing = self._is_capturing()
        can_cache_decode = (
            not is_prefill
            and not capturing
            and not kwargs
            and isinstance(index_mapping, (tuple, list))
            and isinstance(prompt_mapping, (tuple, list))
        )
        if can_cache_decode and not getattr(self, "is_prefill", False):
            cached = getattr(self, "_base_meta_cache", None)
            if cached is not None and cached == self._build_decode_meta_cache_key(
                index_mapping, prompt_mapping, lora_index_to_id, max_loras, vocab_size
            ):
                return
        self._base_meta_cache = None

        old_tokens, old_samples = self.indices_len[:2]
        self._pending_prefill_mapping = (index_mapping, lora_index_to_id) if is_prefill else None
        try:
            super().update_metadata(
                mapping,
                lora_index_to_id,
                max_loras,
                vocab_size,
                **kwargs,
            )
        finally:
            self._pending_prefill_mapping = None
        if self._use_triton_lora:
            # Upstream updates only the live prefixes. Invalidate retired sampler rows
            # before replaying a graph whose bucket includes padding.
            samples = self.indices_len[1]
            if old_samples and samples is not None and samples < old_samples:
                self._sampler_indices[samples:old_samples].fill_(-1)
        self._single_lora_all_active_tokens = 0
        self._uniform_token_lora_info = None
        self._base_token_lora_epoch = getattr(self, "_base_token_lora_epoch", 0) + 1
        self._token_lora_indices_version = getattr(self, "_token_lora_indices_version", 0) + 1
        indices_len = getattr(self, "indices_len", None)
        token_count = int(indices_len[0] or 0) if indices_len else 0
        prev_watermark = max(getattr(self, "_token_lora_dirty_watermark", 0), int(old_tokens or 0))
        mask_bool = getattr(self, "_single_lora_mask_bool_buf", None)
        tok_buf = getattr(self, "_token_lora_indices", None)
        if prev_watermark > token_count and tok_buf is not None:
            scrub_end = min(prev_watermark, tok_buf.shape[0])
            if scrub_end > token_count:
                tok_buf[token_count:scrub_end].fill_(-1)
                if self._single_lora_mask is not None:
                    self._single_lora_mask[token_count:scrub_end].zero_()
                if mask_bool is not None:
                    mask_bool[token_count:scrub_end].fill_(False)
        self._token_lora_dirty_watermark = token_count
        # PunicaWrapperBase computes this only for prefill. Decode must also
        # choose between the active-LoRA and base-only quantized MoE paths.
        # mapping.index_mapping holds request LoRA IDs (0 means base), not resolved slots.
        request_ids = {lora_id for lora_id in index_mapping if lora_id > 0}
        self.no_lora = not request_ids
        self.active_lora_slots = {slot for slot, lora_id in enumerate(lora_index_to_id) if lora_id in request_ids}
        uniform_slot: int | None = None
        if token_count > 0 and len(index_mapping) == token_count and len(request_ids) == 1:
            only_id = next(iter(request_ids))
            lora_id_to_index = {lora_id: idx for idx, lora_id in enumerate(lora_index_to_id) if lora_id is not None}
            candidate_slot = lora_id_to_index.get(only_id)
            if candidate_slot is not None and all(lora_id == only_id for lora_id in index_mapping):
                uniform_slot = candidate_slot
                if tok_buf is not None:
                    self._uniform_token_lora_info = (
                        candidate_slot,
                        token_count,
                        self._base_token_lora_epoch,
                        id(tok_buf),
                        _tensor_version_token(tok_buf),
                    )
        if self._single_lora_mask is not None:
            all_slot0 = uniform_slot == 0
            if all_slot0:
                self._single_lora_mask[:token_count].fill_(1)
                if mask_bool is not None:
                    mask_bool[:token_count].fill_(True)
                    self._single_lora_mask_bool = mask_bool
                self._single_lora_all_active_tokens = token_count
            elif token_count > 0:
                active_bool = self._token_lora_indices[:token_count].eq(0).unsqueeze(1)
                if mask_bool is not None:
                    mask_bool[:token_count].copy_(active_bool)
                    self._single_lora_mask_bool = mask_bool
                self._single_lora_mask[:token_count].copy_(active_bool)
        if can_cache_decode and not getattr(self, "is_prefill", False):
            self._base_meta_cache = self._build_decode_meta_cache_key(
                index_mapping, prompt_mapping, lora_index_to_id, max_loras, vocab_size
            )

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing()
        except Exception:
            return False

    def _use_sgmv(self) -> bool:
        if not self.is_prefill:
            return False
        if self._use_triton_lora:
            # Standalone TP projections and embeddings may be traced before
            # capture. A fixed segment count can miss new segments on replay.
            return not (torch.compiler.is_compiling() or _lora_is_capturing())
        # Torch SGMV uses repeat_interleave without output_size, which needs
        # synchronization to determine the output shape. During capture, use
        # Torch BGMV with the existing per-token indices. Eager still uses SGMV.
        return not (self._use_torch_ops and self._in_graph_mode())

    def _cast_for_shrink(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self._use_triton_lora or not weight.is_floating_point() or x.dtype == weight.dtype:
            return x
        return x.to(weight.dtype)

    def _expand_with_dtype_guard(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        run_expand: Callable[[torch.Tensor, torch.Tensor, int, bool], object],
        *,
        y_offset: int = 0,
        y_slice_size: int | None = None,
        add_inputs: bool = True,
        token_indices: torch.Tensor | None = None,
    ) -> None:
        """Invoke a LoRA expand kernel with strict weight-to-output dtype parity."""
        x_fp32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        if self._use_triton_lora or y.dtype == weight.dtype:
            run_expand(y, x_fp32, y_offset, add_inputs)
            return
        slice_size = y.size(1) if y_slice_size is None else y_slice_size
        op_dtype = weight.dtype if weight.dtype in (torch.half, torch.bfloat16) else torch.bfloat16
        delta = torch.zeros((y.size(0), slice_size), dtype=op_dtype, device=y.device)
        run_expand(delta, x_fp32, 0, True)
        target = y[:, y_offset : y_offset + slice_size]
        if add_inputs:
            target.add_(delta.to(y.dtype))
        else:
            indices = self._get_token_lora_indices(x) if token_indices is None else token_indices
            target.copy_(torch.where((indices >= 0).unsqueeze(-1), delta.to(y.dtype), target))

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """
        use_sgmv = self._use_sgmv()
        if use_sgmv and self.no_lora:
            return
        expand_fn: Callable = self._expand_slice_prefill if use_sgmv else self._expand_slice_decode
        run = lambda out, inp, off, add_in: expand_fn(out, inp, w_t_all, off, y_slice_size, add_in)
        self._expand_with_dtype_guard(
            y, x, w_t_all, run, y_offset=y_offset, y_slice_size=y_slice_size, add_inputs=add_inputs
        )

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = self._shrink_prefill if self._use_sgmv() else self._shrink_decode
        shrink_fun(y, self._cast_for_shrink(x, w_t_all), w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        # Embedding layer only need expand op
        use_sgmv = self._use_sgmv()
        if use_sgmv and self.no_lora:
            return
        expand_fn: Callable = self._expand_prefill if use_sgmv else self._expand_decode
        run = lambda out, inp, _off, add_in: expand_fn(out, inp, lora_b_stacked, add_in)
        self._expand_with_dtype_guard(y, x, lora_b_stacked, run, add_inputs=add_inputs)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        if self.no_lora:
            return

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is not None:
            self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
            self.add_expand(y, buffer, lora_b_stacked, output_slices, **kwargs)
            return

        lora_linear(
            self._wrapper_id,
            y,
            x,
            list(lora_a_stacked),
            list(lora_b_stacked),
            scale,
            list(output_slices),
            kwargs.get("packed_lora_a"),
            kwargs.get("packed_lora_b"),
            kwargs.get("add_inputs", True),
        )

    def _fused_bgmv_enabled(self, dtype: torch.dtype | None = None) -> bool:
        """Return whether the 1-launch fused AscendC BGMV kernel is bound and eligible."""
        if getattr(self, "_use_torch_ops", False):
            return False
        if dtype == torch.bfloat16 and not getattr(self, "_fused_bgmv_bf16_supported", True):
            return False
        fused_fn = getattr(self, "bgmv_fused_shrink_expand", None)
        if fused_fn is None:
            return False
        if fused_fn is _ascend_lora_ops.bgmv_fused_shrink_expand:
            default_shrink = getattr(self, "_default_bgmv_shrink", _ascend_lora_ops.bgmv_shrink)
            default_expand_slice = getattr(self, "_default_bgmv_expand_slice", _ascend_lora_ops.bgmv_expand_slice)
            return (
                self.bgmv_shrink is default_shrink
                and self.bgmv_expand_slice is default_expand_slice
                and _ascend_lora_ops.has_bgmv_fused_shrink_expand()
            )
        return True

    def _fused_bgmv_2slice_enabled(self, dtype: torch.dtype | None = None) -> bool:
        """Return whether the 1-launch 2-slice UB-resident AscendC BGMV kernel is bound and eligible."""
        if getattr(self, "_use_torch_ops", False):
            return False
        if dtype == torch.bfloat16 and not getattr(self, "_fused_bgmv_bf16_supported", True):
            return False
        fused_fn = getattr(self, "bgmv_fused_shrink_expand_2slice", None)
        if fused_fn is None:
            return False
        if fused_fn is _ascend_lora_ops.bgmv_fused_shrink_expand_2slice:
            default_shrink = getattr(self, "_default_bgmv_shrink", _ascend_lora_ops.bgmv_shrink)
            default_expand_slice = getattr(self, "_default_bgmv_expand_slice", _ascend_lora_ops.bgmv_expand_slice)
            return (
                self.bgmv_shrink is default_shrink
                and self.bgmv_expand_slice is default_expand_slice
                and _ascend_lora_ops.has_bgmv_fused_shrink_expand_2slice()
            )
        return True

    def _try_lora_linear_fused_bgmv(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        *,
        add_inputs: bool = True,
    ) -> bool:
        """Apply dense decode/small-M LoRA slices via 1-launch UB-resident fused BGMV."""
        if not add_inputs:
            return False
        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        if x2d.size(0) == 0:
            return True
        if x2d.size(0) > self._token_lora_indices.size(0):
            return False
        indices = self._get_token_lora_indices(x2d)
        if len(lora_a_stacked) == 2 and self._fused_bgmv_2slice_enabled(x.dtype):
            a0, a1 = lora_a_stacked[0], lora_a_stacked[1]
            b0, b1 = lora_b_stacked[0], lora_b_stacked[1]
            s0, s1 = output_slices[0], output_slices[1]
            if _ascend_lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
                x2d, a0, a1, b0, b1, indices, indices, y2d, None, 0, s0, s1, add_inputs=True
            ):
                fused_2s = self.bgmv_fused_shrink_expand_2slice
                assert fused_2s is not None
                fused_2s(x2d, a0, a1, b0, b1, indices, indices, y2d, None, scale, 0, s0, s1, True)
                return True
        if not self._fused_bgmv_enabled(x.dtype):
            return False
        cur_offset = 0
        for a, b, out_size in zip(lora_a_stacked, lora_b_stacked, output_slices, strict=True):
            if not _ascend_lora_ops.can_use_bgmv_fused_shrink_expand(
                x2d, a, b, indices, indices, y2d, None, cur_offset, out_size, add_inputs=True
            ):
                return False
            cur_offset += out_size
        fused_fn = self.bgmv_fused_shrink_expand
        assert fused_fn is not None
        cur_offset = 0
        for a, b, out_size in zip(lora_a_stacked, lora_b_stacked, output_slices, strict=True):
            fused_fn(x2d, a, b, indices, indices, y2d, None, scale, cur_offset, out_size, True)
            cur_offset += out_size
        return True

    def _lora_linear_kernel(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        add_inputs: bool = True,
    ) -> None:
        if not self.is_prefill and self._try_lora_linear_fused_bgmv(
            y, x, lora_a_stacked, lora_b_stacked, scale, output_slices, add_inputs=add_inputs
        ):
            return
        lora_a = tuple(lora_a_stacked)
        lora_b = tuple(lora_b_stacked)
        slices = tuple(output_slices)

        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            return triton_ops.lora_linear(self, x, y, lora_a, lora_b, slices, scale, add_inputs)

        r = lora_b[0].size(-1)
        buffer = self._get_shrink_buffer(len(slices), x.size(0), r, x.device)
        self.add_shrink(buffer, x, lora_a, scale)
        self.add_expand(y, buffer, lora_b, slices, add_inputs=add_inputs)

    def get_lora_delta_buffer(
        self,
        num_tokens: int,
        output_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return zeroed scratch for serial projection calls on this wrapper.

        The caller must consume the delta before the next request on the same
        stream. DSA disables compressor stream overlap for LoRA. Sharing by
        output width avoids retaining a full token buffer for every layer;
        reserving the token capacity keeps storage stable across graph sizes.
        """
        key = (output_size, dtype, device)
        buffer = self._lora_delta_buffers.get(key)
        if buffer is None or buffer.shape[0] < num_tokens:
            buffer = torch.empty(
                (max(num_tokens, self._max_num_batched_tokens), output_size),
                dtype=dtype,
                device=device,
            )
            self._lora_delta_buffers[key] = buffer
        return buffer[:num_tokens].zero_()

    def _get_shrink_buffer(
        self,
        n_slices: int,
        num_tokens: int,
        rank: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        key = (n_slices, rank)
        capturing = self._is_capturing()
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = set()
            self._graph_pinned_buffers = pinned
        buf = self._lora_shrink_buffers.get(key)
        if buf is not None and buf.shape[1] >= num_tokens:
            if capturing:
                pinned.add(id(buf))
            if self._use_triton_lora:
                return buf[:, :num_tokens].unbind(0)
            return tuple(buf[i][:num_tokens] for i in range(n_slices))
        if capturing:
            tmp = torch.zeros((n_slices, num_tokens, rank), dtype=torch.float32, device=device)
            if self._use_triton_lora:
                return tmp.unbind(0)
            return tuple(tmp[i] for i in range(n_slices))
        alloc_rows = max(num_tokens, self._max_num_batched_tokens)
        new_buf = torch.zeros(
            (n_slices, alloc_rows, rank),
            dtype=torch.float32,
            device=device,
        )
        if buf is None or id(buf) not in pinned:
            self._lora_shrink_buffers[key] = new_buf
        if self._use_triton_lora:
            return new_buf[:, :num_tokens].unbind(0)
        return tuple(new_buf[i][:num_tokens] for i in range(n_slices))

    def _lora_linear_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        packed_lora_a: torch.Tensor | None,
        packed_lora_b: torch.Tensor | None,
        add_inputs: bool,
    ) -> None:
        x = x.view(-1, x.shape[-1])
        y = y.view(-1, y.shape[-1])
        num_tokens = x.size(0)
        if num_tokens == 0:
            return
        all_active = not self._is_capturing() and getattr(self, "_single_lora_all_active_tokens", 0) >= num_tokens
        if all_active:
            x_masked = x
        else:
            assert self._single_lora_mask is not None
            mask_bool = getattr(self, "_single_lora_mask_bool", None)
            active_mask = (
                mask_bool[:num_tokens]
                if mask_bool is not None and mask_bool.shape[0] >= num_tokens
                else self._single_lora_mask[:num_tokens].bool()
            )
            # Zero inactive rows once before any cross-dtype cast or matmul so
            # overflowing base rows never form inf * 0 = NaN and every downstream
            # slice sees exact zero rows without repeating [M, N] torch.where.
            x_masked = torch.where(active_mask, x, x.new_zeros(()))

        if len(lora_b_stacked) == 1:
            a_mat = lora_a_stacked[0][0, 0]
            if packed_lora_b is not None and packed_lora_b.shape[-1] == output_slices[0]:
                b_mat = packed_lora_b[0, 0]
            else:
                b_mat = lora_b_stacked[0][0, 0, : output_slices[0]].transpose(0, 1)
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(y, x_in, a_mat, b_mat, scale, add_inputs, shrink_buf)
            return

        if packed_lora_a is not None and packed_lora_b is not None:
            a_mat = packed_lora_a[0, 0]
            b_mat = packed_lora_b[0, 0]
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(y, x_in, a_mat, b_mat, scale, add_inputs, shrink_buf)
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            a_mat = lora_a_stacked[slice_idx][0, 0]
            b_mat = lora_b_stacked[slice_idx][0, 0, :out_size].transpose(0, 1)
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(
                y[:, offset : offset + out_size], x_in, a_mat, b_mat, scale, add_inputs, shrink_buf
            )
            offset += out_size

    def _build_moe_lora_indices(
        self,
        lora_mapping: torch.Tensor,
        expert_idx: torch.Tensor,
        adapter_enabled: torch.Tensor,
        num_experts: int,
        *,
        has_shared_factor: bool,
        need_expand_2x: bool,
        expand_2x_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Build per-row combined, shared, and optional 2x interleaved expand indices."""
        num_rows = lora_mapping.numel()
        num_slots = adapter_enabled.numel()
        if HAS_TRITON and lora_mapping.device.type == "npu":
            import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

            slots_needed = 1 + int(has_shared_factor) + (2 if need_expand_2x else 0)
            meta_buf = self._get_moe_lora_meta_buffer(num_rows * slots_needed, lora_mapping.device)
            per_expert_idx = meta_buf[:num_rows]
            cursor = num_rows
            if has_shared_factor:
                shared_idx = meta_buf[cursor : cursor + num_rows]
                cursor += num_rows
            else:
                shared_idx = per_expert_idx
            if need_expand_2x:
                expand_2x_idx: torch.Tensor | None = meta_buf[cursor : cursor + 2 * num_rows]
                expand_2x_arg = expand_2x_idx
            else:
                expand_2x_idx = None
                expand_2x_arg = per_expert_idx
            torch.ops.vllm.build_moe_lora_indices_inplace(
                lora_mapping,
                expert_idx,
                adapter_enabled,
                per_expert_idx,
                shared_idx,
                expand_2x_arg,
                num_experts,
                has_shared_factor,
                need_expand_2x,
                expand_2x_shared,
            )
            return per_expert_idx, shared_idx, expand_2x_idx

        valid_expert = (expert_idx >= 0) & (expert_idx < num_experts)
        inactive = torch.full_like(lora_mapping, -1)
        if num_slots == 1:
            enabled = (lora_mapping == 0) & valid_expert & adapter_enabled[0].bool()
            per_expert_idx = torch.where(enabled, expert_idx, inactive).contiguous()
            shared_idx = (
                torch.where(enabled, torch.zeros_like(lora_mapping), inactive).contiguous()
                if has_shared_factor
                else per_expert_idx
            )
        else:
            lora_idx_safe = lora_mapping.clamp(min=0, max=num_slots - 1)
            valid_slot = (lora_mapping >= 0) & (lora_mapping < num_slots)
            enabled = valid_slot & valid_expert & adapter_enabled[lora_idx_safe].bool()
            per_expert_idx = torch.where(enabled, lora_idx_safe * num_experts + expert_idx, inactive).contiguous()
            shared_idx = (
                torch.where(enabled, lora_idx_safe, inactive).contiguous() if has_shared_factor else per_expert_idx
            )
        expand_2x_idx = None
        if need_expand_2x:
            expand_2x_idx = _interleave_expand_indices_2x(shared_idx if expand_2x_shared else per_expert_idx)
        return per_expert_idx, shared_idx, expand_2x_idx

    def _try_fused_moe_2slice_w13_bgmv(
        self,
        y2d: torch.Tensor,
        x2d: torch.Tensor,
        lora_a_packed: torch.Tensor,
        lora_b_packed: torch.Tensor,
        shrink_idx: torch.Tensor,
        expand_idx: torch.Tensor,
        topk_weights: torch.Tensor | None,
        mul_routed_weight: bool,
    ) -> bool:
        """Fuse 2-slice MoE w13 into 1-launch UB-resident AscendC BGMV without expand_2x indices."""
        if not self._fused_bgmv_2slice_enabled(y2d.dtype):
            return False
        routed_w: torch.Tensor | None = None
        if mul_routed_weight and topk_weights is not None:
            rw = topk_weights.reshape(-1)
            if rw.dtype != torch.float32 or not rw.is_contiguous():
                return False
            routed_w = rw
        rank = lora_a_packed.shape[-2]
        out_size = lora_b_packed.shape[-2]
        a_p = lora_a_packed.view(-1, 2, rank, lora_a_packed.shape[-1])
        b_p = lora_b_packed.view(-1, 2, out_size, lora_b_packed.shape[-1])
        a0, a1 = a_p[:, 0], a_p[:, 1]
        b0, b1 = b_p[:, 0], b_p[:, 1]
        x_in = self._cast_for_shrink(x2d, lora_a_packed)
        if not _ascend_lora_ops.can_use_bgmv_fused_shrink_expand_2slice(
            x_in, a0, a1, b0, b1, shrink_idx, expand_idx, y2d, routed_w, 0, out_size, out_size, add_inputs=True
        ):
            return False
        fused_2s = self.bgmv_fused_shrink_expand_2slice
        assert fused_2s is not None
        fused_2s(x_in, a0, a1, b0, b1, shrink_idx, expand_idx, y2d, routed_w, 1.0, 0, out_size, out_size, True)
        return True

    def _apply_fused_moe_2slice_w13(
        self,
        y2d: torch.Tensor,
        x2d: torch.Tensor,
        lora_a_packed: torch.Tensor,
        lora_b_packed: torch.Tensor,
        shrink_idx: torch.Tensor,
        expand_idx_2x: torch.Tensor,
        topk_weights: torch.Tensor | None,
        mul_routed_weight: bool,
    ) -> None:
        """Fuse 2-slice gated MoE w13 into 1 bgmv_shrink + 1 zero-copy interleaved bgmv_expand."""
        num_rows = x2d.shape[0]
        rank = lora_a_packed.shape[-2]
        out_size = lora_b_packed.shape[-2]
        a_flat = lora_a_packed.view(-1, 2 * rank, lora_a_packed.shape[-1])
        b_flat = lora_b_packed.view(-1, out_size, lora_b_packed.shape[-1])

        shrink_packed = self._get_moe_lora_shrink_buffer(num_rows, 2 * rank, x2d.device)
        x_in = self._cast_for_shrink(x2d, a_flat)
        self.bgmv_shrink(x_in, a_flat, shrink_packed, shrink_idx, 1.0)

        if mul_routed_weight and topk_weights is not None:
            shrink_packed.mul_(topk_weights.view(-1, 1))
        delta = shrink_packed
        y_interleaved = y2d.view(2 * num_rows, out_size)
        delta_interleaved = delta.view(2 * num_rows, rank)
        self._expand_with_dtype_guard(
            y_interleaved,
            delta_interleaved,
            b_flat,
            lambda out, inp, slice_off, add_in: self.bgmv_expand_slice(
                inp,
                b_flat,
                out,
                expand_idx_2x,
                slice_off,
                out_size,
                add_inputs=add_in,
            ),
            y_offset=0,
            y_slice_size=out_size,
            add_inputs=True,
            token_indices=expand_idx_2x,
        )

    def _resolve_moe_lora_indices(
        self,
        num_rows: int,
        token_lora_mapping: torch.Tensor,
        expert_ids: torch.Tensor,
        adapter_enabled: torch.Tensor,
        num_experts: int,
        *,
        has_shared_factor: bool,
        use_fused_2slice: bool,
        expand_2x_shared: bool,
        precomputed_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Reuse valid precomputed MoE indices or build them via fused Triton / PyTorch."""
        if precomputed_indices is not None and precomputed_indices[3] == num_experts:
            cand_per_expert, cand_shared, cand_2x, _ = precomputed_indices
            if cand_per_expert.numel() == num_rows and (not has_shared_factor or cand_shared is not None):
                shared_idx = cand_shared if has_shared_factor else cand_per_expert
                assert shared_idx is not None
                expand_2x_idx = None
                if use_fused_2slice:
                    if cand_2x is not None and cand_2x.numel() == 2 * num_rows:
                        expand_2x_idx = cand_2x
                    else:
                        expand_2x_idx = _interleave_expand_indices_2x(
                            shared_idx if expand_2x_shared else cand_per_expert
                        )
                return cand_per_expert, shared_idx, expand_2x_idx
        return self._build_moe_lora_indices(
            token_lora_mapping.view(-1).to(torch.long),
            expert_ids.view(-1).to(torch.long),
            adapter_enabled,
            num_experts,
            has_shared_factor=has_shared_factor,
            need_expand_2x=use_fused_2slice,
            expand_2x_shared=expand_2x_shared,
        )

    def _apply_unfused_moe_slices(
        self,
        y2d: torch.Tensor,
        x2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        per_expert_idx: torch.Tensor,
        shared_idx: torch.Tensor,
        *,
        offset: int,
        topk_weights: torch.Tensor | None,
        mul_routed_weight: bool,
        lora_a_flat: tuple[torch.Tensor, ...] | None = None,
        lora_b_flat: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        rank = lora_a_stacked[0].shape[-2]
        shrink_out: torch.Tensor | None = None
        fused_enabled = self._fused_bgmv_enabled(y2d.dtype)
        routed_w: torch.Tensor | None = None
        routed_w_ready = True
        if mul_routed_weight and topk_weights is not None:
            rw = topk_weights.reshape(-1)
            if rw.dtype == torch.float32 and rw.is_contiguous():
                routed_w = rw
            else:
                routed_w_ready = False
        cur_offset = offset
        for slice_idx, (a, b) in enumerate(zip(lora_a_stacked, lora_b_stacked, strict=True)):
            out_size = b.shape[-2]
            if lora_a_flat is not None and slice_idx < len(lora_a_flat):
                a_flat = lora_a_flat[slice_idx]
            else:
                a_flat = a.reshape(-1, a.shape[-2], a.shape[-1])
                if not a_flat.is_contiguous():
                    a_flat = a_flat.contiguous()
            if lora_b_flat is not None and slice_idx < len(lora_b_flat):
                b_flat = lora_b_flat[slice_idx]
            else:
                b_flat = b.reshape(-1, out_size, b.shape[-1])
                if not b_flat.is_contiguous():
                    b_flat = b_flat.contiguous()
            shrink_idx = shared_idx if a.shape[1] == 1 else per_expert_idx
            expand_idx = shared_idx if b.shape[1] == 1 else per_expert_idx

            x_in = self._cast_for_shrink(x2d, a_flat)
            if (
                fused_enabled
                and routed_w_ready
                and _ascend_lora_ops.can_use_bgmv_fused_shrink_expand(
                    x_in,
                    a_flat,
                    b_flat,
                    shrink_idx,
                    expand_idx,
                    y2d,
                    routed_w,
                    cur_offset,
                    out_size,
                    add_inputs=True,
                )
            ):
                fused_fn = self.bgmv_fused_shrink_expand
                assert fused_fn is not None
                fused_fn(x_in, a_flat, b_flat, shrink_idx, expand_idx, y2d, routed_w, 1.0, cur_offset, out_size, True)
                cur_offset += out_size
                continue

            if shrink_out is None:
                shrink_out = self._get_moe_lora_shrink_buffer(x2d.shape[0], rank, x2d.device)
            self.bgmv_shrink(x_in, a_flat, shrink_out, shrink_idx, 1.0)
            if mul_routed_weight and topk_weights is not None:
                shrink_out.mul_(topk_weights.view(-1, 1))
            delta = shrink_out

            if (self._use_triton_lora or y2d.dtype == b_flat.dtype) and delta.dtype == torch.float32:
                self.bgmv_expand_slice(delta, b_flat, y2d, expand_idx, cur_offset, out_size, add_inputs=True)
            else:

                def _run_expand_slice(
                    out: torch.Tensor,
                    inp: torch.Tensor,
                    slice_off: int,
                    add_in: bool,
                    *,
                    b_w: torch.Tensor = b_flat,
                    e_idx: torch.Tensor = expand_idx,
                    slice_len: int = out_size,
                ) -> None:
                    self.bgmv_expand_slice(inp, b_w, out, e_idx, slice_off, slice_len, add_inputs=add_in)

                self._expand_with_dtype_guard(
                    y2d,
                    delta,
                    b_flat,
                    _run_expand_slice,
                    y_offset=cur_offset,
                    y_slice_size=out_size,
                    add_inputs=True,
                    token_indices=expand_idx,
                )
            cur_offset += out_size

    def add_lora_fused_moe(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        *,
        topk_weights: torch.Tensor | None = None,
        sorted_token_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor | None = None,
        max_lora_rank: int = 0,
        top_k_num: int = 1,
        shrink_config=None,
        expand_config=None,
        adapter_enabled: torch.Tensor,
        mul_routed_weight: bool = False,
        fully_sharded: bool = False,
        offset: int = 0,
        token_lora_mapping: torch.Tensor | None = None,
        lora_a_packed: torch.Tensor | None = None,
        lora_b_packed: torch.Tensor | None = None,
        lora_a_flat: tuple[torch.Tensor, ...] | None = None,
        lora_b_flat: tuple[torch.Tensor, ...] | None = None,
        precomputed_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None:
        """Apply Ascend MoE LoRA with fixed-address workspaces and fused 2-slice w13 BGMV."""
        del sorted_token_ids, num_tokens_post_padded, max_lora_rank
        del shrink_config, expand_config
        if fully_sharded:
            raise NotImplementedError("Ascend fused MoE LoRA does not support fully_sharded_loras with tp_size > 1.")
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if not lora_a_stacked or not lora_b_stacked:
            return None
        assert len(lora_a_stacked) == len(lora_b_stacked)
        if token_lora_mapping is None:
            if self.no_lora and not self._is_capturing():
                return None
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        num_rows = x2d.shape[0]
        if num_rows == 0 or adapter_enabled.numel() == 0:
            return None
        num_experts = max(max(a.shape[1], b.shape[1]) for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True))
        for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True):
            assert a.shape[1] in (1, num_experts) and b.shape[1] in (1, num_experts), (
                f"Unexpected MoE LoRA expert dimension: a.shape[1]={a.shape[1]}, "
                f"b.shape[1]={b.shape[1]}, num_experts={num_experts}."
            )

        has_shared_factor = num_experts > 1 and any(
            a.shape[1] == 1 or b.shape[1] == 1 for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True)
        )
        rank = lora_a_stacked[0].shape[-2]
        out_size_0 = lora_b_stacked[0].shape[-2]
        use_fused_2slice = (
            len(lora_a_stacked) == 2
            and lora_a_packed is not None
            and lora_b_packed is not None
            and offset == 0
            and y2d.is_contiguous()
            and y2d.shape[1] == 2 * out_size_0
            and lora_a_stacked[0].shape == lora_a_stacked[1].shape
            and lora_b_stacked[0].shape == lora_b_stacked[1].shape
            and x2d.shape[1] > 2 * rank
            and rank <= _MAX_FUSED_MOE_SLICE_RANK
            and y2d.dtype == lora_b_packed.dtype
        )
        try_single_launch_w13 = (
            use_fused_2slice
            and self._fused_bgmv_2slice_enabled(y2d.dtype)
            and rank in _ascend_lora_ops._BGMV_FUSED_SUPPORTED_RANKS
            and (x2d.shape[1] & 15) == 0
            and (out_size_0 & 15) == 0
            and y2d.dtype in (torch.bfloat16, torch.float16)
            and (
                not mul_routed_weight
                or topk_weights is None
                or (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            )
        )
        per_expert_idx, shared_idx, expand_2x_idx = self._resolve_moe_lora_indices(
            num_rows,
            token_lora_mapping,
            expert_ids,
            adapter_enabled,
            num_experts,
            has_shared_factor=has_shared_factor,
            use_fused_2slice=use_fused_2slice and not try_single_launch_w13,
            expand_2x_shared=use_fused_2slice and lora_b_stacked[0].shape[1] == 1,
            precomputed_indices=precomputed_indices,
        )
        if use_fused_2slice:
            assert lora_a_packed is not None and lora_b_packed is not None
            shrink_idx = shared_idx if lora_a_stacked[0].shape[1] == 1 else per_expert_idx
            expand_idx = shared_idx if lora_b_stacked[0].shape[1] == 1 else per_expert_idx
            if not (
                try_single_launch_w13
                and self._try_fused_moe_2slice_w13_bgmv(
                    y2d, x2d, lora_a_packed, lora_b_packed, shrink_idx, expand_idx, topk_weights, mul_routed_weight
                )
            ):
                if expand_2x_idx is None:
                    expand_2x_idx = _interleave_expand_indices_2x(expand_idx)
                self._apply_fused_moe_2slice_w13(
                    y2d, x2d, lora_a_packed, lora_b_packed, shrink_idx, expand_2x_idx, topk_weights, mul_routed_weight
                )
        else:
            self._apply_unfused_moe_slices(
                y2d,
                x2d,
                lora_a_stacked,
                lora_b_stacked,
                per_expert_idx,
                shared_idx,
                offset=offset,
                topk_weights=topk_weights,
                mul_routed_weight=mul_routed_weight,
                lora_a_flat=lora_a_flat,
                lora_b_flat=lora_b_flat,
            )
        return (per_expert_idx, shared_idx if has_shared_factor else None, expand_2x_idx, num_experts)

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        if self.no_lora and not self._is_capturing():
            return
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        if not self._use_triton_lora and y.size(1) < r:
            # Ascend bgmv_expand requires hidden_out >= hidden_in (LoRA rank).
            # The sequence-classification LoRA head (#53555) can have
            # num_labels < rank, so use the matmul fallback.
            self._add_lora_logits_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, indices)
            y = y.view_as(y_org)
            return

        if buffer is None:
            buffer = self._get_moe_lora_shrink_buffer(x.size(0), r, x.device)

        if self._use_triton_lora and not torch.compiler.is_compiling() and get_mrv2_in_profile_run() and x.size(0) > 1:
            from vllm_ascend.lora.triton_ops import warmup_logits

            warmup_logits(x, lora_a_stacked, buffer, lora_b_stacked, y, scale)
        self.bgmv_shrink(self._cast_for_shrink(x, lora_a_stacked), lora_a_stacked, buffer, indices, scale)
        run = lambda out, inp, _off, add_in: self.bgmv_expand(inp, lora_b_stacked, out, indices, add_inputs=add_in)
        self._expand_with_dtype_guard(y, buffer, lora_b_stacked, run, token_indices=indices)

        y = y.view_as(y_org)

    def _add_lora_logits_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        indices: torch.Tensor,
    ) -> None:
        """Per-adapter matmul fallback for add_lora_logits (see call site)."""
        active = indices >= 0
        idx = indices.clamp(min=0)
        lora_a = lora_a_stacked[idx]
        lora_b = lora_b_stacked[idx]
        if lora_a.ndim == 4:
            lora_a = lora_a[:, 0]
        if lora_b.ndim == 4:
            lora_b = lora_b[:, 0]

        delta = torch.bmm(x.to(torch.float32).unsqueeze(1), lora_a.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta = torch.bmm(delta.unsqueeze(1), lora_b.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta.mul_(scale)
        delta.masked_fill_(~active.unsqueeze(1), 0)
        y.add_(delta.to(y.dtype))

    def apply_lora_full_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight_stacked: torch.Tensor,
        bias_stacked: torch.Tensor,
        module_enabled: torch.Tensor,
    ) -> None:
        """Apply request-routed full linear weights to selected rows.

        Mirrors vLLM's CPU implementation (the stacked weight carries the full
        linear weight, so rank == out_features). The Ascend BGMV shrink kernel
        is intentionally avoided here: it requires half/bf16 inputs and
        ``hidden_in > hidden_out``, neither of which holds for a classification
        head, and it writes in the input dtype rather than fp32.
        """
        indices = self.sampler_indices
        selected = weight_stacked[indices.clamp_min(0)]
        if selected.dim() == 4:
            selected = selected.squeeze(1)
        adapter_y = torch.einsum("bi,boi->bo", x.to(torch.float32), selected.to(torch.float32))
        result = self._select_full_linear_output(y, adapter_y, bias_stacked, module_enabled)
        y.copy_(result)
