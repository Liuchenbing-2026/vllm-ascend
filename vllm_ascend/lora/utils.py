from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import GateLinear, MoERunner
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.deepseek_v41 import configure_deepseek_v41_lora_model
from vllm_ascend.lora.dsa import (
    FLASHMLA_FUSED_WO_LORA_UNSUPPORTED_REASON,
    rebind_dsa_projection_layers,
    tag_dsa_lora_constraints,
)
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    assert_moe_lora_dp1_supported,
    get_uneven_ep_moe_lora_reason,
)
from vllm_ascend.utils import oproj_tp_enable


def _safe_oproj_tp_enable() -> bool:
    """Return whether fine-grained o_proj TP is enabled, defaulting False if uninitialized."""
    try:
        return bool(oproj_tp_enable())
    except RuntimeError:
        return False


def _get_unsupported_lora_module_reason(
    source_layer: nn.Module,
    lora_config: LoRAConfig | None,
) -> str | None:
    """Return an explicit error reason when a linear projection must stay unwrapped."""
    explicit_reason = getattr(source_layer, "_ascend_lora_unsupported_reason", None)
    if explicit_reason:
        return str(explicit_reason)
    if getattr(source_layer, "_flashmla_fused_wo", False):
        return FLASHMLA_FUSED_WO_LORA_UNSUPPORTED_REASON

    n_local_groups = getattr(source_layer, "_ascend_dsa_n_local_groups", None)
    if n_local_groups is not None:
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            return (
                "LoRA on wo_a does not support --fully-sharded-loras. "
                "Disable --fully-sharded-loras or drop wo_a from the adapter."
            )
        otp_enabled = _safe_oproj_tp_enable()
        if otp_enabled or n_local_groups != 1:
            return (
                "LoRA on wo_a requires a single local o_proj group per rank "
                f"(got n_local_groups={n_local_groups}, fine-grained o_proj TP={otp_enabled}). "
                "Use TP equal to o_groups, or drop wo_a from the adapter."
            )
    if getattr(source_layer, "_ascend_dsa_wo_b", False) and _safe_oproj_tp_enable():
        return (
            "LoRA on wo_b does not support fine-grained o_proj TP. "
            "Disable fine-grained o_proj TP or drop wo_b from the adapter."
        )

    moe_cls = maybe_get_oot_by_class(MoERunner)
    moe_types = (MoERunner,) if moe_cls is MoERunner else (MoERunner, moe_cls)
    if isinstance(source_layer, moe_types):
        moe_config = getattr(source_layer, "moe_config", None)
        uneven_ep_reason = get_uneven_ep_moe_lora_reason(moe_config)
        if uneven_ep_reason is not None:
            return uneven_ep_reason
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            moe_parallel = getattr(moe_config, "moe_parallel_config", None)
            use_ep = bool(getattr(moe_config, "use_ep", getattr(moe_parallel, "use_ep", False)))
            moe_tp_size = getattr(moe_parallel, "tp_size", getattr(moe_config, "tp_size", 1))
            if not use_ep and moe_tp_size > 1:
                return (
                    "Ascend routed-expert MoE LoRA does not support --fully-sharded-loras "
                    f"with MoE tensor parallelism (tp_size={moe_tp_size}). "
                    "Disable --fully-sharded-loras or drop routed-expert weights from the adapter."
                )
    return None


def _apply_packed_lora(layer, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    original_shape = output.shape if output.ndim == 3 else None
    if original_shape is not None and x.ndim == 3:
        x, output = x.flatten(0, 1), output.flatten(0, 1)
    lora_output = layer.punica_wrapper.add_lora_linear(
        output,
        x,
        layer.lora_a_stacked,
        layer.lora_b_stacked,
        1.0,
        layer.output_slices,
        packed_lora_a=getattr(layer, "lora_a_packed", None),
        packed_lora_b=layer.lora_b_packed,
    )
    if not current_platform.can_update_inplace():
        output = lora_output
    return output.reshape(original_shape) if original_shape is not None else output


class _PackedLoRAAWeightsMixin(MergedColumnParallelLinearWithLoRA):
    _ascend_unsupported_lora_guarded = True

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._lora_slots: set[int] = set()
        rank = self.lora_a_stacked[0].size(2)
        self.lora_a_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            self.input_size,
            dtype=lora_config.lora_dtype,
            device=self.device,
        )
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            sum(self.output_slices),
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_a_packed[index].zero_()
        self.lora_b_packed[index].zero_()
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is not None:
            lora_slots.discard(index)

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        rank = self.lora_a_stacked[0].size(2)
        for slice_index, slice_weight in enumerate(self.lora_a_stacked):
            packed_slice = self.lora_a_packed[index, 0].narrow(0, slice_index * rank, rank)
            packed_slice.copy_(slice_weight[index, 0], non_blocking=True)
        packed_b = self.lora_b_packed[index, 0].zero_()
        offset = 0
        for slice_index, slice_weight in enumerate(self.lora_b_stacked):
            out_size = self.output_slices[slice_index]
            block = packed_b.narrow(0, slice_index * rank, rank).narrow(1, offset, out_size)
            block.copy_(
                slice_weight[index, 0, :out_size].transpose(0, 1),
                non_blocking=True,
            )
            offset += out_size
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is None:
            self._lora_slots = {index}
        else:
            lora_slots.add(index)

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class AscendMergedColumnParallelLinearWithLoRA(_PackedLoRAAWeightsMixin):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        return (
            lora_config.max_loras == 1
            and type(source_layer) is maybe_get_oot_by_class(MergedColumnParallelLinear)
            and len(packed_modules_list) == 2
        )


class AscendMergedQKVParallelLinearWithLoRA(_PackedLoRAAWeightsMixin, MergedQKVParallelLinearWithLoRA):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        return (
            lora_config.max_loras == 1
            and type(source_layer) is AscendQKVParallelLinear
            and len(packed_modules_list) == 3
        )


class _TransposedLoRABMixin(BaseLinearLayerWithLoRA):
    """Keep a contiguous [rank, output] B copy for the Triton expand kernel."""

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        self._lora_slots: set[int] = set()
        rank = self.lora_a_stacked[0].size(2)
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            rank,
            self.output_slices[0],
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_b_packed[index].zero_()
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is not None:
            lora_slots.discard(index)

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        self.lora_b_packed[index, 0].copy_(
            self.lora_b_stacked[0][index, 0].transpose(0, 1),
            non_blocking=True,
        )
        lora_slots = getattr(self, "_lora_slots", None)
        if lora_slots is None:
            self._lora_slots = {index}
        else:
            lora_slots.add(index)

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class _SingleLinearLoRAWrapper(_TransposedLoRABMixin):
    _ascend_unsupported_lora_guarded = True
    base_layer_cls: type[nn.Module]
    extra_base_layer_classes: tuple[type[nn.Module], ...] = ()

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        allowed_types = tuple(
            maybe_get_oot_by_class(base_cls) for base_cls in (cls.base_layer_cls, *cls.extra_base_layer_classes)
        )
        return lora_config.max_loras == 1 and type(source_layer) in allowed_types


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear
    extra_base_layer_classes = (GateLinear,)


class AscendGateLinearWithLoRA(ReplicatedLinearWithLoRA):
    """Wrap AscendGateLinear for multi-slot or fully-sharded LoRA configs.

    AscendGateLinear subclasses upstream GateLinear rather than
    AscendReplicatedLinear, so upstream ReplicatedLinearWithLoRA's
    isinstance(..., AscendReplicatedLinear) check misses it.
    """

    _ascend_unsupported_lora_guarded = True

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        gate_cls = maybe_get_oot_by_class(GateLinear)
        gate_types = (GateLinear,) if gate_cls is GateLinear else (GateLinear, gate_cls)
        return isinstance(source_layer, gate_types)


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    names = {name}
    get_text_names = getattr(adapter_manager, "_get_text_lora_names", None)
    if callable(get_text_names):
        names.update(get_text_names(name))
    # Upstream expands only the first language-model prefix.
    get_mm_mapping = getattr(model, "get_mm_mapping", None)
    if callable(get_mm_mapping):
        for mm_prefix in getattr(get_mm_mapping(), "language_model", ()) or ():
            prefix = f"{mm_prefix.rstrip('.')}." if mm_prefix else ""
            if prefix and name.startswith(prefix):
                names.add(name.removeprefix(prefix))
    return names | {key.removeprefix("model.") for key in names}


def _collect_skipped_dp_moe_prefixes(adapter_manager) -> tuple[int, tuple[str, ...]]:
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return 1, ()
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    moe_cls = maybe_get_oot_by_class(MoERunner)
    moe_types = (MoERunner,) if moe_cls is MoERunner else (MoERunner, moe_cls)

    max_dp_size = 1
    prefixes: set[str] = set()
    for name, module in model.named_modules():
        if not name or not isinstance(module, moe_types) or name in wrapped_modules:
            continue
        dp_size = getattr(getattr(module, "moe_config", None), "dp_size", 1)
        if dp_size <= 1:
            continue
        max_dp_size = max(max_dp_size, dp_size)
        prefixes.update(_expand_skipped_module_names(model, adapter_manager, name))
    return max_dp_size, tuple(sorted(prefixes))


def validate_dp_moe_lora_adapter(
    adapter_manager,
    lora_model,
    *,
    skipped_dp_info: tuple[int, tuple[str, ...]] | None = None,
) -> None:
    """Reject adapters targeting MoE expert layers skipped under DP > 1."""
    dp_size, prefixes = (
        skipped_dp_info if skipped_dp_info is not None else _collect_skipped_dp_moe_prefixes(adapter_manager)
    )
    if dp_size <= 1 or not prefixes:
        return
    loras = getattr(lora_model, "loras", None)
    if not isinstance(loras, dict) or not loras:
        return
    dot_prefixes = tuple(f"{prefix}." for prefix in prefixes)
    prefix_set = set(prefixes)
    matched = sorted(key for key in loras if key in prefix_set or key.startswith(dot_prefixes))
    if matched:
        assert_moe_lora_dp1_supported(dp_size, matched_keys=matched)


def _collect_skipped_unsupported_lora_modules(adapter_manager) -> dict[str, str]:
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return {}
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    lora_config = getattr(adapter_manager, "lora_config", None)

    prefix_reasons: dict[str, str] = {}
    logged_reasons: set[str] = set()
    for name, module in model.named_modules():
        if not name or name in wrapped_modules:
            continue
        reason = _get_unsupported_lora_module_reason(module, lora_config)
        if reason is None:
            continue
        if reason not in logged_reasons:
            logged_reasons.add(reason)
            logger.warning_once(
                "Ascend LoRA skipping wrapping unsupported projection '%s' and equivalent layers: %s",
                name,
                reason,
            )
        for candidate in _expand_skipped_module_names(model, adapter_manager, name):
            prefix_reasons.setdefault(candidate, reason)
    return prefix_reasons


def validate_unsupported_lora_adapter(
    adapter_manager,
    lora_model,
    *,
    skipped_unsupported_modules: dict[str, str] | None = None,
) -> None:
    """Reject adapters targeting unwrapped unsupported projections before cache write."""
    prefix_reasons = (
        skipped_unsupported_modules
        if skipped_unsupported_modules is not None
        else _collect_skipped_unsupported_lora_modules(adapter_manager)
    )
    if not prefix_reasons:
        return
    loras = getattr(lora_model, "loras", None)
    if not isinstance(loras, dict) or not loras:
        return
    ordered_prefixes = sorted(prefix_reasons)
    matched_by_reason: dict[str, list[str]] = {}
    for key in sorted(loras):
        reason = prefix_reasons.get(key)
        if reason is None:
            reason = next((prefix_reasons[p] for p in ordered_prefixes if key.startswith(f"{p}.")), None)
        if reason is not None:
            matched_by_reason.setdefault(reason, []).append(key)
    if matched_by_reason:
        # Sorted keys make the first inserted reason the first diagnostic.
        first_reason, matched_keys = next(iter(matched_by_reason.items()))
        raise NotImplementedError(f"{first_reason} Matched adapter key(s): {matched_keys[:3]}.")


@dataclass(eq=False, repr=False)
class _DPMoELoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject DP > 1 MoE and unsupported projection adapters."""

    orig_load_adapter: Callable
    adapter_manager: Any
    skipped_dp_info: tuple[int, tuple[str, ...]]
    skipped_unsupported_modules: dict[str, str] | None = None

    def __call__(self, lora_request):
        lora_model = self.orig_load_adapter(lora_request)
        validate_dp_moe_lora_adapter(
            self.adapter_manager,
            lora_model,
            skipped_dp_info=self.skipped_dp_info,
        )
        validate_unsupported_lora_adapter(
            self.adapter_manager,
            lora_model,
            skipped_unsupported_modules=self.skipped_unsupported_modules,
        )
        return lora_model


def _has_ep_moe_lora_modules(adapter_manager) -> bool:
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    return any(isinstance(m, AscendFusedMoEWithLoRA) and m.use_ep for m in wrapped_modules.values())


def _sync_ep_flags(flags: list[int], device: torch.device | str | None = None) -> list[int]:
    """Element-wise MAX reduce int flags across the EP group when distributed EP > 1."""
    if not flags or not torch.distributed.is_initialized():
        return list(flags)
    try:
        ep_group = get_ep_group()
    except (AssertionError, RuntimeError):
        return list(flags)
    if ep_group is None or ep_group.world_size <= 1:
        return list(flags)
    cpu_group = getattr(ep_group, "cpu_group", None)
    group = cpu_group or getattr(ep_group, "device_group", None)
    if group is None:
        return list(flags)
    target_device = "cpu" if cpu_group is not None else (device or "cpu")
    tensor = torch.tensor(flags, dtype=torch.int32, device=target_device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX, group=group)
    return [int(v) for v in tensor.tolist()]


def _sync_ep_load_failure(local_failed: bool, device: torch.device | str | None = None) -> bool:
    """Align adapter load/registration failure across EP ranks before per-layer collectives."""
    return bool(_sync_ep_flags([int(local_failed)], device=device)[0])


def _rollback_lora_slot_all_modules(adapter_manager: Any, index: int) -> None:
    """Best-effort local rollback of slot ``index`` across every module symmetrically."""
    from vllm.lora.layers import BaseClassificationHeadWithLoRA

    for module in adapter_manager.modules.values():
        try:
            if isinstance(module, AscendFusedMoEWithLoRA) and module.use_ep:
                module._rollback_local_lora_slot(index)
            else:
                if isinstance(module, BaseClassificationHeadWithLoRA):
                    module.reset_module_to_save(index)
                module.reset_lora(index)
        except Exception:
            pass


def _activate_ep_adapter_atomic(
    adapter_manager: Any,
    lora_id: int,
    *,
    device: torch.device | str | None = None,
) -> bool:
    """Atomically activate an adapter across all EP ranks with a single global barrier.

    Applies all module updates locally first (suppressing per-layer MoE
    collectives), then reduces ``[any_failed, *moe_has_slot]`` across EP ranks
    in one collective so a failure in *any* linear or MoE layer rolls back all
    layers and slot metadata identically on every rank.
    """
    from vllm.lora.layers import BaseClassificationHeadWithLoRA
    from vllm.lora.model_manager import LRUCacheLoRAModelManager

    is_lru_mgr = isinstance(adapter_manager, LRUCacheLoRAModelManager)
    if lora_id in adapter_manager._active_adapters:
        if is_lru_mgr:
            adapter_manager._active_adapters.touch(lora_id)
        return False

    free_slot = next((i for i, lid in enumerate(adapter_manager.lora_index_to_id) if lid is None), None)
    evicted_active_id: int | None = None
    if free_slot is not None:
        index = free_slot
    elif is_lru_mgr and len(adapter_manager._active_adapters) >= adapter_manager.lora_slots:
        active = adapter_manager._active_adapters
        pinned = getattr(active, "pinned_items", ())
        ordered_keys = getattr(active, "order", active.cache)
        evicted_active_id = next((key for key in ordered_keys if key not in pinned), None)
        if evicted_active_id is None:
            raise RuntimeError("All active LoRA adapters are pinned; no free LoRA slot available.")
        index = adapter_manager.lora_index_to_id.index(evicted_active_id)
    else:
        raise ValueError("No free lora slots")

    moe_modules = [
        (name, mod)
        for name, mod in adapter_manager.modules.items()
        if isinstance(mod, AscendFusedMoEWithLoRA) and mod.use_ep
    ]
    moe_local_slots = {name: 0 for name, _ in moe_modules}
    lora_model = adapter_manager._registered_adapters[lora_id]
    local_err: Exception | None = None

    try:
        for module_name, module in adapter_manager.modules.items():
            if isinstance(module, BaseClassificationHeadWithLoRA):
                full_module = adapter_manager._get_module_to_save_weights(lora_model, module_name)
                if full_module is None:
                    module.reset_module_to_save(index)
                else:
                    module.set_module_to_save(index, full_module.weight, full_module.bias)
            module_lora = adapter_manager._get_lora_layer_weights(lora_model, module_name)
            if isinstance(module, AscendFusedMoEWithLoRA) and module.use_ep:
                moe_local_slots[module_name] = int(module._apply_local_lora_slot(index, module_lora))
            elif not module_lora:
                module.reset_lora(index)
            else:
                module.set_lora(index, module_lora.lora_a, module_lora.lora_b)
    except Exception as err:
        local_err = err

    reduced = _sync_ep_flags([int(local_err is not None), *(moe_local_slots[n] for n, _ in moe_modules)], device=device)
    if reduced[0]:
        _rollback_lora_slot_all_modules(adapter_manager, index)
        if evicted_active_id is not None:
            adapter_manager.deactivate_adapter(evicted_active_id)
        if local_err is not None:
            raise local_err
        raise RuntimeError(f"Peer EP rank failed while activating LoRA adapter {lora_id}; rolled back slot {index}.")

    for (_, moe_mod), any_has_slot in zip(moe_modules, reduced[1:], strict=True):
        (moe_mod._ep_lora_slots.add if any_has_slot else moe_mod._ep_lora_slots.discard)(index)
    if evicted_active_id is not None:
        adapter_manager.deactivate_adapter(evicted_active_id)
    adapter_manager._active_adapters[lora_id] = None
    adapter_manager.lora_index_to_id[index] = lora_model.id
    if is_lru_mgr:
        adapter_manager._active_adapters.touch(lora_id)
    return True


@dataclass(eq=False, repr=False)
class _EPMoEActivateAdapterGuard:
    """Wrap LoRAModelManager.activate_adapter with atomic EP transaction semantics."""

    orig_activate_adapter: Callable
    adapter_manager: Any
    device: torch.device | str | None = None

    def __call__(self, lora_id: int) -> bool:
        return _activate_ep_adapter_atomic(self.adapter_manager, lora_id, device=self.device)


@dataclass(eq=False, repr=False)
class _EmptyLocalEPMergeGuard:
    """Allow empty local LoRAModel.loras after EP remote-expert filtering."""

    orig_merge: Callable

    def __call__(self, lora_model) -> None:
        if not getattr(lora_model, "loras", None):
            modules_to_save = getattr(lora_model, "modules_to_save", None)
            if modules_to_save:
                from vllm.utils.platform_utils import is_pin_memory_available

                if is_pin_memory_available():
                    for full_module in modules_to_save.values():
                        full_module.pin_memory()
            return
        self.orig_merge(lora_model)


@dataclass(eq=False, repr=False)
class _EPMoEAddAdapterGuard:
    """Two-phase EP adapter load/registration guard preventing cache/slot divergence.

    Phase 1 runs pure load, format validation, and weight merging *without*
    mutating LRU/registered/active adapter caches, then barriers failure status
    across all EP ranks. If any rank fails, every rank aborts with its cache
    and active slots completely untouched. Phase 2 commits cache updates and
    activates the adapter identically on all ranks, cleaning up symmetrically
    if activation raises.
    """

    orig_add_adapter: Callable
    lora_manager: Any
    adapter_manager: Any
    device: torch.device | str | None = None

    def __call__(self, lora_request):
        from vllm.lora.model_manager import LRUCacheLoRAModelManager
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        adapter_id = getattr(lora_request, "lora_int_id", getattr(lora_request, "adapter_id", None))
        load_inplace = bool(getattr(lora_request, "load_inplace", False))
        is_lru_worker = isinstance(self.lora_manager, LRUCacheWorkerLoRAManager)
        is_lru_mgr = isinstance(self.adapter_manager, LRUCacheLoRAModelManager)
        registered = self.adapter_manager.list_adapters()
        already_registered = adapter_id in registered
        needs_load = (not already_registered) or (is_lru_worker and load_inplace)

        lora = None
        local_err: Exception | None = None
        if needs_load:
            try:
                if not is_lru_mgr and not already_registered and len(registered) >= self.adapter_manager.capacity:
                    raise RuntimeError("No free adapter slots.")
                lora = self.lora_manager._load_adapter(lora_request)
                validate_moe = getattr(self.adapter_manager, "_validate_moe_lora_format", None)
                if callable(validate_moe):
                    validate_moe(lora)
                merge_loras = getattr(self.adapter_manager, "_create_merged_loras_inplace", None)
                if callable(merge_loras):
                    merge_loras(lora)
            except Exception as err:
                local_err = err

        any_failed = _sync_ep_load_failure(local_err is not None, device=self.device)
        if any_failed:
            if local_err is not None:
                raise local_err
            raise RuntimeError(
                f"Peer EP rank failed while loading LoRA adapter {adapter_id}; cache and active slots unchanged."
            )

        if not needs_load and not is_lru_worker:
            return False

        with gpu_sync_allowed():
            if needs_load:
                assert lora is not None
                if is_lru_worker:
                    self.adapter_manager.remove_adapter(lora.id)
                    if is_lru_mgr and len(self.adapter_manager) + 1 > self.adapter_manager.capacity:
                        self.adapter_manager.remove_oldest_adapter()
                self.adapter_manager._registered_adapters[lora.id] = lora
                loaded = True
                target_id = lora.id
            else:
                loaded = self.adapter_manager.get_adapter(adapter_id) is not None
                target_id = adapter_id
            try:
                self.adapter_manager.activate_adapter(target_id)
            except Exception:
                if needs_load:
                    self.adapter_manager.remove_adapter(target_id)
                raise
        return loaded


@dataclass(eq=False, repr=False)
class _EPMoEApplyAdaptersGuard:
    """Apply batch LoRA requests in deterministic lora_int_id order across EP ranks."""

    orig_apply_adapters: Callable
    lora_manager: Any

    def __call__(self, lora_requests: set[Any]) -> None:
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

        loras_map = {getattr(req, "lora_int_id", getattr(req, "adapter_id", 0)): req for req in lora_requests if req}
        ordered = [loras_map[req_id] for req_id in sorted(loras_map)]
        adapter_manager = self.lora_manager._adapter_manager
        requested_ids = set(loras_map)
        pinned_ids = set(getattr(adapter_manager._active_adapters, "pinned_items", ()))
        if len(requested_ids | pinned_ids) > adapter_manager.lora_slots:
            raise RuntimeError(
                f"Number of requested LoRAs ({len(requested_ids)}) plus pinned active LoRAs "
                f"({len(pinned_ids - requested_ids)}) is greater than the number of GPU LoRA slots "
                f"({adapter_manager.lora_slots})."
            )
        if not isinstance(self.lora_manager, LRUCacheWorkerLoRAManager):
            for adapter_id in sorted(self.lora_manager.list_adapters() - requested_ids):
                self.lora_manager.remove_adapter(adapter_id)
            for req in ordered:
                req_id = getattr(req, "lora_int_id", getattr(req, "adapter_id", 0))
                if req_id not in self.lora_manager.list_adapters():
                    self.lora_manager.add_adapter(req)
            return
        for req in ordered:
            self.lora_manager.add_adapter(req)


def _rebind_aliased_moe_gates(adapter_manager) -> None:
    """Re-bind MoERunner.gate aliases when the owning MoE module's gate was wrapped for LoRA."""
    model = getattr(adapter_manager, "model", None)
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    if model is None or not wrapped_modules or not callable(getattr(model, "modules", None)):
        return
    base_to_wrapped = {
        id(wrapper.base_layer): wrapper
        for wrapper in wrapped_modules.values()
        if isinstance(wrapper, BaseLayerWithLoRA) and hasattr(wrapper, "base_layer")
    }
    if not base_to_wrapped:
        return
    moe_cls = maybe_get_oot_by_class(MoERunner)
    moe_types = (MoERunner,) if moe_cls is MoERunner else (MoERunner, moe_cls)
    for module in model.modules():
        target = module.base_layer if isinstance(module, AscendFusedMoEWithLoRA) else module
        if not isinstance(target, moe_types):
            continue
        gate = getattr(target, "gate", None)
        wrapped_gate = base_to_wrapped.get(id(gate))
        if wrapped_gate is not None:
            target.gate = wrapped_gate
            if getattr(target, "_gate", None) is gate:
                target._gate = wrapped_gate


def prepare_model_for_lora(model: nn.Module) -> None:
    """Attach Ascend model-specific LoRA metadata and topology tags before wrapping."""
    configure_deepseek_v41_lora_model(model)
    tag_dsa_lora_constraints(model)


def install_dp_moe_lora_load_guard(lora_manager) -> None:
    """Install Ascend LoRA load guards, aliased MoE/DSA rebinding, and EP load sync."""
    adapter_manager = getattr(lora_manager, "_adapter_manager", None)
    if adapter_manager is None:
        return
    model = getattr(adapter_manager, "model", None)
    if model is not None:
        configure_deepseek_v41_lora_model(model)
    _rebind_aliased_moe_gates(adapter_manager)
    rebind_dsa_projection_layers(adapter_manager)

    if _has_ep_moe_lora_modules(adapter_manager):
        orig_merge = getattr(adapter_manager, "_create_merged_loras_inplace", None)
        if callable(orig_merge) and not isinstance(orig_merge, _EmptyLocalEPMergeGuard):
            adapter_manager._create_merged_loras_inplace = _EmptyLocalEPMergeGuard(orig_merge)
        orig_activate = getattr(adapter_manager, "activate_adapter", None)
        if callable(orig_activate) and not isinstance(orig_activate, _EPMoEActivateAdapterGuard):
            adapter_manager.activate_adapter = _EPMoEActivateAdapterGuard(
                orig_activate,
                adapter_manager,
                device=getattr(lora_manager, "device", None),
            )
        orig_add_adapter = getattr(lora_manager, "add_adapter", None)
        if callable(orig_add_adapter) and not isinstance(orig_add_adapter, _EPMoEAddAdapterGuard):
            lora_manager.add_adapter = _EPMoEAddAdapterGuard(
                orig_add_adapter,
                lora_manager,
                adapter_manager,
                device=getattr(lora_manager, "device", None),
            )
        orig_apply = getattr(lora_manager, "_apply_adapters", None)
        if callable(orig_apply) and not isinstance(orig_apply, _EPMoEApplyAdaptersGuard):
            lora_manager._apply_adapters = _EPMoEApplyAdaptersGuard(orig_apply, lora_manager)

    orig_load_adapter = getattr(lora_manager, "_load_adapter", None)
    if not callable(orig_load_adapter) or isinstance(orig_load_adapter, _DPMoELoadGuard):
        return
    dp_size, prefixes = _collect_skipped_dp_moe_prefixes(adapter_manager)
    skipped_unsupported_modules = _collect_skipped_unsupported_lora_modules(adapter_manager)
    if (dp_size <= 1 or not prefixes) and not skipped_unsupported_modules:
        return
    lora_manager._load_adapter = _DPMoELoadGuard(
        orig_load_adapter,
        adapter_manager,
        (dp_size, prefixes),
        skipped_unsupported_modules=skipped_unsupported_modules,
    )


def _guard_upstream_lora_class(cls: object) -> object:
    """Wrap upstream linear LoRA classes so unsupported projections stay unwrapped."""
    if not isinstance(cls, type) or not issubclass(cls, BaseLinearLayerWithLoRA):
        return cls
    if cls.__module__.startswith("vllm_ascend."):
        return cls
    if getattr(cls, "_ascend_unsupported_lora_guarded", False):
        return cls

    def can_replace_layer(
        sub_cls: type[BaseLinearLayerWithLoRA],
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
        **kwargs,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        # Delegate descriptor binding to Python, including the actual subclass.
        return bool(
            super(guarded_cls, sub_cls).can_replace_layer(  # type: ignore[arg-type]
                source_layer=source_layer,
                lora_config=lora_config,
                packed_modules_list=packed_modules_list,
                model_config=model_config,
                **kwargs,
            )
        )

    guarded_cls = type(
        f"_AscendGuarded{cls.__name__}",
        (cls,),
        {
            "__module__": __name__,
            "_ascend_unsupported_lora_guarded": True,
            "can_replace_layer": classmethod(can_replace_layer),
        },
    )
    return guarded_cls


def refresh_all_lora_classes():
    ascend_classes = (
        AscendReplicatedLinearWithLoRA,
        AscendGateLinearWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )
    # Exclude GPU FusedMoE wrappers so skipping MoE wrapping on DP > 1 never falls back to GPU classes,
    # and wrap upstream linear fallback wrappers with guards for unsupported projections.
    excluded_classes = (*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA)
    existing_classes: list[object] = []
    seen: set[object] = set(excluded_classes)
    for cls in vllm.lora.utils._all_lora_classes:
        if cls in seen:
            continue
        mapped = _guard_upstream_lora_class(cls)
        if mapped in seen:
            continue
        seen.add(mapped)
        existing_classes.append(mapped)
    vllm.lora.utils._all_lora_classes = (
        *ascend_classes,
        *existing_classes,
    )


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Prepend wrappers to vLLM's ordered dispatch during model or Punica setup."""
    existing = vllm.lora.utils._all_lora_classes
    vllm.lora.utils._all_lora_classes = (*wrappers, *(cls for cls in existing if cls not in wrappers))
