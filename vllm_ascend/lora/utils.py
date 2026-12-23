from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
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
    get_moe_lora_unsupported_reason,
    sync_ep_flags,
)
from vllm_ascend.utils import oproj_tp_enable


def _safe_oproj_tp_enable() -> bool:
    try:
        return bool(oproj_tp_enable())
    except RuntimeError:
        return False


def _oot_types(base_cls: type[nn.Module]) -> tuple[type[nn.Module], ...]:
    oot = maybe_get_oot_by_class(base_cls)
    return (base_cls,) if oot is base_cls else (base_cls, oot)


def _get_unsupported_lora_module_reason(source_layer: nn.Module, lora_config: LoRAConfig | None) -> str | None:
    """Return an explicit error reason when a projection or MoE layer must stay unwrapped."""
    explicit_reason = getattr(source_layer, "_ascend_lora_unsupported_reason", None)
    if explicit_reason:
        return str(explicit_reason)
    if getattr(source_layer, "_flashmla_fused_wo", False):
        return FLASHMLA_FUSED_WO_LORA_UNSUPPORTED_REASON

    n_local_groups = getattr(source_layer, "_ascend_dsa_n_local_groups", None)
    if n_local_groups is not None:
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            return "LoRA on wo_a does not support --fully-sharded-loras. Disable it or drop wo_a from the adapter."
        otp_enabled = _safe_oproj_tp_enable()
        if otp_enabled or n_local_groups != 1:
            return (
                f"LoRA on wo_a requires a single local o_proj group per rank (got n_local_groups={n_local_groups}, "
                f"fine-grained o_proj TP={otp_enabled}). Use TP equal to o_groups, or drop wo_a."
            )
    if getattr(source_layer, "_ascend_dsa_wo_b", False) and _safe_oproj_tp_enable():
        return "LoRA on wo_b does not support fine-grained o_proj TP. Disable fine-grained o_proj TP or drop wo_b."
    if isinstance(source_layer, _oot_types(MoERunner)):
        return get_moe_lora_unsupported_reason(getattr(source_layer, "moe_config", None), lora_config)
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
        self._lora_slots.discard(index)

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
        self._lora_slots.add(index)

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
        self._lora_slots.discard(index)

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
        self._lora_slots.add(index)

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class _SingleLinearLoRAWrapper(_TransposedLoRABMixin):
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
        allowed = tuple(maybe_get_oot_by_class(c) for c in (cls.base_layer_cls, *cls.extra_base_layer_classes))
        return lora_config.max_loras == 1 and type(source_layer) in allowed


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear
    extra_base_layer_classes = (GateLinear,)


class AscendGateLinearWithLoRA(ReplicatedLinearWithLoRA):
    """Wrap AscendGateLinear for multi-slot or fully-sharded LoRA configs."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        return _get_unsupported_lora_module_reason(source_layer, lora_config) is None and isinstance(
            source_layer, _oot_types(GateLinear)
        )


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    names = {name}
    get_text_names = getattr(adapter_manager, "_get_text_lora_names", None)
    if callable(get_text_names):
        names.update(get_text_names(name))
    get_mm_mapping = getattr(model, "get_mm_mapping", None)
    if callable(get_mm_mapping):
        for mm_prefix in getattr(get_mm_mapping(), "language_model", ()) or ():
            prefix = f"{mm_prefix.rstrip('.')}." if mm_prefix else ""
            if prefix and name.startswith(prefix):
                names.add(name.removeprefix(prefix))
    return names | {key.removeprefix("model.") for key in names}


def _collect_skipped_lora_exclusions(adapter_manager) -> tuple[tuple[int, tuple[str, ...]], dict[str, str]]:
    """Single walk over unwrapped modules collecting DP>1 MoE prefixes and unsupported-module reasons."""
    model = getattr(adapter_manager, "model", None)
    if model is None or not callable(getattr(model, "named_modules", None)):
        return (1, ()), {}
    wrapped = getattr(adapter_manager, "modules", None) or {}
    lora_config = getattr(adapter_manager, "lora_config", None)
    moe_types = _oot_types(MoERunner)

    max_dp, dp_prefixes = 1, set()
    unsupported: dict[str, str] = {}
    logged_reasons: set[str] = set()
    for name, module in model.named_modules():
        if not name or name in wrapped:
            continue
        is_dp_moe = isinstance(module, moe_types) and getattr(getattr(module, "moe_config", None), "dp_size", 1) > 1
        reason = _get_unsupported_lora_module_reason(module, lora_config)
        if not is_dp_moe and reason is None:
            continue
        variants = _expand_skipped_module_names(model, adapter_manager, name)
        if is_dp_moe:
            max_dp = max(max_dp, getattr(module.moe_config, "dp_size", 1))
            dp_prefixes.update(variants)
        if reason is not None:
            if reason not in logged_reasons:
                logged_reasons.add(reason)
                logger.warning_once(
                    "Ascend LoRA skipping wrapping unsupported projection '%s' and equivalent layers: %s",
                    name,
                    reason,
                )
            for candidate in variants:
                unsupported.setdefault(candidate, reason)
    return (max_dp, tuple(sorted(dp_prefixes))), unsupported


@dataclass(eq=False, repr=False)
class _AscendLoRALoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject DP > 1 MoE and unsupported projection adapters."""

    orig_load_adapter: Callable
    skipped_dp_info: tuple[int, tuple[str, ...]]
    skipped_unsupported: dict[str, str]

    def __call__(self, lora_request):
        lora_model = self.orig_load_adapter(lora_request)
        loras = getattr(lora_model, "loras", None)
        if not isinstance(loras, dict) or not loras:
            return lora_model
        dp_size, dp_prefixes = self.skipped_dp_info
        if dp_size > 1 and dp_prefixes:
            dp_set, dp_dots = set(dp_prefixes), tuple(f"{p}." for p in dp_prefixes)
            matched = sorted(k for k in loras if k in dp_set or k.startswith(dp_dots))
            if matched:
                assert_moe_lora_dp1_supported(dp_size, matched_keys=matched)
        if self.skipped_unsupported:
            ordered = sorted(self.skipped_unsupported)
            by_reason: dict[str, list[str]] = {}
            for key in sorted(loras):
                reason = self.skipped_unsupported.get(key) or next(
                    (self.skipped_unsupported[p] for p in ordered if key.startswith(f"{p}.")), None
                )
                if reason is not None:
                    by_reason.setdefault(reason, []).append(key)
            if by_reason:
                first_reason, matched_keys = next(iter(by_reason.items()))
                raise NotImplementedError(f"{first_reason} Matched adapter key(s): {matched_keys[:3]}.")
        return lora_model


class _EPMoELoRACoordinator:
    """Per-worker EP MoE LoRA lifecycle coordinator ensuring collective load/activation parity."""

    def __init__(self, lora_manager: Any, adapter_manager: Any, orig_merge: Callable | None) -> None:
        self.lora_manager = lora_manager
        self.adapter_manager = adapter_manager
        self.device = getattr(lora_manager, "device", None)
        self._orig_merge = orig_merge

    def merge_loras(self, lora_model) -> None:
        if not getattr(lora_model, "loras", None):
            modules_to_save = getattr(lora_model, "modules_to_save", None)
            if modules_to_save:
                from vllm.utils.platform_utils import is_pin_memory_available

                if is_pin_memory_available():
                    for full_module in modules_to_save.values():
                        full_module.pin_memory()
            return
        if self._orig_merge is not None:
            self._orig_merge(lora_model)

    def _rollback_slot(self, index: int) -> None:
        from vllm.lora.layers import BaseClassificationHeadWithLoRA

        for module in self.adapter_manager.modules.values():
            try:
                if isinstance(module, AscendFusedMoEWithLoRA) and module.use_ep:
                    module._apply_local_lora_slot(index, clear_ep=True)
                else:
                    if isinstance(module, BaseClassificationHeadWithLoRA):
                        module.reset_module_to_save(index)
                    module.reset_lora(index)
            except Exception:
                pass

    def activate_adapter(self, lora_id: int) -> bool:
        """Atomically activate an adapter across all EP ranks with a single global barrier."""
        from vllm.lora.layers import BaseClassificationHeadWithLoRA
        from vllm.lora.model_manager import LRUCacheLoRAModelManager

        am = self.adapter_manager
        is_lru = isinstance(am, LRUCacheLoRAModelManager)
        if lora_id in am._active_adapters:
            if is_lru:
                am._active_adapters.touch(lora_id)
            return False
        free_slot = next((i for i, lid in enumerate(am.lora_index_to_id) if lid is None), None)
        evicted_id: int | None = None
        if free_slot is not None:
            index = free_slot
        elif is_lru and len(am._active_adapters) >= am.lora_slots:
            pinned = getattr(am._active_adapters, "pinned_items", ())
            evicted_id = next((k for k in am._active_adapters.order if k not in pinned), None)
            if evicted_id is None:
                raise RuntimeError("All active LoRA adapters are pinned; no free LoRA slot available.")
            index = am.lora_index_to_id.index(evicted_id)
        else:
            raise ValueError("No free lora slots")

        moe_mods = [(n, m) for n, m in am.modules.items() if isinstance(m, AscendFusedMoEWithLoRA) and m.use_ep]
        moe_local, lora_model, local_err = {n: 0 for n, _ in moe_mods}, am._registered_adapters[lora_id], None
        try:
            for name, mod in am.modules.items():
                if isinstance(mod, BaseClassificationHeadWithLoRA):
                    full_mod = am._get_module_to_save_weights(lora_model, name)
                    if full_mod is None:
                        mod.reset_module_to_save(index)
                    else:
                        mod.set_module_to_save(index, full_mod.weight, full_mod.bias)
                mod_lora = am._get_lora_layer_weights(lora_model, name)
                if isinstance(mod, AscendFusedMoEWithLoRA) and mod.use_ep:
                    moe_local[name] = int(mod._apply_local_lora_slot(index, mod_lora))
                elif not mod_lora:
                    mod.reset_lora(index)
                else:
                    mod.set_lora(index, mod_lora.lora_a, mod_lora.lora_b)
        except Exception as err:
            local_err = err

        reduced = sync_ep_flags([int(local_err is not None), *(moe_local[n] for n, _ in moe_mods)], device=self.device)
        if reduced[0]:
            self._rollback_slot(index)
            if evicted_id is not None:
                am.deactivate_adapter(evicted_id)
            if local_err is not None:
                raise local_err
            raise RuntimeError(f"Peer EP rank failed while activating LoRA {lora_id}; rolled back slot {index}.")
        for (_, moe_mod), any_has_slot in zip(moe_mods, reduced[1:], strict=True):
            (moe_mod._ep_lora_slots.add if any_has_slot else moe_mod._ep_lora_slots.discard)(index)
        if evicted_id is not None:
            am.deactivate_adapter(evicted_id)
        am._active_adapters[lora_id], am.lora_index_to_id[index] = None, lora_model.id
        if is_lru:
            am._active_adapters.touch(lora_id)
        return True

    def add_adapter(self, lora_request) -> bool:
        """Two-phase EP adapter load/registration preventing cache or slot divergence."""
        from vllm.lora.model_manager import LRUCacheLoRAModelManager
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        lm, am = self.lora_manager, self.adapter_manager
        adapter_id = getattr(lora_request, "lora_int_id", getattr(lora_request, "adapter_id", None))
        is_lru_w, is_lru_m = isinstance(lm, LRUCacheWorkerLoRAManager), isinstance(am, LRUCacheLoRAModelManager)
        registered = am.list_adapters()
        already_reg = adapter_id in registered
        needs_load = (not already_reg) or (is_lru_w and bool(getattr(lora_request, "load_inplace", False)))
        lora, local_err = None, None
        if needs_load:
            try:
                if not is_lru_m and not already_reg and len(registered) >= am.capacity:
                    raise RuntimeError("No free adapter slots.")
                lora = lm._load_adapter(lora_request)
                for hook in ("_validate_moe_lora_format", "_create_merged_loras_inplace"):
                    if callable(fn := getattr(am, hook, None)):
                        fn(lora)
            except Exception as err:
                local_err = err
        if sync_ep_flags([int(local_err is not None)], device=self.device)[0]:
            if local_err is not None:
                raise local_err
            raise RuntimeError(f"Peer EP rank failed while loading LoRA {adapter_id}; cache unchanged.")
        if not needs_load and not is_lru_w:
            return False
        with gpu_sync_allowed():
            if needs_load:
                assert lora is not None
                if is_lru_w:
                    am.remove_adapter(lora.id)
                    if is_lru_m and len(am) + 1 > am.capacity:
                        am.remove_oldest_adapter()
                am._registered_adapters[lora.id] = lora
                loaded, target_id = True, lora.id
            else:
                loaded, target_id = am.get_adapter(adapter_id) is not None, adapter_id
            try:
                am.activate_adapter(target_id)
            except Exception:
                if needs_load:
                    am.remove_adapter(target_id)
                raise
        return loaded

    def apply_adapters(self, lora_requests: set[Any]) -> None:
        """Apply batch LoRA requests in deterministic lora_int_id order across EP ranks."""
        from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

        lm, am = self.lora_manager, self.adapter_manager
        loras_map = {getattr(r, "lora_int_id", getattr(r, "adapter_id", 0)): r for r in lora_requests if r}
        ordered, req_ids = [loras_map[rid] for rid in sorted(loras_map)], set(loras_map)
        pinned_ids = set(getattr(am._active_adapters, "pinned_items", ()))
        if len(req_ids | pinned_ids) > am.lora_slots:
            n_req, n_pin = len(req_ids), len(pinned_ids - req_ids)
            raise RuntimeError(f"Requested ({n_req}) + pinned ({n_pin}) LoRAs exceed GPU slots ({am.lora_slots}).")
        if not isinstance(lm, LRUCacheWorkerLoRAManager):
            for aid in sorted(lm.list_adapters() - req_ids):
                lm.remove_adapter(aid)
        existing = set() if isinstance(lm, LRUCacheWorkerLoRAManager) else lm.list_adapters()
        for req in ordered:
            if getattr(req, "lora_int_id", getattr(req, "adapter_id", 0)) not in existing:
                lm.add_adapter(req)

    @classmethod
    def install(cls, lora_manager: Any, adapter_manager: Any) -> None:
        if isinstance(getattr(lora_manager, "_ascend_ep_lora_coordinator", None), cls):
            return
        orig_merge = getattr(adapter_manager, "_create_merged_loras_inplace", None)
        coord = cls(lora_manager, adapter_manager, orig_merge if callable(orig_merge) else None)
        lora_manager._ascend_ep_lora_coordinator = coord
        for target, attr, fn in (
            (adapter_manager, "_create_merged_loras_inplace", coord.merge_loras),
            (adapter_manager, "activate_adapter", coord.activate_adapter),
            (lora_manager, "add_adapter", coord.add_adapter),
            (lora_manager, "_apply_adapters", coord.apply_adapters),
        ):
            if callable(getattr(target, attr, None)):
                setattr(target, attr, fn)


def _rebind_aliased_moe_gates(model: nn.Module, base_to_wrapped: dict[int, BaseLayerWithLoRA]) -> None:
    """Re-bind MoERunner.gate aliases when the owning MoE module's gate was wrapped for LoRA."""
    moe_types = _oot_types(MoERunner)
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
    model, wrapped = getattr(adapter_manager, "model", None), getattr(adapter_manager, "modules", None) or {}
    if model is not None:
        configure_deepseek_v41_lora_model(model)
        if wrapped and callable(getattr(model, "modules", None)):
            base_to_wrapped = {
                id(w.base_layer): w
                for w in wrapped.values()
                if isinstance(w, BaseLayerWithLoRA) and hasattr(w, "base_layer")
            }
            if base_to_wrapped:
                _rebind_aliased_moe_gates(model, base_to_wrapped)
                rebind_dsa_projection_layers(adapter_manager, base_to_wrapped=base_to_wrapped)
    if any(isinstance(m, AscendFusedMoEWithLoRA) and m.use_ep for m in wrapped.values()):
        _EPMoELoRACoordinator.install(lora_manager, adapter_manager)
    orig_load = getattr(lora_manager, "_load_adapter", None)
    if not callable(orig_load) or isinstance(orig_load, _AscendLoRALoadGuard):
        return
    dp_info, unsupported = _collect_skipped_lora_exclusions(adapter_manager)
    if (dp_info[0] > 1 and dp_info[1]) or unsupported:
        lora_manager._load_adapter = _AscendLoRALoadGuard(orig_load, dp_info, unsupported)


def _guard_upstream_lora_class(cls: object) -> object:
    """Wrap upstream linear LoRA classes so unsupported projections stay unwrapped."""
    if (
        not isinstance(cls, type)
        or not issubclass(cls, BaseLinearLayerWithLoRA)
        or cls.__module__.startswith("vllm_ascend.")
        or getattr(cls, "_ascend_unsupported_lora_guarded", False)
    ):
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
        parent: Any = super(guarded_cls, sub_cls)  # type: ignore[arg-type]
        return bool(
            parent.can_replace_layer(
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
    # Exclude GPU FusedMoE wrappers and guard upstream linear fallbacks.
    seen: set[object] = {*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA}
    existing = []
    for cls in vllm.lora.utils._all_lora_classes:
        mapped = _guard_upstream_lora_class(cls) if cls not in seen else cls
        if mapped not in seen:
            seen.add(mapped)
            existing.append(mapped)
    vllm.lora.utils._all_lora_classes = (*ascend_classes, *existing)


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Prepend wrappers to vLLM's ordered dispatch during model or Punica setup."""
    existing = vllm.lora.utils._all_lora_classes
    vllm.lora.utils._all_lora_classes = (*wrappers, *(cls for cls in existing if cls not in wrappers))
