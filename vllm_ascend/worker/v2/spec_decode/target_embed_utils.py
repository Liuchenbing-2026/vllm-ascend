# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Shared speculator cleanup for last-PP-stage target input embeddings."""

from typing import TYPE_CHECKING

from torch import nn
from vllm.distributed.parallel_state import get_pp_group, in_single_pp_stage
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _pp_size(vllm_config: object) -> int:
    parallel_config = getattr(vllm_config, "parallel_config", None)
    return getattr(parallel_config, "pipeline_parallel_size", 1)


def _embedding_in_use(embedding: object, lm_head: object, draft_model: object) -> bool:
    base = embedding.base_layer if isinstance(embedding, BaseLayerWithLoRA) else embedding
    weight = getattr(base, "weight", None)

    def shares(candidate: object) -> bool:
        if candidate is None:
            return False
        layer = candidate.base_layer if isinstance(candidate, BaseLayerWithLoRA) else candidate
        return layer is base or (weight is not None and getattr(layer, "weight", None) is weight)

    if shares(lm_head):
        return True
    if isinstance(draft_model, nn.Module):
        return any(map(shares, draft_model.modules())) or (
            weight is not None and any(param is weight for param in draft_model.parameters())
        )
    inner = getattr(draft_model, "model", draft_model)
    return any(shares(getattr(inner, name, None)) for name in ("embed_tokens", "embedding"))


def _invalidate_pp_missing_layer_cache(*models: object) -> None:
    """Drop cached PP-missing prefixes for wrappers whose module tree changed."""
    from vllm.model_executor.models import utils as model_utils

    cache = getattr(model_utils, "_model_to_pp_missing_layer_names", None)
    if isinstance(cache, dict):
        for model in models:
            if model is not None:
                cache.pop(id(model), None)


def _prune_reload_metadata(model: object, released_names: set[str]) -> None:
    """Forget released parameters in direct-reload cold-start metadata."""
    if not released_names:
        return
    required = getattr(model, "_required_params", None)
    if isinstance(required, set):
        required.difference_update(released_names)
    elif isinstance(required, frozenset):
        model.__dict__["_required_params"] = required.difference(released_names)
    ckpt_names = getattr(model, "_ckpt_param_names", None)
    if isinstance(ckpt_names, frozenset):
        model.__dict__["_ckpt_param_names"] = ckpt_names.difference(released_names)
    elif isinstance(ckpt_names, set):
        ckpt_names.difference_update(released_names)


class TargetEmbedCleanupMixin:
    """Release an unused target input embedding on the physical last PP stage.

    Under PP > 1, the target model may load ``embed_tokens`` on the last stage
    solely so a hidden-state drafter can alias it. If the draft ends up owning
    its own embedding (for example, after QuaRot rotation or loading an
    MTP-specific embedding) and the target itself does not need ``embed_tokens``
    (e.g., untied ``lm_head``), drop the unused target copy in
    ``free_unused_weights(target_model)``.

    Because ``ModelRunner.load_model()`` invokes ``free_unused_weights()``
    inside ``draft_context()`` / ``single_pp_stage()``, capture the physical
    target PP group during ``__init__()`` before entering single-stage PP.
    """

    model: nn.Module
    vllm_config: "VllmConfig"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._target_pp_group = (
            get_pp_group() if _pp_size(getattr(self, "vllm_config", None)) > 1 and not in_single_pp_stage() else None
        )

    def _release_unused_target_embed(self, target_model: nn.Module) -> None:
        if _pp_size(getattr(self, "vllm_config", None)) <= 1:
            return
        pp = getattr(self, "_target_pp_group", None)
        if pp is None:
            if in_single_pp_stage():
                return
            pp = get_pp_group()
        if pp.world_size <= 1 or not pp.is_last_rank or pp.is_first_rank:
            return

        language_model = (
            target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        )
        target_inner = getattr(language_model, "model", language_model)
        for embed_attr in ("embed_tokens", "embedding"):
            embedding = getattr(target_inner, embed_attr, None)
            if embedding is not None and not isinstance(embedding, PPMissingLayer):
                break
        else:
            return

        lm_head = get_target_lm_head(target_model, language_model)
        text_config = self.vllm_config.model_config.hf_text_config
        if getattr(text_config, "tie_word_embeddings", False):
            return

        draft_model = getattr(self, "model", None)
        if draft_model is None or _embedding_in_use(embedding, lm_head, draft_model):
            return

        released_names: set[str] = set()
        if isinstance(target_model, nn.Module) and isinstance(embedding, nn.Module):
            embedding_param_ids = {id(param) for param in embedding.parameters()}
            released_names.update(
                name
                for name, param in target_model.named_parameters(remove_duplicate=False)
                if id(param) in embedding_param_ids
            )

        setattr(target_inner, embed_attr, PPMissingLayer())
        _invalidate_pp_missing_layer_cache(target_model, language_model, target_inner)
        _prune_reload_metadata(target_model, released_names)

    def free_unused_weights(self, target_model: nn.Module) -> None:
        super().free_unused_weights(target_model)  # type: ignore[misc]
        self._release_unused_target_embed(target_model)
