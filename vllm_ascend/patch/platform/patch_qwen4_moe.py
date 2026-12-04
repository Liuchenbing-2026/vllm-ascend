#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Map Qwen4MoeForConditionalGeneration (qwen4_moe) onto Qwen4Exp on older vLLM builds."""

import importlib.util
from pathlib import Path
from typing import Any

_QWEN4_EXP_ARCH = "Qwen4ExpForConditionalGeneration"
_QWEN4_MOE_ARCH = "Qwen4MoeForConditionalGeneration"


def _patch_hf_config_parser() -> None:
    """Wrap HfConfigParser.parse to map `qwen4_moe` checkpoints to Qwen4ExpConfig."""
    if importlib.util.find_spec("vllm.transformers_utils.config") is None:
        return

    import huggingface_hub.constants
    import vllm.transformers_utils.config as vllm_config_mod
    from transformers import PretrainedConfig
    from vllm.transformers_utils.config import (
        HfConfigParser,
        without_trust_remote_code,
    )

    if getattr(HfConfigParser.parse, "_ascend_qwen4_moe_patched", False):
        return

    orig_parse = HfConfigParser.parse

    def _parse_with_qwen4_moe(
        self: Any,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], PretrainedConfig]:
        config_registry = getattr(vllm_config_mod, "_CONFIG_REGISTRY", {})
        if "qwen4_moe" in config_registry:
            return orig_parse(
                self,
                model,
                trust_remote_code,
                revision=revision,
                code_revision=code_revision,
                **kwargs,
            )

        probe_kwargs = dict(kwargs)
        probe_kwargs["local_files_only"] = huggingface_hub.constants.HF_HUB_OFFLINE
        probe_kwargs = without_trust_remote_code(probe_kwargs)
        probe_kwargs.pop("hf_overrides", None)
        config_dict, _ = PretrainedConfig.get_config_dict(
            model,
            revision=revision,
            code_revision=code_revision,
            **probe_kwargs,
        )
        if config_dict.get("model_type") == "qwen4_moe":
            try:
                from transformers import Qwen4ExpConfig
            except ImportError:
                Qwen4ExpConfig = None

            if Qwen4ExpConfig is not None:
                for section in ("text", "vision"):
                    section_key = f"{section}_config"
                    if isinstance(config_dict.get(section_key), dict):
                        config_dict[section_key]["model_type"] = f"qwen4_exp_{section}"
                config_dict["model_type"] = "qwen4_exp"
                parse_kwargs = without_trust_remote_code(dict(kwargs))
                parse_kwargs.pop("hf_overrides", None)
                parse_kwargs.setdefault("name_or_path", str(model))
                config = Qwen4ExpConfig.from_dict(config_dict, **parse_kwargs)
                remap_fn = getattr(vllm_config_mod, "_maybe_remap_hf_config_attrs", None)
                if callable(remap_fn):
                    config = remap_fn(config)
                return config_dict, config

        return orig_parse(
            self,
            model,
            trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )

    _parse_with_qwen4_moe._ascend_qwen4_moe_patched = True  # type: ignore[attr-defined]
    HfConfigParser.parse = _parse_with_qwen4_moe  # type: ignore[method-assign]


def _patch_model_registries() -> None:
    """Register Qwen4MoeForConditionalGeneration aliases in upstream vLLM registries."""
    if importlib.util.find_spec("vllm.model_executor.models.registry") is not None:
        import vllm.model_executor.models.registry as vllm_registry

        mm_models = getattr(vllm_registry, "_MULTIMODAL_MODELS", None)
        if isinstance(mm_models, dict) and _QWEN4_EXP_ARCH in mm_models:
            mm_models.setdefault(_QWEN4_MOE_ARCH, mm_models[_QWEN4_EXP_ARCH])

    if importlib.util.find_spec("vllm.model_executor.models.config") is not None:
        import vllm.model_executor.models.config as vllm_model_config

        config_map = getattr(vllm_model_config, "MODELS_CONFIG_MAP", None)
        if isinstance(config_map, dict) and _QWEN4_EXP_ARCH in config_map:
            config_map.setdefault(_QWEN4_MOE_ARCH, config_map[_QWEN4_EXP_ARCH])

    if importlib.util.find_spec("vllm.config.vllm") is not None:
        import vllm.config.vllm as vllm_cfg

        breakable = getattr(vllm_cfg, "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES", None)
        if (
            isinstance(breakable, (set, frozenset))
            and _QWEN4_EXP_ARCH in breakable
            and _QWEN4_MOE_ARCH not in breakable
        ):
            vllm_cfg.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = breakable | {_QWEN4_MOE_ARCH}
            cached_fn = getattr(vllm_cfg, "default_breakable_cudagraph_architectures", None)
            if callable(cached_fn) and hasattr(cached_fn, "cache_clear"):
                cached_fn.cache_clear()


def apply_qwen4_moe_patches() -> None:
    """Apply all upstream vLLM compatibility aliases for Qwen4MoeForConditionalGeneration."""
    _patch_hf_config_parser()
    _patch_model_registries()


apply_qwen4_moe_patches()
