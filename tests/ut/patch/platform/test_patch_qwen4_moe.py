# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import importlib.util
import runpy
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace


def _make_fake_vllm_modules(monkeypatch, *, with_native_qwen4_moe: bool = False):
    """Install minimal fake vllm/transformers/huggingface_hub modules for unit testing."""
    root = Path(__file__).resolve().parents[4]

    hf_hub_mod = ModuleType("huggingface_hub")
    hf_hub_const = ModuleType("huggingface_hub.constants")
    hf_hub_const.HF_HUB_OFFLINE = False
    hf_hub_mod.constants = hf_hub_const

    transformers_mod = ModuleType("transformers")

    class FakePretrainedConfig:
        config_dict_to_return: dict = {"model_type": "qwen4_moe"}

        @classmethod
        def get_config_dict(cls, model, **kwargs):
            return dict(cls.config_dict_to_return), {}

    class FakeQwen4ExpConfig:
        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            return SimpleNamespace(config_dict=config_dict, kwargs=kwargs)

    transformers_mod.PretrainedConfig = FakePretrainedConfig
    transformers_mod.Qwen4ExpConfig = FakeQwen4ExpConfig

    vllm_mod = ModuleType("vllm")
    vllm_tf_utils = ModuleType("vllm.transformers_utils")
    vllm_tf_config = ModuleType("vllm.transformers_utils.config")
    vllm_tf_config._CONFIG_REGISTRY = {"qwen4_moe": object()} if with_native_qwen4_moe else {}
    vllm_tf_config.without_trust_remote_code = lambda kw: {k: v for k, v in kw.items() if k != "trust_remote_code"}
    vllm_tf_config._maybe_remap_hf_config_attrs = lambda cfg: cfg

    orig_calls = []

    class FakeHfConfigParser:
        def parse(self, model, trust_remote_code, revision=None, code_revision=None, **kwargs):
            orig_calls.append((model, trust_remote_code))
            return {"model_type": "other"}, SimpleNamespace(from_orig=True)

    vllm_tf_config.HfConfigParser = FakeHfConfigParser

    vllm_me = ModuleType("vllm.model_executor")
    vllm_me_models = ModuleType("vllm.model_executor.models")
    vllm_me_registry = ModuleType("vllm.model_executor.models.registry")
    vllm_me_registry._MULTIMODAL_MODELS = {
        "Qwen4ExpForConditionalGeneration": ("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")
    }
    vllm_me_config = ModuleType("vllm.model_executor.models.config")
    sentinel_cfg_cls = object()
    vllm_me_config.MODELS_CONFIG_MAP = {"Qwen4ExpForConditionalGeneration": sentinel_cfg_cls}

    vllm_cfg_pkg = ModuleType("vllm.config")
    vllm_cfg_vllm = ModuleType("vllm.config.vllm")
    vllm_cfg_vllm.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset({"Qwen4ExpForConditionalGeneration"})

    @lru_cache
    def default_breakable_cudagraph_architectures():
        return vllm_cfg_vllm.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES

    vllm_cfg_vllm.default_breakable_cudagraph_architectures = default_breakable_cudagraph_architectures

    vllm_cfg_engram = ModuleType("vllm.config.engram")
    vllm_cfg_engram._NGRAM_LAYER_FIELDS = {"Qwen4ExpForConditionalGeneration": "ple_layer_ids"}

    class FakeEngramConfig:
        pass

    vllm_cfg_engram.EngramConfig = FakeEngramConfig

    fake_modules = {
        "huggingface_hub": hf_hub_mod,
        "huggingface_hub.constants": hf_hub_const,
        "transformers": transformers_mod,
        "vllm": vllm_mod,
        "vllm.transformers_utils": vllm_tf_utils,
        "vllm.transformers_utils.config": vllm_tf_config,
        "vllm.model_executor": vllm_me,
        "vllm.model_executor.models": vllm_me_models,
        "vllm.model_executor.models.registry": vllm_me_registry,
        "vllm.model_executor.models.config": vllm_me_config,
        "vllm.config": vllm_cfg_pkg,
        "vllm.config.vllm": vllm_cfg_vllm,
        "vllm.config.engram": vllm_cfg_engram,
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in fake_modules else orig_find_spec(name),
    )

    return root, fake_modules, orig_calls, sentinel_cfg_cls


def test_patch_qwen4_moe_maps_config_and_registries(monkeypatch):
    root, mods, orig_calls, sentinel_cfg_cls = _make_fake_vllm_modules(monkeypatch)
    # Prime the lru_cache before patching to verify cache_clear() is called.
    vllm_cfg_vllm = mods["vllm.config.vllm"]
    assert "Qwen4MoeForConditionalGeneration" not in vllm_cfg_vllm.default_breakable_cudagraph_architectures()

    runpy.run_path(str(root / "vllm_ascend/patch/platform/patch_qwen4_moe.py"))
    runpy.run_path(str(root / "vllm_ascend/patch/platform/patch_engram_config.py"))

    # Check registry aliases
    assert mods["vllm.model_executor.models.registry"]._MULTIMODAL_MODELS["Qwen4MoeForConditionalGeneration"] == (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    )
    assert mods["vllm.model_executor.models.config"].MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"] is (
        sentinel_cfg_cls
    )
    assert "Qwen4MoeForConditionalGeneration" in vllm_cfg_vllm.default_breakable_cudagraph_architectures()
    assert mods["vllm.config.engram"]._NGRAM_LAYER_FIELDS["Qwen4MoeForConditionalGeneration"] == "ple_layer_ids"

    # Check HfConfigParser.parse maps qwen4_moe -> qwen4_exp
    mods["transformers"].PretrainedConfig.config_dict_to_return = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text"},
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    parser = mods["vllm.transformers_utils.config"].HfConfigParser()
    cfg_dict, cfg = parser.parse("/models/Qwen4-35B-A3B", trust_remote_code=True)
    assert cfg_dict["model_type"] == "qwen4_exp"
    assert cfg_dict["text_config"]["model_type"] == "qwen4_exp_text"
    assert cfg_dict["vision_config"]["model_type"] == "qwen4_exp_vision"
    assert cfg.kwargs["name_or_path"] == "/models/Qwen4-35B-A3B"
    assert orig_calls == []

    # Non-qwen4_moe models fall through to original parse
    mods["transformers"].PretrainedConfig.config_dict_to_return = {"model_type": "llama"}
    _, fallback_cfg = parser.parse("/models/Llama", trust_remote_code=False)
    assert fallback_cfg.from_orig is True
    assert len(orig_calls) == 1


def test_patch_qwen4_moe_noop_when_native_qwen4_moe_registered(monkeypatch):
    root, mods, orig_calls, _ = _make_fake_vllm_modules(monkeypatch, with_native_qwen4_moe=True)
    runpy.run_path(str(root / "vllm_ascend/patch/platform/patch_qwen4_moe.py"))

    parser = mods["vllm.transformers_utils.config"].HfConfigParser()
    _, cfg = parser.parse("/models/Qwen4-35B-A3B", trust_remote_code=False)
    assert cfg.from_orig is True
    assert len(orig_calls) == 1
