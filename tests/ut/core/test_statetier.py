#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""Unit tests for StateTier ("Run Exact, Rest Compressed") configuration & kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from vllm.v1.kv_cache_interface import MambaSpec

import vllm_ascend.ascend_config as ascend_config_mod
from vllm_ascend.ascend_config import StateTierConfig, is_statetier_enabled
from vllm_ascend.ops.triton.mamba.statetier import compute_statetier_slab_capacity


def test_statetier_config_validation_and_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """StateTierConfig validates typed fields and rejects unknown keys."""
    assert StateTierConfig().enabled is False
    assert StateTierConfig(enabled=True).enabled is True

    with pytest.raises(ValidationError):
        StateTierConfig(unknown_key=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        StateTierConfig(enabled="not-a-bool")  # type: ignore[arg-type]

    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    assert is_statetier_enabled(None) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config=None)) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": False}})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": True}})) is True

    fake_global = SimpleNamespace(statetier_config=StateTierConfig(enabled=True))
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", fake_global)
    monkeypatch.setattr(ascend_config_mod, "_is_ascend_config_initialized", lambda cfg: cfg is fake_global)
    assert is_statetier_enabled(None) is True


@pytest.mark.parametrize(
    ("num_v_heads", "conv_dim", "r0_stride"),
    [
        (16, 4096, 1_179_648),  # TP=2 (910B4-1): 4 * 294,912 B == 1,179,648 B
        (32, 8192, 2_359_296),  # TP=1 (Ascend A5): 4 * 589,824 B == 2,359,296 B
    ],
)
def test_compute_statetier_slab_capacity_exact_4to1(num_v_heads: int, conv_dim: int, r0_stride: int) -> None:
    """compute_statetier_slab_capacity returns 4:1 packing for both TP=2 and TP=1."""

    class _SizedMambaSpec(MambaSpec):
        @property
        def page_size_bytes(self) -> int:
            return r0_stride

    gdn_spec = _SizedMambaSpec(
        block_size=1152,
        shapes=((3, conv_dim), (num_v_heads, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    ple_spec = _SizedMambaSpec(
        block_size=1152,
        shapes=((9, 8192),),
        dtypes=(torch.bfloat16,),
    )
    group_gdn = SimpleNamespace(layer_names=["model.layers.0.linear_attn"], kv_cache_spec=gdn_spec)
    group_ple = SimpleNamespace(layer_names=["model.layers.0.ple"], kv_cache_spec=ple_spec)
    attn_tensor = SimpleNamespace(layers=["model.layers.3.attn"], block_stride=r0_stride)
    r5_tensor = SimpleNamespace(layers=[f"l{i}.compressed_key_cache" for i in range(10)], block_stride=73_728)
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[group_gdn, group_ple],
        kv_cache_tensors=[attn_tensor, r5_tensor],
    )
    assert compute_statetier_slab_capacity(kv_cfg) == 4  # type: ignore[arg-type]
