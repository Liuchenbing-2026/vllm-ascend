# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP shares the target embedding under PP unless the checkpoint ships its own."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import PPMissingLayer, get_pp_missing_layer_names, is_pp_missing_parameter
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import mtp as mtp_module
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode import target_embed_utils
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


def _draft_pp_context(pp_size):
    if vllm_version_is("0.35.0"):
        return patch.object(eagle_utils, "in_single_pp_stage", return_value=pp_size > 1)
    return nullcontext()


@pytest.fixture
def mtp():
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1, n_routed_experts=0)
    model.is_rot_weight_used = False
    model.model = nn.Module()
    model.model.mtp_start_layer_idx = 45
    model.model.num_mtp_layers = 1
    model.model.embed_tokens = nn.Embedding(8, 4)
    model.model.embed_tokens.weight.data.fill_(float("nan"))
    layer = nn.Module()
    layer.enorm = nn.LayerNorm(4, bias=False)
    model.model.layers = nn.ModuleDict({"45": layer})
    with patch.object(mtp_module, "fused_moe_make_expert_params_mapping", return_value=[]):
        yield model


def _mtp_weight():
    return "model.layers.45.enorm.weight", torch.ones(4)


def _free_unused_weights(mtp, target, pp_size):
    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.model = mtp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    if pp_size > 1:
        spec._target_pp_group = SimpleNamespace(world_size=pp_size, is_last_rank=True, is_first_rank=False)
        stage = patch.object(target_embed_utils, "in_single_pp_stage", return_value=True)
    else:
        spec._target_pp_group = None
        stage = nullcontext()
    with stage:
        spec.free_unused_weights(SimpleNamespace(model=target, lm_head=nn.Linear(4, 8, bias=False)))


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_loads_checkpoint_embedding_on_last_pp_stage(mtp, prefix):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([(prefix + "embed_tokens.weight", embedding), _mtp_weight()])
    assert "model.embed_tokens.weight" not in loaded
    assert not mtp.has_own_embed_tokens
    assert mtp.model.embed_tokens is None
    assert "model.embed_tokens.weight" not in dict(mtp.named_parameters())
    target_embed = nn.Embedding.from_pretrained(embedding)
    target = SimpleNamespace(embed_tokens=target_embed)
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed
    _free_unused_weights(mtp, target, pp_size=2)
    assert target.embed_tokens is target_embed
    assert mtp.model.embed_tokens is target_embed


def test_no_pp_reuses_equal_target_embedding(mtp):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    assert loaded == set(dict(mtp.named_parameters()))
    target_embed = nn.Embedding.from_pretrained(embedding)
    target = SimpleNamespace(embed_tokens=target_embed)
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target_embed
    _free_unused_weights(mtp, target, pp_size=1)
    assert target.embed_tokens is target_embed


def test_missing_checkpoint_embedding_is_rejected_without_target_copy(mtp):
    mtp.load_weights([_mtp_weight()])
    assert not mtp.has_own_embed_tokens
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    with (
        _draft_pp_context(2),
        pytest.raises(RuntimeError, match="needs the target input embedding"),
    ):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)


@pytest.mark.parametrize("shared_first", [False, True])
def test_mtp_specific_embedding_takes_precedence(mtp, shared_first):
    shared = "model.embed_tokens.weight", torch.ones(8, 4)
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    weights = [shared, own] if shared_first else [own, shared]
    mtp.load_weights([*weights, _mtp_weight()])
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])
    assert mtp.has_own_embed_tokens
    # Under PP > 1 last stage, free_unused_weights releases the unused target copy
    # even while running inside single_pp_stage().
    target_inner = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(shared[1]))
    _free_unused_weights(mtp, target_inner, pp_size=2)
    assert isinstance(target_inner.embed_tokens, PPMissingLayer)
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])


def test_release_prunes_pp_missing_cache_and_reload_metadata(mtp):
    shared = "model.embed_tokens.weight", torch.ones(8, 4)
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    mtp.load_weights([*shared, own, _mtp_weight()])

    class _TargetInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding.from_pretrained(torch.ones(8, 4))

    class _TargetModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _TargetInner()
            self.lm_head = nn.Linear(4, 8, bias=False)

    target_model = _TargetModel()
    target_model._required_params = {"model.embed_tokens.weight", "model.lm_head.weight"}
    target_model._ckpt_param_names = frozenset({"model.embed_tokens.weight", "model.lm_head.weight"})
    # Populate the cached PP-missing prefixes before releasing the embedding.
    assert get_pp_missing_layer_names(target_model.model) == []

    spec = AscendMTPSpeculator.__new__(AscendMTPSpeculator)
    spec.model = mtp
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(tie_word_embeddings=False)),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    spec._target_pp_group = SimpleNamespace(world_size=2, is_last_rank=True, is_first_rank=False)
    with patch.object(target_embed_utils, "in_single_pp_stage", return_value=True):
        spec.free_unused_weights(target_model)

    assert isinstance(target_model.model.embed_tokens, PPMissingLayer)
    assert is_pp_missing_parameter("embed_tokens.weight", target_model.model) is True
    assert get_pp_missing_layer_names(target_model.model) == ["embed_tokens."]
    assert target_model._required_params == {"model.lm_head.weight"}
    assert target_model._ckpt_param_names == frozenset({"model.lm_head.weight"})


def test_embedding_does_not_hide_missing_mtp_layer(mtp):
    with pytest.raises(ValueError, match="layer 45 weights missing"):
        mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])
