# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import pytest
import torch

try:
    import torch_npu  # noqa: F401
    from vllm.triton_utils import HAS_TRITON

    _HAS_NPU = torch.npu.is_available() and HAS_TRITON
except Exception:
    _HAS_NPU = False

pytestmark = pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU with Triton")


@pytest.mark.parametrize("num_rows", [6, 36, 492, 4096])
@pytest.mark.parametrize("write_shared", [False, True])
def test_build_allgather_moe_lora_indices_npu(num_rows: int, write_shared: bool) -> None:
    import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

    device = torch.device("npu")
    top_k = 6
    num_tokens = (num_rows + top_k - 1) // top_k
    num_experts = 48
    ep_offset = 48
    expanded = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
    active_count = max(1, num_rows // 2)
    expanded[:active_count] = torch.randperm(active_count, dtype=torch.int32, device=device)
    topk_ids = torch.randint(ep_offset, ep_offset + num_experts, (num_rows,), dtype=torch.int32, device=device)
    token_lora = torch.randint(-1, 2, (num_tokens,), dtype=torch.int64, device=device)
    adapter_enabled = torch.tensor([1, 0], dtype=torch.int32, device=device)

    buf = torch.full((num_rows * 6,), -1, dtype=torch.int64, device=device)
    expert_out = buf[:num_rows]
    lora_out = buf[num_rows : 2 * num_rows]
    per_expert_out = buf[2 * num_rows : 3 * num_rows]
    shared_out = buf[3 * num_rows : 4 * num_rows]
    expand_2x_out = buf[4 * num_rows : 6 * num_rows]

    torch.ops.vllm.build_allgather_moe_lora_indices(
        expanded,
        topk_ids,
        token_lora,
        adapter_enabled,
        expert_out,
        lora_out,
        per_expert_out,
        shared_out,
        expand_2x_out,
        top_k,
        ep_offset,
        num_experts,
        write_shared,
        True,
        False,
    )

    exp_cpu = expanded.cpu()
    topk_cpu = topk_ids.cpu()
    tok_lora_cpu = token_lora.cpu()
    ref_e = torch.full((num_rows,), -1, dtype=torch.int64)
    ref_l = torch.full((num_rows,), -1, dtype=torch.int64)
    ref_comb = torch.full((num_rows,), -1, dtype=torch.int64)
    ref_sh = torch.full((num_rows,), -1, dtype=torch.int64)
    ref_2x = torch.full((2 * num_rows,), -1, dtype=torch.int64)
    for i in range(num_rows):
        dst = int(exp_cpu[i].item())
        if 0 <= dst < num_rows:
            e = int(topk_cpu[i].item()) - ep_offset
            l_id = int(tok_lora_cpu[min(i // top_k, num_tokens - 1)].item())
            ref_e[dst] = e
            ref_l[dst] = l_id
            if l_id == 0 and 0 <= e < num_experts:
                c = l_id * num_experts + e
                ref_comb[dst] = c
                if write_shared:
                    ref_sh[dst] = l_id
                ref_2x[2 * dst] = 2 * c
                ref_2x[2 * dst + 1] = 2 * c + 1

    assert torch.equal(expert_out.cpu(), ref_e)
    assert torch.equal(lora_out.cpu(), ref_l)
    assert torch.equal(per_expert_out.cpu(), ref_comb)
    if write_shared:
        assert torch.equal(shared_out.cpu(), ref_sh)
    assert torch.equal(expand_2x_out.cpu(), ref_2x)
