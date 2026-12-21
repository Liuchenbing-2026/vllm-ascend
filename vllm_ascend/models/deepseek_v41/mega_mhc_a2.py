# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Atlas A2 direct AscendC MegaMHC wrapper for DeepSeek V4.1."""

from __future__ import annotations

import torch

import vllm_ascend.envs as envs_ascend
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

_MAX_KERNEL_M = 64
_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_DUMMY_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def is_mega_mhc_a2_available() -> bool:
    """Return True if the Atlas A2 MegaMHC custom op is enabled and registered."""
    if envs_ascend.VLLM_ASCEND_DISABLE_MEGA_MHC_A2:
        return False
    if get_ascend_device_type() != AscendDeviceType.A2:
        return False
    try:
        enable_custom_op()
    except Exception:
        return False
    return hasattr(torch.ops._C_ascend, "mega_mhc_a2")


def _get_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else 0
    ws = _WS_CACHE.get(idx)
    if ws is None:
        ws_partial = torch.empty((_MAX_KERNEL_M, 40, 32), dtype=torch.float32, device=device)
        ws_y_ss = torch.empty((40, _MAX_KERNEL_M), dtype=torch.float32, device=device)
        ws = (ws_partial, ws_y_ss)
        _WS_CACHE[idx] = ws
    return ws


def _get_dummies(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else 0
    dummies = _DUMMY_CACHE.get(idx)
    if dummies is None:
        dx = torch.empty((1, 5120), dtype=torch.bfloat16, device=device)
        dp = torch.empty((1, 4), dtype=torch.float32, device=device)
        dc = torch.empty((1, 4, 4), dtype=torch.float32, device=device)
        dummies = (dx, dp, dc)
        _DUMMY_CACHE[idx] = dummies
    return dummies


def pack_hc_fn_a2(hc_fn: torch.Tensor) -> torch.Tensor:
    """Repack [24, 20480] FP32 hc_fn into [40, 4, 24, 128] FP32 contiguous layout."""
    if hc_fn.device.type == "npu":
        _get_workspace(hc_fn.device)
        _get_dummies(hc_fn.device)
    return hc_fn.detach().float().view(24, 4, 40, 128).permute(2, 1, 0, 3).contiguous()


def _new_outputs(
    residual: torch.Tensor,
    do_hc_post: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = residual.shape[0]
    dev = residual.device
    new_residual = (
        torch.empty_like(residual, memory_format=torch.contiguous_format)
        if do_hc_post
        else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    )
    return (
        new_residual,
        torch.empty((num_tokens, 5120), dtype=torch.bfloat16, device=dev),
        torch.empty((num_tokens, 4), dtype=torch.float32, device=dev),
        torch.empty((num_tokens, 4, 4), dtype=torch.float32, device=dev),
        torch.empty((num_tokens, 4), dtype=torch.float32, device=dev),
    )


@torch.library.custom_op("vllm_ascend::dsv41_mega_mhc_a2_dispatch", mutates_args=())
def mega_mhc_a2_dispatch(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    hc_fn_orig: torch.Tensor,
    hc_fn_packed: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    do_hc_post: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch to the fused A2 MegaMHC kernel for small M, else CANN ops."""
    num_tokens = residual.shape[0]
    dev = residual.device
    max_m = min(max(envs_ascend.VLLM_ASCEND_MEGA_MHC_A2_MAX_M, 0), _MAX_KERNEL_M)
    if 0 < num_tokens <= max_m:
        ws_partial, ws_y_ss = _get_workspace(dev)
        dx, dp, dc = _get_dummies(dev)
        x_in = x.contiguous() if do_hc_post else dx
        p_in = post_mix.contiguous() if do_hc_post else dp
        c_in = comb_mix.contiguous() if do_hc_post else dc
        new_residual, y_norm, new_post, new_comb, new_pre = _new_outputs(residual, do_hc_post)
        torch.ops._C_ascend.mega_mhc_a2(
            x_in,
            residual.contiguous(),
            pre_mix.contiguous(),
            p_in,
            c_in,
            hc_fn_packed,
            hc_scale.contiguous(),
            hc_base.contiguous(),
            gamma.contiguous(),
            ws_partial,
            ws_y_ss,
            new_residual,
            y_norm,
            new_post,
            new_comb,
            new_pre,
            float(norm_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            bool(do_hc_post),
        )
        return new_residual, y_norm, new_post, new_comb, new_pre

    import torch_npu

    if do_hc_post:
        res = torch.ops._C_ascend.npu_hc_post(
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post_mix.unsqueeze(0),
            comb_mix.unsqueeze(0),
        ).squeeze(0)
    else:
        res = residual
    y, new_post, new_comb, new_pre = torch.ops._C_ascend.npu_hc_pre_v3(
        res,
        hc_fn_orig,
        hc_scale,
        hc_base,
        pre_mix,
        hc_mult=4,
        hc_sinkhorn_iters=int(sinkhorn_iters),
        norm_eps=float(norm_eps),
        hc_eps=float(hc_eps),
    )
    y_norm = torch_npu.npu_rms_norm(y, gamma, epsilon=float(norm_eps))[0]
    new_residual = res if do_hc_post else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    return new_residual, y_norm, new_post, new_comb, new_pre


@mega_mhc_a2_dispatch.register_fake
def _fake_mega_mhc_a2_dispatch(
    x,
    residual,
    pre_mix,
    post_mix,
    comb_mix,
    hc_fn_orig,
    hc_fn_packed,
    hc_scale,
    hc_base,
    gamma,
    norm_eps,
    hc_eps,
    sinkhorn_iters,
    do_hc_post,
):
    return _new_outputs(residual, do_hc_post)
