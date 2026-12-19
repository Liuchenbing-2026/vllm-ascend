#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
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
"""Unit tests for the FX slice_scatter + copy_ reinplace pass."""

import operator
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.fx as fx
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.compilation.passes.slice_scatter_reinplace import (
    reinplace_slice_scatter_epilogue,
    reinplace_slice_scatter_post_pass,
)


def _compile_with_pass(fn, *, dynamic: bool = False):
    """Compile ``fn`` via ``aot_autograd`` and record before/after FX stats."""
    stats: dict[str, list] = {"before": [], "after": [], "rewritten": []}

    def fw_compiler(gm: fx.GraphModule, example_inputs):
        stats["before"].append([n.target for n in gm.graph.nodes if n.op == "call_function"])
        count = reinplace_slice_scatter_epilogue(gm)
        stats["rewritten"].append(count)
        stats["after"].append([n.target for n in gm.graph.nodes if n.op == "call_function"])
        return gm

    compiled = torch.compile(
        fn,
        backend=aot_autograd(fw_compiler=fw_compiler, keep_inference_input_mutations=True),
        dynamic=dynamic,
    )
    return compiled, stats


def test_reinplace_basic_and_dynamic_symint_slice():
    """MTP hidden buffer pattern ``buf[:n].copy_(y)`` with dynamic ``n``."""

    def fn(buf, x):
        y = x * 2.0 + 1.0
        buf[: x.shape[0]].copy_(y)
        return y + 3.0

    compiled, stats = _compile_with_pass(fn, dynamic=True)
    buf = torch.full((32, 8), -7.0)
    for n in (4, 12, 8, 0):
        x = torch.randn((n, 8))
        ref_buf = buf.clone()
        ref_out = fn(ref_buf, x)
        out = compiled(buf, x)
        torch.testing.assert_close(out, ref_out)
        torch.testing.assert_close(buf, ref_buf)

    # n=4, 12, 8 share one dynamic SymInt graph; n=0 hits PyTorch 0/1 specialization.
    assert stats["rewritten"] == [1, 1]
    assert all(torch.ops.aten.slice_scatter.default in ops for ops in stats["before"])
    assert all(torch.ops.aten.slice_scatter.default not in ops for ops in stats["after"])
    assert all(torch.ops.aten.copy.default not in ops for ops in stats["after"])


def test_reinplace_offset_dim_step_and_cast():
    """Non-zero offset, non-zero dim, step > 1, and dtype cast all reinplace."""

    def fn(buf, x):
        y = x + 1.0
        buf[:, 2:10:2].copy_(y)
        return y.sum()

    compiled, stats = _compile_with_pass(fn)
    buf = torch.full((4, 12), -3.0, dtype=torch.bfloat16)
    x = torch.randn((4, 4), dtype=torch.float32)
    ref_buf = buf.clone()
    ref_out = fn(ref_buf, x)
    out = compiled(buf, x)

    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(buf, ref_buf)
    assert stats["rewritten"] == [1]
    assert torch.ops.aten.slice_scatter.default not in stats["after"][0]


def test_reinplace_preserves_read_before_write_and_intervening_read():
    """Reading ``buf`` before mutation stays exact."""

    def fn(buf, x):
        old_view = buf[: x.shape[0]]
        old_sum = old_view + 10.0
        y = x * 3.0
        buf[: x.shape[0]].copy_(y)
        return old_sum + y

    compiled, stats = _compile_with_pass(fn)
    buf = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    x = torch.randn((6, 4))
    ref_buf = buf.clone()
    ref_out = fn(ref_buf, x)
    out = compiled(buf, x)

    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(buf, ref_buf)
    assert stats["rewritten"] == [1]
    assert torch.ops.aten.slice_scatter.default not in stats["after"][0]


def test_reinplace_self_alias_overlap_keeps_copy_buffer():
    """Views of ``dst`` (slice, split, unbind, ``_unsafe_view``) keep ``aten.copy``."""
    with FakeTensorMode():
        fake_dst = torch.empty((10, 2), dtype=torch.float32)
        fake_copied = torch.empty((4, 2), dtype=torch.float32)

    # 1) Direct slice self-overlap
    graph = fx.Graph()
    dst = graph.placeholder("dst")
    dst.meta["val"] = fake_dst
    src_slice = graph.call_function(torch.ops.aten.slice.Tensor, (dst, 0, 1, 5, 1))
    dst_slice = graph.call_function(torch.ops.aten.slice.Tensor, (dst, 0, 0, 4, 1))
    copied = graph.call_function(torch.ops.aten.copy.default, (dst_slice, src_slice))
    copied.meta["val"] = fake_copied
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, copied, 0, 0, 4, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output(())
    gm = fx.GraphModule({}, graph)

    assert reinplace_slice_scatter_epilogue(gm) == 1
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert torch.ops.aten.slice_scatter.default not in targets
    assert torch.ops.aten.copy.default in targets

    buf = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
    expected = buf.clone()
    expected[:4] = buf[1:5].clone()
    gm(buf)
    torch.testing.assert_close(buf, expected)

    # 2) Container-returning view op: getitem(aten.split.Tensor(dst, 4), 0) -> dst[2:6]
    g_split = fx.Graph()
    dst2 = g_split.placeholder("dst")
    dst2.meta["val"] = fake_dst
    parts = g_split.call_function(torch.ops.aten.split.Tensor, (dst2, 4, 0))
    part0 = g_split.call_function(operator.getitem, (parts, 0))
    dst_slice2 = g_split.call_function(torch.ops.aten.slice.Tensor, (dst2, 0, 2, 6, 1))
    copied2 = g_split.call_function(torch.ops.aten.copy.default, (dst_slice2, part0))
    copied2.meta["val"] = fake_copied
    ss2 = g_split.call_function(torch.ops.aten.slice_scatter.default, (dst2, copied2, 0, 2, 6, 1))
    g_split.call_function(torch.ops.aten.copy_.default, (dst2, ss2))
    g_split.output(())
    gm_split = fx.GraphModule({}, g_split)

    assert reinplace_slice_scatter_epilogue(gm_split) == 1
    split_targets = [n.target for n in gm_split.graph.nodes if n.op == "call_function"]
    assert torch.ops.aten.slice_scatter.default not in split_targets
    assert torch.ops.aten.copy.default in split_targets

    buf2 = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
    exp2 = buf2.clone()
    exp2[2:6] = buf2[:4].clone()
    gm_split(buf2)
    torch.testing.assert_close(buf2, exp2)

    # 3) Unannotated view op: aten._unsafe_view(dst[1:5]) -> dst[:4] must keep copy buffer
    g_unsafe = fx.Graph()
    dst3 = g_unsafe.placeholder("dst")
    dst3.meta["val"] = fake_dst
    s_in = g_unsafe.call_function(torch.ops.aten.slice.Tensor, (dst3, 0, 1, 5, 1))
    u_view = g_unsafe.call_function(torch.ops.aten._unsafe_view.default, (s_in, [4, 2]))
    dst_slice3 = g_unsafe.call_function(torch.ops.aten.slice.Tensor, (dst3, 0, 0, 4, 1))
    copied3 = g_unsafe.call_function(torch.ops.aten.copy.default, (dst_slice3, u_view))
    copied3.meta["val"] = fake_copied
    ss3 = g_unsafe.call_function(torch.ops.aten.slice_scatter.default, (dst3, copied3, 0, 0, 4, 1))
    g_unsafe.call_function(torch.ops.aten.copy_.default, (dst3, ss3))
    g_unsafe.output(())
    gm_unsafe = fx.GraphModule({}, g_unsafe)

    assert reinplace_slice_scatter_epilogue(gm_unsafe) == 1
    unsafe_targets = [n.target for n in gm_unsafe.graph.nodes if n.op == "call_function"]
    assert torch.ops.aten.slice_scatter.default not in unsafe_targets
    assert torch.ops.aten.copy.default in unsafe_targets

    buf3 = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
    exp3 = buf3.clone()
    exp3[:4] = buf3[1:5].clone()
    gm_unsafe(buf3)
    torch.testing.assert_close(buf3, exp3)

    # 4) Container-returning unbind direct self-alias rejected
    g_unbind = fx.Graph()
    dst4 = g_unbind.placeholder("dst")
    dst4.meta["val"] = fake_dst
    rows = g_unbind.call_function(torch.ops.aten.unbind.int, (dst4, 0))
    row0 = g_unbind.call_function(operator.getitem, (rows, 0))
    row0_2d = g_unbind.call_function(torch.ops.aten.unsqueeze.default, (row0, 0))
    ss4 = g_unbind.call_function(torch.ops.aten.slice_scatter.default, (dst4, row0_2d, 0, 0, 1, 1))
    g_unbind.call_function(torch.ops.aten.copy_.default, (dst4, ss4))
    g_unbind.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g_unbind)) == 0


def test_reinplace_runtime_aliased_placeholders_and_expanded_dst():
    """Runtime-aliased placeholders, direct placeholder src, and expanded dst stay sound."""
    with FakeTensorMode():
        fake_dst = torch.empty((8, 2), dtype=torch.float32)
        fake_other_distinct = torch.empty((4, 2), dtype=torch.float32)
        fake_x = torch.empty((4, 2), dtype=torch.float32)
        fake_expanded = torch.zeros((1, 3), dtype=torch.float32).expand(2, 3)

    # 1) Compile-time distinct placeholders called at runtime with other = dst[:4]:
    #    Because the write stays at copy_node (never hoisted to ss), old = clone(other)
    #    still observes the original pre-mutation values.
    g1 = fx.Graph()
    dst = g1.placeholder("dst")
    other = g1.placeholder("other")
    x = g1.placeholder("x")
    dst.meta["val"] = fake_dst
    other.meta["val"] = fake_other_distinct
    x.meta["val"] = fake_x
    fresh = g1.call_function(torch.ops.aten.add.Tensor, (x, 0.0))
    with FakeTensorMode():
        fake_fresh = torch.empty((4, 2), dtype=torch.float32)
    fresh.meta["val"] = fake_fresh
    ss = g1.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    old = g1.call_function(torch.ops.aten.clone.default, (other,))
    g1.call_function(torch.ops.aten.copy_.default, (dst, ss))
    g1.output((old,))
    gm1 = fx.GraphModule({}, g1)

    assert reinplace_slice_scatter_epilogue(gm1) == 1
    buf = torch.zeros((8, 2))
    x_val = torch.full((4, 2), 9.0)
    (out_old,) = gm1(buf, buf[:4], x_val)
    torch.testing.assert_close(out_old, torch.zeros((4, 2)))
    torch.testing.assert_close(buf[:4], x_val)

    # 2) Direct placeholder ss_src (could alias dst at runtime without guards) is rejected
    g2 = fx.Graph()
    dst2 = g2.placeholder("dst")
    src_p = g2.placeholder("src_p")
    dst2.meta["val"] = fake_dst
    src_p.meta["val"] = fake_x
    ss2 = g2.call_function(torch.ops.aten.slice_scatter.default, (dst2, src_p, 0, 0, 4, 1))
    g2.call_function(torch.ops.aten.copy_.default, (dst2, ss2))
    g2.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g2)) == 0

    # 3) Missing dst metadata is conservatively rejected
    g3 = fx.Graph()
    dst3 = g3.placeholder("dst")
    x3 = g3.placeholder("x")
    fresh3 = g3.call_function(torch.ops.aten.add.Tensor, (x3, 1.0))
    ss3 = g3.call_function(torch.ops.aten.slice_scatter.default, (dst3, fresh3, 0, 0, 4, 1))
    g3.call_function(torch.ops.aten.copy_.default, (dst3, ss3))
    g3.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g3)) == 0

    # 4) Expanded (internally overlapping) dst is rejected to preserve PyTorch error semantics
    g4 = fx.Graph()
    dst4 = g4.placeholder("dst")
    x4 = g4.placeholder("x")
    dst4.meta["val"] = fake_expanded
    x4.meta["val"] = torch.empty((1, 3), dtype=torch.float32)
    fresh4 = g4.call_function(torch.ops.aten.add.Tensor, (x4, 1.0))
    fresh4.meta["val"] = x4.meta["val"]
    ss4 = g4.call_function(torch.ops.aten.slice_scatter.default, (dst4, fresh4, 0, 0, 1, 1))
    g4.call_function(torch.ops.aten.copy_.default, (dst4, ss4))
    g4.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g4)) == 0

    # 5) Intervening mutation of ANY other placeholder between ss and copy_ is rejected
    #    (prevents corrupting dst's untouched tail if other aliases dst at runtime)
    g5 = fx.Graph()
    dst5 = g5.placeholder("dst")
    other5 = g5.placeholder("other")
    x5 = g5.placeholder("x")
    dst5.meta["val"] = fake_dst
    other5.meta["val"] = fake_other_distinct
    x5.meta["val"] = fake_x
    fresh5 = g5.call_function(torch.ops.aten.add.Tensor, (x5, 1.0))
    fresh5.meta["val"] = fake_x
    ss5 = g5.call_function(torch.ops.aten.slice_scatter.default, (dst5, fresh5, 0, 0, 4, 1))
    g5.call_function(torch.ops.aten.fill_.Scalar, (other5, 7.0))
    g5.call_function(torch.ops.aten.copy_.default, (dst5, ss5))
    g5.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g5)) == 0

    # 6) Mismatched src shape (broadcastable for copy_ but illegal for slice_scatter) is rejected
    g6 = fx.Graph()
    dst6 = g6.placeholder("dst")
    x6 = g6.placeholder("x")
    dst6.meta["val"] = fake_dst
    with FakeTensorMode():
        fake_1row = torch.empty((1, 2), dtype=torch.float32)
    x6.meta["val"] = fake_1row
    fresh6 = g6.call_function(torch.ops.aten.add.Tensor, (x6, 1.0))
    fresh6.meta["val"] = fake_1row
    ss6 = g6.call_function(torch.ops.aten.slice_scatter.default, (dst6, fresh6, 0, 0, 4, 1))
    g6.call_function(torch.ops.aten.copy_.default, (dst6, ss6))
    g6.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g6)) == 0


def test_reinplace_ignores_opaque_script_object_placeholders():
    """``FakeScriptObject`` placeholders (e.g. vLLM custom-op handles) do not pollute alias sets."""
    from torch._library.fake_class_registry import FakeScriptObject

    with FakeTensorMode():
        fake_dst = torch.empty((8, 2), dtype=torch.float32)
        fake_x = torch.empty((4, 2), dtype=torch.float32)
        fake_fresh = torch.empty((4, 2), dtype=torch.float32)

    opaque_val = FakeScriptObject.__new__(FakeScriptObject)
    graph = fx.Graph()
    opaque = graph.placeholder("opaque_handle")
    dst = graph.placeholder("dst")
    x = graph.placeholder("x")
    opaque.meta["val"] = opaque_val
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    # Simulate an unrelated custom op consuming the opaque handle before slice_scatter.
    graph.call_function(lambda h, t: t, (opaque, x))
    fresh = graph.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    fresh.meta["val"] = fake_fresh
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output((fresh,))
    gm = fx.GraphModule({}, graph)

    assert reinplace_slice_scatter_epilogue(gm) == 1
    assert not any(n.target is torch.ops.aten.slice_scatter.default for n in gm.graph.nodes)


def test_reinplace_skips_unsafe_graphs():
    """Safety guards reject multi-user ss, chained ss, dst double-mutation, and src mutation."""
    with FakeTensorMode():
        fake_dst = torch.empty((8, 2), dtype=torch.float32)
        fake_x = torch.empty((4, 2), dtype=torch.float32)

    # 1) slice_scatter has another user (returned in output)
    g1 = fx.Graph()
    dst = g1.placeholder("dst")
    x = g1.placeholder("x")
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    fresh = g1.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    ss = g1.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    g1.call_function(torch.ops.aten.copy_.default, (dst, ss))
    g1.output((ss,))
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g1)) == 0

    # 2) Chained slice_scatter (base of outer ss is inner ss, not placeholder dst)
    g2 = fx.Graph()
    dst = g2.placeholder("dst")
    x = g2.placeholder("x")
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    f1 = g2.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    f2 = g2.call_function(torch.ops.aten.add.Tensor, (x, 2.0))
    ss1 = g2.call_function(torch.ops.aten.slice_scatter.default, (dst, f1, 0, 0, 4, 1))
    ss2 = g2.call_function(torch.ops.aten.slice_scatter.default, (ss1, f2, 0, 4, 8, 1))
    g2.call_function(torch.ops.aten.copy_.default, (dst, ss2))
    g2.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g2)) == 0

    # 3) Intervening mutation of dst
    g3 = fx.Graph()
    dst = g3.placeholder("dst")
    x = g3.placeholder("x")
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    fresh = g3.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    ss = g3.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    g3.call_function(torch.ops.aten.zero_.default, (dst,))
    g3.call_function(torch.ops.aten.copy_.default, (dst, ss))
    g3.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g3)) == 0

    # 4) Intervening mutation of src between ss and copy_
    g4 = fx.Graph()
    dst = g4.placeholder("dst")
    x = g4.placeholder("x")
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    fresh = g4.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    ss = g4.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 4, 1))
    g4.call_function(torch.ops.aten.zero_.default, (fresh,))
    g4.call_function(torch.ops.aten.copy_.default, (dst, ss))
    g4.output(())
    assert reinplace_slice_scatter_epilogue(fx.GraphModule({}, g4)) == 0


def test_reinplace_cross_buffer_sibling_view_safety():
    """When ``buf1`` copies ``buf2`` and ``buf2`` is also mutated, both stay exact."""

    def fn(buf1, buf2, x):
        n = x.shape[0]
        buf1[:n].copy_(buf2[:n])
        buf2[:n].copy_(x + 1.0)
        return x + 1.0

    compiled, stats = _compile_with_pass(fn)
    buf1 = torch.zeros((16, 4))
    buf2 = torch.full((16, 4), 9.0)
    x = torch.full((5, 4), 2.0)
    ref1, ref2 = buf1.clone(), buf2.clone()
    fn(ref1, ref2, x)
    compiled(buf1, buf2, x)
    torch.testing.assert_close(buf1, ref1)
    torch.testing.assert_close(buf2, ref2)
    # First epilogue (buf1) has no intervening mutation and is reinplaced; the
    # second epilogue (buf2) sees buf1's copy_ between ss2 and copy_(buf2) and
    # conservatively stays intact in case buf1/buf2 alias at runtime.
    assert stats["rewritten"] == [1]


def test_post_pass_wrapper_and_compiler_interface_wiring():
    """Verify ``reinplace_slice_scatter_post_pass``, ``_configure_backend``, and ``compile_factors``."""
    from tests.ut.compilation.test_compiler_interface import _configure_backend

    # _configure_backend wires post_grad_custom_post_pass when supported on config
    config_with_hook = SimpleNamespace(post_grad_custom_post_pass=None)
    captured = {}

    def record_options(cfg, payload):
        captured.update(payload["options"])

    ascend_cfg = SimpleNamespace(enable_static_kernel=False, enable_super_kernel=False)
    vllm_cfg = SimpleNamespace()
    _configure_backend(config_with_hook, ascend_cfg, vllm_cfg, record_options)
    assert captured["post_grad_custom_post_pass"] is reinplace_slice_scatter_post_pass

    # Config without post_grad_custom_post_pass attribute omits the option cleanly
    captured_legacy = {}
    _configure_backend(SimpleNamespace(), ascend_cfg, vllm_cfg, lambda _, p: captured_legacy.update(p["options"]))
    assert "post_grad_custom_post_pass" not in captured_legacy

    # compile_factors includes reinplace_slice_scatter to invalidate stale AOT caches
    from vllm_ascend.compilation.compiler_interface import AscendCompiler

    compiler = AscendCompiler()
    fake_ascend_cfg = SimpleNamespace(
        ascend_compilation_config=SimpleNamespace(
            enable_npugraph_ex=True,
            enable_static_kernel=False,
            enable_super_kernel=False,
        )
    )
    with (
        patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=fake_ascend_cfg),
        patch("vllm_ascend.compilation.compiler_interface.torch_npu", SimpleNamespace(__version__="2.9.0")),
    ):
        factors = compiler.compile_factors(vllm_cfg)
    assert factors["reinplace_slice_scatter"] is True

    # post_pass wrapper mutates and returns the same GraphModule
    with FakeTensorMode():
        fake_dst = torch.empty((8, 2), dtype=torch.float32)
        fake_x = torch.empty((2, 2), dtype=torch.float32)

    graph = fx.Graph()
    dst = graph.placeholder("dst")
    x = graph.placeholder("x")
    dst.meta["val"] = fake_dst
    x.meta["val"] = fake_x
    fresh = graph.call_function(torch.ops.aten.add.Tensor, (x, 1.0))
    with FakeTensorMode():
        fake_fresh_2 = torch.empty((2, 2), dtype=torch.float32)
    fresh.meta["val"] = fake_fresh_2
    ss = graph.call_function(torch.ops.aten.slice_scatter.default, (dst, fresh, 0, 0, 2, 1))
    graph.call_function(torch.ops.aten.copy_.default, (dst, ss))
    graph.output(())
    gm = fx.GraphModule({}, graph)
    assert reinplace_slice_scatter_post_pass(gm, None, None) is gm
    assert not any(n.target is torch.ops.aten.slice_scatter.default for n in gm.graph.nodes)
