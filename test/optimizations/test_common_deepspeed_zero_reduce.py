# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared DeepSpeed ZeRO-2 sharded reduction, ScaledPack and NormOverlap."""

from __future__ import annotations

import gc
import sys
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.optimizations.common.deepspeed import (  # noqa: E402
    zero_fused as fused,
    zero_norm,
    zero_reduce,
)


def _transfer_cpu(src, dst, meta, scale, rounded, reverse, **kwargs):
    del kwargs
    for left, right, count in meta.tolist():
        if reverse:
            left, right = right, left
        value = src[left : left + count]
        if rounded:
            value = (value.float() * scale).to(src.dtype)
        dst[right : right + count].copy_(value)


class _FakeKernel:
    def __getitem__(self, grid):
        del grid
        return _transfer_cpu


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("rank", [0, 1, 3])
@pytest.mark.parametrize("limit", [9, 5000])
def test_scaled_pack_route_and_owner_results(monkeypatch, world, rank, limit):
    ranges = [(0, 4111, 0), (4111, 7, 1), (4118, 4099, 0), (8217, 2, 3)]
    torch.manual_seed(11)
    peers = [torch.randn(8219).to(torch.bfloat16) for _ in range(world)]
    source = peers[rank].clone()
    plan = fused.sparse_plan(ranges, world, limit)
    assert plan is not None

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setitem(
        sys.modules,
        "turbo_physai.optimizations.common.deepspeed.zero_kernels",
        types.SimpleNamespace(transfer_kernel=_FakeKernel()),
    )
    monkeypatch.setattr(fused.dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(fused.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(fused.dist, "get_global_rank", lambda group, owner: owner + 20)

    buffers = {}

    def staging(device, dtype, count):
        key = (device, dtype, count)
        return buffers.setdefault(key, torch.empty(count, dtype=dtype))

    expected = source.clone()
    calls = []

    def fake_reduce(value, dst, group, async_op):
        del group
        chunk = plan[len(calls)]
        assert dst == chunk.owner + 20 and async_op
        packed = []
        for peer in peers:
            if chunk.direct is not None:
                packed.append(peer[chunk.direct : chunk.direct + chunk.count].div(world))
            else:
                item = torch.empty(chunk.count, dtype=peer.dtype)
                _transfer_cpu(peer, item, torch.tensor(chunk.rows), 1 / world, True, False)
                packed.append(item)
        torch.testing.assert_close(value, packed[rank], rtol=0, atol=0)
        calls.append(dst)
        result = torch.stack(packed).float().sum(0).to(value.dtype)
        if rank == chunk.owner:
            if chunk.direct is not None:
                expected[chunk.direct : chunk.direct + chunk.count] = result
            else:
                _transfer_cpu(result, expected, torch.tensor(chunk.rows), 1, False, True)

        def wait():
            value.copy_(
                result if rank == chunk.owner else torch.full_like(value, -777)
            )

        return types.SimpleNamespace(wait=wait)

    monkeypatch.setattr(fused.dist, "reduce", fake_reduce)
    state = fused.ScaledPack()
    assert state.run(
        source,
        ranges,
        group="g",
        dtype=source.dtype,
        max_elements=limit,
        staging_buffer=staging,
    )
    assert len(calls) == len(plan)
    for left, count, owner in ranges:
        if rank == owner:
            torch.testing.assert_close(
                source[left : left + count],
                expected[left : left + count],
                rtol=0,
                atol=0,
            )
    assert all(isinstance(v, tuple) or v is None for v in state.plans.values())
    assert state.metadata_bytes <= 32 * 1024**2


def test_plan_guards_and_cpu_fallback_without_triton(monkeypatch):
    assert fused.sparse_plan([(0, 8, 0), (8, 8, 1)], 2, 8) is None
    assert fused.sparse_plan([], 8, 8) is None
    assert fused.tile_rows([(3, 7, 4099)]) == ((3, 7, 4096), (4099, 4103, 3))
    assert zero_norm.norm_rows((0, 4099, 1)) == ((1, 0, 4096), (1, 4096, 3), (2, 0, 1))

    monkeypatch.setattr(fused.dist, "get_world_size", lambda group: 8)
    assert not fused.ScaledPack().run(
        torch.ones(12, dtype=torch.bfloat16),
        [(0, 12, 0)],
        group=None,
        dtype=torch.bfloat16,
        max_elements=8,
        staging_buffer=None,
    )


class _FakeStream:
    device = torch.device("cpu")

    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


class _FakeOptimizer:
    model_parallel_rank = 0
    is_gradient_accumulation_boundary = False

    def __init__(self):
        self.params = [types.SimpleNamespace(), types.SimpleNamespace()]
        self.accumulated = [torch.zeros(2), torch.zeros(1)]
        self.averaged_gradients = None

    def get_flat_partition(
        self,
        tensor_list,
        first_offset,
        partition_size,
        dtype,
        device,
        param_group_idx,
        return_tensor_list=False,
    ):
        del tensor_list, first_offset, partition_size, dtype, device, param_group_idx, return_tensor_list
        return [g.clone() for g in self.accumulated]

    def independent_gradient_partition_epilogue(self):
        boundary = self.is_gradient_accumulation_boundary
        if boundary() if callable(boundary) else boundary:
            self.averaged_gradients = self.get_flat_partition(
                self.params, 0, 3, torch.float32, "cpu", 0, return_tensor_list=True
            )

    def zero_grad(self, set_to_none=True):
        del set_to_none
        self.averaged_gradients = None
        self.accumulated = [torch.zeros(2), torch.zeros(1)]


@pytest.mark.parametrize("acc", [1, 4])
def test_norm_overlap_boundary_peek_and_cleanup(monkeypatch, acc):
    fake_utils = types.ModuleType("deepspeed.runtime.utils")
    fake_utils.is_model_parallel_parameter = lambda p: False
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.utils", fake_utils)

    stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)

    optimizer = _FakeOptimizer()
    state = zero_norm.NormOverlap(optimizer)
    state.stream = stream
    prepared = []

    def fake_compute(grads):
        total_sq = sum(g.double().square().sum() for g in grads)
        prepared.append(float(total_sq))
        return total_sq.float(), torch.isfinite(total_sq), object()

    monkeypatch.setattr(state, "compute", fake_compute)
    state.install()

    for index in range(acc):
        for g in optimizer.accumulated:
            g.add_(1)
        is_last = index == acc - 1
        # Exercise both boolean and DeepSpeed 0.19.7 callable forms.
        optimizer.is_gradient_accumulation_boundary = (
            (lambda flag=is_last: flag) if acc == 4 else is_last
        )
        optimizer.independent_gradient_partition_epilogue()
        assert len(prepared) == int(is_last)

    result = optimizer.averaged_gradients
    assert state.peek_overflow(result).item() is False
    assert state.take(result, list(optimizer.params)) is None  # identity mismatch
    assert state.take(result, optimizer.params).item() == pytest.approx(3 * acc**2)
    assert state.take(result, optimizer.params) is None  # consume once

    # Reentrant epilogue waits on previous event before reusing allocations.
    optimizer.independent_gradient_partition_epilogue()
    previous = next(iter(state.pending.values()))[4]
    optimizer.independent_gradient_partition_epilogue()
    assert previous in stream.waited

    ref = weakref.ref(optimizer.averaged_gradients[0])
    optimizer.zero_grad()
    del result
    gc.collect()
    assert not state.pending and ref() is None


def test_reduce_by_owner_balanced_and_skewed_routes(monkeypatch):
    zero_reduce._staging.clear()
    # Balanced route -> reduce_scatter_tensor
    rs_calls = []
    monkeypatch.setattr(zero_reduce.dist, "get_world_size", lambda g: 2)
    monkeypatch.setattr(zero_reduce.dist, "get_rank", lambda g: 0)
    monkeypatch.setattr(zero_reduce.dist, "get_global_rank", lambda g, r: r)

    def fake_rs(output, packed, group, async_op):
        del group, async_op
        rs_calls.append((output.numel(), packed.numel()))
        output.copy_(packed[: output.numel()] * 2.0)
        return types.SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(zero_reduce.dist, "reduce_scatter_tensor", fake_rs)
    t0 = torch.tensor([1.0, 2.0])
    t1 = torch.tensor([3.0, 4.0])
    zero_reduce.reduce_by_owner([t0, t1], [0, 1], group="dp", dtype=torch.float32)
    assert rs_calls == [(2, 4)]
    torch.testing.assert_close(t0, torch.tensor([2.0, 4.0]))

    # Skewed route (1 owner among 4 ranks) -> directed reduce
    reduce_calls = []
    monkeypatch.setattr(zero_reduce.dist, "get_world_size", lambda g: 4)
    monkeypatch.setattr(zero_reduce.dist, "get_rank", lambda g: 0)

    def fake_reduce(tensor, dst, group, async_op):
        del group, async_op
        reduce_calls.append((dst, tensor.numel()))
        tensor.mul_(4.0)
        return types.SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(zero_reduce.dist, "reduce", fake_reduce)
    s0 = torch.tensor([2.0, 4.0])
    zero_reduce.reduce_by_owner(
        [s0], [0], group="dp", dtype=torch.float32, divide=True
    )
    assert reduce_calls == [(0, 2)]
    torch.testing.assert_close(s0, torch.tensor([2.0, 4.0]))
