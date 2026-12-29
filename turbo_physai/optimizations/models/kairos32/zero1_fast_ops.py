# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Kairos ZeRO-1/2 bucket settings and communication scheduling."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import os
from typing import Any


def accelerator_zero1_buckets_wrapper(original: Any, options: Mapping[str, Any]):
    reduce_size = int(options.get("bucket_size", 200_000_000))
    gather_size = int(options.get("allgather_bucket_size", 5_000_000_000))

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        state = getattr(self, "state", None)
        ds_plugin = getattr(state, "deepspeed_plugin", None)
        ds_cfg = getattr(ds_plugin, "deepspeed_config", None)
        if isinstance(ds_cfg, dict):
            zero_cfg = ds_cfg.get("zero_optimization")
            if isinstance(zero_cfg, dict):
                stage = zero_cfg.get("stage")
                override = os.getenv("KAIROS_ZERO_STAGE", "").strip()
                if override:
                    if override not in ("1", "2"):
                        raise ValueError("KAIROS_ZERO_STAGE must be 1 or 2")
                    stage = ds_plugin.zero_stage = zero_cfg["stage"] = int(override)
                if stage not in (1, 2):
                    return result
                if stage == 2:
                    ds_cfg["communication_data_type"] = "bf16"
                    # Partitioned gradients are reduced on every backward.
                    # Accelerate must not enter DeepSpeedEngine.no_sync().
                    self.gradient_state.plugin_kwargs["sync_each_batch"] = True
                # Accelerate can drop inline ZeRO keys before Accelerator.__init__.
                # Set them before prepare() builds the DeepSpeed engine.
                zero_cfg.update(
                    overlap_comm=os.getenv("KAIROS_DS_OVERLAP_COMM", "1") == "1",
                    contiguous_gradients=os.getenv("KAIROS_DS_CONTIGUOUS_GRADS", "0")
                    == "1",
                    reduce_scatter=os.getenv("KAIROS_DS_REDUCE_SCATTER", "1") == "1",
                    allgather_partitions=True,
                    reduce_bucket_size=int(
                        os.getenv("KAIROS_DS_REDUCE_BUCKET_SIZE", reduce_size)
                    ),
                    allgather_bucket_size=int(
                        os.getenv("KAIROS_DS_ALLGATHER_BUCKET_SIZE", gather_size)
                    ),
                )
        return result

    return wrapped


def allreduce_and_copy_wrapper(original, options):
    """Order non-contiguous ZeRO-1 buckets on the existing reduction stream.

    Keep DeepSpeed's final synchronization and partition cleanup. Never
    replace get_accelerator or suppress synchronization process-wide.
    """
    import torch

    @functools.wraps(original)
    def wrapped(
        self,
        small_bucket,
        communication_data_type,
        rank=None,
        log=None,
        divide=True,
        process_group=None,
    ):
        stream = getattr(self, "reduction_stream", None)
        if (
            os.getenv("KAIROS_DS_TRUE_OVERLAP", "1") != "1"
            or not self.overlap_comm
            or self.partition_gradients
            or self.contiguous_gradients
            or stream is None
            or rank is not None
        ):
            return original(
                self,
                small_bucket,
                communication_data_type,
                rank=rank,
                log=log,
                divide=divide,
                process_group=process_group,
            )

        stream.wait_stream(torch.cuda.current_stream())
        self._clear_previous_reduced_grads()
        with torch.cuda.stream(stream):
            for tensor in small_bucket:
                tensor.record_stream(stream)
            reduced = self.allreduce_bucket(
                small_bucket,
                communication_data_type,
                rank=None,
                log=log,
                divide=divide,
                process_group=self.dp_process_group
                if process_group is None
                else process_group,
            )
            for buf, synced in zip(small_bucket, self.unflatten(reduced, small_bucket)):
                buf.copy_(synced)

    return wrapped


def _use_partition_reduce(optimizer):
    return (
        optimizer.partition_gradients
        and optimizer.overlap_comm
        and not optimizer.contiguous_gradients
        and not optimizer.cpu_offload
        and optimizer.reduction_stream is not None
        and optimizer.sequence_parallel_size == 1
        and not optimizer.has_moe_layers
    )


def _reduce_bucket(optimizer, bucket, dtype, buffers):
    """Reduce whole parameters to their owner and all-reduce shared ones."""
    import torch
    import torch.distributed as dist

    group = optimizer.dp_process_group
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    by_owner = {}
    release = []
    for (group_idx, index, pid), grad in zip(bucket.params, bucket.grads):
        owners = optimizer.param_to_partition_ids[group_idx][pid]
        dst = owners[0] if len(owners) == 1 else world
        by_owner.setdefault(dst, []).append((owners, grad))
        optimizer.params_already_reduced[pid] = True
        if not optimizer.is_param_in_current_partition[pid]:
            release.append(optimizer.bit16_groups[group_idx][index])

    # All collectives on this stream use the same scratch space in order.
    for dst in sorted(by_owner):
        items = by_owner[dst]
        size = sum(g.numel() for _, g in items)
        grad = items[0][1]
        key = (dtype, grad.device)
        if key not in buffers or buffers[key].numel() < size:
            buffers[key] = torch.empty(
                max(size, optimizer.reduce_bucket_size), dtype=dtype, device=grad.device
            )
        flat = buffers[key][:size]
        offset = 0
        for _, grad in items:
            flat[offset : offset + grad.numel()].copy_(grad.reshape(-1))
            offset += grad.numel()
        if optimizer.gradient_average:
            flat.div_(world)
        if dst == world:
            dist.all_reduce(flat, group=group)
        else:
            dist.reduce(flat, dst=dist.get_global_rank(group, dst), group=group)
        if rank == dst or dst == world:
            offset = 0
            for owners, grad in items:
                if rank in owners:
                    grad.copy_(flat[offset : offset + grad.numel()].view_as(grad))
                offset += grad.numel()
    bucket.clear()
    return release


def _release_bucket(optimizer):
    pending = getattr(optimizer, "_kairos_pending", None)
    if pending is not None:
        event, params = pending
        event.synchronize()
        for param in params:
            optimizer.clear_grad_attribute(param)
        optimizer._kairos_pending = None


def reduce_ipg_grads_wrapper(original, options):
    import torch
    from deepspeed.runtime.zero.stage_1_and_2 import sort_dtypes

    @functools.wraps(original)
    def wrapped(self, comm_dtype=None):
        if not _use_partition_reduce(self):
            return original(self, comm_dtype=comm_dtype)
        _release_bucket(self)
        dtypes = (
            sort_dtypes(self.ipg_buckets.keys()) if comm_dtype is None else [comm_dtype]
        )
        buckets = [
            (dt, self.ipg_buckets[dt]) for dt in dtypes if self.ipg_buckets[dt].params
        ]
        if not buckets:
            return
        if not hasattr(self, "_kairos_buffers"):
            self._kairos_buffers = {}
        stream = self.reduction_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            release = []
            for dtype, bucket in buckets:
                release.extend(
                    _reduce_bucket(self, bucket, dtype, self._kairos_buffers)
                )
            event = torch.cuda.Event()
            event.record(stream)
        self._kairos_pending = (event, release)

    return wrapped


def partition_epilogue_wrapper(original, options):
    import torch

    @functools.wraps(original)
    def wrapped(self):
        if not _use_partition_reduce(self):
            return original(self)
        self.reduce_ipg_grads()
        _release_bucket(self)
        self.params_already_reduced[:] = [False] * len(self.params_already_reduced)
        self._clear_previous_reduced_grads()
        for i, params in enumerate(self.params_in_partition):
            grads = self.get_all_grad_tensors(
                params, dtype=self.gradient_accumulation_dtype
            )
            previous = self.all_grad_tensors.get(i)
            if previous is None:
                self.all_grad_tensors[i] = grads
            elif previous:
                torch._foreach_add_(previous, grads)
            if self.is_gradient_accumulation_boundary():
                self.averaged_gradients[i] = self.get_flat_partition(
                    params,
                    self.first_offset[i],
                    self.partition_size[i],
                    dtype=self.gradient_accumulation_dtype,
                    device=torch.cuda.current_device(),
                    param_group_idx=i,
                    return_tensor_list=True,
                )
                self.all_grad_tensors[i] = None
        self._release_ipg_buffers()
        self._clear_param_grad_only()
        self._epilogue_ran_this_backward = True

    return wrapped
