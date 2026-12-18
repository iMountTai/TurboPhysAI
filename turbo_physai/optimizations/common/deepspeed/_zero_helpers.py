# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Internal ZeRO-2 gradient selection, stream tracking and norm/overflow helpers."""

from __future__ import annotations

import inspect
import logging
import types
from typing import Any

logger = logging.getLogger(__name__)


def is_grad_accum_boundary(optimizer: Any) -> bool:
    """Return whether *optimizer* is at a gradient accumulation boundary."""
    boundary = optimizer.is_gradient_accumulation_boundary
    return bool(boundary()) if callable(boundary) else bool(boundary)


def selected_gradients(optimizer: Any, gradients: Any, params: Any) -> list[Any]:
    """Select this rank's contributions before data/model parallel reductions."""
    try:
        from deepspeed.runtime.utils import is_model_parallel_parameter
    except ImportError:
        from deepspeed.runtime.zero.stage_1_and_2 import is_model_parallel_parameter

    real_grads = [
        grad for grad in gradients if not getattr(grad, "_zero_padding", False)
    ]
    return [
        grad.detach()
        for grad, param in zip(real_grads, params)
        if grad is not None
        and not getattr(param, "ds_pipe_replicated", False)
        and not getattr(param, "pipe_replicated", False)
        and (optimizer.model_parallel_rank == 0 or is_model_parallel_parameter(param))
    ]


def record_bucket_copy_stream(bucket: Any, tensor: Any) -> None:
    """Record the producer stream in DeepSpeed 0.19.7+ ``IPGBucket.copy_streams``."""
    copy_streams = getattr(bucket, "copy_streams", None)
    if copy_streams is not None and getattr(tensor, "is_cuda", False):
        import torch

        copy_streams.add(torch.cuda.current_stream(tensor.device))


def wait_bucket_copy_streams(
    bucket: Any, target_stream: Any, producer_stream: Any
) -> None:
    """Order *target_stream* after every producer stream recorded on *bucket*."""
    copy_streams = getattr(bucket, "copy_streams", None)
    if copy_streams:
        for copy_stream in copy_streams:
            target_stream.wait_stream(copy_stream)
        if producer_stream not in copy_streams:
            target_stream.wait_stream(producer_stream)
    else:
        target_stream.wait_stream(producer_stream)


def compute_batched_grad_norm_l2(
    optimizer: Any,
    gradients: Any,
    params: Any,
    original_fn: Any,
    *,
    norm_type: float = 2.0,
    precomputed: Any = None,
) -> Any:
    """Compute DP/MP-reduced L2 gradient norm via batched ``_foreach_norm``."""
    import torch
    import torch.distributed as dist

    norm_type = float(norm_type)
    if (
        norm_type != 2.0
        or getattr(optimizer, "has_moe_layers", False)
        or getattr(optimizer, "cpu_offload", False)
    ):
        return original_fn(gradients, params, norm_type)

    total_norm = precomputed
    if total_norm is None:
        grads_for_norm = selected_gradients(optimizer, gradients, params)
        if not grads_for_norm:
            total_norm = torch.zeros((), dtype=torch.float32, device=optimizer.device)
        else:
            try:
                norms = torch._foreach_norm(grads_for_norm, 2.0, dtype=torch.float64)
                total_norm = torch.stack(norms).square().sum().float()
            except Exception:
                return original_fn(gradients, params, norm_type)

    dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=optimizer.dp_process_group)
    if hasattr(optimizer, "_model_parallel_all_reduce"):
        optimizer._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)
    total_norm = total_norm.pow(1.0 / norm_type)
    total_norm = torch.where(
        torch.isfinite(total_norm),
        total_norm,
        torch.full_like(total_norm, -1.0),
    )
    return total_norm


def fast_has_overflow_partitioned_grads(
    optimizer: Any, *, norm_overlap_attr: str = "_turbo_norm_overlap"
) -> Any:
    """Fused NaN/Inf check for ZeRO-2 partitioned gradients."""
    import torch

    fast_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    norm_overlap = getattr(optimizer, norm_overlap_attr, None)
    overflow_flags = []
    buckets: dict[tuple[Any, Any], list[Any]] = {}
    fallback_grads = []
    first_device = None

    for i in range(len(optimizer.bit16_groups)):
        grads = optimizer.averaged_gradients[i]
        if not grads:
            continue
        if norm_overlap is not None:
            peeked = norm_overlap.peek_overflow(grads)
            if peeked is not None:
                overflow_flags.append(peeked.reshape(1))
                if first_device is None:
                    first_device = peeked.device
                continue
        for grad in grads:
            if grad is None:
                continue
            if first_device is None:
                first_device = grad.device
            if grad.is_sparse or grad.dtype not in fast_dtypes:
                fallback_grads.append(grad)
            elif grad.numel() > 0:
                buckets.setdefault((grad.device, grad.dtype), []).append(grad)

    for bucket in buckets.values():
        try:
            norms = torch._foreach_norm(bucket, 2.0, dtype=torch.float64)
            overflow_flags.append(
                (~torch.isfinite(torch.stack(norms).sum())).reshape(1)
            )
        except Exception:
            fallback_grads.extend(bucket)

    for grad in fallback_grads:
        overflow_flags.append(optimizer._has_inf_or_nan(grad).bool().reshape(1))

    device = getattr(optimizer, "device", None) or first_device or torch.device("cpu")
    if not overflow_flags:
        return torch.zeros((1,), dtype=torch.bool, device=device)
    if len(overflow_flags) == 1:
        return overflow_flags[0].to(device=device, dtype=torch.bool)
    stacked = torch.cat(
        [flag.to(device=device, dtype=torch.bool) for flag in overflow_flags]
    )
    return stacked.any().reshape(1)


def install_fast_overflow(
    optimizer: Any,
    *,
    validate: Any = None,
    norm_overlap_attr: str = "_turbo_norm_overlap",
) -> bool:
    """Install fused partitioned-gradient overflow checking on a ZeRO-2 optimizer."""
    if validate is not None:
        validate(optimizer)
    if getattr(optimizer, "_turbo_fast_overflow", False):
        return True
    original = getattr(optimizer, "has_overflow_partitioned_grads_serial", None)
    if original is None:
        logger.info(
            "[optimizations] fast ZeRO overflow check skipped: method unavailable"
        )
        return False
    if any(
        p.default is inspect.Parameter.empty
        for p in inspect.signature(original).parameters.values()
    ):
        raise RuntimeError(
            "Unsupported DeepSpeed has_overflow_partitioned_grads_serial interface"
        )

    def _check(this):
        return fast_has_overflow_partitioned_grads(
            this, norm_overlap_attr=norm_overlap_attr
        )

    optimizer.has_overflow_partitioned_grads_serial = types.MethodType(
        _check, optimizer
    )
    optimizer._turbo_fast_overflow = True
    return True
