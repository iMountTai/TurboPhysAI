# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""HCU (ROCm/DTK) fused Triton kernels & fast paths for frozen Wan2.2 VAE ."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ndhwc_rmsnorm_silu_kernel(
    X_ptr,
    G_ptr,
    Y_ptr,
    N_rows,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    col_offs = tl.arange(0, BLOCK_C)
    r_mask = row_offs < N_rows
    c_mask = col_offs < C
    mask = r_mask[:, None] & c_mask[None, :]

    ptrs = row_offs[:, None] * C + col_offs[None, :]
    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + col_offs, mask=c_mask, other=0.0).to(tl.float32)

    ss = tl.sum(x * x, axis=1)
    norm = tl.sqrt(ss)
    inv_norm = SCALE / tl.maximum(norm, 1e-12)
    y = x * inv_norm[:, None] * g[None, :]
    if APPLY_SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y_ptr + ptrs, y.to(X_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _ndhwc_rmsnorm_silu_tpad_kernel(
    X_ptr,
    G_ptr,
    Y_ptr,
    B,
    T,
    HW,
    T_PAD: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused NDHWC RMS_norm (+ SiLU) + causal left temporal zero-pad [B, T, HW, C] -> [B, T+T_PAD, HW, C]."""
    pid = tl.program_id(0)
    T_out = T + T_PAD
    total_out_rows = B * T_out * HW
    out_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    col_offs = tl.arange(0, BLOCK_C)
    r_mask = out_r < total_out_rows
    c_mask = col_offs < C
    mask = r_mask[:, None] & c_mask[None, :]

    # Decompose out_r -> (b, t_out, hw)
    hw = out_r % HW
    bt = out_r // HW
    t_out = bt % T_out
    b = bt // T_out

    is_pad = t_out < T_PAD
    t_in = tl.maximum(t_out - T_PAD, 0)
    in_r = (b * T + t_in) * HW + hw

    in_mask = mask & (~is_pad[:, None])
    x = tl.load(
        X_ptr + in_r[:, None] * C + col_offs[None, :], mask=in_mask, other=0.0
    ).to(tl.float32)
    g = tl.load(G_ptr + col_offs, mask=c_mask, other=0.0).to(tl.float32)

    ss = tl.sum(x * x, axis=1)
    norm = tl.sqrt(ss)
    inv_norm = SCALE / tl.maximum(norm, 1e-12)
    y = x * inv_norm[:, None] * g[None, :]
    if APPLY_SILU:
        y = y * tl.sigmoid(y)
    y = tl.where(is_pad[:, None], 0.0, y)
    tl.store(
        Y_ptr + out_r[:, None] * C + col_offs[None, :],
        y.to(X_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _ndhwc_avg_down_3d_kernel(
    X_ptr,
    Y_ptr,
    B,
    T_in,
    H_in,
    W_in,
    T_out,
    H_out,
    W_out,
    PAD_T: tl.constexpr,
    FT: tl.constexpr,
    FS: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    """Fused NDHWC AvgDown3D: eliminates pad + 2x permute + contiguous + reduce_kernel."""
    # Each program computes one (b, to, ho, wo) spatial-temporal output pixel across C_OUT
    pid = tl.program_id(0)
    wo = pid % W_out
    tmp = pid // W_out
    ho = tmp % H_out
    tmp = tmp // H_out
    to = tmp % T_out
    b = tmp // T_out

    co_offs = tl.arange(0, BLOCK_CO)
    co_mask = co_offs < C_OUT
    factor = FT * FS * FS
    # In AvgDown3D: input channels C_IN are flattened with (dt, dh, dw) in order:
    # permute(B, To, Ho, Wo, C_in, ft, fs, fs) -> reshape(..., C_out, group_size).mean(-1)
    # So flat index k = co * GROUP_SIZE + g (0 <= g < GROUP_SIZE)
    # maps to: ci = k // factor, rem = k % factor, dt = rem // (FS*FS), dh = (rem // FS) % FS, dw = rem % FS
    acc = tl.zeros((BLOCK_CO,), dtype=tl.float32)
    inv_gs = 1.0 / GROUP_SIZE
    for g in tl.static_range(0, GROUP_SIZE):
        k = co_offs * GROUP_SIZE + g
        ci = k // factor
        rem = k % factor
        dt = rem // (FS * FS)
        rem_s = rem % (FS * FS)
        dh = rem_s // FS
        dw = rem_s % FS

        t_padded = to * FT + dt
        t_src = t_padded - PAD_T
        h_src = ho * FS + dh
        w_src = wo * FS + dw
        valid = co_mask & (t_src >= 0) & (t_src < T_in) & (ci < C_IN)
        t_safe = tl.maximum(t_src, 0)
        idx = (((b * T_in + t_safe) * H_in + h_src) * W_in + w_src) * C_IN + ci
        val = tl.load(X_ptr + idx, mask=valid, other=0.0).to(tl.float32)
        acc += val

    out_val = (acc * inv_gs).to(X_ptr.dtype.element_ty)
    out_idx = pid * C_OUT + co_offs
    tl.store(Y_ptr + out_idx, out_val, mask=co_mask)


def fused_ndhwc_rmsnorm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    apply_silu: bool = False,
    t_pad: int = 0,
) -> torch.Tensor:
    """Fused RMS_norm (+ optional SiLU + optional causal temporal left zero-pad) for NDHWC/NHWC."""
    assert x.is_cuda and x.stride(1) == 1
    g_flat = gamma.reshape(-1).contiguous()
    if x.ndim == 5:
        b, c, t, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 4, 1)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        block_c = triton.next_power_of_2(c)
        block_r = 8 if block_c <= 256 else (4 if block_c <= 512 else 2)
        num_warps = 4 if block_c <= 256 else (8 if block_c <= 1024 else 16)
        if t_pad > 0:
            t_out = t + t_pad
            y_flat = torch.empty((b, t_out, h, w, c), dtype=x.dtype, device=x.device)
            n_out = b * t_out * h * w
            grid = (triton.cdiv(n_out, block_r),)
            _ndhwc_rmsnorm_silu_tpad_kernel[grid](
                x_flat,
                g_flat,
                y_flat,
                b,
                t,
                h * w,
                T_PAD=t_pad,
                C=c,
                SCALE=float(scale),
                APPLY_SILU=apply_silu,
                BLOCK_R=block_r,
                BLOCK_C=block_c,
                num_warps=num_warps,
            )
            return y_flat.permute(0, 4, 1, 2, 3)
        n_rows = b * t * h * w
        y_flat = torch.empty_like(x_flat)
        grid = (triton.cdiv(n_rows, block_r),)
        _ndhwc_rmsnorm_silu_kernel[grid](
            x_flat,
            g_flat,
            y_flat,
            n_rows,
            C=c,
            SCALE=float(scale),
            APPLY_SILU=apply_silu,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
        return y_flat.permute(0, 4, 1, 2, 3)
    elif x.ndim == 4:
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        n_rows = b * h * w
        y_flat = torch.empty_like(x_flat)
        block_c = triton.next_power_of_2(c)
        block_r = 8 if block_c <= 256 else (4 if block_c <= 512 else 2)
        num_warps = 4 if block_c <= 256 else (8 if block_c <= 1024 else 16)
        grid = (triton.cdiv(n_rows, block_r),)
        _ndhwc_rmsnorm_silu_kernel[grid](
            x_flat,
            g_flat,
            y_flat,
            n_rows,
            C=c,
            SCALE=float(scale),
            APPLY_SILU=apply_silu,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
        return y_flat.permute(0, 3, 1, 2)
    raise ValueError(f"Unsupported ndim={x.ndim}")


def fused_ndhwc_avg_down_3d(
    x: torch.Tensor, out_channels: int, factor_t: int, factor_s: int
) -> torch.Tensor:
    """Fused NDHWC AvgDown3D kernel."""
    assert x.is_cuda and x.ndim == 5 and x.stride(1) == 1
    b, c_in, t_in, h_in, w_in = x.shape
    pad_t = (factor_t - t_in % factor_t) % factor_t
    t_out = (t_in + pad_t) // factor_t
    h_out = h_in // factor_s
    w_out = w_in // factor_s
    group_size = (c_in * factor_t * factor_s * factor_s) // out_channels

    x_flat = x.permute(0, 2, 3, 4, 1)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    y_flat = torch.empty(
        (b, t_out, h_out, w_out, out_channels), dtype=x.dtype, device=x.device
    )
    block_co = triton.next_power_of_2(out_channels)
    num_warps = 4 if block_co <= 256 else (8 if block_co <= 1024 else 16)
    n_out = b * t_out * h_out * w_out
    _ndhwc_avg_down_3d_kernel[(n_out,)](
        x_flat,
        y_flat,
        b,
        t_in,
        h_in,
        w_in,
        t_out,
        h_out,
        w_out,
        PAD_T=pad_t,
        FT=factor_t,
        FS=factor_s,
        C_IN=c_in,
        C_OUT=out_channels,
        GROUP_SIZE=group_size,
        BLOCK_CO=block_co,
        num_warps=num_warps,
    )
    return y_flat.permute(0, 4, 1, 2, 3)
