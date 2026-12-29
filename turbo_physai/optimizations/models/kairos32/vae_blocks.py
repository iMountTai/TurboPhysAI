# Adapted from kairos-agi/kairos32, commit 76533f053ffa0d284df6c231f618b607c5f3b3ab
# (kairos/pipelines/diffsynth/_impl/models/wan_video_vae.py).
# Copyright 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon.
# SPDX-License-Identifier: Apache-2.0


"""Channels-last operators for short, causal Wan2.2 video clips."""

import functools
import torch
from torch.nn import functional as F

from .vae_kernels import fused_ndhwc_avg_down_3d, fused_ndhwc_rmsnorm


def _5d_to_4d_nhwc(x):
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c).permute(0, 3, 1, 2), b, t


def _4d_to_5d_ndhwc(x, b, t):
    _, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)


def causal_conv_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x, cache_x=None, pre_tpad=False):
        if not x.is_cuda:
            return original(self, x, cache_x)
        pW_l, pW_r, pH_l, pH_r, pT_l, pT_r = self._padding
        if cache_x is not None and pT_l > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            pT_l -= cache_x.shape[2]
        if pre_tpad:
            pT_l = 0
        if pT_l > 0 or pT_r > 0:
            x = F.pad(x, (0, 0, 0, 0, pT_l, pT_r))
        if pH_l == pH_r and pW_l == pW_r:
            return F.conv3d(
                x,
                self.weight,
                self.bias,
                self.stride,
                (0, pH_l, pW_l),
                self.dilation,
                self.groups,
            )
        if pH_l or pH_r or pW_l or pW_r:
            x = F.pad(x, (pW_l, pW_r, pH_l, pH_r, 0, 0))
        return F.conv3d(
            x,
            self.weight,
            self.bias,
            self.stride,
            (0, 0, 0),
            self.dilation,
            self.groups,
        )

    return wrapped


def rms_norm_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x):
        if (
            x.is_cuda
            and self.channel_first
            and x.stride(1) == 1
            and isinstance(self.bias, float)
            and self.bias == 0.0
        ):
            return fused_ndhwc_rmsnorm(x, self.gamma, self.scale, apply_silu=False)
        return original(self, x)

    return wrapped


def resample_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x, feat_cache=None, feat_idx=None):
        if (
            feat_cache is not None
            or x.stride(1) != 1
            or not self.mode.startswith("downsample")
        ):
            return original(self, x, feat_cache, feat_idx)
        frames, b, t = _5d_to_4d_nhwc(x)
        x = _4d_to_5d_ndhwc(self.resample(frames), b, t)
        if self.mode == "downsample3d" and t > 1:
            x = torch.cat([x[:, :, :1], self.time_conv(x)], dim=2)
        return x

    return wrapped


def residual_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x, feat_cache=None, feat_idx=None):
        if feat_cache is not None or not x.is_cuda or x.stride(1) != 1:
            return original(self, x, feat_cache, feat_idx)
        layers = self.residual
        h = self.shortcut(x)
        tpad0 = layers[2]._padding[4]
        x = fused_ndhwc_rmsnorm(
            x, layers[0].gamma, layers[0].scale, apply_silu=True, t_pad=tpad0
        )
        x = layers[2](x, pre_tpad=(tpad0 > 0))
        tpad1 = layers[6]._padding[4]
        x = fused_ndhwc_rmsnorm(
            x, layers[3].gamma, layers[3].scale, apply_silu=True, t_pad=tpad1
        )
        x = layers[5](x)
        x = layers[6](x, pre_tpad=(tpad1 > 0))
        return x + h

    return wrapped


def attention_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x):
        if x.stride(1) != 1:
            return original(self, x)
        identity = x
        _, c, _, h, w = x.shape
        x, b_cur, t_cur = _5d_to_4d_nhwc(x)
        x = self.norm(x)
        q, k, v = (
            self.to_qkv(x)
            .permute(0, 2, 3, 1)
            .reshape(b_cur * t_cur, 1, h * w, c * 3)
            .chunk(3, dim=-1)
        )
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).reshape(b_cur * t_cur, h, w, c).permute(0, 3, 1, 2)
        x = self.proj(x)
        x = _4d_to_5d_ndhwc(x, b_cur, t_cur)
        return x + identity

    return wrapped


def average_down_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, x):
        if x.is_cuda and x.ndim == 5 and x.stride(1) == 1:
            return fused_ndhwc_avg_down_3d(
                x, self.out_channels, self.factor_t, self.factor_s
            )
        return original(self, x)

    return wrapped
