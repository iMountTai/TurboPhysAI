# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""BaseWAMArchitecture checkpoint and proprio mask wrappers."""

from __future__ import annotations

import functools
import os

import numpy as np
import torch

from ..settings import enabled, initialize


def BaseWAMArchitecture__append_proprio_context_token_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, pipeline_inputs: dict, proprio):
        initialize()
        from ..attention import cpu_context_mask

        inputs = dict(pipeline_inputs)
        sample_mask = inputs.get("_proprio_sample_mask")
        use_proprio = bool(getattr(self, "_use_proprioception_context", False))
        packed_mask = cpu_context_mask(
            inputs,
            append_proprio=use_proprio,
            sample_mask=sample_mask,
        )
        if not use_proprio:
            result = original(self, inputs, proprio)
            if packed_mask is not None:
                result = dict(result)
                result["context_mask"] = packed_mask
            return result
        if packed_mask is not None:
            inputs["context_mask"] = packed_mask[:, :-1]
            inputs["_proprio_sample_mask"] = packed_mask[:, -1:]
        result = original(self, inputs, proprio)
        if packed_mask is not None:
            result = dict(result)
            result["context_mask"] = packed_mask
        return result

    wrapped.__openwam_group__ = "openwam.architecture"
    wrapped.__openwam_options__ = options
    return wrapped


def BaseWAMArchitecture_save_checkpoint_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, path: str, state_dict=None) -> None:
        initialize()
        from openwam.model.architectures.base import _exclude_vlm_from_state_dict
        from safetensors.torch import save_file

        if state_dict is None:
            state_dict = self.state_dict()
        state_dict = _exclude_vlm_from_state_dict(state_dict)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Ensure channels_last_3d weights serialize cleanly with safetensors.
        state_dict = {name: tensor.contiguous() for name, tensor in state_dict.items()}
        save_file(state_dict, path)

    wrapped.__openwam_group__ = "openwam.architecture"
    wrapped.__openwam_options__ = options
    return wrapped


def _collect_cpu_proprio_mask(batch: list[dict]) -> torch.Tensor | None:
    masks = []
    for sample in batch:
        pmask = sample.get("proprio_mask")
        if pmask is None:
            pmask = torch.ones(1, dtype=torch.bool)
        else:
            if isinstance(pmask, np.ndarray):
                pmask = torch.from_numpy(pmask)
            pmask = pmask.to(dtype=torch.bool)
            if pmask.ndim == 0:
                pmask = pmask.unsqueeze(0)
        masks.append(pmask)
    if not masks:
        return None
    if any(m.ndim == 2 for m in masks):
        pdim = next(m.shape[-1] for m in masks if m.ndim == 2)
        masks = [
            m if m.ndim == 2 else m.reshape(m.shape[0], 1).expand(m.shape[0], pdim)
            for m in masks
        ]
    return torch.stack(masks, dim=0).contiguous()


def BaseWAMArchitecture_prepare_inputs_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, batch):
        initialize()
        samples = [batch] if isinstance(batch, dict) else batch
        inputs = original(self, batch)

        if enabled("padding_plan_cpu") and "proprio_mask" in inputs:
            cpu_mask = _collect_cpu_proprio_mask(samples)
            if cpu_mask is not None:
                inputs["proprio_mask"] = cpu_mask
        latents = inputs.get("input_latents")
        if isinstance(latents, torch.Tensor) and not latents.is_contiguous():
            inputs["input_latents"] = latents.contiguous()
        return inputs

    wrapped.__openwam_group__ = "openwam.architecture"
    wrapped.__openwam_options__ = options
    return wrapped
