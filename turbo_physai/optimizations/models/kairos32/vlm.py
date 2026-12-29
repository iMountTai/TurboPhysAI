# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Frozen Qwen image packing and double-buffered parameter sharding."""

import os
import torch
import torch.distributed as dist
import torch.nn.functional as F


def patch_visual_patch_embed_linear(text_encoder) -> None:
    """Replace stride==kernel Conv3d in Qwen3.5 visual.patch_embed with an exact F.linear GEMM."""
    vis = getattr(getattr(text_encoder, "model", None), "visual", None)
    pe = getattr(vis, "patch_embed", None)
    proj = getattr(pe, "proj", None)
    if pe is None or proj is None or not isinstance(proj, torch.nn.Conv3d):
        return
    if tuple(proj.kernel_size) != tuple(proj.stride) or any(
        p != 0 for p in proj.padding
    ):
        return
    if getattr(pe, "_fast_linear_patched", False):
        return
    embed_dim = int(proj.out_channels)
    in_features = int(
        proj.in_channels
        * proj.kernel_size[0]
        * proj.kernel_size[1]
        * proj.kernel_size[2]
    )

    def _fast_patch_embed_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        w = proj.weight
        b = proj.bias
        x = hidden_states.to(dtype=w.dtype).reshape(-1, in_features)
        return F.linear(x, w.reshape(embed_dim, in_features), b)

    pe.forward = _fast_patch_embed_forward
    pe._fast_linear_patched = True


def setup_vlm_double_buf_shard(wrapper, device, dtype, num_groups: int = 16) -> bool:
    """Shard frozen Qwen3.5 LM layers, embed_tokens, and visual encoder across DP ranks with double-buffered prefetch."""
    if getattr(wrapper, "_fast_sharded", False):
        return True
    if not (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    ):
        return False

    world = dist.get_world_size()
    rank = dist.get_rank()
    m = wrapper.text_encoder.model
    layers = list(m.language_model.layers)
    n_layers = len(layers)
    if n_layers == 0:
        return False
    num_groups = max(1, min(int(num_groups), n_layers))

    own_stream = [None]

    def _get_stream():
        if own_stream[0] is None:
            own_stream[0] = torch.cuda.Stream(device=device)
        return own_stream[0]

    # Shard frozen visual encoder weights into a single flat shard reconstructed on demand
    vis_state = None
    keep_visual = os.environ.get("KAIROS_VLM_KEEP_VISUAL", "0") == "1"
    if hasattr(m, "visual") and not keep_visual:
        vis_params = list(m.visual.parameters())
        vis_total = sum(p.numel() for p in vis_params)
        if vis_total > 0:
            vis_padded = ((vis_total + world - 1) // world) * world
            vis_flat = torch.zeros(vis_padded, dtype=dtype, device="cpu")
            voff = 0
            vmeta = []
            for p in vis_params:
                n = p.numel()
                vis_flat[voff : voff + n].copy_(
                    p.detach().to(device="cpu", dtype=dtype).reshape(-1)
                )
                vmeta.append((p, voff, n, tuple(p.shape)))
                voff += n
            vchunk = vis_padded // world
            vshard = (
                vis_flat[rank * vchunk : (rank + 1) * vchunk]
                .to(device=device, non_blocking=False)
                .contiguous()
            )
            del vis_flat
            vempty = torch.empty(0, dtype=dtype, device=device)
            for p, _, _, _ in vmeta:
                p.data = vempty
            for buf in m.visual.buffers():
                if buf.device != device:
                    buf.data = buf.data.to(device=device)
            vis_state = {
                "shard": vshard,
                "padded": vis_padded,
                "meta": vmeta,
                "empty": vempty,
                "buf": None,
            }

    # Move remaining small submodules (norm, rotary_emb, etc.) onto device
    for name, sub in m.named_children():
        if name == "language_model":
            for lname, lsub in sub.named_children():
                if lname not in ("layers", "embed_tokens"):
                    lsub.to(device=device, dtype=dtype)
        elif name == "visual":
            if vis_state is None:
                sub.to(device=device, dtype=dtype)
        else:
            sub.to(device=device, dtype=dtype)

    # CPU-offloaded embed_tokens lookup (frees full ~1.90 GiB VRAM, zero cross-rank comm, bit-exact in DP)
    if hasattr(m.language_model, "embed_tokens"):
        emb = m.language_model.embed_tokens
        w_cpu = emb.weight.detach().to(device="cpu", dtype=dtype).contiguous()
        emb.weight.data = w_cpu

        def _cpu_embed_forward(input_ids: torch.Tensor) -> torch.Tensor:
            ids_cpu = getattr(wrapper, "_cpu_input_ids", None)
            wrapper._cpu_input_ids = None
            if ids_cpu is None or ids_cpu.is_cuda or ids_cpu.shape != input_ids.shape:
                ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
            elif ids_cpu.dtype != torch.long:
                ids_cpu = ids_cpu.long()
            out_cpu = F.embedding(ids_cpu, emb.weight)
            return out_cpu.to(device=input_ids.device, dtype=dtype, non_blocking=True)

        emb.forward = _cpu_embed_forward

    keep_layers = max(
        0, min(int(os.environ.get("KAIROS_VLM_KEEP_LAYERS", "0")), n_layers - 1)
    )
    for lyr in layers[:keep_layers]:
        lyr.to(device=device, dtype=dtype)
    shard_layers = layers[keep_layers:]
    num_groups = max(1, min(num_groups, len(shard_layers)))
    # Partition remaining LM layers into num_groups flat shards
    groups = []
    base = len(shard_layers) // num_groups
    rem = len(shard_layers) % num_groups
    idx = 0
    for g in range(num_groups):
        sz = base + (1 if g < rem else 0)
        groups.append(shard_layers[idx : idx + sz])
        idx += sz

    shards = []
    meta = []
    max_padded = 0
    empty_t_shared = torch.empty(0, dtype=dtype, device=device)

    for grp in groups:
        g_params = []
        total = 0
        for lyr in grp:
            for p in lyr.parameters():
                g_params.append(p)
                total += p.numel()
        padded = ((total + world - 1) // world) * world
        max_padded = max(max_padded, padded)
        flat_cpu = torch.zeros(padded, dtype=dtype, device="cpu")
        off = 0
        g_meta = []
        for p in g_params:
            n = p.numel()
            flat_cpu[off : off + n].copy_(
                p.detach().to(device="cpu", dtype=dtype).reshape(-1)
            )
            g_meta.append((p, off, n, tuple(p.shape)))
            off += n
        chunk = padded // world
        shard = (
            flat_cpu[rank * chunk : (rank + 1) * chunk]
            .to(device=device, non_blocking=False)
            .contiguous()
        )
        del flat_cpu
        for p, _, _, _ in g_meta:
            p.data = empty_t_shared
        for lyr in grp:
            for buf in lyr.buffers():
                if buf.device != device:
                    buf.data = buf.data.to(device=device)
        shards.append((shard, padded))
        meta.append(g_meta)

    bufs = [None, None]
    evs = [torch.cuda.Event(), torch.cuda.Event()]
    comp_evs = [torch.cuda.Event(), torch.cuda.Event()]

    def _ensure_bufs():
        if bufs[0] is None:
            bufs[0] = torch.empty(max_padded, dtype=dtype, device=device)
            bufs[1] = torch.empty(max_padded, dtype=dtype, device=device)

    def _release_bufs():
        torch.cuda.current_stream().wait_stream(_get_stream())
        if vis_state is not None and vis_state["buf"] is not None:
            for p, _, _, _ in vis_state["meta"]:
                p.data = vis_state["empty"]
            vis_state["buf"] = None
        for gmeta in meta:
            for p, _, _, _ in gmeta:
                p.data = empty_t_shared
        bufs[0] = None
        bufs[1] = None

    def _prefetch_group(gi):
        slot = gi & 1
        shard, padded = shards[gi]
        buf = bufs[slot][:padded]
        st = _get_stream()
        with torch.cuda.stream(st):
            st.wait_event(comp_evs[slot])
            dist.all_gather_into_tensor(buf, shard)
            evs[slot].record(st)

    def _bind_group(gi):
        slot = gi & 1
        torch.cuda.current_stream().wait_event(evs[slot])
        buf = bufs[slot]
        for p, off, nn_el, shp in meta[gi]:
            p.data = buf.narrow(0, off, nn_el).view(shp)

    started_flag = [False]

    def _start_forward():
        if started_flag[0]:
            return
        started_flag[0] = True
        _ensure_bufs()
        cur = torch.cuda.current_stream()
        comp_evs[0].record(cur)
        comp_evs[1].record(cur)
        _prefetch_group(0)
        if len(groups) > 1:
            _prefetch_group(1)

    def _reset_started():
        started_flag[0] = False

    if vis_state is not None:

        def _vis_pre(mod, inp):
            st = _get_stream()
            cur = torch.cuda.current_stream()
            vbuf = torch.empty(vis_state["padded"], dtype=dtype, device=device)
            vis_state["buf"] = vbuf
            st.wait_stream(cur)
            with torch.cuda.stream(st):
                dist.all_gather_into_tensor(vbuf, vis_state["shard"])
            cur.wait_stream(st)
            for p, off, nn_el, shp in vis_state["meta"]:
                p.data = vbuf.narrow(0, off, nn_el).view(shp)

        def _vis_post(mod, inp, out):
            for p, _, _, _ in vis_state["meta"]:
                p.data = vis_state["empty"]
            vis_state["buf"] = None
            _start_forward()

        m.visual.register_forward_pre_hook(_vis_pre)
        m.visual.register_forward_hook(_vis_post)
    else:
        m.language_model.embed_tokens.register_forward_hook(
            lambda mod, inp, out: _start_forward()
        )

    for gi, grp in enumerate(groups):

        def _make_pre(g_idx):
            def _pre(mod, inp):
                if g_idx == 0 and not started_flag[0]:
                    _start_forward()
                _bind_group(g_idx)

            return _pre

        def _make_post(g_idx):
            def _post(mod, inp, out):
                slot = g_idx & 1
                comp_evs[slot].record(torch.cuda.current_stream())
                nxt = g_idx + 2
                if nxt < len(groups):
                    _prefetch_group(nxt)

            return _post

        grp[0].register_forward_pre_hook(_make_pre(gi))
        grp[-1].register_forward_hook(_make_post(gi))

    wrapper._fast_shard_start_fn = _reset_started
    wrapper._fast_shard_release_fn = _release_bufs
    wrapper._fast_shard_state = (shards, bufs, meta, evs, comp_evs, vis_state)
    wrapper._fast_sharded = True
    return True


def fast_qwen_tensor_encode(
    wrapper, prompt_list, images_u8: torch.Tensor, device, dtype
):
    """Exact GPU image patchify + batched tokenization for Qwen2VL/Qwen3.5 (matches AutoProcessor)."""
    ip = getattr(wrapper.processor, "image_processor", None)
    if ip is None or images_u8.ndim != 4:
        return None
    B, H, W, C = images_u8.shape
    p = int(getattr(ip, "patch_size", 16))
    tp = int(getattr(ip, "temporal_patch_size", 2))
    ms = int(getattr(ip, "merge_size", 2))
    factor = p * ms
    min_pix = int(
        ip.size.get("shortest_edge", 0)
        if isinstance(getattr(ip, "size", None), dict)
        else 0
    )
    if (
        H * W > wrapper.max_pixels
        or H * W < min_pix
        or (H % factor) != 0
        or (W % factor) != 0
    ):
        return None

    grid_h, grid_w = H // p, W // p
    n_img_toks = (grid_h * grid_w) // (ms * ms)
    img_tok = wrapper.processor.image_token

    chat_texts = []
    for pr in prompt_list:
        if pr is None or not str(pr).strip():
            pr = " "
        user_content = [{"type": "image"}, {"type": "text", "text": pr}]
        if wrapper.kairos_rm_sys_prompt_in_vlm:
            messages = [{"role": "user", "content": user_content}]
        else:
            messages = [
                {"role": "system", "content": wrapper.system_prompt},
                {"role": "user", "content": user_content},
            ]
        t = wrapper._apply_chat_template(messages)
        chat_texts.append(t.replace(img_tok, img_tok * n_img_toks, 1))

    tok_out = wrapper.processor.tokenizer(
        chat_texts,
        padding=True,
        truncation=True,
        max_length=wrapper.tokenizer_max_length,
        return_tensors="pt",
    )
    cpu_attn_mask = tok_out.get("attention_mask", None)
    img_id = getattr(wrapper, "_cached_img_tok_id", None)
    if img_id is None:
        img_id = wrapper.processor.tokenizer.convert_tokens_to_ids(img_tok)
        wrapper._cached_img_tok_id = img_id
    mm_type_ids = (tok_out["input_ids"] == img_id).long()

    u8_gpu = images_u8.to(device=device, non_blocking=True)
    mean_std = getattr(wrapper, "_cached_img_norm", None)
    if mean_std is None or mean_std[0].device != u8_gpu.device:
        m = torch.tensor(ip.image_mean, device=u8_gpu.device, dtype=torch.float32).view(
            1, 1, 1, 3
        )
        s = torch.tensor(ip.image_std, device=u8_gpu.device, dtype=torch.float32).view(
            1, 1, 1, 3
        )
        mean_std = (m, s)
        wrapper._cached_img_norm = mean_std
    m, s = mean_std
    x = (u8_gpu.float() * float(ip.rescale_factor) - m) / s
    x = x.permute(0, 3, 1, 2).unsqueeze(1).expand(B, tp, C, H, W)
    x = x.reshape(B, 1, tp, C, grid_h // ms, ms, p, grid_w // ms, ms, p)
    pixel_values = (
        x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).contiguous().reshape(-1, C * tp * p * p)
    )

    grid_key = (B, grid_h, grid_w, str(u8_gpu.device))
    grid_cache = getattr(wrapper, "_cached_grid_thw", None)
    if grid_cache is None or grid_cache[0] != grid_key:
        grid_thw = torch.tensor(
            [[1, grid_h, grid_w]] * B, dtype=torch.long, device=u8_gpu.device
        )
        wrapper._cached_grid_thw = (grid_key, grid_thw)
    else:
        grid_thw = grid_cache[1]

    wrapper._cpu_input_ids = tok_out["input_ids"]
    model_inputs = {
        "input_ids": tok_out["input_ids"].to(device, non_blocking=True),
        "attention_mask": cpu_attn_mask.to(device, non_blocking=True),
        "mm_token_type_ids": mm_type_ids.to(device, non_blocking=True),
        "pixel_values": pixel_values,
        "image_grid_thw": grid_thw,
    }
    hidden_states = forward_hidden_states(wrapper, model_inputs)
    valid_lens = cpu_attn_mask.sum(dim=1).tolist()
    start = wrapper.prompt_template_encode_start_idx
    seqs = [
        hidden_states[i, start : max(start, int(v)), :]
        for i, v in enumerate(valid_lens)
    ]
    return pack_prompt_embeds(wrapper, seqs, device, dtype)


def pack_prompt_embeds(self, seqs, device, dtype):
    bsz = len(seqs)
    max_l = max((h.shape[0] for h in seqs), default=0)
    hidden_dim = seqs[0].shape[-1] if seqs else self.text_encoder.config.hidden_size
    if max_l == 0:
        return (
            torch.zeros((bsz, 1, hidden_dim), device=device, dtype=dtype),
            torch.zeros((bsz, 1), device=device, dtype=torch.bool),
        )
    out_l = ((max_l + 31) // 32) * 32
    prompt_embeds = torch.zeros((bsz, out_l, hidden_dim), device=device, dtype=dtype)
    encoder_attention_mask = torch.zeros((bsz, out_l), device=device, dtype=torch.bool)
    for i, h in enumerate(seqs):
        length = h.shape[0]
        if length > 0:
            prompt_embeds[i, :length] = h.to(
                device=device, dtype=dtype, non_blocking=True
            )
            encoder_attention_mask[i, :length] = True
    return prompt_embeds, encoder_attention_mask


def forward_hidden_states(self, model_inputs):
    _start_fn = getattr(self, "_fast_shard_start_fn", None)
    if _start_fn is not None:
        _start_fn()
    _rel_fn = getattr(self, "_fast_shard_release_fn", None)
    try:
        if hasattr(self.text_encoder, "model"):
            return self.text_encoder.model(
                **model_inputs, use_cache=False, output_hidden_states=False
            ).last_hidden_state
        return self.text_encoder(
            **model_inputs, output_hidden_states=True
        ).hidden_states[-1]
    finally:
        self._cpu_input_ids = None
        if _rel_fn is not None:
            _rel_fn()
