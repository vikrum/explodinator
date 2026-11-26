"""Faster, mathematically equivalent evaluation of P3-SAM's prompt heads (explodinator).

Upstream ``P3SAM.forward`` concatenates [per-point feature, point xyz, prompt xyz, ...]
for every (point, prompt) pair and runs each head's first Linear on the [N, K, ~518-777]
tensor. That first Linear is linear in each concatenated block, so we split it:

    Linear(cat(f_n, p_n, q_k, g_k, m_nk)) = A[n] + B[k] + m_nk @ W_m

where A (per point) and B (per prompt) are computed once. This removes ~55% of the
FLOPs; the remaining 512/256-wide hidden layers still run on N*K rows. Optional
reduced precision (fp16/bf16) for those hidden layers roughly halves the time again.

``get_mask`` has the same signature/outputs as ``vendor.p3sam.auto_mask.get_mask``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

DTYPE = torch.float32  # hidden-layer compute dtype (set by segment())


def _split_first(linear: torch.nn.Linear, sizes):
    ws = torch.split(linear.weight, sizes, dim=1)
    return ws, linear.bias


def _rest(mlp: torch.nn.Sequential, h: torch.Tensor) -> torch.Tensor:
    # mlp = [Linear, GELU, Linear, GELU, Linear]; h is the pre-activation after layer 0
    for layer in list(mlp)[1:]:
        h = layer(h)
    return h


def _first(A, B, m=None, w_m=None):
    """Pre-activation of a head's first Linear: A[n] + B[k] (+ m[n,k] @ w_m^T), in DTYPE."""
    h = A.to(DTYPE)[:, None, :] + B.to(DTYPE)[None, :, :]
    if m is not None:
        h = h + m.to(DTYPE) @ w_m.to(DTYPE).T
    return h


def _rest_lowp(mlp, h):
    if DTYPE == torch.float32:
        return _rest(mlp, h)
    for layer in list(mlp)[1:]:
        if isinstance(layer, torch.nn.Linear):
            h = F.linear(h, layer.weight.to(DTYPE), layer.bias.to(DTYPE))
        else:
            h = layer(h)
    return h  # caller reduces/squeezes, then casts to fp32


@torch.no_grad()
def heads_forward(model, feats: torch.Tensor, points: torch.Tensor, prompts: torch.Tensor):
    """feats [N,512], points [N,3], prompts [K,3] -> mask_1..3 [K,N] (sigmoid), iou [K,3]."""
    N, K = feats.shape[0], prompts.shape[0]
    pf = torch.cat([feats, points], dim=-1)  # [N, 515]

    # ---- stage 1: seg_mlp_{1,2,3}: in = [f(512), p(3), q(3)]
    s1 = []
    for mlp in (model.seg_mlp_1, model.seg_mlp_2, model.seg_mlp_3):
        (w_fp, w_q), b = _split_first(mlp[0], [515, 3])
        h = _first(pf @ w_fp.T + b, prompts @ w_q.T)  # [N, K, H]
        s1.append(_rest_lowp(mlp, h).squeeze(-1).float())  # [N, K]
        del h
    pred_mask = torch.stack(s1, dim=-1).float()  # [N, K, 3] logits

    # ---- stage 2 global: seg_s2_mlp_g in = [f, p, q, m(3)]
    (w_fp, w_q, w_m), b = _split_first(model.seg_s2_mlp_g[0], [515, 3, 3])
    h = _first(pf @ w_fp.T + b, prompts @ w_q.T, pred_mask, w_m)
    g = _rest_lowp(model.seg_s2_mlp_g, h)  # [N, K, 256]
    del h
    g = g.max(dim=0).values.float()  # [K, 256]

    # ---- stage 2 heads: in = [g(256), f, p, q, m(3)]
    s2 = []
    for mlp in (model.seg_s2_mlp_1, model.seg_s2_mlp_2, model.seg_s2_mlp_3):
        (w_g, w_fp, w_q, w_m), b = _split_first(mlp[0], [256, 515, 3, 3])
        h = _first(pf @ w_fp.T + b, g @ w_g.T + prompts @ w_q.T, pred_mask, w_m)
        s2.append(_rest_lowp(mlp, h).squeeze(-1).float())
        del h
    pred_mask_s2 = torch.stack(s2, dim=-1).float()  # [N, K, 3]

    # ---- IoU head: iou_mlp in = [g, f, p, q, m_s2]
    (w_g, w_fp, w_q, w_m), b = _split_first(model.iou_mlp[0], [256, 515, 3, 3])
    h = _first(pf @ w_fp.T + b, g @ w_g.T + prompts @ w_q.T, pred_mask_s2, w_m)
    fi = _rest_lowp(model.iou_mlp, h).max(dim=0).values.float()  # [K, 256]
    del h
    pred_iou = torch.sigmoid(model.iou_mlp_out(fi)).float()

    masks = [torch.sigmoid(pred_mask_s2[..., i]).float().T for i in range(3)]  # [K, N]
    return masks[0], masks[1], masks[2], pred_iou


@torch.no_grad()
def get_mask(model, feats, points, point_prompt, iter=1):
    """Drop-in for auto_mask.get_mask (iter must be 1, the upstream default)."""
    assert iter == 1
    dev = feats.device
    pts = torch.from_numpy(np.asarray(points)).float().to(dev)
    prm = torch.from_numpy(np.asarray(point_prompt)).float().to(dev)
    # MPS kernels fail on tensors >~2^31 elements ("too large for kernel"); keep each
    # [N, k, 512] hidden tensor <= 2^30 elements by chunking prompts.
    k_max = max(1, (1 << 30) // (pts.shape[0] * 512))
    outs = [heads_forward(model, feats.float(), pts, prm[i:i + k_max]) for i in range(0, prm.shape[0], k_max)]
    m1, m2, m3, iou = (torch.cat([o[j] for o in outs], dim=0) for j in range(4))
    # upstream returns [N, K] boolean masks
    return ((m1.T > 0.5).cpu().numpy(), (m2.T > 0.5).cpu().numpy(),
            (m3.T > 0.5).cpu().numpy(), iou.cpu().numpy())
