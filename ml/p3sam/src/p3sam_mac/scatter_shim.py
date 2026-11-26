"""torch_scatter stand-in (explodinator spike; not upstream code).

Sonata only calls ``torch_scatter.segment_csr(src, indptr, reduce=...)`` with ``src``
already sorted by segment. We expand ``indptr`` into per-row segment ids and use
native ``Tensor.scatter_reduce_`` (works on CPU and MPS).
"""

from __future__ import annotations

import sys
import types

import torch

_REDUCE = {"sum": "sum", "add": "sum", "mean": "mean", "max": "amax", "min": "amin"}


def segment_csr(src: torch.Tensor, indptr: torch.Tensor, out=None, reduce: str = "sum"):
    assert indptr.dim() == 1, "only 1-D indptr supported"
    M = indptr.numel() - 1
    counts = (indptr[1:] - indptr[:-1]).long()
    seg = torch.repeat_interleave(torch.arange(M, device=src.device), counts.to(src.device))
    assert seg.numel() == src.shape[0], "indptr must cover all rows of src"
    index = seg.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    res = src.new_zeros((M, *src.shape[1:]))
    res.scatter_reduce_(0, index, src, reduce=_REDUCE[reduce], include_self=False)
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    if dim < 0:
        dim += src.dim()
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    if index.dim() == 1:
        view = [1] * src.dim()
        view[dim] = -1
        index = index.view(view).expand_as(src)
    res = src.new_zeros(shape)
    res.scatter_reduce_(dim, index, src, reduce=_REDUCE[reduce], include_self=False)
    if out is not None:
        out.copy_(res)
        return out
    return res


def install() -> None:
    if "torch_scatter" in sys.modules:
        return
    m = types.ModuleType("torch_scatter")
    m.segment_csr = segment_csr
    m.scatter = scatter
    m.__explodinator_shim__ = True
    sys.modules["torch_scatter"] = m
