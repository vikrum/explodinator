"""Pure-PyTorch stand-in for the subset of ``spconv`` (v2.x) that Sonata / PTv3 uses.

Written for the explodinator spike (not part of upstream Hunyuan3D-Part or spconv).
spconv ships no macOS wheels, and P3-SAM's Sonata backbone imports ``spconv.pytorch``
for exactly one op: a 3x3x3 submanifold sparse convolution (the CPE layer in each
Block). This module implements that op with voxel-coordinate hashing, a per-offset
neighbour lookup (sorted keys + searchsorted) and a gather + matmul, so it runs on
MPS or CPU.

Implemented API (as used by Sonata):
    SparseConvTensor(features, indices, spatial_shape, batch_size)
        .features / .indices / .spatial_shape / .batch_size / .indice_dict
        .replace_feature(feat)  (shares the neighbour cache)
        .dense()                (for tests)
    SubMConv3d(in, out, kernel_size, stride=1, padding=?, dilation=1, bias, indice_key)
    SparseSequential, SparseModule, modules.is_spconv_module
    SparseConv3d / SparseInverseConv3d: stubs that raise (Sonata doesn't use them).

Semantics / assumptions (validated in tests/test_spconv_shim.py):
  * ``indices`` is int [N, 4] = (batch, x0, x1, x2); spatial dims are in the same
    order as ``spatial_shape`` and as weight kernel dims.
  * Weight layout is spconv 2.x's default "KRSC": ``[out, kD, kH, kW, in]``. The
    P3-SAM checkpoint confirms it: ``sonata.enc.enc0.block0.cpe.0.weight`` has
    shape (48, 3, 3, 3, 48) (the alternative RSCK layout would be (3, 3, 3, 48, 48)).
  * Like torch.nn.Conv3d (cross-correlation, which spconv's own tests compare against),
    output site p accumulates ``W[:, a, b, c, :] @ x[p + (a, b, c) - k//2]`` for every
    active input site at that offset. Submanifold: output sites == input sites.
"""

from __future__ import annotations

import sys
import types
from typing import Sequence

import torch
import torch.nn as nn

__all__ = [
    "SparseConvTensor",
    "SparseModule",
    "SubMConv3d",
    "SparseConv3d",
    "SparseInverseConv3d",
    "SparseSequential",
    "install",
]

# Max elements of the gathered [rows, K, Cin] buffer per chunk (keeps memory bounded).
_GATHER_CHUNK_ELEMS = 64 * 1024 * 1024


def _triple(v) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    v = tuple(int(x) for x in v)
    assert len(v) == 3
    return v  # type: ignore[return-value]


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None,
                 voxel_num=None, indice_dict=None, benchmark=False, **_):
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.grid = grid
        self.voxel_num = voxel_num
        self.benchmark = benchmark

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, feature):
        new = SparseConvTensor(feature, self.indices, self.spatial_shape,
                               self.batch_size, self.grid, self.voxel_num,
                               self.indice_dict, self.benchmark)
        return new

    @property
    def spatial_size(self):
        n = 1
        for s in self.spatial_shape:
            n *= s
        return n

    def find_indice_pair(self, key):
        return self.indice_dict.get(key)

    def dense(self, channels_first: bool = True):
        C = self.features.shape[1]
        out = self.features.new_zeros((self.batch_size, *self.spatial_shape, C))
        idx = self.indices.long()
        out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = self.features
        if channels_first:
            out = out.permute(0, 4, 1, 2, 3).contiguous()
        return out

    def __repr__(self):
        return (f"SparseConvTensor(N={self.indices.shape[0]}, C={self.features.shape[1]}, "
                f"shape={self.spatial_shape}, bs={self.batch_size})")


def kernel_offsets(kernel_size, dilation=1, device=None) -> torch.Tensor:
    """[K, 3] offsets in weight-flattening order (kD major, kW minor), centred."""
    k = _triple(kernel_size)
    d = _triple(dilation)
    rng = [(torch.arange(k[i], device=device) - k[i] // 2) * d[i] for i in range(3)]
    g = torch.meshgrid(*rng, indexing="ij")
    return torch.stack([x.reshape(-1) for x in g], dim=1).long()


@torch.no_grad()
def build_subm_neighbors(indices: torch.Tensor, spatial_shape: Sequence[int],
                         kernel_size=3, dilation=1) -> torch.Tensor:
    """Return nbr [N, K] (int64): row of the input site at each kernel offset, -1 if none."""
    idx = indices.long()
    dev = idx.device
    offs = kernel_offsets(kernel_size, dilation, device=dev)  # [K,3]
    pad = offs.abs().max(0).values  # per-dim reach
    S = [int(spatial_shape[i]) + 2 * int(pad[i]) + 1 for i in range(3)]
    # Coordinates can (rarely) exceed spatial_shape; widen to the actual max.
    cmax = idx[:, 1:].max(0).values.tolist() if idx.shape[0] else [0, 0, 0]
    S = [max(S[i], int(cmax[i]) + 2 * int(pad[i]) + 1) for i in range(3)]
    s12 = S[1] * S[2]
    s012 = S[0] * s12

    def key(b, c):
        c = c + pad
        return b * s012 + c[:, 0] * s12 + c[:, 1] * S[2] + c[:, 2]

    b = idx[:, 0]
    c = idx[:, 1:]
    keys = key(b, c)
    sorted_keys, perm = torch.sort(keys)
    N = idx.shape[0]
    K = offs.shape[0]
    nbr = torch.empty((N, K), dtype=torch.long, device=dev)
    for k in range(K):
        q = key(b, c + offs[k])
        pos = torch.searchsorted(sorted_keys, q).clamp_(max=max(N - 1, 0))
        found = sorted_keys[pos] == q
        nbr[:, k] = torch.where(found, perm[pos], torch.full_like(pos, -1))
    return nbr


def subm_conv(features: torch.Tensor, nbr: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    """features [N, Cin], nbr [N, K], weight KRSC [Cout, kD, kH, kW, Cin]."""
    N, Cin = features.shape
    Cout = weight.shape[0]
    K = nbr.shape[1]
    w = weight.reshape(Cout, K, Cin).permute(1, 2, 0).reshape(K * Cin, Cout).to(features.dtype)
    fpad = torch.cat([features, features.new_zeros((1, Cin))], dim=0)
    nb = torch.where(nbr < 0, torch.full_like(nbr, N), nbr)
    rows = max(1, _GATHER_CHUNK_ELEMS // max(1, K * Cin))
    outs = []
    for s in range(0, N, rows):
        g = fpad[nb[s:s + rows]].reshape(-1, K * Cin)
        outs.append(g @ w)
    out = torch.cat(outs, dim=0) if outs else features.new_zeros((0, Cout))
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


class SparseModule(nn.Module):
    """Marker base class (spconv.pytorch.modules.SparseModule)."""


class SubMConv3d(SparseModule):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, indice_key=None, algo=None,
                 fp32_accum=None, name=None, **_):
        super().__init__()
        assert groups == 1, "groups != 1 not supported"
        assert all(s == 1 for s in _triple(stride)), "SubM conv has stride 1"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)
        self.dilation = _triple(dilation)
        self.indice_key = indice_key
        self.subm = True
        # spconv 2.x KRSC layout: [out, kD, kH, kW, in]
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight.view(out_channels, -1), a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _neighbors(self, x: SparseConvTensor) -> torch.Tensor:
        cache_key = (self.indice_key, self.kernel_size, self.dilation)
        nbr = x.indice_dict.get(cache_key) if self.indice_key is not None else None
        if nbr is None or nbr.shape[0] != x.indices.shape[0]:
            nbr = build_subm_neighbors(x.indices, x.spatial_shape, self.kernel_size, self.dilation)
            if self.indice_key is not None:
                x.indice_dict[cache_key] = nbr
        return nbr

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        if x.indices.shape[0] == 0:
            return x.replace_feature(x.features.new_zeros((0, self.out_channels)))
        nbr = self._neighbors(x)
        out = subm_conv(x.features, nbr, self.weight, self.bias)
        return x.replace_feature(out)

    def extra_repr(self):
        return (f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
                f"indice_key={self.indice_key!r}")


class _Unsupported(SparseModule):
    def __init__(self, *a, **k):
        super().__init__()
        raise NotImplementedError(
            f"{type(self).__name__} is not implemented by the explodinator spconv shim "
            "(Sonata/P3-SAM only uses SubMConv3d)")


class SparseConv3d(_Unsupported):
    pass


class SparseInverseConv3d(_Unsupported):
    pass


class SparseSequential(SparseModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        from collections import OrderedDict
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for k, m in args[0].items():
                self.add_module(k, m)
        else:
            for i, m in enumerate(args):
                self.add_module(str(i), m)
        for k, m in kwargs.items():
            self.add_module(k, m)

    def forward(self, x):
        for m in self._modules.values():
            if is_spconv_module(m):
                x = m(x)
            elif isinstance(x, SparseConvTensor):
                if x.indices.shape[0] != 0:
                    x = x.replace_feature(m(x.features))
            else:
                x = m(x)
        return x


def is_spconv_module(module) -> bool:
    return isinstance(module, SparseModule)


def install() -> None:
    """Register this shim as ``spconv`` / ``spconv.pytorch`` in sys.modules."""
    if "spconv" in sys.modules and getattr(sys.modules["spconv"], "__explodinator_shim__", False):
        return
    pkg = types.ModuleType("spconv")
    pkg.__explodinator_shim__ = True
    pt = types.ModuleType("spconv.pytorch")
    mods = types.ModuleType("spconv.pytorch.modules")
    mods.is_spconv_module = is_spconv_module
    mods.SparseModule = SparseModule
    mods.SparseSequential = SparseSequential
    for name in __all__:
        if name != "install":
            setattr(pt, name, globals()[name])
    pt.modules = mods
    pt.is_spconv_module = is_spconv_module
    pkg.pytorch = pt
    pkg.__version__ = "2.3.6+explodinator-shim"
    sys.modules["spconv"] = pkg
    sys.modules["spconv.pytorch"] = pt
    sys.modules["spconv.pytorch.modules"] = mods
