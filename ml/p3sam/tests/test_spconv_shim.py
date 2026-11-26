"""Validate the pure-PyTorch spconv / torch_scatter shims against straightforward references.

Run: uv run pytest -q tests/
"""

import numpy as np
import pytest
import torch

import p3sam_mac  # noqa: F401  (installs shims)
import spconv.pytorch as spconv
import torch_scatter
from p3sam_mac.spconv_shim import SubMConv3d, SparseConvTensor


def _random_sparse(seed, n_per_batch=600, grid=14, batch=2, cin=5):
    rng = np.random.default_rng(seed)
    idx = []
    for b in range(batch):
        flat = rng.choice(grid ** 3, size=n_per_batch, replace=False)
        xyz = np.stack(np.unravel_index(flat, (grid,) * 3), axis=1)
        idx.append(np.concatenate([np.full((n_per_batch, 1), b), xyz], axis=1))
    idx = np.concatenate(idx).astype(np.int32)
    perm = rng.permutation(len(idx))  # unsorted input order, like real data
    idx = idx[perm]
    feat = rng.standard_normal((len(idx), cin)).astype(np.float32)
    return idx, feat


def numpy_subm_reference(idx, feat, weight_krsc, bias):
    """Literal loop: out[p] = b + sum_{a,b,c} W[:, a,b,c, :] @ x[p + (a,b,c) - 1]."""
    lookup = {tuple(r): i for i, r in enumerate(idx.tolist())}
    W = weight_krsc.astype(np.float64)
    cout, kd, kh, kw, _ = W.shape
    out = np.tile(bias.astype(np.float64), (len(idx), 1))
    for i, (b, x, y, z) in enumerate(idx.tolist()):
        for a in range(kd):
            for bb in range(kh):
                for c in range(kw):
                    j = lookup.get((b, x + a - kd // 2, y + bb - kh // 2, z + c - kw // 2))
                    if j is not None:
                        out[i] += W[:, a, bb, c, :] @ feat[j].astype(np.float64)
    return out


@pytest.mark.parametrize("ksize", [3, 5])
def test_subm_matches_numpy(ksize):
    idx, feat = _random_sparse(0)
    torch.manual_seed(0)
    conv = SubMConv3d(5, 7, kernel_size=ksize, bias=True, indice_key="t")
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    x = SparseConvTensor(torch.from_numpy(feat), torch.from_numpy(idx), [14, 14, 14], 2)
    with torch.no_grad():
        y = conv(x).features.numpy()
    ref = numpy_subm_reference(idx, feat, conv.weight.detach().numpy(), conv.bias.detach().numpy())
    assert np.abs(y - ref).max() < 1e-4


def test_subm_matches_dense_conv3d():
    """spconv's SubM conv == torch Conv3d (padding k//2) sampled at the active sites."""
    idx, feat = _random_sparse(1)
    conv = SubMConv3d(5, 7, kernel_size=3, bias=True)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    x = SparseConvTensor(torch.from_numpy(feat), torch.from_numpy(idx), [14, 14, 14], 2)
    with torch.no_grad():
        y = conv(x).features
        dense = x.dense()  # [B, C, D, H, W]
        w = conv.weight.permute(0, 4, 1, 2, 3)  # KRSC -> [out, in, kD, kH, kW]
        yd = torch.nn.functional.conv3d(dense, w, conv.bias, padding=1)
        il = torch.from_numpy(idx).long()
        yd = yd.permute(0, 2, 3, 4, 1)[il[:, 0], il[:, 1], il[:, 2], il[:, 3]]
    assert (y - yd).abs().max().item() < 1e-4


def test_indice_key_cache_and_replace_feature():
    idx, feat = _random_sparse(2)
    conv = SubMConv3d(5, 5, kernel_size=3, indice_key="stage0")
    x = SparseConvTensor(torch.from_numpy(feat), torch.from_numpy(idx), [14, 14, 14], 2)
    with torch.no_grad():
        y = conv(x)
        assert len(x.indice_dict) == 1 and y.indice_dict is x.indice_dict
        y2 = conv(y)
    assert y2.features.shape == (len(idx), 5)
    assert spconv.modules.is_spconv_module(conv)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_subm_mps_matches_cpu():
    idx, feat = _random_sparse(3, n_per_batch=2000, grid=20, cin=48)
    conv = SubMConv3d(48, 48, kernel_size=3, indice_key="k")
    x = SparseConvTensor(torch.from_numpy(feat), torch.from_numpy(idx), [20, 20, 20], 2)
    with torch.no_grad():
        yc = conv(x).features
        conv_m = conv.to("mps")
        xm = SparseConvTensor(x.features.to("mps"), x.indices.to("mps"), [20, 20, 20], 2)
        ym = conv_m(xm).features.cpu()
    assert (yc - ym).abs().max().item() < 1e-4


@pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_segment_csr(reduce, device):
    rng = np.random.default_rng(4)
    counts = rng.integers(1, 6, size=50)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    src = rng.standard_normal((indptr[-1], 3)).astype(np.float32)
    fn = {"sum": np.sum, "mean": np.mean, "max": np.max, "min": np.min}[reduce]
    ref = np.stack([fn(src[indptr[i]:indptr[i + 1]], axis=0) for i in range(len(counts))])
    out = torch_scatter.segment_csr(torch.from_numpy(src).to(device),
                                    torch.from_numpy(indptr).to(device), reduce=reduce)
    assert np.abs(out.cpu().numpy() - ref).max() < 1e-5
