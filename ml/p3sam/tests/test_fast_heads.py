"""fast_heads.heads_forward must match upstream P3SAM.forward (fp32)."""

import numpy as np
import pytest
import torch

from p3sam_mac import fast_heads
from p3sam_mac.segment import _DEFAULT_CKPT
from p3sam_mac.vendor.p3sam.auto_mask import P3SAM


@pytest.mark.skipif(not _DEFAULT_CKPT.exists(), reason="weights not downloaded")
def test_fast_heads_match_upstream():
    torch.manual_seed(0)
    m = P3SAM()
    m.load_state_dict(str(_DEFAULT_CKPT))
    m.eval()
    N, K = 3000, 7
    feats = torch.randn(N, 512)
    pts = torch.rand(N, 3) * 2 - 1
    prm = pts[torch.randperm(N)[:K]]
    with torch.no_grad():
        ref = m(feats[None].repeat(K, 1, 1), pts[None].repeat(K, 1, 1), prm[:, None].repeat(1, N, 1))
        out = fast_heads.heads_forward(m, feats, pts, prm)
    for a, b in zip(ref, out):
        assert (a - b).abs().max().item() < 1e-4
