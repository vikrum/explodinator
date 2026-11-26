"""The vectorised nearest-part search in find_neighbor_part must match upstream's loop."""

import numpy as np

from p3sam_mac.vendor.p3sam import auto_mask as am


def _upstream_nearest(i, parts_aabb, parts_ids):
    min_dis, min_idx = np.inf, -1
    for j in range(len(parts_aabb)):
        if j == i or parts_ids[j] in (-1, -2):
            continue
        dis = am.aabb_distance(parts_aabb[i], parts_aabb[j])
        if dis < min_dis:
            min_dis, min_idx = dis, j
        elif dis == min_dis and am.aabb_volume(parts_aabb[j]) < am.aabb_volume(parts_aabb[min_idx]):
            min_idx = j
    return min_idx


def test_find_neighbor_part_matches_upstream():
    rng = np.random.default_rng(0)
    P = 300
    parts = [[k] for k in range(P)]  # one face per part, no adjacency -> all isolated
    adjacent = -np.ones((P, 3), dtype=np.int32)
    lo = rng.random((P, 3)).round(1)  # coarse grid -> plenty of exact ties
    hi = lo + rng.random((P, 3)).round(1)
    aabb = [[lo[k], hi[k]] for k in range(P)]
    ids = rng.choice([-2, -1, 0, 1, 2, 3], size=P).tolist()
    got = am.find_neighbor_part(parts, adjacent, aabb, ids)
    for i in range(P):
        if ids[i] in (-1, -2):
            assert got[i] == [_upstream_nearest(i, aabb, ids)], i
        else:
            assert got[i] == []
