"""`bvh_ray` voxeliser (v1 "BVH Ray-based", `bvh-ray-voxeliser.ts`).

v1 casts one ray per integer lattice line over the *whole* mesh bounds against a BVH and turns
every intersection along the ray into a voxel. For axis-aligned lattice rays the set of
(ray, triangle) intersections is exactly the per-triangle lattice evaluated by
`lattice_hits` (a lattice line outside a triangle's own floor(min)..floor(max) range cannot
cross it), so no BVH is needed: the whole thing is one vectorised pass. What is kept from v1:
the colour is sampled at the exact hit point, and hits are ordered ray-major (X-plane rays,
then Y, then Z) for the `first` overlap rule.
"""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from ..voxelgrid import VoxelGrid, js_round
from .base import VoxeliseSettings, fit_mesh, lattice_hits, sample_colours


def voxelise_bvh_ray(
    mesh: Mesh, settings: VoxeliseSettings, rng: np.random.Generator | None = None
) -> VoxelGrid:
    rng = rng or np.random.default_rng(settings.seed)
    verts = fit_mesh(mesh, settings)
    tv = verts[mesh.tris]

    idx_parts = []
    pts_parts = []
    key_parts = []
    for axis in range(3):
        idx, pts = lattice_hits(tv, axis, settings.chunk_candidates)
        b, c = (i for i in range(3) if i != axis)
        # ray-major ordering key: axis, then lattice (b outer, c inner), then hit order along the ray
        lb = np.floor(pts[:, b] + 0.5).astype(np.int64)
        lc = np.floor(pts[:, c] + 0.5).astype(np.int64)
        key_parts.append((axis, lb, lc, pts[:, axis].copy()))
        idx_parts.append(idx)
        pts_parts.append(pts)
    idx_all = np.concatenate(idx_parts)
    pts_all = np.concatenate(pts_parts)
    axis_all = np.concatenate([np.full(len(k[1]), k[0]) for k in key_parts])
    lb_all = np.concatenate([k[1] for k in key_parts])
    lc_all = np.concatenate([k[2] for k in key_parts])
    t_all = np.concatenate([k[3] for k in key_parts])
    order = np.lexsort((t_all, lc_all, lb_all, axis_all))
    idx_all = idx_all[order]
    pts_all = pts_all[order]

    colours = sample_colours(mesh, tv, idx_all, pts_all, settings.multisample, rng)
    positions = js_round(pts_all).astype(np.int64)
    return VoxelGrid.from_hits(positions, colours, settings.overlap_rule)
