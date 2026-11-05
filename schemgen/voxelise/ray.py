"""`ray` voxeliser (v1 "Ray-based", `ray-voxeliser.ts`).

Per triangle, rays along +X/+Y/+Z through every integer lattice line of the triangle's AABB.
Each hit yields a voxel at the hit point with the ray-axis coordinate rounded; the colour is
sampled at that *rounded* position (unlike `bvh_ray`, which samples at the exact hit point).
"""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from ..voxelgrid import VoxelGrid, js_round
from .base import VoxeliseSettings, fit_mesh, lattice_hits, sample_colours


def voxelise_ray(mesh: Mesh, settings: VoxeliseSettings, rng: np.random.Generator | None = None) -> VoxelGrid:
    rng = rng or np.random.default_rng(settings.seed)
    verts = fit_mesh(mesh, settings)
    tv = verts[mesh.tris]  # (M,3,3)

    idx_parts = []
    pos_parts = []
    axis_parts = []
    for axis in range(3):
        idx, pts = lattice_hits(tv, axis, settings.chunk_candidates)
        pos = pts
        pos[:, axis] = js_round(pos[:, axis])
        idx_parts.append(idx)
        pos_parts.append(pos)
        axis_parts.append(np.full(len(idx), axis, dtype=np.int64))
    idx_all = np.concatenate(idx_parts)
    pos_all = np.concatenate(pos_parts)
    axis_all = np.concatenate(axis_parts)
    # v1 order: triangle-major, then X, Y, Z rays, then lattice order (already preserved)
    order = np.argsort(idx_all * 3 + axis_all, kind="stable")
    idx_all = idx_all[order]
    pos_all = pos_all[order]

    colours = sample_colours(mesh, tv, idx_all, pos_all, settings.multisample, rng)
    positions = js_round(pos_all).astype(np.int64)
    return VoxelGrid.from_hits(positions, colours, settings.overlap_rule)
