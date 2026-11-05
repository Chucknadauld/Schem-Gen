"""`bvh_ray_thickness` (v1 "bvh-ray-plus-thickness", PR #79): `bvh_ray` plus, for every hit, a
second voxel at `round(hit + 0.5 · normalize(cross(v2−v0, v1−v0)))` — half a voxel against the
winding normal — so walls come out two voxels thick and thin geometry has fewer holes."""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from ..voxelgrid import VoxelGrid, js_round
from .base import VoxeliseSettings, fit_mesh, lattice_hits, sample_colours


def voxelise_bvh_ray_thickness(
    mesh: Mesh, settings: VoxeliseSettings, rng: np.random.Generator | None = None
) -> VoxelGrid:
    rng = rng or np.random.default_rng(settings.seed)
    verts = fit_mesh(mesh, settings)
    tv = verts[mesh.tris]
    cross = np.cross(tv[:, 2] - tv[:, 0], tv[:, 1] - tv[:, 0])
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    length[length == 0] = 1.0
    push = 0.5 * cross / length  # (M,3)

    idx_parts = []
    pts_parts = []
    for axis in range(3):
        idx, pts = lattice_hits(tv, axis, settings.chunk_candidates)
        idx_parts.append(idx)
        pts_parts.append(pts)
    idx_all = np.concatenate(idx_parts)
    pts_all = np.concatenate(pts_parts)
    colours = sample_colours(mesh, tv, idx_all, pts_all, settings.multisample, rng)

    surface = js_round(pts_all)
    depth = js_round(pts_all + push[idx_all])
    # interleave (surface, depth) per hit so `first` keeps v1's insertion order; like v1, the
    # depth voxel is only added when it differs from the surface voxel (no double counting)
    positions = np.stack([surface, depth], axis=1).reshape(-1, 3).astype(np.int64)
    cols = np.repeat(colours, 2, axis=0)
    keep = np.ones(len(positions), dtype=bool)
    keep[1::2] = (depth != surface).any(axis=1)
    return VoxelGrid.from_hits(positions[keep], cols[keep], settings.overlap_rule)
