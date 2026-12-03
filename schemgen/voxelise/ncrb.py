"""`ncrb` — Normal-Corrected Ray-Based voxeliser (v1 `normal-corrected-ray-voxeliser.ts`).

Differences from `ray`: the mesh is scaled by `size / dim` (not `size − 1`), the parity offset
is computed per axis from the rounded bounds (`ceil(max) − floor(min)` even → 0.5), each
triangle's lattice runs from `ceil(min) − offset` to `floor(max) + offset`, and every hit is
pushed half a voxel against the triangle's first-corner normal (`−0.5 · n₀`) before the
offset is added and the ray-axis coordinate is rounded. Tighter, less "fat" shells.
"""

from __future__ import annotations

import numpy as np

from ..mesh import AXES, Mesh
from ..voxelgrid import VoxelGrid, js_round
from .base import VoxeliseSettings, lattice_hits, sample_colours


def voxelise_ncrb(
    mesh: Mesh, settings: VoxeliseSettings, rng: np.random.Generator | None = None
) -> VoxelGrid:
    rng = rng or np.random.default_rng(settings.seed)
    verts = mesh.verts.astype(np.float64)
    lo_m, hi_m = verts.min(axis=0), verts.max(axis=0)
    dims = hi_m - lo_m
    if settings.voxel_size is not None:
        scale = np.full(3, 1.0 / settings.voxel_size)
    elif settings.size_xyz is not None:
        scale = np.array([s / d if d > 0 else 1.0 for s, d in zip(settings.size_xyz, dims, strict=True)])
    else:
        axis = AXES[settings.constraint_axis]
        ref = float(mesh.fit_dims()[axis])  # a posed mesh keeps the scale it had unposed
        if dims[axis] <= 0 or ref <= 0:
            raise ValueError(f"mesh has zero extent along the constraint axis {settings.constraint_axis!r}")
        scale = np.full(3, settings.size / ref)
    verts = (verts - (lo_m + hi_m) * 0.5) * scale  # v1 centres at import, then scales
    size_vec = np.ceil(verts.max(axis=0)) - np.floor(verts.min(axis=0))
    offset = np.where(size_vec % 2 == 0, 0.5, 0.0)

    tv = verts[mesh.tris]
    n0 = mesh.corner_normals()[:, 0].astype(np.float64)
    length = np.linalg.norm(n0, axis=1, keepdims=True)
    length[length == 0] = 1.0
    n0 = n0 / length

    tri_lo = np.ceil(tv.min(axis=1)) - offset  # lattice start per axis
    tri_hi = np.floor(tv.max(axis=1)) + offset
    idx_parts = []
    pos_parts = []
    axis_parts = []
    for axis in range(3):
        origin_a = np.ceil(tv[:, :, axis].min(axis=1)) - 1.0
        idx, pts = lattice_hits(tv, axis, settings.chunk_candidates, tri_lo, tri_hi, origin_a)
        p = pts - 0.5 * n0[idx] + offset
        p[:, axis] = js_round(p[:, axis])
        idx_parts.append(idx)
        pos_parts.append(p)
        axis_parts.append(np.full(len(idx), axis, dtype=np.int64))
    idx_all = np.concatenate(idx_parts)
    pos_all = np.concatenate(pos_parts)
    axis_all = np.concatenate(axis_parts)
    order = np.argsort(idx_all * 3 + axis_all, kind="stable")
    idx_all = idx_all[order]
    pos_all = pos_all[order]

    colours = sample_colours(mesh, tv, idx_all, pos_all, settings.multisample, rng)
    positions = js_round(pos_all).astype(np.int64)
    return VoxelGrid.from_hits(positions, colours, settings.overlap_rule)
