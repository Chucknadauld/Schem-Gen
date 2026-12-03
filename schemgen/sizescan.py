"""Size scan: voxelise a model at a handful of nearby sizes and rank them by how well the blocks
cover the real surface, so a size where the grid happens to slice through a nose or lip is easy
to avoid.

Pure functions on explicit data (`Mesh` + `VoxeliseSettings` → list of scores). The same surface
sample points (barycentric coordinates on fixed triangles) are reused for every size, so scores
are comparable. A sample is a *hole* when no voxel centre lies within `HOLE_DISTANCE` of it
(0.75 voxel: a well-covered surface point has a centre within ~0.5, and 0.87 is the worst case,
half a voxel's diagonal, so this flags sizes where the grid cuts the surface badly). Holes in the
top `head_frac` of the model (the face, for a figure) count extra.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .mesh import AXES, Mesh, resolve_axis
from .voxelise import VoxeliseSettings, fit_mesh, voxelise

HOLE_DISTANCE = 0.75
HEAD_WEIGHT = 0.65  # share of the score taken by the head region


def candidate_sizes(target: int, span: int = 8, lo: int = 3, hi: int = 2000) -> list[int]:
    """Odd sizes within `span` of `target`, clamped to [lo, hi]."""
    first = max(lo, target - span)
    last = min(hi, target + span)
    return [n for n in range(first, last + 1) if n % 2 == 1]


def surface_samples(mesh: Mesh, count: int, seed: int = 0) -> tuple[Any, Any]:
    """`count` area-weighted points on the mesh as (triangle index (count,), barycentric (count,3))."""
    v = mesh.verts.astype(np.float64)[mesh.tris]  # (M,3,3)
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    if mesh.triangle_count == 0 or area.sum() <= 0:
        raise ValueError("size scan needs a mesh with surface area")
    rng = np.random.default_rng(seed)
    tri = rng.choice(mesh.triangle_count, size=count, p=area / area.sum())
    r1, r2 = rng.random(count), rng.random(count)
    flip = r1 + r2 > 1.0  # fold the square onto the triangle
    r1, r2 = np.where(flip, 1.0 - r1, r1), np.where(flip, 1.0 - r2, r2)
    bary = np.stack([1.0 - r1 - r2, r1, r2], axis=1)
    return tri, bary


def score_size(
    mesh: Mesh,
    settings: VoxeliseSettings,
    size: int,
    tri: Any,
    bary: Any,
    head_frac: float = 0.18,
) -> dict[str, Any]:
    """Voxelise at `size` and measure surface coverage. `quality` is 0–100, higher is better."""
    s = replace(settings, size=int(size), multisample=False, fill_interior=False)
    if s.constraint_axis == "longest":
        s = replace(s, constraint_axis=resolve_axis("longest", mesh.fit_dims()))
    grid = voxelise(mesh, s)
    if grid.count == 0:
        return {"size": int(size), "quality": 0.0, "holes": 1.0, "head_holes": 1.0, "voxels": 0}
    fitted = fit_mesh(mesh, s)[mesh.tris]  # (M,3,3) in voxel space
    pts = np.einsum("nk,nkc->nc", bary, fitted[tri])
    dist, _ = cKDTree(grid.coords.astype(np.float64)).query(pts)
    hole = dist > HOLE_DISTANCE
    up = pts[:, AXES[s.constraint_axis]]
    lo, hi = float(up.min()), float(up.max())
    head = up >= hi - head_frac * (hi - lo)
    holes = float(hole.mean())
    head_holes = float(hole[head].mean()) if head.any() else holes
    bad = HEAD_WEIGHT * head_holes + (1.0 - HEAD_WEIGHT) * holes
    return {
        "size": int(size),
        "quality": round(100.0 * (1.0 - bad), 2),
        "holes": round(holes, 4),
        "head_holes": round(head_holes, 4),
        "voxels": int(grid.count),
    }


def scan_sizes(
    mesh: Mesh,
    settings: VoxeliseSettings,
    sizes: list[int],
    target: int | None = None,
    samples: int = 30000,
    head_frac: float = 0.18,
    seed: int = 0,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Score every size; best first (ties go to the size nearest `target`)."""
    tri, bary = surface_samples(mesh, samples, seed)
    out: list[dict[str, Any]] = []
    for i, size in enumerate(sizes):
        row = score_size(mesh, settings, size, tri, bary, head_frac)
        out.append(row)
        if progress is not None:
            progress(i + 1, len(sizes), row)
    ref = target if target is not None else (sizes[len(sizes) // 2] if sizes else 0)
    out.sort(key=lambda r: (-r["quality"], abs(r["size"] - ref)))
    return out
