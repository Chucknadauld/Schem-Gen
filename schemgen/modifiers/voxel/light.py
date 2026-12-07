"""`light {azimuth, elevation, strength, shadows, occlusion}` — shine a lamp on the model.

Bakes shading into the voxel colours before blocks are matched, so the build shows its shape
even where the texture is flat (or when only two blocks are allowed):

    normal   = −gradient of the blurred solid model (inside filled, small gaps closed)
    direct   = max(0, normal · L), 0 where something sits between the voxel and the light
    crease   = 1 − occlusion · how much more solid than a flat wall the neighbourhood is
    colour  *= ((1 − strength) + strength · direct) · crease

`L` points at the light: `azimuth` 0 = from the front (+z, the side the `south` preview shows),
positive turns it toward +x, ±180 = from behind; `elevation` 0 = level, 90 = straight above.
`strength` 0..1 is how dark the side facing away gets (1 = black); `occlusion` 0..1 darkens
creases and folds. Lit faces keep their colour, so follow with `auto_tone` to brighten.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..._types import F32, I64, AnyArray, BoolArray
from ...voxelgrid import VoxelGrid

PAD = 4
BLUR_SIGMA = 2.0
STEP = 0.75  # shadow ray step in blocks
CHUNK = 200_000


def light_direction(azimuth: float, elevation: float) -> F32:
    az, el = np.radians(azimuth), np.radians(elevation)
    v = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], dtype=np.float64)
    out: F32 = (v / np.linalg.norm(v)).astype(np.float32)
    return out


def _solid(occ: BoolArray) -> BoolArray:
    """Occupancy with small gaps closed and the inside filled (a surface-only shell becomes a
    solid body, so its blurred gradient points out of the surface)."""
    closed = ndimage.binary_closing(occ, iterations=1) | occ
    filled: BoolArray = ndimage.binary_fill_holes(closed) | occ
    return filled


def _sample(field: AnyArray, idx: I64) -> AnyArray:
    return field[idx[:, 0], idx[:, 1], idx[:, 2]]


def shadowed(
    solid: BoolArray, start: AnyArray, direction: AnyArray, max_dist: float | None = None
) -> BoolArray:
    """(N,) True where a ray from `start` (dense-array coords) toward `direction` hits `solid`
    (within `max_dist` blocks when given)."""
    dims = np.asarray(solid.shape, dtype=np.float64)
    out = np.zeros(len(start), dtype=bool)
    d = np.asarray(direction, dtype=np.float64) * STEP
    reach = float(np.linalg.norm(dims)) if max_dist is None else float(max_dist)
    max_steps = int(np.ceil(reach / STEP)) + 1
    for s0 in range(0, len(start), CHUNK):
        pos = np.asarray(start[s0 : s0 + CHUNK], dtype=np.float64).copy()
        live = np.arange(len(pos))
        for _ in range(max_steps):
            if live.size == 0:
                break
            pos[live] += d
            p = pos[live]
            inside = ((p >= 0) & (p <= dims - 1)).all(axis=1)
            live = live[inside]
            if live.size == 0:
                break
            hit = _sample(solid, np.rint(pos[live]).astype(np.int64))
            out[s0 + live[hit]] = True
            live = live[~hit]
    return out


def surface_normal(occ: BoolArray, point: AnyArray) -> F32:
    """Outward surface direction (unit (3,)) of a dense occupancy grid near `point` (grid
    coordinates), the same smoothed direction `shade` lights by (the inside is filled first, so a
    one-block shell reads as a body). Falls back to "from the front" when unreadable."""
    solid = _solid(np.pad(occ, PAD))
    p = np.rint(np.asarray(point, dtype=np.float64)).astype(np.int64)
    p = np.clip(p, 0, np.asarray(occ.shape) - 1) + PAD
    r = 12  # only blur a box around the point
    lo = np.maximum(p - r, 0)
    hi = np.minimum(p + r + 1, solid.shape)
    box = solid[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].astype(np.float32)
    blur = ndimage.gaussian_filter(box, BLUR_SIGMA, mode="nearest")
    q = (p - lo)[None, :]
    steps = np.eye(3, dtype=np.int64)
    grad = np.array([float(_sample(blur, q + e)[0] - _sample(blur, q - e)[0]) for e in steps])
    length = float(np.linalg.norm(grad))
    out: F32 = (np.array([0.0, 0.0, 1.0]) if length < 1e-6 else -grad / length).astype(np.float32)
    return out


def surface_frame(grid: VoxelGrid) -> tuple[BoolArray, F32, I64, AnyArray, BoolArray]:
    """The solid body (padded by PAD), its blur, each voxel's place in them, the smoothed outward
    surface direction per voxel (N,3) and where that direction is unreadable (a lone sliver)."""
    solid = _solid(grid.dense_mask(pad=PAD))
    blur: F32 = ndimage.gaussian_filter(solid.astype(np.float32), BLUR_SIGMA, mode="constant")
    p: I64 = (grid.coords.astype(np.int64) - grid.bounds_min.astype(np.int64)) + PAD
    grad = np.stack(
        [_sample(blur, p + e) - _sample(blur, p - e) for e in np.eye(3, dtype=np.int64)], axis=1
    ).astype(np.float64)
    length = np.linalg.norm(grad, axis=1)
    flat: BoolArray = length < 1e-6
    normal = -grad / np.maximum(length, 1e-6)[:, None]
    return solid, blur, p, normal, flat


def shade(grid: VoxelGrid, params: dict[str, Any]) -> F32:
    """(N,) brightness factor per voxel (1 = fully lit)."""
    strength = float(np.clip(params.get("strength", 0.4), 0.0, 1.0))
    occlusion = float(np.clip(params.get("occlusion", 0.5), 0.0, 1.0))
    use_shadows = bool(params.get("shadows", True))
    L = light_direction(float(params.get("azimuth", -35.0)), float(params.get("elevation", 35.0)))

    solid, blur, p, normal, flat = surface_frame(grid)
    direct = np.clip(normal @ L.astype(np.float64), 0.0, 1.0)
    direct[flat] = 0.5  # no readable surface direction (a lone sliver): half lit
    if use_shadows and strength > 0:
        start = p + normal * 1.5 + L * 1.0  # step off the surface before marching
        direct[shadowed(solid, start, L)] = 0.0
    out = (1.0 - strength) + strength * direct
    if occlusion > 0:
        # a flat wall has about half of its neighbourhood solid; folds and creases have more
        crowd = np.clip((_sample(blur, p) - 0.5) * 2.0, 0.0, 1.0)
        out *= 1.0 - occlusion * crowd
    result: F32 = out.astype(np.float32)
    return result


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    if grid.count == 0:
        return grid
    cols = grid.colours.copy()
    cols[:, :3] = np.clip(cols[:, :3] * shade(grid, params)[:, None], 0.0, None)
    return grid.replace(colours=cols)
