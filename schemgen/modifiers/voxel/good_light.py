"""`good_light {amount}` — studio lighting that looks right from every side.

`light` is one lamp: great from the front, but the back of a statue goes dark. Good lighting is
the soft, all-around light of an overcast sky plus a sun overhead, the way a model looks in a
3D viewer, baked into the colours before blocks are matched:

    sky     = share of the sky (15 directions over the upper half) a surface sees within
              `reach` blocks, each direction weighted by how squarely the surface faces it,
              so creases, armpits and the space under a chin get less
    top     = 0.5 + 0.5 · normal.y — tops a little brighter than undersides
    crease  = 1 − 0.5 · how much more solid than a flat wall the close neighbourhood is
    light   = sky · (0.55 + 0.45 · top) · crease

The result is scaled so the middle of the surface keeps its own colour: the better-lit half gets
up to 30% brighter, the rest darker, down to 30% in the deepest creases (colours stay in range
without changing hue). So it adds shape without making the build darker overall. `amount`
0..1 blends it in (1 = full). Only the outside of the model is lit; hidden inside blocks keep their colour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..._types import F32, AnyArray
from ...voxelgrid import VoxelGrid
from .light import _sample, shadowed, surface_frame

REF_PERCENTILE = 50.0  # the middle of the surface keeps its own colour
MIN_GAIN, MAX_GAIN = 0.3, 1.3  # the deepest creases keep 30%; the best-lit parts get 30% brighter
CONTRAST = 1.35  # how strongly the light shapes the model


def sky_directions() -> AnyArray:
    """(15,3) unit vectors: straight up, 6 at 55° and 8 at 20° above the horizon."""
    dirs = [(0.0, 1.0, 0.0)]
    for count, el in ((6, 55.0), (8, 20.0)):
        e = np.radians(el)
        for k in range(count):
            a = 2 * np.pi * (k + 0.5 * (count == 6)) / count
            dirs.append((np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)))
    return np.asarray(dirs, dtype=np.float64)


def _outside(grid: VoxelGrid) -> AnyArray:
    """(N,) True for voxels with at least one empty face neighbour (the ones you can see)."""
    occ = grid.dense_mask(pad=1)
    inner = ndimage.binary_erosion(occ, structure=ndimage.generate_binary_structure(3, 1))
    p = (grid.coords.astype(np.int64) - grid.bounds_min.astype(np.int64)) + 1
    out: AnyArray = ~_sample(inner, p)
    return out


def light_factor(grid: VoxelGrid, amount: float = 1.0) -> F32:
    """(N,) brightness factor per voxel (1 = unchanged)."""
    amount = float(np.clip(amount, 0.0, 1.0))
    factor = np.ones(grid.count, dtype=np.float64)
    if grid.count == 0 or amount <= 0:
        return factor.astype(np.float32)
    solid, blur, p, normal, flat = surface_frame(grid)
    seen = _outside(grid) & ~flat
    if not seen.any():
        return factor.astype(np.float32)
    n, ps = normal[seen], p[seen].astype(np.float64)
    reach = float(np.clip(0.12 * max(grid.dims), 6.0, 40.0))

    dirs = sky_directions()
    weight_sum = np.zeros(len(n))
    open_sum = np.zeros(len(n))
    for d in dirs:
        w = np.clip(n @ d, 0.0, None) + 0.1  # facing it counts most; a little light bounces in
        start = ps + n * 1.5 + d  # step off the surface before marching
        blocked = shadowed(solid, start, d, max_dist=reach)
        weight_sum += w
        open_sum += w * ~blocked
    sky = open_sum / weight_sum
    top = 0.5 + 0.5 * n[:, 1]
    crowd = np.clip((_sample(blur, p[seen]) - 0.5) * 2.0, 0.0, 1.0)
    light = sky * (0.55 + 0.45 * top) * (1.0 - 0.5 * crowd)

    ref = max(float(np.percentile(light, REF_PERCENTILE)), 1e-3)
    gain = np.clip((light / ref) ** CONTRAST, MIN_GAIN, MAX_GAIN)
    factor[seen] = 1.0 + amount * (gain - 1.0)
    return factor.astype(np.float32)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    amount = float(params.get("amount", params.get("value", 1.0)))
    if grid.count == 0 or amount <= 0:
        return grid
    cols = grid.colours.copy()
    rgb = cols[:, :3] * light_factor(grid, amount)[:, None]
    over = rgb.max(axis=1, keepdims=True)
    rgb = np.where(over > 1.0, rgb / np.maximum(over, 1e-6), rgb)  # keep the hue, not a clipped one
    cols[:, :3] = np.clip(rgb, 0.0, 1.0)
    return grid.replace(colours=cols)
