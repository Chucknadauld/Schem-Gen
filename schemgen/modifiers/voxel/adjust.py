"""Image-style colour adjustments on voxel colours (before block matching).

`adjust {brightness, contrast, saturation, gamma}` — brightness −1..1 (added), contrast 0..2
(1 = unchanged, about the mid grey), saturation 0..2 (1 = unchanged, 0 = greyscale), gamma
0.2..5 (1 = unchanged; >1 brightens mid-tones). Applied in that order, result clipped to 0..1.
`auto_levels {low, high}` — stretch luminance so the `low`/`high` percentiles (default 1 / 99)
map to 0 / 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import F32, AnyArray
from ...voxelgrid import VoxelGrid

_LUMA = np.array([0.2126, 0.7152, 0.0722])


def adjust_colours(
    rgb: AnyArray, brightness: float = 0.0, contrast: float = 1.0, saturation: float = 1.0, gamma: float = 1.0
) -> F32:
    c = np.asarray(rgb, dtype=np.float64)[..., :3].copy()
    if brightness:
        c += brightness
    if contrast != 1.0:
        c = (c - 0.5) * contrast + 0.5
    if saturation != 1.0:
        luma = (np.clip(c, 0, 1) @ _LUMA)[..., None]
        c = luma + (c - luma) * saturation
    c = np.clip(c, 0.0, 1.0)
    if gamma != 1.0 and gamma > 0:
        c = c ** (1.0 / gamma)
    return c.astype(np.float32)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    if grid.count == 0:
        return grid
    cols = grid.colours.copy()
    cols[:, :3] = adjust_colours(
        cols[:, :3],
        float(params.get("brightness", 0.0)),
        float(params.get("contrast", 1.0)),
        float(params.get("saturation", 1.0)),
        float(params.get("gamma", 1.0)),
    )
    return grid.replace(colours=cols)


def auto_levels(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    if grid.count == 0:
        return grid
    low = float(params.get("low", 1.0))
    high = float(params.get("high", 99.0))
    cols = grid.colours.astype(np.float64).copy()
    luma = np.clip(cols[:, :3], 0, 1) @ _LUMA
    lo, hi = np.percentile(luma, [low, high])
    if hi - lo < 1e-6:
        return grid
    scale = 1.0 / (hi - lo)
    cols[:, :3] = np.clip((cols[:, :3] - lo) * scale, 0.0, 1.0)
    return grid.replace(colours=cols.astype(np.float32))
