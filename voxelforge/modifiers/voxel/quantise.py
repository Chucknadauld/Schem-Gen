"""`quantise {factor}` — v1 "Colour accuracy" (`RGBAUtil.bin`).

Semantics (v1): `factor` is the number of bins per channel, so a LARGER factor keeps MORE
colours. v1's UI slider was 1.0–8.0 (default 5.0) and its headless config used 32; voxelforge
defaults to 32 because 5 bins posterise textured models badly (skin → magenta). Each channel
becomes `floor(floor(c * factor) * (255 / factor)) / 255`; alpha uses `ceil` instead of the
inner `floor` so that any non-zero alpha stays non-zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import F32
from ...voxelgrid import VoxelGrid


def bin_colours(colours: F32, factor: float) -> F32:
    if factor <= 0:
        raise ValueError("quantise factor must be > 0")
    c = colours.astype(np.float64)
    step = 255.0 / factor
    rgb = np.floor(np.floor(c[:, :3] * factor) * step)
    a = np.floor(np.ceil(c[:, 3:4] * factor) * step)
    out = np.concatenate([rgb, a], axis=1) / 255.0
    return out.astype(np.float32)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    factor = float(params.get("factor", params.get("value", 5.0)))
    return grid.replace(colours=bin_colours(grid.colours, factor))
