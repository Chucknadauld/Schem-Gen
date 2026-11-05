"""`dither {mode: ordered|random, magnitude}` — port of v1 `dither.ts`.

Offsets are defined in 0–255 colour space (magnitude 1–64, default 32) and applied to R, G
and B with the same offset. Like v1, results are not clipped to [0, 1]; the assigner's
distance metric copes with out-of-range values and renders clip for display.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import F32, I32, AnyArray
from ...voxelgrid import VoxelGrid

BAYER_4x4x4: I32 = np.array(
    [
        0, 16, 2, 18, 48, 32, 50, 34,
        6, 22, 4, 20, 54, 38, 52, 36,
        24, 40, 26, 42, 8, 56, 10, 58,
        30, 46, 28, 44, 14, 62, 12, 60,
        3, 19, 5, 21, 51, 35, 53, 37,
        1, 17, 7, 23, 49, 33, 55, 39,
        27, 43, 29, 45, 11, 59, 13, 61,
        25, 41, 31, 47, 9, 57, 15, 63,
    ],
    dtype=np.int32,
)  # fmt: skip


def ordered_offsets(coords: AnyArray, magnitude: float) -> F32:
    """Per-voxel offset in 0–255 units: `(M[i] / 64 - 0.5) * magnitude` with
    `i = |x % 4| + 4 |y % 4| + 16 |z % 4|` (JS `%` keeps the dividend's sign, hence `abs`)."""
    c = np.asarray(coords, dtype=np.int64)
    m = np.abs(np.fmod(c, 4))
    idx = m[:, 0] + 4 * m[:, 1] + 16 * m[:, 2]
    out: F32 = np.asarray((BAYER_4x4x4[idx] / 64.0 - 0.5) * magnitude, dtype=np.float32)
    return out


def random_offsets(n: int, magnitude: float, rng: np.random.Generator) -> F32:
    out = (rng.random(n) - 0.5) * magnitude
    return out.astype(np.float32)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    mode = str(params.get("mode", "ordered"))
    magnitude = float(params.get("magnitude", 32))
    if mode == "off" or magnitude == 0 or grid.count == 0:
        return grid
    if mode == "ordered":
        off = ordered_offsets(grid.coords, magnitude)
    elif mode == "random":
        seed = params.get("seed")
        rng = np.random.default_rng(int(seed)) if seed is not None else ctx.rng(1)
        off = random_offsets(grid.count, magnitude, rng)
    else:
        raise ValueError("dither mode must be 'ordered', 'random' or 'off'")
    colours = grid.colours.copy()
    colours[:, :3] += (off / 255.0)[:, None]
    return grid.replace(colours=colours)
