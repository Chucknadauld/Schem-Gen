"""Geometric voxel modifiers: downsample, crop, translate, mirror, rotate90, script."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import AnyArray
from ...mesh import AXES
from ...voxelgrid import VoxelGrid


def _vec(v: Any, name: str) -> AnyArray:
    arr = np.asarray(v, dtype=np.int64).ravel()
    if arr.size != 3:
        raise ValueError(f"{name} must have 3 integer components, got {v!r}")
    return arr


def downsample(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    """Merge `factor`³ cells into one. `or` keeps a cell if any member exists (preserves thin
    shells); `majority` needs more than half of the members."""
    factor = int(params.get("factor", params.get("value", 2)))
    rule = str(params.get("rule", "or"))
    if factor < 1:
        raise ValueError("downsample factor must be >= 1")
    if factor == 1 or grid.count == 0:
        return grid
    coarse = np.floor_divide(grid.coords.astype(np.int64), factor)
    # merge colours by mean; count members per coarse cell
    from ...voxelgrid import decode_keys, encode_keys

    keys = encode_keys(coarse)
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    cols = (
        np.stack(
            [
                np.bincount(inverse, weights=grid.colours[:, c].astype(np.float64), minlength=len(uniq))
                for c in range(4)
            ],
            axis=1,
        )
        / counts[:, None]
    )
    if rule == "or":
        keep = np.ones(len(uniq), dtype=bool)
    elif rule == "majority":
        keep = counts > (factor**3) / 2.0
    else:
        raise ValueError("downsample rule must be 'or' or 'majority'")
    return VoxelGrid(decode_keys(uniq[keep]), cols[keep].astype(np.float32), counts[keep].astype(np.int32))


def crop(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    lo = _vec(params.get("min", grid.bounds_min), "crop min")
    hi = _vec(params.get("max", grid.bounds_max), "crop max")
    c = grid.coords.astype(np.int64)
    keep = ((c >= lo) & (c <= hi)).all(axis=1)
    return grid.select(keep)


def translate(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    off = _vec(params.get("offset", params.get("value", [0, 0, 0])), "translate offset")
    return grid.replace(coords=grid.coords.astype(np.int64) + off)


def mirror(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    """Mirror across the grid's centre plane on `axis` (keeps the bounds)."""
    axis = AXES[str(params.get("axis", params.get("value", "x")))]
    c = grid.coords.astype(np.int64).copy()
    c[:, axis] = grid.bounds_min[axis] + grid.bounds_max[axis] - c[:, axis]
    return grid.replace(coords=c)


def rotate90(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    """Rotate by `times` × 90° about `axis` around the grid's integer centre (floor)."""
    axis = AXES[str(params.get("axis", "y"))]
    times = int(params.get("times", params.get("value", 1))) % 4
    if times == 0 or grid.count == 0:
        return grid
    a, b = [i for i in range(3) if i != axis]
    centre = (grid.bounds_min.astype(np.int64) + grid.bounds_max.astype(np.int64)) // 2
    c = grid.coords.astype(np.int64) - centre
    for _ in range(times):
        c[:, a], c[:, b] = -c[:, b], c[:, a].copy()
    return grid.replace(coords=c + centre)


def script(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    from ...scripting import ScriptContext, run_voxel_script

    path = params.get("path") or params.get("value") or params.get("script")
    if not path:
        raise ValueError("script modifier needs 'path: file.py'")
    extra = {k: v for k, v in params.items() if k not in ("path", "value", "script")}
    sctx = ScriptContext(
        seed=getattr(ctx, "seed", 0),
        atlas=getattr(ctx, "atlas", None),
        palette=getattr(ctx, "palette", None),
        params=extra,
        base_dir=getattr(ctx, "base_dir", None) or __import__("pathlib").Path.cwd(),
    )
    return run_voxel_script(grid, str(path), sctx)
