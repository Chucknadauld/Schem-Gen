"""`cut {below, above, axis, cap, tidy}`: slice the model flat, e.g. take the legs off a statue
to make a bust.

`below` / `above` are the share (0–1) of the model's height to remove from the bottom / top,
so a cut stays at the same place on the model when the size changes: layer
`min + round(below × height)` becomes the new bottom. `axis` is y (the default), x or z.

`cap` (on by default) closes the opening a hollow model shows at the cut with one flat layer,
coloured like the nearest blocks of the cut edge. The inside is taken from the whole model
(empty cells sealed off from the outside); when the model leaks, the cut layer's own outline is
filled instead. `tidy` (on by default) removes small pieces the cut leaves floating, such as the
tip of a hand that hung below the cut: a piece goes when it was part of something bigger before
the cut and is under a tenth the size of the biggest piece left of it. Separate parts the model
always had are kept.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..._types import BoolArray
from ...mesh import AXES
from ...voxelgrid import VoxelGrid
from ...voxelise.fill import interior_mask

TIDY_SHARE = 0.1  # pieces under this share of their body's biggest remaining piece are removed


def cut_layers(grid: VoxelGrid, below: float, above: float, axis: int = 1) -> tuple[int, int]:
    """The first and last layer kept along `axis` (world coordinates)."""
    lo0, hi0 = int(grid.bounds_min[axis]), int(grid.bounds_max[axis])
    n = hi0 - lo0 + 1
    return lo0 + int(round(below * n)), hi0 - int(round(above * n))


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    below = float(params.get("below", 0.0))
    above = float(params.get("above", 0.0))
    axis = AXES[str(params.get("axis", "y"))]
    if not (0.0 <= below < 1.0 and 0.0 <= above < 1.0):
        raise ValueError("cut: below and above are shares of the height, from 0 up to (not including) 1")
    if grid.count == 0 or (below <= 0.0 and above <= 0.0):
        return grid
    lo, hi = cut_layers(grid, below, above, axis)
    if lo > hi:
        raise ValueError("cut: the top and bottom cuts overlap, so nothing is left")
    c = grid.coords[:, axis]
    keep = (c >= lo) & (c <= hi)
    if keep.all():
        return grid
    out = grid.select(keep)
    if bool(params.get("cap", True)):
        faces = [lo] if lo > grid.bounds_min[axis] else []
        faces += [hi] if hi < grid.bounds_max[axis] else []
        out = _cap(grid, out, axis, faces)
    if bool(params.get("tidy", True)):
        out = _tidy(grid, out)
    return out


def _cap(whole: VoxelGrid, kept: VoxelGrid, axis: int, layers: list[int]) -> VoxelGrid:
    """Close the cut faces: one layer of blocks over each opening."""
    if kept.count == 0 or not layers:
        return kept
    inside = interior_mask(whole)  # in `whole`'s local frame
    occ = whole.dense_mask()
    new: list[np.ndarray] = []
    for layer in layers:
        i = layer - int(whole.bounds_min[axis])
        ring = np.take(occ, i, axis=axis)
        fill = np.take(inside, i, axis=axis)
        if not fill.any():  # the model leaks: fill the cut layer's own outline
            fill = ndimage.binary_fill_holes(ring) & ~ring
        if not fill.any():
            continue
        cells = np.argwhere(fill)
        local = np.insert(cells, axis, i, axis=1)
        new.append(local + whole.bounds_min)
    if not new:
        return kept
    coords = np.concatenate(new).astype(np.int64)
    colours = kept.colours[_nearest_on_layer(kept, coords, axis)]
    return VoxelGrid(
        np.concatenate([kept.coords, coords.astype(np.int32)]),
        np.concatenate([kept.colours, colours]),
        np.concatenate([kept.collisions, np.ones(len(coords), np.int32)]),
    )


def _nearest_on_layer(grid: VoxelGrid, coords: np.ndarray, axis: int) -> np.ndarray:
    """For each new cell, the index of the nearest existing voxel in its own layer (the cut edge)."""
    out = np.empty(len(coords), np.int64)
    occ = grid.dense_mask()
    lo = grid.bounds_min.astype(np.int64)
    for layer in np.unique(coords[:, axis]):
        rows = np.nonzero(coords[:, axis] == layer)[0]
        sl = np.take(occ, int(layer - lo[axis]), axis=axis)
        _d, idx = ndimage.distance_transform_edt(~sl, return_indices=True)
        other = [a for a in range(3) if a != axis]
        local = coords[rows] - lo
        near = np.empty((len(rows), 3), np.int64)
        near[:, axis] = layer
        for k, a in enumerate(other):
            near[:, a] = idx[k][local[:, other[0]], local[:, other[1]]] + lo[a]
        out[rows] = grid.index_of(near)
    return out


def _labels_at(grid: VoxelGrid, frame: VoxelGrid) -> tuple[np.ndarray, int]:
    """26-connected piece number of every voxel of `grid`, in `frame`'s bounds."""
    mask: BoolArray = np.zeros(tuple(int(d) for d in frame.dims), dtype=bool)
    local = grid.coords - frame.bounds_min
    mask[local[:, 0], local[:, 1], local[:, 2]] = True
    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    per_voxel = labels[local[:, 0], local[:, 1], local[:, 2]]
    return per_voxel, int(n)


def _tidy(whole: VoxelGrid, kept: VoxelGrid) -> VoxelGrid:
    """Remove the small pieces a cut broke off something bigger."""
    if kept.count == 0:
        return kept
    piece, n = _labels_at(kept, whole)
    if n <= 1:
        return kept
    body_all, _ = _labels_at(whole, whole)
    body = body_all[whole.index_of(kept.coords)]  # which original part each kept voxel came from
    size = np.bincount(piece, minlength=n + 1)
    piece_body = np.zeros(n + 1, np.int64)
    piece_body[piece] = body
    biggest = np.zeros(int(body_all.max()) + 1, np.int64)
    np.maximum.at(biggest, piece_body[1:], size[1:])
    drop = size < TIDY_SHARE * biggest[piece_body]
    drop[0] = False
    if not drop.any():
        return kept
    return kept.select(~drop[piece])
