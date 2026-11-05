"""Interior fill / hollowing on a VoxelGrid (SPEC §3 `fill_interior`, §4 `hollow_fill`)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .._types import F32, AnyArray, BoolArray
from ..voxelgrid import VoxelGrid


def interior_mask(grid: VoxelGrid) -> BoolArray:
    """Dense (dx,dy,dz) mask of empty cells not reachable from outside the bounds (6-connected)."""
    occ = grid.dense_mask(pad=1)
    empty = ~occ
    labels, _n = ndimage.label(empty)
    outside_label = labels[0, 0, 0]
    interior = empty & (labels != outside_label)
    out: BoolArray = interior[1:-1, 1:-1, 1:-1]
    return out


def fill_interior(grid: VoxelGrid, colour: AnyArray | None = None) -> VoxelGrid:
    """Add voxels for every interior cell. Colour = nearest surface voxel's colour, or a fixed
    RGBA when `colour` is given."""
    if grid.count == 0:
        return grid
    interior = interior_mask(grid)
    if not interior.any():
        return grid
    cells = np.argwhere(interior)
    coords = cells + grid.bounds_min
    if colour is not None:
        cols: F32 = np.broadcast_to(
            np.asarray(colour, dtype=np.float32).reshape(1, 4), (len(cells), 4)
        ).copy()
    else:
        occ = grid.dense_mask()
        _dist, (ix, iy, iz) = ndimage.distance_transform_edt(~occ, return_indices=True)
        nearest = np.stack([ix[interior], iy[interior], iz[interior]], axis=1) + grid.bounds_min
        cols = grid.colours[grid.index_of(nearest)]
    return VoxelGrid(
        np.concatenate([grid.coords, coords.astype(np.int32)]),
        np.concatenate([grid.colours, cols]),
        np.concatenate([grid.collisions, np.ones(len(cells), np.int32)]),
    )


def hollow(grid: VoxelGrid) -> VoxelGrid:
    """Keep only voxels that touch the outside (6-neighbourhood) — a 1-voxel shell."""
    if grid.count == 0:
        return grid
    occ = grid.dense_mask(pad=1)
    interior_empty = interior_mask(grid)
    solid = occ.copy()
    solid[1:-1, 1:-1, 1:-1] |= interior_empty  # treat enclosed air as solid so it does not count as outside
    outside = ~solid
    touches = np.zeros_like(occ)
    for axis in range(3):
        for d in (-1, 1):
            touches |= np.roll(outside, d, axis=axis)
    keep_dense = occ & touches
    local = grid.local_coords() + 1
    keep = keep_dense[local[:, 0], local[:, 1], local[:, 2]]
    return grid.select(keep)
