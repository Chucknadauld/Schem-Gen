"""Voxelisers: `voxelise(mesh, settings) -> VoxelGrid`."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..mesh import Mesh
from ..voxelgrid import VoxelGrid
from .base import VoxeliseSettings, fit_mesh, lattice_hits, sample_colours, sample_texture
from .bvh_ray import voxelise_bvh_ray
from .fill import fill_interior
from .ray import voxelise_ray

Voxeliser = Callable[[Mesh, VoxeliseSettings, np.random.Generator], VoxelGrid]

VOXELISERS: dict[str, Voxeliser] = {
    "ray": voxelise_ray,
    "bvh_ray": voxelise_bvh_ray,
}
# phase 2: "ncrb", "bvh_ray_thickness", "solid"


def voxelise(mesh: Mesh, settings: VoxeliseSettings) -> VoxelGrid:
    try:
        fn = VOXELISERS[settings.algorithm]
    except KeyError:
        raise ValueError(
            f"Unknown voxeliser {settings.algorithm!r}; available: {sorted(VOXELISERS)}"
        ) from None
    if settings.overlap_rule not in ("average", "first"):
        raise ValueError("overlap_rule must be 'average' or 'first'")
    rng = np.random.default_rng(settings.seed)
    grid = fn(mesh, settings, rng)
    if settings.fill_interior:
        grid = fill_interior(grid)
    return grid


__all__ = [
    "VOXELISERS",
    "VoxeliseSettings",
    "fill_interior",
    "fit_mesh",
    "lattice_hits",
    "sample_colours",
    "sample_texture",
    "voxelise",
    "voxelise_bvh_ray",
    "voxelise_ray",
]
