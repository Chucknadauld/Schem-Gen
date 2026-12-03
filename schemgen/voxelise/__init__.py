"""Voxelisers: `voxelise(mesh, settings) -> VoxelGrid`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..mesh import Mesh, resolve_axis
from ..voxelgrid import VoxelGrid
from .base import VoxeliseSettings, fit_mesh, lattice_hits, sample_colours, sample_texture
from .bvh_ray import voxelise_bvh_ray
from .fill import fill_interior
from .ncrb import voxelise_ncrb
from .ray import voxelise_ray
from .solid import voxelise_solid
from .thickness import voxelise_bvh_ray_thickness

Voxeliser = Callable[[Mesh, VoxeliseSettings, np.random.Generator], VoxelGrid]

VOXELISERS: dict[str, Voxeliser] = {
    "ray": voxelise_ray,
    "bvh_ray": voxelise_bvh_ray,
    "ncrb": voxelise_ncrb,
    "bvh_ray_thickness": voxelise_bvh_ray_thickness,
    "solid": voxelise_solid,
}


def voxelise(mesh: Mesh, settings: VoxeliseSettings) -> VoxelGrid:
    try:
        fn = VOXELISERS[settings.algorithm]
    except KeyError:
        raise ValueError(
            f"Unknown voxeliser {settings.algorithm!r}; available: {sorted(VOXELISERS)}"
        ) from None
    if settings.overlap_rule not in ("average", "first"):
        raise ValueError("overlap_rule must be 'average' or 'first'")
    if settings.constraint_axis == "longest":  # fit the longest side to `size` (sideways models)
        settings = replace(settings, constraint_axis=resolve_axis("longest", mesh.fit_dims()))
    rng = np.random.default_rng(settings.seed)
    grid = fn(mesh, settings, rng)
    if settings.fill_interior and settings.algorithm != "solid":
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
    "voxelise_bvh_ray_thickness",
    "voxelise_ncrb",
    "voxelise_ray",
    "voxelise_solid",
]
