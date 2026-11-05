"""`solid` voxeliser: the `bvh_ray` surface shell plus every enclosed interior cell, coloured
by the nearest surface voxel. For a watertight mesh this equals scanline/parity solid
voxelisation; for leaky meshes the flood fill from outside is more forgiving than parity."""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from ..voxelgrid import VoxelGrid
from .base import VoxeliseSettings
from .bvh_ray import voxelise_bvh_ray
from .fill import fill_interior


def voxelise_solid(
    mesh: Mesh, settings: VoxeliseSettings, rng: np.random.Generator | None = None
) -> VoxelGrid:
    return fill_interior(voxelise_bvh_ray(mesh, settings, rng))
