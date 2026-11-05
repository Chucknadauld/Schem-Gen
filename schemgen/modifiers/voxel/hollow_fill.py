"""`hollow_fill {mode: fill|hollow, colour}` — fill enclosed interiors or reduce to a 1-voxel shell."""

from __future__ import annotations

from typing import Any

from ...importers.materials import parse_colour
from ...voxelgrid import VoxelGrid
from ...voxelise.fill import fill_interior, hollow


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    mode = str(params.get("mode", params.get("value", "fill")))
    if mode == "fill":
        colour = params.get("colour", params.get("color"))
        return fill_interior(grid, parse_colour(colour) if colour is not None else None)
    if mode == "hollow":
        return hollow(grid)
    raise ValueError("hollow_fill mode must be 'fill' or 'hollow'")
