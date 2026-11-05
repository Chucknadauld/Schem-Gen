"""BlockGrid: dense int32 index grid over the voxel bounds + ordered block-name palette."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from ._types import F32, I32, AnyArray, BoolArray

AIR = "minecraft:air"


@dataclass
class BlockGrid:
    blocks: I32  # (dx,dy,dz); 0 = air, otherwise index into `palette`
    palette: list[str]  # palette[0] == AIR
    origin: I32  # (3,) world coordinate of blocks[0,0,0]
    voxel_coords: I32 | None = None  # (N,3) original voxel coordinates (for colour lookups)
    voxel_colours: F32 | None = None  # (N,4)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.blocks = np.ascontiguousarray(self.blocks, dtype=np.int32)
        self.origin = np.asarray(self.origin, dtype=np.int32).reshape(3)
        if not self.palette or self.palette[0] != AIR:
            raise ValueError("BlockGrid.palette[0] must be minecraft:air")

    # -- construction -------------------------------------------------------------------
    @classmethod
    def from_sparse(cls, coords: AnyArray, names: list[str] | AnyArray, origin: AnyArray | None = None,
                    dims: AnyArray | None = None) -> BlockGrid:  # fmt: skip
        """Build from (N,3) coordinates and per-coordinate block names (or indices into
        `names` when a palette is given through `BlockGrid.from_indices`)."""
        c = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
        name_arr = np.asarray(names, dtype=object)
        uniq, inv = np.unique(name_arr, return_inverse=True)
        palette = [AIR] + [str(n) for n in uniq if n != AIR]
        lookup = {n: i for i, n in enumerate(palette)}
        idx = np.asarray([lookup[str(n)] for n in uniq], dtype=np.int32)[inv]
        return cls.from_indices(c, idx, palette, origin, dims)

    @classmethod
    def from_indices(
        cls,
        coords: AnyArray,
        indices: AnyArray,
        palette: list[str],
        origin: AnyArray | None = None,
        dims: AnyArray | None = None,
    ) -> BlockGrid:
        c = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
        if origin is None:
            origin = c.min(axis=0) if len(c) else np.zeros(3, np.int64)
        origin_a = np.asarray(origin, dtype=np.int64)
        if dims is None:
            dims = (c.max(axis=0) - origin_a + 1) if len(c) else np.zeros(3, np.int64)
        blocks = np.zeros(tuple(int(d) for d in np.asarray(dims)), dtype=np.int32)
        local = c - origin_a
        blocks[local[:, 0], local[:, 1], local[:, 2]] = np.asarray(indices, dtype=np.int32)
        return cls(blocks, list(palette), origin_a.astype(np.int32))

    # -- properties ---------------------------------------------------------------------
    @property
    def dims(self) -> I32:
        return np.asarray(self.blocks.shape, dtype=np.int32)

    @property
    def volume(self) -> int:
        return int(self.blocks.size)

    @property
    def count(self) -> int:
        return int(np.count_nonzero(self.blocks))

    def occupancy(self) -> BoolArray:
        out: BoolArray = self.blocks != 0
        return out

    def positions(self) -> I32:
        """(N,3) absolute coordinates of non-air blocks in x-major (sorted) order."""
        local = np.argwhere(self.blocks != 0)
        return (local + self.origin).astype(np.int32)

    def indices_at_positions(self) -> I32:
        local = np.argwhere(self.blocks != 0)
        return self.blocks[local[:, 0], local[:, 1], local[:, 2]]

    def names_at_positions(self) -> list[str]:
        return [self.palette[i] for i in self.indices_at_positions()]

    def counts(self) -> list[tuple[str, int]]:
        """Block counts sorted descending (air excluded)."""
        bc = np.bincount(self.blocks.ravel(), minlength=len(self.palette))
        items = [(self.palette[i], int(bc[i])) for i in range(1, len(self.palette)) if bc[i] > 0]
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        return items

    def used_palette(self) -> list[str]:
        return [AIR] + [n for n, _ in self.counts()]

    def compact(self) -> BlockGrid:
        """Drop unused palette entries; keeps first-use ordering of the remaining ones."""
        bc = np.bincount(self.blocks.ravel(), minlength=len(self.palette))
        keep = [0] + [i for i in range(1, len(self.palette)) if bc[i] > 0]
        remap = np.zeros(len(self.palette), dtype=np.int32)
        for new, old in enumerate(keep):
            remap[old] = new
        return BlockGrid(remap[self.blocks], [self.palette[i] for i in keep], self.origin,
                         self.voxel_coords, self.voxel_colours, list(self.warnings))  # fmt: skip

    def colour_at_positions(self) -> F32 | None:
        """Voxel colours aligned with `positions()`, when available."""
        if self.voxel_coords is None or self.voxel_colours is None:
            return None
        from .voxelgrid import VoxelGrid

        vg = VoxelGrid(self.voxel_coords, self.voxel_colours, np.ones(len(self.voxel_coords), np.int32))
        idx = vg.index_of(self.positions())
        cols = np.zeros((len(idx), 4), dtype=np.float32)
        ok = idx >= 0
        cols[ok] = vg.colours[idx[ok]]
        return cols

    # -- io -----------------------------------------------------------------------------
    def save_npz(self, path: str | Path) -> None:
        arrays: dict[str, AnyArray] = {
            "blocks": self.blocks,
            "palette": np.asarray(self.palette, dtype=object),
            "origin": self.origin,
        }
        if self.voxel_coords is not None and self.voxel_colours is not None:
            arrays["voxel_coords"] = self.voxel_coords
            arrays["voxel_colours"] = self.voxel_colours
        np.savez_compressed(path, **cast(dict[str, Any], arrays))

    @classmethod
    def load_npz(cls, path: str | Path) -> BlockGrid:
        with np.load(path, allow_pickle=True) as data:
            if "blocks" not in data:
                raise ValueError(f"{path} is not a block grid .npz (missing 'blocks')")
            vc = data["voxel_coords"] if "voxel_coords" in data else None
            vcol = data["voxel_colours"] if "voxel_colours" in data else None
            return cls(data["blocks"], [str(p) for p in data["palette"]], data["origin"], vc, vcol)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BlockGrid):
            return NotImplemented
        if self.blocks.shape != other.blocks.shape or not np.array_equal(self.origin, other.origin):
            return False
        a = np.asarray(self.palette, dtype=object)[self.blocks]
        b = np.asarray(other.palette, dtype=object)[other.blocks]
        return bool(np.array_equal(a, b))

    def block_counter(self) -> Counter[str]:
        return Counter(dict(self.counts()))
