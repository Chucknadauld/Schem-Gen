"""Python script API mirroring ObjToSchematic's Lua scripting (SPEC §6).

A voxel script defines `apply(vx, ctx)`, a block script `apply(bl, ctx)`; both may return
nothing (edits happen in place) or a new API object / grid. Positions are 3-tuples of ints —
floats raise, as in OtS. Colours are (r, g, b) or (r, g, b, a) ints in 0–255.

    def apply(vx, ctx):
        for v in vx.get_all():
            r, g, b = v.col
            vx.set(v.pos, (b, g, r))

    def apply(bl, ctx):
        bl.for_each(lambda b: bl.set(b.pos, "minecraft:stone") if b.pos[1] == 0 else None)

Scripts can also be generators: start from an empty grid (`voxelforge generate --script`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._types import F32, I32, AnyArray
from .atlas import Atlas
from .blockgrid import AIR, BlockGrid
from .constants import namespace_block
from .palette import Palette
from .preprocess import load_script
from .voxelgrid import VoxelGrid

Pos = tuple[int, int, int]


@dataclass
class Voxel:
    pos: Pos
    col: tuple[int, int, int]
    alpha: int = 255


@dataclass
class Block:
    pos: Pos
    name: str


@dataclass
class ScriptContext:
    seed: int = 0
    atlas: Atlas | None = None
    palette: Palette | None = None
    params: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default_factory=Path.cwd)
    log: list[str] = field(default_factory=list)

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + salt)

    @property
    def bounds(self) -> tuple[Pos, Pos] | None:
        return self._bounds

    _bounds: tuple[Pos, Pos] | None = None


def _check_pos(pos: Any) -> Pos:
    if isinstance(pos, np.ndarray):
        pos = pos.tolist()
    if not isinstance(pos, (tuple, list)) or len(pos) != 3:
        raise TypeError(f"position must be a 3-tuple of ints, got {pos!r}")
    out = []
    for v in pos:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(f"position components must be ints (got {v!r} in {pos!r}); round() them first")
        out.append(int(v))
    return out[0], out[1], out[2]


def _check_colour(col: Any) -> tuple[int, int, int, int]:
    if not isinstance(col, (tuple, list, np.ndarray)) or len(col) not in (3, 4):
        raise TypeError(f"colour must be (r, g, b[, a]) ints in 0..255, got {col!r}")
    vals = [int(round(float(v))) for v in col]
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError(f"colour components must be in 0..255, got {col!r}")
    if len(vals) == 3:
        vals.append(255)
    return vals[0], vals[1], vals[2], vals[3]


class VoxelsAPI:
    """Mutable view of a VoxelGrid with the OtS Lua voxel API."""

    def __init__(self, grid: VoxelGrid | None = None) -> None:
        self._data: dict[Pos, tuple[int, int, int, int]] = {}
        if grid is not None and grid.count:
            cols = np.clip(np.rint(grid.colours * 255.0), 0, 255).astype(np.int64)
            for (x, y, z), (r, g, b, a) in zip(grid.coords.tolist(), cols.tolist(), strict=True):
                self._data[(x, y, z)] = (r, g, b, a)

    @classmethod
    def from_arrays(cls, coords: AnyArray, colours: AnyArray) -> VoxelsAPI:
        return cls(VoxelGrid(np.asarray(coords), np.asarray(colours), np.ones(len(coords), np.int32)))

    def set(self, pos: Any, col: Any) -> None:
        self._data[_check_pos(pos)] = _check_colour(col)

    def get(self, pos: Any) -> tuple[int, int, int] | None:
        v = self._data.get(_check_pos(pos))
        return None if v is None else v[:3]

    def get_alpha(self, pos: Any) -> int | None:
        v = self._data.get(_check_pos(pos))
        return None if v is None else v[3]

    def has(self, pos: Any) -> bool:
        return _check_pos(pos) in self._data

    def get_all(self) -> list[Voxel]:
        return [Voxel(p, c[:3], c[3]) for p, c in self._data.items()]

    def remove(self, pos: Any) -> bool:
        return self._data.pop(_check_pos(pos), None) is not None

    def remove_all(self) -> None:
        self._data.clear()

    def for_each(self, fn: Callable[[Voxel], Any]) -> None:
        for v in self.get_all():
            fn(v)

    def count(self) -> int:
        return len(self._data)

    def bounds(self) -> tuple[Pos, Pos] | None:
        if not self._data:
            return None
        c = np.asarray(list(self._data), dtype=np.int64)
        lo, hi = c.min(axis=0), c.max(axis=0)
        return (int(lo[0]), int(lo[1]), int(lo[2])), (int(hi[0]), int(hi[1]), int(hi[2]))

    def as_arrays(self) -> tuple[I32, F32]:
        """(coords (N,3) int32, colours (N,4) float32 0..1) — numpy access for vectorised scripts."""
        if not self._data:
            return np.zeros((0, 3), np.int32), np.zeros((0, 4), np.float32)
        coords = np.asarray(list(self._data), dtype=np.int32)
        cols = np.asarray(list(self._data.values()), dtype=np.float32) / 255.0
        return coords, cols

    def set_arrays(self, coords: AnyArray, colours: AnyArray) -> None:
        """Replace the whole content from arrays (colours 0..1 float or 0..255 ints)."""
        c = np.asarray(colours, dtype=np.float64).reshape(-1, 4 if np.asarray(colours).shape[-1] == 4 else 3)
        if c.shape[1] == 3:
            c = np.concatenate([c, np.ones((len(c), 1))], axis=1)
        if c.size and c.max() <= 1.0:
            c = c * 255.0
        self._data = {}
        for p, col in zip(np.asarray(coords, dtype=np.int64).tolist(), c.tolist(), strict=True):
            self._data[(p[0], p[1], p[2])] = _check_colour(col)

    def to_grid(self) -> VoxelGrid:
        coords, cols = self.as_arrays()
        if len(coords) == 0:
            return VoxelGrid.empty()
        return VoxelGrid(coords, cols, np.ones(len(coords), np.int32))


class BlocksAPI:
    """Mutable view of a BlockGrid with the OtS Lua block API."""

    def __init__(self, grid: BlockGrid | None = None, atlas: Atlas | None = None) -> None:
        self.atlas = atlas
        self._data: dict[Pos, str] = {}
        if grid is not None and grid.count:
            names = grid.names_at_positions()
            for (x, y, z), n in zip(grid.positions().tolist(), names, strict=True):
                self._data[(x, y, z)] = n

    def set(self, pos: Any, name: str) -> bool:
        """Place a block; returns False (and does nothing) when the atlas does not know it."""
        p = _check_pos(pos)
        n = namespace_block(str(name))
        if self.atlas is not None and not self.atlas.has(n):
            return False
        self._data[p] = n
        return True

    def get(self, pos: Any) -> str | None:
        return self._data.get(_check_pos(pos))

    def has(self, pos: Any) -> bool:
        return _check_pos(pos) in self._data

    def get_all(self) -> list[Block]:
        return [Block(p, n) for p, n in self._data.items()]

    def remove(self, pos: Any) -> bool:
        return self._data.pop(_check_pos(pos), None) is not None

    def remove_all(self) -> None:
        self._data.clear()

    def for_each(self, fn: Callable[[Block], Any]) -> None:
        for b in self.get_all():
            fn(b)

    def count(self) -> int:
        return len(self._data)

    def as_arrays(self) -> tuple[I32, AnyArray]:
        if not self._data:
            return np.zeros((0, 3), np.int32), np.zeros(0, dtype=object)
        return np.asarray(list(self._data), dtype=np.int32), np.asarray(
            list(self._data.values()), dtype=object
        )

    def to_grid(self, like: BlockGrid | None = None) -> BlockGrid:
        if not self._data:
            return BlockGrid(np.zeros((0, 0, 0), np.int32), [AIR], np.zeros(3, np.int32))
        coords, names = self.as_arrays()
        bg = BlockGrid.from_sparse(coords, list(names))
        if like is not None:
            bg.voxel_coords, bg.voxel_colours, bg.warnings = (
                like.voxel_coords,
                like.voxel_colours,
                list(like.warnings),
            )
        return bg


def _load(path: str | Path, base_dir: Path | None) -> Any:
    return load_script(path, base_dir)


def run_voxel_script(grid: VoxelGrid, path: str | Path, ctx: ScriptContext) -> VoxelGrid:
    module = _load(path, ctx.base_dir)
    api = VoxelsAPI(grid)
    ctx._bounds = api.bounds()
    result = module.apply(api, ctx)
    if isinstance(result, VoxelGrid):
        return result
    if isinstance(result, VoxelsAPI):
        api = result
    return api.to_grid()


def run_block_script(grid: BlockGrid, path: str | Path, ctx: ScriptContext) -> BlockGrid:
    module = _load(path, ctx.base_dir)
    api = BlocksAPI(grid, ctx.atlas)
    lo, hi = grid.origin, grid.origin + grid.dims - 1
    ctx._bounds = (
        ((int(lo[0]), int(lo[1]), int(lo[2])), (int(hi[0]), int(hi[1]), int(hi[2]))) if grid.count else None
    )
    result = module.apply(api, ctx)
    if isinstance(result, BlockGrid):
        return result
    if isinstance(result, BlocksAPI):
        api = result
    return api.to_grid(like=grid)


def generate_voxels(path: str | Path, ctx: ScriptContext) -> VoxelGrid:
    """Run a voxel script on an empty grid (generator mode)."""
    return run_voxel_script(VoxelGrid.empty(), path, ctx)


def iter_positions(lo: Iterable[int], hi: Iterable[int]) -> Iterable[Pos]:
    """Helper for scripts: every integer position in the inclusive box lo..hi."""
    (x0, y0, z0), (x1, y1, z1) = tuple(lo), tuple(hi)
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            for z in range(z0, z1 + 1):
                yield x, y, z
