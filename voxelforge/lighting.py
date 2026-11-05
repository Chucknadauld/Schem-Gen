"""Minecraft-style light map over a BlockGrid and the "add light to darkness" pass
(port of v1 `lighting.ts`, vectorised).

Light arrays are dense uint8 over the bounds padded by one block on every side. Positions
are valid where v1's `_limits` allow: columns that hold a block or are 4-adjacent to one, from
`min_y − 1` up to that column's highest block + 1. Sunlight starts at 15 above every valid
column and travels straight down undiminished; every other step attenuates by 1; opaque
blocks receive the value at their own cell but stop propagation (transparent blocks pass it
on). Emissive blocks start block light at 14.

Two intentional departures from v1: emissive sources light their neighbours even though they
are opaque (v1's `addEmissiveBlocks` never propagated because the source block itself blocks
it — the pass only did anything through `addLightToDarkness`), and the replacement emissive
block really is the closest in colour (v1's `setEmissiveBlock` compared against a constant
`minError` and always took the last candidate).
"""

from __future__ import annotations

import numpy as np

from ._types import U8, AnyArray, BoolArray
from .atlas import Atlas
from .blockgrid import BlockGrid
from .constants import EMISSIVE_BLOCKS, TRANSPARENT_BLOCKS
from .palette import Palette

SUN_MAX = 15
EMISSIVE_LEVEL = 14
_SHIFTS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def _shift(a: AnyArray, d: tuple[int, int, int]) -> AnyArray:
    """Array shifted by d so that out[p] = a[p - d] (zero-filled)."""
    out = np.zeros_like(a)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    for k, dk in enumerate(d):
        if dk > 0:
            src[k] = slice(0, a.shape[k] - dk)
            dst[k] = slice(dk, None)
        elif dk < 0:
            src[k] = slice(-dk, None)
            dst[k] = slice(0, a.shape[k] + dk)
    out[tuple(dst)] = a[tuple(src)]
    return out


def _attenuate(values: U8, emit: BoolArray, valid: BoolArray, max_iter: int = SUN_MAX) -> U8:
    """Spread light by −1 per step from cells in `emit` into `valid` cells (6-connected)."""
    vals = values.astype(np.int16)
    for _ in range(max_iter):
        src = np.where(emit, vals, 0)
        if not src.any():
            break
        best = vals.copy()
        for d in _SHIFTS:
            cand = _shift(src, d) - 1
            np.maximum(best, cand, out=best)
        best = np.where(valid, best, vals)
        if np.array_equal(best, vals):
            break
        vals = best
    return np.clip(vals, 0, 15).astype(np.uint8)


class LightMap:
    def __init__(self, bg: BlockGrid) -> None:
        self.bg = bg
        dx, dy, dz = (int(d) for d in bg.dims)
        self.shape = (dx + 2, dy + 2, dz + 2)
        self.transparent = np.array([n in TRANSPARENT_BLOCKS for n in bg.palette], dtype=bool)
        self.emissive = np.array([n in EMISSIVE_BLOCKS for n in bg.palette], dtype=bool)
        self.occupied = np.zeros(self.shape, dtype=bool)
        self.occupied[1:-1, 1:-1, 1:-1] = bg.blocks != 0
        self.passable = ~self.occupied
        self.passable[1:-1, 1:-1, 1:-1] |= self.transparent[bg.blocks]
        self._compute_valid()
        self.sun = np.zeros(self.shape, dtype=np.uint8)
        self.block = np.zeros(self.shape, dtype=np.uint8)

    def _compute_valid(self) -> None:
        occ_col = self.occupied.any(axis=1)  # (dx+2, dz+2)
        col = occ_col.copy()
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            col |= _shift(occ_col[:, None, :], (d[0], 0, d[1]))[:, 0, :]
        ys = np.arange(self.shape[1])[None, :, None]
        top = np.where(self.occupied, ys, -1).max(axis=1)  # highest block per column (padded y)
        top_col = top.copy()
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            top_col = np.maximum(top_col, _shift(top[:, None, :], (d[0], 0, d[1]))[:, 0, :] - 0)
        self.col_mask = col
        self.col_top = top_col  # padded y of the highest block in / next to the column
        self.valid = col[:, None, :] & (ys <= (top_col + 1)[:, None, :])

    def add_sunlight(self) -> None:
        # straight-down fill: every valid cell with only passable cells above it (within the column) is 15,
        # and the first blocking cell below that run gets 15 too (value is set at the block's own cell)
        blocking = (~self.passable).astype(np.int64)
        # count of blocking cells strictly above (larger y): reverse cumulative sum along y
        blocked_above = np.cumsum(blocking[:, ::-1, :], axis=1)[:, ::-1, :] - blocking
        lit = self.valid & (blocked_above == 0)
        self.sun[lit] = SUN_MAX
        # then every passable cell passes light on at −1 per step (v1 `_handleSunLightUpdates`)
        self.sun = _attenuate(self.sun, self.passable, self.valid)

    def add_emissive(self) -> None:
        src = np.zeros(self.shape, dtype=bool)
        src[1:-1, 1:-1, 1:-1] = self.emissive[self.bg.blocks]
        if not src.any():
            return
        self.block[src] = EMISSIVE_LEVEL
        self.block = _attenuate(self.block, self.passable | src, self.valid, EMISSIVE_LEVEL)

    def max_light(self) -> U8:
        return np.maximum(self.sun, self.block)

    def light_at_blocks(self) -> U8:
        """max(sun, block) at every cell of the (unpadded) grid."""
        return self.max_light()[1:-1, 1:-1, 1:-1]

    def add_point_source(self, p: tuple[int, int, int], level: int = EMISSIVE_LEVEL) -> None:
        """Set block light `level` at padded cell p and propagate it locally."""
        r = level
        lo = [max(p[k] - r, 0) for k in range(3)]
        hi = [min(p[k] + r + 1, self.shape[k]) for k in range(3)]
        sl = tuple(slice(lo[k], hi[k]) for k in range(3))
        sub = self.block[sl].copy()
        local = tuple(p[k] - lo[k] for k in range(3))
        sub[local] = max(int(sub[local]), level)
        src = np.zeros(sub.shape, dtype=bool)
        src[local] = True
        self.block[sl] = _attenuate(sub, self.passable[sl] | src, self.valid[sl], level)


def emissive_candidates(atlas: Atlas, palette: Palette | None) -> tuple[list[int], str | None]:
    """Atlas indices of emissive blocks to use for darkness, preferring the palette's own."""
    in_palette = [atlas.index[n] for n in (palette.blocks if palette else []) if n in EMISSIVE_BLOCKS]
    if in_palette:
        return in_palette, None
    in_atlas = [atlas.index[n] for n in atlas.names if n in EMISSIVE_BLOCKS]
    if not in_atlas:
        raise ValueError("no emissive blocks available in the atlas for lighting")
    return in_atlas, "palette has no emissive blocks; lighting uses emissive blocks from the whole atlas"


def add_light_to_darkness(
    bg: BlockGrid, atlas: Atlas, palette: Palette | None, threshold: int
) -> tuple[BlockGrid, list[str]]:
    """Swap every block whose light level is below `threshold` for the closest-colour emissive
    block, re-propagating light after each swap. Returns (new grid, warnings)."""
    warnings: list[str] = []
    if threshold <= 0 or bg.count == 0:
        return bg, warnings
    lm = LightMap(bg)
    lm.add_sunlight()
    lm.add_emissive()
    candidates, note = emissive_candidates(atlas, palette)
    if note:
        warnings.append(note)
    cand_cols = atlas.colours[candidates].astype(np.float64)

    blocks = bg.blocks.copy()
    palette_names = list(bg.palette)
    index_of = {n: i for i, n in enumerate(palette_names)}
    colours = bg.colour_at_positions()
    positions = bg.positions()
    local = positions - bg.origin
    light = lm.light_at_blocks()
    dark = np.flatnonzero(light[local[:, 0], local[:, 1], local[:, 2]] < threshold)
    converted = 0
    for i in dark:
        x, y, z = (int(v) for v in local[i])
        if int(max(lm.sun[x + 1, y + 1, z + 1], lm.block[x + 1, y + 1, z + 1])) >= threshold:
            continue
        col = colours[i].astype(np.float64) if colours is not None else atlas.colours[0].astype(np.float64)
        err = ((cand_cols - col) ** 2).sum(axis=1)
        name = atlas.names[candidates[int(np.argmin(err))]]
        if name not in index_of:
            index_of[name] = len(palette_names)
            palette_names.append(name)
        blocks[x, y, z] = index_of[name]
        lm.add_point_source((x + 1, y + 1, z + 1))
        converted += 1
    if converted:
        warnings.append(
            f"lighting: {converted:,} dark blocks replaced with emissive blocks (threshold {threshold})"
        )
    out = BlockGrid(blocks, palette_names, bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings))
    return out, warnings
