"""Colour → block assignment. Port of v1 `block_assigner.ts` + `block_mesh.ts`, vectorised.

For every voxel:
    face_vis = 6-bit mask of exposed faces (neighbour absent or non-opaque) if contextual
               averaging is on, else all faces
    for each palette block:
        ctx_colour, ctx_std = mean colour / mean std of the exposed faces (block colour, 0 if none)
        rgb_err = squared RGBA distance (alpha weighted by ALPHA_BIAS, 1.0 in v1)
        err     = lerp(smoothness, rgb_err, ctx_std) = (1 - s) * rgb_err + s * ctx_std
    pick the minimum
The search runs once per unique (colour, face_vis) pair (v1's memo key).

`match: brightness` (the default `auto` picks it for 2–3 block palettes) ignores hue: blocks are
ranked dark → light and every voxel takes the block for its brightness rank within the model,
so two dark blocks like obsidian and crying obsidian split the model into its darker and lighter
halves instead of one block winning almost everywhere. `balance` −1..1 shifts the split toward
more dark or more light blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._types import F32, I64, U8, AnyArray, BoolArray
from .atlas import Atlas
from .atlas.atlas import ALL_FACES
from .blockgrid import AIR, BlockGrid
from .constants import ALPHA_BIAS, FALLABLE_BLOCKS, GRASS_LIKE_BLOCKS, TRANSPARENT_BLOCKS
from .palette import Palette
from .voxelgrid import VoxelGrid

# Neighbour offsets in EFaceVisibility bit order (v1 `getFaceVisibility`):
# Up(+y) Down(-y) North(+x) East(+z) South(-x) West(-z)
FACE_OFFSETS = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]], dtype=np.int64)
MATCH_CHUNK = 4096


@dataclass
class AssignSettings:
    contextual_averaging: bool = True
    smoothness: float = 0.2
    fallable: str = "replace_falling"  # replace_falling | replace_fallable | do_nothing
    lighting: bool = False
    light_threshold: int = 1
    colour_space: str = "rgb"
    alpha_bias: float = ALPHA_BIAS
    bias: dict[str, float] | None = None  # block name → added to its error (negative = favour it)
    match: str = "colour"  # colour | brightness | auto (brightness when the palette has 2–3 blocks)
    balance: float = 0.0  # brightness matching: −1 all dark … 0 even split … 1 all light


LUMA = np.array([0.2126, 0.7152, 0.0722])
TONE_AUTO_MAX_BLOCKS = 3


def match_mode(settings: AssignSettings, palette_size: int) -> str:
    m = settings.match
    if m == "auto":
        return "brightness" if 2 <= palette_size <= TONE_AUTO_MAX_BLOCKS else "colour"
    if m not in ("colour", "brightness"):
        raise ValueError("match must be 'colour', 'brightness' or 'auto'")
    return m


def face_visibility(grid: VoxelGrid) -> U8:
    """(N,) bit mask of faces whose neighbour is absent or non-opaque."""
    opaque = grid.opaque_mask()
    vis = np.zeros(grid.count, dtype=np.uint8)
    for bit, off in enumerate(FACE_OFFSETS):
        idx = grid.index_of(grid.coords.astype(np.int64) + off)
        blocked = (idx >= 0) & opaque[np.maximum(idx, 0)]
        vis |= (~blocked).astype(np.uint8) << np.uint8(bit)
    return vis


class BlockMatcher:
    """Nearest-block search over a fixed subset of atlas blocks."""

    def __init__(
        self,
        atlas: Atlas,
        block_indices: AnyArray,
        smoothness: float,
        alpha_bias: float,
        colour_space: str = "rgb",
        bias: dict[str, float] | None = None,
    ) -> None:
        self.atlas = atlas
        self.blocks = np.asarray(block_indices, dtype=np.int64)
        if self.blocks.size == 0:
            raise ValueError("block matcher needs at least one block")
        if colour_space not in ("rgb", "lab"):
            raise ValueError("colour_space must be 'rgb' or 'lab'")
        self.smoothness = float(smoothness)
        self.alpha_bias = float(alpha_bias)
        self.colour_space = colour_space
        self._ctx: dict[int, tuple[F32, F32]] = {}
        self.bias = np.zeros(len(self.blocks), dtype=np.float64)
        for i, b in enumerate(self.blocks):
            self.bias[i] = float((bias or {}).get(atlas.names[int(b)], 0.0))

    def _space(self, rgba: AnyArray) -> AnyArray:
        """Colours in the matching space: RGB as-is, or CIELAB/100 (alpha kept as 4th channel)."""
        c = np.asarray(rgba, dtype=np.float64)
        if self.colour_space == "lab":
            from .colour import lab_scaled

            return np.concatenate([lab_scaled(np.clip(c[..., :3], 0, 1)), c[..., 3:4]], axis=-1)
        return c

    def context(self, face_mask: int) -> tuple[F32, F32]:
        if face_mask not in self._ctx:
            col, std = self.atlas.contextual(self.blocks, face_mask)
            self._ctx[face_mask] = (self._space(col).astype(np.float32), std)
        return self._ctx[face_mask]

    def match(self, colours: AnyArray, face_vis: AnyArray) -> I64:
        """(U,4) colours + (U,) face masks → (U,) atlas block indices."""
        cols = self._space(np.asarray(colours, dtype=np.float64).reshape(-1, 4))
        fv = np.asarray(face_vis, dtype=np.int64).reshape(-1)
        out = np.empty(len(cols), dtype=np.int64)
        s = self.smoothness
        for mask in np.unique(fv):
            rows = np.flatnonzero(fv == mask)
            ctx_col, ctx_std = self.context(int(mask))
            ctx_col64 = ctx_col.astype(np.float64)
            std_term = s * ctx_std.astype(np.float64)[None, :]
            for start in range(0, len(rows), MATCH_CHUNK):
                r = rows[start : start + MATCH_CHUNK]
                diff = cols[r][:, None, :] - ctx_col64[None, :, :]  # (u,P,4)
                dist = (diff[..., :3] ** 2).sum(axis=-1) + self.alpha_bias * diff[..., 3] ** 2
                err = (1.0 - s) * dist + std_term + self.bias[None, :]
                out[r] = self.blocks[np.argmin(err, axis=1)]
        return out

    def errors(self, colours: AnyArray, face_vis: AnyArray) -> F32:
        """(U,4) colours + (U,) face masks → (U,P) error of every matcher block (same formula as
        `match`; column j is `self.blocks[j]`)."""
        cols = self._space(np.asarray(colours, dtype=np.float64).reshape(-1, 4))
        fv = np.asarray(face_vis, dtype=np.int64).reshape(-1)
        out = np.empty((len(cols), len(self.blocks)), dtype=np.float32)
        s = self.smoothness
        for mask in np.unique(fv):
            rows = np.flatnonzero(fv == mask)
            ctx_col, ctx_std = self.context(int(mask))
            ctx_col64 = ctx_col.astype(np.float64)
            std_term = s * ctx_std.astype(np.float64)[None, :]
            for start in range(0, len(rows), MATCH_CHUNK):
                r = rows[start : start + MATCH_CHUNK]
                diff = cols[r][:, None, :] - ctx_col64[None, :, :]
                dist = (diff[..., :3] ** 2).sum(axis=-1) + self.alpha_bias * diff[..., 3] ** 2
                out[r] = (1.0 - s) * dist + std_term + self.bias[None, :]
        return out

    def match_memo(self, colours: AnyArray, face_vis: AnyArray) -> I64:
        """`match` evaluated once per unique (colour, face_vis) pair."""
        cols = np.ascontiguousarray(colours, dtype=np.float32).reshape(-1, 4)
        fv = np.asarray(face_vis, dtype=np.uint32).reshape(-1, 1)
        if len(cols) == 0:
            return np.zeros(0, dtype=np.int64)
        key = np.concatenate([cols.view(np.uint32), fv], axis=1)
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        chosen = self.match(np.ascontiguousarray(uniq[:, :4]).view(np.float32), uniq[:, 4])
        return chosen[inverse.reshape(-1)]


class ToneMatcher:
    """Brightness-rank matching (same `match_memo` interface as BlockMatcher).

    `reference` is every voxel colour of the model: a voxel's rank is the share of the model
    darker than it, so the split adapts to dark and light models alike."""

    def __init__(self, atlas: Atlas, block_indices: AnyArray, reference: AnyArray, balance: float = 0.0):
        blocks = np.asarray(block_indices, dtype=np.int64)
        if blocks.size == 0:
            raise ValueError("block matcher needs at least one block")
        lum = atlas.colours[blocks, :3].astype(np.float64) @ LUMA
        self.blocks = blocks[np.argsort(lum, kind="stable")]
        self.ref = np.sort(np.asarray(reference, dtype=np.float64)[:, :3] @ LUMA)
        self.balance = float(np.clip(balance, -1.0, 1.0))

    def rank(self, colours: AnyArray) -> AnyArray:
        lum = np.asarray(colours, dtype=np.float64).reshape(-1, 4)[:, :3] @ LUMA
        lo = np.searchsorted(self.ref, lum, side="left")
        hi = np.searchsorted(self.ref, lum, side="right")
        out: AnyArray = (lo + hi) / (2.0 * max(len(self.ref), 1))  # ties share the middle rank
        return out

    def match_memo(self, colours: AnyArray, face_vis: AnyArray) -> I64:
        level = np.clip(self.rank(colours) + 0.5 * self.balance, 0.0, 1.0 - 1e-9)
        out: I64 = self.blocks[(level * len(self.blocks)).astype(np.int64)]
        return out


def _name_mask(atlas: Atlas, names: frozenset[str]) -> BoolArray:
    return np.array([n in names for n in atlas.names], dtype=bool)


def assign_blocks(
    grid: VoxelGrid, atlas: Atlas, palette: Palette, settings: AssignSettings | None = None
) -> BlockGrid:
    settings = settings or AssignSettings()
    warnings: list[str] = []
    if settings.fallable not in ("replace_falling", "replace_fallable", "do_nothing"):
        raise ValueError("fallable must be replace_falling, replace_fallable or do_nothing")
    bias = dict(palette.bias)
    bias.update(settings.bias or {})
    pal_idx = np.asarray(atlas.index_of(palette.blocks), dtype=np.int64)
    n = grid.count
    if n == 0:
        bg = BlockGrid(np.zeros((0, 0, 0), np.int32), [AIR], np.zeros(3, np.int32))
        bg.warnings = warnings
        return bg

    fv = face_visibility(grid) if settings.contextual_averaging else np.full(n, ALL_FACES, dtype=np.uint8)
    is_fallable = _name_mask(atlas, FALLABLE_BLOCKS)
    is_grass = _name_mask(atlas, GRASS_LIKE_BLOCKS)
    is_transparent = _name_mask(atlas, TRANSPARENT_BLOCKS)

    first_pool = pal_idx[~is_fallable[pal_idx]] if settings.fallable == "replace_fallable" else pal_idx
    if first_pool.size == 0:
        warnings.append("palette has only fallable blocks; 'replace_fallable' cannot replace them")
        first_pool = pal_idx
    tone = match_mode(settings, len(pal_idx)) == "brightness"

    def matcher_for(pool: I64) -> BlockMatcher | ToneMatcher:
        if tone:
            return ToneMatcher(atlas, pool, grid.colours, settings.balance)
        s = settings
        return BlockMatcher(atlas, pool, s.smoothness, s.alpha_bias, s.colour_space, bias)

    chosen = matcher_for(first_pool).match_memo(grid.colours, fv)

    # -- falling blocks ---------------------------------------------------------------
    supported = grid.contains(grid.coords.astype(np.int64) + np.array([0, -1, 0]))
    falling = is_fallable[chosen] & ~supported
    if settings.fallable == "replace_falling" and falling.any():
        pool = pal_idx[~is_fallable[pal_idx]]
        if pool.size == 0:
            warnings.append("palette has only fallable blocks; cannot replace falling blocks")
        else:
            chosen[falling] = matcher_for(pool).match_memo(grid.colours[falling], fv[falling])
    elif settings.fallable == "do_nothing" and falling.any():
        warnings.append(f"{int(falling.sum()):,} blocks will fall")

    # -- grass-like blocks under an opaque block ----------------------------------------
    grass_rows = np.flatnonzero(is_grass[chosen])
    if grass_rows.size:
        above = grid.index_of(grid.coords[grass_rows].astype(np.int64) + np.array([0, 1, 0]))
        covered = (above >= 0) & ~is_transparent[chosen[np.maximum(above, 0)]]
        redo = grass_rows[covered]
        pool = pal_idx[~is_grass[pal_idx]]
        if redo.size and pool.size:
            chosen[redo] = matcher_for(pool).match_memo(grid.colours[redo], fv[redo])

    # -- pack into a BlockGrid; palette in order of first use ---------------------------------
    uniq, first, inverse = np.unique(chosen, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(uniq), dtype=np.int32)
    rank[order] = np.arange(1, len(uniq) + 1, dtype=np.int32)
    names = [AIR] + [atlas.names[int(uniq[o])] for o in order]
    indices = rank[inverse.reshape(-1)]
    bg = BlockGrid.from_indices(grid.coords, indices, names, origin=grid.bounds_min, dims=grid.dims)
    bg.voxel_coords = grid.coords
    bg.voxel_colours = grid.colours
    bg.warnings = warnings
    if settings.lighting:
        from .lighting import add_light_to_darkness

        bg, light_warnings = add_light_to_darkness(bg, atlas, palette, settings.light_threshold)
        bg.warnings.extend(light_warnings)
    return bg
