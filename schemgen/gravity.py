"""Last line of defence against falling blocks.

Assignment already keeps gravity blocks (sand, gravel, concrete powder, …) off air, but later steps
(block modifiers, scripts, stock limits, min per block) re-assign whole block types and can land
one on air. `support_falling` runs after all of them: every gravity block with air (or the edge
of the build) directly below becomes the best-matching block that does not fall, by the
assigner's own error, within stock. With `fallable: replace_fallable` every gravity block goes;
with `do_nothing` the grid is left alone (the report still counts them).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .atlas import Atlas
from .blockgrid import BlockGrid
from .constants import FALLABLE_BLOCKS, GRASS_LIKE_BLOCKS, TRANSPARENT_BLOCKS, namespace_block
from .stock import _cell_colours, _neighbour_flags, stock_item

if TYPE_CHECKING:
    from .assign import AssignSettings
    from .palette import Palette


def unsupported_mask(blocks: np.ndarray) -> np.ndarray:
    """True where a cell has air (or the bottom of the build) directly below. Axes are (x, y, z)."""
    below = np.pad(blocks, ((0, 0), (1, 0), (0, 0)))[:, :-1, :]
    return np.asarray(below == 0)


def falling_mask(bg: BlockGrid, everywhere: bool = False) -> np.ndarray:
    """Gravity blocks that would fall (or every gravity block when `everywhere`)."""
    fall = np.array([n in FALLABLE_BLOCKS for n in bg.palette], dtype=bool)
    mask = fall[bg.blocks]
    return np.asarray(mask if everywhere else mask & unsupported_mask(bg.blocks))


def support_falling(bg: BlockGrid, atlas: Atlas, palette: Palette, settings: AssignSettings) -> BlockGrid:
    """Replace every gravity block that would fall; see the module docstring."""
    from .assign import BlockMatcher

    if settings.fallable == "do_nothing" or bg.count == 0:
        return bg
    bad = falling_mask(bg, everywhere=settings.fallable == "replace_fallable")
    if not bad.any():
        return bg

    def solid_ok(n: str) -> bool:
        return atlas.has(n) and n not in FALLABLE_BLOCKS

    names = list(
        dict.fromkeys([n for n in palette.blocks if solid_ok(n)] + [n for n in bg.palette[1:] if solid_ok(n)])
    )
    if not names:  # a palette of nothing but gravity blocks: still never leave one hanging
        names = [n for n in atlas.names if solid_ok(n)]
        bg.warnings.append("gravity: palette has no block that stays up; used the nearest atlas block")

    cells = np.argwhere(bad)
    see_through = np.array([n in TRANSPARENT_BLOCKS for n in bg.palette], dtype=bool)
    atlas_of_pal = np.array([atlas.index[n] if atlas.has(n) else -1 for n in bg.palette], dtype=np.int64)
    colours = _cell_colours(bg, cells, atlas, atlas_of_pal)
    vis, _unsupported, covered = _neighbour_flags(bg, cells, see_through)
    if not settings.contextual_averaging:
        from .atlas.atlas import ALL_FACES

        vis[:] = ALL_FACES
    matcher = BlockMatcher(
        atlas,
        np.asarray(atlas.index_of(names), dtype=np.int64),
        settings.smoothness,
        settings.alpha_bias,
        settings.colour_space,
        {**palette.bias, **(settings.bias or {})},
    )
    err = matcher.errors(colours, vis.astype(np.uint8))
    grass = np.array([n in GRASS_LIKE_BLOCKS for n in names], dtype=bool)
    err[np.ix_(covered, grass)] = np.inf
    err[~np.isfinite(err).any(axis=1)] = 0.0  # only grass-like left: better than falling

    # stock: how many more of each item may still be placed
    stock = {namespace_block(k): int(v) for k, v in (palette.stock or {}).items()}
    used: dict[str, int] = {}
    for n, c in bg.counts():
        used[stock_item(n)] = used.get(stock_item(n), 0) + c
    for p in bg.blocks[bad]:  # the blocks being replaced free their stock
        it = stock_item(bg.palette[int(p)])
        used[it] -= 1
    room = {it: stock[it] - used.get(it, 0) for it in {stock_item(n) for n in names} if it in stock}

    choice = np.full(len(cells), -1, dtype=np.int64)
    over_stock = 0
    while (choice < 0).any():
        left = np.flatnonzero(choice < 0)
        open_col = np.array([room.get(stock_item(n), 1) > 0 for n in names], dtype=bool)
        if not open_col.any():  # out of stock everywhere: gravity wins, say so
            open_col[:] = True
            over_stock += len(left)
            room = {}
        e = np.where(open_col[None, :], err[left], np.inf)
        best = np.argmin(e, axis=1)
        best_err = e[np.arange(len(left)), best]
        for c in np.unique(best):
            rows = left[best == c]
            rows = rows[np.argsort(best_err[best == c], kind="stable")]
            it = stock_item(names[int(c)])
            take = rows if it not in room else rows[: max(room[it], 0)]
            choice[take] = c
            if it in room:
                room[it] -= len(take)

    palette_names = list(bg.palette)
    lookup = {n: i for i, n in enumerate(palette_names)}
    for c in np.unique(choice):
        if names[int(c)] not in lookup:
            lookup[names[int(c)]] = len(palette_names)
            palette_names.append(names[int(c)])
    blocks = bg.blocks.copy()
    blocks[cells[:, 0], cells[:, 1], cells[:, 2]] = np.array(
        [lookup[names[int(c)]] for c in choice], np.int32
    )
    out = BlockGrid(blocks, palette_names, bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings))
    out = out.compact()
    out.warnings.append(f"gravity: replaced {len(cells):,} gravity block(s) that would have fallen")
    if over_stock:
        out.warnings.append(
            f"gravity: {over_stock:,} of them had no in-stock replacement; used the best block anyway"
        )
    return out
