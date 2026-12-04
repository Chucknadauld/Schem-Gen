"""Stock limits: never use more of a block than the palette says you own.

A palette may carry `"stock": {"minecraft:oak_log": 1234, ...}` (item name → how many you have;
`*_horizontal` atlas variants share their item's stock). After assignment and the block
modifiers, `limit_to_stock` moves the extra blocks of every type that is over its stock to the
next-best block that still has stock left, using the assigner's own error (colour, smoothness,
exposed faces, bias). The blocks that stay are the ones whose replacement would cost the most,
so a scarce block is kept where it matters and given up where an alternative looks almost the same.
Moved blocks never become a falling block over air or a grass-like block under an opaque block.

Some blocks you can make 1:1 from another item you own without losing any (`MADE_FROM`: strip a
log with an axe, smelt quartz into smooth quartz). Such a block may use its own stock plus
whatever of its source the build does not place as-is (`effective_stock`), so 2 stripped birch
logs and a million birch logs are a million stripped birch logs, never a million of each.

`stash_totals` / `palette_from_stash` read a chest-tracker export (dimensions → containers →
items) into such a palette; only names and counts are kept, never container positions.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._types import I64, BoolArray
from .atlas import Atlas
from .blockgrid import BlockGrid
from .constants import FALLABLE_BLOCKS, GRASS_LIKE_BLOCKS, TRANSPARENT_BLOCKS, namespace_block

if TYPE_CHECKING:
    from .assign import AssignSettings
    from .palette import Palette

# Left out of a stash palette by default: see-through (the assigner would put glass in pale
# areas) or not stable (coral blocks die out of water).
STASH_EXCLUDE = [
    "minecraft:glass",
    "minecraft:*_stained_glass",
    "minecraft:tinted_glass",
    "minecraft:ice",
    "minecraft:*coral_block",
]


def _made_from() -> dict[str, str]:
    woods = ["oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak"]
    m: dict[str, str] = {}
    for w in woods:
        m[f"minecraft:stripped_{w}_log"] = f"minecraft:{w}_log"  # axe, instant
        m[f"minecraft:stripped_{w}_wood"] = f"minecraft:{w}_wood"
    for w in ["crimson", "warped"]:
        m[f"minecraft:stripped_{w}_stem"] = f"minecraft:{w}_stem"
        m[f"minecraft:stripped_{w}_hyphae"] = f"minecraft:{w}_hyphae"
    m["minecraft:stripped_bamboo_block"] = "minecraft:bamboo_block"
    for b in ["quartz", "stone", "sandstone", "red_sandstone", "basalt"]:  # furnace
        m[f"minecraft:smooth_{b}"] = "minecraft:quartz_block" if b == "quartz" else f"minecraft:{b}"
    return m


# block item -> the item it is made from 1:1 (each source feeds exactly one block)
MADE_FROM: dict[str, str] = _made_from()


def stock_item(name: str) -> str:
    """Item that a placed block costs (`oak_log_horizontal` → `oak_log`)."""
    return name[: -len("_horizontal")] if name.endswith("_horizontal") else name


def effective_stock(stock: dict[str, int], used: dict[str, int]) -> dict[str, int]:
    """Stock per item once `MADE_FROM` sources are shared out, given what the grid uses now.

    A source item first covers its own blocks (up to its stock); the rest of it goes to the block
    made from it. So `used[src] <= stock[src]` and `used[src] + used[made] <= stock[src] +
    stock[made]` both hold whenever every item stays within the returned caps. Items without a
    stock entry stay unlimited."""
    out = dict(stock)
    for made, src in MADE_FROM.items():
        if made not in stock or src not in stock:
            continue
        keep = min(stock[src], max(used.get(src, 0), 0))
        out[src] = keep
        out[made] = stock[made] + stock[src] - keep
    return out


def item_counts(bg: BlockGrid) -> dict[str, int]:
    """Blocks placed per stock item (a block and its `_horizontal` variant are one item)."""
    used: dict[str, int] = {}
    for n, c in bg.counts():
        used[stock_item(n)] = used.get(stock_item(n), 0) + c
    return used


def obtainable(stock: dict[str, int], item: str) -> int | None:
    """Most of `item` you could place (own stock + its `MADE_FROM` source); None = unlimited."""
    if item not in stock:
        return None
    src = MADE_FROM.get(item)
    return stock[item] + (stock.get(src, 0) if src else 0)


def stash_totals(data: dict[str, Any] | str | Path) -> Counter[str]:
    """Sum item counts over every container in a chest-tracker export
    (`{"dimensions": {dim: [{"items": {item: n}}, ...]}}`)."""
    d: dict[str, Any] = data if isinstance(data, dict) else json.loads(Path(data).expanduser().read_text())
    dims = d.get("dimensions")
    if not isinstance(dims, dict):
        raise ValueError("not a stash export: no 'dimensions' mapping")
    total: Counter[str] = Counter()
    for containers in dims.values():
        for c in containers:
            for item, n in (c.get("items") or {}).items():
                total[namespace_block(str(item))] += int(n)
    return total


def palette_from_stash(
    data: dict[str, Any] | str | Path,
    atlas: Atlas,
    name: str = "stash",
    min_count: int = 1,
    exclude: list[str] | None = None,
) -> Palette:
    """Palette of every atlas block you hold at least `min_count` of, with `stock` set."""
    import fnmatch

    from .palette import Palette

    totals = stash_totals(data)
    drop = STASH_EXCLUDE if exclude is None else exclude
    blocks: list[str] = []
    stock: dict[str, int] = {}
    for n in atlas.names:
        item = stock_item(n)
        have = totals.get(item, 0)
        could = have + totals.get(MADE_FROM.get(item, ""), 0)  # e.g. strip the logs you hold
        if could < max(min_count, 1) or any(fnmatch.fnmatchcase(item, p) for p in drop):
            continue
        blocks.append(n)
        stock[item] = have
        src = MADE_FROM.get(item)
        if src:
            stock[src] = totals.get(src, 0)  # the source must be limited too for sharing to work
    if not blocks:
        raise ValueError("no block in the stash export is in the atlas")
    return Palette(name, blocks, stock=stock)


def _cell_colours(bg: BlockGrid, cells: I64, atlas: Atlas, atlas_of_pal: I64) -> np.ndarray:
    """(N,4) voxel colour of each cell (local coords); atlas colour where no voxel colour exists."""
    dims = np.asarray(bg.blocks.shape, dtype=np.int64)
    lin = np.ravel_multi_index(cells.T, tuple(dims))
    pal_idx = bg.blocks[cells[:, 0], cells[:, 1], cells[:, 2]]
    fallback = np.where(
        atlas_of_pal[pal_idx, None] >= 0, atlas.colours[np.maximum(atlas_of_pal[pal_idx], 0)], 0.5
    )
    out = fallback.astype(np.float32)
    if bg.voxel_coords is None or bg.voxel_colours is None or len(bg.voxel_coords) == 0:
        return out
    local = bg.voxel_coords.astype(np.int64) - bg.origin.astype(np.int64)
    inside = ((local >= 0) & (local < dims)).all(axis=1)
    vlin = np.asarray(np.ravel_multi_index(local[inside].T, tuple(dims)), dtype=np.int64)
    vcol = bg.voxel_colours[inside]
    order = np.argsort(vlin, kind="stable")
    vlin, vcol = vlin[order], vcol[order]
    if len(vlin) == 0:
        return out
    pos = np.minimum(np.searchsorted(vlin, lin), len(vlin) - 1)
    hit = vlin[pos] == lin
    out[hit] = vcol[pos[hit]]
    return out


def _neighbour_flags(
    bg: BlockGrid, cells: I64, see_through: BoolArray
) -> tuple[np.ndarray, BoolArray, BoolArray]:
    """Face-visibility mask (assign.py bit order), 'nothing below', 'opaque block above'."""
    from .assign import FACE_OFFSETS

    solid = np.pad((bg.blocks != 0) & ~see_through[bg.blocks], 1)
    filled = np.pad(bg.blocks != 0, 1)
    p = cells + 1
    vis = np.zeros(len(cells), dtype=np.uint8)
    for bit, off in enumerate(FACE_OFFSETS):
        q = p + off
        vis |= (~solid[q[:, 0], q[:, 1], q[:, 2]]).astype(np.uint8) << np.uint8(bit)
    unsupported = ~filled[p[:, 0], p[:, 1] - 1, p[:, 2]]
    covered = solid[p[:, 0], p[:, 1] + 1, p[:, 2]]
    return vis, unsupported, covered


def limit_to_stock(bg: BlockGrid, atlas: Atlas, palette: Palette, settings: AssignSettings) -> BlockGrid:
    """Re-assign blocks so no item is used more often than `palette.stock` allows."""
    from .assign import BlockMatcher

    stock = {namespace_block(k): int(v) for k, v in (palette.stock or {}).items()}
    if not stock or bg.count == 0:
        return bg
    stock = effective_stock(stock, item_counts(bg))

    # block columns: palette blocks + whatever else is in the grid and the atlas
    names = list(
        dict.fromkeys(
            [n for n in palette.blocks if atlas.has(n)] + [n for n in bg.palette[1:] if atlas.has(n)]
        )
    )
    items = sorted({stock_item(n) for n in names} | {stock_item(n) for n in bg.palette[1:]})
    item_id = {it: i for i, it in enumerate(items)}
    cap = np.array([stock.get(it, -1) for it in items], dtype=np.int64)  # -1 = unlimited
    limited = cap >= 0

    grid_item = np.array([-1] + [item_id[stock_item(n)] for n in bg.palette[1:]], dtype=np.int64)
    used = np.bincount(grid_item[bg.blocks[bg.blocks != 0]], minlength=len(items))
    over = limited & (used > cap)
    if not over.any():
        return bg

    col_of = {n: j for j, n in enumerate(names)}
    col_item = np.array([item_id[stock_item(n)] for n in names], dtype=np.int64)
    in_palette = np.array([n in palette for n in names], dtype=bool)
    col_fall = np.array([n in FALLABLE_BLOCKS for n in names], dtype=bool)
    col_grass = np.array([n in GRASS_LIKE_BLOCKS for n in names], dtype=bool)
    see_through = np.array([n in TRANSPARENT_BLOCKS for n in bg.palette], dtype=bool)
    atlas_of_pal = np.array([atlas.index[n] if atlas.has(n) else -1 for n in bg.palette], dtype=np.int64)
    pal_col = np.array([col_of.get(n, -1) for n in bg.palette], dtype=np.int64)

    # only cells of over-stock items move
    cells = np.argwhere(bg.blocks != 0)
    cur_pal = bg.blocks[cells[:, 0], cells[:, 1], cells[:, 2]].astype(np.int64)
    movable = over[grid_item[cur_pal]]
    cells, cur_pal = cells[movable], cur_pal[movable]
    colours = _cell_colours(bg, cells, atlas, atlas_of_pal)
    vis, unsupported, covered = _neighbour_flags(bg, cells, see_through)
    if not settings.contextual_averaging:
        from .atlas.atlas import ALL_FACES

        vis[:] = ALL_FACES
    no_fall = unsupported if settings.fallable == "replace_falling" else np.zeros(len(cells), bool)
    if settings.fallable == "replace_fallable":
        no_fall[:] = True

    key = np.concatenate(
        [
            colours.view(np.uint32),
            vis[:, None].astype(np.uint32),
            (no_fall * 1 + covered * 2)[:, None].astype(np.uint32),
        ],
        axis=1,
    )
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    matcher = BlockMatcher(
        atlas,
        np.asarray(atlas.index_of(names), dtype=np.int64),
        settings.smoothness,
        settings.alpha_bias,
        settings.colour_space,
        {**palette.bias, **(settings.bias or {})},
    )
    err = matcher.errors(np.ascontiguousarray(uniq[:, :4]).view(np.float32), uniq[:, 4])
    flags = uniq[:, 5]
    err[np.ix_((flags & 1) > 0, col_fall)] = np.inf
    err[np.ix_((flags & 2) > 0, col_grass)] = np.inf

    cur_col = pal_col[cur_pal]
    cur_err = np.where(cur_col >= 0, err[inverse, np.maximum(cur_col, 0)], 0.0)
    cur_item = grid_item[cur_pal]
    new_col = np.full(len(cells), -1, dtype=np.int64)
    moved_from: Counter[str] = Counter()

    while True:
        over = limited & (used > cap)
        if not over.any():
            break
        open_items = ~over & (~limited | (used < cap))
        usable = in_palette & open_items[col_item]
        if not usable.any():
            break
        pending = np.flatnonzero((new_col < 0) & over[cur_item])
        e = np.where(usable[None, :], err, np.inf)  # per unique key, not per cell
        key_alt = np.argmin(e, axis=1)
        key_err = e[np.arange(len(e)), key_alt]
        alt, alt_err = key_alt[inverse[pending]], key_err[inverse[pending]]
        ok = np.isfinite(alt_err)
        pending, alt, delta = pending[ok], alt[ok], (alt_err - cur_err[pending])[ok]
        # per over-stock item: offer its `excess` cheapest moves
        offer = np.zeros(len(pending), dtype=bool)
        for it in np.flatnonzero(over):
            rows = np.flatnonzero(cur_item[pending] == it)
            excess = int(used[it] - cap[it])
            offer[rows[np.argsort(delta[rows], kind="stable")[:excess]]] = True
        pending, alt, delta = pending[offer], alt[offer], delta[offer]
        # per destination item: accept as many as it has room for, cheapest first
        accepted = 0
        for it in np.unique(col_item[alt]):
            rows = np.flatnonzero(col_item[alt] == it)
            room = len(rows) if not limited[it] else int(cap[it] - used[it])
            take = rows[np.argsort(delta[rows], kind="stable")[:room]]
            new_col[pending[take]] = alt[take]
            src = np.bincount(cur_item[pending[take]], minlength=len(items))
            used -= src
            used[it] += len(take)
            for i in np.flatnonzero(src):
                moved_from[items[int(i)]] += int(src[i])
            accepted += len(take)
        if accepted == 0:
            break

    out = bg
    if (new_col >= 0).any():
        moved = new_col >= 0
        palette_names = list(bg.palette)
        lookup = {n: i for i, n in enumerate(palette_names)}
        cols, col_inv = np.unique(new_col[moved], return_inverse=True)
        for c in cols:
            if names[int(c)] not in lookup:
                lookup[names[int(c)]] = len(palette_names)
                palette_names.append(names[int(c)])
        col_pal = np.array([lookup[names[int(c)]] for c in cols], dtype=np.int32)
        new_pal = col_pal[col_inv.reshape(-1)]
        blocks = bg.blocks.copy()
        mc = cells[moved]
        blocks[mc[:, 0], mc[:, 1], mc[:, 2]] = new_pal
        out = BlockGrid(
            blocks, palette_names, bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings)
        ).compact()
        top = ", ".join(f"{k.removeprefix('minecraft:')} {v:,}" for k, v in moved_from.most_common(6))
        more = " …" if len(moved_from) > 6 else ""
        out.warnings.append(
            f"stock: moved {sum(moved_from.values()):,} blocks off {len(moved_from)} type(s) you do not have "
            f"enough of ({top}{more})"
        )

    short = [(items[i], int(used[i] - cap[i])) for i in np.flatnonzero(limited & (used > cap))]
    if short:
        total = sum(s for _, s in short)
        detail = ", ".join(
            f"{n.removeprefix('minecraft:')} {s:,}" for n, s in sorted(short, key=lambda t: -t[1])[:6]
        )
        out.warnings.append(
            f"stock: still {total:,} blocks more than you have ({detail}); build smaller or add blocks"
        )
    return out
