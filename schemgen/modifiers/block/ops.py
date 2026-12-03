"""Block-grid modifiers: replace, restrict, merge_rare, strip_unsupported, script."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any

import numpy as np

from ..._types import AnyArray
from ...atlas import Atlas
from ...blockgrid import AIR, BlockGrid
from ...constants import namespace_block

# Blocks that cannot stand on their own; none are in the vanilla full-cube atlas but a custom
# atlas or a script may introduce them.
UNSUPPORTED_PREFIXES = (
    "minecraft:torch",
    "minecraft:redstone_torch",
    "minecraft:soul_torch",
    "minecraft:wall_torch",
)
UNSUPPORTED_SUFFIXES = (
    "_sapling", "_carpet", "_pressure_plate", "_button", "_banner", "_sign", "_rail", "_door", "_trapdoor",
    "_fence_gate", "_bed", "_candle", "_coral", "_coral_fan", "_tulip", "_orchid", "_flower",
)  # fmt: skip
UNSUPPORTED_EXACT = frozenset(
    "minecraft:" + n
    for n in (
        "grass short_grass tall_grass fern large_fern dead_bush dandelion poppy lily_pad snow redstone_wire "
        "lever tripwire ladder vine seagrass kelp sugar_cane bamboo cactus wheat carrots potatoes beetroots "
        "nether_wart"
    ).split()
)


def _patterns(value: Any) -> list[str]:
    items = value if isinstance(value, (list, tuple)) else [value]
    out = []
    for p in items:
        p = str(p).strip()
        if p:
            out.append(p if ":" in p else "minecraft:" + p)
    return out


def _matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _atlas_of(ctx: Any) -> Atlas:
    atlas = getattr(ctx, "atlas", None)
    if atlas is None:
        from ...atlas import load_atlas

        atlas = load_atlas("vanilla")
    return atlas


def _remap_palette(bg: BlockGrid, mapping: dict[int, str]) -> BlockGrid:
    """Return a grid where palette index i is renamed/merged to mapping[i] (names)."""
    names = [AIR]
    lookup = {AIR: 0}
    remap = np.zeros(len(bg.palette), dtype=np.int32)
    for i, old in enumerate(bg.palette):
        if i == 0:
            continue
        new = mapping.get(i, old)
        if new not in lookup:
            lookup[new] = len(names)
            names.append(new)
        remap[i] = lookup[new]
    out = BlockGrid(remap[bg.blocks], names, bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings))
    return out.compact()


def replace(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """`replace {from: glob|list, to: name}` — rename matching palette entries."""
    src = params.get("from")
    dst = params.get("to")
    if src is None or dst is None:
        raise ValueError("replace needs 'from' and 'to'")
    patterns = _patterns(src)
    target = namespace_block(str(dst))
    atlas = getattr(ctx, "atlas", None)
    if atlas is not None and not atlas.has(target) and target != AIR:
        bg.warnings.append(f"replace: {target!r} is not in the atlas; renders will show it magenta")
    mapping = {i: target for i, n in enumerate(bg.palette) if i and _matches(n, patterns)}
    if not mapping:
        bg.warnings.append(f"replace: no block matched {patterns}")
        return bg
    if target == AIR:
        drop = np.isin(bg.blocks, list(mapping))
        blocks = np.where(drop, 0, bg.blocks)
        return BlockGrid(
            blocks, list(bg.palette), bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings)
        ).compact()
    return _remap_palette(bg, mapping)


def _nearest_by_atlas_colour(atlas: Atlas, names: list[str], candidates: list[str]) -> dict[str, str]:
    cand_idx = np.asarray(atlas.index_of(candidates), dtype=np.int64)
    cand_cols = atlas.colours[cand_idx].astype(np.float64)
    out: dict[str, str] = {}
    for n in names:
        if n in atlas.index:
            col = atlas.colours[atlas.index[n]].astype(np.float64)
            out[n] = candidates[int(np.argmin(((cand_cols - col) ** 2).sum(axis=1)))]
        else:
            out[n] = candidates[0]
    return out


def restrict(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """`restrict {allow: [names/globs]}` — every block outside the list becomes the nearest
    allowed block by atlas colour."""
    atlas = _atlas_of(ctx)
    patterns = _patterns(params.get("allow", params.get("value", [])))
    if not patterns:
        raise ValueError("restrict needs 'allow: [...]'")
    allowed = [n for n in atlas.names if _matches(n, patterns)]
    if not allowed:
        raise ValueError(f"restrict: no atlas block matches {patterns}")
    outside = [n for i, n in enumerate(bg.palette) if i and n not in allowed]
    if not outside:
        return bg
    nearest = _nearest_by_atlas_colour(atlas, outside, allowed)
    mapping = {i: nearest[n] for i, n in enumerate(bg.palette) if i and n in nearest}
    return _remap_palette(bg, mapping)


def merge_rare(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """`merge_rare {min_count: N}` — items used fewer than N times are re-assigned to the nearest
    remaining block (rarest first) until every remaining item has >= N blocks. A block and its
    `_horizontal` variant count as one item (one thing to carry). With a stock palette a block
    only merges into one you own enough of; an item with nowhere to go stays as it is. A gravity
    block (sand, concrete powder, …) is never a target when any merged block has air below."""
    from ...constants import FALLABLE_BLOCKS
    from ...gravity import unsupported_mask
    from ...stock import stock_item

    atlas = _atlas_of(ctx)
    min_count = int(params.get("min_count", params.get("value", 100)))
    pal = getattr(ctx, "palette", None)
    stock = {namespace_block(k): int(v) for k, v in (getattr(pal, "stock", None) or {}).items()}
    grid = bg
    stuck: set[str] = set()
    while True:
        counts = grid.counts()  # sorted desc
        used: dict[str, int] = {}
        for n, c in counts:
            used[stock_item(n)] = used.get(stock_item(n), 0) + c
        if len(used) <= 1:
            return grid
        rare = sorted((c, it) for it, c in used.items() if c < min_count and it not in stuck)
        if not rare:
            return grid
        count, item = rare[0]
        names = [n for n, _ in counts if stock_item(n) == item]
        idx = [grid.palette.index(n) for n in names]
        hanging = bool((np.isin(grid.blocks, idx) & unsupported_mask(grid.blocks)).any())
        candidates = [
            n
            for n, _ in counts
            if stock_item(n) != item
            and used[stock_item(n)] + count <= stock.get(stock_item(n), 1 << 62)
            and not (hanging and n in FALLABLE_BLOCKS)
        ]
        if not candidates:
            stuck.add(item)
            continue
        nearest = _nearest_by_atlas_colour(atlas, names, candidates)
        grid = _remap_palette(grid, {grid.palette.index(n): nearest[n] for n in names})


def strip_unsupported(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """Remove blocks that need support (torches, plants, carpets, …)."""
    drop_idx = [
        i
        for i, n in enumerate(bg.palette)
        if i
        and (n in UNSUPPORTED_EXACT or n.startswith(UNSUPPORTED_PREFIXES) or n.endswith(UNSUPPORTED_SUFFIXES))
    ]
    if not drop_idx:
        return bg
    blocks: AnyArray = np.where(np.isin(bg.blocks, drop_idx), 0, bg.blocks)
    removed = int(bg.count - np.count_nonzero(blocks))
    out = BlockGrid(
        blocks, list(bg.palette), bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings)
    ).compact()
    out.warnings.append(f"strip_unsupported: removed {removed:,} blocks")
    return out


def script(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    from ...scripting import ScriptContext, run_block_script

    path = params.get("path") or params.get("value") or params.get("script")
    if not path:
        raise ValueError("script modifier needs 'path: file.py'")
    extra = {k: v for k, v in params.items() if k not in ("path", "value", "script")}
    sctx = ScriptContext(
        seed=getattr(ctx, "seed", 0),
        atlas=getattr(ctx, "atlas", None),
        palette=getattr(ctx, "palette", None),
        params=extra,
        base_dir=getattr(ctx, "base_dir", None) or Path.cwd(),
    )
    return run_block_script(bg, str(path), sctx)
