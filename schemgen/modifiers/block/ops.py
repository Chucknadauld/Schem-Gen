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
    from ...stock import effective_stock, item_counts, stock_item

    atlas = _atlas_of(ctx)
    min_count = int(params.get("min_count", params.get("value", 100)))
    pal = getattr(ctx, "palette", None)
    stock = {namespace_block(k): int(v) for k, v in (getattr(pal, "stock", None) or {}).items()}
    grid = bg
    stuck: set[str] = set()
    while True:
        counts = grid.counts()  # sorted desc
        used = item_counts(grid)
        cap = effective_stock(stock, used)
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
            and used[stock_item(n)] + count <= cap.get(stock_item(n), 1 << 62)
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


# -- touch-ups: blocks painted, added or removed by hand ----------------------------------------------
TOUCH_MODES = ("paint", "add", "remove")


def _scaled_cells(x: int, y: int, z: int, ratio: float, mode: str) -> list[tuple[int, int, int]]:
    """Where a touched block lands at another size: every block its cube covers when growing (so a
    painted patch stays a patch), the nearest one when shrinking or adding."""
    if abs(ratio - 1.0) < 1e-9:
        return [(x, y, z)]
    if ratio < 1.0 or mode == "add":
        return [(round(x * ratio), round(y * ratio), round(z * ratio))]
    rng = [
        range(int(np.ceil((v - 0.5) * ratio - 0.5)), int(np.floor((v + 0.5) * ratio - 0.5)) + 1)
        for v in (x, y, z)
    ]
    cells = [(a, b, c) for a in rng[0] for b in rng[1] for c in rng[2]]
    return cells or [(round(x * ratio), round(y * ratio), round(z * ratio))]


def touch_up(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """`touch_up {cells: [[x, y, z, block, mode, size], …], size, current_size}` — hand edits in
    world coordinates, applied in order (a later edit of the same block wins). `paint` changes a
    block that is there, `add` puts one where there is air (the grid grows if needed), `remove`
    takes one away. A cell's `size` (else the step's `size`) is the model size it was made at; at
    another `current_size` it is scaled, so edits survive a resize."""
    cells = params.get("cells") or []
    if not cells:
        return bg
    default_size = float(params.get("size") or 0)
    current = float(params.get("current_size") or 0)
    edits: list[tuple[int, int, int, str, str]] = []
    for cell in cells:
        if len(cell) < 4:
            raise ValueError(f"touch_up cell needs x, y, z and a block: {cell!r}")
        x, y, z = (int(round(float(v))) for v in cell[:3])
        mode = str(cell[4]) if len(cell) > 4 else "paint"
        if mode not in TOUCH_MODES:
            raise ValueError(f"touch_up mode must be one of {TOUCH_MODES}, not {mode!r}")
        name = AIR if mode == "remove" else namespace_block(str(cell[3]))
        size = float(cell[5]) if len(cell) > 5 and cell[5] else default_size
        ratio = (current - 1.0) / (size - 1.0) if size > 1 and current > 1 else 1.0
        edits.extend((a, b, c, name, mode) for a, b, c in _scaled_cells(x, y, z, ratio, mode))
    origin = bg.origin.astype(np.int64)
    blocks = bg.blocks
    adds = np.array([e[:3] for e in edits if e[4] == "add"], dtype=np.int64).reshape(-1, 3)
    if len(adds):  # grow the grid to take blocks added past its edge
        lo = np.minimum(origin, adds.min(axis=0))
        hi = np.maximum(origin + np.asarray(blocks.shape) - 1, adds.max(axis=0))
        if (lo < origin).any() or (hi >= origin + np.asarray(blocks.shape)).any():
            grown = np.zeros(tuple(int(v) for v in hi - lo + 1), dtype=np.int32)
            s = origin - lo
            grown[
                s[0] : s[0] + blocks.shape[0], s[1] : s[1] + blocks.shape[1], s[2] : s[2] + blocks.shape[2]
            ] = blocks
            blocks, origin = grown, lo
    else:
        blocks = blocks.copy()
    palette = list(bg.palette)
    index = {n: i for i, n in enumerate(palette)}
    shape = np.asarray(blocks.shape)
    for x, y, z, name, mode in edits:
        p = np.array([x, y, z]) - origin
        if (p < 0).any() or (p >= shape).any():
            continue
        here = blocks[p[0], p[1], p[2]]
        if (mode == "paint" and here == 0) or (mode == "add" and here != 0):
            continue  # painting needs a block there; adding needs an empty spot
        if name not in index:
            index[name] = len(palette)
            palette.append(name)
        blocks[p[0], p[1], p[2]] = index[name]
    out = BlockGrid(
        blocks, palette, origin.astype(np.int32), bg.voxel_coords, bg.voxel_colours, list(bg.warnings)
    )
    return out.compact()


def line_inside(bg: BlockGrid, params: dict[str, Any], ctx: Any) -> BlockGrid:
    """`line_inside {block, layers}`: plate the inside of a hollow shell with `layers` (default 1)
    layers of `block`, directly behind the shell, e.g. crying obsidian behind an obsidian skin.

    The inside is what the shell encloses once gaps of a block or two are closed, so a shell with
    small holes still gets lined; nothing is placed outside the model."""
    from scipy import ndimage

    raw = str(params.get("block") or params.get("value") or "").strip()
    layers = max(1, int(params.get("layers", 1)))
    if not raw or bg.count == 0:
        return bg
    block = namespace_block(raw)
    if not _atlas_of(ctx).has(block):
        bg.warnings.append(f"line_inside: {block} is not in the atlas, so the inside was not lined")
        return bg
    occ = np.pad(bg.blocks != 0, 2)
    closed = ndimage.binary_closing(occ, iterations=2) | occ
    inside = ndimage.binary_fill_holes(closed) & ~occ
    six = ndimage.generate_binary_structure(3, 1)
    grown = occ.copy()
    for _ in range(layers):
        grown = grown | (ndimage.binary_dilation(grown, structure=six) & inside)
    plate = (grown & ~occ)[2:-2, 2:-2, 2:-2]
    if not plate.any():
        bg.warnings.append("line_inside: nothing enclosed to line (turn on Hollow, or the model is open)")
        return bg
    names = list(bg.palette)
    if block not in names:
        names.append(block)
    blocks = bg.blocks.copy()
    blocks[plate] = names.index(block)
    return BlockGrid(blocks, names, bg.origin, bg.voxel_coords, bg.voxel_colours, list(bg.warnings))
