"""Structure-block `.nbt` exporter (vanilla structure format) with automatic 48³ tiling.

Structure blocks cap at 48 blocks per axis (v1 warns and clips). Grids larger than that are
written as tiles `<stem>_x<i>_y<j>_z<k>.nbt` covering the build in 48-block steps; each tile's
origin offset within the build is in the file name's indices (multiply by 48). Air is omitted,
as in v1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from nbtlib import Compound, Int, List, String

from ..blockgrid import AIR, BlockGrid
from ..constants import DEFAULT_MC_VERSION, data_version
from .blockstate import parse_block_state
from .litematic import _read_nbt, nbt_to_bytes

STRUCTURE_MAX = 48


def _palette_entry(name: str) -> Compound:
    base, props = parse_block_state(name)
    entry = Compound({"Name": String(base)})
    if props:
        entry["Properties"] = Compound({k: String(v) for k, v in props.items()})
    return entry


def structure_nbt(bg: BlockGrid, mc_version: str | int = DEFAULT_MC_VERSION) -> Compound:
    bg = bg.compact()
    local = np.argwhere(bg.blocks != 0)
    states = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    palette_names = bg.palette[1:]  # structure palettes have no mandatory air entry
    blocks = List[Compound](
        [
            Compound(
                {"pos": List[Int]([Int(int(p[0])), Int(int(p[1])), Int(int(p[2]))]), "state": Int(int(s) - 1)}
            )
            for p, s in zip(local.tolist(), states.tolist(), strict=True)
        ]
    )
    dx, dy, dz = (int(d) for d in bg.dims)
    return Compound(
        {
            "DataVersion": Int(data_version(mc_version)),
            "size": List[Int]([Int(dx), Int(dy), Int(dz)]),
            "palette": List[Compound]([_palette_entry(n) for n in palette_names]),
            "blocks": blocks,
            "entities": List[Compound]([]),
        }
    )


def tiles(bg: BlockGrid, size: int = STRUCTURE_MAX) -> list[tuple[tuple[int, int, int], BlockGrid]]:
    dx, dy, dz = (int(d) for d in bg.dims)
    out = []
    for i, x0 in enumerate(range(0, dx, size)):
        for j, y0 in enumerate(range(0, dy, size)):
            for k, z0 in enumerate(range(0, dz, size)):
                sub = bg.blocks[x0 : x0 + size, y0 : y0 + size, z0 : z0 + size]
                if not sub.any():
                    continue
                out.append(
                    ((i, j, k), BlockGrid(sub.copy(), list(bg.palette), bg.origin + np.array([x0, y0, z0])))
                )
    return out


def export_nbt_structure(
    bg: BlockGrid,
    path: str | Path,
    gzipped: bool = True,
    mc_version: str | int = DEFAULT_MC_VERSION,
    tile: bool = True,
    **_: Any,
) -> list[Path]:
    """Write one `.nbt`, or `<stem>_x<i>_y<j>_z<k>.nbt` tiles when the build exceeds 48³ and
    `tile` is true. Returns the written paths."""
    path = Path(path)
    dims = [int(d) for d in bg.dims]
    if tile and max(dims) > STRUCTURE_MAX:
        written = []
        for (i, j, k), piece in tiles(bg):
            p = path.with_name(f"{path.stem}_x{i}_y{j}_z{k}{path.suffix}")
            p.write_bytes(nbt_to_bytes(structure_nbt(piece, mc_version), "", gzipped))
            written.append(p)
        bg.warnings.append(
            f"structure blocks support at most 48 blocks per axis; wrote {len(written)} tiles of "
            f"{path.stem}_x<i>_y<j>_z<k>{path.suffix} (tile origin = indices × 48)"
        )
        return written
    if max(dims) > STRUCTURE_MAX:
        bg.warnings.append("structure blocks only support structures up to 48x48x48; this file is larger")
    path.write_bytes(nbt_to_bytes(structure_nbt(bg, mc_version), "", gzipped))
    return [path]


def load_nbt_structure(path: str | Path) -> BlockGrid:
    root = _read_nbt(path)
    size = [int(v) for v in root["size"]]
    palette = []
    for entry in root["palette"]:
        nm = str(entry["Name"])
        props = entry.get("Properties")
        if props:
            nm += "[" + ",".join(f"{k}={props[k]}" for k in sorted(props)) + "]"
        palette.append(nm)
    names = [AIR]
    remap = np.zeros(len(palette), dtype=np.int32)
    for i, nm in enumerate(palette):
        if parse_block_state(nm)[0] == AIR:
            continue
        if nm not in names:
            names.append(nm)
        remap[i] = names.index(nm)
    blocks = np.zeros(tuple(size), dtype=np.int32)
    for b in root["blocks"]:
        x, y, z = (int(v) for v in b["pos"])
        blocks[x, y, z] = remap[int(b["state"])]
    return BlockGrid(blocks, names, np.zeros(3, np.int32))
