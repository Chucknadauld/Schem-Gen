"""Legacy MCEdit `.schematic` (numeric ids + data values), port of v1 `schematic_exporter.ts`.

Only blocks in v1's `block_ids` table (`data/legacy_block_ids.json`, 277 entries, the
`schematic-friendly` palette) map cleanly; anything else becomes stone (id 1) with v1's warning
"N blocks (U unique) are not supported by the .schematic format".
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from nbtlib import ByteArray, Compound, List, Short, String

from ..blockgrid import AIR, BlockGrid
from .blockstate import parse_block_state
from .litematic import _read_nbt, nbt_to_bytes, yzx_flat, yzx_unflat


@cache
def legacy_block_ids() -> dict[str, tuple[int, int]]:
    path = Path(str(resources.files("voxelforge.exporters").joinpath("data/legacy_block_ids.json")))
    data = json.loads(path.read_text())
    return {name: (int(v["id"]), int(v["meta"])) for name, v in data.items()}


def legacy_names_for(id_meta: dict[str, tuple[int, int]] | None = None) -> dict[tuple[int, int], str]:
    table = id_meta or legacy_block_ids()
    out: dict[tuple[int, int], str] = {}
    for name, key in table.items():
        out.setdefault(key, name)
    return out


def schematic_nbt(bg: BlockGrid) -> tuple[Compound, list[str]]:
    bg = bg.compact()
    table = legacy_block_ids()
    ids = np.zeros(len(bg.palette), dtype=np.int64)
    metas = np.zeros(len(bg.palette), dtype=np.int64)
    unsupported: list[str] = []
    for i, name in enumerate(bg.palette):
        if i == 0:
            continue
        base, _props = parse_block_state(name)
        key = table.get(name) or table.get(base)
        if key is None:
            unsupported.append(name)
            key = (1, 0)
        ids[i], metas[i] = key
    warnings: list[str] = []
    if unsupported:
        count = int(np.isin(bg.blocks, [bg.palette.index(n) for n in unsupported]).sum())
        warnings.append(
            f"{count:,} blocks ({len(unsupported)} unique) are not supported by the .schematic format; "
            "stone is used instead. Try the schematic-friendly palette or export .litematic"
        )
    flat = yzx_flat(bg.blocks)
    dx, dy, dz = (int(d) for d in bg.dims)
    root = Compound(
        {
            "Width": Short(dx),
            "Height": Short(dy),
            "Length": Short(dz),
            "Materials": String("Alpha"),
            "Blocks": ByteArray(ids[flat].astype(np.uint8).view(np.int8)),
            "Data": ByteArray(metas[flat].astype(np.uint8).view(np.int8)),
            "Entities": List[Compound]([]),
            "TileEntities": List[Compound]([]),
        }
    )
    return root, warnings


def export_schematic(bg: BlockGrid, path: str | Path | None = None, gzipped: bool = True, **_: Any) -> bytes:
    root, warnings = schematic_nbt(bg)
    bg.warnings.extend(w for w in warnings if w not in bg.warnings)
    data = nbt_to_bytes(root, "Schematic", gzipped)
    if path is not None:
        Path(path).write_bytes(data)
    return data


def load_schematic(path: str | Path) -> BlockGrid:
    root = _read_nbt(path)
    dx, dy, dz = int(root["Width"]), int(root["Height"]), int(root["Length"])
    ids = np.asarray(root["Blocks"], dtype=np.int8).view(np.uint8).astype(np.int64)
    metas = np.asarray(root["Data"], dtype=np.int8).view(np.uint8).astype(np.int64)
    names_for = legacy_names_for()
    key = ids * 16 + metas
    uniq, inverse = np.unique(key, return_inverse=True)
    palette = [AIR]
    remap = np.zeros(len(uniq), dtype=np.int32)
    for i, k in enumerate(uniq):
        bid, meta = int(k // 16), int(k % 16)
        if bid == 0:
            continue
        name = names_for.get((bid, meta)) or names_for.get((bid, 0)) or f"legacy:{bid}:{meta}"
        if name not in palette:
            palette.append(name)
        remap[i] = palette.index(name)
    blocks = yzx_unflat(remap[inverse.reshape(-1)], (dx, dy, dz)).astype(np.int32)
    return BlockGrid(blocks, palette, np.zeros(3, np.int32))
