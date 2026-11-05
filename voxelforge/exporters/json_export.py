"""JSON exporters (v1 `indexed_json_exporter.ts` / `uncompressed_json_exporter.ts`).

indexed:      {"blocks": {"0": "minecraft:stone", ...}, "xyzi": [[x, y, z, i], ...]}
uncompressed: [{"x": 0, "y": 0, "z": 0, "block_name": "minecraft:stone"}, ...]
Positions are absolute voxel coordinates, as in v1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..blockgrid import AIR, BlockGrid


def indexed_json(bg: BlockGrid) -> dict[str, Any]:
    bg = bg.compact()
    pos = bg.positions()
    idx = bg.indices_at_positions() - 1  # v1 indexes the used palette from 0 (no air entry)
    blocks = {str(i): name for i, name in enumerate(bg.palette[1:])}
    xyzi = np.concatenate([pos.astype(np.int64), idx[:, None].astype(np.int64)], axis=1)
    return {"blocks": blocks, "xyzi": xyzi.tolist()}


def uncompressed_json(bg: BlockGrid) -> list[dict[str, Any]]:
    pos = bg.positions()
    names = bg.names_at_positions()
    return [
        {"x": int(p[0]), "y": int(p[1]), "z": int(p[2]), "block_name": n}
        for p, n in zip(pos, names, strict=True)
    ]


def export_json(bg: BlockGrid, path: str | Path | None = None, variant: str = "indexed") -> bytes:
    if variant == "indexed":
        payload: Any = indexed_json(bg)
    elif variant == "uncompressed":
        payload = uncompressed_json(bg)
    else:
        raise ValueError("json variant must be 'indexed' or 'uncompressed'")
    data = json.dumps(payload, separators=(",", ":")).encode()
    if path is not None:
        Path(path).write_bytes(data)
    return data


def load_json(path: str | Path) -> BlockGrid:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "xyzi" in data:
        arr = np.asarray(data["xyzi"], dtype=np.int64).reshape(-1, 4)
        names = [AIR] + [data["blocks"][str(i)] for i in range(len(data["blocks"]))]
        return BlockGrid.from_indices(arr[:, :3], arr[:, 3] + 1, names)
    if isinstance(data, list):
        coords = np.asarray([[d["x"], d["y"], d["z"]] for d in data], dtype=np.int64).reshape(-1, 3)
        return BlockGrid.from_sparse(coords, [str(d["block_name"]) for d in data])
    raise ValueError(f"{path}: not a voxelforge JSON export")
