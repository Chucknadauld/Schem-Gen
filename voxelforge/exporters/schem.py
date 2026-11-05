"""Sponge `.schem` exporter/loader (version 2 as in v1 `schem_exporter.ts`, and version 3).

v2: root compound named "Schematic" {Version, DataVersion, Width, Height, Length (shorts),
Offset, PaletteMax, Palette{state: id}, BlockData (varint byte array, YZX order)}.
v3: unnamed root {Schematic{Version 3, DataVersion, Width, Height, Length, Offset,
Blocks{Palette, Data, BlockEntities}}}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from nbtlib import ByteArray, Compound, Int, IntArray, List, Short

from .._types import U8, U32, AnyArray
from ..blockgrid import AIR, BlockGrid
from ..constants import DEFAULT_MC_VERSION, data_version
from .blockstate import block_state_string
from .litematic import _read_nbt, nbt_to_bytes, yzx_flat, yzx_unflat


def varint_encode(values: AnyArray) -> U8:
    """Vectorised unsigned LEB128 (7 bits per byte, MSB = continuation)."""
    v = np.ascontiguousarray(values, dtype=np.uint32).reshape(-1)
    if len(v) == 0:
        return np.zeros(0, dtype=np.uint8)
    nbytes = np.ones(len(v), dtype=np.int64)
    for k in range(1, 5):
        nbytes += (v >= np.uint32(1 << (7 * k))).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(nbytes)[:-1]])
    out = np.zeros(int(nbytes.sum()), dtype=np.uint8)
    for k in range(int(nbytes.max())):
        sel = nbytes > k
        byte = ((v[sel] >> np.uint32(7 * k)) & np.uint32(0x7F)).astype(np.uint8)
        cont = (nbytes[sel] > k + 1).astype(np.uint8) << np.uint8(7)
        out[starts[sel] + k] = byte | cont
    return out


def varint_decode(data: AnyArray, count: int | None = None) -> U32:
    b = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    if len(b) == 0:
        return np.zeros(0, dtype=np.uint32)
    is_last = (b & 0x80) == 0
    ends = np.flatnonzero(is_last)
    starts = np.concatenate([[0], ends[:-1] + 1])
    n = len(ends) if count is None else min(count, len(ends))
    out = np.zeros(n, dtype=np.uint32)
    maxlen = int((ends[:n] - starts[:n]).max()) + 1
    for k in range(maxlen):
        pos = starts[:n] + k
        valid = pos <= ends[:n]
        out[valid] |= (b[pos[valid]] & 0x7F).astype(np.uint32) << np.uint32(7 * k)
    return out


def schem_nbt(
    bg: BlockGrid,
    version: int = 2,
    mc_version: str | int = DEFAULT_MC_VERSION,
    offset: tuple[int, int, int] = (0, 0, 0),
) -> tuple[Compound, str]:
    """Return (root compound, root name)."""
    bg = bg.compact()
    dx, dy, dz = (int(d) for d in bg.dims)
    palette = Compound({block_state_string(n): Int(i) for i, n in enumerate(bg.palette)})
    data = ByteArray(varint_encode(yzx_flat(bg.blocks)).view(np.int8))
    common = {
        "DataVersion": Int(data_version(mc_version)),
        "Width": Short(dx),
        "Height": Short(dy),
        "Length": Short(dz),
        "Offset": IntArray(np.asarray(offset, dtype=np.int32)),
    }
    if version == 2:
        root = Compound(
            {
                "Version": Int(2),
                **common,
                "PaletteMax": Int(len(bg.palette)),
                "Palette": palette,
                "BlockData": data,
                "BlockEntities": List[Compound]([]),
            }
        )
        return root, "Schematic"
    if version == 3:
        inner = Compound(
            {
                "Version": Int(3),
                **common,
                "Blocks": Compound({"Palette": palette, "Data": data, "BlockEntities": List[Compound]([])}),
            }
        )
        return Compound({"Schematic": inner}), ""
    raise ValueError("schem version must be 2 or 3")


def export_schem(
    bg: BlockGrid, path: str | Path | None = None, gzipped: bool = True, version: int = 2, **kwargs: Any
) -> bytes:
    root, root_name = schem_nbt(bg, version=version, **kwargs)
    data = nbt_to_bytes(root, root_name, gzipped)
    if path is not None:
        Path(path).write_bytes(data)
    return data


def load_schem(path: str | Path) -> BlockGrid:
    root = _read_nbt(path)
    if "Schematic" in root and "Version" not in root:
        root = root["Schematic"]
    dx, dy, dz = int(root["Width"]), int(root["Height"]), int(root["Length"])
    if "Blocks" in root:  # v3
        palette_tag = root["Blocks"]["Palette"]
        data = np.asarray(root["Blocks"]["Data"], dtype=np.int8).view(np.uint8)
    else:
        palette_tag = root["Palette"]
        data = np.asarray(root["BlockData"], dtype=np.int8).view(np.uint8)
    inv = {int(v): str(k) for k, v in palette_tag.items()}
    flat = varint_decode(data, dx * dy * dz)
    names = [AIR]
    lookup = {AIR: 0}
    remap = np.zeros(max(inv) + 1 if inv else 1, dtype=np.int32)
    for idx, state in inv.items():
        if state.split("[")[0] == AIR:
            continue
        if state not in lookup:
            lookup[state] = len(names)
            names.append(state)
        remap[idx] = lookup[state]
    blocks = remap[yzx_unflat(flat.astype(np.int64), (dx, dy, dz))]
    offset = np.asarray(root.get("Offset", IntArray([0, 0, 0])), dtype=np.int32)
    return BlockGrid(blocks.astype(np.int32), names, offset)
