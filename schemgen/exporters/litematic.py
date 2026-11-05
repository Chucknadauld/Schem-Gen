"""`.litematic` exporter/loader (Litematica format, version 6).

Layout follows v1 `litematic_exporter.ts` and Litematica itself:
root (unnamed) → Metadata{Author, Description, Name, EnclosingSize, Size, RegionCount, TimeCreated,
TimeModified, TotalBlocks, TotalVolume}, Regions.<name>{Position, Size, BlockStatePalette,
BlockStates, PendingBlockTicks, PendingFluidTicks, TileEntities, Entities},
MinecraftDataVersion, Version, SubVersion.

Block indices are packed YZX (`index = y*dz*dx + z*dx + x`) into a contiguous little-endian
bit stream with `bits = max(2, ceil(log2(palette_len)))` bits per block, index 0 = air.
Packing/unpacking is vectorised (litemapy does it one block at a time, which is minutes for
millions of blocks), so litemapy is only used by tests to verify round-trips.
"""

from __future__ import annotations

import gzip
import io
import math
import time
from pathlib import Path
from typing import Any

import nbtlib
import numpy as np
from nbtlib import Compound, Int, List, Long, LongArray, String

from .._types import I64, U32, AnyArray
from ..blockgrid import AIR, BlockGrid
from ..constants import DEFAULT_MC_VERSION, data_version
from .blockstate import parse_block_state

LITEMATIC_VERSION = 6
LITEMATIC_SUBVERSION = 1
PACK_CHUNK_ENTRIES = 64 * 2048  # entries per packing chunk (multiple of 64 so chunks align to longs)


def bits_per_entry(palette_len: int) -> int:
    return max(2, math.ceil(math.log2(palette_len))) if palette_len > 1 else 2


def pack_bits(indices: AnyArray, bits: int) -> I64:
    """Pack `indices` (V,) into Litematica's bit stream: entry i occupies bits [i*bits, (i+1)*bits)
    counting from the LSB of long 0 and continuing across long boundaries."""
    vals = np.ascontiguousarray(indices, dtype=np.uint64).reshape(-1)
    n = len(vals)
    n_longs = math.ceil(n * bits / 64)
    out = np.zeros(n_longs, dtype=np.uint64)
    shifts = np.arange(bits, dtype=np.uint64)
    for start in range(0, n, PACK_CHUNK_ENTRIES):
        chunk = vals[start : start + PACK_CHUNK_ENTRIES]
        stream = ((chunk[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8).ravel()
        pad = (-len(stream)) % 64
        if pad:
            stream = np.concatenate([stream, np.zeros(pad, np.uint8)])
        longs = np.packbits(stream, bitorder="little").view("<u8")
        first_long = start * bits // 64
        out[first_long : first_long + len(longs)] |= longs
    return out.view(np.int64)


def unpack_bits(longs: AnyArray, bits: int, count: int) -> U32:
    arr = np.ascontiguousarray(longs, dtype=np.int64).view("<u8")
    stream = np.unpackbits(arr.view(np.uint8), bitorder="little")[: count * bits]
    mat = stream.reshape(count, bits).astype(np.uint32)
    weights = (np.uint32(1) << np.arange(bits, dtype=np.uint32)).astype(np.uint32)
    return (mat * weights[None, :]).sum(axis=1).astype(np.uint32)


def yzx_flat(blocks: AnyArray) -> AnyArray:
    """(dx,dy,dz) → flat YZX order."""
    return np.ascontiguousarray(np.transpose(blocks, (1, 2, 0))).ravel()


def yzx_unflat(flat: AnyArray, dims: tuple[int, int, int]) -> AnyArray:
    dx, dy, dz = dims
    return np.ascontiguousarray(np.transpose(np.asarray(flat).reshape(dy, dz, dx), (2, 0, 1)))


def _vec(x: int, y: int, z: int) -> Compound:
    return Compound({"x": Int(int(x)), "y": Int(int(y)), "z": Int(int(z))})


def _palette_entry(name: str) -> Compound:
    base, props = parse_block_state(name)
    entry = Compound({"Name": String(base)})
    if props:
        entry["Properties"] = Compound({k: String(v) for k, v in props.items()})
    return entry


def _region_nbt(blocks: AnyArray, palette: list[str], position: tuple[int, int, int]) -> Compound:
    dx, dy, dz = blocks.shape
    bits = bits_per_entry(len(palette))
    states = pack_bits(yzx_flat(blocks), bits)
    return Compound(
        {
            "Position": _vec(*position),
            "Size": _vec(dx, dy, dz),
            "BlockStatePalette": List[Compound]([_palette_entry(n) for n in palette]),
            "BlockStates": LongArray(states),
            "PendingBlockTicks": List[Compound]([]),
            "PendingFluidTicks": List[Compound]([]),
            "TileEntities": List[Compound]([]),
            "Entities": List[Compound]([]),
        }
    )


def split_regions(bg: BlockGrid, region_max: int | None) -> list[tuple[str, tuple[int, int, int], BlockGrid]]:
    """Split a grid into cubic chunks of at most `region_max` blocks per axis. Each piece is
    compacted so it carries only the palette entries it uses."""
    dx, dy, dz = (int(d) for d in bg.dims)
    if region_max is None or region_max <= 0 or max(dx, dy, dz) <= region_max:
        return [("Unnamed", (0, 0, 0), bg.compact())]
    pieces = []
    for x0 in range(0, dx, region_max):
        for y0 in range(0, dy, region_max):
            for z0 in range(0, dz, region_max):
                sub = bg.blocks[x0 : x0 + region_max, y0 : y0 + region_max, z0 : z0 + region_max]
                if not sub.any():
                    continue
                piece = BlockGrid(sub.copy(), list(bg.palette), bg.origin + np.array([x0, y0, z0])).compact()
                pieces.append((f"r_{x0}_{y0}_{z0}", (x0, y0, z0), piece))
    return pieces


def litematic_nbt(
    bg: BlockGrid,
    name: str = "",
    author: str = "",
    description: str = "",
    mc_version: str | int = DEFAULT_MC_VERSION,
    region_max: int | None = None,
    time_ms: int | None = None,
) -> Compound:
    dx, dy, dz = (int(d) for d in bg.dims)
    now = int(time.time() * 1000) if time_ms is None else int(time_ms)
    regions = Compound()
    for rname, pos, piece in split_regions(bg, region_max):
        regions[rname] = _region_nbt(piece.blocks, piece.palette, pos)
    meta = Compound(
        {
            "Author": String(author),
            "Description": String(description),
            "Name": String(name),
            "EnclosingSize": _vec(dx, dy, dz),
            "Size": _vec(dx, dy, dz),
            "RegionCount": Int(len(regions)),
            "TimeCreated": Long(now),
            "TimeModified": Long(now),
            "TotalBlocks": Int(bg.count),
            "TotalVolume": Int(bg.volume),
        }
    )
    return Compound(
        {
            "Metadata": meta,
            "Regions": regions,
            "MinecraftDataVersion": Int(data_version(mc_version)),
            "Version": Int(LITEMATIC_VERSION),
            "SubVersion": Int(LITEMATIC_SUBVERSION),
        }
    )


def nbt_to_bytes(root: Compound, root_name: str = "", gzipped: bool = True) -> bytes:
    f = nbtlib.File(root, root_name=root_name)
    buf = io.BytesIO()
    f.write(buf, "big")
    data = buf.getvalue()
    return gzip.compress(data, mtime=0) if gzipped else data


def export_litematic(
    bg: BlockGrid, path: str | Path | None = None, gzipped: bool = True, **kwargs: Any
) -> bytes:
    """Serialise `bg` to .litematic bytes (and write them to `path` when given).
    kwargs: name, author, description, mc_version, region_max, time_ms."""
    if path is not None and not kwargs.get("name"):
        kwargs["name"] = Path(path).stem
    data = nbt_to_bytes(litematic_nbt(bg, **kwargs), "", gzipped)
    if path is not None:
        Path(path).write_bytes(data)
    return data


def _read_nbt(path: str | Path) -> Compound:
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    f = nbtlib.File.parse(io.BytesIO(raw), "big")
    return Compound(f)


def load_litematic(path: str | Path) -> BlockGrid:
    """Load a .litematic (all regions, including negative-size regions) into one BlockGrid."""
    root = _read_nbt(path)
    regions = root["Regions"]
    pieces: list[tuple[AnyArray, list[str], AnyArray]] = []
    for _rname, reg in regions.items():
        pos = np.array([int(reg["Position"][k]) for k in "xyz"])
        size = np.array([int(reg["Size"][k]) for k in "xyz"])
        dims = np.abs(size)
        lo = np.where(size < 0, pos + size + 1, pos)
        palette = []
        for entry in reg["BlockStatePalette"]:
            nm = str(entry["Name"])
            props = entry.get("Properties")
            if props:
                nm += "[" + ",".join(f"{k}={props[k]}" for k in sorted(props)) + "]"
            palette.append(nm)
        bits = bits_per_entry(len(palette))
        flat = unpack_bits(np.asarray(reg["BlockStates"], dtype=np.int64), bits, int(np.prod(dims)))
        blocks = yzx_unflat(flat, (int(dims[0]), int(dims[1]), int(dims[2])))
        pieces.append((blocks, palette, lo))
    if not pieces:
        return BlockGrid(np.zeros((0, 0, 0), np.int32), [AIR], np.zeros(3, np.int32))
    lo_all = np.min([p[2] for p in pieces], axis=0)
    hi_all = np.max([p[2] + np.array(p[0].shape) for p in pieces], axis=0)
    dims_all = hi_all - lo_all
    names: list[str] = [AIR]
    lookup = {AIR: 0}
    out = np.zeros(tuple(int(d) for d in dims_all), dtype=np.int32)
    for blocks, palette, lo in pieces:
        remap = np.zeros(len(palette), dtype=np.int32)
        for i, nm in enumerate(palette):
            base, props = parse_block_state(nm)
            if base == AIR:
                continue
            if nm not in lookup:
                lookup[nm] = len(names)
                names.append(nm)
            remap[i] = lookup[nm]
        off = lo - lo_all
        sl = tuple(slice(int(off[a]), int(off[a] + blocks.shape[a])) for a in range(3))
        out[sl] = np.where(blocks != 0, remap[blocks], out[sl])
    return BlockGrid(out, names, lo_all.astype(np.int32))
