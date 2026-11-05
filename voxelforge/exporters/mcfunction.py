"""`.mcfunction` exporter with greedy `fill` merging, datapack skeleton and command-block chunks.

Commands are relative (`~dx ~dy ~dz`) to the execution position. Identical blocks are merged
greedily into boxes (runs along X, then rectangles over Z, then boxes over Y) and emitted as
`fill x1 y1 z1 x2 y2 z2 block`; single cells use `setblock`. Boxes over the vanilla fill limit
(32,768 blocks) are split. Long command lists are split into numbered part functions called
from a master function (the default `maxCommandChainLength` game rule is 65,536).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .._types import AnyArray
from ..blockgrid import BlockGrid
from ..constants import DEFAULT_MC_VERSION, data_version
from .blockstate import block_state_string

FILL_LIMIT = 32768
COMMAND_BLOCK_CHARS = 32500


def greedy_boxes(blocks: AnyArray) -> list[tuple[int, int, int, int, int, int, int]]:
    """Greedy merge of a dense (dx,dy,dz) index grid into boxes (x0,y0,z0,x1,y1,z1 inclusive, index)."""
    a = np.asarray(blocks)
    dx, dy, dz = a.shape
    done = np.zeros(a.shape, dtype=bool)
    boxes: list[tuple[int, int, int, int, int, int, int]] = []
    for y in range(dy):
        for z in range(dz):
            x = 0
            while x < dx:
                v = int(a[x, y, z])
                if v == 0 or done[x, y, z]:
                    x += 1
                    continue
                # extend along x
                x1 = x
                while x1 + 1 < dx and a[x1 + 1, y, z] == v and not done[x1 + 1, y, z]:
                    x1 += 1
                # extend along z
                z1 = z
                while z1 + 1 < dz:
                    row = a[x : x1 + 1, y, z1 + 1]
                    if (row == v).all() and not done[x : x1 + 1, y, z1 + 1].any():
                        z1 += 1
                    else:
                        break
                # extend along y
                y1 = y
                while y1 + 1 < dy:
                    layer = a[x : x1 + 1, y1 + 1, z : z1 + 1]
                    if (layer == v).all() and not done[x : x1 + 1, y1 + 1, z : z1 + 1].any():
                        y1 += 1
                    else:
                        break
                done[x : x1 + 1, y : y1 + 1, z : z1 + 1] = True
                boxes.append((x, y, z, x1, y1, z1, v))
                x = x1 + 1
    return boxes


def _split_box(
    box: tuple[int, int, int, int, int, int, int], limit: int
) -> list[tuple[int, int, int, int, int, int, int]]:
    x0, y0, z0, x1, y1, z1, v = box
    if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) <= limit:
        return [box]
    # split along the longest axis
    spans = [(x1 - x0, 0), (y1 - y0, 1), (z1 - z0, 2)]
    _, axis = max(spans)
    lo = [x0, y0, z0]
    hi = [x1, y1, z1]
    mid = (lo[axis] + hi[axis]) // 2
    hi_a = list(hi)
    hi_a[axis] = mid
    lo_b = list(lo)
    lo_b[axis] = mid + 1
    out = []
    out.extend(_split_box((lo[0], lo[1], lo[2], hi_a[0], hi_a[1], hi_a[2], v), limit))
    out.extend(_split_box((lo_b[0], lo_b[1], lo_b[2], hi[0], hi[1], hi[2], v), limit))
    return out


def commands_for(bg: BlockGrid, relative: bool = True) -> list[str]:
    bg = bg.compact()
    states = [block_state_string(n) for n in bg.palette]
    prefix = "~" if relative else ""
    lines = []
    for box in greedy_boxes(bg.blocks):
        for x0, y0, z0, x1, y1, z1, v in _split_box(box, FILL_LIMIT):
            state = states[v]
            a = f"{prefix}{x0} {prefix}{y0} {prefix}{z0}"
            if (x0, y0, z0) == (x1, y1, z1):
                lines.append(f"setblock {a} {state}")
            else:
                lines.append(f"fill {a} {prefix}{x1} {prefix}{y1} {prefix}{z1} {state}")
    return lines


def pack_format_for(mc_version: str | int) -> int:
    dv = data_version(mc_version)
    table = [
        (3105, 10),
        (3337, 12),
        (3463, 15),
        (3578, 18),
        (3700, 26),
        (3839, 41),
        (3953, 48),
        (4082, 57),
        (4189, 61),
        (4325, 71),
    ]
    fmt = 10
    for min_dv, pf in table:
        if dv >= min_dv:
            fmt = pf
    return fmt


def export_mcfunction(
    bg: BlockGrid,
    path: str | Path,
    mc_version: str | int = DEFAULT_MC_VERSION,
    datapack: str | Path | None = None,
    namespace: str = "voxelforge",
    max_commands: int = 60000,
    **_: Any,
) -> list[Path]:
    """Write `<path>` (all commands, one per line). With `datapack=DIR` also build
    `DIR/pack.mcmeta` and `DIR/data/<namespace>/function(s)/<name>[_<n>].mcfunction`
    (`functions` folder before 1.21), split into parts of `max_commands` with a master
    function that calls them. Returns written paths."""
    path = Path(path)
    lines = commands_for(bg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    written = [path]
    bg.warnings.append(f"mcfunction: {len(lines):,} commands for {bg.count:,} blocks (greedy fill merge)")
    if datapack is None:
        return written
    dv = data_version(mc_version)
    folder = "function" if dv >= 3953 else "functions"
    root = Path(datapack)
    fdir = root / "data" / namespace / folder
    fdir.mkdir(parents=True, exist_ok=True)
    name = path.stem
    mcmeta = root / "pack.mcmeta"
    meta = {"pack": {"pack_format": pack_format_for(mc_version), "description": f"voxelforge build {name}"}}
    mcmeta.write_text(json.dumps(meta) + "\n")
    written.append(mcmeta)
    parts = [lines[i : i + max_commands] for i in range(0, len(lines), max_commands)] or [[]]
    if len(parts) == 1:
        p = fdir / f"{name}.mcfunction"
        p.write_text("\n".join(parts[0]) + "\n")
        written.append(p)
    else:
        master = []
        for n, chunk in enumerate(parts, 1):
            p = fdir / f"{name}_{n}.mcfunction"
            p.write_text("\n".join(chunk) + "\n")
            written.append(p)
            master.append(f"function {namespace}:{name}_{n}")
        p = fdir / f"{name}.mcfunction"
        p.write_text("\n".join(master) + "\n")
        written.append(p)
        bg.warnings.append(
            f"mcfunction: split into {len(parts)} part functions; raise the maxCommandChainLength "
            f"game rule above {len(lines):,} or run the parts one at a time"
        )
    return written


def command_block_chunks(lines: list[str], max_chars: int = COMMAND_BLOCK_CHARS) -> list[str]:
    """Group newline-separated commands into strings of at most `max_chars` characters."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        add = len(line) + (1 if cur else 0)
        if cur and size + add > max_chars:
            chunks.append("\n".join(cur))
            cur, size = [], 0
            add = len(line)
        cur.append(line)
        size += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks


README = """voxelforge command-block export
================================

Each commands_N.txt holds up to 32,500 characters of commands, one per line, relative to the
execution position. Paste the lines of a chunk into a chain of command blocks (or run them
with a datapack: export with --datapack to get a ready-made function). Chunks must be run in
order. Total commands: {count}.
"""


def export_command_blocks(bg: BlockGrid, path: str | Path, **_: Any) -> list[Path]:
    """Zip of command chunks (<= 32,500 chars each) plus a README (v2 behaviour)."""
    path = Path(path)
    lines = commands_for(bg)
    chunks = command_block_chunks(lines)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", README.format(count=len(lines)))
        for n, chunk in enumerate(chunks, 1):
            zf.writestr(f"commands_{n}.txt", chunk + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    bg.warnings.append(f"command blocks: {len(lines):,} commands in {len(chunks)} chunk(s)")
    return [path]
