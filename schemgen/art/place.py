"""Put a 2-D `Canvas` into the world as a `BlockGrid`.

Minecraft axes: +X east, +Z south, +Y up. A wall "faces" the direction its front points (the
side the viewer stands on): the west world border, for example, faces east. The viewer's right
hand is `R = (fz, 0, -fx)` for a facing `(fx, fz)`, so columns run along R and text reads the
right way round from the front. Diagonal walls are staircases (one block along X and Z per
column); their extra layers step along X only so every block touches the one in front of it.

Flat designs are laid north-up after rotating the canvas, then mirrored when seen from below
(ceiling art), because a sheet of text read from underneath is a mirror of the same sheet read
from above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._types import I32
from ..blockgrid import AIR, BlockGrid
from .canvas import BlockPick, Canvas, mirror_canvas, rotate_canvas

CARDINAL: dict[str, tuple[int, int]] = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
DIAGONAL: dict[str, tuple[int, int]] = {
    "northeast": (1, -1), "southeast": (1, 1), "southwest": (-1, 1), "northwest": (-1, -1)
}  # fmt: skip
FACINGS = {**CARDINAL, **DIAGONAL}
ANGLE = {"north": 0, "northeast": 45, "east": 90, "southeast": 135, "south": 180, "southwest": 225,
         "west": 270, "northwest": 315}  # fmt: skip
ALIASES = {"n": "north", "e": "east", "s": "south", "w": "west", "ne": "northeast", "se": "southeast",
           "sw": "southwest", "nw": "northwest"}  # fmt: skip
# world-border corner → (wall read first, wall read second), as facings, for a viewer inside
CORNERS: dict[str, tuple[str, str]] = {
    "nw": ("east", "south"),  # west wall then north wall
    "ne": ("south", "west"),  # north wall then east wall
    "se": ("west", "north"),  # east wall then south wall
    "sw": ("north", "east"),  # south wall then west wall
}
SQUASH_DIAGONAL = 1.0 / math.sqrt(2.0)


def normalise_facing(name: str) -> str:
    key = str(name or "north").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    key = ALIASES.get(key, key)
    if key not in FACINGS:
        raise ValueError(f"facing must be one of {', '.join(FACINGS)} (or n/ne/e/...), not {name!r}")
    return key


def is_diagonal(facing: str) -> bool:
    return normalise_facing(facing) in DIAGONAL


def normalise_corner(name: str) -> str:
    key = str(name or "").strip().lower().replace("-", "").replace("_", "")
    key = {"northwest": "nw", "northeast": "ne", "southwest": "sw", "southeast": "se"}.get(key, key)
    if key and key not in CORNERS:
        raise ValueError(f"corner must be nw, ne, sw or se, not {name!r}")
    return key


@dataclass
class Placement:
    coords: I32  # (N, 3)
    names: np.ndarray  # (N,) object
    priority: int  # higher wins where two placements overlap


def wall_frame(facing: str) -> tuple[I32, I32, I32]:
    """(column step R, step behind the front layer, step in front of it) for a wall facing."""
    fx, fz = FACINGS[normalise_facing(facing)]
    right = np.array([fz, 0, -fx], dtype=np.int32)
    if fx and fz:  # diagonal staircase: thickness steps along X so layers share faces
        back = np.array([-fx, 0, 0], dtype=np.int32)
    else:
        back = np.array([-fx, 0, -fz], dtype=np.int32)
    return right, back, -back


def _cells(canvas: Canvas) -> tuple[I32, I32, np.ndarray]:
    """(row, col) of every non-air cell and its name."""
    rows, cols = np.nonzero(canvas.cells)
    names = np.array(canvas.names, dtype=object)[canvas.cells[rows, cols]]
    return rows.astype(np.int32), cols.astype(np.int32), names


def _mix(pick: BlockPick | None, n: int, rng: np.random.Generator, fallback: np.ndarray) -> np.ndarray:
    return fallback if pick is None else pick.choose(n, rng)


def place_wall(
    canvas: Canvas,
    facing: str,
    *,
    origin: Any = (0, 0, 0),
    anchor: str = "first",
    depth: int = 1,
    back: BlockPick | None = None,
    temp: BlockPick | None = None,
    floor: BlockPick | None = None,
    floor_depth: int = 2,
    rng: np.random.Generator,
) -> list[Placement]:
    """Front layer, extra layers behind, a temp layer in front and a floor strip, for one wall.
    `anchor` says which column sits at `origin`: the first (left) or the last (right)."""
    right, step_back, step_front = wall_frame(facing)
    H, W = canvas.cells.shape
    base = np.asarray(origin, dtype=np.int64)
    if anchor == "last":
        base = base - right * (W - 1)
    rows, cols, names = _cells(canvas)
    front = (
        base + cols[:, None] * right + np.stack([np.zeros_like(rows), H - 1 - rows, np.zeros_like(rows)], 1)
    )
    out = [Placement(front.astype(np.int32), names, 30)]
    for k in range(1, max(1, int(depth))):
        out.append(
            Placement((front + step_back * k).astype(np.int32), _mix(back, len(names), rng, names), 20)
        )
    if temp is not None:
        rr, cc = np.mgrid[0:H, 0:W]
        rr, cc = rr.ravel(), cc.ravel()
        sheet = (
            base
            + cc[:, None] * right
            + np.stack([np.zeros_like(rr), H - 1 - rr, np.zeros_like(rr)], 1)
            + step_front
        )
        out.append(Placement(sheet.astype(np.int32), temp.choose(len(rr), rng), 10))
        if floor is not None:
            cc = np.arange(W)
            bottom = base + cc[:, None] * right + np.array([0, -1, 0])
            strips = [bottom + step_front * j for j in range(1, max(1, int(floor_depth)) + 1)]
            allc = np.concatenate(strips, axis=0)
            out.append(Placement(allc.astype(np.int32), floor.choose(len(allc), rng), 5))
    return out


def place_flat(
    canvas: Canvas,
    facing: str,
    *,
    view_from: str = "above",
    depth: int = 1,
    back: BlockPick | None = None,
    temp: BlockPick | None = None,
    rng: np.random.Generator,
) -> list[Placement]:
    """Floor / ceiling art. `facing` is where the top of the design points; the 45° part of a
    diagonal facing was already rasterised into the canvas, only quarter turns happen here."""
    f = normalise_facing(facing)
    c = rotate_canvas(canvas, ANGLE[f] // 90)
    below = str(view_from).lower() == "below"
    if below:
        c = mirror_canvas(c)
    rows, cols, names = _cells(c)
    up = -1 if below else 1  # toward the viewer
    front = np.stack([cols, np.zeros_like(cols), rows], 1).astype(np.int64)
    out = [Placement(front.astype(np.int32), names, 30)]
    for k in range(1, max(1, int(depth))):
        layer = front + np.array([0, -up * k, 0])
        out.append(Placement(layer.astype(np.int32), _mix(back, len(names), rng, names), 20))
    if temp is not None:
        H, W = c.cells.shape
        rr, cc = np.mgrid[0:H, 0:W]
        sheet = np.stack([cc.ravel(), np.full(rr.size, up), rr.ravel()], 1)
        out.append(Placement(sheet.astype(np.int32), temp.choose(rr.size, rng), 10))
    return out


def merge(placements: list[Placement], warnings: list[str] | None = None) -> BlockGrid:
    """Dense grid; where placements overlap the higher priority wins."""
    if not placements:
        raise ValueError("nothing to place")
    order = sorted(placements, key=lambda p: p.priority)
    coords = np.concatenate([p.coords for p in order]).astype(np.int64)
    names = np.concatenate([p.names for p in order])
    lo = coords.min(axis=0)
    dims = coords.max(axis=0) - lo + 1
    local = coords - lo
    keys = (local[:, 0] * dims[1] + local[:, 1]) * dims[2] + local[:, 2]
    # keep the last occurrence of each key (highest priority, since sorted ascending)
    rev = keys[::-1]
    _u, first = np.unique(rev, return_index=True)
    keep = len(keys) - 1 - first
    bg = BlockGrid.from_sparse(coords[keep], names[keep])
    bg.warnings.extend(warnings or [])
    return bg


def place(canvas: Canvas, art: Any, rng: np.random.Generator, helpers: bool = True) -> BlockGrid:
    """Everything above, driven by an `ArtConfig`. `helpers=False` leaves out the temp layer and
    the floor strip (for previews that need to show the design itself)."""
    back = BlockPick.parse(art.back)
    temp = BlockPick.parse(art.temp) if helpers else None
    floor = BlockPick.parse(art.floor) if helpers else None
    warnings = list(canvas.warnings)
    if art.orientation == "flat":
        parts = place_flat(canvas, art.facing, view_from=art.view_from, depth=int(art.depth), back=back,
                           temp=temp, rng=rng)  # fmt: skip
    elif art.orientation == "wall":
        corner = normalise_corner(art.corner)
        if corner:
            f1, f2 = CORNERS[corner]
            W = canvas.width
            split = int(art.split) if int(art.split) >= 0 else W // 2
            split = max(1, min(W - 1, split)) if W > 1 else W
            left = Canvas(np.ascontiguousarray(canvas.cells[:, :split]), canvas.names)
            right = Canvas(np.ascontiguousarray(canvas.cells[:, split:]), canvas.names)
            r2, _b, _f = wall_frame(f2)
            kw: dict[str, Any] = dict(depth=int(art.depth), back=back, temp=temp, floor=floor,
                                      floor_depth=int(art.floor_depth), rng=rng)  # fmt: skip
            parts = place_wall(left, f1, origin=(0, 0, 0), anchor="last", **kw)
            if right.width:
                parts += place_wall(right, f2, origin=tuple(int(v) for v in r2), anchor="first", **kw)
        else:
            parts = place_wall(canvas, art.facing, depth=int(art.depth), back=back, temp=temp, floor=floor,
                               floor_depth=int(art.floor_depth), rng=rng)  # fmt: skip
    else:
        raise ValueError("orientation must be 'wall' or 'flat'")
    if canvas.height > 384:
        warnings.append(
            f"the design is {canvas.height} blocks tall; Minecraft worlds are 384 tall (-64..319)"
        )
    bg = merge(parts, warnings)
    assert bg.palette[0] == AIR
    return bg
