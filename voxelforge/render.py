"""PNG previews of a BlockGrid with numpy + Pillow (no GPU).

Views: `top`, `north`, `south`, `east`, `west` (orthographic) and `iso` (true isometric from
the south-east, above). Colours come from the atlas face colours (`colours="block"`) or from
the original voxel colours (`colours="voxel"`). Shading is a per-face constant times v1's
vertex ambient occlusion (`occlusion.ts`: each face corner counts its two edge neighbours
and the corner neighbour, with the corner assumed present when both edges are —
`AMBIENT_OCCLUSION_OVERRIDE_CORNER`; attenuation `1 - 0.2 * n`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ._types import F32, F64, I64, AnyArray, BoolArray
from .atlas import FACE_NAMES, Atlas
from .blockgrid import BlockGrid
from .exporters.blockstate import parse_block_state

VIEWS = ("top", "north", "south", "east", "west", "iso")
# Minecraft directions for the atlas face names (up, down, north, east, south, west)
FACE_DIRS = {
    "up": np.array([0, 1, 0]),
    "down": np.array([0, -1, 0]),
    "north": np.array([0, 0, -1]),
    "east": np.array([1, 0, 0]),
    "south": np.array([0, 0, 1]),
    "west": np.array([-1, 0, 0]),
}
FACE_SHADE = {"up": 1.0, "down": 0.5, "north": 0.8, "south": 0.72, "east": 0.85, "west": 0.65}
MAGENTA = np.array([1.0, 0.0, 1.0], dtype=np.float32)


@dataclass
class RenderSettings:
    scale: int | None = None  # pixels per voxel edge; auto-fit to max_px when None
    max_px: int = 1600
    ao: bool = True
    colours: str = "block"  # block | voxel
    background: tuple[int, int, int, int] = (32, 32, 32, 255)


# -- colours -------------------------------------------------------------------------------
def face_colour_table(bg: BlockGrid, atlas: Atlas | None) -> F32:
    """(len(palette), 6, 3) RGB per palette entry per face from the atlas (magenta if unknown)."""
    table = np.tile(MAGENTA, (len(bg.palette), 6, 1)).astype(np.float32)
    if atlas is None:
        return table
    for i, name in enumerate(bg.palette):
        if i == 0:
            continue
        idx = atlas.index.get(name)
        if idx is None:
            base, _ = parse_block_state(name)
            idx = atlas.index.get(base)
        if idx is not None:
            table[i] = atlas.face_colours[idx][:, :3]
    return table


def _voxel_colour_lookup(bg: BlockGrid) -> F32 | None:
    cols = bg.colour_at_positions()
    if cols is None:
        return None
    return np.clip(cols[:, :3], 0.0, 1.0).astype(np.float32)


# -- ambient occlusion --------------------------------------------------------------------
def _occ_padded(bg: BlockGrid) -> BoolArray:
    occ = np.zeros(tuple(int(d) + 2 for d in bg.dims), dtype=bool)
    occ[1:-1, 1:-1, 1:-1] = bg.blocks != 0
    return occ


def corner_ao(
    occp: BoolArray, local: I64, normal: AnyArray, t1: AnyArray, t2: AnyArray, s1: int, s2: int
) -> F32:
    """AO factor (N,) for the face corner at tangent signs (s1, s2) of voxels `local` (N,3)."""
    base = local + 1 + normal
    e1 = base + s1 * t1
    e2 = base + s2 * t2
    c = base + s1 * t1 + s2 * t2
    n1 = occp[e1[:, 0], e1[:, 1], e1[:, 2]].astype(np.int32)
    n2 = occp[e2[:, 0], e2[:, 1], e2[:, 2]].astype(np.int32)
    nc = occp[c[:, 0], c[:, 1], c[:, 2]].astype(np.int32)
    count = n1 + n2
    count = np.where(count == 2, 3, count + nc)  # AMBIENT_OCCLUSION_OVERRIDE_CORNER
    out: F32 = (1.0 - 0.2 * count).astype(np.float32)
    return out


def face_ao(occp: BoolArray, local: I64, face: str, t1: AnyArray, t2: AnyArray, enabled: bool) -> F32:
    """(N,4) AO per corner in order (-,-), (+,-), (-,+), (+,+) over (t1, t2)."""
    if not enabled:
        return np.ones((len(local), 4), dtype=np.float32)
    n = FACE_DIRS[face]
    return np.stack([corner_ao(occp, local, n, t1, t2, s1, s2) for s2 in (-1, 1) for s1 in (-1, 1)], axis=1)


def _bilinear_weights(s: int) -> F32:
    """(s*s, 4) weights of the 4 corners for each pixel of an s×s square (row-major, y down)."""
    a = (np.arange(s) + 0.5) / s
    ax, ay = np.meshgrid(a, a)  # ax varies along columns
    w = np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay], axis=-1)
    return w.reshape(s * s, 4).astype(np.float32)


# -- helpers -----------------------------------------------------------------------------------
def _auto_scale(extent_w: float, extent_h: float, settings: RenderSettings) -> int:
    if settings.scale is not None:
        return max(1, int(settings.scale))
    ext = max(extent_w, extent_h, 1.0)
    return int(max(1, min(24, math.floor(settings.max_px / ext))))


def _new_canvas(w: int, h: int, settings: RenderSettings) -> tuple[F32, BoolArray]:
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:] = np.asarray(settings.background[:3], dtype=np.float32) / 255.0
    drawn = np.zeros((h, w), dtype=bool)
    return img, drawn


def _finish(img: F32, drawn: BoolArray, settings: RenderSettings) -> Image.Image:
    rgba = np.zeros((*img.shape[:2], 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(drawn, 255, settings.background[3]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def _paint(
    img: F32,
    drawn: BoolArray,
    pix_y: I64,
    pix_x: I64,
    depth: F64,
    colours: F32,
) -> None:
    """Scatter pixel colours keeping the nearest (largest depth) where pixels collide."""
    h, w = drawn.shape
    ok = (pix_x >= 0) & (pix_x < w) & (pix_y >= 0) & (pix_y < h)
    flat = pix_y[ok] * w + pix_x[ok]
    d = depth[ok]
    c = colours[ok]
    order = np.lexsort((-d, flat))
    flat = flat[order]
    first = np.ones(len(flat), dtype=bool)
    first[1:] = flat[1:] != flat[:-1]
    sel = order[first]
    tgt = flat[first]
    img.reshape(-1, 3)[tgt] = c[sel]
    drawn.reshape(-1)[tgt] = True


# -- orthographic views ---------------------------------------------------------------------------
# view -> (visible face, right axis, right sign, down axis, down sign)
ORTHO = {
    "top": ("up", 0, 1, 2, 1),
    "north": ("north", 0, -1, 1, -1),
    "south": ("south", 0, 1, 1, -1),
    "east": ("east", 2, -1, 1, -1),
    "west": ("west", 2, 1, 1, -1),
}


def render_ortho(bg: BlockGrid, atlas: Atlas | None, view: str, settings: RenderSettings) -> Image.Image:
    (
        face,
        ra,
        rs,
        da,
        ds,
    ) = ORTHO[view]
    normal = FACE_DIRS[face]
    dims = np.asarray(bg.dims, dtype=np.int64)
    s = _auto_scale(float(dims[ra]), float(dims[da]), settings)
    w, h = int(dims[ra]) * s, int(dims[da]) * s
    img, drawn = _new_canvas(max(w, 1), max(h, 1), settings)
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if len(local) == 0:
        return _finish(img, drawn, settings)
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    depth_axis = int(np.flatnonzero(normal)[0])
    depth = (local[:, depth_axis] * int(normal[depth_axis])).astype(np.float64)

    # keep the nearest voxel per screen cell
    u = local[:, ra] if rs > 0 else dims[ra] - 1 - local[:, ra]
    v = local[:, da] if ds > 0 else dims[da] - 1 - local[:, da]
    cell = v * dims[ra] + u
    order = np.lexsort((-depth, cell))
    cell_s = cell[order]
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = cell_s[1:] != cell_s[:-1]
    vis = order[keep]
    local, pal_idx, u, v, depth = local[vis], pal_idx[vis], u[vis], v[vis], depth[vis]

    # colours
    if settings.colours == "voxel" and bg.voxel_colours is not None:
        vcols = _voxel_colour_lookup(bg)
        if vcols is None:
            raise RuntimeError("voxel colours unavailable")
        all_local = np.argwhere(bg.blocks != 0).astype(np.int64)
        lookup = np.zeros(bg.blocks.shape, dtype=np.int64)
        lookup[all_local[:, 0], all_local[:, 1], all_local[:, 2]] = np.arange(len(all_local))
        base = vcols[lookup[local[:, 0], local[:, 1], local[:, 2]]]
    else:
        table = face_colour_table(bg, atlas)
        base = table[pal_idx, FACE_NAMES.index(face)]
    base = base * FACE_SHADE[face]

    occp = _occ_padded(bg)
    t1 = np.zeros(3, dtype=np.int64)
    t1[ra] = rs
    t2 = np.zeros(3, dtype=np.int64)
    t2[da] = ds
    ao = face_ao(occp, local, face, t1, t2, settings.ao)  # (N,4) corners (-,-),(+,-),(-,+),(+,+)
    weights = _bilinear_weights(s)  # (s*s,4)
    shade = ao @ weights.T  # (N, s*s)
    cols = (base[:, None, :] * shade[:, :, None]).reshape(-1, 3)
    oy, ox = np.divmod(np.arange(s * s), s)
    pix_y = (v[:, None] * s + oy[None, :]).reshape(-1)
    pix_x = (u[:, None] * s + ox[None, :]).reshape(-1)
    dep = np.repeat(depth, s * s)
    _paint(img, drawn, pix_y, pix_x, dep, cols)
    return _finish(img, drawn, settings)


# -- isometric view -----------------------------------------------------------------------------------
COS30 = math.sqrt(3) / 2
ISO_FACES = ("up", "east", "south")  # visible from the south-east, above


def _project(p: AnyArray, s: float) -> F64:
    """World (x,y,z) → screen (u, v) with v pointing down; p is (...,3)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u = (x - z) * COS30 * s
    v = ((x + z) * 0.5 - y) * s
    return np.stack([u, v], axis=-1)


def _face_corners(face: str) -> F64:
    """Unit-cube corners of a face in order c0, c1, c2, c3 with c2 = c1 + c3 - c0 (parallelogram)."""
    if face == "up":
        return np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
    if face == "east":
        return np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=np.float64)
    if face == "south":
        return np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
    raise ValueError(face)


def _stamp(face: str, s: int) -> tuple[I64, I64, F32, tuple[AnyArray, AnyArray], I64]:
    """Rasterise a face parallelogram at scale s. Returns (dy, dx) pixel offsets relative to the
    projected voxel origin, (k,4) corner weights in the order c0,c1,c3,c2 → matched to tangent
    signs, and the two tangent axes."""
    corners = _face_corners(face)
    proj = _project(corners, float(s))  # (4,2)
    lo = np.floor(proj.min(axis=0)).astype(np.int64)
    hi = np.ceil(proj.max(axis=0)).astype(np.int64)
    size = hi - lo + 1
    canvas = Image.new("L", (int(size[0]), int(size[1])), 0)
    poly = [(float(p[0] - lo[0]), float(p[1] - lo[1])) for p in proj]
    ImageDraw.Draw(canvas).polygon(poly, fill=255)
    mask = np.asarray(canvas) > 0
    py, px = np.nonzero(mask)
    centres = np.stack([px + lo[0] + 0.5, py + lo[1] + 0.5], axis=1)
    # parallelogram coordinates (a along c0->c1, b along c0->c3)
    e1 = proj[1] - proj[0]
    e2 = proj[3] - proj[0]
    m = np.array([[e1[0], e2[0]], [e1[1], e2[1]]])
    ab = np.linalg.solve(m, (centres - proj[0]).T).T
    a = np.clip(ab[:, 0], 0, 1)
    b = np.clip(ab[:, 1], 0, 1)
    weights = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1).astype(np.float32)
    # tangent axes: t1 = c1 - c0, t2 = c3 - c0 (unit axis vectors); corner signs follow (a,b)
    t1 = (corners[1] - corners[0]).astype(np.int64)
    t2 = (corners[3] - corners[0]).astype(np.int64)
    return py + lo[1], px + lo[0], weights, (t1, t2), lo


def render_iso(bg: BlockGrid, atlas: Atlas | None, settings: RenderSettings) -> Image.Image:
    dims = np.asarray(bg.dims, dtype=np.float64)
    ext_w = (dims[0] + dims[2]) * COS30
    ext_h = (dims[0] + dims[2]) * 0.5 + dims[1]
    s = _auto_scale(ext_w, ext_h, settings)
    corners = np.array([[x, y, z] for x in (0, dims[0]) for y in (0, dims[1]) for z in (0, dims[2])])
    proj = _project(corners, float(s))
    lo = np.floor(proj.min(axis=0)).astype(np.int64) - 1
    hi = np.ceil(proj.max(axis=0)).astype(np.int64) + 1
    w, h = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    img, drawn = _new_canvas(max(w, 1), max(h, 1), settings)
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if len(local) == 0:
        return _finish(img, drawn, settings)
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    occp = _occ_padded(bg)
    table = face_colour_table(bg, atlas)
    vcols: F32 | None = None
    if settings.colours == "voxel" and bg.voxel_colours is not None:
        vcols = _voxel_colour_lookup(bg)  # aligned with argwhere order

    depth_all = (local.sum(axis=1)).astype(np.float64)
    order = np.argsort(depth_all, kind="stable")
    stamps = {f: _stamp(f, s) for f in ISO_FACES}
    px_per_voxel = sum(len(st[0]) for st in stamps.values())
    chunk = max(1, 3_000_000 // max(px_per_voxel, 1))
    anchor_all = _project(local.astype(np.float64), float(s))
    for start in range(0, len(order), chunk):
        sel = order[start : start + chunk]
        loc = local[sel]
        anchor = anchor_all[sel]
        ys, xs, ds, cs = [], [], [], []
        for face in ISO_FACES:
            n = FACE_DIRS[face]
            nb = loc + 1 + n
            exposed = ~occp[nb[:, 0], nb[:, 1], nb[:, 2]]
            if not exposed.any():
                continue
            l2 = loc[exposed]
            dy, dx, weights, (t1, t2), _lo = stamps[face]
            ao = face_ao(occp, l2, face, t1, t2, settings.ao)  # corners (-,-),(+,-),(-,+),(+,+) in (t1,t2)
            # stamp weights are for corners c0(a=0,b=0), c1(a=1,b=0), c3(a=0,b=1), c2(a=1,b=1)
            # along t1 = c1-c0 and t2 = c3-c0; c0 sits at tangent signs (-,-) → same order.
            shade = ao @ weights.T  # (n, k)
            if vcols is not None:
                base = vcols[sel[exposed]]
            else:
                base = table[pal_idx[sel[exposed]], FACE_NAMES.index(face)]
            base = base * FACE_SHADE[face]
            col = (base[:, None, :] * shade[:, :, None]).reshape(-1, 3)
            ax = np.floor(anchor[exposed]).astype(np.int64)  # (n,2)
            ys.append((ax[:, 1:2] + dy[None, :] - lo[1]).reshape(-1))
            xs.append((ax[:, 0:1] + dx[None, :] - lo[0]).reshape(-1))
            ds.append(np.repeat(depth_all[sel[exposed]], len(dy)))
            cs.append(col)
        if ys:
            _paint(img, drawn, np.concatenate(ys), np.concatenate(xs), np.concatenate(ds), np.concatenate(cs))
    return _finish(img, drawn, settings)


# -- public API ------------------------------------------------------------------------------------------
def render_view(
    bg: BlockGrid, atlas: Atlas | None, view: str, settings: RenderSettings | None = None
) -> Image.Image:
    settings = settings or RenderSettings()
    if view == "iso":
        return render_iso(bg, atlas, settings)
    if view in ORTHO:
        return render_ortho(bg, atlas, view, settings)
    raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")


def render_views(
    bg: BlockGrid,
    atlas: Atlas | None,
    out_dir: str | Path,
    stem: str,
    views: list[str] | tuple[str, ...] = VIEWS,
    settings: RenderSettings | None = None,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for view in views:
        img = render_view(bg, atlas, view, settings)
        p = out_dir / (f"{stem}_{view}.png" if stem else f"{view}.png")
        img.save(p)
        paths.append(p)
    return paths


# -- slices (one PNG per Y layer, for building by hand) ---------------------------------------------------
def render_slice(
    bg: BlockGrid, atlas: Atlas | None, y: int, settings: RenderSettings | None = None, ghost: bool = False
) -> Image.Image:
    """Layer `y` (local index) seen from above: x to the right, z downwards, a grid line per
    block (heavier every 10) and the layer below at 30 % when `ghost`."""
    settings = settings or RenderSettings()
    dx, dy, dz = (int(d) for d in bg.dims)
    s = max(settings.scale or 0, 0) or int(max(4, min(24, settings.max_px // max(dx, dz, 1))))
    margin = 30
    table = face_colour_table(bg, atlas)
    vcols: F32 | None = None
    lookup: AnyArray | None = None
    if settings.colours == "voxel" and bg.voxel_colours is not None:
        vcols = _voxel_colour_lookup(bg)
        all_local = np.argwhere(bg.blocks != 0)
        lookup = np.zeros(bg.blocks.shape, dtype=np.int64)
        lookup[all_local[:, 0], all_local[:, 1], all_local[:, 2]] = np.arange(len(all_local))

    def layer_rgb(level: int) -> tuple[F32, BoolArray]:
        sl = bg.blocks[:, level, :]  # (dx, dz)
        if vcols is not None and lookup is not None:
            rgb = vcols[lookup[:, level, :]]
        else:
            rgb = table[sl, FACE_NAMES.index("up")]
        return rgb, sl != 0

    bgc = np.asarray(settings.background[:3], dtype=np.float32) / 255.0
    img = np.zeros((dz * s + margin, dx * s + margin, 3), dtype=np.float32)
    img[:] = bgc
    cells = np.zeros((dz, dx, 3), dtype=np.float32)
    cells[:] = bgc
    if ghost and y > 0:
        rgb, occ = layer_rgb(y - 1)
        g = rgb.transpose(1, 0, 2)  # (dz, dx, 3)
        o = occ.T
        cells[o] = cells[o] * 0.7 + g[o] * 0.3
    rgb, occ = layer_rgb(y)
    cells[occ.T] = rgb.transpose(1, 0, 2)[occ.T]
    big = np.repeat(np.repeat(cells, s, axis=0), s, axis=1)
    img[margin:, margin:] = big
    # grid lines
    line = np.array([0.18, 0.18, 0.18], dtype=np.float32)
    heavy = np.array([0.55, 0.55, 0.55], dtype=np.float32)
    for i in range(dx + 1):
        img[margin:, margin + i * s - (1 if i == dx else 0)] = heavy if i % 10 == 0 else line
    for j in range(dz + 1):
        img[margin + j * s - (1 if j == dz else 0), margin:] = heavy if j % 10 == 0 else line
    pil = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(pil)
    wy = int(bg.origin[1]) + y
    draw.text((margin, 2), f"y={wy}  layer {y + 1}/{dy}  (x right, z down)", fill=(230, 230, 230))
    for i in range(0, dx, 10):
        draw.text((margin + i * s + 1, margin - 12), str(int(bg.origin[0]) + i), fill=(200, 200, 200))
    for j in range(0, dz, 10):
        draw.text((1, margin + j * s + 1), str(int(bg.origin[2]) + j), fill=(200, 200, 200))
    return pil


def render_slices(
    bg: BlockGrid,
    atlas: Atlas | None,
    out_dir: str | Path,
    stem: str,
    settings: RenderSettings | None = None,
    ghost: bool = False,
) -> list[Path]:
    out_dir = Path(out_dir) / (f"{stem}_slices" if stem else "slices")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for y in range(int(bg.dims[1])):
        p = out_dir / (f"{stem}_y{y:03d}.png" if stem else f"y{y:03d}.png")
        render_slice(bg, atlas, y, settings, ghost).save(p)
        paths.append(p)
    return paths
