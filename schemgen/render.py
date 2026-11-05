"""PNG previews of a BlockGrid with numpy + Pillow (no GPU), drawn the way Minecraft draws blocks.

Views: `top`, `north`, `south`, `east`, `west` (orthographic), `iso` (true isometric from the
south-east, above) and per-layer slices. The default `colours="textured"` matches the game (and
the 3D preview in `preview3d`):

- every pixel is sampled from the block's real 16×16 face texture (nearest texel; when a block
  covers fewer than 16 pixels, from the matching mipmap, as the game does at a distance), with the face
  orientation, quarter-turn rotation and pillar axis the game uses (`palette_face_textures`);
- the texel is multiplied by vanilla's per-direction face brightness (`MC_FACE_SHADE`) and by
  smooth-lighting ambient occlusion interpolated across the face (v1 `occlusion.ts` = vanilla:
  each corner counts its two edge neighbours and the corner neighbour, the corner assumed present
  when both edges are — `AMBIENT_OCCLUSION_OVERRIDE_CORNER`; attenuation `1 - 0.2 * n`);
  only opaque blocks occlude;
- faces are culled like the game: hidden by an opaque neighbour or by the same transparent block;
  texels with alpha < 0.1 are see-through (glass, leaves), partial alpha (stained glass, ice) is
  blended over what is behind it.

`colours="block"` paints flat atlas face colours and `colours="voxel"` the original voxel colours
(both with the same shading) — useful for judging the colour match, not what the build looks like.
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
from .constants import TRANSPARENT_BLOCKS
from .exporters.blockstate import parse_block_state

VIEWS = ("top", "north", "south", "east", "west", "iso")
COLOUR_MODES = ("textured", "block", "voxel")
# Minecraft directions for the atlas face names (up, down, north, east, south, west)
FACE_DIRS = {
    "up": np.array([0, 1, 0]),
    "down": np.array([0, -1, 0]),
    "north": np.array([0, 0, -1]),
    "east": np.array([1, 0, 0]),
    "south": np.array([0, 0, 1]),
    "west": np.array([-1, 0, 0]),
}
# Vanilla block-face brightness (client renderer `getShade` per Direction).
MC_FACE_SHADE = {"up": 1.0, "down": 0.5, "north": 0.8, "south": 0.8, "east": 0.6, "west": 0.6}
FACE_SHADE = MC_FACE_SHADE
MAGENTA = np.array([1.0, 0.0, 1.0], dtype=np.float32)

# Face texture frames, viewed from outside the block: `o` = texture top-left corner, `u` = texture
# right, `v` = texture down (unit vectors, block-local coordinates in [0,1]). Side faces are
# upright; `up` has its texture top to the north, `down` to the south (vanilla default UVs).
FACE_FRAME: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "up": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "down": ((0, 0, 1), (1, 0, 0), (0, 0, -1)),
    "north": ((1, 1, 0), (-1, 0, 0), (0, -1, 0)),
    "east": ((1, 1, 1), (0, 0, -1), (0, -1, 0)),
    "south": ((0, 1, 1), (1, 0, 0), (0, -1, 0)),
    "west": ((0, 1, 0), (0, 0, 1), (0, -1, 0)),
}
# texture quarter-turns per face for pillar blocks lying along an axis (the grain follows the axis)
AXIS_ROT = {
    "z": {"east": 1, "west": 1},
    "x": {"north": 1, "south": 1, "up": 1, "down": 1},
}


@dataclass
class RenderSettings:
    scale: int | None = None  # pixels per voxel edge; auto-fit to max_px when None
    max_px: int = 1600
    ao: bool = True
    colours: str = "textured"  # textured | block | voxel
    background: tuple[int, int, int, int] = (32, 32, 32, 255)


# -- colours and textures -----------------------------------------------------------------------
def face_colour_table(bg: BlockGrid, atlas: Atlas | None) -> F32:
    """(len(palette), 6, 3) mean RGB per palette entry per face (magenta if unknown), following
    the same textures and pillar axes as the textured renders."""
    table = np.tile(MAGENTA, (len(bg.palette), 6, 1)).astype(np.float32)
    if atlas is None:
        return table
    tex_colour: dict[str, F32] = {}
    for b, texs in enumerate(atlas.face_textures):
        for k, t in enumerate(texs):
            tex_colour.setdefault(t, atlas.face_colours[b][k, :3])
    names, _ = palette_face_textures(bg, atlas)
    for i, tex in enumerate(names):
        if tex is None:
            continue
        for k, t in enumerate(tex):
            if t in tex_colour:
                table[i, k] = tex_colour[t]
    return table


def _atlas_index(atlas: Atlas, name: str) -> int | None:
    ai = atlas.index.get(name)
    if ai is None:
        ai = atlas.index.get(parse_block_state(name)[0])
    return ai


def palette_face_textures(bg: BlockGrid, atlas: Atlas) -> tuple[list[list[str] | None], list[list[int]]]:
    """Per palette entry: six texture names (FACE_NAMES order) and six texture quarter turns.

    Pillar blocks follow the vanilla blockstates: the atlas's `*_horizontal` entry (ends on
    north/south) is `axis=z`; `axis=x` is that model turned y=90 (ends on east/west)."""
    faces: list[list[str] | None] = []
    rots: list[list[int]] = []
    for i, name in enumerate(bg.palette):
        rot = [0] * 6
        if i == 0:
            faces.append(None)
            rots.append(rot)
            continue
        base, props = parse_block_state(name)
        axis = props.get("axis")
        tex: list[str] | None = None
        if axis in ("x", "z") and (base + "_horizontal") in atlas.index:
            t = list(atlas.face_textures[atlas.index[base + "_horizontal"]])
            if axis == "x":  # y=90: north→east, east→south, south→west, west→north
                n, e, s, w = (FACE_NAMES.index(f) for f in ("north", "east", "south", "west"))
                t[e], t[s], t[w], t[n] = t[n], t[e], t[s], t[w]
            tex = t
            rot = [AXIS_ROT[axis].get(f, 0) for f in FACE_NAMES]
        else:
            ai = _atlas_index(atlas, name)
            if ai is not None:
                tex = list(atlas.face_textures[ai])
        faces.append(tex)
        rots.append(rot)
    return faces, rots


_STACK_CACHE: dict[str, tuple[F32, dict[str, int]]] = {}


def texture_stack(atlas: Atlas) -> tuple[F32, dict[str, int]] | None:
    """(T,16,16,4) RGBA 0–1 texels of every atlas texture (the centre copy of each 3×3 sheet
    cell) and name → index; None when the atlas has no sheet."""
    key = f"{atlas.name}:{atlas.sheet_path}"
    if key in _STACK_CACHE:
        return _STACK_CACHE[key]
    try:
        sheet = np.asarray(atlas.sheet(), dtype=np.float32) / 255.0
    except FileNotFoundError:
        return None
    names = list(atlas.textures)
    stack = np.zeros((len(names), 16, 16, 4), dtype=np.float32)
    for i, n in enumerate(names):
        col, row = atlas.texture_tile(n)
        x0, y0 = (3 * col + 1) * 16, (3 * row + 1) * 16
        stack[i] = sheet[y0 : y0 + 16, x0 : x0 + 16]
    _STACK_CACHE[key] = (stack, {n: i for i, n in enumerate(names)})
    return _STACK_CACHE[key]


def mip_levels(stack: F32) -> list[F32]:
    """Mipmaps 16, 8, 4, 2, 1 px of a (T,16,16,4) stack by 2×2 alpha-weighted averaging, like the
    game's mipmapping when a block covers only a few pixels on screen."""
    levels = [stack]
    cur = stack
    while cur.shape[1] > 1:
        t, n = cur.shape[0], cur.shape[1] // 2
        blk = cur.reshape(t, n, 2, n, 2, 4)
        a = blk[..., 3].mean(axis=(2, 4))
        w = blk[..., 3:4]
        rgb = (blk[..., :3] * w).sum(axis=(2, 4)) / np.maximum(w.sum(axis=(2, 4)), 1e-6)
        cur = np.concatenate([rgb, a[..., None]], axis=-1).astype(np.float32)
        levels.append(cur)
    return levels


def mip_level_for(px_per_block: float) -> int:
    """Mip level whose texture is no larger than the block on screen (0 = full 16 px)."""
    if px_per_block >= 16:
        return 0
    return int(min(4, max(0, math.floor(math.log2(16 / max(px_per_block, 1e-6))))))


@dataclass
class FaceTextures:
    stack: F32  # (T,16,16,4)
    index: I64  # (P,6) texture index into stack, -1 = unknown (magenta)
    rot: I64  # (P,6) quarter turns
    levels: list[F32] | None = None  # mipmaps of `stack` (built on first use)

    def level(self, lvl: int) -> F32:
        if lvl == 0:
            return self.stack
        if self.levels is None:
            self.levels = mip_levels(self.stack)
        return self.levels[lvl]


def face_textures(bg: BlockGrid, atlas: Atlas | None) -> FaceTextures | None:
    if atlas is None:
        return None
    st = texture_stack(atlas)
    if st is None:
        return None
    stack, idx_of = st
    names, rots = palette_face_textures(bg, atlas)
    index = np.full((len(bg.palette), 6), -1, dtype=np.int64)
    for i, t in enumerate(names):
        if t is not None:
            index[i] = [idx_of.get(n, -1) for n in t]
    return FaceTextures(stack, index, np.asarray(rots, dtype=np.int64))


def texture_uv(face: str, q: F64) -> tuple[F64, F64]:
    """Texture coordinates (right, down) in [0,1) of block-local points `q` (k,3) on `face`."""
    o, u, v = (np.asarray(x, dtype=np.float64) for x in FACE_FRAME[face])
    d = q - o
    eps = 1e-6
    return np.clip(d @ u, 0, 1 - eps), np.clip(d @ v, 0, 1 - eps)


def sample_faces(ft: FaceTextures, pidx: AnyArray, face: str, tu: F64, tv: F64, level: int = 0) -> F32:
    """(n,k,4) RGBA texels for n faces (palette indices `pidx`) at k texture points, nearest texel
    of mip `level` (0 = the full 16×16 texture)."""
    k = FACE_NAMES.index(face)
    stack = ft.level(level)
    size = stack.shape[1]
    tex = ft.index[pidx, k]
    rot = ft.rot[pidx, k] & 3
    out = np.empty((len(pidx), len(tu), 4), dtype=np.float32)
    for r in np.unique(rot):
        a, b = tu, tv
        for _ in range(int(r)):
            a, b = 1 - b, a  # quarter turn, as the 3D preview rotates its UV corners
        tx = np.clip((a * size).astype(np.int64), 0, size - 1)
        ty = np.clip((b * size).astype(np.int64), 0, size - 1)
        m = rot == r
        out[m] = stack[np.maximum(tex[m], 0)[:, None], ty[None, :], tx[None, :]]
    missing = tex < 0
    if missing.any():
        out[missing, :, :3] = MAGENTA
        out[missing, :, 3] = 1.0
    return out


def _voxel_colour_lookup(bg: BlockGrid) -> F32 | None:
    cols = bg.colour_at_positions()
    if cols is None:
        return None
    return np.clip(cols[:, :3], 0.0, 1.0).astype(np.float32)


# -- occupancy, culling and ambient occlusion ------------------------------------------------------
@dataclass
class Occupancy:
    pad: AnyArray  # (dx+2, dy+2, dz+2) palette index, 0 = air / outside
    opaque: BoolArray  # same shape: cells that hide faces and cast AO
    transparent: BoolArray  # (P,) palette entries that are transparent blocks (glass, ice, leaves…)


def occupancy(bg: BlockGrid) -> Occupancy:
    pad = np.zeros(tuple(int(d) + 2 for d in bg.dims), dtype=np.int32)
    pad[1:-1, 1:-1, 1:-1] = bg.blocks
    transparent = np.array(
        [i > 0 and parse_block_state(n)[0] in TRANSPARENT_BLOCKS for i, n in enumerate(bg.palette)],
        dtype=bool,
    )
    return Occupancy(pad, (pad != 0) & ~transparent[pad], transparent)


def face_visible(occ: Occupancy, local: I64, pidx: AnyArray, normal: AnyArray) -> BoolArray:
    """Is the face of `local` blocks towards `normal` drawn (vanilla culling)?"""
    nb = local + 1 + np.asarray(normal)
    nb_idx = occ.pad[nb[:, 0], nb[:, 1], nb[:, 2]]
    hidden = occ.opaque[nb[:, 0], nb[:, 1], nb[:, 2]] | (occ.transparent[pidx] & (nb_idx == pidx))
    out: BoolArray = ~hidden
    return out


def _occ_padded(bg: BlockGrid) -> BoolArray:
    return occupancy(bg).opaque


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


# -- canvas ---------------------------------------------------------------------------------------
def _auto_scale(extent_w: float, extent_h: float, settings: RenderSettings) -> int:
    if settings.scale is not None:
        return max(1, int(settings.scale))
    ext = max(extent_w, extent_h, 1.0)
    return int(max(1, min(24, math.floor(settings.max_px / ext))))


class _Canvas:
    """RGB image + depth buffer (larger depth = nearer). Opaque pixels are depth-tested; partly
    transparent ones are collected and blended over the opaque result at the end (nearest only)."""

    def __init__(self, w: int, h: int, settings: RenderSettings) -> None:
        self.w, self.h, self.settings = w, h, settings
        self.img = np.zeros((h, w, 3), dtype=np.float32)
        self.img[:] = np.asarray(settings.background[:3], dtype=np.float32) / 255.0
        self.z = np.full(h * w, -np.inf)
        self.drawn = np.zeros(h * w, dtype=bool)
        self._blend: list[tuple[I64, F64, F32, F32]] = []

    def paint(self, pix_y: I64, pix_x: I64, depth: F64, rgb: F32, alpha: F32 | None = None) -> None:
        ok = (pix_x >= 0) & (pix_x < self.w) & (pix_y >= 0) & (pix_y < self.h)
        if alpha is not None:
            ok &= alpha >= 0.1  # cut-out texels (glass, leaves) are see-through
        flat = pix_y[ok] * self.w + pix_x[ok]
        d, c = depth[ok], rgb[ok]
        if alpha is not None:
            a = alpha[ok]
            soft = a < 0.9
            if soft.any():
                self._blend.append((flat[soft], d[soft], c[soft], a[soft]))
            flat, d, c = flat[~soft], d[~soft], c[~soft]
        self._write(flat, d, c)

    def _nearest(self, flat: I64, d: F64) -> I64:
        order = np.lexsort((-d, flat))
        first = np.ones(len(order), dtype=bool)
        first[1:] = flat[order][1:] != flat[order][:-1]
        sel: I64 = order[first]
        return sel

    def _write(self, flat: I64, d: F64, c: F32) -> None:
        if not len(flat):
            return
        sel = self._nearest(flat, d)
        sel = sel[d[sel] >= self.z[flat[sel]]]
        tgt = flat[sel]
        self.img.reshape(-1, 3)[tgt] = c[sel]
        self.z[tgt] = d[sel]
        self.drawn[tgt] = True

    def finish(self) -> Image.Image:
        if self._blend:
            flat = np.concatenate([b[0] for b in self._blend])
            d = np.concatenate([b[1] for b in self._blend])
            c = np.concatenate([b[2] for b in self._blend])
            a = np.concatenate([b[3] for b in self._blend])
            front = d > self.z[flat]
            flat, d, c, a = flat[front], d[front], c[front], a[front]
            if len(flat):
                sel = self._nearest(flat, d)
                tgt = flat[sel]
                img = self.img.reshape(-1, 3)
                img[tgt] = img[tgt] * (1 - a[sel, None]) + c[sel] * a[sel, None]
                self.drawn[tgt] = True
        rgba = np.zeros((self.h, self.w, 4), dtype=np.uint8)
        rgba[..., :3] = np.clip(self.img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(self.drawn.reshape(self.h, self.w), 255, self.settings.background[3])
        return Image.fromarray(rgba, "RGBA")


class _Colourer:
    """Colours for the faces of one view: textured (per pixel) or flat (per face)."""

    def __init__(
        self, bg: BlockGrid, atlas: Atlas | None, settings: RenderSettings, px_per_block: float
    ) -> None:
        self.mip = mip_level_for(px_per_block)
        self.mode = settings.colours
        if self.mode not in COLOUR_MODES:
            raise ValueError(f"unknown render colours {self.mode!r}; choose from {COLOUR_MODES}")
        self.ft = face_textures(bg, atlas) if self.mode == "textured" else None
        if self.mode == "textured" and self.ft is None:
            self.mode = "block"  # no texture sheet: fall back to flat atlas colours
        self.table = face_colour_table(bg, atlas)
        self.vcols: F32 | None = None
        self.vlookup: AnyArray | None = None
        if self.mode == "voxel" and bg.voxel_colours is not None:
            self.vcols = _voxel_colour_lookup(bg)
            all_local = np.argwhere(bg.blocks != 0)
            self.vlookup = np.zeros(bg.blocks.shape, dtype=np.int64)
            self.vlookup[all_local[:, 0], all_local[:, 1], all_local[:, 2]] = np.arange(len(all_local))

    def colours(self, local: I64, pidx: AnyArray, face: str, q: F64) -> tuple[F32, F32 | None]:
        """(n,k,3) RGB and (n,k) alpha (None = opaque) at block-local points q (k,3)."""
        n, k = len(local), len(q)
        if self.ft is not None:
            tu, tv = texture_uv(face, q)
            rgba = sample_faces(self.ft, pidx, face, tu, tv, self.mip)
            return rgba[..., :3], rgba[..., 3]
        if self.vcols is not None and self.vlookup is not None:
            base = self.vcols[self.vlookup[local[:, 0], local[:, 1], local[:, 2]]]
        else:
            base = self.table[pidx, FACE_NAMES.index(face)]
        return np.broadcast_to(base[:, None, :], (n, k, 3)), None


# -- orthographic views ---------------------------------------------------------------------------
# view -> (visible face, right axis, right sign, down axis, down sign)
ORTHO = {
    "top": ("up", 0, 1, 2, 1),
    "north": ("north", 0, -1, 1, -1),
    "south": ("south", 0, 1, 1, -1),
    "east": ("east", 2, -1, 1, -1),
    "west": ("west", 2, 1, 1, -1),
}
_PIXELS_PER_CHUNK = 3_000_000


def render_ortho(bg: BlockGrid, atlas: Atlas | None, view: str, settings: RenderSettings) -> Image.Image:
    face, ra, rs, da, ds = ORTHO[view]
    normal = FACE_DIRS[face]
    dims = np.asarray(bg.dims, dtype=np.int64)
    s = _auto_scale(float(dims[ra]), float(dims[da]), settings)
    canvas = _Canvas(max(int(dims[ra]) * s, 1), max(int(dims[da]) * s, 1), settings)
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if len(local) == 0:
        return canvas.finish()
    occ = occupancy(bg)
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    vis = face_visible(occ, local, pal_idx, normal)
    local, pal_idx = local[vis], pal_idx[vis]
    depth_axis = int(np.flatnonzero(normal)[0])
    depth = (local[:, depth_axis] * int(normal[depth_axis])).astype(np.float64)
    u = local[:, ra] if rs > 0 else dims[ra] - 1 - local[:, ra]
    v = local[:, da] if ds > 0 else dims[da] - 1 - local[:, da]

    # pixel centres inside one block cell → block-local points on the face
    oy, ox = np.divmod(np.arange(s * s), s)
    fx, fy = (ox + 0.5) / s, (oy + 0.5) / s
    q = np.zeros((s * s, 3))
    q[:, ra] = fx if rs > 0 else 1 - fx
    q[:, da] = fy if ds > 0 else 1 - fy
    q[:, depth_axis] = 1.0 if normal[depth_axis] > 0 else 0.0

    colourer = _Colourer(bg, atlas, settings, s)
    t1 = np.zeros(3, dtype=np.int64)
    t1[ra] = rs
    t2 = np.zeros(3, dtype=np.int64)
    t2[da] = ds
    weights = _bilinear_weights(s)  # (s*s,4)
    chunk = max(1, _PIXELS_PER_CHUNK // (s * s))
    for start in range(0, len(local), chunk):
        sl = slice(start, start + chunk)
        loc, pi = local[sl], pal_idx[sl]
        ao = face_ao(occ.opaque, loc, face, t1, t2, settings.ao)  # corners (-,-),(+,-),(-,+),(+,+)
        shade = (ao @ weights.T) * MC_FACE_SHADE[face]  # (n, s*s)
        rgb, alpha = colourer.colours(loc, pi, face, q)
        cols = (rgb * shade[:, :, None]).reshape(-1, 3)
        pix_y = (v[sl, None] * s + oy[None, :]).reshape(-1)
        pix_x = (u[sl, None] * s + ox[None, :]).reshape(-1)
        a_flat = None if alpha is None else alpha.reshape(-1)
        canvas.paint(pix_y, pix_x, np.repeat(depth[sl], s * s), cols, a_flat)
    return canvas.finish()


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


@dataclass
class _Stamp:
    dy: I64  # pixel offsets relative to the projected block origin
    dx: I64
    weights: F32  # (k,4) AO corner weights, corners (-,-),(+,-),(-,+),(+,+) over (t1,t2)
    t1: I64
    t2: I64
    q: F64  # (k,3) block-local point of each pixel on the face


def _stamp(face: str, s: int) -> _Stamp:
    """Rasterise a face parallelogram at scale s."""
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
    q = corners[0] + a[:, None] * (corners[1] - corners[0]) + b[:, None] * (corners[3] - corners[0])
    return _Stamp(py + lo[1], px + lo[0], weights, t1, t2, q)


def render_iso(bg: BlockGrid, atlas: Atlas | None, settings: RenderSettings) -> Image.Image:
    dims = np.asarray(bg.dims, dtype=np.float64)
    ext_w = (dims[0] + dims[2]) * COS30
    ext_h = (dims[0] + dims[2]) * 0.5 + dims[1]
    s = _auto_scale(ext_w, ext_h, settings)
    corners = np.array([[x, y, z] for x in (0, dims[0]) for y in (0, dims[1]) for z in (0, dims[2])])
    proj = _project(corners, float(s))
    lo = np.floor(proj.min(axis=0)).astype(np.int64) - 1
    hi = np.ceil(proj.max(axis=0)).astype(np.int64) + 1
    canvas = _Canvas(max(int(hi[0] - lo[0]), 1), max(int(hi[1] - lo[1]), 1), settings)
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if len(local) == 0:
        return canvas.finish()
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    occ = occupancy(bg)
    colourer = _Colourer(bg, atlas, settings, s)

    depth_all = (local.sum(axis=1)).astype(np.float64)
    order = np.argsort(depth_all, kind="stable")
    stamps = {f: _stamp(f, s) for f in ISO_FACES}
    px_per_voxel = sum(len(st.dy) for st in stamps.values())
    chunk = max(1, _PIXELS_PER_CHUNK // max(px_per_voxel, 1))
    anchor_all = _project(local.astype(np.float64), float(s))
    for start in range(0, len(order), chunk):
        sel = order[start : start + chunk]
        loc = local[sel]
        anchor = anchor_all[sel]
        for face in ISO_FACES:
            exposed = face_visible(occ, loc, pal_idx[sel], FACE_DIRS[face])
            if not exposed.any():
                continue
            l2 = loc[exposed]
            st = stamps[face]
            ao = face_ao(occ.opaque, l2, face, st.t1, st.t2, settings.ao)
            shade = (ao @ st.weights.T) * MC_FACE_SHADE[face]  # (n, k)
            rgb, alpha = colourer.colours(l2, pal_idx[sel[exposed]], face, st.q)
            col = (rgb * shade[:, :, None]).reshape(-1, 3)
            ax = np.floor(anchor[exposed]).astype(np.int64)  # (n,2)
            ys = (ax[:, 1:2] + st.dy[None, :] - lo[1]).reshape(-1)
            xs = (ax[:, 0:1] + st.dx[None, :] - lo[0]).reshape(-1)
            ds = np.repeat(depth_all[sel[exposed]], len(st.dy))
            canvas.paint(ys, xs, ds, col, None if alpha is None else alpha.reshape(-1))
    return canvas.finish()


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
    """Layer `y` (local index) seen from above with each block's real top texture: x to the right,
    z downwards, a grid line per block (heavier every 10) and the layer below at 30 % when `ghost`."""
    settings = settings or RenderSettings()
    dx, dy, dz = (int(d) for d in bg.dims)
    s = max(settings.scale or 0, 0) or int(max(4, min(24, settings.max_px // max(dx, dz, 1))))
    margin = 30
    colourer = _Colourer(bg, atlas, settings, s)
    oy, ox = np.divmod(np.arange(s * s), s)
    q = np.stack([(ox + 0.5) / s, np.ones(s * s), (oy + 0.5) / s], axis=1)  # top face: x right, z down

    def layer_rgba(level: int) -> tuple[F32, F32]:
        """(dz*s, dx*s, 3) colours and (dz*s, dx*s) alpha (0 where the layer is empty)."""
        rgb_big = np.zeros((dz, s, dx, s, 3), dtype=np.float32)
        a_big = np.zeros((dz, s, dx, s), dtype=np.float32)
        cells = np.argwhere(bg.blocks[:, level, :] != 0)  # (n, 2) as (x, z)
        if len(cells):
            local = np.stack([cells[:, 0], np.full(len(cells), level), cells[:, 1]], axis=1).astype(np.int64)
            pidx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
            rgb, alpha = colourer.colours(local, pidx, "up", q)  # (n, s*s, 3)
            a = np.ones(rgb.shape[:2], dtype=np.float32) if alpha is None else alpha
            rgb_big[cells[:, 1], :, cells[:, 0], :] = rgb.reshape(-1, s, s, 3)
            a_big[cells[:, 1], :, cells[:, 0], :] = a.reshape(-1, s, s)
        return rgb_big.reshape(dz * s, dx * s, 3), a_big.reshape(dz * s, dx * s)

    bgc = np.asarray(settings.background[:3], dtype=np.float32) / 255.0
    img = np.zeros((dz * s + margin, dx * s + margin, 3), dtype=np.float32)
    img[:] = bgc
    big = np.zeros((dz * s, dx * s, 3), dtype=np.float32)
    big[:] = bgc
    if ghost and y > 0:
        g, ga = layer_rgba(y - 1)
        ga = (ga * 0.3)[..., None]
        big = big * (1 - ga) + g * ga
    rgb, a = layer_rgba(y)
    big = big * (1 - a[..., None]) + rgb * a[..., None]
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
