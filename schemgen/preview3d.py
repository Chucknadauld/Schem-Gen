"""Minecraft-accurate 3D preview data for the studio and the viewer page.

The page should show what the game will show, not a flattering version of it, so this sends
one record per *visible* block face and the page draws it the way Minecraft's renderer does:

- the block's real 16×16 face texture from the atlas sheet, nearest-neighbour magnified;
- Minecraft's fixed per-direction face brightness (`MC_FACE_SHADE`: up 1.0, down 0.5,
  north/south 0.8, east/west 0.6) — the game multiplies the sRGB texel by it, and so do we;
- smooth-lighting ambient occlusion: each face corner is darkened by 0.2 per opaque block
  among its two edge neighbours and the corner neighbour (corner counted when both edges
  are present), i.e. the vanilla average of four light samples with 0.2 for an occluder;
  the quad is split along the diagonal that avoids AO anisotropy, as vanilla does;
- face culling like the game: a face is hidden by an opaque neighbour, or by a neighbour of the
  same transparent block (glass next to glass); translucent textures go into a second pass;
- pillar blocks (logs, hay, froglights…) use their axis: `*_horizontal` atlas entries are
  `axis=z`, `axis=x` swaps the end faces to east/west, and side grain is rotated accordingly.

`face_payload()` builds the arrays (base64); `app/static/view3d.js` is the page code that turns
them into three.js meshes (the studios load it as a file, `viewer.html` embeds it). Textures,
pillar axes, culling and AO come from `render`, so the PNG previews and the 3D view always agree.
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

from ._types import I64, AnyArray
from .atlas import FACE_NAMES, Atlas
from .blockgrid import BlockGrid
from .render import (
    FACE_DIRS,
    FACE_FRAME,
    corner_ao,
    face_colour_table,
    face_visible,
    occupancy,
    palette_face_textures,
    texture_stack,
)

# corners in the order sent to the page: TL, TR, BR, BL as (a along u, b along v)
_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
_TRANSLUCENT_CACHE: dict[str, frozenset[str]] = {}


def _translucent_textures(atlas: Atlas) -> frozenset[str]:
    """Textures with partial alpha (stained glass, ice, slime…) — drawn in the blended pass.
    Fully on/off alpha (glass, leaves) stays in the opaque pass as cut-out."""
    key = f"{atlas.name}:{atlas.sheet_path}"
    if key not in _TRANSLUCENT_CACHE:
        st = texture_stack(atlas)
        out: set[str] = set()
        if st is not None:
            stack, idx_of = st
            a = stack[..., 3]
            soft = ((a > 0.02) & (a < 0.98)).mean(axis=(1, 2)) > 0.05
            out = {n for n, i in idx_of.items() if soft[i]}
        _TRANSLUCENT_CACHE[key] = frozenset(out)
    return _TRANSLUCENT_CACHE[key]


def face_payload(bg: BlockGrid, atlas: Atlas | None) -> dict[str, Any]:
    """Visible faces of `bg` as base64 arrays for the page's `buildMeshes` (see module docstring).

    Arrays (F faces, little-endian): `pos` u16×3 local block coords, `dir` u8 (FACE_NAMES index),
    `ao` u8 (four 2-bit occluder counts, corner k in bits 2k..2k+1), `rot` u8 quarter turns,
    `tile` u8×2 (column, row on the sheet; 255 = no texture), `rgb` u8×3 atlas face colour,
    `trans` u8 (1 = blended pass). Faces are sorted by y so a prefix is "everything below a layer".
    """
    dims = [int(d) for d in bg.dims]
    keys = ("pos", "dir", "ao", "rot", "tile", "rgb", "trans")
    empty = {"count": 0, "dims": dims, "atlasSize": atlas.atlas_size if atlas else 1}
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if not len(local):
        return empty | {k: "" for k in keys}
    pal_n = len(bg.palette)
    pidx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]].astype(np.int64)
    occ = occupancy(bg)

    if atlas is not None:
        tex_names, rots = palette_face_textures(bg, atlas)
        trans_tex = _translucent_textures(atlas)
    else:
        tex_names, rots = [None] * pal_n, [[0] * 6 for _ in range(pal_n)]
        trans_tex = frozenset()
    tile = np.full((pal_n, 6, 2), 255, dtype=np.uint8)
    tile_trans = np.zeros((pal_n, 6), dtype=np.uint8)
    for i, t in enumerate(tex_names):
        if t is None or atlas is None:
            continue
        for k, name in enumerate(t):
            if name in atlas.textures:
                tile[i, k] = atlas.texture_tile(name)
                tile_trans[i, k] = name in trans_tex
    rot_t = np.asarray(rots, dtype=np.uint8)
    colours = (np.clip(face_colour_table(bg, atlas), 0, 1) * 255 + 0.5).astype(np.uint8)  # (P,6,3)

    parts: dict[str, list[AnyArray]] = {k: [] for k in keys}
    for k, face in enumerate(FACE_NAMES):
        n = FACE_DIRS[face]
        sel = face_visible(occ, local, pidx, n)
        if not sel.any():
            continue
        loc: I64 = local[sel]
        pi = pidx[sel]
        _, u, v = FACE_FRAME[face]
        uu, vv = np.asarray(u), np.asarray(v)
        ao = np.zeros(len(loc), dtype=np.uint8)
        for c, (a, b) in enumerate(_CORNERS):
            f = corner_ao(occ.opaque, loc, n, uu, vv, 1 if a else -1, 1 if b else -1)
            cnt = np.rint((1.0 - f) / 0.2).astype(np.uint8)
            ao |= cnt << (2 * c)
        parts["pos"].append(loc.astype("<u2"))
        parts["dir"].append(np.full(len(loc), k, dtype=np.uint8))
        parts["ao"].append(ao)
        parts["rot"].append(rot_t[pi, k])
        parts["tile"].append(tile[pi, k])
        parts["rgb"].append(colours[pi, k])
        parts["trans"].append(tile_trans[pi, k])
    if not parts["pos"]:
        return empty | {k: "" for k in keys}
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(arrays["pos"][:, 1], kind="stable")
    out: dict[str, Any] = dict(empty, count=int(len(order)))
    for key, arr in arrays.items():
        out[key] = base64.b64encode(np.ascontiguousarray(arr[order]).tobytes()).decode()
    return out
