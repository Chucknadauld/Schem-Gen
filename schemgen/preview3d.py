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

`face_payload()` builds the arrays (base64) and `MESH_JS` is the shared page code that turns
them into three.js meshes.
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

from ._types import I64, AnyArray, BoolArray
from .atlas import FACE_NAMES, Atlas
from .blockgrid import BlockGrid
from .constants import TRANSPARENT_BLOCKS
from .exporters.blockstate import parse_block_state
from .render import corner_ao, face_colour_table

# Vanilla block-face brightness (net.minecraft.client.renderer: getShade for each Direction).
MC_FACE_SHADE = {"up": 1.0, "down": 0.5, "north": 0.8, "south": 0.8, "east": 0.6, "west": 0.6}

# Face geometry, viewed from outside the block: `o` = texture top-left corner, `u` = texture
# right, `v` = texture down (unit vectors). Side faces are upright; `up` has its texture top to
# the north, `down` to the south (as in vanilla's default UVs).
_FACE_FRAME: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    "up": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "down": ((0, 0, 1), (1, 0, 0), (0, 0, -1)),
    "north": ((1, 1, 0), (-1, 0, 0), (0, -1, 0)),
    "east": ((1, 1, 1), (0, 0, -1), (0, -1, 0)),
    "south": ((0, 1, 1), (1, 0, 0), (0, -1, 0)),
    "west": ((0, 1, 0), (0, 0, 1), (0, -1, 0)),
}
_NORMALS = {
    "up": (0, 1, 0), "down": (0, -1, 0), "north": (0, 0, -1),
    "east": (1, 0, 0), "south": (0, 0, 1), "west": (-1, 0, 0),
}  # fmt: skip
# corners in the order sent to the page: TL, TR, BR, BL as (a along u, b along v)
_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
# texture quarter-turns per face for pillar blocks lying along an axis (grain follows the axis)
_AXIS_ROT = {
    "z": {"east": 1, "west": 1},
    "x": {"north": 1, "south": 1, "up": 1, "down": 1},
}


def _base_name(name: str) -> str:
    return parse_block_state(name)[0]


def _palette_faces(bg: BlockGrid, atlas: Atlas) -> tuple[list[list[str] | None], list[list[int]]]:
    """Per palette entry: six texture names (FACE_NAMES order) and six quarter-turn counts."""
    faces: list[list[str] | None] = []
    rots: list[list[int]] = []
    for i, name in enumerate(bg.palette):
        if i == 0:
            faces.append(None)
            rots.append([0] * 6)
            continue
        base, props = parse_block_state(name)
        axis = props.get("axis")
        tex: list[str] | None = None
        rot = [0] * 6
        if axis in ("x", "z") and (base + "_horizontal") in atlas.index:
            t = list(atlas.face_textures[atlas.index[base + "_horizontal"]])  # ends north/south (axis=z)
            if axis == "x":  # model turned y=90: north→east, east→south, south→west, west→north
                n, e, s, w = (FACE_NAMES.index(f) for f in ("north", "east", "south", "west"))
                t[e], t[s], t[w], t[n] = t[n], t[e], t[s], t[w]
            tex = t
            rot = [_AXIS_ROT[axis].get(f, 0) for f in FACE_NAMES]
        else:
            ai = atlas.index.get(name)
            if ai is None:
                ai = atlas.index.get(base)
            if ai is not None:
                tex = list(atlas.face_textures[ai])
        faces.append(tex)
        rots.append(rot)
    return faces, rots


_TRANSLUCENT_CACHE: dict[str, frozenset[str]] = {}


def _translucent_textures(atlas: Atlas) -> frozenset[str]:
    """Textures with partial alpha (stained glass, ice, slime…) — drawn in the blended pass.
    Fully on/off alpha (glass, leaves) stays in the opaque pass as cut-out."""
    key = f"{atlas.name}:{atlas.sheet_path}"
    if key not in _TRANSLUCENT_CACHE:
        _TRANSLUCENT_CACHE[key] = _scan_translucent(atlas)
    return _TRANSLUCENT_CACHE[key]


def _scan_translucent(atlas: Atlas) -> frozenset[str]:
    out: set[str] = set()
    try:
        sheet = np.asarray(atlas.sheet())
    except FileNotFoundError:
        return frozenset()
    for name in atlas.textures:
        col, row = atlas.texture_tile(name)
        x0, y0 = (3 * col + 1) * 16, (3 * row + 1) * 16
        a = sheet[y0 : y0 + 16, x0 : x0 + 16, 3]
        if ((a > 5) & (a < 250)).mean() > 0.05:
            out.add(name)
    return frozenset(out)


def face_payload(bg: BlockGrid, atlas: Atlas | None) -> dict[str, Any]:
    """Visible faces of `bg` as base64 arrays for `MESH_JS` (see module docstring).

    Arrays (F faces, little-endian): `pos` u16×3 local block coords, `dir` u8 (FACE_NAMES index),
    `ao` u8 (four 2-bit occluder counts, corner k in bits 2k..2k+1), `rot` u8 quarter turns,
    `tile` u8×2 (column, row on the sheet; 255 = no texture), `rgb` u8×3 atlas face colour,
    `trans` u8 (1 = blended pass). Faces are sorted by y so a prefix is "everything below a layer".
    """
    dims = [int(d) for d in bg.dims]
    empty = {"count": 0, "dims": dims, "atlasSize": atlas.atlas_size if atlas else 1}
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if not len(local):
        return empty | {k: "" for k in ("pos", "dir", "ao", "rot", "tile", "rgb", "trans")}
    pal_n = len(bg.palette)
    base_names = [_base_name(n) for n in bg.palette]
    transparent = np.array([i > 0 and b in TRANSPARENT_BLOCKS for i, b in enumerate(base_names)])
    pidx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]].astype(np.int64)

    pad = np.zeros(tuple(d + 2 for d in dims), dtype=np.int32)  # palette index, 0 = air/outside
    pad[1:-1, 1:-1, 1:-1] = bg.blocks
    opaque: BoolArray = (pad != 0) & ~transparent[pad]

    if atlas is not None:
        tex_names, rots = _palette_faces(bg, atlas)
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

    parts: dict[str, list[AnyArray]] = {k: [] for k in ("pos", "dir", "ao", "rot", "tile", "rgb", "trans")}
    for k, face in enumerate(FACE_NAMES):
        n = np.asarray(_NORMALS[face])
        nb = local + 1 + n
        nb_idx = pad[nb[:, 0], nb[:, 1], nb[:, 2]]
        hidden = opaque[nb[:, 0], nb[:, 1], nb[:, 2]] | (transparent[pidx] & (nb_idx == pidx))
        sel = ~hidden
        if not sel.any():
            continue
        loc: I64 = local[sel]
        pi = pidx[sel]
        _, u, v = _FACE_FRAME[face]
        uu, vv = np.asarray(u), np.asarray(v)
        ao = np.zeros(len(loc), dtype=np.uint8)
        for c, (a, b) in enumerate(_CORNERS):
            f = corner_ao(opaque, loc, n, uu, vv, 1 if a else -1, 1 if b else -1)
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
        return empty | {k: "" for k in parts}
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(arrays["pos"][:, 1], kind="stable")
    out: dict[str, Any] = dict(empty, count=int(len(order)))
    for key, arr in arrays.items():
        out[key] = base64.b64encode(np.ascontiguousarray(arr[order]).tobytes()).decode()
    return out


# Shared page code: needs `THREE` in scope. buildMeshes(d, sheetTexture) → {opaque, blended,
# layerCounts(y) → [opaqueFaces, blendedFaces]}; setTextured(bool) toggles texture vs flat colour.
MESH_JS = r"""
const MC_SHADE = [1.0, 0.5, 0.8, 0.6, 0.8, 0.6];            // up, down, north, east, south, west
const FACE_FRAME = [                                         // [origin, u (texture right), v (texture down)]
  [[0,1,0],[1,0,0],[0,0,1]], [[0,0,1],[1,0,0],[0,0,-1]], [[1,1,0],[-1,0,0],[0,-1,0]],
  [[1,1,1],[0,0,-1],[0,-1,0]], [[0,1,1],[1,0,0],[0,-1,0]], [[0,1,0],[0,0,1],[0,-1,0]]];
const CORNERS = [[0,0],[1,0],[1,1],[0,1]];                   // TL, TR, BR, BL
const mcVert = `attribute float shade; attribute vec3 flatCol; varying vec2 vUv; varying float vShade; varying vec3 vFlat;
void main(){ vUv = uv; vShade = shade; vFlat = flatCol; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const mcFrag = `uniform sampler2D map; uniform float textured; uniform float cutout; varying vec2 vUv; varying float vShade; varying vec3 vFlat;
void main(){ vec4 t = textured > 0.5 ? texture2D(map, vUv) : vec4(vFlat, 1.0);
  if (t.a < cutout) discard;
  gl_FragColor = vec4(t.rgb * vShade, t.a); }`;   // sRGB texel × shade, written as-is: what the game does
function mcMaterial(tex, blended){
  return new THREE.ShaderMaterial({ vertexShader: mcVert, fragmentShader: mcFrag, transparent: blended,
    depthWrite: !blended, uniforms: { map: {value: tex}, textured: {value: 1}, cutout: {value: blended ? 0.004 : 0.5} } });
}
function loadSheet(url){
  const tex = new THREE.TextureLoader().load(url);
  tex.flipY = false; tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.NearestMipmapLinearFilter;
  tex.generateMipmaps = true; tex.colorSpace = THREE.NoColorSpace;
  return tex;
}
function buildMeshes(d, tex){
  const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const n = d.count, A = d.atlasSize * 3;
  const pos = new Uint16Array(b64(d.pos).buffer), dir = b64(d.dir), ao = b64(d.ao), rot = b64(d.rot);
  const tile = b64(d.tile), rgb = b64(d.rgb), trans = b64(d.trans);
  const groups = [[], []];
  for (let i = 0; i < n; i++) groups[trans[i] ? 1 : 0].push(i);
  const meshes = groups.map((ids, g) => {
    const m = ids.length, P = new Float32Array(m*12), U = new Float32Array(m*8), S = new Float32Array(m*4), C = new Float32Array(m*12);
    const I = new Uint32Array(m*6), ys = new Int32Array(m);
    for (let j = 0; j < m; j++) {
      const i = ids[j], f = dir[i], [o, u, v] = FACE_FRAME[f], x = pos[3*i], y = pos[3*i+1], z = pos[3*i+2];
      ys[j] = y;
      const notex = tile[2*i] === 255, u0 = (3*tile[2*i]+1)/A, v0 = (3*tile[2*i+1]+1)/A, w = 1/A, r = rot[i] & 3;
      const occ = [];
      for (let c = 0; c < 4; c++) {
        const [a, b] = CORNERS[c], k = 4*j + c;
        P[3*k] = x + o[0] + a*u[0] + b*v[0]; P[3*k+1] = y + o[1] + a*u[1] + b*v[1]; P[3*k+2] = z + o[2] + a*u[2] + b*v[2];
        const [ta, tb] = CORNERS[(c + r) % 4];                 // rotate the texture by quarter turns
        U[2*k] = notex ? 0 : u0 + ta*w; U[2*k+1] = notex ? 0 : v0 + tb*w;
        const cnt = (ao[i] >> (2*c)) & 3; occ.push(cnt);
        S[k] = MC_SHADE[f] * (1 - 0.2*cnt);
        C[3*k] = rgb[3*i]/255; C[3*k+1] = rgb[3*i+1]/255; C[3*k+2] = rgb[3*i+2]/255;
      }
      const q = 4*j;   // split along the diagonal with less AO difference (vanilla's anisotropy fix)
      const tri = (occ[0] + occ[2] > occ[1] + occ[3]) ? [q+1,q+2,q+3, q+1,q+3,q] : [q,q+1,q+2, q,q+2,q+3];
      // corners run TL,TR,BR,BL seen from outside = clockwise; reverse for three.js front faces
      I.set([tri[0],tri[2],tri[1], tri[3],tri[5],tri[4]], 6*j);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(P, 3)); geo.setAttribute('uv', new THREE.BufferAttribute(U, 2));
    geo.setAttribute('shade', new THREE.BufferAttribute(S, 1)); geo.setAttribute('flatCol', new THREE.BufferAttribute(C, 3));
    geo.setIndex(new THREE.BufferAttribute(I, 1)); geo.computeBoundingSphere();
    const mesh = new THREE.Mesh(geo, mcMaterial(tex, g === 1)); mesh.renderOrder = g; mesh.ys = ys;
    return mesh;
  });
  const below = (ys, y) => { let lo = 0, hi = ys.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (ys[mid] < y) lo = mid + 1; else hi = mid; } return lo; };
  return { opaque: meshes[0], blended: meshes[1],
    setLayer(y){ for (const m of meshes) m.geometry.setDrawRange(0, 6 * below(m.ys, y)); },
    setTextured(on){ for (const m of meshes) m.material.uniforms.textured.value = on ? 1 : 0; },
    dispose(){ for (const m of meshes) { m.geometry.dispose(); m.material.dispose(); } } };
}
const MC_SKY = 0x78a7ff;
THREE.ColorManagement.enabled = false;   // colours are the game's sRGB values, used as-is
"""
