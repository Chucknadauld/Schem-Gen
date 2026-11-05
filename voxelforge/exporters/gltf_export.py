"""glTF / GLB export of a block grid (textured from the atlas sheet) or of the voxel colours.

`mode="blocks"`: one quad per exposed block face, UV-mapped to the block's face texture on the
atlas sheet (texcoord `(3·col + 1) / (3·atlasSize)` … `+ 1/(3·atlasSize)` as v1's renderer), a
single PBR material with the sheet as base colour. Faces are not greedy-merged across blocks:
a merged quad would need repeating UVs, which an atlas cannot provide.
`mode="voxels"`: the same geometry with per-vertex colours from the voxel colours (or the
block's atlas colour when voxel colours are absent). Both via trimesh.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .._types import F32, F64, I64, AnyArray, BoolArray
from ..atlas import FACE_NAMES, Atlas
from ..blockgrid import BlockGrid
from ..render import face_colour_table
from .blockstate import parse_block_state

# face → (normal, 4 corner offsets in CCW order seen from outside)
_FACE_QUADS: dict[str, tuple[tuple[int, int, int], list[tuple[int, int, int]]]] = {
    "up": ((0, 1, 0), [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)]),
    "down": ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    "north": ((0, 0, -1), [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)]),
    "south": ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    "east": ((1, 0, 0), [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)]),
    "west": ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
}
_QUAD_UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


def _exposed(bg: BlockGrid, local: I64, normal: tuple[int, int, int]) -> AnyArray:
    occ = np.zeros(tuple(int(d) + 2 for d in bg.dims), dtype=bool)
    occ[1:-1, 1:-1, 1:-1] = bg.blocks != 0
    nb = local + 1 + np.asarray(normal)
    out: BoolArray = ~occ[nb[:, 0], nb[:, 1], nb[:, 2]]
    return out


def _texture_uv_box(atlas: Atlas, texture_name: str) -> tuple[float, float, float, float]:
    col, row = atlas.texture_tile(texture_name)
    n = 3 * atlas.atlas_size
    u0, v0 = (3 * col + 1) / n, (3 * row + 1) / n
    return u0, v0, u0 + 1 / n, v0 + 1 / n


def build_mesh(bg: BlockGrid, atlas: Atlas | None, mode: str = "blocks") -> trimesh.Trimesh:
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    origin = bg.origin.astype(np.float64)
    verts: list[F64] = []
    faces: list[I64] = []
    uvs: list[F64] = []
    colours: list[F32] = []
    n_vert = 0
    vcols = bg.colour_at_positions() if mode == "voxels" else None
    table = face_colour_table(bg, atlas)
    # per-palette-entry texture uv boxes
    boxes: dict[int, dict[str, tuple[float, float, float, float]]] = {}
    if atlas is not None and mode == "blocks":
        for i, name in enumerate(bg.palette):
            if i == 0:
                continue
            ai = atlas.index.get(name) or atlas.index.get(parse_block_state(name)[0])
            if ai is None:
                continue
            boxes[i] = {
                f: _texture_uv_box(atlas, atlas.face_textures[ai][k]) for k, f in enumerate(FACE_NAMES)
            }
    for face, (normal, corners) in _FACE_QUADS.items():
        sel = _exposed(bg, local, normal)
        if not sel.any():
            continue
        pos = local[sel].astype(np.float64) + origin
        n = len(pos)
        c = np.asarray(corners, dtype=np.float64)  # (4,3)
        quad = pos[:, None, :] + c[None, :, :]  # (n,4,3)
        verts.append(quad.reshape(-1, 3))
        base = n_vert + 4 * np.arange(n)[:, None]
        faces.append(np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], axis=0))
        n_vert += 4 * n
        pidx = pal_idx[sel]
        if mode == "blocks":
            uv = np.zeros((n, 4, 2), dtype=np.float64)
            for i in np.unique(pidx):
                box = boxes.get(int(i))
                m = pidx == i
                if box is None:
                    continue
                u0, v0, u1, v1 = box[face]
                # image rows go down; trimesh UV origin is bottom-left
                q = _QUAD_UV.copy()
                uv[m, :, 0] = u0 + q[:, 0] * (u1 - u0)
                uv[m, :, 1] = 1.0 - (v0 + (1 - q[:, 1]) * (v1 - v0))
            uvs.append(uv.reshape(-1, 2))
        else:
            if vcols is not None:
                col = np.clip(vcols[sel][:, :3], 0, 1)
            else:
                col = table[pidx, FACE_NAMES.index(face)]
            colours.append(np.repeat(col, 4, axis=0).astype(np.float32))
    if not verts:
        return trimesh.Trimesh()
    v = np.concatenate(verts)
    f = np.concatenate(faces)
    if mode == "blocks":
        if atlas is None or atlas.sheet_path is None:
            raise ValueError("glTF block export needs an atlas with a texture sheet")
        material = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
            baseColorTexture=atlas.sheet(), metallicFactor=0.0, roughnessFactor=1.0, name="atlas"
        )
        visual = trimesh.visual.TextureVisuals(  # type: ignore[no-untyped-call]
            uv=np.concatenate(uvs), material=material
        )
        return trimesh.Trimesh(vertices=v, faces=f, visual=visual, process=False)
    rgba = np.concatenate([np.concatenate(colours), np.ones((n_vert, 1), np.float32)], axis=1)
    return trimesh.Trimesh(vertices=v, faces=f, vertex_colors=(rgba * 255).astype(np.uint8), process=False)


def export_gltf(
    bg: BlockGrid, path: str | Path, atlas: Atlas | None = None, mode: str = "blocks", **_: Any
) -> bytes:
    if mode not in ("blocks", "voxels"):
        raise ValueError("gltf mode must be 'blocks' or 'voxels'")
    mesh = build_mesh(bg, atlas, mode)
    p = Path(path)
    file_type = "glb" if p.suffix.lower() == ".glb" else "gltf"
    data: Any = mesh.export(file_type=file_type)
    if isinstance(data, dict):  # .gltf returns {name: bytes}
        for name, content in data.items():
            (p.parent / name if name != "model.gltf" else p).write_bytes(content)
        return bytes(data.get("model.gltf", b""))
    raw = data.encode() if isinstance(data, str) else bytes(data)
    p.write_bytes(raw)
    return raw
