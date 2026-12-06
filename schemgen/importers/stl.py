"""STL importer (binary + ASCII via trimesh). Plain STL carries no colour → one solid material;
binary STLs that use the unofficial colour-per-triangle extension (VisCAM / SolidView, or
Materialise Magics with `COLOR=` in the header) keep their colours."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from ..mesh import Mesh, SolidMaterial

STL_MATERIAL = "stl"
STL_COLOUR = np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)


def stl_face_colours(path: Path, n_faces: int) -> np.ndarray[Any, Any] | None:
    """(n,4) RGBA 0..1 per triangle from a binary STL's 2-byte attributes, or None if it has none.
    Magics: bit 15 clear = this face's colour, bits R 0-4, G 5-9, B 10-14 (else the header's
    `COLOR=` default). VisCAM / SolidView: bit 15 set = valid, bits B 0-4, G 5-9, R 10-14."""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            header = f.read(84)
            if len(header) < 84:
                return None
            n = int.from_bytes(header[80:84], "little")
            if n != n_faces or size != 84 + 50 * n or n == 0:
                return None
            rec = np.fromfile(f, dtype=np.dtype([("skip", "V48"), ("attr", "<u2")]), count=n)
    except OSError:
        return None
    attr = rec["attr"].astype(np.int64)
    if not attr.any():
        return None
    five = np.array([attr & 31, (attr >> 5) & 31, (attr >> 10) & 31], dtype=np.float64).T / 31.0
    rgba = np.ones((n, 4), dtype=np.float64)
    at = header.find(b"COLOR=")
    if at >= 0 and at + 10 <= 80:  # Materialise Magics
        default = np.frombuffer(header[at + 6 : at + 10], dtype=np.uint8).astype(np.float64) / 255.0
        valid = (attr & 0x8000) == 0
        rgba[:] = default
        rgba[valid, :3] = five[valid]
        return rgba.astype(np.float32)
    valid = (attr & 0x8000) != 0  # VisCAM / SolidView
    if valid.mean() < 0.5:  # stray bytes some exporters leave, not colours
        return None
    rgba[:, :3] = STL_COLOUR[:3]
    rgba[valid, :3] = five[valid][:, ::-1]
    return rgba.astype(np.float32)


def load_stl(path: str | Path) -> Mesh:
    tm: Any = trimesh.load(str(path), file_type="stl", force="mesh", process=False)
    verts = np.asarray(tm.vertices, dtype=np.float32)
    tris = np.asarray(tm.faces, dtype=np.int32)
    if verts.shape[0] == 0:
        raise ValueError(f"{path}: no vertices loaded")
    if tris.shape[0] == 0:
        raise ValueError(f"{path}: no triangles loaded")
    normals = None
    fn = getattr(tm, "face_normals", None)
    if fn is not None and len(fn) == len(tris):
        normals = np.repeat(np.asarray(fn, dtype=np.float32)[:, None, :], 3, axis=1)
    colours = stl_face_colours(Path(path), len(tris))
    if colours is not None:
        from .trimesh_generic import colours_to_materials

        names, mats, tri_mat, uvs = colours_to_materials(np.repeat(colours[:, None, :], 3, axis=1))
        return Mesh(verts=verts, tris=tris, tri_material=tri_mat, material_names=names,
                    materials=mats, tri_uvs=uvs, tri_normals=normals)  # fmt: skip
    return Mesh(
        verts=verts,
        tris=tris,
        tri_material=np.zeros(len(tris), dtype=np.int32),
        material_names=[STL_MATERIAL],
        materials={STL_MATERIAL: SolidMaterial(STL_COLOUR.copy())},
        tri_normals=normals,
    )
