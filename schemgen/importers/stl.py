"""STL importer (binary + ASCII via trimesh). STL carries no colour → one solid material."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from ..mesh import Mesh, SolidMaterial

STL_MATERIAL = "stl"
STL_COLOUR = np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)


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
    return Mesh(
        verts=verts,
        tris=tris,
        tri_material=np.zeros(len(tris), dtype=np.int32),
        material_names=[STL_MATERIAL],
        materials={STL_MATERIAL: SolidMaterial(STL_COLOUR.copy())},
        tri_normals=normals,
    )
