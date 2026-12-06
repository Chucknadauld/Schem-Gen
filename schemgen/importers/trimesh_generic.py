"""`.ply` and `.off` via trimesh (3-D scans, photogrammetry, MeshLab / CloudCompare exports),
keeping their colours: a texture when the file names one, else colours per vertex or per face."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .obj import bake_vertex_colours

GREY = np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)
MAX_SOLIDS = 64


def _names_texture(path: Path) -> bool:
    """trimesh invents a 2×2 placeholder texture when a PLY has UVs but no image: only trust a
    texture the header actually names (`comment TextureFile …`)."""
    if path.suffix.lower() != ".ply":
        return False
    with path.open("rb") as f:
        head = f.read(64 * 1024)
    end = head.find(b"end_header")
    return b"texturefile" in (head[:end] if end >= 0 else head).lower()


def colours_to_materials(
    corner: np.ndarray[Any, Any], label: str = "colours"
) -> tuple[list[str], dict[str, Material], np.ndarray[Any, Any], F32 | None]:
    """Per-corner RGBA (n,3,4, 0..1) → materials: a few flat colours become solid materials, else
    everything is baked into one texture. Returns (names, materials, tri_material, uvs or None)."""
    n = len(corner)
    flat = np.allclose(corner[:, 0], corner[:, 1], atol=1 / 255) and np.allclose(
        corner[:, 0], corner[:, 2], atol=1 / 255
    )
    if flat:
        q = np.rint(corner[:, 0] * 255).astype(np.int64)
        keys, inverse = np.unique(q, axis=0, return_inverse=True)
        if len(keys) <= MAX_SOLIDS:
            names: list[str] = []
            mats: dict[str, Material] = {}
            for k in keys:
                name = "#" + "".join(f"{int(c):02X}" for c in k[:3])
                if int(k[3]) != 255:
                    name += f"{int(k[3]):02X}"
                names.append(name)
                mats[name] = SolidMaterial((k / 255.0).astype(np.float32))
            return names, mats, np.asarray(inverse, dtype=np.int32).ravel(), None
    mat, uvs = bake_vertex_colours(corner[..., :3].reshape(-1, 3), np.arange(n * 3).reshape(n, 3))
    return [label], {label: mat}, np.zeros(n, dtype=np.int32), uvs


def load_trimesh_file(path: str | Path) -> Mesh:
    path = Path(path)
    kind = path.suffix.lower().lstrip(".")
    loaded: Any = trimesh.load(str(path), file_type=kind, process=False)
    if isinstance(loaded, trimesh.PointCloud):
        loaded = trimesh.Trimesh(
            vertices=loaded.vertices, faces=np.zeros((0, 3), dtype=np.int64), process=False
        )
    tm: Any = (
        loaded
        if isinstance(loaded, trimesh.Trimesh)
        else trimesh.util.concatenate(
            [g for g in getattr(loaded, "geometry", {}).values() if isinstance(g, trimesh.Trimesh)]
        )
    )
    verts = np.asarray(tm.vertices, dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(getattr(tm, "faces", np.zeros((0, 3))), dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0:
        if len(verts):
            raise ValueError(
                f"{path.name} is a point cloud (points, no surfaces), which can't be filled with "
                "blocks; turn it into a mesh first (MeshLab or CloudCompare: Poisson surface "
                "reconstruction) and save that"
            )
        raise ValueError(f"{path.name}: no triangles in this file")
    warnings: list[str] = []
    visual: Any = getattr(tm, "visual", None)
    vkind = getattr(visual, "kind", None)

    names: list[str] = ["model"]
    materials: dict[str, Material] = {"model": SolidMaterial(GREY.copy())}
    tri_mat = np.zeros(len(faces), dtype=np.int32)
    uvs: F32 | None = None

    if vkind == "texture" and _names_texture(path):
        image = getattr(getattr(visual, "material", None), "image", None)
        uv = getattr(visual, "uv", None)
        if image is not None and uv is not None and len(uv) == len(verts):
            names = ["texture"]
            materials = {"texture": TexturedMaterial(image=np.asarray(image.convert("RGBA"), dtype=np.uint8))}
            uvs = np.asarray(uv, dtype=np.float32)[faces]
    elif vkind == "vertex":
        vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :4] / 255.0
        names, materials, tri_mat, uvs = colours_to_materials(vc[faces])
    elif vkind == "face":
        fc = np.asarray(visual.face_colors, dtype=np.float32)[:, :4] / 255.0
        names, materials, tri_mat, uvs = colours_to_materials(np.repeat(fc[:, None, :], 3, axis=1))
    if names == ["model"]:
        warnings.append(
            f"{path.name} has no colours; it is one plain colour (paint it with the colour tools)"
        )

    normals = None
    try:
        vn = np.asarray(tm.vertex_normals, dtype=np.float32)
        if len(vn) == len(verts):
            normals = vn[faces]
    except Exception:  # noqa: BLE001 — normals are a nicety; face normals stand in
        normals = None
    return Mesh(
        verts=verts,
        tris=faces.astype(np.int32),
        tri_material=tri_mat,
        material_names=names,
        materials=materials,
        tri_uvs=uvs,
        tri_normals=normals,
        warnings=warnings,
    )
