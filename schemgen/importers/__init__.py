"""Mesh importers: dispatch on file extension."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..mesh import Mesh, repair_materials
from .materials import apply_material_overrides


def load_mesh(
    path: str | Path,
    material_overrides: dict[str, Any] | None = None,
    image_axis: str = "vertical",
) -> Mesh:
    """Load `.obj`/`.stl`/`.glb`/`.gltf`/`.vrm`/`.png`/`.jpg` into a `Mesh`, repair materials and
    apply config-level material overrides."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".obj":
        from .obj import load_obj

        mesh = load_obj(path)
    elif ext == ".stl":
        from .stl import load_stl

        mesh = load_stl(path)
    elif ext in (".glb", ".gltf", ".vrm"):
        from .gltf import load_gltf

        mesh = load_gltf(path)
    elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"):
        from .image import load_image_plane

        mesh = load_image_plane(path, axis=image_axis)
    else:
        raise ValueError(f"Unsupported model format {ext!r} ({path})")
    mesh = repair_materials(mesh)
    if material_overrides:
        mesh = apply_material_overrides(mesh, material_overrides, base_dir=path.parent)
    return mesh


__all__ = ["load_mesh"]
