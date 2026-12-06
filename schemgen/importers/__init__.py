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
    """Load a model (any of `archive.SHAPE_EXTS`, or a picture as a pixel-art plane, or a .zip /
    .rar / … holding one) into a `Mesh`, repair materials and apply config-level material
    overrides. (`.vox` comes in as its voxels' faces; `convert` reads it as voxels directly.)"""
    path = Path(path)
    ext = path.suffix.lower()
    from .archive import IMAGE_EXTS, is_archive
    from .blender import BLENDER_EXTS

    if is_archive(path):
        return _load_from_archive(path, material_overrides, image_axis)
    if ext == ".obj":
        from .obj import load_obj

        mesh = load_obj(path)
    elif ext == ".3mf":
        from .threemf import load_3mf

        mesh = load_3mf(path)
    elif ext in (".ply", ".off"):
        from .trimesh_generic import load_trimesh_file

        mesh = load_trimesh_file(path)
    elif ext == ".dae":
        from .dae import load_dae

        mesh = load_dae(path)
    elif ext == ".3ds":
        from .max3ds import load_3ds

        mesh = load_3ds(path)
    elif ext == ".pmx":
        from .mmd import load_pmx

        mesh = load_pmx(path)
    elif ext == ".pmd":
        from .mmd import load_pmd

        mesh = load_pmd(path)
    elif ext == ".amf":
        from .amf import load_amf

        mesh = load_amf(path)
    elif ext == ".vox":
        from .vox import load_vox_mesh

        mesh = load_vox_mesh(path)
    elif ext == ".stl":
        from .stl import load_stl

        mesh = load_stl(path)
    elif ext == ".fbx":
        from .fbx import load_fbx

        mesh = load_fbx(path)
    elif ext in (".glb", ".gltf", ".vrm"):
        from .gltf import load_gltf

        mesh = load_gltf(path)
    elif ext in BLENDER_EXTS:
        from .blender import load_with_blender

        mesh = load_with_blender(path)
    elif ext in IMAGE_EXTS:
        from .image import load_image_plane

        mesh = load_image_plane(path, axis=image_axis)
    else:
        raise ValueError(f"Unsupported model format {ext!r} ({path})")
    mesh = repair_materials(mesh)
    if material_overrides:
        mesh = apply_material_overrides(mesh, material_overrides, base_dir=path.parent)
    return mesh


def _load_from_archive(path: Path, material_overrides: dict[str, Any] | None, image_axis: str) -> Mesh:
    """A model inside a .zip (or .rar, .7z, …): unpacked to a temporary folder just for loading."""
    import shutil
    import tempfile

    from .archive import pick_model, unpack_archives

    with tempfile.TemporaryDirectory(prefix="schemgen-") as tmp:
        work = Path(tmp) / "in"
        work.mkdir()
        shutil.copyfile(path, work / path.name)
        problems = unpack_archives(work)
        model = pick_model(work, problems)
        mesh = load_mesh(model, None, image_axis)
    mesh.warnings.insert(0, f"opened {model.relative_to(work).as_posix()} from {path.name}")
    if material_overrides:
        mesh = apply_material_overrides(mesh, material_overrides, base_dir=path.parent)
    return mesh


__all__ = ["load_mesh"]
