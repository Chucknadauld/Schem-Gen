"""glTF / GLB importer via trimesh. Each geometry becomes one material (textured when it has a
base-colour texture and UVs, otherwise solid from the base-colour factor / vertex colours)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial


def _material_for(geom: Any, name: str, warnings: list[str]) -> tuple[Material, bool]:
    """Return (material, has_uvs)."""
    visual = getattr(geom, "visual", None)
    mat = getattr(visual, "material", None)
    uv = getattr(visual, "uv", None)
    has_uv = uv is not None and len(uv) == len(geom.vertices)

    image = None
    factor = None
    if mat is not None:
        image = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        factor = getattr(mat, "baseColorFactor", None)
        if factor is None:
            factor = getattr(mat, "diffuse", None)
    if image is not None and has_uv:
        try:
            arr = np.asarray(image.convert("RGBA"), dtype=np.uint8)
            return TexturedMaterial(image=arr), True
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{name}: could not decode texture ({exc}); using solid colour")
    colour: F32
    if factor is not None:
        f = np.asarray(factor, dtype=np.float64).ravel()[:4]
        if f.max() > 1.0:
            f = f / 255.0
        if f.size == 3:
            f = np.append(f, 1.0)
        colour = f.astype(np.float32)
    elif visual is not None and getattr(visual, "kind", None) == "vertex":
        vc = np.asarray(visual.vertex_colors, dtype=np.float64)[:, :4] / 255.0
        colour = vc.mean(axis=0).astype(np.float32)
    else:
        colour = np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)
    return SolidMaterial(colour), has_uv


def load_gltf(path: str | Path) -> Mesh:
    from ..pose.gltf_rig import match_part, read_gltf_rig
    from ..pose.rig import Rig

    kind = "glb" if Path(path).suffix.lower() == ".vrm" else None  # a VRM file is a GLB
    scene = trimesh.load(str(path), force="scene", process=False, file_type=kind)
    geoms: list[tuple[str, Any, np.ndarray[Any, Any]]] = []
    if isinstance(scene, trimesh.Scene):
        for node_name in scene.graph.nodes_geometry:
            transform, geom_name = scene.graph[node_name]
            geom = scene.geometry[geom_name]
            if not isinstance(geom, trimesh.Trimesh):
                continue
            geoms.append((str(geom_name), geom, np.asarray(transform, dtype=np.float64)))
    else:
        geoms.append(("mesh", scene, np.eye(4)))
    if not geoms:
        raise ValueError(f"{path}: no triangle geometry found")

    warnings: list[str] = []
    try:
        skinned = read_gltf_rig(path)
    except Exception as exc:  # noqa: BLE001 — a model still opens without its skeleton
        skinned = None
        warnings.append(
            f"could not read this model's skeleton ({type(exc).__name__}: {exc}); it cannot be posed"
        )
    unmatched = 0
    all_joints: list[np.ndarray[Any, Any]] = []
    all_weights: list[np.ndarray[Any, Any]] = []
    all_verts: list[F32] = []
    all_tris: list[np.ndarray[Any, Any]] = []
    all_uvs: list[F32] = []
    all_mat: list[np.ndarray[Any, Any]] = []
    names: list[str] = []
    materials: dict[str, Material] = {}
    any_uv = False
    offset = 0
    for i, (gname, geom, transform) in enumerate(geoms):
        name = gname if gname not in materials else f"{gname}_{i}"
        mat, has_uv = _material_for(geom, name, warnings)
        materials[name] = mat
        names.append(name)
        v = np.asarray(geom.vertices, dtype=np.float64)
        part = match_part(skinned[1], v, transform) if skinned is not None else None
        if part is not None:  # skinned: the file's default pose, as a glTF viewer shows it
            v = part.rest.astype(np.float64)
            all_joints.append(part.joints)
            all_weights.append(part.weights)
        else:
            if skinned is not None:
                unmatched += 1
            v = (v @ transform[:3, :3].T) + transform[:3, 3]
            all_joints.append(np.zeros((len(v), 4), dtype=np.int32))
            all_weights.append(np.zeros((len(v), 4), dtype=np.float32))
        f = np.asarray(geom.faces, dtype=np.int64)
        all_verts.append(v.astype(np.float32))
        all_tris.append(f + offset)
        all_mat.append(np.full(len(f), i, dtype=np.int32))
        if has_uv:
            any_uv = True
            uv = np.asarray(geom.visual.uv, dtype=np.float32)
            all_uvs.append(uv[f])
        else:
            all_uvs.append(np.zeros((len(f), 3, 2), dtype=np.float32))
        offset += len(v)

    verts = np.concatenate(all_verts)
    tris = np.concatenate(all_tris).astype(np.int32)
    rig = None
    if skinned is not None:
        weights = np.concatenate(all_weights)
        if weights.any():
            rig = Rig(skinned[0], np.concatenate(all_joints), weights, source="file")
            if unmatched:
                warnings.append(
                    f"{unmatched} part(s) of this model could not be matched to its skeleton; "
                    "they stay where they are when it is posed"
                )
    return Mesh(
        verts=verts,
        tris=tris,
        tri_material=np.concatenate(all_mat),
        material_names=names,
        materials=materials,
        tri_uvs=np.concatenate(all_uvs) if any_uv else None,
        warnings=warnings,
        rig=rig,
    )
