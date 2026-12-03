"""Mesh dataclass and materials (port of v1 `mesh.ts` / `texture.ts` data model)."""

from __future__ import annotations

import colorsys
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from ._types import F32, I32, U8

Interpolation = Literal["nearest", "linear"]
Extension = Literal["clamp", "repeat"]
TransparencyMode = Literal["none", "diffuse_alpha", "constant", "alpha_map"]
Channel = Literal["r", "g", "b", "a"]

MAGENTA = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
AXES = {"x": 0, "y": 1, "z": 2}
AXIS_CHOICES = ("x", "y", "z", "longest")


def resolve_axis(axis: str, dims: Any) -> str:
    """`longest` → whichever of x/y/z the mesh is longest along (ties prefer y, then x); else `axis`."""
    if axis != "longest":
        if axis not in AXES:
            raise ValueError(f"constraint axis must be one of {AXIS_CHOICES}, got {axis!r}")
        return axis
    d = [float(x) for x in dims]
    return max(("y", "x", "z"), key=lambda a: d[AXES[a]])


@dataclass
class Transparency:
    mode: TransparencyMode = "none"
    alpha: float = 1.0
    alpha_image: U8 | None = None  # (H,W,4) uint8
    channel: Channel = "a"


@dataclass
class SolidMaterial:
    colour: F32  # (4,) RGBA in 0..1
    needs_attention: bool = False

    @property
    def kind(self) -> str:
        return "solid"


@dataclass
class TexturedMaterial:
    image: U8  # (H,W,4) uint8
    interpolation: Interpolation = "linear"
    extension: Extension = "clamp"
    transparency: Transparency = field(default_factory=Transparency)

    @property
    def kind(self) -> str:
        return "textured"


Material = SolidMaterial | TexturedMaterial


@dataclass
class Mesh:
    """Triangle mesh with per-triangle material ids and (optional) per-corner UVs and normals.

    UVs and normals are stored *per triangle corner* ((M,3,2) and (M,3,3)) rather than
    through separate index streams as in the OBJ format; this makes every stage a plain
    array operation.
    """

    verts: F32  # (N,3)
    tris: I32  # (M,3)
    tri_material: I32  # (M,) index into material_names
    material_names: list[str]
    materials: dict[str, Material]
    tri_uvs: F32 | None = None  # (M,3,2)
    tri_normals: F32 | None = None  # (M,3,3)
    warnings: list[str] = field(default_factory=list)
    # files the model refers to that are not next to it (an OBJ's .mtl, its textures): without
    # them the colours are guesses, so the studio asks for them
    missing_files: list[str] = field(default_factory=list)
    rig: Any = None  # schemgen.pose.Rig when the model has a skeleton (dropped once posed)
    # after posing: points of the unposed model, so "size" keeps meaning the size it had at rest
    fit_ref: F32 | None = None

    # -- geometry -----------------------------------------------------------------
    @property
    def triangle_count(self) -> int:
        return int(self.tris.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.verts.shape[0])

    def bounds(self) -> tuple[F32, F32]:
        if self.verts.shape[0] == 0:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def dims(self) -> F32:
        lo, hi = self.bounds()
        return hi - lo

    def fit_dims(self) -> F32:
        """The extent that `size` refers to: the unposed model's when it has been posed."""
        if self.fit_ref is None or len(self.fit_ref) == 0:
            return self.dims()
        out: F32 = self.fit_ref.max(axis=0) - self.fit_ref.min(axis=0)
        return out

    def centre(self) -> F32:
        lo, hi = self.bounds()
        return (lo + hi) * np.float32(0.5)

    def tri_verts(self) -> F32:
        """(M,3,3) corner positions."""
        return self.verts[self.tris]

    def face_normals(self) -> F32:
        """(M,3) unit face normals (v1 `Triangle.getNormal`: cross(v0-v1, v0-v2))."""
        tv = self.tri_verts().astype(np.float64)
        n = np.cross(tv[:, 0] - tv[:, 1], tv[:, 0] - tv[:, 2])
        length = np.linalg.norm(n, axis=1, keepdims=True)
        length[length == 0] = 1.0
        return (n / length).astype(np.float32)

    def corner_normals(self) -> F32:
        """(M,3,3) per-corner normals, falling back to the face normal where missing."""
        if self.tri_normals is not None:
            return self.tri_normals
        fn = self.face_normals()
        return np.repeat(fn[:, None, :], 3, axis=1)

    def corner_uvs(self) -> F32:
        if self.tri_uvs is not None:
            return self.tri_uvs
        return np.zeros((self.triangle_count, 3, 2), dtype=np.float32)

    # -- materials ----------------------------------------------------------------
    def material_of(self, tri_index: int) -> Material:
        return self.materials[self.material_names[int(self.tri_material[tri_index])]]

    def with_verts(self, verts: F32, normals: F32 | None = None) -> Mesh:
        """Return a copy with replaced vertices (and optionally normals)."""
        return replace(
            self,
            verts=verts.astype(np.float32),
            tri_normals=normals if normals is not None else self.tri_normals,
        )

    # -- validation ---------------------------------------------------------------
    def validate(self, constraint_axis: str = "y", warn_triangles: int = 1_000_000) -> list[str]:
        """Return warnings; raise ValueError on fatal problems (mirrors v1 `_checkMesh`)."""
        if self.verts.shape[0] == 0:
            raise ValueError("No vertices loaded")
        if self.tris.shape[0] == 0:
            raise ValueError("No triangles loaded")
        if not np.isfinite(self.verts).all():
            raise ValueError("Mesh contains NaN or infinite vertex coordinates")
        warnings: list[str] = []
        dims = self.dims()
        axis = AXES[resolve_axis(constraint_axis, dims)]
        if dims[axis] <= 0:
            raise ValueError(
                f"Mesh is 2-D: zero extent along the constraint axis {constraint_axis!r} "
                f"(dimensions {tuple(float(d) for d in dims)})"
            )
        if self.tris.shape[0] > warn_triangles:
            warnings.append(
                f"Mesh has {self.tris.shape[0]:,} triangles; consider decimating (preprocess: decimate)"
            )
        if self.tri_normals is None:
            warnings.append(
                "Mesh has no vertex normals; face normals will be used where normals are needed (NCRB)"
            )
        return warnings


def pretty_colour(seed: str) -> F32:
    """Deterministic stand-in for v1 `RGBAUtil.randomPretty` (hue from a hash, S=0.65, V=0.85)."""
    h = int.from_bytes(hashlib.sha1(seed.encode()).digest()[:4], "little") / 2**32
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.85)
    return np.array([r, g, b, 1.0], dtype=np.float32)


def repair_materials(mesh: Mesh) -> Mesh:
    """Port of v1 `_checkMaterials`: invent materials for unknown names, drop unused ones and
    pick `repeat` texture extension for materials whose UVs leave [0,1]."""
    used = set(mesh.material_names[i] for i in np.unique(mesh.tri_material))
    materials: dict[str, Material] = {}
    for name in mesh.material_names:
        if name not in used:
            mesh.warnings.append(f"Material {name!r} is not used by any triangle; dropped")
            continue
        mat = mesh.materials.get(name)
        if mat is None:
            mesh.warnings.append(
                f"Material {name!r} referenced by triangles but not defined; using a solid colour"
            )
            mat = SolidMaterial(pretty_colour(name), needs_attention=True)
        materials[name] = mat

    if mesh.tri_uvs is not None:
        uv = mesh.tri_uvs
        oob = ((uv < 0.0) | (uv > 1.0)).any(axis=(1, 2))  # (M,)
        for mi in np.unique(mesh.tri_material[oob]):
            name = mesh.material_names[int(mi)]
            mat = materials.get(name)
            if isinstance(mat, TexturedMaterial):
                mat.extension = "repeat"
    mesh.materials = materials
    return mesh
