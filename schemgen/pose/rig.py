"""Skeleton, skin weights and the skinning itself.

A pose is one rotation per joint, measured from the model's rest shape and expressed in the
model's own axes (not in per-bone local axes), so it means the same thing for a skeleton read
from a file and for one placed by hand:

    world[j]    = world[parent] @ local[j]                    (a root: world = local)
    position[j] = position[parent] + world[parent] @ (rest[j] - rest[parent])
    vertex      = Σ w · (world[j] @ (v - rest[j]) + position[j])     (+ the unweighted rest of v)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._types import F32, F64, I32
from ..mesh import Mesh
from .rotations import quat_to_mat


@dataclass
class Skeleton:
    names: list[str]
    parents: list[int]  # -1 for a root; a parent always comes before its children
    positions: F64  # (J,3) rest joint positions, in the model's coordinates as imported
    roles: dict[str, int] = field(default_factory=dict)  # humanoid role → joint index

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        if not (len(self.names) == len(self.parents) == len(self.positions)):
            raise ValueError("skeleton: names, parents and positions differ in length")
        for j, p in enumerate(self.parents):
            if p >= j:
                raise ValueError("skeleton: a joint is listed before its parent")

    @property
    def count(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int | None:
        try:
            return self.names.index(name)
        except ValueError:
            return None

    def children(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in self.names]
        for j, p in enumerate(self.parents):
            if p >= 0:
                out[p].append(j)
        return out

    def role_of(self) -> dict[int, str]:
        return {j: r for r, j in self.roles.items()}


@dataclass
class Rig:
    """A skeleton plus, for every vertex of one mesh, the (up to four) joints it follows."""

    skeleton: Skeleton
    joints: I32  # (N,4)
    weights: F32  # (N,4); a row sums to 1, or to 0 for a vertex that never moves
    source: str = "file"  # file (the model came with a skeleton) | placed (joints set by hand)
    spec: Any = None  # placed rigs: the marker positions it was built from


LocalPose = dict[str, Any]  # joint name → [x, y, z, w]


def world_rotations(skel: Skeleton, local: LocalPose | None) -> tuple[F64, F64]:
    """(J,3,3) world rotation of every joint and (J,3) posed joint positions."""
    j_count = skel.count
    world = np.empty((j_count, 3, 3))
    pos = np.empty((j_count, 3))
    local = local or {}
    for j in range(j_count):
        q = local.get(skel.names[j])
        m = quat_to_mat(q) if q is not None else np.eye(3)
        p = skel.parents[j]
        if p < 0:
            world[j] = m
            pos[j] = skel.positions[j]
        else:
            world[j] = world[p] @ m
            pos[j] = pos[p] + world[p] @ (skel.positions[j] - skel.positions[p])
    return world, pos


def skin_points(points: Any, rig: Rig, local: LocalPose | None, chunk: int = 400_000) -> F32:
    """Linear blend skinning of (N,3) points that line up with the rig's weights."""
    v = np.asarray(points, dtype=np.float32)
    if v.shape[0] != rig.joints.shape[0]:
        raise ValueError(
            f"this skeleton belongs to a mesh with {rig.joints.shape[0]:,} vertices, not {v.shape[0]:,} "
            "(pose the model before anything that changes its vertices, such as decimate)"
        )
    world, pos = world_rotations(rig.skeleton, local)
    rot = world.astype(np.float32)
    # x ↦ R (x - rest) + posed  =  R x + t   with  t = posed - R rest
    off = (pos - np.einsum("jab,jb->ja", world, rig.skeleton.positions)).astype(np.float32)
    out = np.empty_like(v)
    for a in range(0, len(v), chunk):
        b = min(len(v), a + chunk)
        vv, jj, ww = v[a:b], rig.joints[a:b], rig.weights[a:b]
        acc = vv * (1.0 - ww.sum(axis=1, keepdims=True))
        for k in range(jj.shape[1]):
            w = ww[:, k : k + 1]
            if not w.any():
                continue
            j = jj[:, k]
            acc += w * (np.einsum("nab,nb->na", rot[j], vv) + off[j])
        out[a:b] = acc
    return out


def skin_normals(normals: Any, tris: Any, rig: Rig, local: LocalPose | None) -> F32:
    """Rotate per-corner normals (M,3,3) with their vertex's blended rotation."""
    n = np.asarray(normals, dtype=np.float32)
    world, _pos = world_rotations(rig.skeleton, local)
    rot = world.astype(np.float32)
    corner = np.asarray(tris, dtype=np.int64).reshape(-1)
    flat = n.reshape(-1, 3)
    ww = rig.weights[corner]
    acc = flat * (1.0 - ww.sum(axis=1, keepdims=True))
    for k in range(rig.joints.shape[1]):
        w = ww[:, k : k + 1]
        if w.any():
            acc += w * np.einsum("nab,nb->na", rot[rig.joints[corner, k]], flat)
    length = np.linalg.norm(acc, axis=1, keepdims=True)
    length[length == 0] = 1.0
    out: F32 = (acc / length).reshape(n.shape).astype(np.float32)
    return out


def pose_mesh(mesh: Mesh, rig: Rig, local: LocalPose | None) -> Mesh:
    """The mesh with every vertex moved to its posed place (materials and UVs untouched)."""
    if not local:
        return mesh
    verts = skin_points(mesh.verts, rig, local)
    normals = skin_normals(mesh.tri_normals, mesh.tris, rig, local) if mesh.tri_normals is not None else None
    return mesh.with_verts(verts, normals)


def top_weights(weights: Any, k: int = 4) -> tuple[I32, F32]:
    """Keep the `k` strongest joints per row of an (N,J) weight table and renormalise."""
    w = np.asarray(weights, dtype=np.float32)
    k = min(k, w.shape[1])
    idx = np.argpartition(-w, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(w, idx, axis=1)
    order = np.argsort(-val, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    total = val.sum(axis=1, keepdims=True)
    val = np.where(total > 0, val / np.where(total > 0, total, 1.0), 0.0)
    if k < 4:
        pad = 4 - k
        idx = np.concatenate([idx, np.zeros((len(idx), pad), dtype=idx.dtype)], axis=1)
        val = np.concatenate([val, np.zeros((len(val), pad), dtype=val.dtype)], axis=1)
    return idx.astype(np.int32), val.astype(np.float32)
