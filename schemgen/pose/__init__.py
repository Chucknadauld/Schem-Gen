"""Posing: bend a model at its joints before it becomes blocks.

A model can be posed when it has a skeleton: either its own (a rigged `.glb` / `.gltf` / `.vrm`)
or one placed by hand on a plain model (`autorig`). A pose is then one rotation per joint
(`rig.py`); stock and saved poses are written for "a person" and fitted to whatever skeleton the
model has (`humanoid.py`, `library.py`).

In a config the pose is a preprocess step. It always runs first, on the model as imported:

    preprocess:
      - pose: kneeling                       # a stock or saved pose, or a path to a .pose.json
      - pose:                                # what the studio writes
          local: {LeftArm: [x, y, z, w], …}  # exact joint rotations for this model
          name: kneeling                     # only a label
          rig: {hips: [x, y, z], …}          # marker positions, for a model without a skeleton
          keep_scale: true                   # `size` keeps meaning the unposed model's size
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .._types import F32, F64
from ..mesh import Mesh
from .autorig import MARKERS, build_rig, clean_markers, guess_markers, skeleton_from_markers
from .humanoid import ROLES, can_use_stock_poses, local_to_pose, partners, pose_to_local
from .library import PoseInfo, delete_pose, find_pose, list_poses, load_pose, save_pose
from .rig import LocalPose, Rig, Skeleton, pose_mesh, skin_points, world_rotations

LINEAR_OPS = ("rotate", "scale", "mirror", "swap_yz")


def following_orientation(ops: list[Any]) -> F64:
    """The combined 3×3 of the turning/flipping steps in a preprocess list: what stands the
    model up after the pose has been applied."""
    from ..preprocess import normalise_op, rotation_matrix

    m = np.eye(3)
    for op in ops:
        try:
            name, value = normalise_op(op)
        except ValueError:
            continue
        if value is False or name not in LINEAR_OPS:
            continue
        if name == "rotate":
            rx, ry, rz = (float(a) for a in np.asarray(value, dtype=np.float64).ravel()[:3])
            step = rotation_matrix(rx, ry, rz)
        elif name == "swap_yz":
            step = rotation_matrix(-90.0, 0.0, 0.0)
        elif name == "mirror":
            d = np.ones(3)
            d["xyz".index(str(value))] = -1.0
            step = np.diag(d)
        else:
            arr = np.asarray(value, dtype=np.float64).ravel()
            step = np.diag(np.repeat(arr, 3) if arr.size == 1 else arr[:3])
        m = step @ m
    return m


def up_in_model(orient: Any) -> F64:
    """World up (+Y after the orientation steps) as a direction in the model's own coordinates."""
    m = np.asarray(orient, dtype=np.float64)
    u = np.linalg.inv(m) @ np.array([0.0, 1.0, 0.0])
    n = float(np.linalg.norm(u))
    out: F64 = u / n if n > 1e-12 else np.array([0.0, 1.0, 0.0])
    return out


def fit_reference(verts: Any) -> F32:
    """A small set of points with the same extent as `verts` under any rotation (its convex
    hull), kept on a posed mesh so sizing can still refer to the unposed model."""
    v = np.asarray(verts, dtype=np.float32)
    if len(v) > 200_000:
        v = v[:: len(v) // 200_000 + 1]
    try:
        from scipy.spatial import ConvexHull

        out: F32 = v[ConvexHull(v.astype(np.float64)).vertices]
        return out
    except Exception:  # noqa: BLE001 — flat or degenerate models: a thinned copy does the job
        return v[:: max(1, len(v) // 20_000)]


def normalise_pose_params(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        return {"pose": value}
    if value is True or value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"pose: expected a pose name or a mapping, got {type(value).__name__}")
    known = {"pose", "local", "name", "rig", "keep_scale"}
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"pose: unknown key(s) {', '.join(unknown)} (known: {', '.join(sorted(known))})")
    return dict(value)


def rig_for(mesh: Mesh, markers: Any) -> Rig:
    """The mesh's skeleton: the one built from `markers` when given, else the one it came with."""
    if markers:
        spec = clean_markers(markers.get("joints", markers) if isinstance(markers, dict) else markers)
        if mesh.rig is not None and mesh.rig.source == "placed" and mesh.rig.spec == spec:
            return mesh.rig  # type: ignore[no-any-return]
        return build_rig(mesh.verts, mesh.tris, spec)
    if mesh.rig is None:
        raise ValueError(
            "This model has no skeleton, so it cannot be posed yet. Open it in the studio "
            "(`schemgen studio MODEL`), add a skeleton on the Pose tab and export from there, "
            "or use a rigged .glb / .vrm model."
        )
    return mesh.rig  # type: ignore[no-any-return]


def resolve_local(
    rig: Rig, params: dict[str, Any], orient: Any = None, base_dir: Path | None = None
) -> LocalPose:
    """The joint rotations a `pose:` step asks for (`local` as given, else the named pose fitted
    to this skeleton)."""
    if params.get("local"):
        return {str(k): [float(c) for c in v] for k, v in dict(params["local"]).items()}
    name = params.get("pose")
    if not name:
        return {}
    skel = rig.skeleton
    if not can_use_stock_poses(skel.roles):
        raise ValueError(
            "This model's skeleton could not be matched to a human body (hips, arms, legs), so "
            "ready-made poses do not fit it. It can still be posed joint by joint in the studio."
        )
    pose = load_pose(name, base_dir) if isinstance(name, str) else dict(name)
    return pose_to_local(skel, pose, up_in_model(np.eye(3) if orient is None else orient))


def op_pose(mesh: Mesh, value: Any, later_ops: list[Any] | None = None, base_dir: Path | None = None) -> Mesh:
    """The `pose` preprocess step (see the module docstring)."""
    params = normalise_pose_params(value)
    if not params.get("local") and not params.get("pose"):
        return mesh
    rig = rig_for(mesh, params.get("rig"))
    local = resolve_local(rig, params, following_orientation(later_ops or []), base_dir)
    if not local:
        return mesh
    out = pose_mesh(mesh, rig, local)
    out.rig = None  # the skeleton describes the unposed shape
    if params.get("keep_scale", True) and out is not mesh:
        out.fit_ref = fit_reference(mesh.verts)
    return out


__all__ = [
    "MARKERS",
    "ROLES",
    "LocalPose",
    "PoseInfo",
    "Rig",
    "Skeleton",
    "build_rig",
    "can_use_stock_poses",
    "clean_markers",
    "delete_pose",
    "find_pose",
    "fit_reference",
    "following_orientation",
    "guess_markers",
    "list_poses",
    "load_pose",
    "local_to_pose",
    "normalise_pose_params",
    "op_pose",
    "partners",
    "pose_mesh",
    "pose_to_local",
    "resolve_local",
    "rig_for",
    "save_pose",
    "skeleton_from_markers",
    "skin_points",
    "up_in_model",
    "world_rotations",
]
