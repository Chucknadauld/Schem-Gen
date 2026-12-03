"""What the studio's Pose tab asks the server for.

The page poses a light copy of the model itself (three.js skinning) and only sends the result,
one rotation per joint, back as the `pose` setting; the pipeline then bends the real mesh the
same way (`schemgen.pose.rig`). This module serves that light copy (`mesh_payload`), the
skeleton (`info`), the pose library with a stick figure per pose (`library`), and turns named or
saved poses into rotations for the model at hand and back (`resolve`, `save`).
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from functools import lru_cache
from typing import Any

import numpy as np

from ..config import Config
from ..mesh import Mesh, TexturedMaterial
from ..pose import (
    MARKERS,
    Rig,
    can_use_stock_poses,
    following_orientation,
    guess_markers,
    list_poses,
    load_pose,
    local_to_pose,
    normalise_pose_params,
    partners,
    pose_to_local,
    up_in_model,
    world_rotations,
)
from ..pose.autorig import MARKER_LABELS, canonical_skeleton
from ..pose.humanoid import character_frame
from ..pose.library import delete_pose, save_pose

PREVIEW_TRIS = 220_000  # the page's copy of the model is thinned to about this many triangles
TEXTURE_PX = 1024


# -- settings <-> the config's `pose` step -----------------------------------------------------------
def pose_step(s: dict[str, Any]) -> dict[str, Any] | None:
    """The preprocess step for the studio's pose settings, or None when there is nothing to keep."""
    pose = s.get("pose") or {}
    rig = s.get("rig")
    local = {k: v for k, v in (pose.get("local") or {}).items()}
    if not local and not rig:
        return None
    step: dict[str, Any] = {"local": local}
    if pose.get("name"):
        step["name"] = str(pose["name"])
    if rig:
        step["rig"] = rig
    if not s.get("pose_keep_scale", True):
        step["keep_scale"] = False
    return {"pose": step}


def settings_from_step(value: Any) -> dict[str, Any]:
    """Studio settings for a config's `pose` step (a named pose is fitted once the model is loaded)."""
    p = normalise_pose_params(value)
    out: dict[str, Any] = {"rig": p.get("rig") or None, "pose_keep_scale": bool(p.get("keep_scale", True))}
    if p.get("local"):
        out["pose"] = {"name": p.get("name"), "local": dict(p["local"])}
    elif p.get("pose"):
        out["pose"] = {"name": str(p["pose"]), "local": {}, "unresolved": True}
    else:
        out["pose"] = None
    return out


# -- the session's skeleton --------------------------------------------------------------------------
def orientation(cfg: Config) -> np.ndarray[Any, Any]:
    return following_orientation(cfg.preprocess)


def rotation_only(m: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """`m` without mirroring or scaling: what the page turns its copy of the model by."""
    u, _s, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out: np.ndarray[Any, Any] = r
    return out


def info(mesh: Mesh | None, cfg: Config, model_key: str) -> dict[str, Any]:
    """The skeleton and how the model sits in the view, for the page."""
    out: dict[str, Any] = {
        "model": mesh is not None,
        "rigged": False,
        "source": None,
        "joints": [],
        "stock": False,
        "markers": [{"id": m, "label": _marker_label(m)} for m in MARKERS],
    }
    if mesh is None:
        return out
    m = orientation(cfg)
    rot = rotation_only(m)
    turned = mesh.verts.astype(np.float64) @ rot.T
    lo, hi = turned.min(axis=0), turned.max(axis=0)
    v = cfg.voxelise
    dims = np.maximum(hi - lo, 1e-9)
    if v.size_xyz:
        scale = [(float(s) - 1) / float(d) for s, d in zip(v.size_xyz, dims, strict=True)]
    elif v.voxel_size:
        scale = [1.0 / float(v.voxel_size)] * 3
    else:
        from ..mesh import AXES, resolve_axis

        axis = AXES[resolve_axis(v.constraint_axis, dims)]
        scale = [(max(int(v.size), 2) - 1) / float(dims[axis])] * 3
    out.update(
        orient=[float(x) for x in rot.ravel()],
        mirrored=bool(np.linalg.det(m) < 0),
        lo=[float(x) for x in lo],
        hi=[float(x) for x in hi],
        scale=scale,
        triangles=mesh.triangle_count,
    )
    rig: Rig | None = mesh.rig
    out["mesh_key"] = _mesh_key(model_key, mesh, rig)
    if rig is None:
        return out
    skel = rig.skeleton
    role_of = skel.role_of()
    partner = partners(skel)
    frame = character_frame(skel, up_in_model(m))
    out.update(
        rigged=True,
        source=rig.source,
        stock=can_use_stock_poses(skel.roles),
        lateral=[float(x) for x in frame[:, 0]],
        joints=[
            {
                "name": skel.names[j],
                "parent": skel.parents[j],
                "pos": [float(x) for x in skel.positions[j]],
                "role": role_of.get(j),
                "partner": partner[j],
            }
            for j in range(skel.count)
        ],
        rig=rig.spec if rig.source == "placed" else None,
    )
    return out


def _marker_label(marker: str) -> str:
    if marker in MARKER_LABELS:
        return MARKER_LABELS[marker]
    side, part = marker.split("_", 1)
    return f"{side.capitalize()} {MARKER_LABELS.get(part, part)}"


def _mesh_key(model_key: str, mesh: Mesh, rig: Rig | None) -> str:
    spec = (
        json.dumps(rig.spec, sort_keys=True) if rig is not None and rig.spec else (rig.source if rig else "")
    )
    return hashlib.sha1(f"{model_key}|{mesh.vertex_count}|{mesh.triangle_count}|{spec}".encode()).hexdigest()[
        :16
    ]


# -- the page's copy of the model --------------------------------------------------------------------
def _thin(verts: np.ndarray[Any, Any], tris: np.ndarray[Any, Any], target: int) -> tuple[Any, Any, Any, Any]:
    """Vertex clustering: (positions per cluster, a representative vertex per cluster, kept
    triangles as cluster ids, their original triangle indices)."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span = float(max((hi - lo).max(), 1e-9))
    best: tuple[Any, Any, Any, Any] | None = None
    for cells in (384, 256, 192, 128, 96, 64):
        h = span / cells
        key = np.floor((verts - lo) / h).astype(np.int64)
        packed = (key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2]
        _u, first, inv = np.unique(packed, return_index=True, return_inverse=True)
        t = inv[tris]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        idx = np.flatnonzero(ok)
        _rows, keep = np.unique(np.sort(t[idx], axis=1), axis=0, return_index=True)
        idx = idx[np.sort(keep)]
        count = np.bincount(inv, minlength=len(first)).astype(np.float64)
        pos = np.stack(
            [np.bincount(inv, weights=verts[:, k], minlength=len(first)) / count for k in range(3)], axis=1
        )
        best = (pos, first, t[idx], idx)
        if len(idx) <= target:
            break
    assert best is not None
    return best


def mesh_payload(mesh: Mesh) -> bytes:
    """A compact binary copy of the model for the page: per-corner positions, normals, UVs and
    skin weights, triangles grouped by material. Layout: b"SGPM", uint32 header length, header
    JSON, then the arrays the header lists (offsets from the end of the header)."""
    rig: Rig | None = mesh.rig
    verts = mesh.verts.astype(np.float64)
    tris = mesh.tris.astype(np.int64)
    source_tri = np.arange(len(tris))
    rep = np.arange(len(verts))
    thinned = len(tris) > PREVIEW_TRIS
    if thinned:
        verts, rep, tris, source_tri = _thin(verts, tris, PREVIEW_TRIS)
    order = np.argsort(mesh.tri_material[source_tri], kind="stable")
    tris, source_tri = tris[order], source_tri[order]
    material = mesh.tri_material[source_tri]

    tv = verts[tris]
    face = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    normal = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normal, tris[:, k], face)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.where(length > 0, length, 1.0)

    corner = tris.reshape(-1)
    arrays: dict[str, np.ndarray[Any, Any]] = {
        "position": verts[corner].astype(np.float32),
        "normal": np.round(normal[corner] * 127).astype(np.int8),
        "uv": (mesh.corner_uvs()[source_tri].reshape(-1, 2)).astype(np.float32),
    }
    joint_count = 0
    if rig is not None:
        joint_count = rig.skeleton.count
        jj = rig.joints[rep][corner].astype(np.uint16)
        ww = rig.weights[rep][corner]
        fixed = ww.sum(axis=1) <= 1e-6  # never moves: bound to an extra, unmoving bone
        q = np.round(ww * 255).astype(np.int32)
        q[:, 0] = 255 - q[:, 1:].sum(axis=1)  # exact sum, so nothing drifts in the shader
        jj[fixed] = [joint_count, 0, 0, 0]
        q[fixed] = [255, 0, 0, 0]
        arrays["skinIndex"] = jj
        arrays["skinWeight"] = np.clip(q, 0, 255).astype(np.uint8)

    groups = []
    textures = textured_materials(mesh)
    for mi in np.unique(material):
        where = np.flatnonzero(material == mi)
        name = mesh.material_names[int(mi)]
        mat = mesh.materials[name]
        colour = [1.0, 1.0, 1.0] if isinstance(mat, TexturedMaterial) else [float(c) for c in mat.colour[:3]]
        groups.append(
            {
                "name": name,
                "start": int(where[0]),
                "count": int(len(where)),
                "colour": colour,
                "texture": textures.index(name) if name in textures else -1,
                "cutout": isinstance(mat, TexturedMaterial) and mat.transparency.mode != "none",
            }
        )
    listing, blob = [], bytearray()
    for name, arr in arrays.items():
        while len(blob) % 4:
            blob.append(0)
        data = np.ascontiguousarray(arr).tobytes()
        listing.append(
            {
                "name": name,
                "dtype": str(arr.dtype),
                "offset": len(blob),
                "length": int(arr.size),
                "size": int(arr.shape[1]),
            }
        )
        blob.extend(data)
    header = json.dumps(
        {
            "triangles": int(len(tris)),
            "thinned": thinned,
            "joints": joint_count,
            "groups": groups,
            "arrays": listing,
        }
    ).encode()
    header += b" " * (-len(header) % 4)
    return b"SGPM" + struct.pack("<I", len(header)) + header + bytes(blob)


def textured_materials(mesh: Mesh) -> list[str]:
    return [n for n in mesh.material_names if isinstance(mesh.materials.get(n), TexturedMaterial)]


def texture_png(mesh: Mesh, index: int) -> bytes:
    from PIL import Image

    names = textured_materials(mesh)
    if not 0 <= index < len(names):
        raise FileNotFoundError("no such texture")
    mat = mesh.materials[names[index]]
    assert isinstance(mat, TexturedMaterial)
    img = Image.fromarray(mat.image, "RGBA")
    if mat.transparency.mode == "none":
        img = img.convert("RGB")
    img.thumbnail((TEXTURE_PX, TEXTURE_PX))
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=3)
    return buf.getvalue()


# -- poses -------------------------------------------------------------------------------------------
def library() -> dict[str, Any]:
    """Every pose with the joint positions of a stick figure in it (for the thumbnails)."""
    infos = list_poses()
    return _library(tuple((str(i.path), i.path.stat().st_mtime_ns) for i in infos))


@lru_cache(maxsize=2)
def _library(stamp: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    skel = canonical_skeleton()
    poses = []
    for i in list_poses():
        try:
            local = pose_to_local(skel, load_pose(i.path))
        except Exception:  # noqa: BLE001 — a broken pose file is left out of the list
            continue
        _w, pos = world_rotations(skel, local)
        poses.append(
            {
                "name": i.name,
                "label": i.label,
                "group": i.group,
                "yours": i.yours,
                "description": i.description,
                "points": [[round(float(c), 4) for c in p] for p in pos],
            }
        )
    return {
        "poses": poses,
        "bones": [[p, j] for j, p in enumerate(skel.parents) if p >= 0],
        "names": skel.names,
    }


def _rig(mesh: Mesh | None) -> Rig:
    if mesh is None or mesh.rig is None:
        raise ValueError("This model has no skeleton yet.")
    return mesh.rig  # type: ignore[no-any-return]


def resolve(mesh: Mesh | None, cfg: Config, name: str) -> dict[str, Any]:
    """A named pose as joint rotations for this model."""
    rig = _rig(mesh)
    if not can_use_stock_poses(rig.skeleton.roles):
        raise ValueError(
            "This skeleton could not be matched to a human body (hips, arms, legs), so ready-made "
            "poses do not fit it. Pose it joint by joint instead."
        )
    pose = load_pose(name)
    local = pose_to_local(rig.skeleton, pose, up_in_model(orientation(cfg)))
    return {"name": pose["name"], "label": pose["label"], "local": local}


def save(mesh: Mesh | None, cfg: Config, name: str, local: dict[str, Any]) -> dict[str, Any]:
    """Save the current joint rotations as a pose any humanoid model can take."""
    rig = _rig(mesh)
    pose = local_to_pose(rig.skeleton, local, up_in_model(orientation(cfg)))
    if not can_use_stock_poses(rig.skeleton.roles):  # no body to speak of: keep it by joint name
        pose = {"bones": {}, "joints": {k: [float(c) for c in v] for k, v in local.items()}}
    path = save_pose(name, pose, label=name.strip())
    return {"name": path.name[: -len(".pose.json")], "path": str(path)}


def remove(name: str) -> None:
    delete_pose(name)


def guess(mesh: Mesh | None, cfg: Config) -> dict[str, Any]:
    if mesh is None:
        raise ValueError("Open a model first.")
    return guess_markers(mesh.verts, rotation_only(orientation(cfg)))
