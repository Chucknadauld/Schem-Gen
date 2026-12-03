"""Read the skeleton and skin weights of a glTF / GLB / VRM file.

trimesh (which loads the geometry and materials) drops skins, so this reads the file's JSON and
buffers directly and hands back one `SkinnedPart` per mesh primitive; the importer matches them
to trimesh's geometries by their vertex data.

Vertices come back already in the file's default pose, in world coordinates
(`Σ w · jointWorld · inverseBind · v`), which is how a glTF viewer shows a skinned mesh. From
there on only the joints' world positions matter (see `rig.py`). A mesh without a skin that hangs
under a joint (a sword in a hand) follows that joint rigidly.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._types import F32, F64, I32
from .humanoid import VRM_ROLES, detect_roles
from .rig import Skeleton

_COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class SkinnedPart:
    local: F32  # (n,3) positions exactly as stored (what trimesh hands out)
    world: F64  # 4×4 world matrix of the node that carries the mesh
    rest: F32  # (n,3) default-pose positions in world coordinates
    joints: I32  # (n,4) indices into the skeleton
    weights: F32  # (n,4)


def _read_document(path: Path) -> tuple[dict[str, Any], list[bytes | None]]:
    raw = path.read_bytes()
    if raw[:4] == b"glTF":
        _magic, _version, total = struct.unpack_from("<III", raw, 0)
        doc: dict[str, Any] = {}
        blob: bytes | None = None
        at = 12
        while at + 8 <= min(total, len(raw)):
            length, kind = struct.unpack_from("<II", raw, at)
            body = raw[at + 8 : at + 8 + length]
            if kind == 0x4E4F534A:
                doc = json.loads(body)
            elif kind == 0x004E4942 and blob is None:
                blob = body
            at += 8 + length + (-length % 4)
    else:
        doc, blob = json.loads(raw), None
    buffers: list[bytes | None] = []
    for i, b in enumerate(doc.get("buffers") or []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(blob if i == 0 else None)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote

            f = path.parent / unquote(uri)
            buffers.append(f.read_bytes() if f.is_file() else None)
    return doc, buffers


def _accessor(doc: dict[str, Any], buffers: list[bytes | None], index: int) -> np.ndarray[Any, Any] | None:
    acc = doc["accessors"][index]
    if "bufferView" not in acc or "sparse" in acc:
        return None
    view = doc["bufferViews"][acc["bufferView"]]
    data = buffers[view["buffer"]]
    if data is None:
        return None
    dtype = np.dtype(_COMPONENT[acc["componentType"]])
    width = _WIDTH[acc["type"]]
    count = int(acc["count"])
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride") or 0)
    size = dtype.itemsize * width
    if stride and stride != size:
        rows = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + size, offset=start)
        idx = (np.arange(count) * stride)[:, None] + np.arange(size)[None, :]
        arr = rows[idx].copy().view(dtype).reshape(count, width)
    else:
        arr = np.frombuffer(data, dtype=dtype, count=count * width, offset=start).reshape(count, width)
    if acc.get("normalized") and dtype.kind in "iu":
        scale = float(2 ** (8 * dtype.itemsize - (1 if dtype.kind == "i" else 0)) - 1)
        scaled: np.ndarray[Any, Any] = arr.astype(np.float32) / scale
        return np.maximum(scaled, -1.0) if dtype.kind == "i" else scaled
    out: np.ndarray[Any, Any] = arr
    return out


def _node_matrix(node: dict[str, Any]) -> F64:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    from .rotations import quat_to_mat

    m[:3, :3] = quat_to_mat([x, y, z, w]) * np.asarray(node.get("scale", [1.0, 1.0, 1.0]))[None, :]
    m[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return m


def _vrm_roles(doc: dict[str, Any]) -> dict[str, int]:
    """Role → node index from a VRM file's own humanoid table (VRM 0.x and 1.0)."""
    ext = doc.get("extensions") or {}
    out: dict[str, int] = {}
    v0 = ((ext.get("VRM") or {}).get("humanoid") or {}).get("humanBones") or []
    for b in v0 if isinstance(v0, list) else []:
        role = VRM_ROLES.get(str(b.get("bone", "")).lower())
        if role and isinstance(b.get("node"), int):
            out[role] = b["node"]
    v1 = ((ext.get("VRMC_vrm") or {}).get("humanoid") or {}).get("humanBones") or {}
    for name, b in v1.items() if isinstance(v1, dict) else []:
        role = VRM_ROLES.get(str(name).lower())
        if role and isinstance((b or {}).get("node"), int):
            out[role] = b["node"]
    return out


def read_gltf_rig(path: str | Path) -> tuple[Skeleton, list[SkinnedPart]] | None:
    """The file's skeleton and its skinned parts, or None when the file has no skin."""
    path = Path(path)
    doc, buffers = _read_document(path)
    skins = doc.get("skins") or []
    nodes = doc.get("nodes") or []
    if not skins or not nodes:
        return None

    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children") or []:
            parent[c] = i
    world: list[F64 | None] = [None] * len(nodes)

    def world_of(i: int) -> F64:
        if world[i] is None:
            m = _node_matrix(nodes[i])
            world[i] = world_of(parent[i]) @ m if parent[i] >= 0 else m
        out = world[i]
        assert out is not None
        return out

    joint_nodes = sorted({j for s in skins for j in s.get("joints") or []})
    if not joint_nodes:
        return None
    is_joint = set(joint_nodes)

    def joint_above(i: int) -> int:
        p = parent[i]
        while p >= 0 and p not in is_joint:
            p = parent[p]
        return p

    # parents first: order by depth in the node tree
    def depth(i: int) -> int:
        d = 0
        while parent[i] >= 0:
            i = parent[i]
            d += 1
        return d

    order = sorted(joint_nodes, key=lambda i: (depth(i), i))
    index = {n: k for k, n in enumerate(order)}
    names: list[str] = []
    for n in order:
        base = str(nodes[n].get("name") or f"joint{n}")
        name, k = base, 2
        while name in names:
            name, k = f"{base}_{k}", k + 1
        names.append(name)
    parents = [index.get(joint_above(n), -1) for n in order]
    positions = np.array([world_of(n)[:3, 3] for n in order])
    given = {r: index[n] for r, n in _vrm_roles(doc).items() if n in index}
    skeleton = Skeleton(names, parents, positions, detect_roles(names, parents, given or None, positions))

    parts: list[SkinnedPart] = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        node_world = world_of(ni)
        skin = skins[node["skin"]] if "skin" in node and node["skin"] < len(skins) else None
        mats: np.ndarray[Any, Any] | None = None
        skin_joints: list[int] = []
        if skin is not None:
            skin_joints = list(skin.get("joints") or [])
            ibm = (
                _accessor(doc, buffers, skin["inverseBindMatrices"])
                if "inverseBindMatrices" in skin
                else None
            )
            inv = (
                ibm.astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
                if ibm is not None and len(ibm) >= len(skin_joints)
                else np.repeat(np.eye(4)[None], len(skin_joints), axis=0)
            )
            mats = np.stack([world_of(j) @ inv[k] for k, j in enumerate(skin_joints)])
        for prim in doc["meshes"][node["mesh"]].get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _accessor(doc, buffers, attrs["POSITION"])
            if pos is None:
                continue
            local = np.ascontiguousarray(pos, dtype=np.float32)
            n = len(local)
            hom = np.concatenate([local.astype(np.float64), np.ones((n, 1))], axis=1)
            ji = _accessor(doc, buffers, attrs["JOINTS_0"]) if "JOINTS_0" in attrs else None
            wt = _accessor(doc, buffers, attrs["WEIGHTS_0"]) if "WEIGHTS_0" in attrs else None
            if mats is not None and ji is not None and wt is not None and len(ji) == n and len(wt) == n:
                w = np.asarray(wt, dtype=np.float64)
                total = w.sum(axis=1, keepdims=True)
                w = np.where(total > 1e-8, w / np.where(total > 1e-8, total, 1.0), 0.0)
                j_local = np.clip(np.asarray(ji, dtype=np.int64), 0, len(skin_joints) - 1)
                rest = np.zeros((n, 3))
                for k in range(4):
                    rest += w[:, k : k + 1] * np.einsum("nab,nb->na", mats[j_local[:, k]], hom)[:, :3]
                lone = total[:, 0] <= 1e-8  # unweighted vertices stay with the mesh node
                if lone.any():
                    rest[lone] = (hom[lone] @ node_world.T)[:, :3]
                table = np.array([index[j] for j in skin_joints], dtype=np.int32)
                parts.append(
                    SkinnedPart(
                        local, node_world, rest.astype(np.float32), table[j_local], w.astype(np.float32)
                    )
                )
            else:
                rest = (hom @ node_world.T)[:, :3]
                joints = np.zeros((n, 4), dtype=np.int32)
                weights = np.zeros((n, 4), dtype=np.float32)
                above = ni if ni in is_joint else joint_above(ni)
                if above >= 0:  # hangs from a joint: follows it rigidly
                    joints[:, 0] = index[above]
                    weights[:, 0] = 1.0
                parts.append(SkinnedPart(local, node_world, rest.astype(np.float32), joints, weights))
    if not any(p.weights.any() for p in parts):
        return None
    return skeleton, parts


def match_part(parts: list[SkinnedPart], vertices: Any, transform: Any) -> SkinnedPart | None:
    """The part whose stored positions are `vertices` (and, among instances, whose node sits at
    `transform`)."""
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    hits = [p for p in parts if p.local.shape == v.shape and np.array_equal(p.local, v)]
    if not hits:
        return None
    t = np.asarray(transform, dtype=np.float64)
    return min(hits, key=lambda p: float(np.abs(p.world - t).sum()))
