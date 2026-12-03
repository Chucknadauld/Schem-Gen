"""A skeleton for a model that came without one.

The user places sixteen markers on the model (`MARKERS`; `guess_markers` proposes a start for
an upright figure). `build_rig` turns them into a humanoid skeleton and works out which joints
every vertex follows.

The weights come from distances measured *through the body*: the model is filled into a coarse
solid voxel grid, and for every bone the shortest path inside that solid from the bone to each
voxel is found (Dijkstra). A vertex follows the bones that are nearest in that sense, so a hand
resting by the hip still belongs to the arm: through the body it is a long way from the leg. This
is the "geodesic voxel binding" idea (Dionne & de Lasa 2013), on scipy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .._types import F32, F64, BoolArray
from .rig import Rig, Skeleton, top_weights
from .rotations import unit

CENTRE_MARKERS = ("hips", "chest", "neck", "head_top")
SIDE_MARKERS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
MARKERS: tuple[str, ...] = CENTRE_MARKERS + tuple(f"{s}_{m}" for s in ("left", "right") for m in SIDE_MARKERS)
MARKER_LABELS = {
    "hips": "Hips", "chest": "Chest", "neck": "Neck (base)", "head_top": "Top of the head",
    "shoulder": "shoulder", "elbow": "elbow", "wrist": "wrist",
    "hip": "hip", "knee": "knee", "ankle": "ankle",
}  # fmt: skip
# a person one unit tall in a T-pose, facing +Z: the figure pose thumbnails are drawn with
CANONICAL_MARKERS: dict[str, list[float]] = {
    "hips": [0.0, 0.53, 0.0], "chest": [0.0, 0.71, 0.0],
    "neck": [0.0, 0.85, 0.0], "head_top": [0.0, 1.0, 0.0],
    **{
        f"{side}_{part}": [x * sign, y, z]
        for side, sign in (("left", 1.0), ("right", -1.0))
        for part, (x, y, z) in {
            "shoulder": (0.105, 0.81, 0.0), "elbow": (0.265, 0.81, 0.0), "wrist": (0.405, 0.81, 0.0),
            "hip": (0.055, 0.5, 0.0), "knee": (0.055, 0.28, 0.0), "ankle": (0.055, 0.05, 0.0),
        }.items()
    },
}  # fmt: skip
GRID = 96  # voxels along the model's longest side
FALLOFF = 4.0  # higher = crisper bends


def clean_markers(markers: dict[str, Any]) -> dict[str, list[float]]:
    missing = [m for m in MARKERS if m not in markers]
    if missing:
        raise ValueError(f"skeleton: missing joint(s): {', '.join(missing)}")
    out = {
        m: [round(float(c), 6) for c in np.asarray(markers[m], dtype=np.float64).ravel()[:3]] for m in MARKERS
    }
    if not np.isfinite(np.array(list(out.values()))).all():
        raise ValueError("skeleton: a joint position is not a number")
    return out


def skeleton_from_markers(markers: dict[str, Any]) -> Skeleton:
    m = {k: np.asarray(v, dtype=np.float64) for k, v in clean_markers(markers).items()}
    names: list[str] = []
    parents: list[int] = []
    pos: list[F64] = []

    def add(name: str, parent: str | None, p: F64) -> None:
        names.append(name)
        parents.append(names.index(parent) if parent else -1)
        pos.append(p)

    add("hips", None, m["hips"])
    add("spine", "hips", (m["hips"] + m["chest"]) / 2)
    add("chest", "spine", m["chest"])
    add("neck", "chest", m["neck"])
    add("head", "neck", m["neck"] + 0.3 * (m["head_top"] - m["neck"]))
    add("head_end", "head", m["head_top"])
    spine_dir = unit(m["chest"] - m["hips"])
    forward = unit(np.cross(m["left_hip"] - m["right_hip"], spine_dir), (0.0, 0.0, 1.0))
    for s in ("left", "right"):
        add(f"{s}_upper_arm", "chest", m[f"{s}_shoulder"])
        add(f"{s}_lower_arm", f"{s}_upper_arm", m[f"{s}_elbow"])
        add(f"{s}_hand", f"{s}_lower_arm", m[f"{s}_wrist"])
        add(f"{s}_hand_end", f"{s}_hand", m[f"{s}_wrist"] + 0.45 * (m[f"{s}_wrist"] - m[f"{s}_elbow"]))
    for s in ("left", "right"):
        add(f"{s}_upper_leg", "hips", m[f"{s}_hip"])
        add(f"{s}_lower_leg", f"{s}_upper_leg", m[f"{s}_knee"])
        add(f"{s}_foot", f"{s}_lower_leg", m[f"{s}_ankle"])
        shin = m[f"{s}_ankle"] - m[f"{s}_knee"]
        along = unit(shin)
        ahead = forward - (forward @ along) * along  # the way the toes point: forward, square to the shin
        toe = unit(0.9 * unit(ahead, forward) + 0.4 * along)
        add(f"{s}_toes", f"{s}_foot", m[f"{s}_ankle"] + 0.5 * float(np.linalg.norm(shin)) * toe)
    from .humanoid import ROLE_PARENT

    roles = {n: j for j, n in enumerate(names) if n in ROLE_PARENT}
    return Skeleton(names, parents, np.array(pos), roles)


def canonical_skeleton() -> Skeleton:
    return skeleton_from_markers(CANONICAL_MARKERS)


# -- a first guess ---------------------------------------------------------------------------------
def guess_markers(verts: Any, orient: Any = None) -> dict[str, list[float]]:
    """Marker positions for an upright figure in a T- or A-pose (anything else needs dragging).
    `orient` is the 3×3 that stands the model up (the studio's orientation settings); markers
    come back in the model's own coordinates."""
    m = np.eye(3) if orient is None else np.asarray(orient, dtype=np.float64)
    v = np.asarray(verts, dtype=np.float64)
    if len(v) > 400_000:
        v = v[:: len(v) // 400_000 + 1]
    v = v @ m.T
    lo, hi = v.min(axis=0), v.max(axis=0)
    h = float(hi[1] - lo[1]) or 1.0
    cx = (
        float(np.median(v[(v[:, 1] > lo[1] + 0.45 * h) & (v[:, 1] < lo[1] + 0.75 * h), 0])) if len(v) else 0.0
    )
    yy = (v[:, 1] - lo[1]) / h
    xx = v[:, 0] - cx

    def band(y0: float, y1: float, side: float = 0.0, reach: float | None = None) -> np.ndarray[Any, Any]:
        keep = (yy >= y0) & (yy <= y1)
        if side:
            keep &= side * xx > 0
        if reach is not None:
            keep &= np.abs(xx) < reach * h
        picked: np.ndarray[Any, Any] = v[keep]
        return picked

    def mid(pts: np.ndarray[Any, Any], fallback: F64) -> F64:
        if not len(pts):
            return fallback
        out: F64 = (pts.min(axis=0) + pts.max(axis=0)) / 2
        return out

    centre = np.array([cx, 0.0, float(np.median(v[:, 2]))])
    torso = mid(band(0.5, 0.56, reach=0.14), centre)
    out: dict[str, F64] = {
        "hips": np.array([cx, lo[1] + 0.53 * h, torso[2]]),
        "chest": np.array([cx, lo[1] + 0.71 * h, mid(band(0.68, 0.74, reach=0.12), torso)[2]]),
        "neck": np.array([cx, lo[1] + 0.85 * h, mid(band(0.83, 0.87, reach=0.07), torso)[2]]),
    }
    head = mid(band(0.9, 0.97, reach=0.1), torso)
    out["head_top"] = np.array([cx, hi[1], head[2]])
    faces_back = 0
    for side, name in ((1.0, "left"), (-1.0, "right")):
        shoulder = np.array([cx + side * 0.105 * h, lo[1] + 0.81 * h, out["chest"][2]])
        arm = band(0.3, 1.0, side)
        tip = None
        if len(arm):
            far = side * (arm[:, 0] - cx)
            pts = arm[far >= np.quantile(far, 0.985)]
            if len(pts) and float(np.median(side * (pts[:, 0] - cx))) > 0.17 * h:
                tip = np.median(pts, axis=0)
        if tip is None:  # arms by the sides (or not found): hang them straight down
            tip = shoulder + np.array([side * 0.03 * h, -0.42 * h, 0.0])
        out[f"{name}_shoulder"] = shoulder
        out[f"{name}_elbow"] = shoulder + 0.43 * (tip - shoulder)
        out[f"{name}_wrist"] = shoulder + 0.78 * (tip - shoulder)
        foot = band(0.0, 0.05, side)
        shin = mid(band(0.08, 0.16, side), torso)
        fx = float(np.median(foot[:, 0])) if len(foot) else cx + side * 0.06 * h
        if len(foot):
            faces_back += 1 if float(np.median(foot[:, 2])) < shin[2] - 0.004 * h else -1
        ankle = np.array([fx, lo[1] + 0.05 * h, shin[2]])
        hip = np.array(
            [cx + side * float(np.clip(abs(fx - cx) * 0.7, 0.04 * h, 0.075 * h)), lo[1] + 0.5 * h, torso[2]]
        )
        knee_z = mid(band(0.25, 0.31, side), (hip + ankle) / 2)[2]
        out[f"{name}_hip"] = hip
        out[f"{name}_knee"] = np.array([(hip[0] + ankle[0]) / 2, lo[1] + 0.28 * h, knee_z])
        out[f"{name}_ankle"] = ankle
    if faces_back > 0:  # the feet point toward -Z: the figure faces away, so its left is at -X
        for part in SIDE_MARKERS:
            out[f"left_{part}"], out[f"right_{part}"] = out[f"right_{part}"], out[f"left_{part}"]
    inv = np.linalg.inv(m)
    return clean_markers({k: (inv @ p).tolist() for k, p in out.items()})


# -- weights ---------------------------------------------------------------------------------------
def solid_grid(verts: Any, tris: Any, res: int = GRID) -> tuple[BoolArray, F64, float]:
    """The model as filled voxels: (solid[x,y,z], origin, voxel size)."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    h = float(max((hi - lo).max(), 1e-9)) / res
    origin = lo - 2 * h
    shape = tuple(int(n) for n in np.ceil((hi - lo) / h).astype(int) + 5)
    surface = np.zeros(shape, dtype=bool)

    def mark(points: np.ndarray[Any, Any]) -> None:
        idx = np.floor((points - origin) / h).astype(np.int64)
        np.clip(idx, 0, np.array(shape) - 1, out=idx)
        surface[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    edge = np.maximum.reduce(
        [np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)]
    )
    steps = np.minimum(np.ceil(edge / (0.6 * h)).astype(np.int64), 96)
    mark(v)
    mark((a + b + c) / 3)
    for n in np.unique(steps[steps > 1]):  # bigger triangles: a grid of points across each
        sel = steps == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, w = i[keep] / n, j[keep] / n
        for s in range(0, int(sel.sum()), 20_000):
            aa, bb, cc = a[sel][s : s + 20_000], b[sel][s : s + 20_000], c[sel][s : s + 20_000]
            pts = (
                aa[:, None] * (1 - u - w)[None, :, None]
                + bb[:, None] * u[None, :, None]
                + cc[:, None] * w[None, :, None]
            )
            mark(pts.reshape(-1, 3))
    solid: BoolArray = ndimage.binary_fill_holes(surface)
    return solid, origin, h


_HALF_OFFSETS = [
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)
]


def _graph(solid: BoolArray, h: float) -> tuple[Any, np.ndarray[Any, Any]]:
    ids = np.full(solid.shape, -1, dtype=np.int64)
    n = int(solid.sum())
    ids[solid] = np.arange(n)
    rows, cols, data = [], [], []
    sx, sy, sz = solid.shape
    for dx, dy, dz in _HALF_OFFSETS:
        src = (
            slice(max(0, -dx), sx - max(0, dx)),
            slice(max(0, -dy), sy - max(0, dy)),
            slice(max(0, -dz), sz - max(0, dz)),
        )
        dst = (
            slice(max(0, dx), sx - max(0, -dx)),
            slice(max(0, dy), sy - max(0, -dy)),
            slice(max(0, dz), sz - max(0, -dz)),
        )
        both = solid[src] & solid[dst]
        r, c = ids[src][both], ids[dst][both]
        rows.append(r)
        cols.append(c)
        data.append(np.full(len(r), h * float(np.sqrt(dx * dx + dy * dy + dz * dz)), dtype=np.float32))
    g = sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    return g, ids


def _segment_distance(points: np.ndarray[Any, Any], a: F64, b: F64) -> np.ndarray[Any, Any]:
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    out: np.ndarray[Any, Any] = np.linalg.norm(points - (a + t[:, None] * ab), axis=1)
    return out


def bind(verts: Any, tris: Any, skel: Skeleton, res: int = GRID, falloff: float = FALLOFF) -> tuple[Any, F32]:
    """Skin weights for every vertex: (joints (N,4), weights (N,4))."""
    v = np.asarray(verts, dtype=np.float64)
    solid, origin, h = solid_grid(v, tris, res)
    graph, ids = _graph(solid, h)
    centres = (np.argwhere(solid) + 0.5) * h + origin  # node order = ids order (C order of argwhere)
    tree = cKDTree(centres)
    kids = skel.children()
    owners = [j for j in range(skel.count) if kids[j]]  # joints that carry a bone
    n = len(centres)
    dist = np.full((n, len(owners)), np.inf, dtype=np.float32)
    straight = np.full((n, len(owners)), np.inf, dtype=np.float32)
    shape = np.array(solid.shape)
    for b, j in enumerate(owners):
        seeds: set[int] = set()
        for c in kids[j]:
            p0, p1 = skel.positions[j], skel.positions[c]
            count = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / (0.5 * h))) + 1)
            pts = p0 + np.linspace(0.0, 1.0, count)[:, None] * (p1 - p0)
            cell = np.floor((pts - origin) / h).astype(np.int64)
            inside = ((cell >= 0) & (cell < shape)).all(axis=1)
            node = np.full(len(pts), -1, dtype=np.int64)
            node[inside] = ids[cell[inside, 0], cell[inside, 1], cell[inside, 2]]
            off = node < 0  # a stretch of bone outside the body starts from the nearest solid voxel
            if off.any():
                node[off] = tree.query(pts[off])[1]
            seeds.update(int(k) for k in node)
            straight[:, b] = np.minimum(straight[:, b], _segment_distance(centres, p0, p1))
        d = csgraph.dijkstra(graph, directed=False, indices=sorted(seeds), min_only=True)
        dist[:, b] = d
    lost = ~np.isfinite(dist).any(axis=1)  # loose pieces no bone passes through: straight-line distance
    dist[lost] = straight[lost]
    floor = 0.5 * h
    nearest = np.maximum(dist.min(axis=1, keepdims=True), floor)
    w = (nearest / np.maximum(dist, floor)) ** falloff
    w[~np.isfinite(dist)] = 0.0
    w /= w.sum(axis=1, keepdims=True)
    # soften voxel steps: two rounds of averaging with the neighbours
    deg = np.asarray((graph + graph.T).astype(bool).sum(axis=1)).ravel()
    adj = (graph + graph.T).astype(bool).astype(np.float32)
    for _ in range(2):
        w = 0.5 * w + 0.5 * (adj @ w) / np.maximum(deg, 1)[:, None]
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    # weights at the vertices: trilinear in the voxel grid (cells outside the body copy the nearest inside)
    near = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    node_of = ids[near[0], near[1], near[2]]
    coords = ((v - origin) / h - 0.5).T
    table = np.empty((len(v), len(owners)), dtype=np.float32)
    for b in range(len(owners)):
        table[:, b] = ndimage.map_coordinates(w[:, b][node_of], coords, order=1, mode="nearest")
    idx, val = top_weights(table, 4)
    return np.asarray(owners, dtype=np.int32)[idx], val


def build_rig(verts: Any, tris: Any, markers: dict[str, Any]) -> Rig:
    spec = clean_markers(markers)
    skel = skeleton_from_markers(spec)
    joints, weights = bind(verts, tris, skel)
    return Rig(skel, joints, weights, source="placed", spec=spec)
