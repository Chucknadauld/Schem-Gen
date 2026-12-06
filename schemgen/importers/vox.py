"""MagicaVoxel `.vox` importer → VoxelGrid (the file is already voxels, so no voxelisation).

Supports SIZE/XYZI/RGBA chunks and the scene graph (nTRN translations, nGRP, nSHP) of the
0.99+ format; rotations in `_r` are ignored with a warning. MagicaVoxel is Z-up: a voxel at
(x, y, z) becomes Minecraft (x, z, −y).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from .._types import AnyArray
from ..voxelgrid import VoxelGrid


def _read_dict(data: bytes, pos: int) -> tuple[dict[str, str], int]:
    (n,) = struct.unpack_from("<i", data, pos)
    pos += 4
    out = {}
    for _ in range(n):
        (kl,) = struct.unpack_from("<i", data, pos)
        pos += 4
        k = data[pos : pos + kl].decode("latin-1")
        pos += kl
        (vl,) = struct.unpack_from("<i", data, pos)
        pos += 4
        v = data[pos : pos + vl].decode("latin-1")
        pos += vl
        out[k] = v
    return out, pos


def parse_vox(
    data: bytes,
) -> tuple[list[tuple[tuple[int, int, int], AnyArray]], AnyArray, dict[int, Any], list[str]]:
    """Return (models [(size, xyzi (N,4) uint8)], palette (256,4) uint8, nodes, warnings)."""
    if data[:4] != b"VOX ":
        raise ValueError("not a MagicaVoxel .vox file")
    pos = 8
    models: list[tuple[tuple[int, int, int], AnyArray]] = []
    palette = np.zeros((256, 4), dtype=np.uint8)
    have_palette = False
    nodes: dict[int, Any] = {}
    pending_size: tuple[int, int, int] | None = None
    warnings: list[str] = []
    while pos + 12 <= len(data):
        cid = data[pos : pos + 4]
        n, _children = struct.unpack_from("<ii", data, pos + 4)
        body = data[pos + 12 : pos + 12 + n]
        pos += 12 + n
        if cid == b"MAIN":
            continue
        if cid == b"SIZE":
            sx, sy, sz = struct.unpack_from("<iii", body, 0)
            pending_size = (sx, sy, sz)
        elif cid == b"XYZI":
            (count,) = struct.unpack_from("<i", body, 0)
            xyzi = np.frombuffer(body, dtype=np.uint8, count=count * 4, offset=4).reshape(-1, 4).copy()
            models.append((pending_size or (256, 256, 256), xyzi))
        elif cid == b"RGBA":
            pal = np.frombuffer(body, dtype=np.uint8, count=256 * 4).reshape(256, 4)
            palette[1:] = pal[:255]  # colour index i uses RGBA entry i-1
            have_palette = True
        elif cid == b"nTRN":
            p = 0
            (nid,) = struct.unpack_from("<i", body, p)
            p += 4
            _attrs, p = _read_dict(body, p)
            child, _res, _layer, nframes = struct.unpack_from("<iiii", body, p)
            p += 16
            frames = []
            for _ in range(nframes):
                fr, p = _read_dict(body, p)
                frames.append(fr)
            nodes[nid] = {"type": "trn", "child": child, "frames": frames}
        elif cid == b"nGRP":
            p = 0
            (nid,) = struct.unpack_from("<i", body, p)
            p += 4
            _attrs, p = _read_dict(body, p)
            (nc,) = struct.unpack_from("<i", body, p)
            p += 4
            children = list(struct.unpack_from(f"<{nc}i", body, p))
            nodes[nid] = {"type": "grp", "children": children}
        elif cid == b"nSHP":
            p = 0
            (nid,) = struct.unpack_from("<i", body, p)
            p += 4
            _attrs, p = _read_dict(body, p)
            (nm,) = struct.unpack_from("<i", body, p)
            p += 4
            ids = []
            for _ in range(nm):
                (mid,) = struct.unpack_from("<i", body, p)
                p += 4
                _mattrs, p = _read_dict(body, p)
                ids.append(mid)
            nodes[nid] = {"type": "shp", "models": ids}
    if not have_palette:
        warnings.append(".vox has no RGBA palette chunk; using a grey ramp")
        ramp = np.linspace(0, 255, 256).astype(np.uint8)
        palette[:] = np.stack([ramp, ramp, ramp, np.full(256, 255, np.uint8)], axis=1)
    return models, palette, nodes, warnings


def _placements(nodes: dict[int, Any], models: int, warnings: list[str]) -> list[tuple[int, AnyArray]]:
    """(model id, translation) for every shape reached from node 0; identity when there is no graph."""
    if not nodes or 0 not in nodes:
        return [(i, np.zeros(3, dtype=np.int64)) for i in range(models)]
    out: list[tuple[int, AnyArray]] = []

    def visit(nid: int, t: AnyArray, depth: int) -> None:
        node = nodes.get(nid)
        if node is None or depth > 64:
            return
        if node["type"] == "trn":
            fr = node["frames"][0] if node["frames"] else {}
            if "_r" in fr and fr["_r"] not in ("4", "0"):
                warnings.append("vox: node rotations (_r) are ignored")
            tt = t.copy()
            if "_t" in fr:
                tt = tt + np.asarray([int(v) for v in fr["_t"].split()], dtype=np.int64)
            visit(node["child"], tt, depth + 1)
        elif node["type"] == "grp":
            for c in node["children"]:
                visit(c, t, depth + 1)
        elif node["type"] == "shp":
            for m in node["models"]:
                out.append((m, t))

    visit(0, np.zeros(3, dtype=np.int64), 0)
    return out or [(i, np.zeros(3, dtype=np.int64)) for i in range(models)]


def load_vox(path: str | Path) -> VoxelGrid:
    data = Path(path).read_bytes()
    models, palette, nodes, warnings = parse_vox(data)
    if not models:
        raise ValueError(f"{path}: no voxel models found")
    coords_all = []
    cols_all = []
    for mid, t in _placements(nodes, len(models), warnings):
        if mid >= len(models):
            continue
        size, xyzi = models[mid]
        if len(xyzi) == 0:
            continue
        centre = np.asarray(size, dtype=np.int64) // 2
        p = xyzi[:, :3].astype(np.int64) - centre + t  # MagicaVoxel: model centred on its node
        mc = np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)  # Z-up → Y-up
        coords_all.append(mc)
        cols_all.append(palette[xyzi[:, 3]].astype(np.float32) / 255.0)
    if not coords_all:
        raise ValueError(f"{path}: empty")
    coords = np.concatenate(coords_all)
    cols = np.concatenate(cols_all)
    grid = VoxelGrid.from_hits(coords, cols, "first")  # overlapping models: first wins
    if warnings:
        import logging

        for w in dict.fromkeys(warnings):
            logging.getLogger("schemgen").warning(w)
    return grid


def write_vox(grid: VoxelGrid, path: str | Path) -> Path:
    """Minimal .vox writer (one model up to 256³, palette = unique colours) for tests and round trips."""
    coords = grid.coords.astype(np.int64) - grid.bounds_min
    dims = grid.dims
    if dims.max() > 256:
        raise ValueError(".vox models are limited to 256 voxels per axis")
    cols = np.clip(np.rint(grid.colours * 255), 0, 255).astype(np.uint8)
    uniq, inverse = np.unique(cols, axis=0, return_inverse=True)
    if len(uniq) > 255:
        raise ValueError("too many unique colours for a .vox palette (max 255)")
    pal = np.zeros((256, 4), dtype=np.uint8)
    pal[: len(uniq)] = uniq
    # MC (x, y, z) → vox (x, -z, y); shift so everything is positive
    vx = coords[:, 0]
    vy = (dims[2] - 1) - coords[:, 2]
    vz = coords[:, 1]
    xyzi = np.stack([vx, vy, vz, inverse.reshape(-1) + 1], axis=1).astype(np.uint8)
    size = struct.pack("<iii", int(dims[0]), int(dims[2]), int(dims[1]))
    xyzi_body = struct.pack("<i", len(xyzi)) + xyzi.tobytes()
    rgba_body = pal.tobytes()

    def chunk(cid: bytes, body: bytes) -> bytes:
        return cid + struct.pack("<ii", len(body), 0) + body

    content = chunk(b"SIZE", size) + chunk(b"XYZI", xyzi_body) + chunk(b"RGBA", rgba_body)
    main = b"MAIN" + struct.pack("<ii", 0, len(content)) + content
    p = Path(path)
    p.write_bytes(b"VOX " + struct.pack("<i", 150) + main)
    return p


# the 6 faces of a unit cube at the origin: (neighbour step, 4 corners counter-clockwise from outside)
_FACES = [
    ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
    ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
    ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
]


def load_vox_mesh(path: str | Path) -> Any:
    """A `.vox` as a mesh of its voxels' outside faces, so it opens in the studio like any model
    (and can be resized there). At its own size it voxelises back to the same voxels."""
    from ..mesh import Mesh
    from .trimesh_generic import colours_to_materials

    grid = load_vox(path)
    coords = grid.coords.astype(np.int64)
    if not len(coords):
        raise ValueError(f"{path}: no voxels")
    lo = coords.min(axis=0) - 1
    c = coords - lo
    occupied = np.zeros(tuple(c.max(axis=0) + 2), dtype=bool)
    occupied[c[:, 0], c[:, 1], c[:, 2]] = True
    verts, cols = [], []
    for step, corners in _FACES:
        n = c + np.array(step)
        open_ = ~occupied[n[:, 0], n[:, 1], n[:, 2]]
        if not open_.any():
            continue
        base = coords[open_][:, None, :] + np.array(corners)[None]  # (k,4,3)
        quad = base[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
        verts.append(quad.reshape(-1, 3))
        col = grid.colours[open_]
        cols.append(np.repeat(col, 2, axis=0))
    v = np.concatenate(verts).astype(np.float32)
    tri_col = np.concatenate(cols).astype(np.float32)
    names, mats, tri_mat, uvs = colours_to_materials(np.repeat(tri_col[:, None, :], 3, axis=1))
    return Mesh(
        verts=v,
        tris=np.arange(len(v), dtype=np.int32).reshape(-1, 3),
        tri_material=tri_mat,
        material_names=names,
        materials=mats,
        tri_uvs=uvs,
    )
