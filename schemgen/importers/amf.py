"""AMF importer (Additive Manufacturing File: XML, sometimes zipped) with its colours.

Colour per triangle, most specific first: the triangle's, its corners' (vertex colours), its
volume's, the volume's material's, the object's. Constellations place several objects. AMF is
Z-up (the print bed); it comes in standing up (Y-up)."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from ..mesh import Mesh
from .trimesh_generic import colours_to_materials

GREY = (0.8, 0.8, 0.8, 1.0)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _kids(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def _kid(el: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in el if _local(c.tag) == name), None)


def _num(el: ET.Element | None, name: str, default: float = 0.0) -> float:
    c = _kid(el, name) if el is not None else None
    try:
        return float(c.text) if c is not None and c.text else default
    except ValueError:
        return default


def _colour(el: ET.Element | None) -> tuple[float, float, float, float] | None:
    c = _kid(el, "color") if el is not None else None
    if c is None:
        return None
    rgba = (_num(c, "r", 0.8), _num(c, "g", 0.8), _num(c, "b", 0.8), _num(c, "a", 1.0))
    return tuple(float(np.clip(x, 0.0, 1.0)) for x in rgba)  # type: ignore[return-value]


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray[Any, Any]:
    x, y, z = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    out: np.ndarray[Any, Any] = mz @ my @ mx
    return out


def _read(path: Path) -> bytes:
    data = path.read_bytes()
    if data[:2] == b"PK":  # a zipped AMF: the .amf inside
        with zipfile.ZipFile(path) as zf:
            inner = next((n for n in zf.namelist() if n.lower().endswith(".amf")), None) or zf.namelist()[0]
            return zf.read(inner)
    return data


def load_amf(path: str | Path) -> Mesh:
    path = Path(path)
    try:
        root = ET.fromstring(_read(path))
    except (ET.ParseError, zipfile.BadZipFile, IndexError) as exc:
        raise ValueError(f"{path.name} is not a readable AMF file ({exc})") from exc
    materials = {str(m.get("id")): _colour(m) for m in _kids(root, "material")}
    objects = {str(o.get("id")): o for o in _kids(root, "object")}
    placements: list[tuple[str, np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
    for con in _kids(root, "constellation"):
        for inst in _kids(con, "instance"):
            r = _rotation(_num(inst, "rx"), _num(inst, "ry"), _num(inst, "rz"))
            t = np.array([_num(inst, "deltax"), _num(inst, "deltay"), _num(inst, "deltaz")])
            placements.append((str(inst.get("objectid")), r, t))
    if not placements:
        placements = [(oid, np.eye(3), np.zeros(3)) for oid in objects]

    all_v: list[np.ndarray[Any, Any]] = []
    all_t: list[np.ndarray[Any, Any]] = []
    all_c: list[np.ndarray[Any, Any]] = []
    offset = 0
    for oid, rot, move in placements:
        obj = objects.get(oid)
        mesh = _kid(obj, "mesh") if obj is not None else None
        if obj is None or mesh is None:
            continue
        obj_col = _colour(obj)
        vs = _kid(mesh, "vertices")
        vert_els = _kids(vs, "vertex") if vs is not None else []
        coords = np.array(
            [
                (_num(c, "x"), _num(c, "y"), _num(c, "z"))
                for c in (_kid(v, "coordinates") for v in vert_els)
                if c is not None
            ],
            dtype=np.float64,
        ).reshape(-1, 3)
        vcols = [_colour(v) for v in vert_els]
        for vol in _kids(mesh, "volume"):
            vol_col = _colour(vol) or materials.get(str(vol.get("materialid"))) or obj_col or GREY
            tris: list[tuple[int, int, int]] = []
            cols: list[list[tuple[float, float, float, float]]] = []
            for tri in _kids(vol, "triangle"):
                idx = (int(_num(tri, "v1")), int(_num(tri, "v2")), int(_num(tri, "v3")))
                if max(idx) >= len(coords) or min(idx) < 0:
                    continue
                tris.append(idx)
                own = _colour(tri)
                if own is not None:
                    cols.append([own] * 3)
                else:
                    cols.append([vcols[i] or vol_col for i in idx])
            if not tris:
                continue
            all_t.append(np.array(tris, dtype=np.int64) + offset)
            all_c.append(np.array(cols, dtype=np.float32))
        v = coords @ rot.T + move
        all_v.append(np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1))  # Z-up → Y-up
        offset += len(coords)
    if not all_t:
        raise ValueError(f"{path.name}: no triangles in this AMF file")
    names, mats, tri_mat, uvs = colours_to_materials(np.concatenate(all_c))
    return Mesh(
        verts=np.concatenate(all_v).astype(np.float32),
        tris=np.concatenate(all_t).astype(np.int32),
        tri_material=tri_mat,
        material_names=names,
        materials=mats,
        tri_uvs=uvs,
    )
