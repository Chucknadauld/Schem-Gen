"""3D Studio `.3ds` importer: meshes, per-face materials, diffuse colours and texture maps.

3DS stores mesh vertices already placed in the scene (the keyframer's pivots are for animation),
so no node transforms are applied. It is Z-up; it comes in standing up (Y-up)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .fbx import _find_texture

MAIN, EDITOR, OBJECT, TRIMESH = 0x4D4D, 0x3D3D, 0x4000, 0x4100
VERTICES, FACES, FACE_MATERIAL, TEXCOORDS = 0x4110, 0x4120, 0x4130, 0x4140
MATERIAL, MAT_NAME, MAT_DIFFUSE, MAT_TRANSPARENCY, MAT_TEXMAP, MAP_FILE = (
    0xAFFF, 0xA000, 0xA020, 0xA050, 0xA200, 0xA300,
)  # fmt: skip
COLOR_F, COLOR_24, LIN_COLOR_24, LIN_COLOR_F, PERCENT_I, PERCENT_F = (
    0x0010, 0x0011, 0x0012, 0x0013, 0x0030, 0x0031,
)  # fmt: skip
GREY = np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)


def _chunks(data: bytes, start: int, end: int) -> list[tuple[int, int, int]]:
    """(id, data start, chunk end) of the chunks between start and end."""
    out = []
    pos = start
    while pos + 6 <= end:
        cid, length = struct.unpack_from("<HI", data, pos)
        if length < 6 or pos + length > end:
            break
        out.append((cid, pos + 6, pos + length))
        pos += length
    return out


def _cstr(data: bytes, pos: int) -> tuple[str, int]:
    stop = data.find(b"\x00", pos)
    if stop < 0:
        stop = len(data)
    return data[pos:stop].decode("latin-1"), stop + 1


def _colour(data: bytes, start: int, end: int) -> np.ndarray[Any, Any] | None:
    found: dict[int, np.ndarray[Any, Any]] = {}
    for cid, s, _e in _chunks(data, start, end):
        if cid in (COLOR_24, LIN_COLOR_24):
            found[cid] = np.frombuffer(data, dtype=np.uint8, count=3, offset=s).astype(np.float32) / 255.0
        elif cid in (COLOR_F, LIN_COLOR_F):
            found[cid] = np.array(struct.unpack_from("<3f", data, s), dtype=np.float32)
    for cid in (COLOR_24, COLOR_F, LIN_COLOR_24, LIN_COLOR_F):  # the gamma-corrected one first
        if cid in found:
            out: np.ndarray[Any, Any] = np.clip(found[cid], 0.0, 1.0)
            return out
    return None


def _percent(data: bytes, start: int, end: int) -> float | None:
    for cid, s, _e in _chunks(data, start, end):
        if cid == PERCENT_I:
            return float(struct.unpack_from("<h", data, s)[0]) / 100.0
        if cid == PERCENT_F:
            return float(struct.unpack_from("<f", data, s)[0]) / 100.0
    return None


def load_3ds(path: str | Path) -> Mesh:
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 6 or struct.unpack_from("<H", data, 0)[0] != MAIN:
        raise ValueError(f"{path.name} is not a 3DS file")
    warnings: list[str] = []
    missing: list[str] = []
    mats: dict[str, tuple[np.ndarray[Any, Any], str | None]] = {}  # name → (rgba, texture file)
    meshes: list[
        tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any] | None, list[str]]
    ] = []

    main_end = min(len(data), struct.unpack_from("<I", data, 2)[0])
    for cid, s, e in _chunks(data, 6, main_end):
        if cid != EDITOR:
            continue
        for cid2, s2, e2 in _chunks(data, s, e):
            if cid2 == MATERIAL:
                name, rgba, tex = "", GREY.copy(), None
                for cid3, s3, e3 in _chunks(data, s2, e2):
                    if cid3 == MAT_NAME:
                        name = _cstr(data, s3)[0]
                    elif cid3 == MAT_DIFFUSE:
                        c = _colour(data, s3, e3)
                        if c is not None:
                            rgba[:3] = c
                    elif cid3 == MAT_TRANSPARENCY:
                        t = _percent(data, s3, e3)
                        if t is not None:
                            rgba[3] = float(np.clip(1.0 - t, 0.0, 1.0))
                    elif cid3 == MAT_TEXMAP:
                        for cid4, s4, _e4 in _chunks(data, s3, e3):
                            if cid4 == MAP_FILE:
                                tex = _cstr(data, s4)[0] or None
                mats[name] = (rgba, tex)
            elif cid2 == OBJECT:
                _name, body = _cstr(data, s2)
                for cid3, s3, e3 in _chunks(data, body, e2):
                    if cid3 != TRIMESH:
                        continue
                    verts = np.zeros((0, 3))
                    faces = np.zeros((0, 3), dtype=np.int64)
                    uvs = None
                    face_mat: list[str] = []
                    for cid4, s4, e4 in _chunks(data, s3, e3):
                        if cid4 == VERTICES:
                            (n,) = struct.unpack_from("<H", data, s4)
                            verts = np.frombuffer(data, dtype="<f4", count=n * 3, offset=s4 + 2).reshape(n, 3)
                        elif cid4 == TEXCOORDS:
                            (n,) = struct.unpack_from("<H", data, s4)
                            uvs = np.frombuffer(data, dtype="<f4", count=n * 2, offset=s4 + 2).reshape(n, 2)
                        elif cid4 == FACES:
                            (n,) = struct.unpack_from("<H", data, s4)
                            raw = np.frombuffer(data, dtype="<u2", count=n * 4, offset=s4 + 2).reshape(n, 4)
                            faces = raw[:, :3].astype(np.int64)
                            face_mat = [""] * n
                            for cid5, s5, _e5 in _chunks(data, s4 + 2 + n * 8, e4):
                                if cid5 == FACE_MATERIAL:
                                    mname, p = _cstr(data, s5)
                                    (k,) = struct.unpack_from("<H", data, p)
                                    for f in np.frombuffer(data, dtype="<u2", count=k, offset=p + 2):
                                        if f < n:
                                            face_mat[int(f)] = mname
                    if len(faces) and len(verts) and faces.max() < len(verts):
                        if uvs is not None and len(uvs) != len(verts):
                            uvs = None
                        meshes.append((verts.astype(np.float64), faces, uvs, face_mat))
    if not meshes:
        raise ValueError(f"{path.name}: no meshes in this 3DS file")

    names: list[str] = []
    materials: dict[str, Material] = {}

    def material_index(mname: str, has_uv: bool) -> int:
        rgba, tex = mats.get(mname, (GREY, None))
        key = (mname or "default") + ("" if (tex and has_uv) else " (colour)" if tex else "")
        if key in materials:
            return names.index(key)
        mat: Material = SolidMaterial(rgba.astype(np.float32))
        if tex and has_uv:
            found = _find_texture([tex], path.parent)
            if found is None:
                missing.append(tex)
            else:
                try:
                    with Image.open(found) as im:
                        mat = TexturedMaterial(image=np.asarray(im.convert("RGBA"), dtype=np.uint8))
                except Exception:  # noqa: BLE001
                    warnings.append(f"could not read texture {found.name}")
        materials[key] = mat
        names.append(key)
        return len(names) - 1

    all_v, all_t, all_uv, all_m = [], [], [], []
    offset = 0
    any_uv = False
    for verts, faces, uvs, face_mat in meshes:
        v = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1)  # Z-up → Y-up
        all_v.append(v)
        all_t.append(faces + offset)
        all_m.append(np.array([material_index(m, uvs is not None) for m in face_mat], dtype=np.int32))
        if uvs is not None:
            any_uv = True
            all_uv.append(uvs[faces].astype(np.float32))
        else:
            all_uv.append(np.zeros((len(faces), 3, 2), dtype=np.float32))
        offset += len(verts)
    return Mesh(
        verts=np.concatenate(all_v).astype(np.float32),
        tris=np.concatenate(all_t).astype(np.int32),
        tri_material=np.concatenate(all_m),
        material_names=names,
        materials=materials,
        tri_uvs=np.concatenate(all_uv) if any_uv else None,
        warnings=warnings,
        missing_files=list(dict.fromkeys(missing)),
    )
