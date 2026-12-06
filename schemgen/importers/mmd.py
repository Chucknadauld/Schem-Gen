"""MikuMikuDance models: `.pmx` (2.0 / 2.1) and the older `.pmd`, with their textures.

MMD is left-handed with texture rows from the top: Z and V are flipped (and the winding turned)
so the model faces the viewer the right way round. Skeletons, morphs and physics are not read;
MMD's outlines are drawn by its shader, so there is no outline shell to remove."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .fbx import _find_texture

_INT = {1: "<b", 2: "<h", 4: "<i"}
_UINT = {1: "<B", 2: "<H", 4: "<i"}


class _Reader:
    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def take(self, fmt: str) -> Any:
        v = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def skip(self, n: int) -> None:
        self.pos += n

    def array(self, dtype: Any, count: int) -> np.ndarray[Any, Any]:
        a = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += a.nbytes
        return a


def _load_texture(
    name: str, model_dir: Path, cache: dict[str, Any], warnings: list[str], missing: list[str]
) -> Any:
    name = name.split("*")[0].strip()  # "tex.png*sphere.sph": the sphere map is a shading effect
    if not name or name.lower().endswith((".sph", ".spa")):
        return None
    if name in cache:
        return cache[name]
    found = _find_texture([name], model_dir)
    img = None
    if found is None:
        missing.append(Path(name.replace("\\", "/")).name)
    else:
        try:
            with Image.open(found) as im:
                img = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        except Exception:  # noqa: BLE001 — e.g. an unusual .dds: the material keeps its colour
            warnings.append(f"could not read texture {found.name}; its colour is used")
    cache[name] = img
    return img


def _finish(
    path: Path,
    pos: np.ndarray[Any, Any],
    uv: np.ndarray[Any, Any],
    idx: np.ndarray[Any, Any],
    mats: list[tuple[str, np.ndarray[Any, Any], str, int]],
    warnings: list[str],
) -> Mesh:
    """mats: (name, diffuse rgba, texture file, index count) in face order."""
    missing: list[str] = []
    cache: dict[str, Any] = {}
    tris = idx[: len(idx) // 3 * 3].reshape(-1, 3).astype(np.int64)
    ok = (tris >= 0).all(axis=1) & (tris < len(pos)).all(axis=1)
    tri_mat = np.zeros(len(tris), dtype=np.int32)
    names: list[str] = []
    materials: dict[str, Material] = {}
    start = 0
    for name, diffuse, tex, count in mats:
        n_tri = count // 3
        img = _load_texture(tex, path.parent, cache, warnings, missing) if tex else None
        key = name or f"material {len(names)}"
        while key in materials:
            key += "_"
        materials[key] = TexturedMaterial(image=img) if img is not None else SolidMaterial(diffuse)
        names.append(key)
        tri_mat[start : start + n_tri] = len(names) - 1
        start += n_tri
    if not names:
        names, materials = ["model"], {"model": SolidMaterial(np.array([0.8, 0.8, 0.8, 1.0], np.float32))}
    tris, tri_mat = tris[ok], tri_mat[ok]
    # left-handed → right-handed: mirror Z and turn the winding; texture rows count from the top
    verts = pos.astype(np.float32) * np.array([1, 1, -1], dtype=np.float32)
    tris = tris[:, ::-1]
    uvs = uv.astype(np.float32).copy()
    uvs[:, 1] = 1.0 - uvs[:, 1]
    return Mesh(
        verts=verts,
        tris=tris.astype(np.int32),
        tri_material=tri_mat,
        material_names=names,
        materials=materials,
        tri_uvs=uvs[tris],
        warnings=warnings,
        missing_files=list(dict.fromkeys(missing)),
    )


def load_pmx(path: str | Path) -> Mesh:
    path = Path(path)
    r = _Reader(path.read_bytes())
    if r.data[:4] != b"PMX ":
        raise ValueError(f"{path.name} is not a PMX file")
    r.skip(4)
    version = r.take("<f")
    if version < 2.0 - 1e-6:
        raise ValueError(f"{path.name}: PMX version {version:g} is not supported")
    n_globals = r.take("<B")
    g = list(r.array("<u1", n_globals))
    enc = "utf-16-le" if g[0] == 0 else "utf-8"
    extra_uv, vsize, tsize, bsize = int(g[1]), int(g[2]), int(g[3]), int(g[5])

    def text() -> str:
        n = r.take("<i")
        s = r.data[r.pos : r.pos + n].decode(enc, "replace")
        r.skip(n)
        return s

    for _ in range(4):  # model name (local, English), comment (local, English)
        text()
    nv = r.take("<i")
    pos = np.zeros((nv, 3), dtype=np.float32)
    uv = np.zeros((nv, 2), dtype=np.float32)
    deform_sizes = {0: bsize, 1: 2 * bsize + 4, 2: 4 * bsize + 16, 3: 2 * bsize + 4 + 36, 4: 4 * bsize + 16}
    for i in range(nv):
        vals = struct.unpack_from("<8f", r.data, r.pos)
        pos[i] = vals[:3]
        uv[i] = vals[6:8]
        r.skip(32 + 16 * extra_uv)
        kind = r.take("<B")
        if kind not in deform_sizes:
            raise ValueError(f"{path.name}: unknown vertex weight type {kind}")
        r.skip(deform_sizes[kind] + 4)  # weights, then edge scale
    ni = r.take("<i")
    idx = r.array(_UINT[vsize], ni).astype(np.int64)
    textures = [text() for _ in range(r.take("<i"))]
    mats: list[tuple[str, np.ndarray[Any, Any], str, int]] = []
    for _ in range(r.take("<i")):
        name = text()
        text()  # English name
        diffuse = np.clip(np.array(r.take("<4f"), dtype=np.float32), 0.0, 1.0)
        r.skip(12 + 4 + 12 + 1 + 16 + 4)  # specular, power, ambient, flags, edge colour, edge size
        tex = r.take(_INT[tsize])
        r.take(_INT[tsize])  # sphere map
        r.skip(1)  # sphere mode
        shared_toon = r.take("<B")
        r.skip(1 if shared_toon else tsize)
        text()  # memo
        count = r.take("<i")
        tex_name = textures[tex] if 0 <= tex < len(textures) else ""
        mats.append((name, diffuse, tex_name, count))
    return _finish(path, pos, uv, idx, mats, [])


def load_pmd(path: str | Path) -> Mesh:
    path = Path(path)
    r = _Reader(path.read_bytes())
    if r.data[:3] != b"Pmd":
        raise ValueError(f"{path.name} is not a PMD file")
    r.skip(3 + 4 + 20 + 256)  # magic, version, name, comment
    nv = r.take("<I")
    rec = r.array(np.dtype([("pos", "<f4", 3), ("n", "<f4", 3), ("uv", "<f4", 2), ("rest", "V6")]), nv)
    ni = r.take("<I")
    idx = r.array("<u2", ni).astype(np.int64)
    mats: list[tuple[str, np.ndarray[Any, Any], str, int]] = []
    for i in range(r.take("<I")):
        rgb = r.take("<3f")
        alpha = r.take("<f")
        r.skip(4 + 12 + 12 + 1 + 1)  # specularity, specular, ambient, toon, edge
        count = r.take("<I")
        raw = r.data[r.pos : r.pos + 20].split(b"\x00")[0]
        r.skip(20)
        tex = raw.decode("shift_jis", "replace")
        diffuse = np.clip(np.array([*rgb, alpha], dtype=np.float32), 0.0, 1.0)
        mats.append((f"material {i}", diffuse, tex, count))
    return _finish(path, rec["pos"], rec["uv"], idx, mats, [])
