"""Wavefront OBJ (+MTL) importer. Port of v1 `obj_importer.ts`, plus MTL parsing which v1 left to the UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .materials import parse_colour, textured_or_fallback

DEFAULT_MATERIAL = "DEFAULT_UNASSIGNED"
VERTEX_COLOUR_MATERIAL = "vertex colours"
MAX_BAKE_TEXELS = 16_000_000  # 4 per triangle up to here (exact blends), then 1 (≈64 MB at most)


def _parse_index(token: str, count: int) -> int:
    """OBJ indices are 1-based; negative indices are relative to the end of the current list."""
    i = int(token)
    return i - 1 if i > 0 else count + i


def load_obj(path: str | Path) -> Mesh:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if "�" in text:
        raise ValueError(f"{path}: invalid text encoding (expected UTF-8/ASCII OBJ)")

    verts: list[list[float]] = []
    vcols: list[list[float]] = []
    uvs: list[list[float]] = []
    normals: list[list[float]] = []
    # per-corner index triples (vertex, uv, normal) with -1 for "absent"
    corners: list[tuple[int, int, int]] = []
    tri_mat: list[int] = []
    mtllibs: list[str] = []
    material_names: list[str] = [DEFAULT_MATERIAL]
    mat_index = {DEFAULT_MATERIAL: 0}
    current = 0

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] == "#":
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(parts) >= 7:  # `v x y z r g b`: per-vertex colour (Blender, Tripo, MeshLab, …)
                vcols.append([float(parts[4]), float(parts[5]), float(parts[6])])
        elif tag == "vt" and len(parts) >= 3:
            uvs.append([float(parts[1]), float(parts[2])])
        elif tag == "vn" and len(parts) >= 4:
            normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "f":
            pts: list[tuple[int, int, int]] = []
            for tok in parts[1:]:
                fields = tok.split("/")
                if len(fields) > 3:
                    raise ValueError(f"{path}: invalid face data {tok!r} ({len(fields)} fields)")
                vi = _parse_index(fields[0], len(verts))
                ti = _parse_index(fields[1], len(uvs)) if len(fields) > 1 and fields[1] else -1
                ni = _parse_index(fields[2], len(normals)) if len(fields) > 2 and fields[2] else -1
                if len(fields) == 1:
                    # v1: 'f 1 2 3' reuses the position index for uv/normal if those exist
                    ti = vi if vi < len(uvs) else -1
                    ni = vi if vi < len(normals) else -1
                pts.append((vi, ti, ni))
            if len(pts) < 3:
                continue
            for i in range(1, len(pts) - 1):  # fan triangulation
                corners.extend((pts[0], pts[i], pts[i + 1]))
                tri_mat.append(current)
        elif tag == "usemtl":
            name = line[len("usemtl") :].strip() or DEFAULT_MATERIAL
            if name not in mat_index:
                mat_index[name] = len(material_names)
                material_names.append(name)
            current = mat_index[name]
        elif tag == "mtllib":
            mtllibs.extend(line[len("mtllib") :].strip().split())

    if not verts:
        raise ValueError(f"{path}: no vertices loaded")
    if not corners:
        raise ValueError(f"{path}: no triangles loaded")

    v = np.asarray(verts, dtype=np.float32)
    if not np.isfinite(v).all():
        raise ValueError(f"{path}: found NaN in vertex data")
    c = np.asarray(corners, dtype=np.int64).reshape(-1, 3, 3)  # (M,3,[v,t,n])
    tris = c[:, :, 0].astype(np.int32)
    if tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError(f"{path}: face references a vertex index out of range")

    tri_uvs: F32 | None = None
    if uvs:
        uv_idx = c[:, :, 1]
        uv_arr = np.asarray(uvs, dtype=np.float32)
        uv_valid = (uv_idx >= 0) & (uv_idx < len(uvs))
        tri_uvs = np.zeros((len(tris), 3, 2), dtype=np.float32)
        tri_uvs[uv_valid] = uv_arr[uv_idx[uv_valid]]
    tri_normals: F32 | None = None
    if normals:
        n_idx = c[:, :, 2]
        n_arr = np.asarray(normals, dtype=np.float32)
        n_valid = (n_idx >= 0) & (n_idx < len(normals))
        if bool(n_valid.all()):
            tri_normals = n_arr[n_idx]
        # otherwise: mixed; missing corners fall back to the face normal via corner_normals()

    warnings: list[str] = []
    missing: list[str] = []
    materials: dict[str, Material] = {}
    for lib in mtllibs:
        lib_path = path.parent / lib
        if not lib_path.exists():
            warnings.append(f"mtllib {lib!r} not found next to {path.name}")
            missing.append(lib)
            continue
        materials.update(load_mtl(lib_path, warnings, missing, path.parent))

    tri_material = np.asarray(tri_mat, dtype=np.int32)
    if vcols and len(vcols) == len(verts):
        # faces without a real material take the colours painted on their corners
        undefined = [i for i, n in enumerate(material_names) if n not in materials]
        sel = np.isin(tri_material, undefined)
        if sel.any():
            material_names.append(VERTEX_COLOUR_MATERIAL)
            tri_material[sel] = len(material_names) - 1
            mat, sel_uvs = bake_vertex_colours(np.asarray(vcols, dtype=np.float32), tris[sel])
            materials[VERTEX_COLOUR_MATERIAL] = mat
            if tri_uvs is None:
                tri_uvs = np.zeros((len(tris), 3, 2), dtype=np.float32)
            tri_uvs[sel] = sel_uvs

    mesh = Mesh(
        verts=v,
        tris=tris,
        tri_material=tri_material,
        material_names=material_names,
        materials=materials,
        tri_uvs=tri_uvs,
        tri_normals=tri_normals,
        warnings=warnings,
        missing_files=list(dict.fromkeys(missing)),
    )
    if normals and tri_normals is None:
        mesh.warnings.append("Some faces lack normal indices; face normals are used for them")
    return mesh


def bake_vertex_colours(vcols: F32, tris: np.ndarray[Any, Any]) -> tuple[TexturedMaterial, F32]:
    """Per-vertex colours → (texture, per-corner UVs), so they go through the normal texture
    sampling. Each triangle gets a 2×2 texel patch: corners A, B, C at three texels and the fourth
    set to B + C − A, which makes bilinear sampling inside the triangle exactly the linear blend of
    its corner colours. Very dense meshes (where a triangle is far smaller than a block) get one
    texel each, the mean of their corners, to keep the texture small."""
    n = len(tris)
    col = vcols if vcols.max(initial=0.0) > 1.0 else vcols * 255.0  # 0..1 floats or 0..255 ints
    corner = np.clip(col[tris], 0.0, 255.0)  # (n,3,3)
    step = 2 if 4 * n <= MAX_BAKE_TEXELS else 1
    cols = max(1, int(np.ceil(np.sqrt(n))))
    rows = max(1, -(-n // cols))
    w, h = cols * step, rows * step
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[..., 3] = 255
    k = np.arange(n)
    bx, by = (k % cols) * step, (k // cols) * step
    uv = np.empty((n, 3, 2), dtype=np.float64)
    if step == 2:
        # B + C − A can leave 0..255 for very different corner colours and has to be clamped;
        # pick, per triangle, the corner to sit opposite the fourth texel that clamps least
        clamp = np.stack(
            [
                np.abs(d - np.clip(d, 0.0, 255.0)).sum(axis=1)
                for r in range(3)
                for d in [corner[:, (r + 1) % 3] + corner[:, (r + 2) % 3] - corner[:, r]]
            ],
            axis=1,
        )
        rot = clamp.argmin(axis=1)  # corner `rot` → texel (0,0), the next → (1,0), the last → (0,1)
        a = corner[k, rot]
        b = corner[k, (rot + 1) % 3]
        c = corner[k, (rot + 2) % 3]
        img[by, bx, :3] = np.rint(a)
        img[by, bx + 1, :3] = np.rint(b)
        img[by + 1, bx, :3] = np.rint(c)
        img[by + 1, bx + 1, :3] = np.rint(np.clip(b + c - a, 0.0, 255.0))
        patch_x = np.stack([bx, bx + 1, bx], axis=1)  # texel of rotated corner 0, 1, 2
        patch_y = np.stack([by, by, by + 1], axis=1)
        slot = (np.arange(3)[None, :] - rot[:, None]) % 3  # original corner j sits in slot (j − rot)
        xs = np.take_along_axis(patch_x, slot, axis=1)
        ys = np.take_along_axis(patch_y, slot, axis=1)
    else:
        img[by, bx, :3] = np.rint(corner.mean(axis=1))
        xs = np.repeat((bx + 0.5)[:, None], 3, axis=1)  # the texel's middle: no bleed from neighbours
        ys = np.repeat((by + 0.5)[:, None], 3, axis=1)
    # the sampler reads texel i at x = u·w = i (linear) and flips v
    uv[..., 0] = xs / w
    uv[..., 1] = 1.0 - ys / h
    interp: Literal["linear", "nearest"] = "linear" if step == 2 else "nearest"
    return TexturedMaterial(image=img, interpolation=interp, extension="clamp"), uv.astype(np.float32)


def load_mtl(
    path: Path, warnings: list[str], missing: list[str] | None = None, model_dir: Path | None = None
) -> dict[str, Material]:
    """Parse a .mtl file: `Kd` → solid colour, `map_Kd` → texture (with `d`/`Tr` alpha).
    Textures that are not there are added to `missing` (as paths relative to `model_dir`)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    result: dict[str, Material] = {}
    name: str | None = None
    kd: list[float] | None = None
    alpha = 1.0
    map_kd: str | None = None

    def flush() -> None:
        if name is None:
            return
        mat: Material
        if map_kd is not None:
            tex = path.parent / map_kd.replace("\\", "/")
            if not tex.exists() and missing is not None:
                try:
                    missing.append(tex.relative_to(model_dir or path.parent).as_posix())
                except ValueError:
                    missing.append(tex.name)
            mat = textured_or_fallback(tex, warnings, name)
            if isinstance(mat, TexturedMaterial) and alpha < 1.0:
                mat.transparency.mode = "constant"
                mat.transparency.alpha = alpha
        else:
            colour = parse_colour((kd or [0.8, 0.8, 0.8]) + [alpha])
            mat = SolidMaterial(colour)
        result[name] = mat

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] == "#":
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "newmtl":
            flush()
            name = line[len("newmtl") :].strip()
            kd, alpha, map_kd = None, 1.0, None
        elif tag == "Kd" and len(parts) >= 4:
            kd = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif tag == "d" and len(parts) >= 2:
            alpha = float(parts[1])
        elif tag == "Tr" and len(parts) >= 2:
            alpha = 1.0 - float(parts[1])
        elif tag == "map_Kd" and len(parts) >= 2:
            # options like `-s 1 1 1` may precede the filename; the filename is the tail
            toks = parts[1:]
            while toks and toks[0].startswith("-"):
                opt = toks.pop(0)
                nargs = {
                    "-s": 3,
                    "-o": 3,
                    "-t": 3,
                    "-mm": 2,
                    "-bm": 1,
                    "-clamp": 1,
                    "-blendu": 1,
                    "-blendv": 1,
                }.get(opt, 1)
                del toks[:nargs]
            if toks:
                map_kd = " ".join(toks)
    flush()
    return result
