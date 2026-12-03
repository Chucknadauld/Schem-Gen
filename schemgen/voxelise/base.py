"""Shared voxeliser machinery: constraint sizing, axis-aligned ray/triangle hits, colour sampling.

Port of v1 `base-voxeliser.ts`, `ray.ts`, `texture.ts`. v1 casts one ray per integer lattice
line and tests triangles one at a time; here every (triangle, lattice line) candidate pair is
evaluated at once with a vectorised Möller–Trumbore, which is the same hit set.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .._types import F32, F64, I64, AnyArray, BoolArray
from ..constants import MULTISAMPLE_COUNT
from ..mesh import AXES, MAGENTA, Mesh, SolidMaterial, TexturedMaterial

EPSILON = 1e-7


@dataclass
class VoxeliseSettings:
    algorithm: str = "ray"
    constraint_axis: str = "y"
    size: int = 80
    size_xyz: tuple[int, int, int] | None = None
    voxel_size: float | None = None
    multisample: bool = True
    overlap_rule: str = "average"
    fill_interior: bool = False
    seed: int = 0
    chunk_candidates: int = 1_000_000


# -- constraint sizing ---------------------------------------------------------------------
def fit_mesh(mesh: Mesh, settings: VoxeliseSettings) -> F64:
    """Centre the mesh and scale it so the constraint axis spans `size` voxels (v1 behaviour,
    `scale = (size - 1) / dim`, +0.5 parity offset on even sizes). Returns (N,3) float64.
    A posed mesh is scaled by the size it had unposed (`Mesh.fit_dims`), so a pose changes the
    build's shape, never the character's scale."""
    verts = mesh.verts.astype(np.float64)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    centre = (lo + hi) * 0.5
    dims = hi - lo
    scale = np.ones(3)
    offset = np.zeros(3)
    if settings.voxel_size is not None:
        if settings.voxel_size <= 0:
            raise ValueError("voxel_size must be > 0")
        scale[:] = 1.0 / settings.voxel_size
    elif settings.size_xyz is not None:
        for i, s in enumerate(settings.size_xyz):
            if s < 1:
                raise ValueError("size_xyz entries must be >= 1")
            if dims[i] <= 0:
                raise ValueError(f"mesh has zero extent along axis {'xyz'[i]}; cannot fit size_xyz")
            scale[i] = (s - 1) / dims[i] if s > 1 else 1.0
            offset[i] = 0.5 if s % 2 == 0 else 0.0
    else:
        axis = AXES[settings.constraint_axis]
        if settings.size < 1:
            raise ValueError("size must be >= 1")
        ref = float(mesh.fit_dims()[axis])
        if dims[axis] <= 0 or ref <= 0:
            raise ValueError(f"mesh has zero extent along the constraint axis {settings.constraint_axis!r}")
        scale[:] = (settings.size - 1) / ref if settings.size > 1 else 1.0
        offset[axis] = 0.5 if settings.size % 2 == 0 else 0.0
    out: F64 = (verts - centre) * scale + offset
    return out


# -- ray / triangle hits -----------------------------------------------------------------------
def _other_axes(axis: int) -> tuple[int, int]:
    b, c = (i for i in range(3) if i != axis)
    return b, c


def _chunk_ranges(counts: I64, max_total: int) -> Iterator[tuple[int, int]]:
    """Yield (start, end) triangle ranges whose candidate counts sum to <= max_total."""
    n = len(counts)
    start = 0
    while start < n:
        acc = 0
        end = start
        while end < n and (acc + counts[end] <= max_total or end == start):
            acc += int(counts[end])
            end += 1
        yield start, end
        start = end


def lattice_hits(
    tri_verts: F64,
    axis: int,
    chunk_candidates: int = 1_000_000,
    lattice_lo: F64 | None = None,
    lattice_hi: F64 | None = None,
    origin_a: F64 | None = None,
) -> tuple[I64, F64]:
    """Intersect every lattice line parallel to `axis` with every triangle.

    By default the lattice lines are those of v1's `_generateRays`: integer coordinates from
    floor(min) to floor(max) on the two other axes, with the ray origin one unit before
    floor(min) on `axis`. `lattice_lo`/`lattice_hi` ((M,3) floats, only the two other axes are
    read) and `origin_a` ((M,) ray-origin coordinate along `axis`) override that for NCRB,
    whose lattice is ceil(min)−offset … floor(max)+offset in steps of 1.
    Returns (tri_idx (K,), points (K,3)) in triangle-major, then row-major lattice order.
    """
    tv = np.asarray(tri_verts, dtype=np.float64)
    m = tv.shape[0]
    if m == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.float64)
    b, c = _other_axes(axis)
    lo = np.floor(tv.min(axis=1)) if lattice_lo is None else np.asarray(lattice_lo, dtype=np.float64)
    hi = np.floor(tv.max(axis=1)) if lattice_hi is None else np.asarray(lattice_hi, dtype=np.float64)
    oa = (
        (np.floor(tv[:, :, axis].min(axis=1)) - 1.0)
        if origin_a is None
        else np.asarray(origin_a, dtype=np.float64)
    )
    nb = np.maximum(np.floor(hi[:, b] - lo[:, b]).astype(np.int64) + 1, 0)
    nc = np.maximum(np.floor(hi[:, c] - lo[:, c]).astype(np.int64) + 1, 0)
    counts = nb * nc
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])

    direction = np.zeros(3)
    direction[axis] = 1.0

    out_idx: list[I64] = []
    out_pts: list[F64] = []
    for s, e in _chunk_ranges(counts, chunk_candidates):
        cnt = counts[s:e]
        total = int(cnt.sum())
        if total == 0:
            continue
        tri = np.repeat(np.arange(s, e, dtype=np.int64), cnt)
        local = np.arange(total, dtype=np.int64) - np.repeat(starts[s:e] - starts[s], cnt)
        nc_t = nc[tri]
        origin = np.empty((total, 3), dtype=np.float64)
        origin[:, axis] = oa[tri]
        origin[:, b] = lo[tri, b] + local // nc_t
        origin[:, c] = lo[tri, c] + local % nc_t

        v0 = tv[tri, 0]
        e1 = tv[tri, 1] - v0
        e2 = tv[tri, 2] - v0
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok: BoolArray = np.abs(det) >= EPSILON
        det_safe = np.where(ok, det, 1.0)
        f = 1.0 / det_safe
        sv = origin - v0
        u = f * np.einsum("ij,ij->i", sv, h)
        # v1 tests u, v against exactly [0, 1]; a lattice line that passes exactly through a shared
        # vertex or edge can then be rejected by every adjacent triangle through rounding error
        # (icosphere poles), which punches a hole in the shell. A tolerance of EPSILON closes it;
        # duplicate hits on shared edges merge into the same voxel anyway.
        ok &= (u >= -EPSILON) & (u <= 1.0 + EPSILON)
        q = np.cross(sv, e1)
        v = f * q[:, axis]  # dot(direction, q)
        ok &= (v >= -EPSILON) & (u + v <= 1.0 + EPSILON)
        t = f * np.einsum("ij,ij->i", e2, q)
        ok &= t > EPSILON
        pts = origin[ok]
        pts[:, axis] += t[ok]
        out_idx.append(tri[ok])
        out_pts.append(pts)
    if not out_idx:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.float64)
    return np.concatenate(out_idx), np.concatenate(out_pts)


# -- texture sampling --------------------------------------------------------------------------
def _correct_texcoord(a: F64) -> F64:
    """v1 `Texture._correctTexcoord` for 'repeat' extension."""
    is_int = a == np.floor(a)
    frac = np.abs(a) - np.floor(np.abs(a))
    wrapped = np.where(a < 0.0, 1.0 - frac, frac)
    out: F64 = np.where(is_int, np.where(a > 0.5, 1.0, 0.0), wrapped)
    return out


def _fetch(image: AnyArray, x: AnyArray, y: AnyArray) -> F64:
    h, w = image.shape[:2]
    xi = np.clip(x, 0, w - 1).astype(np.int64)
    yi = np.clip(y, 0, h - 1).astype(np.int64)
    out: F64 = image[yi, xi].astype(np.float64) / 255.0
    return out


def _sample_image(image: AnyArray, u: F64, v: F64, interpolation: str) -> F64:
    """UV in [0,1] (v already flipped) → (n,4) float RGBA. Mirrors v1 nearest/linear sampling."""
    h, w = image.shape[:2]
    if interpolation == "nearest":
        return _fetch(image, np.floor(u * w), np.floor(v * h))
    x = u * w
    y = v * h
    xl = np.floor(x)
    yu = np.floor(y)
    fu = (x - xl)[:, None]
    fv = (y - yu)[:, None]
    a = _fetch(image, xl, yu)
    b = _fetch(image, xl + 1, yu)
    c = _fetch(image, xl, yu + 1)
    d = _fetch(image, xl + 1, yu + 1)
    ab = a * (1 - fu) + b * fu
    cd = c * (1 - fu) + d * fu
    out: F64 = ab * (1 - fv) + cd * fv
    return out


def sample_texture(mat: TexturedMaterial, uv: AnyArray) -> F32:
    """Sample a textured material at (n,2) UVs → (n,4) RGBA in 0..1."""
    uv64 = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    u, v = uv64[:, 0], uv64[:, 1]
    nan = ~(np.isfinite(u) & np.isfinite(v))
    u = np.where(nan, 0.0, u)
    v = np.where(nan, 0.0, v)
    if mat.extension == "clamp":
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
    else:
        u = _correct_texcoord(u)
        v = _correct_texcoord(v)
    v = 1.0 - v
    rgba = _sample_image(mat.image, u, v, mat.interpolation)
    tr = mat.transparency
    if tr.mode == "none":
        rgba[:, 3] = 1.0
    elif tr.mode == "constant":
        rgba[:, 3] = tr.alpha
    elif tr.mode == "alpha_map":
        if tr.alpha_image is None:
            rgba[:, 3] = 1.0
        else:
            ch = "rgba".index(tr.channel)
            rgba[:, 3] = _sample_image(tr.alpha_image, u, v, mat.interpolation)[:, ch]
    # 'diffuse_alpha' keeps the image alpha
    if nan.any():
        rgba[nan] = MAGENTA
    return rgba.astype(np.float32)


def _tri_area(a: F64, b: F64, p: F64) -> F64:
    """Area of triangle (a, b, p) with broadcasting over leading dims."""
    out: F64 = 0.5 * np.linalg.norm(np.cross(b - a, p - a), axis=-1)
    return out


def sample_colours(mesh: Mesh, tri_verts: F64, tri_idx: I64, points: F64, multisample: bool,
                   rng: np.random.Generator) -> F32:  # fmt: skip
    """Colour of each hit (v1 `_getVoxelColour`): solid materials return their colour; textured
    materials interpolate UVs barycentrically (by sub-triangle areas) at the sample point and
    sample the texture; with `multisample` 16 jittered points in the unit cube are averaged."""
    k = len(tri_idx)
    out = np.empty((k, 4), dtype=np.float32)
    if k == 0:
        return out
    mats = mesh.tri_material[tri_idx]
    uvs_all = mesh.corner_uvs()
    for mi in np.unique(mats):
        sel = mats == mi
        mat = mesh.materials[mesh.material_names[int(mi)]]
        if isinstance(mat, SolidMaterial):
            out[sel] = mat.colour
            continue
        if not isinstance(mat, TexturedMaterial):
            out[sel] = MAGENTA
            continue
        idx = tri_idx[sel]
        pts = points[sel]
        n = len(idx)
        samples = MULTISAMPLE_COUNT if multisample else 1
        if samples > 1:
            p = pts[:, None, :] + (rng.random((n, samples, 3)) - 0.5)
        else:
            p = pts[:, None, :]
        v0 = tri_verts[idx, 0][:, None, :]
        v1 = tri_verts[idx, 1][:, None, :]
        v2 = tri_verts[idx, 2][:, None, :]
        a01 = _tri_area(v0, v1, p)
        a12 = _tri_area(v1, v2, p)
        a20 = _tri_area(v2, v0, p)
        total = a01 + a12 + a20
        bad = total <= 0.0
        total = np.where(bad, 1.0, total)
        w0 = np.where(bad, 1 / 3, a12 / total)[..., None]
        w1 = np.where(bad, 1 / 3, a20 / total)[..., None]
        w2 = np.where(bad, 1 / 3, a01 / total)[..., None]
        uv = uvs_all[idx].astype(np.float64)  # (n,3,2)
        uv_s = w0 * uv[:, None, 0] + w1 * uv[:, None, 1] + w2 * uv[:, None, 2]  # (n,S,2)
        rgba = sample_texture(mat, uv_s.reshape(-1, 2)).reshape(n, samples, 4)
        out[sel] = rgba.mean(axis=1)
    return out


def log_voxel_stats(grid_count: int, dims: AnyArray) -> list[str]:
    d = [int(x) for x in dims]
    return [f"Voxelised: {grid_count:,} voxels", f"Voxel mesh dimensions: {d[0]} x {d[1]} x {d[2]}"]
