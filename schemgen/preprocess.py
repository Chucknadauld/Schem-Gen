"""Mesh-space preprocessing ops. Every op is a pure numpy transform on `Mesh.verts`.

An op is a dict with a single key (`{rotate: [90, 0, 0]}`, `{swap_yz: true}`, `{script: p.py}`)
or a bare string for flag-like ops (`"center"`). `{pose: …}` (see `schemgen.pose`) bends the model
at its joints and always runs first, whatever its place in the list. CLI strings `rotate=90,0,0` are parsed by
`parse_op_string`.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ._types import F32, F64
from .mesh import AXES, Mesh

Op = dict[str, Any]


@dataclass
class PreprocessContext:
    seed: int = 0
    base_dir: Path = field(default_factory=Path.cwd)
    log: list[str] = field(default_factory=list)


def parse_op_string(text: str) -> Op:
    """`rotate=90,0,0` → {'rotate': [90.0, 0.0, 0.0]}; `swap_yz` → {'swap_yz': True};
    `decimate=target_tris=5000` → {'decimate': {'target_tris': 5000}}."""
    if "=" not in text:
        return {text.strip(): True}
    name, _, rest = text.partition("=")
    name = name.strip()
    if "=" in rest:
        params: dict[str, Any] = {}
        for kv in rest.split(","):
            k, _, v = kv.partition("=")
            params[k.strip()] = _coerce(v.strip())
        return {name: params}
    values = [_coerce(v.strip()) for v in rest.split(",")]
    return {name: values[0] if len(values) == 1 else values}


def _coerce(v: str) -> Any:
    low = v.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def normalise_op(op: Op | str) -> tuple[str, Any]:
    if isinstance(op, str):
        return op, True
    if len(op) != 1:
        raise ValueError(f"A preprocess op must have exactly one key, got {op!r}")
    ((name, value),) = op.items()
    return name, value


def rotation_matrix(rx: float, ry: float, rz: float) -> F64:
    """Rotation by Euler angles in degrees, applied as X then Y then Z (R = Rz @ Ry @ Rx)."""
    ax, ay, az = (math.radians(a) for a in (rx, ry, rz))
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    out: F64 = np.asarray(rzm @ rym @ rxm, dtype=np.float64)
    return out


def _linear(mesh: Mesh, m: F64) -> Mesh:
    verts = (mesh.verts.astype(np.float64) @ m.T).astype(np.float32)
    normals = None
    if mesh.tri_normals is not None:
        n = mesh.tri_normals.astype(np.float64) @ np.linalg.inv(m)  # normals transform by inverse-transpose
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        length[length == 0] = 1.0
        normals = (n / length).astype(np.float32)
    out = mesh.with_verts(verts, normals)
    if mesh.fit_ref is not None:  # the unposed model's extent turns with the model
        out.fit_ref = (mesh.fit_ref.astype(np.float64) @ m.T).astype(np.float32)
    if np.linalg.det(m) < 0:
        # a reflection flips winding; keep outward orientation consistent
        out.tris = out.tris[:, [0, 2, 1]].copy()
        if out.tri_uvs is not None:
            out.tri_uvs = out.tri_uvs[:, [0, 2, 1]].copy()
        if out.tri_normals is not None:
            out.tri_normals = out.tri_normals[:, [0, 2, 1]].copy()
    return out


def op_rotate(mesh: Mesh, angles: Any) -> Mesh:
    rx, ry, rz = (float(a) for a in np.asarray(angles, dtype=np.float64).ravel()[:3])
    return _linear(mesh, rotation_matrix(rx, ry, rz))


def op_scale(mesh: Mesh, s: Any) -> Mesh:
    arr = np.asarray(s, dtype=np.float64).ravel()
    if arr.size == 1:
        arr = np.repeat(arr, 3)
    return _linear(mesh, np.diag(arr))


def op_translate(mesh: Mesh, t: Any) -> Mesh:
    off = np.asarray(t, dtype=np.float32).ravel()[:3]
    return mesh.with_verts(mesh.verts + off)


def op_mirror(mesh: Mesh, axis: Any) -> Mesh:
    d = np.ones(3)
    d[AXES[str(axis)]] = -1.0
    return _linear(mesh, np.diag(d))


def op_swap_yz(mesh: Mesh, _: Any = True) -> Mesh:
    """Z-up → Y-up (STLs from Thingiverse etc.): (x, y, z) → (x, z, -y), a proper rotation."""
    return _linear(mesh, rotation_matrix(-90.0, 0.0, 0.0))


def op_center(mesh: Mesh, _: Any = True) -> Mesh:
    return mesh.with_verts(mesh.verts - mesh.centre())


def op_drop_to_floor(mesh: Mesh, _: Any = True) -> Mesh:
    lo, _hi = mesh.bounds()
    off = np.array([0.0, lo[1], 0.0], dtype=np.float32)
    return mesh.with_verts(mesh.verts - off)


def op_decimate(mesh: Mesh, params: Any) -> Mesh:
    """Reduce triangle count with `fast_simplification` (optional dependency) or `open3d`.
    Materials/UVs are dropped to a single solid material: decimation only makes sense for
    untextured scans, which is what it is for."""
    target = int(params["target_tris"]) if isinstance(params, dict) else int(params)
    if mesh.triangle_count <= target:
        return mesh
    verts = mesh.verts.astype(np.float64)
    tris = mesh.tris.astype(np.int64)
    try:
        import fast_simplification

        v2, t2 = fast_simplification.simplify(verts, tris, target_count=target)
    except ImportError:
        try:
            import open3d as o3d
        except ImportError as exc:
            raise RuntimeError(
                "decimate needs the optional package 'fast_simplification' (or 'open3d'); "
                "install one or pre-decimate the model in Blender/Meshlab"
            ) from exc
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(tris))
        m = m.simplify_quadric_decimation(target_number_of_triangles=target)
        v2, t2 = np.asarray(m.vertices), np.asarray(m.triangles)
    first_mat = mesh.material_names[int(mesh.tri_material[0])]
    return Mesh(
        verts=np.asarray(v2, dtype=np.float32),
        tris=np.asarray(t2, dtype=np.int32),
        tri_material=np.zeros(len(t2), dtype=np.int32),
        material_names=[first_mat],
        materials={first_mat: mesh.materials[first_mat]},
        warnings=mesh.warnings
        + [
            f"decimate: {mesh.triangle_count:,} → {len(t2):,} triangles; materials collapsed to {first_mat!r}"
        ],
    )


def load_script(path: str | Path, base_dir: Path | None = None) -> Any:
    p = Path(path)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    if not p.exists():
        raise FileNotFoundError(f"script not found: {p}")
    spec = importlib.util.spec_from_file_location(f"vf_script_{p.stem}", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load script {p}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "apply"):
        raise AttributeError(f"{p} must define `apply(obj, ctx)`")
    return module


def op_script(mesh: Mesh, path: Any, ctx: PreprocessContext) -> Mesh:
    module = load_script(str(path), ctx.base_dir)
    out = module.apply(mesh, ctx)
    if not isinstance(out, Mesh):
        raise TypeError(f"preprocess script {path} must return a Mesh")
    return out


def apply_preprocess(mesh: Mesh, ops: list[Op | str] | None, ctx: PreprocessContext | None = None) -> Mesh:
    ctx = ctx or PreprocessContext()
    steps = [normalise_op(op) for op in ops or []]
    rest = [op for op, (name, _v) in zip(ops or [], steps, strict=True) if name != "pose"]
    for name, value in steps:  # a pose bends the model as imported, so it runs before everything else
        if name == "pose" and value is not False:
            from .pose import op_pose

            mesh = op_pose(mesh, value, rest, ctx.base_dir)
            ctx.log.append(
                f"preprocess pose: bounds {mesh.bounds()[0].tolist()} .. {mesh.bounds()[1].tolist()}"
            )
    if rest and mesh.rig is not None:
        mesh = replace(mesh, rig=None)  # a skeleton only fits the model as imported
    for name, value in steps:
        if value is False or name == "pose":
            continue
        if name == "rotate":
            mesh = op_rotate(mesh, value)
        elif name == "scale":
            mesh = op_scale(mesh, value)
        elif name == "translate":
            mesh = op_translate(mesh, value)
        elif name == "mirror":
            mesh = op_mirror(mesh, value)
        elif name == "swap_yz":
            mesh = op_swap_yz(mesh)
        elif name == "center" or name == "centre":
            mesh = op_center(mesh)
        elif name == "drop_to_floor":
            mesh = op_drop_to_floor(mesh)
        elif name == "decimate":
            mesh = op_decimate(mesh, value)
        elif name == "script":
            mesh = op_script(mesh, value, ctx)
        else:
            raise ValueError(f"Unknown preprocess op {name!r}")
        ctx.log.append(
            f"preprocess {name}: bounds {mesh.bounds()[0].tolist()} .. {mesh.bounds()[1].tolist()}"
        )
    return mesh


def fit_dims(mesh: Mesh) -> F32:
    return mesh.dims()
