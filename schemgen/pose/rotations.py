"""Small rotation helpers for posing. Rotations are 3×3 matrices inside the code and
`[x, y, z, w]` quaternions (the three.js order) in files and over the wire."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._types import F64

IDENTITY: F64 = np.eye(3)


def unit(v: Any, fallback: Any = (0.0, 1.0, 0.0)) -> F64:
    a = np.asarray(v, dtype=np.float64).ravel()[:3]
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n < 1e-12:
        return np.asarray(fallback, dtype=np.float64)
    out: F64 = a / n
    return out


def quat_to_mat(q: Any) -> F64:
    x, y, z, w = (float(c) for c in np.asarray(q, dtype=np.float64).ravel()[:4])
    n = x * x + y * y + z * z + w * w
    if n < 1e-20:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def mat_to_quat(m: Any) -> list[float]:
    """Rotation matrix → [x, y, z, w] with w >= 0 (so the same rotation always prints the same)."""
    r = np.asarray(m, dtype=np.float64)
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    a = np.asarray(q, dtype=np.float64)
    a = a / np.linalg.norm(a)
    if a[3] < 0:
        a = -a
    return [round(float(c), 6) + 0.0 for c in a]


def axis_angle(axis: Any, angle: float) -> F64:
    """Rotation by `angle` radians about `axis` (Rodrigues)."""
    k = unit(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    out: F64 = np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * (kx @ kx)
    return out


def swing(a: Any, b: Any) -> F64:
    """The smallest rotation that turns direction `a` into direction `b`."""
    u, v = unit(a), unit(b)
    c = float(np.clip(u @ v, -1.0, 1.0))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-9:  # opposite: half a turn about any axis square to `a` (a fixed choice)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        return axis_angle(np.cross(u, ref), np.pi)
    return axis_angle(np.cross(u, v), float(np.arccos(c)))


def frame(primary: Any, secondary: Any) -> F64:
    """Orthonormal basis with columns [primary, secondary made square to it, their cross]."""
    p = unit(primary)
    s = np.asarray(secondary, dtype=np.float64).ravel()[:3]
    s = s - (s @ p) * p
    if np.linalg.norm(s) < 1e-9:  # secondary along primary: pick any square direction
        s = np.cross(p, [1.0, 0.0, 0.0] if abs(p[0]) < 0.9 else [0.0, 1.0, 0.0])
    s = unit(s)
    return np.stack([p, s, np.cross(p, s)], axis=1)


def from_to_frames(a: Any, s: Any, d: Any, f: Any) -> F64:
    """The rotation taking direction `a` to `d` and (as nearly as possible) `s` to `f`."""
    out: F64 = frame(d, f) @ frame(a, s).T
    return out


def orthonormal(m: Any) -> F64:
    """Nearest proper rotation to a nearly-orthogonal matrix (cleans up rounding drift)."""
    u, _s, vt = np.linalg.svd(np.asarray(m, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out: F64 = r
    return out
