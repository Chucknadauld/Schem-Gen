"""Colour-space helpers: sRGB ↔ linear, sRGB → CIELAB (D65), vectorised."""

from __future__ import annotations

import numpy as np

from ._types import F64, AnyArray

_D65 = np.array([0.95047, 1.0, 1.08883])
_M_RGB2XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
)


def srgb_to_linear(c: AnyArray) -> F64:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    out: F64 = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return out


def srgb_to_lab(rgb: AnyArray) -> F64:
    """(..., 3) sRGB in 0..1 → (..., 3) CIELAB (L 0..100, a/b roughly −128..127)."""
    lin = srgb_to_linear(rgb)
    xyz = lin @ _M_RGB2XYZ.T / _D65
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    lab = np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1
    )
    return np.asarray(lab, dtype=np.float64)


def lab_scaled(rgb: AnyArray) -> F64:
    """LAB divided by 100 so distances are comparable in magnitude to RGB-unit distances."""
    return srgb_to_lab(rgb) / 100.0
