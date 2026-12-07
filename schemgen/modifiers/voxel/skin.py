"""`less_pink {amount}` / `less_yellow {amount}` — make skin tones less pink (or less yellow),
leave every other colour alone. `less_yellow` is the mirror image, described at `yellow_weight`.

Only the hue moves, and only for skin-like colours whose hue sits on the pink side of natural
skin: a hue between magenta-pink (290°) and the skin target (25°), at skin-like saturation
(about 0.05–0.6) and not too dark. Those are turned toward 25° (a warm peach/tan) by `amount`
(0..1, 1 = all the way); brightness and saturation are kept, so light skin stays light and tan
stays tan. Membership fades out smoothly at every edge, so there are no hard borders, and
yellow, orange, green, blue, grey, white and strong reds (lips, clothes) are untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import F32, AnyArray
from ...voxelgrid import VoxelGrid

TARGET = 25.0  # degrees: natural skin hue
PINK_EDGE = 290.0  # hues from here round to TARGET count as "pink side"
YELLOW_SPAN = 45.0  # hues from TARGET up to TARGET + this count as "yellow side"


def _ramp(x: AnyArray, lo: float, hi: float) -> AnyArray:
    """0 at lo, 1 at hi (works both ways round), linear between."""
    out: AnyArray = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out


def rgb_to_hsv(rgb: AnyArray) -> tuple[AnyArray, AnyArray, AnyArray]:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx, mn = rgb.max(axis=1), rgb.min(axis=1)
    delta = mx - mn
    safe = np.where(delta > 1e-9, delta, 1.0)
    h = np.where(mx == r, ((g - b) / safe) % 6, np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4))
    h = np.where(delta > 1e-9, h * 60.0, 0.0)
    s = np.where(mx > 1e-9, delta / np.where(mx > 1e-9, mx, 1.0), 0.0)
    return h, s, mx


def hsv_to_rgb(h: AnyArray, s: AnyArray, v: AnyArray) -> AnyArray:
    c = v * s
    hp = (h % 360.0) / 60.0
    x = c * (1 - np.abs(hp % 2 - 1))
    zero = np.zeros_like(h)
    k = np.floor(hp).astype(int) % 6
    r = np.choose(k, [c, x, zero, zero, x, c])
    g = np.choose(k, [x, c, c, x, zero, zero])
    b = np.choose(k, [zero, zero, x, c, c, x])
    m = v - c
    out: AnyArray = np.stack([r + m, g + m, b + m], axis=1)
    return out


def pink_weight(h: AnyArray, s: AnyArray, v: AnyArray) -> tuple[AnyArray, AnyArray]:
    """(weight 0..1 of being pinkish skin, signed hue distance to TARGET in degrees, ≤ 0)."""
    d = ((h - TARGET + 180.0) % 360.0) - 180.0  # −180..180, negative = pinker than the target
    span = TARGET - PINK_EDGE + 360.0  # 95°
    w_h = np.where(d < 0, _ramp(d, -span, -span + 30.0) * _ramp(d, 0.0, -4.0), 0.0)
    w_s = _ramp(s, 0.04, 0.1) * _ramp(s, 0.6, 0.45)
    w_v = _ramp(v, 0.12, 0.3)
    return w_h * w_s * w_v, np.minimum(d, 0.0)


def yellow_weight(h: AnyArray, s: AnyArray, v: AnyArray) -> tuple[AnyArray, AnyArray]:
    """(weight 0..1 of being yellowish skin, signed hue distance to TARGET in degrees, ≥ 0).

    Yellow skin sits between the target and about 70°; blonde and golden hair share those hues,
    so the band is narrower than the pink one: saturation up to about 0.5 (hair is usually
    stronger) and brightness from about 0.35 (brown hair is darker)."""
    d = ((h - TARGET + 180.0) % 360.0) - 180.0  # positive = yellower than the target
    w_h = np.where(d > 0, _ramp(d, 0.0, 4.0) * _ramp(d, YELLOW_SPAN, YELLOW_SPAN - 15.0), 0.0)
    w_s = _ramp(s, 0.04, 0.1) * _ramp(s, 0.55, 0.42)
    w_v = _ramp(v, 0.25, 0.4)
    return w_h * w_s * w_v, np.maximum(d, 0.0)


def _shift(grid: VoxelGrid, params: dict[str, Any], weight: Any) -> VoxelGrid:
    amount = float(np.clip(params.get("amount", params.get("value", 1.0)), 0.0, 1.0))
    if grid.count == 0 or amount <= 0:
        return grid
    cols = grid.colours.copy()
    rgb = np.clip(cols[:, :3].astype(np.float64), 0.0, 1.0)
    h, s, v = rgb_to_hsv(rgb)
    w, d = weight(h, s, v)
    moved = w > 0
    if not moved.any():
        return grid
    new_h = h[moved] - amount * w[moved] * d[moved]
    out: F32 = hsv_to_rgb(new_h, s[moved], v[moved]).astype(np.float32)
    cols[moved, :3] = out
    return grid.replace(colours=cols)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    """`less_pink`."""
    return _shift(grid, params, pink_weight)


def less_yellow(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    """`less_yellow {amount}`: yellowish skin toward the same warm skin hue, hue only."""
    return _shift(grid, params, yellow_weight)
