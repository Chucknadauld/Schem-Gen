"""Image-style colour adjustments on voxel colours (before block matching).

`adjust {brightness, contrast, saturation, gamma}` — brightness −1..1 (added), contrast 0..2
(1 = unchanged, about the mid grey), saturation 0..2 (1 = unchanged, 0 = greyscale), gamma
0.2..5 (1 = unchanged; >1 brightens mid-tones). Applied in that order, result clipped to 0..1.
`auto_tone {strength}` — fixes dull, dark or flat models without washing them out (see `tone_plan`):
lifts a dim middle a little, stretches the shadows toward black and the highlights toward white
(each with a cap), rolls the ends off smoothly, and keeps every colour's hue and saturation.
`strength` 0..1 blends from no change to the full correction.
`auto_levels {low, high}` — the older plain stretch: luminance `low`/`high` percentiles (default
1 / 99) go to 0 / 1, each channel clipped. It can blow skin out to white; kept for old projects.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..._types import F32, AnyArray
from ...voxelgrid import VoxelGrid

_LUMA = np.array([0.2126, 0.7152, 0.0722])


def adjust_colours(
    rgb: AnyArray, brightness: float = 0.0, contrast: float = 1.0, saturation: float = 1.0, gamma: float = 1.0
) -> F32:
    c = np.asarray(rgb, dtype=np.float64)[..., :3].copy()
    if brightness:
        c += brightness
    if contrast != 1.0:
        c = (c - 0.5) * contrast + 0.5
    if saturation != 1.0:
        luma = (np.clip(c, 0, 1) @ _LUMA)[..., None]
        c = luma + (c - luma) * saturation
    c = np.clip(c, 0.0, 1.0)
    if gamma != 1.0 and gamma > 0:
        c = c ** (1.0 / gamma)
    return c.astype(np.float32)


def apply(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    if grid.count == 0:
        return grid
    cols = grid.colours.copy()
    cols[:, :3] = adjust_colours(
        cols[:, :3],
        float(params.get("brightness", 0.0)),
        float(params.get("contrast", 1.0)),
        float(params.get("saturation", 1.0)),
        float(params.get("gamma", 1.0)),
    )
    return grid.replace(colours=cols)


def tone_plan(
    luma: AnyArray,
    black: float = 0.03,
    white: float = 0.92,
    max_dark: float = 2.0,
    max_light: float = 1.6,
    lift: float = 0.4,
) -> dict[str, float]:
    """What auto tone does to these luminances.

    `mid` (the median) moves to `mid_out`: part of the way (`lift`, at most +0.1) toward 0.5 when
    the model's non-black parts are dim, never down, so white wings or a pale model stay bright.
    The darker half is stretched by `dark_gain` toward `black` and the lighter half by
    `light_gain` toward `white`, each capped, so a model with no white in it (tanned skin, dark
    clothes) is not forced to have some."""
    y = np.clip(np.asarray(luma, dtype=np.float64), 0.0, 1.0)
    lo, mid, hi = (float(v) for v in np.percentile(y, [1.0, 50.0, 99.0]))
    lit = y[y > 0.12]
    key = float(np.median(lit)) if lit.size > 0.1 * y.size else mid
    mid_out = mid + min(0.1, max(0.0, lift * (0.5 - key)))
    dark, light = mid - lo, hi - mid
    g_dark = 1.0 if dark < 1e-4 else float(np.clip((mid_out - black) / dark, 1.0, max_dark))
    g_light = 1.0 if light < 1e-4 else float(np.clip((white - mid_out) / light, 1.0, max_light))
    return {"lo": lo, "mid": mid, "hi": hi, "mid_out": mid_out, "dark_gain": g_dark, "light_gain": g_light}


def tone_curve(plan: dict[str, float]) -> tuple[AnyArray, AnyArray]:
    """Anchor points (inputs, outputs) of a `tone_plan`, for a monotone PCHIP curve. Above the 99th
    and below the 1st percentile the curve rolls off smoothly to 1 / 0 instead of clipping."""
    lo, mid, hi, m = plan["lo"], plan["mid"], plan["hi"], plan["mid_out"]
    xs = [0.0, lo, mid, hi, 1.0]
    low_out = max(0.0, m - plan["dark_gain"] * (mid - lo))
    high_out = min(max(0.98, hi), m + plan["light_gain"] * (hi - mid))  # never below where it was
    ys = [0.0, low_out, m, high_out, 1.0]
    px, py = [xs[0]], [ys[0]]  # strictly increasing (PCHIP needs it): drop anchors that collapse
    for x, v in zip(xs[1:], ys[1:], strict=True):
        if x > px[-1] + 1e-4 and v > py[-1] + 1e-4:
            px.append(x)
            py.append(v)
    if px[-1] < 1.0:
        px.append(1.0)
        py.append(1.0)
    return np.asarray(px), np.asarray(py)


def describe_tone(plan: dict[str, float], strength: float = 1.0) -> str:
    """One plain sentence on what auto tone did (shown in the studio)."""
    k = max(0.0, min(1.0, strength))
    parts = []
    lift = (plan["mid_out"] - plan["mid"]) * k
    if lift > 0.005:
        parts.append(f"brightened the middle tones by {round(100 * lift)}%")
    for gain, what in ((plan["dark_gain"], "shadows"), (plan["light_gain"], "highlights")):
        g = 1.0 + (gain - 1.0) * k
        if g > 1.02:
            parts.append(f"spread the {what} {g:.1f}×")
    if not parts:
        return "Auto tone left this model alone: it already uses the full range from dark to light."
    return "Auto tone " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + "."


def recolour_to_luma(rgb: AnyArray, luma: AnyArray, new_luma: AnyArray) -> AnyArray:
    """Scale each colour toward its new luminance without changing its hue or saturation. A colour
    that would pass 1 in a channel stops there (it gets a little less bright than asked) rather
    than clipping (skin turning white-yellow) or fading to grey (blonde hair going silver)."""
    c = np.asarray(rgb, dtype=np.float64)
    y = np.asarray(luma, dtype=np.float64)[:, None]
    ny = np.asarray(new_luma, dtype=np.float64)[:, None]
    ratio = ny / np.maximum(y, 1e-3)
    room = 1.0 / np.maximum(c.max(axis=1, keepdims=True), 1e-3)
    out = np.where(y > 1e-3, c * np.minimum(ratio, np.maximum(room, 1.0)), c + (ny - y))
    return np.clip(out, 0.0, 1.0)


def auto_tone(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    from scipy.interpolate import PchipInterpolator

    if grid.count == 0:
        return grid
    strength = float(np.clip(params.get("strength", 1.0), 0.0, 1.0))
    cols = grid.colours.astype(np.float64).copy()
    rgb = np.clip(cols[:, :3], 0.0, 1.0)
    luma = rgb @ _LUMA
    plan = tone_plan(
        luma,
        black=float(params.get("black", 0.03)),
        white=float(params.get("white", 0.92)),
        max_dark=float(params.get("max_dark", 2.0)),
        max_light=float(params.get("max_light", 1.6)),
        lift=float(params.get("lift", 0.4)),
    )
    xs, ys = tone_curve(plan)
    new = np.clip(PchipInterpolator(xs, ys)(luma), 0.0, 1.0)
    new = luma + strength * (new - luma)
    cols[:, :3] = recolour_to_luma(rgb, luma, new)
    if ctx is not None and isinstance(getattr(ctx, "info", None), dict):
        ctx.info["auto_tone"] = describe_tone(plan, strength)
    return grid.replace(colours=cols.astype(np.float32))


def auto_levels(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    if grid.count == 0:
        return grid
    low = float(params.get("low", 1.0))
    high = float(params.get("high", 99.0))
    cols = grid.colours.astype(np.float64).copy()
    luma = np.clip(cols[:, :3], 0, 1) @ _LUMA
    lo, hi = np.percentile(luma, [low, high])
    if hi - lo < 1e-6:
        return grid
    scale = 1.0 / (hi - lo)
    cols[:, :3] = np.clip((cols[:, :3] - lo) * scale, 0.0, 1.0)
    return grid.replace(colours=cols.astype(np.float32))
