"""Preview grids for the studio: the same model built a few different ways, side by side, so a
look or a size is picked by eye instead of by slider fiddling.

`look_options` / `size_options` list (label, settings patch) pairs; `build_preview` turns one
patch into a thumbnail (and, for sizes, a close-up of the head) plus what it would take to build.
The studio runs them in a background thread (`StudioSession.start_previews`)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from ..atlas import Atlas
from ..blockgrid import BlockGrid
from ..render import RenderSettings, render_view

BACKGROUND = (34, 36, 40, 255)

# Looks to try, each a change to the current settings. Ones the build already has are skipped.
_SOFT = {"light_azimuth": -35.0, "light_elevation": 35.0, "light_strength": 0.35, "light_occlusion": 0.4}
_DRAMA = {"light_azimuth": -65.0, "light_elevation": 25.0, "light_strength": 0.6, "light_occlusion": 0.5}
_ABOVE = {"light_azimuth": 0.0, "light_elevation": 70.0, "light_strength": 0.45, "light_occlusion": 0.5}
LOOKS: list[tuple[str, dict[str, Any]]] = [
    ("Good lighting", {"good_light": 1.0, "light": False}),
    ("Good lighting + auto tone", {"good_light": 1.0, "light": False, "auto_tone": 1.0}),
    ("Auto tone", {"auto_tone": 1.0}),
    ("Soft lamp light", {"light": True, "light_shadows": True, **_SOFT}),
    ("Dramatic light", {"light": True, "light_shadows": True, **_DRAMA}),
    ("Light from above", {"light": True, "light_shadows": True, **_ABOVE}),
    ("Clean: little dither", {"dither_mode": "ordered", "dither_magnitude": 8.0}),
    ("More contrast", {"contrast": 1.2}),
    ("More vivid", {"saturation": 1.25}),
    ("Calm textures", {"smoothness": 0.6}),
]  # fmt: skip
SIZE_FACTORS = (0.6, 0.8, 1.0, 1.25, 1.5, 1.8)


def _differs(settings: dict[str, Any], patch: dict[str, Any]) -> bool:
    return any(settings.get(k) != v for k, v in patch.items())


def look_options(settings: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """ "As it is now" first, then every look that would change something."""
    return [("As it is now", {})] + [(label, p) for label, p in LOOKS if _differs(settings, p)]


def size_options(size: int, lo: int = 3, hi: int = 2000) -> list[tuple[str, dict[str, Any]]]:
    sizes = sorted({int(np.clip(round(size * f), lo, hi)) for f in SIZE_FACTORS} | {int(size)})
    return [(f"{s} blocks" + (" (now)" if s == size else ""), {"size": s}) for s in sizes]


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG", optimize=True)
    return buf.getvalue()


THUMB_PX = 720  # big enough to judge a face; the page shrinks it to fit


def thumbnail(bg: BlockGrid, atlas: Atlas, view: str = "south", px: int = THUMB_PX) -> Image.Image:
    img = render_view(bg, atlas, view, RenderSettings(max_px=px * 2, background=BACKGROUND))
    img.thumbnail((px, px), Image.Resampling.LANCZOS)
    return img


def head_closeup(
    bg: BlockGrid, atlas: Atlas, view: str = "south", px: int = THUMB_PX, share: float = 0.3
) -> Image.Image:
    """The top `share` of the build seen from the front: the head, for a standing or seated
    figure. Drawn so one block is several pixels, so you see how the eyes and mouth come out."""
    big = render_view(bg, atlas, view, RenderSettings(max_px=1800, background=BACKGROUND)).convert("RGB")
    a = np.asarray(big)
    filled = np.abs(a.astype(int) - np.array(BACKGROUND[:3])).sum(axis=2) > 12
    rows = np.nonzero(filled.any(axis=1))[0]
    if not len(rows):
        return thumbnail(bg, atlas, view, px)
    top, bottom = int(rows[0]), int(rows[-1])
    cut = top + max(8, int(share * (bottom - top)))
    band = filled[top:cut]
    used = np.nonzero(band.any(axis=0))[0]
    left, right = int(used[0]), int(used[-1]) + 1
    crop = big.crop((left, top, right, cut))
    crop.thumbnail((px, px), Image.Resampling.LANCZOS)
    return crop


def shortfall(bg: BlockGrid, stock: dict[str, int]) -> int:
    """Blocks this build needs beyond the stock (0 with no stock limits)."""
    if not stock:
        return 0
    from ..stock import obtainable, stock_item

    short = 0
    for name, count in bg.counts():
        have = obtainable(stock, stock_item(name))
        if have is not None and count > have:
            short += count - have
    return short
