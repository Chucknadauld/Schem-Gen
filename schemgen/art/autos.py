"""Measurements behind the art studio's Auto buttons for Size, Letter shape, Letters and Shadow.

Each returns {"patch", "note"}; the note says what was measured. Placement (which wall, which
corner, the temp layer) depends on where you build, so those groups have no Auto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from ..atlas import Atlas
from ..config import ArtConfig
from .canvas import BlockPick, text_mask
from .fonts import resolve_font

MIN_STROKE = 2.0  # thinnest strokes at least this many blocks wide read from a distance
WORLD_HEIGHT = 384


def _mask(a: ArtConfig, **over: Any) -> tuple[np.ndarray, np.ndarray]:
    text = (a.text or "").strip("\n")
    font = resolve_font(a.font)
    by_width = a.size_by == "width" and not a.stretch
    height = None if by_width else int(over.get("height", a.height))
    width = int(over.get("width", a.width)) if (by_width or a.stretch) else None
    return text_mask(
        text, font, height, width=width or None, weight=float(over.get("weight", a.weight)),
        align=a.align, line_spacing=float(a.line_spacing),
        letter_spacing=float(over.get("letter_spacing", a.letter_spacing)),
    )  # fmt: skip


def thin_stroke(mask: np.ndarray) -> float:
    """Width in blocks of the thinner strokes (10th percentile over the letters' centre lines)."""
    if not mask.any():
        return 0.0
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    ridge = mask & (dist >= ndimage.maximum_filter(dist, size=3) - 1e-6)
    widths = 2.0 * dist[ridge] - 1.0
    return float(np.percentile(widths, 10)) if widths.size else 0.0


def letter_gaps(ids: np.ndarray, text: str) -> list[int]:
    """Smallest gap in blocks between each letter and the next one on its line (≤ 0 = touching)."""
    gaps: list[int] = []
    k = 0
    for line in text.split("\n"):
        n = sum(1 for c in line if not c.isspace())
        for j in range(k + 1, k + n):
            a, b = ids == j, ids == j + 1
            rows = a.any(axis=1) & b.any(axis=1)
            if not rows.any():
                continue
            cols = np.arange(ids.shape[1])
            right_a = np.where(a[rows], cols, -1).max(axis=1)
            left_b = np.where(b[rows], cols, ids.shape[1]).min(axis=1)
            gaps.append(int((left_b - right_a - 1).min()))
        k += n
    return gaps


def auto_size(a: ArtConfig) -> dict[str, Any]:
    if not (a.text or "").strip():
        return {"patch": {}, "note": "Type some words first: Auto sizes the text so it reads well."}
    if not isinstance(resolve_font(a.font), Path):
        note = "Pixel fonts are drawn at whole multiples of their own size; pick the size by eye."
        return {"patch": {}, "note": note}
    mask, _ = _mask(a)
    w = thin_stroke(mask)
    key = "width" if (a.size_by == "width" and not a.stretch) else "height"
    drawn = int(mask.shape[1] if key == "width" else mask.shape[0])
    now = int(a.width if key == "width" else a.height) or drawn
    if w >= MIN_STROKE:
        note = f"The thinnest strokes are already {w:.1f} blocks wide at this size, enough to read. Kept."
        return {"patch": {}, "note": note}
    new = int(np.ceil(now * MIN_STROKE / max(w, 0.5)))
    if key == "height":
        new = min(new, WORLD_HEIGHT - 1)
    note = (
        f"The thinnest strokes are only {w:.1f} blocks wide at {now}, so parts of letters break up. "
        f"{key.capitalize()} {new} makes them about {MIN_STROKE:.0f} blocks."
    )
    patch: dict[str, Any] = {key: new}
    if a.stretch:  # keep the shape: scale the other side too
        other = "height" if key == "width" else "width"
        patch[other] = int(round(getattr(a, other) * new / max(now, 1)))
    return {"patch": patch, "note": note}


def auto_letter_shape(a: ArtConfig) -> dict[str, Any]:
    text = (a.text or "").strip("\n")
    if not text.strip():
        return {"patch": {}, "note": "Type some words first."}
    mask, ids = _mask(a)
    gaps = letter_gaps(ids, text)
    if not gaps:
        return {"patch": {}, "note": "Only one letter per line: nothing to space out."}
    worst = min(gaps)
    touching = sum(1 for g in gaps if g <= 0)
    if worst >= 1:
        apart = f"{worst} block{'s' if worst != 1 else ''}"
        return {"patch": {}, "note": f"No letters touch: the closest pair is {apart} apart. Kept."}
    spacing = int(a.letter_spacing)
    for _ in range(12):  # widen one block at a time until every pair is apart
        spacing += 1
        if min(letter_gaps(_mask(a, letter_spacing=spacing)[1], text) or [1]) >= 1:
            break
    note = (
        f"{touching} pair{'s' if touching != 1 else ''} of letters touched and would read as one; "
        f"letter gap {spacing} keeps every pair at least a block apart."
    )
    return {"patch": {"letter_spacing": spacing}, "note": note}


def _luma(atlas: Atlas, spec: str) -> float | None:
    pick = BlockPick.parse(spec)
    if pick is None:
        return None
    names = [n for n in pick.names if atlas.has(n)]
    if not names:
        return None
    rgb = atlas.colours[atlas.index_of(names)][:, :3].mean(axis=0)
    return float(rgb @ np.array([0.2126, 0.7152, 0.0722]))


def auto_letters(a: ArtConfig, atlas: Atlas) -> dict[str, Any]:
    """An outline in black or white, whichever stands further from the letters' brightness."""
    luma = _luma(atlas, a.fill)
    if luma is None:
        return {"patch": {}, "note": "Pick the letters' block first."}
    dark, light = "minecraft:black_concrete", "minecraft:white_concrete"
    d, l_ = _luma(atlas, dark) or 0.0, _luma(atlas, light) or 1.0
    block = dark if abs(luma - d) >= abs(luma - l_) else light
    width = max(1, int(a.outline_width))
    if (a.text or "").strip() and isinstance(resolve_font(a.font), Path):
        width = max(width, int(round(thin_stroke(_mask(a)[0]) / 3)) or 1)
    name = block.split(":")[1].replace("_", " ")
    note = (
        f"Outline in {name}, {width} block{'s' if width != 1 else ''} wide: the letters' block is "
        f"{luma * 100:.0f}% bright, so {name} stands out most against it."
    )
    return {"patch": {"outline": block, "outline_width": width}, "note": note}


def auto_shadow(a: ArtConfig, atlas: Atlas) -> dict[str, Any]:
    """A drop shadow darker than the letters, pushed out about a twelfth of the height."""
    luma = _luma(atlas, a.outline or a.fill)
    if luma is None:
        return {"patch": {}, "note": "Pick the letters' block first."}
    block = "minecraft:black_concrete" if luma > 0.2 else "minecraft:gray_concrete"
    step = int(np.clip(round(a.height / 12), 1, 8))
    name = block.split(":")[1].replace("_", " ")
    note = (
        f"Shadow in {name}, {step} block{'s' if step != 1 else ''} right and down (about a twelfth "
        f"of the {a.height}-block height): the edge it shows is {luma * 100:.0f}% bright, so a "
        "darker shadow reads as depth."
    )
    return {"patch": {"shadow": block, "shadow_offset": [step, step]}, "note": note}
