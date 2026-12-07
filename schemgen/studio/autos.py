"""Measurements behind the studio's Auto buttons for Size, Cut off and the two Advanced groups.

Each function looks at the model (or the current build) and returns {"patch", "note"}: the
settings to change and a sentence saying what was measured. Nothing here guesses a "best" look;
an Auto either rests on a number it can show or leaves the settings alone and says why.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..atlas import Atlas
from ..blockgrid import BlockGrid
from ..palette import Palette
from ..voxelgrid import VoxelGrid

WORLD_HEIGHT = 384  # Java 1.18+: y −64 … 319
STAND_RATIO = 2.5  # a stand is this many times wider than what sits on it
STAND_SHARE = 0.35  # and lies in the bottom third or so of the model


def _fmt(n: float) -> str:
    return f"{int(round(n)):,}"


def stash_total(palette: Palette) -> int | None:
    """Blocks the palette's stock holds across its allowed blocks; None without stock counts."""
    if not palette.stock:
        return None
    from ..stock import obtainable, stock_item

    items = {stock_item(b) for b in palette.blocks}
    total = 0
    for item in items:
        have = obtainable(dict(palette.stock), item)
        total += int(have or 0)
    return total


def auto_size(s: dict[str, Any], blocks: BlockGrid | None, palette: Palette) -> dict[str, Any]:
    """With stock counts: the biggest size your stash can build (and that fits under the world's
    height limit), from the current build's block count. Without: the size stays unless the
    build is taller than the world allows; how big to go is a matter of taste (Compare sizes)."""
    if blocks is None or blocks.count == 0:
        return {"patch": {}, "note": "Build the model first, then Auto can measure it."}
    if s.get("unlink"):
        return {"patch": {}, "note": 'Untick "Set each side separately" first: Auto works on one size.'}
    size = int(s["size"])
    height = int(blocks.dims[1])
    count = int(blocks.count)
    solid = bool(s.get("fill_interior")) and not bool(s.get("hollow"))
    power = 3.0 if solid else 2.0  # a shell grows with the area, a solid build with the volume
    by_height = int(np.floor(size * (WORLD_HEIGHT - 1) / max(height, 1)))
    now = f"At {size} the build is {height} tall and needs {_fmt(count)} blocks"
    have = stash_total(palette)
    if not have:
        if by_height >= size:
            note = (
                f"{now}, which fits under the world's {WORLD_HEIGHT}-block height. This palette has no "
                "stock counts to size against, so the size is up to you: Compare sizes shows a few."
            )
            return {"patch": {}, "note": note}
        best, why = by_height, f"the world's {WORLD_HEIGHT}-block height limit"
    else:
        by_stash = int(np.floor(size * (have / count) ** (1.0 / power)))
        best, why = min(
            (by_stash, f"your stash ({_fmt(have)} blocks of the allowed kinds)"),
            (by_height, f"the world's {WORLD_HEIGHT}-block height limit"),
        )
    best = int(np.clip(best, 3, 2000))
    if best == size:
        return {"patch": {}, "note": f"{now}. {size} is already the biggest that fits {why}."}
    est = count * (best / size) ** power
    note = f"{now}. The biggest that fits {why} is about {best}: roughly {_fmt(est)} blocks."
    if best < size:
        note = f"{now}: too big for {why}. Size {best} fits: roughly {_fmt(est)} blocks."
    return {"patch": {"size": best}, "note": note}


def layer_areas(grid: VoxelGrid) -> np.ndarray:
    """(height,) area of the model's cross-section on every layer, from the bottom up (the inside
    of a shell counts, so a hollow plinth reads as wide as a solid one)."""
    occ = grid.dense_mask(pad=0)  # (dx, dy, dz)
    out = np.zeros(occ.shape[1], dtype=np.int64)
    for y in range(occ.shape[1]):
        layer = occ[:, y, :]
        if layer.any():
            out[y] = int(ndimage.binary_fill_holes(layer).sum())
    return out


def find_stand(areas: np.ndarray) -> tuple[int, float]:
    """(layers, ratio): how many bottom layers form a stand, ground slab or plinth, judged by the
    biggest drop in cross-section going up, and how sharp that drop is. (0, ratio) when the
    bottom is no wider than what sits on it."""
    n = len(areas)
    if n < 8:
        return 0, 1.0
    best_y, best_ratio = 0, 1.0
    for y in range(2, max(3, int(n * STAND_SHARE)) + 1):
        below = float(areas[max(0, y - 3) : y].min())  # every layer just below is wide…
        above = float(areas[y : y + 3].max())  # …and every layer just above is narrow
        ratio = below / max(above, 1.0)
        if ratio > best_ratio:
            best_y, best_ratio = y, ratio
    return (best_y, best_ratio) if best_ratio >= STAND_RATIO else (0, best_ratio)


def auto_cut(grid: VoxelGrid | None) -> dict[str, Any]:
    if grid is None or grid.count == 0:
        return {"patch": {}, "note": "Build the model first, then Auto can measure it."}
    areas = layer_areas(grid)
    layers, ratio = find_stand(areas)
    n = len(areas)
    if layers == 0:
        note = (
            "No stand or ground slab found: the bottom layers are no more than "
            f"{max(ratio, 1.0):.1f}× wider than what sits on them, so nothing is cut."
        )
        return {"patch": {"cut_below": 0.0, "cut_above": 0.0}, "note": note}
    note = (
        f"Cut off the bottom {layers} layers: a stand or ground slab {ratio:.1f}× wider than the "
        "model sitting on it. A flat floor closes the cut."
    )
    patch = {"cut_below": layers / n, "cut_above": 0.0, "cut_cap": True, "cut_tidy": True}
    return {"patch": patch, "note": note}


def enclosed(grid: VoxelGrid) -> int:
    """Empty cells sealed off inside the shell (0 when the shell has gaps)."""
    occ = grid.dense_mask(pad=1)
    return int((ndimage.binary_fill_holes(occ) & ~occ).sum())


def auto_surface(current: VoxelGrid, tighter: VoxelGrid, algorithm: str, textured: int) -> dict[str, Any]:
    """Standard (`ray`) vs the tighter shell (`ncrb`): take the tighter one unless it opens gaps
    the standard one did not have (its inside stops being sealed off)."""
    sample = {"multisample": True}
    why_sample = (
        f"Smooth texture sampling on: the model has {textured} texture{'s' if textured != 1 else ''}, "
        "and averaging takes the speckle out."
        if textured
        else "Smooth texture sampling on (no textures here, so it costs nothing)."
    )
    a, b = current, tighter
    sealed_a, sealed_b = enclosed(a), enclosed(b)
    leaks = sealed_a > 0 and sealed_b < 0.5 * sealed_a
    if leaks:
        note = (
            "Standard surface: the tighter shell leaves gaps in this model (its inside is no longer "
            f"sealed). {why_sample}"
        )
        return {"patch": {"algorithm": "ray", **sample}, "note": note}
    saved = a.count - b.count
    note = (
        f"Tighter shell (ncrb): {_fmt(abs(saved))} {'fewer' if saved >= 0 else 'more'} blocks than "
        f"{'Standard' if algorithm != 'ncrb' else 'the standard method'} and no new gaps. {why_sample}"
    )
    return {"patch": {"algorithm": "ncrb", **sample}, "note": note}


def auto_blocks_advanced(grid: VoxelGrid | None, atlas: Atlas, palette: Palette) -> dict[str, Any]:
    """Visible faces: on when allowed blocks differ between top and sides. Colour distance: the
    one whose picks sit closer to the model's colours as the eye sees them (LAB ΔE)."""
    from ..colour import srgb_to_lab

    idx = atlas.index_of(list(palette.blocks))
    if not idx:
        return {"patch": {}, "note": "The palette is empty."}
    faces = np.asarray(atlas.face_colours[idx][:, :, :3], dtype=np.float64)
    spread = (faces.max(axis=1) - faces.min(axis=1)).max(axis=1)
    two_faced = int((spread > 0.08).sum())
    patch: dict[str, Any] = {"contextual": True, "lighting": False}
    notes = [
        f"Match the faces you can see: on, {two_faced} of your blocks look different on top and on the sides."
        if two_faced
        else "Match the faces you can see: on (none of your blocks differ by face, so it changes nothing)."
    ]
    if grid is not None and grid.count:
        cols = np.clip(grid.colours[:, :3], 0, 1).astype(np.float64)
        if len(cols) > 20000:
            cols = cols[np.random.default_rng(0).choice(len(cols), 20000, replace=False)]
        pal = np.clip(atlas.colours[idx][:, :3], 0, 1).astype(np.float64)
        lab_c, lab_p = srgb_to_lab(cols), srgb_to_lab(pal)
        err = {}
        for space, (c, p) in {"rgb": (cols, pal), "lab": (lab_c, lab_p)}.items():
            pick = ((c[:, None, :] - p[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
            err[space] = float(np.linalg.norm(lab_c - lab_p[pick], axis=1).mean())
        space = "lab" if err["lab"] < err["rgb"] * 0.98 else "rgb"
        patch["colour_space"] = space
        notes.append(
            f"Colour distance {space.upper()}: its picks are off by {err[space]:.1f} on average to the eye, "
            f"against {err['lab' if space == 'rgb' else 'rgb']:.1f}."
        )
    notes.append("Light up dark places: off (it only matters for spaces you walk into).")
    return {"patch": patch, "note": " ".join(notes)}
