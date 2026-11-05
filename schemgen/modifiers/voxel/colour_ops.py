"""Colour-space voxel modifiers: noise, palette_snap, kmeans, median_cut, remap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..._types import F32, F64, AnyArray
from ...importers.materials import parse_colour
from ...voxelgrid import VoxelGrid


# -- helpers ---------------------------------------------------------------------------------
def _unique_colours(colours: F32) -> tuple[F64, AnyArray, AnyArray]:
    """Unique RGB rows (float64 0..1), inverse index and counts."""
    key = np.ascontiguousarray(colours[:, :3], dtype=np.float32)
    uniq, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return uniq.astype(np.float64), inverse.reshape(-1), counts


def _nearest(colours: F64, targets: F64) -> AnyArray:
    """Index of the nearest target (RGB euclidean) for each colour, chunked."""
    out = np.empty(len(colours), dtype=np.int64)
    for s in range(0, len(colours), 8192):
        c = colours[s : s + 8192]
        d = ((c[:, None, :] - targets[None, :, :]) ** 2).sum(axis=-1)
        out[s : s + 8192] = np.argmin(d, axis=1)
    return out


def _snap(grid: VoxelGrid, targets: F64) -> VoxelGrid:
    uniq, inverse, _ = _unique_colours(grid.colours)
    snapped = targets[_nearest(uniq, targets)][inverse]
    cols = grid.colours.copy()
    cols[:, :3] = snapped.astype(np.float32)
    return grid.replace(colours=cols)


def load_colour_list(source: Any, base_dir: Path | None = None) -> F64:
    """Colours from a list of hex strings / float triples, or a `.json` / `.txt` file of them."""
    if isinstance(source, (str, Path)) and str(source).lower().endswith((".json", ".txt")):
        p = Path(source)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        text = p.read_text()
        items: list[Any] = json.loads(text) if p.suffix.lower() == ".json" else text.split()
        if isinstance(items, dict):
            items = list(items.get("colours", items.get("colors", [])))
    else:
        items = list(source)
    if not items:
        raise ValueError("colour list is empty")
    return np.asarray([parse_colour(c)[:3] for c in items], dtype=np.float64)


def write_colour_list(colours: AnyArray, path: str | Path) -> Path:
    """Export colours (N,3) 0..1 as a hex list (.json array or .txt one-per-line)."""
    hexes = []
    for col in np.asarray(colours):
        r, g, b = (int(round(float(c) * 255)) for c in col[:3])
        hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    p = Path(path)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(hexes, indent=1))
    else:
        p.write_text("\n".join(hexes) + "\n")
    return p


# -- noise -----------------------------------------------------------------------------------
def noise_offsets(coords: AnyArray, scale: float, seed: int) -> F64:
    """OpenSimplex noise in [-1, 1] sampled at `coords * scale`, evaluated per y-slab with
    `noise3array` (vectorised) and gathered at the voxel positions."""
    import opensimplex

    opensimplex.seed(int(seed))
    c = np.asarray(coords, dtype=np.int64)
    out = np.zeros(len(c), dtype=np.float64)
    if len(c) == 0:
        return out
    lo = c.min(axis=0)
    xs = np.arange(lo[0], c[:, 0].max() + 1)
    zs = np.arange(lo[2], c[:, 2].max() + 1)
    for y in np.unique(c[:, 1]):
        sel = c[:, 1] == y
        slab = opensimplex.noise3array(xs * scale, np.array([y * scale]), zs * scale)  # (len(zs), 1, len(xs))
        out[sel] = slab[c[sel, 2] - lo[2], 0, c[sel, 0] - lo[0]]
    return out


def noise(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    scale = float(params.get("scale", 0.1))
    magnitude = float(params.get("magnitude", 32))
    seed = int(params.get("seed", getattr(ctx, "seed", 0)))
    if grid.count == 0 or magnitude == 0:
        return grid
    off = noise_offsets(grid.coords, scale, seed) * magnitude / 255.0
    cols = grid.colours.copy()
    cols[:, :3] += off[:, None].astype(np.float32)
    return grid.replace(colours=cols)


# -- palette_snap ------------------------------------------------------------------------------
def palette_snap(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    source = params.get("file") or params.get("colours") or params.get("colors") or params.get("value")
    if source is None:
        raise ValueError("palette_snap needs 'colours: [...]' or 'file: colours.json'")
    targets = load_colour_list(source, getattr(ctx, "base_dir", None))
    return _snap(grid, targets) if grid.count else grid


# -- kmeans ------------------------------------------------------------------------------------
def kmeans_colours(colours: F64, weights: AnyArray, k: int, iterations: int, rng: np.random.Generator) -> F64:
    """Weighted k-means on unique colours; k-means++ seeding; returns (k',3) centroids."""
    n = len(colours)
    k = max(1, min(k, n))
    w = weights.astype(np.float64)
    centres = np.empty((k, 3))
    centres[0] = colours[rng.choice(n, p=w / w.sum())]
    d2 = ((colours - centres[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        p = d2 * w
        if p.sum() <= 0:
            centres[i:] = centres[0]
            break
        centres[i] = colours[rng.choice(n, p=p / p.sum())]
        d2 = np.minimum(d2, ((colours - centres[i]) ** 2).sum(axis=1))
    for _ in range(iterations):
        assign = _nearest(colours, centres)
        new = centres.copy()
        for i in range(k):
            m = assign == i
            if m.any():
                new[i] = (colours[m] * w[m, None]).sum(axis=0) / w[m].sum()
        if np.allclose(new, centres):
            break
        centres = new
    return centres


def kmeans(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    k = int(params.get("clusters", params.get("value", 16)))
    iterations = int(params.get("iterations", 20))
    seed = params.get("seed")
    rng = np.random.default_rng(int(seed)) if seed is not None else ctx.rng(2)
    if grid.count == 0:
        return grid
    uniq, _, counts = _unique_colours(grid.colours)
    centres = kmeans_colours(uniq, counts, k, iterations, rng)
    return _snap(grid, centres)


# -- median cut ---------------------------------------------------------------------------------
def median_cut_colours(colours: F64, weights: AnyArray, count: int) -> F64:
    """Classic median cut: split the box with the largest channel range at its weighted median."""
    boxes = [np.arange(len(colours))]
    while len(boxes) < count:
        # pick the box with the largest range (only boxes with >1 colour can split)
        best, best_range = -1, -1.0
        for i, idx in enumerate(boxes):
            if len(idx) < 2:
                continue
            r = float((colours[idx].max(axis=0) - colours[idx].min(axis=0)).max())
            if r > best_range:
                best, best_range = i, r
        if best < 0:
            break
        idx = boxes.pop(best)
        ch = int(np.argmax(colours[idx].max(axis=0) - colours[idx].min(axis=0)))
        order = idx[np.argsort(colours[idx, ch], kind="stable")]
        cw = np.cumsum(weights[order])
        split = int(np.searchsorted(cw, cw[-1] / 2.0)) + 1
        split = min(max(split, 1), len(order) - 1)
        boxes.extend([order[:split], order[split:]])
    w = weights.astype(np.float64)
    return np.asarray([(colours[idx] * w[idx, None]).sum(axis=0) / w[idx].sum() for idx in boxes])


def median_cut(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    count = int(params.get("count", params.get("value", 16)))
    if grid.count == 0:
        return grid
    uniq, _, counts = _unique_colours(grid.colours)
    return _snap(grid, median_cut_colours(uniq, counts, max(1, count)))


# -- remap ---------------------------------------------------------------------------------------
def influence_radius(influence: float) -> float:
    """Influence 1–100 → RGB distance radius in 0–255 units: 1 = exact match only, 100 = the
    whole cube (441.7); 60 ≈ 263, which catches "similar" shades."""
    f = (max(1.0, min(100.0, float(influence))) - 1.0) / 99.0
    return float(f * 255.0 * np.sqrt(3.0))


def remap(grid: VoxelGrid, params: dict[str, Any], ctx: Any) -> VoxelGrid:
    mappings = params.get("mappings")
    if not mappings:
        if "from" in params and "to" in params:
            mappings = [params]
        else:
            raise ValueError("remap needs 'mappings: [{from, to, influence}]'")
    mode = str(params.get("mode", "stacked"))
    if grid.count == 0:
        return grid
    cols = grid.colours.copy()
    rgb255 = cols[:, :3].astype(np.float64) * 255.0
    sources = np.asarray([parse_colour(m["from"])[:3] for m in mappings], dtype=np.float64) * 255.0
    targets = np.asarray([parse_colour(m["to"])[:3] for m in mappings], dtype=np.float64) * 255.0
    radii = np.asarray([influence_radius(m.get("influence", 1)) for m in mappings])
    if mode == "stacked":
        for src, dst, r in zip(sources, targets, radii, strict=True):
            d = np.sqrt(((rgb255 - src) ** 2).sum(axis=1))
            hit = d <= r + 1e-6
            rgb255[hit] = dst
    elif mode == "closest":
        d = np.sqrt(((rgb255[:, None, :] - sources[None, :, :]) ** 2).sum(axis=-1))  # (N, M)
        in_range = d <= radii[None, :] + 1e-6
        d_masked = np.where(in_range, d, np.inf)
        best = np.argmin(d_masked, axis=1)
        hit = in_range.any(axis=1)
        rgb255[hit] = targets[best[hit]]
    else:
        raise ValueError("remap mode must be 'stacked' or 'closest'")
    cols[:, :3] = (rgb255 / 255.0).astype(np.float32)
    return grid.replace(colours=cols)
