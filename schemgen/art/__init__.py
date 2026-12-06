"""`schemgen art` — flat designs: text in any font and/or a picture → a one-block-thick (or
thicker) wall or floor piece → the usual exporters, previews and report.

Pipeline: `ArtConfig` → `canvas.compose` (2-D block grid) → `place.place` (world coordinates)
→ `BlockGrid`. Colour pictures go through the normal voxel modifiers + block assignment with
the configured palette, so dithering, smoothness and your palette all apply.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .._types import F32, BoolArray
from ..atlas import Atlas
from ..blockgrid import AIR, BlockGrid
from ..config import ArtConfig, Config
from ..constants import namespace_block
from ..palette import Palette, resolve_palette
from ..voxelgrid import VoxelGrid
from .canvas import BlockPick, Canvas, compose, text_item
from .fonts import resolve_font
from .place import SQUASH_DIAGONAL, is_diagonal, normalise_corner, normalise_facing, place

log = logging.getLogger("schemgen.art")

__all__ = ["BlockPick", "Canvas", "build", "build_canvas", "design_name", "run"]


def design_name(cfg: Config) -> str:
    a = cfg.art
    if cfg.export.name:
        return cfg.export.name
    if a.text.strip():
        s = re.sub(r"[^A-Za-z0-9]+", "_", a.text.strip()).strip("_")
        return s[:40] or "text"
    if a.image:
        return Path(a.image).stem
    return "art"


def colour_block_mapper(cfg: Config, atlas: Atlas, palette: Palette) -> Any:
    """Picture colours → block names through the normal modifiers + assignment."""
    from dataclasses import replace

    from ..assign import assign_blocks
    from ..pipeline import assign_settings, stage_voxel_modifiers

    def mapper(colours: F32, mask: BoolArray) -> np.ndarray:
        H, W = mask.shape
        rows, cols = np.nonzero(mask)
        coords = np.stack([cols, H - 1 - rows, np.zeros_like(cols)], 1).astype(np.int32)
        grid = VoxelGrid(coords, colours[rows, cols].astype(np.float32), np.ones(len(rows), np.int32))
        grid = stage_voxel_modifiers(grid, cfg)
        settings = assign_settings(cfg)
        a = cfg.art
        if a.orientation == "flat":  # nothing is "over air" on a floor; on a ceiling everything is
            settings = replace(
                settings, fallable="do_nothing" if a.view_from != "below" else "replace_fallable"
            )
        bg = assign_blocks(grid, atlas, palette, settings)
        out = np.full((H, W), AIR, dtype=object)
        local = grid.coords - bg.origin
        idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
        pal = np.array(bg.palette, dtype=object)
        out[H - 1 - grid.coords[:, 1], grid.coords[:, 0]] = pal[idx]
        return out

    return mapper


def picture_palette(a: ArtConfig, atlas: Atlas, palette: Palette) -> Palette:
    """The blocks a colour picture may use: `image_blocks` when set, else the palette."""
    blocks = [namespace_block(str(n).strip()) for n in a.image_blocks or [] if str(n).strip()]
    return resolve_palette({"name": "picture blocks", "include": blocks}, atlas) if blocks else palette


def build_canvas(cfg: Config, atlas: Atlas | None = None, palette: Palette | None = None) -> Canvas:
    a: ArtConfig = cfg.art
    font_path = resolve_font(a.font) if a.text.strip() else None
    image_path = cfg.resolve_path(a.image) if a.image else None
    if image_path is not None and not image_path.is_file():
        raise FileNotFoundError(f"picture not found: {a.image}")
    facing = normalise_facing(a.facing)
    wall = a.orientation != "flat"
    corner = normalise_corner(a.corner) if wall else ""
    diagonal = is_diagonal(facing) and not corner
    squash = SQUASH_DIAGONAL if (wall and diagonal and a.diagonal_compensate) else 1.0
    rotate45 = (not wall) and diagonal
    mapper = None
    if image_path is not None and a.image_mode == "colour":
        if atlas is None or palette is None:
            from ..pipeline import load_atlas_and_palette

            atlas, palette = load_atlas_and_palette(cfg)
        palette = picture_palette(a, atlas, palette)
        mapper = colour_block_mapper(cfg, atlas, palette)
    item_fonts = []
    for raw in a.texts or []:
        item = text_item(raw, a)
        item_fonts.append(resolve_font(item["font"]) if item["font"] and str(item["text"]).strip() else None)
    if font_path is None and any(str(text_item(raw, a)["text"]).strip() for raw in a.texts or []):
        font_path = resolve_font(a.font)  # the other texts follow the main font
    rng = np.random.default_rng(int(cfg.seed))
    canvas = compose(a, font_path=font_path, colour_blocks=mapper, rng=rng, squash=squash, rotate45=rotate45,
                     image_path=image_path, item_fonts=item_fonts)  # fmt: skip
    canvas.info["font"] = str(font_path.name) if a.text.strip() and font_path is not None else ""
    return canvas


def build(
    cfg: Config, atlas: Atlas | None = None, palette: Palette | None = None, helpers: bool = True
) -> tuple[BlockGrid, Canvas]:
    """The design as a BlockGrid (+ its 2-D canvas). `helpers=False` omits temp layer and floor."""
    canvas = build_canvas(cfg, atlas, palette)
    rng = np.random.default_rng(int(cfg.seed) + 1)
    bg = place(canvas, cfg.art, rng, helpers=helpers)
    touch: list[Any] = [m for m in cfg.block_modifiers if isinstance(m, dict) and "touch_up" in m]
    if touch:  # hand touch-ups from the studio's brush
        from ..modifiers import apply_block_modifiers

        bg = apply_block_modifiers(bg, touch)
    if atlas is not None:
        missing = sorted({n for n in bg.palette[1:] if not atlas.has(n)})
        if missing:
            bg.warnings.append(
                f"{len(missing)} block(s) are not in the atlas (exported as-is): " + ", ".join(missing[:8])
            )
    log.info(
        "Design %d×%d, %s blocks, %d types", canvas.width, canvas.height, f"{bg.count:,}", len(bg.palette) - 1
    )
    return bg, canvas


def design_view(art: ArtConfig) -> str:
    """The preview that shows the design face-on: the facing side for a cardinal wall, top or
    bottom for flat art, iso otherwise."""
    if art.orientation == "flat":
        return "top"
    f = normalise_facing(art.facing)
    return f if f in ("north", "south", "east", "west") and not normalise_corner(art.corner) else "iso"


def run(cfg: Config, progress: bool = True) -> Any:
    """Build, export, render, report and install — like `pipeline.run` for a model."""
    from ..pipeline import (
        RunResult,
        load_atlas_and_palette,
        run_paths,
        stage_export,
        stage_install,
        stage_render,
        stage_report,
        stage_viewer,
    )  # fmt: skip
    from ..report import build_report

    result = RunResult()
    t = result.timings
    if not cfg.export.name:
        cfg.export.name = design_name(cfg)
    t0 = time.perf_counter()
    atlas, palette = load_atlas_and_palette(cfg)
    result.warnings.extend(palette.warnings)
    bg, canvas = build(cfg, atlas, palette)
    result.warnings.extend(bg.warnings)
    result.blocks = bg
    t["build"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    result.outputs = stage_export(bg, cfg, atlas)
    result.viewer = stage_viewer(bg, cfg, atlas)
    result.installed, install_warnings = stage_install(result.outputs, cfg)
    result.warnings.extend(install_warnings)
    t["export"] = time.perf_counter() - t0
    if cfg.render.views or cfg.render.slices:
        t0 = time.perf_counter()
        result.renders = stage_render(bg, cfg, atlas)
        if cfg.art.temp or cfg.art.floor:  # the temp layer hides the design: also draw it alone
            from ..pipeline import render_settings
            from ..render import render_view

            alone = place(canvas, cfg.art, np.random.default_rng(int(cfg.seed) + 1), helpers=False)
            out = run_paths(cfg)[0] / "png" / "design.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            render_view(alone, atlas, design_view(cfg.art), render_settings(cfg)).save(out)
            result.renders.append(out)
        t["render"] = time.perf_counter() - t0
    if cfg.report or cfg.report_path:
        result.report, result.report_path = stage_report(bg, cfg)
    else:
        result.report = build_report(bg, run_paths(cfg)[1])
    folder = run_paths(cfg)[0]
    folder.mkdir(parents=True, exist_ok=True)
    result.project = folder / "project.yaml"
    result.project.write_text(cfg.dump_yaml())
    return result
