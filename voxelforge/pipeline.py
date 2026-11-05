"""Pipeline: Config → Mesh → VoxelGrid → BlockGrid → files. Each stage is a pure function;
`run()` strings them together with timings and a tqdm stage bar."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .assign import AssignSettings, assign_blocks
from .atlas import Atlas, load_atlas
from .blockgrid import BlockGrid
from .config import Config
from .exporters import export_blocks
from .importers import load_mesh
from .mesh import Mesh
from .modifiers import ModifierContext, apply_block_modifiers, apply_voxel_modifiers
from .palette import Palette, resolve_palette
from .preprocess import PreprocessContext, apply_preprocess
from .render import RenderSettings, render_views
from .report import Report, build_report, format_table, write_json
from .voxelgrid import VoxelGrid
from .voxelise import VoxeliseSettings, voxelise

log = logging.getLogger("voxelforge")


@dataclass
class RunResult:
    mesh: Mesh | None = None
    voxels: VoxelGrid | None = None
    blocks: BlockGrid | None = None
    outputs: list[Path] = field(default_factory=list)
    renders: list[Path] = field(default_factory=list)
    report: Report | None = None
    report_path: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@contextmanager
def _timed(name: str, timings: dict[str, float], bar: Any = None) -> Iterator[None]:
    t0 = time.perf_counter()
    if bar is not None:
        bar.set_description(name)
    yield
    dt = time.perf_counter() - t0
    timings[name] = dt
    log.info("%s: %.2fs", name, dt)
    if bar is not None:
        bar.update(1)


def _warn(result: RunResult, messages: list[str]) -> None:
    for m in messages:
        if m not in result.warnings:
            result.warnings.append(m)
            log.warning(m)


# -- stage functions ----------------------------------------------------------------------------------
def stage_import(config: Config) -> Mesh:
    if not config.input:
        raise ValueError("no input model given")
    mesh = load_mesh(config.resolve_path(config.input), config.materials or None, config.image_axis)
    mesh.warnings.extend(mesh.validate(config.voxelise.constraint_axis))
    log.info(
        "Imported %s: %s vertices, %s triangles",
        config.input,
        f"{mesh.vertex_count:,}",
        f"{mesh.triangle_count:,}",
    )
    return mesh


def stage_preprocess(mesh: Mesh, config: Config) -> Mesh:
    ctx = PreprocessContext(seed=config.seed, base_dir=Path(config.base_dir or "."))
    out = apply_preprocess(mesh, config.preprocess, ctx)
    for line in ctx.log:
        log.debug(line)
    return out


def voxelise_settings(config: Config) -> VoxeliseSettings:
    v = config.voxelise
    return VoxeliseSettings(
        algorithm=v.algorithm,
        constraint_axis=v.constraint_axis,
        size=int(v.size),
        size_xyz=tuple(int(x) for x in v.size_xyz) if v.size_xyz else None,  # type: ignore[arg-type]
        voxel_size=v.voxel_size,
        multisample=v.multisample,
        overlap_rule=v.overlap_rule,
        fill_interior=v.fill_interior,
        seed=config.seed,
    )


def stage_voxelise(mesh: Mesh, config: Config) -> VoxelGrid:
    grid = voxelise(mesh, voxelise_settings(config))
    d = grid.dims
    log.info("Voxelised: %s voxels, dimensions %d x %d x %d", f"{grid.count:,}", d[0], d[1], d[2])
    return grid


def stage_voxel_modifiers(grid: VoxelGrid, config: Config) -> VoxelGrid:
    ctx = ModifierContext(seed=config.seed, base_dir=Path(config.base_dir or "."))
    out = apply_voxel_modifiers(grid, config.voxel_modifiers, ctx)
    for line in ctx.log:
        log.debug(line)
    return out


def load_atlas_and_palette(config: Config) -> tuple[Atlas, Palette]:
    atlas = load_atlas(config.assign.atlas)
    search = [Path(config.base_dir)] if config.base_dir else [Path.cwd()]
    palette = resolve_palette(
        config.assign.palette, atlas, config.assign.include, config.assign.exclude, search
    )
    log.info("Palette %r: %d blocks", palette.name, len(palette))
    return atlas, palette


def assign_settings(config: Config) -> AssignSettings:
    a = config.assign
    return AssignSettings(
        contextual_averaging=a.contextual_averaging,
        smoothness=a.smoothness,
        fallable=a.fallable,
        lighting=a.lighting,
        light_threshold=a.light_threshold,
        colour_space=a.colour_space,
    )


def stage_assign(grid: VoxelGrid, config: Config, atlas: Atlas, palette: Palette) -> BlockGrid:
    bg = assign_blocks(grid, atlas, palette, assign_settings(config))
    log.info("Assigned %s blocks using %d block types", f"{bg.count:,}", len(bg.palette) - 1)
    return bg


def stage_block_modifiers(bg: BlockGrid, config: Config, atlas: Atlas, palette: Palette) -> BlockGrid:
    ctx = ModifierContext(
        seed=config.seed, base_dir=Path(config.base_dir or "."), atlas=atlas, palette=palette
    )
    return apply_block_modifiers(bg, config.block_modifiers, ctx)


def export_options(config: Config) -> dict[str, Any]:
    e = config.export
    return {
        "gzipped": e.gzip,
        "mc_version": e.mc_version,
        "author": e.author,
        "description": e.description,
        "region_max": e.region_max,
        "version": e.schem_version,
        "variant": e.json_variant,
        **({"name": e.name} if e.name else {}),
    }


def stage_export(bg: BlockGrid, config: Config) -> list[Path]:
    paths = []
    for out in config.export.outputs:
        p = export_blocks(bg, out, **export_options(config))
        log.info("Wrote %s (%s bytes)", p, f"{p.stat().st_size:,}")
        paths.append(p)
    return paths


def render_settings(config: Config) -> RenderSettings:
    r = config.render
    return RenderSettings(scale=r.scale, max_px=r.max_px, ao=r.ao, colours=r.colours)


def _default_stem(config: Config) -> tuple[Path, str]:
    if config.export.outputs:
        first = Path(config.export.outputs[0])
        return first.parent, first.stem
    if config.input:
        return Path("out"), Path(config.input).stem
    return Path("out"), "voxelforge"


def stage_render(bg: BlockGrid, config: Config, atlas: Atlas | None) -> list[Path]:
    if not config.render.views:
        return []
    out_dir, stem = _default_stem(config)
    if config.render.out_dir:
        out_dir = Path(config.render.out_dir)
    views = list(config.render.views)
    if "all" in views:
        from .render import VIEWS

        views = list(VIEWS)
    paths = render_views(bg, atlas, out_dir, stem, views, render_settings(config))
    for p in paths:
        log.info("Rendered %s", p)
    return paths


def stage_report(bg: BlockGrid, config: Config) -> tuple[Report, Path | None]:
    out_dir, stem = _default_stem(config)
    report = build_report(bg, stem)
    path = None
    if config.report or config.report_path:
        path = Path(config.report_path) if config.report_path else out_dir / f"{stem}_report.json"
        write_json(report, path)
        log.info("Wrote %s", path)
    return report, path


# -- the whole run --------------------------------------------------------------------------------------
def run(config: Config, progress: bool = True, on_stage: Callable[[str], None] | None = None) -> RunResult:
    result = RunResult()
    t = result.timings
    stages = ["import", "preprocess", "voxelise", "voxel modifiers", "assign", "block modifiers", "export"]
    if config.render.views:
        stages.append("render")
    if config.report or config.report_path:
        stages.append("report")
    bar = tqdm(total=len(stages), disable=not progress, unit="stage", leave=False)
    try:
        with _timed("import", t, bar):
            mesh = stage_import(config)
            _warn(result, mesh.warnings)
        with _timed("preprocess", t, bar):
            mesh = stage_preprocess(mesh, config)
            result.mesh = mesh
        with _timed("voxelise", t, bar):
            grid = stage_voxelise(mesh, config)
        with _timed("voxel modifiers", t, bar):
            grid = stage_voxel_modifiers(grid, config)
            result.voxels = grid
        with _timed("assign", t, bar):
            atlas, palette = load_atlas_and_palette(config)
            _warn(result, palette.warnings)
            bg = stage_assign(grid, config, atlas, palette)
            _warn(result, bg.warnings)
        with _timed("block modifiers", t, bar):
            bg = stage_block_modifiers(bg, config, atlas, palette)
            result.blocks = bg
        with _timed("export", t, bar):
            result.outputs = stage_export(bg, config)
        if config.render.views:
            with _timed("render", t, bar):
                result.renders = stage_render(bg, config, atlas)
        if config.report or config.report_path:
            with _timed("report", t, bar):
                result.report, result.report_path = stage_report(bg, config)
        else:
            result.report = build_report(bg, _default_stem(config)[1])
    finally:
        bar.close()
    log.info("Total: %.2fs", sum(t.values()))
    return result


def summarize(result: RunResult, top: int = 15) -> str:
    lines = []
    if result.report is not None:
        lines.append(format_table(result.report, top))
    if result.outputs:
        lines.append("Outputs: " + ", ".join(str(p) for p in result.outputs))
    if result.renders:
        lines.append("Renders: " + ", ".join(str(p) for p in result.renders))
    if result.report_path:
        lines.append(f"Report JSON: {result.report_path}")
    if result.warnings:
        lines.append("Warnings:\n  - " + "\n  - ".join(result.warnings))
    lines.append("Timings: " + ", ".join(f"{k} {v:.2f}s" for k, v in result.timings.items()))
    return "\n".join(lines)
