"""Pipeline: Config → Mesh → VoxelGrid → BlockGrid → files. Each stage is a pure function;
`run()` strings them together with timings, a tqdm stage bar and optional on-disk caching of
the voxel and block stages (`cache: true` → `<out>/<stem>.vf_voxels.npz`, `.vf_blocks.npz`)."""

from __future__ import annotations

import hashlib
import json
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
from .constants import namespace_block
from .exporters import export_blocks
from .importers import load_mesh
from .mesh import Mesh
from .modifiers import ModifierContext, apply_block_modifiers, apply_voxel_modifiers
from .palette import Palette, resolve_palette
from .preprocess import PreprocessContext, apply_preprocess
from .render import RenderSettings, render_slices, render_views
from .report import Report, build_report, format_table, write_json, write_text
from .voxelgrid import VoxelGrid
from .voxelise import VoxeliseSettings, voxelise

log = logging.getLogger("schemgen")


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
    cached: list[str] = field(default_factory=list)
    viewer: Path | None = None
    installed: list[Path] = field(default_factory=list)
    project: Path | None = None  # project.yaml in the run folder: every setting of this run


@contextmanager
def _timed(name: str, timings: dict[str, float], bar: Any = None) -> Iterator[None]:
    t0 = time.perf_counter()
    if bar is not None:
        bar.set_description(name)
    yield
    dt = time.perf_counter() - t0
    timings[name] = dt
    log.debug("%s: %.2fs", name, dt)  # the summary lists the slow stages; -v shows them all
    if bar is not None:
        bar.update(1)


def _warn(result: RunResult, messages: list[str]) -> None:
    for m in messages:
        if m not in result.warnings:
            result.warnings.append(m)
            log.warning(m)


# -- stage functions ----------------------------------------------------------------------------------
def is_vox_input(config: Config) -> bool:
    return bool(config.input) and str(config.input).lower().endswith(".vox")


def stage_import_voxels(config: Config) -> VoxelGrid:
    """A `.vox` input is already voxels: load it and skip preprocess/voxelise."""
    from .importers.vox import load_vox

    if not config.input:
        raise ValueError("no input model given")
    grid = load_vox(config.resolve_path(config.input))
    d = grid.dims
    log.info(
        "Imported %s: %s voxels, dimensions %d x %d x %d", config.input, f"{grid.count:,}", d[0], d[1], d[2]
    )
    return grid


def stage_import(config: Config) -> Mesh:
    if not config.input:
        raise ValueError("no input model given")
    path = config.resolve_path(config.input).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {config.input} (looked for {path.resolve()})")
    mesh = load_mesh(path, config.materials or None, config.image_axis)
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


def stage_voxel_modifiers(grid: VoxelGrid, config: Config, ctx: ModifierContext | None = None) -> VoxelGrid:
    ctx = ctx or ModifierContext(seed=config.seed, base_dir=Path(config.base_dir or "."))
    out = apply_voxel_modifiers(grid, config.voxel_modifiers, ctx)
    for line in ctx.log:
        log.debug(line)
    return out


def load_atlas_and_palette(config: Config) -> tuple[Atlas, Palette]:
    from .userconfig import palette_search_dirs

    atlas = load_atlas(config.assign.atlas)
    search = palette_search_dirs(config)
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
        bias={namespace_block(k): float(v) for k, v in (a.bias or {}).items()},
        match=a.match,
        balance=a.balance,
    )


def stage_assign(grid: VoxelGrid, config: Config, atlas: Atlas, palette: Palette) -> BlockGrid:
    bg = assign_blocks(grid, atlas, palette, assign_settings(config))
    log.info("Assigned %s blocks using %d block types", f"{bg.count:,}", len(bg.palette) - 1)
    return bg


def stage_block_modifiers(bg: BlockGrid, config: Config, atlas: Atlas, palette: Palette) -> BlockGrid:
    """Block modifiers, then the fix-ups that must hold whatever they did: stock limits, gravity
    (no sand/powder over air), and min per block again (the fix-ups can leave a few of a kind;
    merge_rare only merges into blocks with stock to spare and never hangs a gravity block), then
    hand touch-ups, then the gravity check once more, always last."""
    from .gravity import support_falling

    ctx = ModifierContext(
        seed=config.seed, base_dir=Path(config.base_dir or "."), atlas=atlas, palette=palette
    )
    settings = assign_settings(config)
    touch = [m for m in config.block_modifiers if _modifier_name(m) == "touch_up"]
    bg = apply_block_modifiers(bg, [m for m in config.block_modifiers if m not in touch], ctx)
    if palette.stock:
        from .stock import limit_to_stock

        bg = limit_to_stock(bg, atlas, palette, settings)
    bg = support_falling(bg, atlas, palette, settings)
    rare = [m for m in config.block_modifiers if _modifier_name(m) == "merge_rare"]
    if rare:
        bg = apply_block_modifiers(bg, rare, ctx)
    # hand touch-ups win over every automatic step, but not over the gravity check
    bg = apply_block_modifiers(bg, [with_current_size(m, config) for m in touch], ctx)
    # always last: no gravity block may end up over air, whatever the steps above did
    return support_falling(bg, atlas, palette, settings)


def with_current_size(mod: Any, config: Config) -> Any:
    """A `touch_up` step told the model size of this run, so edits made at another size scale."""
    from .modifiers import normalise_modifier

    name, params = normalise_modifier(mod)
    return {name: {**params, "current_size": int(config.voxelise.size)}}


def _modifier_name(mod: Any) -> str | None:
    from .modifiers import normalise_modifier

    try:
        return normalise_modifier(mod)[0]
    except (TypeError, ValueError):
        return None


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
        "tile": e.nbt_tile,
        "datapack": e.datapack,
        "namespace": e.namespace,
        "max_commands": e.max_commands,
        "gltf_mode": e.gltf_mode,
        **({"name": e.name} if e.name else {}),
    }


def run_dir_for(path: str | Path) -> Path:
    """Folder that holds a file's companions (previews, report, cache): the file's own folder when
    that folder is already named after it, else `<parent>/<stem>/`."""
    p = Path(path)
    return p.parent if p.parent.name == p.stem else p.parent / p.stem


def run_paths(config: Config) -> tuple[Path, str, list[Path]]:
    """(run folder, run name, output files). Every run lives in one folder:
    no `-o`             → `out/<model name>/<model name>.litematic`
    `-o out/NAME`       → `out/NAME/NAME.litematic` (a path without an extension is a folder)
    `-o out/NAME.schem` → `out/NAME/NAME.schem`; several `-o` share the first one's folder."""
    name = config.export.name or (Path(config.input).stem if config.input else "schemgen")
    outs = [Path(o) for o in config.export.outputs]
    if not outs:
        folder = Path("out") / name
        return folder, name, [folder / f"{name}.litematic"]
    first = outs[0]
    if first.suffix == "":
        folder, name = first, first.name
    else:
        folder, name = run_dir_for(first), first.stem
    files = []
    for o in outs:
        if o.suffix == "":
            files.append(folder / f"{o.name}.litematic")
        else:
            files.append(folder / o.name)
    return folder, name, files


def stage_export(bg: BlockGrid, config: Config, atlas: Atlas | None = None) -> list[Path]:
    paths = []
    _folder, _name, files = run_paths(config)
    for out in files:
        p = export_blocks(bg, out, atlas=atlas, **export_options(config))
        if p.exists():
            log.info("Wrote %s (%s bytes)", p, f"{p.stat().st_size:,}")
        paths.append(p)
    return paths


def render_settings(config: Config) -> RenderSettings:
    r = config.render
    return RenderSettings(scale=r.scale, max_px=r.max_px, ao=r.ao, colours=r.colours)


def stage_render(bg: BlockGrid, config: Config, atlas: Atlas | None) -> list[Path]:
    if not config.render.views and not config.render.slices:
        return []
    out_dir, _name, _files = run_paths(config)
    if config.render.out_dir:
        out_dir = Path(config.render.out_dir)
    paths: list[Path] = []
    views = list(config.render.views)
    if "all" in views:
        from .render import VIEWS

        views = list(VIEWS)
    if views:
        paths.extend(render_views(bg, atlas, out_dir / "png", "", views, render_settings(config)))
    if config.render.slices:
        slices = render_slices(bg, atlas, out_dir, "", render_settings(config), config.render.ghost)
        log.info("Rendered %d slices into %s", len(slices), slices[0].parent if slices else out_dir)
        paths.extend(slices[:1])
    for p in paths:
        log.info("Rendered %s", p)
    return paths


def stage_report(bg: BlockGrid, config: Config) -> tuple[Report, Path | None]:
    out_dir, name, _files = run_paths(config)
    report = build_report(bg, name)
    path = None
    if config.report or config.report_path:
        path = Path(config.report_path) if config.report_path else out_dir / "report.txt"
        write_text(report, path)
        write_json(report, path.with_suffix(".json"))  # machine-readable twin, used by --palette-from-counts
        log.info("Wrote %s", path)
    return report, path


def stage_viewer(bg: BlockGrid, config: Config, atlas: Atlas | None) -> Path | None:
    if not config.render.viewer:
        return None
    from .viewer import write_viewer

    out_dir, name, _files = run_paths(config)
    p = write_viewer(bg, atlas, out_dir / "viewer.html", name)
    log.info("Wrote %s", p)
    return p


PROJECT_HEADER = "# Schem Gen project: every setting of this run.\n"


def stage_project(config: Config) -> Path | None:
    """Write `project.yaml` into the run folder so the run can be repeated (`schemgen convert
    --config`) or reopened in the studio (`schemgen studio`). The model path is made absolute so
    the file works from any folder. A run started from that very file leaves it alone."""
    folder, _name, _files = run_paths(config)
    path = folder / "project.yaml"
    if config.source and Path(config.source).resolve() == path.resolve():
        return path
    data = config.to_dict()
    if config.input:
        data["input"] = str(config.resolve_path(config.input).expanduser().resolve())
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PROJECT_HEADER + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def default_schematics_dir() -> Path:
    """Litematica's schematics folder for the official launcher on this OS."""
    import os
    import sys

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "minecraft" / "schematics"
    if sys.platform.startswith("win"):
        return (
            Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / ".minecraft" / "schematics"
        )
    return Path.home() / ".minecraft" / "schematics"


def stage_install(paths: list[Path], config: Config) -> tuple[list[Path], list[str]]:
    """Copy exported schematics into the Minecraft schematics folder (`--install`)."""
    import shutil

    e = config.export
    if not e.install:
        return [], []
    target_dir = Path(e.install_dir).expanduser() if e.install_dir else default_schematics_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    warnings: list[str] = []
    for p in paths:
        if p.suffix.lower() not in (".litematic", ".schem", ".schematic", ".nbt"):
            continue
        dest = target_dir / p.name
        if dest.exists() and not e.install_force:
            warnings.append(f"install: {dest} already exists; add --force to replace it")
            continue
        shutil.copy2(p, dest)
        installed.append(dest)
        log.info("Installed %s", dest)
    return installed, warnings


# -- stage cache ------------------------------------------------------------------------------------------
def _input_signature(config: Config) -> dict[str, Any]:
    sig: dict[str, Any] = {"input": config.input}
    if config.input:
        p = config.resolve_path(config.input)
        if p.exists():
            st = p.stat()
            sig["size"] = st.st_size
            sig["mtime"] = int(st.st_mtime)
    return sig


def voxel_cache_key(config: Config) -> str:
    d = config.to_dict()
    payload = {
        "input": _input_signature(config),
        "materials": d["materials"],
        "image_axis": d["image_axis"],
        "preprocess": d["preprocess"],
        "voxelise": d["voxelise"],
        "voxel_modifiers": d["voxel_modifiers"],
        "seed": d["seed"],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _palette_signature(config: Config) -> Any:
    """Contents of a named palette file, so editing it (e.g. new stock counts) re-runs assignment."""
    if not isinstance(config.assign.palette, str):
        return None
    from .palette import _load_definition
    from .userconfig import palette_search_dirs

    try:
        return _load_definition(config.assign.palette, palette_search_dirs(config))
    except (OSError, ValueError):
        return None


# bump when assignment / block-modifier behaviour changes so old block caches are not reused
BLOCKS_VERSION = 4  # 2: merge_rare after stock; 3: gravity check last; 4: shared made-from stock


def block_cache_key(config: Config) -> str:
    d = config.to_dict()
    payload = {
        "voxels": voxel_cache_key(config),
        "assign": d["assign"],
        "palette_file": _palette_signature(config),
        "block_modifiers": d["block_modifiers"],
        "blocks_version": BLOCKS_VERSION,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def cache_paths(config: Config) -> tuple[Path, Path]:
    out_dir, _name, _files = run_paths(config)
    return out_dir / "cache_voxels.npz", out_dir / "cache_blocks.npz"


def _cache_valid(path: Path, key: str) -> bool:
    keyfile = path.with_suffix(path.suffix + ".key")
    return path.exists() and keyfile.exists() and keyfile.read_text().strip() == key


def _cache_store(path: Path, key: str, save: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path)
    path.with_suffix(path.suffix + ".key").write_text(key + "\n")


# -- the whole run --------------------------------------------------------------------------------------
def run(config: Config, progress: bool = True) -> RunResult:
    result = RunResult()
    t = result.timings
    stages = ["import", "preprocess", "voxelise", "voxel modifiers", "assign", "block modifiers", "export"]
    if config.render.views or config.render.slices:
        stages.append("render")
    if config.report or config.report_path:
        stages.append("report")
    bar = tqdm(total=len(stages), disable=not progress, unit="stage", leave=False)
    vox_path, blk_path = cache_paths(config)
    vkey = voxel_cache_key(config) if config.cache else ""
    bkey = block_cache_key(config) if config.cache else ""
    try:
        grid: VoxelGrid | None = None
        if config.cache and _cache_valid(vox_path, vkey):
            grid = VoxelGrid.load_npz(vox_path)
            result.cached.append("voxels")
            log.info("Loaded cached voxels from %s (%s voxels)", vox_path, f"{grid.count:,}")
            for name in ("import", "preprocess", "voxelise", "voxel modifiers"):
                t[name] = 0.0
                bar.update(1)
        elif is_vox_input(config):
            with _timed("import", t, bar):
                grid = stage_import_voxels(config)
            for name in ("preprocess", "voxelise"):
                t[name] = 0.0
                bar.update(1)
            with _timed("voxel modifiers", t, bar):
                grid = stage_voxel_modifiers(grid, config)
            if config.cache:
                _cache_store(vox_path, vkey, grid.save_npz)
        else:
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
            if config.cache:
                _cache_store(vox_path, vkey, grid.save_npz)
        result.voxels = grid

        with _timed("assign", t, bar):
            atlas, palette = load_atlas_and_palette(config)
            _warn(result, palette.warnings)
            if config.cache and _cache_valid(blk_path, bkey):
                bg = BlockGrid.load_npz(blk_path)
                result.cached.append("blocks")
                log.info("Loaded cached blocks from %s", blk_path)
            else:
                bg = stage_assign(grid, config, atlas, palette)
                _warn(result, bg.warnings)
        with _timed("block modifiers", t, bar):
            if "blocks" not in result.cached:
                bg = stage_block_modifiers(bg, config, atlas, palette)
                _warn(result, bg.warnings)
                if config.cache:
                    _cache_store(blk_path, bkey, bg.save_npz)
            result.blocks = bg
        with _timed("export", t, bar):
            result.outputs = stage_export(bg, config, atlas)
            _warn(result, bg.warnings)
            result.viewer = stage_viewer(bg, config, atlas)
            result.installed, install_warnings = stage_install(result.outputs, config)
            _warn(result, install_warnings)
            result.project = stage_project(config)
        if config.render.views or config.render.slices:
            with _timed("render", t, bar):
                result.renders = stage_render(bg, config, atlas)
        if config.report or config.report_path:
            with _timed("report", t, bar):
                result.report, result.report_path = stage_report(bg, config)
        else:
            result.report = build_report(bg, run_paths(config)[1])
    finally:
        bar.close()
    log.debug("Total: %.2fs", sum(t.values()))
    return result


def _size(path: Path) -> str:
    n = path.stat().st_size if path.exists() else 0
    return f"{n / 1048576:.1f} MB" if n >= 1048576 else f"{max(1, round(n / 1024)):,} KB"


def summarize(result: RunResult, top: int = 15) -> str:
    """What a run did, for the terminal: the materials table, then where everything went."""
    lines = []
    if result.report is not None:
        lines += [format_table(result.report, top), ""]
    rows: list[tuple[str, str]] = []
    for p in result.outputs:
        rows.append(("Wrote", f"{p}  ({_size(p)})" if p.exists() else str(p)))
    for p in result.installed:
        rows.append(("Copied into Minecraft", str(p)))
    if result.renders:
        folder = result.renders[0].parent
        names = ", ".join(p.stem for p in result.renders if p.parent == folder)
        rows.append(("Previews", f"{folder}/  ({names})"))
        rows += [("", str(p)) for p in result.renders if p.parent != folder]
    if result.viewer:
        rows.append(("3D viewer", f"{result.viewer}  (open it in a browser)"))
    if result.report_path:
        rows.append(("Materials list", str(result.report_path)))
    if result.project:
        rows.append(
            ("Project file", f"{result.project}  (`schemgen studio {result.project}` to tweak it live)")
        )
    width = max((len(k) for k, _ in rows), default=0)
    last = None
    for key, value in rows:
        lines.append(f"{key if key != last else '':<{width}}  {value}")
        last = key
    if result.cached:
        lines.append("From cache: " + ", ".join(result.cached))
    if result.warnings:
        lines.append("Notes:\n  - " + "\n  - ".join(result.warnings))
    total = sum(result.timings.values())
    slow = [f"{k} {v:.1f}s" for k, v in result.timings.items() if v >= 0.05]
    lines.append(f"Took {total:.1f}s" + (f" ({', '.join(slow)})" if slow else ""))
    return "\n".join(lines)
