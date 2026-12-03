"""Command-line interface.

schemgen convert model.obj -o build.litematic --size 120 --palette wool --render all --report
schemgen convert --config project.yaml
schemgen voxelise model.stl -o model.vf_voxels.npz
schemgen assign model.vf_voxels.npz -o model.vf_blocks.npz --palette concrete
schemgen export model.vf_blocks.npz -o model.schem -o model.mcfunction --datapack out/pack
schemgen render build.litematic --view iso --view top --slices --ghost
schemgen report build.litematic
schemgen palette list | show NAME | preview NAME -o sheet.png
schemgen generate --script heart.py -o heart.litematic --palette wool
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config
from .modifiers import parse_modifier_string
from .preprocess import parse_op_string
from .render import VIEWS

ALGORITHMS = ["ray", "bvh_ray", "ncrb", "bvh_ray_thickness", "solid"]


# -- shared argument groups ---------------------------------------------------------------------------
def _add_import_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("import / preprocess")
    g.add_argument("--image-axis", choices=["vertical", "flat"], help="orientation of an image input plane")
    g.add_argument(
        "--pre", action="append", metavar="OP", help="preprocess op, e.g. rotate=90,0,0 swap_yz center"
    )


def _add_voxelise_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("voxelise")
    g.add_argument(
        "--axis",
        choices=["x", "y", "z", "longest"],
        help="axis that --size applies to (default y; longest = the model's longest side)",
    )
    g.add_argument("--size", type=int, help="blocks along the constraint axis (default 80)")
    g.add_argument("--size-xyz", type=int, nargs=3, metavar=("W", "H", "D"), help="non-uniform fit")
    g.add_argument("--voxel-size", type=float, help="world units per block (alternative to --size)")
    g.add_argument("--algorithm", choices=ALGORITHMS, help="voxeliser (default ray)")
    g.add_argument("--multisample", dest="multisample", action="store_true", default=None)
    g.add_argument("--no-multisample", dest="multisample", action="store_false")
    g.add_argument("--overlap", choices=["average", "first"], help="overlap rule (default average)")
    g.add_argument("--fill-interior", action="store_true", default=None, help="flood-fill enclosed interiors")
    g.add_argument("--vmod", action="append", metavar="MOD", help="voxel modifier, e.g. quantise:factor=32")
    g.add_argument("--no-default-vmods", action="store_true", help="drop the default quantise+dither")


def _add_assign_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("assign")
    g.add_argument("--atlas", help="atlas name or .atlas.json path (default vanilla)")
    g.add_argument("--palette", help="preset name or palette .json (default all)")
    g.add_argument("--include", action="append", metavar="GLOB", help="add blocks (repeatable, globs ok)")
    g.add_argument("--exclude", action="append", metavar="GLOB", help="remove blocks (repeatable, globs ok)")
    g.add_argument("--palette-from-counts", metavar="REPORT_JSON", help="palette = blocks used in a report")
    g.add_argument("--smoothness", type=float, help="0.0-2.0, trades colour accuracy for flat textures")
    g.add_argument("--fallable", choices=["replace_falling", "replace_fallable", "do_nothing"])
    g.add_argument("--no-contextual", action="store_true", default=None, help="disable smart averaging")
    g.add_argument("--lighting", action="store_true", default=None, help="swap dark blocks for emissive ones")
    g.add_argument("--light-threshold", type=int, help="0-14; blocks lit below this get swapped (default 1)")
    g.add_argument("--colour-space", choices=["rgb", "lab"])
    g.add_argument(
        "--bmod", action="append", metavar="MOD", help="block modifier, e.g. merge_rare:min_count=200"
    )


def _add_export_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("export")
    g.add_argument(
        "-o", "--output", action="append", metavar="FILE", help="output file(s); format by extension"
    )
    g.add_argument("--mc-version", help="target Minecraft version for DataVersion (default 1.20.1)")
    g.add_argument("--no-gzip", action="store_true", default=None, help="write uncompressed NBT (Meteor)")
    g.add_argument(
        "--region-max", type=int, help="split .litematic into regions of at most N blocks per axis"
    )
    g.add_argument("--author")
    g.add_argument("--name")
    g.add_argument("--description")
    g.add_argument("--schem-version", type=int, choices=[2, 3])
    g.add_argument("--json-variant", choices=["indexed", "uncompressed"])
    g.add_argument(
        "--no-nbt-tile", action="store_true", default=None, help="write one oversized structure .nbt"
    )
    g.add_argument("--datapack", metavar="DIR", help="with a .mcfunction output: also build a datapack here")
    g.add_argument("--namespace", help="datapack namespace (default schemgen)")
    g.add_argument("--max-commands", type=int, help="commands per .mcfunction part (default 60000)")
    g.add_argument(
        "--gltf-mode",
        choices=["blocks", "voxels"],
        help=".glb content: atlas-textured blocks or voxel colours",
    )


def _add_render_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("render / report")
    g.add_argument("--render", action="append", metavar="VIEW", help=f"{'|'.join(VIEWS)}|all (repeatable)")
    g.add_argument(
        "--render-colours",
        choices=["textured", "block", "voxel"],
        help="textured = real block textures as in game (default); block/voxel = flat colours",
    )
    g.add_argument("--render-dir")
    g.add_argument("--max-px", type=int)
    g.add_argument("--scale", type=int, help="pixels per voxel")
    g.add_argument("--no-ao", action="store_true", default=None)
    g.add_argument("--slices", action="store_true", default=None, help=argparse.SUPPRESS)
    g.add_argument("--ghost", action="store_true", default=None, help=argparse.SUPPRESS)
    g.add_argument("--no-viewer", action="store_true", default=None, help="skip writing viewer.html")
    g.add_argument(
        "--report", action="store_true", default=None, help="print the block report and write report.txt"
    )
    g.add_argument(
        "--install",
        action="store_true",
        default=None,
        help="copy the schematic into Minecraft's schematics folder",
    )
    g.add_argument(
        "--install-dir", metavar="DIR", help="schematics folder (default: the official launcher's)"
    )
    g.add_argument(
        "--force", action="store_true", default=None, help="with --install: replace an existing file"
    )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", metavar="FILE", help="YAML/JSON project file")
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--cache", action="store_true", default=None, help="cache voxel/block stages next to the output"
    )
    p.add_argument("--dump-config", action="store_true", help="print the effective config and exit")
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("-q", "--quiet", action="store_true")


def _set(obj: Any, attr: str, value: Any) -> None:
    if value is not None:
        setattr(obj, attr, value)


def config_from_args(args: argparse.Namespace) -> Config:
    from .userconfig import load_layered

    cfg = load_layered(getattr(args, "config", None))
    if getattr(args, "input", None):
        cfg.input = args.input
    _set(cfg, "seed", getattr(args, "seed", None))
    _set(cfg, "cache", getattr(args, "cache", None))
    # import / preprocess
    _set(cfg, "image_axis", getattr(args, "image_axis", None))
    if getattr(args, "pre", None):
        cfg.preprocess = [parse_op_string(s) for s in args.pre]
    # voxelise
    v = cfg.voxelise
    _set(v, "constraint_axis", getattr(args, "axis", None))
    _set(v, "size", getattr(args, "size", None))
    _set(v, "size_xyz", getattr(args, "size_xyz", None))
    _set(v, "voxel_size", getattr(args, "voxel_size", None))
    _set(v, "algorithm", getattr(args, "algorithm", None))
    _set(v, "multisample", getattr(args, "multisample", None))
    _set(v, "overlap_rule", getattr(args, "overlap", None))
    _set(v, "fill_interior", getattr(args, "fill_interior", None))
    if getattr(args, "no_default_vmods", False):
        cfg.voxel_modifiers = []
    if getattr(args, "vmod", None):
        cfg.voxel_modifiers = [parse_modifier_string(s) for s in args.vmod]
    # assign
    a = cfg.assign
    _set(a, "atlas", getattr(args, "atlas", None))
    _set(a, "palette", getattr(args, "palette", None))
    if getattr(args, "palette_from_counts", None):
        from .palette import palette_from_counts

        a.palette = palette_from_counts(args.palette_from_counts).to_json()
    if getattr(args, "include", None):
        a.include = list(a.include) + list(args.include)
    if getattr(args, "exclude", None):
        a.exclude = list(a.exclude) + list(args.exclude)
    _set(a, "smoothness", getattr(args, "smoothness", None))
    _set(a, "fallable", getattr(args, "fallable", None))
    if getattr(args, "no_contextual", None):
        a.contextual_averaging = False
    _set(a, "lighting", getattr(args, "lighting", None))
    _set(a, "light_threshold", getattr(args, "light_threshold", None))
    _set(a, "colour_space", getattr(args, "colour_space", None))
    if getattr(args, "bmod", None):
        cfg.block_modifiers = [parse_modifier_string(s) for s in args.bmod]
    # export
    e = cfg.export
    if getattr(args, "output", None):
        e.outputs = list(args.output)
    _set(e, "mc_version", getattr(args, "mc_version", None))
    if getattr(args, "no_gzip", None):
        e.gzip = False
    _set(e, "region_max", getattr(args, "region_max", None))
    _set(e, "author", getattr(args, "author", None))
    _set(e, "name", getattr(args, "name", None))
    _set(e, "description", getattr(args, "description", None))
    _set(e, "schem_version", getattr(args, "schem_version", None))
    _set(e, "json_variant", getattr(args, "json_variant", None))
    if getattr(args, "no_nbt_tile", None):
        e.nbt_tile = False
    _set(e, "datapack", getattr(args, "datapack", None))
    _set(e, "namespace", getattr(args, "namespace", None))
    _set(e, "max_commands", getattr(args, "max_commands", None))
    _set(e, "gltf_mode", getattr(args, "gltf_mode", None))
    _set(e, "install", getattr(args, "install", None))
    _set(e, "install_dir", getattr(args, "install_dir", None))
    _set(e, "install_force", getattr(args, "force", None))
    # render / report
    r = cfg.render
    if getattr(args, "render", None):
        views: list[str] = []
        for item in args.render:
            views.extend(x.strip() for x in item.split(",") if x.strip())
        r.views = views
    _set(r, "colours", getattr(args, "render_colours", None))
    _set(r, "out_dir", getattr(args, "render_dir", None))
    _set(r, "max_px", getattr(args, "max_px", None))
    _set(r, "scale", getattr(args, "scale", None))
    if getattr(args, "no_ao", None):
        r.ao = False
    _set(r, "slices", getattr(args, "slices", None))
    _set(r, "ghost", getattr(args, "ghost", None))
    if getattr(args, "no_viewer", None):
        r.viewer = False
    if getattr(args, "report", None):
        cfg.report = True
    return cfg


def _setup_logging(args: argparse.Namespace) -> None:
    level = logging.WARNING if getattr(args, "quiet", False) else logging.INFO
    if getattr(args, "verbose", 0) >= 1:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)


# -- commands ---------------------------------------------------------------------------------------------
def cmd_convert(args: argparse.Namespace) -> int:
    from .pipeline import run, summarize

    cfg = config_from_args(args)
    if args.dump_config:
        print(cfg.dump_yaml(), end="")
        return 0
    if not cfg.input:
        print(
            "convert: an input model is required (positional INPUT or `input:` in the config)",
            file=sys.stderr,
        )
        return 2
    result = run(cfg, progress=not args.quiet)
    print(summarize(result))
    return 0


def cmd_voxelise(args: argparse.Namespace) -> int:
    from .pipeline import stage_import, stage_preprocess, stage_voxel_modifiers, stage_voxelise

    cfg = config_from_args(args)
    if args.dump_config:
        print(cfg.dump_yaml(), end="")
        return 0
    from .pipeline import is_vox_input, stage_import_voxels

    if is_vox_input(cfg):
        grid = stage_voxel_modifiers(stage_import_voxels(cfg), cfg)
    else:
        mesh = stage_preprocess(stage_import(cfg), cfg)
        grid = stage_voxel_modifiers(stage_voxelise(mesh, cfg), cfg)
    from .pipeline import run_paths

    out = Path(args.output[0]) if args.output else run_paths(cfg)[0] / "voxels.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save_npz(out)
    print(f"{out}: {grid.count:,} voxels, dims {tuple(int(d) for d in grid.dims)}")
    return 0


def cmd_assign(args: argparse.Namespace) -> int:
    from .pipeline import load_atlas_and_palette, stage_assign, stage_block_modifiers
    from .voxelgrid import VoxelGrid

    cfg = config_from_args(args)
    grid = VoxelGrid.load_npz(args.voxels)
    atlas, palette = load_atlas_and_palette(cfg)
    bg = stage_block_modifiers(stage_assign(grid, cfg, atlas, palette), cfg, atlas, palette)
    for w in palette.warnings + bg.warnings:
        logging.getLogger("schemgen").warning(w)
    out = Path(args.output[0]) if args.output else Path(args.voxels).parent / "blocks.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    bg.save_npz(out)
    print(f"{out}: {bg.count:,} blocks, {len(bg.palette) - 1} block types")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .exporters import export_blocks, load_blocks
    from .pipeline import export_options

    cfg = config_from_args(args)
    bg = load_blocks(args.blocks)
    if not args.output:
        print("export: -o FILE is required", file=sys.stderr)
        return 2
    atlas = None
    if any(str(o).lower().endswith((".glb", ".gltf")) for o in args.output):
        from .atlas import load_atlas

        atlas = load_atlas(cfg.assign.atlas)
    from .pipeline import run_paths

    _folder, _name, files = run_paths(cfg)
    for out in files:
        p = export_blocks(bg, out, atlas=atlas, **export_options(cfg))
        if p.exists():
            print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    for w in bg.warnings:
        print(f"note: {w}", file=sys.stderr)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from .atlas import load_atlas
    from .exporters import load_blocks
    from .pipeline import render_settings
    from .render import render_slices, render_views

    cfg = config_from_args(args)
    bg = load_blocks(args.blocks)
    atlas = load_atlas(cfg.assign.atlas)
    views = cfg.render.views or ([] if cfg.render.slices else ["iso"])
    if "all" in views:
        views = list(VIEWS)
    from .pipeline import run_dir_for

    src = Path(args.blocks)
    out_dir = Path(cfg.render.out_dir) if cfg.render.out_dir else run_dir_for(src) / "png"
    for p in render_views(bg, atlas, out_dir, "", views, render_settings(cfg)):
        print(p)
    if cfg.render.slices:
        slices = render_slices(bg, atlas, out_dir, "", render_settings(cfg), cfg.render.ghost)
        print(f"{len(slices)} slices in {slices[0].parent}" if slices else "no layers to slice")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .exporters import load_blocks
    from .report import build_report, format_text, write_json, write_text

    bg = load_blocks(args.blocks)
    report = build_report(bg, Path(args.blocks).stem)
    print(format_text(report, args.top))
    from .pipeline import run_dir_for

    out = Path(args.json) if args.json else run_dir_for(args.blocks) / "report.txt"
    write_text(report, out)
    write_json(report, out.with_suffix(".json"))
    print(f"report: {out}")
    return 0


def _palette_from_stash(args: argparse.Namespace, cfg: Config) -> int:
    from .atlas import load_atlas
    from .stock import STASH_EXCLUDE, palette_from_stash
    from .userconfig import default_palettes_dir

    if not args.name:
        print("palette from-stash: give the export .json", file=sys.stderr)
        return 2
    atlas = load_atlas(args.atlas or "vanilla")
    name = args.save_as or "stash"
    pal = palette_from_stash(
        args.name, atlas, name, min_count=args.min, exclude=STASH_EXCLUDE + list(args.exclude or [])
    )
    pal.description = (
        f"Stash export {Path(args.name).name}: {len(pal.stock)} block types, "
        f"{sum(pal.stock.values()):,} blocks. A build never uses more of a block than this stock."
    )
    directory = Path(cfg.palettes_dir).expanduser() if cfg.palettes_dir else default_palettes_dir()
    out = pal.save(directory)
    print(f"{out}: {len(pal)} blocks, stock for {len(pal.stock)} items ({sum(pal.stock.values()):,} blocks)")
    return 0


def cmd_palette(args: argparse.Namespace) -> int:
    from .atlas import load_atlas
    from .palette import list_presets, resolve_palette
    from .userconfig import default_palettes_dir, load_layered, palette_search_dirs

    # Same lookup as `convert`: your palettes folder (~/.schemgen/palettes) before built-ins.
    cfg = load_layered()
    search = palette_search_dirs(cfg)
    if args.action == "list":
        atlas = load_atlas(args.atlas or "vanilla")
        user_dirs = [Path(cfg.palettes_dir).expanduser()] if cfg.palettes_dir else []
        user_dirs.append(default_palettes_dir())
        user_names = sorted({p.stem for d in user_dirs if d.is_dir() for p in d.glob("*.json")})
        presets = list_presets()
        rows = [(n, "") for n in presets] + [(n, " (yours)") for n in user_names if n not in presets]
        for name, tag in rows:
            try:
                pal = resolve_palette(name, atlas, search_dirs=search)
                print(f"{name:20s} {len(pal):4d} blocks{tag}")
            except Exception as exc:  # noqa: BLE001
                print(f"{name:20s} error: {exc}")
        return 0
    if args.action == "from-stash":
        return _palette_from_stash(args, cfg)
    if not args.name:
        print("palette: NAME is required for show/preview", file=sys.stderr)
        return 2
    atlas = load_atlas(args.atlas or "vanilla")
    pal = resolve_palette(args.name, atlas, args.include, args.exclude, search)
    for w in pal.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.action == "show":
        print(f"# {pal.name}: {len(pal)} blocks")
        for b in pal.blocks:
            print(b)
        return 0
    from .swatch import palette_sheet

    out = Path(args.output[0]) if args.output else Path("out") / f"palette_{pal.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    palette_sheet(pal, atlas).save(out)
    print(out)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Run a voxel (or block) script on an empty grid, then assign/export/render like convert."""
    from .pipeline import (
        load_atlas_and_palette,
        stage_assign,
        stage_block_modifiers,
        stage_export,
        stage_render,
        stage_report,
        stage_voxel_modifiers,
    )
    from .report import format_table
    from .scripting import ScriptContext, generate_voxels, run_block_script

    cfg = config_from_args(args)
    if args.dump_config:
        print(cfg.dump_yaml(), end="")
        return 0
    script = Path(args.script)
    if not cfg.export.outputs and not cfg.export.name:
        cfg.export.name = script.stem  # run folder out/<script name>/
    atlas, palette = load_atlas_and_palette(cfg)
    sctx = ScriptContext(seed=cfg.seed, atlas=atlas, palette=palette, base_dir=Path(cfg.base_dir or "."))
    if args.kind == "block":
        import numpy as np

        from .blockgrid import AIR, BlockGrid

        empty = BlockGrid(np.zeros((0, 0, 0), np.int32), [AIR], np.zeros(3, np.int32))
        bg = run_block_script(empty, script, sctx)
    else:
        grid = stage_voxel_modifiers(generate_voxels(script, sctx), cfg)
        bg = stage_assign(grid, cfg, atlas, palette)
    bg = stage_block_modifiers(bg, cfg, atlas, palette)
    outputs = stage_export(bg, cfg, atlas)
    renders = stage_render(bg, cfg, atlas)
    report, _ = stage_report(bg, cfg)
    print(format_table(report, 15))
    print("Outputs: " + ", ".join(str(p) for p in outputs))
    if renders:
        print("Renders: " + ", ".join(str(p) for p in renders))
    for w in bg.warnings:
        print(f"note: {w}", file=sys.stderr)
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    from .studio import find_project, list_projects, project_model, projects_dir, serve

    if not args.input and not args.list:  # empty studio: drop models onto the page
        serve(None, config_from_args(args), port=args.port, open_browser=False if args.no_open else None)
        return 0
    if not args.input:
        saved = list_projects()
        if not saved:
            print(f"No saved projects yet ({projects_dir()}). Start one with: schemgen studio")
            print("then press 'save' in the studio's Saved section.")
            return 0
        print(f"Saved projects ({projects_dir()}):")
        for p in saved:
            size = f"  size {p['size']}" if p["size"] else ""
            print(f"  {p['name']:24s} {Path(p['model']).name}{size}  ({p['modified']})")
        print('\nOpen one with: schemgen studio NAME   (quote names with spaces: "my fav")')
        return 0
    arg = Path(args.input).expanduser()
    is_model = arg.is_file() and arg.suffix.lower() not in (".yaml", ".yml")
    project = None if is_model else find_project(args.input)
    if project is not None:
        # a saved name or a project.yaml: its settings layer over your config; flags still win
        args.config = str(project)
        args.input = None
        cfg = config_from_args(args)
        model = project_model(cfg, project)
    else:
        cfg = config_from_args(args)
        if not cfg.input or not Path(cfg.input).expanduser().exists():
            print(f"studio: {args.input!r} is not a model file or a saved project", file=sys.stderr)
            print("        run `schemgen studio` to list saved projects", file=sys.stderr)
            return 2
        model = Path(cfg.input).expanduser()
    name = project.stem if project is not None and project.parent == projects_dir() else None
    serve(
        model,
        cfg,
        port=args.port,
        open_browser=False if args.no_open else None,
        project=name,
        fresh=project is None,
    )
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    from .userconfig import init_user_config, layered_sources, load_layered, user_config_path

    if args.action == "init":
        try:
            p = init_user_config(force=bool(args.force))
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"wrote {p} — edit it; `schemgen config show` prints the effective settings")
        return 0
    if args.action == "path":
        print(user_config_path())
        return 0
    sources = layered_sources(getattr(args, "config", None))
    if sources:
        print("# settings files, in load order (later wins):", file=sys.stderr)
        for label, path in sources:
            print(f"#   {label}: {path}", file=sys.stderr)
    else:
        print("# no settings files found; run `schemgen config init`", file=sys.stderr)
    print(load_layered(getattr(args, "config", None)).dump_yaml(), end="")
    return 0


def cmd_atlas(args: argparse.Namespace) -> int:
    from .atlas.build_atlas import build_atlas, write_atlas

    if args.action == "build":
        if not args.jar:
            print(
                "atlas build: --jar PATH is required (a client jar or an unpacked assets directory)",
                file=sys.stderr,
            )
            return 2
        atlas, sheet, warnings = build_atlas(
            args.jar,
            args.resource_pack or [],
            args.ignore,
            tint=args.tint,
            version_blocks=args.version_blocks,
            require_blockstate=args.require_blockstate,
            extras_file=args.extra,
            extras=not args.no_extras,
        )
        json_path, png_path = write_atlas(atlas, sheet, args.out or "out/custom.atlas.json")
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        print(
            f"{json_path}: {len(atlas['blocks'])} blocks, {len(atlas['textures'])} textures; sheet {png_path}"
        )
        return 0
    if args.action == "add":
        import json

        from PIL import Image

        from .atlas.atlas import resolve_atlas_path
        from .atlas.build_atlas import add_blocks

        if not args.jar:
            print("atlas add: --jar PATH is required (where the textures come from)", file=sys.stderr)
            return 2
        src = resolve_atlas_path(args.atlas or "vanilla")
        atlas = json.loads(src.read_text())
        sheet = Image.open(src.with_suffix("").with_suffix(".png")).convert("RGBA")
        before = len(atlas["blocks"])
        atlas, sheet, warnings = add_blocks(
            atlas, sheet, args.jar, args.resource_pack or [], args.extra, args.tint
        )
        json_path, png_path = write_atlas(atlas, sheet, args.out or src)
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        added = len(atlas["blocks"]) - before
        print(f"{json_path}: {len(atlas['blocks'])} blocks (+{added}); sheet {png_path}")
        return 0
    print(f"unknown atlas action {args.action!r}", file=sys.stderr)
    return 2


def cmd_view(args: argparse.Namespace) -> int:
    from .atlas import load_atlas
    from .exporters import load_blocks
    from .viewer import write_viewer

    bg = load_blocks(args.blocks)
    atlas = load_atlas(args.atlas or "vanilla")
    from .pipeline import run_dir_for

    src = Path(args.blocks)
    out = Path(args.output[0]) if args.output else run_dir_for(src) / "viewer.html"
    p = write_viewer(bg, atlas, out, src.stem)
    print(f"{p}: open in a browser ({bg.count:,} blocks)")
    return 0


# -- art (flat text / picture designs) ------------------------------------------------------------------
def _add_art_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("design")
    g.add_argument("--font", help="bundled/system font name, a .ttf path, or 'pixel' (default Bangers)")
    g.add_argument("--height", type=int, help="total height in blocks, outline included (default 69)")
    g.add_argument("--width", type=int, help="total width in blocks (sets --size-by width unless --stretch)")
    g.add_argument("--size-by", choices=["height", "width"], help="which size is set; the other follows")
    g.add_argument("--stretch", action="store_true", default=None, help="use both --width and --height")
    g.add_argument("--weight", type=float, help="ink threshold 0.05-0.95; lower = bolder (default 0.5)")
    g.add_argument("--align", choices=["left", "center", "right"], help="multi-line alignment")
    g.add_argument("--line-spacing", type=float)
    g.add_argument("--letter-spacing", type=float, help="blocks between letters (negative = tighter)")
    g.add_argument("--image", metavar="PNG", help="a picture (alone, or behind the text)")
    g.add_argument("--image-mode", choices=["colour", "stencil"], help="colour = palette blocks (default)")
    g.add_argument("--image-threshold", type=float, help="stencil: darker than this is ink (default 0.5)")
    g.add_argument("--image-invert", action="store_true", default=None, help="stencil: light pixels are ink")
    g.add_argument("--image-size", type=int, help="picture height in blocks (default: same as --height)")
    g.add_argument("--text-offset", metavar="X,Y", help="move the text over the picture (right, down)")
    b = p.add_argument_group("blocks (a block, or a mix like 'stone*3,cobblestone')")
    b.add_argument("--fill", help="letters / stencil ink (default white_concrete)")
    b.add_argument("--outline", help="outline block; needs --outline-width")
    b.add_argument("--letter-blocks", metavar="A|B|…", help="fill per letter, repeating; empty = --fill")
    b.add_argument("--letter-outlines", metavar="A|B|…", help="outline per letter, repeating")
    b.add_argument("--outline-width", type=int)
    b.add_argument("--outline-mode", choices=["outside", "inside"])
    b.add_argument("--shadow", help="drop-shadow block")
    b.add_argument("--shadow-offset", metavar="X,Y", help="shadow offset right,down (default 2,2)")
    b.add_argument("--background", help="solid rectangle behind everything")
    b.add_argument("--padding", type=int, help="extra background blocks around the design")
    s = p.add_argument_group("shape")
    s.add_argument("--orientation", choices=["wall", "flat"], help="wall (default) or floor/ceiling")
    s.add_argument(
        "--facing", help="n|ne|e|se|s|sw|w|nw: wall = which way the front faces; flat = where the top points"
    )
    s.add_argument("--view-from", choices=["above", "below"], help="flat: floor (above) or ceiling (below)")
    s.add_argument("--no-diagonal-compensate", action="store_true", default=None,
                   help="diagonal walls: do not squash the design by 1/√2")  # fmt: skip
    s.add_argument("--depth", type=int, help="layers thick (default 1)")
    s.add_argument("--back", help="block/mix for the layers behind the front (default: same)")
    s.add_argument(
        "--temp", help="wall: a full layer in front (printing behind the world border), e.g. netherrack"
    )
    s.add_argument("--floor", help="wall: a strip under the temp layer to stand on")
    s.add_argument("--floor-depth", type=int, help="how far the floor strip reaches forward (default 2)")
    s.add_argument("--corner", help="nw|ne|sw|se: wrap the design around that world-border corner")
    s.add_argument("--split", type=int, help="corner: column where the second wall starts (default: middle)")


def _pair(text: str | None) -> list[int] | None:
    if text is None:
        return None
    parts = [int(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"expected two numbers like 2,2 — got {text!r}")
    return parts


def art_config_from_args(args: argparse.Namespace) -> Config:
    cfg = config_from_args(args)
    cfg.input = None
    a = cfg.art
    if getattr(args, "text", None):
        a.text = str(args.text)
    for key in (
        "font", "height", "width", "size_by", "stretch", "weight", "align", "line_spacing", "letter_spacing",
        "image", "image_mode", "image_threshold", "image_invert", "image_size", "fill", "outline",
        "outline_width", "outline_mode", "shadow", "background", "padding", "orientation", "facing",
        "view_from", "depth", "back", "temp", "floor", "floor_depth", "corner", "split",
    ):  # fmt: skip
        _set(a, key, getattr(args, key, None))
    if getattr(args, "no_diagonal_compensate", None):
        a.diagonal_compensate = False
    if getattr(args, "width", None) and not getattr(args, "size_by", None) and not a.stretch:
        a.size_by = "width"
    for key in ("text_offset", "shadow_offset"):
        v = _pair(getattr(args, key, None))
        if v is not None:
            setattr(a, key, v)
    for key in ("letter_blocks", "letter_outlines"):
        v = getattr(args, key, None)
        if v is not None:
            setattr(a, key, [x.strip() for x in str(v).split("|")])
    return cfg


def cmd_art(args: argparse.Namespace) -> int:
    from .art import run
    from .pipeline import summarize

    cfg = art_config_from_args(args)
    if args.dump_config:
        print(cfg.dump_yaml(), end="")
        return 0
    if not cfg.art.text.strip() and not cfg.art.image:
        print('art: give some text (schemgen art "Hello") and/or a picture (--image x.png)', file=sys.stderr)
        return 2
    result = run(cfg, progress=not args.quiet)
    print(summarize(result))
    return 0


def cmd_fonts(args: argparse.Namespace) -> int:
    from .art.fonts import catalogue, install_font, preview_sheet, resolve_font, user_fonts_dir

    if args.action == "list":
        fonts = catalogue(system=bool(args.system))
        if args.category:
            fonts = [f for f in fonts if f.category == args.category]
        for f in fonts:
            print(f"{f.name:32s} {f.category:9s} {f.source}")
        print(f"\n{len(fonts)} fonts. Drop .ttf/.otf files into {user_fonts_dir()} to add your own;")
        print("`schemgen fonts install NAME` fetches a Google Fonts family; --system adds this computer's.")
        return 0
    if args.action == "install":
        if not args.names:
            print("fonts install: give one or more Google Fonts family names", file=sys.stderr)
            return 2
        for name in args.names:
            p = install_font(name)
            print(f"installed {name} → {p}")
        return 0
    if args.action == "preview":
        fonts = catalogue(system=bool(args.system))
        if args.category:
            fonts = [f for f in fonts if f.category == args.category]
        if args.names:
            fonts = [f for f in fonts if any(resolve_font(n) == f.ref for n in args.names)]
        sheet = preview_sheet(fonts, args.text or "Schem Gen", size=args.size or 36)
        out = Path(args.output[0]) if args.output else Path("out") / "fonts.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
        print(f"{out}: {len(fonts)} fonts")
        return 0
    return 2


def cmd_art_studio(args: argparse.Namespace) -> int:
    from .art.studio import serve
    from .studio import find_project, list_projects, projects_dir

    if args.text and not Path(str(args.text)).expanduser().is_file():
        project = find_project(args.text) if not getattr(args, "image", None) else None
        if project is not None and "art" in (project.read_text() if project.is_file() else ""):
            args.config = str(project)
            args.text = None
            cfg = art_config_from_args(args)
            name = project.stem if project.parent == projects_dir() else None
            serve(cfg, port=args.port, open_browser=False if args.no_open else None, project=name)
            return 0
    elif args.text is None and not args.image:
        saved = [p for p in list_projects(kind="art")]
        if saved:
            print(f"Saved designs ({projects_dir()}):")
            for p in saved:
                print(f"  {p['name']:24s} {p['model']}  ({p['modified']})")
            print('\nOpen one with: schemgen art-studio NAME, or start fresh: schemgen art-studio "Hi there"')
            return 0
    cfg = art_config_from_args(args)
    if not cfg.art.text.strip() and not cfg.art.image:
        cfg.art.text = "Schem Gen"
    serve(cfg, port=args.port, open_browser=False if args.no_open else None, project=None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="schemgen", description="3D model → Minecraft schematic pipeline")
    parser.add_argument("--version", action="version", version=f"schemgen {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="model → schematic in one go")
    p.add_argument("input", nargs="?", help="model file (.obj/.stl/.glb/.gltf/.png/.jpg)")
    for add in (_add_import_args, _add_voxelise_args, _add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("voxelise", help="model → voxel grid .npz")
    p.add_argument("input", nargs="?")
    for add in (_add_import_args, _add_voxelise_args, _add_common):
        add(p)
    p.add_argument("-o", "--output", action="append", metavar="FILE")
    p.set_defaults(func=cmd_voxelise)

    p = sub.add_parser("assign", help="voxel grid .npz → block grid .npz")
    p.add_argument("voxels")
    for add in (_add_assign_args, _add_common):
        add(p)
    p.add_argument("-o", "--output", action="append", metavar="FILE")
    p.set_defaults(func=cmd_assign)

    p = sub.add_parser("export", help="block grid (.npz/.litematic/.schem/.schematic/.nbt/.json) → file(s)")
    p.add_argument("blocks")
    for add in (_add_export_args, _add_common):
        add(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("render", help="PNG previews / layer slices of a block grid or schematic")
    p.add_argument("blocks")
    p.add_argument("--view", dest="render", action="append", metavar="VIEW", help=f"{'|'.join(VIEWS)}|all")
    p.add_argument("--render-colours", choices=["textured", "block", "voxel"])
    p.add_argument("--render-dir", "--out-dir", dest="render_dir")
    p.add_argument("--max-px", type=int)
    p.add_argument("--scale", type=int)
    p.add_argument("--no-ao", action="store_true", default=None)
    p.add_argument("--slices", action="store_true", default=None)
    p.add_argument("--ghost", action="store_true", default=None)
    p.add_argument("--atlas")
    _add_common(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("report", help="block counts in shulkers/stacks")
    p.add_argument("blocks")
    p.add_argument("--json", metavar="FILE")
    p.add_argument("--top", type=int)
    _add_common(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser(
        "palette", help="list / show / preview palettes; from-stash EXPORT.json builds one with stock counts"
    )
    p.add_argument("action", choices=["list", "show", "preview", "from-stash"])
    p.add_argument("name", nargs="?", help="palette name, or the export .json for from-stash")
    p.add_argument("--save-as", help="from-stash: palette name to write (default stash)")
    p.add_argument("--min", type=int, default=1, help="from-stash: leave out blocks you have fewer of")
    p.add_argument("--atlas")
    p.add_argument("--include", action="append")
    p.add_argument("--exclude", action="append")
    p.add_argument("-o", "--output", action="append")
    _add_common(p)
    p.set_defaults(func=cmd_palette)

    p = sub.add_parser("generate", help="run a script on an empty grid (generator), then assign/export")
    p.add_argument(
        "--script",
        required=True,
        help="python file with apply(vx, ctx) (or apply(bl, ctx) with --kind block)",
    )
    p.add_argument("--kind", choices=["voxel", "block"], default="voxel")
    for add in (_add_voxelise_args, _add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser(
        "studio", help="live tweaking in the browser: model → blocks with sliders and a palette editor"
    )
    p.add_argument(
        "input",
        nargs="?",
        help="model file, a saved project name, or a project.yaml; omit for an empty studio "
        "(drag models onto the page)",
    )
    p.add_argument("--list", action="store_true", help="list saved projects and exit")
    p.add_argument("--port", type=int)
    p.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    for add in (_add_import_args, _add_voxelise_args, _add_assign_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_studio)

    p = sub.add_parser("art", help="text in any font and/or a picture → a flat wall or floor design")
    p.add_argument("text", nargs="?", help="the words (use \\n or a quoted newline for several lines)")
    _add_art_args(p)
    for add in (_add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_art)

    p = sub.add_parser("fonts", help="list / install / preview fonts for `schemgen art`")
    p.add_argument("action", choices=["list", "install", "preview"])
    p.add_argument("names", nargs="*", help="install: Google Fonts family names; preview: only these fonts")
    p.add_argument(
        "--category", help="bold|graffiti|horror|retro|scifi|pixel|script|stencil|western|fancy|user|system"
    )
    p.add_argument("--system", action="store_true", help="include the fonts installed on this computer")
    p.add_argument("--text", help="preview: sample text (default Schem Gen)")
    p.add_argument("--size", type=int, help="preview: pixel size (default 36)")
    p.add_argument("-o", "--output", action="append", help="preview: PNG path (default out/fonts.png)")
    p.set_defaults(func=cmd_fonts)

    p = sub.add_parser("art-studio", help="live design editor in the browser for `schemgen art`")
    p.add_argument("text", nargs="?", help="the words, or a saved design name; omit to list saved designs")
    p.add_argument("--port", type=int)
    p.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    _add_art_args(p)
    _add_assign_args(p)
    _add_common(p)
    p.set_defaults(func=cmd_art_studio)

    p = sub.add_parser("config", help="user settings file: init | show | path")
    p.add_argument("action", choices=["init", "show", "path"])
    p.add_argument("--config", metavar="FILE")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("atlas", help="build an atlas from a client jar / resource pack, or add blocks to one")
    p.add_argument("action", choices=["build", "add"])
    p.add_argument("--atlas", help="add: the atlas to extend (default vanilla); --out defaults to that file")
    p.add_argument("--extra", metavar="FILE", help="extra (non-cube) blocks list (default: the bundled one)")
    p.add_argument("--no-extras", action="store_true", help="build: do not add the extra blocks")
    p.add_argument("--jar", help="client jar (or an unpacked directory with assets/minecraft/...)")
    p.add_argument(
        "--resource-pack", action="append", metavar="ZIP_OR_DIR", help="layered over the jar (repeatable)"
    )
    p.add_argument("--ignore", metavar="FILE", help="models ignore list (default: the bundled v1 list)")
    p.add_argument("--tint", choices=["plains", "none"], default="plains", help="biome tint for grass/leaves")
    p.add_argument(
        "--version-blocks", metavar="JAR_OR_LIST", help="keep only blocks that exist in this jar / list"
    )
    p.add_argument("--require-blockstate", action="store_true", help="drop model names without a blockstate")
    p.add_argument("--out", metavar="FILE", help="output <name>.atlas.json (sheet PNG written next to it)")
    p.set_defaults(func=cmd_atlas)

    p = sub.add_parser(
        "view", help="write a self-contained three.js HTML viewer for a block grid / schematic"
    )
    p.add_argument("blocks")
    p.add_argument("-o", "--output", action="append")
    p.add_argument("--atlas")
    _add_common(p)
    p.set_defaults(func=cmd_view)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args)
    try:
        return int(args.func(args))
    except NotImplementedError as exc:
        print(f"not yet: {exc}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as exc:
        if getattr(args, "verbose", 0):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
