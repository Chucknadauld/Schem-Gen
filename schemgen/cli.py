"""Command-line interface.

schemgen                                   open the app in the browser (home screen)
schemgen studio model.glb                  open a model in the live studio
schemgen art-studio "Hello"                design a text / picture wall in the live editor
schemgen convert model.obj -o out/build --size 120 --palette wool --hollow
schemgen convert --config project.yaml
schemgen art "Hello" --font Bangers --outline black_concrete --outline-width 2
schemgen render | report | view | export build.litematic
schemgen palette list | show NAME | preview NAME
schemgen pose list | show NAME
schemgen voxelise … ; schemgen assign … ; schemgen export …      (stage by stage)

`schemgen --help` prints the overview below; every command has its own `--help`.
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
    g = p.add_argument_group("the model")
    g.add_argument("--rotate", metavar="X,Y,Z", help="turn the model: degrees around each axis, e.g. 0,90,0")
    g.add_argument(
        "--swap-yz", action="store_true", default=None, help="stand up a Z-up model (most STL files)"
    )
    g.add_argument("--mirror", choices=["x", "y", "z"], help="flip the model along an axis")
    g.add_argument(
        "--pose",
        metavar="NAME",
        help="put a rigged model (.glb/.vrm with a skeleton) in a pose: a name from "
        "`schemgen pose list` or a .pose.json file",
    )
    g.add_argument(
        "--pre",
        action="append",
        metavar="STEP",
        help="any other mesh step, in order (repeatable): scale=2, translate=0,10,0, center, "
        "drop_to_floor, decimate=target_tris=200000, script=file.py",
    )
    g.add_argument(
        "--image-axis", choices=["vertical", "flat"], help="a picture input stands up (default) or lies flat"
    )


def _add_voxelise_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("size and shape")
    g.add_argument("--size", type=int, help="blocks along the side picked by --axis (default 80)")
    g.add_argument(
        "--axis",
        choices=["x", "y", "z", "longest"],
        help="the side --size measures: y = height (default), longest = the model's longest side",
    )
    g.add_argument(
        "--size-xyz",
        type=int,
        nargs=3,
        metavar=("W", "H", "D"),
        help="exact width, height, depth (stretches)",
    )
    g.add_argument("--voxel-size", type=float, help="model units per block, instead of --size")
    g.add_argument("--hollow", action="store_true", default=None, help="keep only the outer shell")
    g.add_argument("--fill-interior", action="store_true", default=None, help="fill enclosed spaces solid")
    g.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        help="how the surface is sampled: ray (default), bvh_ray, ncrb (tighter shell), "
        "bvh_ray_thickness (thicker walls), solid (watertight models)",
    )
    g.add_argument(
        "--multisample",
        dest="multisample",
        action="store_true",
        default=None,
        help="average 16 texture samples per block (default)",
    )
    g.add_argument(
        "--no-multisample", dest="multisample", action="store_false", help="one sample: faster, noisier"
    )
    g.add_argument(
        "--overlap",
        choices=["average", "first"],
        help="colour where surfaces share a block (default average)",
    )
    c = p.add_argument_group("colours")
    c.add_argument("--colours", type=int, metavar="N", help="reduce the model to N colours before matching")
    c.add_argument(
        "--vmod",
        action="append",
        metavar="MOD",
        help="colour/voxel step, in order (repeatable): quantise:factor=32, "
        "dither:mode=ordered,magnitude=32, adjust:brightness=0.1,saturation=1.3, kmeans:clusters=16, "
        "hollow_fill:mode=hollow, … (USAGE.md lists them all)",
    )
    c.add_argument("--no-default-vmods", action="store_true", help="drop the default quantise + dither")
    c.add_argument(
        "--good-lighting",
        nargs="?",
        const=1.0,
        type=float,
        metavar="AMOUNT",
        help="soft light from all around and above, baked into the colours so the shape shows from "
        "every side (0..1, default 1)",
    )
    c.add_argument(
        "--light",
        nargs="?",
        const="-35,35",
        metavar="FROM,HEIGHT",
        help="shine a light on the model so its shape shows as shading and shadows: degrees around "
        "(0 = front, negative = left) and above (default -35,35); tune with "
        "--vmod light:strength=0.4,occlusion=0.5,shadows=false",
    )


def _add_assign_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("blocks")
    g.add_argument(
        "--palette", help="which blocks may be used: a name (see `schemgen palette list`) or a .json file"
    )
    g.add_argument("--include", action="append", metavar="GLOB", help="also allow these (repeatable)")
    g.add_argument(
        "--exclude", action="append", metavar="GLOB", help='never use these, e.g. "*_terracotta" (repeatable)'
    )
    g.add_argument(
        "--palette-from-counts", metavar="REPORT_JSON", help="only the blocks an earlier build's report used"
    )
    g.add_argument(
        "--smoothness", type=float, help="0-2: higher prefers calm textures over exact colour (default 0.2)"
    )
    g.add_argument(
        "--min-per-block",
        type=int,
        metavar="N",
        help="swap block types used fewer than N times for the nearest block that stays",
    )
    g.add_argument(
        "--fallable",
        choices=["replace_falling", "replace_fallable", "do_nothing"],
        help="sand, gravel…: swap the ones that would fall (default), never use them, or leave them",
    )
    g.add_argument(
        "--no-contextual",
        action="store_true",
        default=None,
        help="match overall block colour, not visible faces",
    )
    g.add_argument(
        "--colour-space", choices=["rgb", "lab"], help="how colour distance is measured (default rgb)"
    )
    g.add_argument(
        "--match",
        choices=["auto", "colour", "brightness"],
        help="colour = closest-coloured block; brightness = dark parts get the darker block (two-block "
        "builds like obsidian + crying obsidian); auto (default) = brightness for 2-3 block palettes",
    )
    g.add_argument(
        "--balance",
        type=float,
        help="brightness matching, -1..1: more of the darker / lighter block (default 0)",
    )
    g.add_argument(
        "--lighting", action="store_true", default=None, help="swap blocks in darkness for glowing ones"
    )
    g.add_argument("--light-threshold", type=int, help="0-14; blocks lit below this get swapped (default 1)")
    g.add_argument(
        "--atlas", help="block textures: vanilla (default) or an .atlas.json from `schemgen atlas build`"
    )
    g.add_argument(
        "--bmod",
        action="append",
        metavar="MOD",
        help="step on the finished blocks (repeatable): replace:from=*_concrete_powder,to=sand, "
        "restrict:allow=*_wool, merge_rare:min_count=200, script:path=f.py",
    )


def _add_export_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("output files")
    g.add_argument(
        "-o",
        "--output",
        action="append",
        metavar="PATH",
        help="out/NAME (a folder, .litematic inside) or out/NAME.schem to pick the format: .litematic "
        ".schem .nbt .mcfunction .zip .schematic .glb .json; repeat for several formats",
    )
    g.add_argument("--mc-version", help="Minecraft version written into the file (default 1.20.1)")
    g.add_argument("--no-gzip", action="store_true", default=None, help="uncompressed NBT (Meteor Client)")
    g.add_argument(
        "--region-max", type=int, help="split a .litematic into regions of at most N blocks per side"
    )
    g.add_argument("--name", help="name stored in the schematic (default: the file name)")
    g.add_argument("--author", help="author stored in the schematic")
    g.add_argument("--description", help="description stored in the schematic")
    g.add_argument("--schem-version", type=int, choices=[2, 3], help="Sponge .schem version (default 2)")
    g.add_argument(
        "--json-variant", choices=["indexed", "uncompressed"], help=".json layout (default indexed)"
    )
    g.add_argument(
        "--no-nbt-tile", action="store_true", default=None, help="one oversized .nbt instead of 48³ pieces"
    )
    g.add_argument("--datapack", metavar="DIR", help="with a .mcfunction output: also build a datapack here")
    g.add_argument("--namespace", help="datapack namespace (default schemgen)")
    g.add_argument("--max-commands", type=int, help="commands per .mcfunction part (default 60000)")
    g.add_argument("--gltf-mode", choices=["blocks", "voxels"], help=".glb: textured blocks or plain colours")


def _add_render_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("previews, materials list, Minecraft")
    g.add_argument(
        "--render", action="append", metavar="VIEW", help=f"preview pictures: {', '.join(VIEWS)} or all"
    )
    g.add_argument(
        "--render-colours",
        choices=["textured", "block", "voxel"],
        help="textured = as in the game (default); block / voxel = flat colours",
    )
    g.add_argument("--render-dir", help="folder for the pictures (default: png/ in the run folder)")
    g.add_argument("--max-px", type=int, help="longest side of a picture in pixels (default 1600)")
    g.add_argument("--scale", type=int, help="pixels per block instead of --max-px")
    g.add_argument("--no-ao", action="store_true", default=None, help="no corner shadows in the pictures")
    g.add_argument("--slices", action="store_true", default=None, help=argparse.SUPPRESS)
    g.add_argument("--ghost", action="store_true", default=None, help=argparse.SUPPRESS)
    g.add_argument("--no-viewer", action="store_true", default=None, help="do not write viewer.html")
    g.add_argument(
        "--report", action="store_true", default=None, help="write the materials list (report.txt / .json)"
    )
    g.add_argument(
        "--install", action="store_true", default=None, help="also copy the schematic into Minecraft"
    )
    g.add_argument(
        "--install-dir", metavar="DIR", help="schematics folder (default: the official launcher's)"
    )
    g.add_argument(
        "--force", action="store_true", default=None, help="with --install: replace a file of the same name"
    )
    g.add_argument("--open", action="store_true", help="open the 3D viewer in the browser when done")


def _add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("general")
    g.add_argument("--config", metavar="FILE", help="a project file (YAML/JSON); flags still win")
    g.add_argument("--dump-config", action="store_true", help="print the settings in effect and stop")
    g.add_argument("--seed", type=int, help="random seed (same seed, same result)")
    g.add_argument(
        "--cache", action="store_true", default=None, help="keep the slow stages so re-runs are quick"
    )
    g.add_argument("-v", "--verbose", action="count", default=0, help="say more")
    g.add_argument("-q", "--quiet", action="store_true", help="only warnings and the summary")


def _step_name(step: Any) -> str | None:
    if isinstance(step, str):
        return step.partition(":")[0].partition("=")[0].strip()
    if isinstance(step, dict) and len(step) == 1:
        return str(next(iter(step)))
    return None


def _with_step(steps: list[Any], entry: dict[str, Any]) -> list[Any]:
    """`steps` with `entry` in place of any step of the same name, else added at the end."""
    name = _step_name(entry)
    return [s for s in steps if _step_name(s) != name] + [entry]


def _numbers(text: str, count: int, what: str) -> list[float]:
    try:
        values = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    except ValueError:
        values = []
    if len(values) != count:
        raise ValueError(f"{what} needs {count} numbers like {','.join(['0'] * count)}, got {text!r}")
    return values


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
    _set(a, "match", getattr(args, "match", None))
    _set(a, "balance", getattr(args, "balance", None))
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
    # shortcuts for the commonest steps: each replaces a step of the same kind from --pre / --vmod /
    # --bmod / the config, or is added after them (hollowing last, so it sees the final shape)
    if getattr(args, "swap_yz", None):
        cfg.preprocess = _with_step(cfg.preprocess, {"swap_yz": True})
    if getattr(args, "rotate", None):
        cfg.preprocess = _with_step(cfg.preprocess, {"rotate": _numbers(args.rotate, 3, "--rotate")})
    if getattr(args, "mirror", None):
        cfg.preprocess = _with_step(cfg.preprocess, {"mirror": args.mirror})
    if getattr(args, "pose", None):
        from .pose import normalise_pose_params

        # a project's own pose step may carry a hand-placed skeleton: keep that, swap the pose
        old = next((s["pose"] for s in cfg.preprocess if isinstance(s, dict) and "pose" in s), None)
        kept = {k: v for k, v in normalise_pose_params(old).items() if k in ("rig", "keep_scale")}
        cfg.preprocess = _with_step(
            cfg.preprocess, {"pose": {**kept, "pose": args.pose} if kept else args.pose}
        )
    if getattr(args, "colours", None):
        cfg.voxel_modifiers = _with_step(
            cfg.voxel_modifiers, {"kmeans": {"clusters": int(args.colours), "seed": cfg.seed}}
        )
    if getattr(args, "hollow", None):
        cfg.voxel_modifiers = _with_step(cfg.voxel_modifiers, {"hollow_fill": {"mode": "hollow"}})
    if getattr(args, "good_lighting", None) is not None:
        rest = [m for m in cfg.voxel_modifiers if _step_name(m) != "good_light"]
        amount = float(args.good_lighting)
        cfg.voxel_modifiers = ([{"good_light": {"amount": amount}}] if amount > 0 else []) + rest
    if getattr(args, "light", None):
        az, el = _numbers(args.light, 2, "--light")
        rest = [m for m in cfg.voxel_modifiers if m != "light" and not (isinstance(m, dict) and "light" in m)]
        cfg.voxel_modifiers = [{"light": {"azimuth": az, "elevation": el}}, *rest]  # first: before dither
    if getattr(args, "min_per_block", None):
        cfg.block_modifiers = _with_step(
            cfg.block_modifiers, {"merge_rare": {"min_count": int(args.min_per_block)}}
        )
    return cfg


def _open_result(result: Any) -> None:
    """`--open`: show the run's 3D viewer (else its folder) in the default browser / file manager."""
    import webbrowser

    target = result.viewer or (result.outputs[0].parent if result.outputs else None)
    if target is not None:
        webbrowser.open(Path(target).resolve().as_uri())


class _ProgressSafeHandler(logging.Handler):
    """Log lines go through tqdm so they land above the progress bar instead of through it."""

    def emit(self, record: logging.LogRecord) -> None:
        from tqdm import tqdm

        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:  # noqa: BLE001 — logging must never take the run down
            self.handleError(record)


def _setup_logging(args: argparse.Namespace) -> None:
    level = logging.WARNING if getattr(args, "quiet", False) else logging.INFO
    if getattr(args, "verbose", 0) >= 1:
        level = logging.DEBUG
    handler = _ProgressSafeHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.basicConfig(level=level, handlers=[handler])


# -- commands ---------------------------------------------------------------------------------------------
def cmd_convert(args: argparse.Namespace) -> int:
    from .pipeline import run, summarize

    cfg = config_from_args(args)
    if args.dump_config:
        print(cfg.dump_yaml(), end="")
        return 0
    if not cfg.input:
        print(
            "convert: which model? Give a file, e.g.  schemgen convert model.glb -o out/build",
            file=sys.stderr,
        )
        print("         (or run plain `schemgen` to drop a model into the app)", file=sys.stderr)
        return 2
    result = run(cfg, progress=not args.quiet)
    print(summarize(result))
    if getattr(args, "open", False):
        _open_result(result)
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


def batch_models(paths: list[str]) -> list[Path]:
    """Model files named on the command line; a folder adds the 3-D models inside it."""
    from .importers import archive

    out: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            found = [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in archive.SHAPE_EXTS]
            out.extend(sorted(f for f in found if not f.name.startswith(".")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"no such file or folder: {raw}")
    if not out:
        raise ValueError("no models found")
    return out


def cmd_batch(args: argparse.Namespace) -> int:
    from .batch import look_config, run_batch
    from .pipeline import default_schematics_dir
    from .studio import install_target
    from .userconfig import load_layered

    models = batch_models(args.models)
    base = load_layered()
    look, look_name = look_config(args.like, base)
    install_dir = None
    if args.folder:
        root = (
            Path(base.export.install_dir).expanduser()
            if base.export.install_dir
            else default_schematics_dir()
        )
        install_dir = install_target(root, args.folder)
    print(f"Building {len(models)} model{'s' if len(models) != 1 else ''} like {look_name}")

    def show(i: int, item: dict[str, Any]) -> None:
        if item["status"] == "running":
            print(f"[{i + 1}/{len(models)}] {item['name']}…", flush=True)
        elif item["ok"]:
            where = f", copied to {Path(item['installed'][0]).parent}" if item.get("installed") else ""
            print(f"    {item['total']:,} blocks ({item['shulkers']} shulkers) in {item['folder']}{where}")
        else:
            print(f"    failed: {item['error']}")

    results = run_batch(models, look, Path(args.out), args.format, args.size, args.install, install_dir,
                        save_projects=not args.no_projects, on_item=show)  # fmt: skip
    bad = [r for r in results if not r["ok"]]
    print(f"Done: {len(results) - len(bad)} built" + (f", {len(bad)} failed" if bad else ""))
    return 1 if bad else 0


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


def cmd_pose(args: argparse.Namespace) -> int:
    from .pose import find_pose, list_poses
    from .pose.library import user_poses_dir

    if args.action == "path":
        print(user_poses_dir())
        return 0
    if args.action == "show":
        if not args.name:
            print("pose: NAME is required for show", file=sys.stderr)
            return 2
        print(find_pose(args.name).read_text(), end="")
        return 0
    group = None
    for info in list_poses():
        if info.group != group:
            group = info.group
            print(f"\n{group}" if group != "Yours" else "\nYours (saved in the studio)")
        print(f"  {info.name:22s} {info.description or info.label}")
    print("\nUse one with:  schemgen convert MODEL.glb --pose NAME   (the model needs a skeleton)")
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
    from .studio import find_project, list_projects, project_kind, project_model, projects_dir, serve

    if not args.input and not args.list:  # the home screen: drop a model there, or pick a saved project
        serve(None, config_from_args(args), port=args.port, open_browser=False if args.no_open else None)
        return 0
    if not args.input:
        saved = list_projects()
        if not saved:
            print(f"No saved projects yet ({projects_dir()}).")
            print("Run `schemgen`, open a model and press Save: it shows up here and on the home screen.")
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
    if project is not None and project_kind(project) == "art":  # a saved text / picture design
        return cmd_art_studio(_art_args(args))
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
            print(
                "        `schemgen studio --list` shows saved projects; plain `schemgen` opens the app",
                file=sys.stderr,
            )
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


def _art_args(args: argparse.Namespace) -> argparse.Namespace:
    """`schemgen studio NAME` for a saved design: the same request as `schemgen art-studio NAME`."""
    return argparse.Namespace(
        text=args.input,
        image=None,
        list=False,
        port=args.port,
        no_open=args.no_open,
        config=None,
        seed=getattr(args, "seed", None),
        verbose=getattr(args, "verbose", 0),
        quiet=getattr(args, "quiet", False),
    )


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
    g.add_argument("--image-place", choices=["behind", "left", "right", "above", "below"],
                   help="where the picture goes next to the text (default behind)")  # fmt: skip
    g.add_argument("--image-gap", type=int, help="blocks between picture and text (default 2)")
    g.add_argument("--image-offset", metavar="X,Y", help="move the picture (right, down)")
    g.add_argument(
        "--add-text", action="append", metavar="'WORDS;key=value;…'",
        help="another text (repeatable); keys: font, height, fill, outline, outline_width, "
        "place=below|above|left|right|over, gap, offset=X,Y, align, weight, letter_spacing, line_spacing",
    )  # fmt: skip
    b = p.add_argument_group("blocks (a block, or a mix like 'stone*3,cobblestone')")
    b.add_argument("--fill", help="letters / stencil ink (default white_concrete)")
    b.add_argument("--outline", help="outline block; needs --outline-width")
    b.add_argument("--letter-blocks", metavar="A|B|…", help="fill per letter, repeating; empty = --fill")
    b.add_argument("--letter-outlines", metavar="A|B|…", help="outline per letter, repeating")
    b.add_argument("--image-fill", help="stencil picture block (default: --fill)")
    b.add_argument("--image-outline", help="outline around the picture (default: --outline)")
    b.add_argument("--image-outline-width", type=int, help="picture outline width (default: --outline-width)")
    b.add_argument("--image-blocks", metavar="A,B,…", help="colour picture: only these blocks")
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


def _text_spec(spec: str) -> dict[str, Any]:
    """--add-text 'WORDS;font=Lobster;height=12;place=below' → an `art.texts` entry
    (`\\n` in the words starts a new line)."""
    from .art.canvas import TEXT_ITEM

    words, *pairs = str(spec).split(";")
    item: dict[str, Any] = {"text": words.replace("\\n", "\n")}
    for pair in pairs:
        if not pair.strip():
            continue
        key, sep, value = pair.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in TEXT_ITEM or key == "text":
            known = ", ".join(list(TEXT_ITEM)[1:])
            raise ValueError(f"--add-text: expected key=value with key one of {known}, got {pair!r}")
        value = value.strip()
        if key in ("height", "gap", "outline_width"):
            item[key] = int(value)
        elif key in ("weight", "letter_spacing", "line_spacing"):
            item[key] = float(value)
        elif key == "offset":
            item[key] = _pair(value)
        else:
            item[key] = value
    return item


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
        "view_from", "depth", "back", "temp", "floor", "floor_depth", "corner", "split", "image_place",
        "image_gap", "image_fill", "image_outline", "image_outline_width",
    ):  # fmt: skip
        _set(a, key, getattr(args, key, None))
    if getattr(args, "no_diagonal_compensate", None):
        a.diagonal_compensate = False
    if getattr(args, "width", None) and not getattr(args, "size_by", None) and not a.stretch:
        a.size_by = "width"
    if getattr(args, "image_blocks", None):
        a.image_blocks = [x for x in str(args.image_blocks).replace(",", " ").split() if x]
    for spec in getattr(args, "add_text", None) or []:
        a.texts.append(_text_spec(spec))
    for key in ("text_offset", "shadow_offset", "image_offset"):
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
    if getattr(args, "open", False):
        _open_result(result)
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
    from .studio import find_project, list_projects, project_kind, projects_dir

    no_open = False if args.no_open else None
    if args.list:
        saved = list_projects(kind="art")
        if not saved:
            print(f"No saved designs yet ({projects_dir()}).")
            print('Start one with: schemgen art-studio "Hi there"  and press Save.')
            return 0
        print(f"Saved designs ({projects_dir()}):")
        for p in saved:
            print(f"  {p['name']:24s} {p['model']}  ({p['modified']})")
        print('\nOpen one with: schemgen art-studio NAME   (quote names with spaces: "my wall")')
        return 0
    if args.text and not getattr(args, "image", None) and not Path(str(args.text)).expanduser().is_file():
        project = find_project(args.text)  # a saved design's name (or a project.yaml), not words
        if project is not None and project_kind(project) == "art":
            args.config = str(project)
            args.text = None
            cfg = art_config_from_args(args)
            name = project.stem if project.parent == projects_dir() else None
            serve(cfg, port=args.port, open_browser=no_open, project=name)
            return 0
    cfg = art_config_from_args(args)
    if not cfg.art.text.strip() and not cfg.art.image:
        cfg.art.text = "Schem Gen"
    serve(cfg, port=args.port, open_browser=no_open, project=None)
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    """Plain `schemgen`: the home screen in the browser."""
    from .studio import serve
    from .userconfig import load_layered

    serve(
        None,
        load_layered(),
        port=getattr(args, "port", None),
        open_browser=False if getattr(args, "no_open", False) else None,
    )
    return 0


OVERVIEW = """\
usage: schemgen [COMMAND] [options]

Turn a 3D model, a picture or a line of text into a Minecraft schematic.

Start here
  schemgen                      open the app in your browser: drop a model, start a text
                                design, reopen saved projects
  schemgen studio MODEL         open a model straight in the live studio (or a saved project's name)
  schemgen art-studio "TEXT"    design a text / picture wall in the live editor

Without the browser
  convert     model -> schematic, 3D viewer, previews and materials list in one go
  batch       many models, one look: each built like a saved project (or your defaults)
  art         text and/or a picture -> a flat wall, floor or ceiling design
  generate    build from a Python script instead of a model

A finished build
  render      preview pictures of a schematic        report    its materials list
  view        a 3D viewer page for it                export    save it in another format

Blocks, fonts, settings
  palette     list / show / preview palettes; from-stash builds one from your chests
  pose        list / show the ready-made poses (kneeling, sitting, jumping…) and your own
  fonts       list / preview / install fonts for text designs
  atlas       block textures for another Minecraft version or a resource pack
  config      your settings file: init / show / path

Stage by stage
  voxelise    model -> voxels (.npz)                 assign    voxels -> blocks (.npz)

`schemgen COMMAND --help` lists a command's options. USAGE.md is the one-page guide.
"""

EXAMPLES = {
    "batch": """\
examples:
  schemgen batch ~/Downloads/statues/ --like braid_woman
  schemgen batch a.glb b.glb c.fbx --like japan-young-woman --size 220 --install --folder gooner
  schemgen batch *.stl --format litematic --format schem -o out/batch1""",
    "convert": """\
examples:
  schemgen convert statue.glb -o out/statue --size 200 --palette wool --hollow --report
  schemgen convert thing.stl --swap-yz --rotate 0,90,0 --colours 16 --min-per-block 200
  schemgen convert samples/mannequin.glb --pose kneeling --size 120     (see `schemgen pose list`)
  schemgen convert statue.glb -o out/statue.schem -o out/statue.litematic --install --open
  schemgen convert --config out/statue/project.yaml         (repeat an earlier run exactly)
""",
    "studio": """\
examples:
  schemgen studio                      the home screen (same as plain `schemgen`)
  schemgen studio statue.glb --size 200 --palette wool
  schemgen studio "skull vivid"        reopen a saved project by name
  schemgen studio out/statue/project.yaml
  schemgen studio --list               saved projects
""",
    "art": """\
examples:
  schemgen art "Hello" --font Bangers --height 69 --outline black_concrete --outline-width 2
  schemgen art "Hello" --facing east --temp netherrack --floor netherrack
  schemgen art --image logo.png --orientation flat --palette wool
""",
    "art-studio": """\
examples:
  schemgen art-studio "Hello there"    start a design with these words
  schemgen art-studio --image logo.png
  schemgen art-studio "my wall"        reopen a saved design by name
  schemgen art-studio --list           saved designs
""",
}


USAGE = {
    "app": "schemgen [app] [--port N] [--no-open]",
    "convert": "schemgen convert MODEL [-o out/NAME] [options]",
    "voxelise": "schemgen voxelise MODEL [-o voxels.npz] [options]",
    "assign": "schemgen assign VOXELS.npz [-o blocks.npz] [options]",
    "export": "schemgen export BUILD -o out/NAME.schem [options]",
    "render": "schemgen render BUILD [--view iso] [options]",
    "report": "schemgen report BUILD [--top N]",
    "view": "schemgen view BUILD [-o viewer.html]",
    "generate": "schemgen generate --script FILE [-o out/NAME] [options]",
    "studio": "schemgen studio [MODEL | SAVED NAME | project.yaml] [options]",
    "batch": "schemgen batch MODEL|FOLDER [MODEL ...] [--like PROJECT] [--size N] [--install --folder SUB]",
    "art": 'schemgen art "TEXT" [--image PICTURE] [-o out/NAME] [options]',
    "art-studio": 'schemgen art-studio ["TEXT" | SAVED NAME] [options]',
    "palette": "schemgen palette list | show NAME | preview NAME | from-stash EXPORT.json",
    "fonts": "schemgen fonts list | preview [NAME…] | install NAME…",
    "pose": "schemgen pose list | show NAME | path",
    "config": "schemgen config init | show | path",
    "atlas": "schemgen atlas build --jar CLIENT.jar [--out FILE] | add --jar CLIENT.jar",
}


def _command(sub: Any, name: str, help: str, description: str | None = None) -> argparse.ArgumentParser:  # noqa: A002
    import textwrap

    text = description or help[0].upper() + help[1:] + "."
    return sub.add_parser(  # type: ignore[no-any-return]
        name,
        help=help,
        usage=USAGE.get(name),
        description=textwrap.fill(text, 96),
        epilog=EXAMPLES.get(name),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="schemgen", description="3D model → Minecraft schematic pipeline")
    parser.format_help = lambda: OVERVIEW  # type: ignore[method-assign]
    parser.add_argument("--version", action="version", version=f"schemgen {__version__}")
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-open", action="store_true", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = _command(sub, "app", "open the app in your browser (what plain `schemgen` does)")
    p.add_argument("--port", type=int, help="port to serve on (default 8766, or the next free one)")
    p.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    p.set_defaults(func=cmd_app)

    p = _command(
        sub,
        "convert",
        "model → schematic, 3D viewer, previews and materials list in one go",
        "Turn a model (.glb .gltf .vrm .fbx .obj .dae .3mf .amf .stl .ply .off .3ds .pmx .pmd .vox, "
        ".blend .usd .abc through Blender when it is installed, a .zip holding one, "
        "or a picture as pixel art) into a schematic. "
        "Everything a run writes goes into one folder, out/NAME/.",
    )
    p.add_argument("input", nargs="?", help="the model file")
    for add in (_add_import_args, _add_voxelise_args, _add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_convert)

    p = _command(
        sub,
        "batch",
        "many models, one look: each built like a saved project (or your defaults)",
        "Build several models with the same settings: those of a saved project (--like), or what a new "
        "studio starts with. The project's rotation, pose and hand touch-ups are left out, since they "
        "belong to its own model. Each model gets its own out/NAME/ folder and is saved as a project, "
        "so you can open it in the studio to touch it up.",
    )
    p.add_argument("models", nargs="+", help="model files, or folders holding them")
    p.add_argument(
        "--like", metavar="PROJECT", help="a saved project's name or a project.yaml to copy the look from"
    )
    p.add_argument("--size", type=int, help="blocks along the measured side (default: the project's)")
    p.add_argument(
        "-o", "--out", default="out", metavar="DIR", help="where the run folders go (default out/)"
    )
    p.add_argument(
        "--format", action="append", metavar="EXT", help="litematic (default), schem, nbt, schematic, ..."
    )
    p.add_argument(
        "--install", action=argparse.BooleanOptionalAction, default=None,
        help="copy each schematic into Minecraft (default: your settings file)",
    )  # fmt: skip
    p.add_argument(
        "--folder", metavar="SUB", help="a folder inside the Minecraft schematics folder, e.g. gooner"
    )
    p.add_argument("--no-projects", action="store_true", help="do not save each result as a project")
    p.set_defaults(func=cmd_batch)

    p = _command(sub, "voxelise", "model → voxel grid .npz (first stage on its own)")
    p.add_argument("input", nargs="?", help="the model file")
    for add in (_add_import_args, _add_voxelise_args, _add_common):
        add(p)
    p.add_argument("-o", "--output", action="append", metavar="FILE", help="where to write the .npz")
    p.set_defaults(func=cmd_voxelise)

    p = _command(sub, "assign", "voxel grid .npz → block grid .npz (second stage on its own)")
    p.add_argument("voxels", help="a .npz written by `schemgen voxelise`")
    for add in (_add_assign_args, _add_common):
        add(p)
    p.add_argument("-o", "--output", action="append", metavar="FILE", help="where to write the .npz")
    p.set_defaults(func=cmd_assign)

    p = _command(
        sub, "export", "save a build (.npz .litematic .schem .schematic .nbt .json) in other formats"
    )
    p.add_argument("blocks", help="the build to read")
    for add in (_add_export_args, _add_common):
        add(p)
    p.set_defaults(func=cmd_export)

    p = _command(sub, "render", "preview pictures of a build or schematic")
    p.add_argument("blocks", help="a schematic or block grid .npz")
    p.add_argument(
        "--view",
        dest="render",
        action="append",
        metavar="VIEW",
        help=f"{', '.join(VIEWS)} or all (repeatable)",
    )
    p.add_argument(
        "--render-colours", choices=["textured", "block", "voxel"], help="textured (default) or flat colours"
    )
    p.add_argument("--render-dir", "--out-dir", dest="render_dir", help="folder for the pictures")
    p.add_argument("--max-px", type=int, help="longest side of a picture in pixels (default 1600)")
    p.add_argument("--scale", type=int, help="pixels per block instead of --max-px")
    p.add_argument("--no-ao", action="store_true", default=None, help="no corner shadows")
    p.add_argument(
        "--slices", action="store_true", default=None, help="one picture per layer, for building by hand"
    )
    p.add_argument(
        "--ghost", action="store_true", default=None, help="with --slices: the layer below at 30%%"
    )
    p.add_argument("--atlas", help="block textures to draw with (default vanilla)")
    _add_common(p)
    p.set_defaults(func=cmd_render)

    p = _command(sub, "report", "the materials list of a build: shulker boxes, stacks, blocks")
    p.add_argument("blocks", help="a schematic or block grid .npz")
    p.add_argument("--json", metavar="FILE", help="where to write report.txt (report.json goes next to it)")
    p.add_argument("--top", type=int, help="only print the N most used blocks")
    _add_common(p)
    p.set_defaults(func=cmd_report)

    p = _command(
        sub,
        "palette",
        "list / show / preview palettes; from-stash EXPORT.json builds one with stock counts",
        "Palettes are the blocks a build may use. `list` shows them all, `show NAME` prints one, "
        "`preview NAME` draws its blocks as a picture, `from-stash EXPORT.json` builds one from a "
        "chest-tracker export (with how many of each block you own).",
    )
    p.add_argument("action", choices=["list", "show", "preview", "from-stash"])
    p.add_argument("name", nargs="?", help="palette name, or the export .json for from-stash")
    p.add_argument("--save-as", help="from-stash: palette name to write (default stash)")
    p.add_argument("--min", type=int, default=1, help="from-stash: leave out blocks you have fewer of")
    p.add_argument("--atlas", help="block textures to check names against (default vanilla)")
    p.add_argument("--include", action="append", metavar="GLOB", help="also include these blocks")
    p.add_argument("--exclude", action="append", metavar="GLOB", help="leave these blocks out")
    p.add_argument(
        "-o", "--output", action="append", metavar="PNG", help="preview: where to write the picture"
    )
    _add_common(p)
    p.set_defaults(func=cmd_palette)

    p = _command(sub, "generate", "build from a Python script instead of a model, then export as usual")
    p.add_argument(
        "--script",
        required=True,
        help="python file with apply(vx, ctx) (or apply(bl, ctx) with --kind block)",
    )
    p.add_argument("--kind", choices=["voxel", "block"], default="voxel", help="what the script fills in")
    for add in (_add_voxelise_args, _add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_generate)

    p = _command(
        sub,
        "studio",
        "the live studio in your browser: size, colours and blocks with a 3D preview",
        "Open a model in the live studio. Without a model it opens the home screen, where you can "
        "drop one in or pick a saved project. Any option below sets where the studio starts.",
    )
    p.add_argument("input", nargs="?", help="a model file, a saved project's name, or a project.yaml")
    p.add_argument("--list", action="store_true", help="list saved projects and stop")
    p.add_argument("--port", type=int, help="port to serve on (default 8766, or the next free one)")
    p.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    for add in (_add_import_args, _add_voxelise_args, _add_assign_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_studio)

    p = _command(sub, "art", "text in any font and/or a picture → a flat wall, floor or ceiling design")
    p.add_argument("text", nargs="?", help="the words (use \\n or a quoted newline for several lines)")
    _add_art_args(p)
    for add in (_add_assign_args, _add_export_args, _add_render_args):
        add(p)
    _add_common(p)
    p.set_defaults(func=cmd_art)

    p = _command(
        sub,
        "pose",
        "list / show poses for rigged models",
        "Poses bend a model at its joints before it becomes blocks. Use one with "
        "`convert MODEL --pose NAME`, or pose by hand on the studio's Pose tab. A pose is a small "
        "JSON file; your own live in the folder `schemgen pose path` prints.",
    )
    p.add_argument("action", choices=["list", "show", "path"])
    p.add_argument("name", nargs="?")
    p.set_defaults(func=cmd_pose)

    p = _command(sub, "fonts", "list / preview / install fonts for text designs")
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

    p = _command(sub, "art-studio", "the live editor in your browser for text and picture designs")
    p.add_argument("text", nargs="?", help="the words to start with, or a saved design's name")
    p.add_argument("--list", action="store_true", help="list saved designs and stop")
    p.add_argument("--port", type=int, help="port to serve on (default 8766, or the next free one)")
    p.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    _add_art_args(p)
    _add_assign_args(p)
    _add_common(p)
    p.set_defaults(func=cmd_art_studio)

    p = _command(
        sub,
        "config",
        "your settings file: init | show | path",
        "`init` writes ~/.schemgen/config.yaml with commented examples (default size, palette, your "
        "Minecraft schematics folder…), `show` prints the settings in effect, `path` prints where "
        "the file is.",
    )
    p.add_argument("action", choices=["init", "show", "path"])
    p.add_argument("--config", metavar="FILE", help="show: also layer this project file on top")
    p.add_argument("--force", action="store_true", help="init: overwrite an existing settings file")
    p.set_defaults(func=cmd_config)

    p = _command(sub, "atlas", "block textures from a client jar / resource pack: build | add")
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

    p = _command(sub, "view", "write a self-contained 3D viewer page for a build or schematic")
    p.add_argument("blocks", help="a schematic or block grid .npz")
    p.add_argument(
        "-o", "--output", action="append", metavar="HTML", help="where to write it (default viewer.html)"
    )
    p.add_argument("--atlas", help="block textures to draw with (default vanilla)")
    _add_common(p)
    p.set_defaults(func=cmd_view)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args)
    if args.command is None:  # plain `schemgen`: the app
        args.func = cmd_app
    try:
        return int(args.func(args))
    except NotImplementedError as exc:
        print(f"not yet: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        if getattr(args, "verbose", 0):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
