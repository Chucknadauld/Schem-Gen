"""`schemgen studio MODEL` — live tweaking in the browser.

A tiny stdlib HTTP server keeps one `StudioSession`: the mesh is loaded once, voxel grids are
cached per (preprocess, voxelise) settings, and every change re-runs the cheap stages (colour
modifiers → block assignment → report) in a worker thread. The page polls `/api/state`, fetches
`/api/blocks` when the version changes, and rebuilds an instanced-cube view. `/api/export` runs
the normal pipeline with the current settings and writes `project.yaml` into the run folder.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..atlas import load_atlas
from ..blockgrid import BlockGrid
from ..config import Config
from ..constants import namespace_block
from ..importers import load_mesh
from ..mesh import Mesh
from ..palette import Palette, list_presets, resolve_palette
from ..preview3d import face_payload
from ..report import Report, build_report, format_count
from ..voxelgrid import VoxelGrid

DEFAULT_SETTINGS: dict[str, Any] = {
    "rotate": [0.0, 0.0, 0.0],
    "swap_yz": False,
    "mirror": "",
    "size": 80,
    "axis": "y",
    "unlink": False,  # True = size each axis separately (size_xyz) instead of one uniform size
    "size_xyz": [0, 0, 0],
    "algorithm": "ray",
    "fill_interior": False,
    "hollow": False,
    "multisample": True,
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "gamma": 1.0,
    "auto_levels": False,
    "quantise": 32,
    "dither_mode": "ordered",
    "dither_magnitude": 32,
    "kmeans": 0,
    "smoothness": 0.2,
    "contextual": True,
    "fallable": "replace_falling",
    "lighting": False,
    "light_threshold": 1,
    "min_blocks": 0,
    "colour_space": "rgb",
    "palette": {"name": "all", "blocks": [], "bias": {}},
}
NO_SCAN: dict[str, Any] = {"running": False, "done": 0, "total": 0, "target": 0, "results": [], "error": None}
VOXELISE_KEYS = (
    "rotate", "swap_yz", "mirror", "size", "axis", "unlink", "size_xyz", "algorithm", "fill_interior",
    "multisample",
)  # fmt: skip


def settings_from_config(cfg: Config) -> dict[str, Any]:
    """Studio controls for a Config — the inverse of `settings_to_config`, so a saved or exported
    project reopens exactly. Colour steps missing from `voxel_modifiers` are off (the default
    list carries quantise + dither, so a fresh config still shows them)."""
    from ..modifiers import normalise_modifier

    s = copy.deepcopy(DEFAULT_SETTINGS)
    v, a = cfg.voxelise, cfg.assign
    s.update(
        size=int(v.size), axis=v.constraint_axis, algorithm=v.algorithm, fill_interior=v.fill_interior,
        multisample=v.multisample, smoothness=a.smoothness, contextual=a.contextual_averaging,
        fallable=a.fallable, lighting=a.lighting, light_threshold=a.light_threshold,
        colour_space=a.colour_space,
    )  # fmt: skip
    if v.size_xyz:
        s.update(unlink=True, size_xyz=[int(x) for x in v.size_xyz])
    for op in cfg.preprocess:
        if isinstance(op, dict) and "rotate" in op:
            s["rotate"] = [float(x) for x in op["rotate"]]
        elif op == "swap_yz" or (isinstance(op, dict) and op.get("swap_yz")):
            s["swap_yz"] = True
        elif isinstance(op, dict) and "mirror" in op:
            s["mirror"] = str(op["mirror"])
    for mod in cfg.block_modifiers:
        try:
            bname, bparams = normalise_modifier(mod)
        except (TypeError, ValueError):
            continue
        if bname == "merge_rare":
            s["min_blocks"] = int(bparams.get("min_count", bparams.get("value", 0)))
    s.update(quantise=0.0, dither_mode="off", kmeans=0, hollow=False, auto_levels=False)
    for mod in cfg.voxel_modifiers:
        try:
            name, params = normalise_modifier(mod)
        except (TypeError, ValueError):
            continue
        if name == "quantise":
            s["quantise"] = float(params.get("factor", 32))
        elif name == "dither":
            s["dither_mode"] = str(params.get("mode", "ordered"))
            s["dither_magnitude"] = float(params.get("magnitude", 32))
        elif name == "adjust":
            for k in ("brightness", "contrast", "saturation", "gamma"):
                if k in params:
                    s[k] = float(params[k])
        elif name == "auto_levels":
            s["auto_levels"] = True
        elif name == "kmeans":
            s["kmeans"] = int(params.get("clusters", 0))
        elif name == "hollow_fill" and params.get("mode", "fill") == "hollow":
            s["hollow"] = True
    if isinstance(a.palette, dict):
        s["palette"] = {
            "name": str(a.palette.get("name") or "studio"),
            "blocks": [namespace_block(b) for b in a.palette.get("include") or a.palette.get("blocks") or []],
            "bias": {namespace_block(k): float(x) for k, x in (a.palette.get("bias") or {}).items()},
        }
    elif isinstance(a.palette, str):
        s["palette"] = {"name": a.palette, "blocks": [], "bias": dict(a.bias or {})}
    return s


def _has_stock(name: str, base: Config) -> bool:
    from ..palette import _load_definition
    from ..userconfig import palette_search_dirs

    try:
        return bool(_load_definition(name, palette_search_dirs(base)).get("stock"))
    except (OSError, ValueError):
        return False


def _is_merge_rare(mod: Any) -> bool:
    return mod == "merge_rare" or (isinstance(mod, dict) and "merge_rare" in mod)


def settings_to_config(s: dict[str, Any], base: Config) -> Config:
    """Translate the live controls into a normal Config (so a run is reproducible)."""
    cfg = copy.deepcopy(base)
    pre: list[Any] = []
    if s.get("swap_yz"):
        pre.append("swap_yz")
    if any(abs(float(x)) > 1e-9 for x in s.get("rotate", [0, 0, 0])):
        pre.append({"rotate": [float(x) for x in s["rotate"]]})
    if s.get("mirror"):
        pre.append({"mirror": s["mirror"]})
    cfg.preprocess = pre
    cfg.voxelise = replace(
        cfg.voxelise,
        constraint_axis=str(s["axis"]),
        size=int(s["size"]),
        size_xyz=[int(x) for x in s["size_xyz"]] if s.get("unlink") and min(s["size_xyz"]) >= 3 else None,
        algorithm=str(s["algorithm"]),
        fill_interior=bool(s["fill_interior"]),
        multisample=bool(s["multisample"]),
    )
    mods: list[Any] = []
    if s.get("auto_levels"):
        mods.append({"auto_levels": {}})
    adj = {
        k: float(s[k])
        for k, neutral in (("brightness", 0.0), ("contrast", 1.0), ("saturation", 1.0), ("gamma", 1.0))
        if abs(float(s.get(k, neutral)) - neutral) > 1e-9
    }
    if adj:
        mods.append({"adjust": adj})
    if float(s.get("quantise", 0)) > 0:
        mods.append({"quantise": {"factor": float(s["quantise"])}})
    if s.get("dither_mode", "off") != "off" and float(s.get("dither_magnitude", 0)) > 0:
        mods.append({"dither": {"mode": s["dither_mode"], "magnitude": float(s["dither_magnitude"])}})
    if int(s.get("kmeans", 0)) > 0:
        mods.append({"kmeans": {"clusters": int(s["kmeans"]), "seed": base.seed}})
    if s.get("hollow"):
        mods.append({"hollow_fill": {"mode": "hollow"}})
    cfg.voxel_modifiers = mods
    # "lowest block count": types the build would use fewer times than this are merged away
    cfg.block_modifiers = [m for m in cfg.block_modifiers if not _is_merge_rare(m)]
    if int(s.get("min_blocks", 0)) > 0:
        cfg.block_modifiers.append({"merge_rare": {"min_count": int(s["min_blocks"])}})
    pal = s.get("palette") or {}
    if pal.get("blocks"):
        palette_spec: Any = {
            "name": pal.get("name") or "studio",
            "include": list(pal["blocks"]),
            "bias": pal.get("bias") or {},
        }
        if _has_stock(str(palette_spec["name"]), base):  # hand-picked blocks keep the stock limits
            palette_spec["stock_from"] = palette_spec["name"]
    else:
        palette_spec = pal.get("name") or "all"
    cfg.assign = replace(
        cfg.assign,
        palette=palette_spec,
        include=[],
        exclude=[],
        smoothness=float(s["smoothness"]),
        contextual_averaging=bool(s["contextual"]),
        fallable=str(s["fallable"]),
        lighting=bool(s["lighting"]),
        light_threshold=int(s["light_threshold"]),
        colour_space=str(s["colour_space"]),
        bias={namespace_block(k): float(v) for k, v in (pal.get("bias") or {}).items()},
    )
    return cfg


# -- saved projects (favourites) ---------------------------------------------------------------
# Only the parts that define the look are saved; export folder, install dir etc. keep following
# the user's config. The model path is absolute so a project opens from any folder.
PROJECT_SECTIONS = (
    "input", "seed", "image_axis", "materials", "preprocess", "voxelise", "voxel_modifiers",
    "block_modifiers", "assign",
)  # fmt: skip


def projects_dir() -> Path:
    from ..userconfig import user_dir

    return user_dir() / "projects"


def _safe_name(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in "-_ ." else "_" for c in name.strip()).strip(" .")
    if not clean:
        raise ValueError("give the project a name")
    return clean


def project_data(cfg: Config, model: Path) -> dict[str, Any]:
    d = cfg.to_dict()
    out = {k: d[k] for k in PROJECT_SECTIONS if k in d}
    out["input"] = str(model.expanduser().resolve())
    return out


def find_project(name_or_path: str | Path) -> Path | None:
    """A project file by path, or a saved name in ~/.schemgen/projects/."""
    p = Path(name_or_path).expanduser()
    if p.suffix.lower() in (".yaml", ".yml", ".json") and p.is_file():
        return p
    saved = projects_dir() / f"{_safe_name(str(name_or_path))}.yaml"
    return saved if saved.is_file() else None


def project_model(cfg: Config, project: Path) -> Path:
    """The model a project refers to: absolute, relative to the cwd, or relative to the file."""
    if not cfg.input:
        raise ValueError(f"{project} has no `input` model")
    p = Path(cfg.input).expanduser()
    if not p.exists():
        p = cfg.resolve_path(cfg.input)
    if not p.exists():
        raise FileNotFoundError(f"model not found: {cfg.input} (from {project})")
    return p


def list_projects(kind: str = "model") -> list[dict[str, Any]]:
    """Saved projects of one kind: `model` (3D models) or `art` (flat designs)."""
    import yaml

    out = []
    d = projects_dir()
    for f in sorted(d.glob("*.yaml")) if d.exists() else []:
        try:
            data = yaml.safe_load(f.read_text()) or {}
        except Exception:  # noqa: BLE001 — a broken file still shows up, by name
            data = {}
        is_art = "art" in data
        if is_art != (kind == "art"):
            continue
        v = data.get("voxelise") or {}
        art = data.get("art") or {}
        out.append(
            {
                "name": f.stem,
                "model": str(data.get("input") or (art.get("text") or art.get("image") or "?")),
                "size": v.get("size"),
                "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime)),
                "path": str(f),
            }
        )
    return out


class StudioSession:
    def __init__(self, model: str | Path | None, base: Config, fresh: bool = False) -> None:
        """`fresh` = a new studio rather than a reopened project: start-up defaults such as
        `studio.hollow` apply (a project keeps exactly the settings it was saved with)."""
        self.mesh: Mesh | None = None
        self.model: Path | None = None
        self.launcher: Any = None  # () -> url of a new, empty studio (the "new tab" button)
        self.vox_grid: VoxelGrid | None = None
        self.project: str | None = None  # saved-project name this session was opened from / saved as
        self._open_request: tuple[Path, Config, str | None] | None = None
        self._keep_settings = False  # a dropped model keeps the current settings
        self._load(Path(model) if model is not None else None, base)
        if fresh and base.studio.hollow:
            self.settings["hollow"] = True
        self.lock = threading.Lock()
        self.pending: dict[str, Any] | None = dict(self.settings)
        self.event = threading.Event()
        self.busy = False
        self.message = "starting"
        self.error: str | None = None
        self.version = 0
        self.blocks: BlockGrid | None = None
        self.report: Report | None = None
        self.payload: dict[str, Any] | None = None
        self.timings: dict[str, float] = {}
        self.exports: list[str] = []
        self.warnings: list[str] = []
        self.scan: dict[str, Any] = dict(NO_SCAN)
        # the settings the session started with (config + flags, palette resolved): the page's
        # reset buttons return to these
        self.defaults: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.event.set()

    def _load(self, model: Path | None, base: Config) -> None:
        """Load `model` with `base` settings (startup, or switching to a saved project).
        `None` starts an empty studio that waits for a dropped model."""
        from ..pipeline import is_vox_input

        self.model = model
        self.base = base
        self.atlas = load_atlas(base.assign.atlas)
        probe = copy.deepcopy(base)
        probe.input = str(model)
        mesh: Mesh | None = None
        vox: VoxelGrid | None = None
        if model is None:
            pass
        elif is_vox_input(probe):
            from ..importers.vox import load_vox

            vox = load_vox(model)
        else:
            mesh = load_mesh(model, base.materials or None, base.image_axis)
        self.mesh, self.vox_grid = mesh, vox
        self._voxel_cache: dict[str, VoxelGrid] = {}
        if hasattr(self, "scan"):
            self.scan = dict(NO_SCAN)
        self.settings = settings_from_config(base)
        self.latest: dict[str, Any] = self.settings
        if not self.settings["palette"]["bias"]:
            self.settings["palette"]["bias"] = {
                namespace_block(k): float(v) for k, v in (base.assign.bias or {}).items()
            }

    # -- saved projects ----------------------------------------------------------------
    def save_project(self, name: str) -> Path:
        import yaml

        if self.model is None:
            raise ValueError("drop a model in first")
        name = _safe_name(name)
        d = projects_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}.yaml"
        data = project_data(self.config(), self.model)
        shown = f'"{name}"' if " " in name else name
        header = f"# Schem Gen studio project '{name}' — reopen with: schemgen studio {shown}\n"
        path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        self.project = name
        return path

    def open_project(self, name_or_path: str) -> None:
        """Switch this studio to a saved project (model + settings); loads in the worker thread."""
        from ..userconfig import load_layered

        path = find_project(name_or_path)
        if path is None:
            raise FileNotFoundError(f"no saved project {name_or_path!r} in {projects_dir()}")
        cfg = load_layered(path)
        model = project_model(cfg, path)
        with self.lock:
            self._open_request = (model, cfg, path.stem if path.parent == projects_dir() else None)
            self.pending = None
        self.event.set()

    def open_model(self, model: Path) -> None:
        """Switch to another model file, keeping the current settings except its orientation."""
        if not model.is_file():
            raise FileNotFoundError(str(model))
        with self.lock:
            self._open_request = (model, self.base, None)
            self._keep_settings = True
            self.pending = None
        self.event.set()

    # -- size scan -----------------------------------------------------------------------
    def start_scan(self, target: int, span: int = 8) -> None:
        """Score the odd sizes near `target` in a background thread (see `schemgen.sizescan`)."""
        from ..pipeline import stage_preprocess, voxelise_settings
        from ..sizescan import candidate_sizes, scan_sizes

        if self.mesh is None:
            raise ValueError("size scan needs a mesh model (not a .vox file)")
        if self.latest.get("unlink"):
            raise ValueError('size scan needs linked axes (untick "unlink axes")')
        if self.scan["running"]:
            raise ValueError("a size scan is already running")
        sizes = candidate_sizes(int(target), max(1, min(int(span), 30)))
        if not sizes:
            raise ValueError("no sizes to scan")
        cfg = settings_to_config(self.latest, self.base)
        mesh = self.mesh
        self.scan = {**NO_SCAN, "running": True, "total": len(sizes), "target": int(target)}

        def progress(done: int, total: int, row: dict[str, Any]) -> None:
            self.scan = {**self.scan, "done": done, "total": total}

        def run() -> None:
            try:
                results = scan_sizes(
                    stage_preprocess(mesh, cfg),
                    voxelise_settings(cfg),
                    sizes,
                    target=int(target),
                    progress=progress,
                )
                self.scan = {**self.scan, "running": False, "results": results}
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.scan = {**self.scan, "running": False, "error": f"{type(exc).__name__}: {exc}"}

        threading.Thread(target=run, daemon=True).start()

    # -- settings ---------------------------------------------------------------------
    def update(self, patch: dict[str, Any]) -> None:
        with self.lock:
            s = dict(self.pending if self.pending is not None else self.settings)
            for k, v in patch.items():
                if k not in DEFAULT_SETTINGS:
                    raise ValueError(f"unknown setting {k!r}")
                if k == "palette":
                    cur = dict(s.get("palette") or {})
                    cur.update(v or {})
                    s["palette"] = cur
                else:
                    s[k] = v
            self.pending = s
            self.latest = s
        self.event.set()

    def config(self) -> Config:
        """Config for the most recently requested settings — including a change the worker is
        still computing — so save/export never lag one edit behind."""
        return settings_to_config(self.latest, self.base)

    # -- compute ------------------------------------------------------------------------
    def _worker(self) -> None:
        while True:
            self.event.wait()
            self.event.clear()
            with self.lock:
                s = self.pending
                self.pending = None
                req = self._open_request
                self._open_request = None
            if req is not None:
                self.busy = True
                self.error = None
                self.message = "loading model"
                keep = copy.deepcopy(self.latest) if self._keep_settings else None
                self._keep_settings = False
                try:
                    self._load(req[0], req[1])
                    self.project = req[2]
                    self.blocks = self.report = self.payload = None
                    if keep is not None:  # orientation belongs to the old model; the look stays
                        for k in ("rotate", "swap_yz", "mirror", "unlink", "size_xyz"):
                            keep[k] = copy.deepcopy(self.settings[k])
                        self.settings = self.latest = keep
                    else:
                        self.defaults = None  # reset buttons now return to the project's values
                    s = dict(self.settings)
                except Exception as exc:  # noqa: BLE001
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.message = "error"
                    self.busy = False
                    continue
            if s is None:
                continue
            if self.model is None:  # nothing to show until a model is dropped in
                self.settings = s
                self.message = "drop a model"
                continue
            self.busy = True
            self.error = None
            try:
                self._compute(s)
            except Exception as exc:  # noqa: BLE001 — surface any failure to the page
                self.error = f"{type(exc).__name__}: {exc}"
                self.message = "error"
            finally:
                self.busy = False

    def _voxels_for(self, cfg: Config) -> VoxelGrid:
        from ..pipeline import stage_preprocess, stage_voxelise

        if self.vox_grid is not None:
            return self.vox_grid
        key = json.dumps(
            {"pre": cfg.preprocess, "vox": cfg.to_dict()["voxelise"]}, sort_keys=True, default=str
        )
        grid = self._voxel_cache.get(key)
        if grid is None:
            self.message = "voxelising"
            assert self.mesh is not None
            t0 = time.perf_counter()
            grid = stage_voxelise(stage_preprocess(self.mesh, cfg), cfg)
            self.timings["voxelise"] = time.perf_counter() - t0
            if len(self._voxel_cache) >= 4:
                self._voxel_cache.pop(next(iter(self._voxel_cache)))
            self._voxel_cache[key] = grid
        return grid

    def _compute(self, s: dict[str, Any]) -> None:
        from ..pipeline import stage_assign, stage_block_modifiers, stage_voxel_modifiers
        from ..userconfig import palette_search_dirs

        cfg = settings_to_config(s, self.base)
        grid = self._voxels_for(cfg)
        self.message = "matching"
        t0 = time.perf_counter()
        grid = stage_voxel_modifiers(grid, cfg)
        palette = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
        bg = stage_assign(grid, cfg, self.atlas, palette)
        bg = stage_block_modifiers(bg, cfg, self.atlas, palette)
        self.timings["match"] = time.perf_counter() - t0
        self.blocks = bg
        self.warnings = [w for w in bg.warnings if w.startswith("stock:")]
        assert self.model is not None
        self.report = build_report(bg, self.model.stem)
        self.payload = face_payload(bg, self.atlas)
        if not s["palette"].get("blocks"):
            s = copy.deepcopy(s)
            s["palette"]["blocks"] = list(palette.blocks)
            s["palette"]["bias"] = dict(palette.bias)
        self.settings = s
        if self.defaults is None:
            self.defaults = copy.deepcopy(s)
        self.version += 1
        self.message = "ok"

    # -- views -----------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        rows = []
        if self.report is not None:
            rows = [
                {
                    "id": r.name,
                    "name": r.name.removeprefix("minecraft:"),
                    "count": r.count,
                    "text": format_count(r.count, r.name),
                }
                for r in self.report.rows[:40]
            ]
        return {
            "model": self.model.name if self.model else "",
            "model_path": str(self.model) if self.model else None,
            "warnings": self.warnings,
            "project": self.project,
            "saved": list_projects(),
            "triangles": self.mesh.triangle_count if self.mesh else 0,
            "settings": self.settings,
            "defaults": self.defaults,
            "busy": self.busy,
            "message": self.message,
            "error": self.error,
            "version": self.version,
            "timings": self.timings,
            "dims": [int(d) for d in self.blocks.dims] if self.blocks is not None else None,
            "total": self.report.total_blocks if self.report else 0,
            "types": self.report.unique_blocks if self.report else 0,
            "report": rows,
            "presets": list_presets() + self._user_palettes(),
            "atlas": self.atlas_catalogue(),
            "yaml": self.config().dump_yaml(),
            "exports": self.exports,
            "scan": self.scan,
            "install_dir": str(self.install_dir()),
        }

    def install_dir(self) -> Path:
        """Where "copy to Minecraft" puts schematics: `export.install_dir`, else the launcher default."""
        from ..pipeline import default_schematics_dir

        d = self.base.export.install_dir
        return Path(d).expanduser() if d else default_schematics_dir()

    def _user_palettes(self) -> list[str]:
        from ..userconfig import palette_search_dirs

        names: list[str] = []
        for d in palette_search_dirs(self.base)[:2]:
            if d.exists():
                names.extend(p.stem for p in d.glob("*.json"))
        return sorted(set(names))

    def atlas_catalogue(self) -> list[dict[str, Any]]:
        out = []
        for i, name in enumerate(self.atlas.names):
            col, row = self.atlas.texture_tile(self.atlas.face_textures[i][2])  # north face as the swatch
            c = (np.clip(self.atlas.colours[i][:3], 0, 1) * 255).astype(int)
            out.append({"name": name, "col": col, "row": row, "hex": f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"})
        return out

    def load_palette(self, name: str) -> dict[str, Any]:
        from ..userconfig import palette_search_dirs

        pal = resolve_palette(name, self.atlas, search_dirs=palette_search_dirs(self.base))
        return {"name": pal.name, "blocks": pal.blocks, "bias": pal.bias}

    def save_palette(self, name: str, blocks: list[str], bias: dict[str, float]) -> Path:
        from ..userconfig import default_palettes_dir

        clean = [namespace_block(b) for b in blocks if self.atlas.has(namespace_block(b))]
        directory = (
            Path(self.base.palettes_dir).expanduser() if self.base.palettes_dir else default_palettes_dir()
        )
        old = directory / f"{name}.json"  # keep stock counts the editor does not show
        stock = (json.loads(old.read_text()).get("stock") or {}) if old.exists() else {}
        pal = Palette(
            name, clean, bias={namespace_block(k): float(v) for k, v in bias.items() if v}, stock=stock
        )
        return pal.save(directory)

    def export(
        self, name: str, formats: list[str], install: bool, out_dir: str | None = None
    ) -> dict[str, Any]:
        from ..pipeline import run, summarize

        if self.model is None:
            raise ValueError("drop a model in first")
        cfg = self.config()
        cfg.input = str(self.model)
        folder = Path(out_dir) if out_dir else Path("out")
        cfg.export.outputs = [
            str(folder / name / f"{name}.{fmt.lstrip('.')}") for fmt in (formats or ["litematic"])
        ]
        cfg.export.install = bool(install)
        cfg.render.views = ["all"]
        cfg.render.viewer = True
        cfg.report = True
        cfg.cache = True
        result = run(cfg, progress=False)
        run_folder = result.outputs[0].parent
        project = run_folder / "project.yaml"
        project.write_text(cfg.dump_yaml())
        self.exports.append(str(run_folder))
        saved = self.save_project(name)  # every export also shows up in the Saved list
        return {
            "folder": str(run_folder),
            "outputs": [str(p) for p in result.outputs],
            "project": str(project),
            "saved": saved.stem,
            "installed": [str(p) for p in result.installed],
            "install_warnings": [w for w in result.warnings if w.startswith("install:")],
            "summary": summarize(result),
        }


# -- dropped models ----------------------------------------------------------------------------------------
MODEL_EXTS = (".glb", ".gltf", ".obj", ".stl", ".vox", ".png", ".jpg", ".jpeg")


def uploads_dir() -> Path:
    """Dropped models are kept here (saved projects point at them, so they must outlive the studio)."""
    from ..userconfig import user_dir

    return user_dir() / "models"


def _upload_folder(token: str) -> Path:
    safe = "".join(c for c in token if c.isalnum() or c in "-_") or "upload"
    return uploads_dir() / ".incoming" / safe[:64]


def _safe_rel(name: str) -> Path:
    """A dropped file's relative path (folders allowed) with no way out of its upload folder."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if not parts:
        raise ValueError("empty file name")
    return Path(*parts)


def store_upload(token: str, name: str, stream: Any, length: int) -> Path:
    """Write one dropped file (streamed, `length` bytes) into the upload folder `token`."""
    dest = _upload_folder(token) / _safe_rel(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    left = length
    with dest.open("wb") as f:
        while left > 0:
            chunk = stream.read(min(left, 1 << 20))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    return dest


def finish_upload(token: str) -> Path:
    """Unpack zips, move the upload to `models/<name>/` and return the model file to open
    (3-D formats first; an image only when nothing else was dropped)."""
    import shutil
    import zipfile

    src = _upload_folder(token)
    if not src.is_dir():
        raise FileNotFoundError("nothing was uploaded")
    for z in list(src.rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.startswith("__MACOSX/"):
                    continue
                out = z.parent / z.stem / _safe_rel(info.filename)
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as fin, out.open("wb") as fout:
                    shutil.copyfileobj(fin, fout)
        z.unlink()
    files = sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: (len(p.parts), str(p)))
    models = [p for p in files if p.suffix.lower() in MODEL_EXTS]
    main = next((p for p in models if p.suffix.lower() not in (".png", ".jpg", ".jpeg")), None)
    if main is None:
        main = next((p for p in models if p.parent == src), None) or (models[0] if models else None)
    if main is None:
        shutil.rmtree(src, ignore_errors=True)
        found = ", ".join(sorted({p.suffix for p in files})) or "no files"
        raise ValueError(f"no model in what was dropped ({found})")
    name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in main.stem).strip() or "model"
    dest = uploads_dir() / name
    n = 2
    while dest.exists():
        dest = uploads_dir() / f"{name}-{n}"
        n += 1
    shutil.move(str(src), str(dest))
    return dest / main.relative_to(src)


# -- HTTP ---------------------------------------------------------------------------------------------------
def _page_html() -> str:
    from ..preview3d import MESH_JS
    from ..threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

    page = resources.files("schemgen.studio").joinpath("page.html").read_text(encoding="utf-8")
    page = page.replace(IMPORTMAP_MARKER, importmap_tag()).replace("<!--THREE_WATCHDOG-->", watchdog("msg"))
    return page.replace("/*MESH_JS*/", MESH_JS)


class StudioHandler(BaseHTTPRequestHandler):
    session: StudioSession  # set by make_server

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode())

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        s = self.session
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, _page_html().encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(s.state())
            elif url.path == "/api/blocks":
                self._json(s.payload or {"count": 0, "dims": [0, 0, 0], "atlasSize": 1})
            elif url.path == "/api/sheet.png":
                if s.atlas.sheet_path is None:
                    self._send(404, b"no sheet", "text/plain")
                else:
                    self._send(200, s.atlas.sheet_path.read_bytes(), "image/png")
            elif url.path == "/api/palette/load":
                name = parse_qs(url.query).get("name", [""])[0]
                self._json(s.load_palette(name))
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self) -> None:  # noqa: N802
        from urllib.parse import unquote

        url = urlparse(self.path)
        s = self.session
        length = int(self.headers.get("Content-Length") or 0)
        if url.path == "/api/upload":  # raw bytes of one dropped file
            try:
                q = parse_qs(url.query)
                store_upload(q["token"][0], unquote(q["name"][0]), self.rfile, length)
                self._json({"ok": True})
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)
            return
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if url.path == "/api/upload/done":
                model = finish_upload(str(body.get("token") or ""))
                s.open_model(model)
                self._json({"ok": True, "model": str(model)})
            elif url.path == "/api/new":
                if s.launcher is None:
                    raise RuntimeError("this studio cannot open new tabs")
                self._json({"ok": True, "url": s.launcher()})
            elif url.path == "/api/settings":
                s.update(body)
                self._json({"ok": True})
            elif url.path == "/api/scan":
                s.start_scan(int(body.get("target") or s.latest["size"]), int(body.get("span") or 8))
                self._json({"ok": True})
            elif url.path == "/api/project/save":
                p = s.save_project(str(body.get("name") or ""))
                self._json({"ok": True, "path": str(p), "name": p.stem})
            elif url.path == "/api/project/open":
                s.open_project(str(body.get("name") or ""))
                self._json({"ok": True})
            elif url.path == "/api/palette/save":
                p = s.save_palette(
                    str(body["name"]), list(body.get("blocks") or []), dict(body.get("bias") or {})
                )
                self._json({"ok": True, "path": str(p)})
            elif url.path == "/api/export":
                self._json(
                    s.export(
                        str(body.get("name") or (s.model.stem if s.model else "build")),
                        list(body.get("formats") or ["litematic"]),
                        bool(body.get("install")),
                        body.get("out_dir"),
                    )
                )
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)


def make_server(session: StudioSession, port: int = 8766, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    handler = type("BoundStudioHandler", (StudioHandler,), {"session": session})
    return ThreadingHTTPServer((host, port), handler)


def _bind(
    session: Any, explicit: int | None, default: int, tries: int = 50, factory: Any = None
) -> ThreadingHTTPServer:
    """An explicit `--port` must be free; the configured default moves up to the next free port,
    so several studios can run side by side (one per model or per variant)."""
    factory = factory or make_server
    if explicit is not None:
        return cast(ThreadingHTTPServer, factory(session, explicit))
    for port in range(default, default + tries):
        try:
            return cast(ThreadingHTTPServer, factory(session, port))
        except OSError:
            continue
    return cast(ThreadingHTTPServer, factory(session, 0))  # any free port


def serve(
    model: str | Path | None,
    base: Config,
    port: int | None = None,
    open_browser: bool | None = None,
    project: str | None = None,
    fresh: bool = True,
) -> None:
    """Run the studio (empty when `model` is None: drop models onto the page). The page's
    "new tab" button starts another empty studio on the next free port in this same process,
    like running `schemgen studio` again; Ctrl-C stops them all."""
    from ..userconfig import load_layered

    servers: list[ThreadingHTTPServer] = []

    def start(
        m: str | Path | None, cfg: Config, explicit: int | None, new: bool = True
    ) -> tuple[StudioSession, str]:
        session = StudioSession(m, cfg, fresh=new)
        session.launcher = launch
        server = _bind(session, explicit, cfg.studio.port)
        servers.append(server)
        return session, f"http://127.0.0.1:{server.server_address[1]}/"

    def launch() -> str:
        _session, url = start(None, load_layered(), None)
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
        print(f"schemgen studio (new tab): {url}")
        return url

    session, url = start(model, base, port, fresh)
    session.project = project
    print(f"schemgen studio: {url}  (Ctrl-C to stop)")
    if open_browser if open_browser is not None else base.studio.open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
