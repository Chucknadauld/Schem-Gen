"""The model studio: live tweaking of a 3D model → blocks in the browser.

One `StudioSession` per open model: the mesh is loaded once, voxel grids are cached per
(preprocess, voxelise) settings, and every change re-runs the cheap stages (colour modifiers →
block assignment → report) in a worker thread. The page (`schemgen/app/static/studio.*`, served
by `schemgen.app`) polls `state()`, fetches the face payload when the version changes and redraws
the 3D view. `export()` runs the normal pipeline with the current settings and writes
`project.yaml` into the run folder. This module also owns saved projects (`~/.schemgen/projects`)
and dropped models (`~/.schemgen/models`).
"""

from __future__ import annotations

import base64
import copy
import json
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..atlas import load_atlas
from ..blockgrid import AIR, BlockGrid
from ..config import Config
from ..constants import namespace_block
from ..importers import archive as _archive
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
    "cut_below": 0.0,  # share of the model's height cut off the bottom (voxel modifier `cut`)
    "cut_above": 0.0,  # … and off the top
    "cut_cap": True,  # close the opening the cut leaves
    "cut_tidy": True,  # remove small pieces the cut leaves floating
    "multisample": True,
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "gamma": 1.0,
    "auto_tone": 0.0,  # 0 = off, up to 1 = the full correction (voxel modifier `auto_tone`)
    "less_pink": 0.0,  # skin tones less pink, 0 = off (voxel modifier `less_pink`)
    "less_yellow": 0.0,  # skin tones less yellow, 0 = off (voxel modifier `less_yellow`)
    "auto_levels": False,  # the older plain stretch, kept so old projects reopen as they were
    "good_light": 0.0,  # all-around studio lighting, 0 = off, 1 = full (voxel modifier `good_light`)
    "light": False,  # shine a lamp on the model (voxel modifier `light`)
    "light_azimuth": -35.0,
    "light_elevation": 35.0,
    "light_strength": 0.4,
    "light_occlusion": 0.5,
    "light_shadows": True,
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
    "inner_layer": "",  # block plating the inside of a hollow shell (block modifier `line_inside`)
    "colour_space": "rgb",
    "match": "auto",  # colour | brightness | auto (brightness for 2–3 block palettes)
    "balance": 0.0,
    "palette": {"name": "all", "blocks": [], "bias": {}},
    "pose": None,  # {"name": label or None, "local": {joint: [x, y, z, w]}}: see schemgen.pose
    "rig": None,  # marker positions of a hand-placed skeleton (models that came without one)
    "pose_keep_scale": True,  # `size` keeps meaning the unposed model's size
    "touchups": {"size": 0, "cells": []},  # hand edits from the brush (block modifier `touch_up`)
}
NO_PREVIEWS: dict[str, Any] = {
    "job": 0,
    "kind": "",
    "running": False,
    "done": 0,
    "total": 0,
    "items": [],
    "error": None,
}
VOXELISE_KEYS = (
    "rotate", "swap_yz", "mirror", "size", "axis", "unlink", "size_xyz", "algorithm", "fill_interior",
    "multisample", "pose", "rig", "pose_keep_scale",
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
        colour_space=a.colour_space, match=a.match, balance=float(a.balance),
    )  # fmt: skip
    if v.size_xyz:
        s.update(unlink=True, size_xyz=[int(x) for x in v.size_xyz])
    for op in cfg.preprocess:
        if isinstance(op, dict) and "pose" in op:
            from .posing import settings_from_step

            s.update(settings_from_step(op["pose"]))
        elif isinstance(op, dict) and "rotate" in op:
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
        elif bname == "line_inside":
            s["inner_layer"] = str(bparams.get("block", bparams.get("value", "")))
    s["touchups"] = touchups_from(cfg)
    s.update(
        quantise=0.0,
        dither_mode="off",
        kmeans=0,
        hollow=False,
        auto_tone=0.0,
        auto_levels=False,
        light=False,
        good_light=0.0,
        less_pink=0.0,
        less_yellow=0.0,
    )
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
        elif name == "auto_tone":
            s["auto_tone"] = float(params.get("strength", 1.0))
        elif name == "auto_levels":
            s["auto_levels"] = True
        elif name in ("less_pink", "less_yellow"):
            s[name] = float(params.get("amount", params.get("value", 1.0)))
        elif name == "good_light":
            s["good_light"] = float(params.get("amount", params.get("value", 1.0)))
        elif name == "light":
            s["light"] = True
            for k in ("azimuth", "elevation", "strength", "occlusion"):
                if k in params:
                    s[f"light_{k}"] = float(params[k])
            if "shadows" in params:
                s["light_shadows"] = bool(params["shadows"])
        elif name == "kmeans":
            s["kmeans"] = int(params.get("clusters", 0))
        elif name == "hollow_fill" and params.get("mode", "fill") == "hollow":
            s["hollow"] = True
        elif name == "cut" and str(params.get("axis", "y")) == "y":
            s["cut_below"] = float(params.get("below", 0.0))
            s["cut_above"] = float(params.get("above", 0.0))
            s["cut_cap"] = bool(params.get("cap", True))
            s["cut_tidy"] = bool(params.get("tidy", True))
    if isinstance(a.palette, dict):
        s["palette"] = {
            "name": str(a.palette.get("name") or "studio"),
            "blocks": [namespace_block(b) for b in a.palette.get("include") or a.palette.get("blocks") or []],
            "bias": {namespace_block(k): float(x) for k, x in (a.palette.get("bias") or {}).items()},
        }
    elif isinstance(a.palette, str):
        s["palette"] = {"name": a.palette, "blocks": [], "bias": dict(a.bias or {})}
    return s


NO_TOUCHUPS: dict[str, Any] = {"size": 0, "cells": []}


def touchups_from(cfg: Config) -> dict[str, Any]:
    """The brush edits a config carries (its `touch_up` block step), as studio settings."""
    from ..modifiers import normalise_modifier

    for mod in cfg.block_modifiers:
        try:
            name, params = normalise_modifier(mod)
        except (TypeError, ValueError):
            continue
        if name == "touch_up":
            return {
                "size": int(params.get("size") or 0),
                "cells": [list(c) for c in params.get("cells") or []],
            }
    return copy.deepcopy(NO_TOUCHUPS)


def with_touchups(mods: list[Any], touch: dict[str, Any] | None) -> list[Any]:
    """`mods` without any old `touch_up` step, plus one for `touch` when it has edits."""
    out = [m for m in mods if not (isinstance(m, dict) and "touch_up" in m) and m != "touch_up"]
    cells = (touch or {}).get("cells") or []
    if cells:
        out.append(
            {"touch_up": {"size": int((touch or {}).get("size") or 0), "cells": [list(c) for c in cells]}}
        )
    return out


def _has_stock(name: str, base: Config) -> bool:
    from ..palette import _load_definition
    from ..userconfig import palette_search_dirs

    try:
        return bool(_load_definition(name, palette_search_dirs(base)).get("stock"))
    except (OSError, ValueError):
        return False


def _is_step(mod: Any, name: str) -> bool:
    return mod == name or (isinstance(mod, dict) and name in mod)


def _is_merge_rare(mod: Any) -> bool:
    return mod == "merge_rare" or (isinstance(mod, dict) and "merge_rare" in mod)


def settings_to_config(s: dict[str, Any], base: Config) -> Config:
    """Translate the live controls into a normal Config (so a run is reproducible)."""
    from .posing import pose_step

    cfg = copy.deepcopy(base)
    pre: list[Any] = []
    step = pose_step(s)
    if step is not None:
        pre.append(step)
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
    cut: dict[str, Any] | None = None
    if float(s.get("cut_below", 0)) > 0 or float(s.get("cut_above", 0)) > 0:
        cut = {
            "cut": {
                "below": float(s.get("cut_below", 0)),
                "above": float(s.get("cut_above", 0)),
                "cap": bool(s.get("cut_cap", True)),
                "tidy": bool(s.get("cut_tidy", True)),
            }
        }
    # A closed cut goes first, so the rest sees the cut shape. An open cut on a hollow build goes
    # last, after hollowing: a filled-in model would otherwise show its solid inside as a floor.
    cut_last = cut is not None and not cut["cut"]["cap"] and bool(s.get("hollow"))
    if cut is not None and not cut_last:
        mods.append(cut)
    # Lighting first: the shading is part of the model's colours from here on.
    if float(s.get("good_light", 0)) > 0:
        mods.append({"good_light": {"amount": float(s["good_light"])}})
    if s.get("light"):
        mods.append(
            {
                "light": {
                    "azimuth": float(s["light_azimuth"]),
                    "elevation": float(s["light_elevation"]),
                    "strength": float(s["light_strength"]),
                    "occlusion": float(s["light_occlusion"]),
                    "shadows": bool(s["light_shadows"]),
                }
            }
        )
    if float(s.get("auto_tone", 0)) > 0:
        mods.append({"auto_tone": {"strength": float(s["auto_tone"])}})
    if s.get("auto_levels"):
        mods.append({"auto_levels": {}})
    for skin in ("less_pink", "less_yellow"):  # after tone: they fix the hue of the final skin colour
        if float(s.get(skin, 0)) > 0:
            mods.append({skin: {"amount": float(s[skin])}})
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
    if cut is not None and cut_last:
        mods.append(cut)
    cfg.voxel_modifiers = mods
    # "lowest block count": types the build would use fewer times than this are merged away
    cfg.block_modifiers = [
        m for m in cfg.block_modifiers if not _is_merge_rare(m) and not _is_step(m, "line_inside")
    ]
    if str(s.get("inner_layer") or "").strip():
        cfg.block_modifiers.insert(0, {"line_inside": {"block": namespace_block(str(s["inner_layer"]))}})
    if int(s.get("min_blocks", 0)) > 0:
        cfg.block_modifiers.append({"merge_rare": {"min_count": int(s["min_blocks"])}})
    cfg.block_modifiers = with_touchups(cfg.block_modifiers, s.get("touchups"))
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
        match=str(s.get("match", "auto")),
        balance=float(s.get("balance", 0.0)),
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


def list_projects(kind: str | None = "model") -> list[dict[str, Any]]:
    """Saved projects of one kind, `model` (3D models) or `art` (flat designs); `None` = both,
    newest first."""
    import yaml

    out: list[dict[str, Any]] = []
    d = projects_dir()
    for f in sorted(d.glob("*.yaml")) if d.exists() else []:
        try:
            data = yaml.safe_load(f.read_text()) or {}
        except Exception:  # noqa: BLE001 — a broken file still shows up, by name
            data = {}
        this = "art" if isinstance(data, dict) and "art" in data else "model"
        if kind is not None and this != kind:
            continue
        data = data if isinstance(data, dict) else {}
        v = data.get("voxelise") or {}
        art = data.get("art") or {}
        mtime = f.stat().st_mtime
        thumb = project_picture(f.stem)
        out.append(
            {
                "name": f.stem,
                "kind": this,
                "model": str(data.get("input") or (art.get("text") or art.get("image") or "?")),
                "size": art.get("height") if this == "art" else v.get("size"),
                "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)),
                "mtime": mtime,
                "thumb": int(thumb.stat().st_mtime) if thumb is not None else None,
                "path": str(f),
            }
        )
    if kind is None:
        out.sort(key=lambda p: float(p["mtime"]), reverse=True)
    return out


def project_kind(path: str | Path) -> str:
    """`art` for a flat design, `model` for a 3D model project."""
    import yaml

    try:
        data = yaml.safe_load(Path(path).read_text()) or {}
    except Exception:  # noqa: BLE001
        return "model"
    return "art" if isinstance(data, dict) and "art" in data else "model"


def thumb_path(name: str) -> Path:
    """The picture shown for a saved project on the home screen (written when it is saved)."""
    return projects_dir() / f"{_safe_name(name)}.jpg" if name.strip() else projects_dir() / ".none"


def project_picture(name: str) -> Path | None:
    """The picture for a saved project: its thumbnail, else a preview from an export of the same
    name in this folder's `out/` (projects saved before thumbnails existed)."""
    if not name.strip():
        return None
    candidates = [thumb_path(name)] + [
        Path("out") / _safe_name(name) / "png" / f"{v}.png" for v in ("iso", "design")
    ]
    return next((p for p in candidates if p.is_file()), None)


def save_thumb(name: str, data_url: str | None) -> None:
    """Store a `data:image/jpeg;base64,…` snapshot of the 3D view next to the project."""
    if not data_url or "," not in data_url:
        return
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
    except ValueError:
        return
    if raw[:2] == b"\xff\xd8" and len(raw) < 4_000_000:  # a JPEG of sane size, nothing else
        projects_dir().mkdir(parents=True, exist_ok=True)
        thumb_path(name).write_bytes(raw)


def _saved(name: str) -> Path:
    path = projects_dir() / f"{_safe_name(name)}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"There is no saved project called {name!r}.")
    return path


def delete_project(name: str) -> None:
    """Remove a saved project (its model file and anything exported from it stay)."""
    _saved(name).unlink()
    thumb_path(name).unlink(missing_ok=True)


def rename_project(name: str, new: str) -> Path:
    src = _saved(name)
    dest = projects_dir() / f"{_safe_name(new)}.yaml"
    if dest == src:
        return src
    if dest.exists():
        raise FileExistsError(f"A project called {dest.stem!r} already exists.")
    src.rename(dest)
    if thumb_path(name).is_file():
        thumb_path(name).rename(thumb_path(dest.stem))
    return dest


def duplicate_project(name: str) -> Path:
    src = _saved(name)
    n = 2
    while (dest := projects_dir() / f"{src.stem} copy{'' if n == 2 else f' {n - 1}'}.yaml").exists():
        n += 1
    shutil.copy2(src, dest)
    if thumb_path(name).is_file():
        shutil.copy2(thumb_path(name), thumb_path(dest.stem))
    return dest


class StudioSession:
    def __init__(self, model: str | Path | None, base: Config, fresh: bool = False) -> None:
        """`fresh` = a new studio rather than a reopened project: start-up defaults such as
        `studio.hollow` apply (a project keeps exactly the settings it was saved with)."""
        self.mesh: Mesh | None = None
        self.model: Path | None = None
        self.vox_grid: VoxelGrid | None = None
        self.project: str | None = None  # saved-project name this session was opened from / saved as
        self._rig_lock = threading.RLock()  # building a skeleton's weights takes seconds: one at a time
        self._open_request: tuple[Path, Config, str | None] | None = None
        self._keep_settings: bool | str = False  # a dropped model keeps the current settings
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
        self.notes: dict[str, str] = {}
        self.report: Report | None = None
        self.payload: dict[str, Any] | None = None
        self.timings: dict[str, float] = {}
        self.exports: list[str] = []
        self.warnings: list[str] = []
        self.stock: dict[str, int] = {}  # owned count per item when the palette carries stock
        self.tone = False  # blocks are matched by brightness (2–3 block palettes)
        self.full_height = 0  # the model's height in blocks before any cut
        self.previews: dict[str, Any] = dict(NO_PREVIEWS)
        self._preview_png: dict[str, bytes] = {}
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
        self._file_rig = mesh.rig if mesh is not None else None  # the skeleton the model came with
        self._pose_mesh: tuple[str, bytes] | None = None  # the page's copy of the model, by key
        self._placed: dict[str, Any] = {}  # hand-placed skeletons already built, by their markers
        self._voxel_cache: dict[str, VoxelGrid] = {}
        if hasattr(self, "previews"):
            self.previews = {**NO_PREVIEWS, "job": self.previews["job"]}
        self.settings = settings_from_config(base)
        self.latest: dict[str, Any] = self.settings
        pose = self.settings.get("pose") or {}
        if pose.pop("unresolved", False):  # a config that names a pose: fit it to this model now
            from . import posing

            try:
                mesh_now = self._posable(self.settings)
                pose["local"] = posing.resolve(
                    mesh_now, settings_to_config(self.settings, base), pose["name"]
                )["local"]
            except Exception as exc:  # noqa: BLE001 — the model still opens, unposed
                self.settings["pose"] = None
                if mesh is not None:
                    mesh.warnings.append(f"pose {pose.get('name')!r} was not applied: {exc}")
        if not self.settings["palette"]["bias"]:
            self.settings["palette"]["bias"] = {
                namespace_block(k): float(v) for k, v in (base.assign.bias or {}).items()
            }

    # -- saved projects ----------------------------------------------------------------
    def save_project(self, name: str, thumb: str | None = None) -> Path:
        """Save the model and every setting as `~/.schemgen/projects/NAME.yaml`. `thumb` is the
        page's snapshot of the 3D view (a JPEG data URL), shown on the home screen."""
        import yaml

        if self.model is None:
            raise ValueError("Open a model first.")
        name = _safe_name(name)
        d = projects_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}.yaml"
        data = project_data(self.config(), self.model)
        shown = f'"{name}"' if " " in name else name
        header = f"# Schem Gen studio project '{name}' — reopen with: schemgen studio {shown}\n"
        path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        save_thumb(name, thumb)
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

    def open_model(self, model: Path, same: bool = False) -> None:
        """Switch to another model file, keeping the current settings except its orientation.
        `same`: reload this model (files it was missing were added), keeping every setting."""
        if not model.is_file():
            raise FileNotFoundError(str(model))
        with self.lock:
            self._open_request = (model, self.base, self.project if same else None)
            self._keep_settings = "all" if same else True
            self.pending = None
        self.event.set()

    # -- preview grids: looks and sizes ------------------------------------------------
    def start_previews(self, kind: str, view: str = "south") -> None:
        """Build the model a few ways (`previews.look_options` / `size_options`) in a background
        thread; each finished one shows up in `state()["previews"]` with its pictures."""
        from . import previews as pv

        if self.mesh is None and kind == "sizes":
            raise ValueError("comparing sizes needs a 3D model")
        if self.previews["running"]:
            raise ValueError("previews are already being made")
        if view not in ("south", "north", "east", "west", "iso", "top"):
            view = "south"
        base_settings = copy.deepcopy(self.latest)
        if kind == "looks":
            options = pv.look_options(base_settings)
        elif kind == "sizes":
            if base_settings.get("unlink"):
                raise ValueError(
                    'comparing sizes needs one size for the whole model (untick "Set each side separately")'
                )
            options = pv.size_options(int(base_settings["size"]))
        else:
            raise ValueError(f"unknown preview kind {kind!r}")
        job = int(self.previews["job"]) + 1
        self.previews = {**NO_PREVIEWS, "job": job, "kind": kind, "running": True, "total": len(options)}
        self._preview_png = {}

        def run() -> None:
            from ..pipeline import stage_assign, stage_block_modifiers, stage_voxel_modifiers
            from ..userconfig import palette_search_dirs

            items: list[dict[str, Any]] = []
            try:
                for i, (label, patch) in enumerate(options):
                    if self.previews.get("job") != job:
                        return  # a newer job took over
                    s = {**base_settings, **copy.deepcopy(patch)}
                    cfg = settings_to_config(s, self.base)
                    grid = stage_voxel_modifiers(self._voxels_quiet(cfg), cfg)
                    palette = resolve_palette(
                        cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg)
                    )
                    bg = stage_block_modifiers(
                        stage_assign(grid, cfg, self.atlas, palette), cfg, self.atlas, palette
                    )
                    self._preview_png[f"{job}-{i}"] = pv.png(pv.thumbnail(bg, self.atlas, view))
                    if kind == "sizes":
                        self._preview_png[f"{job}-{i}-face"] = pv.png(pv.head_closeup(bg, self.atlas))
                    items.append(
                        {
                            "label": label,
                            "patch": patch,
                            "total": int(bg.count),
                            "types": len(bg.palette) - 1,
                            "dims": [int(d) for d in bg.dims],
                            "short": pv.shortfall(bg, dict(palette.stock)),
                            "face": kind == "sizes",
                        }
                    )
                    self.previews = {**self.previews, "done": i + 1, "items": list(items)}
                self.previews = {**self.previews, "running": False}
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.previews = {**self.previews, "running": False, "error": f"{type(exc).__name__}: {exc}"}

        threading.Thread(target=run, daemon=True).start()

    # -- auto buttons ------------------------------------------------------------------
    def auto(self, group: str) -> dict[str, Any]:
        """Recommended settings for one group of controls, worked out for this model and palette:
        {"patch": {...}, "note": "what was chosen and why"}. "all" combines the groups that are
        safe to apply together."""
        from ..assign import match_mode
        from ..pipeline import assign_settings
        from ..userconfig import palette_search_dirs

        s = self.latest
        cfg = settings_to_config(s, self.base)
        palette = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
        two_block = match_mode(assign_settings(cfg), len(palette.blocks)) == "brightness"
        if group == "all":
            patch: dict[str, Any] = {}
            notes = []
            for g in ("orientation", "inside", "adjust", "light", "simplify", "matching"):
                r = self.auto(g)
                patch.update(r["patch"])
                notes.append(r["note"])
            return {"patch": patch, "note": " ".join(notes)}
        if group == "orientation":
            if self.mesh is None:
                return {"patch": {}, "note": "Nothing to stand up."}
            d = self.mesh.dims()
            lying = d[2] > 1.3 * d[1] and d[2] >= d[0]
            if lying and not s.get("swap_yz"):
                return {
                    "patch": {"swap_yz": True},
                    "note": "Stood the model up: it was lying on its back (a Z-up file).",
                }
            return {"patch": {}, "note": "The model already stands upright."}
        if group == "inside":
            note = "Hollow: only the outer shell, the fewest blocks to gather."
            return {"patch": {"hollow": True, "fill_interior": False}, "note": note}
        if group == "adjust":
            neutral = {"brightness": 0.0, "contrast": 1.0, "saturation": 1.0, "gamma": 1.0}
            note = "Auto tone at 100% with the manual sliders back at neutral."
            return {"patch": {"auto_tone": 1.0, "auto_levels": False, **neutral}, "note": note}
        if group == "light":
            if two_block:
                patch = {"light": True, "light_azimuth": -35.0, "light_elevation": 35.0, "good_light": 0.0}
                patch.update(light_strength=0.6, light_occlusion=0.6, light_shadows=True)
                note = (
                    "Two blocks: one lamp from the front left and above, strong enough to split them "
                    "into light and shadow."
                )
                return {"patch": patch, "note": note}
            note = (
                "Good lighting at 100% and the lamp off: soft light from all around and above, so the "
                "shape shows from every side, not just the front."
            )
            return {"patch": {"good_light": 1.0, "light": False}, "note": note}
        if group == "simplify":
            steps = {"quantise": 32.0, "dither_mode": "ordered", "kmeans": 0}
            if two_block:
                note = "Dither 8: with two blocks, more turns skin into speckle."
                return {"patch": {**steps, "dither_magnitude": 8.0}, "note": note}
            gap = self._palette_gap(palette)
            magnitude = float(np.clip(round(gap * 255 * 1.2), 8, 32))
            note = (
                f"Dither {magnitude:.0f}: your colours sit on average {gap * 255:.0f} steps from the nearest "
                "block, so that much mixing fills the gaps without speckle."
            )
            return {"patch": {**steps, "dither_magnitude": magnitude}, "note": note}
        if group == "matching":
            note = "Matching: closest colour (brightness for 2–3 blocks), calm textures 0.2, visible faces."
            return {
                "patch": {"match": "auto", "balance": 0.0, "smoothness": 0.2, "contextual": True},
                "note": note,
            }
        if group in ("size", "cut", "surface", "blocks_advanced"):
            return self._auto_measured(group, s, cfg, palette)
        raise ValueError(f"no auto settings for {group!r}")

    def _auto_measured(self, group: str, s: dict[str, Any], cfg: Config, palette: Palette) -> dict[str, Any]:
        from . import autos

        if group == "size":
            return autos.auto_size(s, self.blocks, palette)
        if group == "cut":
            return autos.auto_cut(self.vox_grid)
        if group == "blocks_advanced":
            return autos.auto_blocks_advanced(self.vox_grid, self.atlas, palette)
        # surface: the standard method's voxels against the tighter one's
        if self.mesh is None or self.vox_grid is None:
            return {"patch": {}, "note": "Build the model first, then Auto can measure it."}
        algorithm = str(s.get("algorithm", "ray"))
        textured = sum(1 for m in self.mesh.materials.values() if m.kind == "textured")

        def voxels(alg: str) -> VoxelGrid:
            if alg == algorithm and self.vox_grid is not None:
                return self.vox_grid
            return self._voxelise_now(settings_to_config({**s, "algorithm": alg}, self.base))

        return autos.auto_surface(voxels("ray"), voxels("ncrb"), algorithm, textured)

    def _voxelise_now(self, cfg: Config) -> VoxelGrid:
        """Voxelise the model (posed as `cfg` says) with these settings, bypassing the caches."""
        from ..pipeline import stage_preprocess, stage_voxelise
        from ..pose import normalise_pose_params

        step = next((op["pose"] for op in cfg.preprocess if isinstance(op, dict) and "pose" in op), None)
        mesh = self._posable({"rig": normalise_pose_params(step).get("rig")})
        if mesh is None:
            raise ValueError("no model")
        return stage_voxelise(stage_preprocess(mesh, cfg), cfg)

    def _palette_gap(self, palette: Palette) -> float:
        """Mean RGB distance (0..1) from the model's colours to the nearest palette block."""
        grid = self.vox_grid
        if grid is None:
            grid = next(iter(reversed(list(self._voxel_cache.values()))), None)
        idx = self.atlas.index_of(list(palette.blocks))
        if grid is None or grid.count == 0 or not idx:
            return 0.06
        cols = np.clip(grid.colours[:, :3], 0, 1)
        if len(cols) > 20000:
            cols = cols[np.random.default_rng(0).choice(len(cols), 20000, replace=False)]
        pal = np.clip(self.atlas.colours[idx][:, :3], 0, 1)
        d = np.sqrt(((cols[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        return float(d.mean())

    def preview_png(self, key: str) -> bytes:
        data = self._preview_png.get(key)
        if data is None:
            raise FileNotFoundError("that preview is gone")
        return data

    def _voxels_quiet(self, cfg: Config) -> VoxelGrid:
        """The voxels for `cfg`, from the studio's cache when it has them, without touching what
        the page shows (previews run beside the live view)."""
        if self.vox_grid is not None:
            return self.vox_grid
        key = json.dumps(
            {"pre": cfg.preprocess, "vox": cfg.to_dict()["voxelise"]}, sort_keys=True, default=str
        )
        grid = self._voxel_cache.get(key)
        if grid is not None:
            return grid
        return self._voxelise_now(cfg)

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
                mode = self._keep_settings
                keep = copy.deepcopy(self.latest) if mode else None
                self._keep_settings = False
                try:
                    self._load(req[0], req[1])
                    self.project = req[2]
                    self.blocks = self.report = self.payload = None
                    if keep is not None:  # orientation and pose belong to the old model; the look stays
                        if mode != "all":  # ("all": the same model again, now with its textures)
                            for k in ("rotate", "swap_yz", "mirror", "unlink", "size_xyz", "pose", "rig"):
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
            from ..pose import normalise_pose_params

            step = next((op["pose"] for op in cfg.preprocess if isinstance(op, dict) and "pose" in op), None)
            mesh = self._posable({"rig": normalise_pose_params(step).get("rig")})
            assert mesh is not None
            t0 = time.perf_counter()
            grid = stage_voxelise(stage_preprocess(mesh, cfg), cfg)
            self.timings["voxelise"] = time.perf_counter() - t0
            if len(self._voxel_cache) >= 4:
                self._voxel_cache.pop(next(iter(self._voxel_cache)))
            self._voxel_cache[key] = grid
        return grid

    def _compute(self, s: dict[str, Any]) -> None:
        from ..assign import match_mode
        from ..modifiers import ModifierContext
        from ..pipeline import assign_settings, stage_assign, stage_block_modifiers, stage_voxel_modifiers
        from ..userconfig import palette_search_dirs

        cfg = settings_to_config(s, self.base)
        grid = self._voxels_for(cfg)
        self.full_height = int(grid.dims[1])
        self.message = "matching"
        t0 = time.perf_counter()
        ctx = ModifierContext(seed=cfg.seed, base_dir=Path(cfg.base_dir or "."))
        grid = stage_voxel_modifiers(grid, cfg, ctx)
        self.notes = dict(ctx.info)
        palette = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
        bg = stage_assign(grid, cfg, self.atlas, palette)
        bg = stage_block_modifiers(bg, cfg, self.atlas, palette)
        self.timings["match"] = time.perf_counter() - t0
        self.blocks = bg
        self.warnings = list(dict.fromkeys(palette.warnings + bg.warnings))
        self.stock = dict(palette.stock)
        self.tone = match_mode(assign_settings(cfg), len(palette.blocks)) == "brightness"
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

    # -- posing (the Pose tab; see studio/posing.py) ---------------------------------------
    def _posable(self, s: dict[str, Any]) -> Mesh | None:
        """The mesh carrying the skeleton these settings ask for. A hand-placed one is built here
        (a few seconds) and kept, so undo and redo do not build it again."""
        from ..pose import build_rig, clean_markers

        with self._rig_lock:
            mesh = self.mesh
            if mesh is None:
                return None
            rig = self._file_rig
            if s.get("rig"):
                spec = clean_markers(s["rig"])
                key = json.dumps(spec, sort_keys=True)
                rig = self._placed.get(key)
                if rig is None:
                    rig = build_rig(mesh.verts, mesh.tris, spec)
                    if len(self._placed) >= 3:
                        self._placed.pop(next(iter(self._placed)))
                    self._placed[key] = rig
            if mesh.rig is not rig:
                self.mesh = mesh = replace(mesh, rig=rig)
            return mesh

    def pose_info(self) -> dict[str, Any]:
        from . import posing

        key = f"{self.model}|{self.model.stat().st_mtime_ns if self.model and self.model.exists() else 0}"
        return posing.info(self._posable(self.latest), self.config(), key)

    def pose_mesh(self) -> bytes:
        from . import posing

        mesh = self._posable(self.latest)
        if mesh is None:
            raise ValueError("Open a model first.")
        key = str(self.pose_info().get("mesh_key"))
        with self._rig_lock:
            if self._pose_mesh is None or self._pose_mesh[0] != key:
                self._pose_mesh = (key, posing.mesh_payload(mesh))
            return self._pose_mesh[1]

    def pose_texture(self, index: int) -> bytes:
        from . import posing

        if self.mesh is None:
            raise FileNotFoundError("no model")
        return posing.texture_png(self.mesh, index)

    def pose_resolve(self, name: str) -> dict[str, Any]:
        from . import posing

        return posing.resolve(self._posable(self.latest), self.config(), name)

    def pose_save(self, name: str, local: dict[str, Any]) -> dict[str, Any]:
        from . import posing

        return posing.save(self._posable(self.latest), self.config(), name, local)

    def pose_guess(self) -> dict[str, Any]:
        from . import posing

        return posing.guess(self.mesh, self.config())

    def pose_build_rig(self, markers: dict[str, Any]) -> dict[str, Any]:
        """Build the skeleton for these marker positions now (the page then stores them as the
        `rig` setting, which finds this skeleton already made)."""
        from ..pose import clean_markers

        if self.mesh is None:
            raise ValueError("Open a model first.")
        spec: dict[str, Any] = clean_markers(markers)
        self._posable({"rig": spec})
        return spec

    # -- views -----------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """One line about this studio for the home screen."""
        name = self.project or (self.model.stem if self.model else "New model")
        return {
            "title": name,
            "subtitle": self.model.name if self.model else "waiting for a model",
            "project": self.project,
            "busy": self.is_busy(),
            "dims": [int(d) for d in self.blocks.dims] if self.blocks is not None else None,
            "total": self.report.total_blocks if self.report else 0,
        }

    def is_busy(self) -> bool:
        """Working, or about to: a change that is queued counts, so the page never sees a gap."""
        return self.busy or self.pending is not None or self._open_request is not None

    def block_at(self, block: list[float]) -> dict[str, Any]:
        """The block at `block` (the 3D view's block coordinates), for the brush's picker."""
        return block_name_at(self.blocks, block)

    def light_at(self, block: list[float]) -> dict[str, float]:
        """Light direction that hits the block at `block` (the 3D view's block coordinates) head on:
        the smoothed surface direction there, as the `light` step's azimuth and elevation."""
        from ..modifiers.voxel.light import surface_normal

        bg = self.blocks
        if bg is None:
            raise ValueError("nothing is built yet")
        n = surface_normal(bg.blocks > 0, np.asarray(block, dtype=np.float64))
        azimuth = float(np.degrees(np.arctan2(n[0], n[2])))
        elevation = float(np.degrees(np.arcsin(np.clip(n[1], -1.0, 1.0))))
        return {"azimuth": round(azimuth), "elevation": round(max(-45.0, elevation))}

    def state(self, known_version: int | None = None) -> dict[str, Any]:
        """What the page polls. The heavy parts (settings, starting values, the materials list)
        are left out when the page already has this `version`."""
        out: dict[str, Any] = {
            "model": self.model.name if self.model else "",
            "model_path": str(self.model) if self.model else None,
            "project": self.project,
            "triangles": self.mesh.triangle_count if self.mesh else 0,
            "missing": self.mesh.missing_files if self.mesh else [],
            "busy": self.is_busy(),
            "message": self.message,
            "error": self.error,
            "version": self.version,
            "timings": self.timings,
            "dims": [int(d) for d in self.blocks.dims] if self.blocks is not None else None,
            "full_height": self.full_height,
            "total": self.report.total_blocks if self.report else 0,
            "types": self.report.unique_blocks if self.report else 0,
            "tone": self.tone,
            "notes": self.notes,
            "origin": [int(v) for v in self.blocks.origin] if self.blocks is not None else None,
            "warnings": self.warnings,
            "exports": self.exports,
            "previews": self.previews,
            "install_dir": str(self.install_dir()),
            "install_default": bool(self.base.export.install),
            "install_subdirs": install_subdirs(self.install_dir()),
            "out_dir": str(Path("out").resolve()),
        }
        if known_version != self.version:
            from ..stock import obtainable, stock_item

            rows = []
            for r in self.report.rows if self.report is not None else []:
                owned = obtainable(self.stock, stock_item(r.name))
                rows.append(
                    {
                        "id": r.name,
                        "name": r.name.removeprefix("minecraft:"),
                        "count": r.count,
                        "text": format_count(r.count, r.name),
                        **({"owned": int(owned)} if owned is not None else {}),
                    }
                )
            out.update(settings=self.settings, defaults=self.defaults, report=rows, stock=bool(self.stock))
        return out

    def blocks_payload(self, design: bool = False) -> dict[str, Any] | None:
        return self.payload

    def catalogue(self) -> dict[str, Any]:
        """Everything the page needs once: the atlas blocks and the palettes to choose from."""
        user = self._user_palettes()
        presets = list_presets()
        return {
            "atlas": self.atlas_catalogue(),
            "atlas_size": int(self.atlas.atlas_size),
            "palettes": [
                {"name": n, "yours": n in user, "stock": _has_stock(n, self.base)}
                for n in sorted(set(user)) + [n for n in presets if n not in user]
            ],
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
        self,
        name: str,
        formats: list[str],
        install: bool,
        out_dir: str | None = None,
        thumb: str | None = None,
        install_sub: str | None = None,
    ) -> dict[str, Any]:
        """The full run: schematic(s), previews, viewer, materials list and `project.yaml` in
        `out/NAME/`; also saved under NAME so it shows up on the home screen."""
        from ..pipeline import run, summarize

        if self.model is None:
            raise ValueError("Open a model first.")
        name = _safe_name(name or self.project or self.model.stem)
        cfg = self.config()
        cfg.input = str(self.model)
        folder = Path(out_dir) if out_dir else Path("out")
        cfg.export.outputs = [str(folder / name / f"{name}.{ext}") for ext in export_extensions(formats)]
        cfg.export.install = bool(install)
        cfg.export.install_dir = str(install_target(self.install_dir(), install_sub))
        cfg.render.views = ["all"]
        cfg.render.viewer = True
        cfg.report = True
        cfg.cache = True
        result = run(cfg, progress=False)
        run_folder = result.outputs[0].parent
        project = run_folder / "project.yaml"
        project.write_text(cfg.dump_yaml())
        self.exports.append(str(run_folder.resolve()))
        saved = self.save_project(name, thumb)  # every export also shows up in the saved projects
        return export_summary(result, run_folder, project, saved.stem, summarize(result))


def block_name_at(bg: BlockGrid | None, block: list[float]) -> dict[str, Any]:
    if bg is None:
        raise ValueError("nothing is built yet")
    p = [int(round(float(v))) for v in block[:3]]
    inside = all(0 <= p[i] < bg.blocks.shape[i] for i in range(3))
    name = bg.palette[int(bg.blocks[p[0], p[1], p[2]])] if inside else AIR
    return {"block": name, "world": [int(bg.origin[i]) + p[i] for i in range(3)]}


def install_subdirs(root: Path, depth: int = 2, limit: int = 300) -> list[str]:
    """Folders inside the Minecraft schematics folder (relative, "/"-separated, `depth` levels
    deep, hidden ones skipped), so an export can go into one of them."""
    out: list[str] = []
    if not root.is_dir():
        return out
    level = [root]
    for _ in range(depth):
        nxt = []
        for d in level:
            try:
                kids = sorted(
                    (c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".")),
                    key=lambda c: c.name.lower(),
                )
            except OSError:
                continue
            for c in kids:
                out.append(c.relative_to(root).as_posix())
                nxt.append(c)
                if len(out) >= limit:
                    return out
        level = nxt
    return out


def install_target(root: Path, sub: str | None) -> Path:
    """`root` or a folder inside it named by `sub` ("gooner", "gooner/new"). Anything that would
    leave the schematics folder (absolute paths, "..") is refused."""
    text = (sub or "").strip().replace("\\", "/").strip("/")
    if not text:
        return root
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if Path(text).is_absolute() or any(p == ".." for p in parts) or ":" in text:
        raise ValueError("pick a folder inside your schematics folder")
    bad = [p for p in parts if p != _safe_name(p)]
    if bad:
        raise ValueError(f"a folder name cannot contain these characters: {bad[0]}")
    return root.joinpath(*parts)


EXPORT_EXTENSIONS = ("litematic", "schem", "nbt", "mcfunction", "zip", "schematic", "glb", "json")


def export_extensions(formats: list[str]) -> list[str]:
    """Clean list of file extensions the studios may export (`litematic` when nothing is picked)."""
    picked = [f.lower().lstrip(".") for f in formats]
    unknown = [f for f in picked if f not in EXPORT_EXTENSIONS]
    if unknown:
        raise ValueError(f"unknown export format: {', '.join(unknown)}")
    return list(dict.fromkeys(picked)) or ["litematic"]


def export_summary(
    result: Any, run_folder: Path, project: Path, saved: str | None, text: str
) -> dict[str, Any]:
    """What an export wrote, for the page's "done" screen (absolute paths, so it can reveal them)."""
    folder = run_folder.resolve()
    renders = [str(Path(p).resolve()) for p in result.renders]
    iso = next((r for r in renders if Path(r).stem in ("iso", "design")), renders[0] if renders else None)
    return {
        "folder": str(run_folder),
        "folder_abs": str(folder),
        "outputs": [str(p) for p in result.outputs],
        "files": [
            {"path": str(Path(p).resolve()), "name": Path(p).name, "size": Path(p).stat().st_size}
            for p in result.outputs
            if Path(p).exists()
        ],  # fmt: skip
        "project": str(project),
        "saved": saved,
        "viewer": str(Path(result.viewer).resolve()) if result.viewer else None,
        "report": str(Path(result.report_path).resolve()) if result.report_path else None,
        "preview": iso,
        "previews": str(folder / "png") if renders else None,
        "installed": [str(p) for p in result.installed],
        "install_warnings": [w for w in result.warnings if w.startswith("install:")],
        "warnings": [w for w in result.warnings if not w.startswith("install:")],
        "total": result.report.total_blocks if result.report else 0,
        "summary": text,
    }


# -- dropped models ----------------------------------------------------------------------------------------
MODEL_EXTS = _archive.MODEL_EXTS
SHAPE_EXTS = _archive.SHAPE_EXTS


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


def _unzip_all(src: Path) -> list[str]:
    """Unpack every archive in an upload folder in place (each into a folder named after it,
    archives inside those too). Returns what could not be opened."""
    return _archive.unpack_archives(src)


def upload_completes(token: str, model: Path | None, missing: list[str]) -> bool:
    """True when a drop holds no 3-D model of its own and `model` is waiting for files
    (an OBJ's .mtl, textures a model names): then the drop belongs to that model, not a new one."""
    src = _upload_folder(token)
    if model is None or not missing or not src.is_dir():
        return False
    _unzip_all(src)
    return not any(p.is_file() and p.suffix.lower() in SHAPE_EXTS for p in src.rglob("*"))


def add_to_model(token: str, model: Path, missing: list[str]) -> list[str]:
    """Put the dropped files next to `model`: a file named like one the model is missing goes
    where the model looks for it (e.g. `textures/skin.png`), anything else beside the model.
    Returns what was added. Files already there are replaced, the model itself never is."""
    import shutil

    src = _upload_folder(token)
    wanted = {Path(m).name.lower(): Path(m) for m in missing}
    added: list[str] = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        if f.name.startswith(".") or f.name.lower() == model.name.lower():
            continue
        rel = wanted.get(f.name.lower(), Path(f.name))
        dest = model.parent / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        added.append(rel.as_posix())
    shutil.rmtree(src, ignore_errors=True)
    return added


def _holds_model(p: Path) -> bool:
    """Whether a dropped folder or archive has a model of its own (a folder of textures does not).
    Archives other than zips can't be looked into cheaply, so they count."""
    if p.is_dir():
        return any(
            f.is_file() and (f.suffix.lower() in SHAPE_EXTS or _archive.is_archive(f)) for f in p.rglob("*")
        )
    if _archive.archive_suffix(p) not in _archive.ZIP_SUFFIXES or p.suffix.lower() == ".zae":
        return True
    import zipfile

    try:
        with zipfile.ZipFile(p) as zf:
            names = [n.lower() for n in zf.namelist()]
    except (zipfile.BadZipFile, OSError):
        return True  # let opening it report the problem
    return any(n.endswith(SHAPE_EXTS) or _archive.is_archive(Path(n)) for n in names)


def _sort_drop(folder: Path) -> tuple[list[list[Path]], list[Path]]:
    """What sits directly in `folder`: (models, side files). A model is a folder or archive that
    holds one, or the loose model files sharing a name (`a.fbx` + `a.obj` are one model)."""
    visible = (p for p in folder.iterdir() if not p.name.startswith("."))
    entries = sorted(visible, key=lambda p: p.name.lower())
    packs = [p for p in entries if (p.is_dir() or _archive.is_archive(p)) and _holds_model(p)]
    by_stem: dict[str, list[Path]] = {}
    for p in entries:
        if p.is_file() and p not in packs and p.suffix.lower() in SHAPE_EXTS:
            by_stem.setdefault(p.stem.lower(), []).append(p)
    shapes = list(by_stem.values())
    loose = [p for group in shapes for p in group]
    side = [p for p in entries if p not in packs and p not in loose]
    return [[p] for p in packs] + shapes, side


def split_upload(token: str) -> list[tuple[str, str]]:
    """A drop of several models → one upload per model, as (token, name). Several models are:
    model files picked together, several zips or model folders, or one dropped folder of models
    (folders holding just one folder are looked through). A folder that is one model's pack (its
    source/ and textures/, or a figure with its stand and supports) stays one model. Loose side
    files (an .mtl, textures, a .gltf's .bin, a folder of textures) go with every model beside
    them; a drop of only pictures opens each picture. One model comes back as [(token, name)]."""
    import shutil

    src = _upload_folder(token)
    if not src.is_dir():
        raise FileNotFoundError("nothing was uploaded")
    groups, side = _sort_drop(src)
    if not groups:  # only pictures (and odds and ends): each picture is a pixel-art model
        groups = [[p] for p in side if p.is_file() and p.suffix.lower() in _archive.IMAGE_EXTS]
        side = []
    level = groups
    for _ in range(4):  # one dropped folder: is it a folder of models?
        if len(level) != 1 or len(level[0]) != 1 or not level[0][0].is_dir():
            break
        inner, inner_side = _sort_drop(level[0][0])
        packs = [g for g in inner if g[0].is_dir() or _archive.is_archive(g[0])]
        if len(packs) >= 2 or (packs and len(inner) > len(packs)):
            groups, side = inner, inner_side
            break
        if len(inner) != 1 or not packs:  # loose files only: the pieces of one model
            break
        level = inner
    if len(groups) <= 1:
        return [(token, groups[0][0].name if groups else "")]
    parts: list[tuple[str, str]] = []
    for i, members in enumerate(groups, 1):
        part = f"{token[:56]}-{i}"
        dest = _upload_folder(part)
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for p in members:
            shutil.move(str(p), str(dest / p.name))
        for extra in side:
            if extra.is_dir():
                shutil.copytree(extra, dest / extra.name)
            else:
                shutil.copyfile(extra, dest / extra.name)
        parts.append((part, members[0].name))
    shutil.rmtree(src, ignore_errors=True)
    return parts


def finish_upload(token: str) -> Path:
    """Unpack zips, move the upload to `models/<name>/` and return the model file to open
    (3-D formats first; an image only when nothing else was dropped)."""
    import shutil

    src = _upload_folder(token)
    if not src.is_dir():
        raise FileNotFoundError("nothing was uploaded")
    problems = _unzip_all(src)
    try:
        main = _archive.pick_model(src, problems)
    except ValueError:
        shutil.rmtree(src, ignore_errors=True)
        raise
    name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in main.stem).strip() or "model"
    dest = uploads_dir() / name
    n = 2
    while dest.exists():
        dest = uploads_dir() / f"{name}-{n}"
        n += 1
    shutil.move(str(src), str(dest))
    return dest / main.relative_to(src)


# -- running ------------------------------------------------------------------------------------------
def serve(
    model: str | Path | None,
    base: Config,
    port: int | None = None,
    open_browser: bool | None = None,
    project: str | None = None,
    fresh: bool = True,
) -> None:
    """Start the app with this model's studio open, or on the home screen when `model` is None
    (drop a model there, or pick a saved project). Ctrl-C stops it."""
    from ..app import App
    from ..app import serve as serve_app

    app = App()
    start = "/"
    if model is not None:
        start = app.path(app.new_model(model, base, project=project, fresh=fresh))
    serve_app(
        app,
        start,
        port=port,
        default_port=base.studio.port,
        open_browser=open_browser if open_browser is not None else base.studio.open_browser,
    )
