"""User-level settings: `~/.schemgen/config.yaml` (+ an optional `./schemgen.yaml`).

Load order, later wins: built-in defaults → user file → project file in the working folder →
`--config FILE` → command-line flags. Any normal config key is allowed, plus `palettes_dir`
(where saved palettes live and are looked up by name) and `studio: {port, open_browser, hollow}`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .config import Config

USER_DIR_ENV = "SCHEMGEN_HOME"
PROJECT_FILE = "schemgen.yaml"

TEMPLATE = """# schemgen user settings — every key is optional; flags on the command line still win.
# Anything you could pass as a flag can live here. Delete what you do not need.

# Where `--palette NAME` also looks and where the studio saves palettes.
palettes_dir: ~/.schemgen/palettes

export:
  # Copy every schematic into Minecraft after a run (same as --install).
  install: false
  # Litematica's folder. Leave empty for the official launcher; set it for Prism/MultiMC etc.
  install_dir:
  install_force: false
  mc_version: "1.20.1"

voxelise:
  size: 80            # blocks along the constraint axis
  algorithm: ray      # ray | bvh_ray | ncrb | bvh_ray_thickness | solid

assign:
  palette: all        # preset name or a palette file
  smoothness: 0.2

render:
  views: []           # e.g. [all] to always write previews
  viewer: true

studio:
  port: 8766
  open_browser: true
  hollow: true       # new studios start with 'hollow' ticked (reopened projects keep their own)
"""


def user_dir() -> Path:
    override = os.environ.get(USER_DIR_ENV)
    return Path(override).expanduser() if override else Path.home() / ".schemgen"


def user_config_path() -> Path:
    return user_dir() / "config.yaml"


def default_palettes_dir() -> Path:
    return user_dir() / "palettes"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: must be a mapping")
    return data


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def layered_sources(explicit: str | Path | None = None, cwd: Path | None = None) -> list[tuple[str, Path]]:
    """(label, path) of every settings file that exists, in load order."""
    cwd = cwd or Path.cwd()
    found = []
    if user_config_path().exists():
        found.append(("user", user_config_path()))
    if (cwd / PROJECT_FILE).exists():
        found.append(("project", cwd / PROJECT_FILE))
    if explicit is not None:
        found.append(("--config", Path(explicit)))
    return found


def load_layered(explicit: str | Path | None = None, cwd: Path | None = None) -> Config:
    """Config with user/project/explicit files merged (explicit path is required to exist)."""
    data: dict[str, Any] = {}
    base_dir: str | None = None
    for label, path in layered_sources(explicit, cwd):
        if label == "--config" and not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        data = merge(data, _read_yaml(path))
        if label == "--config":
            base_dir = str(path.parent)
    cfg = Config.from_dict(data)
    if base_dir is not None:
        cfg.base_dir = base_dir
    if explicit is not None:
        cfg.source = str(explicit)
    return cfg


def init_user_config(force: bool = False) -> Path:
    path = user_config_path()
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists (use --force to overwrite)")
    path.parent.mkdir(parents=True, exist_ok=True)
    default_palettes_dir().mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE)
    return path


def palette_search_dirs(cfg: Config) -> list[Path]:
    dirs = []
    if cfg.palettes_dir:
        dirs.append(Path(cfg.palettes_dir).expanduser())
    dirs.append(default_palettes_dir())
    if cfg.base_dir:
        dirs.append(Path(cfg.base_dir))
    dirs.append(Path.cwd())
    seen: set[Path] = set()
    out = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out
