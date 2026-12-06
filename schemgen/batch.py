"""Batch: many models, one look. Each model gets the settings of a saved project (or of a new
studio with your defaults), minus what only fits the model that project was made for (its
rotation, pose and hand touch-ups), then the normal full run: schematic(s), preview, materials
list, project file, and (when asked) a copy into Minecraft. Each result is also saved as a
project, so it opens in the studio for touching up."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .config import Config
from .modifiers import normalise_modifier


def look_config(look: str | None, base: Config) -> tuple[Config, str]:
    """The settings to build with and a name for them: a saved project's (by name or path), or
    what a new studio starts with on top of `base` (your defaults: hollow when `studio.hollow`)."""
    from .studio import find_project, settings_from_config, settings_to_config
    from .userconfig import load_layered

    if look:
        path = find_project(look)
        if path is None:
            raise FileNotFoundError(f"no saved project {look!r}")
        return load_layered(path), path.stem
    s = settings_from_config(base)
    if base.studio.hollow:
        s["hollow"] = True
    return settings_to_config(s, base), "your defaults"


def _model_specific(mod: Any) -> bool:
    try:
        return normalise_modifier(mod)[0] == "touch_up"
    except (TypeError, ValueError):
        return False


def model_config(
    look: Config,
    model: Path,
    name: str,
    out_dir: Path,
    formats: list[str],
    size: int | None = None,
    install: bool | None = None,
    install_dir: Path | None = None,
) -> Config:
    """`look` turned into the run for one model."""
    cfg = copy.deepcopy(look)
    cfg.input = str(model.expanduser().resolve())
    cfg.source = None
    cfg.base_dir = None
    cfg.preprocess = []  # rotation, mirror and pose belong to the project's own model
    cfg.block_modifiers = [m for m in cfg.block_modifiers if not _model_specific(m)]
    if size:
        cfg.voxelise.size = int(size)
        cfg.voxelise.size_xyz = None
    cfg.export.name = name
    cfg.export.outputs = [str(out_dir / name / f"{name}.{ext}") for ext in formats]
    if install is not None:
        cfg.export.install = bool(install)
    if install_dir is not None:
        cfg.export.install_dir = str(install_dir)
    cfg.render.views = ["iso"]
    cfg.render.viewer = False
    cfg.report = True
    cfg.cache = True
    return cfg


def unique_names(models: list[Path], taken: set[str] | None = None) -> list[str]:
    """A name per model, never one in `taken` (saved projects, existing run folders) or used twice:
    a batch must not overwrite something you already made from the same model."""
    from .studio import _safe_name

    used = {t.lower() for t in taken or set()}
    out = []
    for m in models:
        base = _safe_name(m.stem) or "model"
        name, n = base, 1
        while name.lower() in used:
            n += 1
            name = f"{base}-{n}"
        used.add(name.lower())
        out.append(name)
    return out


def names_in_use(out_dir: Path) -> set[str]:
    """Saved project names and run folders already in `out_dir`."""
    from .studio import projects_dir

    names = {p.stem for p in projects_dir().glob("*.yaml")} if projects_dir().is_dir() else set()
    if out_dir.is_dir():
        names |= {p.name for p in out_dir.iterdir() if p.is_dir()}
    return names


def run_batch(
    models: list[Path],
    look: Config,
    out_dir: Path = Path("out"),
    formats: list[str] | None = None,
    size: int | None = None,
    install: bool | None = None,
    install_dir: Path | None = None,
    save_projects: bool = True,
    on_item: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Build every model; one dict per model (name, model, ok, error, total, shulkers, folder,
    preview, installed, warnings, seconds). A model that fails does not stop the others."""
    from .pipeline import run
    from .studio import export_extensions, project_data, projects_dir

    exts = export_extensions(formats or ["litematic"])
    names = unique_names(models, names_in_use(out_dir))
    results: list[dict[str, Any]] = []
    for i, (model, name) in enumerate(zip(models, names, strict=True)):
        item: dict[str, Any] = {"name": name, "model": str(model), "ok": False, "error": None}
        if on_item is not None:
            on_item(i, {**item, "status": "running"})
        t0 = time.perf_counter()
        try:
            cfg = model_config(look, model, name, out_dir, exts, size, install, install_dir)
            result = run(cfg, progress=False)
            folder = Path(result.outputs[0]).parent
            (folder / "project.yaml").write_text(cfg.dump_yaml())
            if save_projects:
                d = projects_dir()
                d.mkdir(parents=True, exist_ok=True)
                header = f"# Schem Gen batch project '{name}' — reopen with: schemgen studio {name}\n"
                data = project_data(cfg, model)
                (d / f"{name}.yaml").write_text(
                    header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
                )
            total = result.report.total_blocks if result.report else 0
            preview = next((str(Path(p).resolve()) for p in result.renders if Path(p).stem == "iso"), None)
            item.update(
                ok=True,
                total=int(total),
                shulkers=round(total / 1728, 1),
                folder=str(folder.resolve()),
                preview=preview,
                installed=[str(p) for p in result.installed],
                warnings=list(result.warnings),
            )
        except Exception as exc:  # noqa: BLE001 — reported per model, the batch goes on
            item["error"] = f"{type(exc).__name__}: {exc}"
        item["seconds"] = round(time.perf_counter() - t0, 1)
        results.append(item)
        if on_item is not None:
            on_item(i, {**item, "status": "done" if item["ok"] else "failed"})
    return results
