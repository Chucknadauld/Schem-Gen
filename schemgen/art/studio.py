"""The art studio: the live editor for flat designs (text / pictures).

Same shape as the model studio (`schemgen.studio`): one `ArtSession`, a worker thread that
rebuilds the design after every change, and a page (`schemgen/app/static/art.*`, served by
`schemgen.app`) that polls `state()` and redraws the 3D view. Settings are the `ArtConfig`
fields plus a few colour/palette controls for colour pictures.
"""

from __future__ import annotations

import base64
import copy
import io
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..atlas import load_atlas
from ..blockgrid import BlockGrid
from ..config import ArtConfig, Config
from ..modifiers import normalise_modifier
from ..palette import list_presets, resolve_palette
from ..preview3d import face_payload
from ..report import Report, build_report, format_count
from ..studio import (
    _has_stock,
    _safe_name,
    block_name_at,
    export_extensions,
    export_summary,
    install_subdirs,
    install_target,
    projects_dir,
    save_thumb,
    touchups_from,
    with_touchups,
)
from . import build, design_name, design_view
from .canvas import BlockPick, Canvas
from .fonts import FontInfo, catalogue, preview_line, user_fonts_dir
from .place import FACINGS, normalise_facing

EXTRA_DEFAULTS: dict[str, Any] = {
    "palette": "all",
    "auto_tone": 0.0,  # picture colours: 0 = off, up to 1 = the full correction
    "quantise": 32.0,
    "dither_mode": "ordered",
    "dither_magnitude": 32.0,
    "smoothness": 0.2,
    "seed": 0,
    "touchups": {"size": 0, "cells": []},  # hand edits from the brush (block modifier `touch_up`)
}
ART_KEYS = tuple(f.name for f in ArtConfig.__dataclass_fields__.values())
PROJECT_SECTIONS = ("art", "seed", "voxel_modifiers", "assign", "block_modifiers")


def settings_from_config(cfg: Config) -> dict[str, Any]:
    s: dict[str, Any] = dict(EXTRA_DEFAULTS)
    s.update(asdict(cfg.art))
    s["facing"] = normalise_facing(cfg.art.facing)
    s["seed"] = int(cfg.seed)
    s["smoothness"] = float(cfg.assign.smoothness)
    pal = cfg.assign.palette
    s["palette"] = (
        pal
        if isinstance(pal, str)
        else str((pal or {}).get("name", "all"))
        if isinstance(pal, dict)
        else "all"
    )
    s.update(quantise=0.0, dither_mode="off", auto_tone=0.0)
    for mod in cfg.voxel_modifiers:
        try:
            name, params = normalise_modifier(mod)
        except (TypeError, ValueError):
            continue
        if name == "auto_tone":
            s["auto_tone"] = float(params.get("strength", 1.0))
        elif name == "quantise":
            s["quantise"] = float(params.get("factor", 32))
        elif name == "dither":
            s["dither_mode"] = str(params.get("mode", "ordered"))
            s["dither_magnitude"] = float(params.get("magnitude", 32))
    s["touchups"] = touchups_from(cfg)
    return s


def settings_to_config(s: dict[str, Any], base: Config) -> Config:
    cfg = copy.deepcopy(base)
    cfg.input = None
    cfg.art = ArtConfig(**{k: copy.deepcopy(s[k]) for k in ART_KEYS if k in s})
    cfg.seed = int(s.get("seed", 0))
    mods: list[Any] = []
    if float(s.get("auto_tone", 0)) > 0:
        mods.append({"auto_tone": {"strength": float(s["auto_tone"])}})
    if float(s.get("quantise", 0)) > 0:
        mods.append({"quantise": {"factor": float(s["quantise"])}})
    if s.get("dither_mode", "off") != "off" and float(s.get("dither_magnitude", 0)) > 0:
        mods.append({"dither": {"mode": s["dither_mode"], "magnitude": float(s["dither_magnitude"])}})
    cfg.voxel_modifiers = mods
    cfg.assign = replace(cfg.assign, palette=str(s.get("palette") or "all"), include=[], exclude=[],
                         smoothness=float(s.get("smoothness", 0.2)))  # fmt: skip
    cfg.block_modifiers = with_touchups(cfg.block_modifiers, s.get("touchups"))
    return cfg


def otsu_threshold(values: Any, bins: int = 256) -> float:
    """The cut (0..1) that best splits `values` into two groups (Otsu's method)."""
    hist, edges = np.histogram(np.clip(values, 0, 1), bins=bins, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m = np.cumsum(p * centres)
    total = m[-1]
    w1 = 1.0 - w0
    between = np.where((w0 > 0) & (w1 > 0), (total * w0 - m) ** 2 / np.maximum(w0 * w1, 1e-12), 0.0)
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))  # a flat top: take its middle
    return float(edges[int(round(best.mean())) + 1])


def images_dir() -> Path:
    from ..userconfig import user_dir

    return user_dir() / "images"


class ArtSession:
    def __init__(self, base: Config) -> None:
        self.base = base
        self.project: str | None = None
        self.atlas = load_atlas(base.assign.atlas)
        self.settings = settings_from_config(base)
        self.latest: dict[str, Any] = self.settings
        self.defaults: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.pending: dict[str, Any] | None = dict(self.settings)
        self._open_request: Config | None = None
        self.event = threading.Event()
        self.busy = False
        self.message = "starting"
        self.error: str | None = None
        self.version = 0
        self.blocks: BlockGrid | None = None
        self.canvas: Canvas | None = None
        self.report: Report | None = None
        self.payload: dict[str, Any] | None = None
        self.payload_design: dict[str, Any] | None = None
        self.timings: dict[str, float] = {}
        self.exports: list[str] = []
        self.warnings: list[str] = []
        self._font_cache: dict[tuple[str, str], bytes] = {}
        self._open_name: str | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.event.set()

    # -- settings ----------------------------------------------------------------------
    def update(self, patch: dict[str, Any]) -> None:
        with self.lock:
            s = dict(self.pending if self.pending is not None else self.settings)
            for k, v in patch.items():
                if k not in ART_KEYS and k not in EXTRA_DEFAULTS:
                    raise ValueError(f"unknown setting {k!r}")
                s[k] = v
            self.pending = s
            self.latest = s
        self.event.set()

    def config(self) -> Config:
        return settings_to_config(self.latest, self.base)

    # -- saved designs -------------------------------------------------------------------
    def save_project(self, name: str, thumb: str | None = None) -> Path:
        import yaml

        name = _safe_name(name)
        d = projects_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}.yaml"
        full = self.config().to_dict()
        data = {k: full[k] for k in PROJECT_SECTIONS if k in full}
        if data["art"].get("image"):
            data["art"]["image"] = str(Path(data["art"]["image"]).expanduser().resolve())
        shown = f'"{name}"' if " " in name else name
        header = f"# Schem Gen design '{name}' — reopen with: schemgen art-studio {shown}\n"
        path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        save_thumb(name, thumb)
        self.project = name
        return path

    def open_project(self, name: str) -> None:
        from ..studio import find_project
        from ..userconfig import load_layered

        path = find_project(name)
        if path is None:
            raise FileNotFoundError(f"no saved design {name!r} in {projects_dir()}")
        cfg = load_layered(path)
        with self.lock:
            self._open_request = cfg
            self.pending = None
            self._open_name = path.stem if path.parent == projects_dir() else None
        self.event.set()

    # -- pictures ------------------------------------------------------------------------
    def save_image(self, name: str, data_b64: str) -> Path:
        d = images_dir()
        d.mkdir(parents=True, exist_ok=True)
        clean = _safe_name(Path(name).name) or "picture.png"
        p = d / clean
        p.write_bytes(base64.b64decode(data_b64.split(",", 1)[-1]))
        return p

    # -- compute -------------------------------------------------------------------------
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
                self.base = req
                self.settings = settings_from_config(req)
                self.latest = self.settings
                self.project = self._open_name
                self.defaults = None
                s = dict(self.settings)
            if s is None:
                continue
            self.busy = True
            self.error = None
            self.message = "building"
            try:
                self._compute(s)
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.error = f"{type(exc).__name__}: {exc}"
                self.message = "error"
            finally:
                self.busy = False

    def _compute(self, s: dict[str, Any]) -> None:
        from ..userconfig import palette_search_dirs

        cfg = settings_to_config(s, self.base)
        t0 = time.perf_counter()
        palette = None
        if cfg.art.image and cfg.art.image_mode == "colour":
            palette = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
        bg, canvas = build(cfg, self.atlas, palette, helpers=True)
        helpers = bool(cfg.art.temp or cfg.art.floor)
        self.timings["build"] = time.perf_counter() - t0
        self.blocks, self.canvas = bg, canvas
        self.warnings = list(bg.warnings) + (palette.warnings if palette else [])
        self.report = build_report(bg, design_name(cfg))
        self.payload = face_payload(bg, self.atlas)
        if helpers:
            alone, _c = build(cfg, self.atlas, palette, helpers=False)
            self.payload_design = face_payload(alone, self.atlas)
        else:
            self.payload_design = self.payload
        self.settings = s
        if self.defaults is None:
            self.defaults = copy.deepcopy(s)
        self.version += 1
        self.message = "ok"

    # -- views -----------------------------------------------------------------------------
    def font_preview(self, name: str, text: str) -> bytes:
        """One font drawing `text`: a transparent PNG with light ink, for the font list."""
        key = (name, text)
        if key not in self._font_cache:
            font = next((f for f in catalogue(system=False) if f.name == name), None)
            if font is None:
                raise FileNotFoundError(f"no font called {name!r}")
            buf = io.BytesIO()
            preview_line(font, text or "Schem Gen", size=30).save(buf, "PNG")
            if len(self._font_cache) > 600:
                self._font_cache.clear()
            self._font_cache[key] = buf.getvalue()
        return self._font_cache[key]

    def image_bytes(self) -> tuple[bytes, str]:
        """The picture in use (for the small preview on the Picture tab)."""
        image = self.latest.get("image")
        if not image:
            raise FileNotFoundError("no picture")
        path = self.config().resolve_path(str(image)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"picture not found: {image}")
        ctype = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return path.read_bytes(), ctype

    def auto(self, group: str) -> dict[str, Any]:
        """Recommended settings for one group: {"patch", "note"} (see `StudioSession.auto`)."""
        from PIL import Image

        from ..userconfig import palette_search_dirs
        from . import picture_palette

        cfg = self.config()
        if group in ("size", "letter_shape", "letters", "shadow"):
            from . import autos

            if group == "size":
                return autos.auto_size(cfg.art)
            if group == "letter_shape":
                return autos.auto_letter_shape(cfg.art)
            if group == "letters":
                return autos.auto_letters(cfg.art, self.atlas)
            return autos.auto_shadow(cfg.art, self.atlas)
        image = cfg.art.image
        if group in ("stencil", "colours") and not image:
            return {"patch": {}, "note": "Add a picture first."}
        if group == "stencil":
            path = cfg.resolve_path(str(image)).expanduser()
            rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
            luma = (rgba[..., :3] @ np.array([0.2126, 0.7152, 0.0722]))[rgba[..., 3] > 0.5]
            cut = otsu_threshold(luma) if luma.size else 0.5
            cut = round(float(np.clip(cut, 0.02, 0.98)), 2)
            note = f"Ink cut-off {cut:.2f}: where this picture splits best into its dark and light parts."
            return {"patch": {"image_mode": "stencil", "image_threshold": cut}, "note": note}
        if group == "colours":
            path = cfg.resolve_path(str(image)).expanduser()
            rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
            cols = rgba[..., :3][rgba[..., 3] > 0.5].reshape(-1, 3)
            if len(cols) > 20000:
                cols = cols[np.random.default_rng(0).choice(len(cols), 20000, replace=False)]
            pal = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
            idx = self.atlas.index_of(list(picture_palette(cfg.art, self.atlas, pal).blocks))
            gap = 0.06
            if len(cols) and idx:
                ref = np.clip(self.atlas.colours[idx][:, :3], 0, 1)
                gap = float(np.sqrt(((cols[:, None, :] - ref[None]) ** 2).sum(axis=2)).min(axis=1).mean())
            magnitude = float(np.clip(round(gap * 255 * 1.2), 8, 32))
            patch = {"auto_tone": 1.0, "quantise": 32.0, "dither_mode": "ordered", "smoothness": 0.2}
            patch["dither_magnitude"] = magnitude
            note = (
                f"Auto tone on, dither {magnitude:.0f}: the picture's colours sit on average {gap * 255:.0f} "
                "steps from the nearest block."
            )
            return {"patch": patch, "note": note}
        raise ValueError(f"no auto settings for {group!r}")

    def block_at(self, block: list[float]) -> dict[str, Any]:
        """The block at `block` (the 3D view's block coordinates), for the brush's picker."""
        return block_name_at(self.blocks, block)

    def install_dir(self) -> Path:
        from ..pipeline import default_schematics_dir

        d = self.base.export.install_dir
        return Path(d).expanduser() if d else default_schematics_dir()

    def is_busy(self) -> bool:
        return self.busy or self.pending is not None or self._open_request is not None

    def summary(self) -> dict[str, Any]:
        """One line about this studio for the home screen."""
        text = " ".join(str(self.latest.get("text") or "").split())
        image = self.latest.get("image")
        return {
            "title": self.project or text[:40] or (Path(str(image)).stem if image else "New design"),
            "subtitle": "text" + (" + picture" if image else "") if text else "picture",
            "project": self.project,
            "busy": self.is_busy(),
            "dims": [int(x) for x in self.blocks.dims] if self.blocks is not None else None,
            "total": self.report.total_blocks if self.report else 0,
        }

    def state(self, known_version: int | None = None) -> dict[str, Any]:
        """What the page polls; settings, starting values and the materials list are left out
        when the page already has this `version`."""
        cfg = self.config()
        out: dict[str, Any] = {
            "project": self.project,
            "name": design_name(cfg),
            "busy": self.is_busy(),
            "message": self.message,
            "error": self.error,
            "warnings": self.warnings,
            "version": self.version,
            "timings": self.timings,
            "dims": [int(x) for x in self.blocks.dims] if self.blocks is not None else None,
            "info": dict(self.canvas.info) if self.canvas is not None else {},
            "total": self.report.total_blocks if self.report else 0,
            "types": self.report.unique_blocks if self.report else 0,
            "exports": self.exports,
            "install_dir": str(self.install_dir()),
            "install_default": bool(self.base.export.install),
            "install_subdirs": install_subdirs(self.install_dir()),
            "origin": [int(v) for v in self.blocks.origin] if self.blocks is not None else None,
            "out_dir": str(Path("out").resolve()),
            "design_view": design_view(cfg.art),
            "has_helpers": bool(cfg.art.temp or cfg.art.floor) and cfg.art.orientation != "flat",
        }
        if known_version != self.version:
            rows = [
                {"id": r.name, "name": r.name.removeprefix("minecraft:"), "count": r.count,
                 "text": format_count(r.count, r.name)}
                for r in (self.report.rows if self.report is not None else [])
            ]  # fmt: skip
            out.update(settings=self.settings, defaults=self.defaults, report=rows)
        return out

    def blocks_payload(self, design: bool = False) -> dict[str, Any] | None:
        """Faces for the 3D view; `design` leaves out the temp layer and floor strip."""
        return self.payload_design if design else self.payload

    def catalogue(self) -> dict[str, Any]:
        """Everything the page needs once: atlas blocks, fonts, facings, palettes."""
        user = self._user_palettes()
        return {
            "atlas": self.atlas_catalogue(),
            "atlas_size": int(self.atlas.atlas_size),
            "fonts": self.fonts(),
            "fonts_dir": str(user_fonts_dir()),
            "facings": list(FACINGS),
            "palettes": [
                {"name": n, "yours": n in user, "stock": _has_stock(n, self.base)}
                for n in sorted(set(user)) + [n for n in list_presets() if n not in user]
            ],
        }

    def fonts(self) -> list[dict[str, Any]]:
        return [{"name": f.name, "category": f.category, "source": f.source} for f in catalogue(system=False)]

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
            col, row = self.atlas.texture_tile(self.atlas.face_textures[i][2])
            c = (np.clip(self.atlas.colours[i][:3], 0, 1) * 255).astype(int)
            out.append({"name": name, "col": col, "row": row, "hex": f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"})
        return out

    def export(
        self,
        name: str,
        formats: list[str],
        install: bool,
        out_dir: str | None = None,
        thumb: str | None = None,
        install_sub: str | None = None,
    ) -> dict[str, Any]:
        from ..pipeline import summarize
        from . import run

        cfg = self.config()
        folder = Path(out_dir) if out_dir else Path("out")
        name = _safe_name(name or self.project or design_name(cfg))
        cfg.export.name = name
        cfg.export.outputs = [str(folder / name / f"{name}.{ext}") for ext in export_extensions(formats)]
        cfg.export.install = bool(install)
        cfg.export.install_dir = str(install_target(self.install_dir(), install_sub))
        cfg.render.views = ["all"]
        cfg.render.viewer = True
        cfg.report = True
        result = run(cfg, progress=False)
        run_folder = result.outputs[0].parent
        self.exports.append(str(run_folder.resolve()))
        saved = self.save_project(name, thumb)  # every export also shows up in the saved projects
        return export_summary(result, run_folder, run_folder / "project.yaml", saved.stem, summarize(result))


def serve(
    base: Config, port: int | None = None, open_browser: bool | None = None, project: str | None = None
) -> None:
    """Start the app with an art studio open for `base.art`. Ctrl-C stops it."""
    from ..app import App
    from ..app import serve as serve_app

    app = App()
    start = app.path(app.new_art(base, project=project))
    serve_app(
        app,
        start,
        port=port,
        default_port=base.studio.port,
        open_browser=open_browser if open_browser is not None else base.studio.open_browser,
    )


__all__ = ["ArtSession", "BlockPick", "FontInfo", "serve", "settings_from_config", "settings_to_config"]
