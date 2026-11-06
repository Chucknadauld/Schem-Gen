"""`schemgen art-studio` — the live editor for flat designs (text / pictures).

Same shape as the model studio (`schemgen.studio`): one `ArtSession`, a worker thread that
rebuilds the design after every change, a page that polls `/api/state` and redraws the 3D view.
Settings are the `ArtConfig` fields plus a few colour/palette controls for colour pictures.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import threading
import time
import webbrowser
from dataclasses import asdict, replace
from http.server import ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..atlas import load_atlas
from ..blockgrid import BlockGrid
from ..config import ArtConfig, Config
from ..modifiers import normalise_modifier
from ..palette import list_presets, resolve_palette
from ..preview3d import face_payload
from ..report import Report, build_report, format_count
from ..studio import StudioHandler, _bind, _safe_name, list_projects, projects_dir
from . import build, design_name, design_view
from .canvas import BlockPick, Canvas
from .fonts import FontInfo, catalogue, preview_sheet, user_fonts_dir
from .place import FACINGS, normalise_facing

EXTRA_DEFAULTS: dict[str, Any] = {
    "palette": "all",
    "quantise": 32.0,
    "dither_mode": "ordered",
    "dither_magnitude": 32.0,
    "smoothness": 0.2,
    "seed": 0,
}
ART_KEYS = tuple(f.name for f in ArtConfig.__dataclass_fields__.values())
PROJECT_SECTIONS = ("art", "seed", "voxel_modifiers", "assign")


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
    s.update(quantise=0.0, dither_mode="off")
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
    return s


def settings_to_config(s: dict[str, Any], base: Config) -> Config:
    cfg = copy.deepcopy(base)
    cfg.input = None
    cfg.art = ArtConfig(**{k: copy.deepcopy(s[k]) for k in ART_KEYS if k in s})
    cfg.seed = int(s.get("seed", 0))
    mods: list[Any] = []
    if float(s.get("quantise", 0)) > 0:
        mods.append({"quantise": {"factor": float(s["quantise"])}})
    if s.get("dither_mode", "off") != "off" and float(s.get("dither_magnitude", 0)) > 0:
        mods.append({"dither": {"mode": s["dither_mode"], "magnitude": float(s["dither_magnitude"])}})
    cfg.voxel_modifiers = mods
    cfg.assign = replace(cfg.assign, palette=str(s.get("palette") or "all"), include=[], exclude=[],
                         smoothness=float(s.get("smoothness", 0.2)))  # fmt: skip
    return cfg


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
        self._sheet_cache: tuple[str, bytes] | None = None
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
    def save_project(self, name: str) -> Path:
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
                self.project = getattr(self, "_open_name", None)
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
    def fonts(self) -> list[dict[str, Any]]:
        return [{"name": f.name, "category": f.category, "source": f.source} for f in catalogue(system=False)]

    def font_sheet(self, text: str) -> bytes:
        fonts = catalogue(system=False)
        if self._sheet_cache and self._sheet_cache[0] == text:
            return self._sheet_cache[1]
        img = preview_sheet(fonts, text or "Chuck0mode", size=30, columns=1)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        self._sheet_cache = (text, buf.getvalue())
        return self._sheet_cache[1]

    def state(self) -> dict[str, Any]:
        rows = []
        if self.report is not None:
            rows = [
                {"id": r.name, "name": r.name.removeprefix("minecraft:"), "count": r.count,
                 "text": format_count(r.count, r.name)}
                for r in self.report.rows[:40]
            ]  # fmt: skip
        from ..pipeline import default_schematics_dir

        d = self.base.export.install_dir
        info = dict(self.canvas.info) if self.canvas is not None else {}
        return {
            "project": self.project,
            "saved": list_projects(kind="art"),
            "settings": self.settings,
            "defaults": self.defaults,
            "busy": self.busy,
            "message": self.message,
            "error": self.error,
            "warnings": self.warnings,
            "version": self.version,
            "timings": self.timings,
            "dims": [int(x) for x in self.blocks.dims] if self.blocks is not None else None,
            "info": info,
            "total": self.report.total_blocks if self.report else 0,
            "types": self.report.unique_blocks if self.report else 0,
            "report": rows,
            "fonts": self.fonts(),
            "fonts_dir": str(user_fonts_dir()),
            "facings": list(FACINGS),
            "presets": list_presets() + self._user_palettes(),
            "atlas": self.atlas_catalogue(),
            "yaml": self.config().dump_yaml(),
            "exports": self.exports,
            "install_dir": str(Path(d).expanduser() if d else default_schematics_dir()),
            "design_view": design_view(self.config().art),
            "name": design_name(self.config()),
        }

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
        self, name: str, formats: list[str], install: bool, out_dir: str | None = None
    ) -> dict[str, Any]:
        from ..pipeline import summarize
        from . import run

        cfg = self.config()
        folder = Path(out_dir) if out_dir else Path("out")
        name = _safe_name(name or design_name(cfg))
        cfg.export.name = name
        cfg.export.outputs = [
            str(folder / name / f"{name}.{fmt.lstrip('.')}") for fmt in (formats or ["litematic"])
        ]
        cfg.export.install = bool(install)
        cfg.render.views = ["all"]
        cfg.render.viewer = True
        cfg.report = True
        result = run(cfg, progress=False)
        run_folder = result.outputs[0].parent
        self.exports.append(str(run_folder))
        return {
            "folder": str(run_folder),
            "outputs": [str(p) for p in result.outputs],
            "project": str(run_folder / "project.yaml"),
            "installed": [str(p) for p in result.installed],
            "install_warnings": [w for w in result.warnings if w.startswith("install:")],
            "summary": summarize(result),
        }


def _page_html() -> str:
    from ..preview3d import MESH_JS
    from ..threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

    page = resources.files("schemgen.art").joinpath("page.html").read_text(encoding="utf-8")
    page = page.replace(IMPORTMAP_MARKER, importmap_tag()).replace("<!--THREE_WATCHDOG-->", watchdog("msg"))
    return page.replace("/*MESH_JS*/", MESH_JS)


class ArtHandler(StudioHandler):
    session: ArtSession  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        s = self.session
        q = parse_qs(url.query)
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, _page_html().encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(s.state())
            elif url.path == "/api/blocks":
                p = s.payload_design if q.get("design", ["0"])[0] == "1" else s.payload
                self._json(p or {"count": 0, "dims": [0, 0, 0], "atlasSize": 1})
            elif url.path == "/api/sheet.png":
                if s.atlas.sheet_path is None:
                    self._send(404, b"no sheet", "text/plain")
                else:
                    self._send(200, s.atlas.sheet_path.read_bytes(), "image/png")
            elif url.path == "/api/fonts.png":
                self._send(200, s.font_sheet(q.get("text", [""])[0][:40]), "image/png")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        s = self.session
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if url.path == "/api/settings":
                s.update(body)
                self._json({"ok": True})
            elif url.path == "/api/project/save":
                p = s.save_project(str(body.get("name") or ""))
                self._json({"ok": True, "path": str(p), "name": p.stem})
            elif url.path == "/api/project/open":
                s.open_project(str(body.get("name") or ""))
                self._json({"ok": True})
            elif url.path == "/api/image":
                p = s.save_image(str(body.get("name") or "picture.png"), str(body.get("data") or ""))
                s.update({"image": str(p)})
                self._json({"ok": True, "path": str(p)})
            elif url.path == "/api/export":
                self._json(s.export(str(body.get("name") or ""), list(body.get("formats") or ["litematic"]),
                                    bool(body.get("install")), body.get("out_dir")))  # fmt: skip
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)


def make_server(session: ArtSession, port: int = 8767, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    handler = type("BoundArtHandler", (ArtHandler,), {"session": session})
    return ThreadingHTTPServer((host, port), handler)


def serve(
    base: Config, port: int | None = None, open_browser: bool | None = None, project: str | None = None
) -> None:
    session = ArtSession(base)
    session.project = project
    server = _bind(session, port, base.studio.port + 1, factory=make_server)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"schemgen art-studio: {url}  (Ctrl-C to stop)")
    if open_browser if open_browser is not None else base.studio.open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["ArtSession", "BlockPick", "FontInfo", "serve", "settings_from_config", "settings_to_config"]
