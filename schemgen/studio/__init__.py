"""`schemgen studio MODEL` — live tweaking in the browser.

A tiny stdlib HTTP server keeps one `StudioSession`: the mesh is loaded once, voxel grids are
cached per (preprocess, voxelise) settings, and every change re-runs the cheap stages (colour
modifiers → block assignment → report) in a worker thread. The page polls `/api/state`, fetches
`/api/blocks` when the version changes, and rebuilds an instanced-cube view. `/api/export` runs
the normal pipeline with the current settings and writes `project.yaml` into the run folder.
"""

from __future__ import annotations

import base64
import copy
import json
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..atlas import Atlas, load_atlas
from ..blockgrid import BlockGrid
from ..config import Config
from ..constants import namespace_block
from ..importers import load_mesh
from ..mesh import Mesh
from ..palette import Palette, list_presets, resolve_palette
from ..report import Report, build_report, format_count
from ..voxelgrid import VoxelGrid

DEFAULT_SETTINGS: dict[str, Any] = {
    "rotate": [0.0, 0.0, 0.0],
    "swap_yz": False,
    "mirror": "",
    "size": 80,
    "axis": "y",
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
    "colour_space": "rgb",
    "palette": {"name": "all", "blocks": [], "bias": {}},
}
VOXELISE_KEYS = ("rotate", "swap_yz", "mirror", "size", "axis", "algorithm", "fill_interior", "multisample")


def settings_from_config(cfg: Config) -> dict[str, Any]:
    s = copy.deepcopy(DEFAULT_SETTINGS)
    v, a = cfg.voxelise, cfg.assign
    s.update(
        size=int(v.size), axis=v.constraint_axis, algorithm=v.algorithm, fill_interior=v.fill_interior,
        multisample=v.multisample, smoothness=a.smoothness, contextual=a.contextual_averaging,
        fallable=a.fallable, lighting=a.lighting, light_threshold=a.light_threshold,
        colour_space=a.colour_space,
    )  # fmt: skip
    for op in cfg.preprocess:
        if isinstance(op, dict) and "rotate" in op:
            s["rotate"] = [float(x) for x in op["rotate"]]
        elif op == "swap_yz" or (isinstance(op, dict) and op.get("swap_yz")):
            s["swap_yz"] = True
        elif isinstance(op, dict) and "mirror" in op:
            s["mirror"] = str(op["mirror"])
    for mod in cfg.voxel_modifiers:
        if isinstance(mod, dict) and "quantise" in mod:
            s["quantise"] = float(mod["quantise"].get("factor", 32))
        if isinstance(mod, dict) and "dither" in mod:
            s["dither_mode"] = mod["dither"].get("mode", "ordered")
            s["dither_magnitude"] = float(mod["dither"].get("magnitude", 32))
    if isinstance(a.palette, str):
        s["palette"] = {"name": a.palette, "blocks": [], "bias": dict(a.bias or {})}
    return s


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
    pal = s.get("palette") or {}
    if pal.get("blocks"):
        palette_spec: Any = {
            "name": pal.get("name") or "studio",
            "include": list(pal["blocks"]),
            "bias": pal.get("bias") or {},
        }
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


def blocks_payload(bg: BlockGrid, atlas: Atlas) -> dict[str, Any]:
    """Exposed blocks as base64 arrays for the page (positions int32 xyz, palette index uint16)."""
    from ..render import face_colour_table

    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if len(local):
        occ = np.zeros(tuple(int(d) + 2 for d in bg.dims), dtype=bool)
        occ[1:-1, 1:-1, 1:-1] = bg.blocks != 0
        keep = np.zeros(len(local), dtype=bool)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nb = local + 1 + np.asarray(d)
            keep |= ~occ[nb[:, 0], nb[:, 1], nb[:, 2]]
        local = local[keep]
    idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]].astype(np.uint16)
    table = face_colour_table(bg, atlas)
    colours = (np.clip(table.mean(axis=1), 0, 1) * 255 + 0.5).astype(np.uint8)  # per palette entry
    return {
        "count": int(len(local)),
        "total": bg.count,
        "dims": [int(d) for d in bg.dims],
        "pos": base64.b64encode(local.astype("<i4").tobytes()).decode(),
        "idx": base64.b64encode(idx.astype("<u2").tobytes()).decode(),
        "palette": bg.palette,
        "colours": base64.b64encode(np.ascontiguousarray(colours).tobytes()).decode(),
    }


class StudioSession:
    def __init__(self, model: str | Path, base: Config) -> None:
        from ..pipeline import is_vox_input

        self.model = Path(model)
        self.base = base
        self.atlas = load_atlas(base.assign.atlas)
        self.mesh: Mesh | None = None
        self.vox_grid: VoxelGrid | None = None
        probe = copy.deepcopy(base)
        probe.input = str(self.model)
        if is_vox_input(probe):
            from ..importers.vox import load_vox

            self.vox_grid = load_vox(self.model)
        else:
            self.mesh = load_mesh(self.model, base.materials or None, base.image_axis)
        self.settings = settings_from_config(base)
        self.settings["palette"]["bias"] = {k: float(v) for k, v in (base.assign.bias or {}).items()}
        self._voxel_cache: dict[str, VoxelGrid] = {}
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
        # the settings the session started with (config + flags, palette resolved): the page's
        # reset buttons return to these
        self.defaults: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.event.set()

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
        self.event.set()

    def config(self) -> Config:
        return settings_to_config(self.settings, self.base)

    # -- compute ------------------------------------------------------------------------
    def _worker(self) -> None:
        while True:
            self.event.wait()
            self.event.clear()
            with self.lock:
                s = self.pending
                self.pending = None
            if s is None:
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
        from ..pipeline import stage_assign, stage_voxel_modifiers
        from ..userconfig import palette_search_dirs

        cfg = settings_to_config(s, self.base)
        grid = self._voxels_for(cfg)
        self.message = "matching"
        t0 = time.perf_counter()
        grid = stage_voxel_modifiers(grid, cfg)
        palette = resolve_palette(cfg.assign.palette, self.atlas, search_dirs=palette_search_dirs(cfg))
        bg = stage_assign(grid, cfg, self.atlas, palette)
        self.timings["match"] = time.perf_counter() - t0
        self.blocks = bg
        self.report = build_report(bg, self.model.stem)
        self.payload = blocks_payload(bg, self.atlas)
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
                    "name": r.name.removeprefix("minecraft:"),
                    "count": r.count,
                    "text": format_count(r.count, r.name),
                }
                for r in self.report.rows[:40]
            ]
        return {
            "model": self.model.name,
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
        pal = Palette(name, clean, bias={namespace_block(k): float(v) for k, v in bias.items() if v})
        directory = (
            Path(self.base.palettes_dir).expanduser() if self.base.palettes_dir else default_palettes_dir()
        )
        return pal.save(directory)

    def export(
        self, name: str, formats: list[str], install: bool, out_dir: str | None = None
    ) -> dict[str, Any]:
        from ..pipeline import run, summarize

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
        return {
            "folder": str(run_folder),
            "outputs": [str(p) for p in result.outputs],
            "project": str(project),
            "installed": [str(p) for p in result.installed],
            "install_warnings": [w for w in result.warnings if w.startswith("install:")],
            "summary": summarize(result),
        }


# -- HTTP ---------------------------------------------------------------------------------------------------
def _page_html() -> str:
    from ..threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

    page = resources.files("schemgen.studio").joinpath("page.html").read_text(encoding="utf-8")
    return page.replace(IMPORTMAP_MARKER, importmap_tag()).replace("<!--THREE_WATCHDOG-->", watchdog("msg"))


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
                self._json(
                    s.payload
                    or {
                        "count": 0,
                        "total": 0,
                        "dims": [0, 0, 0],
                        "pos": "",
                        "idx": "",
                        "palette": [],
                        "colours": "",
                    }
                )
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
        url = urlparse(self.path)
        s = self.session
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        try:
            if url.path == "/api/settings":
                s.update(body)
                self._json({"ok": True})
            elif url.path == "/api/palette/save":
                p = s.save_palette(
                    str(body["name"]), list(body.get("blocks") or []), dict(body.get("bias") or {})
                )
                self._json({"ok": True, "path": str(p)})
            elif url.path == "/api/export":
                self._json(
                    s.export(
                        str(body.get("name") or s.model.stem),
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


def serve(model: str | Path, base: Config, port: int | None = None, open_browser: bool | None = None) -> None:
    session = StudioSession(model, base)
    port = port if port is not None else base.studio.port
    server = make_server(session, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"schemgen studio: {url}  (Ctrl-C to stop)")
    if open_browser if open_browser is not None else base.studio.open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
