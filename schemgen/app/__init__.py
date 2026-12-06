"""The Schem Gen app: one local web server for everything interactive.

    /                home screen: drop a model, start a text design, saved projects, open studios
    /m/<id>/         a model studio (`schemgen.studio.StudioSession`), its API under /m/<id>/api/…
    /a/<id>/         an art studio (`schemgen.art.studio.ArtSession`), its API under /a/<id>/api/…
    /static/…        the page code in `schemgen/app/static/` and the bundled three.js

`App` is the registry of open studios; `AppHandler` routes requests to them; `serve()` runs it.
Pages are plain HTML + ES modules (no build step) and make no network request beyond this server.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .. import __version__
from ..config import Config

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".json": "application/json",
}
PAGES = {"home": "home.html", "model": "studio.html", "art": "art.html"}
SAMPLES = (
    ("mannequin.glb", "Mannequin", "A figure with a skeleton: try the Pose tab"),
    ("skull.obj", "Skull", "A textured model"),
)
PREFIX = {"model": "m", "art": "a"}


class Gone(LookupError):
    """A studio that is not open (any more)."""


def reveal_in_file_manager(path: Path) -> None:
    """Show `path` in Finder / Explorer / the desktop's file manager."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)] if path.is_file() else ["open", str(path)])
    elif sys.platform.startswith("win"):
        subprocess.Popen(["explorer", f"/select,{path}"] if path.is_file() else ["explorer", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path if path.is_dir() else path.parent)])


def open_with_default_app(path: Path) -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif sys.platform.startswith("win"):
        import os

        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(path)])


@dataclass
class OpenStudio:
    id: str
    kind: str  # model | art
    session: Any
    opened: float = field(default_factory=time.time)


class App:
    """The open studios behind one server. `load_config` gives the settings a new studio starts
    with (user config + ./schemgen.yaml); `reveal` / `launch` are swappable for tests."""

    def __init__(
        self,
        load_config: Callable[[], Config] | None = None,
        reveal: Callable[[Path], None] = reveal_in_file_manager,
        launch: Callable[[Path], None] = open_with_default_app,
    ) -> None:
        from ..userconfig import load_layered

        self.load_config: Callable[[], Config] = load_config or load_layered
        self.reveal = reveal
        self.launch = launch
        self.open: dict[str, OpenStudio] = {}
        self._lock = threading.Lock()
        self._next = 1
        self.quit: Callable[[], None] | None = None  # set by `serve`: stops the server (the page's Quit)
        self.batch: dict[str, Any] = {"job": 0, "running": False, "look": "", "items": [], "error": None}

    # -- batch: many models, one look ---------------------------------------------------------------
    def start_batch(self, models: list[tuple[str, Path]], look: str, size: int | None, formats: list[str],
                    install: bool, install_sub: str) -> int:  # fmt: skip
        """Build `models` ([(name, file)]) like the saved project `look` ("" = your defaults) in a
        background thread; progress is in `self.batch`."""
        from ..batch import look_config, run_batch
        from ..pipeline import default_schematics_dir
        from ..studio import install_target

        if self.batch["running"]:
            raise ValueError("a batch is already running")
        if not models:
            raise ValueError("pick some models first")
        base = self.load_config()
        cfg, look_name = look_config(look or None, base)
        root = (
            Path(base.export.install_dir).expanduser()
            if base.export.install_dir
            else default_schematics_dir()
        )
        target = install_target(root, install_sub)
        job = int(self.batch["job"]) + 1
        items = [{"name": n, "status": "waiting"} for n, _ in models]
        self.batch = {"job": job, "running": True, "look": look_name, "items": items, "error": None}

        def on_item(i: int, item: dict[str, Any]) -> None:
            items[i] = item
            self.batch = {**self.batch, "items": list(items)}

        def run() -> None:
            try:
                run_batch(
                    [m for _, m in models], cfg, Path("out"), formats, size, install, target, on_item=on_item
                )
            except Exception as exc:  # noqa: BLE001 — shown on the page
                self.batch = {**self.batch, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                self.batch = {**self.batch, "running": False}

        threading.Thread(target=run, daemon=True).start()
        return job

    # -- studios ---------------------------------------------------------------------------------
    def add(self, kind: str, session: Any) -> str:
        """Register a running session (`model` or `art`) and return its id."""
        with self._lock:
            sid = str(self._next)
            self._next += 1
            self.open[sid] = OpenStudio(sid, kind, session)
        return sid

    def path(self, sid: str) -> str:
        return f"/{PREFIX[self.open[sid].kind]}/{sid}/"

    def get(self, prefix: str, sid: str) -> OpenStudio:
        o = self.open.get(sid)
        if o is None or PREFIX[o.kind] != prefix:
            raise Gone("This studio is not open any more.")
        return o

    def new_model(
        self,
        model: str | Path | None,
        cfg: Config | None = None,
        project: str | None = None,
        fresh: bool = True,
    ) -> str:
        from ..studio import StudioSession

        session = StudioSession(model, cfg or self.load_config(), fresh=fresh)
        session.project = project
        return self.add("model", session)

    def new_art(self, cfg: Config | None = None, project: str | None = None) -> str:
        from ..art.studio import ArtSession

        cfg = cfg or self.load_config()
        if not cfg.art.text.strip() and not cfg.art.image:
            cfg.art.text = "Schem Gen"
        session = ArtSession(cfg)
        session.project = project
        return self.add("art", session)

    def open_project(self, name_or_path: str) -> str:
        """Open a saved project (or a project file) in a studio; one that is open already is reused."""
        from ..studio import find_project, project_kind, project_model, projects_dir
        from ..userconfig import load_layered

        path = find_project(name_or_path)
        if path is None:
            raise FileNotFoundError(f"There is no saved project called {name_or_path!r}.")
        saved = path.stem if path.parent == projects_dir() else None
        if saved is not None:
            for o in self.open.values():
                if o.session.project == saved:
                    return o.id
        cfg = load_layered(path)
        if project_kind(path) == "art":
            return self.new_art(cfg, project=saved)
        return self.new_model(project_model(cfg, path), cfg, project=saved, fresh=False)

    def close(self, sid: str) -> None:
        with self._lock:
            self.open.pop(sid, None)

    # -- samples ---------------------------------------------------------------------------------
    def samples(self) -> list[dict[str, str]]:
        """The models that ship next to the code (a download of the repository has them; a bare
        `pip install` does not)."""
        folder = Path(str(resources.files("schemgen"))).parent / "samples"
        return [
            {"name": name, "label": label, "about": about}
            for name, label, about in SAMPLES
            if (folder / name).is_file()
        ]

    def open_sample(self, name: str) -> str:
        if name not in [s["name"] for s in self.samples()]:
            raise FileNotFoundError("That sample is not here.")
        return self.new_model(Path(str(resources.files("schemgen"))).parent / "samples" / name)

    # -- home ------------------------------------------------------------------------------------
    def home(self) -> dict[str, Any]:
        from ..pipeline import default_schematics_dir
        from ..studio import install_subdirs, list_projects, projects_dir
        from ..userconfig import user_config_path

        cfg = self.load_config()
        open_by_project = {o.session.project: o.id for o in self.open.values() if o.session.project}
        projects = list_projects(None)
        for p in projects:
            sid = open_by_project.get(p["name"])
            p["open"] = self.path(sid) if sid else None
        install = cfg.export.install_dir
        return {
            "version": __version__,
            "studios": [
                {"id": o.id, "kind": o.kind, "url": self.path(o.id), **o.session.summary()}
                for o in sorted(self.open.values(), key=lambda o: -o.opened)
            ],
            "projects": projects,
            "projects_dir": str(projects_dir()),
            "config_path": str(user_config_path()),
            "has_config": user_config_path().exists(),
            "install_dir": str(Path(install).expanduser() if install else default_schematics_dir()),
            "install_default": bool(cfg.export.install),
            "install_subdirs": install_subdirs(
                Path(install).expanduser() if install else default_schematics_dir()
            ),
            "out_dir": str(Path("out").resolve()),
            "samples": self.samples(),
            "can_quit": self.quit is not None,
        }


# -- static files -------------------------------------------------------------------------------------
def _static_bytes(parts: list[str]) -> bytes:
    """A file under app/static (or schemgen/vendor for /static/vendor/…); no way out of either."""
    if not parts or any(p in ("", ".", "..") or "\\" in p for p in parts):
        raise FileNotFoundError("/".join(parts))
    if parts[0] == "vendor":
        root = resources.files("schemgen").joinpath("vendor")
        parts = parts[1:]
    else:
        root = resources.files("schemgen.app").joinpath("static")
    node = root.joinpath(*parts) if parts else root
    if not node.is_file():
        raise FileNotFoundError("/".join(parts))
    return node.read_bytes()


def page_html(kind: str) -> str:
    """One of the app's pages with the three.js import map pointed at this server."""
    from ..threejs import IMPORTMAP_MARKER, importmap_static

    html = _static_bytes([PAGES[kind]]).decode("utf-8")
    return html.replace(IMPORTMAP_MARKER, importmap_static())


def _message(exc: BaseException) -> str:
    """What the page shows for an error: plain words for the expected kinds, the type for the rest."""
    if isinstance(exc, ValueError | FileNotFoundError | FileExistsError | Gone | NotImplementedError):
        return str(exc) or type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


class AppHandler(BaseHTTPRequestHandler):
    app: App  # set by make_server
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    # -- replies ---------------------------------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str = "application/json", cache: bool = False) -> None:
        etag = '"' + hashlib.sha1(body).hexdigest()[:16] + '"' if cache else None
        if etag and self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache" if cache else "no-store")
        if etag:
            self.send_header("ETag", etag)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode())

    def _fail(self, exc: BaseException) -> None:
        status = 404 if isinstance(exc, Gone | FileNotFoundError) else 400
        self._json({"error": _message(exc)}, status)

    def _redirect(self, to: str) -> None:
        self.send_response(302)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _route(self) -> tuple[list[str], dict[str, str], bool]:
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        return parts, query, url.path.endswith("/")

    # -- GET -------------------------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        parts, q, slash = self._route()
        try:
            if not parts:
                self._send(200, page_html("home").encode(), CONTENT_TYPES[".html"])
            elif parts[0] == "static":
                ctype = CONTENT_TYPES.get(Path(parts[-1]).suffix.lower(), "application/octet-stream")
                self._send(200, _static_bytes(parts[1:]), ctype, cache=True)
            elif parts[0] == "api":
                self._app_get(parts[1:], q)
            elif parts[0] in ("m", "a") and len(parts) == 2:
                if not slash:
                    return self._redirect(f"/{parts[0]}/{parts[1]}/")
                try:
                    o = self.app.get(parts[0], parts[1])
                except Gone:
                    return self._redirect("/?closed=1")
                self._send(200, page_html(o.kind).encode(), CONTENT_TYPES[".html"])
            elif parts[0] in ("m", "a") and len(parts) >= 4 and parts[2] == "api":
                self._studio_get(self.app.get(parts[0], parts[1]), parts[3:], q)
            elif parts[0] == "favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001 — every failure becomes a message on the page
            self._fail(exc)

    def _app_get(self, parts: list[str], q: dict[str, str]) -> None:
        from ..studio import project_picture

        if parts == ["home"]:
            self._json(self.app.home())
        elif parts == ["batch"]:
            self._json(self.app.batch)
        elif len(parts) == 3 and parts[:2] == ["batch", "thumb"]:
            items = self.app.batch["items"]
            i = int(parts[2].removesuffix(".png"))
            pic = items[i].get("preview") if 0 <= i < len(items) else None
            if not pic or not Path(pic).is_file():
                raise FileNotFoundError("no preview yet")
            self._send(200, Path(pic).read_bytes(), "image/png")
        elif parts == ["thumb"]:
            p = project_picture(q.get("name", ""))
            if p is None:
                raise FileNotFoundError("no picture for this project")
            self._send(200, p.read_bytes(), CONTENT_TYPES[p.suffix.lower()], cache=True)
        else:
            self._json({"error": "not found"}, 404)

    def _studio_get(self, o: OpenStudio, parts: list[str], q: dict[str, str]) -> None:
        s = o.session
        route = "/".join(parts)
        if route == "state":
            known = int(q["v"]) if q.get("v", "").lstrip("-").isdigit() else None
            self._json({"id": o.id, "kind": o.kind, **s.state(known)})
        elif route == "blocks":
            payload = s.blocks_payload(design=q.get("design") == "1")
            self._json(payload or {"count": 0, "dims": [0, 0, 0], "atlasSize": 1})
        elif route.startswith("preview/") and route.endswith(".png") and o.kind == "model":
            self._send(200, s.preview_png(route[len("preview/") : -len(".png")]), "image/png")
        elif route == "sheet.png":
            if s.atlas.sheet_path is None:
                raise FileNotFoundError("this atlas has no texture sheet")
            self._send(200, s.atlas.sheet_path.read_bytes(), "image/png", cache=True)
        elif route == "catalogue":
            self._json(s.catalogue())
        elif route == "yaml":
            self._send(200, s.config().dump_yaml().encode(), "text/plain; charset=utf-8")
        elif route == "palette/load" and o.kind == "model":
            self._json(s.load_palette(q.get("name", "")))
        elif route == "pose/info" and o.kind == "model":
            self._json(s.pose_info())
        elif route == "pose/mesh" and o.kind == "model":
            self._send(200, s.pose_mesh(), "application/octet-stream")
        elif route == "pose/texture" and o.kind == "model":
            self._send(200, s.pose_texture(int(q.get("i", "0"))), "image/png")
        elif route == "pose/library" and o.kind == "model":
            from ..studio.posing import library

            self._json(library())
        elif route == "font.png" and o.kind == "art":
            self._send(
                200, s.font_preview(q.get("name", ""), q.get("text", "")[:40]), "image/png", cache=True
            )
        elif route == "image" and o.kind == "art":
            data, ctype = s.image_bytes()
            self._send(200, data, ctype)
        else:
            self._json({"error": "not found"}, 404)

    # -- POST ------------------------------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        from ..studio import store_upload

        parts, q, _slash = self._route()
        length = int(self.headers.get("Content-Length") or 0)
        route = "/".join(parts[3:] if parts[:1] != ["api"] else parts[1:])
        if route == "upload":  # raw bytes of one dropped file, streamed to disk
            try:
                store_upload(q["token"], q["name"], self.rfile, length)
                self._json({"ok": True})
            except Exception as exc:  # noqa: BLE001
                self.close_connection = True  # the body may be unread
                self._fail(exc)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            if parts[:1] == ["api"]:
                self._app_post(route, body)
            elif len(parts) >= 4 and parts[0] in ("m", "a") and parts[2] == "api":
                self._studio_post(self.app.get(parts[0], parts[1]), route, body)
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _app_post(self, route: str, body: dict[str, Any]) -> None:
        from ..studio import delete_project, duplicate_project, finish_upload, rename_project, split_upload

        app = self.app
        if route == "new":
            sid = app.new_art() if body.get("kind") == "art" else app.new_model(None)
            self._json({"ok": True, "url": app.path(sid)})
        elif route == "upload/split":  # several models dropped at once: one upload (and tab) each
            parts = split_upload(str(body.get("token") or ""))
            self._json({"ok": True, "parts": [{"token": t, "name": n} for t, n in parts]})
        elif route == "batch/start":  # models uploaded as split parts, built with one look
            models = [
                (str(p.get("name") or ""), finish_upload(str(p.get("token") or "")))
                for p in body.get("parts") or []
            ]
            size = int(body["size"]) if body.get("size") else None
            formats = [str(f) for f in body.get("formats") or ["litematic"]]
            look, sub = str(body.get("look") or ""), str(body.get("install_sub") or "")
            job = app.start_batch(models, look, size, formats, bool(body.get("install")), sub)
            self._json({"ok": True, "job": job})
        elif route == "upload/done":  # a model dropped on the home screen opens in its own studio
            model = finish_upload(str(body.get("token") or ""))
            self._json({"ok": True, "url": app.path(app.new_model(model)), "model": str(model)})
        elif route == "project/open":
            self._json({"ok": True, "url": app.path(app.open_project(str(body.get("name") or "")))})
        elif route == "project/delete":
            name = str(body.get("name") or "")
            delete_project(name)
            for o in list(app.open.values()):
                if o.session.project == name:
                    o.session.project = None
            self._json({"ok": True})
        elif route == "project/rename":
            old, new = str(body.get("name") or ""), str(body.get("to") or "")
            path = rename_project(old, new)
            for o in list(app.open.values()):
                if o.session.project == old:
                    o.session.project = path.stem
            self._json({"ok": True, "name": path.stem})
        elif route == "project/duplicate":
            self._json({"ok": True, "name": duplicate_project(str(body.get("name") or "")).stem})
        elif route == "studio/close":
            app.close(str(body.get("id") or ""))
            self._json({"ok": True})
        elif route == "sample":
            self._json({"ok": True, "url": app.path(app.open_sample(str(body.get("name") or "")))})
        elif route == "quit":
            if app.quit is None:
                raise ValueError("This copy of Schem Gen cannot be closed from the page.")
            self._json({"ok": True})
            threading.Timer(0.3, app.quit).start()  # after this reply has gone out
        elif route == "reveal":  # only the places the app itself writes to
            from ..studio import projects_dir

            where = {"projects": projects_dir(), "out": Path("out").resolve()}.get(str(body.get("what")))
            if where is None:
                raise ValueError("unknown folder")
            where.mkdir(parents=True, exist_ok=True)
            app.reveal(where)
            self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)

    def _studio_post(self, o: OpenStudio, route: str, body: dict[str, Any]) -> None:
        from ..studio import add_to_model, finish_upload, split_upload, upload_completes

        s = o.session
        if route == "settings":
            s.update(body)
            self._json({"ok": True})
        elif route == "project/save":
            p = s.save_project(str(body.get("name") or ""), body.get("thumb"))
            self._json({"ok": True, "path": str(p), "name": p.stem})
        elif route == "export":
            self._json(
                s.export(
                    str(body.get("name") or ""),
                    [str(f) for f in body.get("formats") or ["litematic"]],
                    bool(body.get("install")),
                    body.get("out_dir"),
                    thumb=body.get("thumb"),
                    install_sub=str(body.get("install_sub") or ""),
                )
            )
        elif route == "reveal":
            self._json({"ok": True, "path": str(self._exported(s, body, self.app.reveal))})
        elif route == "launch":
            self._json({"ok": True, "path": str(self._exported(s, body, self.app.launch))})
        elif route == "close":
            self.app.close(o.id)
            self._json({"ok": True})
        elif route == "block/at":  # the brush's picker: which block is here
            self._json(s.block_at([float(v) for v in body.get("block") or []]))
        elif route == "light/at" and o.kind == "model":  # clicked spot on the model -> light angles
            self._json(s.light_at([float(v) for v in body.get("block") or []]))
        elif route == "upload/done":  # a model dropped on a studio replaces its model, keeping the look
            if o.kind != "model":
                raise ValueError("drop pictures on the Picture tab")
            token = str(body.get("token") or "")
            missing = list(s.mesh.missing_files) if s.mesh is not None else []
            if upload_completes(token, s.model, missing):  # the .mtl / textures this model asked for
                added = add_to_model(token, s.model, missing)
                s.open_model(s.model, same=True)
                self._json({"ok": True, "model": str(s.model), "added": added})
                return
            parts = split_upload(token)
            if len(parts) > 1:  # several models: each opens in a studio of its own, this one stays
                self._json({"ok": True, "parts": [{"token": t, "name": n} for t, n in parts]})
                return
            model = finish_upload(token)
            s.open_model(model)
            self._json({"ok": True, "model": str(model)})
        elif route == "auto":  # recommended settings for one group of controls
            self._json(s.auto(str(body.get("group") or "all")))
        elif route == "previews" and o.kind == "model":
            s.start_previews(str(body.get("kind") or "looks"), str(body.get("view") or "south"))
            self._json({"ok": True, "job": s.previews["job"]})
        elif route == "pose/resolve" and o.kind == "model":
            self._json(s.pose_resolve(str(body.get("name") or "")))
        elif route == "pose/save" and o.kind == "model":
            self._json(
                {"ok": True, **s.pose_save(str(body.get("name") or ""), dict(body.get("local") or {}))}
            )
        elif route == "pose/delete" and o.kind == "model":
            from ..studio.posing import remove

            remove(str(body.get("name") or ""))
            self._json({"ok": True})
        elif route == "pose/guess" and o.kind == "model":
            self._json({"markers": s.pose_guess()})
        elif route == "pose/rig" and o.kind == "model":
            self._json({"ok": True, "rig": s.pose_build_rig(dict(body.get("markers") or {}))})
        elif route == "palette/save" and o.kind == "model":
            p = s.save_palette(
                str(body["name"]), list(body.get("blocks") or []), dict(body.get("bias") or {})
            )
            self._json({"ok": True, "path": str(p), "name": p.stem})
        elif route == "image" and o.kind == "art":
            p = s.save_image(str(body.get("name") or "picture.png"), str(body.get("data") or ""))
            s.update({"image": str(p)})
            self._json({"ok": True, "path": str(p)})
        else:
            self._json({"error": "not found"}, 404)

    @staticmethod
    def _exported(s: Any, body: dict[str, Any], action: Callable[[Path], None]) -> Path:
        """Run `action` on a file or folder of one of this studio's own exports (nothing else)."""
        target = Path(str(body.get("path") or "")).resolve()
        allowed = [Path(f).resolve() for f in s.exports] + [s.install_dir().resolve()]
        if not any(target == a or a in target.parents for a in allowed):
            raise ValueError("that is not one of this studio's exports")
        if not target.exists():
            raise FileNotFoundError(f"{target} is gone")
        action(target)
        return target


# -- running ------------------------------------------------------------------------------------------
def make_server(app: App, port: int = 8766, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    handler = type("BoundAppHandler", (AppHandler,), {"app": app})
    return ThreadingHTTPServer((host, port), handler)


def bind(app: App, explicit: int | None, default: int = 8766, tries: int = 50) -> ThreadingHTTPServer:
    """An explicit `--port` must be free; the configured default moves up to the next free port,
    so several `schemgen` commands can run side by side."""
    if explicit is not None:
        return make_server(app, explicit)
    for port in range(default, default + tries):
        try:
            return make_server(app, port)
        except OSError:
            continue
    return make_server(app, 0)  # any free port


def serve(
    app: App,
    start: str = "/",
    port: int | None = None,
    default_port: int = 8766,
    open_browser: bool = True,
) -> None:
    """Run the app until Ctrl-C, opening `start` (the home screen or a studio) in the browser."""
    server = bind(app, port, default_port)
    url = f"http://127.0.0.1:{server.server_address[1]}{start}"
    app.quit = server.shutdown
    print(f"Schem Gen is running at {url}")
    print("Leave this window open while you work. To stop: close it, press Ctrl-C here,")
    print("or choose Quit in the menu at the top right of the home page.", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
        print("\nSchem Gen has quit. You can close this window.", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


__all__ = ["App", "AppHandler", "Gone", "bind", "make_server", "page_html", "serve"]
