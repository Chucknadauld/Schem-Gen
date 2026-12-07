"""The app (`schemgen.app`): home screen, studios behind one server, saved-project management,
exports from the page, and the command-line shortcuts that go with it."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from schemgen import cli
from schemgen.app import App, make_server
from schemgen.config import Config
from schemgen.studio import list_projects, project_picture, projects_dir, thumb_path
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj


def _obj(tmp_path: Path, name: str = "cube.obj") -> Path:
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / name, CUBE_VERTS.tolist(), faces)


def _base() -> Config:
    cfg = Config()
    cfg.voxelise.size = 6
    cfg.voxelise.multisample = False
    cfg.assign.palette = "wool"
    cfg.studio.hollow = False
    return cfg


def _jpeg_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (120, 167, 255)).save(buf, "JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Client:
    """A tiny HTTP client for one running app."""

    def __init__(self, app: App) -> None:
        self.app = app
        self.server = make_server(app, port=0)
        self.root = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def get(self, path: str, headers: dict[str, str] | None = None) -> Any:
        return urllib.request.urlopen(
            urllib.request.Request(self.root + path, headers=headers or {}), timeout=30
        )

    def json(self, path: str) -> Any:
        return json.loads(self.get(path).read())

    def post(self, path: str, body: Any = None, raw: bytes | None = None) -> Any:
        data = raw if raw is not None else json.dumps(body or {}).encode()
        req = urllib.request.Request(self.root + path, data=data, method="POST")
        try:
            return json.loads(urllib.request.urlopen(req, timeout=60).read())
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, **json.loads(exc.read())}

    def settle(self, sid: str, timeout: float = 30.0) -> Any:
        s = self.app.open[sid].session
        t0 = time.time()
        time.sleep(0.05)
        while time.time() - t0 < timeout:
            if not s.is_busy() and (s.version > 0 or s.error):
                return s
            time.sleep(0.05)
        raise TimeoutError(s.message)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # exports land in tmp_path/out
    seen: dict[str, list[Path]] = {"reveal": [], "launch": []}
    app = App(load_config=_base, reveal=seen["reveal"].append, launch=seen["launch"].append)
    c = Client(app)
    c.seen = seen  # type: ignore[attr-defined]
    yield c
    c.close()


def test_home_static_files_and_closed_studios(client):
    page = client.get("/").read().decode()
    assert "<title>Schem Gen</title>" in page and "/static/home.js" in page and "THREE_" not in page
    for path in ("/static/app.css", "/static/ui.js", "/static/shell.js", "/static/vendor/OrbitControls.js"):
        assert client.get(path).status == 200
    for bad in ("/static/../cli.py", "/static/nope.js", "/static/vendor/../cli.py"):
        with pytest.raises(urllib.error.HTTPError) as err:
            client.get(bad)
        assert err.value.code == 404
    etag = client.get("/static/app.css").headers["ETag"]
    with pytest.raises(urllib.error.HTTPError) as err:  # unchanged files are not sent twice
        client.get("/static/app.css", {"If-None-Match": etag})
    assert err.value.code == 304
    home = client.json("/api/home")
    assert home["studios"] == [] and home["projects"] == [] and home["version"]
    # a studio that is not open: its page sends you home, its API says so
    assert client.get("/m/99/").geturl().endswith("/?closed=1")
    assert client.post("/m/99/api/settings", {"size": 5})["status"] == 404
    assert client.post("/api/project/open", {"name": "nope"})["status"] == 404


def test_model_from_drop_to_export_and_project_management(client, tmp_path):
    # drop a model on the home screen → its own studio
    assert client.post("/api/upload?token=t1&name=cube.obj", raw=_obj(tmp_path).read_bytes()) == {"ok": True}
    url = client.post("/api/upload/done", {"token": "t1"})["url"]
    assert url == "/m/1/"
    client.settle("1")
    state = client.json(url + "api/state")
    assert state["kind"] == "model" and state["dims"] == [6, 6, 6] and state["project"] is None
    assert state["report"][0]["count"] > 0 and "owned" not in state["report"][0]
    (studio,) = client.json("/api/home")["studios"]
    assert studio["url"] == url and studio["title"] == "cube" and studio["dims"] == [6, 6, 6]
    assert client.get("/m/1").geturl().endswith("/m/1/")  # relative API paths need the slash

    assert client.post(url + "api/settings", {"saturation": 1.5}) == {"ok": True}
    client.settle("1")
    assert "saturation: 1.5" in client.get(url + "api/yaml").read().decode()

    # auto tone says what it did; a clicked spot on top of the cube puts the light overhead
    client.post(url + "api/settings", {"auto_tone": 0.8})
    client.settle("1")
    assert client.json(url + "api/state")["notes"]["auto_tone"].startswith("Auto tone")
    assert "strength: 0.8" in client.get(url + "api/yaml").read().decode()
    # preview grids: looks and sizes, each with pictures; a second job replaces the first
    for kind in ("looks", "sizes"):
        job = client.post(url + "api/previews", {"kind": kind})["job"]
        for _ in range(300):
            p = client.json(url + "api/state")["previews"]
            if p["job"] == job and not p["running"]:
                break
            time.sleep(0.05)
        assert p["error"] is None and len(p["items"]) == p["total"] >= 3
        assert p["items"][0]["label"] in ("As it is now", "4 blocks") and p["items"][0]["total"] > 0
        assert client.get(url + f"api/preview/{job}-0.png").read()[:4] == b"\x89PNG"
        if kind == "sizes":
            assert client.get(url + f"api/preview/{job}-1-face.png").read()[:4] == b"\x89PNG"
            assert any(it["patch"] == {"size": 6} for it in p["items"])
    assert client.post(url + "api/previews", {"kind": "nope"})["status"] == 400
    # auto buttons: every group answers with settings and a sentence
    groups = ("size", "orientation", "cut", "inside", "surface", "adjust", "light", "simplify")
    for group in (*groups, "matching", "blocks_advanced", "all"):
        r = client.post(url + "api/auto", {"group": group})
        assert isinstance(r["patch"], dict) and r["note"]
    assert client.post(url + "api/auto", {"group": "all"})["patch"]["hollow"] is True
    top = client.post(url + "api/light/at", {"block": [3, 5, 3]})
    assert top["elevation"] > 60
    side = client.post(url + "api/light/at", {"block": [5, 3, 3]})
    assert abs(side["azimuth"] - 90) < 20 and abs(side["elevation"]) < 20

    # another model dropped on the studio itself replaces the model there and keeps the look
    other = _obj(tmp_path, "other.obj").read_bytes()
    assert client.post(url + "api/upload?token=t9&name=other.obj", raw=other) == {"ok": True}
    assert client.post(url + "api/upload/done", {"token": "t9"})["model"].endswith("other.obj")
    switched = client.settle("1")
    assert switched.model.name == "other.obj" and switched.settings["saturation"] == 1.5
    assert client.json("/api/home")["studios"][0]["title"] == "other"

    # export: any of the formats, a thumbnail for the home screen, and the project is saved
    bad = client.post(url + "api/export", {"name": "x", "formats": ["exe"]})
    assert bad["status"] == 400 and "unknown export format" in bad["error"]
    r = client.post(
        url + "api/export", {"name": "my cube", "formats": ["litematic", "json"], "thumb": _jpeg_url()}
    )
    folder = tmp_path / "out" / "my cube"
    assert [f["name"] for f in r["files"]] == ["my cube.litematic", "my cube.json"]
    assert (folder / "my cube.json").exists() and (folder / "project.yaml").exists()
    assert r["saved"] == "my cube" and r["viewer"] == str((folder / "viewer.html").resolve())
    assert r["preview"] == str((folder / "png" / "iso.png").resolve()) and r["total"] == state["total"]
    (project,) = client.json("/api/home")["projects"]
    assert project["name"] == "my cube" and project["kind"] == "model" and project["open"] == url
    assert project["thumb"] and client.get("/api/thumb?name=my%20cube").read()[:2] == b"\xff\xd8"

    # "show in folder" / "open viewer" only reach this studio's own exports
    assert client.post(url + "api/reveal", {"path": r["files"][0]["path"]})["ok"]
    assert client.post(url + "api/launch", {"path": r["viewer"]})["ok"]
    assert client.seen["reveal"] == [folder.resolve() / "my cube.litematic"]
    assert client.seen["launch"] == [(folder / "viewer.html").resolve()]
    outside = client.post(url + "api/reveal", {"path": str(tmp_path / "cube.obj")})
    assert outside["status"] == 400 and len(client.seen["reveal"]) == 1

    # opening a project that is already open goes back to that studio; closed, it opens afresh
    assert client.post("/api/project/open", {"name": "my cube"})["url"] == url
    assert client.post(url + "api/close") == {"ok": True}
    assert client.json("/api/home")["studios"] == []
    again = client.post("/api/project/open", {"name": "my cube"})["url"]
    assert again == "/m/2/"
    reopened = client.settle("2")
    assert reopened.settings["saturation"] == 1.5 and reopened.project == "my cube"

    # rename, duplicate, delete from the home screen
    assert client.post("/api/project/rename", {"name": "my cube", "to": "cube 2"})["name"] == "cube 2"
    assert reopened.project == "cube 2" and thumb_path("cube 2").is_file()
    assert client.post("/api/project/rename", {"name": "gone", "to": "x"})["status"] == 404
    assert client.post("/api/project/duplicate", {"name": "cube 2"})["name"] == "cube 2 copy"
    assert client.post("/api/project/duplicate", {"name": "cube 2"})["name"] == "cube 2 copy 2"
    clash = client.post("/api/project/rename", {"name": "cube 2 copy", "to": "cube 2"})
    assert clash["status"] == 400 and "already exists" in clash["error"]
    assert client.post("/api/project/delete", {"name": "cube 2"}) == {"ok": True}
    assert reopened.project is None and not thumb_path("cube 2").exists()
    assert sorted(p["name"] for p in list_projects(None)) == ["cube 2 copy", "cube 2 copy 2"]


def test_art_studio_through_the_app(client, tmp_path):
    url = client.post("/api/new", {"kind": "art"})["url"]
    assert url == "/a/1/"
    session = client.settle("1")
    state = client.json(url + "api/state")
    assert state["kind"] == "art" and state["settings"]["text"] == "Schem Gen" and state["dims"]
    cat = client.json(url + "api/catalogue")
    assert len(cat["fonts"]) > 50 and "northeast" in cat["facings"] and len(cat["atlas"]) == 359
    assert any(p["name"] == "wool" and not p["yours"] for p in cat["palettes"])
    png = client.get(url + "api/font.png?name=Bangers&text=Hi").read()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and Image.open(io.BytesIO(png)).mode == "RGBA"
    assert client.post(url + "api/font.png")["status"] == 404
    assert "Schem Gen art studio" in client.get(url).read().decode()

    client.post(url + "api/settings", {"text": "HI", "font": "pixel", "height": 14, "temp": "netherrack"})
    client.settle("1")
    state = client.json(url + "api/state")
    assert state["has_helpers"] and state["name"] == "HI"
    with_temp = client.json(url + "api/blocks")["count"]
    assert 0 < client.json(url + "api/blocks?design=1")["count"] < with_temp  # the design alone
    for group in ("size", "letter_shape", "letters", "shadow"):  # auto buttons answer with a sentence
        r = client.post(url + "api/auto", {"group": group})
        assert isinstance(r["patch"], dict) and r["note"]

    buf = io.BytesIO()
    Image.new("RGBA", (6, 4), (200, 30, 30, 255)).save(buf, "PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    assert Path(client.post(url + "api/image", {"name": "dot.png", "data": data})["path"]).is_file()
    client.settle("1")
    assert session.settings["image"].endswith("dot.png")
    assert client.get(url + "api/image").read() == buf.getvalue()

    r = client.post(url + "api/export", {"name": "hi wall", "formats": ["litematic"], "thumb": _jpeg_url()})
    assert (tmp_path / "out" / "hi wall" / "hi wall.litematic").exists() and r["saved"] == "hi wall"
    (project,) = client.json("/api/home")["projects"]
    assert project["kind"] == "art" and project["name"] == "hi wall" and project["open"] == url
    # a model dropped on the art studio is refused; the home screen opens models
    client.post(url + "api/upload?token=t2&name=cube.obj", raw=_obj(tmp_path).read_bytes())
    assert "Picture tab" in client.post(url + "api/upload/done", {"token": "t2"})["error"]


def test_saved_project_picture_falls_back_to_an_export_preview(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    projects_dir().mkdir(parents=True)
    (projects_dir() / "old.yaml").write_text("input: /nowhere/old.glb\nvoxelise: {size: 50}\n")
    assert project_picture("old") is None and list_projects(None)[0]["thumb"] is None
    iso = tmp_path / "out" / "old" / "png" / "iso.png"
    iso.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(iso)
    assert project_picture("old") == Path("out/old/png/iso.png") and list_projects(None)[0]["thumb"]


def test_cli_shortcut_flags(tmp_path, capsys):
    obj = _obj(tmp_path)
    args = ["convert", str(obj), "--hollow", "--colours", "4", "--min-per-block", "2", "--rotate", "0,90,0"]
    assert cli.main(args + ["--swap-yz", "--mirror", "x", "--dump-config"]) == 0
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert cfg["preprocess"] == [{"swap_yz": True}, {"rotate": [0.0, 90.0, 0.0]}, {"mirror": "x"}]
    names = [next(iter(m)) for m in cfg["voxel_modifiers"]]
    assert names == ["quantise", "dither", "kmeans", "hollow_fill"]  # after the defaults, hollowing last
    assert cfg["voxel_modifiers"][2]["kmeans"]["clusters"] == 4
    assert cfg["block_modifiers"] == [{"merge_rare": {"min_count": 2}}]
    # a shortcut replaces the same step given the long way, wherever it was
    long = ["--vmod", "hollow_fill:mode=fill", "--vmod", "quantise:factor=8", "--pre", "rotate=90,0,0"]
    assert cli.main(args + long + ["--dump-config"]) == 0
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert cfg["voxel_modifiers"][0] == {"quantise": {"factor": 8}}
    assert cfg["voxel_modifiers"][-1] == {"hollow_fill": {"mode": "hollow"}}
    assert cfg["preprocess"] == [{"rotate": [0.0, 90.0, 0.0]}]
    assert cli.main(["convert", str(obj), "--rotate", "sideways", "--dump-config"]) == 1
    assert "--rotate needs 3 numbers" in capsys.readouterr().err


def test_cli_run_writes_a_project_file_and_says_where_things_went(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _obj(tmp_path)
    run = ["convert", "cube.obj", "-o", "out/first", "--size", "5", "--no-multisample", "--palette", "wool"]
    assert cli.main(run + ["--hollow", "-q"]) == 0
    text = capsys.readouterr().out
    for label in ("Wrote", "3D viewer", "Project file", "Took"):
        assert label in text
    project = tmp_path / "out" / "first" / "project.yaml"
    saved = yaml.safe_load(project.read_text())
    assert saved["input"] == str((tmp_path / "cube.obj").resolve())  # works from any folder
    assert saved["voxel_modifiers"][-1] == {"hollow_fill": {"mode": "hollow"}}
    # the project file repeats the run elsewhere; run from it directly, it is left as it is
    monkeypatch.chdir(tmp_path / "out")
    assert cli.main(["convert", "--config", str(project), "-o", str(tmp_path / "again"), "-q"]) == 0
    assert (tmp_path / "again" / "again.litematic").exists()
    project.write_text(f"input: {tmp_path / 'cube.obj'}\nvoxelise: {{size: 5, multisample: false}}\n")
    before = project.read_text()
    assert cli.main(["convert", "--config", str(project), "-o", str(project.parent), "-q"]) == 0
    assert project.read_text() == before


def test_cli_help_and_friendly_errors(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert stop.value.code == 0 and "Start here" in out and "schemgen studio MODEL" in out
    with pytest.raises(SystemExit):
        cli.main(["convert", "--help"])
    out = capsys.readouterr().out
    assert "usage: schemgen convert MODEL" in out and "examples:" in out and "--hollow" in out
    obj = _obj(tmp_path)
    assert cli.main(["convert", str(obj), "--palette", "wol", "-q"]) == 1
    assert "Did you mean 'wool'" in capsys.readouterr().err
    assert cli.main(["convert", str(tmp_path / "missing.glb"), "-q"]) == 1
    assert "model not found" in capsys.readouterr().err
    assert cli.main(["convert", "-q"]) == 2
    assert "which model?" in capsys.readouterr().err
    assert cli.main(["art-studio", "--list"]) == 0
    assert "No saved designs yet" in capsys.readouterr().out


def test_cli_studio_opens_saved_designs_too(tmp_path, monkeypatch):
    from schemgen.art.studio import ArtSession

    cfg = Config.from_dict({"art": {"text": "HI", "font": "pixel", "height": 14}})
    session = ArtSession(cfg)
    t0 = time.time()
    while session.version == 0 and time.time() - t0 < 20:
        time.sleep(0.05)
    session.save_project("my wall")
    opened: dict[str, Any] = {}
    monkeypatch.setattr(
        "schemgen.art.studio.serve", lambda cfg, port=None, open_browser=None, project=None: opened.update(
            text=cfg.art.text, project=project, open_browser=open_browser)
    )  # fmt: skip
    for command in ("art-studio", "studio"):  # either command opens a saved design by name
        opened.clear()
        assert cli.main([command, "my wall", "--no-open"]) == 0
        assert opened == {"text": "HI", "project": "my wall", "open_browser": False}
    opened.clear()
    assert cli.main(["art-studio", "Fresh words", "--no-open"]) == 0
    assert opened["text"] == "Fresh words" and opened["project"] is None


def test_samples_and_quit_from_the_home_page():
    app = App(load_config=_base)
    c = Client(app)
    try:
        home = c.json("/api/home")
        assert [s["name"] for s in home["samples"]] == ["mannequin.glb", "skull.obj"]
        assert home["can_quit"] is False  # nothing to stop until `serve` runs it
        assert c.post("/api/quit")["status"] == 400
        r = c.post("/api/sample", {"name": "mannequin.glb"})
        assert r["ok"] and r["url"].startswith("/m/")
        sid = r["url"].split("/")[2]
        assert app.open[sid].session.model.name == "mannequin.glb"
        assert c.post("/api/sample", {"name": "../pyproject.toml"})["status"] == 404
        stopped = threading.Event()
        app.quit = stopped.set
        assert c.json("/api/home")["can_quit"] is True
        assert c.post("/api/quit") == {"ok": True}
        assert stopped.wait(5)
    finally:
        c.close()


def test_several_models_dropped_at_once_each_get_a_studio(client, tmp_path):
    raw = _obj(tmp_path).read_bytes()
    for name in ("a.obj", "b.obj"):
        assert client.post(f"/api/upload?token=many&name={name}", raw=raw) == {"ok": True}
    parts = client.post("/api/upload/split", {"token": "many"})["parts"]
    assert [p["name"] for p in parts] == ["a.obj", "b.obj"]
    urls = [client.post("/api/upload/done", {"token": p["token"]})["url"] for p in parts]
    assert urls == ["/m/1/", "/m/2/"]
    assert sorted(s["title"] for s in client.json("/api/home")["studios"]) == ["a", "b"]

    # dropped on a studio, several models open in studios of their own; this one keeps its model
    for name in ("c.obj", "d.obj"):
        client.post(f"/m/1/api/upload?token=more&name={name}", raw=raw)
    answer = client.post("/m/1/api/upload/done", {"token": "more"})
    assert [p["name"] for p in answer["parts"]] == ["c.obj", "d.obj"]
    assert client.settle("1").model.name == "a.obj"
    # a single model still comes back as one part
    client.post("/api/upload?token=one&name=e.obj", raw=raw)
    assert [p["name"] for p in client.post("/api/upload/split", {"token": "one"})["parts"]] == ["e.obj"]


def test_exports_can_go_into_a_folder_inside_the_schematics_folder(tmp_path, monkeypatch):
    from schemgen.studio import install_subdirs, install_target

    mc = tmp_path / "schematics"
    (mc / "gooner" / "old").mkdir(parents=True)
    (mc / ".hidden").mkdir()
    assert install_subdirs(mc) == ["gooner", "gooner/old"]
    assert install_target(mc, "") == mc and install_target(mc, " gooner/ ") == mc / "gooner"
    assert install_target(mc, "gooner/new") == mc / "gooner" / "new"
    assert install_target(mc, "/gooner") == mc / "gooner"  # a leading slash still means inside
    for bad in ("../x", "a/../../b", "C:/x", "bad*name"):
        with pytest.raises(ValueError):
            install_target(mc, bad)

    monkeypatch.chdir(tmp_path)
    base = _base()
    base.export.install_dir = str(mc)
    client = Client(App(load_config=lambda: base))
    try:
        assert client.post("/api/upload?token=t1&name=cube.obj", raw=_obj(tmp_path).read_bytes()) == {
            "ok": True
        }
        url = client.post("/api/upload/done", {"token": "t1"})["url"]
        client.settle("1")
        assert client.json(url + "api/state")["install_subdirs"] == ["gooner", "gooner/old"]
        r = client.post(url + "api/export", {"name": "cube", "formats": ["litematic"], "install": True,
                                             "install_sub": "gooner/new"})  # fmt: skip
        assert (mc / "gooner" / "new" / "cube.litematic").is_file()
        assert r["installed"] == [str(mc / "gooner" / "new" / "cube.litematic")]
        bad = client.post(url + "api/export", {"name": "cube", "install": True, "install_sub": "../out"})
        assert bad["status"] == 400
    finally:
        client.close()
