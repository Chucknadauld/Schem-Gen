"""Studio without a model: drop files onto the page, switch models, new tabs, stock in the studio."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
import zipfile

from schemgen import cli
from schemgen.config import Config
from schemgen.studio import (
    StudioSession,
    _bind,
    finish_upload,
    settings_to_config,
    store_upload,
    uploads_dir,
)
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj


def _obj_text(tmp_path) -> bytes:
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / "src.obj", CUBE_VERTS.tolist(), faces).read_bytes()


def _base() -> Config:
    cfg = Config()
    cfg.voxelise.size = 6
    cfg.voxelise.multisample = False
    cfg.assign.palette = "wool"
    return cfg


def _wait(cond, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise TimeoutError


def _put(token: str, name: str, data: bytes) -> None:
    store_upload(token, name, io.BytesIO(data), len(data))


def test_upload_picks_the_model_and_keeps_side_files(tmp_path):
    _put("t1", "statue.obj", _obj_text(tmp_path))
    _put("t1", "statue.mtl", b"newmtl a\nKd 1 0 0\n")
    _put("t1", "tex/skin.png", b"not really a png")
    model = finish_upload("t1")
    assert model.name == "statue.obj" and model.parent == uploads_dir() / "statue"
    assert (model.parent / "statue.mtl").exists() and (model.parent / "tex" / "skin.png").exists()
    _put("t2", "statue.obj", _obj_text(tmp_path))  # same name again → new folder, nothing overwritten
    assert finish_upload("t2").parent.name == "statue-2"


def test_upload_unpacks_zip_and_refuses_escapes(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("scene/model.obj", _obj_text(tmp_path))
        zf.writestr("__MACOSX/scene/._model.obj", b"junk")
        zf.writestr("../../evil.txt", b"nope")
    _put("z", "download.zip", buf.getvalue())
    _put("z", "../../outside.txt", b"x")
    model = finish_upload("z")
    assert model.name == "model.obj"
    assert not (uploads_dir().parent / "evil.txt").exists() and not (uploads_dir() / "outside.txt").exists()
    assert not list(uploads_dir().rglob("._model.obj"))


def test_upload_without_a_model_is_an_error(tmp_path):
    _put("n", "notes.txt", b"hi")
    try:
        finish_upload("n")
    except ValueError as exc:
        assert "no model" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_empty_studio_waits_then_opens_a_dropped_model_keeping_settings(tmp_path):
    s = StudioSession(None, _base())
    _wait(lambda: s.message == "drop a model")
    st = s.state()
    assert st["model"] == "" and st["model_path"] is None and st["dims"] is None
    s.update({"saturation": 1.7, "rotate": [90.0, 0.0, 0.0]})
    _wait(lambda: s.pending is None)
    _put("m", "cube.obj", _obj_text(tmp_path))
    s.open_model(finish_upload("m"))
    _wait(lambda: s.version > 0 and not s.busy)
    assert s.blocks is not None and s.settings["saturation"] == 1.7
    assert s.settings["rotate"] == [0.0, 0.0, 0.0]  # orientation belongs to each model
    _put("m2", "other.obj", _obj_text(tmp_path))
    s.update({"contrast": 1.3})
    s.open_model(finish_upload("m2"))
    _wait(lambda: s.model is not None and s.model.name == "other.obj" and s.version > 1 and not s.busy)
    assert s.settings["contrast"] == 1.3


def test_cli_without_arguments_opens_an_empty_studio(monkeypatch):
    seen = {}
    monkeypatch.setattr("schemgen.studio.serve", lambda model, cfg, **kw: seen.update(model=model))
    assert cli.main(["studio", "--no-open"]) == 0
    assert seen == {"model": None}


def test_hand_picked_blocks_keep_stock(tmp_path):
    from schemgen.atlas import load_atlas
    from schemgen.palette import resolve_palette
    from schemgen.userconfig import default_palettes_dir

    d = default_palettes_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "mystash.json").write_text(
        json.dumps(
            {"name": "mystash", "include": ["minecraft:white_wool"], "stock": {"minecraft:white_wool": 9}}
        )
    )
    from schemgen.studio import DEFAULT_SETTINGS

    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    blocks = ["minecraft:white_wool", "minecraft:stone"]
    settings["palette"] = {"name": "mystash", "blocks": blocks, "bias": {}}
    cfg = settings_to_config(settings, Config())
    assert cfg.assign.palette["stock_from"] == "mystash"
    pal = resolve_palette(cfg.assign.palette, load_atlas("vanilla"), search_dirs=[d])
    assert pal.stock == {"minecraft:white_wool": 9} and "minecraft:stone" in pal.blocks
    settings["palette"]["name"] = "wool"  # a palette without stock adds nothing
    assert "stock_from" not in settings_to_config(settings, Config()).assign.palette


def test_new_tab_starts_another_empty_studio():
    s = StudioSession(None, _base())
    servers = []

    def launch() -> str:
        other = StudioSession(None, _base())
        srv = _bind(other, None, 18900)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{srv.server_address[1]}/"

    s.launcher = launch
    main = _bind(s, None, 18800)
    threading.Thread(target=main.serve_forever, daemon=True).start()
    try:
        port = main.server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/new", data=b"{}", method="POST")
        url = json.loads(urllib.request.urlopen(req, timeout=10).read())["url"]
        assert url != f"http://127.0.0.1:{port}/"
        state = json.loads(urllib.request.urlopen(url + "api/state", timeout=10).read())
        assert state["model_path"] is None
    finally:
        for srv in [main, *servers]:
            srv.shutdown()
            srv.server_close()
