"""Studio without a model: drop files onto the page, switch models, stock in the studio."""

from __future__ import annotations

import io
import json
import time
import zipfile

from schemgen import cli
from schemgen.config import Config
from schemgen.studio import (
    StudioSession,
    add_to_model,
    finish_upload,
    settings_to_config,
    store_upload,
    upload_completes,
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


def test_cli_without_a_model_opens_the_home_screen(monkeypatch):
    seen = []
    monkeypatch.setattr("schemgen.studio.serve", lambda model, cfg, **kw: seen.append((model, kw)))
    assert cli.main(["studio", "--no-open"]) == 0
    assert cli.main([]) == 0  # plain `schemgen` is the app too
    assert cli.main(["app", "--port", "9123", "--no-open"]) == 0
    assert [m for m, _ in seen] == [None, None, None]
    assert seen[2][1]["port"] == 9123 and seen[2][1]["open_browser"] is False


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


def test_dropping_the_missing_mtl_and_texture_completes_the_model(tmp_path):
    from PIL import Image

    _put("lone", "statue.obj", b"mtllib statue.mtl\nusemtl skin\n" + _obj_text(tmp_path))
    s = StudioSession(finish_upload("lone"), _base())
    _wait(lambda: s.version > 0 and not s.busy)
    assert s.state()["missing"] == ["statue.mtl"]
    s.update({"saturation": 1.4, "rotate": [90.0, 0.0, 0.0]})
    _wait(lambda: s.pending is None and not s.busy)

    _put("mtl", "statue.mtl", b"newmtl skin\nKd 1 1 1\nmap_Kd tex/skin.png\n")
    assert upload_completes("mtl", s.model, s.mesh.missing_files)
    assert add_to_model("mtl", s.model, s.mesh.missing_files) == ["statue.mtl"]
    v = s.version
    s.open_model(s.model, same=True)
    _wait(lambda: s.version > v and not s.busy)
    assert s.state()["missing"] == ["tex/skin.png"]
    assert s.settings["rotate"] == [90.0, 0.0, 0.0] and s.settings["saturation"] == 1.4  # nothing reset

    buf = io.BytesIO()
    Image.new("RGBA", (2, 2), (200, 30, 30, 255)).save(buf, "PNG")
    _put("png", "skin.png", buf.getvalue())
    assert add_to_model("png", s.model, s.mesh.missing_files) == ["tex/skin.png"]
    assert (s.model.parent / "tex" / "skin.png").is_file()

    _put("other", "other.obj", _obj_text(tmp_path))  # a new model is never merged into this one
    assert not upload_completes("other", s.model, ["tex/skin.png"])


# -- several models in one drop ----------------------------------------------------------------------
def test_one_model_with_its_side_files_is_not_split(tmp_path):
    from schemgen.studio import split_upload

    _put("s1", "statue.obj", _obj_text(tmp_path))
    _put("s1", "statue.mtl", b"newmtl a\nKd 1 0 0\n")
    _put("s1", "textures/skin.png", b"png")
    assert split_upload("s1") == [("s1", "statue.obj")]
    assert finish_upload("s1").name == "statue.obj"


def test_several_models_split_and_share_their_side_files(tmp_path):
    from schemgen.studio import split_upload

    _put("s2", "a.obj", _obj_text(tmp_path))
    _put("s2", "b.obj", _obj_text(tmp_path))
    _put("s2", "shared.mtl", b"newmtl a\nKd 1 0 0\n")
    _put("s2", "textures/skin.png", b"png")  # a folder of textures is not a model
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("pack/c.obj", _obj_text(tmp_path))
    _put("s2", "c.zip", buf.getvalue())
    _put("s2", "car/d.obj", _obj_text(tmp_path))  # a dropped folder holding a model
    parts = split_upload("s2")
    assert [n for _t, n in parts] == ["c.zip", "car", "a.obj", "b.obj"]
    models = [finish_upload(t) for t, _n in parts]
    assert [m.name for m in models] == ["c.obj", "d.obj", "a.obj", "b.obj"]
    for m in models[2:]:  # the loose side files went with each loose model
        assert (m.parent / "shared.mtl").exists() and (m.parent / "textures" / "skin.png").exists()
        assert not (m.parent / "b.obj" if m.name == "a.obj" else m.parent / "a.obj").exists()


def test_a_drop_of_only_pictures_opens_each(tmp_path):
    from schemgen.studio import split_upload

    _put("s3", "one.png", b"png")
    _put("s3", "two.jpg", b"jpg")
    _put("s3", "notes.txt", b"hi")
    assert [n for _t, n in split_upload("s3")] == ["one.png", "two.jpg"]


def test_a_dropped_folder_of_models_is_split_but_one_models_folder_is_not(tmp_path):
    from schemgen.studio import split_upload

    obj = _obj_text(tmp_path)
    _put("s4", "hand off/nieko/source/Nieko.fbx", obj)  # a folder of models, inside a wrapper
    _put("s4", "hand off/nieko/textures/skin.png", b"png")
    _put("s4", "hand off/nurse/chagarin/F_V1_Figure.stl", obj)
    _put("s4", "hand off/nurse/chagarin/F_P_Support_Figure.stl", obj)
    _put("s4", "hand off/newgirl5.stl", obj)
    _put("s4", "hand off/newgirl5.obj", obj)  # the same model twice: one tab
    parts = split_upload("s4")
    assert [n for _t, n in parts] == ["nieko", "nurse", "newgirl5.obj"]
    models = [finish_upload(t) for t, _n in parts]
    assert [m.name for m in models] == ["Nieko.fbx", "F_V1_Figure.stl", "newgirl5.obj"]

    for name in ("F_V1_Figure.stl", "F_P_Support_Figure.stl", "F_V1_Stand.stl"):  # one figure's parts
        _put("s5", f"sweet-nurse/chagarin/sweet-nurse-f/{name}", obj)
    assert [n for _t, n in split_upload("s5")] == ["sweet-nurse"]
    _put("s6", "volley/source/girl.glb", b"glb")  # one model's pack: its source and textures
    _put("s6", "volley/textures/skin.png", b"png")
    assert [n for _t, n in split_upload("s6")] == ["volley"]
