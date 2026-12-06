"""Studio favourites: save a version (model + every setting), list it, reopen it exactly."""

from __future__ import annotations

import copy
import time

import yaml

from schemgen import cli
from schemgen.config import Config
from schemgen.studio import (
    DEFAULT_SETTINGS,
    StudioSession,
    find_project,
    list_projects,
    projects_dir,
    settings_from_config,
    settings_to_config,
)
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj


def _obj(tmp_path, name="cube.obj", scale=(1, 1, 1)):
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / name, (CUBE_VERTS * scale).tolist(), faces)


def _settle(session: StudioSession, timeout: float = 20.0) -> None:
    t0 = time.time()
    time.sleep(0.05)
    while time.time() - t0 < timeout:
        idle = not session.busy and session.pending is None and session._open_request is None
        if idle and (session.version > 0 or session.error):
            return
        time.sleep(0.05)
    raise TimeoutError(session.message)


def _base() -> Config:
    cfg = Config()
    cfg.voxelise.size = 6
    cfg.voxelise.multisample = False
    cfg.assign.palette = "wool"
    return cfg


def _tweaked() -> dict:
    s = copy.deepcopy(DEFAULT_SETTINGS)
    s.update(
        rotate=[90.0, 0.0, 15.0], swap_yz=True, mirror="x", size=9, axis="longest", algorithm="ncrb",
        fill_interior=True, hollow=True, brightness=0.1, contrast=1.3, saturation=1.7, gamma=0.9,
        auto_tone=0.65, auto_levels=True, quantise=0.0, dither_mode="off", kmeans=12, smoothness=0.75,
        contextual=False,
        fallable="replace_fallable", lighting=True, light_threshold=4, colour_space="lab",
        palette={"name": "mine", "blocks": ["minecraft:white_wool", "minecraft:obsidian"],
                 "bias": {"minecraft:obsidian": -0.1}},
    )  # fmt: skip
    return s


def test_every_studio_setting_survives_the_round_trip():
    s = _tweaked()
    back = settings_from_config(settings_to_config(s, Config()))
    assert back == s
    # and through the YAML a saved project actually is
    cfg = settings_to_config(s, Config())
    again = settings_from_config(Config.from_dict(yaml.safe_load(cfg.dump_yaml())))
    assert again == s
    # a fresh config still shows the default quantise + dither
    fresh = settings_from_config(Config())
    assert fresh["quantise"] > 0 and fresh["dither_mode"] == "ordered"


def test_save_list_and_switch_projects(tmp_path):
    first, second = _obj(tmp_path), _obj(tmp_path, "long.obj", (3, 1, 1))
    session = StudioSession(first, _base())
    _settle(session)
    assert session.error is None
    session.update({"saturation": 1.6, "smoothness": 0.9, "size": 7})
    _settle(session)
    path = session.save_project("Fav one")
    assert path == projects_dir() / "Fav one.yaml" and session.project == "Fav one"
    data = yaml.safe_load(path.read_text())
    assert data["input"] == str(first.resolve())
    assert "export" not in data  # install/export settings keep following the user's config
    assert [p["name"] for p in list_projects()] == ["Fav one"] and find_project("Fav one") == path

    # switch the running studio to another model, then back to the saved favourite
    other = StudioSession(second, _base())
    _settle(other)
    other.save_project("long one")
    session.open_project("long one")
    _settle(session)
    assert session.error is None and session.model == second.resolve() and session.project == "long one"
    session.open_project("Fav one")
    _settle(session)
    assert session.model == first.resolve() and session.project == "Fav one"
    s = session.settings
    assert (s["saturation"], s["smoothness"], s["size"]) == (1.6, 0.9, 7)
    assert session.blocks is not None and session.blocks.dims.tolist() == [7, 7, 7]
    assert session.defaults is not None and session.defaults["saturation"] == 1.6  # resets go to the save


def test_cli_lists_and_opens_saved_projects(tmp_path, monkeypatch, capsys):
    assert cli.main(["studio", "--list"]) == 0
    assert "No saved projects yet" in capsys.readouterr().out
    model = _obj(tmp_path)
    session = StudioSession(model, _base())
    _settle(session)
    session.update({"contrast": 1.4})
    _settle(session)
    session.save_project("keeper")
    assert cli.main(["studio", "--list"]) == 0
    out = capsys.readouterr().out
    assert "keeper" in out and "cube.obj" in out

    opened = {}

    def fake_serve(model, cfg, port=None, open_browser=None, project=None, fresh=True):
        opened.update(model=model, cfg=cfg, project=project, fresh=fresh)

    monkeypatch.setattr("schemgen.studio.serve", fake_serve)
    monkeypatch.chdir(tmp_path)  # opening by name works from any folder
    assert cli.main(["studio", "keeper", "--no-open"]) == 0
    assert opened["model"] == model.resolve() and opened["project"] == "keeper"
    assert opened["fresh"] is False  # a saved project is not forced hollow
    assert settings_from_config(opened["cfg"])["contrast"] == 1.4
    assert cli.main(["studio", "nope-not-saved"]) == 2


def test_save_right_after_a_change_keeps_that_change(tmp_path):
    # the page saves straight after a slider moves, while the worker may still be computing it
    session = StudioSession(_obj(tmp_path), _base())
    _settle(session)
    for value in (1.8, 0.0, 1.3):
        session.update({"saturation": value})
        path = session.save_project(f"sat {value}")  # no wait
        saved = settings_from_config(Config.from_dict(yaml.safe_load(path.read_text())))
        assert saved["saturation"] == value
    _settle(session)


def test_new_studio_starts_hollow_but_a_project_keeps_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHEMGEN_HOME", str(tmp_path / "home"))
    model = _obj(tmp_path)
    fresh = StudioSession(model, _base(), fresh=True)
    assert fresh.settings["hollow"] is True
    off = _base()
    off.studio.hollow = False
    assert StudioSession(model, off, fresh=True).settings["hollow"] is False
    # a reopened project (fresh=False) shows exactly what it was saved with
    assert StudioSession(model, _base()).settings["hollow"] is False
