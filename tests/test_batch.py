"""Batch: many models built with one look (`schemgen.batch`, `schemgen batch`, the home screen)."""

from __future__ import annotations

import time
from pathlib import Path

import litemapy
import yaml

from schemgen import cli
from schemgen.app import App
from schemgen.batch import look_config, model_config, run_batch, unique_names
from schemgen.config import Config
from schemgen.studio import projects_dir
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj
from tests.test_app import Client, _base


def _cube(folder: Path, name: str, scale: float = 1.0) -> Path:
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    folder.mkdir(parents=True, exist_ok=True)
    return write_obj(folder / name, (CUBE_VERTS * scale).tolist(), faces)


def _look(tmp_path: Path) -> Path:
    """A saved project: size 6, wool palette, rotated, with a touch-up (both model-specific)."""
    d = projects_dir()
    d.mkdir(parents=True, exist_ok=True)
    data = {
        "input": str(_cube(tmp_path / "orig", "orig.obj")),
        "preprocess": [{"rotate": [0, 45, 0]}],
        "voxelise": {"size": 6, "multisample": False},
        "voxel_modifiers": [{"hollow_fill": {"mode": "hollow"}}],
        "block_modifiers": [{"touch_up": {"cells": [[0, 0, 0, "minecraft:gold_block", "paint"]]}}],
        "assign": {"palette": "wool"},
    }
    p = d / "statue look.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_a_look_drops_what_belongs_to_its_own_model(tmp_path):
    _look(tmp_path)
    look, name = look_config("statue look", Config())
    assert name == "statue look"
    cfg = model_config(look, tmp_path / "x.obj", "x", tmp_path / "out", ["litematic", "schem"], size=9)
    assert cfg.preprocess == [] and cfg.block_modifiers == [] and cfg.voxelise.size == 9
    assert cfg.voxel_modifiers == [{"hollow_fill": {"mode": "hollow"}}] and cfg.assign.palette == "wool"
    assert cfg.export.outputs == [
        str(tmp_path / "out" / "x" / "x.litematic"),
        str(tmp_path / "out" / "x" / "x.schem"),
    ]
    defaults, label = look_config(None, Config())
    assert label == "your defaults"
    assert unique_names([Path("a/cube.obj"), Path("b/cube.obj"), Path("c/Other.glb")]) == [
        "cube",
        "cube-2",
        "Other",
    ]


def test_run_batch_builds_each_model_and_keeps_going_past_a_bad_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _look(tmp_path)
    look, _ = look_config("statue look", Config())
    bad = tmp_path / "broken.obj"
    bad.write_text("this is not a model\n")
    models = [_cube(tmp_path / "in", "one.obj"), bad, _cube(tmp_path / "in2", "one.obj", 2.0)]
    seen = []
    results = run_batch(models, look, tmp_path / "out", on_item=lambda i, it: seen.append((i, it["status"])))
    assert [r["ok"] for r in results] == [True, False, True]
    assert results[1]["error"] and seen[:2] == [(0, "running"), (0, "done")] and (1, "failed") in seen
    assert [r["name"] for r in results] == ["one", "broken", "one-2"]
    # a second batch of the same model never overwrites the first one's project or folder
    again = run_batch(models[:1], look, tmp_path / "out")
    assert again[0]["name"] == "one-3" and (tmp_path / "out" / "one" / "one.litematic").is_file()
    taken = {"Braid_Woman", "x", "x-2"}
    assert unique_names([Path("braid_woman.glb"), Path("x.obj")], taken) == ["braid_woman-2", "x-3"]
    for r in (results[0], results[2]):
        lit = Path(r["folder"]) / f"{r['name']}.litematic"
        assert lit.is_file() and r["total"] > 0 and Path(r["preview"]).is_file()
        region = next(iter(litemapy.Schematic.load(str(lit)).regions.values()))
        assert max(abs(region.width), abs(region.height), abs(region.length)) == 6
        saved = yaml.safe_load((projects_dir() / f"{r['name']}.yaml").read_text())
        assert saved["input"] == str(Path(r["model"]).resolve()) and saved["preprocess"] == []


def test_cli_batch(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _look(tmp_path)
    _cube(tmp_path / "models", "a.obj")
    _cube(tmp_path / "models" / "deeper", "b.obj")
    mc = tmp_path / "mc"
    (tmp_path / "home").mkdir()
    code = cli.main(["batch", str(tmp_path / "models"), "--like", "statue look", "--size", "8",
                     "-o", str(tmp_path / "built"), "--format", "schem", "--no-projects"])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "Building 2 models like statue look" in out and "Done: 2 built" in out
    assert (tmp_path / "built" / "a" / "a.schem").is_file() and (
        tmp_path / "built" / "b" / "b.schem"
    ).is_file()
    assert not (projects_dir() / "a.yaml").exists()
    assert not mc.exists()


def test_batch_from_the_home_screen(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mc = tmp_path / "mc"
    base = _base()
    base.export.install_dir = str(mc)
    client = Client(App(load_config=lambda: base))
    try:
        parts = []
        for i, name in enumerate(["first.obj", "second.obj"]):
            token = f"b{i}"
            raw = _cube(tmp_path / f"src{i}", name).read_bytes()
            assert client.post(f"/api/upload?token={token}&name={name}", raw=raw) == {"ok": True}
            parts.append({"token": token, "name": name})
        body = {"parts": parts, "look": "", "formats": ["litematic"], "install": True}
        r = client.post("/api/batch/start", {**body, "install_sub": "batches/today"})
        assert r["ok"]
        for _ in range(400):
            b = client.json("/api/batch")
            if not b["running"]:
                break
            time.sleep(0.05)
        assert b["look"] == "your defaults" and [i["status"] for i in b["items"]] == ["done", "done"]
        assert (mc / "batches" / "today" / "first.litematic").is_file()
        assert client.get("/api/batch/thumb/0.png").read()[:4] == b"\x89PNG"
        home = client.json("/api/home")
        assert {"first", "second"} <= {p["name"] for p in home["projects"]}
        assert "batches" in home["install_subdirs"]
        assert client.post("/api/batch/start", {"parts": []})["status"] == 400
    finally:
        client.close()
