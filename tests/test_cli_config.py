from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from schemgen.cli import main
from schemgen.config import DEFAULT_VOXEL_MODIFIERS, Config
from schemgen.exporters import load_blocks
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj


def _cube_obj(tmp_path):
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / "cube.obj", CUBE_VERTS.tolist(), faces)


def test_config_defaults_and_roundtrip(tmp_path):
    cfg = Config()
    assert cfg.voxelise.size == 80 and cfg.voxelise.algorithm == "ray"
    assert cfg.voxel_modifiers == DEFAULT_VOXEL_MODIFIERS
    assert cfg.assign.smoothness == 0.2 and cfg.assign.fallable == "replace_falling"
    text = cfg.dump_yaml()
    again = Config.from_dict(yaml.safe_load(text))
    assert again == cfg
    p = tmp_path / "c.yaml"
    p.write_text(
        "input: model.obj\nvoxelise:\n  size: 120\n  algorithm: bvh_ray\n"
        "assign:\n  palette: wool\nexport:\n  outputs: [a.litematic]\n"
    )
    loaded = Config.load(p)
    assert (
        loaded.voxelise.size == 120
        and loaded.assign.palette == "wool"
        and loaded.export.outputs == ["a.litematic"]
    )
    assert loaded.base_dir == str(tmp_path)
    with pytest.raises(ValueError, match="unknown key"):
        Config.from_dict({"voxelise": {"sizee": 3}})


def test_dump_config_cli(capsys):
    assert (
        main(
            [
                "convert",
                "x.obj",
                "--size",
                "33",
                "--palette",
                "wool",
                "--vmod",
                "quantise:factor=8",
                "--dump-config",
            ]
        )
        == 0
    )
    out = yaml.safe_load(capsys.readouterr().out)
    assert out["voxelise"]["size"] == 33
    assert out["assign"]["palette"] == "wool"
    assert out["voxel_modifiers"] == [{"quantise": {"factor": 8}}]


def test_convert_cli_end_to_end(tmp_path, capsys):
    obj = _cube_obj(tmp_path)
    out = tmp_path / "out" / "cube.litematic"
    rc = main(
        [
            "convert", str(obj), "-o", str(out), "-o", str(out.with_suffix(".schem")),
            "--size", "9", "--no-multisample", "--palette", "concrete", "--render", "iso,top",
            "--report", "-q",
        ]
    )  # fmt: skip
    assert rc == 0
    run = out.parent / "cube"  # every run gets its own folder
    assert (run / "cube.litematic").exists() and (run / "cube.schem").exists()
    assert (run / "png" / "iso.png").exists() and (run / "png" / "top.png").exists()
    assert (run / "viewer.html").exists()
    report = json.loads((run / "report.json").read_text())
    text = (run / "report.txt").read_text()
    assert "Total: 386 blocks (6 stacks, 2 blocks)" in text
    assert report["total_blocks"] == 9**3 - 7**3
    bg = load_blocks(run / "cube.litematic")
    assert bg.dims.tolist() == [9, 9, 9]
    assert all(n.endswith("_concrete") or n == "minecraft:air" for n in bg.palette)
    text = capsys.readouterr().out
    assert "Total:" in text and "Wrote" in text and "cube.litematic" in text
    assert "3D viewer" in text and "Materials list" in text and "Project file" in text


def test_split_commands(tmp_path, capsys):
    obj = _cube_obj(tmp_path)
    vox = tmp_path / "cube.vf_voxels.npz"
    assert main(["voxelise", str(obj), "-o", str(vox), "--size", "5", "--no-multisample", "-q"]) == 0
    blocks = tmp_path / "cube.vf_blocks.npz"
    assert main(["assign", str(vox), "-o", str(blocks), "--palette", "wool", "-q"]) == 0
    assert main(["export", str(blocks), "-o", str(tmp_path / "cube.litematic"), "-q"]) == 0
    lit = tmp_path / "cube" / "cube.litematic"
    assert lit.exists()
    assert main(["render", str(lit), "--view", "north", "--scale", "3", "-q"]) == 0
    assert (tmp_path / "cube" / "png" / "north.png").exists()
    assert main(["report", str(lit), "--top", "3"]) == 0
    assert "Total:" in capsys.readouterr().out
    bg = load_blocks(lit)
    assert bg.count == 5**3 - 3**3


def test_palette_cli(tmp_path, capsys):
    assert main(["palette", "list"]) == 0
    assert "obsidian-only" in capsys.readouterr().out
    assert main(["palette", "show", "wool", "--exclude", "minecraft:red_wool"]) == 0
    out = capsys.readouterr().out
    assert "minecraft:white_wool" in out and "minecraft:red_wool" not in out
    png = tmp_path / "sheet.png"
    assert main(["palette", "preview", "concrete", "-o", str(png)]) == 0
    assert png.exists()


def test_cli_errors(tmp_path, capsys):
    assert main(["convert", str(tmp_path / "missing.obj"), "-q"]) == 1
    assert main(["convert", "--dump-config"]) == 0
    assert main(["convert", "-q"]) == 2
    obj = _cube_obj(tmp_path)
    assert main(["convert", str(obj), "-o", str(tmp_path / "x.xyz"), "-q"]) == 1  # unknown format


def test_config_file_drives_convert(tmp_path):
    _cube_obj(tmp_path)
    cfg = {
        "input": "cube.obj",
        "voxelise": {"size": 7, "multisample": False},
        "voxel_modifiers": [],
        "assign": {"palette": ["minecraft:stone", "minecraft:white_wool"], "smoothness": 0.0},
        "export": {"outputs": [str(tmp_path / "cfg.json")], "json_variant": "uncompressed"},
    }
    p = tmp_path / "project.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["convert", "--config", str(p), "-q"]) == 0
    data = json.loads((tmp_path / "cfg" / "cfg.json").read_text())
    assert isinstance(data, list) and len(data) == 7**3 - 5**3
    assert {d["block_name"] for d in data} <= {"minecraft:stone", "minecraft:white_wool"}
    assert np.all([set(d) == {"x", "y", "z", "block_name"} for d in data[:3]])


def test_palette_cli_finds_user_palettes(capsys):
    from schemgen.userconfig import default_palettes_dir

    d = default_palettes_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "mine.json").write_text('{"version": 1, "include": ["minecraft:stone", "minecraft:dirt"]}')
    assert main(["palette", "show", "mine"]) == 0
    assert "# mine: 2 blocks" in capsys.readouterr().out
    assert main(["palette", "list"]) == 0
    assert "(yours)" in capsys.readouterr().out
