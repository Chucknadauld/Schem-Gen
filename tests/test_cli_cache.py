from __future__ import annotations

import json

import yaml

from schemgen.cli import main
from schemgen.config import Config
from schemgen.exporters import load_blocks
from schemgen.pipeline import block_cache_key, cache_paths, run, voxel_cache_key
from tests.conftest import CUBE_TRIS, CUBE_VERTS, write_obj


def _cube_obj(tmp_path):
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / "cube.obj", CUBE_VERTS.tolist(), faces)


def test_cache_roundtrip(tmp_path):
    obj = _cube_obj(tmp_path)
    cfg = Config.from_dict(
        {
            "input": str(obj),
            "voxelise": {"size": 7, "multisample": False},
            "assign": {"palette": "wool", "smoothness": 0.0},
            "export": {"outputs": [str(tmp_path / "o" / "cube.litematic")]},
            "cache": True,
        }
    )
    first = run(cfg, progress=False)
    assert first.cached == []
    vox, blk = cache_paths(cfg)
    assert vox.exists() and blk.exists() and vox.with_suffix(".npz.key").exists()
    second = run(cfg, progress=False)
    assert second.cached == ["voxels", "blocks"]
    assert second.blocks == first.blocks
    # changing an assign setting invalidates only the block cache
    cfg.assign.palette = "concrete"
    assert block_cache_key(cfg) != block_cache_key(
        Config.from_dict({**cfg.to_dict(), "assign": {"palette": "wool"}})
    )
    third = run(cfg, progress=False)
    assert third.cached == ["voxels"]
    assert all(n.endswith("_concrete") for n in third.blocks.palette[1:])
    # touching the input invalidates the voxel cache
    k1 = voxel_cache_key(cfg)
    obj.write_text(obj.read_text() + "\n")
    import os
    import time

    os.utime(obj, (time.time() + 5, time.time() + 5))
    assert voxel_cache_key(cfg) != k1


def test_cli_new_flags(tmp_path, capsys):
    obj = _cube_obj(tmp_path)
    out = tmp_path / "o" / "cube.litematic"
    rc = main(
        [
            "convert", str(obj), "-o", str(out), "-o", str(out.with_suffix(".mcfunction")),
            "-o", str(out.with_suffix(".nbt")), "-o", str(out.with_suffix(".schematic")),
            "--size", "7", "--no-multisample", "--algorithm", "ncrb", "--palette", "greys-and-blacks",
            "--vmod", "kmeans:clusters=2", "--bmod", "merge_rare:min_count=1",
            "--datapack", str(tmp_path / "pack"), "--slices", "--ghost", "--cache", "-q",
        ]
    )  # fmt: skip
    assert rc == 0
    run = out.parent / "cube"
    for ext in (".litematic", ".mcfunction", ".nbt", ".schematic"):
        assert (run / f"cube{ext}").exists()
    assert (tmp_path / "pack" / "pack.mcmeta").exists()
    slices = sorted((run / "slices").glob("*.png"))
    assert len(slices) == load_blocks(run / "cube.litematic").dims[1]
    assert (run / "cache_voxels.npz").exists()
    text = capsys.readouterr().out
    assert "mcfunction:" in text
    rc = main(
        [
            "convert", str(obj), "-o", str(out), "--size", "7", "--no-multisample", "--algorithm", "ncrb",
            "--palette", "greys-and-blacks", "--vmod", "kmeans:clusters=2",
            "--bmod", "merge_rare:min_count=1", "--cache", "-q",
        ]
    )  # fmt: skip
    assert rc == 0 and "From cache: voxels, blocks" in capsys.readouterr().out


def test_generate_command(tmp_path, capsys):
    script = tmp_path / "bar.py"
    script.write_text(
        "def apply(vx, ctx):\n"
        "    for x in range(6):\n"
        "        for y in range(2):\n"
        "            vx.set((x, y, 0), (200, 30, 30))\n"
    )
    out = tmp_path / "bar.litematic"
    rc = main(
        ["generate", "--script", str(script), "-o", str(out), "--palette", "wool", "--no-default-vmods", "-q"]
    )
    out = tmp_path / "bar" / "bar.litematic"
    assert rc == 0 and out.exists()
    bg = load_blocks(out)
    assert bg.count == 12 and set(bg.names_at_positions()) == {"minecraft:red_wool"}
    block_script = tmp_path / "blocks.py"
    block_script.write_text(
        "def apply(bl, ctx):\n"
        "    bl.set((0, 0, 0), 'minecraft:stone')\n"
        "    bl.set((0, 1, 0), 'minecraft:glass')\n"
    )
    rc = main(
        ["generate", "--script", str(block_script), "--kind", "block", "-o", str(tmp_path / "b.schem"), "-q"]
    )
    assert rc == 0 and load_blocks(tmp_path / "b" / "b.schem").count == 2


def test_dump_config_has_new_keys(capsys):
    assert main(["convert", "x.obj", "--slices", "--datapack", "dp", "--lighting", "--dump-config"]) == 0
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert (
        cfg["render"]["slices"] is True
        and cfg["export"]["datapack"] == "dp"
        and cfg["assign"]["lighting"] is True
    )
    assert json.dumps(cfg)  # serialisable


def test_install_flag(tmp_path, capsys):
    obj = _cube_obj(tmp_path)
    target = tmp_path / "schematics"
    args = ["convert", str(obj), "-o", str(tmp_path / "o" / "c"), "--size", "5", "--no-multisample", "-q",
            "--install", "--install-dir", str(target)]  # fmt: skip
    assert main(args) == 0 and (target / "c.litematic").exists()
    assert "Copied into Minecraft" in capsys.readouterr().out
    assert main(args) == 0 and "already exists; add --force" in capsys.readouterr().out
    assert main(args + ["--force"]) == 0 and "Copied into Minecraft" in capsys.readouterr().out
