from __future__ import annotations

import zipfile

import nbtlib
import numpy as np
import pytest

from voxelforge.blockgrid import BlockGrid
from voxelforge.exporters import export_blocks, load_blocks
from voxelforge.exporters.mcfunction import command_block_chunks, commands_for, greedy_boxes, pack_format_for
from voxelforge.exporters.nbt_structure import tiles
from voxelforge.exporters.schematic_legacy import legacy_block_ids
from voxelforge.render import RenderSettings, render_slice, render_slices


@pytest.fixture
def grid() -> BlockGrid:
    rng = np.random.default_rng(2)
    blocks = rng.integers(0, 4, size=(6, 5, 7), dtype=np.int32)
    return BlockGrid(
        blocks,
        ["minecraft:air", "minecraft:stone", "minecraft:sand", "minecraft:oak_planks"],
        np.zeros(3, np.int32),
    )


def test_legacy_schematic_roundtrip_and_warning(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "old.schematic")
    root = nbtlib.load(p)
    assert root.root_name == "Schematic" and str(root["Materials"]) == "Alpha"
    assert (int(root["Width"]), int(root["Height"]), int(root["Length"])) == (6, 5, 7)
    assert len(root["Blocks"]) == grid.volume
    back = load_blocks(p)
    assert back == grid
    assert len(legacy_block_ids()) == 277
    weird = BlockGrid(
        np.ones((2, 1, 1), np.int32), ["minecraft:air", "minecraft:sculk"], np.zeros(3, np.int32)
    )
    export_blocks(weird, tmp_path / "weird.schematic")
    assert any("2 blocks (1 unique) are not supported by the .schematic format" in w for w in weird.warnings)
    assert set(load_blocks(tmp_path / "weird.schematic").names_at_positions()) == {"minecraft:stone"}


def test_structure_nbt_single_and_tiled(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "s.nbt", mc_version="1.20.1")
    root = nbtlib.load(p)
    assert [int(v) for v in root["size"]] == [6, 5, 7]
    assert int(root["DataVersion"]) == 3465
    assert len(root["blocks"]) == grid.count  # air omitted
    assert load_blocks(p) == grid
    big = BlockGrid(
        np.ones((100, 10, 50), np.int32), ["minecraft:air", "minecraft:stone"], np.zeros(3, np.int32)
    )
    assert len(tiles(big)) == 3 * 1 * 2
    export_blocks(big, tmp_path / "big.nbt")
    files = sorted(tmp_path.glob("big_x*_y*_z*.nbt"))
    assert len(files) == 6 and not (tmp_path / "big.nbt").exists()
    assert any("6 tiles" in w for w in big.warnings)
    t = load_blocks(files[-1])
    assert t.dims.tolist() == [4, 10, 2]  # last tile: 100 = 2×48 + 4, 50 = 48 + 2
    export_blocks(big, tmp_path / "one.nbt", tile=False)
    assert (tmp_path / "one.nbt").exists()


def test_greedy_boxes_and_commands():
    cube = np.ones((4, 4, 4), dtype=np.int32)
    boxes = greedy_boxes(cube)
    assert boxes == [(0, 0, 0, 3, 3, 3, 1)]
    mixed = np.ones((4, 4, 4), dtype=np.int32)
    mixed[0, 0, 0] = 2
    boxes = greedy_boxes(mixed)
    assert sum((b[3] - b[0] + 1) * (b[4] - b[1] + 1) * (b[5] - b[2] + 1) for b in boxes) == 64
    assert len(boxes) <= 4
    bg = BlockGrid(
        mixed, ["minecraft:air", "minecraft:stone", "minecraft:oak_log_horizontal"], np.zeros(3, np.int32)
    )
    cmds = commands_for(bg)
    assert cmds[0] == "setblock ~0 ~0 ~0 minecraft:oak_log[axis=x]"
    assert all(c.startswith(("fill ~", "setblock ~")) for c in cmds)
    huge = np.ones((40, 40, 40), dtype=np.int32)
    assert all(
        "fill" in c
        for c in commands_for(BlockGrid(huge, ["minecraft:air", "minecraft:stone"], np.zeros(3, np.int32)))
    )
    big_cmds = commands_for(BlockGrid(huge, ["minecraft:air", "minecraft:stone"], np.zeros(3, np.int32)))
    assert len(big_cmds) == 2  # 64,000 blocks split into two fills under the 32,768 limit


def test_mcfunction_datapack_and_command_blocks(tmp_path, grid):
    p = export_blocks(
        grid, tmp_path / "build.mcfunction", datapack=tmp_path / "pack", namespace="vf", mc_version="1.21"
    )
    lines = p.read_text().splitlines()
    assert lines and sum(1 for ln in lines if ln.startswith("fill")) + sum(
        1 for ln in lines if ln.startswith("setblock")
    ) == len(lines)
    assert (tmp_path / "pack" / "pack.mcmeta").exists()
    assert (tmp_path / "pack" / "data" / "vf" / "function" / "build.mcfunction").read_text() == p.read_text()
    export_blocks(
        grid, tmp_path / "old.mcfunction", datapack=tmp_path / "pack_old", mc_version="1.20.1", max_commands=3
    )
    fdir = tmp_path / "pack_old" / "data" / "voxelforge" / "functions"
    parts = sorted(fdir.glob("old_*.mcfunction"))
    assert len(parts) >= 2
    assert (fdir / "old.mcfunction").read_text().splitlines()[0] == "function voxelforge:old_1"
    assert pack_format_for("1.20.1") == 15 and pack_format_for("1.21") == 48
    z = export_blocks(grid, tmp_path / "cmds.zip")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        assert "README.txt" in names and "commands_1.txt" in names
        assert zf.read("commands_1.txt").decode().splitlines() == lines
    chunks = command_block_chunks(["a" * 20000, "b" * 20000, "c" * 5])
    assert len(chunks) == 2 and chunks[1].count("\n") == 1


def test_glb_needs_atlas_sheet(tmp_path, grid):
    with pytest.raises(ValueError, match="atlas"):
        export_blocks(grid, tmp_path / "x.glb")


def test_slices(tmp_path, atlas, grid):
    paths = render_slices(grid, atlas, tmp_path, "g", RenderSettings(scale=5), ghost=True)
    assert len(paths) == 5 and all(p.exists() for p in paths)
    assert paths[0].parent.name == "g_slices"
    img = render_slice(grid, atlas, 1, RenderSettings(scale=5, background=(0, 0, 0, 255)), ghost=False)
    assert img.size == (6 * 5 + 30, 7 * 5 + 30)
    # a cell that is empty on layer 1 but filled on layer 0 is tinted only when ghost is on
    empty_above = [
        (x, z) for x in range(6) for z in range(7) if grid.blocks[x, 1, z] == 0 and grid.blocks[x, 0, z] != 0
    ]
    x, z = empty_above[0]
    px = (30 + x * 5 + 2, 30 + z * 5 + 2)
    plain = np.asarray(img)[px[1], px[0]]
    ghosted = np.asarray(
        render_slice(grid, atlas, 1, RenderSettings(scale=5, background=(0, 0, 0, 255)), ghost=True)
    )[px[1], px[0]]
    assert tuple(plain) == (0, 0, 0) and tuple(ghosted) != (0, 0, 0)
