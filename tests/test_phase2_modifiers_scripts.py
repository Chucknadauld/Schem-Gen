from __future__ import annotations

import json

import numpy as np
import pytest

from tests.conftest import grid_from
from voxelforge.assign import AssignSettings, assign_blocks
from voxelforge.blockgrid import BlockGrid
from voxelforge.modifiers import (
    ModifierContext,
    apply_block_modifiers,
    apply_voxel_modifiers,
    parse_modifier_string,
)
from voxelforge.modifiers.voxel.colour_ops import influence_radius, load_colour_list, write_colour_list
from voxelforge.palette import resolve_palette
from voxelforge.scripting import (
    BlocksAPI,
    ScriptContext,
    VoxelsAPI,
    generate_voxels,
    run_block_script,
    run_voxel_script,
)


def _rgb_grid():
    coords = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
    cols = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0.9, 0.1, 0.1, 1]]
    return grid_from(coords, cols)


def test_parse_vector_params():
    assert parse_modifier_string("translate:offset=1,2,3") == {"translate": {"offset": [1, 2, 3]}}
    assert parse_modifier_string("crop:min=0,0,0,max=5,5,5") == {"crop": {"min": [0, 0, 0], "max": [5, 5, 5]}}
    assert parse_modifier_string("rotate90:axis=y,times=2") == {"rotate90": {"axis": "y", "times": 2}}


def test_palette_snap_list_and_file(tmp_path):
    g = _rgb_grid()
    out = apply_voxel_modifiers(g, [{"palette_snap": {"colours": ["#ff0000", "#0000ff"]}}])
    np.testing.assert_allclose(out.colours[:, :3], [[1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0]], atol=1e-6)
    f = write_colour_list(np.array([[0, 1, 0], [0, 0, 1]]), tmp_path / "c.txt")
    assert f.read_text().split() == ["#00ff00", "#0000ff"]
    np.testing.assert_allclose(load_colour_list(f), [[0, 1, 0], [0, 0, 1]])
    (tmp_path / "c.json").write_text(json.dumps(["#00ff00"]))
    out2 = apply_voxel_modifiers(g, [{"palette_snap": {"file": str(tmp_path / "c.json")}}])
    assert len(np.unique(out2.colours[:, :3], axis=0)) == 1


def test_kmeans_and_median_cut_reduce_unique_colours():
    rng = np.random.default_rng(3)
    cols = np.concatenate([rng.random((500, 3)), np.ones((500, 1))], 1).astype(np.float32)
    coords = np.stack([np.arange(500), np.zeros(500), np.zeros(500)], 1)
    g = grid_from(coords, cols)
    km = apply_voxel_modifiers(g, ["kmeans:clusters=6,seed=1"])
    assert len(np.unique(km.colours[:, :3], axis=0)) == 6
    km2 = apply_voxel_modifiers(g, ["kmeans:clusters=6,seed=1"])
    np.testing.assert_array_equal(km.colours, km2.colours)  # deterministic
    mc = apply_voxel_modifiers(g, [{"median_cut": {"count": 8}}])
    assert len(np.unique(mc.colours[:, :3], axis=0)) == 8
    assert np.array_equal(mc.coords, g.coords)


def test_remap_modes():
    g = _rgb_grid()
    mappings = [
        {"from": "#ff0000", "to": "#0000ff", "influence": 1},
        {"from": "#0000ff", "to": "#00ff00", "influence": 1},
    ]
    stacked = apply_voxel_modifiers(g, [{"remap": {"mode": "stacked", "mappings": mappings}}])
    np.testing.assert_allclose(stacked.colours[0, :3], [0, 1, 0])  # red → blue → green
    closest = apply_voxel_modifiers(g, [{"remap": {"mode": "closest", "mappings": mappings}}])
    np.testing.assert_allclose(closest.colours[0, :3], [0, 0, 1])  # converted once
    np.testing.assert_allclose(closest.colours[3, :3], [0.9, 0.1, 0.1])  # influence 1 = exact only
    wide = apply_voxel_modifiers(
        g, [{"remap": {"mappings": [{"from": "#ff0000", "to": "#ffffff", "influence": 20}]}}]
    )
    np.testing.assert_allclose(wide.colours[3, :3], [1, 1, 1])  # the near-red voxel is within range
    assert influence_radius(1) == 0 and influence_radius(100) == pytest.approx(255 * 3**0.5)


def test_noise_is_seeded_and_bounded():
    coords = [[x, y, z] for x in range(4) for y in range(2) for z in range(3)]
    g = grid_from(coords, [[0.5, 0.5, 0.5, 1]])
    a = apply_voxel_modifiers(g, ["noise:scale=0.3,magnitude=64,seed=5"])
    b = apply_voxel_modifiers(g, ["noise:scale=0.3,magnitude=64,seed=5"])
    np.testing.assert_array_equal(a.colours, b.colours)
    delta = (a.colours[:, :3] - 0.5) * 255
    assert np.abs(delta).max() <= 64 and np.abs(delta).max() > 0
    np.testing.assert_allclose(delta[:, 0], delta[:, 1])


def test_downsample_or_vs_majority():
    coords = [
        [x, y, z] for x in range(4) for y in range(4) for z in range(4) if x == 0
    ]  # thin wall, 16 voxels in a 4³
    g = grid_from(coords, [[1, 0, 0, 1]])
    by_or = apply_voxel_modifiers(g, ["downsample:factor=2,rule=or"])
    assert by_or.count == 4 and by_or.dims.tolist() == [1, 2, 2]  # thin shell survives
    by_majority = apply_voxel_modifiers(g, ["downsample:factor=2,rule=majority"])
    assert by_majority.count == 0  # 4 of 8 members is not a majority


def test_crop_translate_mirror_rotate():
    g = grid_from([[0, 0, 0], [3, 1, 2]], [[1, 1, 1, 1]])
    assert apply_voxel_modifiers(g, ["crop:min=0,0,0,max=1,1,1"]).coords.tolist() == [[0, 0, 0]]
    t = apply_voxel_modifiers(g, ["translate:offset=1,2,3"])
    assert t.bounds_min.tolist() == [1, 2, 3]
    m = apply_voxel_modifiers(g, ["mirror:axis=x"])
    assert sorted(m.coords.tolist()) == [[0, 1, 2], [3, 0, 0]]
    r = apply_voxel_modifiers(grid_from([[0, 0, 0], [2, 0, 0]], [[1, 1, 1, 1]]), ["rotate90:axis=y,times=1"])
    assert r.dims.tolist() == [1, 1, 3]
    r4 = apply_voxel_modifiers(g, ["rotate90:axis=z,times=4"])
    np.testing.assert_array_equal(r4.coords, g.coords)


def test_block_modifiers(atlas):
    pal = resolve_palette("all", atlas)
    coords = [[i, 0, 0] for i in range(40)]
    cols = [[1, 0, 0, 1]] * 30 + [[1, 1, 1, 1]] * 7 + [[0, 0, 1, 1]] * 3
    bg = assign_blocks(grid_from(coords, cols), atlas, pal, AssignSettings(smoothness=0.0))
    ctx = ModifierContext(atlas=atlas, palette=pal)
    counts = dict(bg.counts())
    red = max(counts, key=lambda k: counts[k])
    rep = apply_block_modifiers(bg, [{"replace": {"from": red, "to": "minecraft:stone"}}], ctx)
    assert dict(rep.counts())["minecraft:stone"] == counts[red] and red not in rep.palette
    gone = apply_block_modifiers(bg, [{"replace": {"from": "*", "to": "minecraft:air"}}], ctx)
    assert gone.count == 0
    res = apply_block_modifiers(bg, [{"restrict": {"allow": ["minecraft:*_wool"]}}], ctx)
    assert all(n.endswith("_wool") for n in res.palette[1:])
    assert res.count == bg.count
    merged = apply_block_modifiers(bg, ["merge_rare:min_count=5"], ctx)
    assert min(c for _, c in merged.counts()) >= 5 and merged.count == bg.count
    assert len(merged.palette) < len(bg.palette)
    assert apply_block_modifiers(bg, ["strip_unsupported"], ctx) == bg  # nothing unsupported in the atlas


def test_voxel_script_api(tmp_path):
    g = grid_from([[0, 0, 0], [1, 0, 0]], [[1, 0, 0, 1], [0, 1, 0, 1]])
    vx = VoxelsAPI(g)
    assert vx.get((0, 0, 0)) == (255, 0, 0) and vx.get((5, 5, 5)) is None
    vx.set((2, 0, 0), (0, 0, 255))
    assert vx.remove((1, 0, 0)) and not vx.remove((1, 0, 0))
    assert sorted(v.pos for v in vx.get_all()) == [(0, 0, 0), (2, 0, 0)]
    seen = []
    vx.for_each(lambda v: seen.append(v.col))
    assert sorted(seen) == [(0, 0, 255), (255, 0, 0)]
    with pytest.raises(TypeError):
        vx.get((0.5, 0, 0))
    with pytest.raises(TypeError):
        vx.set((0, 0, 0), "red")
    coords, cols = vx.as_arrays()
    assert coords.shape == (2, 3) and cols.shape == (2, 4)
    vx.remove_all()
    assert vx.count() == 0
    script = tmp_path / "swap.py"
    script.write_text(
        "def apply(vx, ctx):\n"
        "    for v in vx.get_all():\n"
        "        r, g, b = v.col\n"
        "        vx.set(v.pos, (b, g, r))\n"
        "    vx.set((9, 9, 9), (1, 2, 3))\n"
    )
    out = run_voxel_script(g, script, ScriptContext())
    assert out.count == 3
    np.testing.assert_allclose(out.colours[out.index_of([[0, 0, 0]])[0]][:3], [0, 0, 1])
    via_mod = apply_voxel_modifiers(g, [{"script": {"path": str(script)}}])
    assert via_mod.count == 3


def test_block_script_api_and_generator(tmp_path, atlas):
    bg = BlockGrid.from_sparse([[0, 0, 0], [1, 0, 0]], ["minecraft:stone", "minecraft:red_wool"])
    bl = BlocksAPI(bg, atlas)
    assert bl.get((1, 0, 0)) == "minecraft:red_wool"
    assert bl.set((2, 0, 0), "stone") is True
    assert bl.set((3, 0, 0), "minecraft:not_a_block") is False
    assert bl.remove((0, 0, 0)) and bl.count() == 2
    script = tmp_path / "floor.py"
    script.write_text(
        "def apply(bl, ctx):\n    bl.for_each(lambda b: bl.set(b.pos, 'minecraft:stone'))\n    return bl\n"
    )
    out = run_block_script(bg, script, ScriptContext(atlas=atlas))
    assert set(out.names_at_positions()) == {"minecraft:stone"}
    gen = tmp_path / "heart.py"
    gen.write_text(
        "def apply(vx, ctx):\n"
        "    for x in range(5):\n"
        "        for y in range(3):\n"
        "            vx.set((x, y, 0), (255, 0, 0))\n"
    )
    grid = generate_voxels(gen, ScriptContext())
    assert grid.count == 15 and grid.dims.tolist() == [5, 3, 1]
