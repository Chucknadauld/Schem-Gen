from __future__ import annotations

import json

import numpy as np

from schemgen.blockgrid import BlockGrid
from schemgen.render import VIEWS, RenderSettings, face_ao, render_view
from schemgen.report import breakdown, build_report, format_count, format_text, write_json, write_text


def _grid():
    blocks = np.zeros((3, 2, 4), dtype=np.int32)
    blocks[0, 0, 0] = 1
    blocks[1, 0, 0] = 2
    blocks[1, 1, 0] = 1
    blocks[2, 0, 3] = 3
    return BlockGrid(
        blocks,
        ["minecraft:air", "minecraft:stone", "minecraft:red_wool", "minecraft:sand"],
        np.zeros(3, np.int32),
    )


def test_ortho_views_sizes_and_content(atlas):
    bg = _grid()
    s = RenderSettings(scale=4, background=(0, 0, 0, 0))
    top = render_view(bg, atlas, "top", s)
    assert top.size == (3 * 4, 4 * 4)
    a = np.asarray(top)
    assert a[0:4, 0:4, 3].min() == 255  # (x=0,z=0) column drawn
    assert a[4:8, 8:12, 3].max() == 0  # empty column transparent
    north = render_view(bg, atlas, "north", s)
    assert north.size == (3 * 4, 2 * 4)
    east = render_view(bg, atlas, "east", s)
    assert east.size == (4 * 4, 2 * 4)
    for v in VIEWS:
        img = render_view(bg, atlas, v, s)
        assert np.asarray(img)[..., 3].max() == 255


def test_top_view_colour_is_atlas_up_face(atlas):
    bg = _grid()
    img = render_view(bg, atlas, "top", RenderSettings(scale=2, ao=False, colours="block"))
    px = np.asarray(img)[0, 0, :3] / 255.0
    expected = atlas.face_colours[atlas.index["minecraft:stone"]][0][:3]
    np.testing.assert_allclose(px, expected, atol=0.02)


def test_textured_views_draw_the_real_texture(atlas):
    bg = _grid()
    # one texel per pixel: the top of the stone block is exactly the stone texture
    img = np.asarray(render_view(bg, atlas, "top", RenderSettings(scale=16, ao=False)))
    cell = img[0:16, 0:16, :3].astype(np.float32) / 255.0
    col, row = atlas.texture_tile("minecraft:block/stone")
    sheet = np.asarray(atlas.sheet(), dtype=np.float32)[..., :3] / 255.0
    tex = sheet[(3 * row + 1) * 16 : (3 * row + 2) * 16, (3 * col + 1) * 16 : (3 * col + 2) * 16]
    np.testing.assert_allclose(cell, tex, atol=1 / 255 + 1e-6)
    assert cell.std() > 0.01  # textured, not a flat colour
    # side faces get vanilla's directional shade: north 0.8 of the texture
    north = np.asarray(render_view(bg, atlas, "north", RenderSettings(scale=16, ao=False)))
    stone_n = north[16:32, 32:48, :3].astype(np.float32) / 255.0  # from the north: x=0 rightmost, y=0 bottom
    np.testing.assert_allclose(stone_n.mean(), tex.mean() * 0.8, atol=0.02)


def test_small_blocks_use_mipmaps(atlas):
    # at 1 px per block the game shows the 1×1 mipmap = the texture's average colour, which is
    # also the colour the block matcher used
    img = np.asarray(render_view(_grid(), atlas, "top", RenderSettings(scale=1, ao=False)))
    expected = atlas.face_colours[atlas.index["minecraft:stone"]][0][:3]
    np.testing.assert_allclose(img[0, 0, :3] / 255.0, expected, atol=0.01)


def test_glass_shows_what_is_behind_it(atlas):
    blocks = np.zeros((1, 1, 2), dtype=np.int32)
    blocks[0, 0, 0] = 1  # red wool at the back (north)
    blocks[0, 0, 1] = 2  # glass in front (south)
    bg = BlockGrid(blocks, ["minecraft:air", "minecraft:red_wool", "minecraft:glass"], np.zeros(3, np.int32))
    img = np.asarray(render_view(bg, atlas, "south", RenderSettings(scale=16, ao=False)))[..., :3]
    red = (img[..., 0].astype(int) - img[..., 2].astype(int)) > 60
    assert red.mean() > 0.5  # most of the glass texture is clear: the wool behind shows through


def test_voxel_colour_mode(atlas):
    bg = _grid()
    bg.voxel_coords = bg.positions()
    bg.voxel_colours = np.tile(np.array([0, 0, 1, 1], np.float32), (bg.count, 1))
    img = render_view(bg, atlas, "top", RenderSettings(scale=2, ao=False, colours="voxel"))
    px = np.asarray(img)[0, 0, :3]
    assert px[2] > 200 and px[0] < 10
    iso = render_view(bg, atlas, "iso", RenderSettings(scale=6, colours="voxel"))
    arr = np.asarray(iso)
    drawn = arr[..., 3] == 255
    assert drawn.any()
    assert arr[drawn][:, 2].mean() > arr[drawn][:, 0].mean()


def test_ao_corner_override():
    occ = np.zeros((5, 5, 5), dtype=bool)
    occ[2, 2, 2] = True  # centre voxel at local (1,1,1)
    occ[1, 3, 2] = True  # edge neighbour (-x, +y)
    occ[2, 3, 1] = True  # edge neighbour (+y, -z)
    local = np.array([[1, 1, 1]])
    t1 = np.array([1, 0, 0])
    t2 = np.array([0, 0, 1])
    ao = face_ao(occ, local, "up", t1, t2, True)[0]  # corners (-,-),(+,-),(-,+),(+,+) over (x,z)
    assert ao[0] == np.float32(1 - 0.2 * 3)  # both edges present → corner assumed → 3
    assert ao[3] == np.float32(1.0)
    assert face_ao(occ, local, "up", t1, t2, False).tolist() == [[1, 1, 1, 1]]


def test_report_math_and_json(tmp_path):
    bg = _grid()
    r = build_report(bg, "t")
    assert r.total_blocks == 4 and r.unique_blocks == 3
    assert r.dims == [3, 2, 4]
    assert r.falling_blocks == 1  # sand at y=0 has nothing below
    rows = {row.name: row for row in r.rows}
    assert rows["minecraft:stone"].count == 2
    assert rows["minecraft:stone"].stacks == round(2 / 64, 2)
    big = BlockGrid(
        np.ones((12, 12, 12), np.int32), ["minecraft:air", "minecraft:stone"], np.zeros(3, np.int32)
    )
    assert build_report(big).rows[0].shulkers == 1.0  # 1728 blocks
    text = format_text(r, top=2)
    assert "stone" in text and "1 more" in text and "Total: 4 blocks (4 blocks)" in text
    assert breakdown(2000) == (1, 4, 16) and format_count(2000) == "1 shulker, 4 stacks, 16 blocks"
    assert (
        format_count(1728) == "1 shulker"
        and format_count(130) == "2 stacks, 2 blocks"
        and format_count(0) == "0 blocks"
    )
    assert (write_text(r, tmp_path / "r.txt")).read_text().startswith("t: 3 wide x 2 tall x 4 long")
    p = write_json(r, tmp_path / "r.json")
    data = json.loads(p.read_text())
    assert data["blocks"]["minecraft:stone"] == 2 and data["total_blocks"] == 4
