from __future__ import annotations

import numpy as np

from tests.conftest import grid_from
from voxelforge.assign import AssignSettings, BlockMatcher, assign_blocks, face_visibility
from voxelforge.atlas.atlas import ALL_FACES
from voxelforge.constants import FALLABLE_BLOCKS, GRASS_LIKE_BLOCKS
from voxelforge.palette import resolve_palette


def _names(bg):
    return bg.names_at_positions()


def test_pure_red_goes_to_red_family(atlas):
    pal = resolve_palette("all", atlas)
    g = grid_from([[0, 0, 0]], [[1, 0, 0, 1]])
    bg = assign_blocks(g, atlas, pal, AssignSettings(smoothness=0.0))
    assert _names(bg) == ["minecraft:red_concrete"] or "red" in _names(bg)[0]
    assert bg.palette[0] == "minecraft:air" and len(bg.palette) == 2
    np.testing.assert_array_equal(bg.origin, [0, 0, 0])
    assert bg.dims.tolist() == [1, 1, 1]


def test_smoothness_prefers_low_std(atlas):
    pal = resolve_palette("all", atlas)
    rng = np.random.default_rng(0)
    cols = np.concatenate([rng.random((200, 3)), np.ones((200, 1))], axis=1).astype(np.float32)
    coords = np.stack([np.arange(200) * 2, np.zeros(200), np.zeros(200)], axis=1)
    g = grid_from(coords, cols)
    sharp = assign_blocks(g, atlas, pal, AssignSettings(smoothness=0.0))
    smooth = assign_blocks(g, atlas, pal, AssignSettings(smoothness=2.0))

    def mean_std(bg):
        return float(np.mean([atlas.face_std[atlas.index[n]].mean() for n in _names(bg)]))

    assert mean_std(smooth) < 0.5 * mean_std(sharp)


def test_face_visibility_bits(atlas):
    g = grid_from([[0, 0, 0], [0, 1, 0], [1, 0, 0]], [[1, 1, 1, 1]])
    vis = face_visibility(g)
    at = {tuple(c): v for c, v in zip(g.coords.tolist(), vis.tolist(), strict=True)}
    assert at[(0, 1, 0)] == ALL_FACES & ~0b10  # Down hidden
    assert at[(0, 0, 0)] == ALL_FACES & ~0b1 & ~0b100  # Up and North(+x) hidden
    assert at[(1, 0, 0)] == ALL_FACES & ~0b10000  # South(-x) hidden
    # a non-opaque neighbour does not hide a face
    g2 = grid_from([[0, 0, 0], [0, 1, 0]], [[1, 1, 1, 1], [1, 1, 1, 0.5]])
    assert face_visibility(g2)[g2.index_of([[0, 0, 0]])[0]] == ALL_FACES


def test_contextual_averaging_changes_choice(atlas):
    """A voxel whose only exposed face is 'up' should be matched on the top texture alone."""
    pal = resolve_palette(["minecraft:oak_log", "minecraft:oak_planks"], atlas)
    log_top = atlas.face_colours[atlas.index["minecraft:oak_log"]][0]
    # column of 3 with 4 side neighbours around the middle one → middle only shows 'up'? Build a plus
    coords = [[0, 0, 0], [0, 1, 0], [1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1]]
    g = grid_from(coords, [list(log_top)])
    bg = assign_blocks(g, atlas, pal, AssignSettings(smoothness=0.0))
    names = dict(zip(map(tuple, bg.positions().tolist()), _names(bg), strict=True))
    assert names[(0, 1, 0)] == "minecraft:oak_log"


def test_replace_falling_and_fallable(atlas):
    pal = resolve_palette(["minecraft:sand", "minecraft:sandstone"], atlas)
    sand = atlas.colours[atlas.index["minecraft:sand"]]
    g = grid_from([[0, 0, 0], [0, 1, 0]], [list(sand)])
    base = AssignSettings(smoothness=0.0, contextual_averaging=False)
    bg = assign_blocks(g, atlas, pal, base)
    names = dict(zip(map(tuple, bg.positions().tolist()), _names(bg), strict=True))
    assert names[(0, 0, 0)] == "minecraft:sandstone"  # nothing below → replaced
    assert names[(0, 1, 0)] == "minecraft:sand"  # supported → stays
    bg2 = assign_blocks(g, atlas, pal, AssignSettings(fallable="replace_fallable", smoothness=0.0))
    assert set(_names(bg2)) == {"minecraft:sandstone"}
    bg3 = assign_blocks(
        g, atlas, pal, AssignSettings(fallable="do_nothing", smoothness=0.0, contextual_averaging=False)
    )
    assert _names(bg3).count("minecraft:sand") == 2
    assert any("1 blocks will fall" in w for w in bg3.warnings)
    assert "minecraft:sand" in FALLABLE_BLOCKS


def test_grass_like_under_opaque_is_replaced(atlas):
    assert "minecraft:podzol" in GRASS_LIKE_BLOCKS and atlas.has("minecraft:podzol")
    pal = resolve_palette(["minecraft:podzol", "minecraft:dirt"], atlas)
    podzol = atlas.colours[atlas.index["minecraft:podzol"]]
    g = grid_from([[0, 0, 0], [0, 1, 0]], [list(podzol)])
    bg = assign_blocks(g, atlas, pal, AssignSettings(smoothness=0.0, contextual_averaging=False))
    names = dict(zip(map(tuple, bg.positions().tolist()), _names(bg), strict=True))
    assert names[(0, 1, 0)] == "minecraft:podzol"
    assert names[(0, 0, 0)] == "minecraft:dirt"


def test_memo_matches_direct(atlas):
    pal = resolve_palette("colourful", atlas)
    m = BlockMatcher(atlas, atlas.index_of(pal.blocks), 0.2, 1.0)
    rng = np.random.default_rng(1)
    cols = np.concatenate([rng.random((3000, 3)), np.ones((3000, 1))], axis=1).astype(np.float32)
    cols[1000:] = cols[:2000]  # duplicates exercise the memo
    fv = rng.integers(0, 64, 3000)
    np.testing.assert_array_equal(m.match_memo(cols, fv), m.match(cols, fv))


def test_palette_order_is_first_use_and_voxel_colours_kept(atlas):
    pal = resolve_palette("all", atlas)
    g = grid_from([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[1, 1, 1, 1], [0, 0, 0, 1], [1, 1, 1, 1]])
    bg = assign_blocks(g, atlas, pal, AssignSettings(smoothness=0.0))
    assert bg.palette[1] == bg.names_at_positions()[0]
    assert len(bg.palette) == 3
    assert bg.voxel_colours is not None and bg.voxel_colours.shape == (3, 4)
    cols = bg.colour_at_positions()
    np.testing.assert_allclose(cols[1], [0, 0, 0, 1])


def test_empty_grid(atlas):
    from voxelforge.voxelgrid import VoxelGrid

    bg = assign_blocks(VoxelGrid.empty(), atlas, resolve_palette("all", atlas))
    assert bg.count == 0 and bg.palette == ["minecraft:air"]
