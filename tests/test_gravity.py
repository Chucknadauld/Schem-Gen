"""No gravity block (sand, gravel, concrete powder, …) may ever end up over air."""

from __future__ import annotations

import numpy as np

from schemgen.assign import AssignSettings, assign_blocks
from schemgen.config import Config
from schemgen.constants import FALLABLE_BLOCKS
from schemgen.gravity import falling_mask, support_falling
from schemgen.modifiers import ModifierContext, apply_block_modifiers
from schemgen.palette import Palette, resolve_palette
from schemgen.pipeline import stage_block_modifiers
from tests.conftest import grid_from

POWDER = "minecraft:yellow_concrete_powder"
CONCRETE = "minecraft:yellow_concrete"
WOOL = "minecraft:yellow_wool"
STONE = "minecraft:stone"


def _column_and_ledge(atlas, name):
    """A 3-high column at x=0 plus a block sticking out at x=1, y=2 (air below it)."""
    col = atlas.colours[atlas.index[name]]
    coords = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 2, 0]]
    return grid_from(coords, [list(col)] * 4)


def _as_all(bg, name):
    """Force every block in the grid to `name` (what a careless modifier could do)."""
    return apply_block_modifiers(bg, [{"replace": {"from": "*", "to": name}}], ModifierContext())


def test_support_falling_replaces_only_hanging_blocks(atlas):
    pal = Palette("p", [POWDER, CONCRETE, WOOL])
    s = AssignSettings()
    bg = _as_all(assign_blocks(_column_and_ledge(atlas, CONCRETE), atlas, pal, s), POWDER)
    assert int(falling_mask(bg).sum()) == 2  # bottom of the column and the ledge
    out = support_falling(bg, atlas, pal, s)
    assert not falling_mask(out).any() and out.count == bg.count
    names = [out.palette[i] for i in out.blocks[0, :, 0]]
    assert names[0] != POWDER and names[1] == POWDER and names[2] == POWDER  # supported ones stay
    assert out.palette[out.blocks[1, 2, 0]] not in FALLABLE_BLOCKS
    assert any("gravity: replaced 2" in w for w in out.warnings)


def test_support_falling_respects_stock_and_policies(atlas):
    pal = Palette("p", [POWDER, CONCRETE, WOOL], stock={CONCRETE: 1, WOOL: 100})
    bg = _as_all(assign_blocks(_column_and_ledge(atlas, CONCRETE), atlas, pal, AssignSettings()), POWDER)
    out = support_falling(bg, atlas, pal, AssignSettings(smoothness=0.0))
    c = dict(out.counts())
    assert not falling_mask(out).any() and c.get(CONCRETE, 0) <= 1
    everything = support_falling(bg, atlas, pal, AssignSettings(fallable="replace_fallable"))
    assert not any(n in FALLABLE_BLOCKS for n in everything.palette)
    assert support_falling(bg, atlas, pal, AssignSettings(fallable="do_nothing")) is bg


def test_support_falling_with_only_gravity_blocks_still_holds(atlas):
    pal = Palette("p", [POWDER])
    bg = _as_all(assign_blocks(_column_and_ledge(atlas, CONCRETE), atlas, pal, AssignSettings()), POWDER)
    out = support_falling(bg, atlas, pal, AssignSettings())
    assert not falling_mask(out).any()


def test_merge_rare_never_hangs_a_gravity_block(atlas):
    # 30 powder resting on a stone floor, plus 2 wool blocks floating beside the column top:
    # powder is the nearest remaining colour, but merging the wool into it would leave it on air
    powder = atlas.colours[atlas.index[POWDER]]
    stone = atlas.colours[atlas.index[STONE]]
    wool = atlas.colours[atlas.index[WOOL]]
    coords = [[x, 0, 0] for x in range(30)] + [[x, 1, 0] for x in range(30)] + [[40, 5, 0], [41, 5, 0]]
    cols = [list(stone)] * 30 + [list(powder)] * 30 + [list(wool)] * 2
    pal = Palette("p", [POWDER, STONE, WOOL])
    bg = assign_blocks(grid_from(coords, cols), atlas, pal, AssignSettings(smoothness=0.0))
    assert dict(bg.counts()) == {STONE: 30, POWDER: 30, WOOL: 2}
    merged = apply_block_modifiers(bg, ["merge_rare:min_count=5"], ModifierContext(atlas=atlas, palette=pal))
    assert WOOL not in merged.palette and not falling_mask(merged).any()


def test_pipeline_never_leaves_a_falling_block(atlas):
    """Whatever the block modifiers do, the block stage ends with nothing hanging."""
    rng = np.random.default_rng(0)
    coords = np.unique(rng.integers(0, 8, size=(300, 3)), axis=0).tolist()
    cols = rng.random((len(coords), 4)).tolist()
    pal = resolve_palette("all", atlas)
    cfg = Config()
    s = AssignSettings()
    bg = assign_blocks(grid_from(coords, [c[:3] + [1.0] for c in cols]), atlas, pal, s)
    cfg.block_modifiers = [
        {"replace": {"from": "minecraft:*", "to": "minecraft:sand"}},
        "merge_rare:min_count=50",
    ]
    out = stage_block_modifiers(bg, cfg, atlas, pal)
    assert out.count == bg.count and not falling_mask(out).any()
