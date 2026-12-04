from __future__ import annotations

import json

import numpy as np

from schemgen.assign import AssignSettings, assign_blocks
from schemgen.palette import Palette, resolve_palette
from schemgen.stock import limit_to_stock, palette_from_stash, stash_totals, stock_item
from tests.conftest import grid_from

WHITE = "minecraft:white_concrete"
WOOL = "minecraft:white_wool"
SNOW = "minecraft:snow_block"


def _counts(bg):
    return dict(bg.counts())


def _row(n, colour):
    coords = [[x, 0, 0] for x in range(n)]
    return grid_from(coords, [list(colour)] * n)


def test_under_stock_is_untouched(atlas):
    pal = Palette("p", [WHITE, WOOL], stock={WHITE: 100, WOOL: 100})
    bg = assign_blocks(_row(10, atlas.colours[atlas.index[WHITE]]), atlas, pal, AssignSettings())
    assert limit_to_stock(bg, atlas, pal, AssignSettings()) is bg


def test_overflow_moves_to_next_best_with_stock(atlas):
    pal = Palette("p", [WHITE, WOOL, SNOW], stock={WHITE: 4, WOOL: 3, SNOW: 100})
    s = AssignSettings(smoothness=0.0)
    bg = assign_blocks(_row(20, atlas.colours[atlas.index[WHITE]]), atlas, pal, s)
    assert _counts(bg) == {WHITE: 20}
    out = limit_to_stock(bg, atlas, pal, s)
    c = _counts(out)
    assert c[WHITE] == 4 and c.get(WOOL, 0) <= 3 and sum(c.values()) == 20
    assert any("stock: moved 16 blocks" in w for w in out.warnings)


def test_shortfall_is_reported(atlas):
    pal = Palette("p", [WHITE, WOOL], stock={WHITE: 5, WOOL: 5})
    s = AssignSettings()
    out = limit_to_stock(assign_blocks(_row(14, (1, 1, 1, 1)), atlas, pal, s), atlas, pal, s)
    c = _counts(out)
    assert sum(c.values()) == 14 and min(c.values()) == 5  # fills both stocks, never removes blocks
    assert any("still 4 blocks more than you have" in w for w in out.warnings)


def test_keeps_scarce_block_where_it_matters(atlas):
    # two voxels: one exactly white concrete, one exactly wool-ish; only 1 concrete in stock
    w = atlas.colours[atlas.index[WHITE]]
    wool = atlas.colours[atlas.index[WOOL]]
    g = grid_from([[0, 0, 0], [2, 0, 0]], [list(w), list((w + wool) / 2)])
    pal = Palette("p", [WHITE, WOOL], stock={WHITE: 1})
    s = AssignSettings(smoothness=0.0)
    bg = assign_blocks(g, atlas, pal, s)
    bg = limit_to_stock(bg, atlas, pal, s)
    names = dict(zip(map(tuple, bg.positions().tolist()), bg.names_at_positions(), strict=True))
    assert names[(0, 0, 0)] == WHITE


def test_moves_never_create_falling_blocks(atlas):
    pal = Palette("p", ["minecraft:sandstone", "minecraft:sand", "minecraft:smooth_sandstone"],
                  stock={"minecraft:sandstone": 1})  # fmt: skip
    colour = atlas.colours[atlas.index["minecraft:sandstone"]]
    g = _row(6, colour)  # every block floats
    s = AssignSettings(smoothness=0.0)
    out = limit_to_stock(assign_blocks(g, atlas, pal, s), atlas, pal, s)
    assert "minecraft:sand" not in _counts(out)


def test_horizontal_logs_share_stock(atlas):
    assert stock_item("minecraft:oak_log_horizontal") == "minecraft:oak_log"
    pal = Palette("p", ["minecraft:oak_log", "minecraft:oak_log_horizontal", "minecraft:oak_planks"],
                  stock={"minecraft:oak_log": 3})  # fmt: skip
    s = AssignSettings(smoothness=0.0)
    bg = assign_blocks(_row(10, atlas.colours[atlas.index["minecraft:oak_log"]]), atlas, pal, s)
    c = _counts(limit_to_stock(bg, atlas, pal, s))
    assert c.get("minecraft:oak_log", 0) + c.get("minecraft:oak_log_horizontal", 0) <= 3


def test_stash_export_to_palette(atlas, tmp_path):
    export = {
        "version": 2,
        "dimensions": {
            "minecraft:overworld": [
                {"type": "chest", "items": {"minecraft:obsidian": 64, "minecraft:diamond_pickaxe": 1}},
                {"type": "chest", "items": {"minecraft:obsidian": 10, "minecraft:glass": 500}},
                {"type": "chest", "items": {"minecraft:oak_log": 7}},
            ]
        },
    }
    assert stash_totals(export)["minecraft:obsidian"] == 74
    pal = palette_from_stash(export, atlas, "s")
    assert pal.stock == {"minecraft:obsidian": 74, "minecraft:oak_log": 7, "minecraft:stripped_oak_log": 0}
    assert "minecraft:oak_log_horizontal" in pal.blocks and "minecraft:glass" not in pal.blocks
    p = pal.save(tmp_path)
    assert json.loads(p.read_text())["stock"]["minecraft:obsidian"] == 74
    again = resolve_palette(str(p), atlas)
    assert again.stock == pal.stock and again.blocks == pal.blocks
    assert len(palette_from_stash(export, atlas, "s", min_count=20).blocks) == 1


def test_pipeline_applies_stock(atlas, tmp_path):
    from schemgen.config import Config
    from schemgen.pipeline import stage_block_modifiers

    pal = Palette("p", [WHITE, WOOL], stock={WHITE: 2})
    cfg = Config()
    bg = assign_blocks(_row(8, atlas.colours[atlas.index[WHITE]]), atlas, pal, AssignSettings())
    out = stage_block_modifiers(bg, cfg, atlas, pal)
    assert _counts(out)[WHITE] == 2
    assert np.count_nonzero(out.blocks) == 8


def test_min_per_block_still_holds_after_stock_limits(atlas):
    """The stock step spreads extra blocks onto other types; merge_rare runs again afterwards
    (only into blocks with stock to spare), so no type ends up under min_count or over stock."""
    from schemgen.config import Config
    from schemgen.pipeline import stage_block_modifiers

    white = atlas.colours[atlas.index[WHITE]]
    snow = atlas.colours[atlas.index[SNOW]]
    g = grid_from([[x, 0, 0] for x in range(50)], [list(white)] * 20 + [list(snow)] * 30)
    pal = Palette("p", [WHITE, WOOL, SNOW], stock={WHITE: 18, WOOL: 100, SNOW: 100})
    cfg = Config()
    cfg.assign.smoothness = 0.0
    cfg.block_modifiers = [{"merge_rare": {"min_count": 5}}]
    s = AssignSettings(smoothness=0.0)
    bg = assign_blocks(g, atlas, pal, s)
    assert min(_counts(limit_to_stock(bg, atlas, pal, s)).values()) < 5  # the stock step alone leaves 2
    c = _counts(stage_block_modifiers(bg, cfg, atlas, pal))
    assert min(c.values()) >= 5 and c[WHITE] <= 18 and sum(c.values()) == 50


def test_merge_rare_respects_stock_and_counts_log_variants_together(atlas):
    from schemgen.modifiers import ModifierContext, apply_block_modifiers

    log, side = "minecraft:oak_log", "minecraft:oak_log_horizontal"
    cols = [atlas.colours[atlas.index[n]] for n in (WHITE, WOOL, log, side)]
    g = grid_from([[x, 0, 0] for x in range(19)], [list(cols[0])] * 10 + [list(cols[1])] * 3
                  + [list(cols[2])] * 3 + [list(cols[3])] * 3)  # fmt: skip
    pal = Palette("p", [WHITE, WOOL, log, side], stock={WHITE: 11})
    s = AssignSettings(smoothness=0.0, contextual_averaging=False)
    bg = assign_blocks(g, atlas, pal, s)
    # same colour, so assignment picks one of the pair: turn 3 of them into the other by hand
    one, other = sorted(n for n in bg.palette if n in (log, side)), ({log, side} - set(bg.palette)).pop()
    bg.palette.append(other)
    cells = np.argwhere(bg.blocks == bg.palette.index(one[0]))[:3]
    bg.blocks[tuple(cells.T)] = len(bg.palette) - 1
    assert _counts(bg) == {WHITE: 10, WOOL: 3, log: 3, side: 3}
    ctx = ModifierContext(atlas=atlas, palette=pal)
    c = _counts(apply_block_modifiers(bg, ["merge_rare:min_count=5"], ctx))
    # 3 wool can't go into white concrete (only 1 spare in stock), so it joins the logs instead;
    # the logs count as one item of 6 and stay
    assert c[WHITE] == 10 and WOOL not in c and c[log] + c[side] == 9


SBIRCH, BIRCH = "minecraft:stripped_birch_log", "minecraft:birch_log"


def test_stripped_logs_can_come_from_logs(atlas):
    """2 stripped birch logs + 50 birch logs: 20 stripped-birch blocks fit (strip the logs)."""
    pal = Palette("p", [SBIRCH, BIRCH, "minecraft:pink_concrete"], stock={SBIRCH: 2, BIRCH: 50})
    s = AssignSettings(smoothness=0.0, contextual_averaging=False)
    bg = assign_blocks(_row(20, atlas.colours[atlas.index[SBIRCH]]), atlas, pal, s)
    assert limit_to_stock(bg, atlas, pal, s) is bg


def test_made_from_sharing_never_exceeds_what_you_own(atlas):
    from schemgen.stock import effective_stock, item_counts

    s_col, b_col = atlas.colours[atlas.index[SBIRCH]], atlas.colours[atlas.index[BIRCH]]
    g = grid_from([[x, 0, 0] for x in range(60)], [list(s_col)] * 30 + [list(b_col)] * 30)
    pal = Palette("p", [SBIRCH, BIRCH, WOOL], stock={SBIRCH: 2, BIRCH: 40})
    s = AssignSettings(smoothness=0.0, contextual_averaging=False)
    c = _counts(limit_to_stock(assign_blocks(g, atlas, pal, s), atlas, pal, s))
    assert c.get(BIRCH, 0) <= 40 and c.get(BIRCH, 0) + c.get(SBIRCH, 0) <= 42
    assert c.get(BIRCH, 0) + c.get(SBIRCH, 0) == 42  # and uses all of it
    assert effective_stock({SBIRCH: 2, BIRCH: 40}, {BIRCH: 30}) == {SBIRCH: 12, BIRCH: 30}
    assert effective_stock({SBIRCH: 2}, {}) == {SBIRCH: 2}  # unknown source: no sharing
    assert item_counts(assign_blocks(g, atlas, pal, s))[SBIRCH] == 30


def test_stash_palette_adds_blocks_you_can_make(atlas):
    export = {"dimensions": {"o": [{"items": {"minecraft:jungle_log": 100, "minecraft:quartz_block": 9}}]}}
    pal = palette_from_stash(export, atlas, "s")
    assert "minecraft:stripped_jungle_log" in pal.blocks and "minecraft:smooth_quartz" in pal.blocks
    assert pal.stock["minecraft:stripped_jungle_log"] == 0 and pal.stock["minecraft:jungle_log"] == 100
