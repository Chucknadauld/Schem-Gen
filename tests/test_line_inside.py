from __future__ import annotations

import numpy as np

from schemgen.blockgrid import BlockGrid
from schemgen.config import Config
from schemgen.modifiers import ModifierContext, apply_block_modifiers
from schemgen.studio import DEFAULT_SETTINGS, settings_from_config, settings_to_config

OBI, CRY = "minecraft:obsidian", "minecraft:crying_obsidian"


def _box(n: int = 8, hole: bool = False) -> BlockGrid:
    b = np.ones((n, n, n), dtype=np.int32)
    b[1:-1, 1:-1, 1:-1] = 0  # a hollow box, walls one block thick
    if hole:
        b[n // 2, n // 2, 0] = 0  # a one-block hole in the front wall
    return BlockGrid(b, ["minecraft:air", OBI], np.zeros(3, dtype=np.int32))


def test_lines_the_inside_with_one_layer():
    out = apply_block_modifiers(_box(), [{"line_inside": {"block": "crying_obsidian"}}], ModifierContext())
    counts = dict(out.counts())
    assert counts[OBI] == 8**3 - 6**3  # the shell is untouched
    assert counts[CRY] == 6**3 - 4**3  # one layer just inside it
    assert out.blocks[4, 4, 4] == 0  # the middle stays empty
    two = apply_block_modifiers(_box(), [{"line_inside": {"block": CRY, "layers": 2}}], ModifierContext())
    assert dict(two.counts())[CRY] == 6**3 - 2**3


def test_small_holes_are_bridged_and_nothing_goes_outside():
    out = apply_block_modifiers(_box(hole=True), [{"line_inside": {"block": CRY}}], ModifierContext())
    assert dict(out.counts())[CRY] > 100 and out.blocks.shape == (8, 8, 8)
    solid = BlockGrid(np.ones((5, 5, 5), dtype=np.int32), ["minecraft:air", OBI], np.zeros(3, dtype=np.int32))
    same = apply_block_modifiers(solid, [{"line_inside": {"block": CRY}}], ModifierContext())
    assert CRY not in dict(same.counts()) and same.warnings


def test_studio_round_trip():
    cfg = settings_to_config(dict(DEFAULT_SETTINGS, inner_layer="crying_obsidian"), Config())
    assert {"line_inside": {"block": CRY}} in cfg.block_modifiers
    assert settings_from_config(cfg)["inner_layer"] == CRY
    assert not any(
        "line_inside" in str(m) for m in settings_to_config(dict(DEFAULT_SETTINGS), Config()).block_modifiers
    )
