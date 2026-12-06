"""The touch-up brush: hand edits (paint / add / remove) as the `touch_up` block step."""

from __future__ import annotations

import numpy as np
import pytest

from schemgen.blockgrid import AIR, BlockGrid
from schemgen.config import Config
from schemgen.modifiers import apply_block_modifiers
from schemgen.palette import resolve_palette
from schemgen.pipeline import stage_block_modifiers
from schemgen.studio import settings_from_config, settings_to_config, touchups_from

STONE, WOOL, SAND = "minecraft:stone", "minecraft:white_wool", "minecraft:sand"


def _wall(origin=(10, 0, 5)) -> BlockGrid:
    """A 3 wide × 3 tall × 1 deep stone wall at `origin` (world coordinates)."""
    coords = [(origin[0] + x, origin[1] + y, origin[2]) for x in range(3) for y in range(3)]
    return BlockGrid.from_sparse(coords, [STONE] * len(coords))


def _at(bg: BlockGrid, x: int, y: int, z: int) -> str:
    p = np.array([x, y, z]) - bg.origin
    if (p < 0).any() or (p >= bg.blocks.shape).any():
        return AIR
    return bg.palette[int(bg.blocks[p[0], p[1], p[2]])]


def test_paint_add_and_remove_in_world_coordinates():
    bg = _wall()
    out = apply_block_modifiers(bg, [{"touch_up": {"cells": [
        [11, 1, 5, WOOL, "paint"],          # an existing block changes
        [11, 1, 9, WOOL, "paint"],          # painting air does nothing
        [10, 0, 5, "x", "remove"],          # a block goes
        [12, 3, 5, WOOL, "add"],            # a block on top: the grid grows
        [11, 1, 5, STONE, "add"],           # adding where a block is does nothing
        [12, 2, 5, "white_wool", "paint"],  # names without minecraft: are fine
    ]}}])  # fmt: skip
    assert _at(out, 11, 1, 5) == WOOL and _at(out, 11, 1, 9) == AIR
    assert _at(out, 10, 0, 5) == AIR and _at(out, 12, 3, 5) == WOOL and _at(out, 12, 2, 5) == WOOL
    assert tuple(out.dims) == (3, 4, 1) and out.count == 9
    assert _at(bg, 11, 1, 5) == STONE  # the input is untouched


def test_touchups_scale_with_the_model_size():
    big = BlockGrid.from_sparse([(x, y, 0) for x in range(-6, 7) for y in range(-6, 7)], [STONE] * 169)
    # painted at size 7 on block (2, 2): at size 13 (twice the spacing) it covers that block's whole patch
    out = apply_block_modifiers(
        big, [{"touch_up": {"size": 7, "current_size": 13, "cells": [[2, 2, 0, WOOL]]}}]
    )
    painted = {(x, y) for x in range(-6, 7) for y in range(-6, 7) if _at(out, x, y, 0) == WOOL}
    assert (4, 4) in painted and 1 <= len(painted) <= 9
    assert all(3 <= x <= 5 and 3 <= y <= 5 for x, y in painted)
    # edits made at different sizes each scale from their own size
    mixed = apply_block_modifiers(
        big,
        [
            {
                "touch_up": {
                    "current_size": 13,
                    "cells": [[2, 2, 0, WOOL, "paint", 7], [-5, -5, 0, SAND, "paint", 13]],
                }
            }
        ],
    )
    assert _at(mixed, 4, 4, 0) == WOOL and _at(mixed, -5, -5, 0) == SAND


def test_bad_cells_are_refused():
    with pytest.raises(ValueError):
        apply_block_modifiers(_wall(), [{"touch_up": {"cells": [[1, 2, STONE]]}}])
    with pytest.raises(ValueError):
        apply_block_modifiers(_wall(), [{"touch_up": {"cells": [[10, 0, 5, STONE, "smudge"]]}}])


def test_touchups_win_over_automatic_steps_but_never_hang_sand(atlas):
    cfg = Config()
    cfg.block_modifiers = [
        {"replace": {"from": STONE, "to": "minecraft:cobblestone"}},
        {"touch_up": {"cells": [[11, 1, 5, WOOL], [12, 3, 5, SAND, "add"], [11, 2, 5, SAND]]}},
    ]
    pal = resolve_palette(["minecraft:cobblestone", WOOL, SAND, STONE], atlas)
    out = stage_block_modifiers(_wall(), cfg, atlas, pal)
    assert _at(out, 11, 1, 5) == WOOL  # painted after the replace step
    assert _at(out, 10, 0, 5) == "minecraft:cobblestone"
    assert _at(out, 11, 2, 5) == SAND  # sand with a block under it stays
    assert _at(out, 12, 3, 5) == SAND  # sand added on top of a block is supported, so it stays
    # sand painted over air must be swapped by the gravity check that runs after touch-ups
    cfg.block_modifiers = [{"touch_up": {"cells": [[11, 0, 5, "x", "remove"], [11, 1, 5, SAND]]}}]
    hung = stage_block_modifiers(_wall(), cfg, atlas, pal)
    assert _at(hung, 11, 1, 5) not in (SAND, AIR)


def test_studio_settings_keep_touchups():
    s = settings_from_config(Config())
    assert s["touchups"] == {"size": 0, "cells": []}
    s["touchups"] = {"size": 80, "cells": [[1, 2, 3, WOOL, "paint"], [4, 5, 6, AIR, "remove"]]}
    cfg = settings_to_config(s, Config())
    assert touchups_from(cfg) == s["touchups"]
    assert settings_from_config(Config.from_dict(cfg.to_dict()))["touchups"] == s["touchups"]
    s["touchups"] = {"size": 80, "cells": []}
    assert not any("touch_up" in m for m in settings_to_config(s, cfg).block_modifiers if isinstance(m, dict))
