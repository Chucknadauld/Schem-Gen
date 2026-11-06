from __future__ import annotations

import json

import numpy as np
import pytest

from schemgen.atlas import FACE_NAMES
from schemgen.atlas.atlas import ALL_FACES
from schemgen.palette import list_presets, palette_from_counts, resolve_palette


def test_atlas_loads_vanilla(atlas):
    assert len(atlas) == 359  # v1's 352 cubes + the bundled extras (anvils, enchanting table, …)
    assert atlas.colours.shape == (359, 4)
    assert atlas.face_colours.shape == (359, 6, 4)
    assert atlas.face_std.shape == (359, 6)
    extras = ("anvil", "chipped_anvil", "damaged_anvil", "enchanting_table", "respawn_anchor", "heavy_core")
    extras += ("ender_chest",)
    assert all(atlas.has(f"minecraft:{x}") for x in extras)
    assert FACE_NAMES == ("up", "down", "north", "east", "south", "west")
    i = atlas.index["minecraft:white_concrete"]
    assert atlas.colours[i][:3].min() > 0.8
    assert atlas.face_std[i].max() < 0.05  # concrete is flat
    j = atlas.index["minecraft:gravel"]
    assert atlas.face_std[j].mean() > atlas.face_std[i].mean()
    assert atlas.sheet_path is not None and atlas.sheet_path.exists()
    assert atlas.has("minecraft:stone") and not atlas.has("minecraft:grass_block")


def test_atlas_contextual_average(atlas):
    i = atlas.index["minecraft:oak_log"]
    col, std = atlas.contextual([i], ALL_FACES)
    np.testing.assert_allclose(col[0], atlas.face_colours[i].mean(axis=0), atol=1e-6)
    col_up, _ = atlas.contextual([i], 0b1)  # Up only
    np.testing.assert_allclose(col_up[0], atlas.face_colours[i][0])
    col_none, std_none = atlas.contextual([i], 0)
    np.testing.assert_allclose(col_none[0], atlas.colours[i])
    assert std_none[0] == 0.0


def test_v1_presets(atlas):
    assert {"all", "colourful", "greyscale", "schematic-friendly"} <= set(list_presets())
    assert len(resolve_palette("all", atlas)) == 309
    assert len(resolve_palette("colourful", atlas)) == 80
    assert len(resolve_palette("greyscale", atlas)) == 49
    sf = resolve_palette("schematic-friendly", atlas)
    assert len(sf) == 183  # 271 valid v1 entries, 88 lack atlas textures
    assert any("88 palette block(s) are missing atlas textures" in w for w in sf.warnings)


def test_new_presets(atlas):
    assert resolve_palette("obsidian-only", atlas).blocks == ["minecraft:obsidian"]
    assert len(resolve_palette("wool", atlas)) == 16
    assert len(resolve_palette("concrete", atlas)) == 16
    terracotta = resolve_palette("terracotta", atlas)
    assert len(terracotta) == 17 and not any("glazed" in b for b in terracotta.blocks)
    cheap = resolve_palette("survival-cheap", atlas)
    assert "minecraft:obsidian" not in cheap and "minecraft:cobblestone" in cheap
    assert not any(b.endswith("_concrete_powder") for b in cheap.blocks)
    for name in ("natural-stone", "greys-and-blacks"):
        assert len(resolve_palette(name, atlas)) > 20


def test_globs_inline_include_exclude(atlas):
    pal = resolve_palette(["minecraft:*_wool", "stone"], atlas, exclude=["minecraft:red_wool"])
    assert len(pal) == 16  # 16 wool - red + stone
    assert "minecraft:stone" in pal and "minecraft:red_wool" not in pal
    assert any("not namespaced" in w for w in pal.warnings)
    pal2 = resolve_palette("obsidian-only", atlas, include=["*_concrete"])
    assert len(pal2) == 17 and pal2.blocks[0] == "minecraft:obsidian"


def test_palette_file_inherit_and_missing(tmp_path, atlas):
    f = tmp_path / "mine.json"
    f.write_text(
        json.dumps(
            {
                "version": 1,
                "name": "mine",
                "inherit": "obsidian-only",
                "include": ["minecraft:*_terracotta", "minecraft:not_a_block"],
                "exclude": ["minecraft:*_glazed_terracotta"],
            }
        )
    )
    pal = resolve_palette(f, atlas)
    assert pal.name == "mine"
    assert pal.blocks[0] == "minecraft:obsidian"
    assert "minecraft:not_a_block" not in pal
    assert any("1 palette block(s) are missing" in w for w in pal.warnings)
    with pytest.raises(FileNotFoundError):
        resolve_palette("does-not-exist", atlas)
    with pytest.raises(ValueError, match="empty"):
        resolve_palette(["minecraft:not_a_block"], atlas)


def test_palette_from_counts(tmp_path, atlas):
    report = {"blocks": {"minecraft:stone": 10, "minecraft:red_wool": 3}}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(report))
    pal = palette_from_counts(p)
    assert pal.blocks == ["minecraft:stone", "minecraft:red_wool"]
    assert len(resolve_palette(pal, atlas)) == 2
