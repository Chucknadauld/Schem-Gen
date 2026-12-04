from __future__ import annotations

import numpy as np
import pytest

from schemgen.assign import AssignSettings, assign_blocks, match_mode
from schemgen.modifiers import ModifierContext, apply_voxel_modifiers
from schemgen.modifiers.voxel.light import light_direction, shade
from schemgen.palette import Palette
from schemgen.voxelgrid import VoxelGrid
from tests.conftest import grid_from

OBI, CRYING = "minecraft:obsidian", "minecraft:crying_obsidian"


def _ball(r: int = 8, colour=(0.8, 0.8, 0.8, 1.0)) -> VoxelGrid:
    """Surface shell of a sphere (like the ray voxeliser makes)."""
    ax = np.arange(-r - 1, r + 2)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.sqrt(x**2 + y**2 + z**2)
    pts = np.argwhere(np.abs(d - r) < 0.6) - (r + 1)
    return grid_from(pts, [list(colour)] * len(pts))


def _at(grid: VoxelGrid, values: np.ndarray, where: np.ndarray) -> float:
    return float(values[where].mean())


def test_light_direction_axes():
    assert np.allclose(light_direction(0, 0), [0, 0, 1], atol=1e-6)  # front = +z (south view)
    assert np.allclose(light_direction(90, 0), [1, 0, 0], atol=1e-6)  # positive = from +x (right)
    assert np.allclose(light_direction(0, 90), [0, 1, 0], atol=1e-6)


def test_lit_side_is_brighter_than_far_side():
    g = _ball()
    f = shade(g, {"azimuth": 90, "elevation": 0, "strength": 1.0, "occlusion": 0.0})
    x = g.coords[:, 0]
    assert _at(g, f, x >= 6) > 0.8 and _at(g, f, x <= -6) < 0.05
    out = apply_voxel_modifiers(g, ["light:azimuth=90,elevation=0,strength=0.5"], ModifierContext())
    assert out.colours[x >= 6, 0].mean() > out.colours[x <= -6, 0].mean() + 0.3
    assert out.count == g.count and np.allclose(out.colours[:, 3], 1.0)


def test_strength_zero_changes_nothing():
    g = _ball()
    f = shade(g, {"strength": 0.0, "occlusion": 0.0})
    assert np.allclose(f, 1.0)


def test_blocker_casts_a_shadow():
    # a thick floor slab with a thick roof high above it; light from straight above
    floor = [[x, y, z] for x in range(-10, 11) for y in range(-3, 1) for z in range(-10, 11)]
    roof = [[x, y, z] for x in range(-3, 4) for y in range(12, 15) for z in range(-3, 4)]
    g = grid_from(floor + roof, [[0.8, 0.8, 0.8, 1.0]] * (len(floor) + len(roof)))
    params = {"azimuth": 0, "elevation": 90, "strength": 1.0, "occlusion": 0.0}
    on_floor = g.coords[:, 1] == 0
    x, z = np.abs(g.coords[:, 0]), np.abs(g.coords[:, 2])
    under = on_floor & (x <= 1) & (z <= 1)
    edge = on_floor & (x >= 6) & (x <= 7) & (z <= 2)
    with_shadows = shade(g, params)
    assert with_shadows[under].max() < 0.05 and with_shadows[edge].min() > 0.5
    assert shade(g, {**params, "shadows": False})[under].min() > 0.5


def test_auto_match_uses_brightness_for_small_palettes():
    s = AssignSettings(match="auto")
    assert match_mode(s, 2) == "brightness" and match_mode(s, 3) == "brightness"
    assert match_mode(s, 1) == "colour" and match_mode(s, 40) == "colour"
    assert match_mode(AssignSettings(), 2) == "colour"  # library default stays colour
    with pytest.raises(ValueError):
        match_mode(AssignSettings(match="hue"), 2)


def _gradient(n: int = 100) -> VoxelGrid:
    """n voxels in a row, dark → light, all much nearer crying obsidian's colour than obsidian's."""
    coords = [[x, 0, 0] for x in range(n)]
    cols = [[0.16 + 0.1 * x / n, 0.05, 0.30 + 0.1 * x / n, 1.0] for x in range(n)]
    return grid_from(coords, cols)


def _names(bg) -> list[str]:
    order = np.argsort(bg.positions()[:, 0])
    return [bg.names_at_positions()[i] for i in order]


def test_brightness_splits_two_dark_blocks_evenly(atlas):
    g, pal = _gradient(), Palette("p", [OBI, CRYING])
    by_colour = dict(assign_blocks(g, atlas, pal, AssignSettings(match="colour")).counts())
    assert by_colour.get(OBI, 0) < 10  # colour matching: crying obsidian nearly everywhere
    bg = assign_blocks(g, atlas, pal, AssignSettings(match="brightness"))
    names = _names(bg)
    assert names[:50] == [OBI] * 50 and names[50:] == [CRYING] * 50  # dark half → darker block
    more_dark = dict(assign_blocks(g, atlas, pal, AssignSettings(match="brightness", balance=-0.5)).counts())
    assert more_dark[OBI] == 75


def test_brightness_orders_three_blocks(atlas):
    pal = Palette("p", ["minecraft:white_concrete", "minecraft:black_concrete", "minecraft:gray_concrete"])
    names = _names(assign_blocks(_gradient(90), atlas, pal, AssignSettings(match="brightness")))
    assert names[0] == "minecraft:black_concrete" and names[45] == "minecraft:gray_concrete"
    assert names[-1] == "minecraft:white_concrete"


def test_studio_round_trips_light_and_match():
    from schemgen.config import Config
    from schemgen.studio import DEFAULT_SETTINGS, settings_from_config, settings_to_config

    s = dict(DEFAULT_SETTINGS, light=True, light_azimuth=60.0, light_shadows=False, match="brightness",
             balance=-0.3, dither_mode="ordered", dither_magnitude=8)  # fmt: skip
    cfg = settings_to_config(s, Config())
    assert next(iter(cfg.voxel_modifiers[0])) == "light"  # light comes before dithering
    assert cfg.assign.match == "brightness" and cfg.assign.balance == -0.3
    back = settings_from_config(cfg)
    for k in ("light", "light_azimuth", "light_shadows", "match", "balance"):
        assert back[k] == s[k], k
    assert settings_from_config(Config())["light"] is False
