"""The `cut` voxel step: a flat cut at one layer, the cut face closed, broken-off bits removed."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from schemgen.config import Config
from schemgen.modifiers import apply_voxel_modifiers
from schemgen.modifiers.voxel import cut
from schemgen.studio import DEFAULT_SETTINGS, settings_from_config, settings_to_config
from schemgen.voxelgrid import VoxelGrid
from schemgen.voxelise.fill import hollow


def _grid(cells: np.ndarray, colour=(0.5, 0.5, 0.5, 1.0)) -> VoxelGrid:
    coords = np.argwhere(cells).astype(np.int32)
    cols = np.tile(np.asarray(colour, np.float32), (len(coords), 1))
    return VoxelGrid(coords, cols, np.ones(len(coords), np.int32))


def _box_shell(n: int = 10) -> VoxelGrid:
    solid = np.ones((n, n, n), bool)
    return hollow(_grid(solid))


def _layer(g: VoxelGrid, y: int) -> np.ndarray:
    return g.coords[g.coords[:, 1] == y]


def test_cut_is_flat_at_the_asked_layer_and_closes_the_opening():
    shell = _box_shell(10)
    out = cut.apply(shell, {"below": 0.3}, None)
    assert int(out.bounds_min[1]) == 3 and int(out.bounds_max[1]) == 9  # round(0.3 × 10) layers gone
    assert len(_layer(out, 3)) == 100  # the cut face is one full 10×10 layer
    open_cut = cut.apply(shell, {"below": 0.3, "cap": False}, None)
    assert len(_layer(open_cut, 3)) == 36  # just the ring of the hollow box
    top = cut.apply(shell, {"above": 0.2}, None)
    assert int(top.bounds_max[1]) == 7 and len(_layer(top, 7)) == 100


def test_cap_falls_back_to_the_outline_when_the_model_leaks():
    leaky = _box_shell(10).coords
    leaky = leaky[~((leaky[:, 1] == 9) & (leaky[:, 0] == 5) & (leaky[:, 2] == 5))]  # a hole in the top
    g = VoxelGrid(leaky, np.full((len(leaky), 4), 1.0, np.float32), np.ones(len(leaky), np.int32))
    out = cut.apply(g, {"below": 0.5}, None)
    assert len(_layer(out, 5)) == 100


def test_cap_takes_the_colour_of_the_cut_edge():
    shell = _box_shell(10)
    cols = shell.colours.copy()
    cols[:, :3] = 0.0
    cols[shell.coords[:, 0] < 5, 0] = 1.0  # left half red, right half black
    out = cut.apply(shell.replace(colours=cols), {"below": 0.5}, None)
    face = out.coords[:, 1] == 5
    red = out.colours[face, 0] > 0.5
    assert red[out.coords[face, 0] < 5].all() and not red[out.coords[face, 0] >= 5].any()


def test_tidy_removes_what_the_cut_broke_off_but_keeps_separate_parts():
    space = np.zeros((20, 10, 6), bool)
    space[0:6, 0:10, 0:6] = True  # the body
    space[6:9, 0, 0:2] = True  # a bar along the floor…
    space[8, 0:5, 0:2] = True  # …to a thin post (a hand hanging down)
    space[14:16, 6:8, 0:2] = True  # a separate floating part, above the cut
    g = _grid(space)
    tidy = cut.apply(g, {"below": 0.3, "cap": False}, None)
    kept = {tuple(c) for c in tidy.coords.tolist()}
    assert not any(x == 8 for x, _y, _z in kept)  # the broken-off post is gone
    assert (14, 6, 0) in kept  # the part that was always separate stays
    loose = cut.apply(g, {"below": 0.3, "cap": False, "tidy": False}, None)
    assert any(x == 8 for x, _y, _z in loose.coords.tolist())


def test_both_legs_stay_when_the_top_is_cut_off():
    space = np.zeros((9, 12, 3), bool)
    space[0:3, 0:12] = True  # left leg
    space[6:9, 0:12] = True  # right leg
    space[0:9, 8:12] = True  # hips joining them
    out = cut.apply(_grid(space), {"above": 0.5}, None)
    xs = set(out.coords[:, 0].tolist())
    assert {0, 8} <= xs and int(out.bounds_max[1]) == 5


def test_cut_errors_and_no_ops():
    shell = _box_shell(6)
    assert cut.apply(shell, {}, None) is shell
    with pytest.raises(ValueError, match="overlap"):
        cut.apply(shell, {"below": 0.6, "above": 0.6}, None)
    with pytest.raises(ValueError):
        cut.apply(shell, {"below": 1.0}, None)
    assert apply_voxel_modifiers(shell, ["cut:below=0.5"]).dims[1] == 3  # the --vmod spelling works


def test_studio_cut_settings_round_trip_and_run_first():
    s = dict(DEFAULT_SETTINGS, cut_below=0.45, cut_above=0.05, cut_cap=False, cut_tidy=False, light=True)
    cfg = settings_to_config(s, Config())
    assert next(iter(cfg.voxel_modifiers[0])) == "cut"  # before the colour steps
    back = settings_from_config(Config.from_dict(yaml.safe_load(cfg.dump_yaml())))
    assert {k: back[k] for k in ("cut_below", "cut_above", "cut_cap", "cut_tidy")} == {
        "cut_below": 0.45, "cut_above": 0.05, "cut_cap": False, "cut_tidy": False}  # fmt: skip
    plain = settings_to_config(dict(DEFAULT_SETTINGS), Config())
    assert not any("cut" in m for m in plain.voxel_modifiers)


def test_open_cut_on_a_filled_hollow_build_has_no_floor():
    s = dict(DEFAULT_SETTINGS, cut_below=0.3, cut_cap=False, hollow=True, fill_interior=True, quantise=0.0)
    s["dither_mode"] = "off"
    mods = settings_to_config(s, Config()).voxel_modifiers
    assert [next(iter(m)) for m in mods] == ["hollow_fill", "cut"]  # hollowed first, then cut
    solid = _grid(np.ones((10, 10, 10), bool))  # a model with its inside filled
    out = apply_voxel_modifiers(solid, mods)
    assert len(_layer(out, 3)) == 36  # only the walls reach the cut
    closed = dict(s, cut_cap=True)
    cmods = settings_to_config(closed, Config()).voxel_modifiers
    assert next(iter(cmods[0])) == "cut"
    assert len(_layer(apply_voxel_modifiers(solid, cmods), 3)) == 100  # with the floor
