from __future__ import annotations

from pathlib import Path

import numpy as np

from schemgen import cli
from schemgen.art.autos import auto_letter_shape, auto_size, letter_gaps, thin_stroke
from schemgen.config import ArtConfig, Config
from schemgen.modifiers import ModifierContext, apply_voxel_modifiers
from schemgen.modifiers.voxel.good_light import light_factor, sky_directions
from schemgen.palette import Palette
from schemgen.studio import DEFAULT_SETTINGS, autos, settings_from_config, settings_to_config
from schemgen.studio.previews import look_options
from schemgen.voxelgrid import VoxelGrid
from tests.conftest import grid_from


def _ball(r: int = 9) -> VoxelGrid:
    ax = np.arange(-r - 1, r + 2)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    pts = np.argwhere(np.abs(np.sqrt(x**2 + y**2 + z**2) - r) < 0.6) - (r + 1)
    return grid_from(pts, [[0.6, 0.6, 0.6, 1.0]] * len(pts))


def test_sky_directions_cover_the_upper_half():
    d = sky_directions()
    assert d.shape == (15, 3) and np.allclose(np.linalg.norm(d, axis=1), 1) and (d[:, 1] > 0).all()


def test_good_light_is_the_same_from_every_side_and_brighter_on_top():
    g = _ball()
    f = light_factor(g, 1.0)
    x, y, z = g.coords.T
    belt = np.abs(y) <= 1
    sides = [
        f[belt & (x >= 7)].mean(),
        f[belt & (x <= -7)].mean(),
        f[belt & (z >= 7)].mean(),
        f[belt & (z <= -7)].mean(),
    ]
    assert max(sides) - min(sides) < 0.1  # no dark back side, unlike a lamp
    assert f[y >= 7].mean() > f[belt].mean() > f[y <= -7].mean()  # sky above, ground below
    assert abs(float(np.median(f)) - 1.0) < 0.15  # the middle keeps its colour
    assert np.allclose(light_factor(g, 0.0), 1.0)


def test_good_light_darkens_a_crease_and_keeps_hue():
    # two slabs meeting at a right angle: the inside corner gets less sky than the open top
    floor = [[x, 0, z] for x in range(-8, 9) for z in range(-8, 9)]
    wall = [[x, y, -8] for x in range(-8, 9) for y in range(1, 12)]
    pts = floor + wall
    g = grid_from(pts, [[0.9, 0.3, 0.2, 1.0]] * len(pts))
    out = apply_voxel_modifiers(g, ["good_light:amount=1"], ModifierContext())
    c = g.coords
    corner = (c[:, 1] == 0) & (c[:, 2] == -7)
    open_floor = (c[:, 1] == 0) & (c[:, 2] >= 4)
    assert out.colours[corner, 0].mean() < out.colours[open_floor, 0].mean()
    ratio = out.colours[:, 1] / np.maximum(out.colours[:, 0], 1e-6)
    assert np.allclose(ratio, 0.3 / 0.9, atol=0.02) and out.colours[:, :3].max() <= 1.0


def test_studio_and_cli_carry_good_lighting(tmp_path: Path, capsys):
    cfg = settings_to_config(dict(DEFAULT_SETTINGS, good_light=0.7, light=True), Config())
    assert next(iter(cfg.voxel_modifiers[0])) == "good_light"  # before the lamp and the dither
    back = settings_from_config(cfg)
    assert back["good_light"] == 0.7 and back["light"] is True
    assert settings_from_config(Config())["good_light"] == 0.0
    labels = [label for label, _ in look_options(dict(DEFAULT_SETTINGS))]
    assert labels[:2] == ["As it is now", "Good lighting"]
    assert all(
        "auto_tone" not in p
        for label, p in look_options(DEFAULT_SETTINGS)
        if "auto tone" not in label.lower()
    )

    model = tmp_path / "m.obj"
    model.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    capsys.readouterr()
    assert cli.main(["convert", str(model), "--good-lighting", "--dump-config"]) == 0
    import yaml

    vm = yaml.safe_load(capsys.readouterr().out)["voxel_modifiers"]
    assert vm[0] == {"good_light": {"amount": 1.0}}


def test_find_stand_spots_a_plinth_and_not_feet():
    plinth = np.r_[[400] * 6, [30] * 40]
    assert autos.find_stand(plinth)[0] == 6
    feet_up = np.r_[[20] * 5, np.linspace(30, 120, 40)]  # a figure widening upward
    assert autos.find_stand(feet_up)[0] == 0


def test_auto_size_respects_world_height_and_stash():
    from schemgen.blockgrid import BlockGrid

    blocks = np.ones((10, 200, 10), dtype=np.int32)
    bg = BlockGrid(
        blocks=blocks, palette=["minecraft:air", "minecraft:stone"], origin=np.zeros(3, dtype=np.int32)
    )
    s = dict(DEFAULT_SETTINGS, size=200)
    r = autos.auto_size(s, bg, Palette(name="p", blocks=["minecraft:stone"]))
    assert r["patch"] == {} and "no stock counts" in r["note"]  # no stash: never grows by itself
    tall = BlockGrid(blocks=np.ones((4, 500, 4), dtype=np.int32), palette=bg.palette, origin=bg.origin)
    r = autos.auto_size(dict(s, size=500), tall, Palette(name="p", blocks=["minecraft:stone"]))
    assert r["patch"]["size"] == 383 and "height limit" in r["note"]
    stocked = Palette(name="p", blocks=["minecraft:stone"], stock={"minecraft:stone": 5000})
    r = autos.auto_size(s, bg, stocked)  # 20,000 blocks now, 5,000 owned → half the size
    assert r["patch"]["size"] == 100 and "stash" in r["note"]


def test_art_measures_strokes_and_touching_letters():
    bar = np.zeros((20, 20), dtype=bool)
    bar[:, 5:8] = True
    assert abs(thin_stroke(bar) - 3) < 0.6
    ids = np.zeros((5, 9), dtype=np.int32)
    ids[:, 0:3], ids[:, 3:6], ids[:, 7:9] = 1, 2, 3
    assert letter_gaps(ids, "abc") == [0, 1]
    a = ArtConfig(text="HI", font="Bangers", height=6)
    r = auto_size(a)
    assert r["patch"].get("height", 6) > 6 and "strokes" in r["note"]
    tight = auto_letter_shape(ArtConfig(text="WAVE", font="Bangers", height=40, letter_spacing=-6))
    assert tight["patch"].get("letter_spacing", -6) > -6
