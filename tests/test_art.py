"""schemgen.art: text/picture rasterising, placement (facings, corners, flat), CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from schemgen.art import build, design_name
from schemgen.art.canvas import BlockPick, text_mask
from schemgen.art.fonts import catalogue, resolve_font
from schemgen.art.place import CORNERS, normalise_facing, wall_frame
from schemgen.art.studio import settings_from_config, settings_to_config
from schemgen.config import Config


def art(**kw) -> Config:
    base = {"text": "HI", "font": "pixel", "height": 14, "fill": "white_concrete"}
    base.update(kw)
    return Config.from_dict({"art": base, "assign": {"palette": "all"}})


def test_block_pick_parses_mixes_and_namespaces() -> None:
    p = BlockPick.parse("stone*3, minecraft:cobblestone")
    assert (
        p is not None and p.names == ("minecraft:stone", "minecraft:cobblestone") and p.weights == (3.0, 1.0)
    )
    rng = np.random.default_rng(0)
    chosen = p.choose(4000, rng)
    assert 0.65 < (chosen == "minecraft:stone").mean() < 0.85
    assert BlockPick.parse("") is None and BlockPick.parse({"dirt": 2}).names == ("minecraft:dirt",)


def test_pixel_font_text_is_crisp_integer_scale() -> None:
    m, ids = text_mask("HI", None, 14)
    assert ids.max() == 2 and (ids[m] > 0).all()
    assert m.shape[0] == 14  # 7 rows × scale 2
    assert m.shape[1] == (5 + 1 + 3) * 2  # H(5) gap I(3)
    assert m[0, 0] and m[0, 1] and not m[0, 2]  # 2×2 blocks


def test_tiny_pixel_font_and_snap_warning() -> None:
    from schemgen.art.fonts import PixelFont

    tiny = resolve_font("pixel 3x5")
    assert isinstance(tiny, PixelFont) and tiny.height == 5 and resolve_font("tiny") is tiny
    m, ids = text_mask("HI", tiny, 5)
    assert m.shape == (5, 3 + 1 + 3) and ids.max() == 2
    assert [f.name for f in catalogue(system=False)[:2]] == ["Pixel 5x7", "Pixel 3x5"]
    _, canvas = build(art(height=5, temp="", floor=""), helpers=False)
    assert canvas.height == 7 and any("7 blocks high instead of 5" in w for w in canvas.warnings)
    _, canvas = build(art(font="tiny", height=5, temp="", floor=""), helpers=False)
    assert canvas.height == 5 and not canvas.warnings


def test_bundled_font_renders_at_requested_height() -> None:
    fonts = catalogue(system=False)
    assert len(fonts) > 50 and fonts[0].category == "pixel"
    path = resolve_font("bangers")
    assert isinstance(path, Path) and path.name == "bangers.ttf"
    m, ids = text_mask("Chuck", path, 30)
    assert ids.max() == 5 and (ids[m] > 0).all()
    assert m.shape[0] == 30 and m.shape[1] > 40 and m.sum() > 200
    with pytest.raises(FileNotFoundError):
        resolve_font("no-such-font-xyz")


def test_outline_grows_outside_and_keeps_total_height() -> None:
    bg, canvas = build(art(font="bangers", outline="black_concrete", outline_width=2))
    assert canvas.height == 14  # outline included
    assert set(canvas.names[1:]) == {"minecraft:black_concrete", "minecraft:white_concrete"}
    bg2, canvas2 = build(
        art(font="bangers", outline="black_concrete", outline_width=2, outline_mode="inside")
    )
    assert canvas2.height == 14 and canvas2.count < canvas.count


def test_shadow_and_background() -> None:
    _bg, c = build(art(shadow="gray_concrete", shadow_offset=[1, 1], background="stone", padding=1))
    names = np.array(c.names, dtype=object)[c.cells]
    assert (names == "minecraft:stone").any() and (names == "minecraft:gray_concrete").any()
    assert (c.cells != 0).all()  # the background fills the rectangle


def test_wall_facing_reads_left_to_right_for_the_viewer() -> None:
    # facing east: the viewer stands east looking west, so columns run north (−z)
    right, back, front = wall_frame("east")
    assert right.tolist() == [0, 0, -1] and back.tolist() == [-1, 0, 0] and front.tolist() == [1, 0, 0]
    right, back, front = wall_frame("northeast")  # diagonal staircase; thickness steps along x
    assert right.tolist() == [-1, 0, -1] and back.tolist() == [-1, 0, 0]
    assert normalise_facing("NE") == "northeast" and normalise_facing("north-west") == "northwest"
    bg, canvas = build(art(facing="east"))
    assert bg.dims.tolist() == [1, canvas.height, canvas.width]
    # the first column of the canvas is the southernmost (largest z)
    rows, cols = np.nonzero(canvas.cells)
    first_col = cols.min()
    local = np.argwhere(bg.blocks != 0)
    assert local[:, 2].max() == canvas.width - 1 - first_col


def test_temp_layer_floor_and_depth() -> None:
    bg, c = build(
        art(facing="north", temp="netherrack", floor="netherrack", floor_depth=2, depth=2, back="stone")
    )
    pal = np.array(bg.palette, dtype=object)
    # x = columns, y = rows (+1 floor); z: floor(−2), temp + floor(−1), front(0), back(+1)
    assert bg.dims.tolist() == [c.width, c.height + 1, 4]
    occ = bg.blocks != 0
    assert occ[:, 1:, 1].sum() == c.count  # temp layer: one block in front of each design block (north = −z)
    assert (pal[bg.blocks[:, 1:, 1]][occ[:, 1:, 1]] == "minecraft:netherrack").all()
    assert (pal[bg.blocks[:, 1:, 3]][occ[:, 1:, 3]] == "minecraft:stone").all()  # back layer
    assert occ[:, 0, :2].sum() == c.width * 2  # floor strip: under the temp layer and one step out


def test_corner_wraps_around_two_walls() -> None:
    bg, c = build(art(text="ABCD", corner="nw", split=9, height=7))
    occ = bg.blocks != 0
    xs, _ys, zs = np.nonzero(occ)
    # west wall: all at x == 0; north wall: all at z == 0; they share the corner block
    assert ((xs == 0) | (zs == 0)).all()
    assert (xs == 0).any() and (zs == 0).any()
    assert set(CORNERS) == {"nw", "ne", "se", "sw"}


def test_flat_rotations_and_ceiling_mirror() -> None:
    cfg = art(orientation="flat", facing="north")
    bg_n, _ = build(cfg)
    bg_e, _ = build(art(orientation="flat", facing="east"))
    assert bg_n.dims[0] == bg_e.dims[2] and bg_n.dims[2] == bg_e.dims[0] and bg_n.dims[1] == 1
    bg_b, _ = build(art(orientation="flat", facing="north", view_from="below"))
    assert np.array_equal(bg_b.blocks[::-1, 0, :], bg_n.blocks[:, 0, :])  # mirrored left-right
    bg_d, c = build(art(orientation="flat", facing="northeast"))
    assert c.width > bg_n.dims[0] and c.height > bg_n.dims[2]  # rotated 45°: a bigger bounding box


def test_diagonal_wall_is_a_staircase_and_squashed() -> None:
    bg, c = build(art(text="HELLO", facing="northeast"))
    bg2, c2 = build(art(text="HELLO", facing="north"))
    assert c.width < c2.width  # squashed by 1/√2
    bg3, c3 = build(art(text="HELLO", facing="northeast", diagonal_compensate=False))
    assert c3.width == c2.width
    assert bg.dims[0] == bg.dims[2] == c.width  # one block along x and z per column


def test_colour_and_stencil_pictures(tmp_path: Path) -> None:
    img = Image.new("RGBA", (60, 40), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle((5, 5, 55, 35), fill=(230, 30, 30, 255))
    p = tmp_path / "red.png"
    img.save(p)
    bg, c = build(art(text="", image=str(p), image_mode="colour", height=20))
    reds = [n for n in bg.palette if "red" in n]
    assert reds and c.height == 20
    bg2, c2 = build(art(text="", image=str(p), image_mode="stencil", height=20, fill="gold_block"))
    assert c2.names[1:] == ["minecraft:gold_block"] and c2.height == 20
    bg3, c3 = build(art(text="HI", image=str(p), image_mode="stencil", height=20, fill="gold_block"))
    assert c3.count >= c2.count


def test_studio_settings_round_trip() -> None:
    cfg = art(text="Yo", facing="ne", temp="netherrack", corner="")
    s = settings_from_config(cfg)
    assert s["facing"] == "northeast" and s["temp"] == "netherrack" and s["quantise"] == 32.0
    back = settings_to_config(s, cfg)
    assert (
        back.art.text == "Yo"
        and back.art.facing == "northeast"
        and back.voxel_modifiers[0] == {"quantise": {"factor": 32.0}}
    )
    assert design_name(cfg) == "Yo"


def test_cli_art_exports(tmp_path: Path) -> None:
    from schemgen.cli import main

    out = tmp_path / "hi" / "hi.litematic"
    rc = main(
        [
            "art",
            "HI",
            "--font",
            "pixel",
            "--height",
            "14",
            "--palette",
            "all",
            "-o",
            str(out),
            "--no-viewer",
            "-q",
        ]
    )
    assert rc == 0 and out.exists()
    import litemapy

    s = litemapy.Schematic.load(str(out))
    r = next(iter(s.regions.values()))
    assert r.height == 14
    assert main(["fonts", "list"]) == 0
    sheet = tmp_path / "fonts.png"
    assert main(["fonts", "preview", "pixel", "bangers", "-o", str(sheet)]) == 0 and sheet.exists()


def test_size_by_width_and_stretch() -> None:
    _bg, by_h = build(art(font="bangers", text="Chuck", height=20))
    _bg, by_w = build(art(font="bangers", text="Chuck", size_by="width", width=100))
    assert by_w.width == 100 and abs(by_w.height / by_w.width - by_h.height / by_h.width) < 0.08
    _bg, st = build(art(font="bangers", text="Chuck", stretch=True, width=100, height=60))
    assert (st.width, st.height) == (100, 60)
    _bg, px = build(art(text="HI", size_by="width", width=27))  # pixel font snaps to whole multiples
    assert px.width == 27 and px.height == 21  # 9 wide × 3
    _bg, ow = build(
        art(font="bangers", text="Chuck", size_by="width", width=100, outline="stone", outline_width=3)
    )
    assert 99 <= ow.width <= 100  # the outline is inside the requested width (±1 from thresholding)
    # width mode on a diagonal wall keeps the columns and grows the height instead
    _bg, dg = build(art(font="bangers", text="Chuck", size_by="width", width=100, facing="northeast"))
    assert dg.width == 100 and dg.height > by_w.height


def test_per_letter_fill_and_outline() -> None:
    for font in ("bangers", "pixel"):
        _bg, c = build(
            art(
                font=font, text="AB CD", height=16, outline="stone", outline_width=1,
                letter_blocks=["gold_block", "obsidian"], letter_outlines=["red_wool", ""],
            )
        )  # fmt: skip
        names = np.array(c.names, dtype=object)[c.cells]
        gold, obs = (names == "minecraft:gold_block").sum(), (names == "minecraft:obsidian").sum()
        red, stone = (names == "minecraft:red_wool").sum(), (names == "minecraft:stone").sum()
        assert gold > 0 and obs > 0 and red > 0 and stone > 0, font
        assert (names == "minecraft:white_concrete").sum() == 0  # every letter got a block
        # letters 1 and 3 (A, C) are gold with red outlines; letters 2 and 4 use obsidian + the default
        cols_gold = np.flatnonzero((names == "minecraft:gold_block").any(axis=0))
        cols_obs = np.flatnonzero((names == "minecraft:obsidian").any(axis=0))
        assert cols_gold.min() < cols_obs.min() and cols_obs.max() > cols_gold.max()
        _bg, plain = build(art(font=font, text="AB CD", height=16, outline="stone", outline_width=1))
        assert plain.count == c.count  # per-letter blocks never change the shape, only the blocks


def test_cli_letter_blocks(tmp_path: Path) -> None:
    from schemgen.cli import main

    out = tmp_path / "x" / "x.litematic"
    argv = [
        "art",
        "AB",
        "--font",
        "pixel",
        "--height",
        "7",
        "--letter-blocks",
        "gold_block|",
        "--palette",
        "all",
    ]
    assert main(argv + ["-o", str(out), "--no-viewer", "-q"]) == 0
    import litemapy

    s = litemapy.Schematic.load(str(out))
    r = next(iter(s.regions.values()))
    names = {str(b) for b in r.palette}
    assert "minecraft:gold_block" in names and "minecraft:white_concrete" in names
