from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image

from schemgen.assign import AssignSettings, BlockMatcher, assign_blocks
from schemgen.atlas import load_atlas
from schemgen.atlas.build_atlas import build_atlas, resolve_faces, texture_stats, write_atlas
from schemgen.blockgrid import BlockGrid
from schemgen.cli import main
from schemgen.colour import lab_scaled, srgb_to_lab
from schemgen.exporters import export_blocks
from schemgen.exporters.gltf_export import build_mesh
from schemgen.importers.vox import load_vox, parse_vox, write_vox
from schemgen.palette import resolve_palette
from schemgen.viewer import viewer_html
from tests.conftest import grid_from


# -- atlas builder -------------------------------------------------------------------------------------
def _png(colour, size=16, alpha=255, rows=None) -> bytes:
    arr = np.zeros((size if rows is None else rows, size, 4), dtype=np.uint8)
    arr[..., :3] = colour
    arr[..., 3] = alpha
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _mini_jar(path, extra_models=None, extra_textures=None):
    models = {
        "stone.json": {"parent": "minecraft:block/cube_all", "textures": {"all": "minecraft:block/stone"}},
        "oak_log.json": {
            "parent": "minecraft:block/cube_column",
            "textures": {"end": "minecraft:block/oak_log_top", "side": "minecraft:block/oak_log"},
        },
        "grass_block.json": {
            "parent": "block/cube_bottom_top",
            "textures": {"top": "block/grass_block_top", "bottom": "block/dirt", "side": "#bottom"},
        },
        "stairs.json": {"parent": "minecraft:block/stairs", "textures": {"all": "minecraft:block/stone"}},
        "spawner.json": {
            "parent": "minecraft:block/cube_all",
            "textures": {"all": "minecraft:block/spawner"},
        },
        "cube_all.json": {"parent": "block/block", "elements": []},
    }
    models.update(extra_models or {})
    textures = {
        "stone.png": _png((100, 100, 100)),
        "oak_log_top.png": _png((200, 180, 120)),
        "oak_log.png": _png((80, 60, 40)),
        "grass_block_top.png": _png((255, 255, 255)),
        "dirt.png": _png((120, 80, 40)),
        "spawner.png": _png((0, 0, 0)),
    }
    textures.update(extra_textures or {})
    with zipfile.ZipFile(path, "w") as zf:
        for name, model in models.items():
            zf.writestr(f"assets/minecraft/models/block/{name}", json.dumps(model))
        for name, data in textures.items():
            zf.writestr(f"assets/minecraft/textures/block/{name}", data)
        for name in ("stone", "oak_log", "grass_block", "spawner"):
            zf.writestr(f"assets/minecraft/blockstates/{name}.json", "{}")
    return path


def test_resolve_faces_mapping():
    column = {"parent": "minecraft:block/cube_column", "textures": {"end": "block/e", "side": "block/s"}}
    assert resolve_faces(column) == {
        "up": "minecraft:block/e", "down": "minecraft:block/e", "north": "minecraft:block/s",
        "south": "minecraft:block/s", "east": "minecraft:block/s", "west": "minecraft:block/s",
    }  # fmt: skip
    horiz = resolve_faces({"parent": "block/cube_column_horizontal", "textures": {"end": "e", "side": "s"}})
    assert horiz["up"] == "minecraft:block/s" and horiz["north"] == "minecraft:block/e"
    assert resolve_faces({"parent": "minecraft:block/stairs", "textures": {}}) is None
    assert resolve_faces({"parent": "minecraft:block/cube_all", "textures": {}}) is None  # unresolved key


def test_texture_stats_matches_v1_formulas():
    img = Image.fromarray(np.array([[[255, 0, 0, 255], [0, 0, 255, 255]]], dtype=np.uint8), "RGBA")
    colour, std = texture_stats(img)
    np.testing.assert_allclose(colour, [0.5, 0, 0.5, 1.0])
    assert std == pytest.approx(np.sqrt(0.5))  # two pixels each at squared distance 0.5 from the mean
    half = Image.fromarray(np.array([[[255, 0, 0, 0], [0, 0, 255, 255]]], dtype=np.uint8), "RGBA")
    colour2, _ = texture_stats(half)
    np.testing.assert_allclose(colour2, [0, 0, 1, 0.5])  # alpha-weighted mean, a = mean alpha
    animated = Image.fromarray(np.zeros((32, 16, 4), dtype=np.uint8) + np.uint8(255), "RGBA")
    assert texture_stats(animated)[0] == [1.0, 1.0, 1.0, 1.0]


def test_build_atlas_from_mini_jar(tmp_path):
    jar = _mini_jar(tmp_path / "mini.jar")
    atlas, sheet, warnings = build_atlas(jar, tint="none")
    names = {b["name"] for b in atlas["blocks"]}
    assert names == {
        "minecraft:stone",
        "minecraft:oak_log",
        "minecraft:grass_block",
    }  # stairs unsupported, spawner ignored
    assert atlas["formatVersion"] == 3 and atlas["atlasSize"] == 3  # 5 textures → ceil(sqrt(5))
    log = next(b for b in atlas["blocks"] if b["name"] == "minecraft:oak_log")
    assert (
        log["faces"]["up"] == "minecraft:block/oak_log_top"
        and log["faces"]["north"] == "minecraft:block/oak_log"
    )
    grass = next(b for b in atlas["blocks"] if b["name"] == "minecraft:grass_block")
    assert grass["faces"]["north"] == "minecraft:block/dirt"  # '#bottom' reference resolved
    stone_tex = atlas["textures"]["minecraft:block/stone"]
    np.testing.assert_allclose([stone_tex["colour"][k] for k in "rgb"], [100 / 255] * 3)
    assert stone_tex["std"] == pytest.approx(0.0, abs=1e-9)
    col, row = stone_tex["atlasColumn"], stone_tex["atlasRow"]
    px = sheet.getpixel(((3 * col + 1) * 16 + 3, (3 * row + 1) * 16 + 3))
    assert px == (100, 100, 100, 255)
    assert sheet.size == (3 * 48, 3 * 48)
    # tint multiplies the grass top
    tinted, _sheet, _ = build_atlas(jar, tint="plains")
    top = tinted["textures"]["minecraft:block/grass_block_top"]["colour"]
    assert top["r"] < 0.6 and top["g"] > 0.7
    json_path, png_path = write_atlas(atlas, sheet, tmp_path / "mini.atlas.json")
    loaded = load_atlas(json_path)
    assert len(loaded) == 3 and loaded.sheet_path == png_path
    assert not warnings


def test_build_atlas_resource_pack_and_version_filter(tmp_path):
    jar = _mini_jar(tmp_path / "mini.jar")
    pack = tmp_path / "pack.zip"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/stone.png", _png((0, 255, 0)))
        zf.writestr(
            "assets/minecraft/models/block/new_block.json",
            json.dumps({"parent": "minecraft:block/cube_all", "textures": {"all": "minecraft:block/stone"}}),
        )
    atlas, _, _ = build_atlas(jar, [pack], tint="none")
    stone = atlas["textures"]["minecraft:block/stone"]["colour"]
    assert stone["g"] == 1.0 and stone["r"] == 0.0  # pack texture wins
    assert "minecraft:new_block" in {b["name"] for b in atlas["blocks"]}
    (tmp_path / "old.txt").write_text("stone\nminecraft:oak_log\n")
    old, _, _ = build_atlas(jar, [pack], tint="none", version_blocks=tmp_path / "old.txt")
    assert {b["name"] for b in old["blocks"]} == {"minecraft:stone", "minecraft:oak_log"}
    strict, _, _ = build_atlas(jar, [pack], tint="none", require_blockstate=True)
    assert "minecraft:new_block" not in {b["name"] for b in strict["blocks"]}


def test_atlas_cli(tmp_path, capsys):
    jar = _mini_jar(tmp_path / "mini.jar")
    assert (
        main(["atlas", "build", "--jar", str(jar), "--out", str(tmp_path / "x.atlas.json"), "--tint", "none"])
        == 0
    )
    assert "3 blocks" in capsys.readouterr().out
    assert (tmp_path / "x.png").exists()
    assert main(["atlas", "build"]) == 2


# -- LAB -------------------------------------------------------------------------------------------------
def test_srgb_to_lab_reference_values():
    np.testing.assert_allclose(srgb_to_lab([1, 1, 1]), [100, 0, 0], atol=0.05)
    np.testing.assert_allclose(srgb_to_lab([0, 0, 0]), [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(srgb_to_lab([1, 0, 0]), [53.24, 80.09, 67.20], atol=0.1)
    assert lab_scaled([[1, 1, 1]]).shape == (1, 3)


def test_lab_matching(atlas):
    pal = resolve_palette("all", atlas)
    idx = atlas.index_of(pal.blocks)
    rgb = BlockMatcher(atlas, idx, 0.0, 1.0, "rgb")
    lab = BlockMatcher(atlas, idx, 0.0, 1.0, "lab")
    red = np.array([[1, 0, 0, 1]], dtype=np.float32)
    assert "red" in atlas.names[lab.match(red, [63])[0]]
    rng = np.random.default_rng(0)
    cols = np.concatenate([rng.random((300, 3)), np.ones((300, 1))], axis=1).astype(np.float32)
    a, b = rgb.match(cols, np.full(300, 63)), lab.match(cols, np.full(300, 63))
    assert (a != b).any() and (a == b).mean() > 0.3  # different metric, mostly agreeing
    g = grid_from([[0, 0, 0]], [[0.2, 0.5, 0.3, 1]])
    bg = assign_blocks(g, atlas, pal, AssignSettings(colour_space="lab"))
    assert bg.count == 1 and not any("not implemented" in w for w in bg.warnings)
    with pytest.raises(ValueError):
        BlockMatcher(atlas, idx, 0.0, 1.0, "hsv")


# -- glTF ------------------------------------------------------------------------------------------------
def test_gltf_blocks_and_voxels(tmp_path, atlas):
    blocks = np.zeros((2, 1, 1), dtype=np.int32)
    blocks[0, 0, 0] = 1
    blocks[1, 0, 0] = 2
    bg = BlockGrid(blocks, ["minecraft:air", "minecraft:stone", "minecraft:oak_log"], np.zeros(3, np.int32))
    mesh = build_mesh(bg, atlas, "blocks")
    assert len(mesh.faces) == 10 * 2  # 12 faces minus the 2 touching ones, 2 triangles each
    assert mesh.visual.uv.shape == (len(mesh.vertices), 2)
    assert mesh.visual.material.baseColorTexture.size == (960, 960)
    p = export_blocks(bg, tmp_path / "b.glb", atlas=atlas)
    back = trimesh.load(str(p), force="mesh")
    assert len(back.faces) == 20
    bg.voxel_coords = bg.positions()
    bg.voxel_colours = np.array([[1, 0, 0, 1], [0, 0, 1, 1]], dtype=np.float32)
    vmesh = build_mesh(bg, atlas, "voxels")
    assert vmesh.visual.kind == "vertex"
    colours = np.asarray(vmesh.visual.vertex_colors)[:, :3]
    assert {tuple(c) for c in colours} == {(255, 0, 0), (0, 0, 255)}
    export_blocks(bg, tmp_path / "v.glb", atlas=atlas, gltf_mode="voxels")
    assert (tmp_path / "v.glb").stat().st_size > 100
    with pytest.raises(ValueError):
        export_blocks(bg, tmp_path / "x.glb")  # blocks mode needs the atlas sheet


# -- .vox --------------------------------------------------------------------------------------------------
def test_vox_roundtrip_and_orientation(tmp_path):
    g = grid_from([[0, 0, 0], [2, 1, 0], [0, 0, 3]], [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]])
    p = write_vox(g, tmp_path / "t.vox")
    models, palette, nodes, warnings = parse_vox(p.read_bytes())
    assert len(models) == 1 and models[0][0] == (3, 4, 2) and not warnings  # vox size = (dx, dz, dy)
    back = load_vox(p)
    assert back.count == 3 and back.dims.tolist() == [3, 2, 4]
    # relative layout is preserved: the voxel 3 blocks along MC z stays 3 blocks along z
    rel = back.coords - back.bounds_min
    red = rel[np.argmax(back.colours[:, 0])]
    blue = rel[np.argmax(back.colours[:, 2])]
    assert abs(int(blue[2]) - int(red[2])) == 3 and blue[0] == red[0]
    with pytest.raises(ValueError):
        parse_vox(b"nope")


def test_vox_convert_cli(tmp_path, capsys):
    g = grid_from([[x, y, 0] for x in range(4) for y in range(3)], [[0.9, 0.1, 0.1, 1]])
    p = write_vox(g, tmp_path / "flat.vox")
    out = tmp_path / "flat.litematic"
    rc = main(
        ["convert", str(p), "-o", str(out), "--palette", "wool", "--no-default-vmods", "--report", "-q"]
    )
    out = tmp_path / "flat" / "flat.litematic"
    assert rc == 0 and out.exists()
    text = capsys.readouterr().out
    assert "12 blocks" in text and "red_wool" in text
    assert main(["voxelise", str(p), "-o", str(tmp_path / "flat.npz"), "-q"]) == 0


# -- viewer -------------------------------------------------------------------------------------------
def test_viewer_html(tmp_path, atlas):
    blocks = np.ones((3, 3, 3), dtype=np.int32)
    bg = BlockGrid(blocks, ["minecraft:air", "minecraft:stone"], np.zeros(3, np.int32))
    html = viewer_html(bg, atlas, "cube")
    assert "<b>cube</b>" in html and "27 blocks" in html
    assert 'id="sheet" type="text/plain">data:image/png;base64,' in html
    assert '"sg/view3d":"data:text/javascript;base64,' in html  # the studios' 3D view, embedded
    # three.js is bundled inline: no network, works offline / behind blockers / as file://
    assert "data:text/javascript;base64," in html and "cdn.jsdelivr" not in html and "THREE_" not in html
    data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert data["count"] == 54  # visible faces only: 6 sides × 9; the centre block shows nothing
    assert main(["view", str(_write_lit(bg, tmp_path)), "-o", str(tmp_path / "v.html")]) == 0
    assert (tmp_path / "v.html").exists()


def _write_lit(bg, tmp_path):
    return export_blocks(bg, tmp_path / "c.litematic")


def test_sheet_keeps_translucent_pixels(tmp_path):
    jar = _mini_jar(
        tmp_path / "glass.jar",
        extra_models={
            "glass.json": {"parent": "minecraft:block/cube_all", "textures": {"all": "block/glass"}}
        },
        extra_textures={"glass.png": _png((255, 255, 255), alpha=102)},
    )
    atlas, sheet, _ = build_atlas(jar, tint="none")
    t = atlas["textures"]["minecraft:block/glass"]
    px = sheet.getpixel(((3 * t["atlasColumn"] + 1) * 16 + 5, (3 * t["atlasRow"] + 1) * 16 + 5))
    assert px == (255, 255, 255, 102)  # exact source pixel, not alpha-squared / whitened
    assert t["colour"]["a"] == pytest.approx(102 / 255)


def test_vox_scene_graph_translations(tmp_path):
    import struct

    def chunk(cid, body):
        return cid + struct.pack("<ii", len(body), 0) + body

    def vdict(d):
        out = struct.pack("<i", len(d))
        for k, v in d.items():
            out += struct.pack("<i", len(k)) + k.encode() + struct.pack("<i", len(v)) + v.encode()
        return out

    model = chunk(b"SIZE", struct.pack("<iii", 1, 1, 1)) + chunk(
        b"XYZI", struct.pack("<i", 1) + bytes([0, 0, 0, 1])
    )
    pal = bytes([255, 0, 0, 255]) + bytes(255 * 4)
    graph = (
        chunk(b"nTRN", struct.pack("<i", 0) + vdict({}) + struct.pack("<iiii", 1, -1, -1, 1) + vdict({}))
        + chunk(b"nGRP", struct.pack("<i", 1) + vdict({}) + struct.pack("<iii", 2, 2, 4))
        + chunk(b"nTRN", struct.pack("<i", 2) + vdict({}) + struct.pack("<iiii", 3, -1, -1, 1) + vdict({}))
        + chunk(
            b"nSHP",
            struct.pack("<i", 3) + vdict({}) + struct.pack("<i", 1) + struct.pack("<i", 0) + vdict({}),
        )
        + chunk(
            b"nTRN",
            struct.pack("<i", 4) + vdict({}) + struct.pack("<iiii", 5, -1, -1, 1) + vdict({"_t": "5 0 3"}),
        )
        + chunk(
            b"nSHP",
            struct.pack("<i", 5) + vdict({}) + struct.pack("<i", 1) + struct.pack("<i", 1) + vdict({}),
        )
    )
    content = model + model + chunk(b"RGBA", pal) + graph
    p = tmp_path / "scene.vox"
    p.write_bytes(b"VOX " + struct.pack("<i", 150) + b"MAIN" + struct.pack("<ii", 0, len(content)) + content)
    grid = load_vox(p)
    assert sorted(grid.coords.tolist()) == [[0, 0, 0], [5, 3, 0]]  # vox (5, 0, 3) → MC (5, 3, −0)
    np.testing.assert_allclose(grid.colours[:, :3], [[1, 0, 0], [1, 0, 0]])
