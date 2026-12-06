""".blend / USD / Alembic through Blender: picking, the messages when Blender can't help, and (when
Blender is installed) a real conversion of a scene made here."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from schemgen.importers import archive, blender, load_mesh
from schemgen.importers.archive import pick_model
from schemgen.importers.blend import load_blend
from schemgen.mesh import Material, Mesh, SolidMaterial, TexturedMaterial


def _touch(folder: Path, *names: str) -> None:
    for name in names:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)


def test_without_blender_a_usd_file_says_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive, "find_blender", lambda: None)
    monkeypatch.setattr(blender, "find_blender", lambda: None)
    _touch(tmp_path, "statue.usdz")
    Image.new("RGBA", (2, 2)).save(tmp_path / "albedo.png")
    with pytest.raises(ValueError, match="statue.usdz is a USDZ file.*Blender isn't installed"):
        pick_model(tmp_path)
    with pytest.raises(ValueError, match="blender.org"):
        load_mesh(tmp_path / "statue.usdz")


def test_without_blender_a_blend_file_is_still_picked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive, "find_blender", lambda: None)
    _touch(tmp_path, "statue.blend", "statue.usdz")
    Image.new("RGBA", (2, 2)).save(tmp_path / "albedo.png")
    assert pick_model(tmp_path).name == "statue.blend"  # Schem Gen reads .blend itself
    _touch(tmp_path, "stl/statue.stl")
    assert pick_model(tmp_path).name == "statue.blend"


def test_with_blender_a_direct_format_wins_but_a_blend_beats_stl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive, "find_blender", lambda: Path("/fake/blender"))
    _touch(tmp_path, "statue.blend", "statue.stl")
    assert pick_model(tmp_path).name == "statue.blend"
    _touch(tmp_path, "export/statue.fbx")
    assert pick_model(tmp_path).name == "statue.fbx"


def test_a_file_from_a_newer_blender_is_explained(tmp_path: Path) -> None:
    out = (
        "Blender 3.3.21 (hash e016c21db151)\nRead blend: x.blend\n"
        "File saved by a newer version of Blender (4.1), Blender 3.6 or later is needed to open it.\n"
    )
    msg = blender._explain(tmp_path / "girl.blend", out, "3.3.21")
    assert "saved by Blender 4.1" in msg and "your Blender 3.3.21" in msg and "update Blender" in msg


def test_blend_header_versions(tmp_path: Path) -> None:
    (tmp_path / "a.blend").write_bytes(b"BLENDER-v401RENDH")
    (tmp_path / "b.blend").write_bytes(b"BLENDER17-01v0500\x00")
    (tmp_path / "c.blend").write_bytes(b"\x28\xb5\x2f\xfd")  # zstd-compressed: header not readable
    assert blender._file_version(tmp_path / "a.blend") == "4.1"
    assert blender._file_version(tmp_path / "b.blend") == "5.0"
    assert blender._file_version(tmp_path / "c.blend") is None


MAKE_SCENE = r"""
import bpy, os, sys
out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
img = bpy.data.images.new("check", 2, 2)
img.pixels = [0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1]
img.filepath_raw = os.path.join(os.path.dirname(out), "textures", "check.png")
img.file_format = "PNG"
img.save()
img.filepath = "//textures/check.png"

def material(name, colour=None, image=None, shader="ShaderNodeBsdfPrincipled"):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    s = nt.nodes.new(shader)
    sock = s.inputs["Base Color"] if "Base Color" in s.inputs else s.inputs["Color"]
    if colour:
        sock.default_value = colour
    if image:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image
        nt.links.new(t.outputs["Color"], sock)
    nt.links.new(s.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m

bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0))
bpy.context.object.data.materials.append(material("Red", (1, 0, 0, 1)))
bpy.ops.mesh.primitive_plane_add(location=(0, 0, 3))
bpy.context.object.data.materials.append(material("Check", image=img))
bpy.ops.mesh.primitive_cube_add(location=(0, 4, 0))
bpy.context.object.data.materials.append(material("Green", (0, 1, 0, 1), shader="ShaderNodeBsdfDiffuse"))
bpy.ops.mesh.primitive_monkey_add(location=(0, -5, 0))
bpy.context.object.hide_set(True)
bpy.context.object.hide_viewport = True
bpy.ops.wm.save_as_mainfile(filepath=out)
"""


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> Path:
    exe = blender.find_blender()
    if exe is None:
        pytest.skip("Blender is not installed")
    folder = tmp_path_factory.mktemp("blend")
    script = folder.parent / f"{folder.name}-make.py"
    script.write_text(MAKE_SCENE)
    out = folder / "scene.blend"
    subprocess.run(
        [str(exe), "-b", "--factory-startup", "--python", str(script), "--", str(out)],
        capture_output=True,
        timeout=300,
        check=True,
    )
    return out


def _by_place(m: Mesh) -> dict[str, Material]:
    """Each material by where its triangles are (Y-up): which object it belongs to."""
    places = {(3, 0, 0): "cube", (0, 3, 0): "plane", (0, 0, -4): "green"}
    out: dict[str, Material] = {}
    for i, name in enumerate(m.material_names):
        centre = m.verts[m.tris[m.tri_material == i]].reshape(-1, 3).mean(axis=0)
        key = (int(round(centre[0])), int(round(centre[1])), int(round(centre[2])))
        out[places.get(key, str(centre))] = m.materials[name]
    return out


@pytest.mark.parametrize("reader", ["blender", "built-in"])
def test_a_blend_scene_comes_in_coloured_and_standing_up(scene: Path, reader: str) -> None:
    mesh = load_mesh(scene) if reader == "blender" else load_blend(scene)
    mats = _by_place(mesh)
    assert set(mats) == {"cube", "plane", "green"}  # the hidden monkey is left out
    red, green, plane = mats["cube"], mats["green"], mats["plane"]
    assert isinstance(red, SolidMaterial) and np.allclose(red.colour, (1, 0, 0, 1), atol=0.01)
    assert isinstance(green, SolidMaterial) and np.allclose(green.colour, (0, 1, 0, 1), atol=0.01)
    assert isinstance(plane, TexturedMaterial)
    assert mesh.missing_files == []


@pytest.mark.parametrize("reader", ["blender", "built-in"])
def test_a_blend_textures_are_found_beside_it_or_reported(scene: Path, tmp_path: Path, reader: str) -> None:
    load = load_mesh if reader == "blender" else load_blend
    moved = tmp_path / "moved"
    (moved / "maps").mkdir(parents=True)
    (moved / "scene.blend").write_bytes(scene.read_bytes())
    (moved / "maps" / "check.png").write_bytes((scene.parent / "textures" / "check.png").read_bytes())
    assert load(moved / "scene.blend").missing_files == []

    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "scene.blend").write_bytes(scene.read_bytes())
    assert load(alone / "scene.blend").missing_files == ["textures/check.png"]
