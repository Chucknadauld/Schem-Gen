""".blend files without Blender (schemgen/importers/blend.py): the scene in tests/data/scene.blend
(made by tests/data/make_blend_fixture.py in Blender 3.3, gzip-compressed) read by the built-in
reader, and when load_mesh picks it over Blender."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from schemgen.importers import blender, load_mesh
from schemgen.importers.archive import pick_model
from schemgen.importers.blend import _fan, _flip_name, load_blend
from schemgen.importers.blendfile import ZSTD_MAGIC, BlendError, BlendFile
from schemgen.mesh import Mesh, SolidMaterial, TexturedMaterial

SCENE = Path(__file__).parent / "data" / "scene.blend"


def _box(m: Mesh, name: str) -> tuple[np.ndarray, np.ndarray]:
    i = m.material_names.index(name)
    v = m.verts[np.unique(m.tris[m.tri_material == i])]
    return v.min(axis=0), v.max(axis=0)


@pytest.fixture(scope="module")
def scene() -> Mesh:
    return load_blend(SCENE)


def test_the_visible_objects_come_in_y_up_with_their_materials(scene: Mesh) -> None:
    assert set(scene.material_names) == {"Red", "Blue", "Yellow", "Grey", "Green", "Check", "Purple"}
    assert scene.verts[:, 1].min() > -7.5  # the three hidden cubes (y -8, -12, -16) are left out
    assert scene.warnings == [] and scene.missing_files == []
    # parented to a rotated, scaled empty, with a quaternion rotation of its own
    lo, hi = _box(scene, "Red")
    assert np.allclose((lo + hi) / 2, (np.sqrt(2), 5, -np.sqrt(2)), atol=1e-3)
    assert np.allclose(hi - lo, (3.414, 2.828, 3.414), atol=1e-3)


def test_modifiers_and_shape_keys_are_applied(scene: Mesh) -> None:
    lo, hi = _box(scene, "Blue")  # Mirror on X: the cube and its copy
    assert np.allclose(lo, (-8.5, -0.5, -0.5)) and np.allclose(hi, (-3.5, 0.5, 0.5))
    lo, hi = _box(scene, "Yellow")  # Armature: the bone is posed 90° about X, so the leg lies down
    assert np.allclose(lo, (5.7, -0.3, 0), atol=1e-3) and np.allclose(hi, (6.3, 0.3, 1), atol=1e-3)
    lo, hi = _box(scene, "Grey")  # shape key "Up" (+2) at 0.5
    assert np.allclose(lo[1], 1) and np.allclose(hi[1], 1)


def test_material_colours_follow_the_nodes(scene: Mesh) -> None:
    mats = scene.materials
    assert all(isinstance(mats[n], SolidMaterial) for n in ("Red", "Blue", "Green", "Grey", "Purple"))
    assert np.allclose(mats["Green"].colour, (0, 1, 0, 1))  # an RGB node inside a node group
    assert np.allclose(mats["Grey"].colour[:3], 0.4845, atol=1e-3)  # linear 0.2 shown as sRGB
    assert np.allclose(mats["Purple"].colour, (0.7354, 0, 1, 1), atol=1e-3)  # Diffuse BSDF
    check = mats["Check"]
    assert isinstance(check, TexturedMaterial)
    assert check.image.shape == (2, 2, 4) and check.interpolation == "nearest"
    assert check.transparency.mode == "diffuse_alpha"  # its alpha drives the shader's Alpha
    assert sorted(check.image[..., 3].ravel().tolist()) == [0, 0, 255, 255]
    assert scene.tri_uvs is not None


def test_load_mesh_reads_a_blend_without_blender(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(blender, "find_blender", lambda: None)
    mesh = load_mesh(SCENE)
    assert "Check" in mesh.materials and mesh.triangle_count > 0
    from schemgen.importers import archive

    monkeypatch.setattr(archive, "find_blender", lambda: None)
    (tmp_path / "statue.blend").write_bytes(SCENE.read_bytes())
    (tmp_path / "statue.stl").write_bytes(b"x" * 10)
    assert pick_model(tmp_path).name == "statue.blend"  # it carries colour; the STL doesn't


def test_a_blend_newer_than_the_installed_blender_is_read_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def no(*_a: object, **_k: object) -> None:
        raise AssertionError("Blender should not be run for a file it can't open")

    monkeypatch.setattr(blender, "find_blender", lambda: Path("/fake/blender"))
    monkeypatch.setattr(blender, "blender_version", lambda _b: (3, 3, 21))
    monkeypatch.setattr(blender, "_file_version", lambda _p: "4.1")
    monkeypatch.setattr(blender, "convert_with_blender", no)
    assert load_mesh(SCENE).triangle_count > 0


def test_when_blender_fails_the_built_in_reader_takes_over(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(path: Path, _b: Path) -> None:
        raise ValueError(f"Blender could not convert {path.name}: boom")

    monkeypatch.setattr(blender, "find_blender", lambda: Path("/fake/blender"))
    monkeypatch.setattr(blender, "_blender_can_open", lambda _b, _p: True)
    monkeypatch.setattr(blender, "convert_with_blender", fail)
    mesh = load_mesh(SCENE)
    assert any("boom" in w and "own .blend reader" in w for w in mesh.warnings)


def _as_blender_5_layout(data: bytes) -> bytes:
    """The same file with Blender 5.0's header and 64-bit block headers."""
    assert data[:12] == b"BLENDER-v303"
    out = [b"BLENDER17-01v0500"]
    pos = 12
    old = struct.Struct("<4siQii")  # code, len, old, sdna, nr
    new = struct.Struct("<4siQqq")  # code, sdna, old, len, nr
    while pos < len(data):
        code, size, addr, sdna, nr = old.unpack_from(data, pos)
        out.append(new.pack(code, sdna, addr, size, nr))
        pos += old.size
        out.append(data[pos : pos + size])
        pos += size
        if code == b"ENDB":
            break
    return b"".join(out)


def test_blender_5_block_layout(tmp_path: Path) -> None:
    path = tmp_path / "five.blend"
    path.write_bytes(_as_blender_5_layout(gzip.decompress(SCENE.read_bytes())))
    assert BlendFile(path).version == (5, 0)
    mesh = load_blend(path)
    assert set(mesh.material_names) == {"Red", "Blue", "Yellow", "Grey", "Green", "Check", "Purple"}


def test_files_it_cannot_read_say_why(tmp_path: Path) -> None:
    (tmp_path / "a.blend").write_bytes(b"not a blend")
    with pytest.raises(BlendError, match="not a Blender file"):
        BlendFile(tmp_path / "a.blend")
    try:
        import zstandard  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        (tmp_path / "b.blend").write_bytes(ZSTD_MAGIC + b"\0" * 32)
        with pytest.raises(BlendError, match="Compress"):
            BlendFile(tmp_path / "b.blend")


def test_polygons_are_fanned_into_triangles() -> None:
    tris, face = _fan(np.array([0, 3]), np.array([3, 5]))
    assert tris.tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6], [3, 6, 7]]
    assert face.tolist() == [0, 1, 1, 1]


def test_mirror_names() -> None:
    assert _flip_name("hand.L") == "hand.R"
    assert _flip_name("Thigh_r") == "Thigh_l"
    assert _flip_name("L_arm") == "R_arm"
    assert _flip_name("LeftFoot") == "RightFoot"
    assert _flip_name("Spine") == "Spine"
