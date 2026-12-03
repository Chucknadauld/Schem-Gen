from __future__ import annotations

import numpy as np
import pytest
import trimesh

from schemgen.importers import load_mesh
from schemgen.mesh import SolidMaterial, TexturedMaterial, repair_materials
from tests.conftest import CUBE_TRIS, CUBE_VERTS, solid_mesh, write_obj, write_png


def _quad_obj(tmp_path, mtl_text=None, usemtl="skin", uvs=((0, 0), (1, 0), (1, 1), (0, 1))):
    if mtl_text is not None:
        (tmp_path / "m.mtl").write_text(mtl_text)
    return write_obj(
        tmp_path / "quad.obj",
        verts=[(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)],
        faces=[["1/1/1", "2/2/1", "3/3/1", "4/4/1"]],
        uvs=uvs,
        normals=[(0, 1, 0)],
        mtl="m.mtl" if mtl_text is not None else None,
        usemtl=usemtl,
    )


def test_obj_quad_fan_triangulation_uvs_normals_and_kd(tmp_path):
    path = _quad_obj(tmp_path, "newmtl skin\nKd 0.2 0.4 0.6\nd 0.5\n")
    mesh = load_mesh(path)
    assert mesh.triangle_count == 2
    assert mesh.vertex_count == 4
    assert mesh.tri_uvs is not None and mesh.tri_uvs.shape == (2, 3, 2)
    assert mesh.tri_normals is not None and mesh.tri_normals.shape == (2, 3, 3)
    mat = mesh.materials["skin"]
    assert isinstance(mat, SolidMaterial)
    np.testing.assert_allclose(mat.colour, [0.2, 0.4, 0.6, 0.5], atol=1e-6)
    # the unused default material is dropped by repair_materials
    assert "DEFAULT_UNASSIGNED" not in mesh.materials


def test_obj_textured_material_and_auto_repeat(tmp_path):
    px = np.zeros((2, 2, 4), dtype=np.uint8)
    px[..., 3] = 255
    px[0, 0, 0] = 255
    write_png(tmp_path / "tex.png", px)
    path = _quad_obj(tmp_path, "newmtl skin\nmap_Kd tex.png\n", uvs=((0, 0), (2, 0), (2, 1), (0, 1)))
    mesh = load_mesh(path)
    mat = mesh.materials["skin"]
    assert isinstance(mat, TexturedMaterial)
    assert mat.image.shape == (2, 2, 4)
    assert mat.extension == "repeat"  # a UV of 2.0 is outside [0,1]
    assert mat.interpolation == "linear"


def test_obj_missing_texture_falls_back_to_magenta_with_warning(tmp_path):
    path = _quad_obj(tmp_path, "newmtl skin\nmap_Kd nope.png\n")
    mesh = load_mesh(path)
    mat = mesh.materials["skin"]
    assert isinstance(mat, SolidMaterial)
    np.testing.assert_allclose(mat.colour, [1, 0, 1, 1])
    assert any("not found" in w for w in mesh.warnings)


def test_obj_undefined_material_gets_deterministic_solid(tmp_path):
    path = _quad_obj(tmp_path, "newmtl other\nKd 1 1 1\n", usemtl="ghost")
    mesh = load_mesh(path)
    assert isinstance(mesh.materials["ghost"], SolidMaterial)
    assert mesh.materials["ghost"].needs_attention
    assert "other" not in mesh.materials  # unused → dropped
    again = load_mesh(path)
    np.testing.assert_array_equal(mesh.materials["ghost"].colour, again.materials["ghost"].colour)


def test_material_override_from_config(tmp_path):
    path = _quad_obj(tmp_path, "newmtl skin\nKd 1 1 1\n")
    mesh = load_mesh(path, material_overrides={"skin": {"type": "solid", "colour": "#aabbcc"}})
    np.testing.assert_allclose(
        mesh.materials["skin"].colour, [0xAA / 255, 0xBB / 255, 0xCC / 255, 1], atol=1e-6
    )


def test_obj_negative_indices_and_no_faces(tmp_path):
    p = write_obj(tmp_path / "neg.obj", verts=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], faces=[["-3", "-2", "-1"]])
    mesh = load_mesh(p)
    assert mesh.triangle_count == 1
    (tmp_path / "empty.obj").write_text("v 0 0 0\n")
    with pytest.raises(ValueError, match="no triangles"):
        load_mesh(tmp_path / "empty.obj")


@pytest.mark.parametrize("file_type", ["stl", "stl_ascii"])
def test_stl_binary_and_ascii(tmp_path, file_type):
    box = trimesh.creation.box()
    p = tmp_path / "box.stl"
    data = box.export(file_type=file_type)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    mesh = load_mesh(p)
    assert mesh.triangle_count == 12
    assert list(mesh.materials) == ["stl"]
    assert isinstance(mesh.materials["stl"], SolidMaterial)
    np.testing.assert_allclose(mesh.dims(), [1, 1, 1], atol=1e-6)


def test_glb_roundtrip(tmp_path):
    box = trimesh.creation.box()
    p = tmp_path / "box.glb"
    p.write_bytes(trimesh.Scene(box).export(file_type="glb"))
    mesh = load_mesh(p)
    assert mesh.triangle_count == 12
    assert len(mesh.materials) == 1


def test_image_plane_vertical_and_flat(tmp_path):
    px = np.zeros((3, 4, 4), dtype=np.uint8)
    px[..., 3] = 255
    p = write_png(tmp_path / "img.png", px)
    mesh = load_mesh(p)
    assert mesh.triangle_count == 2
    np.testing.assert_allclose(mesh.dims(), [3, 2, 0])
    flat = load_mesh(p, image_axis="flat")
    np.testing.assert_allclose(flat.dims(), [3, 0, 2])
    assert isinstance(mesh.materials["image"], TexturedMaterial)
    assert mesh.materials["image"].transparency.mode == "diffuse_alpha"


def test_validate_messages(cube_mesh):
    assert cube_mesh.validate("y") == [
        "Mesh has no vertex normals; face normals will be used where normals are needed (NCRB)"
    ]
    flat = solid_mesh([(0, 0, 0), (1, 0, 0), (1, 0, 1)], [[0, 1, 2]])
    with pytest.raises(ValueError, match="2-D"):
        flat.validate("y")
    flat.validate("x")  # fine along x
    empty = solid_mesh(np.zeros((0, 3)), np.zeros((0, 3)))
    with pytest.raises(ValueError, match="No vertices"):
        empty.validate()


def test_unsupported_extension(tmp_path):
    (tmp_path / "x.foo").write_text("")
    with pytest.raises(ValueError, match="Unsupported"):
        load_mesh(tmp_path / "x.foo")


def test_face_normals_unit_length():
    mesh = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    n = mesh.face_normals()
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)
    assert repair_materials(mesh).materials  # idempotent on a clean mesh


def test_obj_vertex_colours_are_kept(tmp_path):
    import numpy as np

    from schemgen.importers.obj import VERTEX_COLOUR_MATERIAL
    from schemgen.voxelise.base import sample_texture

    path = tmp_path / "painted.obj"
    path.write_text(
        "v 0 0 0 0.6 0.3 0.2\nv 1 0 0 0.5 0.4 0.3\nv 0 1 0 0.7 0.35 0.25\nv 1 1 0 0.4 0.45 0.5\n"
        "f 1 2 3\nf 2 4 3\n"
    )
    mesh = load_mesh(path)
    assert mesh.material_names[int(mesh.tri_material[0])] == VERTEX_COLOUR_MATERIAL
    mat = mesh.materials[VERTEX_COLOUR_MATERIAL]
    cols = np.array([[0.6, 0.3, 0.2], [0.5, 0.4, 0.3], [0.7, 0.35, 0.25], [0.4, 0.45, 0.5]])
    uvs = mesh.corner_uvs().astype(np.float64)
    for t, tri in enumerate(mesh.tris):
        for w in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [0.2, 0.5, 0.3]):
            w = np.array(w, dtype=np.float64)
            got = sample_texture(mat, (w[:, None] * uvs[t]).sum(0)[None])[0, :3]
            assert np.abs(got - w @ cols[tri]).max() < 2 / 255  # the corners' blend, not a guess


def test_obj_reports_missing_mtl_and_textures(tmp_path):
    obj = tmp_path / "m.obj"
    obj.write_text(
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl a\nf 1/1 2/2 3/3\n"
    )
    assert load_mesh(obj).missing_files == ["m.mtl"]
    (tmp_path / "m.mtl").write_text("newmtl a\nmap_Kd maps\\skin.png\n")
    assert load_mesh(obj).missing_files == ["maps/skin.png"]
