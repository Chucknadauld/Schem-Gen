from __future__ import annotations

import numpy as np
import pytest
import trimesh

from schemgen.mesh import Mesh, SolidMaterial, TexturedMaterial, Transparency
from schemgen.voxelise import VoxeliseSettings, fit_mesh, lattice_hits, sample_texture, voxelise
from schemgen.voxelise.fill import fill_interior, hollow, interior_mask
from tests.conftest import CUBE_TRIS, CUBE_VERTS, solid_mesh


def test_fit_mesh_scale_and_parity(cube_mesh):
    v = fit_mesh(cube_mesh, VoxeliseSettings(size=9))
    assert v[:, 1].min() == pytest.approx(-4) and v[:, 1].max() == pytest.approx(4)
    v = fit_mesh(cube_mesh, VoxeliseSettings(size=8))  # even → +0.5 on the constraint axis only
    assert v[:, 1].min() == pytest.approx(-3) and v[:, 1].max() == pytest.approx(4)
    assert v[:, 0].min() == pytest.approx(-3.5)
    v = fit_mesh(cube_mesh, VoxeliseSettings(size=8, constraint_axis="x"))
    assert v[:, 0].min() == pytest.approx(-3) and v[:, 1].min() == pytest.approx(-3.5)
    v = fit_mesh(cube_mesh, VoxeliseSettings(size_xyz=(5, 9, 3)))
    np.testing.assert_allclose(v.max(axis=0) - v.min(axis=0), [4, 8, 2])
    v = fit_mesh(cube_mesh, VoxeliseSettings(voxel_size=0.25))
    np.testing.assert_allclose(v.max(axis=0) - v.min(axis=0), [4, 4, 4])


def test_fit_mesh_errors():
    flat = solid_mesh([(0, 0, 0), (1, 0, 0), (1, 0, 1)], [[0, 1, 2]])
    with pytest.raises(ValueError, match="zero extent"):
        fit_mesh(flat, VoxeliseSettings(size=5))
    fit_mesh(flat, VoxeliseSettings(size=5, constraint_axis="x"))


@pytest.mark.parametrize("algorithm", ["ray", "bvh_ray"])
def test_cube_odd_size_is_exact_shell(cube_mesh, algorithm):
    g = voxelise(cube_mesh, VoxeliseSettings(algorithm=algorithm, size=9, multisample=False))
    assert g.dims.tolist() == [9, 9, 9]
    assert g.bounds_min.tolist() == [-4, -4, -4]
    assert g.count == 9**3 - 7**3  # hollow shell, all faces land on integer lattice planes
    assert interior_mask(g).sum() == 7**3


@pytest.mark.parametrize("algorithm", ["ray", "bvh_ray"])
def test_cube_even_size_dims(cube_mesh, algorithm):
    g = voxelise(cube_mesh, VoxeliseSettings(algorithm=algorithm, size=8, multisample=False))
    assert g.dims[1] == 8
    assert g.bounds_min[1] == -3 and g.bounds_max[1] == 4
    assert g.count > 0


def test_flat_quad_count():
    quad = solid_mesh([(0, 0, 0), (4, 0, 0), (4, 0, 4), (0, 0, 4)], [[0, 1, 2], [0, 2, 3]])
    g = voxelise(quad, VoxeliseSettings(size=5, constraint_axis="x", multisample=False))
    assert g.dims.tolist() == [5, 1, 5]
    assert g.count == 25


def test_tetrahedron():
    tet = solid_mesh(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    )
    g = voxelise(tet, VoxeliseSettings(size=11, multisample=False))
    assert g.dims[1] == 11
    assert 60 < g.count < 400


def test_sphere_shell_is_closed_and_algorithms_agree():
    sph = trimesh.creation.icosphere(subdivisions=3)
    mesh = solid_mesh(sph.vertices, sph.faces)
    a = voxelise(mesh, VoxeliseSettings(algorithm="ray", size=40, multisample=False))
    b = voxelise(mesh, VoxeliseSettings(algorithm="bvh_ray", size=40, multisample=False))
    assert a.dims[1] == 40
    np.testing.assert_array_equal(a.coords, b.coords)  # same hit set, different sampling point only
    inner = interior_mask(a).sum()
    assert inner > 0.5 * (4 / 3 * np.pi * 19.5**3) * 0.8  # a closed shell encloses most of the ball
    filled = fill_interior(a)
    assert filled.count == a.count + inner
    assert hollow(filled).count == a.count


def test_overlap_rule_average_vs_first():
    verts = [(0, 0, 0), (4, 0, 0), (4, 0, 4), (0, 0, 4)]
    tris = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = Mesh(
        verts=np.asarray(verts, dtype=np.float32),
        tris=tris,
        tri_material=np.array([0, 0, 1, 1], dtype=np.int32),
        material_names=["red", "blue"],
        materials={
            "red": SolidMaterial(np.array([1, 0, 0, 1], np.float32)),
            "blue": SolidMaterial(np.array([0, 0, 1, 1], np.float32)),
        },
    )
    avg = voxelise(mesh, VoxeliseSettings(size=5, constraint_axis="x", multisample=False))
    assert avg.count == 25
    assert avg.collisions.max() >= 2
    centre = avg.index_of([[0, 0, 0]])[0]
    np.testing.assert_allclose(avg.colours[centre], [0.5, 0, 0.5, 1], atol=1e-6)
    first = voxelise(
        mesh, VoxeliseSettings(size=5, constraint_axis="x", multisample=False, overlap_rule="first")
    )
    np.testing.assert_allclose(first.colours[first.index_of([[0, 0, 0]])[0]], [1, 0, 0, 1])


def _textured_quad(image, interpolation="nearest", transparency=None):
    verts = np.array([(0, 0, 0), (4, 0, 0), (4, 0, 4), (0, 0, 4)], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
    mat = TexturedMaterial(image=image, interpolation=interpolation, extension="clamp")
    if transparency is not None:
        mat.transparency = transparency
    return Mesh(verts, tris, np.zeros(2, np.int32), ["t"], {"t": mat}, tri_uvs=uvs[tris])


def test_textured_colours_and_alpha_discard():
    img = np.zeros((2, 2, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[1, 0, 0] = 255  # bottom-left (v=0, u=0) red; image rows are top-down so row 1 is v≈0
    img[1, 1, 1] = 255  # bottom-right green
    img[0, 0, 2] = 255  # top-left blue
    mesh = _textured_quad(img)
    g = voxelise(mesh, VoxeliseSettings(size=5, constraint_axis="x", multisample=False))
    assert g.count == 25
    c = g.colours[g.index_of([[-2, 0, -2]])[0]]  # u≈0, v≈0 corner
    np.testing.assert_allclose(c, [1, 0, 0, 1])
    c = g.colours[g.index_of([[2, 0, -2]])[0]]
    np.testing.assert_allclose(c, [0, 1, 0, 1])
    c = g.colours[g.index_of([[-2, 0, 2]])[0]]
    np.testing.assert_allclose(c, [0, 0, 1, 1])
    # fully transparent texture + diffuse alpha → nothing survives
    img2 = np.zeros((2, 2, 4), dtype=np.uint8)
    mesh2 = _textured_quad(img2, transparency=Transparency(mode="diffuse_alpha"))
    g2 = voxelise(mesh2, VoxeliseSettings(size=5, constraint_axis="x", multisample=False))
    assert g2.count == 0


def test_multisample_is_deterministic_and_blurs():
    img = np.zeros((2, 2, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[:, 0, 0] = 255  # left half red, right half black
    mesh = _textured_quad(img)
    a = voxelise(mesh, VoxeliseSettings(size=5, constraint_axis="x", multisample=True, seed=3))
    b = voxelise(mesh, VoxeliseSettings(size=5, constraint_axis="x", multisample=True, seed=3))
    np.testing.assert_array_equal(a.colours, b.colours)
    mid = a.colours[a.index_of([[0, 0, 0]])[0]]
    assert 0.05 < mid[0] < 0.95  # jittered samples straddle the colour boundary


def test_sample_texture_repeat_and_linear():
    img = np.zeros((1, 4, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[0, :, 0] = [0, 85, 170, 255]
    mat = TexturedMaterial(image=img, interpolation="nearest", extension="repeat")
    c = sample_texture(mat, [[1.25, 0.5], [-0.25, 0.5], [2.0, 0.5]])
    # 1.25 → frac 0.25; -0.25 → 1 - 0.25 = 0.75; an integer 2.0 → 1.0 (v1 `_correctTexcoord`)
    np.testing.assert_allclose(c[:, 0] * 255, [85, 255, 255], atol=1)
    mat.interpolation = "linear"
    mat.extension = "clamp"
    c = sample_texture(mat, [[0.5, 0.5]])
    assert 85 / 255 < c[0, 0] < 255 / 255


def test_lattice_hits_edges_and_parallel():
    tri = np.array([[[0, 0, 0], [2, 0, 0], [0, 0, 2]]], dtype=np.float64)
    idx, pts = lattice_hits(tri, 1)  # rays along +y through the XZ lattice
    assert len(idx) == 6  # lattice points with x+z<=2 inside the right triangle incl. edges
    idx_x, _ = lattice_hits(tri, 0)  # rays along x are parallel to the triangle plane → none
    assert len(idx_x) == 0


def test_unknown_algorithm(cube_mesh):
    with pytest.raises(ValueError, match="Unknown voxeliser"):
        voxelise(cube_mesh, VoxeliseSettings(algorithm="magic"))


def test_longest_axis_fits_the_longest_side():
    from schemgen.mesh import resolve_axis

    assert resolve_axis("longest", [4.0, 2.0, 1.0]) == "x"
    assert resolve_axis("longest", [1.0, 1.0, 3.0]) == "z"
    assert resolve_axis("longest", [2.0, 2.0, 2.0]) == "y"  # ties keep the usual height axis
    assert resolve_axis("z", [9.0, 1.0, 1.0]) == "z"
    with pytest.raises(ValueError):
        resolve_axis("w", [1, 1, 1])
    # a box lying on its side (long in x, then z): its longest side gets `size` blocks
    for verts, axis in (
        (CUBE_VERTS * [4, 1, 2], 0),
        (CUBE_VERTS * [1, 2, 5], 2),
        (CUBE_VERTS * [1, 3, 1], 1),
    ):
        mesh = solid_mesh(verts, CUBE_TRIS)
        grid = voxelise(
            mesh, VoxeliseSettings(algorithm="ray", constraint_axis="longest", size=20, multisample=False)
        )
        assert grid.dims[axis] == 20 and max(grid.dims) == 20
