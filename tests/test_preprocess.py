from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import CUBE_TRIS, CUBE_VERTS, solid_mesh
from voxelforge.preprocess import (
    PreprocessContext,
    apply_preprocess,
    parse_op_string,
    rotation_matrix,
)


def test_parse_op_string():
    assert parse_op_string("rotate=90,0,0") == {"rotate": [90, 0, 0]}
    assert parse_op_string("swap_yz") == {"swap_yz": True}
    assert parse_op_string("scale=2.5") == {"scale": 2.5}
    assert parse_op_string("decimate=target_tris=5000") == {"decimate": {"target_tris": 5000}}
    assert parse_op_string("mirror=x") == {"mirror": "x"}


def test_rotation_matrix_axes():
    r = rotation_matrix(90, 0, 0)
    np.testing.assert_allclose(r @ [0, 1, 0], [0, 0, 1], atol=1e-9)
    r = rotation_matrix(0, 90, 0)
    np.testing.assert_allclose(r @ [0, 0, 1], [1, 0, 0], atol=1e-9)
    r = rotation_matrix(0, 0, 90)
    np.testing.assert_allclose(r @ [1, 0, 0], [0, 1, 0], atol=1e-9)


def test_ops_on_cube(cube_mesh):
    m = apply_preprocess(cube_mesh, [{"rotate": [90, 0, 0]}])
    lo, hi = m.bounds()
    np.testing.assert_allclose(lo, [0, -1, 0], atol=1e-6)
    np.testing.assert_allclose(hi, [1, 0, 1], atol=1e-6)

    m = apply_preprocess(cube_mesh, [{"scale": 2}, {"translate": [1, 2, 3]}])
    np.testing.assert_allclose(m.bounds()[0], [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(m.dims(), [2, 2, 2], atol=1e-6)

    m = apply_preprocess(cube_mesh, [{"scale": [1, 2, 3]}])
    np.testing.assert_allclose(m.dims(), [1, 2, 3], atol=1e-6)

    m = apply_preprocess(cube_mesh, ["center"])
    np.testing.assert_allclose(m.centre(), [0, 0, 0], atol=1e-6)

    m = apply_preprocess(cube_mesh, [{"translate": [0, -5, 0]}, "drop_to_floor"])
    assert m.bounds()[0][1] == pytest.approx(0.0)


def test_mirror_flips_winding_and_sign(cube_mesh):
    m = apply_preprocess(cube_mesh, [{"mirror": "x"}])
    np.testing.assert_allclose(m.bounds()[0], [-1, 0, 0], atol=1e-6)
    # outward normals stay outward: the -x face triangles now face +x
    n = m.face_normals()
    assert n[:, 0].max() > 0.99 and n[:, 0].min() < -0.99


def test_swap_yz_is_z_up_to_y_up():
    m = solid_mesh([(0, 0, 0), (1, 0, 0), (0, 0, 5)], [[0, 1, 2]])
    out = apply_preprocess(m, ["swap_yz"])
    lo, hi = out.bounds()
    assert hi[1] == pytest.approx(5.0)  # old z becomes y
    assert abs(hi[2] - lo[2]) == pytest.approx(0.0, abs=1e-6)


def test_script_op(tmp_path, cube_mesh):
    script = tmp_path / "pre.py"
    script.write_text("def apply(mesh, ctx):\n    return mesh.with_verts(mesh.verts * 3)\n")
    out = apply_preprocess(cube_mesh, [{"script": str(script)}], PreprocessContext(base_dir=tmp_path))
    np.testing.assert_allclose(out.dims(), [3, 3, 3], atol=1e-6)


def test_unknown_op(cube_mesh):
    with pytest.raises(ValueError, match="Unknown preprocess op"):
        apply_preprocess(cube_mesh, [{"explode": True}])


def test_normals_follow_rotation():
    m = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    m.tri_normals = np.repeat(m.face_normals()[:, None, :], 3, axis=1)
    out = apply_preprocess(m, [{"rotate": [0, 0, 90]}])
    np.testing.assert_allclose(out.tri_normals[:, 0], out.face_normals(), atol=1e-5)
