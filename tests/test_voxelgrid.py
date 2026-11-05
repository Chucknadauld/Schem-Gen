from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import grid_from
from voxelforge.voxelgrid import VoxelGrid, decode_keys, encode_keys, js_round


def test_keys_roundtrip_and_js_round():
    coords = np.array([[0, 0, 0], [-5, 7, 3], [1000, -1000, 12]], dtype=np.int32)
    np.testing.assert_array_equal(decode_keys(encode_keys(coords)), coords)
    np.testing.assert_array_equal(js_round([0.5, -0.5, 1.5, -1.5, 2.4, -2.6]), [1, 0, 2, -1, 2, -3])


def test_from_hits_average_and_first():
    pos = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    col = np.array([[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.float32)
    g = VoxelGrid.from_hits(pos, col, "average")
    assert g.count == 2
    i = g.index_of([[0, 0, 0]])[0]
    np.testing.assert_allclose(g.colours[i], [0.5, 0, 0.5, 1])
    assert g.collisions[i] == 2
    g2 = VoxelGrid.from_hits(pos, col, "first")
    np.testing.assert_allclose(g2.colours[g2.index_of([[0, 0, 0]])[0]], [1, 0, 0, 1])
    with pytest.raises(ValueError):
        VoxelGrid.from_hits(pos, col, "median")


def test_alpha_zero_discarded():
    pos = np.array([[0, 0, 0], [1, 0, 0]])
    col = np.array([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=np.float32)
    g = VoxelGrid.from_hits(pos, col)
    assert g.count == 1
    assert g.coords.tolist() == [[1, 0, 0]]


def test_lookup_bounds_dense():
    g = grid_from([[0, 0, 0], [2, 1, -1], [-3, 4, 2]], [[1, 1, 1, 1]])
    np.testing.assert_array_equal(g.bounds_min, [-3, 0, -1])
    np.testing.assert_array_equal(g.bounds_max, [2, 4, 2])
    np.testing.assert_array_equal(g.dims, [6, 5, 4])
    np.testing.assert_array_equal(g.index_of([[2, 1, -1], [9, 9, 9], [0, 0, 0]]) >= 0, [True, False, True])
    assert g.contains([[-3, 4, 2]]).all()
    mask = g.dense_mask()
    assert mask.shape == (6, 5, 4) and mask.sum() == 3
    assert mask[3, 0, 1]  # (0,0,0) - min


def test_sorted_invariant_and_duplicates():
    g = grid_from([[5, 0, 0], [0, 0, 0]], [[1, 0, 0, 1], [0, 1, 0, 1]])
    assert g.coords[0].tolist() == [0, 0, 0]
    np.testing.assert_allclose(g.colours[0], [0, 1, 0, 1])  # colours follow their coords
    with pytest.raises(ValueError, match="duplicate"):
        grid_from([[0, 0, 0], [0, 0, 0]], [[1, 1, 1, 1]])


def test_npz_roundtrip(tmp_path):
    g = grid_from([[0, 0, 0], [1, 2, 3]], [[0.1, 0.2, 0.3, 1], [0.4, 0.5, 0.6, 1]])
    g.save_npz(tmp_path / "g.npz")
    g2 = VoxelGrid.load_npz(tmp_path / "g.npz")
    np.testing.assert_array_equal(g.coords, g2.coords)
    np.testing.assert_allclose(g.colours, g2.colours)


def test_empty_grid():
    g = VoxelGrid.empty()
    assert g.count == 0 and g.dims.tolist() == [0, 0, 0]
    assert g.index_of([[0, 0, 0]]).tolist() == [-1]
