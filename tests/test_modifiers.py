from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import grid_from
from voxelforge.modifiers import (
    ModifierContext,
    apply_voxel_modifiers,
    normalise_modifier,
    parse_modifier_string,
)
from voxelforge.modifiers.voxel.dither import BAYER_4x4x4, ordered_offsets
from voxelforge.modifiers.voxel.quantise import bin_colours


def test_parse_modifier_strings():
    assert parse_modifier_string("dither:mode=ordered,magnitude=32") == {
        "dither": {"mode": "ordered", "magnitude": 32}
    }
    assert parse_modifier_string("quantise:5") == {"quantise": 5}
    assert parse_modifier_string("hollow_fill") == {"hollow_fill": {}}
    assert normalise_modifier({"quantise": 5}) == ("quantise", {"value": 5})
    assert normalise_modifier({"name": "dither", "mode": "random"}) == ("dither", {"mode": "random"})


def test_quantise_bin_formula():
    c = np.array([[0.35, 1.0, 0.0, 0.1]], dtype=np.float32)
    out = bin_colours(c, 5.0)
    np.testing.assert_allclose(out[0] * 255, [51, 255, 0, 51], atol=1e-4)  # alpha uses ceil
    g = grid_from([[0, 0, 0]], [[0.35, 1.0, 0.0, 1.0]])
    g2 = apply_voxel_modifiers(g, [{"quantise": {"factor": 5}}])
    np.testing.assert_allclose(g2.colours[0] * 255, [51, 255, 0, 255], atol=1e-4)
    with pytest.raises(ValueError):
        bin_colours(c, 0)


def test_ordered_dither_hits_all_64_values_once():
    coords = np.array([[x, y, z] for z in range(4) for y in range(4) for x in range(4)])
    off = ordered_offsets(coords, 64.0)  # (M/64 - 0.5) * 64 = M - 32
    assert sorted(np.round(off).astype(int).tolist()) == list(range(-32, 32))
    assert sorted(BAYER_4x4x4.tolist()) == list(range(64))
    # negative coordinates use |x % 4| like v1
    neg = ordered_offsets(np.array([[-1, 0, 0]]), 64.0)
    pos = ordered_offsets(np.array([[1, 0, 0]]), 64.0)
    assert neg[0] == pos[0]


def test_dither_applied_in_0_255_space_same_offset_for_rgb():
    coords = np.array([[x, y, z] for z in range(4) for y in range(4) for x in range(4)])
    g = grid_from(coords, [[0.5, 0.5, 0.5, 1.0]])
    out = apply_voxel_modifiers(g, [{"dither": {"mode": "ordered", "magnitude": 32}}])
    delta = (out.colours[:, :3] - 0.5) * 255
    np.testing.assert_allclose(delta[:, 0], delta[:, 1])
    np.testing.assert_allclose(delta[:, 0], delta[:, 2])
    assert delta[:, 0].max() == pytest.approx(31 / 64 * 32, abs=1e-3)
    assert delta[:, 0].min() == pytest.approx(-16, abs=1e-3)
    np.testing.assert_array_equal(out.colours[:, 3], 1.0)
    rnd1 = apply_voxel_modifiers(
        g, [{"dither": {"mode": "random", "magnitude": 32}}], ModifierContext(seed=7)
    )
    rnd2 = apply_voxel_modifiers(
        g, [{"dither": {"mode": "random", "magnitude": 32}}], ModifierContext(seed=7)
    )
    np.testing.assert_array_equal(rnd1.colours, rnd2.colours)
    assert np.abs((rnd1.colours[:, 0] - 0.5) * 255).max() <= 16


def test_hollow_fill_modifier():
    coords = np.array(
        [[x, y, z] for x in range(3) for y in range(3) for z in range(3) if (x, y, z) != (1, 1, 1)]
    )
    g = grid_from(coords, [[1, 0, 0, 1]])
    filled = apply_voxel_modifiers(g, [{"hollow_fill": {"mode": "fill"}}])
    assert filled.count == 27
    np.testing.assert_allclose(filled.colours[filled.index_of([[1, 1, 1]])[0]], [1, 0, 0, 1])
    coloured = apply_voxel_modifiers(g, [{"hollow_fill": {"mode": "fill", "colour": "#00ff00"}}])
    np.testing.assert_allclose(coloured.colours[coloured.index_of([[1, 1, 1]])[0]], [0, 1, 0, 1])
    hollowed = apply_voxel_modifiers(filled, ["hollow_fill:mode=hollow"])
    assert hollowed.count == 26


def test_unknown_modifiers():
    g = grid_from([[0, 0, 0]], [[1, 1, 1, 1]])
    with pytest.raises(ValueError, match="Unknown voxel modifier"):
        apply_voxel_modifiers(g, ["sparkle"])
    from voxelforge.modifiers import apply_block_modifiers

    with pytest.raises(ValueError, match="Unknown block modifier"):
        apply_block_modifiers(None, ["sparkle"])  # type: ignore[arg-type]
