from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import CUBE_TRIS, CUBE_VERTS, grid_from, solid_mesh
from voxelforge.assign import AssignSettings, assign_blocks
from voxelforge.constants import EMISSIVE_BLOCKS
from voxelforge.lighting import LightMap, add_light_to_darkness
from voxelforge.palette import resolve_palette
from voxelforge.voxelise import VoxeliseSettings, voxelise


def test_ncrb_cube_dims_and_offsets():
    cube = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    g8 = voxelise(cube, VoxeliseSettings(algorithm="ncrb", size=8, multisample=False))
    assert g8.dims.tolist() == [8, 8, 8]
    assert g8.count == 8**3 - 6**3  # exact shell: faces land on integers after the −0.5·n shift
    g9 = voxelise(cube, VoxeliseSettings(algorithm="ncrb", size=9, multisample=False))
    assert g9.dims[1] == 10  # v1 behaviour: size/dim scaling + even-size parity offset


def test_ncrb_uses_vertex_normals_when_present():
    cube = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    cube.tri_normals = np.repeat(cube.face_normals()[:, None, :], 3, axis=1)
    g = voxelise(cube, VoxeliseSettings(algorithm="ncrb", size=8, multisample=False))
    assert g.count == 8**3 - 6**3


def test_thickness_is_superset_of_bvh_ray():
    cube = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    thin = voxelise(cube, VoxeliseSettings(algorithm="bvh_ray", size=9, multisample=False))
    thick = voxelise(cube, VoxeliseSettings(algorithm="bvh_ray_thickness", size=9, multisample=False))
    assert thick.count > thin.count
    assert thick.contains(thin.coords).all()
    assert thick.dims.tolist() == [9, 9, 9]  # pushes inwards, never outside the shell


def test_solid_cube_is_full():
    cube = solid_mesh(CUBE_VERTS, CUBE_TRIS)
    g = voxelise(cube, VoxeliseSettings(algorithm="solid", size=9, multisample=False))
    assert g.count == 9**3
    same = voxelise(
        cube, VoxeliseSettings(algorithm="bvh_ray", size=9, multisample=False, fill_interior=True)
    )
    np.testing.assert_array_equal(g.coords, same.coords)


def _hollow_box(n=7, thickness=1, colour=(0.6, 0.6, 0.6, 1)):
    edge = set(range(thickness)) | set(range(n - thickness, n))
    coords = [
        [x, y, z] for x in range(n) for y in range(n) for z in range(n) if x in edge or y in edge or z in edge
    ]
    return grid_from(coords, [list(colour)])


def test_light_map_sun_and_shadow(atlas):
    pal = resolve_palette("all", atlas)
    bg = assign_blocks(_hollow_box(), atlas, pal, AssignSettings(smoothness=0.0))
    lm = LightMap(bg)
    lm.add_sunlight()
    lm.add_emissive()
    light = lm.light_at_blocks()
    assert light[3, 6, 3] == 15  # roof block sees the sky
    assert light[0, 3, 3] == 14  # side wall: sunlight from the neighbouring column, attenuated once
    assert light[3, 0, 3] == 0  # floor inside the sealed box is dark
    assert lm.sun[1 + 3, 1 + 6 + 1, 1 + 3] == 15  # the cell above the roof


def test_add_light_to_darkness_swaps_dark_blocks(atlas):
    pal = resolve_palette(["minecraft:white_concrete", "minecraft:glowstone"], atlas)
    # 9³ box with 2-thick walls: the inner wall layer (7³ − 5³ = 218 blocks) is fully enclosed
    bg = assign_blocks(_hollow_box(9, 2, (1, 1, 1, 1)), atlas, pal, AssignSettings(smoothness=0.0))
    assert set(bg.names_at_positions()) == {"minecraft:white_concrete"}
    lit, warnings = add_light_to_darkness(bg, atlas, pal, threshold=1)
    names = lit.names_at_positions()
    n_glow = names.count("minecraft:glowstone")
    assert 1 <= n_glow < 218  # some inner blocks become glowstone, each lighting its neighbours
    assert any("replaced with emissive" in w for w in warnings)
    # after the swap nothing is dark any more
    lm = LightMap(lit)
    lm.add_sunlight()
    lm.add_emissive()
    light = lm.light_at_blocks()
    local = lit.positions() - lit.origin
    assert (light[local[:, 0], local[:, 1], local[:, 2]] >= 1).all()
    # threshold 0 disables
    same, w0 = add_light_to_darkness(bg, atlas, pal, threshold=0)
    assert same is bg and not w0


def test_lighting_via_assign_settings_and_palette_fallback(atlas):
    pal = resolve_palette(["minecraft:white_concrete"], atlas)  # no emissive block in the palette
    bg = assign_blocks(
        _hollow_box(), atlas, pal, AssignSettings(smoothness=0.0, lighting=True, light_threshold=1)
    )
    assert any(n in EMISSIVE_BLOCKS for n in bg.palette)
    assert any("palette has no emissive blocks" in w for w in bg.warnings)
    open_top = assign_blocks(
        grid_from([[0, 0, 0], [1, 0, 0]], [[1, 1, 1, 1]]), atlas, pal, AssignSettings(lighting=True)
    )
    assert set(open_top.names_at_positions()) == {"minecraft:white_concrete"}  # fully sunlit: nothing swapped


@pytest.mark.parametrize("algorithm", ["ncrb", "bvh_ray_thickness", "solid"])
def test_new_algorithms_on_skull(algorithm):
    from tests.conftest import SAMPLES
    from voxelforge.importers import load_mesh

    mesh = load_mesh(SAMPLES / "skull.obj")
    g = voxelise(mesh, VoxeliseSettings(algorithm=algorithm, size=40, multisample=False))
    assert 39 <= g.dims[1] <= 41
    assert g.count > 1000
