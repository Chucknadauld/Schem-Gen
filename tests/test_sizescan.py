from __future__ import annotations

import numpy as np

from schemgen.sizescan import candidate_sizes, scan_sizes
from schemgen.voxelise import VoxeliseSettings

from .conftest import solid_mesh


def _sphere(n_lat: int = 16, n_lon: int = 24):
    verts = [[0, 1, 0]]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            verts.append([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
    verts.append([0, -1, 0])
    tris = []
    last = len(verts) - 1
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
        tris.append([last, 1 + (n_lat - 2) * n_lon + (j + 1) % n_lon, 1 + (n_lat - 2) * n_lon + j])
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a = 1 + i * n_lon + j
            b = 1 + i * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            tris += [[a, c, b], [b, c, d]]
    return solid_mesh(np.array(verts) * 10.0, np.array(tris))


def test_candidate_sizes_are_odd_and_clamped():
    assert candidate_sizes(150, 8) == [143, 145, 147, 149, 151, 153, 155, 157]
    assert candidate_sizes(5, 8, lo=3) == [3, 5, 7, 9, 11, 13]
    assert all(n % 2 == 1 for n in candidate_sizes(80, 6))


def test_scan_ranks_sizes_best_first_and_is_deterministic():
    mesh = _sphere()
    s = VoxeliseSettings(algorithm="ray")
    sizes = [21, 23, 25]
    a = scan_sizes(mesh, s, sizes, target=23, samples=4000)
    b = scan_sizes(mesh, s, sizes, target=23, samples=4000)
    assert a == b
    assert sorted(r["size"] for r in a) == sizes
    q = [r["quality"] for r in a]
    assert q == sorted(q, reverse=True)
    assert all(0.0 <= r["quality"] <= 100.0 and r["voxels"] > 0 for r in a)


def test_thin_rays_miss_more_than_thickness():
    mesh = _sphere()
    ray = scan_sizes(mesh, VoxeliseSettings(algorithm="ray"), [25], samples=4000)[0]
    thick = scan_sizes(mesh, VoxeliseSettings(algorithm="bvh_ray_thickness"), [25], samples=4000)[0]
    assert thick["holes"] <= ray["holes"] + 0.05
