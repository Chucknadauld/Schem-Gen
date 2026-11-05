from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from schemgen.atlas import Atlas, load_atlas
from schemgen.mesh import Mesh, SolidMaterial
from schemgen.voxelgrid import VoxelGrid

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"

CUBE_VERTS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32
)
CUBE_TRIS = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # -z
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 1, 5], [0, 5, 4],  # -y
        [3, 7, 6], [3, 6, 2],  # +y
        [0, 4, 7], [0, 7, 3],  # -x
        [1, 2, 6], [1, 6, 5],  # +x
    ],
    dtype=np.int32,
)  # fmt: skip


def solid_mesh(verts: np.ndarray, tris: np.ndarray, colour=(0.5, 0.5, 0.5, 1.0), name="m") -> Mesh:
    return Mesh(
        verts=np.asarray(verts, dtype=np.float32),
        tris=np.asarray(tris, dtype=np.int32),
        tri_material=np.zeros(len(tris), dtype=np.int32),
        material_names=[name],
        materials={name: SolidMaterial(np.asarray(colour, dtype=np.float32))},
    )


@pytest.fixture(autouse=True)
def _isolated_user_config(tmp_path_factory, monkeypatch):
    """Never read the developer's ~/.schemgen/config.yaml (install dirs, force flags, palettes)."""
    monkeypatch.setenv("SCHEMGEN_HOME", str(tmp_path_factory.mktemp("schemgen_home")))


@pytest.fixture
def cube_mesh() -> Mesh:
    return solid_mesh(CUBE_VERTS, CUBE_TRIS)


@pytest.fixture(scope="session")
def atlas() -> Atlas:
    return load_atlas("vanilla")


def grid_from(coords, colours) -> VoxelGrid:
    c = np.asarray(coords, dtype=np.int32).reshape(-1, 3)
    col = np.asarray(colours, dtype=np.float32).reshape(-1, 4)
    if len(col) == 1 and len(c) > 1:
        col = np.repeat(col, len(c), axis=0)
    return VoxelGrid(c, col, np.ones(len(c), dtype=np.int32))


def write_png(path: Path, pixels: np.ndarray) -> Path:
    Image.fromarray(np.asarray(pixels, dtype=np.uint8), "RGBA").save(path)
    return path


def write_obj(
    path: Path, verts, faces, uvs=None, normals=None, mtl: str | None = None, usemtl: str | None = None
) -> Path:
    lines = []
    if mtl:
        lines.append(f"mtllib {mtl}")
    for v in verts:
        lines.append("v " + " ".join(f"{float(x):.6f}" for x in v))
    for uv in uvs or []:
        lines.append("vt " + " ".join(f"{float(x):.6f}" for x in uv))
    for n in normals or []:
        lines.append("vn " + " ".join(f"{float(x):.6f}" for x in n))
    if usemtl:
        lines.append(f"usemtl {usemtl}")
    for f in faces:
        lines.append("f " + " ".join(str(c) for c in f))
    path.write_text("\n".join(lines) + "\n")
    return path
