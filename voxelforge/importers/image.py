"""Image → one-voxel-thick textured plane (1 pixel = 1 voxel) for pixel art.

`axis='vertical'` stands the image up in the XY plane (Y up, facing -Z); `axis='flat'` lays it
on the XZ plane. The plane is sized so that `--size <pixels along the constraint axis>` gives
exactly one voxel per pixel; use `--size` equal to the image height (vertical) or depth (flat).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..mesh import Mesh, TexturedMaterial, Transparency
from .materials import load_image_rgba

IMAGE_MATERIAL = "image"


def load_image_plane(path: str | Path, axis: str = "vertical") -> Mesh:
    img = load_image_rgba(path)
    h, w = img.shape[:2]
    # Plane corners in texture space: u right, v up. Extent = (w-1, h-1) so that with
    # size == h the voxel lattice lands exactly on pixel centres.
    if axis == "vertical":
        corners = np.array([[0, 0, 0], [w - 1, 0, 0], [w - 1, h - 1, 0], [0, h - 1, 0]], dtype=np.float32)
    elif axis == "flat":
        corners = np.array([[0, 0, h - 1], [w - 1, 0, h - 1], [w - 1, 0, 0], [0, 0, 0]], dtype=np.float32)
    else:
        raise ValueError("image axis must be 'vertical' or 'flat'")
    # pixel centres: uv of corner i covers the centre of the first/last pixel
    u0, u1 = 0.5 / w, 1.0 - 0.5 / w
    v0, v1 = 0.5 / h, 1.0 - 0.5 / h
    uvs = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mat = TexturedMaterial(image=img, interpolation="nearest", extension="clamp",
                           transparency=Transparency(mode="diffuse_alpha"))  # fmt: skip
    return Mesh(
        verts=corners,
        tris=tris,
        tri_material=np.zeros(2, dtype=np.int32),
        material_names=[IMAGE_MATERIAL],
        materials={IMAGE_MATERIAL: mat},
        tri_uvs=uvs[tris],
    )
