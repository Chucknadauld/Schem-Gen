"""VoxelGrid: sparse voxel set with RGBA colour and collision count per voxel.

Storage is three parallel arrays sorted by a packed integer key, so lookups are
`np.searchsorted` and construction from ray hits is `np.unique` + `np.bincount`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._types import F32, I32, I64, AnyArray, BoolArray

KEY_OFF = 1 << 20  # supports coordinates in [-2^20, 2^20)
KEY_BITS = 21


def encode_keys(coords: AnyArray) -> I64:
    c = np.asarray(coords, dtype=np.int64)
    if c.size and (c.min() < -KEY_OFF or c.max() >= KEY_OFF):
        raise ValueError("voxel coordinates out of the supported range (+-2^20)")
    return ((c[:, 0] + KEY_OFF) << (2 * KEY_BITS)) | ((c[:, 1] + KEY_OFF) << KEY_BITS) | (c[:, 2] + KEY_OFF)


def decode_keys(keys: I64) -> I32:
    mask = (1 << KEY_BITS) - 1
    x = (keys >> (2 * KEY_BITS)) - KEY_OFF
    y = ((keys >> KEY_BITS) & mask) - KEY_OFF
    z = (keys & mask) - KEY_OFF
    return np.stack([x, y, z], axis=1).astype(np.int32)


def js_round(x: AnyArray) -> AnyArray:
    """JavaScript `Math.round` (half towards +inf), unlike numpy's half-to-even."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


@dataclass
class VoxelGrid:
    coords: I32  # (N,3) int32, sorted by encode_keys
    colours: F32  # (N,4) RGBA 0..1
    collisions: I32  # (N,) number of hits merged into the voxel
    _keys: I64 | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.coords = np.ascontiguousarray(self.coords, dtype=np.int32).reshape(-1, 3)
        self.colours = np.ascontiguousarray(self.colours, dtype=np.float32).reshape(-1, 4)
        self.collisions = np.ascontiguousarray(self.collisions, dtype=np.int32).reshape(-1)
        if not (len(self.coords) == len(self.colours) == len(self.collisions)):
            raise ValueError("coords, colours and collisions must have the same length")
        keys = encode_keys(self.coords)
        if len(keys) > 1 and not (np.diff(keys) > 0).all():
            order = np.argsort(keys, kind="stable")
            keys = keys[order]
            self.coords = self.coords[order]
            self.colours = self.colours[order]
            self.collisions = self.collisions[order]
            if len(keys) > 1 and (np.diff(keys) == 0).any():
                raise ValueError("duplicate voxel coordinates")
        self._keys = keys

    # -- construction ---------------------------------------------------------------
    @classmethod
    def empty(cls) -> VoxelGrid:
        return cls(np.zeros((0, 3), np.int32), np.zeros((0, 4), np.float32), np.zeros(0, np.int32))

    @classmethod
    def from_hits(cls, positions: AnyArray, colours: AnyArray, rule: str = "average") -> VoxelGrid:
        """Merge ray hits into voxels (v1 `VoxelMesh.addVoxel`).

        `positions` (K,3) are already-rounded integer coordinates in hit order; hits with
        alpha == 0 are discarded. `average` keeps the mean RGBA of all hits in a voxel,
        `first` keeps the colour of the first hit."""
        pos = np.asarray(positions)
        col = np.asarray(colours, dtype=np.float64).reshape(-1, 4)
        keep = col[:, 3] > 0.0
        pos = pos[keep]
        col = col[keep]
        if len(pos) == 0:
            return cls.empty()
        keys = encode_keys(pos)
        uniq, first_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
        counts = np.bincount(inverse, minlength=len(uniq)).astype(np.int32)
        if rule == "average":
            merged = (
                np.stack(
                    [np.bincount(inverse, weights=col[:, c], minlength=len(uniq)) for c in range(4)], axis=1
                )
                / counts[:, None]
            )
        elif rule == "first":
            merged = col[first_idx]
        else:
            raise ValueError(f"unknown overlap rule {rule!r} (expected 'average' or 'first')")
        return cls(decode_keys(uniq), merged.astype(np.float32), counts, _keys=uniq)

    # -- properties -------------------------------------------------------------------
    @property
    def count(self) -> int:
        return int(self.coords.shape[0])

    @property
    def keys(self) -> I64:
        if self._keys is None:
            self._keys = encode_keys(self.coords)
        return self._keys

    @property
    def bounds_min(self) -> I32:
        if self.count == 0:
            return np.zeros(3, np.int32)
        return self.coords.min(axis=0)

    @property
    def bounds_max(self) -> I32:
        if self.count == 0:
            return np.full(3, -1, np.int32)
        return self.coords.max(axis=0)

    @property
    def dims(self) -> I32:
        """Dimensions in voxels (max - min + 1), (0,0,0) when empty."""
        if self.count == 0:
            return np.zeros(3, np.int32)
        return (self.bounds_max - self.bounds_min + 1).astype(np.int32)

    # -- lookups ----------------------------------------------------------------------
    def index_of(self, coords: AnyArray) -> I64:
        """Index of each coordinate row in this grid, or -1 when absent."""
        c = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
        if self.count == 0:
            return np.full(len(c), -1, dtype=np.int64)
        lo, hi = -KEY_OFF, KEY_OFF - 1
        inside = ((c >= lo) & (c <= hi)).all(axis=1)
        q = encode_keys(np.clip(c, lo, hi))
        idx = np.searchsorted(self.keys, q)
        idx_c = np.minimum(idx, self.count - 1)
        found = (self.keys[idx_c] == q) & inside
        out = np.where(found, idx_c, -1)
        return out.astype(np.int64)

    def contains(self, coords: AnyArray) -> BoolArray:
        return self.index_of(coords) >= 0

    def opaque_mask(self) -> BoolArray:
        """v1 `isOpaqueVoxelAt`: alpha == 1."""
        return self.colours[:, 3] >= 1.0 - 1e-6

    def dense_mask(self, pad: int = 0) -> BoolArray:
        """Dense occupancy array over the bounds (+pad on each side)."""
        dims = self.dims + 2 * pad
        mask = np.zeros(tuple(int(d) for d in dims), dtype=bool)
        if self.count:
            local = self.coords - self.bounds_min + pad
            mask[local[:, 0], local[:, 1], local[:, 2]] = True
        return mask

    def local_coords(self) -> I32:
        return (self.coords - self.bounds_min).astype(np.int32)

    # -- transforms ---------------------------------------------------------------------
    def replace(self, coords: AnyArray | None = None, colours: AnyArray | None = None,
                collisions: AnyArray | None = None) -> VoxelGrid:  # fmt: skip
        return VoxelGrid(
            self.coords if coords is None else np.asarray(coords),
            self.colours if colours is None else np.asarray(colours),
            self.collisions if collisions is None else np.asarray(collisions),
        )

    def select(self, mask: BoolArray) -> VoxelGrid:
        return VoxelGrid(self.coords[mask], self.colours[mask], self.collisions[mask])

    # -- io -----------------------------------------------------------------------------
    def save_npz(self, path: str | Path, **extra: Any) -> None:
        np.savez_compressed(
            path, coords=self.coords, colours=self.colours, collisions=self.collisions, **extra
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> VoxelGrid:
        with np.load(path) as data:
            if "coords" not in data:
                raise ValueError(f"{path} is not a voxel grid .npz (missing 'coords')")
            return cls(data["coords"], data["colours"], data["collisions"])

    def __len__(self) -> int:
        return self.count
