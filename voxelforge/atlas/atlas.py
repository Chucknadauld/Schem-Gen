"""Atlas loader for v1's `.atlas` JSON (formatVersion 3). Port of `atlas.ts`.

Face order everywhere in this package is `up, down, north, east, south, west`, matching the
bit order of v1's `EFaceVisibility` (Up=1, Down=2, North=4, East=8, South=16, West=32).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .._types import F32

FACE_NAMES: tuple[str, ...] = ("up", "down", "north", "east", "south", "west")
FACE_BIT = {name: 1 << i for i, name in enumerate(FACE_NAMES)}
ALL_FACES = 0b111111


def _rgba(d: dict[str, float]) -> list[float]:
    return [float(d["r"]), float(d["g"]), float(d["b"]), float(d.get("a", 1.0))]


@dataclass
class Atlas:
    name: str
    names: list[str]  # (B,) namespaced block names
    colours: F32  # (B,4) overall block colour
    face_colours: F32  # (B,6,4)
    face_std: F32  # (B,6)
    face_textures: list[list[str]]  # (B)(6) texture names
    textures: dict[str, dict[str, Any]]  # texture name -> {atlasColumn, atlasRow, colour, std}
    atlas_size: int
    sheet_path: Path | None = None
    index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.index = {n: i for i, n in enumerate(self.names)}

    def __len__(self) -> int:
        return len(self.names)

    def has(self, name: str) -> bool:
        return name in self.index

    def index_of(self, names: list[str]) -> list[int]:
        return [self.index[n] for n in names]

    def sheet(self) -> Image.Image:
        if self.sheet_path is None or not self.sheet_path.exists():
            raise FileNotFoundError(f"atlas {self.name!r} has no texture sheet PNG")
        return Image.open(self.sheet_path).convert("RGBA")

    def texture_tile(self, texture_name: str) -> tuple[int, int]:
        """(column, row) of a texture on the sheet (16px tiles with a 1px border, v1 `atlasSize` grid)."""
        t = self.textures[texture_name]
        return int(t["atlasColumn"]), int(t["atlasRow"])

    def contextual(self, block_indices: Any, face_mask: int) -> tuple[F32, F32]:
        """Mean face colour and mean face std over the faces in `face_mask` for the given blocks
        (v1 `getContextualFaceAverage`). `face_mask == 0` → block colour and std 0."""
        idx = np.asarray(block_indices, dtype=np.int64)
        if face_mask == 0:
            return self.colours[idx], np.zeros(len(idx), dtype=np.float32)
        faces = [i for i in range(6) if face_mask & (1 << i)]
        col = self.face_colours[idx][:, faces, :].mean(axis=1)
        std = self.face_std[idx][:, faces].mean(axis=1)
        return col.astype(np.float32), std.astype(np.float32)


def _data_dir() -> Path:
    return Path(str(resources.files("voxelforge.atlas").joinpath("data")))


def resolve_atlas_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".json", ".atlas") and p.exists():
        return p
    candidate = _data_dir() / f"{name_or_path}.atlas.json"
    if candidate.exists():
        return candidate
    if p.exists():
        return p
    raise FileNotFoundError(f"atlas {str(name_or_path)!r} not found (looked in {_data_dir()})")


def load_atlas(name_or_path: str | Path = "vanilla") -> Atlas:
    path = resolve_atlas_path(name_or_path)
    data = json.loads(path.read_text())
    if data.get("formatVersion") != 3:
        raise ValueError(
            f"{path}: unsupported atlas formatVersion {data.get('formatVersion')!r} (expected 3)"
        )
    textures: dict[str, dict[str, Any]] = data["textures"]
    names: list[str] = []
    colours: list[list[float]] = []
    face_colours: list[list[list[float]]] = []
    face_std: list[list[float]] = []
    face_textures: list[list[str]] = []
    for block in data["blocks"]:
        name = block["name"]
        if ":" not in name:
            raise ValueError(f"{path}: atlas block {name!r} is not namespaced")
        names.append(name)
        colours.append(_rgba(block["colour"]))
        tex = [block["faces"][f] for f in FACE_NAMES]
        face_textures.append(tex)
        face_colours.append([_rgba(textures[t]["colour"]) for t in tex])
        face_std.append([float(textures[t]["std"]) for t in tex])
    sheet = (
        path.with_suffix("").with_suffix(".png")
        if path.name.endswith(".atlas.json")
        else path.with_suffix(".png")
    )
    return Atlas(
        name=path.name.split(".")[0],
        names=names,
        colours=np.asarray(colours, dtype=np.float32),
        face_colours=np.asarray(face_colours, dtype=np.float32),
        face_std=np.asarray(face_std, dtype=np.float32),
        face_textures=face_textures,
        textures=textures,
        atlas_size=int(data["atlasSize"]),
        sheet_path=sheet if sheet.exists() else None,
    )
