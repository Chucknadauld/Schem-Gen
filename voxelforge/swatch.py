"""Palette preview sheet: one tile per block with its top/side textures, average colour and name."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .atlas import Atlas
from .palette import Palette

TILE_W, TILE_H, TEX = 230, 44, 32


def texture_box(atlas: Atlas, texture_name: str) -> tuple[int, int, int, int]:
    """Pixel box of a 16px texture on the sheet (48px cells: 16px border, 16px texture, 16px border)."""
    col, row = atlas.texture_tile(texture_name)
    x0, y0 = (3 * col + 1) * 16, (3 * row + 1) * 16
    return x0, y0, x0 + 16, y0 + 16


def palette_sheet(palette: Palette, atlas: Atlas, columns: int = 4) -> Image.Image:
    sheet = atlas.sheet() if atlas.sheet_path is not None else None
    n = len(palette.blocks)
    rows = (n + columns - 1) // columns
    img = Image.new("RGB", (columns * TILE_W, max(rows, 1) * TILE_H + 24), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    draw.text((6, 5), f"{palette.name}: {n} blocks", fill=(230, 230, 230))
    for i, name in enumerate(palette.blocks):
        cx = (i % columns) * TILE_W
        cy = 24 + (i // columns) * TILE_H
        bi = atlas.index[name]
        colour = tuple(int(c * 255) for c in np.clip(atlas.colours[bi][:3], 0, 1))
        draw.rectangle([cx + 4, cy + 6, cx + 4 + TEX, cy + 6 + TEX], fill=colour)
        if sheet is not None:
            nearest = Image.Resampling.NEAREST
            up = sheet.crop(texture_box(atlas, atlas.face_textures[bi][0])).resize((TEX, TEX), nearest)
            side = sheet.crop(texture_box(atlas, atlas.face_textures[bi][2])).resize((TEX, TEX), nearest)
            img.paste(up, (cx + 4 + TEX + 4, cy + 6), up)
            img.paste(side, (cx + 4 + 2 * (TEX + 4), cy + 6), side)
        label = name.removeprefix("minecraft:")
        draw.text((cx + 4 + 3 * (TEX + 4), cy + 10), label, fill=(235, 235, 235))
        std = float(atlas.face_std[bi].mean())
        draw.text((cx + 4 + 3 * (TEX + 4), cy + 24), f"std {std:.3f}", fill=(150, 150, 150))
    return img
