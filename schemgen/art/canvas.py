"""2-D design rasteriser for `schemgen art`: text and/or a picture → a `Canvas` (a grid of block
names, 0 = air) with outline, shadow and background applied at block level.

Text is drawn with Pillow at 8× the block size, (optionally squashed for diagonal walls and
rotated 45° for diagonal floor art), then box-filtered down so every block holds its ink
coverage; a block is ink when the coverage reaches `weight` (0.5 = faithful, lower = bolder).
Outline and shadow are distance-based so corners come out round.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .._types import F32, I32, BoolArray
from ..blockgrid import AIR
from ..constants import namespace_block
from . import pixelfont
from .pixelfont import PixelFont

SUPERSAMPLE = 8
PROBE_SIZE = 200
ColourBlocks = Callable[[F32, BoolArray], np.ndarray]  # (H,W,4) colours, (H,W) mask → (H,W) names


# -- block picks -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockPick:
    """One block, or a weighted random mix: "stone*3, cobblestone" / {"stone": 3, "cobblestone": 1}."""

    names: tuple[str, ...]
    weights: tuple[float, ...]

    @classmethod
    def parse(cls, spec: Any) -> BlockPick | None:
        items: list[tuple[str, float]] = []
        if spec is None:
            return None
        if isinstance(spec, dict):
            items = [(str(k), float(v)) for k, v in spec.items()]
        elif isinstance(spec, list | tuple):
            items = [(str(k), 1.0) for k in spec]
        else:
            for part in re.split(r"[,\s]+", str(spec).strip()):
                if not part:
                    continue
                name, _, w = part.partition("*")
                items.append((name, float(w) if w else 1.0))
        items = [(namespace_block(n), w) for n, w in items if n and w > 0]
        if not items:
            return None
        return cls(tuple(n for n, _ in items), tuple(w for _, w in items))

    def choose(self, n: int, rng: np.random.Generator) -> np.ndarray:
        names = np.array(self.names, dtype=object)
        if len(names) == 1:
            return np.repeat(names, n)
        p = np.asarray(self.weights, dtype=np.float64)
        return names[rng.choice(len(names), size=n, p=p / p.sum())]

    def __str__(self) -> str:
        return ", ".join(n if w == 1 else f"{n}*{w:g}" for n, w in zip(self.names, self.weights, strict=True))


# -- rasterising -------------------------------------------------------------------------------------
def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def _draw_text(
    font: ImageFont.FreeTypeFont,
    lines: list[str],
    align: str,
    line_spacing: float,
    letter_px: float,
    ids: bool = False,
) -> tuple[Image.Image, Image.Image | None]:
    """Lines of text as an 8-bit ink image cropped to the ink, plus (with `ids`) an image of the
    same size whose pixels hold the 1-based index of the visible character they belong to
    (0 = none, capped at 255), drawn without anti-aliasing."""
    ascent, descent = font.getmetrics()
    line_h = max(1.0, (ascent + descent) * line_spacing)
    widths = []
    for line in lines:
        if letter_px:
            widths.append(sum(font.getlength(ch) for ch in line) + letter_px * max(0, len(line) - 1))
        else:
            widths.append(font.getlength(line))
    margin = int(font.size) + 4
    max_w = max(widths) if widths else 0
    size = (int(max_w) + 2 * margin, int(line_h * len(lines)) + 2 * margin)
    img = Image.new("L", size, 0)
    d = ImageDraw.Draw(img)
    id_img = Image.new("L", size, 0) if ids else None
    k = 0
    for i, (line, w) in enumerate(zip(lines, widths, strict=True)):
        y = margin + i * line_h
        x0 = margin + (0 if align == "left" else max_w - w if align == "right" else (max_w - w) / 2)
        if not letter_px:
            d.text((x0, y), line, font=font, fill=255)
        for j, ch in enumerate(line):
            # the whole line is drawn in one go (kerning); each character's own position is the
            # advance of the prefix, which matches the line layout closely
            x = x0 + (font.getlength(line[:j]) if not letter_px else sum(font.getlength(c) for c in line[:j]))
            x += letter_px * j
            if letter_px:
                d.text((x, y), ch, font=font, fill=255)
            if id_img is not None and not ch.isspace():
                k += 1
                bm = Image.new("1", size, 0)
                ImageDraw.Draw(bm).text((x, y), ch, font=font, fill=1)
                id_img.paste(min(k, 255), mask=bm)
    box = img.getbbox()
    if not box:
        return Image.new("L", (1, 1), 0), (Image.new("L", (1, 1), 0) if ids else None)
    return img.crop(box), (id_img.crop(box) if id_img is not None else None)


def _coverage_mask(img: Image.Image, weight: float) -> tuple[BoolArray, tuple[slice, slice]]:
    """Box-filter a SUPERSAMPLE-scale ink image down to blocks and threshold it; returns the mask
    trimmed to its ink and the trim box (so a matching id map can be cut the same way)."""
    ss = SUPERSAMPLE
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape
    hb, wb = math.ceil(h / ss), math.ceil(w / ss)
    ph, pw = hb * ss - h, wb * ss - w
    arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    cov = arr.reshape(hb, ss, wb, ss).mean(axis=(1, 3))
    mask: BoolArray = cov >= float(np.clip(weight, 0.02, 0.98))
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return np.zeros((0, 0), dtype=bool), (slice(0, 0), slice(0, 0))
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    out: BoolArray = mask[box]
    return out, box


def _block_ids(id_img: Image.Image, mask: BoolArray, box: tuple[slice, slice]) -> I32:
    """Character ids per block for a SUPERSAMPLE-scale id image laid out like the ink image:
    the most common non-zero id in each block, and the nearest letter for ink blocks that got
    none (edges)."""
    ss = SUPERSAMPLE
    arr = np.asarray(id_img, dtype=np.int32)
    h, w = arr.shape
    hb, wb = math.ceil(h / ss), math.ceil(w / ss)
    ph, pw = hb * ss - h, wb * ss - w
    arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    tiles = arr.reshape(hb, ss, wb, ss).transpose(0, 2, 1, 3).reshape(hb, wb, ss * ss)
    counts = np.apply_along_axis(lambda v: np.bincount(v, minlength=256), 2, tiles)  # (hb, wb, 256)
    counts[..., 0] = 0
    ids: I32 = counts.argmax(axis=2).astype(np.int32)[box]
    ids = np.ascontiguousarray(ids)
    holes = mask & (ids == 0)
    if holes.any() and (ids != 0).any():
        _d, (ri, ci) = ndimage.distance_transform_edt(ids == 0, return_indices=True)
        ids[holes] = ids[ri[holes], ci[holes]]
    ids[~mask] = 0
    return ids


def trim(mask: BoolArray) -> BoolArray:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return np.zeros((0, 0), dtype=bool)
    out: BoolArray = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    return out


def target_size(
    iw: int, ih: int, width: int | None, height: int | None, squash: float = 1.0
) -> tuple[int, int]:
    """Design size in blocks for an ink image `iw`×`ih`: both given = stretch to exactly that;
    only one given = the other follows the aspect ratio (`squash` scales the width for
    diagonal walls, so a fixed width makes the height grow instead)."""
    iw, ih = max(1, iw), max(1, ih)
    if width and height:
        return max(1, int(width)), max(1, int(height))
    if width:
        return max(1, int(width)), max(1, round(int(width) * ih / iw / squash))
    h = max(1, int(height or 1))
    return max(1, round(h * iw / ih * squash)), h


def _fit(img: Image.Image, width: int | None, height: int | None, squash: float, rotate45: bool,
         resample: Image.Resampling) -> Image.Image:  # fmt: skip
    """Scale an ink image to the target size (see `target_size`) at SUPERSAMPLE resolution."""
    ss = SUPERSAMPLE
    w, h = target_size(img.width, img.height, width, height, squash)
    out = img.resize((w * ss, h * ss), resample)
    if rotate45:
        out = out.rotate(-45, resample=Image.Resampling.BILINEAR, expand=True)
        box = out.getbbox()
        if box:
            out = out.crop(box)
    return out


def text_mask(
    text: str,
    font_path: Path | PixelFont | None,
    height: int | None,
    *,
    width: int | None = None,
    weight: float = 0.5,
    align: str = "center",
    line_spacing: float = 1.0,
    letter_spacing: float = 0.0,
    squash: float = 1.0,
    rotate45: bool = False,
) -> tuple[BoolArray, I32]:
    """(ink mask, character ids) for `text`, sized by `height` and/or `width` in blocks (see
    `target_size`). Rows run top→bottom, columns left→right; ids are 1-based over the visible
    characters (spaces skipped), 0 outside the ink."""
    lines = text.split("\n")
    if not isinstance(font_path, Path):  # built-in pixel font: integer scale when one size is given, crisp
        pf = font_path or pixelfont.DEFAULT
        bitmap, pid = _pixel_text(pf, text, align, max(1, round(line_spacing)), int(round(letter_spacing)))
        if bitmap.size == 0:
            return np.zeros((0, 0), dtype=bool), np.zeros((0, 0), dtype=np.int32)
        bh, bw = bitmap.shape
        img = Image.fromarray((bitmap * 255).astype(np.uint8), "L")
        pid_img = Image.fromarray(np.clip(pid, 0, 255).astype(np.uint8), "L")
        if width and height:
            tw, th = int(width), int(height)
        elif width:
            tw, th = int(width) // bw * bw or bw, None
        else:
            tw, th = None, int(height or bh) // bh * bh or bh
        nearest = Image.Resampling.NEAREST
        img = img.resize((bw * SUPERSAMPLE, bh * SUPERSAMPLE), nearest)
        pid_img = pid_img.resize((bw * SUPERSAMPLE, bh * SUPERSAMPLE), nearest)
        fitted = _fit(img, tw, th, squash, rotate45, nearest)
        fitted_ids = _fit(pid_img, tw, th, squash, rotate45, nearest)
        mask, box = _coverage_mask(fitted, weight)
        return mask, _block_ids(fitted_ids, mask, box)
    probe, _ = _draw_text(_font(font_path, PROBE_SIZE), lines, align, line_spacing, 0.0)
    tw, th = target_size(probe.width, probe.height, width, height, squash)
    size = max(4, round(PROBE_SIZE * th * SUPERSAMPLE / max(1, probe.height)))
    ink, id_img = _draw_text(
        _font(font_path, size), lines, align, line_spacing, letter_spacing * SUPERSAMPLE, ids=True
    )
    assert id_img is not None  # ids=True
    # letter spacing changes the aspect ratio, so keep the driving dimension and let the other follow
    fw, fh = (tw if width else None), (th if (height or not width) else None)
    fitted = _fit(ink, fw, fh, squash, rotate45, Image.Resampling.BILINEAR)
    fitted_ids = _fit(id_img, fw, fh, squash, rotate45, Image.Resampling.NEAREST)
    mask, box = _coverage_mask(fitted, weight)
    return mask, _block_ids(fitted_ids, mask, box)


def _pixel_text(pf: PixelFont, text: str, align: str, line_gap: int, spacing: int) -> tuple[BoolArray, I32]:
    """A built-in pixel font at native size: (bitmap, character ids)."""
    lines: list[tuple[BoolArray, I32]] = []
    k = 0
    for line in text.split("\n"):
        parts: list[BoolArray] = []
        idparts: list[I32] = []
        for i, ch in enumerate(line):
            g = pf.glyph(ch)
            if i:
                gap = np.zeros((pf.height, max(0, pf.gap + spacing)), bool)
                parts.append(gap)
                idparts.append(gap.astype(np.int32))
            if g is None:
                sp = np.zeros((pf.height, pf.space), bool)
                parts.append(sp)
                idparts.append(sp.astype(np.int32))
            else:
                k += 1
                parts.append(g)
                idparts.append(g.astype(np.int32) * k)
        if parts:
            lines.append((np.concatenate(parts, axis=1), np.concatenate(idparts, axis=1)))
        else:
            lines.append((np.zeros((pf.height, 0), bool), np.zeros((pf.height, 0), np.int32)))
    width = max(ln.shape[1] for ln, _ in lines)
    rows: list[BoolArray] = []
    idrows: list[I32] = []
    for i, (ln, ids) in enumerate(lines):
        if i:
            rows.append(np.zeros((max(1, line_gap), width), bool))
            idrows.append(np.zeros((max(1, line_gap), width), np.int32))
        pad = width - ln.shape[1]
        left = 0 if align == "left" else pad if align == "right" else pad // 2
        rows.append(np.pad(ln, ((0, 0), (left, pad - left))))
        idrows.append(np.pad(ids, ((0, 0), (left, pad - left))))
    return np.concatenate(rows, axis=0), np.concatenate(idrows, axis=0)


def image_layer(
    path: str | Path,
    height: int | None,
    *,
    width: int | None = None,
    mode: str = "colour",
    threshold: float = 0.5,
    invert: bool = False,
    weight: float = 0.5,
    squash: float = 1.0,
    rotate45: bool = False,
) -> tuple[BoolArray, F32 | None]:
    """A picture sized like text (see `target_size`): (mask, colours). `stencil` → ink where the
    picture is dark (or light with `invert`), colours None; `colour` → mask = opaque pixels,
    colours (H,W,4)."""
    img = Image.open(path).convert("RGBA")
    box = img.getchannel("A").point(lambda a: 255 if a >= 128 else 0).getbbox()  # ignore transparent margins
    if box is None:
        raise ValueError(f"{path}: the picture is fully transparent")
    img = img.crop(box)
    w, h = target_size(img.width, img.height, width, height, squash)
    if mode == "stencil":
        up = img.width < w * 2  # tiny pixel-art sources stay blocky
        fitted = _fit(img, w, h, 1.0, rotate45, Image.Resampling.NEAREST if up else Image.Resampling.LANCZOS)
        arr = np.asarray(fitted, dtype=np.float32) / 255.0
        lum = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
        dark = lum >= threshold if invert else lum < threshold
        ink = (dark & (arr[..., 3] >= 0.5)).astype(np.float32)
        return _coverage_mask(Image.fromarray((ink * 255).astype(np.uint8), "L"), weight)[0], None
    if mode != "colour":
        raise ValueError("image_mode must be 'colour' or 'stencil'")
    small = img.resize((w, h), Image.Resampling.LANCZOS if img.width > w else Image.Resampling.NEAREST)
    if rotate45:
        small = small.rotate(-45, resample=Image.Resampling.BILINEAR, expand=True)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    mask = arr[..., 3] >= 0.5
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return np.zeros((0, 0), dtype=bool), None
    sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    colours: F32 = np.ascontiguousarray(arr[sl])
    return np.ascontiguousarray(mask[sl]), colours


# -- composition -------------------------------------------------------------------------------------
@dataclass
class Canvas:
    cells: I32  # (H, W) rows top→bottom, columns left→right; 0 = air, else index into names
    names: list[str]  # names[0] == AIR
    info: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def height(self) -> int:
        return int(self.cells.shape[0])

    @property
    def width(self) -> int:
        return int(self.cells.shape[1])

    @property
    def count(self) -> int:
        return int(np.count_nonzero(self.cells))


def _paint(
    cells: I32, names: list[str], mask: BoolArray, pick: BlockPick | None, rng: np.random.Generator
) -> None:
    n = int(mask.sum())
    if pick is None or n == 0:
        return
    chosen = pick.choose(n, rng)
    lookup = {name: i for i, name in enumerate(names)}
    idx = np.empty(n, dtype=np.int32)
    for name in set(chosen.tolist()):
        if name not in lookup:
            lookup[name] = len(names)
            names.append(name)
        idx[chosen == name] = lookup[name]
    cells[mask] = idx


def _shift(mask: BoolArray, dx: int, dy: int) -> BoolArray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    if (h - abs(dy)) > 0 and (w - abs(dx)) > 0:
        out[yd, xd] = mask[ys, xs]
    return out


TEXT_ITEM: dict[str, Any] = {
    "text": "",
    "font": "",  # "" = the main font
    "height": 0,  # blocks, outline included (0 = a third of the main height)
    "fill": "",  # "" = the main fill
    "outline": "",  # "" = the main outline
    "outline_width": -1,  # -1 = the main outline width
    "place": "below",  # below | above | left | right | over: next to everything before it
    "gap": 2,  # blocks between it and what it is placed next to
    "offset": [0, 0],  # then move it: right, down
    "align": "",  # "" = the main alignment
    "weight": None,  # None = the main boldness
    "letter_spacing": None,
    "line_spacing": None,
}
ITEM_PLACES = ("below", "above", "left", "right", "over")
IMAGE_PLACES = ("behind", "left", "right", "above", "below")


def text_item(raw: Any, art: Any) -> dict[str, Any]:
    """One entry of `art.texts` with every key filled in (blanks follow the main text)."""
    if isinstance(raw, str):
        raw = {"text": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"art.texts: expected a mapping per text, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(TEXT_ITEM))
    if unknown:
        raise ValueError(f"art.texts: unknown key(s) {', '.join(unknown)} (known: {', '.join(TEXT_ITEM)})")
    item = {**TEXT_ITEM, **{k: v for k, v in raw.items() if v is not None}}
    place = str(item["place"])
    item["place"] = {"center": "over", "centre": "over", "behind": "over"}.get(place, place)
    if item["place"] not in ITEM_PLACES:
        raise ValueError(f"art.texts: place must be one of {', '.join(ITEM_PLACES)}, got {item['place']!r}")
    for key in ("weight", "letter_spacing", "line_spacing"):
        if item[key] is None:
            item[key] = getattr(art, key)
    item["align"] = item["align"] or art.align
    item["offset"] = [int(x) for x in (list(item["offset"] or []) + [0, 0])[:2]]
    return item


@dataclass
class _Layer:
    mask: BoolArray
    owner: int  # 1 = picture, 2 = main text, 3 + i = art.texts[i]
    ids: I32 | None = None  # main text: letter ids
    colours: F32 | None = None  # colour picture
    r: int = 0
    c: int = 0

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.r, self.c, self.r + self.mask.shape[0], self.c + self.mask.shape[1]


PICTURE, MAIN_TEXT = 1, 2


def _next_to(box: tuple[int, int, int, int], h: int, w: int, place: str, gap: int) -> tuple[int, int]:
    """Top-left corner for an h×w item placed `place` of `box` (centred on the other axis)."""
    r0, c0, r1, c1 = box
    cr, cc = r0 + (r1 - r0 - h) // 2, c0 + (c1 - c0 - w) // 2
    if place == "below":
        return r1 + gap, cc
    if place == "above":
        return r0 - gap - h, cc
    if place == "left":
        return cr, c0 - gap - w
    if place == "right":
        return cr, c1 + gap
    return cr, cc  # behind / over: centred


def _union(layers: list[_Layer]) -> tuple[int, int, int, int]:
    boxes = [lay.box for lay in layers]
    r0, c0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    return r0, c0, max(b[2] for b in boxes), max(b[3] for b in boxes)


def compose(
    art: Any,
    *,
    font_path: Path | PixelFont | None,
    colour_blocks: ColourBlocks | None,
    rng: np.random.Generator,
    squash: float = 1.0,
    rotate45: bool = False,
    image_path: Path | None = None,
    item_fonts: Sequence[Path | PixelFont | None] = (),
) -> Canvas:
    """Build the design described by an `ArtConfig`. `colour_blocks` turns picture colours into
    block names (only needed for `image_mode: colour`); `item_fonts` holds the font of every
    entry of `art.texts` (None = `font_path`)."""
    names = [AIR]
    warnings: list[str] = []
    info: dict[str, Any] = {}
    outline = BlockPick.parse(art.outline)
    ow = int(art.outline_width) if outline else 0
    outside = art.outline_mode != "inside"
    trim_ow = 2 * ow if outside else 0  # the outline is part of the requested size
    by_width = str(getattr(art, "size_by", "height")) == "width"
    stretch = bool(getattr(art, "stretch", False))
    want_w = int(art.width) - trim_ow if (stretch or by_width) else None
    want_h = int(art.height) - trim_ow if (stretch or not by_width) else None
    if (want_w is not None and want_w < 1) or (want_h is not None and want_h < 1):
        raise ValueError(f"the size leaves no room inside a {ow}-block outline")
    fill_pick = BlockPick.parse(art.fill)
    if fill_pick is None:
        raise ValueError("fill block is empty")

    # what each part is made of: owner → (fill, outline, outline width)
    image_outline = BlockPick.parse(getattr(art, "image_outline", "")) or outline
    image_ow = int(getattr(art, "image_outline_width", -1))
    image_ow = (image_ow if image_ow >= 0 else int(art.outline_width)) if image_outline else 0
    parts: dict[int, tuple[BlockPick, BlockPick | None, int]] = {
        PICTURE: (BlockPick.parse(getattr(art, "image_fill", "")) or fill_pick, image_outline, image_ow),
        MAIN_TEXT: (fill_pick, outline, ow),
    }
    layers: list[_Layer] = []

    text = (art.text or "").strip("\n")
    main: _Layer | None = None
    if text.strip():
        tmask, tids = text_mask(
            text, font_path, want_h, width=want_w, weight=float(art.weight), align=art.align,
            line_spacing=float(art.line_spacing), letter_spacing=float(art.letter_spacing),
            squash=squash, rotate45=rotate45,
        )  # fmt: skip
        info["text_size"] = [int(tmask.shape[1]), int(tmask.shape[0])]
        if not isinstance(font_path, Path) and not stretch:
            pf = font_path or pixelfont.DEFAULT
            got = tmask.shape[1] if by_width else tmask.shape[0]
            want = want_w if by_width else want_h
            if want is not None and got != want:
                axis = "wide" if by_width else "high"
                warnings.append(
                    f"{pf.name} only comes in whole multiples of its own size, so the text is {got} blocks "
                    f"{axis} instead of {want} (tick stretch to force it, or use a TrueType font)"
                )
        if tmask.size:
            main = _Layer(tmask, MAIN_TEXT, ids=tids)
    picture: _Layer | None = None
    if image_path is not None:
        ptrim = 2 * image_ow if outside else 0
        iw = int(art.width) - ptrim if want_w is not None else None
        ih = int(art.height) - ptrim if want_h is not None else None
        if int(art.image_size) > 0:  # picture size along the driving axis
            if by_width:
                iw, ih = int(art.image_size), None
            else:
                iw, ih = None, int(art.image_size)
        imask, icol = image_layer(
            image_path, max(1, ih) if ih is not None else None, width=max(1, iw) if iw is not None else None,
            mode=art.image_mode, threshold=float(art.image_threshold), invert=bool(art.image_invert),
            weight=float(art.weight), squash=squash, rotate45=rotate45,
        )  # fmt: skip
        info["image_size"] = [int(imask.shape[1]), int(imask.shape[0])]
        if imask.size:
            picture = _Layer(imask, PICTURE, colours=icol)

    # -- lay the parts out: the text first, the picture next to it, then the other texts ----------
    if main is not None:
        layers.append(main)
    if picture is not None:
        place_ = str(getattr(art, "image_place", "behind") or "behind")
        if place_ not in IMAGE_PLACES:
            raise ValueError(f"image_place must be one of {', '.join(IMAGE_PLACES)}, got {place_!r}")
        if main is not None:
            ph, pw = picture.mask.shape
            picture.r, picture.c = _next_to(main.box, ph, pw, place_, int(getattr(art, "image_gap", 2)))
        off = [int(x) for x in (list(getattr(art, "image_offset", None) or []) + [0, 0])[:2]]
        picture.r += off[1]
        picture.c += off[0]
        layers.insert(0, picture)  # the text is drawn over the picture
    if main is not None:
        off = [int(x) for x in (list(art.text_offset) + [0, 0])[:2]]
        main.r += off[1]
        main.c += off[0]
    items = [text_item(raw, art) for raw in (getattr(art, "texts", None) or [])]
    item_sizes: list[list[int]] = []
    for i, item in enumerate(items):
        oid = MAIN_TEXT + 1 + i
        ifill = BlockPick.parse(item["fill"]) or fill_pick
        iout = BlockPick.parse(item["outline"]) or outline
        iow = int(item["outline_width"])
        iow = (iow if iow >= 0 else int(art.outline_width)) if iout else 0
        parts[oid] = (ifill, iout, iow)
        words = str(item["text"] or "").strip("\n")
        if not words.strip():
            item_sizes.append([0, 0])
            continue
        h_k = int(item["height"]) or max(3, int(art.height) // 3)
        h_k -= 2 * iow if outside else 0
        if h_k < 1:
            raise ValueError(f"text {i + 2} is too small for its {iow}-block outline")
        fp = item_fonts[i] if i < len(item_fonts) and item_fonts[i] is not None else font_path
        kmask, _ids = text_mask(
            words, fp, h_k, weight=float(item["weight"]), align=str(item["align"]),
            line_spacing=float(item["line_spacing"]), letter_spacing=float(item["letter_spacing"]),
            squash=squash, rotate45=rotate45,
        )  # fmt: skip
        item_sizes.append([int(kmask.shape[1]), int(kmask.shape[0])])
        if not kmask.size:
            continue
        lay = _Layer(kmask, oid)
        if layers:
            kh, kw = kmask.shape
            lay.r, lay.c = _next_to(_union(layers), kh, kw, str(item["place"]), int(item["gap"]))
        lay.r += item["offset"][1]
        lay.c += item["offset"][0]
        layers.append(lay)
    if items:
        info["texts_size"] = item_sizes
    if not layers:
        raise ValueError("nothing to draw: give some text and/or a picture")

    r0, c0, r1, c1 = _union(layers)
    H, W = r1 - r0, c1 - c0
    ink = np.zeros((H, W), dtype=bool)
    owner = np.zeros((H, W), dtype=np.int32)
    text_ids = np.zeros((H, W), dtype=np.int32)
    colour_cells = np.zeros((H, W), dtype=bool)
    colours = np.zeros((H, W, 4), dtype=np.float32)
    for lay in layers:  # later layers cover earlier ones
        h_, w_ = lay.mask.shape
        sl = (slice(lay.r - r0, lay.r - r0 + h_), slice(lay.c - c0, lay.c - c0 + w_))
        m = lay.mask
        ink[sl] |= m
        owner[sl][m] = lay.owner
        text_ids[sl][m] = lay.ids[m] if lay.ids is not None else 0
        colour_cells[sl][m] = lay.colours is not None
        if lay.colours is not None:
            colours[sl][m] = lay.colours[m]

    # -- block-level decoration -------------------------------------------------------------------
    widths = np.zeros(MAIN_TEXT + 2 + len(items), dtype=np.float64)
    for k, (_f, _o, w) in parts.items():
        widths[k] = w
    max_ow = int(widths.max())
    shadow = BlockPick.parse(art.shadow)
    sdx, sdy = [int(x) for x in (list(art.shadow_offset) + [0, 0])[:2]] if shadow else (0, 0)
    background = BlockPick.parse(art.background)
    padding = max(0, int(art.padding)) if background else 0
    pad = (max_ow if outside else 0) + max(abs(sdx), abs(sdy)) + padding
    if pad:
        ink = np.pad(ink, pad)
        owner = np.pad(owner, pad)
        text_ids = np.pad(text_ids, pad)
        colour_cells = np.pad(colour_cells, pad)
        colours = np.pad(colours, ((pad, pad), (pad, pad), (0, 0)))
    letter_fills = _letter_picks(getattr(art, "letter_blocks", None))
    letter_outlines = _letter_picks(getattr(art, "letter_outlines", None))
    if max_ow > 0 or ((letter_fills or letter_outlines) and text_ids.any()):
        # every outline block belongs to the part (and letter) whose ink is nearest
        dist, (ri, ci) = ndimage.distance_transform_edt(~ink, return_indices=True)
        near_owner = owner[ri, ci]
        near_ids = text_ids[ri, ci]
    else:
        dist = near_owner = near_ids = None
    if max_ow > 0:
        assert dist is not None and near_owner is not None
        if outside:
            outline_cells = ~ink & (dist <= widths[near_owner] + 1e-6)
            fill = ink
        else:
            outline_cells = ink & (ndimage.distance_transform_edt(ink) <= widths[owner] + 1e-6)
            fill = ink & ~outline_cells
            colour_cells &= fill
    else:
        fill, outline_cells = ink, np.zeros_like(ink)
    if near_owner is None or near_ids is None:
        near_owner, near_ids = owner, np.zeros_like(text_ids)
    body = fill | outline_cells
    shadow_cells = _shift(body, sdx, sdy) & ~body if shadow else np.zeros_like(body)
    H, W = body.shape
    cells = np.zeros((H, W), dtype=np.int32)
    if background is not None:
        content = body | shadow_cells
        rows = np.flatnonzero(content.any(axis=1))
        cols = np.flatnonzero(content.any(axis=0))
        bg = np.zeros_like(body)
        bg[
            max(0, rows[0] - padding) : rows[-1] + 1 + padding,
            max(0, cols[0] - padding) : cols[-1] + 1 + padding,
        ] = True
        _paint(cells, names, bg, background, rng)
    _paint(cells, names, shadow_cells, shadow, rng)
    plain_fill = fill & ~colour_cells
    pic_out, main_out = parts[PICTURE][1], parts[MAIN_TEXT][1]
    pic_fill = parts[PICTURE][0]
    main_parts = (near_owner == MAIN_TEXT) | ((near_owner == PICTURE) & (pic_out is main_out))
    _paint(cells, names, outline_cells & main_parts & (near_ids == 0), outline, rng)
    _paint(cells, names, outline_cells & (near_owner == PICTURE) & ~main_parts, pic_out, rng)
    fills_main = (owner == MAIN_TEXT) | ((owner == PICTURE) & (pic_fill is fill_pick))
    _paint(cells, names, plain_fill & fills_main & (text_ids == 0), fill_pick, rng)
    _paint(cells, names, plain_fill & (owner == PICTURE) & ~fills_main, pic_fill, rng)
    for k in np.unique(text_ids[text_ids != 0]).tolist():
        _paint(cells, names, plain_fill & (text_ids == k), _cycle(letter_fills, k) or fill_pick, rng)
    for k in np.unique(near_ids[near_ids != 0]).tolist():
        _paint(cells, names, outline_cells & (near_ids == k), _cycle(letter_outlines, k) or outline, rng)
    for i in range(len(items)):
        k = MAIN_TEXT + 1 + i
        _paint(cells, names, plain_fill & (owner == k), parts[k][0], rng)
        _paint(cells, names, outline_cells & (near_owner == k), parts[k][1], rng)
    if colour_cells.any():
        if colour_blocks is None:
            raise ValueError("image_mode 'colour' needs an atlas and palette")
        picked = colour_blocks(colours, colour_cells)
        lookup = {name: i for i, name in enumerate(names)}
        for name in {str(n) for n in picked[colour_cells].tolist()}:
            if name not in lookup:
                lookup[name] = len(names)
                names.append(name)
        idx = np.vectorize(lambda n: lookup[str(n)], otypes=[np.int32])(picked[colour_cells])
        cells[colour_cells] = idx
    # drop empty border rows/columns (an inside outline or an offset can leave some)
    keep = cells != 0
    rows = np.flatnonzero(keep.any(axis=1))
    cols = np.flatnonzero(keep.any(axis=0))
    if not len(rows):
        raise ValueError("the design came out empty (try a lower weight or a bigger height)")
    cells = np.ascontiguousarray(cells[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    info.update(size=[int(cells.shape[1]), int(cells.shape[0])], blocks=int(np.count_nonzero(cells)))
    return Canvas(cells, names, info, warnings)


def _letter_picks(spec: Any) -> list[BlockPick | None]:
    """Per-letter block list: a list (or a `|`-separated string); empty entries mean "the default"."""
    if spec is None:
        return []
    items = spec.split("|") if isinstance(spec, str) else list(spec)
    picks = [BlockPick.parse(x) for x in items]
    return picks if any(p is not None for p in picks) else []


def _cycle(picks: list[BlockPick | None], k: int) -> BlockPick | None:
    """Block for the k-th (1-based) visible letter: the list repeats when the text is longer."""
    return picks[(k - 1) % len(picks)] if picks else None


def rotate_canvas(canvas: Canvas, quarter_turns_clockwise: int) -> Canvas:
    k = int(quarter_turns_clockwise) % 4
    if k == 0:
        return canvas
    return Canvas(
        np.ascontiguousarray(np.rot90(canvas.cells, k=-k)),
        canvas.names,
        dict(canvas.info),
        list(canvas.warnings),
    )


def mirror_canvas(canvas: Canvas) -> Canvas:
    return Canvas(
        np.ascontiguousarray(canvas.cells[:, ::-1]), canvas.names, dict(canvas.info), list(canvas.warnings)
    )
