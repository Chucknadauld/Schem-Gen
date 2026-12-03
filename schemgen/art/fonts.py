"""Fonts for `schemgen art`: the bundled set (Google Fonts, OFL/Apache — see fonts/fonts.json and
the licence files next to it), anything dropped into `~/.schemgen/fonts/`, the fonts installed on
this computer, and the built-in 5×7 and 3×5 pixel fonts.

`schemgen fonts install NAME` fetches any other Google Fonts family into the user folder.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from . import pixelfont
from .pixelfont import PixelFont

PIXEL_FONT = "pixel"  # the built-in bitmap font (schemgen.art.pixelfont)
FONT_SUFFIXES = (".ttf", ".otf", ".ttc")


@dataclass(frozen=True)
class FontInfo:
    name: str
    path: Path | None  # None = a built-in pixel font (see `pixel`)
    # bold | graffiti | horror | retro | scifi | pixel | script | stencil | western | fancy | user | system
    category: str
    source: str  # bundled | user | system | builtin
    pixel: PixelFont | None = None

    @property
    def ref(self) -> Path | PixelFont:
        """What `resolve_font` returns for this font."""
        return self.pixel if self.pixel is not None else (self.path or pixelfont.DEFAULT)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def bundled_dir() -> Path:
    return Path(str(resources.files("schemgen.art").joinpath("fonts")))


def user_fonts_dir() -> Path:
    from ..userconfig import user_dir

    return user_dir() / "fonts"


def system_font_dirs() -> list[Path]:
    if sys.platform == "darwin":
        dirs = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    elif sys.platform.startswith("win"):
        dirs = [Path("C:/Windows/Fonts"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts"]
    else:
        dirs = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
                Path.home() / ".local/share/fonts"]  # fmt: skip
    return [d for d in dirs if d.is_dir()]


def _pretty(stem: str) -> str:
    s = re.sub(r"[-_]?(Regular|VariableFont.*|\[.*\])$", "", stem)
    s = re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", s)
    return s.replace("_", " ").replace("-", " ").strip() or stem


def bundled_fonts() -> list[FontInfo]:
    d = bundled_dir()
    manifest = d / "fonts.json"
    if not manifest.is_file():
        return []
    out = []
    for row in json.loads(manifest.read_text()):
        p = d / row["file"]
        if p.is_file():
            out.append(FontInfo(row["name"], p, row.get("category", "bundled"), "bundled"))
    return out


def _dir_fonts(d: Path, source: str, category: str, recursive: bool) -> list[FontInfo]:
    if not d.is_dir():
        return []
    files = d.rglob("*") if recursive else d.iterdir()
    out = []
    for p in sorted(files):
        if p.suffix.lower() in FONT_SUFFIXES and p.is_file():
            out.append(FontInfo(_pretty(p.stem), p, category, source))
    return out


def catalogue(system: bool = True) -> list[FontInfo]:
    """Every font we can use, bundled first, then the user folder, then the system."""
    fonts = [
        FontInfo(f.name, None, "pixel", "builtin", f) for f in (pixelfont.PIXEL_5X7, pixelfont.PIXEL_3X5)
    ]
    fonts += bundled_fonts()
    fonts += _dir_fonts(user_fonts_dir(), "user", "user", recursive=True)
    if system:
        for d in system_font_dirs():
            fonts += _dir_fonts(d, "system", "system", recursive=True)
    seen: set[str] = set()
    uniq = []
    for f in fonts:
        key = slug(f.name)
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def resolve_font(name: str) -> Path | PixelFont:
    """A font file for `name`: a path, a catalogue name (case/space-insensitive), or one of the
    built-in pixel fonts (`pixel` / `pixel 5x7`, `pixel 3x5` / `tiny`). Raises with suggestions
    when nothing matches."""
    if not name:
        return pixelfont.DEFAULT
    if slug(name) in pixelfont.FONTS:
        return pixelfont.FONTS[slug(name)]
    p = Path(name).expanduser()
    if p.suffix.lower() in FONT_SUFFIXES and p.is_file():
        return p
    key = slug(name)
    fonts = catalogue()
    for f in fonts:
        if f.path is not None and slug(f.name) == key:
            return f.path
    for f in fonts:  # a file name such as bangers.ttf
        if f.path is not None and slug(f.path.stem) == key:
            return f.path
    close = [f.name for f in fonts if key[:4] and key[:4] in slug(f.name)][:8]
    hint = f" (did you mean: {', '.join(close)})" if close else ""
    raise FileNotFoundError(
        f"font {name!r} not found{hint}. `schemgen fonts list` shows what is available; "
        f"`schemgen fonts install {name!r}` fetches it from Google Fonts"
    )


def install_font(family: str, dest_dir: Path | None = None) -> Path:
    """Download a Google Fonts family (its regular TTF) into the user fonts folder."""
    dest_dir = dest_dir or user_fonts_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = "https://fonts.googleapis.com/css2?family=" + urllib.parse.quote(family.strip())
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})  # plain UA → TTF urls
    with urllib.request.urlopen(req, timeout=60) as r:
        css = r.read().decode("utf-8", "replace")
    m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
    if not m:
        raise FileNotFoundError(
            f"Google Fonts has no family {family!r} (check the spelling on fonts.google.com)"
        )
    with urllib.request.urlopen(urllib.request.Request(m.group(1), headers={"User-Agent": "curl/8"}),
                                timeout=120) as r:  # fmt: skip
        data = r.read()
    dest = dest_dir / f"{slug(family)}.ttf"
    dest.write_bytes(data)
    (dest_dir / "NOTICE.txt").write_text(
        "Fonts here were fetched from fonts.google.com; each is under its own licence "
        "(SIL OFL 1.1 or Apache 2.0 for Google Fonts families).\n"
    )
    return dest


def preview_sheet(fonts: list[FontInfo], text: str = "Schem Gen", size: int = 36, columns: int = 2) -> Any:
    """A PNG sheet: every font renders `text`, labelled, so you can pick one by eye."""
    from PIL import Image, ImageDraw, ImageFont

    label_font = ImageFont.load_default()
    cell_w, cell_h = max(360, size * 12), size + 30
    rows = (len(fonts) + columns - 1) // columns
    sheet = Image.new("RGB", (cell_w * columns, max(1, rows) * cell_h), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(fonts):
        x0, y0 = (i % columns) * cell_w, (i // columns) * cell_h
        d.text((x0 + 8, y0 + 6), f"{f.name}  ({f.category})", font=label_font, fill=(140, 170, 200))
        try:
            if f.path is None:
                pf = f.pixel or pixelfont.DEFAULT
                bm = pf.render_line(text)
                scale = max(1, size // pf.height)
                img = Image.fromarray((bm * 255).astype("uint8"), "L").resize(
                    (bm.shape[1] * scale, bm.shape[0] * scale), Image.Resampling.NEAREST
                )
                sheet.paste((235, 235, 235), (x0 + 8, y0 + 20, x0 + 8 + img.width, y0 + 20 + img.height), img)
            else:
                font = ImageFont.truetype(str(f.path), size)
                d.text((x0 + 8, y0 + 18), text, font=font, fill=(235, 235, 235))
        except Exception as exc:  # noqa: BLE001 — a broken font file should not kill the sheet
            d.text((x0 + 8, y0 + 24), f"cannot render: {exc}", font=label_font, fill=(220, 90, 90))
    return sheet


def preview_line(font: FontInfo, text: str = "Schem Gen", size: int = 30) -> Any:
    """`text` drawn in one font as a transparent RGBA image with light ink, trimmed to the ink
    (the studio's font list shows one per font)."""
    from PIL import Image, ImageDraw, ImageFont

    if font.path is None:
        pf = font.pixel or pixelfont.DEFAULT
        bm = pf.render_line(text)
        scale = max(1, size // pf.height)
        mask = Image.fromarray((bm * 255).astype("uint8"), "L").resize(
            (max(1, bm.shape[1] * scale), max(1, bm.shape[0] * scale)), Image.Resampling.NEAREST
        )
    else:
        ttf = ImageFont.truetype(str(font.path), size)
        left, top, right, bottom = (int(round(v)) for v in ttf.getbbox(text))
        mask = Image.new("L", (max(1, right - left + 4), max(1, bottom - top + 4)), 0)
        ImageDraw.Draw(mask).text((2 - left, 2 - top), text, font=ttf, fill=255)
    out = Image.new("RGBA", mask.size, (236, 238, 240, 0))
    out.putalpha(mask)
    return out
