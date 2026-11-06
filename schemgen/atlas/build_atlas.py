"""Atlas builder: client jar (+ resource packs) → `<name>.atlas.json` + `<name>.png`.

Port of v1 `tools/build-atlas.ts` + `tools/misc.ts`:
- keep block models whose `parent` is one of cube_all, cube, cube_column, cube_column_horizontal,
  cube_bottom_top, template_single_face, template_glazed_terracotta (and `leaves`, which v1 then
  dropped through the ignore list); map texture keys to the six faces exactly as v1 does;
- per texture: alpha-weighted mean RGBA and the std of the per-pixel distance to that mean
  (`getAverageColour` / `getStandardDeviation`); block colour = mean of the six face colours;
- sheet: `atlasSize = ceil(sqrt(#textures))` cells of 48px, each texture tiled 3×3 (v1 layout,
  so `texcoord = (3·col + 1) / (3·atlasSize)`), textures in sorted order.
Additions: resource packs layer over the jar (later packs win), animated textures use their
first frame, `tint=plains` multiplies biome-tinted textures (grass, foliage, vines) by the
plains colours, `version_blocks` restricts the output to block names present in another jar
(or a text list) so a 1.13 target never gets 1.20 blocks.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .._types import F64

MODELS_DIR = "assets/minecraft/models/block/"
TEXTURES_DIR = "assets/minecraft/textures/block/"
BLOCKSTATES_DIR = "assets/minecraft/blockstates/"
FACES = ("up", "down", "north", "south", "east", "west")

# parent → face → texture key, exactly as v1 `build-atlas.ts`
PARENT_FACES: dict[str, dict[str, str]] = {
    "cube_all": dict.fromkeys(FACES, "all"),
    "cube": {f: f for f in FACES},
    "cube_column": {
        "up": "end",
        "down": "end",
        "north": "side",
        "south": "side",
        "east": "side",
        "west": "side",
    },
    "cube_column_horizontal": {
        "up": "side",
        "down": "side",
        "north": "end",
        "south": "end",
        "east": "side",
        "west": "side",
    },  # fmt: skip
    "cube_bottom_top": {
        "up": "top",
        "down": "bottom",
        "north": "side",
        "south": "side",
        "east": "side",
        "west": "side",
    },  # fmt: skip
    "template_single_face": dict.fromkeys(FACES, "texture"),
    "template_glazed_terracotta": dict.fromkeys(FACES, "pattern"),
    "leaves": dict.fromkeys(FACES, "all"),
}

PLAINS_GRASS = (0x91 / 255, 0xBD / 255, 0x59 / 255)
PLAINS_FOLIAGE = (0x77 / 255, 0xAB / 255, 0x2F / 255)
BIRCH_FOLIAGE = (0x80 / 255, 0xA7 / 255, 0x55 / 255)
SPRUCE_FOLIAGE = (0x61 / 255, 0x99 / 255, 0x61 / 255)
TINTS: dict[str, tuple[float, float, float]] = {
    "grass_block_top": PLAINS_GRASS,
    "grass_block_side_overlay": PLAINS_GRASS,
    "short_grass": PLAINS_GRASS,
    "grass": PLAINS_GRASS,
    "tall_grass_top": PLAINS_GRASS,
    "tall_grass_bottom": PLAINS_GRASS,
    "fern": PLAINS_GRASS,
    "large_fern_top": PLAINS_GRASS,
    "large_fern_bottom": PLAINS_GRASS,
    "vine": PLAINS_FOLIAGE,
    "oak_leaves": PLAINS_FOLIAGE,
    "jungle_leaves": PLAINS_FOLIAGE,
    "acacia_leaves": PLAINS_FOLIAGE,
    "dark_oak_leaves": PLAINS_FOLIAGE,
    "mangrove_leaves": PLAINS_FOLIAGE,
    "birch_leaves": BIRCH_FOLIAGE,
    "spruce_leaves": SPRUCE_FOLIAGE,
    "lily_pad": PLAINS_FOLIAGE,
    "sugar_cane": PLAINS_GRASS,
}


def default_ignore_file() -> Path:
    return Path(str(resources.files("schemgen.atlas").joinpath("data/models-ignore-list.txt")))


@dataclass
class AssetSource:
    """A jar/zip or an unpacked directory holding `assets/minecraft/...`."""

    path: Path
    _zip: zipfile.ZipFile | None = field(default=None, repr=False)
    _names: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        if self.path.is_dir():
            self._names = {
                str(p.relative_to(self.path)).replace("\\", "/") for p in self.path.rglob("*") if p.is_file()
            }
        else:
            self._zip = zipfile.ZipFile(self.path)
            self._names = set(self._zip.namelist())

    def has(self, name: str) -> bool:
        return name in self._names

    def read(self, name: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(name)
        return (self.path / name).read_bytes()

    def list(self, prefix: str, suffix: str) -> list[str]:
        return sorted(n for n in self._names if n.startswith(prefix) and n.endswith(suffix))


def _layered_read(sources: list[AssetSource], name: str) -> bytes | None:
    for src in reversed(sources):  # later packs win
        if src.has(name):
            return src.read(name)
    return None


def _short(ref: str) -> str:
    """`minecraft:block/stone` / `block/stone` / `stone` → `stone`."""
    ref = ref.split(":", 1)[-1]
    return ref.rsplit("/", 1)[-1]


def _canonical(ref: str) -> str:
    return "minecraft:block/" + _short(ref)


def resolve_faces(model: dict[str, Any]) -> dict[str, str] | None:
    """Six face texture names (canonical `minecraft:block/x`) for a supported model, else None."""
    parent = model.get("parent")
    if not isinstance(parent, str):
        return None
    key = _short(parent)
    mapping = PARENT_FACES.get(key)
    if mapping is None:
        return None
    textures = model.get("textures") or {}

    def lookup(k: str, depth: int = 0) -> str | None:
        v = textures.get(k)
        if v is None or depth > 8:
            return None
        if isinstance(v, str) and v.startswith("#"):
            return lookup(v[1:], depth + 1)
        return _canonical(str(v))

    faces = {}
    for face, k in mapping.items():
        t = lookup(k)
        if t is None:
            return None
        faces[face] = t
    return faces


def texture_stats(
    image: Image.Image, tint: tuple[float, float, float] | None = None
) -> tuple[list[float], float]:
    """v1 `getAverageColour` + `getStandardDeviation` on the first frame of a texture."""
    w, h = image.size
    frame = image.crop((0, 0, w, w)) if h > w and h % w == 0 else image
    px = np.asarray(frame.convert("RGBA"), dtype=np.float64) / 255.0
    rgb = px[..., :3].reshape(-1, 3)
    if tint is not None:
        rgb = rgb * np.asarray(tint)
    alpha = px[..., 3].reshape(-1)
    weight = float(alpha.sum())
    if weight <= 0:
        return [0.0, 0.0, 0.0, 0.0], 0.0
    mean = (rgb * alpha[:, None]).sum(axis=0) / weight
    a = float(alpha.sum() / alpha.size)
    d2 = (((rgb * alpha[:, None]) - mean) ** 2).sum(axis=1)
    std = float(np.sqrt(d2.sum() / weight))
    return [float(mean[0]), float(mean[1]), float(mean[2]), a], std


def _first_frame(image: Image.Image) -> Image.Image:
    w, h = image.size
    return image.crop((0, 0, w, w)) if h > w and h % w == 0 else image


def default_extras_file() -> Path:
    return Path(str(resources.files("schemgen.atlas").joinpath("data/extra-blocks.json")))


Recipe = dict[str, Any]
EXTRA_RECIPES: dict[str, Recipe] = {}  # canonical texture name → how to cut it (filled by load_extras)


def load_extras(path: str | Path | None) -> dict[str, dict[str, str]]:
    """Non-cube blocks to add anyway (anvils, enchanting table, …): name → six canonical face
    textures. A face given as a recipe (crop/stack from any texture file) is registered in
    `EXTRA_RECIPES` under its synthetic `minecraft:block/<name>`."""
    p = Path(path) if path else default_extras_file()
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    out: dict[str, dict[str, str]] = {}
    for name, spec in data.items():
        if name.startswith("_") or not isinstance(spec, dict):
            continue
        faces: dict[str, str] = {}
        for face in FACES:
            side = face in ("north", "south", "east", "west")
            tex = spec.get(face) or (spec.get("sides") if side else None)
            tex = tex or spec.get("all")
            if tex is None:
                raise ValueError(f"{p}: {name} has no texture for face {face!r}")
            if isinstance(tex, dict):
                key = _canonical(str(tex["name"]))
                EXTRA_RECIPES[key] = tex
                faces[face] = key
            else:
                faces[face] = _canonical(str(tex))
        out[name if ":" in name else "minecraft:" + name] = faces
    return out


def read_texture(sources: list[AssetSource], tex: str) -> Image.Image | None:
    """A block texture by canonical name, or an extra-block recipe cut from another texture."""
    recipe = EXTRA_RECIPES.get(tex)
    if recipe is None:
        raw = _layered_read(sources, TEXTURES_DIR + _short(tex) + ".png")
        return _first_frame(Image.open(io.BytesIO(raw)).convert("RGBA")) if raw is not None else None
    raw = _layered_read(
        sources, "assets/minecraft/textures/" + str(recipe["file"]).removesuffix(".png") + ".png"
    )
    if raw is None:
        return None
    src = Image.open(io.BytesIO(raw)).convert("RGBA")
    boxes = [recipe["crop"]] if "crop" in recipe else list(recipe["stack"])
    parts = [src.crop((x, y, x + w, y + h)) for x, y, w, h in boxes]
    width = max(pt.width for pt in parts)
    out = Image.new("RGBA", (width, sum(pt.height for pt in parts)), (0, 0, 0, 0))
    y = 0
    for pt in parts:
        out.paste(pt, (0, y))
        y += pt.height
    return out.resize((16, 16), Image.Resampling.NEAREST)


def load_ignore(path: str | Path | None) -> set[str]:
    p = Path(path) if path else default_ignore_file()
    return {ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def version_block_names(source: str | Path) -> set[str]:
    """Block names allowed by `--version-blocks`: a jar/dir (blockstates + block models) or a text list."""
    p = Path(source)
    if p.is_file() and p.suffix.lower() in (".txt", ".json"):
        text = p.read_text()
        items = json.loads(text) if p.suffix.lower() == ".json" else text.split()
        return {n if ":" in n else "minecraft:" + n for n in items}
    src = AssetSource(p)
    names = {Path(n).stem for n in src.list(BLOCKSTATES_DIR, ".json")}
    names |= {Path(n).stem for n in src.list(MODELS_DIR, ".json")}
    return {"minecraft:" + n for n in names}


def build_atlas(
    jar: str | Path,
    resource_packs: Iterable[str | Path] = (),
    ignore_file: str | Path | None = None,
    tint: str = "plains",
    version_blocks: str | Path | None = None,
    require_blockstate: bool = False,
    extras_file: str | Path | None = None,
    extras: bool = True,
) -> tuple[dict[str, Any], Image.Image, list[str]]:
    """Return (atlas json dict, sheet image, warnings). `extras` adds the bundled non-cube
    blocks (anvils, enchanting table, respawn anchor, heavy core) when their textures exist."""
    sources = [AssetSource(Path(jar))] + [AssetSource(Path(p)) for p in resource_packs]
    ignore = load_ignore(ignore_file)
    allowed = version_block_names(version_blocks) if version_blocks else None
    warnings: list[str] = []

    model_files: dict[str, str] = {}  # file name → full path (last source wins)
    for src in sources:
        for name in src.list(MODELS_DIR, ".json"):
            model_files[Path(name).name] = name
    blockstates = {Path(n).stem for src in sources for n in src.list(BLOCKSTATES_DIR, ".json")}

    blocks: list[dict[str, Any]] = []
    textures_needed: set[str] = set()
    for file_name in sorted(model_files):
        if file_name in ignore:
            continue
        stem = file_name[: -len(".json")]
        block_name = "minecraft:" + stem
        if allowed is not None and block_name not in allowed:
            continue
        if require_blockstate and stem not in blockstates:
            continue
        raw = _layered_read(sources, model_files[file_name])
        if raw is None:
            continue
        try:
            model = json.loads(raw)
        except json.JSONDecodeError:
            warnings.append(f"{file_name}: invalid JSON, skipped")
            continue
        faces = resolve_faces(model)
        if faces is None:
            continue
        blocks.append({"name": block_name, "faces": faces})
        textures_needed.update(faces.values())
    if extras:  # only when every texture exists (older jars lack e.g. heavy_core): no warning otherwise
        have = {b["name"] for b in blocks}
        for name, faces in load_extras(extras_file).items():
            if name in have or (allowed is not None and name not in allowed):
                continue
            if all(
                _layered_read(sources, TEXTURES_DIR + _short(t) + ".png") is not None for t in faces.values()
            ):
                blocks.append({"name": name, "faces": faces})
                textures_needed.update(faces.values())

    texture_names = sorted(textures_needed)
    images: dict[str, Image.Image] = {}
    missing: list[str] = []
    for tex in texture_names:
        img = read_texture(sources, tex)
        if img is None:
            missing.append(tex)
            continue
        images[tex] = img
    if missing:
        warnings.append(
            f"{len(missing)} texture(s) missing; blocks using them were dropped: {', '.join(missing[:6])}"
        )
        blocks = [b for b in blocks if all(t in images for t in b["faces"].values())]
        texture_names = sorted({t for b in blocks for t in b["faces"].values()})

    atlas_size = max(1, math.ceil(math.sqrt(len(texture_names))))
    textures: dict[str, Any] = {}
    cell = 16
    sheet = Image.new("RGBA", (atlas_size * cell * 3, atlas_size * cell * 3), (255, 255, 255, 0))
    for i, tex in enumerate(texture_names):
        col, row = i % atlas_size, i // atlas_size
        img = images[tex]
        tint_rgb = TINTS.get(_short(tex)) if tint == "plains" else None
        colour, std = texture_stats(img, tint_rgb)
        textures[tex] = {
            "atlasColumn": col,
            "atlasRow": row,
            "colour": {"r": colour[0], "g": colour[1], "b": colour[2], "a": colour[3]},
            "std": std,
        }
        tile = img.resize((cell, cell), Image.Resampling.NEAREST) if img.size != (cell, cell) else img
        if tint_rgb is not None:
            arr = np.asarray(tile, dtype=np.float64)
            arr[..., :3] *= np.asarray(tint_rgb)
            tile = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")
        for dx in range(3):
            for dy in range(3):
                # plain copy (no mask): cells never overlap and the sheet is already transparent, so
                # translucent textures keep their exact RGBA like v1's `blend: 'over'` on an alpha-0 base
                sheet.paste(tile, (col * cell * 3 + dx * cell, row * cell * 3 + dy * cell))

    out_blocks = []
    for b in blocks:
        face_cols: F64 = np.asarray(
            [[textures[t]["colour"][k] for k in "rgba"] for t in (b["faces"][f] for f in FACES)],
            dtype=np.float64,
        )
        mean = face_cols.mean(axis=0)
        out_blocks.append(
            {
                "name": b["name"],
                "faces": {f: b["faces"][f] for f in FACES},
                "colour": {
                    "r": float(mean[0]),
                    "g": float(mean[1]),
                    "b": float(mean[2]),
                    "a": float(mean[3]),
                },
            }
        )
    atlas = {"formatVersion": 3, "atlasSize": atlas_size, "blocks": out_blocks, "textures": textures}
    return atlas, sheet, warnings


def _canonical_tex(t: str) -> str:
    return t if ":" in t else _canonical(t)


def add_blocks(
    atlas: dict[str, Any],
    sheet: Image.Image,
    jar: str | Path,
    resource_packs: Iterable[str | Path] = (),
    extras_file: str | Path | None = None,
    tint: str = "plains",
) -> tuple[dict[str, Any], Image.Image, list[str]]:
    """Append the extra blocks (see `load_extras`) to an existing atlas, reading their textures
    from a jar / resource packs. Existing tiles keep their place; the sheet grows if needed."""
    sources = [AssetSource(Path(jar))] + [AssetSource(Path(p)) for p in resource_packs]
    warnings: list[str] = []
    atlas = json.loads(json.dumps(atlas))
    have = {b["name"] for b in atlas["blocks"]}
    textures: dict[str, Any] = atlas["textures"]
    new_blocks: list[dict[str, Any]] = []
    needed: list[str] = []
    for name, faces in load_extras(extras_file).items():
        if name in have:
            continue
        new_blocks.append({"name": name, "faces": faces})
        needed.extend(t for t in faces.values() if t not in textures and t not in needed)
    images: dict[str, Image.Image] = {}
    for tex in needed:
        img = read_texture(sources, tex)
        if img is None:
            warnings.append(f"texture {tex} not found; blocks using it were skipped")
            continue
        images[tex] = img
    new_blocks = [b for b in new_blocks if all(t in textures or t in images for t in b["faces"].values())]
    new_texs = [t for t in needed if t in images and any(t in b["faces"].values() for b in new_blocks)]
    if not new_blocks:
        return atlas, sheet, warnings
    cell = 16
    size = int(atlas["atlasSize"])
    used = {(t["atlasColumn"], t["atlasRow"]) for t in textures.values()}
    total = len(textures) + len(new_texs)
    if total > size * size:  # grow and re-lay everything, copying the old tiles across
        new_size = math.ceil(math.sqrt(total))
        grown = Image.new("RGBA", (new_size * cell * 3, new_size * cell * 3), (255, 255, 255, 0))
        by_place = sorted(textures.values(), key=lambda t: (t["atlasRow"], t["atlasColumn"]))
        for i, t in enumerate(by_place):
            c0, r0 = t["atlasColumn"] * cell * 3, t["atlasRow"] * cell * 3
            block = sheet.crop((c0, r0, c0 + cell * 3, r0 + cell * 3))
            col, row = i % new_size, i // new_size
            grown.paste(block, (col * cell * 3, row * cell * 3))
            t["atlasColumn"], t["atlasRow"] = col, row
        sheet, size = grown, new_size
        used = {(t["atlasColumn"], t["atlasRow"]) for t in textures.values()}
        atlas["atlasSize"] = size
    else:
        sheet = sheet.copy()
    free = [(i % size, i // size) for i in range(size * size) if (i % size, i // size) not in used]
    for tex in new_texs:
        col, row = free.pop(0)
        img = images[tex]
        tint_rgb = TINTS.get(_short(tex)) if tint == "plains" else None
        colour, std = texture_stats(img, tint_rgb)
        textures[tex] = {
            "atlasColumn": col,
            "atlasRow": row,
            "colour": {"r": colour[0], "g": colour[1], "b": colour[2], "a": colour[3]},
            "std": std,
        }
        tile = img.resize((cell, cell), Image.Resampling.NEAREST) if img.size != (cell, cell) else img
        for dx in range(3):
            for dy in range(3):
                sheet.paste(tile, (col * cell * 3 + dx * cell, row * cell * 3 + dy * cell))
    for b in new_blocks:
        face_cols: F64 = np.asarray(
            [[textures[t]["colour"][k] for k in "rgba"] for t in (b["faces"][f] for f in FACES)],
            dtype=np.float64,
        )
        mean = face_cols.mean(axis=0)
        atlas["blocks"].append(
            {
                "name": b["name"],
                "faces": {f: b["faces"][f] for f in FACES},
                "colour": {
                    "r": float(mean[0]),
                    "g": float(mean[1]),
                    "b": float(mean[2]),
                    "a": float(mean[3]),
                },
            }
        )
    atlas["blocks"].sort(key=lambda b: str(b["name"]))
    return atlas, sheet, warnings


def write_atlas(atlas: dict[str, Any], sheet: Image.Image, out: str | Path) -> tuple[Path, Path]:
    """Write `<out>` (…atlas.json) and the sheet PNG next to it."""
    p = Path(out)
    if not p.name.endswith(".atlas.json"):
        p = p.with_name(p.name.split(".")[0] + ".atlas.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(atlas, indent=1))
    png = p.with_name(p.name[: -len(".atlas.json")] + ".png")
    sheet.save(png)
    return p, png
