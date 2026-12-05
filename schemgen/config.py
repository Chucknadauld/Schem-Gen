"""One config describes a whole run. Loadable from YAML/JSON, overridable by CLI flags.

Defaults are the v1 UI defaults: axis y, size 80, `ray` voxeliser, multisample on, overlap
average, voxel modifiers `quantise 32` + `dither ordered 32`, palette `all`, smoothness 0.2,
contextual averaging on, fallable replace_falling, lighting off, export litematic.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .constants import DEFAULT_MC_VERSION

T = TypeVar("T")

DEFAULT_VOXEL_MODIFIERS: list[Any] = [
    {"quantise": {"factor": 32.0}},  # v1 UI default was 5: too coarse for textured models
    {"dither": {"mode": "ordered", "magnitude": 32}},
]


@dataclass
class VoxeliseConfig:
    constraint_axis: str = "y"  # x | y | z | longest (whichever side of the model is longest)
    size: int = 80
    size_xyz: list[int] | None = None
    voxel_size: float | None = None
    algorithm: str = "ray"
    multisample: bool = True
    overlap_rule: str = "average"
    fill_interior: bool = False


@dataclass
class AssignConfig:
    atlas: str = "vanilla"
    palette: Any = "all"  # preset name, file path, inline list or dict
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    contextual_averaging: bool = True
    smoothness: float = 0.2
    fallable: str = "replace_falling"
    lighting: bool = False
    light_threshold: int = 1
    colour_space: str = "rgb"
    bias: dict[str, float] = field(default_factory=dict)  # block → error offset (negative = favour)
    match: str = "auto"  # colour | brightness | auto (brightness for 2–3 block palettes)
    balance: float = 0.0  # brightness matching: -1..1, more of the darker / lighter blocks


@dataclass
class ExportConfig:
    outputs: list[str] = field(default_factory=list)
    mc_version: str = DEFAULT_MC_VERSION
    gzip: bool = True
    region_max: int | None = None
    author: str = ""
    name: str | None = None
    description: str = ""
    schem_version: int = 2
    json_variant: str = "indexed"
    nbt_tile: bool = True
    datapack: str | None = None
    namespace: str = "schemgen"
    max_commands: int = 60000
    gltf_mode: str = "blocks"  # blocks (atlas-textured) | voxels (vertex colours)
    install: bool = False  # copy schematics into the Minecraft schematics folder
    install_dir: str | None = None  # default: the official launcher's folder for this OS
    install_force: bool = False  # replace an existing file of the same name


@dataclass
class RenderConfig:
    views: list[str] = field(default_factory=list)
    colours: str = "textured"  # textured (real block textures, as in game) | block (flat) | voxel
    max_px: int = 1600
    scale: int | None = None
    ao: bool = True
    out_dir: str | None = None
    slices: bool = False
    ghost: bool = False
    viewer: bool = True  # always write viewer.html into the run folder


@dataclass
class ArtConfig:
    """`schemgen art`: flat text / picture designs (see schemgen/art/__init__.py for the meaning
    of every field)."""

    text: str = ""
    font: str = "Bangers"
    align: str = "center"  # left | center | right (multi-line text)
    line_spacing: float = 1.0
    letter_spacing: int = 0  # blocks between letters (negative = tighter)
    weight: float = 0.5  # ink threshold 0.05–0.95: lower = bolder letters
    text_offset: list[int] = field(default_factory=lambda: [0, 0])  # text over an image: right, down
    image: str | None = None
    image_mode: str = "colour"  # colour (blocks from the palette) | stencil (fill/outline blocks)
    image_threshold: float = 0.5  # stencil: pixels darker than this are ink
    image_invert: bool = False
    image_size: int = 0  # stencil/colour image height in blocks (0 = same as height)
    image_place: str = "behind"  # behind | left | right | above | below: the picture next to the text
    image_gap: int = 2  # blocks between the picture and the text (left/right/above/below)
    image_offset: list[int] = field(default_factory=lambda: [0, 0])  # move the picture: right, down
    image_blocks: list[str] = field(default_factory=list)  # colour picture: only these blocks ([] = palette)
    image_fill: str = ""  # stencil picture block/mix ("" = fill)
    image_outline: str = ""  # outline around the picture ("" = outline)
    image_outline_width: int = -1  # -1 = outline_width
    texts: list[dict[str, Any]] = field(default_factory=list)  # more text items; see art.canvas.TEXT_ITEM
    height: int = 69  # total design height in blocks, outline included
    width: int = 0  # total width; used when size_by is width or stretch is on
    size_by: str = "height"  # height | width: the size that is set; the other follows the aspect ratio
    stretch: bool = False  # use width AND height, stretching the design
    fill: str = "minecraft:white_concrete"  # block, or a mix: "stone*3, cobblestone"
    outline: str = ""  # block/mix; empty = no outline
    letter_blocks: list[str] = field(default_factory=list)  # per-letter fill, repeats; "" = fill
    letter_outlines: list[str] = field(default_factory=list)  # per-letter outline block, repeats
    outline_width: int = 0
    outline_mode: str = "outside"  # outside (grows the letters) | inside (eats into them)
    shadow: str = ""
    shadow_offset: list[int] = field(default_factory=lambda: [2, 2])  # right, down (blocks)
    background: str = ""  # block/mix behind everything (a solid rectangle)
    padding: int = 0  # extra background blocks around the design
    orientation: str = "wall"  # wall (vertical) | flat (floor / ceiling)
    facing: str = "north"  # wall: the way the wall faces (toward the viewer); flat: where the top points
    view_from: str = "above"  # flat only: above (floor) | below (ceiling, mirrored so it reads right)
    diagonal_compensate: bool = True  # diagonal walls: squash by 1/√2 so letters look right head-on
    depth: int = 1  # layers (1 = a single sheet)
    back: str = ""  # block/mix for the layers behind the front one; empty = same blocks
    temp: str = ""  # wall: a temp block in front of every design block (printing behind a world border)
    floor: str = ""  # wall: a strip under the temp layer to stand on
    floor_depth: int = 2  # how far the floor strip reaches toward the viewer
    corner: str = ""  # nw | ne | sw | se: wrap the design around that world-border corner
    split: int = -1  # corner: column where the second wall starts (-1 = middle)


@dataclass
class StudioConfig:
    port: int = 8766
    open_browser: bool = True
    hollow: bool = True  # a new studio (not a reopened project) starts with `hollow` ticked


@dataclass
class Config:
    input: str | None = None
    materials: dict[str, Any] = field(default_factory=dict)
    image_axis: str = "vertical"
    preprocess: list[Any] = field(default_factory=list)
    voxelise: VoxeliseConfig = field(default_factory=VoxeliseConfig)
    voxel_modifiers: list[Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_VOXEL_MODIFIERS))
    assign: AssignConfig = field(default_factory=AssignConfig)
    block_modifiers: list[Any] = field(default_factory=list)
    export: ExportConfig = field(default_factory=ExportConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    report: bool = False
    report_path: str | None = None
    seed: int = 0
    cache: bool = False
    palettes_dir: str | None = None  # user palettes (also searched by --palette NAME)
    studio: StudioConfig = field(default_factory=StudioConfig)
    art: ArtConfig = field(default_factory=ArtConfig)
    base_dir: str | None = None  # directory config-relative paths resolve against
    source: str | None = None  # the --config file this was loaded from (never written out)

    # -- serialisation ---------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("base_dir", None)
        d.pop("source", None)
        return d

    def dump_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return _build(cls, data, "config")

    @classmethod
    def load(cls, path: str | Path) -> Config:
        p = Path(path)
        text = p.read_text()
        data = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"{p}: config must be a mapping")
        cfg = cls.from_dict(data)
        if cfg.base_dir is None:
            cfg.base_dir = str(p.parent)
        return cfg

    def resolve_path(self, p: str | Path) -> Path:
        path = Path(p)
        if path.is_absolute() or self.base_dir is None:
            return path
        candidate = Path(self.base_dir) / path
        return candidate if candidate.exists() or not path.exists() else path


def _build(cls: type[T], data: Any, where: str) -> T:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        k = key.replace("-", "_")
        if k not in known:
            raise ValueError(f"{where}: unknown key {key!r} (known: {', '.join(sorted(known))})")
        ftype = known[k].type
        nested = _nested_dataclass(ftype)
        kwargs[k] = (
            _build(nested, value, f"{where}.{k}") if nested is not None and value is not None else value
        )
    return cls(**kwargs)


def _nested_dataclass(ftype: Any) -> type[Any] | None:
    mapping = {
        "VoxeliseConfig": VoxeliseConfig,
        "AssignConfig": AssignConfig,
        "ExportConfig": ExportConfig,
        "RenderConfig": RenderConfig,
        "StudioConfig": StudioConfig,
        "ArtConfig": ArtConfig,
    }
    if isinstance(ftype, str):
        return mapping.get(ftype)
    if is_dataclass(ftype) and isinstance(ftype, type):
        return ftype
    return None
