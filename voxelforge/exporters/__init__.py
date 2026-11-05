"""Exporters: `export_blocks(bg, path, fmt=None, **opts) -> Path` and `load_blocks(path) -> BlockGrid`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..blockgrid import BlockGrid
from .json_export import export_json, load_json
from .litematic import export_litematic, load_litematic
from .mcfunction import export_command_blocks, export_mcfunction
from .nbt_structure import export_nbt_structure, load_nbt_structure
from .schem import export_schem, load_schem
from .schematic_legacy import export_schematic, load_schematic

FORMAT_BY_EXT = {
    ".glb": "gltf",
    ".gltf": "gltf",
    ".litematic": "litematic",
    ".schem": "schem",
    ".schematic": "schematic",
    ".nbt": "nbt",
    ".mcfunction": "mcfunction",
    ".zip": "command_blocks",
    ".json": "indexed_json",
    ".npz": "npz",
}


def format_for(path: str | Path, fmt: str | None = None) -> str:
    if fmt:
        return fmt
    ext = Path(path).suffix.lower()
    try:
        return FORMAT_BY_EXT[ext]
    except KeyError:
        raise ValueError(f"unknown export format for {str(path)!r}; known: {sorted(FORMAT_BY_EXT)}") from None


def _pick(opts: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {k: v for k, v in opts.items() if k in allowed}


def export_blocks(bg: BlockGrid, path: str | Path, fmt: str | None = None, **opts: Any) -> Path:
    """Write `bg` to `path`; the format comes from the extension unless `fmt` is given.
    Options: gzipped (bool), mc_version, author, description, name, region_max (litematic),
    version (schem 2|3), variant (json indexed|uncompressed), tile (nbt), datapack / namespace /
    max_commands (mcfunction). Returns the main written path (tiles/parts are reported through
    `bg.warnings`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = format_for(path, fmt)
    gz = bool(opts.pop("gzipped", True))
    if kind == "litematic":
        export_litematic(
            bg,
            path,
            gzipped=gz,
            **_pick(opts, {"name", "author", "description", "mc_version", "region_max", "time_ms"}),
        )
    elif kind == "schem":
        export_schem(bg, path, gzipped=gz, **_pick(opts, {"mc_version", "version", "offset"}))
    elif kind == "schematic":
        export_schematic(bg, path, gzipped=gz)
    elif kind == "nbt":
        export_nbt_structure(bg, path, gzipped=gz, **_pick(opts, {"mc_version", "tile"}))
    elif kind == "mcfunction":
        export_mcfunction(bg, path, **_pick(opts, {"mc_version", "datapack", "namespace", "max_commands"}))
    elif kind == "command_blocks":
        export_command_blocks(bg, path)
    elif kind in ("indexed_json", "uncompressed_json", "json"):
        variant = opts.get("variant", "uncompressed" if kind == "uncompressed_json" else "indexed")
        export_json(bg, path, variant=variant)
    elif kind == "gltf":
        from .gltf_export import export_gltf

        export_gltf(bg, path, atlas=opts.get("atlas"), mode=opts.get("gltf_mode", "blocks"))
    elif kind == "npz":
        bg.save_npz(path)
    else:
        raise ValueError(f"unknown export format {kind!r}")
    return path


def load_blocks(path: str | Path) -> BlockGrid:
    ext = Path(path).suffix.lower()
    if ext == ".litematic":
        return load_litematic(path)
    if ext == ".schem":
        return load_schem(path)
    if ext == ".schematic":
        return load_schematic(path)
    if ext == ".nbt":
        return load_nbt_structure(path)
    if ext == ".json":
        return load_json(path)
    if ext == ".npz":
        return BlockGrid.load_npz(path)
    raise ValueError(f"cannot load blocks from {str(path)!r}")


__all__ = [
    "export_blocks",
    "export_command_blocks",
    "export_json",
    "export_litematic",
    "export_mcfunction",
    "export_nbt_structure",
    "export_schem",
    "export_schematic",
    "format_for",
    "load_blocks",
    "load_json",
    "load_litematic",
    "load_nbt_structure",
    "load_schem",
    "load_schematic",
]
