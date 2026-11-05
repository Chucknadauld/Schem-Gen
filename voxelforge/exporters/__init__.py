"""Exporters: `export_blocks(bg, path, fmt=None, **opts) -> Path` and `load_blocks(path) -> BlockGrid`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..blockgrid import BlockGrid
from .json_export import export_json, load_json
from .litematic import export_litematic, load_litematic
from .schem import export_schem, load_schem

PHASE2_FORMATS = {".schematic", ".nbt", ".mcfunction", ".zip", ".glb"}

FORMAT_BY_EXT = {
    ".litematic": "litematic",
    ".schem": "schem",
    ".json": "indexed_json",
    ".npz": "npz",
}


def format_for(path: str | Path, fmt: str | None = None) -> str:
    if fmt:
        return fmt
    ext = Path(path).suffix.lower()
    if ext in PHASE2_FORMATS:
        raise NotImplementedError(f"export format {ext!r} arrives in phase 2")
    try:
        return FORMAT_BY_EXT[ext]
    except KeyError:
        raise ValueError(f"unknown export format for {str(path)!r}; known: {sorted(FORMAT_BY_EXT)}") from None


def export_blocks(bg: BlockGrid, path: str | Path, fmt: str | None = None, **opts: Any) -> Path:
    """Write `bg` to `path`; the format comes from the extension unless `fmt` is given.
    Options: gzipped (bool), mc_version, author, description, name, region_max (litematic),
    version (schem 2|3), variant (json indexed|uncompressed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = format_for(path, fmt)
    gz = bool(opts.pop("gzipped", True))
    if kind == "litematic":
        allowed = {"name", "author", "description", "mc_version", "region_max", "time_ms"}
        export_litematic(bg, path, gzipped=gz, **{k: v for k, v in opts.items() if k in allowed})
    elif kind == "schem":
        allowed = {"mc_version", "version", "offset"}
        export_schem(bg, path, gzipped=gz, **{k: v for k, v in opts.items() if k in allowed})
    elif kind in ("indexed_json", "uncompressed_json", "json"):
        variant = opts.get("variant", "uncompressed" if kind == "uncompressed_json" else "indexed")
        export_json(bg, path, variant=variant)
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
    if ext == ".json":
        return load_json(path)
    if ext == ".npz":
        return BlockGrid.load_npz(path)
    raise ValueError(f"cannot load blocks from {str(path)!r}")


__all__ = [
    "export_blocks",
    "export_json",
    "export_litematic",
    "export_schem",
    "format_for",
    "load_blocks",
    "load_json",
    "load_litematic",
    "load_schem",
]
