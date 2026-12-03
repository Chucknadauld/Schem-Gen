"""Palettes / block templates.

A palette file is JSON:
    {"version": 1, "name": "obsidian-and-greys",
     "include": ["minecraft:obsidian", "minecraft:*_concrete"],
     "exclude": ["minecraft:*_glazed_terracotta"],
     "inherit": "schematic-friendly",
     "stock": {"minecraft:obsidian": 5000}}

`stock` (optional) is how many of each item you own; a build never uses more than that
(see `stock.py`). Blocks without an entry are unlimited. `"stock_from": "stash"` borrows another
palette's stock (the studio uses it for hand-picked blocks, so fresh counts are always used).

Globs are expanded against the atlas's block list (in atlas order). Presets live in
`schemgen/palettes/*.json`; v1's `all`, `colourful`, `greyscale` and `schematic-friendly`
are ported verbatim.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from .atlas import Atlas
from .constants import namespace_block

GLOB_CHARS = set("*?[")


@dataclass
class Palette:
    name: str
    blocks: list[str]  # ordered, unique, namespaced
    warnings: list[str] = field(default_factory=list)
    bias: dict[str, float] = field(default_factory=dict)  # block → error offset, negative favours the block
    stock: dict[str, int] = field(default_factory=dict)  # item → how many you own (absent = unlimited)
    description: str = ""

    def __len__(self) -> int:
        return len(self.blocks)

    def __contains__(self, name: str) -> bool:
        return namespace_block(name) in self.blocks

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"version": 1, "name": self.name}
        if self.description:
            d["description"] = self.description
        d["include"] = list(self.blocks)
        if self.bias:
            d["bias"] = {k: float(v) for k, v in self.bias.items()}
        if self.stock:
            d["stock"] = {k: int(v) for k, v in self.stock.items()}
        return d

    def save(self, directory: str | Path) -> Path:
        p = Path(directory).expanduser() / f"{self.name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=1) + "\n")
        return p


def presets_dir() -> Path:
    return Path(str(resources.files("schemgen").joinpath("palettes")))


def list_presets() -> list[str]:
    return sorted(p.stem for p in presets_dir().glob("*.json"))


def _load_definition(spec: str | Path, search_dirs: list[Path]) -> dict[str, Any]:
    """Resolve a preset name or a path to a palette JSON definition."""
    s = str(spec)
    candidates: list[Path] = []
    p = Path(s)
    if p.suffix == ".json":
        candidates.append(p)
        candidates.extend(d / p for d in search_dirs)
    candidates.append(presets_dir() / f"{s}.json")
    candidates.extend(d / f"{s}.json" for d in search_dirs)
    for c in candidates:
        if c.exists():
            data = json.loads(c.read_text())
            if isinstance(data, list):  # bare list of names is accepted too
                data = {"name": c.stem, "include": data}
            data.setdefault("name", c.stem)
            return dict(data)
    import difflib

    yours = sorted(
        {f.stem for d in search_dirs if d.is_dir() for f in d.glob("*.json")} - set(list_presets())
    )
    known = list_presets() + yours
    close = difflib.get_close_matches(Path(s).stem, known, n=3, cutoff=0.5)
    hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
    mine = f"; yours: {', '.join(yours)}" if yours else ""
    raise FileNotFoundError(f"palette {s!r} not found.{hint} Built in: {', '.join(list_presets())}{mine}")


def expand_patterns(patterns: list[str], universe: list[str], warnings: list[str]) -> list[str]:
    """Expand globs against `universe`; plain names are namespaced (`stone` → `minecraft:stone`)."""
    out: list[str] = []
    for pat in patterns:
        pat = str(pat).strip()
        if not pat:
            continue
        if GLOB_CHARS & set(pat):
            if ":" not in pat:
                pat = "minecraft:" + pat
            matches = [n for n in universe if fnmatch.fnmatchcase(n, pat)]
            if not matches:
                warnings.append(f"palette pattern {pat!r} matched no atlas block")
            out.extend(matches)
        else:
            if ":" not in pat:
                warnings.append(f"palette block {pat!r} is not namespaced; using {namespace_block(pat)!r}")
            out.append(namespace_block(pat))
    return out


def _dedupe(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _remove(names: list[str], patterns: list[str], universe: list[str], warnings: list[str]) -> list[str]:
    if not patterns:
        return names
    drop = set(expand_patterns(patterns, universe, warnings))
    for pat in patterns:
        if GLOB_CHARS & set(pat):
            p = pat if ":" in pat else "minecraft:" + pat
            drop.update(n for n in names if fnmatch.fnmatchcase(n, p))
    return [n for n in names if n not in drop]


def _resolve_definition(
    definition: dict[str, Any],
    universe: list[str],
    search_dirs: list[Path],
    warnings: list[str],
    depth: int = 0,
) -> list[str]:
    if depth > 16:
        raise ValueError("palette 'inherit' chain too deep (cycle?)")
    names: list[str] = []
    inherit = definition.get("inherit")
    if inherit:
        parents = inherit if isinstance(inherit, list) else [inherit]
        for parent in parents:
            parent_def = _load_definition(parent, search_dirs)
            names.extend(_resolve_definition(parent_def, universe, search_dirs, warnings, depth + 1))
    patterns = list(definition.get("include", definition.get("blocks", [])))
    names.extend(expand_patterns(patterns, universe, warnings))
    names = _dedupe(names)
    return _remove(names, list(definition.get("exclude", [])), universe, warnings)


def resolve_palette(
    spec: str | Path | list[str] | dict[str, Any] | Palette,
    atlas: Atlas,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    search_dirs: list[Path] | None = None,
) -> Palette:
    """Build the final allow-list for `atlas`. Blocks missing from the atlas are dropped with a
    warning (v1: "N palette block(s) are missing atlas textures")."""
    search_dirs = search_dirs or [Path.cwd()]
    warnings: list[str] = []
    universe = atlas.names
    if isinstance(spec, Palette):
        definition: dict[str, Any] = {
            "name": spec.name,
            "include": spec.blocks,
            "bias": spec.bias,
            "stock": spec.stock,
        }
    elif isinstance(spec, dict):
        definition = dict(spec)
        definition.setdefault("name", "inline")
    elif isinstance(spec, list):
        definition = {"name": "inline", "include": spec}
    else:
        definition = _load_definition(spec, search_dirs)
    names = _resolve_definition(definition, universe, search_dirs, warnings)
    if include:
        names = _dedupe(names + expand_patterns(list(include), universe, warnings))
    if exclude:
        names = _remove(names, list(exclude), universe, warnings)
    missing = [n for n in names if not atlas.has(n)]
    if missing:
        shown = ", ".join(missing[:8]) + (" …" if len(missing) > 8 else "")
        warnings.append(f"{len(missing)} palette block(s) are missing atlas textures; dropped: {shown}")
        names = [n for n in names if atlas.has(n)]
    pname = str(definition.get("name", "palette"))
    if not names:
        raise ValueError(f"palette {pname!r} is empty after resolving against atlas {atlas.name!r}")
    bias = {namespace_block(str(k)): float(v) for k, v in (definition.get("bias") or {}).items()}
    stock_src: dict[str, Any] = {}
    if definition.get("stock_from"):
        stock_src.update(_load_definition(definition["stock_from"], search_dirs).get("stock") or {})
    stock_src.update(definition.get("stock") or {})
    stock = {namespace_block(str(k)): int(v) for k, v in stock_src.items()}
    return Palette(pname, names, warnings, {k: v for k, v in bias.items() if k in names}, stock)


def palette_from_counts(report: dict[str, Any] | str | Path, name: str = "from-counts") -> Palette:
    """Build a palette from a `report.json` (`--palette-from-counts`)."""
    data: dict[str, Any] = report if isinstance(report, dict) else json.loads(Path(report).read_text())
    counts = data.get("blocks") or data.get("counts") or {}
    if isinstance(counts, list):
        names = [str(item["name"]) for item in counts]
    else:
        names = [str(k) for k in counts]
    return Palette(name, [namespace_block(n) for n in names if n != "minecraft:air"])
