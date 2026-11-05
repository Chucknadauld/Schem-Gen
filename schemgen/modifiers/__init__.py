"""Modifier stacks (SPEC §4 voxel modifiers, §6 block modifiers).

A modifier entry is a single-key dict `{name: params}` (params may be a dict or a scalar),
a bare string `"name"`, or the CLI form `name:key=val,key=val` (see `parse_modifier_string`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..blockgrid import BlockGrid
from ..voxelgrid import VoxelGrid

Modifier = dict[str, Any] | str


@dataclass
class ModifierContext:
    seed: int = 0
    base_dir: Path = field(default_factory=Path.cwd)
    atlas: Any = None
    palette: Any = None
    log: list[str] = field(default_factory=list)

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + salt)


VoxelModifierFn = Callable[[VoxelGrid, dict[str, Any], ModifierContext], VoxelGrid]
BlockModifierFn = Callable[[BlockGrid, dict[str, Any], ModifierContext], BlockGrid]

PHASE2_VOXEL: list[str] = []
PHASE2_BLOCK: list[str] = []


def _coerce(v: str) -> Any:
    low = v.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def parse_modifier_string(text: str) -> dict[str, Any]:
    """`dither:mode=ordered,magnitude=32` → {'dither': {'mode': 'ordered', 'magnitude': 32}};
    `quantise:5` → {'quantise': 5}; `hollow_fill` → {'hollow_fill': {}};
    `translate:offset=1,2,3` → {'translate': {'offset': [1, 2, 3]}} (comma values without
    `=` extend the previous key)."""
    name, sep, rest = text.partition(":")
    name = name.strip()
    if not sep or not rest.strip():
        return {name: {}}
    if "=" not in rest:
        return {name: _coerce(rest.strip())}
    params: dict[str, Any] = {}
    last: str | None = None
    for token in rest.split(","):
        if "=" in token:
            k, _, v = token.partition("=")
            last = k.strip()
            params[last] = _coerce(v.strip())
        elif last is not None:
            prev = params[last]
            params[last] = (prev if isinstance(prev, list) else [prev]) + [_coerce(token.strip())]
    return {name: params}


def _parse_modifier_string_legacy(rest: str, name: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for kv in rest.split(","):
        k, _, v = kv.partition("=")
        params[k.strip()] = _coerce(v.strip())
    return {name: params}


def normalise_modifier(mod: Modifier) -> tuple[str, dict[str, Any]]:
    if isinstance(mod, str):
        return normalise_modifier(parse_modifier_string(mod))
    if "name" in mod and len(mod) > 1:  # {name: dither, mode: ordered}
        d = dict(mod)
        return str(d.pop("name")), d
    if len(mod) != 1:
        raise ValueError(f"A modifier must have exactly one key, got {mod!r}")
    ((name, params),) = mod.items()
    if params is None or params is True:
        params = {}
    return name, params if isinstance(params, dict) else {"value": params}


def voxel_registry() -> dict[str, VoxelModifierFn]:
    from .voxel import adjust, colour_ops, dither, geometry_ops, hollow_fill, quantise

    return {
        "quantise": quantise.apply,
        "quantize": quantise.apply,
        "dither": dither.apply,
        "hollow_fill": hollow_fill.apply,
        "adjust": adjust.apply,
        "auto_levels": adjust.auto_levels,
        "noise": colour_ops.noise,
        "palette_snap": colour_ops.palette_snap,
        "kmeans": colour_ops.kmeans,
        "median_cut": colour_ops.median_cut,
        "remap": colour_ops.remap,
        "downsample": geometry_ops.downsample,
        "crop": geometry_ops.crop,
        "translate": geometry_ops.translate,
        "mirror": geometry_ops.mirror,
        "rotate90": geometry_ops.rotate90,
        "script": geometry_ops.script,
    }


def block_registry() -> dict[str, BlockModifierFn]:
    from .block import ops

    return {
        "replace": ops.replace,
        "restrict": ops.restrict,
        "merge_rare": ops.merge_rare,
        "strip_unsupported": ops.strip_unsupported,
        "script": ops.script,
    }


def apply_voxel_modifiers(
    grid: VoxelGrid, mods: list[Modifier] | None, ctx: ModifierContext | None = None
) -> VoxelGrid:
    ctx = ctx or ModifierContext()
    reg = voxel_registry()
    for mod in mods or []:
        name, params = normalise_modifier(mod)
        fn = reg.get(name)
        if fn is None:
            if name in PHASE2_VOXEL:
                raise NotImplementedError(f"voxel modifier {name!r} arrives in phase 2")
            raise ValueError(f"Unknown voxel modifier {name!r}; available: {sorted(reg)}")
        before = grid.count
        grid = fn(grid, params, ctx)
        ctx.log.append(f"voxel modifier {name}: {before:,} -> {grid.count:,} voxels")
    return grid


def apply_block_modifiers(
    grid: BlockGrid, mods: list[Modifier] | None, ctx: ModifierContext | None = None
) -> BlockGrid:
    ctx = ctx or ModifierContext()
    reg = block_registry()
    for mod in mods or []:
        name, params = normalise_modifier(mod)
        fn = reg.get(name)
        if fn is None:
            if name in PHASE2_BLOCK:
                raise NotImplementedError(f"block modifier {name!r} arrives in phase 2")
            raise ValueError(f"Unknown block modifier {name!r}; available: {sorted(reg)}")
        grid = fn(grid, params, ctx)
        ctx.log.append(f"block modifier {name} applied")
    return grid


__all__ = [
    "Modifier",
    "ModifierContext",
    "apply_block_modifiers",
    "apply_voxel_modifiers",
    "normalise_modifier",
    "parse_modifier_string",
]
