"""Block names ↔ block states.

Palette entries are usually plain ids (`minecraft:stone`). Two other spellings are accepted:
`minecraft:oak_log[axis=x]` (WorldEdit/Sponge syntax) and v1's atlas pseudo-names for
oriented or staged full cubes (`minecraft:oak_log_horizontal`, `minecraft:frosted_ice_2`,
`minecraft:suspicious_sand_1`, `minecraft:smooth_stone_slab_double`), which map to real
block states so the exported files always contain valid ids.
"""

from __future__ import annotations

import re

_STATE_RE = re.compile(r"^(?P<name>[a-z0-9_.:/-]+)(?:\[(?P<props>[^\]]*)\])?$")


def parse_block_state(name: str) -> tuple[str, dict[str, str]]:
    """`minecraft:oak_log[axis=x]` → ('minecraft:oak_log', {'axis': 'x'}), with v1 pseudo-names resolved."""
    m = _STATE_RE.match(name.strip())
    if not m:
        raise ValueError(f"invalid block state {name!r}")
    base = m.group("name")
    props: dict[str, str] = {}
    if m.group("props"):
        for kv in m.group("props").split(","):
            k, _, v = kv.partition("=")
            props[k.strip()] = v.strip()
    if ":" not in base:
        base = "minecraft:" + base
    if not props:
        base, props = _resolve_pseudo(base)
    return base, props


def _resolve_pseudo(base: str) -> tuple[str, dict[str, str]]:
    if base.endswith("_horizontal"):
        # the atlas's `*_horizontal` faces are the unrotated cube_column_horizontal model turned
        # x=90: ends on north/south. In the vanilla blockstates that is `axis=z`
        # (`axis=x` adds y=90 and puts the ends on east/west).
        return base[: -len("_horizontal")], {"axis": "z"}
    if base == "minecraft:smooth_stone_slab_double":
        return "minecraft:smooth_stone_slab", {"type": "double"}
    m = re.match(r"^(minecraft:frosted_ice)_(\d)$", base)
    if m:
        return m.group(1), {"age": m.group(2)}
    m = re.match(r"^(minecraft:suspicious_(?:sand|gravel))_(\d)$", base)
    if m:
        return m.group(1), {"dusted": m.group(2)}
    return base, {}


def block_state_string(name: str) -> str:
    """Canonical `id[k=v,...]` string for `.schem` palettes."""
    base, props = parse_block_state(name)
    if not props:
        return base
    return base + "[" + ",".join(f"{k}={v}" for k, v in sorted(props.items())) + "]"
