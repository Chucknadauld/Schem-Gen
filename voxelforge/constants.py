"""Block-name sets and version tables (ported from v1 `constants.ts`)."""

from __future__ import annotations

_DYES = [
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
]  # fmt: skip

FALLABLE_BLOCKS: frozenset[str] = frozenset(
    ["minecraft:anvil", "minecraft:dragon_egg", "minecraft:gravel", "minecraft:pointed_dripstone",
     "minecraft:red_sand", "minecraft:sand", "minecraft:scaffolding"]
    + [f"minecraft:{d}_concrete_powder" for d in _DYES]
)  # fmt: skip

_LEAVES = [
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
    "azalea", "flowering_azalea", "cherry",
]  # fmt: skip

TRANSPARENT_BLOCKS: frozenset[str] = frozenset(
    [
        "minecraft:frosted_ice",
        "minecraft:glass",
        "minecraft:ice",
        "minecraft:slime_block",
        "minecraft:honey_block",
    ]
    + [f"minecraft:{t}_leaves" for t in _LEAVES]
    + [f"minecraft:{d}_stained_glass" for d in _DYES]
)

GRASS_LIKE_BLOCKS: frozenset[str] = frozenset(
    ["minecraft:grass_block", "minecraft:grass_path", "minecraft:dirt_path", "minecraft:podzol",
     "minecraft:crimson_nylium", "minecraft:warped_nylium", "minecraft:mycelium", "minecraft:farmland"]
)  # fmt: skip

EMISSIVE_BLOCKS: frozenset[str] = frozenset(
    [
        "minecraft:respawn_anchor", "minecraft:magma_block", "minecraft:sculk_catalyst",
        "minecraft:crying_obsidian", "minecraft:shroomlight", "minecraft:sea_lantern",
        "minecraft:jack_o_lantern", "minecraft:glowstone", "minecraft:pearlescent_froglight",
        "minecraft:verdant_froglight", "minecraft:ochre_froglight",
    ]
)  # fmt: skip

# Minecraft "DataVersion" per release. v1 hardcoded 3105 (1.19).
DATA_VERSIONS: dict[str, int] = {
    "1.19": 3105,
    "1.19.2": 3120,
    "1.19.3": 3218,
    "1.19.4": 3337,
    "1.20": 3463,
    "1.20.1": 3465,
    "1.20.2": 3578,
    "1.20.3": 3698,
    "1.20.4": 3700,
    "1.20.5": 3837,
    "1.20.6": 3839,
    "1.21": 3953,
    "1.21.1": 3955,
    "1.21.2": 4080,
    "1.21.3": 4082,
    "1.21.4": 4189,
    "1.21.5": 4325,
}
DEFAULT_MC_VERSION = "1.20.1"

MULTISAMPLE_COUNT = 16
ALPHA_BIAS = 1.0  # weight of the alpha term in v1's RGBAUtil.squaredDistance

SHULKER_BLOCKS = 27 * 64
STACK_BLOCKS = 64


def data_version(version: str | int) -> int:
    """Resolve a Minecraft version string (or a raw data version int) to a DataVersion."""
    if isinstance(version, int):
        return version
    if version.isdigit():
        return int(version)
    try:
        return DATA_VERSIONS[version]
    except KeyError:
        known = ", ".join(DATA_VERSIONS)
        raise ValueError(f"Unknown Minecraft version {version!r}; known: {known}") from None


def namespace_block(name: str) -> str:
    """`stone` -> `minecraft:stone`; already-namespaced names are returned unchanged."""
    return name if ":" in name else f"minecraft:{name}"
