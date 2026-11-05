from __future__ import annotations

import gzip

import litemapy
import nbtlib
import numpy as np
import pytest

from voxelforge.blockgrid import BlockGrid
from voxelforge.exporters import export_blocks, load_blocks
from voxelforge.exporters.blockstate import block_state_string, parse_block_state
from voxelforge.exporters.litematic import bits_per_entry, pack_bits, unpack_bits, yzx_flat
from voxelforge.exporters.schem import varint_decode, varint_encode

PALETTE = [
    "minecraft:air",
    "minecraft:stone",
    "minecraft:red_wool",
    "minecraft:oak_log_horizontal",
    "minecraft:glass",
    "minecraft:sand",
]


@pytest.fixture
def grid() -> BlockGrid:
    rng = np.random.default_rng(1)
    blocks = rng.integers(0, 6, size=(7, 5, 9), dtype=np.int32)
    return BlockGrid(blocks, list(PALETTE), np.array([3, -2, 5], np.int32))


def canonical(bg: BlockGrid) -> np.ndarray:
    names = np.asarray([block_state_string(n) for n in bg.palette], dtype=object)
    return names[bg.blocks]


def test_block_state_parsing():
    assert parse_block_state("minecraft:oak_log_horizontal") == ("minecraft:oak_log", {"axis": "x"})
    assert parse_block_state("stone") == ("minecraft:stone", {})
    assert parse_block_state("minecraft:frosted_ice_2") == ("minecraft:frosted_ice", {"age": "2"})
    assert parse_block_state("minecraft:suspicious_sand_1") == ("minecraft:suspicious_sand", {"dusted": "1"})
    assert (
        block_state_string("minecraft:smooth_stone_slab_double") == "minecraft:smooth_stone_slab[type=double]"
    )
    assert parse_block_state("minecraft:oak_log[axis=z]") == ("minecraft:oak_log", {"axis": "z"})


def test_bits_and_packing():
    assert [bits_per_entry(n) for n in (1, 2, 4, 5, 16, 17, 256, 257)] == [2, 2, 2, 3, 4, 5, 8, 9]
    rng = np.random.default_rng(0)
    for bits in (2, 3, 7, 9, 13):
        v = rng.integers(0, 2**bits, size=777, dtype=np.uint32)
        packed = pack_bits(v, bits)
        assert len(packed) == -(-777 * bits // 64)
        np.testing.assert_array_equal(unpack_bits(packed, bits, 777), v)
    # LSB-first, contiguous: value 3 in 2 bits at entry 1 lands in bits 2..3 of long 0
    assert int(pack_bits(np.array([0, 3]), 2)[0]) == 0b1100


def test_yzx_order():
    blocks = np.zeros((4, 2, 5), dtype=np.int32)
    blocks[2, 1, 3] = 7
    flat = yzx_flat(blocks)
    assert flat[1 * (5 * 4) + 3 * 4 + 2] == 7
    assert np.count_nonzero(flat) == 1


def test_varint():
    v = np.array([0, 1, 127, 128, 255, 300, 16383, 16384, 70000], dtype=np.uint32)
    enc = varint_encode(v)
    assert enc[:3].tolist() == [0, 1, 127] and enc[3:5].tolist() == [0x80, 0x01]
    np.testing.assert_array_equal(varint_decode(enc), v)


@pytest.mark.parametrize("ext", [".litematic", ".schem", ".json", ".npz"])
def test_roundtrip_own_loaders(tmp_path, grid, ext):
    p = export_blocks(grid, tmp_path / f"rt{ext}")
    back = load_blocks(p)
    assert back.blocks.shape == grid.blocks.shape
    np.testing.assert_array_equal(canonical(back), canonical(grid))
    if ext in (".json", ".npz"):
        np.testing.assert_array_equal(back.origin, grid.origin)


def test_uncompressed_json_and_schem_v3(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "u.json", variant="uncompressed")
    np.testing.assert_array_equal(canonical(load_blocks(p)), canonical(grid))
    p3 = export_blocks(grid, tmp_path / "v3.schem", version=3)
    back = load_blocks(p3)
    np.testing.assert_array_equal(canonical(back), canonical(grid))
    root = nbtlib.load(p3)
    assert int(root["Schematic"]["Version"]) == 3


def test_litematic_opens_in_litemapy(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "lm.litematic", name="test", author="me", mc_version="1.20.1")
    schem = litemapy.Schematic.load(str(p))
    assert (schem.width, schem.height, schem.length) == (7, 5, 9)
    assert schem.name == "test" and schem.author == "me"
    region = next(iter(schem.regions.values()))
    ids = {b.id for b in region.palette}
    assert ids == {
        "minecraft:air",
        "minecraft:stone",
        "minecraft:red_wool",
        "minecraft:oak_log",
        "minecraft:glass",
        "minecraft:sand",
    }
    for x, y, z in [(0, 0, 0), (6, 4, 8), (3, 2, 4), (1, 1, 7)]:
        expected, props = parse_block_state(grid.palette[grid.blocks[x, y, z]])
        assert region[x, y, z].id == expected
        if props:
            assert region[x, y, z]["axis"] == "x"
    root = nbtlib.load(p)
    assert int(root["MinecraftDataVersion"]) == 3465
    assert int(root["Version"]) == 6
    assert int(root["Metadata"]["TotalBlocks"]) == grid.count


def test_schem_structure(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "s.schem", mc_version="1.21")
    root = nbtlib.load(p)
    assert root.root_name == "Schematic"
    assert int(root["Version"]) == 2 and int(root["DataVersion"]) == 3953
    assert (int(root["Width"]), int(root["Height"]), int(root["Length"])) == (7, 5, 9)
    assert int(root["PaletteMax"]) == len(root["Palette"]) == 6
    assert int(root["Palette"]["minecraft:air"]) == 0
    assert len(root["BlockData"]) == grid.volume  # all ids < 128 → one byte each


def test_gzip_flag(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "plain.litematic", gzipped=False)
    raw = p.read_bytes()
    assert raw[:2] != b"\x1f\x8b"
    np.testing.assert_array_equal(canonical(load_blocks(p)), canonical(grid))
    gz = export_blocks(grid, tmp_path / "gz.litematic")
    assert gz.read_bytes()[:2] == b"\x1f\x8b"
    gzip.decompress(gz.read_bytes())


def test_region_split(tmp_path, grid):
    p = export_blocks(grid, tmp_path / "split.litematic", region_max=4)
    root = nbtlib.load(p)
    assert int(root["Metadata"]["RegionCount"]) > 1
    back = load_blocks(p)
    np.testing.assert_array_equal(canonical(back), canonical(grid))
    schem = litemapy.Schematic.load(str(p))
    assert (schem.width, schem.height, schem.length) == (7, 5, 9)


def test_phase2_formats_and_unknown(tmp_path, grid):
    with pytest.raises(NotImplementedError):
        export_blocks(grid, tmp_path / "x.schematic")
    with pytest.raises(ValueError):
        export_blocks(grid, tmp_path / "x.xyz")


def test_blockgrid_helpers(grid):
    counts = dict(grid.counts())
    assert sum(counts.values()) == grid.count
    assert "minecraft:air" not in counts
    c = grid.compact()
    assert c.palette[0] == "minecraft:air" and set(c.palette) == set(grid.palette)
    assert c == grid
