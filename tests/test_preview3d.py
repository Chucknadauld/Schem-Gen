"""Minecraft-accurate preview faces: culling, smooth-lighting AO, transparency, pillar axes."""

from __future__ import annotations

import base64

import numpy as np

from schemgen.atlas import FACE_NAMES
from schemgen.blockgrid import BlockGrid
from schemgen.exporters.blockstate import parse_block_state
from schemgen.preview3d import face_payload


def _grid(cells: dict[tuple[int, int, int], str], dims=(3, 3, 3)) -> BlockGrid:
    names = ["minecraft:air"] + sorted(set(cells.values()))
    blocks = np.zeros(dims, dtype=np.int32)
    for (x, y, z), n in cells.items():
        blocks[x, y, z] = names.index(n)
    return BlockGrid(blocks, names, np.zeros(3, np.int32))


def _decode(d: dict) -> dict[str, np.ndarray]:
    raw = {k: np.frombuffer(base64.b64decode(d[k]), dtype=np.uint8) for k in ("dir", "ao", "rot", "trans")}
    raw["pos"] = np.frombuffer(base64.b64decode(d["pos"]), dtype="<u2").reshape(-1, 3)
    raw["tile"] = np.frombuffer(base64.b64decode(d["tile"]), dtype=np.uint8).reshape(-1, 2)
    return raw


def _face(f: dict[str, np.ndarray], pos: tuple[int, int, int], face: str) -> int | None:
    hit = np.flatnonzero((f["pos"] == pos).all(axis=1) & (f["dir"] == FACE_NAMES.index(face)))
    return int(hit[0]) if len(hit) else None


def test_single_block_six_unshaded_faces(atlas):
    d = face_payload(_grid({(1, 1, 1): "minecraft:stone"}), atlas)
    f = _decode(d)
    assert d["count"] == 6 and sorted(f["dir"].tolist()) == list(range(6))
    assert (f["ao"] == 0).all() and (f["trans"] == 0).all()
    stone = atlas.texture_tile("minecraft:block/stone")
    assert all(tuple(t) == stone for t in f["tile"])


def test_hidden_faces_are_culled(atlas):
    d = face_payload(_grid({(1, 0, 1): "minecraft:stone", (1, 1, 1): "minecraft:stone"}), atlas)
    f = _decode(d)
    assert d["count"] == 10
    assert _face(f, (1, 0, 1), "up") is None and _face(f, (1, 1, 1), "down") is None
    assert (np.diff(f["pos"][:, 1].astype(int)) >= 0).all()  # sorted by y for the layer slider


def test_smooth_lighting_ao_counts(atlas):
    # floor of two blocks along x, a wall block on top of the +x one: the -x block's top face is
    # darkened on its +x edge only (vanilla: 0.2 per occluder, corner counted when both edges are)
    g = _grid({(0, 0, 1): "minecraft:stone", (1, 0, 1): "minecraft:stone", (1, 1, 1): "minecraft:stone"})
    f = _decode(face_payload(g, atlas))
    i = _face(f, (0, 0, 1), "up")
    assert i is not None
    counts = [(int(f["ao"][i]) >> (2 * c)) & 3 for c in range(4)]  # TL, TR, BR, BL; up: u=+x, v=+z
    assert counts[0] == 0 and counts[3] == 0  # x=0 edge: nothing above
    assert counts[1] == 1 and counts[2] == 1  # x=1 edge: the wall block is an edge neighbour


def test_glass_culling_and_translucent_pass(atlas):
    two_glass = face_payload(_grid({(0, 1, 1): "minecraft:glass", (1, 1, 1): "minecraft:glass"}), atlas)
    assert two_glass["count"] == 10  # glass hides glass, like the game
    mixed = _decode(face_payload(_grid({(0, 1, 1): "minecraft:glass", (1, 1, 1): "minecraft:stone"}), atlas))
    assert _face(mixed, (1, 1, 1), "west") is not None  # stone shows through the glass
    assert _face(mixed, (0, 1, 1), "east") is None  # glass face against opaque stone is hidden
    assert (mixed["trans"] == 0).all()  # clear glass is a cut-out, not blended
    stained = _decode(face_payload(_grid({(1, 1, 1): "minecraft:red_stained_glass"}), atlas))
    assert (stained["trans"] == 1).all()


def test_pillar_axes_follow_vanilla_blockstates(atlas):
    end = atlas.texture_tile("minecraft:block/oak_log_top")
    side = atlas.texture_tile("minecraft:block/oak_log")
    # the atlas's *_horizontal entry is exported as axis=z: ends on north/south
    assert parse_block_state("minecraft:oak_log_horizontal") == ("minecraft:oak_log", {"axis": "z"})
    for name, ends in (
        ("minecraft:oak_log_horizontal", ("north", "south")),
        ("minecraft:oak_log[axis=z]", ("north", "south")),
        ("minecraft:oak_log[axis=x]", ("east", "west")),
        ("minecraft:oak_log", ("up", "down")),
    ):
        f = _decode(face_payload(_grid({(1, 1, 1): name}), atlas))
        for face in FACE_NAMES:
            i = _face(f, (1, 1, 1), face)
            assert i is not None
            assert tuple(f["tile"][i]) == (end if face in ends else side), (name, face)
    x = _decode(face_payload(_grid({(1, 1, 1): "minecraft:oak_log[axis=x]"}), atlas))
    up = _face(x, (1, 1, 1), "up")
    assert up is not None and x["rot"][up] == 1  # grain runs along x on the top face
