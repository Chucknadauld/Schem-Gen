from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest

from schemgen.app import App, bind, make_server
from schemgen.assign import AssignSettings, BlockMatcher, assign_blocks
from schemgen.cli import main
from schemgen.config import Config
from schemgen.modifiers import apply_voxel_modifiers
from schemgen.modifiers.voxel.adjust import adjust_colours
from schemgen.palette import Palette, resolve_palette
from schemgen.studio import DEFAULT_SETTINGS, StudioSession, list_projects, settings_to_config
from schemgen.userconfig import load_layered, merge, palette_search_dirs
from tests.conftest import CUBE_TRIS, CUBE_VERTS, grid_from, write_obj


# -- adjust / auto_levels ----------------------------------------------------------------------------
def test_adjust_maths():
    c = np.array([[0.5, 0.5, 0.5], [0.2, 0.4, 0.6]])
    np.testing.assert_allclose(adjust_colours(c, brightness=0.1)[0], [0.6, 0.6, 0.6])
    np.testing.assert_allclose(adjust_colours(c, contrast=2.0)[1], [0.0, 0.3, 0.7], atol=1e-6)
    grey = adjust_colours(c, saturation=0.0)[1]
    assert grey[0] == pytest.approx(grey[1]) == pytest.approx(grey[2])
    np.testing.assert_allclose(adjust_colours(np.array([[0.25, 0.25, 0.25]]), gamma=2.0)[0], [0.5, 0.5, 0.5])
    assert adjust_colours(np.array([[1.5, -1, 0.5]])).max() <= 1.0
    g = grid_from(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0.2, 0.2, 0.2, 1], [0.5, 0.5, 0.5, 1], [0.8, 0.8, 0.8, 1]]
    )
    out = apply_voxel_modifiers(g, ["adjust:brightness=0.1,saturation=1.5"])
    np.testing.assert_allclose(out.colours[1, :3], [0.6, 0.6, 0.6], atol=1e-6)
    levels = apply_voxel_modifiers(g, [{"auto_levels": {"low": 0, "high": 100}}])
    assert levels.colours[0, 0] == pytest.approx(0.0) and levels.colours[2, 0] == pytest.approx(1.0)


def _skin_model(n: int = 2000, seed: int = 0) -> np.ndarray:
    """A bright-skinned figure with no real white in it: mostly skin, some black hair."""
    rng = np.random.default_rng(seed)
    skin = np.array([0.80, 0.62, 0.50]) * rng.uniform(0.85, 1.05, (n, 1))
    hair = np.full((n // 4, 3), 0.04) + rng.uniform(0, 0.02, (n // 4, 3))
    return np.clip(np.vstack([skin, hair]), 0, 1)


def test_auto_tone_never_washes_skin_out():
    rgb = _skin_model()
    g = grid_from([[i, 0, 0] for i in range(len(rgb))], np.c_[rgb, np.ones(len(rgb))])
    old = apply_voxel_modifiers(g, [{"auto_levels": {}}]).colours[:, :3]
    new = apply_voxel_modifiers(g, [{"auto_tone": {}}]).colours[:, :3]
    skin = slice(0, 2000)
    # the old stretch pushes a lot of skin into a channel at full brightness; auto tone keeps it in range
    assert (old[skin] >= 0.999).any(axis=1).mean() > 0.3
    assert (new[skin] >= 0.999).any(axis=1).mean() < 0.02
    # same hue: the channel ratios of skin are unchanged
    np.testing.assert_allclose((new[skin] / new[skin].sum(1, keepdims=True)).mean(0),
                               (rgb[skin] / rgb[skin].sum(1, keepdims=True)).mean(0), atol=0.01)  # fmt: skip
    # the black hair stays black (not crushed further, not lifted to grey)
    assert new[2000:].max() < 0.08


def test_auto_tone_brightens_a_dull_model_and_says_so():
    from schemgen.modifiers import ModifierContext

    rng = np.random.default_rng(1)
    rgb = np.array([0.45, 0.33, 0.28]) * rng.uniform(0.5, 1.2, (3000, 1))  # dim, flat
    g = grid_from([[i, 0, 0] for i in range(len(rgb))], np.c_[rgb, np.ones(len(rgb))])
    ctx = ModifierContext()
    out = apply_voxel_modifiers(g, [{"auto_tone": {}}], ctx).colours[:, :3]
    luma = lambda c: c @ np.array([0.2126, 0.7152, 0.0722])  # noqa: E731
    assert np.median(luma(out)) > np.median(luma(rgb)) + 0.03
    assert np.ptp(np.percentile(luma(out), [5, 95])) > 1.3 * np.ptp(np.percentile(luma(rgb), [5, 95]))
    assert ctx.info["auto_tone"].startswith("Auto tone brightened")
    half = apply_voxel_modifiers(g, [{"auto_tone": {"strength": 0.5}}]).colours[:, :3]
    assert np.median(luma(rgb)) < np.median(luma(half)) < np.median(luma(out))


def test_auto_tone_leaves_a_full_range_model_alone():
    from schemgen.modifiers import ModifierContext

    v = np.linspace(0.0, 1.0, 1001)
    g = grid_from([[i, 0, 0] for i in range(len(v))], np.c_[v, v, v, np.ones(len(v))])
    ctx = ModifierContext()
    out = apply_voxel_modifiers(g, [{"auto_tone": {}}], ctx)
    np.testing.assert_allclose(out.colours[:, 0], v, atol=0.03)
    assert "left this model alone" in ctx.info["auto_tone"]


def test_surface_normal_points_out_of_a_hollow_shell():
    from schemgen.modifiers.voxel.light import surface_normal

    z, y, x = np.mgrid[:60, :60, :60]
    d = np.sqrt((x - 30) ** 2 + (y - 30) ** 2 + (z - 30) ** 2)
    occ = ((d < 22) & (d >= 21)).transpose(2, 1, 0)  # one block thick, indexed [x, y, z]
    np.testing.assert_allclose(surface_normal(occ, np.array([30, 30, 51])), [0, 0, 1], atol=0.05)
    np.testing.assert_allclose(surface_normal(occ, np.array([30, 51, 30])), [0, 1, 0], atol=0.05)
    np.testing.assert_allclose(surface_normal(occ, np.array([9, 30, 30])), [-1, 0, 0], atol=0.05)


# -- bias ------------------------------------------------------------------------------------------------
def test_bias_favours_a_block(atlas):
    pal = resolve_palette(["minecraft:obsidian", "minecraft:crying_obsidian"], atlas)
    idx = atlas.index_of(pal.blocks)
    mid = ((atlas.colours[idx[0]] + atlas.colours[idx[1]]) / 2).astype(np.float32)[None, :]
    plain = BlockMatcher(atlas, idx, 0.0, 1.0).match(mid, [63])[0]
    favoured = BlockMatcher(atlas, idx, 0.0, 1.0, bias={"minecraft:crying_obsidian": -0.5}).match(mid, [63])[
        0
    ]
    assert atlas.names[favoured] == "minecraft:crying_obsidian"
    avoided = BlockMatcher(atlas, idx, 0.0, 1.0, bias={atlas.names[plain]: 0.5}).match(mid, [63])[0]
    assert avoided != plain
    g = grid_from([[0, 0, 0]], mid)
    bg = assign_blocks(g, atlas, pal, AssignSettings(bias={"minecraft:crying_obsidian": -0.5}))
    assert bg.names_at_positions() == ["minecraft:crying_obsidian"]


def test_palette_file_carries_bias(tmp_path, atlas):
    p = Palette(
        "mine", ["minecraft:obsidian", "minecraft:crying_obsidian"], bias={"minecraft:obsidian": -0.1}
    )
    path = p.save(tmp_path)
    data = json.loads(path.read_text())
    assert data["bias"] == {"minecraft:obsidian": -0.1} and data["include"][0] == "minecraft:obsidian"
    loaded = resolve_palette("mine", atlas, search_dirs=[tmp_path])
    assert loaded.bias == {"minecraft:obsidian": -0.1} and len(loaded) == 2


# -- user config ------------------------------------------------------------------------------------------
def test_user_config_layering(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHEMGEN_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert load_layered() == Config()
    assert main(["config", "init"]) == 0
    user = tmp_path / "home" / "config.yaml"
    assert user.exists() and main(["config", "init"]) == 1  # refuses to overwrite without --force
    user.write_text("voxelise:\n  size: 123\nexport:\n  install_dir: /tmp/schem\npalettes_dir: ~/pals\n")
    (tmp_path / "schemgen.yaml").write_text("voxelise:\n  algorithm: bvh_ray\n")
    cfg = load_layered()
    assert (
        cfg.voxelise.size == 123
        and cfg.voxelise.algorithm == "bvh_ray"
        and cfg.export.install_dir == "/tmp/schem"
    )
    assert palette_search_dirs(cfg)[0].name == "pals"
    explicit = tmp_path / "proj.yaml"
    explicit.write_text("voxelise:\n  size: 7\n")
    assert load_layered(explicit).voxelise.size == 7
    assert merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}, "d": None}) == {"a": {"b": 3, "c": 2}}
    assert main(["convert", "x.obj", "--dump-config"]) == 0  # layered defaults flow into the CLI


# -- studio ----------------------------------------------------------------------------------------------
def _cube_obj(tmp_path):
    faces = [[str(i + 1) for i in tri] for tri in CUBE_TRIS.tolist()]
    return write_obj(tmp_path / "cube.obj", CUBE_VERTS.tolist(), faces)


def _wait(session, timeout=20.0):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        if not session.busy and session.pending is None and (session.version > 0 or session.error):
            return
        time.sleep(0.05)
    raise TimeoutError(session.message)


def test_settings_roundtrip_to_config():
    base = Config()
    s = settings_to_config(
        {**DEFAULT_SETTINGS,
         "rotate": [0, 90, 0], "size": 33, "quantise": 16, "kmeans": 8, "hollow": True, "brightness": 0.1,
         "palette": {"name": "wool", "blocks": ["minecraft:red_wool"], "bias": {"minecraft:red_wool": -0.1}}},
        base,
    )  # fmt: skip
    assert s.preprocess == [{"rotate": [0.0, 90.0, 0.0]}] and s.voxelise.size == 33
    names = [next(iter(m)) for m in s.voxel_modifiers]
    assert names == ["adjust", "quantise", "dither", "kmeans", "hollow_fill"]
    assert s.assign.palette["include"] == ["minecraft:red_wool"] and s.assign.bias == {
        "minecraft:red_wool": -0.1
    }


def test_studio_session_and_http(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHEMGEN_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    obj = _cube_obj(tmp_path)
    base = Config()
    base.voxelise.size = 5
    base.voxelise.multisample = False
    base.assign.palette = "wool"
    session = StudioSession(obj, base)
    _wait(session)
    assert session.error is None and session.version == 1
    assert session.blocks is not None and session.blocks.count == 5**3 - 3**3
    assert session.settings["palette"]["blocks"] and all(
        b.endswith("_wool") for b in session.settings["palette"]["blocks"]
    )
    v1 = session.version
    session.update(
        {
            "palette": {"name": "two", "blocks": ["minecraft:obsidian", "minecraft:white_wool"], "bias": {}},
            "smoothness": 0.0,
        }
    )
    _wait(session)
    assert session.version > v1 and set(session.blocks.names_at_positions()) <= {
        "minecraft:obsidian",
        "minecraft:white_wool",
    }
    before = len(session._voxel_cache)
    session.update({"size": 7})
    _wait(session)
    assert session.blocks.dims.tolist() == [7, 7, 7] and len(session._voxel_cache) == before + 1
    # reset buttons go back to the starting values, which do not move when settings change
    d = session.state()["defaults"]
    assert d["size"] == 5 and d["smoothness"] == base.assign.smoothness and d["palette"]["name"] == "wool"
    assert all(n.endswith("_wool") for n in d["palette"]["blocks"])
    with pytest.raises(ValueError):
        session.update({"bogus": 1})
    saved = session.save_palette("studio-test", ["minecraft:obsidian", "nope"], {"minecraft:obsidian": -0.2})
    assert saved.exists() and session.load_palette("studio-test") == {
        "name": "studio-test", "blocks": ["minecraft:obsidian"], "bias": {"minecraft:obsidian": -0.2}
    }  # fmt: skip
    mine = next(p for p in session.catalogue()["palettes"] if p["name"] == "studio-test")
    assert mine == {"name": "studio-test", "yours": True, "stock": False}

    app = App()
    sid = app.add("model", session)
    server = make_server(app, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        root = f"http://127.0.0.1:{port}"
        base_url = root + app.path(sid).rstrip("/")  # the studio's own page; its API sits under it
        page = urllib.request.urlopen(base_url + "/").read().decode()
        assert "Schem Gen studio" in page and "/static/studio.js" in page
        # three.js and the page code come from this server: no network, works offline / behind blockers
        assert "/static/vendor/three.module.min.js" in page and "cdn." not in page and "THREE_" not in page
        assert b"buildMeshes" in urllib.request.urlopen(root + "/static/view3d.js").read()
        assert urllib.request.urlopen(root + "/static/vendor/three.module.min.js").status == 200
        state = json.loads(urllib.request.urlopen(base_url + "/api/state").read())
        assert state["model"] == "cube.obj" and state["dims"] == [7, 7, 7] and state["kind"] == "model"
        assert len(json.loads(urllib.request.urlopen(base_url + "/api/catalogue").read())["atlas"]) == 359
        # a page that already has this version is not sent the heavy parts again
        again = json.loads(urllib.request.urlopen(f"{base_url}/api/state?v={state['version']}").read())
        assert "settings" in state and "report" in state and "settings" not in again and "report" not in again
        blocks = json.loads(urllib.request.urlopen(base_url + "/api/blocks").read())
        assert blocks["count"] > 0 and blocks["dims"] == [7, 7, 7] and blocks["atlasSize"] == 20
        assert urllib.request.urlopen(base_url + "/api/sheet.png").status == 200
        req = urllib.request.Request(
            base_url + "/api/settings", data=json.dumps({"size": 5}).encode(), method="POST"
        )
        assert json.loads(urllib.request.urlopen(req).read()) == {"ok": True}
        _wait(session)
        assert session.blocks.dims.tolist() == [5, 5, 5]
        req = urllib.request.Request(
            base_url + "/api/export",
            data=json.dumps(
                {
                    "name": "cube_export",
                    "formats": ["litematic", "schem"],
                    "install": False,
                    "out_dir": str(tmp_path / "out"),
                }
            ).encode(),
            method="POST",
        )
        result = json.loads(urllib.request.urlopen(req).read())
        folder = tmp_path / "out" / "cube_export"
        assert (folder / "cube_export.litematic").exists() and (folder / "cube_export.schem").exists()
        assert (folder / "project.yaml").exists() and (folder / "png" / "iso.png").exists()
        assert result["folder"] == str(folder)
        assert result["installed"] == [] and result["install_warnings"] == []
        # every export also lands in the studio's Saved list, reopening with the same settings
        assert result["saved"] == "cube_export"
        assert [p["name"] for p in list_projects()] == ["cube_export"]
        # "also copy to Minecraft": writes out/NAME/ and copies into export.install_dir; a second
        # export of the same name is not overwritten (install_force off) and says so
        mc = tmp_path / "mc_schematics"
        session.base.export.install_dir = str(mc)
        assert json.loads(urllib.request.urlopen(base_url + "/api/state").read())["install_dir"] == str(mc)
        body = {"name": "to_mc", "formats": ["litematic"], "install": True, "out_dir": str(tmp_path / "out")}
        for attempt in range(2):
            data = json.dumps(body).encode()
            req = urllib.request.Request(base_url + "/api/export", data=data, method="POST")
            r = json.loads(urllib.request.urlopen(req).read())
            assert (tmp_path / "out" / "to_mc" / "to_mc.litematic").exists()
            assert (mc / "to_mc.litematic").exists()
            if attempt == 0:
                assert r["installed"] == [str(mc / "to_mc.litematic")] and r["install_warnings"] == []
            else:
                assert r["installed"] == [] and "already exists" in r["install_warnings"][0]
        # the project file reproduces the run
        assert (
            main(
                [
                    "convert",
                    "--config",
                    str(folder / "project.yaml"),
                    "-o",
                    str(tmp_path / "out" / "again"),
                    "-q",
                ]
            )
            == 0
        )
        assert (tmp_path / "out" / "again" / "again.litematic").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_studio_moves_to_next_free_port(tmp_path):
    import socket

    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen()
    busy = blocker.getsockname()[1]
    try:
        server = bind(App(), None, busy)
        assert server.server_address[1] != busy
        server.server_close()
        with pytest.raises(OSError):
            bind(App(), busy, 8766)  # an explicit --port must be free
    finally:
        blocker.close()
