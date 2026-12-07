from __future__ import annotations

import numpy as np

from schemgen.config import Config
from schemgen.modifiers import ModifierContext, apply_voxel_modifiers
from schemgen.modifiers.voxel.skin import hsv_to_rgb, rgb_to_hsv
from schemgen.studio import DEFAULT_SETTINGS, settings_from_config, settings_to_config
from tests.conftest import grid_from

COLOURS = {
    "pink skin": (0.93, 0.70, 0.74),
    "rosy shadow": (0.60, 0.38, 0.42),
    "natural skin": (0.90, 0.72, 0.58),
    "red shirt": (0.85, 0.08, 0.10),
    "blue jeans": (0.20, 0.30, 0.60),
    "green": (0.20, 0.60, 0.25),
    "grey": (0.50, 0.50, 0.50),
    "yellow": (0.95, 0.85, 0.20),
    "sallow skin": (0.88, 0.80, 0.58),
    "blonde hair": (0.90, 0.72, 0.30),
    "brown hair": (0.35, 0.24, 0.12),
}


def _run(amount: float = 1.0, step: str = "less_pink") -> dict[str, np.ndarray]:
    names = list(COLOURS)
    g = grid_from([[i, 0, 0] for i in range(len(names))], [[*COLOURS[n], 1.0] for n in names])
    out = apply_voxel_modifiers(g, [{step: {"amount": amount}}], ModifierContext())
    return {n: out.colours[i, :3] for i, n in enumerate(names)}


def test_hsv_round_trip():
    rgb = np.random.default_rng(0).random((200, 3))
    assert np.allclose(hsv_to_rgb(*rgb_to_hsv(rgb)), rgb, atol=1e-9)


def test_pink_skin_turns_warm_and_keeps_its_lightness():
    out = _run()
    for name in ("pink skin", "rosy shadow"):
        h0, s0, v0 = (x[0] for x in rgb_to_hsv(np.array([COLOURS[name]])))
        h1, s1, v1 = (x[0] for x in rgb_to_hsv(out[name][None].astype(np.float64)))
        assert (h0 > 300 or h0 < 5) and 10 < h1 < 35  # pink → warm skin hue
        assert abs(s1 - s0) < 1e-4 and abs(v1 - v0) < 1e-4  # same saturation and brightness


def test_everything_else_is_untouched():
    out = _run()
    for name in (
        "natural skin",
        "red shirt",
        "blue jeans",
        "green",
        "grey",
        "yellow",
        "sallow skin",
        "brown hair",
    ):
        assert np.allclose(out[name], COLOURS[name], atol=1e-6), name
    assert all(np.allclose(_run(0.0)[n], COLOURS[n], atol=1e-6) for n in COLOURS)


def test_studio_round_trip():
    cfg = settings_to_config(dict(DEFAULT_SETTINGS, less_pink=0.6), Config())
    assert {"less_pink": {"amount": 0.6}} in cfg.voxel_modifiers
    assert settings_from_config(cfg)["less_pink"] == 0.6
    assert settings_from_config(Config())["less_pink"] == 0.0


def test_less_yellow_warms_sallow_skin_only():
    out = _run(step="less_yellow")
    h0, s0, v0 = (x[0] for x in rgb_to_hsv(np.array([COLOURS["sallow skin"]])))
    h1, s1, v1 = (x[0] for x in rgb_to_hsv(out["sallow skin"][None].astype(np.float64)))
    assert h0 > 40 and 20 < h1 < 32 and abs(s1 - s0) < 1e-4 and abs(v1 - v0) < 1e-4
    for name in (
        "pink skin",
        "blonde hair",
        "brown hair",
        "yellow",
        "red shirt",
        "green",
        "grey",
    ):
        assert np.allclose(out[name], COLOURS[name], atol=1e-6), name
    assert np.allclose(out["natural skin"], COLOURS["natural skin"], atol=0.01)  # already at the target
    cfg = settings_to_config(dict(DEFAULT_SETTINGS, less_yellow=0.5), Config())
    assert {"less_yellow": {"amount": 0.5}} in cfg.voxel_modifiers
    assert settings_from_config(cfg)["less_yellow"] == 0.5
