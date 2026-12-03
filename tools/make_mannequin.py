"""Build `samples/mannequin.glb`: a simple posable figure for trying the Pose tab.

    uv run python tools/make_mannequin.py [samples/mannequin.glb]

Rounded parts in a T-pose (1.8 units tall, facing +Z) around the same skeleton the pose
thumbnails use; the skin weights come from schemgen's own binding (`schemgen.pose.autorig`).
`--plain` writes the same figure without its skeleton, for trying "Add a skeleton".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from schemgen.pose.autorig import CANONICAL_MARKERS, bind, skeleton_from_markers
from schemgen.pose.glb import write_skinned_glb
from schemgen.pose.rotations import swing

HEIGHT = 1.8
SKIN, SHIRT, TROUSERS, SHOES, HAIR = (
    (0.86, 0.66, 0.52), (0.16, 0.45, 0.72), (0.2, 0.22, 0.3), (0.36, 0.2, 0.12), (0.25, 0.15, 0.08),
)  # fmt: skip


def ball(centre, radii, rows: int = 14, cols: int = 20):
    """An ellipsoid as (verts, tris)."""
    lat = np.linspace(0.0, np.pi, rows + 1)[1:-1]
    lon = np.linspace(0.0, 2 * np.pi, cols, endpoint=False)
    ring = np.stack(
        [
            np.outer(np.sin(lat), np.cos(lon)),
            np.repeat(np.cos(lat)[:, None], cols, 1),
            np.outer(np.sin(lat), np.sin(lon)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    verts = np.concatenate([[[0.0, 1.0, 0.0]], ring, [[0.0, -1.0, 0.0]]])
    tris = []
    for c in range(cols):
        n = (c + 1) % cols
        tris.append([0, 1 + n, 1 + c])
        for r in range(rows - 2):
            a, b = 1 + r * cols + c, 1 + r * cols + n
            tris += [[a, b, a + cols], [b, b + cols, a + cols]]
        last = 1 + (rows - 2) * cols
        tris.append([len(verts) - 1, last + c, last + n])
    return verts * np.asarray(radii) + np.asarray(centre), np.asarray(tris)


def capsule(a, b, radius: float, rows: int = 12, cols: int = 16):
    """A rounded limb from `a` to `b`: a ball stretched along the segment."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    verts, tris = ball((0, 0, 0), (radius, radius, radius), rows, cols)
    half = np.linalg.norm(b - a) / 2
    verts[:, 1] += np.where(verts[:, 1] >= 0, half, -half)
    return verts @ swing((0, 1, 0), b - a).T + (a + b) / 2, tris


def build(plain: bool = False):
    h = HEIGHT
    m = {k: np.asarray(v) * h for k, v in CANONICAL_MARKERS.items()}
    shapes = [
        ("head", SKIN, ball((0, 0.925 * h, 0.006 * h), (0.064 * h, 0.08 * h, 0.072 * h), 16, 24)),
        ("hair", HAIR, ball((0, 0.945 * h, -0.014 * h), (0.069 * h, 0.07 * h, 0.074 * h), 16, 24)),
        ("neck", SKIN, capsule((0, 0.83 * h, 0), (0, 0.885 * h, 0), 0.028 * h)),
        ("chest", SHIRT, ball((0, 0.745 * h, 0), (0.108 * h, 0.105 * h, 0.066 * h), 16, 24)),
        ("belly", SHIRT, ball((0, 0.635 * h, 0), (0.092 * h, 0.1 * h, 0.06 * h), 16, 24)),
        ("pelvis", TROUSERS, ball((0, 0.535 * h, 0), (0.097 * h, 0.07 * h, 0.064 * h), 16, 24)),
    ]
    for side, sign in (("left", 1.0), ("right", -1.0)):
        sh, el, wr = m[f"{side}_shoulder"], m[f"{side}_elbow"], m[f"{side}_wrist"]
        hip, kn, an = m[f"{side}_hip"], m[f"{side}_knee"], m[f"{side}_ankle"]
        shapes += [
            (f"{side}_sleeve", SHIRT, capsule(sh, el, 0.031 * h)),
            (f"{side}_forearm", SKIN, capsule(el, wr, 0.025 * h)),
            (f"{side}_hand", SKIN, ball(wr + [sign * 0.032 * h, 0, 0], (0.042 * h, 0.014 * h, 0.03 * h))),
            (f"{side}_thigh", TROUSERS, capsule(hip, kn, 0.046 * h)),
            (f"{side}_shin", TROUSERS, capsule(kn, an, 0.035 * h)),
            (f"{side}_shoe", SHOES, ball(an + [0, -0.024 * h, 0.036 * h], (0.036 * h, 0.026 * h, 0.076 * h))),
        ]
    skeleton = skeleton_from_markers({k: v.tolist() for k, v in m.items()})
    verts = np.concatenate([s[2][0] for s in shapes])
    tris = np.concatenate(
        [
            s[2][1] + off
            for s, off in zip(shapes, np.cumsum([0] + [len(s[2][0]) for s in shapes[:-1]]), strict=True)
        ]
    )
    joints, weights = bind(verts, tris, skeleton)
    parts, at = [], 0
    by_colour: dict[tuple[float, ...], list[int]] = {}
    for i, (_name, colour, _shape) in enumerate(shapes):
        by_colour.setdefault(colour, []).append(i)
    starts = np.cumsum([0] + [len(s[2][0]) for s in shapes])
    names = {SKIN: "skin", SHIRT: "shirt", TROUSERS: "trousers", SHOES: "shoes", HAIR: "hair"}
    for colour, members in by_colour.items():
        vs, ts, js, ws, at = [], [], [], [], 0
        for i in members:
            v, t = shapes[i][2]
            vs.append(v)
            ts.append(t + at)
            js.append(joints[starts[i] : starts[i + 1]])
            ws.append(weights[starts[i] : starts[i + 1]])
            at += len(v)
        parts.append(
            {"name": names[colour], "colour": colour, "verts": np.concatenate(vs), "tris": np.concatenate(ts),
             "joints": np.concatenate(js), "weights": np.concatenate(ws)}
        )  # fmt: skip
    return parts, (None if plain else skeleton)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else Path(__file__).resolve().parents[1] / "samples" / "mannequin.glb"
    parts, skeleton = build(plain="--plain" in sys.argv)
    write_skinned_glb(out, parts, skeleton, generator="schemgen tools/make_mannequin.py")
    print(f"{out}: {sum(len(p['verts']) for p in parts):,} vertices, {out.stat().st_size / 1024:.0f} KB")
