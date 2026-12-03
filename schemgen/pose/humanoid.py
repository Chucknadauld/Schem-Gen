"""Humanoid roles: which joint of a skeleton is the left upper arm, and how a pose written for
"a person" turns into rotations for one particular skeleton.

A pose file is written against a canonical T-pose in the character's own frame
(+X = the character's left, +Y = up, +Z = the way it faces). Each role gets the rotation of that
body part away from the T-pose. A real skeleton rests in some other shape (an A-pose, a statue
already sitting), so `rest_frames` first measures that rest shape in the same terms; the
rotation to apply is then `pose ∘ rest⁻¹`. Parts a pose does not mention follow their parent.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .._types import F64
from .rig import LocalPose, Skeleton, world_rotations
from .rotations import from_to_frames, mat_to_quat, quat_to_mat, swing, unit

SIDED = (
    "shoulder", "upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg", "foot", "toes",
)  # fmt: skip
CENTRE = ("hips", "spine", "chest", "upper_chest", "neck", "head")
ROLES: tuple[str, ...] = CENTRE + tuple(f"{s}_{p}" for s in ("left", "right") for p in SIDED)

ROLE_PARENT: dict[str, str | None] = {
    "hips": None, "spine": "hips", "chest": "spine", "upper_chest": "chest", "neck": "upper_chest",
    "head": "neck",
}  # fmt: skip
for _s in ("left", "right"):
    ROLE_PARENT.update(
        {
            f"{_s}_shoulder": "upper_chest", f"{_s}_upper_arm": f"{_s}_shoulder",
            f"{_s}_lower_arm": f"{_s}_upper_arm", f"{_s}_hand": f"{_s}_lower_arm",
            f"{_s}_upper_leg": "hips", f"{_s}_lower_leg": f"{_s}_upper_leg",
            f"{_s}_foot": f"{_s}_lower_leg", f"{_s}_toes": f"{_s}_foot",
        }
    )  # fmt: skip

_FOOT = unit([0.0, -0.45, 0.9])
# the direction each part points in the T-pose, and a second direction square to it (its "front")
T_DIR: dict[str, F64] = {r: np.array([0.0, 1.0, 0.0]) for r in CENTRE}
T_SEC: dict[str, F64] = {r: np.array([0.0, 0.0, 1.0]) for r in ROLES}
for _s, _x in (("left", 1.0), ("right", -1.0)):
    for _p in ("shoulder", "upper_arm", "lower_arm", "hand"):
        T_DIR[f"{_s}_{_p}"] = np.array([_x, 0.0, 0.0])
    for _p in ("upper_leg", "lower_leg"):
        T_DIR[f"{_s}_{_p}"] = np.array([0.0, -1.0, 0.0])
    T_DIR[f"{_s}_foot"] = _FOOT
    T_DIR[f"{_s}_toes"] = np.array([0.0, 0.0, 1.0])
    T_SEC[f"{_s}_foot"] = np.array([0.0, 1.0, 0.0])
    T_SEC[f"{_s}_toes"] = np.array([0.0, 1.0, 0.0])

# where a part's direction is measured to, on a real skeleton: the first of these that exists
ROLE_TARGETS: dict[str, tuple[str, ...]] = {
    "hips": ("spine", "chest", "upper_chest", "neck", "head"),
    "spine": ("chest", "upper_chest", "neck", "head"),
    "chest": ("upper_chest", "neck", "head"),
    "upper_chest": ("neck", "head"),
    "neck": ("head",),
}
for _s in ("left", "right"):
    ROLE_TARGETS.update(
        {
            f"{_s}_shoulder": (f"{_s}_upper_arm",), f"{_s}_upper_arm": (f"{_s}_lower_arm",),
            f"{_s}_lower_arm": (f"{_s}_hand",), f"{_s}_upper_leg": (f"{_s}_lower_leg",),
            f"{_s}_lower_leg": (f"{_s}_foot",), f"{_s}_foot": (f"{_s}_toes",),
        }
    )  # fmt: skip

VRM_ROLES = {
    "hips": "hips", "spine": "spine", "chest": "chest", "upperchest": "upper_chest", "neck": "neck",
    "head": "head",
    **{f"{s}{a}": f"{s}_{b}" for s in ("left", "right") for a, b in (
        ("shoulder", "shoulder"), ("upperarm", "upper_arm"), ("lowerarm", "lower_arm"), ("hand", "hand"),
        ("upperleg", "upper_leg"), ("lowerleg", "lower_leg"), ("foot", "foot"), ("toes", "toes"))},
}  # fmt: skip


# -- which joint is which -----------------------------------------------------------------------------
_PREFIX = re.compile(
    r"^(mixamorig\d*[\s:_.\-|]*|(?:bip\d+|valvebiped|cc_base|def|org|j_bip|j_sec|rig|armature)[\s:_.\-|]+)",
    re.I,
)
_FINGER = {"thumb", "index", "middle", "ring", "pinky", "little", "finger", "fingers", "palm", "metacarpal"}
_HELPER = {"twist", "roll", "ik", "pole", "target", "ctrl", "control", "helper", "end", "nub", "top", "tip"}
_JP = {"左": " left ", "右": " right ", "手首": " hand ", "足首": " foot ", "つま先": " toe ", "頭": " head ",
       "首": " neck ", "下半身": " hips ", "ひじ": " elbow ", "ひざ": " knee "}  # fmt: skip


def _tokens(name: str) -> list[str]:
    s = name
    for jp, en in _JP.items():
        s = s.replace(jp, en)
    s = _PREFIX.sub("", s.strip())
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)  # camelCase
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def _side(tokens: list[str]) -> str | None:
    for t in tokens:
        if t in ("left", "l") or t.startswith("left"):
            return "left"
        if t in ("right", "r") or t.startswith("right"):
            return "right"
    return None


def _has(tokens: list[str], *words: str) -> bool:
    return any(t == w or (len(w) > 3 and w in t) for t in tokens for w in words)


def _depths(parents: list[int]) -> list[int]:
    d = [0] * len(parents)
    for j, p in enumerate(parents):
        d[j] = d[p] + 1 if p >= 0 else 0
    return d


def _up(parents: list[int], toks: list[list[str]], j: int) -> int:
    """The parent of `j`, skipping twist/helper joints that sit in the chain."""
    p = parents[j]
    while p >= 0 and set(toks[p]) & {"twist", "roll"}:
        p = parents[p]
    return p


def _path_up(parents: list[int], j: int) -> list[int]:
    out = []
    while j >= 0:
        out.append(j)
        j = parents[j]
    return out


def detect_roles(
    names: list[str], parents: list[int], given: dict[str, int] | None = None, positions: Any = None
) -> dict[str, int]:
    """Humanoid role → joint index. `given` (a VRM file's own table) wins; else joint names
    (`roles_by_name`); else, with `positions`, the shape of the skeleton (`roles_by_shape`)."""
    if given:
        return {r: j for r, j in given.items() if r in ROLE_PARENT and 0 <= j < len(names)}
    exact = {n: j for j, n in enumerate(names) if n in ROLE_PARENT}  # schemgen's own skeletons
    if can_use_stock_poses(exact):
        return exact
    roles = roles_by_name(names, parents)
    if not can_use_stock_poses(roles) and positions is not None:
        shaped = roles_by_shape(parents, positions)
        if can_use_stock_poses(shaped) and len(shaped) > len(roles):
            return shaped
    return roles


def roles_by_shape(parents: list[int], positions: Any) -> dict[str, int]:
    """Roles for an upright skeleton with unhelpful joint names ("Bone.007"): the hips are where
    two chains run down and one runs up, the arms branch off where that one splits again. Assumes
    Y is up and the figure faces +Z (the glTF convention), so its left is at +X."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(parents)
    kids: list[list[int]] = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if p >= 0:
            kids[p].append(j)
    lo, hi, far = pos[:, 1].copy(), pos[:, 1].copy(), np.zeros(n)
    height = float(np.ptp(pos[:, 1])) or 1.0
    mid_x = float(np.median(pos[:, 0]))
    tips = list(range(n))  # per joint: the descendant that is lowest / highest / furthest sideways
    low_tip, high_tip, far_tip = tips.copy(), tips.copy(), tips.copy()
    far[:] = np.abs(pos[:, 0] - mid_x)
    for j in range(n - 1, 0, -1):
        p = parents[j]
        if p < 0:
            continue
        if lo[j] < lo[p]:
            lo[p], low_tip[p] = lo[j], low_tip[j]
        if hi[j] > hi[p]:
            hi[p], high_tip[p] = hi[j], high_tip[j]
        if far[j] > far[p]:
            far[p], far_tip[p] = far[j], far_tip[j]

    def chain(start: int, tip: int) -> list[int]:
        path = _path_up(parents, tip)
        return path[: path.index(start) + 1][::-1] if start in path else [start]

    roles: dict[str, int] = {}
    for j in range(n):
        down = [c for c in kids[j] if lo[c] < pos[j, 1] - 0.25 * height]
        up = [c for c in kids[j] if hi[c] > pos[j, 1] + 0.2 * height and c not in down]
        if len(down) == 2 and len(up) >= 1:
            break
    else:
        return {}
    roles["hips"] = j
    for c in down:
        side = "left" if pos[low_tip[c], 0] > pos[low_tip[[d for d in down if d != c][0]], 0] else "right"
        leg = chain(c, low_tip[c])
        if len(leg) >= 3:
            roles.update({f"{side}_upper_leg": leg[0], f"{side}_lower_leg": leg[1], f"{side}_foot": leg[2]})
            if len(leg) >= 4:
                roles[f"{side}_toes"] = leg[3]
    torso = [max(up, key=lambda c: hi[c])]
    top = -1
    while True:
        t = torso[-1]
        arms = [
            c
            for c in kids[t]
            if far[c] > 0.15 * height and abs(pos[far_tip[c], 1] - pos[t, 1]) < 0.45 * height
        ]
        if len(arms) >= 2:
            top = t
            break
        nxt = [c for c in kids[t]]
        if not nxt:
            break
        torso.append(max(nxt, key=lambda c: hi[c]))
    if top < 0:
        return roles
    if len(torso) == 1:
        roles["chest"] = torso[0]
    elif len(torso) == 2:
        roles["spine"], roles["chest"] = torso
    else:
        roles["spine"], roles["chest"], roles["upper_chest"] = torso[0], torso[len(torso) // 2], torso[-1]
    arms = sorted(arms, key=lambda c: -far[c])[:2]
    for c in arms:
        side = "left" if pos[far_tip[c], 0] > mid_x else "right"
        arm = chain(c, far_tip[c])
        if len(arm) >= 4:  # a collarbone leads the chain when its bone is clearly the short one
            first = float(np.linalg.norm(pos[arm[1]] - pos[arm[0]]))
            second = float(np.linalg.norm(pos[arm[2]] - pos[arm[1]]))
            if first < 0.75 * second:
                roles[f"{side}_shoulder"] = arm[0]
                arm = arm[1:]
        if len(arm) >= 3:
            roles.update({f"{side}_upper_arm": arm[0], f"{side}_lower_arm": arm[1], f"{side}_hand": arm[2]})
    rest = [c for c in kids[top] if c not in arms]
    if rest:
        c = max(rest, key=lambda c: hi[c])
        neck = chain(c, high_tip[c])
        if len(neck) >= 2:
            roles["neck"], roles["head"] = neck[0], neck[1]
        else:
            roles["head"] = neck[0]
    return roles


def roles_by_name(names: list[str], parents: list[int]) -> dict[str, int]:
    """Roles from joint names (Mixamo, VRM/Unity, Unreal, Blender, 3ds Max Biped, Daz, MMD…) and
    the shape of the tree. Only hands, feet and the head are found by name; arms, legs, hips and
    the spine follow from the tree."""
    toks = [_tokens(n) for n in names]
    depth = _depths(parents)

    def find(side: str | None, words: tuple[str, ...], banned: set[str]) -> int | None:
        hits = [
            j for j, t in enumerate(toks)
            if _has(t, *words) and not (set(t) & banned) and (side is None or _side(t) == side)
        ]  # fmt: skip
        return min(hits, key=lambda j: (depth[j], j)) if hits else None

    roles: dict[str, int] = {}
    for side in ("left", "right"):
        hand = find(side, ("hand", "wrist"), _FINGER | _HELPER)
        if hand is not None:
            lower = _up(parents, toks, hand)
            upper = _up(parents, toks, lower) if lower >= 0 else -1
            if lower >= 0 and upper >= 0:
                roles.update({f"{side}_hand": hand, f"{side}_lower_arm": lower, f"{side}_upper_arm": upper})
        foot = find(side, ("foot", "ankle"), _HELPER | {"toe", "toes", "ball"})
        if foot is not None:
            lower = _up(parents, toks, foot)
            upper = _up(parents, toks, lower) if lower >= 0 else -1
            if lower >= 0 and upper >= 0:
                roles.update({f"{side}_foot": foot, f"{side}_lower_leg": lower, f"{side}_upper_leg": upper})
                kids = [j for j, p in enumerate(parents) if p == foot]
                toe = next((j for j in kids if _has(toks[j], "toe", "toes", "ball")), None)
                if toe is None and len(kids) == 1 and not (set(toks[kids[0]]) & {"ik", "pole", "target"}):
                    toe = kids[0]
                if toe is not None:
                    roles[f"{side}_toes"] = toe

    def common(a: int, b: int) -> int:
        pa = _path_up(parents, a)
        return next((j for j in _path_up(parents, b) if j in pa), -1)

    hips = -1
    if "left_upper_leg" in roles and "right_upper_leg" in roles:
        hips = common(parents[roles["left_upper_leg"]], parents[roles["right_upper_leg"]])
    if hips < 0:
        named = find(None, ("hips", "hip", "pelvis"), _HELPER)
        hips = named if named is not None else -1
    if hips >= 0:
        roles["hips"] = hips

    top = -1  # the joint both arms hang from
    if "left_upper_arm" in roles and "right_upper_arm" in roles:
        top = common(parents[roles["left_upper_arm"]], parents[roles["right_upper_arm"]])
        for side in ("left", "right"):
            path = _path_up(parents, roles[f"{side}_upper_arm"])
            between = path[1 : path.index(top)] if top in path else []
            if between:
                roles[f"{side}_shoulder"] = between[-1]
    head = find(None, ("head",), _HELPER | {"left", "right", "l", "r"})
    if head is not None:
        roles["head"] = head
        if top < 0:
            top = parents[head]
    if hips >= 0 and top >= 0 and top != hips and hips in _path_up(parents, top):
        chain = _path_up(parents, top)
        chain = chain[: chain.index(hips)][::-1]  # the joints after the hips, up to `top`
        if len(chain) == 1:
            roles["chest"] = chain[0]
        elif len(chain) == 2:
            roles["spine"], roles["chest"] = chain
        else:
            roles["spine"], roles["chest"], roles["upper_chest"] = chain[0], chain[len(chain) // 2], chain[-1]
    if head is not None and top >= 0 and top in _path_up(parents, head):
        path = _path_up(parents, head)
        between = path[1 : path.index(top)]
        if between:
            roles["neck"] = between[-1]
    seen: dict[int, str] = {}
    for r in ROLES:  # one role per joint (the first in ROLES order wins)
        j = roles.get(r)
        if j is not None and j not in seen:
            seen[j] = r
    return {r: j for j, r in seen.items()}


def can_use_stock_poses(roles: dict[str, int]) -> bool:
    arms = all(f"{s}_upper_arm" in roles for s in ("left", "right"))
    legs = all(f"{s}_upper_leg" in roles for s in ("left", "right"))
    return "hips" in roles and (arms or legs)


def partners(skel: Skeleton) -> list[int]:
    """For each joint, the joint on the other side of the body (itself when it has none)."""
    out = list(range(skel.count))
    role_of = skel.role_of()
    swap = {"left": "right", "right": "left"}
    lookup = {n.lower(): j for j, n in enumerate(skel.names)}
    for j, name in enumerate(skel.names):
        role = role_of.get(j)
        if role and role.split("_", 1)[0] in swap:
            side, part = role.split("_", 1)
            out[j] = skel.roles.get(f"{swap[side]}_{part}", j)
            continue
        low = name.lower()
        for a, b in (("left", "right"), ("right", "left")):
            if a in low and low.replace(a, b) in lookup:
                out[j] = lookup[low.replace(a, b)]
                break
        else:
            m = re.search(r"(^|[^a-z])([lr])([^a-z]|$)", low)
            if m:
                other = low[: m.start(2)] + ("r" if m.group(2) == "l" else "l") + low[m.end(2) :]
                out[j] = lookup.get(other, j)
            elif len(name) > 1 and name[0] in "lLrR" and name[1].isupper():  # lShldr / rShldr
                other = ({"l": "r", "r": "l", "L": "R", "R": "L"}[name[0]] + name[1:]).lower()
                out[j] = lookup.get(other, j)
    return out


# -- pose maths ---------------------------------------------------------------------------------------
def expand_sides(bones: dict[str, Any]) -> dict[str, Any]:
    """`upper_arm: …` (no side) means both arms, mirrored; an entry may be a bare direction."""
    out: dict[str, Any] = {}
    for key, value in bones.items():
        spec = {"dir": value} if isinstance(value, list | tuple) else dict(value)
        if key in SIDED:
            out.setdefault(f"left_{key}", spec)
            out.setdefault(f"right_{key}", _mirror_spec(spec))
        elif key in ROLE_PARENT:
            out[key] = spec
        else:
            raise ValueError(
                f"pose: unknown body part {key!r} (known: {', '.join(CENTRE + SIDED)}, with left_/right_)"
            )
    return out


def _mirror_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    for k in ("dir", "fwd"):
        if k in out:
            v = [float(c) for c in out[k]]
            out[k] = [-v[0], v[1], v[2]]
    if "quat" in out:
        x, y, z, w = (float(c) for c in out["quat"])
        out["quat"] = [x, -y, -z, w]
    return out


def canonical_orientations(bones: dict[str, Any]) -> dict[str, F64]:
    """Rotation of every role away from the T-pose, in the character's frame. A part with a
    direction but no `fwd` twists the least it can from where its parent leaves it."""
    q: dict[str, F64] = {}
    for role in ROLES:
        parent = ROLE_PARENT[role]
        base = q[parent] if parent else np.eye(3)
        spec = bones.get(role)
        if spec is None:
            q[role] = base
        elif "quat" in spec:
            q[role] = quat_to_mat(spec["quat"])
        else:
            d = unit(spec["dir"]) if "dir" in spec else base @ T_DIR[role]
            if "fwd" in spec:
                q[role] = from_to_frames(T_DIR[role], T_SEC[role], d, spec["fwd"])
            else:
                q[role] = swing(base @ T_DIR[role], d) @ base
    return q


def character_frame(skel: Skeleton, up: Any = (0.0, 1.0, 0.0)) -> F64:
    """3×3 with columns [the character's left, up, forward] in model coordinates. `up` is the
    world's up; the facing comes from the hips (or shoulders) so a model may face any way."""
    u = unit(up)
    r = skel.roles
    lateral = None
    for a, b in (("left_upper_leg", "right_upper_leg"), ("left_upper_arm", "right_upper_arm")):
        if a in r and b in r:
            lateral = skel.positions[r[a]] - skel.positions[r[b]]
            break
    if lateral is None:
        lateral = np.array([1.0, 0.0, 0.0])
    flat = lateral - (lateral @ u) * u
    if np.linalg.norm(flat) < 0.3 * max(float(np.linalg.norm(lateral)), 1e-12):
        # lying on its side: face the way the pelvis faces, as far as that is level
        spine = _measured(skel, "hips")
        fwd = np.cross(lateral, spine if spine is not None else u)
        fwd = fwd - (fwd @ u) * u
        if np.linalg.norm(fwd) < 1e-9:
            fwd = np.cross([1.0, 0.0, 0.0], u)
        flat = np.cross(u, fwd)
    left = unit(flat, (1.0, 0.0, 0.0))
    return np.stack([left, u, np.cross(left, u)], axis=1)


def _measured(skel: Skeleton, role: str) -> F64 | None:
    j = skel.roles.get(role)
    if j is None:
        return None
    for t in ROLE_TARGETS.get(role, ()):
        k = skel.roles.get(t)
        if k is not None:
            d = skel.positions[k] - skel.positions[j]
            return unit(d) if np.linalg.norm(d) > 1e-9 else None
    kids = [k for k, p in enumerate(skel.parents) if p == j]
    if role.endswith("_hand") and kids:  # toward the fingers
        d = skel.positions[kids].mean(axis=0) - skel.positions[j]
        return unit(d) if np.linalg.norm(d) > 1e-9 else None
    return None


def rest_frames(skel: Skeleton, up: Any = (0.0, 1.0, 0.0)) -> tuple[F64, dict[str, F64]]:
    """The character frame and, per role, how the skeleton's rest shape differs from the T-pose."""
    c = character_frame(skel, up)
    r = skel.roles
    spec: dict[str, Any] = {}
    for role in ROLES:
        d = _measured(skel, role)
        if d is not None:
            spec[role] = {"dir": (c.T @ d).tolist()}
    pairs = {"hips": ("left_upper_leg", "right_upper_leg")}
    arms = ("left_upper_arm", "right_upper_arm")
    for torso in ("upper_chest", "chest"):  # the part the arms hang from
        if torso in r and all(a in r for a in arms) and skel.parents[r[arms[0]]] >= 0:
            pairs[torso] = arms
            break
    for role, (a, b) in pairs.items():
        if role in spec and a in r and b in r:
            lateral = c.T @ (skel.positions[r[a]] - skel.positions[r[b]])
            d = np.asarray(spec[role]["dir"])
            fwd = np.cross(lateral, d)
            if np.linalg.norm(fwd) > 1e-6 * max(float(np.linalg.norm(lateral)), 1e-12):
                spec[role]["fwd"] = fwd.tolist()
    return c, canonical_orientations(spec)


def pose_to_local(skel: Skeleton, pose: dict[str, Any], up: Any = (0.0, 1.0, 0.0)) -> LocalPose:
    """A pose file's content → the rotation of every joint of this skeleton."""
    bones = expand_sides(pose.get("bones") or {})
    extra = pose.get("joints") or {}
    c, rest = rest_frames(skel, up)
    target = canonical_orientations(bones)
    role_of = skel.role_of()
    world = np.empty((skel.count, 3, 3))
    local: LocalPose = {}
    for j, name in enumerate(skel.names):
        p = skel.parents[j]
        base = world[p] if p >= 0 else np.eye(3)
        role = role_of.get(j)
        if role in bones:
            world[j] = c @ target[role] @ rest[role].T @ c.T
            m = base.T @ world[j]
        else:
            m = quat_to_mat(extra[name]) if name in extra else np.eye(3)
            world[j] = base @ m
        if not np.allclose(m, np.eye(3), atol=1e-7):
            local[name] = mat_to_quat(m)
    return local


def local_to_pose(skel: Skeleton, local: LocalPose, up: Any = (0.0, 1.0, 0.0)) -> dict[str, Any]:
    """This skeleton's joint rotations → a pose any humanoid can take (`bones`), plus the
    rotations of joints that have no role (`joints`: fingers, tails, hair; by name)."""
    c, rest = rest_frames(skel, up)
    world, _pos = world_rotations(skel, local)
    role_of = skel.role_of()
    bones: dict[str, Any] = {}
    joints: dict[str, Any] = {}
    for j, name in enumerate(skel.names):
        role = role_of.get(j)
        if role is not None:
            bones[role] = {"quat": mat_to_quat(c.T @ world[j] @ c @ rest[role])}
        elif name in local and not np.allclose(quat_to_mat(local[name]), np.eye(3), atol=1e-7):
            joints[name] = mat_to_quat(quat_to_mat(local[name]))
    out: dict[str, Any] = {"bones": {r: bones[r] for r in ROLES if r in bones}}
    if joints:
        out["joints"] = joints
    return out
