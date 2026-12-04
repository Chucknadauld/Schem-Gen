"""Posing (`schemgen.pose`): skeletons, skin weights, pose files, fitting a pose to a skeleton,
the `pose` preprocess step, and the studio's Pose tab endpoints."""

from __future__ import annotations

import json
import struct
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from schemgen import cli
from schemgen.app import App
from schemgen.config import Config
from schemgen.importers import load_mesh
from schemgen.pose import (
    Rig,
    Skeleton,
    build_rig,
    guess_markers,
    list_poses,
    load_pose,
    local_to_pose,
    op_pose,
    pose_mesh,
    pose_to_local,
    save_pose,
    skin_points,
    world_rotations,
)
from schemgen.pose.autorig import CANONICAL_MARKERS, canonical_skeleton, skeleton_from_markers
from schemgen.pose.glb import write_skinned_glb
from schemgen.pose.humanoid import ROLES, detect_roles, roles_by_name, roles_by_shape
from schemgen.pose.library import GROUPS, delete_pose, user_poses_dir
from schemgen.pose.rotations import axis_angle, mat_to_quat, quat_to_mat, swing
from schemgen.preprocess import apply_preprocess
from schemgen.studio import StudioSession, settings_from_config, settings_to_config
from schemgen.voxelise import VoxeliseSettings, fit_mesh
from tests.conftest import SAMPLES
from tests.test_app import Client

MANNEQUIN = SAMPLES / "mannequin.glb"


@pytest.fixture(scope="module")
def mannequin():
    return load_mesh(MANNEQUIN)


def _wait(cond, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def _base() -> Config:
    cfg = Config()
    cfg.voxelise.size = 24
    cfg.voxelise.multisample = False
    cfg.assign.palette = "wool"
    cfg.studio.hollow = False
    return cfg


# -- rotations and skinning ------------------------------------------------------------------------
def test_quaternions_round_trip_and_swing():
    m = axis_angle([0.3, -1, 0.5], 1.1)
    assert np.allclose(quat_to_mat(mat_to_quat(m)), m, atol=1e-5)
    assert np.allclose(swing([1, 0, 0], [0, 1, 0]) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(swing([0, 1, 0], [0, -1, 0]) @ [0, 1, 0], [0, -1, 0])  # half a turn
    assert np.allclose(swing([0, 0, 1], [0, 0, 1]), np.eye(3))


def _arm() -> tuple[np.ndarray, Rig]:
    """Points along a two-bone arm on the X axis: shoulder at 0, elbow at 1, tip at 2."""
    pts = np.array([[0.5, 0, 0], [1.5, 0, 0], [2.0, 0, 0], [5, 5, 5]], dtype=np.float32)
    skel = Skeleton(["upper", "lower"], [-1, 0], np.array([[0.0, 0, 0], [1.0, 0, 0]]))
    joints = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32)
    weights = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    return pts, Rig(skel, joints, weights)


def test_skinning_bends_at_the_joint_and_leaves_unweighted_points_alone():
    pts, rig = _arm()
    quarter = mat_to_quat(axis_angle([0, 0, 1], np.pi / 2))  # +X turns to +Y
    out = skin_points(pts, rig, {"lower": quarter})
    assert np.allclose(out[0], [0.5, 0, 0])  # the upper arm stays
    assert np.allclose(out[1], [1, 0.5, 0], atol=1e-6)  # the forearm swings about the elbow
    assert np.allclose(out[2], [1, 1, 0], atol=1e-6)
    assert np.allclose(out[3], [5, 5, 5])  # no weights: never moves
    both = skin_points(pts, rig, {"upper": quarter, "lower": quarter})
    assert np.allclose(both[2], [-1, 1, 0], atol=1e-6)  # a child turns with its parent, then on its own
    _world, pos = world_rotations(rig.skeleton, {"upper": quarter})
    assert np.allclose(pos[1], [0, 1, 0], atol=1e-9)
    with pytest.raises(ValueError, match="vertices"):
        skin_points(pts[:2], rig, {"lower": quarter})


# -- reading a skeleton from a file ----------------------------------------------------------------
def test_skinned_glb_round_trip(tmp_path, mannequin):
    rig = mannequin.rig
    assert rig is not None and rig.source == "file"
    assert set(rig.skeleton.roles) >= {"hips", "head", "left_hand", "right_foot", "left_upper_arm"}
    assert np.allclose(rig.weights.sum(axis=1), 1.0, atol=1e-5)
    part = {
        "name": "body", "colour": (0.2, 0.4, 0.6), "verts": mannequin.verts, "tris": mannequin.tris,
        "joints": rig.joints, "weights": rig.weights,
    }  # fmt: skip
    again = load_mesh(write_skinned_glb(tmp_path / "copy.glb", [part], rig.skeleton))
    assert np.allclose(again.verts, mannequin.verts, atol=1e-5)
    assert again.rig.skeleton.names == rig.skeleton.names
    assert np.allclose(again.rig.skeleton.positions, rig.skeleton.positions, atol=1e-6)
    assert np.array_equal(again.rig.joints, rig.joints)
    plain = load_mesh(write_skinned_glb(tmp_path / "plain.glb", [part], None))
    assert plain.rig is None


def test_a_file_whose_default_pose_is_not_its_bind_pose_imports_as_shown(tmp_path):
    """glTF shows a skinned mesh through its joints: a joint node moved since binding moves the mesh."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    skel = Skeleton(["root"], [-1], np.array([[0.0, 0, 0]]))
    part = {
        "colour": (1, 1, 1), "verts": verts, "tris": [[0, 1, 2]],
        "joints": np.zeros((3, 4), dtype=np.int32), "weights": np.tile([1.0, 0, 0, 0], (3, 1)),
    }  # fmt: skip
    path = write_skinned_glb(tmp_path / "moved.glb", [part], skel)
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    doc["nodes"][1]["translation"] = [0.0, 3.0, 0.0]  # the joint now sits 3 higher than when bound
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    rest = raw[20 + n :]
    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, 20 + len(text) + len(rest))
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + rest
    )
    mesh = load_mesh(path)
    assert np.allclose(mesh.verts, verts + [0, 3, 0], atol=1e-6)
    assert np.allclose(mesh.rig.skeleton.positions, [[0, 3, 0]])


CHAINS = {
    "mixamo": [
        "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
        "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm",
        "mixamorig:LeftHand", "mixamorig:LeftHandIndex1", "mixamorig:RightShoulder",
        "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand", "mixamorig:Neck",
        "mixamorig:Head", "mixamorig:HeadTop_End", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg",
        "mixamorig:LeftFoot", "mixamorig:LeftToeBase", "mixamorig:RightUpLeg", "mixamorig:RightLeg",
        "mixamorig:RightFoot", "mixamorig:RightToeBase",
    ],
    "unreal": [
        "pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "upperarm_l", "lowerarm_l",
        "hand_l", "index_01_l", "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r", "neck_01",
        "head", "head_end", "thigh_l", "calf_l", "foot_l", "ball_l", "thigh_r", "calf_r", "foot_r",
        "ball_r",
    ],
    "vroid": [
        "J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest", "J_Bip_L_Shoulder",
        "J_Bip_L_UpperArm", "J_Bip_L_LowerArm", "J_Bip_L_Hand", "J_Bip_L_Index1",
        "J_Bip_R_Shoulder", "J_Bip_R_UpperArm", "J_Bip_R_LowerArm", "J_Bip_R_Hand", "J_Bip_C_Neck",
        "J_Bip_C_Head", "J_Adj_C_Top", "J_Bip_L_UpperLeg", "J_Bip_L_LowerLeg", "J_Bip_L_Foot",
        "J_Bip_L_ToeBase", "J_Bip_R_UpperLeg", "J_Bip_R_LowerLeg", "J_Bip_R_Foot", "J_Bip_R_ToeBase",
    ],
    "blender": [
        "hips", "spine", "spine.001", "spine.002", "shoulder.L", "upper_arm.L", "forearm.L",
        "hand.L", "f_index.01.L", "shoulder.R", "upper_arm.R", "forearm.R", "hand.R", "neck",
        "head", "head.end", "thigh.L", "shin.L", "foot.L", "toe.L", "thigh.R", "shin.R", "foot.R",
        "toe.R",
    ],
}  # fmt: skip
CHAIN_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 3, 9, 10, 11, 3, 13, 14, 0, 16, 17, 18, 0, 20, 21, 22]
CHAIN_ROLES = [
    "hips", "spine", "chest", "upper_chest", "left_shoulder", "left_upper_arm", "left_lower_arm",
    "left_hand", None, "right_shoulder", "right_upper_arm", "right_lower_arm", "right_hand", "neck",
    "head", None, "left_upper_leg", "left_lower_leg", "left_foot", "left_toes", "right_upper_leg",
    "right_lower_leg", "right_foot", "right_toes",
]  # fmt: skip


@pytest.mark.parametrize("style", sorted(CHAINS))
def test_roles_from_joint_names(style):
    roles = roles_by_name(CHAINS[style], CHAIN_PARENTS)
    assert roles == {r: j for j, r in enumerate(CHAIN_ROLES) if r}


def test_roles_from_the_shape_of_a_skeleton_with_useless_names():
    skel = canonical_skeleton()
    anonymous = [f"Bone.{j:03d}" for j in range(skel.count)]
    assert roles_by_name(anonymous, skel.parents) == {}
    shaped = roles_by_shape(skel.parents, skel.positions)
    for role in (
        "hips",
        "head",
        "left_upper_leg",
        "right_lower_leg",
        "left_foot",
        "right_upper_arm",
        "left_hand",
    ):
        assert skel.names[shaped[role]] == role
    assert detect_roles(anonymous, skel.parents, None, skel.positions) == shaped
    assert detect_roles(anonymous, skel.parents, {"hips": 0, "nonsense": 3, "head": 99}) == {"hips": 0}


# -- pose files and fitting them -------------------------------------------------------------------
def test_every_stock_pose_fits_and_keeps_bone_lengths():
    skel = canonical_skeleton()
    stock = [p for p in list_poses() if not p.yours]
    assert len(stock) >= 30 and set(GROUPS) == {p.group for p in stock}
    rest = np.linalg.norm(skel.positions[1:] - skel.positions[skel.parents[1:]], axis=1)
    for info in stock:
        pose = load_pose(info.name)
        assert set(pose["bones"]) <= set(ROLES), info.name
        local = pose_to_local(skel, pose)
        _w, pos = world_rotations(skel, local)
        assert np.isfinite(pos).all(), info.name
        assert np.allclose(np.linalg.norm(pos[1:] - pos[skel.parents[1:]], axis=1), rest, atol=1e-6), (
            info.name
        )


def _posed(skel: Skeleton, name: str) -> dict[str, np.ndarray]:
    _w, pos = world_rotations(skel, pose_to_local(skel, load_pose(name)))
    return dict(zip(skel.names, pos, strict=True))


def test_stock_poses_look_like_their_names():
    skel = canonical_skeleton()
    lying = _posed(skel, "laying-on-back")
    ys = np.array([p[1] for p in lying.values()])
    zs = np.array([p[2] for p in lying.values()])
    assert np.ptp(ys) < 0.2 and np.ptp(zs) > 0.8  # flat on the ground, a body long
    kneel = _posed(skel, "kneeling")
    assert kneel["left_lower_leg"][1] < kneel["hips"][1] - 0.15  # a knee down…
    assert kneel["right_lower_leg"][2] > kneel["hips"][2] + 0.15  # …and the other out in front
    up = _posed(skel, "arms-up")
    assert up["left_hand"][1] > up["head"][1] and up["right_hand"][1] > up["head"][1]
    stand = _posed(skel, "standing")
    assert stand["left_hand"][1] < stand["hips"][1] + 0.05  # arms hang down
    assert stand["left_hand"][0] > 0 > stand["right_hand"][0]  # left stays on the left
    leap = _posed(skel, "split-leap")
    assert leap["left_foot"][2] > leap["hips"][2] + 0.3 > leap["right_foot"][2] + 0.6  # front and back
    freeze = _posed(skel, "floor-freeze")
    floor = min(p[1] for p in freeze.values())
    assert freeze["right_hand_end"][1] < floor + 0.06  # the planted hand reaches the floor
    assert freeze["left_hand"][1] > freeze["head"][1]  # the other one is flung up
    turned = _posed(skel, "over-the-shoulder")
    hips_side = turned["left_upper_leg"] - turned["right_upper_leg"]
    assert abs(hips_side[2]) > abs(hips_side[0])  # side-on: the hips run front to back
    cat = _posed(skel, "cat-stretch")
    assert cat["hips"][1] > cat["chest"][1] + 0.08  # hips up, chest low
    assert cat["left_lower_leg"][0] - cat["right_lower_leg"][0] > 0.15  # knees apart
    kneel = _posed(skel, "wide-kneel")
    assert kneel["left_foot"][0] - kneel["right_foot"][0] > 2 * (
        kneel["left_lower_leg"][0] - kneel["right_lower_leg"][0]
    )  # feet wider than the knees


def _a_pose_skeleton() -> Skeleton:
    """The reference skeleton with its arms half way down, turned to face -Z and tripled in size."""
    m = {k: np.array(v) for k, v in CANONICAL_MARKERS.items()}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        sh = m[f"{side}_shoulder"]
        for part, length in (("elbow", 0.16), ("wrist", 0.30)):
            m[f"{side}_{part}"] = sh + length * np.array([sign * 0.7071, -0.7071, 0.0])
    turn = axis_angle([0, 1, 0], np.pi)
    return skeleton_from_markers({k: (3.0 * turn @ v).tolist() for k, v in m.items()})


def test_a_pose_lands_the_same_whatever_shape_the_skeleton_rests_in():
    t_pose, a_pose = canonical_skeleton(), _a_pose_skeleton()
    for name in ("arms-up", "kneeling", "running", "sitting"):
        pose = load_pose(name)
        _w, p_t = world_rotations(t_pose, pose_to_local(t_pose, pose))
        _w, p_a = world_rotations(a_pose, pose_to_local(a_pose, pose))
        turn = axis_angle([0, 1, 0], np.pi)  # undo the second skeleton's facing and size
        back = (p_a - p_a[0]) @ turn / 3.0  # row vectors: `@ turn` applies turnᵀ, its inverse
        assert np.allclose(back, p_t - p_t[0], atol=2e-3), name


def test_local_rotations_and_pose_files_convert_both_ways():
    skel = _a_pose_skeleton()
    local = pose_to_local(skel, load_pose("hero-landing"))
    pose = local_to_pose(skel, local)
    assert set(pose["bones"]) == set(skel.roles)
    again = pose_to_local(skel, pose)
    world_a, _ = world_rotations(skel, local)
    world_b, _ = world_rotations(skel, again)
    assert np.allclose(world_a, world_b, atol=1e-5)
    other = canonical_skeleton()  # a saved pose fits a different skeleton too
    _w, pos = world_rotations(other, pose_to_local(other, pose))
    _w, want = world_rotations(other, pose_to_local(other, load_pose("hero-landing")))
    assert np.allclose(pos, want, atol=2e-3)


def test_pose_library_files(tmp_path):
    assert not user_poses_dir().exists()
    path = save_pose("My Wave", {"bones": {"left_upper_arm": {"quat": [0, 0, 0.7071, 0.7071]}}})
    assert path.name == "My Wave.pose.json" and path.parent == user_poses_dir()
    mine = [p for p in list_poses() if p.yours]
    assert [p.name for p in mine] == ["My Wave"] and mine[0].group == "Yours"
    assert load_pose("my wave")["bones"]["left_upper_arm"]["quat"] == [0, 0, 0.7071, 0.7071]
    delete_pose("My Wave")
    assert not [p for p in list_poses() if p.yours]
    with pytest.raises(ValueError, match="Did you mean.*kneeling"):
        load_pose("kneelin")

    base = tmp_path / "base.pose.json"
    base.write_text(
        json.dumps({"bones": {"upper_arm": [1, 0, 0], "head": {"dir": [0, 1, 0]}, "left_foot": [0, 0, 1]}})
    )
    child = tmp_path / "child.pose.json"
    child.write_text(
        json.dumps(
            {"base": "base.pose.json", "bones": {"left_upper_arm": [0, 1, 0], "head": None, "foot": None}}
        )
    )
    bones = load_pose(child)["bones"]
    assert bones["left_upper_arm"] == {"dir": [0, 1, 0]} and bones["right_upper_arm"] == {"dir": [-1, 0, 0]}
    assert "head" not in bones and "left_foot" not in bones
    bad = tmp_path / "bad.pose.json"
    bad.write_text(json.dumps({"bones": {"tail": [0, 1, 0]}}))
    with pytest.raises(ValueError, match="unknown body part 'tail'"):
        load_pose(bad)
    loop = tmp_path / "loop.pose.json"
    loop.write_text(json.dumps({"base": "loop.pose.json", "bones": {}}))
    with pytest.raises(ValueError, match="circle"):
        load_pose(loop)


# -- the preprocess step ---------------------------------------------------------------------------
def test_pose_step_runs_first_and_keeps_the_scale(mannequin):
    rest_dims = mannequin.dims()
    lying = apply_preprocess(mannequin, [{"rotate": [0, 90, 0]}, {"pose": "laying-on-back"}])
    assert lying.rig is None and lying.fit_ref is not None
    dims = lying.dims()
    assert dims[1] < 0.3 * rest_dims[1]  # no longer tall…
    assert dims[0] > 0.9 * rest_dims[1]  # …but a body long, along X after the quarter turn
    # `size` still means the standing height: the build is 80 long, not 80 thick
    s = VoxeliseSettings(constraint_axis="y", size=80, multisample=False)
    fitted = fit_mesh(lying, s)
    assert 70 < np.ptp(fitted[:, 0]) < 90 and np.ptp(fitted[:, 1]) < 25
    assert np.allclose(lying.fit_dims()[[0, 2]], rest_dims[[2, 0]], atol=1e-3)  # the reference turned too
    stretched = apply_preprocess(mannequin, [{"pose": {"pose": "laying-on-back", "keep_scale": False}}])
    assert stretched.fit_ref is None and 78 < np.ptp(fit_mesh(stretched, s)[:, 1]) < 80.5

    assert op_pose(mannequin, {"local": {}}) is mannequin  # nothing to do
    same = apply_preprocess(mannequin, [{"pose": {"local": {}, "rig": None}}, "center"])
    assert same.rig is None and same.fit_ref is None
    with pytest.raises(ValueError, match="unknown key"):
        apply_preprocess(mannequin, [{"pose": {"nope": 1}}])
    with pytest.raises(ValueError, match="no pose called"):
        apply_preprocess(mannequin, [{"pose": "moonwalk"}])
    with pytest.raises(ValueError, match="no skeleton"):
        apply_preprocess(replace(mannequin, rig=None), [{"pose": "kneeling"}])


def test_a_pose_follows_the_orientation_that_comes_after_it(mannequin):
    """A Z-up model stood up with swap_yz still stands on its feet after a stock pose."""
    lay_down = axis_angle([1, 0, 0], np.pi / 2)  # Y-up → Z-up, as such a file would store it
    rig = mannequin.rig
    z_up = replace(
        mannequin,
        verts=(mannequin.verts @ lay_down.T).astype(np.float32),
        rig=replace(rig, skeleton=replace(rig.skeleton, positions=rig.skeleton.positions @ lay_down.T)),
    )
    a = apply_preprocess(mannequin, [{"pose": "arms-up"}])
    b = apply_preprocess(z_up, [{"pose": "arms-up"}, "swap_yz"])
    assert np.allclose(a.verts - a.verts.mean(axis=0), b.verts - b.verts.mean(axis=0), atol=2e-3)
    assert a.dims()[1] > 1.1 * mannequin.dims()[1]  # the arms are above the head now


def test_explicit_joint_rotations_bend_the_model(mannequin):
    quarter = mat_to_quat(axis_angle([0, 0, 1], -np.pi / 2))  # the left arm from +X down to -Y
    out = pose_mesh(mannequin, mannequin.rig, {"left_upper_arm": quarter})
    assert out.verts[:, 0].max() < 0.6 * mannequin.verts[:, 0].max()
    assert np.isclose(
        out.verts[:, 0].min(), mannequin.verts[:, 0].min(), atol=1e-4
    )  # the right arm is where it was
    assert out.tris is mannequin.tris


# -- a skeleton for a model without one ------------------------------------------------------------
def test_guess_and_build_a_skeleton_for_a_plain_model(mannequin):
    height = float(mannequin.dims()[1])
    guess = guess_markers(mannequin.verts)
    for name, want in CANONICAL_MARKERS.items():
        assert np.linalg.norm(np.array(guess[name]) - np.array(want) * 1.8) < 0.07 * height, name
    away = guess_markers(mannequin.verts * [-1, 1, -1])  # the same figure facing -Z
    assert away["left_wrist"][0] < 0 < away["right_wrist"][0]

    rig = build_rig(mannequin.verts, mannequin.tris, guess)
    assert rig.source == "placed" and rig.spec == guess and rig.skeleton.roles["left_hand"] >= 0
    assert np.allclose(rig.weights.sum(axis=1), 1.0, atol=1e-5)
    names = rig.skeleton.names
    strongest = np.array(names)[rig.joints[:, 0]]
    left_tip = int(np.argmax(mannequin.verts[:, 0]))
    assert strongest[left_tip] in ("left_hand", "left_lower_arm")
    foot = int(
        np.argmin(mannequin.verts[:, 1] + 10 * (mannequin.verts[:, 0] > 0))
    )  # lowest point, right side
    assert strongest[foot] in ("right_foot", "right_lower_leg")
    crown = int(np.argmax(mannequin.verts[:, 1]))
    assert strongest[crown] in ("head", "neck")
    # the hand, a few centimetres from the hip when the arm hangs down, still belongs to the arm
    plain = replace(mannequin, rig=None)
    posed = apply_preprocess(plain, [{"pose": {"pose": "standing", "rig": guess}}])
    assert posed.verts[:, 0].max() < 0.5 * mannequin.verts[:, 0].max()
    assert abs(posed.dims()[1] - height) < 0.08 * height


# -- studio ----------------------------------------------------------------------------------------
def test_studio_settings_carry_the_pose_into_the_config_and_back():
    base = _base()
    s = settings_from_config(base)
    assert s["pose"] is None and s["rig"] is None and s["pose_keep_scale"] is True
    assert not any(isinstance(op, dict) and "pose" in op for op in settings_to_config(s, base).preprocess)
    s.update(
        pose={"name": "kneeling", "local": {"hips": [0, 0, 0, 1.0]}},
        rig={"hips": [0, 1, 0]},
        pose_keep_scale=False,
        swap_yz=True,
    )
    cfg = settings_to_config(s, base)
    assert cfg.preprocess[0] == {
        "pose": {
            "local": {"hips": [0, 0, 0, 1.0]},
            "name": "kneeling",
            "rig": {"hips": [0, 1, 0]},
            "keep_scale": False,
        }
    }
    back = settings_from_config(cfg)
    assert back["pose"] == s["pose"] and back["rig"] == s["rig"] and back["pose_keep_scale"] is False
    named = Config.from_dict({"preprocess": [{"pose": "kneeling"}]})
    assert settings_from_config(named)["pose"] == {"name": "kneeling", "local": {}, "unresolved": True}


def test_pose_tab_over_http(tmp_path):
    app = App(load_config=_base)
    sid = app.new_model(MANNEQUIN, _base())
    session = app.open[sid].session
    c = Client(app)
    try:
        _wait(lambda: session.blocks is not None)
        api = f"/m/{sid}/api/"
        info = c.json(api + "pose/info")
        assert info["rigged"] and info["source"] == "file" and info["stock"] and len(info["joints"]) == 22
        hand = next(j for j in info["joints"] if j["role"] == "left_hand")
        assert info["joints"][hand["partner"]]["role"] == "right_hand"
        raw = c.get(api + "pose/mesh").read()
        assert raw[:4] == b"SGPM"
        head = json.loads(raw[8 : 8 + struct.unpack_from("<I", raw, 4)[0]])
        assert (
            head["joints"] == 22 and head["triangles"] == session.mesh.triangle_count and not head["thinned"]
        )
        assert {a["name"] for a in head["arrays"]} == {"position", "normal", "uv", "skinIndex", "skinWeight"}
        weights = next(a for a in head["arrays"] if a["name"] == "skinWeight")
        start = 8 + struct.unpack_from("<I", raw, 4)[0] + weights["offset"]
        w = np.frombuffer(raw, dtype=np.uint8, count=weights["length"], offset=start).reshape(-1, 4)
        assert (w.sum(axis=1) == 255).all()  # exact, so the shader's blend does not shrink the model

        lib = c.json(api + "pose/library")
        assert len(lib["poses"]) >= 30 and len(lib["poses"][0]["points"]) == len(lib["names"])
        before = list(session.blocks.dims)
        r = c.post(api + "pose/resolve", {"name": "laying-on-back"})
        assert r["name"] == "laying-on-back" and "left_upper_arm" in r["local"]
        c.post(api + "settings", {"pose": {"name": r["name"], "local": r["local"]}})
        _wait(lambda: not session.is_busy() and list(session.blocks.dims) != before)
        assert session.error is None and session.blocks.dims[1] < before[1] // 2  # lying down now
        assert session.config().preprocess[0]["pose"]["name"] == "laying-on-back"

        saved = c.post(api + "pose/save", {"name": "nap", "local": r["local"]})
        assert Path(saved["path"]).is_file() and saved["name"] == "nap"
        assert any(p["name"] == "nap" and p["yours"] for p in c.json(api + "pose/library")["poses"])
        again = c.post(api + "pose/resolve", {"name": "nap"})["local"]
        assert (
            max(abs(a - b) for k in r["local"] for a, b in zip(r["local"][k], again[k], strict=True)) < 1e-4
        )
        c.post(api + "pose/delete", {"name": "nap"})
        assert not any(p["name"] == "nap" for p in c.json(api + "pose/library")["poses"])
        bad = c.post(api + "pose/resolve", {"name": "moonwalk"})
        assert bad["status"] == 400 and "no pose called" in bad["error"]
    finally:
        c.close()


def test_studio_adds_a_skeleton_to_a_plain_model(tmp_path, mannequin):
    part = {"name": "body", "colour": (0.5, 0.5, 0.5), "verts": mannequin.verts, "tris": mannequin.tris}
    plain = write_skinned_glb(tmp_path / "plain.glb", [part], None)
    s = StudioSession(plain, _base())
    _wait(lambda: s.blocks is not None)
    info = s.pose_info()
    assert (
        info["model"] and not info["rigged"] and [m["id"] for m in info["markers"]][:2] == ["hips", "chest"]
    )
    with pytest.raises(ValueError, match="no skeleton"):
        s.pose_resolve("kneeling")
    spec = s.pose_build_rig(s.pose_guess())
    built = s.mesh.rig
    s.update({"rig": spec})
    _wait(lambda: not s.is_busy())
    assert s.mesh.rig is built  # the settings found the skeleton already made
    info = s.pose_info()
    assert info["rigged"] and info["source"] == "placed" and info["rig"] == spec and info["stock"]
    local = s.pose_resolve("kneeling")["local"]
    before = list(s.blocks.dims)
    s.update({"pose": {"name": "kneeling", "local": local}})
    _wait(lambda: not s.is_busy() and list(s.blocks.dims) != before)
    assert s.error is None
    step = s.config().preprocess[0]["pose"]
    assert step["rig"] == spec and step["local"] == local
    # the saved project reopens posed, skeleton and all
    saved = s.save_project("posed plain")
    from schemgen.userconfig import load_layered

    reopened = settings_from_config(load_layered(saved))
    assert reopened["rig"] == spec and reopened["pose"]["local"] == local
    s.update({"rig": None, "pose": None})  # undo the lot
    _wait(lambda: not s.is_busy() and list(s.blocks.dims) == before)
    assert s.pose_info()["rigged"] is False


def test_a_config_that_names_a_pose_opens_posed_in_the_studio():
    cfg = _base()
    cfg.preprocess = [{"pose": "arms-up"}]
    s = StudioSession(MANNEQUIN, cfg)
    assert s.settings["pose"]["name"] == "arms-up" and "left_upper_arm" in s.settings["pose"]["local"]
    _wait(lambda: s.blocks is not None)
    assert s.error is None and s.blocks.dims[1] > 24  # hands above the head: taller than the size


# -- command line ----------------------------------------------------------------------------------
def test_cli_pose_flag_and_list(tmp_path, capsys):
    out = tmp_path / "kneel"
    rc = cli.main(
        ["convert", str(MANNEQUIN), "-o", str(out), "--pose", "kneeling", "--size", "30", "--palette", "wool",
         "--no-viewer", "-q"]
    )  # fmt: skip
    assert rc == 0
    import litemapy

    region = next(iter(litemapy.Schematic.load(str(out / "kneel.litematic")).regions.values()))
    assert abs(region.height) < 28  # kneeling: shorter than the standing 30
    project = (out / "project.yaml").read_text()
    assert "pose: kneeling" in project
    capsys.readouterr()
    assert cli.main(["pose", "list"]) == 0
    text = capsys.readouterr().out
    assert "kneeling" in text and "Ground" in text and "laying-on-back" in text
    assert cli.main(["pose", "show", "kneeling"]) == 0
    assert '"schemgen-pose"' in capsys.readouterr().out
