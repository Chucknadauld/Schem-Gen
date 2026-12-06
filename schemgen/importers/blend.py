"""`.blend` files without Blender: the visible mesh objects of the file's scene, as Blender shows them.

Reads the file with `blendfile.BlendFile` (any Blender from 2.8 to 5.x, whatever Blender is installed
or not) and rebuilds what the viewport shows:

- every visible mesh object of the active scene / view layer, in world space (Y-up like the rest of
  Schem Gen: Blender's Z-up turned the way its glTF exporter turns it);
- shape keys at their current values, then the modifiers that change the shape the most for a
  statue — **Mirror** and **Armature** (the posed character) — in stack order. Other modifiers are
  skipped and named in a warning (Subdivision and friends barely matter at block scale);
- one material per material slot: the image (packed in the file, beside it, or where it was made)
  or the colour that reaches the material output's Surface, followed through mix shaders, colour
  nodes and node groups; texture alpha wired to the shader's Alpha becomes transparency.

Not read: curves / text / metaballs, collection instances, geometry nodes, linked libraries.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from .._types import F32
from ..mesh import MAGENTA, Material, Mesh, SolidMaterial, TexturedMaterial, Transparency
from .blendfile import BlendError, BlendFile, Block, Item

# Base.flag bits (DNA_layer_types.h)
BASE_VISIBLE_DEFAULT_VIEWPORT = 1 << 6
BASE_HIDDEN = 1 << 8
OB_HIDE_VIEWPORT = 1 << 0  # Object.restrictflag
OB_MESH = 1
NODE_DO_OUTPUT = 1 << 6
NODE_MUTED = 1 << 9
BONE_NO_DEFORM = 1 << 22
MOD_REALTIME = 1 << 0
ARM_DEF_VGROUP = 1 << 0
KEYBLOCK_MUTE = 1 << 0
KEY_RELATIVE = 1
# 5.0 AttributeStorage: data_type / domain codes
ATTR_INT32, ATTR_FLOAT2, ATTR_FLOAT3 = 3, 6, 7
DOMAIN_POINT, DOMAIN_FACE, DOMAIN_CORNER = 0, 2, 3
# CustomData layer types (DNA_customdata_types.h)
CD_MVERT, CD_MDEFORMVERT, CD_MLOOPUV, CD_MPOLY, CD_MLOOP = 0, 2, 16, 25, 26
CD_PROP_INT32, CD_PROP_FLOAT3, CD_PROP_FLOAT2 = 11, 48, 49

# Modifiers that don't move a statue's surface enough to mention at block scale.
QUIET_MODIFIERS = {
    "SubsurfModifierData",
    "MultiresModifierData",
    "TriangulateModifierData",
    "WeightedNormalModifierData",
    "NormalEditModifierData",
    "EdgeSplitModifierData",
    "DataTransferModifierData",
    "SmoothModifierData",
    "CorrectiveSmoothModifierData",
    "LaplacianSmoothModifierData",
    "WeldModifierData",
    "DecimateModifierData",
    "UVProjectModifierData",
    "UVWarpModifierData",
    "CollisionModifierData",
    "WeightVGEditModifierData",
    "WeightVGMixModifierData",
    "WeightVGProximityModifierData",
}


@dataclass
class Geometry:
    """One object's mesh in its own space, as the modifier stack sees it."""

    verts: np.ndarray[Any, Any]  # (V,3) float64
    corner_vert: np.ndarray[Any, Any]  # (C,) int64
    face_start: np.ndarray[Any, Any]  # (F,) int64
    face_size: np.ndarray[Any, Any]  # (F,) int64
    face_mat: np.ndarray[Any, Any]  # (F,) int64 slot index
    corner_uv: np.ndarray[Any, Any] | None  # (C,2) float32
    # vertex groups as COO: vertex index, group index, weight
    w_vert: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0, np.int64))
    w_group: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0, np.int64))
    w_weight: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros(0, np.float64))
    groups: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# small maths
def _mat4(rows: Any) -> np.ndarray[Any, Any]:
    """A DNA float[4][4] (column-major: [3] is the translation) as a normal 4×4 matrix."""
    return np.asarray(rows, dtype=np.float64).reshape(4, 4).T


def _axis_rot(axis: int, angle: float) -> np.ndarray[Any, Any]:
    c, s = np.cos(angle), np.sin(angle)
    m = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


_EULER_ORDERS = {1: "XYZ", 2: "XZY", 3: "YXZ", 4: "YZX", 5: "ZXY", 6: "ZYX"}


def _euler(rot: Any, mode: int) -> np.ndarray[Any, Any]:
    order = _EULER_ORDERS.get(mode, "XYZ")
    m = np.eye(3)
    for letter in order:  # the first letter is applied first
        k = "XYZ".index(letter)
        m = _axis_rot(k, float(rot[k])) @ m
    return m


def _quat(q: Any) -> np.ndarray[Any, Any]:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _axis_angle(axis: Any, angle: float) -> np.ndarray[Any, Any]:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0:
        return np.eye(3)
    x, y, z = a / n
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def _qmul(a: Any, b: Any) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _transform(m: np.ndarray[Any, Any], v: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = v @ m[:3, :3].T + m[:3, 3]
    return out


def _linear_to_srgb(c: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    c = np.clip(c, 0.0, 1.0)
    out: np.ndarray[Any, Any] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return out


def _flip_name(name: str) -> str:
    """Blender's mirror name swap: "hand.L" ↔ "hand.R", "Left" ↔ "Right", …"""
    swap = {"L": "R", "R": "L", "l": "r", "r": "l"}
    m = re.search(r"([._\- ])([LlRr])$", name)
    if m:
        return name[: m.start(2)] + swap[m[2]] + name[m.end(2) :]
    m = re.match(r"^([LlRr])([._\- ])", name)
    if m:
        return swap[m[1]] + name[1:]
    for a, b in (("Left", "Right"), ("left", "right"), ("LEFT", "RIGHT")):
        if a in name:
            return name.replace(a, b)
        if b in name:
            return name.replace(b, a)
    return name


# --------------------------------------------------------------------------------------------
class BlendScene:
    def __init__(self, bf: BlendFile) -> None:
        self.bf = bf
        self.warnings: list[str] = []
        self.missing: list[str] = []
        self._world: dict[int, np.ndarray[Any, Any]] = {}
        self._materials: dict[int, tuple[str, Material]] = {}
        self._images: dict[int, np.ndarray[Any, Any] | None] = {}
        self._file_index: dict[str, str] | None = None
        self._by_offset: dict[int, Block] | None = None
        self._attr_types: dict[int, int] = {}
        self._skipped: dict[str, int] = {}
        self._alpha_linked = False

    # -- the scene and what's visible --------------------------------------------------------
    def scene_and_layer(self) -> tuple[Item, Item | None]:
        bf = self.bf
        scene: Item | None = None
        layer_name = ""
        wm = next(bf.find(b"WM\0\0"), None)
        if wm is not None:
            for win in bf.list_base(bf.item(wm), "windows"):
                scene = win.deref("scene")
                layer_name = str(win.get("view_layer_name", ""))
                if scene is not None:
                    break
        if scene is None:
            first = next(bf.find(b"SC\0\0"), None)
            if first is None:
                raise BlendError(f"{bf.path.name} has no scene")
            scene = bf.item(first)
        layers = list(bf.list_base(scene, "view_layers")) if scene.has("view_layers") else []
        layer = next((v for v in layers if v.get("name") == layer_name), layers[0] if layers else None)
        return scene, layer

    def visible_objects(self) -> list[Item]:
        bf = self.bf
        scene, layer = self.scene_and_layer()
        out: list[Item] = []
        if layer is not None:
            for base in bf.list_base(layer, "object_bases"):
                ob = base.deref("object")
                if ob is None:
                    continue
                flag = int(base.get("flag", 0))
                if flag & BASE_HIDDEN or not flag & BASE_VISIBLE_DEFAULT_VIEWPORT:
                    continue
                if int(ob.get("restrictflag", 0)) & OB_HIDE_VIEWPORT:
                    continue
                out.append(ob)
            if out:
                return out
        # no view layer (2.7x) or nothing flagged visible: every object not hidden
        for block in bf.find(b"OB\0\0"):
            ob = bf.item(block)
            if not int(ob.get("restrictflag", 0)) & OB_HIDE_VIEWPORT:
                out.append(ob)
        return out

    # -- transforms ----------------------------------------------------------------------------
    def world(self, ob: Item, depth: int = 0) -> np.ndarray[Any, Any]:
        key = ob.offset
        if key in self._world:
            return self._world[key]
        if ob.has("obmat"):  # saved world matrix (up to 4.x), constraints and drivers included
            m = _mat4(ob.get("obmat"))
        elif ob.has("object_to_world"):
            m = _mat4(ob.get("object_to_world"))
        else:  # 5.0 keeps only the parts
            m = self._basis(ob)
            parent = ob.deref("parent")
            if parent is not None and depth < 64:
                pm = self.world(parent, depth + 1)
                if int(ob.get("partype", 0)) == 7:  # bone parent: the bone's tail, posed
                    bone = self._pose_channel(parent, str(ob.get("parsubstr", "")))
                    if bone is not None:
                        b = _mat4(bone.get("pose_mat"))
                        b[:3, 3] = bone.get("pose_tail")
                        pm = pm @ b
                m = pm @ _mat4(ob.get("parentinv")) @ m
        self._world[key] = m
        return m

    def _basis(self, ob: Item) -> np.ndarray[Any, Any]:
        mode = int(ob.get("rotmode", 1))
        if mode == 0:
            r = _quat(_qmul(ob.get("dquat", [1, 0, 0, 0]), ob.get("quat")))
        elif mode == -1:
            r = _axis_angle(ob.get("drotAxis", [0, 1, 0]), float(ob.get("drotAngle", 0))) @ _axis_angle(
                ob.get("rotAxis"), float(ob.get("rotAngle"))
            )
        else:
            r = _euler(ob.get("drot", [0, 0, 0]), mode) @ _euler(ob.get("rot"), mode)
        scale = np.asarray(ob.get("size"), dtype=np.float64) * np.asarray(ob.get("dscale", [1, 1, 1]))
        m = np.eye(4)
        m[:3, :3] = r * scale
        m[:3, 3] = np.asarray(ob.get("loc"), dtype=np.float64) + np.asarray(ob.get("dloc", [0, 0, 0]))
        return m

    def _pose_channel(self, arm_ob: Item, name: str) -> Item | None:
        pose = arm_ob.deref("pose")
        if pose is None:
            return None
        return next((c for c in self.bf.list_base(pose, "chanbase") if c.get("name") == name), None)

    # -- geometry ------------------------------------------------------------------------------
    def geometry(self, me: Item) -> Geometry | None:
        bf = self.bf
        nv = int(me.first("totvert", "verts_num", default=0))
        nl = int(me.first("totloop", "corners_num", default=0))
        nf = int(me.first("totpoly", "faces_num", default=0))
        if nv == 0 or nf == 0:
            return None
        attrs = self._attributes(me)
        layers = {k: self._layers(me, k) for k in ("vdata", "pdata", "ldata")}

        def layer(kind: str, ltype: int, name: str | None = None) -> Item | None:
            for lay in layers[kind]:
                if int(lay.get("type")) == ltype and (name is None or lay.get("name") == name):
                    return lay
            return None

        # positions
        verts = None
        if ("position", DOMAIN_POINT) in attrs:
            verts = bf.array(attrs["position", DOMAIN_POINT], "<f4", nv * 3, me.owner)
        if verts is None and (lay := layer("vdata", CD_PROP_FLOAT3, "position")) is not None:
            verts = bf.array(lay.ptr("data"), "<f4", nv * 3, me.owner)
        if verts is None and (lay := layer("vdata", CD_MVERT)) is not None:
            mv = bf.struct_array(lay.ptr("data"), "MVert", nv, me.owner)
            verts = None if mv is None else np.asarray(mv["co"], dtype=np.float32).ravel()
        if verts is None and me.ptr("mvert"):
            mv = bf.struct_array(me.ptr("mvert"), "MVert", nv, me.owner)
            verts = None if mv is None else np.asarray(mv["co"], dtype=np.float32).ravel()
        if verts is None:
            return None
        v = verts.reshape(-1, 3).astype(np.float64)

        # faces → corners
        corner_vert = face_start = face_size = face_mat = None
        if (".corner_vert", DOMAIN_CORNER) in attrs:
            corner_vert = bf.array(attrs[".corner_vert", DOMAIN_CORNER], "<i4", nl, me.owner)
        if corner_vert is None and (lay := layer("ldata", CD_PROP_INT32, ".corner_vert")) is not None:
            corner_vert = bf.array(lay.ptr("data"), "<i4", nl, me.owner)
        if me.ptr("poly_offset_indices") or me.ptr("face_offset_indices"):
            ptr = me.ptr("poly_offset_indices") or me.ptr("face_offset_indices")
            offs = bf.array(ptr, "<i4", nf + 1, me.owner)
            if offs is not None:
                face_start = offs[:-1].astype(np.int64)
                face_size = np.diff(offs).astype(np.int64)
        if face_start is None or corner_vert is None:  # MPoly / MLoop (before 3.6)
            lay = layer("pdata", CD_MPOLY)
            ptr = lay.ptr("data") if lay is not None else me.ptr("mpoly")
            mp = bf.struct_array(ptr, "MPoly", nf, me.owner)
            lay = layer("ldata", CD_MLOOP)
            ptr = lay.ptr("data") if lay is not None else me.ptr("mloop")
            ml = bf.struct_array(ptr, "MLoop", nl, me.owner)
            if mp is None or ml is None:
                return None
            face_start = np.asarray(mp["loopstart"], dtype=np.int64)
            face_size = np.asarray(mp["totloop"], dtype=np.int64)
            corner_vert = np.asarray(ml["v"], dtype=np.int64)
            face_mat = np.asarray(mp["mat_nr"], dtype=np.int64)
        if ("material_index", DOMAIN_FACE) in attrs:
            face_mat = bf.array(attrs["material_index", DOMAIN_FACE], "<i4", nf, me.owner)
        elif (lay := layer("pdata", CD_PROP_INT32, "material_index")) is not None:
            face_mat = bf.array(lay.ptr("data"), "<i4", nf, me.owner)
        if face_mat is None:
            face_mat = np.zeros(nf, dtype=np.int64)
        corner_vert = np.asarray(corner_vert, dtype=np.int64)

        # UVs: the active map
        uv = None
        uv_name = me.get("active_uv_map_attribute")
        uv_name = self._string(uv_name, me.owner) if isinstance(uv_name, int) else uv_name
        cands = [
            k
            for k, t in attrs.items()
            if k[1] == DOMAIN_CORNER and self._attr_types.get(t, -1) == ATTR_FLOAT2
        ]
        if cands:
            pick = next((k for k in cands if k[0] == uv_name), None) or next(
                (k for k in cands if not k[0].startswith(".")), cands[0]
            )
            uv = bf.array(attrs[pick], "<f4", nl * 2, me.owner)
        if uv is None:
            uvs = [lay for lay in layers["ldata"] if int(lay.get("type")) in (CD_PROP_FLOAT2, CD_MLOOPUV)]
            uvs = [lay for lay in uvs if not str(lay.get("name", "")).startswith(".")]
            if uvs:
                active = int(uvs[0].get("active", 0))
                lay = uvs[active] if 0 <= active < len(uvs) else uvs[0]
                if int(lay.get("type")) == CD_PROP_FLOAT2:
                    uv = bf.array(lay.ptr("data"), "<f4", nl * 2, me.owner)
                else:
                    arr = bf.struct_array(lay.ptr("data"), "MLoopUV", nl, me.owner)
                    uv = None if arr is None else np.asarray(arr["uv"], dtype=np.float32).ravel()
        g = Geometry(
            v,
            corner_vert,
            np.asarray(face_start, dtype=np.int64),
            np.asarray(face_size, dtype=np.int64),
            np.asarray(face_mat, dtype=np.int64),
            None if uv is None else uv.reshape(-1, 2).astype(np.float32),
        )
        ok = (g.face_size >= 3) & (g.face_start + g.face_size <= len(corner_vert))
        if not ok.all():
            g.face_start, g.face_size, g.face_mat = g.face_start[ok], g.face_size[ok], g.face_mat[ok]
        if len(corner_vert) and (corner_vert.max() >= nv or corner_vert.min() < 0):
            return None
        self._vertex_groups(me, g, nv, layer("vdata", CD_MDEFORMVERT))
        self._shape_keys(me, g)
        return g

    def _string(self, address: int, owner: int) -> str:
        block = self.bf.deref(address, owner)
        if block is None:
            return ""
        return self.bf.bytes_of(block).split(b"\0", 1)[0].decode("utf-8", "replace")

    def _attributes(self, me: Item) -> dict[tuple[str, int], int]:
        """5.0 AttributeStorage: (name, domain) → address of the values; type kept for UVs."""
        out: dict[tuple[str, int], int] = {}
        if not me.has("attribute_storage"):
            return out
        bf = self.bf
        st = me.sub("attribute_storage")
        block = bf.deref(st.ptr("dna_attributes"), me.owner)
        if block is None:
            return out
        size = bf.structs[bf.struct_index["Attribute"]].size
        for k in range(min(int(st.get("dna_attributes_num", 0)), block.size // size)):
            a = bf.item(block, k, "Attribute")
            if int(a.get("storage_type", 0)) != 0:  # a single value for all, not an array
                continue
            arr = a.deref("data", "AttributeArray")
            if arr is None:
                continue
            data = arr.ptr("data")
            out[self._string(a.ptr("name"), me.owner), int(a.get("domain"))] = data
            self._attr_types[data] = int(a.get("data_type"))
        return out

    def _layers(self, me: Item, kind: str) -> list[Item]:
        if not me.has(kind):
            return []
        cd = me.sub(kind)
        block = self.bf.deref(cd.ptr("layers"), me.owner)
        if block is None:
            return []
        size = self.bf.structs[self.bf.struct_index["CustomDataLayer"]].size
        n = min(int(cd.get("totlayer", 0)), block.size // size)
        return [self.bf.item(block, k, "CustomDataLayer") for k in range(n)]

    def _vertex_groups(self, me: Item, g: Geometry, nv: int, lay: Item | None) -> None:
        bf = self.bf
        ptr = lay.ptr("data") if lay is not None else me.ptr("dvert")
        block = bf.deref(ptr, me.owner)
        if block is None:
            return
        g.groups = (
            [str(d.get("name")) for d in bf.list_base(me, "vertex_group_names")]
            if me.has("vertex_group_names")
            else []
        )
        st = bf.structs[bf.struct_index["MDeformVert"]]
        n = min(nv, block.size // st.size)
        dw_off, tw_off = st.fields["dw"].offset, st.fields["totweight"].offset
        base = block.offset
        pt = bf.dt(bf.ptr_fmt[1])
        rec = np.dtype(
            cast(
                Any,
                {
                    "names": ["dw", "tw"],
                    "formats": [pt, bf.dt("i4")],
                    "offsets": [dw_off, tw_off],
                    "itemsize": st.size,
                },
            )
        )
        arr = np.frombuffer(bf.data, dtype=rec, count=n, offset=base)
        wst = bf.structs[bf.struct_index["MDeformWeight"]]
        wrec = np.dtype(
            cast(
                Any,
                {
                    "names": ["g", "w"],
                    "formats": [bf.dt("i4"), bf.dt("f4")],
                    "offsets": [wst.fields["def_nr"].offset, wst.fields["weight"].offset],
                    "itemsize": wst.size,
                },
            )
        )
        verts, groups, weights = [], [], []
        # weights are usually written as one block per vertex, one after the other
        for i in np.nonzero(arr["tw"] > 0)[0]:
            b = bf.deref(int(arr["dw"][i]), me.owner)
            if b is None:
                continue
            t = min(int(arr["tw"][i]), b.size // wst.size)
            w = np.frombuffer(bf.data, dtype=wrec, count=t, offset=b.offset)
            verts.append(np.full(t, i, dtype=np.int64))
            groups.append(w["g"].astype(np.int64))
            weights.append(w["w"].astype(np.float64))
        if verts:
            g.w_vert, g.w_group, g.w_weight = (
                np.concatenate(verts),
                np.concatenate(groups),
                np.concatenate(weights),
            )

    def _shape_keys(self, me: Item, g: Geometry) -> None:
        bf = self.bf
        key = me.deref("key")
        if key is None or int(key.get("type", KEY_RELATIVE)) != KEY_RELATIVE:
            return
        blocks = list(bf.list_base(key, "block"))
        nv = len(g.verts)

        def data(kb: Item) -> np.ndarray[Any, Any] | None:
            a = bf.array(kb.ptr("data"), "<f4", nv * 3, kb.owner)
            return (
                None if a is None or int(kb.get("totelem", 0)) != nv else a.reshape(-1, 3).astype(np.float64)
            )

        delta = np.zeros_like(g.verts)
        used = False
        for i, kb in enumerate(blocks):
            value = float(kb.get("curval", 0.0))
            if i == 0 or value == 0.0 or int(kb.get("flag", 0)) & KEYBLOCK_MUTE:
                continue
            rel = int(kb.get("relative", 0))
            this = data(kb)
            ref = data(blocks[rel]) if 0 <= rel < len(blocks) else None
            if this is None or ref is None:
                continue
            d = (this - ref) * value
            vg = str(kb.get("vgroup", ""))
            if vg and vg in g.groups:  # limited to a vertex group
                gi = g.groups.index(vg)
                wv = np.zeros(nv)
                sel = g.w_group == gi
                wv[g.w_vert[sel]] = g.w_weight[sel]
                d *= wv[:, None]
            delta += d
            used = True
        if used:
            g.verts = g.verts + delta

    # -- modifiers -----------------------------------------------------------------------------
    def apply_modifiers(self, ob: Item, g: Geometry) -> Geometry:
        bf = self.bf
        skipped: dict[str, int] = {}
        for md in bf.list_base(ob, "modifiers", "ModifierData"):
            block = self._block_at(md.offset)
            kind = bf.structs[block.sdna].name if block is not None else "ModifierData"
            if not int(md.get("mode", 0)) & MOD_REALTIME:
                continue
            full = bf.item(block) if block is not None else md
            if kind == "MirrorModifierData":
                g = self._mirror(ob, full, g)
            elif kind == "ArmatureModifierData":
                g = self._armature(ob, full, g)
            elif kind not in QUIET_MODIFIERS:
                label = kind.removesuffix("ModifierData") or "?"
                skipped[label] = skipped.get(label, 0) + 1
        for label, n in skipped.items():
            self._skipped[label] = self._skipped.get(label, 0) + n
        return g

    def _block_at(self, offset: int) -> Block | None:
        """The block whose data starts at `offset` (to learn a struct's real type or address)."""
        if self._by_offset is None:
            self._by_offset = {b.offset: b for b in self.bf.blocks}
        return self._by_offset.get(offset)

    def _mirror(self, ob: Item, md: Item, g: Geometry) -> Geometry:
        # MOD_MIR_AXIS_X/Y/Z are flag bits 3-5 (`axis` is a deprecated field left at 0)
        axes = [k for k in range(3) if int(md.get("flag", 0)) & (1 << (3 + k))]
        if not axes and int(md.get("axis", 0)):
            axes = [k for k in range(3) if int(md.get("axis")) & (1 << k)]
        mirror_ob = md.deref("mirror_ob")
        for k in axes:
            flip = np.eye(4)
            flip[k, k] = -1
            if mirror_ob is not None:
                ow, mw = self.world(ob), self.world(mirror_ob)
                m = np.linalg.inv(ow) @ mw @ flip @ np.linalg.inv(mw) @ ow
            else:
                m = flip
            nv = len(g.verts)
            starts = g.face_start + len(g.corner_vert)
            # reversed corner order per face keeps the copy facing outwards
            order = _reverse_corners(g.face_start, g.face_size)
            flipped = [_flip_name(n) for n in g.groups]
            remap = np.array(
                [g.groups.index(n) if n in g.groups else i for i, n in enumerate(flipped)], dtype=np.int64
            )
            g = Geometry(
                np.concatenate([g.verts, _transform(m, g.verts)]),
                np.concatenate([g.corner_vert, g.corner_vert[order] + nv]),
                np.concatenate([g.face_start, starts]),
                np.concatenate([g.face_size, g.face_size]),
                np.concatenate([g.face_mat, g.face_mat]),
                None if g.corner_uv is None else np.concatenate([g.corner_uv, g.corner_uv[order]]),
                np.concatenate([g.w_vert, g.w_vert + nv]),
                np.concatenate([g.w_group, remap[g.w_group] if len(remap) else g.w_group]),
                np.concatenate([g.w_weight, g.w_weight]),
                g.groups,
            )
        return g

    def _armature(self, ob: Item, md: Item, g: Geometry) -> Geometry:
        arm_ob = md.deref("object")
        if (
            arm_ob is None
            or not len(g.w_vert)
            or not int(md.get("deformflag", ARM_DEF_VGROUP)) & ARM_DEF_VGROUP
        ):
            return g
        pose = arm_ob.deref("pose")
        arm = arm_ob.deref("data")
        if pose is None or arm is None:
            return g
        bones: dict[str, Item] = {}
        stack = list(self.bf.list_base(arm, "bonebase"))
        while stack:
            b = stack.pop()
            bones[str(b.get("name"))] = b
            stack.extend(self.bf.list_base(b, "childbase"))
        deform: dict[str, np.ndarray[Any, Any]] = {}
        for ch in self.bf.list_base(pose, "chanbase"):
            name = str(ch.get("name"))
            bone = bones.get(name)
            if bone is None or int(bone.get("flag", 0)) & BONE_NO_DEFORM:
                continue
            deform[name] = _mat4(ch.get("pose_mat")) @ np.linalg.inv(_mat4(bone.get("arm_mat")))
        if not deform:
            return g
        pre = np.linalg.inv(self.world(arm_ob)) @ self.world(ob)
        post = np.linalg.inv(pre)
        va = _transform(pre, g.verts)
        acc = np.zeros_like(va)
        total = np.zeros(len(va))
        for gi, name in enumerate(g.groups):
            mat = deform.get(name)
            if mat is None:
                continue
            sel = (g.w_group == gi) & (g.w_weight > 0)
            if not sel.any():
                continue
            idx, w = g.w_vert[sel], g.w_weight[sel]
            np.add.at(acc, idx, _transform(mat, va[idx]) * w[:, None])
            np.add.at(total, idx, w)
        moved = total > 1e-4
        out = va.copy()
        out[moved] = acc[moved] / total[moved, None]
        g.verts = _transform(post, out)
        return g

    # -- materials -------------------------------------------------------------------------------
    def slot_materials(self, ob: Item, me: Item) -> list[Item | None]:
        bf = self.bf
        n = max(int(ob.get("totcol", 0)), int(me.get("totcol", 0)))
        if n == 0:
            return []

        def pointers(owner: Item, count: int) -> list[int]:
            block = bf.deref(owner.ptr("mat"), owner.owner)
            if block is None or count == 0:
                return [0] * n
            k = min(count, block.size // bf.ptr_size)
            vals = np.frombuffer(bf.data, dtype=bf.dt(bf.ptr_fmt[1]), count=k, offset=block.offset).tolist()
            return [int(x) for x in vals] + [0] * (n - k)

        mesh_mats = pointers(me, int(me.get("totcol", 0)))
        ob_mats = pointers(ob, int(ob.get("totcol", 0)))
        bits_block = bf.deref(ob.ptr("matbits"), ob.owner)
        bits = bf.bytes_of(bits_block) if bits_block is not None else b""
        out: list[Item | None] = []
        for i in range(n):
            use_ob = i < len(bits) and bits[i] != 0
            addr = ob_mats[i] if use_ob else mesh_mats[i]
            out.append(bf.at(addr) if addr else None)
        return out

    def material(self, ma: Item | None) -> tuple[str, Material]:
        if ma is None:
            return "Material", SolidMaterial(np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32))
        key = ma.offset
        if key not in self._materials:
            self._materials[key] = (ma.id_name, self._make_material(ma))
        return self._materials[key]

    def _make_material(self, ma: Item) -> Material:
        diffuse = np.array([ma.get("r", 0.8), ma.get("g", 0.8), ma.get("b", 0.8), ma.get("a", 1.0)])
        found: tuple[str, Any] | None = None
        alpha = False
        tree = ma.deref("nodetree")
        if tree is not None and int(ma.get("use_nodes", 1)):
            found, alpha = self._surface(tree)
        if found is not None and found[0] == "image":
            node, interp = found[1]
            pixels = self._image(node.deref("id"))
            if pixels is not None:
                return TexturedMaterial(
                    image=pixels,
                    interpolation="nearest" if interp == 0 else "linear",
                    extension="repeat",
                    transparency=Transparency("diffuse_alpha") if alpha else Transparency(),
                )
        rgba = (
            np.asarray(found[1], dtype=np.float64) if found is not None and found[0] == "colour" else diffuse
        )
        colour = np.concatenate([_linear_to_srgb(rgba[:3]), [1.0]]).astype(np.float32)
        return SolidMaterial(colour)

    # node trees: follow the Surface input back to an image or a colour
    def _tree(self, tree: Item) -> tuple[list[Item], dict[int, tuple[Item, Item]]]:
        bf = self.bf
        nodes = list(bf.list_base(tree, "nodes", "bNode"))
        links: dict[int, tuple[Item, Item]] = {}
        for ln in bf.list_base(tree, "links", "bNodeLink"):
            if int(ln.get("flag", 0)) & (1 << 3):  # NODE_LINK_MUTED
                continue
            frm, sock, to = (
                ln.deref("fromnode", "bNode"),
                ln.deref("fromsock", "bNodeSocket"),
                ln.ptr("tosock"),
            )
            if frm is not None and sock is not None and to:
                links[to] = (frm, sock)
        return nodes, links

    def _surface(self, tree: Item) -> tuple[tuple[str, Any] | None, bool]:
        self._alpha_linked = False
        nodes, links = self._tree(tree)
        outputs = [n for n in nodes if n.get("idname") == "ShaderNodeOutputMaterial"]
        outputs.sort(key=lambda n: not int(n.get("flag", 0)) & NODE_DO_OUTPUT)
        for out in outputs:
            surface = next(
                (
                    s
                    for s in self.bf.list_base(out, "inputs", "bNodeSocket")
                    if s.get("identifier") == "Surface"
                ),
                None,
            )
            if surface is None:
                continue
            ctx = _TreeCtx(tree, nodes, links, None)
            found = self._follow(ctx, surface, 0, set())
            if found is not None:
                return found, self._alpha_linked
        return None, False

    def _address(self, item: Item) -> int:
        b = self._block_at(item.offset)
        return b.old if b is not None else 0

    def _follow(
        self, ctx: _TreeCtx, socket: Item, depth: int, seen: set[tuple[int, int]]
    ) -> tuple[str, Any] | None:
        """What feeds an input socket: ("image", (tex node, interpolation)) or ("colour", rgba)."""
        if depth > 40:
            return None
        src = ctx.links.get(self._address(socket))
        if src is None:
            value = self._default_rgba(socket)
            return ("colour", value) if value is not None else None
        node, out_sock = src
        if (node.offset, out_sock.offset) in seen:
            return None
        seen = seen | {(node.offset, out_sock.offset)}
        idname = str(node.get("idname"))
        if int(node.get("flag", 0)) & NODE_MUTED:
            idname = "muted"
        if idname == "ShaderNodeTexImage":
            if node.deref("id") is None:
                return None
            storage = node.deref("storage", "NodeTexImage")
            interp = int(storage.get("interpolation", 0)) if storage is not None else 0
            return ("image", (node, 0 if interp == 1 else 1))  # 1 = Closest
        if idname == "ShaderNodeRGB":
            value = self._default_rgba(out_sock)
            return ("colour", value) if value is not None else None
        if idname == "NodeGroupInput" and ctx.parent is not None:
            outer, group_node = ctx.parent
            ident = out_sock.get("identifier")
            sock = next(
                (
                    s
                    for s in self.bf.list_base(group_node, "inputs", "bNodeSocket")
                    if s.get("identifier") == ident
                ),
                None,
            )
            return self._follow(outer, sock, depth + 1, seen) if sock is not None else None
        if idname in ("ShaderNodeGroup", "NodeGroup") and node.deref("id") is not None:
            inner_tree = node.deref("id")
            assert inner_tree is not None
            nodes, links = self._tree(inner_tree)
            inner = _TreeCtx(inner_tree, nodes, links, (ctx, node))
            gouts = [n for n in nodes if n.get("idname") == "NodeGroupOutput"]
            gouts.sort(key=lambda n: not int(n.get("flag", 0)) & NODE_DO_OUTPUT)
            ident = out_sock.get("identifier")
            for gout in gouts:
                sock = next(
                    (
                        s
                        for s in self.bf.list_base(gout, "inputs", "bNodeSocket")
                        if s.get("identifier") == ident
                    ),
                    None,
                )
                if sock is not None:
                    return self._follow(inner, sock, depth + 1, seen)
            return None
        inputs = list(self.bf.list_base(node, "inputs", "bNodeSocket"))
        order = [
            "Base Color",
            "Color",
            "Diffuse",
            "Diffuse Color",
            "Albedo",
            "Color1",
            "A",
            "Image",
            "Shader",
            "Texture",
            "Col",
            "Color2",
            "B",
        ]
        ranked = sorted(inputs, key=lambda s: order.index(s.get("name")) if s.get("name") in order else 99)
        first_colour = None
        for s in ranked:
            if self._address(s) not in ctx.links and s.get("name") not in order[:7]:
                continue
            got = self._follow(ctx, s, depth + 1, seen)
            if got is None:
                continue
            if got[0] == "image":
                alpha = next((a for a in inputs if a.get("name") == "Alpha"), None)
                if alpha is not None and self._address(alpha) in ctx.links:
                    self._alpha_linked = True
                return got
            if first_colour is None:
                first_colour = got
        return first_colour

    def _default_rgba(self, socket: Item) -> np.ndarray[Any, Any] | None:
        block = self.bf.deref(socket.ptr("default_value"), socket.owner)
        if block is None or self.bf.structs[block.sdna].name != "bNodeSocketValueRGBA":
            return None
        return np.asarray(self.bf.item(block).get("value"), dtype=np.float64)

    # images
    def _image(self, im: Item | None) -> np.ndarray[Any, Any] | None:
        if im is None:
            return None
        if im.offset in self._images:
            return self._images[im.offset]
        pixels = self._read_image(im)
        self._images[im.offset] = pixels
        return pixels

    def _read_image(self, im: Item) -> np.ndarray[Any, Any] | None:
        bf = self.bf
        packed = None
        if im.has("packedfiles"):
            for ipf in bf.list_base(im, "packedfiles", "ImagePackedFile"):
                packed = ipf.deref("packedfile", "PackedFile")
                if packed is not None:
                    break
        if packed is None:
            packed = im.deref("packedfile", "PackedFile")
        name = str(im.first("name", "filepath", default=""))
        if packed is not None:
            block = bf.deref(packed.ptr("data"), packed.owner)
            if block is not None:
                raw = bf.bytes_of(block)[: int(packed.get("size", block.size))]
                try:
                    with Image.open(io.BytesIO(raw)) as img:
                        return np.asarray(img.convert("RGBA"), dtype=np.uint8)
                except Exception as exc:  # noqa: BLE001
                    self.warnings.append(f"could not read the packed image {im.id_name!r} ({exc})")
                    return None
        if not name:
            return None
        path = self._find_file(name)
        if path is None:
            written = name.replace("\\", "/")
            rel = (
                written[2:]
                if written.startswith("//") and ".." not in written
                else written.rsplit("/", 1)[-1]
            )
            self.missing.append(rel)
            return None
        try:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGBA"), dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001
            self.warnings.append(f"could not read texture {Path(path).name} ({exc})")
            return None

    def _find_file(self, name: str) -> str | None:
        base = self.bf.path.parent.resolve()
        written = name.replace("\\", "/")
        if written.startswith("//"):
            direct = base / written[2:]
        else:
            direct = Path(written)
        try:
            if direct.is_file():
                return str(direct)
        except OSError:
            pass
        if self._file_index is None:  # textures may sit beside the file instead of where they were made
            self._file_index = {}
            for root, dirs, files in os.walk(base):
                if root[len(str(base)) :].count(os.sep) >= 3:
                    dirs[:] = []
                for f in files:
                    self._file_index.setdefault(f.lower(), os.path.join(root, f))
                if len(self._file_index) > 20000:
                    break
        return self._file_index.get(written.rsplit("/", 1)[-1].lower())


@dataclass
class _TreeCtx:
    tree: Item
    nodes: list[Item]
    links: dict[int, tuple[Item, Item]]
    parent: tuple[_TreeCtx, Item] | None  # (outer tree, the group node) inside a node group


def _reverse_corners(start: np.ndarray[Any, Any], size: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Corner indices with each face's corners in reverse order (same face starts)."""
    total = int(size.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    face_of = np.repeat(np.arange(len(size)), size)
    pos = np.arange(total) - np.repeat(np.cumsum(size) - size, size)
    out: np.ndarray[Any, Any] = start[face_of] + size[face_of] - 1 - pos
    return out


def _fan(
    start: np.ndarray[Any, Any], size: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Fan triangles of polygons: (T,3) corner indices and the face of each triangle."""
    n = np.maximum(size - 2, 0)
    face = np.repeat(np.arange(len(size)), n)
    k = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    s = start[face]
    tri = np.stack([s, s + k + 1, s + k + 2], axis=1)
    return tri, face


def load_blend(path: str | Path) -> Mesh:
    """The visible mesh objects of a .blend file as one Mesh (Y-up)."""
    path = Path(path)
    bf = BlendFile(path)
    scene = BlendScene(bf)
    objects = [ob for ob in scene.visible_objects() if int(ob.get("type", -1)) == OB_MESH]
    verts_out: list[F32] = []
    tris_out: list[np.ndarray[Any, Any]] = []
    uvs_out: list[np.ndarray[Any, Any]] = []
    mats_out: list[np.ndarray[Any, Any]] = []
    names: list[str] = []
    materials: dict[str, Material] = {}
    by_key: dict[int, int] = {}
    any_uv = False
    offset = 0
    other = 0
    for ob in objects:
        me = ob.deref("data")
        if me is None:
            continue
        g = scene.geometry(me)
        if g is None:
            continue
        g = scene.apply_modifiers(ob, g)
        world = scene.world(ob)
        v = _transform(world, g.verts)
        if np.linalg.det(world[:3, :3]) < 0:  # mirrored by a negative scale: keep faces outwards
            order = _reverse_corners(g.face_start, g.face_size)
            g.corner_vert = g.corner_vert[order]
            if g.corner_uv is not None:
                g.corner_uv = g.corner_uv[order]
        tri_c, tri_f = _fan(g.face_start, g.face_size)
        if not len(tri_c):
            continue
        slots = scene.slot_materials(ob, me)
        slot_ids = []
        for ma in slots or [None]:
            key = ma.offset if ma is not None else -1
            if key not in by_key:
                name, mat = scene.material(ma)
                unique = name
                k = 1
                while unique in materials:
                    k += 1
                    unique = f"{name}.{k}"
                materials[unique] = mat
                names.append(unique)
                by_key[key] = len(names) - 1
            slot_ids.append(by_key[key])
        slot_arr = np.asarray(slot_ids, dtype=np.int32)
        fm = np.clip(g.face_mat[tri_f], 0, len(slot_arr) - 1)
        verts_out.append(v.astype(np.float32))
        tris_out.append(g.corner_vert[tri_c] + offset)
        mats_out.append(slot_arr[fm])
        if g.corner_uv is not None:
            any_uv = True
            uvs_out.append(g.corner_uv[tri_c])
        else:
            uvs_out.append(np.zeros((len(tri_c), 3, 2), dtype=np.float32))
        offset += len(v)
    for block in bf.find(b"OB\0\0"):
        if int(bf.item(block).get("type", -1)) in (2, 3, 4, 5, 13, 14):  # curve/surface/text/meta…
            other += 1
    if not verts_out:
        if other:
            raise ValueError(
                f"{path.name} has no visible mesh objects (only curves / text / other kinds this reader "
                "can't turn into a surface): convert them to meshes in Blender (Object > Convert > Mesh), "
                "or export the model as .glb"
            )
        raise ValueError(f"{path.name} has no visible mesh objects")
    verts = np.concatenate(verts_out)
    verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1).astype(np.float32)  # Z-up → Y-up
    warnings = list(scene.warnings)
    if scene._skipped:
        listed = ", ".join(f"{k} ×{n}" if n > 1 else k for k, n in sorted(scene._skipped.items()))
        warnings.append(
            f"opened without Blender; these modifiers were not applied, so the shape may differ: {listed}"
        )
    # materials whose image was missing: their colour, not magenta, until the file is found
    for name, mat in list(materials.items()):
        if isinstance(mat, SolidMaterial) and not np.isfinite(mat.colour).all():
            materials[name] = SolidMaterial(MAGENTA.copy(), needs_attention=True)
    return Mesh(
        verts=verts,
        tris=np.concatenate(tris_out).astype(np.int32),
        tri_material=np.concatenate(mats_out).astype(np.int32),
        material_names=names,
        materials=materials,
        tri_uvs=np.concatenate(uvs_out).astype(np.float32) if any_uv else None,
        warnings=warnings,
        missing_files=list(dict.fromkeys(scene.missing)),
    )
