"""FBX importer (binary FBX 7.x, the kind Blender, Maya, Unity and most model sites write).

Reads every mesh in the file at the pose it was saved in: polygons (fan-triangulated), UVs,
normals, per-polygon materials and their diffuse colour or texture, placed by the scene's node
transforms. Textures are looked for where the file says, then by name next to the model; ones
packed inside the file are used too. Skeletons and animation are not read."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial

MAGIC = b"Kaydara FBX Binary  \x00"
_ARRAY = {"f": ("<f4", 4), "d": ("<f8", 8), "l": ("<i8", 8), "i": ("<i4", 4), "b": ("<u1", 1)}
DIFFUSE_SLOTS = ("DiffuseColor", "Diffuse", "BaseColor", "base_color", "Maya|baseColor")
_SCALAR = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}


@dataclass
class Node:
    name: str
    props: list[Any]
    children: list[Node] = field(default_factory=list)

    def child(self, name: str) -> Node | None:
        return next((c for c in self.children if c.name == name), None)

    def all(self, name: str) -> list[Node]:
        return [c for c in self.children if c.name == name]

    def value(self, name: str, default: Any = None) -> Any:
        c = self.child(name)
        return c.props[0] if c is not None and c.props else default


# -- the binary file --------------------------------------------------------------------------------
def _read_props(buf: bytes, pos: int, count: int) -> tuple[list[Any], int]:
    props: list[Any] = []
    for _ in range(count):
        t = chr(buf[pos])
        pos += 1
        if t in _SCALAR:
            fmt = _SCALAR[t]
            props.append(struct.unpack_from(fmt, buf, pos)[0])
            pos += struct.calcsize(fmt)
        elif t in _ARRAY:
            n, enc, size = struct.unpack_from("<III", buf, pos)
            pos += 12
            raw = buf[pos : pos + size]
            pos += size
            if enc == 1:
                raw = zlib.decompress(raw)
            dtype, width = _ARRAY[t]
            props.append(np.frombuffer(raw, dtype=dtype, count=n))
        elif t in "SR":
            (n,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            raw = buf[pos : pos + n]
            pos += n
            props.append(raw.decode("utf-8", "replace") if t == "S" else raw)
        else:
            raise ValueError(f"unknown FBX property type {t!r}")
    return props, pos


def _read_node(buf: bytes, pos: int, wide: bool) -> tuple[Node | None, int]:
    head = "<QQQ" if wide else "<III"
    end, nprops, _plen = struct.unpack_from(head, buf, pos)
    pos += struct.calcsize(head)
    nlen = buf[pos]
    pos += 1
    if end == 0:
        return None, pos
    name = buf[pos : pos + nlen].decode("ascii", "replace")
    pos += nlen
    props, pos = _read_props(buf, pos, nprops)
    node = Node(name, props)
    while pos < end:
        child, pos = _read_node(buf, pos, wide)
        if child is None:
            break
        node.children.append(child)
    return node, end


def parse_fbx(data: bytes) -> tuple[int, Node]:
    """(version, root node) of a binary FBX file."""
    if not data.startswith(MAGIC):
        if data[:200].lstrip().startswith((b";", b"FBXHeaderExtension")):
            raise ValueError("this is a text (ASCII) FBX file; save it as binary FBX, or export it as .glb")
        raise ValueError("not an FBX file")
    (version,) = struct.unpack_from("<I", data, 23)
    wide = version >= 7500
    root = Node("", [])
    pos = 27
    while pos < len(data):
        node, pos = _read_node(data, pos, wide)
        if node is None:
            break
        root.children.append(node)
    return version, root


# -- scene ------------------------------------------------------------------------------------------
def _props70(node: Node) -> dict[str, list[Any]]:
    """`Properties70` of an object: name → its values (after the type strings)."""
    p = node.child("Properties70")
    out: dict[str, list[Any]] = {}
    for c in p.all("P") if p is not None else []:
        if c.props:
            out[str(c.props[0])] = list(c.props[4:])
    return out


def _vec(p: dict[str, list[Any]], key: str, default: float) -> np.ndarray[Any, Any]:
    v = p.get(key)
    if not v or len(v) < 3:
        return np.full(3, default, dtype=np.float64)
    return np.array([float(x) for x in v[:3]], dtype=np.float64)


def _euler(deg: np.ndarray[Any, Any], order: int = 0) -> np.ndarray[Any, Any]:
    """FBX Euler angles (degrees) → 4×4; order 0 is XYZ (x applied first)."""
    x, y, z = np.radians(deg)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    seq = {0: "xyz", 1: "xzy", 2: "yzx", 3: "yxz", 4: "zxy", 5: "zyx"}.get(order, "xyz")
    mats = {"x": rx, "y": ry, "z": rz}
    m = np.eye(3)
    for axis in seq:  # first axis applied first: it sits rightmost
        m = mats[axis] @ m
    out = np.eye(4)
    out[:3, :3] = m
    return out


def _translate(t: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def _scale(s: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return np.diag([*s, 1.0])


def _local(p: dict[str, list[Any]]) -> np.ndarray[Any, Any]:
    """A model node's transform relative to its parent (the FBX SDK's formula)."""
    order = int(p.get("RotationOrder", [0])[0] or 0)
    t = _translate(_vec(p, "Lcl Translation", 0.0))
    roff = _translate(_vec(p, "RotationOffset", 0.0))
    rp = _translate(_vec(p, "RotationPivot", 0.0))
    pre = _euler(_vec(p, "PreRotation", 0.0))
    rot = _euler(_vec(p, "Lcl Rotation", 0.0), order)
    post = _euler(_vec(p, "PostRotation", 0.0))
    soff = _translate(_vec(p, "ScalingOffset", 0.0))
    sp = _translate(_vec(p, "ScalingPivot", 0.0))
    s = _scale(_vec(p, "Lcl Scaling", 1.0))
    m: np.ndarray[Any, Any] = (
        t
        @ roff
        @ rp
        @ pre
        @ rot
        @ np.linalg.inv(post)
        @ np.linalg.inv(rp)
        @ soff
        @ sp
        @ s
        @ np.linalg.inv(sp)
    )
    return m


def _geometric(p: dict[str, list[Any]]) -> np.ndarray[Any, Any]:
    """The extra offset applied to a node's own mesh only (not to its children)."""
    m: np.ndarray[Any, Any] = (
        _translate(_vec(p, "GeometricTranslation", 0.0))
        @ _euler(_vec(p, "GeometricRotation", 0.0))
        @ _scale(_vec(p, "GeometricScaling", 1.0))
    )
    return m


def _axis_system(root: Node) -> np.ndarray[Any, Any]:
    """Rotate the file's axes so up is +Y (most files already are)."""
    gs = root.child("GlobalSettings")
    p = _props70(gs) if gs is not None else {}

    def get(key: str, default: int) -> int:
        v = p.get(key)
        return int(v[0]) if v else default

    up, up_sign = get("UpAxis", 1), get("UpAxisSign", 1)
    front, front_sign = get("FrontAxis", 2), get("FrontAxisSign", 1)
    coord, coord_sign = get("CoordAxis", 0), get("CoordAxisSign", 1)
    if (up, front, coord) == (1, 2, 0) and up_sign == front_sign == coord_sign == 1:
        return np.eye(4)
    if len({up, front, coord}) != 3:
        return np.eye(4)
    m = np.zeros((4, 4))
    m[3, 3] = 1.0
    m[0, coord] = coord_sign  # file's right → +X
    m[1, up] = up_sign  # file's up → +Y
    m[2, front] = front_sign  # file's front → +Z
    if np.linalg.det(m[:3, :3]) < 0:  # keep it a rotation: flip depth instead of mirroring
        m[2] *= -1
    return m


# -- per-polygon-vertex layers ---------------------------------------------------------------------
def _layer(elem: Node, data_name: str, index_name: str, width: int, pv_vert: Any, pv_poly: Any) -> Any:
    """Values of a LayerElement* per polygon vertex, shape (n_pv, width); None if unusable."""
    data = elem.value(data_name)
    if data is None:
        return None
    data = np.asarray(data, dtype=np.float64).reshape(-1, width)
    mapping = str(elem.value("MappingInformationType", "ByPolygonVertex"))
    ref = str(elem.value("ReferenceInformationType", "Direct"))
    if mapping == "ByPolygonVertex":
        idx = np.arange(len(pv_vert))
    elif mapping in ("ByVertice", "ByVertex", "ByControlPoint"):
        idx = pv_vert
    elif mapping == "ByPolygon":
        idx = pv_poly
    elif mapping == "AllSame":
        idx = np.zeros(len(pv_vert), dtype=np.int64)
    else:
        return None
    if ref in ("IndexToDirect", "Index"):
        table = elem.value(index_name)
        if table is None:
            return None
        table = np.asarray(table, dtype=np.int64)
        if len(table) == 0 or idx.max(initial=0) >= len(table):
            return None
        idx = table[idx]
    if idx.max(initial=0) >= len(data) or idx.min(initial=0) < 0:
        return None
    return data[idx]


# -- textures ---------------------------------------------------------------------------------------
def _find_texture(names: list[str], model_dir: Path) -> Path | None:
    """Where a texture is: as written (relative or absolute), else by file name near the model."""
    for raw in names:
        if not raw:
            continue
        rel = raw.replace("\\", "/")
        for cand in (model_dir / rel, Path(rel)):
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
    base = {Path(n.replace("\\", "/")).name.lower() for n in names if n}
    base.discard("")
    if not base:
        return None
    for folder in (model_dir, model_dir.parent):
        try:
            for f in sorted(folder.rglob("*"), key=lambda p: len(p.parts)):
                if f.name.lower() in base and f.is_file():
                    return f
        except OSError:
            continue
    return None


def _image(data: bytes) -> np.ndarray[Any, Any] | None:
    try:
        with Image.open(BytesIO(data)) as im:
            return np.asarray(im.convert("RGBA"), dtype=np.uint8)
    except Exception:  # noqa: BLE001 — a broken texture leaves the material its colour
        return None


def _maybe_diffuse(slot: str | None) -> bool:
    if slot is None:
        return True
    s = slot.lower()
    return s.endswith("color") and not s.startswith(("emissive", "specular", "ambient", "reflection"))


# -- loading ----------------------------------------------------------------------------------------
def load_fbx(path: str | Path) -> Mesh:
    path = Path(path)
    version, root = parse_fbx(path.read_bytes())
    if version < 7000:
        raise ValueError(
            f"FBX version {version} is too old to read; re-export it as FBX 2011 or newer, or as .glb"
        )
    objects = root.child("Objects")
    if objects is None:
        raise ValueError(f"{path.name}: no objects in this FBX file")
    nodes: dict[int, Node] = {int(o.props[0]): o for o in objects.children if o.props}
    children: dict[int, list[tuple[int, str | None]]] = {}
    parent_of: dict[int, int] = {}
    model_of: dict[int, int] = {}  # geometry → the model node that places it
    conns = root.child("Connections")
    for c in conns.all("C") if conns is not None else []:
        kind, src, dst = c.props[0], int(c.props[1]), int(c.props[2])
        prop = str(c.props[3]) if kind == "OP" and len(c.props) > 3 else None
        children.setdefault(dst, []).append((src, prop))
        src_node = nodes.get(src)
        if src_node is not None and src_node.name == "Model" and kind == "OO":
            parent_of[src] = dst
        dst_node = nodes.get(dst)
        if src_node is not None and src_node.name == "Geometry" and dst_node is not None:
            if dst_node.name == "Model":
                model_of.setdefault(src, dst)

    def kids(oid: int, kind: str) -> list[tuple[Node, str | None]]:
        return [(nodes[s], p) for s, p in children.get(oid, []) if s in nodes and nodes[s].name == kind]

    def obj_name(n: Node) -> str:
        return str(n.props[1]).split("\x00")[0] if len(n.props) > 1 else ""

    world_cache: dict[int, np.ndarray[Any, Any]] = {}

    def world(mid: int, depth: int = 0) -> np.ndarray[Any, Any]:
        if mid in world_cache:
            return world_cache[mid]
        node = nodes.get(mid)
        if node is None or node.name != "Model" or depth > 256:
            return np.eye(4)
        m = _local(_props70(node))
        parent = parent_of.get(mid)
        if parent is not None and parent != 0:
            m = world(parent, depth + 1) @ m
        world_cache[mid] = m
        return m

    warnings: list[str] = []
    missing: list[str] = []
    model_dir = path.parent
    axes = _axis_system(root)
    materials: dict[str, Material] = {}
    mat_names: list[str] = []
    mat_index: dict[int, int] = {}  # FBX material id → index into mat_names

    def material(mnode: Node) -> int:
        mid = int(mnode.props[0])
        if mid in mat_index:
            return mat_index[mid]
        p = _props70(mnode)
        col = p.get("DiffuseColor") or p.get("Diffuse") or [0.8, 0.8, 0.8]
        colour = np.array([*(float(x) for x in col[:3]), 1.0], dtype=np.float32)
        opacity = p.get("Opacity")
        if opacity:
            colour[3] = float(np.clip(opacity[0], 0.0, 1.0))
        mat: Material = SolidMaterial(np.clip(colour, 0.0, 1.0))
        textures = kids(mid, "Texture")
        tex = next((t for t, prop in textures if prop in DIFFUSE_SLOTS), None)
        if tex is None:  # an unnamed or unusual colour slot; never a normal, emission or shine map
            tex = next((t for t, prop in textures if _maybe_diffuse(prop)), None)
        if tex is not None:
            tid = int(tex.props[0])
            image = None
            for video, _ in kids(tid, "Video"):
                content = video.value("Content")
                if isinstance(content, bytes) and content:
                    image = _image(content)
                    if image is not None:
                        break
            names = [str(tex.value("RelativeFilename", "")), str(tex.value("FileName", ""))]
            if image is None:
                found = _find_texture(names, model_dir)
                if found is not None:
                    image = _image(found.read_bytes())
                    if image is None:
                        warnings.append(f"could not read texture {found.name}")
                else:
                    want = next((n for n in names if n), "")
                    if want:
                        missing.append(Path(want.replace("\\", "/")).name)
            if image is not None:
                mat = TexturedMaterial(image=image)
        name = obj_name(mnode) or f"material {len(mat_names)}"
        while name in materials:
            name += "_"
        materials[name] = mat
        mat_names.append(name)
        mat_index[mid] = len(mat_names) - 1
        return mat_index[mid]

    all_verts: list[F32] = []
    all_tris: list[np.ndarray[Any, Any]] = []
    all_uvs: list[F32] = []
    all_nrm: list[F32] = []
    all_mat: list[np.ndarray[Any, Any]] = []
    any_uv = any_nrm = False
    offset = 0
    default_mat = -1
    for gid, geom in nodes.items():
        if geom.name != "Geometry" or len(geom.props) < 3 or geom.props[2] != "Mesh":
            continue
        verts = geom.value("Vertices")
        pvi = geom.value("PolygonVertexIndex")
        if verts is None or pvi is None or len(pvi) < 3:
            continue
        verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        pvi = np.asarray(pvi, dtype=np.int64)
        ends = np.flatnonzero(pvi < 0)
        if len(ends) == 0:
            continue
        pvi = pvi[: ends[-1] + 1]
        pv_vert = np.where(pvi < 0, ~pvi, pvi)
        if pv_vert.max(initial=0) >= len(verts):
            warnings.append(f"{obj_name(geom) or 'a mesh'}: bad vertex indices; skipped")
            continue
        starts = np.concatenate([[0], ends[:-1] + 1])
        sizes = ends - starts + 1
        pv_poly = np.repeat(np.arange(len(starts)), sizes)
        # fan triangulation: polygon (s, s+1, …, e) → (s, s+i, s+i+1)
        ntri = np.maximum(sizes - 2, 0)
        poly_of_tri = np.repeat(np.arange(len(starts)), ntri)
        first = np.cumsum(ntri) - ntri
        i = np.arange(int(ntri.sum())) - np.repeat(first, ntri) + 1
        s = starts[poly_of_tri]
        corners = np.stack([s, s + i, s + i + 1], axis=1)  # polygon-vertex positions
        if len(corners) == 0:
            continue

        model_id = model_of.get(gid)
        if model_id is not None:
            m = axes @ world(model_id) @ _geometric(_props70(nodes[model_id]))
            mats = [material(mn) for mn, _ in kids(model_id, "Material")]
        else:
            m = axes
            mats = []
        v = verts @ m[:3, :3].T + m[:3, 3]

        tri_mat = np.zeros(len(corners), dtype=np.int64)
        lm = geom.child("LayerElementMaterial")
        if mats:
            per_poly = None
            if lm is not None:
                raw = lm.value("Materials")
                mapping = str(lm.value("MappingInformationType", "AllSame"))
                if raw is not None and len(raw):
                    raw = np.asarray(raw, dtype=np.int64)
                    by_poly = mapping == "ByPolygon" and len(raw) >= len(starts)
                    per_poly = raw if by_poly else np.full(len(starts), raw[0])
            local = per_poly[poly_of_tri] if per_poly is not None else np.zeros(len(corners), dtype=np.int64)
            local = np.clip(local, 0, len(mats) - 1)
            tri_mat = np.asarray(mats, dtype=np.int64)[local]
        else:
            if default_mat < 0:
                materials["default"] = SolidMaterial(np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32))
                mat_names.append("default")
                default_mat = len(mat_names) - 1
            tri_mat[:] = default_mat

        uv = None
        luv = geom.child("LayerElementUV")
        if luv is not None:
            uv = _layer(luv, "UV", "UVIndex", 2, pv_vert, pv_poly)
        nrm = None
        ln = geom.child("LayerElementNormal")
        if ln is not None:
            nrm = _layer(ln, "Normals", "NormalsIndex", 3, pv_vert, pv_poly)
            if nrm is not None:
                nm = np.linalg.inv(m[:3, :3]).T
                nrm = nrm @ nm.T
                length = np.linalg.norm(nrm, axis=1, keepdims=True)
                length[length == 0] = 1.0
                nrm = nrm / length

        all_verts.append(v[pv_vert].astype(np.float32))  # one vertex per polygon corner
        all_tris.append(corners + offset)
        all_mat.append(tri_mat.astype(np.int32))
        if uv is not None:
            any_uv = True
            all_uvs.append(uv[corners].astype(np.float32))
        else:
            all_uvs.append(np.zeros((len(corners), 3, 2), dtype=np.float32))
        if nrm is not None:
            any_nrm = True
            all_nrm.append(nrm[corners].astype(np.float32))
        else:
            all_nrm.append(np.full((len(corners), 3, 3), np.nan, dtype=np.float32))
        offset += len(pv_vert)

    if not all_tris:
        raise ValueError(f"{path.name}: no polygon meshes in this FBX file")
    tri_mat_all = np.concatenate(all_mat)
    # toon models (VRoid, MMD conversions) draw their black lines with an "outline" copy of the
    # body pushed slightly outwards; voxelised, that copy would hide the whole model
    shells = [i for i, n in enumerate(mat_names) if "outline" in n.lower()]
    keep = ~np.isin(tri_mat_all, shells)
    if shells and keep.any() and not keep.all():
        warnings.append(f"left out the toon outline shell ({int((~keep).sum()):,} triangles)")
        all_tris = [np.concatenate(all_tris)[keep]]
        all_uvs = [np.concatenate(all_uvs)[keep]]
        all_nrm = [np.concatenate(all_nrm)[keep]]
        tri_mat_all = tri_mat_all[keep]
        remap = np.full(len(mat_names), -1, dtype=np.int64)
        kept = [i for i in range(len(mat_names)) if i not in shells]
        remap[kept] = np.arange(len(kept))
        tri_mat_all = remap[tri_mat_all].astype(np.int32)
        for i in shells:
            materials.pop(mat_names[i], None)
        mat_names = [mat_names[i] for i in kept]
    tri_nrm = None
    if any_nrm:
        tri_nrm = np.concatenate(all_nrm)
        bad = ~np.isfinite(tri_nrm).all(axis=(1, 2))
        if bad.any():  # parts without normals: their face normal
            tv = np.concatenate(all_verts)[np.concatenate(all_tris)[bad]].astype(np.float64)
            fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
            ln_ = np.linalg.norm(fn, axis=1, keepdims=True)
            ln_[ln_ == 0] = 1.0
            tri_nrm[bad] = np.repeat((fn / ln_)[:, None, :], 3, axis=1)
    return Mesh(
        verts=np.concatenate(all_verts),
        tris=np.concatenate(all_tris).astype(np.int32),
        tri_material=tri_mat_all,
        material_names=mat_names,
        materials=materials,
        tri_uvs=np.concatenate(all_uvs) if any_uv else None,
        tri_normals=tri_nrm,
        warnings=warnings,
        missing_files=list(dict.fromkeys(missing)),
    )
