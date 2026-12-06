"""Collada (`.dae`) importer: SketchUp / 3D Warehouse, Blender, Maya, Cinema 4D exports.

Reads the visual scene's node tree (matrix / translate / rotate / scale), its geometries (also the
ones under skin controllers, at their bind pose), triangles / polylists / polygons / strips /
fans, and each material's diffuse colour or texture; vertex colours tint their triangles. A Z-up
or X-up file is turned to stand Y-up. `.zae` (a zipped Collada) is unpacked like any archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .fbx import _find_texture
from .trimesh_generic import colours_to_materials

GREY = (0.8, 0.8, 0.8, 1.0)


def _strip(root: ET.Element) -> ET.Element:
    """Drop XML namespaces (COLLADA 1.4 and 1.5 differ only there for what is read here)."""
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.rsplit("}", 1)[1]
    return root


def _floats(text: str | None) -> np.ndarray[Any, Any]:
    if not text or not text.strip():
        return np.zeros(0, dtype=np.float64)
    try:
        return np.array(text.split(), dtype=np.float64)
    except ValueError:  # exporters run in a comma-decimal locale write "1,5"
        return np.array(text.replace(",", ".").split(), dtype=np.float64)


def _ints(text: str | None) -> np.ndarray[Any, Any]:
    if not text or not text.strip():
        return np.zeros(0, dtype=np.int64)
    return np.array(text.split(), dtype=np.int64)


def _ref(url: str | None) -> str:
    return (url or "").lstrip("#")


def _node_matrix(node: ET.Element) -> np.ndarray[Any, Any]:
    m = np.eye(4)
    for t in node:
        tag = t.tag
        v = _floats(t.text)
        step = np.eye(4)
        if tag == "matrix" and len(v) == 16:
            step = v.reshape(4, 4)
        elif tag == "translate" and len(v) >= 3:
            step[:3, 3] = v[:3]
        elif tag == "scale" and len(v) >= 3:
            step = np.diag([v[0], v[1], v[2], 1.0])
        elif tag == "rotate" and len(v) >= 4:
            axis = v[:3]
            n = np.linalg.norm(axis)
            if n == 0:
                continue
            x, y, z = axis / n
            a = np.radians(v[3])
            c, s, k = np.cos(a), np.sin(a), 1 - np.cos(a)
            step[:3, :3] = [
                [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
            ]
        else:
            continue
        m = m @ step
    return m


class _Doc:
    def __init__(self, root: ET.Element, model_dir: Path, warnings: list[str], missing: list[str]):
        self.root = root
        self.dir = model_dir
        self.warnings = warnings
        self.missing = missing
        self.ids: dict[str, ET.Element] = {}
        for el in root.iter():
            i = el.get("id")
            if i is not None:
                self.ids.setdefault(i, el)
        self.images: dict[str, np.ndarray[Any, Any] | None] = {}
        self.materials: dict[str, tuple[str, Any]] = {}  # material id → ("solid", rgba) | ("tex", path)

    # -- materials ----------------------------------------------------------------------------------
    def image_path(self, image_id: str) -> str | None:
        img = self.ids.get(image_id)
        if img is None:
            return None
        init = img.find(".//init_from")
        if init is None:
            return None
        ref = init.find("ref")  # COLLADA 1.5
        text = (ref.text if ref is not None else init.text) or ""
        text = unquote(text.strip())
        for prefix in ("file:///", "file://"):
            if text.lower().startswith(prefix):
                text = text[len(prefix) :]
                if len(text) > 2 and text[1] != ":" and not text.startswith("/"):
                    text = "/" + text
                break
        return text or None

    def image(self, path: str) -> np.ndarray[Any, Any] | None:
        if path in self.images:
            return self.images[path]
        found = _find_texture([path], self.dir)
        arr = None
        if found is None:
            self.missing.append(Path(path.replace("\\", "/")).name)
        else:
            try:
                with Image.open(found) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            except Exception:  # noqa: BLE001
                self.warnings.append(f"could not read texture {found.name}")
        self.images[path] = arr
        return arr

    def material(self, mat_id: str) -> tuple[str, Any]:
        if mat_id in self.materials:
            return self.materials[mat_id]
        out: tuple[str, Any] = ("solid", GREY)
        mat = self.ids.get(mat_id)
        ie = mat.find("instance_effect") if mat is not None else None
        effect = self.ids.get(_ref(ie.get("url"))) if ie is not None else None
        if effect is not None:
            diffuse = None
            for shader in ("phong", "lambert", "blinn", "constant"):
                tech = effect.find(f".//technique/{shader}")
                if tech is not None:
                    diffuse = tech.find("diffuse")
                    if diffuse is None:
                        diffuse = tech.find("emission")
                    break
            if diffuse is not None:
                tex = diffuse.find("texture")
                col = diffuse.find("color")
                if tex is not None:
                    image_id = self._sampler_image(effect, str(tex.get("texture", "")))
                    path = self.image_path(image_id) if image_id else None
                    if path:
                        out = ("tex", path)
                elif col is not None:
                    v = _floats(col.text)
                    if len(v) >= 3:
                        a = float(v[3]) if len(v) >= 4 else 1.0
                        out = ("solid", (float(v[0]), float(v[1]), float(v[2]), a))
        self.materials[mat_id] = out
        return out

    def _sampler_image(self, effect: ET.Element, sampler: str) -> str | None:
        """texture="sampler" → newparam sampler2D → surface → image id (or the image directly)."""
        if sampler in self.ids and self.ids[sampler].tag == "image":
            return sampler
        params = {p.get("sid"): p for p in effect.iter("newparam")}
        p = params.get(sampler)
        if p is None:
            return sampler if sampler in self.ids else None
        s2d = p.find("sampler2D")
        if s2d is not None:
            inst = s2d.find("instance_image")  # COLLADA 1.5
            if inst is not None:
                return _ref(inst.get("url"))
            src = s2d.find("source")
            if src is not None and src.text:
                surf = params.get(src.text.strip())
                init = surf.find(".//init_from") if surf is not None else None
                if init is not None and init.text:
                    return init.text.strip()
        surf_init = p.find(".//init_from")
        return surf_init.text.strip() if surf_init is not None and surf_init.text else None


def _source(doc: _Doc, sid: str) -> np.ndarray[Any, Any] | None:
    src = doc.ids.get(sid)
    if src is None:
        return None
    if src.tag == "vertices":  # its POSITION input
        inp = next((i for i in src.findall("input") if i.get("semantic") == "POSITION"), None)
        return _source(doc, _ref(inp.get("source"))) if inp is not None else None
    arr = src.find("float_array")
    acc = src.find(".//accessor")
    if arr is None:
        return None
    data = _floats(arr.text)
    stride = int(acc.get("stride", "1")) if acc is not None else 1
    if stride <= 0 or len(data) < stride:
        return None
    return data[: len(data) // stride * stride].reshape(-1, stride)


def _primitive_tris(prim: ET.Element, nin: int) -> np.ndarray[Any, Any]:
    """Index rows (n_corners, nin) of a primitive, fan / strip triangulated → (n_tris*3, nin)."""
    tag = prim.tag
    if tag in ("triangles", "polylist"):
        idx = _ints(prim.findtext("p"))
        if len(idx) % nin:
            idx = idx[: len(idx) // nin * nin]
        rows = idx.reshape(-1, nin)
        if tag == "triangles":
            return rows[: len(rows) // 3 * 3]
        counts = _ints(prim.findtext("vcount"))
        polys = np.split(rows, np.cumsum(counts)[:-1]) if len(counts) else []
        out = [p[[0, i, i + 1]] for p in polys if len(p) >= 3 for i in range(1, len(p) - 1)]
        return np.concatenate(out) if out else np.zeros((0, nin), dtype=np.int64)
    out_rows: list[np.ndarray[Any, Any]] = []
    for p in prim.findall("p"):
        rows = _ints(p.text)
        rows = rows[: len(rows) // nin * nin].reshape(-1, nin)
        if len(rows) < 3:
            continue
        if tag in ("polygons", "trifans"):
            out_rows += [rows[[0, i, i + 1]] for i in range(1, len(rows) - 1)]
        elif tag == "tristrips":
            out_rows += [
                rows[[i, i + 1, i + 2]] if i % 2 == 0 else rows[[i + 1, i, i + 2]]
                for i in range(len(rows) - 2)
            ]
    return np.concatenate(out_rows) if out_rows else np.zeros((0, nin), dtype=np.int64)


def load_dae(path: str | Path) -> Mesh:
    path = Path(path)
    try:
        root = _strip(ET.parse(path).getroot())
    except ET.ParseError as exc:
        raise ValueError(f"{path.name} is not a readable Collada file ({exc})") from exc
    warnings: list[str] = []
    missing: list[str] = []
    doc = _Doc(root, path.parent, warnings, missing)

    up = (root.findtext("asset/up_axis") or "Y_UP").strip().upper()
    axes = np.eye(4)
    if up == "Z_UP":
        axes[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    elif up == "X_UP":
        axes[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]

    verts_out: list[F32] = []
    uv_out: list[F32] = []
    col_out: list[F32] = []
    key_out: list[np.ndarray[Any, Any]] = []  # per triangle: index into keys
    keys: list[tuple[str, Any]] = []
    key_index: dict[tuple[str, Any], int] = {}
    has_col: list[np.ndarray[Any, Any]] = []

    def add_geometry(geom: ET.Element, m: np.ndarray[Any, Any], binding: dict[str, str]) -> None:
        mesh = geom.find("mesh")
        if mesh is None:
            return
        for prim in mesh:
            if prim.tag not in ("triangles", "polylist", "polygons", "trifans", "tristrips"):
                continue
            inputs = prim.findall("input")
            if not inputs:
                continue
            nin = max(int(i.get("offset", "0")) for i in inputs) + 1
            rows = _primitive_tris(prim, nin)
            if not len(rows):
                continue
            pos = uv = col = None
            pos_off = uv_off = col_off = 0
            for i in inputs:
                sem, off = i.get("semantic"), int(i.get("offset", "0"))
                src = _ref(i.get("source"))
                if sem == "VERTEX":
                    pos, pos_off = _source(doc, src), off
                    vel = doc.ids.get(src)
                    for vi in vel.findall("input") if vel is not None else []:
                        if vi.get("semantic") == "COLOR" and col is None:
                            col, col_off = _source(doc, _ref(vi.get("source"))), off
                        if vi.get("semantic") == "TEXCOORD" and uv is None:
                            uv, uv_off = _source(doc, _ref(vi.get("source"))), off
                elif sem == "TEXCOORD" and (uv is None or i.get("set", "0") == "0"):
                    uv, uv_off = _source(doc, src), off
                elif sem == "COLOR" and col is None:
                    col, col_off = _source(doc, src), off
            if pos is None or pos.shape[1] < 3:
                continue
            pi = rows[:, pos_off]
            ok = (pi >= 0) & (pi < len(pos))
            if uv is not None:
                ok &= (rows[:, uv_off] >= 0) & (rows[:, uv_off] < len(uv))
            if col is not None:
                ok &= (rows[:, col_off] >= 0) & (rows[:, col_off] < len(col))
            ok = ok.reshape(-1, 3).all(axis=1)
            rows = rows.reshape(-1, 3, nin)[ok].reshape(-1, nin)
            if not len(rows):
                continue
            p = pos[rows[:, pos_off], :3] @ m[:3, :3].T + m[:3, 3]
            n_tri = len(rows) // 3
            symbol = prim.get("material") or ""
            if not symbol and len(binding) == 1:  # unnamed, but the instance binds just one
                symbol = next(iter(binding))
            mat_id = binding.get(symbol, symbol)
            kind, value = doc.material(mat_id) if mat_id else ("solid", GREY)
            if kind == "tex" and (uv is None or doc.image(str(value)) is None):
                kind, value = "solid", GREY
            key = (kind, value)
            if key not in key_index:
                key_index[key] = len(keys)
                keys.append(key)
            verts_out.append(p.astype(np.float32))
            if uv is not None and kind == "tex":
                uv_out.append(uv[rows[:, uv_off], :2].astype(np.float32).reshape(-1, 3, 2))
            else:
                uv_out.append(np.zeros((n_tri, 3, 2), dtype=np.float32))
            if col is not None and kind == "solid":
                c = col[rows[:, col_off]]
                c4 = np.ones((len(c), 4))
                c4[:, : min(4, c.shape[1])] = c[:, :4]
                tint = np.array(value, dtype=np.float64)
                col_out.append((np.clip(c4, 0, 1) * tint).astype(np.float32).reshape(-1, 3, 4))
                has_col.append(np.ones(n_tri, dtype=bool))
            else:
                col_out.append(np.zeros((n_tri, 3, 4), dtype=np.float32))
                has_col.append(np.zeros(n_tri, dtype=bool))
            key_out.append(np.full(n_tri, key_index[key], dtype=np.int64))

    def bindings(inst: ET.Element) -> dict[str, str]:
        return {
            str(im.get("symbol")): _ref(im.get("target"))
            for im in inst.iter("instance_material")
            if im.get("symbol") is not None
        }

    def walk(node: ET.Element, parent: np.ndarray[Any, Any], depth: int = 0) -> None:
        if depth > 64:
            return
        m = parent @ _node_matrix(node)
        for child in node:
            if child.tag == "instance_geometry":
                g = doc.ids.get(_ref(child.get("url")))
                if g is not None:
                    add_geometry(g, m, bindings(child))
            elif child.tag == "instance_controller":
                ctrl = doc.ids.get(_ref(child.get("url")))
                skin = ctrl.find("skin") if ctrl is not None else None
                if skin is None:
                    continue
                g = doc.ids.get(_ref(skin.get("source")))
                bsm = _floats(skin.findtext("bind_shape_matrix"))
                shape = bsm.reshape(4, 4) if len(bsm) == 16 else np.eye(4)
                if g is not None:  # bind pose: the mesh where the rig was made
                    add_geometry(g, m @ shape, bindings(child))
            elif child.tag == "instance_node":
                target = doc.ids.get(_ref(child.get("url")))
                if target is not None:
                    walk(target, m, depth + 1)
            elif child.tag == "node":
                walk(child, m, depth + 1)

    scene_ref = root.find("scene/instance_visual_scene")
    scene = doc.ids.get(_ref(scene_ref.get("url"))) if scene_ref is not None else None
    if scene is None:
        scene = root.find("library_visual_scenes/visual_scene")
    if scene is not None:
        for node in scene.findall("node"):
            walk(node, axes)
    if not verts_out:  # no scene: every geometry as it is
        for g in root.iter("geometry"):
            add_geometry(g, axes, {})
    if not verts_out:
        raise ValueError(f"{path.name}: no triangles in this Collada file")
    return _assemble(doc, keys, verts_out, uv_out, col_out, has_col, key_out, warnings, missing)


def _assemble(
    doc: _Doc,
    keys: list[tuple[str, Any]],
    verts_out: list[F32],
    uv_out: list[F32],
    col_out: list[F32],
    has_col: list[np.ndarray[Any, Any]],
    key_out: list[np.ndarray[Any, Any]],
    warnings: list[str],
    missing: list[str],
) -> Mesh:
    verts = np.concatenate(verts_out)
    n = len(verts) // 3
    tris = np.arange(n * 3, dtype=np.int32).reshape(n, 3)
    uvs = np.concatenate(uv_out)
    cols = np.concatenate(col_out)
    coloured = np.concatenate(has_col)
    key = np.concatenate(key_out)
    names: list[str] = []
    materials: dict[str, Material] = {}
    tri_mat = np.zeros(n, dtype=np.int32)
    any_uv = False
    for k, (kind, value) in enumerate(keys):
        sel = (key == k) & ~coloured
        if not sel.any():
            continue
        if kind == "tex":
            name = Path(str(value).replace("\\", "/")).name or f"texture {k}"
            img = doc.image(value)
            materials[name] = (
                TexturedMaterial(image=img) if img is not None else SolidMaterial(np.array(GREY, np.float32))
            )
            any_uv = any_uv or img is not None
        else:
            name = "#" + "".join(f"{int(round(c * 255)):02X}" for c in value[:3])
            materials[name] = SolidMaterial(np.array(value, dtype=np.float32))
        if name not in names:
            names.append(name)
        tri_mat[sel] = names.index(name)
    if coloured.any():
        cn, cm, ct, cu = colours_to_materials(cols[coloured], label="vertex colours")
        for nme in cn:
            if nme in materials:  # a flat vertex colour equal to a material colour: same block
                continue
            materials[nme] = cm[nme]
        names += [nm for nm in cn if nm not in names]
        tri_mat[coloured] = [names.index(cn[i]) for i in ct]
        if cu is not None:
            uvs[coloured] = cu
            any_uv = True
    return Mesh(
        verts=verts,
        tris=tris,
        tri_material=tri_mat,
        material_names=names,
        materials=materials,
        tri_uvs=uvs if any_uv else None,
        warnings=warnings,
        missing_files=list(dict.fromkeys(missing)),
    )
