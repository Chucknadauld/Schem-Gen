"""3MF importer (the 3-D printing format: a zip of XML), with its colours.

Colours come from, in order of precedence per triangle:
- slicer paint (Bambu Studio / OrcaSlicer `paint_color`, PrusaSlicer `mmu_segmentation`): the
  filament each painted triangle prints in, coloured with the project's filament colours;
- 3MF materials on the triangle: base materials, colour groups (a colour per corner), textures;
- the filament chosen for the part / object in the slicer, then the object's own 3MF material.

A painted triangle split into finer paint takes the colour covering most of it. 3MF is Z-up
(the print bed); it comes in standing up (Y-up)."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .._types import F32
from ..mesh import Material, Mesh, SolidMaterial, TexturedMaterial
from .obj import bake_vertex_colours

ROOT_RELS = "_rels/.rels"
DEFAULT_MODEL = "3D/3dmodel.model"
GREY = (0.8, 0.8, 0.8, 1.0)
MAX_SOLIDS = 64  # more distinct triangle colours than this are baked into one texture
Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _attr(el: ET.Element, name: str, default: str | None = None) -> str | None:
    """An attribute by local name, whatever namespace it is in (`p:path`, `slic3rpe:…`)."""
    v = el.get(name)
    if v is not None:
        return v
    for k, val in el.attrib.items():
        if _local(k) == name:
            return val
    return default


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def _child(el: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in el if _local(c.tag) == name), None)


def _colour(text: str | None) -> tuple[float, float, float, float] | None:
    """`#RRGGBB` / `#RRGGBBAA` → RGBA 0..1."""
    if not text:
        return None
    s = text.strip().strip('"').lstrip("#")
    if len(s) not in (6, 8) or not all(c in "0123456789abcdefABCDEF" for c in s):
        return None
    vals = [int(s[i : i + 2], 16) / 255.0 for i in range(0, len(s), 2)]
    if len(vals) == 3:
        vals.append(1.0)
    return (vals[0], vals[1], vals[2], vals[3])


def _matrix(text: str | None) -> np.ndarray[Any, Any]:
    """3MF `transform` (12 numbers, row-vector convention) → 4×4 for column vectors."""
    m = np.eye(4)
    if not text:
        return m
    v = [float(x) for x in text.split()]
    if len(v) != 12:
        return m
    a = np.array(v).reshape(4, 3)  # rows: m0*, m1*, m2*, m3* (translation)
    m[:3, :3] = a[:3].T
    m[:3, 3] = a[3]
    return m


# -- slicer paint -----------------------------------------------------------------------------------
def paint_state(code: str) -> int:
    """The filament a painted triangle mostly prints in (0 = the part's own), from the hex string
    PrusaSlicer / Bambu Studio store: a tree of subdivided triangles, read from the string's end."""
    bits: list[int] = []
    for ch in reversed(code.strip()):
        try:
            d = int(ch, 16)
        except ValueError:
            return 0
        bits.extend((d >> i) & 1 for i in range(4))
    pos = 0

    def nibble() -> int:
        nonlocal pos
        if pos + 4 > len(bits):
            raise IndexError
        n = bits[pos] | bits[pos + 1] << 1 | bits[pos + 2] << 2 | bits[pos + 3] << 3
        pos += 4
        return n

    weights: dict[int, float] = {}
    stack: list[float] = [1.0]
    try:
        while stack:
            w = stack.pop()
            code_ = nibble()
            split = code_ & 0b11
            if split:
                kids = split + 1
                stack.extend([w / kids] * kids)
                continue
            state = code_ >> 2
            if state == 3:
                n = nibble()
                state = 3 + n
                while n == 15:
                    n = nibble()
                    state += n
            weights[state] = weights.get(state, 0.0) + w
    except IndexError:
        pass
    if not weights:
        return 0
    return max(weights, key=lambda s: weights[s])


# -- slicer settings --------------------------------------------------------------------------------
@dataclass
class _Slicer:
    filament: list[tuple[float, float, float, float]] = field(default_factory=list)
    object_extruder: dict[str, int] = field(default_factory=dict)  # object id → filament (1-based)
    part_extruder: dict[tuple[str, str], int] = field(default_factory=dict)  # (object, part id)
    part_kind: dict[tuple[str, str], str] = field(default_factory=dict)
    # PrusaSlicer: triangle ranges of an object's mesh → (filament, volume type)
    volumes: dict[str, list[tuple[int, int, int, str]]] = field(default_factory=dict)


def _read_slicer(zf: zipfile.ZipFile) -> _Slicer:
    out = _Slicer()
    names = {n.lower(): n for n in zf.namelist()}

    def text(name: str) -> str | None:
        real = names.get(name.lower())
        if real is None:
            return None
        try:
            return zf.read(real).decode("utf-8", "replace")
        except (KeyError, zipfile.BadZipFile):
            return None

    # filament colours: Bambu / Orca (JSON) or PrusaSlicer (an ini written as comments)
    cfg = text("Metadata/project_settings.config")
    if cfg:
        try:
            data = json.loads(cfg)
            cols = data.get("filament_colour") or data.get("extruder_colour") or []
            out.filament = [c for c in (_colour(str(x)) for x in cols) if c is not None]
        except (ValueError, AttributeError):
            pass
    ini = text("Metadata/Slic3r_PE.config")
    if ini and not out.filament:
        found: dict[str, list[str]] = {}
        for line in ini.splitlines():
            m = re.match(r"\s*;?\s*(extruder_colour|filament_colour)\s*=\s*(.*)$", line)
            if m:
                found[m.group(1)] = [x.strip().strip('"') for x in m.group(2).split(";")]
        ext, fil = found.get("extruder_colour", []), found.get("filament_colour", [])
        n = max(len(ext), len(fil))
        for i in range(n):
            c = _colour(ext[i] if i < len(ext) else None) or _colour(fil[i] if i < len(fil) else None)
            out.filament.append(c or GREY)

    def meta(el: ET.Element) -> dict[str, str]:
        return {
            str(m.get("key")): str(m.get("value", ""))
            for m in _children(el, "metadata")
            if m.get("key") is not None
        }

    for name in ("Metadata/model_settings.config", "Metadata/Slic3r_PE_model.config"):
        xml = text(name)
        if not xml:
            continue
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            continue
        for obj in _children(root, "object"):
            oid = str(obj.get("id"))
            md = meta(obj)
            if md.get("extruder", "").isdigit():
                out.object_extruder[oid] = int(md["extruder"])
            for part in _children(obj, "part"):  # Bambu / Orca: a part is a component object
                pid = str(part.get("id"))
                pm = meta(part)
                if pm.get("extruder", "").isdigit():
                    out.part_extruder[(oid, pid)] = int(pm["extruder"])
                out.part_kind[(oid, pid)] = str(part.get("subtype") or "normal_part")
            for vol in _children(obj, "volume"):  # PrusaSlicer: a range of the object's triangles
                vm = meta(vol)
                try:
                    first, last = int(vol.get("firstid", "0")), int(vol.get("lastid", "-1"))
                except ValueError:
                    continue
                vol_ext = int(vm["extruder"]) if vm.get("extruder", "").isdigit() else 0
                kind = vm.get("volume_type", "ModelPart")
                out.volumes.setdefault(oid, []).append((first, last, vol_ext, kind))
    return out


# -- loading ----------------------------------------------------------------------------------------
@dataclass
class _Parts:
    verts: list[F32] = field(default_factory=list)
    tris: list[np.ndarray[Any, Any]] = field(default_factory=list)
    corner_rgba: list[F32] = field(default_factory=list)  # (n,3,4)
    solid_key: list[np.ndarray[Any, Any]] = field(default_factory=list)  # (n,) index into keys, or -1
    tex: list[np.ndarray[Any, Any]] = field(default_factory=list)  # (n,) texture id index or -1
    uvs: list[F32] = field(default_factory=list)  # (n,3,2)
    keys: dict[tuple[str, tuple[int, int, int, int]], int] = field(default_factory=dict)
    textures: dict[str, int] = field(default_factory=dict)
    offset: int = 0


def load_3mf(path: str | Path) -> Mesh:
    path = Path(path)
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path.name} is not a readable 3MF file ({exc})") from exc
    with zf:
        return _load(zf, path)


def _load(zf: zipfile.ZipFile, path: Path) -> Mesh:
    names = {n.lower().lstrip("/"): n for n in zf.namelist()}
    warnings: list[str] = []

    def member(p: str) -> str | None:
        return names.get(p.lower().lstrip("/"))

    root_model = DEFAULT_MODEL
    rels = member(ROOT_RELS)
    if rels:
        try:
            for r in ET.fromstring(zf.read(rels)):
                if str(r.get("Type", "")).endswith("/3dmodel") and r.get("Target"):
                    root_model = str(r.get("Target")).lstrip("/")
        except ET.ParseError:
            pass
    if member(root_model) is None:
        found = next((n for n in names if n.endswith(".model")), None)
        if found is None:
            raise ValueError(f"{path.name}: no 3-D model inside this 3MF file")
        root_model = found

    parsed: dict[str, dict[str, ET.Element]] = {}
    build: list[ET.Element] = []

    def resources(p: str) -> dict[str, ET.Element]:
        key = p.lower().lstrip("/")
        if key in parsed:
            return parsed[key]
        real = member(key)
        res: dict[str, ET.Element] = {}
        if real is not None:
            root = ET.fromstring(zf.read(real))
            r = _child(root, "resources")
            for el in r if r is not None else []:
                if el.get("id") is not None:
                    res[str(el.get("id"))] = el
            if key == root_model.lower():
                b = _child(root, "build")
                build.extend(_children(b, "item") if b is not None else [])
        parsed[key] = res
        return res

    resources(root_model)
    slicer = _read_slicer(zf)
    parts = _Parts()
    filament = slicer.filament

    def filament_colour(n: int) -> tuple[str, tuple[float, float, float, float]] | None:
        if n <= 0:
            return None
        rgba = filament[n - 1] if n - 1 < len(filament) else None
        return (f"filament {n}", rgba) if rgba is not None else None

    group_cache: dict[int, list[ET.Element]] = {}

    def entries(el: ET.Element) -> list[ET.Element]:
        """A property group's entries (base / color / tex2coord), listed once per group."""
        got = group_cache.get(id(el))
        if got is None:
            got = [c for c in el if _local(c.tag) in ("base", "color", "tex2coord")]
            group_cache[id(el)] = got
        return got

    def resource_colour(res: dict[str, ET.Element], pid: str | None, idx: int) -> Any:
        """('solid', name, rgba) | ('tex', texture path, uv-group element) | None for pid/index."""
        if pid is None:
            return None
        el = res.get(pid)
        if el is None:
            return None
        kind = _local(el.tag)
        items = entries(el)
        if kind == "basematerials" and 0 <= idx < len(items):
            c = _colour(items[idx].get("displaycolor"))
            return ("solid", items[idx].get("name") or f"material {idx}", c) if c else None
        if kind == "colorgroup" and 0 <= idx < len(items):
            c = _colour(items[idx].get("color"))
            return ("solid", f"colour {items[idx].get('color')}", c) if c else None
        return None

    def add_mesh(
        res: dict[str, ET.Element],
        obj: ET.Element,
        m: np.ndarray[Any, Any],
        default: tuple[str, tuple[float, float, float, float]] | None,
        prusa_obj: str | None,
    ) -> None:
        mesh = _child(obj, "mesh")
        if mesh is None:
            return
        vs = _child(mesh, "vertices")
        ts = _child(mesh, "triangles")
        if vs is None or ts is None:
            return
        verts = np.array(
            [(float(v.get("x", 0)), float(v.get("y", 0)), float(v.get("z", 0))) for v in vs],
            dtype=np.float64,
        ).reshape(-1, 3)
        tri_els = list(ts)
        if not len(tri_els) or not len(verts):
            return
        tris = np.array(
            [(int(t.get("v1", 0)), int(t.get("v2", 0)), int(t.get("v3", 0))) for t in tri_els],
            dtype=np.int64,
        )
        n = len(tris)
        keep = np.ones(n, dtype=bool)
        rgba = np.zeros((n, 3, 4), dtype=np.float32)
        solid = np.full(n, -1, dtype=np.int64)
        tex = np.full(n, -1, dtype=np.int64)
        uvs = np.zeros((n, 3, 2), dtype=np.float32)
        obj_pid = _attr(obj, "pid")
        obj_idx = int(_attr(obj, "pindex", "0") or 0)
        obj_default = resource_colour(res, obj_pid, obj_idx)

        # PrusaSlicer volume ranges: filament per triangle range; modifier volumes are not geometry
        vol_ext = np.zeros(n, dtype=np.int64)
        for first, last, ext, vtype in slicer.volumes.get(prusa_obj or "", []):
            lo, hi = max(first, 0), min(last, n - 1)
            if hi < lo:
                continue
            if vtype != "ModelPart":
                keep[lo : hi + 1] = False
            vol_ext[lo : hi + 1] = ext

        def set_solid(i: int, name: str, c: tuple[float, float, float, float]) -> None:
            r, g, b, a = (int(round(x * 255)) for x in c)
            k = parts.keys.setdefault((name, (r, g, b, a)), len(parts.keys))
            solid[i] = k
            rgba[i] = c

        for i, t in enumerate(tri_els):
            paint = _attr(t, "paint_color") or _attr(t, "mmu_segmentation")
            if paint:
                fc = filament_colour(paint_state(paint))
                if fc is not None:
                    set_solid(i, fc[0], fc[1])
                    continue
            pid = _attr(t, "pid")
            if pid is not None:
                el = res.get(pid)
                kind = _local(el.tag) if el is not None else ""
                p = [_attr(t, k) for k in ("p1", "p2", "p3")]
                p1 = int(p[0]) if p[0] is not None else obj_idx
                idx = [p1, int(p[1]) if p[1] is not None else p1, int(p[2]) if p[2] is not None else p1]
                if kind == "texture2dgroup" and el is not None:
                    coords = entries(el)
                    texres = res.get(str(_attr(el, "texid")))
                    tpath = _attr(texres, "path") if texres is not None else None
                    if tpath and all(0 <= j < len(coords) for j in idx):
                        tex[i] = parts.textures.setdefault(tpath, len(parts.textures))
                        uvs[i] = [(float(coords[j].get("u", 0)), float(coords[j].get("v", 0))) for j in idx]
                        continue
                if kind == "colorgroup" and el is not None and idx[1:] != [idx[0]] * 2:
                    cols = entries(el)
                    cs = [_colour(cols[j].get("color")) if 0 <= j < len(cols) else None for j in idx]
                    if all(c is not None for c in cs):
                        rgba[i] = cs
                        continue  # per-corner colours: solid stays -1, baked later
                rc = resource_colour(res, pid, idx[0])
                if rc is not None:
                    set_solid(i, rc[1], rc[2])
                    continue
            fc = filament_colour(int(vol_ext[i])) or default
            if fc is None and obj_default is not None:
                fc = (obj_default[1], obj_default[2])
            set_solid(i, *(fc or ("model", GREY)))

        v = verts @ m[:3, :3].T + m[:3, 3]
        if tris.max(initial=0) >= len(v) or tris.min(initial=0) < 0:
            warnings.append("a part with bad vertex indices was skipped")
            return
        parts.verts.append(v.astype(np.float32))
        parts.tris.append(tris[keep] + parts.offset)
        parts.corner_rgba.append(rgba[keep])
        parts.solid_key.append(solid[keep])
        parts.tex.append(tex[keep])
        parts.uvs.append(uvs[keep])
        parts.offset += len(v)

    def emit(
        file: str,
        oid: str,
        m: np.ndarray[Any, Any],
        top: str,
        default: tuple[str, tuple[float, float, float, float]] | None,
        depth: int = 0,
    ) -> None:
        if depth > 32:
            return
        res = resources(file)
        obj = res.get(oid)
        if obj is None or _local(obj.tag) != "object":
            return
        if (obj.get("type") or "model") != "model":  # supports, surfaces, "other"
            return
        if depth > 0:  # a Bambu / Orca part: its own filament, and modifiers are not geometry
            kind = slicer.part_kind.get((top, oid), "normal_part")
            if kind != "normal_part":
                return
            default = filament_colour(slicer.part_extruder.get((top, oid), 0)) or default
        add_mesh(res, obj, m, default, top if depth == 0 else None)
        comps = _child(obj, "components")
        for c in _children(comps, "component") if comps is not None else []:
            cfile = (_attr(c, "path") or file).lstrip("/")
            emit(cfile, str(c.get("objectid")), m @ _matrix(c.get("transform")), top, default, depth + 1)

    for item in build:
        oid = str(item.get("objectid"))
        default = filament_colour(slicer.object_extruder.get(oid, 0))
        emit(root_model, oid, Z_UP_TO_Y_UP @ _matrix(item.get("transform")), oid, default)

    if not parts.tris or not sum(len(t) for t in parts.tris):
        raise ValueError(f"{path.name}: no printable model in this 3MF file")
    return _assemble(parts, zf, member, warnings)


def _assemble(parts: _Parts, zf: zipfile.ZipFile, member: Any, warnings: list[str]) -> Mesh:
    verts = np.concatenate(parts.verts)
    tris = np.concatenate(parts.tris).astype(np.int32)
    rgba = np.concatenate(parts.corner_rgba)
    solid = np.concatenate(parts.solid_key)
    tex = np.concatenate(parts.tex)
    uvs = np.concatenate(parts.uvs)
    n = len(tris)
    names: list[str] = []
    materials: dict[str, Material] = {}
    tri_mat = np.zeros(n, dtype=np.int32)
    any_uv = False

    coloured = tex < 0
    used = np.unique(solid[coloured & (solid >= 0)])
    if (solid[coloured] >= 0).all() and len(used) <= MAX_SOLIDS:
        by_key = {k: key for key, k in parts.keys.items()}
        for k in used:
            name, c = by_key[int(k)]
            label = name if sum(1 for kk in used if by_key[int(kk)][0] == name) == 1 else f"{name} {c}"
            materials[label] = SolidMaterial(np.array(c, dtype=np.float32) / 255.0)
            names.append(label)
            tri_mat[coloured & (solid == k)] = len(names) - 1
    elif coloured.any():  # per-corner colours or very many: one baked texture
        idx = np.flatnonzero(coloured)
        corner = rgba[idx, :, :3].reshape(-1, 3)
        mat, baked = bake_vertex_colours(corner, np.arange(len(corner)).reshape(-1, 3))
        materials["colours"] = mat
        names.append("colours")
        tri_mat[idx] = len(names) - 1
        uvs[idx] = baked
        any_uv = True

    for tpath, ti in parts.textures.items():
        sel = tex == ti
        real = member(tpath)
        image = None
        if real is not None:
            try:
                with Image.open(BytesIO(zf.read(real))) as im:
                    image = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            except Exception:  # noqa: BLE001
                image = None
        name = Path(tpath).name
        if image is None:
            warnings.append(f"could not read texture {name}; it is grey")
            materials[name] = SolidMaterial(np.array(GREY, dtype=np.float32))
        else:
            materials[name] = TexturedMaterial(image=image)
            any_uv = True
        names.append(name)
        tri_mat[sel] = len(names) - 1

    return Mesh(
        verts=verts,
        tris=tris,
        tri_material=tri_mat,
        material_names=names,
        materials=materials,
        tri_uvs=uvs if any_uv else None,
        warnings=warnings,
    )
