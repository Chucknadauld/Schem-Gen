"""FBX import (a tiny binary FBX written here) and models inside archives."""

from __future__ import annotations

import io
import json
import struct
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from schemgen.importers import load_mesh
from schemgen.importers.archive import pick_model, unpack_archives
from schemgen.importers.fbx import parse_fbx
from schemgen.mesh import SolidMaterial, TexturedMaterial


# -- a minimal binary FBX writer (7.4 layout: 32-bit offsets) --------------------------------------
def _prop(v: Any) -> bytes:
    if isinstance(v, str):
        b = v.encode()
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, bytes):
        return b"R" + struct.pack("<I", len(v)) + v
    if isinstance(v, float):
        return b"D" + struct.pack("<d", v)
    if isinstance(v, int):
        return b"L" + struct.pack("<q", v)
    a = np.asarray(v)
    code, dt = (b"d", "<f8") if a.dtype.kind == "f" else (b"i", "<i4")
    raw = a.astype(dt).tobytes()
    return code + struct.pack("<III", len(a), 0, len(raw)) + raw


def _node(name: str, props: list[Any], kids: list[Any], at: int) -> bytes:
    pbytes = b"".join(_prop(p) for p in props)
    head = 13 + len(name)
    body = b""
    pos = at + head + len(pbytes)
    for k in kids:
        enc = _node(*k, at=pos)
        body += enc
        pos += len(enc)
    if kids:
        body += b"\x00" * 13
    end = at + head + len(pbytes) + len(body)
    return (
        struct.pack("<III", end, len(props), len(pbytes)) + bytes([len(name)]) + name.encode() + pbytes + body
    )


def _fbx(top: list[Any]) -> bytes:
    out = b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7400)
    for n in top:
        out += _node(*n, at=len(out))
    return out + b"\x00" * 13


def _p(name: str, *vals: Any) -> tuple[str, list[Any], list[Any]]:
    return ("P", [name, "", "", "", *vals], [])


def _quad_fbx(texture: str | None, outline: bool = False) -> bytes:
    """A 2×2 quad (one polygon) on a model moved up 10, with a red material or a texture."""
    mats = [
        (
            "Material",
            [100, "Paint\x00\x01Material", ""],
            [("Properties70", [], [_p("DiffuseColor", 1.0, 0.0, 0.0)])],
        )
    ]
    conns = [
        ("C", ["OO", 10, 0], []),
        ("C", ["OO", 20, 10], []),
        ("C", ["OO", 100, 10], []),
    ]
    geoms = [
        (
            "Geometry",
            [20, "Quad\x00\x01Geometry", "Mesh"],
            [
                ("Vertices", [np.array([0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0], dtype=float)], []),
                ("PolygonVertexIndex", [np.array([0, 1, 2, ~3], dtype=np.int32)], []),
                (
                    "LayerElementUV",
                    [0],
                    [
                        ("MappingInformationType", ["ByPolygonVertex"], []),
                        ("ReferenceInformationType", ["IndexToDirect"], []),
                        ("UV", [np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=float)], []),
                        ("UVIndex", [np.array([0, 1, 2, 3], dtype=np.int32)], []),
                    ],
                ),
                (
                    "LayerElementMaterial",
                    [0],
                    [
                        ("MappingInformationType", ["AllSame"], []),
                        ("Materials", [np.array([0], dtype=np.int32)], []),
                    ],
                ),
            ],
        )
    ]
    models = [
        (
            "Model",
            [10, "Quad\x00\x01Model", "Mesh"],
            [("Properties70", [], [_p("Lcl Translation", 0.0, 10.0, 0.0)])],
        )
    ]
    objs: list[Any] = models + geoms + mats
    if texture is not None:
        objs.append(
            (
                "Texture",
                [300, "T\x00\x01Texture", ""],
                [("RelativeFilename", [texture], []), ("FileName", [texture], [])],
            )
        )
        conns.append(("C", ["OP", 300, 100, "DiffuseColor"], []))
    if outline:  # a second polygon, slightly bigger, on an "Outline" material
        objs.append(("Material", [101, "Outline\x00\x01Material", ""], []))
        objs.append(("Model", [11, "Line\x00\x01Model", "Mesh"], []))
        objs.append(
            (
                "Geometry",
                [21, "Line\x00\x01Geometry", "Mesh"],
                [
                    ("Vertices", [np.array([-1, -1, 0, 3, -1, 0, 3, 3, 0], dtype=float)], []),
                    ("PolygonVertexIndex", [np.array([0, 1, ~2], dtype=np.int32)], []),
                ],
            )
        )
        conns += [("C", ["OO", 11, 0], []), ("C", ["OO", 21, 11], []), ("C", ["OO", 101, 11], [])]
    return _fbx([("Objects", [], objs), ("Connections", [], conns)])


def test_fbx_quad_is_placed_triangulated_and_coloured(tmp_path: Path) -> None:
    p = tmp_path / "quad.fbx"
    p.write_bytes(_quad_fbx(None))
    m = load_mesh(p)
    assert m.triangle_count == 2
    lo, hi = m.bounds()
    assert np.allclose(lo, [0, 10, 0]) and np.allclose(hi, [2, 12, 0])  # moved by its node
    (mat,) = m.materials.values()
    assert isinstance(mat, SolidMaterial) and np.allclose(mat.colour, [1, 0, 0, 1])
    assert m.tri_uvs is not None and m.tri_uvs.shape == (2, 3, 2)


def test_fbx_texture_found_by_name_despite_the_authors_path(tmp_path: Path) -> None:
    (tmp_path / "textures").mkdir()
    Image.new("RGBA", (4, 4), (0, 0, 255, 255)).save(tmp_path / "textures" / "skin.png")
    p = tmp_path / "quad.fbx"
    p.write_bytes(_quad_fbx(r"E:\Blender Save\textures\skin.png"))
    m = load_mesh(p)
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and tuple(mat.image[0, 0]) == (0, 0, 255, 255)
    assert m.missing_files == []


def test_fbx_missing_texture_is_reported(tmp_path: Path) -> None:
    p = tmp_path / "quad.fbx"
    p.write_bytes(_quad_fbx(r"C:\work\gone.png"))
    m = load_mesh(p)
    assert m.missing_files == ["gone.png"]


def test_fbx_toon_outline_shell_is_left_out(tmp_path: Path) -> None:
    p = tmp_path / "quad.fbx"
    p.write_bytes(_quad_fbx(None, outline=True))
    m = load_mesh(p)
    assert m.triangle_count == 2 and "Outline" not in m.materials
    assert any("outline" in w for w in m.warnings)


def test_ascii_fbx_says_what_to_do(tmp_path: Path) -> None:
    p = tmp_path / "a.fbx"
    p.write_text("; FBX 7.4.0 project file\nFBXHeaderExtension:  {\n}\n")
    with pytest.raises(ValueError, match="ASCII"):
        load_mesh(p)
    v, root = parse_fbx(_quad_fbx(None))
    assert v == 7400 and root.child("Objects") is not None


# -- archives ---------------------------------------------------------------------------------------
def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_inside_a_zip_with_loose_textures_opens_the_model(tmp_path: Path) -> None:
    """The Sketchfab shape: textures/ beside source/<model archive>."""
    png = io.BytesIO()
    Image.new("RGBA", (2, 2), (0, 255, 0, 255)).save(png, "PNG")
    inner = _zip({"Model/quad.fbx": _quad_fbx(r"E:\x\skin.png"), "Model/skin.png": png.getvalue()})
    outer = tmp_path / "download.ZIP"
    outer.write_bytes(_zip({"source/Model.zip": inner, "textures/skin.png": png.getvalue()}))
    m = load_mesh(outer)
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and tuple(mat.image[0, 0]) == (0, 255, 0, 255)
    assert m.warnings[0] == "opened download/source/Model/Model/quad.fbx from download.ZIP"


def test_tar_gz_unpacks(tmp_path: Path) -> None:
    data = _quad_fbx(None)
    with tarfile.open(tmp_path / "m.tar.gz", "w:gz") as tf:
        info = tarfile.TarInfo("m/quad.fbx")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    assert unpack_archives(tmp_path) == []
    assert pick_model(tmp_path).name == "quad.fbx"


def test_an_unreadable_3d_file_is_named_instead_of_opening_a_texture(tmp_path: Path) -> None:
    (tmp_path / "statue.max").write_bytes(b"\xd0\xcf")
    Image.new("RGBA", (2, 2)).save(tmp_path / "albedo.png")
    with pytest.raises(ValueError, match="statue.max is a 3ds Max file"):
        pick_model(tmp_path)


def test_a_broken_archive_is_reported(tmp_path: Path) -> None:
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    problems = unpack_archives(tmp_path)
    assert len(problems) == 1 and problems[0].startswith("bad.zip")
    with pytest.raises(ValueError, match="could not unpack bad.zip"):
        pick_model(tmp_path, problems)


def test_a_print_download_opens_the_figure_not_its_supports_or_stand(tmp_path: Path) -> None:
    d = tmp_path / "chagarin" / "nurse"
    d.mkdir(parents=True)
    for name, size in [
        ("F_P_Support_One_Piece_Figure.stl", 900),
        ("F_P_Support_Stand.stl", 120),
        ("F_V1_One_Piece_Figure.stl", 800),
        ("F_V1_Stand.stl", 70),
    ]:
        (d / name).write_bytes(b"x" * size)
    assert pick_model(tmp_path).name == "F_V1_One_Piece_Figure.stl"


def test_a_coloured_format_wins_over_an_stl(tmp_path: Path) -> None:
    (tmp_path / "print").mkdir()
    (tmp_path / "model.stl").write_bytes(b"x" * 1000)
    (tmp_path / "print" / "model.glb").write_bytes(b"x")
    assert pick_model(tmp_path).name == "model.glb"


# -- 3MF -------------------------------------------------------------------------------------------
NS = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
NS_P = 'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"'
NS_M = 'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"'
NS_S = 'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06"'
# a tetrahedron, standing on the bed (z = 0) with its tip up at z = 3
TETRA_V = "".join(
    f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 3)]
)
TETRA_T = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]


def _tris(extra: list[str]) -> str:
    return "".join(
        f'<triangle v1="{a}" v2="{b}" v3="{c}" {e}/>' for (a, b, c), e in zip(TETRA_T, extra, strict=True)
    )


def _3mf(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def test_paint_state_decodes_slicer_paint() -> None:
    from schemgen.importers.threemf import paint_state

    assert (
        paint_state("4") == 1 and paint_state("8") == 2 and paint_state("0C") == 3 and paint_state("1C") == 4
    )
    assert paint_state("84443") == 1  # split in four: three quarters filament 1, one filament 2
    assert paint_state("88843") == 2
    assert paint_state("") == 0 and paint_state("zz") == 0


def test_3mf_base_materials_and_standing_up(tmp_path: Path) -> None:
    model = (
        f'<model {NS} unit="millimeter"><resources>'
        '<basematerials id="1"><base name="Red" displaycolor="#FF0000"/>'
        '<base name="Blue" displaycolor="#0000FFFF"/></basematerials>'
        f'<object id="2" type="model" pid="1" pindex="0"><mesh><vertices>{TETRA_V}</vertices><triangles>'
        + _tris(['pid="1" p1="1"', "", "", ""])
        + "</triangles></mesh></object></resources>"
        + '<build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 10 0 0"/></build></model>'
    )
    m = load_mesh(_3mf(tmp_path / "t.3mf", {"3D/3dmodel.model": model}))
    lo, hi = m.bounds()
    assert np.allclose(lo, [10, 0, -2]) and np.allclose(hi, [12, 3, 0])  # z-up tip is now +y
    cols = {
        n: tuple(np.round(mat.colour * 255))
        for n, mat in m.materials.items()
        if isinstance(mat, SolidMaterial)
    }
    assert cols == {"Red": (255, 0, 0, 255), "Blue": (0, 0, 255, 255)}
    assert np.bincount(m.tri_material).tolist() == [1, 3] or np.bincount(m.tri_material).tolist() == [3, 1]


def test_3mf_bambu_paint_parts_and_filament_colours(tmp_path: Path) -> None:
    painted = _tris(['paint_color="8"', 'paint_color="84443"', "", ""])
    plain = _tris(["", "", "", ""])
    obj = (
        f'<model {NS} {NS_P}><resources><object id="1" type="model"><mesh><vertices>{TETRA_V}</vertices>'
        f"<triangles>{painted}</triangles></mesh></object>"
        f'<object id="5" type="model"><mesh><vertices>{TETRA_V}</vertices><triangles>{plain}'
        "</triangles></mesh></object></resources></model>"
    )
    root = (
        f'<model {NS} {NS_P}><resources><object id="2" type="model"><components>'
        '<component p:path="/3D/Objects/object_1.model" objectid="1"/>'
        '<component p:path="/3D/Objects/object_1.model" objectid="5" transform="1 0 0 0 1 0 0 0 1 50 0 0"/>'
        '</components></object></resources><build><item objectid="2"/></build></model>'
    )
    settings = (
        '<config><object id="2"><metadata key="extruder" value="3"/>'
        '<part id="1" subtype="normal_part"><metadata key="extruder" value="0"/></part>'
        '<part id="5" subtype="modifier_part"/></object></config>'
    )
    project = json.dumps({"filament_colour": ["#FFFFFF", "#00FF00", "#FF00FF"]})
    m = load_mesh(
        _3mf(
            tmp_path / "bambu.3mf",
            {
                "3D/3dmodel.model": root,
                "3D/Objects/object_1.model": obj,
                "Metadata/model_settings.config": settings,
                "Metadata/project_settings.config": project,
            },
        )
    )
    assert m.triangle_count == 4  # the modifier part is not geometry
    by_name = {n: tuple(np.round(mat.colour[:3] * 255)) for n, mat in m.materials.items()}  # type: ignore[union-attr]
    assert by_name == {"filament 1": (255, 255, 255), "filament 2": (0, 255, 0), "filament 3": (255, 0, 255)}
    got = [m.material_names[i] for i in m.tri_material]
    assert got == ["filament 2", "filament 1", "filament 3", "filament 3"]  # unpainted: the object's filament


def test_3mf_prusaslicer_volumes_and_paint(tmp_path: Path) -> None:
    painted = _tris(['slic3rpe:mmu_segmentation="0C"', "", "", ""])
    model = (
        f'<model {NS} {NS_S}><resources><object id="1" type="model"><mesh><vertices>{TETRA_V}</vertices>'
        f"<triangles>{painted}</triangles></mesh></object>"
        '</resources><build><item objectid="1"/></build></model>'
    )
    cfg = '; extruder_colour = "#FF0000";"";"#0000FF"\n; filament_colour = #111111;#00FF00;#222222\n'
    vols = (
        '<config><object id="1"><metadata type="object" key="extruder" value="1"/>'
        '<volume firstid="0" lastid="1"><metadata type="volume" key="extruder" value="2"/></volume>'
        '<volume firstid="2" lastid="3">'
        '<metadata type="volume" key="volume_type" value="ParameterModifier"/></volume>'
        "</object></config>"
    )
    m = load_mesh(
        _3mf(
            tmp_path / "prusa.3mf",
            {
                "3D/3dmodel.model": model,
                "Metadata/Slic3r_PE.config": cfg,
                "Metadata/Slic3r_PE_model.config": vols,
            },
        )
    )
    assert m.triangle_count == 2
    got = [m.material_names[i] for i in m.tri_material]
    assert got == ["filament 3", "filament 2"]  # painted 3; volume filament 2 (#00FF00 from filament_colour)
    assert np.allclose(m.materials["filament 2"].colour, [0, 1, 0, 1])  # type: ignore[union-attr]


def test_3mf_colour_group_corners_are_baked(tmp_path: Path) -> None:
    model = (
        f'<model {NS} {NS_M}><resources><m:colorgroup id="1"><m:color color="#FF0000"/>'
        '<m:color color="#00FF00"/><m:color color="#0000FF"/></m:colorgroup>'
        f'<object id="2" type="model"><mesh><vertices>{TETRA_V}</vertices><triangles>'
        + _tris(['pid="1" p1="0" p2="1" p3="2"'] * 4)
        + '</triangles></mesh></object></resources><build><item objectid="2"/></build></model>'
    )
    m = load_mesh(_3mf(tmp_path / "c.3mf", {"3D/3dmodel.model": model}))
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and m.tri_uvs is not None


def test_a_3mf_beats_its_stl_in_a_download(tmp_path: Path) -> None:
    (tmp_path / "figure.stl").write_bytes(b"x" * 5000)
    (tmp_path / "figure.3mf").write_bytes(b"x")
    assert pick_model(tmp_path).name == "figure.3mf"
