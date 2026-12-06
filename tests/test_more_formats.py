"""PLY / OFF, coloured STL, AMF, Collada, 3DS, MMD (.pmx / .pmd) and more picture types — each from
a tiny file written here."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from schemgen.importers import load_mesh
from schemgen.importers.archive import pick_model
from schemgen.mesh import SolidMaterial, TexturedMaterial


def _solid_colours(m: Any) -> list[tuple[int, int, int]]:
    """Each triangle's colour (solid materials) as 0..255 RGB."""
    out = []
    for i in m.tri_material:
        mat = m.materials[m.material_names[i]]
        assert isinstance(mat, SolidMaterial)
        out.append(tuple(int(round(c * 255)) for c in mat.colour[:3]))
    return out


# -- PLY / OFF ---------------------------------------------------------------------------------------
def test_ply_face_colours_become_blocks_of_colour(tmp_path: Path) -> None:
    p = tmp_path / "c.ply"
    p.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "element face 2\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 1\n3 0 1 2 255 0 0\n3 0 2 3 0 0 255\n"
    )
    m = load_mesh(p)
    assert _solid_colours(m) == [(255, 0, 0), (0, 0, 255)]


def test_ply_vertex_colours_are_baked(tmp_path: Path) -> None:
    p = tmp_path / "v.ply"
    p.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 2\n"
        "property list uchar int vertex_indices\nend_header\n"
        "0 0 0 200 40 40\n1 0 0 40 200 40\n1 1 0 40 40 200\n0 1 1 200 200 40\n3 0 1 2\n3 0 2 3\n"
    )
    m = load_mesh(p)
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and m.tri_uvs is not None


def test_a_point_cloud_says_how_to_make_it_a_mesh(tmp_path: Path) -> None:
    p = tmp_path / "scan.ply"
    p.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n1 0 0\n0 1 0\n"
    )
    with pytest.raises(ValueError, match="point cloud"):
        load_mesh(p)


def test_off_without_colour_warns(tmp_path: Path) -> None:
    p = tmp_path / "t.off"
    p.write_text("OFF\n4 2 0\n0 0 0\n1 0 0\n1 1 0\n0 1 1\n3 0 1 2\n3 0 2 3\n")
    m = load_mesh(p)
    assert m.triangle_count == 2 and any("no colours" in w for w in m.warnings)


# -- coloured STL -----------------------------------------------------------------------------------
def _stl(path: Path, header: bytes, attrs: list[int]) -> Path:
    tri = struct.pack("<12f", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0)
    body = b"".join(tri + struct.pack("<H", a) for a in attrs)
    path.write_bytes(header.ljust(80, b" ") + struct.pack("<I", len(attrs)) + body)
    return path


def test_stl_viscam_colours(tmp_path: Path) -> None:
    red = 0x8000 | (31 << 10)  # valid bit, R in the high bits
    blue = 0x8000 | 31
    m = load_mesh(_stl(tmp_path / "v.stl", b"solid x", [red, blue]))
    assert _solid_colours(m) == [(255, 0, 0), (0, 0, 255)]


def test_stl_magics_colours_and_default(tmp_path: Path) -> None:
    header = b"COLOR=" + bytes([0, 255, 0, 255]) + b" MATERIAL="
    red = 31  # bit 15 clear: this face's colour, R in the low bits
    m = load_mesh(_stl(tmp_path / "m.stl", header, [red, 0x8000]))
    assert _solid_colours(m) == [(255, 0, 0), (0, 255, 0)]


def test_plain_stl_is_one_colour(tmp_path: Path) -> None:
    m = load_mesh(_stl(tmp_path / "p.stl", b"plain", [0, 0]))
    assert m.material_names == ["stl"]


# -- AMF --------------------------------------------------------------------------------------------
AMF = """<?xml version="1.0"?><amf unit="millimeter">
<material id="2"><color><r>0</r><g>1</g><b>0</b></color></material>
<object id="1"><mesh><vertices>
<vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
<vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
<vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
<vertex><coordinates><x>0</x><y>0</y><z>2</z></coordinates></vertex>
</vertices>
<volume materialid="2">
<triangle><v1>0</v1><v2>2</v2><v3>1</v3></triangle>
<triangle><color><r>1</r><g>0</g><b>0</b></color><v1>0</v1><v2>1</v2><v3>3</v3></triangle>
</volume></mesh></object></amf>"""


def test_amf_colours_and_standing_up(tmp_path: Path) -> None:
    p = tmp_path / "a.amf"
    p.write_text(AMF)
    m = load_mesh(p)
    assert _solid_colours(m) == [(0, 255, 0), (255, 0, 0)]
    assert np.isclose(m.dims()[1], 2.0)  # z-up height is now y
    z = tmp_path / "zipped.amf"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("inner.amf", AMF)
    assert load_mesh(z).triangle_count == 2


# -- Collada ----------------------------------------------------------------------------------------
def _dae(material_attr: str, diffuse: str, up: str = "Z_UP", extra_lib: str = "") -> str:
    return f"""<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><up_axis>{up}</up_axis></asset>
{extra_lib}
<library_effects><effect id="fx"><profile_COMMON>
<newparam sid="surf"><surface type="2D"><init_from>img</init_from></surface></newparam>
<newparam sid="samp"><sampler2D><source>surf</source></sampler2D></newparam>
<technique sid="common"><phong><diffuse>{diffuse}</diffuse></phong></technique>
</profile_COMMON></effect></library_effects>
<library_materials><material id="mat"><instance_effect url="#fx"/></material></library_materials>
<library_geometries><geometry id="g"><mesh>
<source id="pos"><float_array id="pa" count="12">0 0 0 1 0 0 1 1 0 0 0 2,5</float_array>
<technique_common><accessor source="#pa" count="4" stride="3"/></technique_common></source>
<source id="uv"><float_array id="ua" count="8">0 0 1 0 1 1 0 1</float_array>
<technique_common><accessor source="#ua" count="4" stride="2"/></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#pos"/></vertices>
<polylist count="2" {material_attr}><input semantic="VERTEX" source="#v" offset="0"/>
<input semantic="TEXCOORD" source="#uv" offset="0" set="0"/>
<vcount>3 3</vcount><p>0 1 2 0 1 3</p></polylist>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node id="n"><translate>10 0 0</translate>
<instance_geometry url="#g"><bind_material><technique_common>
<instance_material symbol="m1" target="#mat"/></technique_common></bind_material></instance_geometry>
</node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene></COLLADA>"""


def test_collada_colour_placement_and_lone_binding(tmp_path: Path) -> None:
    p = tmp_path / "c.dae"
    p.write_text(_dae("", "<color>1 0 0 1</color>"))  # no material= on the polylist: the one bound
    m = load_mesh(p)
    assert _solid_colours(m) == [(255, 0, 0), (255, 0, 0)]
    lo, hi = m.bounds()
    assert np.allclose(lo, [10, 0, -1]) and np.allclose(hi, [11, 2.5, 0])  # z-up → y-up; "2,5"


def test_collada_texture_through_sampler(tmp_path: Path) -> None:
    Image.new("RGBA", (2, 2), (0, 0, 255, 255)).save(tmp_path / "skin.png")
    images = '<library_images><image id="img"><init_from>file:///C:/work/skin.png</init_from></image></library_images>'
    p = tmp_path / "t.dae"
    p.write_text(_dae('material="m1"', '<texture texture="samp" texcoord="UV"/>', "Y_UP", images))
    m = load_mesh(p)
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and tuple(mat.image[0, 0]) == (0, 0, 255, 255)


# -- 3DS --------------------------------------------------------------------------------------------
def _chunk(cid: int, body: bytes) -> bytes:
    return struct.pack("<HI", cid, 6 + len(body)) + body


def test_3ds_materials_per_face(tmp_path: Path) -> None:
    red = _chunk(0xAFFF, _chunk(0xA000, b"Red\x00") + _chunk(0xA020, _chunk(0x0011, bytes([255, 0, 0]))))
    blue = _chunk(0xAFFF, _chunk(0xA000, b"Blue\x00") + _chunk(0xA020, _chunk(0x0011, bytes([0, 0, 255]))))
    verts = struct.pack("<H", 4) + struct.pack("<12f", 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 3)
    faces = struct.pack("<H", 2) + struct.pack("<8H", 0, 1, 2, 0, 0, 1, 3, 0)
    faces += _chunk(0x4130, b"Red\x00" + struct.pack("<HH", 1, 0)) + _chunk(
        0x4130, b"Blue\x00" + struct.pack("<HH", 1, 1)
    )
    obj = _chunk(0x4000, b"Box\x00" + _chunk(0x4100, _chunk(0x4110, verts) + _chunk(0x4120, faces)))
    p = tmp_path / "BOX.3DS"
    p.write_bytes(_chunk(0x4D4D, _chunk(0x3D3D, red + blue + obj)))
    m = load_mesh(p)
    assert _solid_colours(m) == [(255, 0, 0), (0, 0, 255)]
    assert np.isclose(m.dims()[1], 3.0)  # z-up → y-up


# -- MikuMikuDance ----------------------------------------------------------------------------------
def _pmx(texture: str) -> bytes:
    def text(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<i", len(b)) + b

    out = b"PMX " + struct.pack("<f", 2.0) + bytes([8, 1, 0, 1, 1, 1, 1, 1, 1])
    out += text("m") + text("m") + text("") + text("")
    out += struct.pack("<i", 3)
    for x, y, u, v in [(0, 0, 0, 1), (1, 0, 1, 1), (0, 2, 0, 0)]:
        out += struct.pack("<8f", x, y, 0, 0, 0, -1, u, v) + bytes([0, 0]) + struct.pack("<f", 1)
    out += struct.pack("<i", 3) + bytes([0, 1, 2])
    out += struct.pack("<i", 1) + text(texture)
    out += struct.pack("<i", 1) + text("body") + text("")
    out += struct.pack("<4f", 1, 0, 0, 1) + b"\x00" * (12 + 4 + 12 + 1 + 16 + 4)
    out += bytes([0, 255, 0, 1, 0]) + text("") + struct.pack("<i", 3)
    return out


def test_pmx_with_texture_faces_forward(tmp_path: Path) -> None:
    Image.new("RGBA", (2, 2), (0, 200, 0, 255)).save(tmp_path / "body.png")
    p = tmp_path / "girl.pmx"
    p.write_bytes(_pmx("tex\\body.png"))
    m = load_mesh(p)
    (mat,) = m.materials.values()
    assert isinstance(mat, TexturedMaterial) and m.triangle_count == 1
    assert m.tri_uvs is not None and np.isclose(m.tri_uvs[0][:, 1].max(), 1.0)  # rows flipped


def test_pmx_missing_texture_keeps_colour_and_asks(tmp_path: Path) -> None:
    p = tmp_path / "girl.pmx"
    p.write_bytes(_pmx("gone.png"))
    m = load_mesh(p)
    assert _solid_colours(m) == [(255, 0, 0)] and m.missing_files == ["gone.png"]


def test_pmd(tmp_path: Path) -> None:
    out = b"Pmd" + struct.pack("<f", 1.0) + b"\x00" * 276
    out += struct.pack("<I", 3)
    for x, y in [(0, 0), (1, 0), (0, 2)]:
        out += struct.pack("<8f", x, y, 0, 0, 0, -1, 0, 0) + b"\x00" * 6
    out += struct.pack("<I", 3) + struct.pack("<3H", 0, 1, 2)
    out += struct.pack("<I", 1) + struct.pack("<3ff", 0, 0, 1, 1) + b"\x00" * 30 + struct.pack("<I", 3)
    out += b"\x00" * 20
    p = tmp_path / "old.pmd"
    p.write_bytes(out)
    assert _solid_colours(load_mesh(p)) == [(0, 0, 255)]


# -- pictures and unreadable formats ----------------------------------------------------------------
@pytest.mark.parametrize("ext", [".bmp", ".gif", ".webp", ".tga", ".tif"])
def test_more_picture_types_open_as_pixel_art(tmp_path: Path, ext: str) -> None:
    p = tmp_path / f"art{ext}"
    Image.new("RGB", (3, 2), (10, 20, 30)).save(p)
    assert pick_model(tmp_path) == p
    assert load_mesh(p).triangle_count > 0


def test_a_cad_file_is_named(tmp_path: Path) -> None:
    (tmp_path / "bracket.step").write_text("ISO-10303-21;")
    with pytest.raises(ValueError, match="bracket.step is a CAD"):
        pick_model(tmp_path)


def test_vox_opens_as_its_faces(tmp_path: Path) -> None:
    def chunk(cid: bytes, content: bytes, children: bytes = b"") -> bytes:
        return cid + struct.pack("<ii", len(content), len(children)) + content + children

    size = chunk(b"SIZE", struct.pack("<3i", 2, 1, 1))
    xyzi = chunk(b"XYZI", struct.pack("<i", 2) + bytes([0, 0, 0, 1, 1, 0, 0, 2]))
    pal = bytearray(bytes([9, 9, 9, 255]) * 256)
    pal[0:4], pal[4:8] = bytes([255, 0, 0, 255]), bytes([0, 0, 255, 255])
    p = tmp_path / "two.vox"
    p.write_bytes(
        b"VOX " + struct.pack("<i", 150) + chunk(b"MAIN", b"", size + xyzi + chunk(b"RGBA", bytes(pal)))
    )
    m = load_mesh(p)
    assert m.triangle_count == 20  # 2 cubes, 12 faces, minus the 2 they share
    assert sorted(m.material_names) == ["#0000FF", "#FF0000"]
