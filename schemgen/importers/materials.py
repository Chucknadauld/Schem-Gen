"""Material helpers shared by importers: image loading, hex colours, config overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from .._types import F32, U8
from ..mesh import MAGENTA, Material, Mesh, SolidMaterial, TexturedMaterial, Transparency


def load_image_rgba(path: str | Path) -> U8:
    """Load any PIL-readable image as an (H,W,4) uint8 array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


def parse_colour(value: Any) -> F32:
    """Accept `#rrggbb`, `#rrggbbaa`, or a 3/4 float list (0..1) or int list (0..255)."""
    if isinstance(value, str):
        s = value.lstrip("#")
        if len(s) not in (6, 8):
            raise ValueError(f"Bad hex colour {value!r}")
        parts = [int(s[i : i + 2], 16) / 255.0 for i in range(0, len(s), 2)]
        if len(parts) == 3:
            parts.append(1.0)
        return np.array(parts, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 3:
        arr = np.append(arr, 1.0 if arr.max() <= 1.0 else 255.0)
    if arr.size != 4:
        raise ValueError(f"Colour must have 3 or 4 components, got {value!r}")
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr.astype(np.float32)


def solid_from_texture(image: U8) -> SolidMaterial:
    """Average colour of the opaque pixels of a texture (used when 'repairing' a material)."""
    px = image.reshape(-1, 4).astype(np.float32) / 255.0
    opaque = px[:, 3] > 0
    if not opaque.any():
        return SolidMaterial(MAGENTA.copy(), needs_attention=True)
    mean = px[opaque].mean(axis=0)
    mean[3] = 1.0
    return SolidMaterial(mean.astype(np.float32))


def textured_or_fallback(texture_path: Path, warnings: list[str], material_name: str) -> Material:
    """Load `texture_path`; on failure fall back to a solid magenta material and warn (v1 'repairing')."""
    if not texture_path.exists():
        warnings.append(
            f"Material {material_name!r}: texture {str(texture_path)!r} not found; using solid magenta"
        )
        return SolidMaterial(MAGENTA.copy(), needs_attention=True)
    try:
        img = load_image_rgba(texture_path)
    except Exception as exc:  # noqa: BLE001 - any decode failure degrades to a solid material
        warnings.append(
            f"Material {material_name!r}: could not read {str(texture_path)!r} ({exc}); using solid magenta"
        )
        return SolidMaterial(MAGENTA.copy(), needs_attention=True)
    return TexturedMaterial(image=img)


def material_from_config(spec: dict[str, Any], base_dir: Path, name: str, warnings: list[str]) -> Material:
    """Build a material from a config entry such as
    `{type: solid, colour: "#aabbcc"}` or
    `{type: textured, diffuse: tex.png, interpolation: nearest, extension: repeat,
      transparency: {mode: alpha_map, image: a.png, channel: r}}`."""
    kind = spec.get("type", "solid" if "colour" in spec or "color" in spec else "textured")
    if kind == "solid":
        colour = spec.get("colour", spec.get("color", "#ff00ff"))
        return SolidMaterial(parse_colour(colour))
    diffuse = spec.get("diffuse", spec.get("image"))
    if diffuse is None:
        raise ValueError(f"Textured material {name!r} needs a 'diffuse' image path")
    mat = textured_or_fallback(
        (base_dir / diffuse) if not Path(diffuse).is_absolute() else Path(diffuse), warnings, name
    )
    if isinstance(mat, TexturedMaterial):
        mat.interpolation = cast(Any, spec.get("interpolation", mat.interpolation))
        mat.extension = cast(Any, spec.get("extension", mat.extension))
        t = spec.get("transparency")
        if isinstance(t, str):
            t = {"mode": t}
        if isinstance(t, dict):
            tr = Transparency(
                mode=t.get("mode", "none"), alpha=float(t.get("alpha", 1.0)), channel=t.get("channel", "a")
            )
            if tr.mode == "alpha_map" and t.get("image"):
                p = Path(t["image"])
                tr.alpha_image = load_image_rgba(p if p.is_absolute() else base_dir / p)
            mat.transparency = tr
    return mat


def apply_material_overrides(mesh: Mesh, overrides: dict[str, Any], base_dir: Path) -> Mesh:
    """Replace materials by name from the `materials:` section of a config."""
    for name, spec in overrides.items():
        if name not in mesh.materials:
            mesh.warnings.append(
                f"materials override: {name!r} is not a material of this mesh (have {sorted(mesh.materials)})"
            )
            continue
        if isinstance(spec, str):
            spec = {"type": "solid", "colour": spec}
        mesh.materials[name] = material_from_config(spec, base_dir, name, mesh.warnings)
    return mesh
