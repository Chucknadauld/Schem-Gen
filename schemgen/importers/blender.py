"""`.blend` (and USD / Alembic) through Blender itself, when it is installed.

Nothing but Blender reads its own files completely (every modifier, geometry nodes, curves, linked
libraries), so when the user's Blender can open the file Schem Gen runs it in the background with
factory settings and the file's scripts turned off, has it export the visible scene as a .glb
(modifiers applied, textures embedded) and loads that. Textures the file can't find are searched
for next to it and reported as missing like any other format's. Conversions are kept for the life
of the process, so saving a schematic doesn't run Blender again.

A `.blend` that Blender isn't there for — not installed, older than the file (a 4.1 or 5.0 file
in Blender 3.3), or failing — is read by Schem Gen's own reader (`blend.py`) instead."""

from __future__ import annotations

import atexit
import glob
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..mesh import Mesh

BLENDER_EXTS = {
    ".blend": "a Blender file",
    ".usd": "a USD file",
    ".usda": "a USD file",
    ".usdc": "a USD file",
    ".usdz": "a USDZ file",
    ".abc": "an Alembic file",
}
NEEDS_BLENDER = {ext for ext in BLENDER_EXTS if ext != ".blend"}  # .blend has a built-in reader too
TIMEOUT = 600  # seconds: a huge scene with heavy modifiers can take a while

# Run inside Blender's own Python: open the file, relink missing textures, export a .glb.
_SCRIPT = r'''
import os, sys
import bpy

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
ext = os.path.splitext(src)[1].lower()


def fail(msg):
    print("SCHEMGEN_ERROR: " + " ".join(str(msg).split()), flush=True)
    sys.exit(3)


try:
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if ext == ".abc":
            bpy.ops.wm.alembic_import(filepath=src, as_background_job=False)
        else:
            bpy.ops.wm.usd_import(filepath=src)
except Exception as exc:  # e.g. a file from a newer Blender
    fail(exc)

if ext == ".blend":
    print("SCHEMGEN_FILE_VERSION: " + ".".join(str(v) for v in bpy.data.version[:2]), flush=True)
    base = os.path.dirname(os.path.abspath(src))
    index = None
    for img in bpy.data.images:
        if img.packed_file or img.source not in {"FILE", "SEQUENCE", "TILED"} or not img.filepath:
            continue
        if img.users <= (1 if img.use_fake_user else 0):
            continue
        if os.path.isfile(bpy.path.abspath(img.filepath, library=img.library)):
            continue
        written = img.filepath.replace("\\", "/")
        name = written.rsplit("/", 1)[-1]
        if index is None:  # the textures may sit beside the file instead of where it was made
            index = {}
            for root, dirs, files in os.walk(base):
                if root[len(base):].count(os.sep) >= 3:
                    dirs[:] = []
                for f in files:
                    index.setdefault(f.lower(), os.path.join(root, f))
                if len(index) > 20000:
                    break
        hit = index.get(name.lower())
        if hit:
            img.filepath = hit
            img.reload()
        else:
            rel = written[2:] if written.startswith("//") and ".." not in written else name
            print("SCHEMGEN_MISSING: " + rel, flush=True)


def colour_source(tree, socket, seen):
    """The colour feeding a shader: (linked output socket or None, rgba default)."""
    node = socket.links[0].from_node if socket.is_linked else None
    if node is None or node in seen:
        return None, None
    seen.add(node)
    for name in ("Base Color", "Color", "Color1", "Shader", "A"):
        inp = node.inputs.get(name)
        if inp is None or inp.type not in {"RGBA", "SHADER"}:
            continue
        if inp.type == "RGBA":
            if inp.is_linked:
                return inp.links[0].from_socket, None
            return None, tuple(inp.default_value)
        found = colour_source(tree, inp, seen)
        if found != (None, None):
            return found
    for inp in node.inputs:  # e.g. the second shader of a Mix Shader
        if inp.type == "SHADER":
            found = colour_source(tree, inp, seen)
            if found != (None, None):
                return found
    return None, None


# the glTF exporter only understands Principled BSDF: give other shaders (Diffuse, Emission, toon
# set-ups) one carrying the colour they show, so they keep it instead of coming out white
for mat in bpy.data.materials:
    if not mat.use_nodes or mat.node_tree is None:
        continue
    tree = mat.node_tree
    if any(n.type == "BSDF_PRINCIPLED" for n in tree.nodes):
        continue
    output = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    output = output or next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if output is None or not output.inputs["Surface"].is_linked:
        continue
    linked, rgba = colour_source(tree, output.inputs["Surface"], set())
    if linked is None and rgba is None:
        rgba = tuple(mat.diffuse_color)
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    if linked is not None:
        tree.links.new(linked, bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = rgba
    tree.links.new(bsdf.outputs[0], output.inputs["Surface"])

export = bpy.ops.export_scene.gltf
known = set(export.get_rna_type().properties.keys())
wanted = dict(
    filepath=out,
    export_format="GLB",
    use_visible=True,
    export_apply=True,
    export_cameras=False,
    export_lights=False,
    export_animations=False,
    export_extras=False,
)
try:
    export(**{k: v for k, v in wanted.items() if k in known})
except Exception as exc:
    fail(exc)
'''

_converted: dict[tuple[str, int, int, str], Path] = {}  # (file, size, mtime, blender) → .glb
_versions: dict[str, str] = {}  # Blender executable → its version
_cache_dir: Path | None = None


def find_blender() -> Path | None:
    """The Blender to use: $SCHEMGEN_BLENDER, `blender` on the PATH, else the usual install places
    (the newest one when there are several)."""
    env = os.environ.get("SCHEMGEN_BLENDER")
    if env and Path(env).is_file():
        return Path(env)
    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path)
    patterns = [
        "/Applications/Blender*.app/Contents/MacOS/Blender",
        str(Path.home() / "Applications/Blender*.app/Contents/MacOS/Blender"),
        "/snap/bin/blender",
        "/opt/blender*/blender",
        str(Path.home() / ".local/share/Steam/steamapps/common/Blender/blender"),
    ]
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if root:
            patterns.append(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe"))
            patterns.append(os.path.join(root, "Steam", "steamapps", "common", "Blender", "blender.exe"))
    found = [Path(p) for pat in patterns for p in glob.glob(pat) if Path(p).is_file()]
    return max(found, key=lambda p: _version_key(str(p))) if found else None


def _version_key(text: str) -> tuple[int, ...]:
    nums = re.findall(r"(\d+)\.(\d+)", text)
    return tuple(int(n) for n in nums[-1]) if nums else (0,)


def _file_version(path: Path) -> str | None:
    """The Blender version that saved a .blend, from its header (None when compressed)."""
    try:
        with path.open("rb") as f:
            head = f.read(24)
    except OSError:
        return None
    old = re.match(rb"BLENDER[-_][vV](\d)(\d\d)", head)  # BLENDER-v401
    if old:
        return f"{int(old[1])}.{int(old[2])}"
    new = re.match(rb"BLENDER\d\d-\d\dv(\d\d)(\d\d)", head)  # BLENDER17-01v0500
    return f"{int(new[1])}.{int(new[2])}" if new else None


def blender_version(blender: Path) -> tuple[int, ...] | None:
    """The version of a Blender executable (asked once per process)."""
    known = _versions.get(str(blender))
    if known is None:
        try:
            run = subprocess.run(
                [str(blender), "--version"], capture_output=True, text=True, errors="replace", timeout=120
            )
            found = re.search(r"^Blender (\d+\.\d+(?:\.\d+)?)", run.stdout or "", re.M)
            known = found[1] if found else "?"
        except (OSError, subprocess.TimeoutExpired):
            known = "?"
        _versions[str(blender)] = known
    nums = re.findall(r"\d+", known)
    return tuple(int(n) for n in nums) if nums else None


def _blender_can_open(blender: Path, path: Path) -> bool:
    """False when the file says it was saved by a newer Blender than this one (its header is
    unreadable when compressed: then let Blender try)."""
    saved = _file_version(path)
    mine = blender_version(blender)
    if saved is None or mine is None:
        return True
    return tuple(int(n) for n in saved.split(".")) <= mine[:2]


def not_installed_message(path: Path) -> str:
    what = BLENDER_EXTS.get(path.suffix.lower(), "a Blender file")
    return (
        f"{path.name} is {what}, which Schem Gen opens through Blender, and Blender isn't installed: "
        "install it (free, blender.org) and drop the file again, or export it as .glb, .fbx or "
        ".obj and drop that"
    )


def _work_dir() -> Path:
    global _cache_dir
    if _cache_dir is None or not _cache_dir.is_dir():
        _cache_dir = Path(tempfile.mkdtemp(prefix="schemgen-blender-"))
        atexit.register(shutil.rmtree, _cache_dir, True)
    return _cache_dir


def _explain(path: Path, output: str, mine: str) -> str:
    """A readable reason Blender could not convert the file."""
    newer = re.search(r"newer version of Blender \(([\d.]+)\)", output) or re.search(
        r"Blender ([\d.]+) or later is needed", output
    )
    if newer or "saved by a newer version" in output:
        saved = (newer[1] if newer else None) or _file_version(path) or "a newer version"
        return (
            f"{path.name} was saved by Blender {saved}, which is newer than your Blender {mine}: "
            "update Blender (free, blender.org), or open it in the newer Blender and export it as .glb"
        )
    said = re.findall(r"SCHEMGEN_ERROR: (.*)", output)
    if said:
        return f"Blender could not convert {path.name}: {said[-1]}"
    errors = [ln.strip() for ln in output.splitlines() if "error" in ln.lower()]
    tail = errors[-1] if errors else (output.strip().splitlines() or ["no output"])[-1]
    return f"Blender could not convert {path.name}: {tail}"


def convert_with_blender(path: Path, blender: Path) -> tuple[Path, list[str], str]:
    """Have Blender export `path` as a .glb. Returns (the .glb, textures still missing, Blender's
    version). Raises ValueError with a readable reason when it can't."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, str(blender))
    cached = _converted.get(key)
    if cached is not None and cached.is_file():
        return cached, [], _versions.get(str(blender), "?")
    work = _work_dir()
    out = Path(tempfile.mkdtemp(dir=work)) / "model.glb"
    script = work / "schemgen_export.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    cmd = [
        str(blender),
        "--background",
        "--factory-startup",
        "--disable-autoexec",  # never run scripts a downloaded .blend carries
        "-noaudio",
        "--python-exit-code",
        "3",
        "--python",
        str(script),
        "--",
        str(path.resolve()),
        str(out),
    ]
    try:
        run = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True, errors="replace", timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Blender took more than {TIMEOUT // 60} minutes to convert {path.name}") from exc
    except OSError as exc:
        raise ValueError(f"could not start Blender ({blender}): {exc}") from exc
    output = (run.stdout or "") + "\n" + (run.stderr or "")
    found = re.search(r"^Blender (\d+\.\d+(?:\.\d+)?)", output, re.M)
    mine = found[1] if found else "?"
    _versions[str(blender)] = mine
    if run.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise ValueError(_explain(path, output, mine))
    missing = list(dict.fromkeys(m.strip() for m in re.findall(r"SCHEMGEN_MISSING: (.*)", output)))
    if not missing:  # with textures missing, the next try may find them (dropped since)
        _converted[key] = out
    return out, missing, mine


def load_with_blender(path: str | Path) -> Mesh:
    path = Path(path)
    blender = find_blender()
    if path.suffix.lower() == ".blend":
        return _load_blend(path, blender)
    if blender is None:
        raise ValueError(not_installed_message(path))
    glb, missing, _version = convert_with_blender(path, blender)
    from .gltf import load_gltf

    mesh = load_gltf(glb)
    mesh.missing_files = list(dict.fromkeys([*mesh.missing_files, *missing]))
    return mesh


def _load_blend(path: Path, blender: Path | None) -> Mesh:
    """Through Blender when it can open the file, else (or when it fails) the built-in reader."""
    from .blend import load_blend

    failed = None
    if blender is not None and _blender_can_open(blender, path):
        try:
            glb, missing, _version = convert_with_blender(path, blender)
        except ValueError as exc:
            failed = str(exc)
        else:
            from .gltf import load_gltf

            mesh = load_gltf(glb)
            mesh.missing_files = list(dict.fromkeys([*mesh.missing_files, *missing]))
            return mesh
    try:
        mesh = load_blend(path)
    except ValueError as exc:
        raise ValueError(
            f"{failed}; Schem Gen's own reader couldn't either: {exc}" if failed else str(exc)
        ) from exc
    if failed:
        mesh.warnings.insert(0, f"{failed}; opened with Schem Gen's own .blend reader instead")
    return mesh
