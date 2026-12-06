"""Archives a model can arrive in (.zip, and the .rar / .7z / .tar.* model sites put inside them)
and picking the model out of what they hold."""

from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from .blender import BLENDER_EXTS, NEEDS_BLENDER, find_blender, not_installed_message

# what load_mesh reads (USD / Alembic only while Blender is installed); images only when
# nothing 3-D came with them
SHAPE_EXTS = (
    ".glb", ".gltf", ".vrm", ".fbx", ".obj", ".dae", ".3mf", ".amf", ".pmx", ".pmd", ".3ds",
    ".ply", ".off", ".stl", ".vox", *BLENDER_EXTS,
)  # fmt: skip
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tga", ".tif", ".tiff")
MODEL_EXTS = SHAPE_EXTS + IMAGE_EXTS
# 3-D formats seen in downloads that cannot be read: named in the error instead of opening a texture
OTHER_3D = {
    ".max": "a 3ds Max file",
    ".ma": "a Maya file",
    ".mb": "a Maya file",
    ".c4d": "a Cinema 4D file",
    ".skp": "a SketchUp file",
    ".x3d": "an X3D file",
    ".ztl": "a ZBrush file",
    ".spp": "a Substance Painter file",
    ".step": "a CAD (STEP) file",
    ".stp": "a CAD (STEP) file",
    ".iges": "a CAD (IGES) file",
    ".igs": "a CAD (IGES) file",
    ".sldprt": "a SolidWorks file",
    ".f3d": "a Fusion 360 file",
    ".lwo": "a LightWave file",
    ".x": "a DirectX model",
    ".wrl": "a VRML file",
    ".ctm": "an OpenCTM file",
}
TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
OTHER_ARCHIVES = (".rar", ".7z")
ZIP_SUFFIXES = (".zip", ".zae")  # .zae: a zipped Collada model
ARCHIVE_SUFFIXES = (*ZIP_SUFFIXES, *TAR_SUFFIXES, *OTHER_ARCHIVES)
MAX_ROUNDS = 4  # archives inside archives inside …


def archive_suffix(path: Path) -> str | None:
    name = path.name.lower()
    return next((s for s in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True) if name.endswith(s)), None)


def is_archive(path: Path) -> bool:
    return archive_suffix(path) is not None


def _safe_rel(name: str) -> Path | None:
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return Path(*parts) if parts else None


def _unzip(src: Path, out: Path) -> None:
    with zipfile.ZipFile(src) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.startswith("__MACOSX/"):
                continue
            rel = _safe_rel(info.filename)
            if rel is None:
                continue
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as fin, dest.open("wb") as fout:
                shutil.copyfileobj(fin, fout)


def _untar(src: Path, out: Path) -> None:
    with tarfile.open(src) as tf:
        tf.extractall(out, filter="data")


def _extractors(src: Path, out: Path) -> list[list[str]]:
    """Commands that can unpack a .rar / .7z, best first: bsdtar ships with macOS and Windows 10+."""
    cmds: list[list[str]] = []
    for tar in ("bsdtar", "tar"):
        exe = shutil.which(tar)
        if exe is None:
            continue
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "bsdtar" in ver or "libarchive" in ver:
            cmds.append([exe, "-xf", str(src), "-C", str(out)])
            break
    for name in ("7zz", "7z", "7za"):
        exe = shutil.which(name)
        if exe:
            cmds.append([exe, "x", "-y", f"-o{out}", str(src)])
    exe = shutil.which("unar")
    if exe:
        cmds.append([exe, "-q", "-f", "-D", "-o", str(out), str(src)])
    exe = shutil.which("unrar")
    if exe and src.suffix.lower() == ".rar":
        cmds.append([exe, "x", "-o+", "-y", str(src), str(out) + "/"])
    return cmds


def _unpack_other(src: Path, out: Path) -> None:
    cmds = _extractors(src, out)
    if not cmds:
        raise RuntimeError("this computer has no program that opens it (7-Zip would)")
    last = ""
    for cmd in cmds:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            last = str(exc)
            continue
        if r.returncode == 0 and any(out.rglob("*")):
            return
        lines = (r.stderr or r.stdout).strip().splitlines()
        last = lines[-1] if lines else f"exit {r.returncode}"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
    raise RuntimeError(last or "it could not be unpacked")


def unpack_archives(folder: Path) -> list[str]:
    """Unpack every archive under `folder` in place, each into a folder named after it, and any
    archives those held, and so on. Returns what could not be opened (one line each)."""
    problems: list[str] = []
    failed: set[Path] = set()
    for _ in range(MAX_ROUNDS):
        found = [
            p
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p not in failed and not p.is_symlink() and is_archive(p)
        ]
        if not found:
            break
        for arc in found:
            suffix = archive_suffix(arc) or ""
            out = arc.with_name(arc.name[: -len(suffix)] or "archive")
            while out.exists() and not out.is_dir():
                out = out.with_name(out.name + "_")
            out.mkdir(parents=True, exist_ok=True)
            try:
                if suffix in ZIP_SUFFIXES:
                    _unzip(arc, out)
                elif suffix in TAR_SUFFIXES:
                    _untar(arc, out)
                else:
                    _unpack_other(arc, out)
            except (RuntimeError, OSError, zipfile.BadZipFile, tarfile.TarError, ValueError) as exc:
                problems.append(f"{arc.name}: {exc}")
                failed.add(arc)
                continue
            for link in [p for p in out.rglob("*") if p.is_symlink()]:  # nothing may point outside
                link.unlink()
            arc.unlink()
    return problems


# words in 3-D-print downloads for the extra pieces: supports to cut off, stands, keys…
PRINT_EXTRAS = re.compile(
    r"(?<![a-z])(supports?|stands?|base|plinth|pedestal|keys?|pegs?|pins?|magnets?)(?![a-z])"
)


def _rank(p: Path, folder: Path) -> tuple[int, int, int, int, int]:
    """Best model first: one that can carry colour (not STL), read directly rather than through
    Blender, not a print support / stand, shallowest, then the biggest file (the figure, not its
    parts)."""
    name = p.stem.lower()
    extra = len(PRINT_EXTRAS.findall(name))
    try:
        size = p.stat().st_size
    except OSError:
        size = 0
    ext = p.suffix.lower()
    return (int(ext == ".stl"), int(ext in BLENDER_EXTS), extra, len(p.relative_to(folder).parts), -size)


def pick_model(folder: Path, problems: list[str] | None = None) -> Path:
    """The model to open from an unpacked drop: the best 3-D file (see `_rank`), else an image when
    the drop was only images. Raises ValueError saying what was found otherwise."""
    files = sorted(
        (p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")),
        key=lambda p: (len(p.relative_to(folder).parts), str(p).lower()),
    )
    shapes = [p for p in files if p.suffix.lower() in SHAPE_EXTS]
    via_blender = [p for p in shapes if p.suffix.lower() in NEEDS_BLENDER]
    if via_blender and find_blender() is None:
        shapes = [p for p in shapes if p not in via_blender]
        if not shapes:
            raise ValueError(not_installed_message(via_blender[0]))
    if shapes:
        return min(shapes, key=lambda p: _rank(p, folder))
    other = [p for p in files if p.suffix.lower() in OTHER_3D]
    if other:
        p = other[0]
        raise ValueError(
            f"{p.name} is {OTHER_3D[p.suffix.lower()]}, which Schem Gen can't read: export it as "
            ".glb, .fbx or .obj and drop that"
        )
    if problems:
        raise ValueError("could not unpack " + "; ".join(problems))
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    if images:
        return images[0]
    found = ", ".join(sorted({p.suffix.lower() or p.name for p in files})) or "no files"
    raise ValueError(f"no model in what was dropped ({found})")
