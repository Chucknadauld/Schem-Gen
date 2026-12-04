"""Pose files: the stock poses in `schemgen/poses/` and the user's own in `~/.schemgen/poses/`.

    {
      "format": "schemgen-pose", "version": 1,
      "name": "kneeling", "label": "Kneeling", "group": "Ground",
      "base": "standing",                       # optional: start from another pose
      "bones": {
        "hips": {"dir": [0, 1, 0], "fwd": [0, 0, 1]},
        "upper_arm": [0.15, -1, 0.05],          # no side = both sides, mirrored; a list = dir
        "left_upper_leg": {"dir": [0, 0, 1]},
        "head": {"quat": [0, 0, 0, 1]}          # what the pose editor writes: an exact rotation
      },
      "joints": {"Tail1": [0, 0, 0.2, 0.98]}    # optional, by joint name: fingers, tails, hair
    }

Directions are in the character's own frame: +X its left, +Y up, +Z the way it faces. `dir` is
where the part points (an arm from shoulder to elbow, a leg from hip to knee, the spine upward);
`fwd` is where its front faces (see `humanoid.py`). Parts that are not listed follow their parent;
`"head": null` un-lists a part that the `base` pose set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from .humanoid import expand_sides

FORMAT = "schemgen-pose"
SUFFIX = ".pose.json"
GROUPS = ("Standing", "Action", "Ground", "Flirty", "Bold", "Wild")  # the order groups are shown in


@dataclass
class PoseInfo:
    name: str
    label: str
    group: str
    yours: bool
    path: Path
    description: str = ""
    order: float = 0.0


def user_poses_dir() -> Path:
    from ..userconfig import user_dir

    return user_dir() / "poses"


def stock_poses_dir() -> Path:
    return Path(str(resources.files("schemgen").joinpath("poses")))


def _stem(path: Path) -> str:
    return path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem


def safe_pose_name(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name.strip()).strip()
    if not clean:
        raise ValueError("give the pose a name")
    return clean


def _files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*" + SUFFIX)) if directory.is_dir() else []


def list_poses() -> list[PoseInfo]:
    """Stock poses in their groups, then the user's own (which may shadow a stock name)."""
    out: dict[str, PoseInfo] = {}
    for yours, directory in ((False, stock_poses_dir()), (True, user_poses_dir())):
        for f in _files(directory):
            try:
                data = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            name = _stem(f)
            out[name.lower()] = PoseInfo(
                name=name,
                label=str(data.get("label") or name.replace("-", " ").replace("_", " ").capitalize()),
                group="Yours" if yours else str(data.get("group") or "Standing"),
                yours=yours,
                path=f,
                description=str(data.get("description") or ""),
                order=float(data.get("order") or 0),
            )
    order = {g: i for i, g in enumerate(GROUPS)}
    return sorted(
        out.values(), key=lambda p: (p.yours, order.get(p.group, len(order)), p.order, p.name.lower())
    )


def find_pose(name_or_path: str | Path, base_dir: Path | None = None) -> Path:
    p = Path(str(name_or_path)).expanduser()
    for candidate in [p] if p.is_absolute() else [p] + ([base_dir / p] if base_dir else []):
        if candidate.suffix.lower() == ".json" and candidate.is_file():
            return candidate
    wanted = str(name_or_path).strip().lower().replace(" ", "-")
    known = list_poses()
    for info in reversed(known):  # the user's own first
        if wanted in (
            info.name.lower(),
            info.name.lower().replace(" ", "-"),
            info.label.lower().replace(" ", "-"),
        ):
            return info.path
    import difflib

    close = difflib.get_close_matches(wanted, [i.name.lower() for i in known], n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else " See `schemgen pose list`."
    raise ValueError(f"There is no pose called {name_or_path!r}.{hint}")


def load_pose(
    name_or_path: str | Path, base_dir: Path | None = None, _seen: tuple[Path, ...] = ()
) -> dict[str, Any]:
    """A pose with its `base` chain folded in: {name, label, group, bones (sides expanded), joints}."""
    path = find_pose(name_or_path, base_dir).resolve()
    if path in _seen:
        chain = " → ".join(_stem(p) for p in (*_seen, path))
        raise ValueError(f"{path}: poses that are based on each other in a circle ({chain})")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("bones", {}), dict):
        raise ValueError(f"{path}: not a pose file")
    bones: dict[str, Any] = {}
    joints: dict[str, Any] = {}
    base = data.get("base")
    if base:
        parent = load_pose(str(base), path.parent, (*_seen, path))
        bones.update(parent["bones"])
        joints.update(parent["joints"])
    try:
        raw = data.get("bones") or {}
        for key in expand_sides({k: {} for k, v in raw.items() if v is None}):
            bones.pop(key, None)  # `"head": null` lets a part of the base pose go back to following
        bones.update(expand_sides({k: v for k, v in raw.items() if v is not None}))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    joints.update(data.get("joints") or {})
    return {
        "name": _stem(path),
        "label": str(data.get("label") or _stem(path)),
        "group": str(data.get("group") or ""),
        "bones": bones,
        "joints": joints,
    }


def save_pose(name: str, pose: dict[str, Any], label: str | None = None) -> Path:
    """Write a pose (as `humanoid.local_to_pose` returns it) into the user's poses folder."""
    name = safe_pose_name(name)
    directory = user_poses_dir()
    directory.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"format": FORMAT, "version": 1, "name": name, "label": label or name}
    data["bones"] = pose.get("bones") or {}
    if pose.get("joints"):
        data["joints"] = pose["joints"]
    path = directory / f"{name}{SUFFIX}"
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def delete_pose(name: str) -> None:
    path = user_poses_dir() / f"{safe_pose_name(name)}{SUFFIX}"
    if not path.is_file():
        raise FileNotFoundError(f"There is no saved pose called {name!r}.")
    path.unlink()
