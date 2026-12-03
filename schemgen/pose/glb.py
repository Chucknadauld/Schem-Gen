"""Write a skinned model as a `.glb`: coloured parts, one skeleton, weights per vertex.

Used to build the bundled sample mannequin (`tools/make_mannequin.py`) and by the tests; the
importer reads the result back through `gltf_rig.py`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .rig import Skeleton


def write_skinned_glb(
    path: str | Path,
    parts: list[dict[str, Any]],
    skeleton: Skeleton | None = None,
    generator: str = "schemgen",
) -> Path:
    """`parts`: [{name, verts (n,3), tris (m,3), colour (r,g,b[,a]) 0..1, joints (n,4), weights (n,4)}].
    Without a skeleton the parts are written as a plain (unposable) model."""
    blob = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def push(
        arr: np.ndarray[Any, Any], ctype: int, kind: str, target: int | None = None, bounds: bool = False
    ) -> int:
        data = np.ascontiguousarray(arr).tobytes()
        while len(blob) % 4:
            blob.append(0)
        view: dict[str, Any] = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        acc: dict[str, Any] = {
            "bufferView": len(views) - 1,
            "componentType": ctype,
            "count": int(len(arr)),
            "type": kind,
        }
        if bounds:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    materials: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    for part in parts:
        colour = [float(c) for c in part["colour"]]
        materials.append(
            {
                "name": str(part.get("name", f"part{len(materials)}")),
                "pbrMetallicRoughness": {
                    "baseColorFactor": (colour + [1.0])[:4],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
            }
        )
        verts = np.asarray(part["verts"], dtype=np.float32)
        attrs = {"POSITION": push(verts, 5126, "VEC3", 34962, bounds=True)}
        if skeleton is not None:
            attrs["JOINTS_0"] = push(np.asarray(part["joints"], dtype=np.uint16), 5123, "VEC4", 34962)
            attrs["WEIGHTS_0"] = push(np.asarray(part["weights"], dtype=np.float32), 5126, "VEC4", 34962)
        index = push(np.asarray(part["tris"], dtype=np.uint32).reshape(-1), 5125, "SCALAR", 34963)
        primitives.append({"attributes": attrs, "indices": index, "material": len(materials) - 1, "mode": 4})

    nodes: list[dict[str, Any]] = [{"name": "model", "mesh": 0}]
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "meshes": [{"name": "model", "primitives": primitives}],
        "materials": materials,
    }
    if skeleton is not None:
        first = len(nodes)
        kids = skeleton.children()
        for j, name in enumerate(skeleton.names):
            p = skeleton.parents[j]
            offset = skeleton.positions[j] - (skeleton.positions[p] if p >= 0 else 0.0)
            node: dict[str, Any] = {"name": name, "translation": [float(x) for x in offset]}
            if kids[j]:
                node["children"] = [first + k for k in kids[j]]
            nodes.append(node)
        inverse = np.repeat(np.eye(4, dtype=np.float32)[None], skeleton.count, axis=0)
        inverse[:, :3, 3] = -skeleton.positions
        ibm = push(inverse.transpose(0, 2, 1).reshape(-1, 16), 5126, "MAT4")  # column-major
        roots = [first + j for j, p in enumerate(skeleton.parents) if p < 0]
        doc["skins"] = [{"joints": [first + j for j in range(skeleton.count)], "inverseBindMatrices": ibm}]
        doc["scenes"][0]["nodes"] += roots
        nodes[0]["skin"] = 0
    doc.update(nodes=nodes, accessors=accessors, bufferViews=views, buffers=[{"byteLength": len(blob)}])

    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    while len(blob) % 4:
        blob.append(0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with out.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    return out
