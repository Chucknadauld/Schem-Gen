"""Local web viewer: a single self-contained HTML page (bundled three.js, no network) showing the block
grid the way Minecraft renders it (textures, face shading, smooth-lighting AO; see `preview3d`),
with orbit controls and a layer slider."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .atlas import Atlas
from .blockgrid import BlockGrid
from .preview3d import MESH_JS, face_payload
from .threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Schem Gen viewer</title>
<style>html,body{margin:0;height:100%;background:#202020;color:#ddd;font:13px system-ui}
#hud{position:fixed;left:10px;top:10px;background:rgba(0,0,0,.55);padding:8px 10px;border-radius:6px}
#hud input[type=range]{width:220px;vertical-align:middle}</style>
<!--THREE_IMPORTMAP--></head>
<body><div id="hud"><b>__NAME__</b> — __COUNT__ blocks, __DIMS__<br>
layer <input id="layer" type="range" min="1" max="__DY__" value="__DY__"> <span id="lv">__DY__</span>
<br><label><input type="checkbox" id="tex" checked> Minecraft textures</label> (off = flat colours)
<br>drag: orbit · wheel: zoom · right-drag: pan<br><span id="err"></span></div>
<script id="data" type="application/json">__DATA__</script>
<script id="sheet" type="text/plain">__SHEET__</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
/*MESH_JS*/
const d = JSON.parse(document.getElementById('data').textContent);
const scene = new THREE.Scene(); scene.background = new THREE.Color(MC_SKY);
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
document.body.appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(70, innerWidth/innerHeight, 0.1, 10000);
const [dx, dy, dz] = d.dims; const c = new THREE.Vector3(dx/2, dy/2, dz/2);
camera.position.set(dx*1.1 + 10, dy*0.8 + 10, dz*1.1 + 10); camera.lookAt(c);
const controls = new OrbitControls(camera, renderer.domElement); controls.target.copy(c);
const built = buildMeshes(d, loadSheet(document.getElementById('sheet').textContent.trim()));
scene.add(built.opaque, built.blended);
const tx = document.getElementById('tex'); tx.onchange = () => built.setTextured(tx.checked);
const slider = document.getElementById('layer'), lv = document.getElementById('lv');
slider.oninput = () => { const y = +slider.value; lv.textContent = y; built.setLayer(y); };
addEventListener('resize', () => { camera.aspect = innerWidth/innerHeight;
 camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
(function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
window.__sgReady = true;
</script>
<!--THREE_WATCHDOG--></body></html>
"""


def viewer_html(bg: BlockGrid, atlas: Atlas | None, name: str = "build", exposed_only: bool = True) -> str:
    """Single-file page drawing `bg` as Minecraft does (see `preview3d`); the atlas sheet is embedded.
    `exposed_only` is kept for compatibility: hidden faces are always culled."""
    data = face_payload(bg, atlas)
    sheet = ""
    if atlas is not None and atlas.sheet_path is not None and atlas.sheet_path.exists():
        sheet = "data:image/png;base64," + base64.b64encode(atlas.sheet_path.read_bytes()).decode()
    dims = "×".join(str(int(d)) for d in bg.dims)
    return (
        _TEMPLATE.replace("__NAME__", name)
        .replace("__COUNT__", f"{bg.count:,}")
        .replace("__DIMS__", dims)
        .replace("__DY__", str(int(bg.dims[1])))
        .replace("__DATA__", json.dumps(data))
        .replace("__SHEET__", sheet)
        .replace("/*MESH_JS*/", MESH_JS)
        .replace(IMPORTMAP_MARKER, importmap_tag())
        .replace("<!--THREE_WATCHDOG-->", watchdog("err"))
    )


def write_viewer(bg: BlockGrid, atlas: Atlas | None, path: str | Path, name: str = "build") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(viewer_html(bg, atlas, name))
    return p
