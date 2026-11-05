"""Local web viewer: a single self-contained HTML page (bundled three.js, no network) showing the block
grid as instanced cubes coloured by the atlas, with orbit controls and a layer slider."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .atlas import Atlas
from .blockgrid import BlockGrid
from .render import face_colour_table
from .threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Schem Gen viewer</title>
<style>html,body{margin:0;height:100%;background:#202020;color:#ddd;font:13px system-ui}
#hud{position:fixed;left:10px;top:10px;background:rgba(0,0,0,.55);padding:8px 10px;border-radius:6px}
#hud input{width:220px;vertical-align:middle}</style>
<!--THREE_IMPORTMAP--></head>
<body><div id="hud"><b>__NAME__</b> — __COUNT__ blocks, __DIMS__<br>
layer <input id="layer" type="range" min="1" max="__DY__" value="__DY__"> <span id="lv">__DY__</span>
<br>drag: orbit · wheel: zoom · right-drag: pan<br><span id="err"></span></div>
<script id="data" type="application/json">__DATA__</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
const d = JSON.parse(document.getElementById('data').textContent);
const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const pos = new Int32Array(b64(d.pos).buffer), col = b64(d.col), n = d.count;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x202020);
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.1, 10000);
const [dx, dy, dz] = d.dims; const c = new THREE.Vector3(dx/2, dy/2, dz/2);
camera.position.set(dx*1.2 + 10, dy*1.1 + 10, dz*1.2 + 10); camera.lookAt(c);
const controls = new OrbitControls(camera, renderer.domElement); controls.target.copy(c);
scene.add(new THREE.AmbientLight(0xffffff, 0.75));
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(dx, dy*2, dz*0.5); scene.add(sun);
const geo = new THREE.BoxGeometry(1,1,1); const mat = new THREE.MeshLambertMaterial();
const mesh = new THREE.InstancedMesh(geo, mat, n);
const m = new THREE.Matrix4(); const colr = new THREE.Color();
const order = Array.from({length:n}, (_, i) => i).sort((a, b) => pos[3*a+1] - pos[3*b+1]);
for (let k = 0; k < n; k++) {
  const i = order[k];
  m.setPosition(pos[3*i]+.5, pos[3*i+1]+.5, pos[3*i+2]+.5); mesh.setMatrixAt(k, m);
  colr.setRGB(col[3*i]/255, col[3*i+1]/255, col[3*i+2]/255); mesh.setColorAt(k, colr);
}
scene.add(mesh); mesh.instanceMatrix.needsUpdate = true;
const slider = document.getElementById('layer'), lv = document.getElementById('lv');
slider.oninput = () => { const y = +slider.value; lv.textContent = y; let k = 0;
 while (k < n && pos[3*order[k]+1] < y) k++; mesh.count = k; };
addEventListener('resize', () => { camera.aspect = innerWidth/innerHeight;
 camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });
(function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
window.__sgReady = true;
</script>
<!--THREE_WATCHDOG--></body></html>
"""


def viewer_html(bg: BlockGrid, atlas: Atlas | None, name: str = "build", exposed_only: bool = True) -> str:
    local = np.argwhere(bg.blocks != 0).astype(np.int64)
    if exposed_only and len(local):
        occ = np.zeros(tuple(int(d) + 2 for d in bg.dims), dtype=bool)
        occ[1:-1, 1:-1, 1:-1] = bg.blocks != 0
        keep = np.zeros(len(local), dtype=bool)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nb = local + 1 + np.asarray(d)
            keep |= ~occ[nb[:, 0], nb[:, 1], nb[:, 2]]
        local = local[keep]
    pal_idx = bg.blocks[local[:, 0], local[:, 1], local[:, 2]]
    table = face_colour_table(bg, atlas)
    cols = (np.clip(table[pal_idx].mean(axis=1), 0, 1) * 255 + 0.5).astype(np.uint8)
    data = {
        "count": int(len(local)),
        "dims": [int(d) for d in bg.dims],
        "pos": base64.b64encode(local.astype("<i4").tobytes()).decode(),
        "col": base64.b64encode(np.ascontiguousarray(cols).tobytes()).decode(),
    }
    dims = "×".join(str(int(d)) for d in bg.dims)
    return (
        _TEMPLATE.replace("__NAME__", name)
        .replace("__COUNT__", f"{bg.count:,}")
        .replace("__DIMS__", dims)
        .replace("__DY__", str(int(bg.dims[1])))
        .replace("__DATA__", json.dumps(data))
        .replace(IMPORTMAP_MARKER, importmap_tag())
        .replace("<!--THREE_WATCHDOG-->", watchdog("err"))
    )


def write_viewer(bg: BlockGrid, atlas: Atlas | None, path: str | Path, name: str = "build") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(viewer_html(bg, atlas, name))
    return p
