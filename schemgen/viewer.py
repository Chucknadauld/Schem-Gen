"""Local web viewer: one self-contained HTML page (bundled three.js, no network) showing a block
grid the way Minecraft renders it (textures, face shading, smooth-lighting AO; see `preview3d`).
It uses the same 3D view as the studios (`app/static/view3d.js`): orbit, view buttons, fit, a
ground grid, a layer slider and a textures switch."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from .atlas import Atlas
from .blockgrid import BlockGrid
from .preview3d import face_payload
from .threejs import IMPORTMAP_MARKER, importmap_tag, watchdog

_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__NAME__ · Schem Gen viewer</title>
<style>
html,body{margin:0;height:100%;background:#78a7ff;color:#e7e9ec;font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;overflow:hidden}
#view{position:fixed;inset:0}
.bar{position:fixed;display:flex;gap:6px;align-items:center;z-index:5}
.glass{display:flex;gap:2px;padding:3px;background:rgba(16,18,20,.78);border:1px solid rgba(255,255,255,.12);border-radius:8px;
  backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px)}
.glass button{border:0;background:transparent;color:#d7dbe0;font:inherit;font-size:12px;padding:4px 9px;border-radius:5px;cursor:pointer}
.glass button:hover{background:rgba(255,255,255,.14);color:#fff}
.glass button.on{background:rgba(90,209,125,.16);color:#5ad17d}
.glass span{align-self:center;font-size:12px;color:#aab2bc;padding:0 6px}
.glass input[type=range]{width:150px;align-self:center;accent-color:#5ad17d}
#title{left:12px;top:12px;padding:8px 12px;display:block}
#title b{font-size:14px}#title small{display:block;color:#aab2bc}
#err{color:#ff7b72}
</style>
<!--THREE_IMPORTMAP--></head>
<body><div id="view"></div>
<div id="title" class="bar glass"><b>__NAME__</b><small>__DIMS__ · __COUNT__ blocks</small><small id="err"></small></div>
<div class="bar" style="left:12px;bottom:12px"><div class="glass" id="snaps"></div></div>
<div class="bar" style="right:12px;bottom:12px">
  <div class="glass" title="Cut the build open: show only the layers up to this height"><span>Layers</span>
    <input id="layer" type="range" min="1" max="__DY__" value="__DY__"><span id="lv" style="min-width:52px;text-align:right">all</span></div>
  <div class="glass"><button id="grid" class="on" title="Ground grid at the bottom layer">Grid</button>
    <button id="tex" class="on" title="Real Minecraft textures; off shows flat average colours">Textures</button></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script id="sheet" type="text/plain">__SHEET__</script>
<script type="module">
import { Viewport } from 'sg/view3d';
const $ = id => document.getElementById(id);
const d = JSON.parse($('data').textContent);
const view = new Viewport($('view'), { sheet: $('sheet').textContent.trim() });
if (view.error) $('err').textContent = view.error;
view.setBlocks(d, { refit: true });
for (const [id, label] of [['iso', '3D'], ['front', 'Front'], ['back', 'Back'], ['left', 'Left'], ['right', 'Right'], ['top', 'Top'], ['bottom', 'Bottom']]) {
  const b = document.createElement('button'); b.textContent = label; b.onclick = () => view.snap(id); $('snaps').append(b);
}
const fit = document.createElement('button'); fit.textContent = 'Fit'; fit.onclick = () => view.fit(); $('snaps').append(fit);
const top = d.dims[1];
$('layer').oninput = () => { const y = +$('layer').value; $('lv').textContent = y >= top ? 'all' : y + ' / ' + top; view.setLayer(y >= top ? null : y); };
$('grid').onclick = () => { view.setGrid(!view.prefs.grid); $('grid').classList.toggle('on', view.prefs.grid); };
$('tex').onclick = () => { view.setTextured(!view.prefs.textured); $('tex').classList.toggle('on', view.prefs.textured); };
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
    dims = " × ".join(str(int(d)) for d in bg.dims)
    return (
        _TEMPLATE.replace("__NAME__", html.escape(name))
        .replace("__COUNT__", f"{bg.count:,}")
        .replace("__DIMS__", dims)
        .replace("__DY__", str(max(1, int(bg.dims[1]))))
        .replace("__DATA__", json.dumps(data))
        .replace("__SHEET__", sheet)
        .replace(IMPORTMAP_MARKER, importmap_tag())
        .replace("<!--THREE_WATCHDOG-->", watchdog("err"))
    )


def write_viewer(bg: BlockGrid, atlas: Atlas | None, path: str | Path, name: str = "build") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(viewer_html(bg, atlas, name))
    return p
