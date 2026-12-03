"""Bundled three.js for the app's pages and the exported viewer page.

three.js 0.160.0 (MIT, see `vendor/LICENSE-three.txt`) ships inside the package, so no page makes
a network request: they work offline and behind ad/content blockers.

`IMPORTMAP_MARKER` in a page template is replaced by an import map:
- `importmap_static()` for pages served by `schemgen.app` (files under its `/static/`);
- `importmap_tag()` for the single-file `viewer.html`, where three.js and the shared 3D view
  module (`app/static/view3d.js`) are embedded as `data:` URLs so the file also works from
  `file://` (module files next to the HTML would be blocked by CORS).

`watchdog()` is a classic script that shows a visible error if the 3D module never reports ready
(`window.__sgReady = true`).
"""

from __future__ import annotations

import base64
from functools import cache
from importlib import resources

THREE_VERSION = "0.160.0"
IMPORTMAP_MARKER = "<!--THREE_IMPORTMAP-->"


def _data_url(src: bytes) -> str:
    return "data:text/javascript;base64," + base64.b64encode(src).decode("ascii")


def view3d_source() -> bytes:
    """The shared 3D view module (`Viewport`, `buildMeshes`): the studios import it as a file,
    the viewer page embeds it."""
    return resources.files("schemgen").joinpath("app", "static", "view3d.js").read_bytes()


@cache
def importmap_tag() -> str:
    """Self-contained `<script type="importmap">`: `three`, OrbitControls and `sg/view3d` as
    `data:` URLs."""
    vendor = resources.files("schemgen").joinpath("vendor")
    three = _data_url(vendor.joinpath("three.module.min.js").read_bytes())
    orbit = _data_url(vendor.joinpath("OrbitControls.js").read_bytes())
    view = _data_url(view3d_source())
    return (
        '<script type="importmap">{"imports":{'
        f'"three":"{three}",'
        f'"three/addons/controls/OrbitControls.js":"{orbit}",'
        f'"sg/view3d":"{view}"'
        "}}</script>"
    )


def importmap_static(prefix: str = "/static") -> str:
    """The import map for pages served by `schemgen.app`: three.js comes from the app's own
    `/static/vendor/` files (nothing leaves this computer)."""
    return (
        '<script type="importmap">{"imports":{'
        f'"three":"{prefix}/vendor/three.module.min.js",'
        f'"three/addons/controls/OrbitControls.js":"{prefix}/vendor/OrbitControls.js",'
        f'"three/addons/controls/TransformControls.js":"{prefix}/vendor/TransformControls.js"'
        "}}</script>"
    )


def watchdog(target_id: str, timeout_ms: int = 5000) -> str:
    """Classic script: if the module script has not set `window.__sgReady` in time (or throws),
    write the error into element `target_id` instead of leaving a blank page."""
    return f"""<script>
(function(){{
  function show(t){{ var el = document.getElementById({target_id!r}); if (!el) return;
    el.textContent = '3D view failed: ' + t; el.className = 'err'; el.style.color = '#f66'; }}
  addEventListener('error', function(e){{ if (!window.__sgReady) show(e.message || 'script error'); }});
  setTimeout(function(){{ if (!window.__sgReady) show('the 3D module did not start '
    + '(WebGL unavailable, or an extension blocked the page script). Try another browser or '
    + 'disable extensions for this page.'); }}, {timeout_ms});
}})();
</script>"""
