"""Bundled three.js for the studio and the viewer page.

three.js 0.160.0 (MIT, see `vendor/LICENSE-three.txt`) ships inside the package and is embedded
in each page as an import map of `data:` URLs, so the pages make no network request: they work
offline, behind ad/content blockers, and as a `file://` page (where module files next to the HTML
would be blocked by CORS).

`IMPORTMAP_MARKER` in a page template is replaced by `importmap_tag()`; `WATCHDOG` is a classic
script that shows a visible error if the 3D module never reports ready (`window.__sgReady = true`).
"""

from __future__ import annotations

import base64
from functools import cache
from importlib import resources

THREE_VERSION = "0.160.0"
IMPORTMAP_MARKER = "<!--THREE_IMPORTMAP-->"


def _data_url(filename: str) -> str:
    src = resources.files("schemgen").joinpath("vendor", filename).read_bytes()
    return "data:text/javascript;base64," + base64.b64encode(src).decode("ascii")


@cache
def importmap_tag() -> str:
    """`<script type="importmap">` mapping `three` and `three/addons/controls/OrbitControls.js`."""
    three = _data_url("three.module.min.js")
    orbit = _data_url("OrbitControls.js")
    return (
        '<script type="importmap">{"imports":{'
        f'"three":"{three}",'
        f'"three/addons/controls/OrbitControls.js":"{orbit}"'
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
