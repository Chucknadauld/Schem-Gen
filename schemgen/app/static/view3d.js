// The 3D view shared by the studios and the exported viewer.html.
//
// Blocks are drawn the way Minecraft draws them (see schemgen/preview3d.py, which builds the
// payload): the real 16×16 face textures, the game's fixed face brightness, smooth-lighting AO,
// 70° field of view, daytime sky. `Viewport` adds the camera: orbit, fit, view snaps, a ground
// grid at y = 0, a layer cut, and a snapshot for project thumbnails.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

THREE.ColorManagement.enabled = false;   // colours are the game's sRGB values, used as-is
export const MC_SKY = 0x78a7ff;
const MC_SHADE = [1.0, 0.5, 0.8, 0.6, 0.8, 0.6];            // up, down, north, east, south, west
const FACE_FRAME = [                                         // [origin, u (texture right), v (texture down)]
  [[0, 1, 0], [1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0], [0, 0, -1]], [[1, 1, 0], [-1, 0, 0], [0, -1, 0]],
  [[1, 1, 1], [0, 0, -1], [0, -1, 0]], [[0, 1, 1], [1, 0, 0], [0, -1, 0]], [[0, 1, 0], [0, 0, 1], [0, -1, 0]]];
const CORNERS = [[0, 0], [1, 0], [1, 1], [0, 1]];            // TL, TR, BR, BL
const mcVert = `attribute float shade; attribute vec3 flatCol; varying vec2 vUv; varying float vShade; varying vec3 vFlat;
void main(){ vUv = uv; vShade = shade; vFlat = flatCol; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const mcFrag = `uniform sampler2D map; uniform float textured; uniform float cutout; varying vec2 vUv; varying float vShade; varying vec3 vFlat;
void main(){ vec4 t = textured > 0.5 ? texture2D(map, vUv) : vec4(vFlat, 1.0);
  if (t.a < cutout) discard;
  gl_FragColor = vec4(t.rgb * vShade, t.a); }`;   // sRGB texel × shade, written as-is: what the game does
function mcMaterial(tex, blended) {
  return new THREE.ShaderMaterial({ vertexShader: mcVert, fragmentShader: mcFrag, transparent: blended,
    depthWrite: !blended, uniforms: { map: { value: tex }, textured: { value: 1 }, cutout: { value: blended ? 0.004 : 0.5 } } });
}
export function loadSheet(url, onLoad) {
  const tex = new THREE.TextureLoader().load(url, onLoad);
  tex.flipY = false; tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.NearestMipmapLinearFilter;
  tex.generateMipmaps = true; tex.colorSpace = THREE.NoColorSpace;
  return tex;
}
const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

/** Payload from `preview3d.face_payload` → {opaque, blended, setLayer(y), setTextured(on), dispose()} */
export function buildMeshes(d, tex) {
  const n = d.count, A = d.atlasSize * 3;
  const pos = new Uint16Array(b64(d.pos).buffer), dir = b64(d.dir), ao = b64(d.ao), rot = b64(d.rot);
  const tile = b64(d.tile), rgb = b64(d.rgb), trans = b64(d.trans);
  const groups = [[], []];
  for (let i = 0; i < n; i++) groups[trans[i] ? 1 : 0].push(i);
  const meshes = groups.map((ids, g) => {
    const m = ids.length, P = new Float32Array(m * 12), U = new Float32Array(m * 8), S = new Float32Array(m * 4), C = new Float32Array(m * 12);
    const I = new Uint32Array(m * 6), ys = new Int32Array(m);
    for (let j = 0; j < m; j++) {
      const i = ids[j], f = dir[i], [o, u, v] = FACE_FRAME[f], x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
      ys[j] = y;
      const notex = tile[2 * i] === 255, u0 = (3 * tile[2 * i] + 1) / A, v0 = (3 * tile[2 * i + 1] + 1) / A, w = 1 / A, r = rot[i] & 3;
      const occ = [];
      for (let c = 0; c < 4; c++) {
        const [a, b] = CORNERS[c], k = 4 * j + c;
        P[3 * k] = x + o[0] + a * u[0] + b * v[0]; P[3 * k + 1] = y + o[1] + a * u[1] + b * v[1]; P[3 * k + 2] = z + o[2] + a * u[2] + b * v[2];
        const [ta, tb] = CORNERS[(c + r) % 4];                 // rotate the texture by quarter turns
        U[2 * k] = notex ? 0 : u0 + ta * w; U[2 * k + 1] = notex ? 0 : v0 + tb * w;
        const cnt = (ao[i] >> (2 * c)) & 3; occ.push(cnt);
        S[k] = MC_SHADE[f] * (1 - 0.2 * cnt);
        C[3 * k] = rgb[3 * i] / 255; C[3 * k + 1] = rgb[3 * i + 1] / 255; C[3 * k + 2] = rgb[3 * i + 2] / 255;
      }
      const q = 4 * j;   // split along the diagonal with less AO difference (vanilla's anisotropy fix)
      const tri = (occ[0] + occ[2] > occ[1] + occ[3]) ? [q + 1, q + 2, q + 3, q + 1, q + 3, q] : [q, q + 1, q + 2, q, q + 2, q + 3];
      // corners run TL,TR,BR,BL seen from outside = clockwise; reverse for three.js front faces
      I.set([tri[0], tri[2], tri[1], tri[3], tri[5], tri[4]], 6 * j);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(P, 3)); geo.setAttribute('uv', new THREE.BufferAttribute(U, 2));
    geo.setAttribute('shade', new THREE.BufferAttribute(S, 1)); geo.setAttribute('flatCol', new THREE.BufferAttribute(C, 3));
    geo.setIndex(new THREE.BufferAttribute(I, 1)); geo.computeBoundingSphere();
    const mesh = new THREE.Mesh(geo, mcMaterial(tex, g === 1)); mesh.renderOrder = g; mesh.ys = ys; mesh.frustumCulled = false;
    return mesh;
  });
  const below = (ys, y) => { let lo = 0, hi = ys.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (ys[mid] < y) lo = mid + 1; else hi = mid; } return lo; };
  return { opaque: meshes[0], blended: meshes[1],
    setLayer(y) { for (const m of meshes) m.geometry.setDrawRange(0, 6 * below(m.ys, y)); },
    setTextured(on) { for (const m of meshes) m.material.uniforms.textured.value = on ? 1 : 0; },
    dispose() { for (const m of meshes) { m.geometry.dispose(); m.material.dispose(); } } };
}

const SNAPS = { top: [0, 1, 0], bottom: [0, -1, 0], front: [0, 0, 1], back: [0, 0, -1], left: [-1, 0, 0], right: [1, 0, 0],
  south: [0, 0, 1], north: [0, 0, -1], west: [-1, 0, 0], east: [1, 0, 0], iso: [1, 0.8, 1] };

export class Viewport {
  /** el: the element to fill; sheet: URL of the atlas sheet PNG (or a data: URL). */
  constructor(el, { sheet, prefs = {} } = {}) {
    this.el = el; this.error = null; this.dims = [1, 1, 1]; this.built = null; this.ground = null; this.fitted = false;
    this.prefs = { grid: true, cell: 16, textured: true, ...prefs };
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color(MC_SKY);
    this.camera = new THREE.PerspectiveCamera(70, 1, 0.1, 40000);
    try { this.renderer = new THREE.WebGLRenderer({ antialias: true }); }
    catch (e) { this.renderer = null; this.error = '3D view unavailable (WebGL failed: ' + (e.message || e) + '). Everything else still works.'; }
    this.controls = { update() { return false; }, target: new THREE.Vector3() };
    if (this.renderer) {
      this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;   // the shader writes game sRGB values as-is
      this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
      el.append(this.renderer.domElement);
      this.controls = new OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true; this.controls.dampingFactor = 0.14; this.controls.zoomToCursor = true;
      this.controls.addEventListener('start', () => { this.tween = null; this.touched = true; });   // the camera is the user's now
    }
    this.sheet = loadSheet(sheet, () => { this.dirty = true; });
    this.dirty = true; this.tween = null;
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = now => {
      requestAnimationFrame(loop);
      if (!this.renderer) return;
      if (this.tween) this._stepTween(now);
      if (this.controls.update() || this.dirty) { this.dirty = false; this.renderer.render(this.scene, this.camera); }
    };
    requestAnimationFrame(loop);
  }
  resize() {
    if (!this.renderer) return;
    const w = Math.max(1, this.el.clientWidth), hgt = Math.max(1, this.el.clientHeight);
    this.renderer.setSize(w, hgt); this.camera.aspect = w / hgt; this.camera.updateProjectionMatrix(); this.dirty = true;
  }

  /** Show a new block payload. The camera stays where it is unless `refit` (or nothing was shown yet). */
  setBlocks(d, { refit = false, view = 'iso' } = {}) {
    if (this.built) { this.scene.remove(this.built.opaque, this.built.blended); this.built.dispose(); this.built = null; }
    this.empty = !d.count;
    if (d.count) {
      this.built = buildMeshes(d, this.sheet); this.built.setTextured(this.prefs.textured);
      this.scene.add(this.built.opaque, this.built.blended);
      if (this.layer != null) this.built.setLayer(this.layer);
    }
    if (this.overlay) {   // something else is on show (the Pose tab's model): keep the blocks ready behind it
      this.blockDims = d.dims.map(Number); this._refitBlocks = this._refitBlocks || refit;
      if (this.built) this.built.opaque.visible = this.built.blended.visible = false;
      this.dirty = true; return;
    }
    this.dims = d.dims.map(Number);
    this._buildGround();
    const resized = String(this.dims) !== this._fitDims;
    if ((refit || !this.fitted) && d.count) { this.fitted = true; this.snap(view, false); }
    else if (resized && !this.touched && d.count) this.snap(this.lastView || view, true);   // nobody moved the camera: keep the build framed
    this._fitDims = String(this.dims);
    this.dirty = true;
  }
  /** Show `group` in place of the blocks, framed as a box of `dims` blocks; null brings the blocks back. */
  setOverlay(group, dims, pad = 0) {
    if (this.overlay) this.scene.remove(this.overlay);
    if (group && !this.overlay) this.blockDims = this.dims;
    this.overlay = group || null; this.groundPad = group ? pad : 0;
    if (group) { this.scene.add(group); if (dims) this.dims = dims.map(Number); }
    else if (this.blockDims) { this.dims = this.blockDims; this.blockDims = null; }
    if (this.built) this.built.opaque.visible = this.built.blended.visible = !group;
    this._buildGround();
    if (!group && (this._refitBlocks || !this.touched) && this.built) { this._refitBlocks = false; this.snap(this.lastView || 'iso', true); }
    this._fitDims = group ? this._fitDims : String(this.dims);
    this.dirty = true;
  }
  _buildGround() {
    const [dx, , dz] = this.dims, cell = +this.prefs.cell || 16;
    if (this.ground) { this.scene.remove(this.ground); this.ground.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }); }
    const g = this.ground = new THREE.Group();
    // lies at y = 0 (the build's bottom layer): faint lines every block, bold lines every `cell` blocks
    const pad = Math.max(cell, 8, this.groundPad || 0), lo = -Math.ceil(pad / cell) * cell, hi = Math.ceil((Math.max(dx, dz) + pad) / cell) * cell;
    const span = hi - lo, mid = (lo + hi) / 2;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(span, span),
      new THREE.MeshBasicMaterial({ color: 0x4f8a3c, transparent: true, opacity: 0.85, depthWrite: false, side: THREE.DoubleSide }));
    plane.rotation.x = -Math.PI / 2; plane.position.set(mid, -0.02, mid); g.add(plane);
    if (span <= 1024) {
      const fine = new THREE.GridHelper(span, span, 0x000000, 0x000000);
      fine.material.transparent = true; fine.material.opacity = 0.18; fine.material.depthWrite = false; fine.position.set(mid, -0.015, mid); g.add(fine);
    }
    const bold = new THREE.GridHelper(span, span / cell, 0xffffff, 0xffffff);
    bold.material.transparent = true; bold.material.opacity = 0.6; bold.material.depthWrite = false; bold.position.set(mid, -0.01, mid); g.add(bold);
    g.visible = !!this.prefs.grid; this.scene.add(g); this.dirty = true;
  }
  setGrid(on) { this.prefs.grid = !!on; if (this.ground) this.ground.visible = !!on; this.dirty = true; }
  setCell(n) { this.prefs.cell = +n || 16; this._buildGround(); }
  setTextured(on) { this.prefs.textured = !!on; if (this.built) this.built.setTextured(!!on); this.dirty = true; }
  /** Show only layers below `y` (1…height); null or the full height shows everything. */
  setLayer(y) { const top = (this.blockDims || this.dims)[1]; this.layer = y == null || y >= top ? null : y; if (this.built) this.built.setLayer(this.layer == null ? top + 1 : this.layer); this.dirty = true; }

  /** Aim at the middle of the build from a named side (or a [x, y, z] direction), far enough back to fit it. */
  snap(view = 'iso', animate = true) {
    const dir = Array.isArray(view) ? view : SNAPS[view]; if (!dir || !this.renderer) return;
    this.touched = false; this.lastView = view;
    const [dx, dy, dz] = this.dims, centre = new THREE.Vector3(dx / 2, dy / 2, dz / 2);
    const d = new THREE.Vector3(...dir).normalize();
    // exact fit: the nearest distance at which all eight corners of the build's box are in view
    const up = Math.abs(d.y) > 0.99 ? new THREE.Vector3(0, 0, -1) : new THREE.Vector3(0, 1, 0);
    const right = new THREE.Vector3().crossVectors(d, up).normalize(), top = new THREE.Vector3().crossVectors(right, d).normalize();
    const tv = Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2), th = tv * this.camera.aspect;
    let dist = 1;
    for (let i = 0; i < 8; i++) {
      const c = new THREE.Vector3((i & 1 ? 0.5 : -0.5) * dx, (i & 2 ? 0.5 : -0.5) * dy, (i & 4 ? 0.5 : -0.5) * dz);
      dist = Math.max(dist, c.dot(d) + Math.abs(c.dot(top)) / tv, c.dot(d) + Math.abs(c.dot(right)) / th);
    }
    dist = dist * 1.1 + 1;
    const pos = centre.clone().addScaledVector(d, dist);
    if (Math.abs(d.y) > 0.99) pos.z += d.y > 0 ? 0.001 * dist : -0.001 * dist;   // keep north up the screen from above
    this.camera.up.set(0, 1, 0);
    if (!animate) { this.controls.target.copy(centre); this.camera.position.copy(pos); this.camera.lookAt(centre); this.tween = null; this.dirty = true; return; }
    this.tween = { t0: performance.now(), ms: 260, p0: this.camera.position.clone(), p1: pos, c0: this.controls.target.clone(), c1: centre };
  }
  fit() { const dir = this.camera.position.clone().sub(this.controls.target); this.snap(dir.lengthSq() ? dir.toArray() : 'iso'); }
  _stepTween(now) {
    const t = this.tween, k = Math.min(1, (now - t.t0) / t.ms), e = 1 - Math.pow(1 - k, 3);
    this.controls.target.lerpVectors(t.c0, t.c1, e);
    // swing around the target rather than cutting through the build
    const r0 = t.p0.clone().sub(t.c0), r1 = t.p1.clone().sub(t.c1);
    const len = THREE.MathUtils.lerp(r0.length(), r1.length(), e);
    const dir = r0.normalize().lerp(r1.normalize(), e); if (dir.lengthSq() < 1e-6) dir.copy(r1); dir.normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(dir, len);
    this.camera.lookAt(this.controls.target); this.dirty = true;
    if (k >= 1) this.tween = null;
  }

  /** A small JPEG of what the view shows now (project thumbnails), or null without WebGL. */
  snapshot(width = 480, height = 300) {
    if (!this.renderer || (this.empty && !this.overlay)) return null;
    this.renderer.render(this.scene, this.camera);
    const src = this.renderer.domElement, c = document.createElement('canvas'); c.width = width; c.height = height;
    const s = Math.max(width / src.width, height / src.height), w = src.width * s, hgt = src.height * s;
    c.getContext('2d').drawImage(src, (width - w) / 2, (height - hgt) / 2, w, hgt);
    return c.toDataURL('image/jpeg', 0.82);
  }
}
