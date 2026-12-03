// The Pose tab of the model studio: bend the model at its joints before it becomes blocks.
//
// While the tab is open the 3D view shows the model itself (not the blocks) with its skeleton on
// top. The page poses a light copy with three.js skinning; the result, one rotation per joint, is
// the `pose` setting, and the server bends the real mesh the same way (schemgen/pose/rig.py).
//   drag a joint            aims the bone that leads to it; a hand or foot pulls the whole limb (IK)
//   click a joint           rotation rings for fine control
//   ready-made poses        fitted to this model by the server (schemgen/pose/humanoid.py)
// A model without a skeleton gets one from sixteen markers the user drags into place.
import * as THREE from 'three';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { h, clear, put, api, toast, fail, button, icon, askText, ask, store, clone } from './ui.js';

const TYPES = { float32: Float32Array, int8: Int8Array, uint8: Uint8Array, uint16: Uint16Array };
const COL = { centre: 0xffffff, left: 0xff7a6b, right: 0x62a8ff, dim: 0x9aa4b0, pick: 0xffe14d, hover: 0xffffff };
const LINKS = [['hips', 'chest'], ['chest', 'neck'], ['neck', 'head_top'],
  ...['left', 'right'].flatMap(s => [['chest', `${s}_shoulder`], [`${s}_shoulder`, `${s}_elbow`], [`${s}_elbow`, `${s}_wrist`],
    ['hips', `${s}_hip`], [`${s}_hip`, `${s}_knee`], [`${s}_knee`, `${s}_ankle`]])];
const ROLE_WORDS = { hips: 'Hips', spine: 'Lower back', chest: 'Chest', upper_chest: 'Upper chest', neck: 'Neck', head: 'Head',
  shoulder: 'shoulder', upper_arm: 'upper arm', lower_arm: 'forearm', hand: 'hand', upper_leg: 'thigh', lower_leg: 'shin', foot: 'foot', toes: 'toes' };
const jointLabel = j => {
  if (!j.role) return j.name;
  const m = /^(left|right)_(.+)$/.exec(j.role);
  return m ? `${m[1] === 'left' ? 'Left' : 'Right'} ${ROLE_WORDS[m[2]] || m[2]}` : (ROLE_WORDS[j.role] || j.role);
};
const sideOf = id => (id.startsWith('left_') ? 'left' : id.startsWith('right_') ? 'right' : 'centre');
const otherSide = id => (id.startsWith('left_') ? 'right_' + id.slice(5) : id.startsWith('right_') ? 'left_' + id.slice(6) : null);
const round = v => Math.round(v * 1e5) / 1e5;

function discTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d');
  g.beginPath(); g.arc(32, 32, 27, 0, Math.PI * 2); g.fillStyle = '#fff'; g.fill();
  g.lineWidth = 7; g.strokeStyle = 'rgba(0,0,0,0.85)'; g.stroke();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace;
  return t;
}

/** A stick figure for a pose thumbnail: `points` are the joints of the server's reference skeleton. */
function drawFigure(canvas, points, bones, names) {
  const dpr = Math.min(devicePixelRatio || 1, 2), size = 60;
  canvas.width = canvas.height = size * dpr; canvas.style.width = canvas.style.height = size + 'px';
  const g = canvas.getContext('2d'); g.scale(dpr, dpr);
  const yaw = -0.5, c = Math.cos(yaw), s = Math.sin(yaw);
  const P = points.map(([x, y, z]) => [x * c + z * s, y, -x * s + z * c]);
  let lo = [1e9, 1e9], hi = [-1e9, -1e9];
  for (const p of P) for (let k = 0; k < 2; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  const pad = 7, k = (size - 2 * pad) / Math.max(hi[0] - lo[0], hi[1] - lo[1], 0.6);
  const X = p => size / 2 + (p[0] - (lo[0] + hi[0]) / 2) * k, Y = p => size - pad - (p[1] - lo[1]) * k;
  const style = getComputedStyle(document.documentElement), ink = style.getPropertyValue('--text').trim() || '#fff', far = style.getPropertyValue('--faint').trim() || '#777';
  g.lineCap = 'round'; g.lineJoin = 'round';
  g.strokeStyle = far; g.globalAlpha = 0.5; g.lineWidth = 1; g.beginPath(); g.moveTo(6, size - pad + 2.5); g.lineTo(size - 6, size - pad + 2.5); g.stroke(); g.globalAlpha = 1;
  const order = bones.map(([a, b]) => ({ a, b, z: (P[a][2] + P[b][2]) / 2 })).sort((u, v) => u.z - v.z);
  const head = names.indexOf('head'), top = names.indexOf('head_end');
  const zs = P.map(p => p[2]), zlo = Math.min(...zs), zhi = Math.max(...zs), near = z => (zhi - zlo < 0.05 ? 1 : (z - zlo) / (zhi - zlo));
  for (const { a, b, z } of order) {
    if (b === top) continue;
    g.strokeStyle = ink; g.globalAlpha = 0.45 + 0.55 * near(z);
    g.lineWidth = /arm|hand/.test(names[b]) ? 3.2 : /leg|foot|toes/.test(names[b]) ? 3.8 : 4.6;
    g.beginPath(); g.moveTo(X(P[a]), Y(P[a])); g.lineTo(X(P[b]), Y(P[b])); g.stroke();
  }
  if (head >= 0 && top >= 0) {
    const m = [(P[head][0] + P[top][0]) / 2, (P[head][1] + P[top][1]) / 2];
    g.globalAlpha = 1; g.fillStyle = ink; g.beginPath(); g.arc(X(m), Y(m), 0.085 * k, 0, Math.PI * 2); g.fill();
  }
}

export function createPoseTab(studio) {
  const view = studio.view;
  let pane = null, active = false, mode = 'loading', info = null, lib = null, peek = false;
  let meshKey = null, meshData = null, body = null, bones = [], shown = [], selected = -1, hovered = -1;
  let markers = null, markerIds = [], hoverMarker = null, backTo = null, busyText = '';
  let lastPose = 'null', fitKey = '', loading = null, dragging = null, needInfo = true, cameraFor = null;
  let symmetric = store.get('pose:sym', false), showAll = store.get('pose:all', false), centreInside = store.get('pose:centre', true);
  let mirrorMarkers = store.get('pose:mirror', true);

  // ---- scene -------------------------------------------------------------------------------------
  const root = new THREE.Group(), fit = new THREE.Group(), orient = new THREE.Group();
  root.add(new THREE.HemisphereLight(0xffffff, 0x8d8a80, 2.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.position.set(0.5, 1, 0.8); root.add(sun);
  root.add(fit); fit.add(orient);
  const disc = discTexture();
  const dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 13, sizeAttenuation: false, vertexColors: true, map: disc, alphaTest: 0.4, transparent: true, depthTest: false }));
  const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.8, depthTest: false }));
  dots.renderOrder = 21; lines.renderOrder = 20; dots.frustumCulled = lines.frustumCulled = false;
  root.add(lines, dots);
  let rings = null;
  if (view.renderer) {
    rings = new TransformControls(view.camera, view.renderer.domElement);
    rings.setMode('rotate'); rings.setSpace('local'); rings.setSize(0.75);
    rings.addEventListener('change', () => { view.dirty = true; });
    rings.addEventListener('dragging-changed', e => {
      view.controls.enabled = !e.value;
      if (!e.value) commit();
    });
    rings.addEventListener('objectChange', () => { if (selected >= 0) mirrorOf([selected]); drawSkeleton(); });
    rings.visible = false; rings.enabled = false;
    root.add(rings);
  }
  const label = h('div', { class: 'vplabel' }); label.hidden = true;
  view.el.append(label);
  const modelBtn = h('button', { type: 'button', tip: 'The model with its joints: pose it here', onclick: () => setPeek(false) }, 'Model');
  const blocksBtn = h('button', { type: 'button', tip: 'How the pose comes out in blocks', onclick: () => setPeek(true) }, 'Blocks');

  const v3 = () => new THREE.Vector3(), quat = () => new THREE.Quaternion();
  const worldPos = o => o.getWorldPosition(v3());
  const toWorld = p => orient.localToWorld(v3().fromArray(p.toArray ? p.toArray() : p));
  const toModel = p => orient.worldToLocal(p.clone());

  // ---- loading the model and its skeleton ----------------------------------------------------------
  const settingsKey = S => JSON.stringify([S.rotate, S.swap_yz, S.mirror, S.size, S.axis, S.unlink, S.size_xyz, S.rig, studio.state.model_path]);
  async function refresh() {
    if (loading) return loading;
    loading = (async () => {
      try {
        fitKey = settingsKey(studio.S); needInfo = false;
        if (!info) { mode = 'loading'; draw(); }
        await studio.flush();   // the server answers for the settings it has
        info = await api('api/pose/info');
        if (!info.model) { mode = 'nomodel'; teardown(); return; }
        if (info.mesh_key !== meshKey) {
          busyText = 'Loading the model…'; draw();
          meshData = await loadMesh(); meshKey = info.mesh_key; buildBody();
        }
        applyFit();
        if (mode !== 'place') mode = info.rigged ? 'pose' : 'norig';
        if (info.rigged) { lastPose = ''; applyPose(studio.S.pose); }
        if (!lib) lib = await api('api/pose/library');
      } catch (e) { mode = 'error'; busyText = String(e.message || e); }
      finally { loading = null; busyText = mode === 'error' ? busyText : ''; show(); draw(); if (settingsKey(studio.S) !== fitKey && active) refresh(); }
    })();
    return loading;
  }
  async function loadMesh() {
    const r = await fetch('api/pose/mesh');
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || 'The model could not be loaded for posing.');
    const buf = await r.arrayBuffer(), dv = new DataView(buf);
    const len = dv.getUint32(4, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, len))), base = 8 + len;
    const geo = new THREE.BufferGeometry();
    for (const a of head.arrays) {
      const data = new TYPES[a.dtype](buf, base + a.offset, a.length);
      geo.setAttribute(a.name, new THREE.BufferAttribute(data, a.size, a.name === 'normal' || a.name === 'skinWeight'));
    }
    head.groups.forEach((g, i) => geo.addGroup(g.start * 3, g.count * 3, i));
    geo.computeBoundingSphere(); geo.computeBoundingBox();
    return { geo, head };
  }
  function teardown() {
    if (body) { orient.remove(body); body.geometry.dispose(); for (const m of [].concat(body.material)) { if (m.map) m.map.dispose(); m.dispose(); } body = null; }
    bones = []; selected = hovered = -1; if (rings) rings.detach();
  }
  function buildBody() {
    const old = meshData; teardown(); meshData = old;
    const { geo, head } = meshData;
    const mats = head.groups.map(g => {
      const m = new THREE.MeshLambertMaterial({ color: new THREE.Color(...g.colour), side: THREE.DoubleSide, alphaTest: g.cutout ? 0.5 : 0 });
      if (g.texture >= 0) { m.map = new THREE.TextureLoader().load(`api/pose/texture?i=${g.texture}&k=${info.mesh_key}`, () => { view.dirty = true; }); m.map.colorSpace = THREE.NoColorSpace; }
      return m;
    });
    if (info.rigged && head.joints === info.joints.length) {
      const holder = new THREE.Group();
      bones = info.joints.map(j => { const b = new THREE.Bone(); b.name = j.name; return b; });
      info.joints.forEach((j, i) => {
        const p = j.parent >= 0 ? info.joints[j.parent].pos : [0, 0, 0];
        bones[i].position.set(j.pos[0] - p[0], j.pos[1] - p[1], j.pos[2] - p[2]);
        (j.parent >= 0 ? bones[j.parent] : holder).add(bones[i]);
      });
      const still = new THREE.Bone(); holder.add(still);   // vertices that never move hang from this one
      body = new THREE.SkinnedMesh(geo, mats);
      body.add(holder); orient.add(body); root.updateMatrixWorld(true);
      body.bind(new THREE.Skeleton([...bones, still]));
    } else {
      bones = [];
      body = new THREE.Mesh(geo, mats); orient.add(body);
    }
    body.frustumCulled = false;
    const some = info.joints.filter(j => j.role).length;
    shown = info.joints.map((j, i) => i).filter(i => showAll || info.joints[i].role || some < 6 || info.joints.length <= 30);
    // which side of the body a joint is on (for "copy left to right")
    const n = info.lateral ? v3().fromArray(info.lateral) : v3().set(1, 0, 0), mid = info.joints.length ? v3().fromArray(info.joints[0].pos) : v3();
    info.joints.forEach(j => { const d = v3().fromArray(j.pos).sub(mid).dot(n), r = j.role || ''; j.side = r.startsWith('left_') ? 1 : r.startsWith('right_') ? -1 : j.partner === info.joints.indexOf(j) ? 0 : Math.sign(d); });
  }
  function applyFit() {
    const [sx, sy, sz] = info.scale, lo = info.lo, hi = info.hi;
    const dims = [sx * (hi[0] - lo[0]), sy * (hi[1] - lo[1]), sz * (hi[2] - lo[2])];
    const o = info.orient;
    orient.quaternion.setFromRotationMatrix(new THREE.Matrix4().set(o[0], o[1], o[2], 0, o[3], o[4], o[5], 0, o[6], o[7], o[8], 0, 0, 0, 0, 1));
    fit.scale.set(sx, sy, sz);
    fit.position.set(dims[0] / 2 - sx * (lo[0] + hi[0]) / 2, -sy * lo[1], dims[2] / 2 - sz * (lo[2] + hi[2]) / 2);
    fit.userData.baseY = fit.position.y; fit.userData.dims = dims.map(d => Math.max(1, Math.ceil(d)));
    root.updateMatrixWorld(true);
  }
  function show() {
    if (!active) return;
    const on = !peek && info && info.model && body;
    modelBtn.classList.toggle('on', !peek); blocksBtn.classList.toggle('on', peek);
    if (on) {
      const dims = fit.userData.dims;
      if (view.overlay !== root) view.setOverlay(root, dims, Math.max(...dims) * 0.75);
      else if (String(view.dims) !== String(dims)) { view.dims = dims; view._buildGround(); }
      const key = studio.state.model_path + '|' + (info.rigged ? 1 : 0);
      if (cameraFor !== key) { cameraFor = key; view.snap('front', false); }
    } else if (view.overlay === root) view.setOverlay(null);
    if (rings) { const use = on && mode === 'pose' && selected >= 0 && !!bones[selected]; rings.enabled = rings.visible = use; if (use) rings.attach(bones[selected]); else rings.detach(); }
    if (body) for (const m of [].concat(body.material)) { m.transparent = mode === 'place'; m.opacity = mode === 'place' ? 0.55 : 1; m.depthWrite = true; m.needsUpdate = true; }
    drawSkeleton();
    view.dirty = true;
  }
  function setPeek(on) { peek = on; show(); }

  // ---- the pose itself -----------------------------------------------------------------------------
  function applyPose(pose) {
    const key = JSON.stringify(pose || null);
    if (key === lastPose || !bones.length) return;
    lastPose = key;
    const local = (pose && pose.local) || {};
    info.joints.forEach((j, i) => { const q = local[j.name]; if (q) bones[i].quaternion.fromArray(q).normalize(); else bones[i].quaternion.identity(); });
    ground(); drawSkeleton(); drawTools(); markLibrary();
  }
  function currentLocal() {
    const out = {};
    info.joints.forEach((j, i) => { const q = bones[i].quaternion; if (Math.abs(q.w) < 1 - 1e-9) out[j.name] = [round(q.x), round(q.y), round(q.z), round(q.w)]; });
    return out;
  }
  function commit(name = null) {
    if (!bones.length) return;
    const local = currentLocal(), pose = Object.keys(local).length ? { name, local } : null;
    lastPose = JSON.stringify(pose);
    if (JSON.stringify(studio.S.pose || null) !== lastPose) studio.change({ pose });
    ground(); drawSkeleton(); drawTools(); markLibrary();
  }
  /** Keep the lowest point of the posed model on the ground. */
  function ground() {
    if (!body) return;
    fit.position.y = fit.userData.baseY || 0;
    root.updateMatrixWorld(true);
    if (!body.isSkinnedMesh) { view.dirty = true; return; }
    const pos = body.geometry.getAttribute('position'), step = Math.max(1, Math.floor(pos.count / 4000)), p = v3();
    let low = Infinity;
    for (let i = 0; i < pos.count; i += step) { p.fromBufferAttribute(pos, i); body.applyBoneTransform(i, p); p.applyMatrix4(body.matrixWorld); if (p.y < low) low = p.y; }
    if (isFinite(low)) fit.position.y -= low;
    root.updateMatrixWorld(true); view.dirty = true;
  }
  const mirrorQuat = q => {   // the same turn on the other side of the body
    const n = info.lateral || [1, 0, 0], d = 2 * (q.x * n[0] + q.y * n[1] + q.z * n[2]);
    return quat().set(d * n[0] - q.x, d * n[1] - q.y, d * n[2] - q.z, q.w);
  };
  function mirrorOf(list) {
    if (!symmetric) return;
    for (const i of list) { const k = info.joints[i].partner; if (k !== i && bones[k]) bones[k].quaternion.copy(mirrorQuat(bones[i].quaternion)); }
  }
  /** Turn a bone by a rotation given in world axes. */
  function turnWorld(bone, delta) {
    const pw = bone.parent.getWorldQuaternion(quat()), w = bone.getWorldQuaternion(quat());
    bone.quaternion.copy(pw.invert()).multiply(delta.clone().multiply(w)).normalize();
    bone.updateMatrixWorld(true);
  }
  function aim(parent, joint, target) {
    const a = worldPos(parent), cur = worldPos(joint).sub(a), want = target.clone().sub(a);
    if (cur.lengthSq() < 1e-12 || want.lengthSq() < 1e-12) return;
    turnWorld(parent, quat().setFromUnitVectors(cur.normalize(), want.normalize()));
  }
  function reach(upper, mid, end, target) {   // two-bone IK: the limb bends so `end` lands on `target`
    const a = worldPos(upper), b = worldPos(mid), c = worldPos(end);
    const l1 = b.distanceTo(a), l2 = c.distanceTo(b), at = target.clone().sub(a);
    if (l1 < 1e-9 || l2 < 1e-9 || at.lengthSq() < 1e-12) return;
    const d = THREE.MathUtils.clamp(at.length(), Math.abs(l1 - l2) + 1e-4 * l1, (l1 + l2) * 0.9995), dir = at.normalize();
    let bend = b.clone().sub(a); bend.addScaledVector(dir, -bend.dot(dir));
    if (bend.length() < 1e-3 * l1) { bend = v3().copy(view.camera.up).applyQuaternion(view.camera.quaternion); bend.addScaledVector(dir, -bend.dot(dir)); }
    bend.normalize();
    const cosA = THREE.MathUtils.clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1), sinA = Math.sqrt(1 - cosA * cosA);
    const b2 = a.clone().addScaledVector(dir, cosA * l1).addScaledVector(bend, sinA * l1), c2 = a.clone().addScaledVector(dir, d);
    turnWorld(upper, quat().setFromUnitVectors(b.sub(a).normalize(), b2.clone().sub(a).normalize()));
    const b3 = worldPos(mid), c3 = worldPos(end);
    turnWorld(mid, quat().setFromUnitVectors(c3.sub(b3).normalize(), c2.sub(b3).normalize()));
  }

  // ---- what is drawn on top of the model -----------------------------------------------------------
  function drawSkeleton() {
    const P = [], C = [], L = [], col = new THREE.Color();
    const visible = active && !peek && body && (mode === 'pose' || mode === 'place');
    dots.visible = lines.visible = !!visible;
    if (!visible) { view.dirty = true; return; }
    root.updateMatrixWorld(true);
    if (mode === 'place') {
      for (const id of markerIds) {
        const w = toWorld(markers[id]); P.push(w.x, w.y, w.z);
        col.setHex(id === hoverMarker || (dragging && dragging.id === id) ? COL.pick : COL[sideOf(id)]); C.push(col.r, col.g, col.b);
      }
      for (const [a, b] of LINKS) { const u = toWorld(markers[a]), w = toWorld(markers[b]); L.push(u.x, u.y, u.z, w.x, w.y, w.z); }
    } else {
      const set = new Set(shown);
      for (const i of shown) {
        const j = info.joints[i], w = worldPos(bones[i]); P.push(w.x, w.y, w.z);
        col.setHex(i === selected ? COL.pick : i === hovered ? COL.hover : !j.role ? COL.dim : j.side > 0 ? COL.left : j.side < 0 ? COL.right : COL.centre); C.push(col.r, col.g, col.b);
        let p = j.parent; while (p >= 0 && !set.has(p)) p = info.joints[p].parent;
        if (p >= 0) { const u = worldPos(bones[p]); L.push(u.x, u.y, u.z, w.x, w.y, w.z); }
      }
    }
    dots.geometry.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); dots.geometry.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
    lines.geometry.setAttribute('position', new THREE.Float32BufferAttribute(L, 3));
    view.dirty = true;
  }

  // ---- mouse ---------------------------------------------------------------------------------------
  const canvas = view.renderer ? view.renderer.domElement : null;
  const ray = new THREE.Raycaster();
  const pointer = e => { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top, w: r.width, h: r.height }; };
  function pick(e) {   // the joint (or marker) under the pointer
    const m = pointer(e), p = v3();
    let best = -1, bestD = 15 * 15;
    const n = mode === 'place' ? markerIds.length : shown.length;
    for (let k = 0; k < n; k++) {
      if (mode === 'place') p.copy(toWorld(markers[markerIds[k]])); else bones[shown[k]].getWorldPosition(p);
      p.project(view.camera); if (p.z > 1) continue;
      const dx = (p.x + 1) / 2 * m.w - m.x, dy = (1 - p.y) / 2 * m.h - m.y, d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = k; }
    }
    return best < 0 ? null : mode === 'place' ? markerIds[best] : shown[best];
  }
  function setRay(e) { const m = pointer(e); ray.setFromCamera(new THREE.Vector2(m.x / m.w * 2 - 1, 1 - m.y / m.h * 2), view.camera); }
  function onPlane(e, through) {   // where the pointer is on the plane through `through` that faces the camera
    setRay(e);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(view.camera.getWorldDirection(v3()), through);
    return ray.ray.intersectPlane(plane, v3());
  }
  function insideModel(e) {   // the middle of the model along the line of sight under the pointer
    setRay(e);
    const hits = ray.intersectObject(body, false);
    if (hits.length < 2) return null;
    const first = hits[0], next = hits.find(x => x.distance > first.distance + 1e-4 * first.distance);
    return next ? first.point.clone().lerp(next.point, 0.5) : null;
  }
  const live = () => active && !peek && body && (mode === 'pose' || mode === 'place');
  function down(e) {
    if (!live() || e.button !== 0) return;
    if (rings && rings.enabled && rings.axis) { view.controls.enabled = false; return; }   // the rings take it
    const hit = pick(e);
    dragging = { x: e.clientX, y: e.clientY, id: hit, moved: false };
    if (hit == null) return;
    view.controls.enabled = false;
    try { canvas.setPointerCapture(e.pointerId); } catch { /* not a real pointer */ }
    if (mode === 'pose') { selected = hit; show(); drawTools(); }
  }
  function move(e) {
    if (!live()) return;
    if (!dragging || dragging.id == null) {
      if (dragging) { if (Math.hypot(e.clientX - dragging.x, e.clientY - dragging.y) > 4) dragging.moved = true; return; }
      const hit = pick(e);
      if (mode === 'place') { if (hit !== hoverMarker) { hoverMarker = hit; drawSkeleton(); } }
      else if ((hit ?? -1) !== hovered) { hovered = hit ?? -1; drawSkeleton(); }
      canvas.style.cursor = hit != null ? 'grab' : '';
      const name = hit == null ? '' : mode === 'place' ? markerName(hit) : jointLabel(info.joints[hit]);
      label.hidden = !name; if (name) { const m = pointer(e); label.textContent = name; label.style.left = m.x + 14 + 'px'; label.style.top = m.y + 14 + 'px'; }
      return;
    }
    if (!dragging.moved && Math.hypot(e.clientX - dragging.x, e.clientY - dragging.y) < 4) return;
    dragging.moved = true; label.hidden = true; canvas.style.cursor = 'grabbing';
    if (mode === 'place') {
      const id = dragging.id, at = (centreInside && insideModel(e)) || onPlane(e, toWorld(markers[id]));
      if (!at) return;
      markers[id].copy(toModel(at));
      const twin = otherSide(id);
      if (mirrorMarkers && twin) {   // the other side follows, mirrored across the body's middle
        const side = v3().set(1, 0, 0).applyQuaternion(orient.quaternion.clone().invert()), mid = markers.hips;
        const rel = markers[id].clone().sub(mid); markers[twin].copy(mid).add(rel.addScaledVector(side, -2 * rel.dot(side)));
      }
      drawSkeleton(); return;
    }
    const i = dragging.id, j = info.joints[i];
    if (j.parent < 0) return;   // the root has nothing to swing from: use its rings
    const target = onPlane(e, worldPos(bones[i])); if (!target) return;
    const p = j.parent, g = info.joints[p].parent, limb = /_(hand|foot)$/.test(j.role || '') && g >= 0 && !e.shiftKey;
    if (limb) { reach(bones[g], bones[p], bones[i], target); mirrorOf([g, p]); } else { aim(bones[p], bones[i], target); mirrorOf([p]); }
    drawSkeleton();
  }
  function up(e) {
    if (!dragging) { view.controls.enabled = true; return; }
    const d = dragging; dragging = null; view.controls.enabled = true;
    try { canvas.releasePointerCapture(e.pointerId); } catch { /* fine */ }
    canvas.style.cursor = '';
    if (!live()) return;
    if (mode === 'pose') {
      if (d.id == null) { if (!d.moved && selected >= 0) { selected = -1; show(); drawTools(); } }   // a click on nothing lets go of the joint
      else if (d.moved) commit();
    } else drawSkeleton();
  }
  if (canvas) {
    canvas.addEventListener('pointerdown', down, true);
    canvas.addEventListener('pointermove', move);
    addEventListener('pointerup', up);
    canvas.addEventListener('pointerleave', () => { label.hidden = true; });
    addEventListener('keydown', e => {
      if (!live() || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.metaKey || e.ctrlKey) return;
      if (e.key === 'Escape' && selected >= 0 && !document.querySelector('.scrim, .pop')) { selected = -1; show(); drawTools(); }
    });
  }

  // ---- adding a skeleton ---------------------------------------------------------------------------
  const markerName = id => { const m = (info.markers || []).find(x => x.id === id); return (m ? m.label : id) + (sideOf(id) === 'centre' ? '' : ' (the figure’s own ' + sideOf(id) + ')'); };
  const setMarkers = obj => { markers = {}; markerIds = Object.keys(obj); for (const id of markerIds) markers[id] = v3().fromArray(obj[id]); };
  async function startPlacing() {
    try {
      const start = info.rig || (await api('api/pose/guess', {})).markers;
      backTo = mode; setMarkers(start);
      if (bones.length) { for (const b of bones) b.quaternion.identity(); lastPose = ''; ground(); }
      mode = 'place'; selected = -1; show(); draw();
      view.snap('front');
    } catch (e) { fail(e); }
  }
  async function guessAgain() { try { setMarkers((await api('api/pose/guess', {})).markers); drawSkeleton(); } catch (e) { fail(e); } }
  function swapSides() { for (const id of markerIds) { const t = otherSide(id); if (t && id.startsWith('left_')) { const a = markers[id].clone(); markers[id].copy(markers[t]); markers[t].copy(a); } } drawSkeleton(); }
  async function finishPlacing() {
    const spec = Object.fromEntries(markerIds.map(id => [id, markers[id].toArray().map(c => Math.round(c * 1e6) / 1e6)]));
    busyText = 'Working out which part of the model follows which joint…'; draw();
    try {
      const r = await api('api/pose/rig', { markers: spec });
      mode = 'pose'; busyText = '';
      studio.change({ rig: r.rig });
      needInfo = true; await refresh();
      toast('Skeleton added. Pick a pose, or drag the joints.', { kind: 'ok' });
    } catch (e) { busyText = ''; draw(); fail(e); }
  }
  function cancelPlacing() { mode = backTo || (info.rigged ? 'pose' : 'norig'); markers = null; lastPose = ''; if (info.rigged) applyPose(studio.S.pose); show(); draw(); }
  async function removeSkeleton() {
    if (!await ask({ title: 'Remove the skeleton?', message: 'The model goes back to its original shape. You can undo this.', ok: 'Remove', danger: true })) return;
    studio.change({ rig: null, pose: null }); needInfo = true; refresh();
  }

  // ---- the side panel ------------------------------------------------------------------------------
  let libBox = null, toolBox = null;
  async function usePose(p) {
    try {
      const r = await api('api/pose/resolve', { name: p.name });
      lastPose = ''; applyPose({ name: r.name, local: r.local }); commit(r.name);
    } catch (e) { fail(e); }
  }
  function markLibrary() {
    if (!libBox) return;
    const cur = (studio.S.pose && studio.S.pose.name) || '';
    for (const b of libBox.querySelectorAll('button.posecard')) b.classList.toggle('on', b.dataset.name === cur);
  }
  function drawLibrary() {
    if (!libBox || !lib) return;
    clear(libBox);
    if (!info.stock) { libBox.append(h('p', { class: 'note' }, 'This skeleton does not look like a human body (hips, two arms, two legs), so the ready-made poses do not fit it. Drag its joints to pose it.')); return; }
    const groups = [];
    for (const p of lib.poses) { let g = groups.find(x => x.name === p.group); if (!g) groups.push(g = { name: p.group, poses: [] }); g.poses.push(p); }
    for (const g of groups) {
      const grid = h('div', { class: 'posegrid' });
      for (const p of g.poses) {
        const c = h('canvas');
        const card = h('button', { type: 'button', class: 'posecard', tip: p.description || p.label, dataset: { name: p.name }, onclick: () => usePose(p) }, c, h('span', null, p.label));
        if (p.yours) card.append(h('span', { class: 'del', tip: 'Delete this saved pose', onclick: async e => {
          e.stopPropagation();
          if (!await ask({ title: 'Delete this pose?', message: `“${p.label}” is removed from your poses. Builds that already use it are not changed.`, ok: 'Delete', danger: true })) return;
          try { await api('api/pose/delete', { name: p.name }); lib = await api('api/pose/library'); drawLibrary(); } catch (err) { fail(err); }
        } }, icon('x')));
        grid.append(card);
        drawFigure(c, p.points, lib.bones, lib.names);
      }
      libBox.append(h('div', { class: 'poselabel' }, g.name === 'Yours' ? 'Your poses' : g.name), grid);
    }
    markLibrary();
  }
  function drawTools() {
    if (!toolBox || mode !== 'pose' || !info) return;
    const j = selected >= 0 ? info.joints[selected] : null, posed = !!(studio.S.pose && studio.S.pose.local && Object.keys(studio.S.pose.local).length);
    const hidden = info.joints.length - info.joints.filter(x => x.role).length;
    const flip = how => () => {
      const src = bones.map(b => b.quaternion.clone());
      info.joints.forEach((jt, i) => {
        const k = jt.partner;
        if (how === 'flip') bones[i].quaternion.copy(mirrorQuat(src[k]));
        else if (k !== i && jt.side === (how === 'l2r' ? -1 : 1)) bones[i].quaternion.copy(mirrorQuat(src[k]));
      });
      commit();
    };
    const sw = (label, on, set, tip) => { const box = h('input', { type: 'checkbox', checked: on, onchange: () => set(box.checked) }); return h('label', { class: 'switch', tip }, box, h('span', { class: 'track' }), h('span', null, label)); };
    put(toolBox,
      h('div', { class: 'callout', style: { display: 'block' } },
        j ? [h('div', { class: 'row' }, h('b', { class: 'grow ellip' }, jointLabel(j)), button('Straighten', { cls: 'sm', ic: 'reset', tip: 'Put this joint back the way the model came', onclick: () => { bones[selected].quaternion.identity(); mirrorOf([selected]); commit(); } })),
          h('div', { class: 'note tight' }, j.parent < 0 ? 'Turn the whole body with the coloured rings.' : 'Drag it, or turn it with the coloured rings. Click empty space to let go.')]
          : h('span', null, 'Drag a joint to move it. Drag a hand or a foot and the whole arm or leg follows. Click a joint for rotation rings.')),
      h('div', { class: 'row wrap', style: { margin: '8px 0' } },
        button('Mirror', { cls: 'sm', tip: 'Swap left and right: the whole pose flips', onclick: flip('flip') }),
        button('Left → right', { cls: 'sm', tip: 'Make the right side match the left', onclick: flip('l2r') }),
        button('Right → left', { cls: 'sm', tip: 'Make the left side match the right', onclick: flip('r2l') }),
        button('Clear pose', { cls: 'sm', ic: 'reset', disabled: !posed, tip: 'Back to the shape the model came in', onclick: () => { for (const b of bones) b.quaternion.identity(); commit(); } })),
      h('div', null, sw('Move both sides together', symmetric, v => { symmetric = v; store.set('pose:sym', v); }, 'Whatever you do to an arm or a leg happens to the other one too, mirrored.')),
      hidden > 0 && info.joints.length > 30 ? h('div', { style: { marginTop: '6px' } }, sw(`Show every joint (${info.joints.length})`, showAll, v => { showAll = v; store.set('pose:all', v); buildShown(); drawSkeleton(); }, 'Fingers, hair, clothes and other small joints. Off shows only the main body joints.')) : null,
      h('div', { class: 'row', style: { marginTop: '10px' } },
        button('Save this pose…', { ic: 'save', disabled: !posed, tip: 'Keep this pose to use on other models', onclick: savePose })));
  }
  function buildShown() { const some = info.joints.filter(j => j.role).length; shown = info.joints.map((j, i) => i).filter(i => showAll || info.joints[i].role || some < 6 || info.joints.length <= 30); if (!shown.includes(selected)) { selected = -1; show(); } }
  async function savePose() {
    const name = await askText({ title: 'Save pose', label: 'Name for this pose', value: (studio.S.pose && studio.S.pose.name) || '', ok: 'Save',
      note: 'Saved poses show under “Your poses” for every model, and work on the command line as --pose NAME.' });
    if (!name) return;
    try {
      const r = await api('api/pose/save', { name, local: currentLocal() });
      lib = await api('api/pose/library'); commit(r.name); drawLibrary();
      toast(`Pose “${r.name}” saved`, { kind: 'ok' });
    } catch (e) { fail(e); }
  }
  function draw() {
    if (!pane) return;
    const st = studio.state, kept = pane.querySelector('.posekeep');
    const top = h('div');
    libBox = toolBox = null;
    if (busyText && mode !== 'error') top.append(h('div', { class: 'callout' }, h('span', { class: 'spinner' }), h('span', null, busyText)));
    if (mode === 'loading') top.append(h('p', { class: 'note' }, 'Getting the model ready…'));
    else if (mode === 'error') top.append(h('div', { class: 'callout err' }, icon('warn'), h('span', null, busyText)), button('Try again', { onclick: () => { needInfo = true; refresh(); } }));
    else if (mode === 'nomodel') top.append(h('section', { class: 'group' }, h('p', { class: 'note' }, st.model_path ? 'Only 3D models can be posed (not .vox files or pictures).' : 'Open a model first. Then you can put it in a pose here.')));
    else if (mode === 'norig') top.append(h('section', { class: 'group' },
      h('div', { class: 'gh' }, h('h3', null, 'This model has no skeleton')),
      h('p', { class: 'note' }, 'To bend a model it needs joints. Add them here: sixteen dots (hips, knees, elbows…) that you drag onto the model. Schem Gen works out the rest.'),
      h('p', { style: { margin: '10px 0' } }, button('Add a skeleton', { kind: 'primary', ic: 'plus', onclick: startPlacing })),
      h('p', { class: 'note' }, 'Works best on a figure standing with its arms and legs apart. Parts that are fused together in the model (an arm pressed against the body) stay fused.'),
      h('p', { class: 'note' }, 'Models that come with a skeleton (rigged .glb or .vrm files, for example from Mixamo, VRoid or Sketchfab’s “rigged” filter) skip this step. Try ', h('code', null, 'samples/mannequin.glb'), '.')));
    else if (mode === 'place') {
      const sw = (label, key, get, set, tip) => { const box = h('input', { type: 'checkbox', checked: get(), onchange: () => { set(box.checked); store.set(key, box.checked); } }); return h('label', { class: 'switch', tip }, box, h('span', { class: 'track' }), h('span', null, label)); };
      top.append(h('section', { class: 'group' },
        h('div', { class: 'gh' }, h('h3', null, 'Place the joints')),
        h('p', { class: 'note' }, 'Drag each dot to its joint. ', h('b', { style: { color: '#ff7a6b' } }, 'Red'), ' is the figure’s own left side, ', h('b', { style: { color: '#62a8ff' } }, 'blue'), ' its right. Hover a dot to see its name. Turn the view to check from the side.'),
        h('div', null, sw('Other side follows', 'pose:mirror', () => mirrorMarkers, v => { mirrorMarkers = v; }, 'Moving a joint on one side moves its twin on the other, mirrored.')),
        h('div', { style: { marginTop: '6px' } }, sw('Keep joints inside the model', 'pose:centre', () => centreInside, v => { centreInside = v; }, 'A dragged joint lands in the middle of the part under the pointer (the centre of the arm, not its surface).')),
        h('div', { class: 'row wrap', style: { margin: '10px 0 4px' } },
          button('Start over', { cls: 'sm', ic: 'reset', tip: 'Back to Schem Gen’s first guess', onclick: guessAgain }),
          button('Swap left and right', { cls: 'sm', tip: 'Use this if the figure faces away from the front view', onclick: swapSides })),
        h('div', { class: 'row', style: { marginTop: '12px' } },
          button('Cancel', { kind: 'ghost', onclick: cancelPlacing }), h('span', { class: 'grow' }),
          button('Build the skeleton', { kind: 'primary', ic: 'check', disabled: !!busyText, onclick: finishPlacing }))));
    } else if (mode === 'pose') {
      libBox = h('div'); toolBox = h('div');
      top.append(
        h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'Ready-made poses')), libBox),
        h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'Adjust')), toolBox,
          info.mirrored ? h('p', { class: 'note' }, 'Mirror (Shape tab) is applied after posing, so this view shows the model unmirrored.') : null,
          meshData && meshData.head.thinned ? h('p', { class: 'note' }, 'This is a lighter copy of the model for posing. The build uses every triangle.') : null));
    }
    put(pane, top, kept);
    if (kept) kept.hidden = mode !== 'pose';
    const sk = pane.querySelector('.poseskel');
    if (sk) put(sk, !info || !info.rigged ? null : [
      h('p', { class: 'note' }, info.source === 'placed' ? 'Skeleton: placed by you.' : `Skeleton: came with the model (${info.joints.length} joints).`),
      info.source === 'placed' ? h('div', { class: 'row wrap' }, button('Move the joints…', { cls: 'sm', ic: 'pencil', onclick: startPlacing }), button('Remove skeleton', { cls: 'sm', kind: 'ghost', ic: 'trash', onclick: removeSkeleton })) : null]);
    drawLibrary(); drawTools();
  }

  return {
    build(el, s) {
      pane = el;
      const f = s.form;
      pane.append(h('div', { class: 'posekeep' }, f.group('Options', () => [
        f.toggle({ key: 'pose_keep_scale', label: 'Keep the character’s size', help: 'On: “Size” on the Shape tab keeps measuring the model as it came, so a figure that sits or lies down stays the same scale and the build just changes shape. Off: the posed shape is stretched to the size.' }),
        h('div', { class: 'poseskel' })])));
      draw();
    },
    onTab(id) {
      const was = active; active = id === 'pose';
      if (active && !was) {
        studio.viewExtras.hidden = false; put(studio.viewExtras, modelBtn, blocksBtn);
        peek = false;
        if (needInfo || !info || settingsKey(studio.S) !== fitKey) refresh(); else { show(); draw(); }
      } else if (!active && was) {
        studio.viewExtras.hidden = true; clear(studio.viewExtras);
        if (mode === 'place') cancelPlacing();
        label.hidden = true; if (canvas) canvas.style.cursor = '';
        if (view.overlay === root) view.setOverlay(null);
        if (rings) { rings.detach(); rings.enabled = rings.visible = false; }
      }
    },
    /** The settings changed under us (undo, redo, a reset, another model). */
    onSettings(S) {
      if (!S) return;
      if (settingsKey(S) !== fitKey) { needInfo = true; if (active && mode !== 'place') refresh(); return; }
      if (info && info.rigged && mode === 'pose') applyPose(S.pose);
    },
    get mode() { return mode; },
  };
}
