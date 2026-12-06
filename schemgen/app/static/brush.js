// The touch-up brush, shared by the model studio and the art studio: paint, add or remove blocks
// right on the build, or pick a block from it. Edits are settings (`touchups.cells`, world
// coordinates, one undo step per stroke); the server applies them as the `touch_up` block step,
// after every automatic step and before the gravity check.
import * as THREE from 'three';
import { h, put, api, toast, fail, icon, blockField, parseMix, fullName, niceName } from './ui.js';

const MODES = [['paint', 'Paint', 'Change the blocks you drag over'], ['add', 'Add', 'Put blocks on the surface you drag over'],
  ['remove', 'Remove', 'Take away the blocks you drag over'], ['pick', 'Pick', 'Click a block to paint with it (or Alt-click in any mode)']];
const SIZES = [1, 2, 3, 5, 8];
// face order of the 3D payload: up, down, north, east, south, west
const DIRS = [[0, 1, 0], [0, -1, 0], [0, 0, -1], [1, 0, 0], [0, 0, 1], [-1, 0, 0]];
const key = (x, y, z) => x + 4096 * (y + 4096 * z);
const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));

export function createBrush(studio, view, viewEl, { sizeOf = () => 0 } = {}) {
  let on = false, mode = 'paint', size = 1, mix = parseMix('minecraft:white_concrete'), recent = [];
  let faces = null;          // visible faces of the current build: Map(blockKey → bitmask of open sides)
  let stroke = null;         // Map(cellKey → [x, y, z, mode]) while dragging
  const btn = h('button', { type: 'button', tip: 'Touch up: paint, add or remove blocks by hand (P)', onclick: () => setOn(!on) }, icon('pencil'), 'Touch up');

  // ---- the floating panel --------------------------------------------------------------------
  const modeBox = h('div', { class: 'seg fill' });
  const modeBtns = MODES.map(([m, label, tip]) => { const b = h('button', { type: 'button', tip, onclick: () => setMode(m) }, label); modeBox.append(b); return b; });
  const sizeBox = h('div', { class: 'seg' });
  const sizeBtns = SIZES.map(n => { const b = h('button', { type: 'button', tip: n === 1 ? 'One block' : `About ${n} blocks across`, onclick: () => { size = n; drawPanel(); } }, String(n)); sizeBox.append(b); return b; });
  const field = blockField({ blocks: studio.blocks, allowNone: false, tip: 'The block to paint with. "Mix several" scatters a few blocks at random.',
    onChange: v => { if (parseMix(v).length) { mix = parseMix(v); if (mode === 'remove' || mode === 'pick') setMode('paint'); remember(); } } });
  field.set(formatMix(mix));
  const recentRow = h('div', { class: 'row wrap', style: { gap: '4px' } });
  const count = h('small', { class: 'muted grow' });
  const clearBtn = h('button', { type: 'button', class: 'btn sm ghost', tip: 'Undo every touch-up on this build', onclick: clearAll }, 'Clear all');
  const panel = h('div', { class: 'glass', hidden: true, style: { position: 'absolute', top: '12px', left: '12px', width: '290px', padding: '10px 12px',
    borderRadius: '12px', zIndex: 6, display: 'flex', flexDirection: 'column', gap: '8px' } },
    h('div', { class: 'row' }, h('b', { class: 'grow' }, 'Touch up'), h('button', { type: 'button', class: 'btn ghost icon sm', tip: 'Close (Esc)', onclick: () => setOn(false) }, icon('x'))),
    modeBox,
    h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'muted', style: { width: '38px' } }, 'Block'), field.el),
    recentRow,
    h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'muted', style: { width: '38px' } }, 'Size'), sizeBox),
    h('small', { class: 'faint' }, 'Drag on the build to touch it up. Drag empty space to turn the view. Alt-click picks a block. Undo works as usual.'),
    h('div', { class: 'row' }, count, clearBtn));
  viewEl.append(panel);

  // ---- 3D helpers: a box where the brush is, and cubes showing a stroke until the server catches up
  const hover = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)), new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true }));
  hover.renderOrder = 10; hover.visible = false; view.scene.add(hover);
  const MAXP = 20000;
  const preview = new THREE.InstancedMesh(new THREE.BoxGeometry(1.04, 1.04, 1.04), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.85 }), MAXP);
  preview.count = 0; preview.renderOrder = 9; preview.frustumCulled = false; view.scene.add(preview);
  const hexOf = name => { const b = studio.blocks.by.get(fullName(name)); return b ? b.hex : '#ff00ff'; };

  function drawPanel() {
    modeBtns.forEach((b, i) => b.classList.toggle('on', MODES[i][0] === mode));
    sizeBtns.forEach((b, i) => { b.classList.toggle('on', SIZES[i] === size); b.disabled = mode === 'pick'; });
    const n = ((studio.S && studio.S.touchups && studio.S.touchups.cells) || []).length;
    count.textContent = n ? `${n.toLocaleString()} block${n === 1 ? '' : 's'} touched up` : 'No touch-ups yet';
    clearBtn.disabled = !n;
    put(recentRow, recent.map(r => h('button', { type: 'button', class: 'btn ghost icon sm', tip: r.split(',').map(x => niceName(x.split('*')[0].trim())).join(' + '),
      onclick: () => { mix = parseMix(r); field.set(r); if (mode === 'remove' || mode === 'pick') setMode('paint'); else drawPanel(); } }, studio.blocks.swatch(parseMix(r)[0].name, 24, 's24'))));
    btn.classList.toggle('on', on);
  }
  function remember() { const r = formatMix(mix); recent = [r, ...recent.filter(x => x !== r)].slice(0, 10); drawPanel(); }
  function setMode(m) { mode = m; drawPanel(); }
  function setOn(v) {
    on = !!v && !view.overlay; panel.hidden = !on; hover.visible = false; view.dirty = true;
    if (view.renderer) view.renderer.domElement.style.cursor = on ? 'crosshair' : '';
    drawPanel();
  }

  // ---- which faces of the current build can be seen (from the 3D payload) ---------------------------
  function readFaces(d) {
    faces = new Map();
    if (!d || !d.count) return;
    const pos = new Uint16Array(b64(d.pos).buffer), dir = b64(d.dir);
    for (let i = 0; i < d.count; i++) { const k = key(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]); faces.set(k, (faces.get(k) || 0) | (1 << dir[i])); }
  }

  function hit(e) {
    if (!view.built || !view.renderer) return null;
    const r = view.renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), view.camera);
    const x = ray.intersectObjects([view.built.opaque, view.built.blended], false)[0];
    if (!x || !x.face) return null;
    const n = x.face.normal, inside = x.point.clone().addScaledVector(n, -0.5);
    const cell = [Math.floor(inside.x), Math.floor(inside.y), Math.floor(inside.z)];
    const d = DIRS.findIndex(v => v[0] === Math.round(n.x) && v[1] === Math.round(n.y) && v[2] === Math.round(n.z));
    return { cell, dir: d };
  }
  /** The cells one dab of the brush touches: [[x, y, z], …] in the view's block coordinates. */
  function dab(t) {
    const out = [], r = size / 2, R = Math.ceil(r), [cx, cy, cz] = t.cell;
    for (let dx = -R; dx <= R; dx++) for (let dy = -R; dy <= R; dy++) for (let dz = -R; dz <= R; dz++) {
      if (size > 1 && dx * dx + dy * dy + dz * dz > r * r) continue;
      if (size === 1 && (dx || dy || dz)) continue;
      const x = cx + dx, y = cy + dy, z = cz + dz, open = faces && faces.get(key(x, y, z));
      if (!open) continue;   // only blocks you can see
      if (mode === 'add') {   // add on the side you are pointing at, where that side is open
        const d = t.dir; if (d < 0 || !(open & (1 << d))) continue;
        const [nx, ny, nz] = DIRS[d]; out.push([x + nx, y + ny, z + nz]);
      } else out.push([x, y, z]);
    }
    return out;
  }
  const pickName = () => {   // a weighted random block from the mix
    const total = mix.reduce((a, m) => a + m.weight, 0); let t = Math.random() * total;
    for (const m of mix) { t -= m.weight; if (t <= 0) return m.name; }
    return mix[mix.length - 1].name;
  };
  function addToStroke(cells) {
    for (const c of cells) { const k = key(c[0] + 2048, c[1] + 2048, c[2] + 2048); if (!stroke.has(k)) stroke.set(k, [...c, mode === 'remove' ? 'minecraft:air' : pickName()]); }
    drawPreview();
  }
  function drawPreview() {
    const m = new THREE.Matrix4(), col = new THREE.Color(); let i = 0;
    for (const [x, y, z, name] of stroke ? stroke.values() : []) {
      if (i >= MAXP) break;
      m.makeTranslation(x + 0.5, y + 0.5, z + 0.5); preview.setMatrixAt(i, m);
      preview.setColorAt(i, col.set(mode === 'remove' ? '#ff4040' : hexOf(name))); i++;
    }
    preview.count = i; preview.instanceMatrix.needsUpdate = true; if (preview.instanceColor) preview.instanceColor.needsUpdate = true; view.dirty = true;
  }
  function showHover(t) {
    if (!t) { hover.visible = false; view.dirty = true; return; }
    const s = mode === 'pick' ? 1 : size, [x, y, z] = t.cell;
    hover.scale.setScalar(s + 0.06); hover.position.set(x + 0.5, y + 0.5, z + 0.5);
    if (mode === 'add' && t.dir >= 0) { const d = DIRS[t.dir]; hover.position.x += d[0]; hover.position.y += d[1]; hover.position.z += d[2]; }
    hover.material.color.set(mode === 'remove' ? 0xff5050 : 0xffffff); hover.visible = true; view.dirty = true;
  }
  async function pick(t) {
    try {
      const r = await api('api/block/at', { block: t.cell });
      if (!r.block || r.block === 'minecraft:air') return;
      mix = parseMix(r.block); field.set(r.block); remember(); if (mode === 'pick' || mode === 'remove') setMode('paint');
      toast(`Painting with ${niceName(r.block)}`);
    } catch (err) { fail(err); }
  }
  function finishStroke() {
    if (!stroke || !stroke.size) { stroke = null; drawPreview(); return; }
    const o = studio.state.origin || [0, 0, 0], sz = sizeOf(studio.S) || 0, m = mode;
    const cells = [...stroke.values()].map(([x, y, z, name]) => [x + o[0], y + o[1], z + o[2], name, m, sz]);
    const old = (studio.S.touchups && studio.S.touchups.cells) || [];
    studio.change({ touchups: { size: sz, cells: [...old, ...cells] } });
    if (m !== 'remove') remember();
    stroke = null;   // the preview stays until the new build arrives
  }
  function clearAll() {
    const n = ((studio.S.touchups && studio.S.touchups.cells) || []).length; if (!n) return;
    studio.change({ touchups: { size: 0, cells: [] } });
    toast(`${n.toLocaleString()} touch-ups cleared`, { action: { label: 'Undo', run: () => studio.undo && studio.undo() } });
  }

  // ---- pointer: a stroke starts on the build; anywhere else the view turns as usual --------------
  viewEl.addEventListener('pointerdown', e => {
    if (!on || e.button !== 0 || view.overlay || studio.showingBefore) return;
    const t = hit(e); if (!t) return;
    e.stopPropagation(); e.preventDefault();   // capture phase: the orbit controls never see it
    if (e.altKey || mode === 'pick') { pick(t); return; }
    stroke = new Map(); addToStroke(dab(t));
    const move = ev => { const tt = hit(ev); showHover(tt); if (tt) addToStroke(dab(tt)); };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); finishStroke(); };
    addEventListener('pointermove', move); addEventListener('pointerup', up);
  }, true);
  viewEl.addEventListener('pointermove', e => { if (on && !stroke) showHover(hit(e)); });
  viewEl.addEventListener('pointerleave', () => { if (!stroke) showHover(null); });
  addEventListener('keydown', e => {
    if (e.key === 'Escape' && on) setOn(false);
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox';
    if ((e.key === 'p' || e.key === 'P') && !typing && !e.metaKey && !e.ctrlKey && !e.altKey) setOn(!on);
  });

  drawPanel();
  return {
    button: btn,
    /** a new build arrived: read its faces, drop the stroke preview */
    onBlocks(d) { readFaces(d); if (!stroke) { preview.count = 0; view.dirty = true; } },
    onSettings() { drawPanel(); },
    setOn,
  };
}

function formatMix(mix) { return mix.map(m => m.name.replace(/^minecraft:/, '') + (m.weight > 1 ? '*' + m.weight : '')).join(', '); }
