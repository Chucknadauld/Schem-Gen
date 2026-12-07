// The model studio: a 3D model → blocks, tweaked live. The shared parts (top bar, 3D view,
// undo, save, export, materials) are in shell.js; this file is the Shape, Colour and Blocks tabs.
import * as THREE from 'three';
import { createStudio } from './shell.js';
import { createPoseTab } from './pose.js';
import { h, clear, put, clamp, api, toast, fail, button, icon, fmtInt, niceName, shortName, fullName, blockGrid, modal, askText, menu,
  uploadFiles, openParts, pickFiles, numberBox, helpDot, copyText, store, blockField } from './ui.js';

const BIAS_STEP = 0.02, BIAS_MAX = 0.3;
const rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
const LIGHT_PRESETS = [['Front left', -35, 35], ['Front', 0, 25], ['Front right', 35, 35], ['Side', -80, 20], ['Above', 0, 75], ['Rim light', 180, 25]];
let innerField = null;   // the “Line the inside with” block picker
let sel = new Set(), bias = {}, inspected = null, hovered = null;   // the palette being edited
let grid = null, palSel = null, palSum = null, detail = null, dimsNote = null, sizesBtn = null, previewDlg = null;
let toneNote = null, lastTone = false, autoNote = null, pad = null, sun = null, tab = null, picking = false;
let fullH = 0, cutNote = null;
const cutFields = [];   // the two cut sliders: their range follows the model's height
let uploading = null, msgKey = null, msgNode = null, shownAnyway = null;

let studio = null, pose = null, installedPicker = false;
await createStudio({
  init: s => { studio = s; },
  kind: 'model',
  dropLabel: 'Drop to open this model here (several open in new tabs)',
  snaps: [['iso', '3D', 'Three-quarter view'], ['front', 'Front', 'From the south (+Z), level'], ['back', 'Back', 'From the north (−Z)'],
    ['left', 'Left', 'From the west (−X)'], ['right', 'Right', 'From the east (+X)'], ['top', 'Top', 'Straight down, north up'], ['bottom', 'Bottom', 'Straight up from below']],
  tabs: [
    { id: 'shape', label: 'Shape', ic: 'cube', tip: 'Size, orientation, hollow or solid', build: buildShape },
    { id: 'pose', label: 'Pose', ic: 'person', tip: 'Bend the model at its joints: ready-made poses, or drag the joints yourself',
      build: (pane, s) => { pose = createPoseTab(s); pose.build(pane, s); } },
    { id: 'colour', label: 'Colour', ic: 'eye', tip: 'Adjust the model’s colours before they become blocks', build: buildColour },
    { id: 'blocks', label: 'Blocks', ic: 'grid', tip: 'Which blocks may be used, and how they are chosen', build: buildBlocks },
    { id: 'materials', label: 'Materials', ic: 'layers', tip: 'What you need to gather' },
  ],
  title: st => st.project || st.model || 'New model',
  nameKey: st => st.model_path || '',
  defaultName: st => (st.model || '').replace(/\.[^.]+$/, ''),
  subtitle: st => (st.model ? `${st.model}${st.triangles ? ' · ' + fmtInt(st.triangles) + ' triangles' : ''}` : ''),
  viewMessage,
  beforeChange(patch, s) {   // turning "each side separately" on starts from the current dimensions
    if (patch.unlink === true && s.state.dims && !(s.S.size_xyz || []).every(v => v >= 3)) return { ...patch, size_xyz: s.state.dims.map(Math.round) };
    return patch;
  },
  onAdopt: S => { readPalette(S); if (pose) pose.onSettings(S); drawLight(); },
  onChange: (patch, s) => { if (pose) pose.onSettings(s.S); drawToneNote(); drawCut(); drawLight(); },
  onTab: id => { tab = id; if (pose) pose.onTab(id); if (id !== 'colour') setPicking(false); drawLight(); },
  onState,
  onFiles: files => openModelFiles(files),
  menuItems: () => [{ label: 'Open another model here…', ic: 'folder', run: async () => openModelFiles(await pickFiles()) }, '-'],
  materialActions: r => [
    button('Less', { kind: 'ghost', cls: 'sm', ic: 'minus', tip: 'Use less of this block', onclick: () => nudgeBias(r.id, -1) }),
    button('More', { kind: 'ghost', cls: 'sm', ic: 'plus', tip: 'Use more of this block', onclick: () => nudgeBias(r.id, 1) }),
    button('', { kind: 'ghost', cls: 'icon sm danger', ic: 'x', tip: 'Do not use this block (takes it out of the palette)', onclick: () => removeBlock(r.id) }),
  ],
  materialBadge: r => {
    const steps = Math.round(-(bias[r.id] || 0) / BIAS_STEP);
    return steps ? h('span', { class: 'badge ' + (steps > 0 ? 'accent' : 'warn'), tip: steps > 0 ? 'You asked for more of this block' : 'You asked for less of this block' }, steps > 0 ? `more ${steps}` : `less ${-steps}`) : null;
  },
});
window.__sgReady = true;

// ---- the 3D view's message when there is nothing to show --------------------------------------
function viewMessage(st) {
  const missing = (st.missing || []).length ? st.model_path + '|' + st.missing.join('|') : null;
  const key = uploading ? 'up:' + uploading : !st.model_path ? 'empty' : (st.error && !st.dims) ? 'err:' + st.error
    : missing && missing !== shownAnyway ? 'miss:' + missing : null;
  if (key === msgKey) return msgNode;
  msgKey = key;
  if (!key) msgNode = null;
  else if (uploading) msgNode = h('div', null, h('div', { class: 'row', style: { justifyContent: 'center' } }, h('span', { class: 'spinner' }), h('h2', { style: { margin: 0 } }, uploading)));
  else if (key === 'empty') msgNode = h('div', null, h('h2', null, 'Drop a 3D model here'),
    h('p', { class: 'muted' }, '.glb · .gltf · .vrm · .fbx · .obj (with its .mtl and textures) · .dae · .3mf · .amf · .stl · .ply · .off · .3ds · .pmx · .pmd · .vox · .blend · .usd (with Blender installed) · pictures — or a folder or .zip (.rar, .7z) of them'),
    h('p', { style: { marginTop: '14px' } }, button('Choose files…', { kind: 'primary', onclick: async () => openModelFiles(await pickFiles()) })));
  else if (key.startsWith('miss:')) {
    const names = st.missing.map(m => m.split('/').pop());
    msgNode = h('div', null, h('h2', null, 'This model’s colours are missing'),
      h('p', { class: 'muted' }, `${st.model} gets its colours from ${names.join(', ')}, which ${names.length === 1 ? 'was' : 'were'} not dropped with it, so the colours you see are stand-ins.`),
      h('p', { class: 'muted' }, `Drop ${names.length === 1 ? 'that file' : 'those files'} here (the textures too), or the model’s whole folder or .zip.`),
      h('p', { style: { marginTop: '14px' } }, button('Choose files…', { kind: 'primary', onclick: async () => openModelFiles(await pickFiles()) }), ' ',
        button('Show it anyway', { onclick: () => { shownAnyway = missing; studio.drawStatus(); } })));
  }
  else msgNode = h('div', null, h('h2', null, 'That model could not be opened'), h('p', { class: 'muted' }, st.error),
    h('p', { style: { marginTop: '14px' } }, button('Choose another…', { onclick: async () => openModelFiles(await pickFiles()) })));
  return msgNode;
}
async function openModelFiles(files) {
  if (!files || !files.length) return;
  try {
    const r = await uploadFiles(files, 'api/', text => { uploading = text; studio.drawStatus(); });
    if (r && r.parts) await openParts(r.parts, text => { uploading = text || null; studio.drawStatus(); });   // several models: new tabs
    else if (r && r.added) toast(`Added ${r.added.join(', ')} to the model.`, { kind: 'ok' });
    else toast('Model opened. Your colour and block settings were kept; rotation starts fresh.', { kind: 'ok' });
  } catch (e) { fail(e); }
  uploading = null; studio.drawStatus();
}

// ---- Shape ------------------------------------------------------------------------------------
function buildShape(pane, s) {
  const f = s.form;
  dimsNote = h('div', { class: 'sub' });
  sizesBtn = button('Compare sizes', { cls: 'sm', ic: 'image', tip: 'Builds the model at six sizes, smaller and bigger than this one, and shows each from the front with a close-up of the face and what it takes to build. Click one to use it.',
    onclick: () => openPreviews('sizes') });
  const turn = (axis, i) => {
    const step = d => { const r = [...s.S.rotate]; let v = ((r[i] + d + 180) % 360 + 360) % 360 - 180; if (v === -180) v = 180; r[i] = v; s.change({ rotate: r }); f.sync(); };
    return f.slider({ key: 'rotate', index: i, label: `Turn ${axis}`, min: -180, max: 180, step: 1, unit: '°', live: false, cls: 'narrow',
      before: h('button', { class: 'btn sm', type: 'button', tip: 'Quarter turn back', onclick: () => step(-90) }, '−90'),
      after: h('button', { class: 'btn sm', type: 'button', tip: 'Quarter turn', onclick: () => step(90) }, '+90') });
  };
  pane.append(
    f.group('Size', () => [
      f.number({ key: 'size', label: 'Size', min: 3, max: 2000, unit: 'blocks', enabled: x => !x.unlink,
        help: 'How many blocks the model measures along the side chosen below. Bigger means more detail and more blocks to place.' }),
      f.select({ key: 'axis', label: 'Measured along', enabled: x => !x.unlink, options: [['longest', 'Longest side'], ['y', 'Height (Y)'], ['x', 'Width (X)'], ['z', 'Length (Z)']],
        help: '“Longest side” fits the model’s longest side to the size, so models that lie on their side still come out the size you expect.' }),
      dimsNote,
      h('div', { class: 'inline', style: { margin: '2px 0 6px' } }, sizesBtn),
      f.toggle({ key: 'unlink', label: 'Set each side separately', help: 'Give an exact width, height and length. The model is stretched to fit, so it can end up squashed.' }),
      f.number({ key: 'size_xyz', index: 0, label: 'Width (X)', min: 3, max: 2000, unit: 'blocks', visible: x => !!x.unlink }),
      f.number({ key: 'size_xyz', index: 1, label: 'Height (Y)', min: 3, max: 2000, unit: 'blocks', visible: x => !!x.unlink }),
      f.number({ key: 'size_xyz', index: 2, label: 'Length (Z)', min: 3, max: 2000, unit: 'blocks', visible: x => !!x.unlink }),
    ], { auto: autoFor('size') }),
    f.group('Orientation', () => [
      turn('X', 0), turn('Y', 1), turn('Z', 2),
      f.toggle({ key: 'swap_yz', label: 'Stand it up (model is Z-up)', help: 'Many STL files (Thingiverse and friends) treat Z as up and come in lying on their back. This stands them up. Leave it off for .glb files.' }),
      f.seg({ key: 'mirror', label: 'Mirror', options: [['', 'Off'], ['x', 'X'], ['y', 'Y'], ['z', 'Z']], help: 'Flip the model along one axis.' }),
    ], { auto: autoFor('orientation') }),
    f.group('Cut off', () => [
      cutSlider(f, 'cut_below', 'Cut off the bottom', 'cut_above', 'Blocks to take off the bottom of the model, such as the legs for a bust. The cut is flat, at one exact layer.'),
      cutSlider(f, 'cut_above', 'Cut off the top', 'cut_below', 'Blocks to take off the top of the model.'),
      cutNote = h('div', { class: 'sub' }),
      f.toggle({ key: 'cut_cap', label: 'Floor over the cut', enabled: hasCut,
        help: 'On: one flat layer of blocks, coloured like the edge of the cut, closes the bottom so you cannot see inside. Off: no floor. The statue just ends at the cut with only its outer walls, open underneath.' }),
      f.toggle({ key: 'cut_tidy', label: 'Remove loose bits', enabled: hasCut,
        help: 'Takes away small pieces the cut leaves floating, such as the fingertips of a hand that hung below the cut. Parts that were separate all along stay.' }),
    ], { auto: autoFor('cut') }),
    f.group('Inside', () => [
      f.toggle({ key: 'hollow', label: 'Hollow: keep only the outer shell', help: 'Removes every block that cannot be seen from outside. The fewest blocks to gather and place.' }),
      f.toggle({ key: 'fill_interior', label: 'Fill the inside solid', help: 'Fills closed-off spaces inside the model with blocks. With Hollow also on you get one clean outer shell with nothing inside.' }),
      innerRow(s),
    ], { auto: autoFor('inside') }),
    f.group('Advanced', () => [
      f.select({ key: 'algorithm', label: 'Surface method', help: 'How the model’s surface is turned into blocks. Standard suits almost everything.',
        options: [['ray', 'Standard'], ['bvh_ray', 'Standard, all surfaces (bvh_ray)'], ['ncrb', 'Tighter shell (ncrb)'], ['bvh_ray_thickness', 'Thicker walls, fewer holes'], ['solid', 'Solid (watertight models)']] }),
      f.toggle({ key: 'multisample', label: 'Smooth texture sampling', help: 'Averages 16 texture samples per block: less speckle, slightly softer. Off is faster and noisier.' }),
    ], { id: 'shape-adv', collapsed: true, auto: autoFor('surface') }),
    h('p', { class: 'note' }, 'Changes on this tab rebuild the shape when you let go, which takes a few seconds on big models. Colour and block changes are near-instant.'));
}

function hasCut(x) { return +x.cut_below > 0 || +x.cut_above > 0; }
// Stored as a share of the height, so the cut stays at the knees when the size changes; shown in blocks.
function innerRow(s) {   // one layer of a chosen block just inside the shell
  innerField = blockField({ blocks: s.blocks, placeholder: 'None', allowNone: true, onChange: v => s.change({ inner_layer: v || '' }) });
  return s.form.custom({ key: 'inner_layer', label: 'Line the inside with', el: innerField.el, show: v => innerField.set(v || ''),
    help: 'One layer of this block right behind the outer shell, all the way round the inside (for example crying obsidian behind an obsidian skin). Works on a hollow build; small gaps in the shell are bridged. None = off.' });
}
function cutSlider(f, key, label, other, help) {
  const fld = { key, label, help, min: 0, max: 100, nmax: 10000, step: 1, unit: 'blocks', live: false, enabled: () => fullH > 0,
    view: v => Math.round(+v * fullH),
    model: b => { if (!fullH) return 0; const left = fullH - 1 - Math.round(+(studio.S[other] || 0) * fullH); return clamp(Math.round(b), 0, Math.max(0, left)) / fullH; } };
  cutFields.push(fld);
  return f.slider(fld);
}
function drawCut(st) {
  if (st && st.full_height) fullH = st.full_height;
  for (const fld of cutFields) { const r = fld.row && fld.row.querySelector('input[type=range]'); if (r && fullH && +r.max !== fullH - 1) { r.max = fullH - 1; studio.form.sync(); } }
  if (!cutNote || !studio.S) return;
  const S = studio.S, lo = Math.round(+S.cut_below * fullH), hi = Math.round(+S.cut_above * fullH);
  cutNote.textContent = !fullH ? '' : hasCut(S) ? `Keeps ${fullH - lo - hi} of the model’s ${fullH} layers.` : `The model is ${fullH} blocks tall. Nothing is cut off.`;
}

// ---- Colour -----------------------------------------------------------------------------------
function buildColour(pane, s) {
  const f = s.form;
  pane.append(
    h('div', { class: 'row wrap', style: { gap: '6px', padding: '10px 0 2px' } },
      button('Try different looks', { kind: 'primary', cls: 'sm', ic: 'image', tip: 'Builds the model a few different ways (auto tone, lights, dither, contrast…) and shows them side by side. Click the one you like.',
        onclick: () => openPreviews('looks') }),
      button('Auto everything', { cls: 'sm', ic: 'check', tip: 'Picks good settings for orientation, inside, colours, light, simplify and matching in one go. Undo puts them back.',
        onclick: () => autoFor('all')() })),
    f.group('Adjust', () => [
      f.slider({ key: 'brightness', label: 'Brightness', min: -0.5, max: 0.5, step: 0.01 }),
      f.slider({ key: 'contrast', label: 'Contrast', min: 0.2, max: 2.5, step: 0.01 }),
      f.slider({ key: 'saturation', label: 'Saturation', min: 0, max: 2.5, step: 0.01, help: '0 is greyscale, 1 leaves the colours alone, higher makes them more vivid.' }),
      f.slider({ key: 'gamma', label: 'Gamma', min: 0.3, max: 3, step: 0.01, help: 'Lifts or darkens the mid-tones without clipping black and white.' }),
      f.slider({ key: 'auto_tone', label: 'Auto tone', min: 0, max: 100, step: 5, off: 0, view: v => Math.round(100 * v), model: v => v / 100, unit: '%',
        help: 'Fixes dull, dark or flat-looking models by itself: lifts dim middle tones a little and spreads the shadows and highlights, without turning skin white or changing any colour’s hue. 0 = off, 100% = the full fix. Shows below what it did to this model.' }),
      autoNote = h('div', { class: 'sub', hidden: true }),
      f.slider({ key: 'less_pink', label: 'Less pink skin', min: 0, max: 100, step: 5, off: 0, view: v => Math.round(100 * v), model: v => v / 100, unit: '%',
        help: 'Turns pinkish skin toward a natural warm skin tone. Only the hue of skin-like pinks changes: how light or dark the skin is stays, and every other colour (lips, red clothes, hair, background) is left alone. 0 = off.' }),
      f.slider({ key: 'less_yellow', label: 'Less yellow skin', min: 0, max: 100, step: 5, off: 0, view: v => Math.round(100 * v), model: v => v / 100, unit: '%',
        help: 'Turns yellowish or sallow skin toward a natural warm skin tone. Only the hue of skin-like yellows changes: how light or dark the skin is stays, and strong colours (blonde hair, gold, yellow clothes) and darker browns are left alone. 0 = off.' }),
      f.toggle({ key: 'auto_levels', label: 'Old auto levels', visible: x => !!x.auto_levels,
        help: 'The old plain stretch this project was made with. It can wash skin out to white or do nothing at all. Turn it off and use Auto tone instead.' }),
    ], { note: 'These change the model’s own colours before blocks are matched to them.', auto: autoFor('adjust') }),
    f.group('Light & shadows', () => [
      f.slider({ key: 'good_light', label: 'Good lighting', min: 0, max: 100, step: 5, off: 0, view: v => Math.round(100 * v), model: v => v / 100, unit: '%',
        help: 'Soft light from all around and above, like a model in a 3D viewer: tops and rounded parts catch the light, creases, armpits and the space under the chin go darker. Looks right from every side, so it suits statues people walk around. 0 = off.' }),
      f.toggle({ key: 'light', label: 'Lamp from one side', help: 'Shades the model as if a lamp shines on it: the side facing away gets darker, parts that block the light cast shadows, and folds and creases darken. Shows the shape even where the texture is flat, and is the biggest help for two-block builds.' }),
      lightControls(s),
      f.slider({ key: 'light_strength', label: 'Shadow darkness', min: 0, max: 1, step: 0.05, enabled: x => !!x.light, help: 'How dark the side facing away from the light gets. 1 = black.' }),
      f.slider({ key: 'light_occlusion', label: 'Darken creases', min: 0, max: 1, step: 0.05, enabled: x => !!x.light, help: 'Darkens folds, armpits and gaps between parts (ambient occlusion).' }),
      f.toggle({ key: 'light_shadows', label: 'Cast shadows', enabled: x => !!x.light, help: 'Parts between the light and the surface throw a shadow on it (an arm on the body, hair on the neck).' }),
      f.slider({ key: 'light_azimuth', label: 'Light from', min: -180, max: 180, step: 5, unit: '°', enabled: x => !!x.light,
        help: 'The exact angle, if you want it. 0 = straight from the front (the side the Front view shows). Negative comes from the left, positive from the right, ±180 from behind.' }),
      f.slider({ key: 'light_elevation', label: 'Light height', min: -45, max: 90, step: 5, unit: '°', enabled: x => !!x.light, help: '0 = level with the model, 90 = straight down from above, below 0 = from underneath.' }),
    ], { id: 'light', collapsed: false, auto: autoFor('light') }),
    f.group('Simplify', () => [
      f.slider({ key: 'quantise', label: 'Colour steps', min: 0, max: 64, step: 1, off: 0,
        help: 'Rounds each colour to this many steps per channel before matching (quantise). Lower gives a flatter, poster look; 0 turns rounding off.' }),
      f.seg({ key: 'dither_mode', label: 'Dithering', options: [['off', 'Off'], ['ordered', 'Pattern'], ['random', 'Random']],
        help: 'Mixes neighbouring blocks so in-between colours look right from a distance.' }),
      f.slider({ key: 'dither_magnitude', label: 'Dither strength', min: 0, max: 64, step: 1, enabled: x => x.dither_mode !== 'off' }),
      toneNote = h('div', { class: 'sub', hidden: true }),
      f.slider({ key: 'kmeans', label: 'Limit colours', min: 0, max: 64, step: 1, off: 0,
        help: 'Reduces the model to this many colours before matching (k-means). Fewer colours usually means fewer block types. 0 = no limit.' }),
    ], { auto: autoFor('simplify') }));
}

// ---- the light: a ball to drag, a spot to click, the camera, presets; a sun in the 3D view --------
function lightDir(az, el) { return [Math.sin(rad(az)) * Math.cos(rad(el)), Math.sin(rad(el)), Math.cos(rad(az)) * Math.cos(rad(el))]; }
function setLight(az, el) {
  az = ((az + 180) % 360 + 360) % 360 - 180; el = clamp(el, -45, 90);
  studio.change({ light: true, light_azimuth: Math.round(az), light_elevation: Math.round(el) }); studio.form.sync(); drawLight();
}
function lightControls(s) {
  const SIZE = 112, R = SIZE / 2 - 5;
  const canvas = h('canvas', { width: SIZE * 2, height: SIZE * 2, class: 'lightpad', tip: 'Drag the sun: the bright side of the ball is the side of the model that gets the light. Seen from the front.' });
  Object.assign(canvas.style, { width: SIZE + 'px', height: SIZE + 'px', cursor: 'crosshair', touchAction: 'none', borderRadius: '8px', flex: 'none' });
  const g = canvas.getContext('2d');
  let drag = null;   // [az, el] while dragging: only the ball redraws until the button is let go
  const behindBtn = h('button', { type: 'button', class: 'btn sm', tip: 'Put the light behind the model (a rim light) or back in front',
    onclick: () => { const S = studio.S; setLight(180 - S.light_azimuth, S.light_elevation); } }, 'Behind');
  const pickBtn = button('Click the model', { cls: 'sm', ic: 'target', tip: 'Then click the spot on the model that should get the most light. Esc cancels.', onclick: () => setPicking(!picking) });
  const camBtn = button('From the camera', { cls: 'sm', ic: 'eye', tip: 'Turn the view to where the lamp should be, then click: the light comes from where you are looking from.', onclick: () => {
    const v = studio.view; if (!v || !v.camera) return;
    const d = v.camera.position.clone().sub(v.controls.target).normalize();
    setLight(deg(Math.atan2(d.x, d.z)), deg(Math.asin(clamp(d.y, -1, 1))));
  } });
  const presets = h('div', { class: 'row wrap', style: { gap: '4px', marginTop: '6px' } },
    LIGHT_PRESETS.map(([label, az, el]) => h('button', { type: 'button', class: 'btn sm', onclick: () => setLight(az, el) }, label)));
  function draw() {
    const S = studio.S; if (!S) return;
    const on = !!S.light, [az, el] = drag || [+S.light_azimuth, +S.light_elevation], L = lightDir(az, el), k = clamp(+S.light_strength || 0.4, 0.15, 1);
    const W = SIZE * 2, c = W / 2, r = R * 2, img = g.createImageData(W, W), d = img.data;
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
      const nx = (x - c) / r, ny = (c - y) / r, q = nx * nx + ny * ny, i = 4 * (y * W + x);
      if (q > 1) { d[i + 3] = 0; continue; }
      const nz = Math.sqrt(1 - q), lam = Math.max(0, nx * L[0] + ny * L[1] + nz * L[2]);
      const v = on ? (1 - k) + k * lam : 0.55;
      d[i] = 222 * v; d[i + 1] = 196 * v; d[i + 2] = 170 * v; d[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    if (!on) return;
    const front = L[2] >= 0, sx = c + L[0] * r, sy = c - L[1] * r;
    g.beginPath(); g.arc(sx, sy, 11, 0, 2 * Math.PI); g.lineWidth = 4;
    if (front) { g.fillStyle = '#ffd23f'; g.fill(); g.strokeStyle = '#7a5a00'; g.stroke(); }
    else { g.setLineDash([6, 5]); g.strokeStyle = '#ffd23f'; g.stroke(); g.setLineDash([]); }
    behindBtn.classList.toggle('on', !front);
    behindBtn.textContent = front ? 'Behind' : 'Behind ✓';
  }
  function at(e) {
    const b = canvas.getBoundingClientRect(), S = studio.S;
    let nx = (e.clientX - b.left - SIZE / 2) / R, ny = (SIZE / 2 - (e.clientY - b.top)) / R;
    const q = Math.hypot(nx, ny); if (q > 1) { nx /= q; ny /= q; }
    const behind = Math.abs(+S.light_azimuth) > 90;
    const nz = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny)) * (behind ? -1 : 1);
    return [deg(Math.atan2(nx, nz)), deg(Math.asin(clamp(ny, -1, 1)))];
  }
  canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); drag = at(e); draw(); drawSun(drag); });
  canvas.addEventListener('pointermove', e => { if (drag) { drag = at(e); draw(); drawSun(drag); } });
  const done = () => { if (!drag) return; const [az, el] = drag; drag = null; setLight(az, el); };
  canvas.addEventListener('pointerup', done); canvas.addEventListener('pointercancel', done);
  pad = { draw };
  const wrap = h('div', { style: { margin: '4px 0 10px' } },
    h('div', { style: { display: 'flex', alignItems: 'center', gap: '10px' } }, canvas,
      h('div', { style: { display: 'flex', flexDirection: 'column', alignItems: 'stretch', gap: '6px', flex: '1 1 auto', minWidth: 0 } },
        pickBtn, camBtn, behindBtn)),
    h('p', { class: 'note tight', style: { margin: '6px 0 0' } }, 'Drag the sun on the ball, click the spot on the model you want lit, or turn the view to where the lamp should be and use “From the camera”.'),
    presets);
  return wrap;
}
function setPicking(on) {
  picking = !!on && !!(studio && studio.view && studio.view.built);
  const el = studio && studio.view && studio.view.renderer && studio.view.renderer.domElement;
  if (el) el.style.cursor = picking ? 'crosshair' : '';
  if (picking) toast('Click the spot on the model that should get the most light (Esc cancels).');
}
function installPicker() {
  const v = studio.view, el = v && v.renderer && v.renderer.domElement; if (!el) return;
  let down = null;
  el.addEventListener('pointerdown', e => { down = picking ? [e.clientX, e.clientY] : null; });
  el.addEventListener('pointerup', async e => {
    if (!picking || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || !v.built) return;
    const b = el.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1), v.camera);
    const hit = ray.intersectObjects([v.built.opaque, v.built.blended], false)[0];
    if (!hit || !hit.face) { toast('That missed the model. Click on the model itself.'); return; }
    const p = hit.point.clone().addScaledVector(hit.face.normal, -0.5);
    try {
      const r = await api('api/light/at', { block: [Math.floor(p.x), Math.floor(p.y), Math.floor(p.z)] });
      setPicking(false); setLight(r.azimuth, r.elevation);
      toast('Light placed. Drag the sun on the ball to fine-tune it.', { kind: 'ok' });
    } catch (err) { fail(err); }
  });
  addEventListener('keydown', e => { if (e.key === 'Escape' && picking) setPicking(false); });
}
function drawSun(over) {
  const v = studio && studio.view, S = studio && studio.S; if (!v || !v.scene || !S) return;
  const show = tab === 'colour' && !!S.light && !v.overlay && !v.empty;
  if (!sun) {
    sun = new THREE.Group();
    sun.add(new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffd23f })));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]),
      new THREE.LineDashedMaterial({ color: 0xffd23f, dashSize: 2, gapSize: 2 }));
    sun.add(line); sun.line = line; v.scene.add(sun);
  }
  sun.visible = show;
  if (show) {
    const [az, el] = over || [+S.light_azimuth, +S.light_elevation], L = lightDir(az, el), [dx, dy, dz] = v.dims;
    const c = new THREE.Vector3(dx / 2, dy / 2, dz / 2), dist = 0.5 * Math.hypot(dx, dy, dz) + 0.18 * Math.max(dx, dy, dz) + 6;
    sun.position.copy(c).addScaledVector(new THREE.Vector3(...L), dist);
    sun.children[0].scale.setScalar(Math.max(2, Math.max(dx, dy, dz) / 40));
    sun.line.geometry.setFromPoints([new THREE.Vector3(), new THREE.Vector3(...L).multiplyScalar(-(dist - 0.5 * Math.min(dx, dz)))]);
    sun.line.computeLineDistances();
  }
  v.dirty = true;
}
function drawLight() { if (pad) pad.draw(); drawSun(); }

// ---- Auto buttons and preview grids ------------------------------------------------------------------
function autoFor(group) {
  return async () => {
    try {
      await studio.flush();
      const r = await api('api/auto', { group });
      if (Object.keys(r.patch).length) { studio.change(r.patch); studio.form.sync(); drawLight(); }
      toast(r.note, { kind: 'ok', action: Object.keys(r.patch).length ? { label: 'Undo', run: () => studio.undo() } : null });
    } catch (e) { fail(e); }
  };
}
const PREVIEW_VIEWS = ['south', 'north', 'east', 'west', 'top', 'iso'];
async function openPreviews(kind) {
  const v = studio.view, snap = v && v.lastView, view = { front: 'south', back: 'north', left: 'west', right: 'east' }[snap] || (PREVIEW_VIEWS.includes(snap) ? snap : 'south');
  let job = null, last = '';
  try { await studio.flush(); job = (await api('api/previews', { kind, view })).job; } catch (e) { return fail(e); }
  const gridEl = h('div', { class: 'pgrid' }), status = h('p', { class: 'note' }, 'Starting…');
  const sizes = [['m', 'Medium'], ['l', 'Large'], ['xl', 'Huge']];
  const setSize = k => { gridEl.dataset.size = k; store.set('previewSize', k); for (const b of sizeBar.children) b.classList.toggle('on', b.dataset.k === k); };
  const sizeBar = h('div', { class: 'seg sm', tip: 'How big the pictures are' }, sizes.map(([k, label]) => h('button', { type: 'button', 'data-k': k, onclick: () => setSize(k) }, label)));
  const dlg = modal({ title: kind === 'sizes' ? 'Compare sizes' : 'Try different looks', size: 'full',
    body: [h('div', { class: 'row', style: { justifyContent: 'space-between', gap: '12px' } }, h('p', { class: 'note', style: { margin: 0 } }, kind === 'sizes'
      ? 'The same model at several sizes, from the front, with a close-up of the face. Bigger always shows a little more detail; pick the smallest one whose face you are happy with. Click one to use it.'
      : 'Your model built a few different ways, from the front. Click the one you like: it becomes your settings, and Undo goes back.'),
      h('div', { class: 'row', style: { gap: '6px', flexShrink: 0 } }, h('span', { class: 'muted' }, 'Pictures'), sizeBar)), status, gridEl],
    actions: [{ label: 'Close', kind: 'ghost' }], onClose: () => { previewDlg = null; } });
  setSize(store.get('previewSize', 'l'));
  const fmt = n => n.toLocaleString();
  const zoom = (it, i, p) => {   // one look full screen, face and all
    const big = modal({ title: it.label, size: 'full',
      body: h('div', { class: 'pzoom' }, it.face ? h('img', { class: 'face', src: `api/preview/${p.job}-${i}-face.png`, alt: 'face' }) : null, h('img', { src: `api/preview/${p.job}-${i}.png`, alt: it.label })),
      actions: [{ label: 'Back', kind: 'ghost' }, { label: 'Use this', kind: 'primary', run: () => { use(it); } }] });
    return big;
  };
  const use = it => {
    const now = !Object.keys(it.patch).length || (it.patch.size && it.patch.size === studio.S.size);
    if (!now) { studio.change(it.patch); studio.form.sync(); drawLight(); toast(`Using “${it.label}”`, { kind: 'ok', action: { label: 'Undo', run: () => studio.undo() } }); }
    dlg.close && dlg.close();
  };
  previewDlg = {
    draw(p) {
      if (!p || p.job !== job) return;
      const sig = JSON.stringify([p.done, p.running, p.error, p.items.length]);
      if (sig === last) return;
      last = sig;
      status.textContent = p.error ? 'Something went wrong: ' + p.error : p.running ? `Building ${Math.min(p.done + 1, p.total)} of ${p.total}… (each one takes a few seconds)` : `${p.items.length} to compare.`;
      clear(gridEl);
      p.items.forEach((it, i) => {
        const img = h('img', { src: `api/preview/${p.job}-${i}.png`, alt: it.label });
        const face = it.face ? h('img', { class: 'face', src: `api/preview/${p.job}-${i}-face.png`, alt: 'face' }) : null;
        const sh = it.total / 1728, now = !Object.keys(it.patch).length || (it.patch.size && it.patch.size === studio.S.size);
        const zoomBtn = h('span', { class: 'pzoombtn', role: 'button', tip: 'See it full screen', onclick: e => { e.stopPropagation(); zoom(it, i, p); } }, icon('search'));
        gridEl.append(h('button', { type: 'button', class: 'ptile' + (now ? ' now' : ''), tip: now ? 'What you have now' : 'Use this',
          onclick: () => use(it) },
          h('div', { class: 'pimg' }, face, img, zoomBtn),
          h('b', null, it.label),
          h('small', { class: 'muted' }, `${fmt(it.total)} blocks · ${sh >= 1 ? sh.toFixed(1) + ' shulkers' : Math.ceil(it.total / 64) + ' stacks'} · ${it.types} kinds`),
          it.short ? h('small', { class: 'badge warn' }, `${fmt(it.short)} more than your stash has`) : null,
          kind === 'sizes' ? h('small', { class: 'faint' }, `${it.dims[0]} × ${it.dims[1]} × ${it.dims[2]}`) : null));
      });
      for (let i = p.items.length; i < p.total && p.running; i++) gridEl.append(h('div', { class: 'ptile wait' }, h('div', { class: 'pimg' }, h('span', { class: 'spinner' })), h('b', { class: 'faint' }, '…')));
    },
  };
  previewDlg.draw(studio.state.previews);
}

// ---- Blocks -----------------------------------------------------------------------------------
function readPalette(S) {   // settings → the editor's working copy
  const p = S.palette || {};
  sel = new Set(p.blocks || []); bias = { ...(p.bias || {}) };
  if (inspected && !studio.blocks.has(inspected)) inspected = null;
  drawPalette();
}
function pushPalette() {
  const clean = Object.fromEntries(Object.entries(bias).filter(([, v]) => Math.abs(v) > 1e-9));
  bias = clean;
  studio.change({ palette: { name: studio.S.palette.name, blocks: [...sel], bias: clean } });
  drawPalette(); studio.drawMaterials();
}
function setBias(id, value) { if (Math.abs(value) < 1e-9) delete bias[id]; else bias[id] = clamp(Math.round(value * 1000) / 1000, -BIAS_MAX, BIAS_MAX); inspected = id; pushPalette(); }
const nudgeBias = (id, dir) => setBias(id, (bias[id] || 0) - dir * BIAS_STEP);   // negative bias = used more
function removeBlock(id) {
  if (sel.size <= 1) return toast('The palette needs at least one block', { kind: 'err' });
  sel.delete(id); pushPalette();
  toast(`${niceName(id)} is out of the palette`, { action: { label: 'Undo', run: () => studio.undo() } });
}
function drawPalette() {
  if (!grid) return;
  grid.draw();
  const S = studio.S, total = studio.blocks.list.length, entry = (studio.cat.palettes || []).find(p => p.name === S.palette.name);
  if (![...palSel.options].some(o => o.value === S.palette.name)) palSel.append(h('option', { value: S.palette.name }, S.palette.name));
  palSel.value = S.palette.name;
  put(palSum, `${sel.size} of ${total} blocks allowed`, entry && entry.stock ? h('span', { class: 'badge accent', style: { marginLeft: '8px' }, tip: 'This palette knows how many of each block you own. A build never uses more than that.' }, 'stock limits on') : null);
  drawDetail();
}
function drawDetail() {
  if (!detail) return;
  const id = hovered || inspected;
  clear(detail);
  if (!id) { detail.append(h('span', { class: 'muted' }, 'Click a block to allow or leave it out. Right-click to pick one without changing it.')); return; }
  const on = sel.has(id), row = (studio.state.report || []).find(r => r.id === id), b = bias[id] || 0;
  const facts = [on ? 'allowed' : 'left out', row ? `${fmtInt(row.count)} used` : on ? 'not used in this build' : null, row && row.owned != null ? `you own ${fmtInt(row.owned)}` : null].filter(Boolean).join(' · ');
  const head = h('div', { class: 'row' }, studio.blocks.swatch(id), h('div', { class: 'grow', style: { minWidth: 0 } }, h('b', { class: 'ellip', style: { display: 'block' } }, niceName(id)), h('small', { class: 'faint ellip', style: { display: 'block' } }, `${shortName(id)} · ${facts}`)));
  detail.append(head);
  if (hovered && hovered !== inspected) return;
  const range = h('input', { type: 'range', min: -BIAS_MAX, max: BIAS_MAX, step: 0.005, value: -b, disabled: !on, class: 'grow' });
  range.style.setProperty('--fill', (100 * (-b + BIAS_MAX) / (2 * BIAS_MAX)).toFixed(1) + '%');
  range.addEventListener('input', () => { range.style.setProperty('--fill', (100 * (+range.value + BIAS_MAX) / (2 * BIAS_MAX)).toFixed(1) + '%'); });
  range.addEventListener('change', () => setBias(id, -(+range.value)));
  detail.append(h('div', { class: 'row', style: { marginTop: '6px' } },
    h('span', { class: 'muted', tip: 'Nudges the matcher toward or away from this block (per-block bias). Small moves go a long way.' }, 'Use it less'), range, h('span', { class: 'muted' }, 'more'),
    h('button', { class: 'reset' + (b ? ' on' : ''), tip: 'Clear the preference', onclick: () => setBias(id, 0) }, icon('reset'))));
}
function buildBlocks(pane, s) {
  const f = s.form;
  palSel = h('select', { class: 'grow', onchange: loadPalette });
  fillPalettes();
  palSum = h('div', { class: 'note' });
  detail = h('div', { class: 'callout', style: { display: 'block', minHeight: '58px' } });
  grid = blockGrid({ blocks: s.blocks, mode: 'toggle', isOn: n => sel.has(n), isSelected: n => n === inspected,
    onClick: n => { if (sel.has(n)) { if (sel.size <= 1) return toast('The palette needs at least one block', { kind: 'err' }); sel.delete(n); } else sel.add(n); inspected = n; pushPalette(); },
    onContext: n => { inspected = n; drawPalette(); },
    onHover: n => { hovered = n; drawDetail(); },
    marks: n => { const st = Math.round(-(bias[n] || 0) / BIAS_STEP); return st ? { text: (st > 0 ? '+' : '') + st, cls: st > 0 ? 'more' : '' } : null; } });
  grid.grid.style.height = '264px';
  const show = h('div', { class: 'seg' });
  const showBtns = [['all', 'All'], ['on', 'Allowed'], ['off', 'Left out']].map(([v, l]) => { const b = h('button', { type: 'button', onclick: () => { grid.setShow(v); showBtns.forEach(x => x.classList.toggle('on', x === b)); } }, l); show.append(b); return b; });
  showBtns[0].classList.add('on');
  const bulk = fn => () => { for (const n of grid.visible()) fn(n); if (!sel.size) sel.add(grid.visible()[0] || s.blocks.list[0].name); pushPalette(); };
  pane.append(
    h('section', { class: 'group' },
      h('div', { class: 'gh' }, h('h3', null, 'Palette'), helpDot('The blocks a build may use. Pick a ready-made palette, then switch single blocks on or off below.')),
      h('div', { class: 'row' }, palSel, button('', { cls: 'icon', ic: 'more', tip: 'Save, paste or copy this palette', onclick: e => paletteMenu(e.currentTarget) })),
      palSum,
      h('div', { class: 'row', style: { marginTop: '8px' } }, grid.search, grid.orderBtn),
      grid.chips,
      h('div', { class: 'row', style: { marginBottom: '6px' } }, show, h('span', { class: 'grow' }),
        button('', { cls: 'icon sm', ic: 'more', tip: 'Allow, leave out or invert every block showing below', onclick: e => menu(e.currentTarget, [
          { heading: 'The blocks showing below' },
          { label: 'Allow them all', ic: 'check', run: bulk(n => sel.add(n)) },
          { label: 'Leave them all out', ic: 'x', run: bulk(n => sel.delete(n)) },
          { label: 'Invert them', ic: 'reset', run: bulk(n => (sel.has(n) ? sel.delete(n) : sel.add(n))) }]) })),
      grid.grid, detail),
    f.group('Matching', () => [
      f.select({ key: 'match', label: 'Match blocks by', options: [['auto', 'Auto'], ['colour', 'Colour'], ['brightness', 'Brightness (two-block look)']],
        help: 'Colour picks the closest-coloured block. Brightness ranks your blocks from dark to light and gives the darker parts of the model the darker block, so two blocks that look alike (obsidian and crying obsidian) still split the model into shadow and light. Auto uses brightness when the palette has 2 or 3 blocks.' }),
      f.slider({ key: 'balance', label: 'Dark ↔ light', min: -1, max: 1, step: 0.05, enabled: x => x.match !== 'colour',
        help: 'Brightness matching only. 0 splits the model evenly; lower uses more of the darker block, higher more of the lighter one.' }),
      f.slider({ key: 'smoothness', label: 'Calm textures', min: 0, max: 2, step: 0.01,
        help: 'Higher prefers even-looking blocks (concrete, wool) over busy ones (ores, gravel), giving up a little colour accuracy (smoothness). 0 = closest colour, whatever the texture.' }),
      f.select({ key: 'fallable', label: 'Sand, gravel…', help: 'Blocks that fall: sand, gravel, concrete powder, anvils. A block that would land on air is never left hanging unless you choose “Use them anyway”.',
        options: [['replace_falling', 'Swap the ones that would fall'], ['replace_fallable', 'Never use them'], ['do_nothing', 'Use them anyway']] }),
      f.number({ key: 'min_blocks', label: 'Fewest of a kind', min: 0, max: 100000, step: 1, unit: 'blocks',
        help: 'Block types the build would use fewer times than this are swapped for the nearest block that stays, so there are fewer kinds to carry. 0 = off.' }),
    ], { auto: autoFor('matching') }),
    f.group('Advanced', () => [
      f.toggle({ key: 'contextual', label: 'Match the faces you can see', help: 'Compares each block’s visible faces rather than its overall colour (contextual averaging). Matters for blocks whose top and sides differ, like logs.' }),
      f.seg({ key: 'colour_space', label: 'Colour distance', options: [['rgb', 'RGB'], ['lab', 'LAB']], help: 'How “closest colour” is measured. LAB follows the eye more closely and often picks fewer block types.' }),
      f.toggle({ key: 'lighting', label: 'Light up dark places', help: 'Swaps blocks that would sit in darkness for the closest glowing block (glowstone, sea lantern, froglights…).' }),
      f.number({ key: 'light_threshold', label: 'Darker than', min: 0, max: 14, step: 1, unit: 'light', visible: x => !!x.lighting, help: 'Blocks lit below this level get swapped (1 = only total darkness).' }),
    ], { id: 'blocks-adv', collapsed: true, auto: autoFor('blocks_advanced') }));
}
function fillPalettes() {
  const yours = studio.cat.palettes.filter(p => p.yours), built = studio.cat.palettes.filter(p => !p.yours);
  clear(palSel);
  const group = (label, list) => { if (!list.length) return; const g = h('optgroup', { label }); for (const p of list) g.append(h('option', { value: p.name }, p.name + (p.stock ? '  (your stock)' : ''))); palSel.append(g); };
  group('Your palettes', yours); group('Built in', built);
}
async function loadPalette() {
  try {
    const p = await api('api/palette/load?name=' + encodeURIComponent(palSel.value));
    sel = new Set(p.blocks); bias = { ...(p.bias || {}) }; inspected = null;
    studio.change({ palette: { name: p.name, blocks: p.blocks, bias } });
    drawPalette(); studio.drawMaterials();
  } catch (e) { fail(e); drawPalette(); }
}
function paletteMenu(anchor) {
  menu(anchor, [
    { label: 'Save this palette as…', ic: 'save', run: savePalette },
    { label: 'Paste a list of blocks…', ic: 'paste', run: pasteBlocks },
    { label: 'Copy the allowed blocks', ic: 'copy', run: () => copyText([...sel].map(shortName).join('\n'), `${sel.size} block names copied`) },
  ]);
}
async function savePalette() {
  const cur = studio.cat.palettes.find(p => p.name === studio.S.palette.name);
  const name = await askText({ title: 'Save palette', label: 'Name for this set of blocks and preferences', value: cur && cur.yours ? cur.name : '', ok: 'Save',
    note: 'Saved palettes show under “Your palettes” and work on the command line as --palette NAME.' });
  if (!name) return;
  try {
    const r = await api('api/palette/save', { name, blocks: [...sel], bias });
    studio.cat = await api('api/catalogue'); fillPalettes();
    studio.change({ palette: { name: r.name, blocks: [...sel], bias } }, { undoable: false });
    drawPalette(); toast(`Palette “${r.name}” saved`, { kind: 'ok' });
  } catch (e) { fail(e); }
}
function pasteBlocks() {
  const box = h('textarea', { rows: 8, placeholder: 'stone\noak_planks, white_wool\nminecraft:obsidian', spellcheck: 'false' });
  const use = replace => () => {
    const names = box.value.split(/[\s,]+/).filter(Boolean).map(fullName), known = names.filter(n => studio.blocks.has(n));
    if (!known.length) { toast('None of those are blocks this atlas knows', { kind: 'err' }); return true; }
    if (replace) sel = new Set(known); else for (const n of known) sel.add(n);
    pushPalette();
    toast(`${known.length} block${known.length === 1 ? '' : 's'} ${replace ? 'set as the palette' : 'added'}` + (names.length > known.length ? `; ${names.length - known.length} not recognised` : ''), { kind: 'ok' });
  };
  modal({ title: 'Paste a list of blocks', body: [h('p', { class: 'note' }, 'Block names separated by spaces, commas or new lines. “minecraft:” is optional.'), box],
    actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Add to palette', run: use(false) }, { label: 'Use only these', kind: 'primary', run: use(true) }] });
}

// ---- things that follow the server's state ----------------------------------------------------
function drawToneNote(tone) {
  if (tone != null) lastTone = tone;
  if (!toneNote || !studio.S) return;
  const S = studio.S, noisy = lastTone && S.dither_mode !== 'off' && +S.dither_magnitude > 12;
  toneNote.hidden = !noisy;
  if (noisy) put(toneNote, 'Blocks are matched by brightness here: strong dithering turns skin into speckle. 0–10 keeps it clean. ',
    button('Use 8', { cls: 'sm', onclick: () => { studio.change({ dither_magnitude: 8 }); studio.form.sync(); drawToneNote(); } }));
}
function onState(st) {
  drawToneNote(!!st.tone);
  if (!installedPicker && studio.view && studio.view.renderer) { installedPicker = true; installPicker(); }
  if (autoNote) { const t = studio.S && +studio.S.auto_tone > 0 && st.notes && st.notes.auto_tone; autoNote.hidden = !t; autoNote.textContent = t || ''; }
  drawLight();
  drawCut(st);
  if (pose) pose.onSettings(studio.S);   // a new model, or the server caught up
  if (dimsNote) dimsNote.textContent = st.dims ? `Comes out ${st.dims[0]} wide × ${st.dims[1]} tall × ${st.dims[2]} long` : '';
  if (sizesBtn) sizesBtn.disabled = !!(studio.S && studio.S.unlink) || !st.model_path;
  if (previewDlg) previewDlg.draw(st.previews);
  if (detail && !hovered) drawDetail();
}
