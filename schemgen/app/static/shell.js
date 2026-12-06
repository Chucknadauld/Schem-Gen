// What the model studio and the art studio have in common: the top bar, the 3D view and its
// toolbars, talking to the server (settings out, state in), undo/redo, save, export and the
// materials list. Each page adds its own tabs of controls on top (studio.js, art.js).
import { Viewport } from './view3d.js';
import { createBrush } from './brush.js';
import { h, clear, put, clone, same, clamp, fmtInt, store, icon, button, api, toast, fail, modal, askText, menu, shortcuts, MOD,
  History, Form, tabs, panelResizer, Blocks, niceName, pageDrop, copyText, FORMATS } from './ui.js';

const BUSY_WORDS = { voxelising: 'Rebuilding the shape', matching: 'Matching blocks', 'loading model': 'Loading the model',
  building: 'Building the design', starting: 'Starting' };
const SHULKER = 1728, STACK = 64;
// warnings come from the pipeline with a short tag in front; say what the tag means
export const plainWarning = w => String(w)
  .replace(/^stock:\s*moved/, 'Your stock: swapped').replace(/^stock:\s*/, 'Your stock: ')
  .replace(/^gravity:\s*/, 'Falling blocks: ').replace(/^install:\s*/, 'Copy to Minecraft: ').replace(/type\(s\)/g, 'block types').replace(/block\(s\)/g, 'blocks');
export const countWords = n => {
  const s = Math.floor(n / SHULKER), st = Math.floor((n % SHULKER) / STACK), b = n % STACK, parts = [];
  if (s) parts.push(`${fmtInt(s)} shulker box${s === 1 ? '' : 'es'}`);
  if (st) parts.push(`${st} stack${st === 1 ? '' : 's'}`);
  if (b || !parts.length) parts.push(`${b} block${b === 1 ? '' : 's'}`);
  return parts.join(' + ');
};

/**
 * createStudio({kind, tabs, snaps, firstView, ...}) builds the page and returns the `studio`
 * object the tab builders use: studio.S (settings), studio.form, studio.change(patch), studio.blocks…
 */
export async function createStudio(opts) {
  const studio = { kind: opts.kind, S: null, D: null, state: {}, cat: null, blocks: null, form: null, view: null, hooks: opts };
  if (opts.init) opts.init(studio);   // pages keep a reference before any hook runs
  window.schemgen = studio;           // handy in the browser console
  let version = -1, queue = {}, sendTimer = 0, inflight = 0, lastEditAt = 0, pollTimer = 0, offline = false, savedSnap = null;
  let nameTouched = false;
  let commitTimer = 0, builtTabs = null, firstBlocks = true, layerAtTop = true, ready = false;

  // ---- top bar ----------------------------------------------------------------------------------
  const docname = h('input', { class: 'docname', type: 'text', spellcheck: 'false', tip: 'Project name: used when you save and export. Change it and save to keep a second version.' });
  const docsub = h('span', { class: 'docsub ellip' });
  const stats = h('span', { class: 'stats tnum', tip: 'Width (X) × height (Y) × length (Z), then how many blocks and how many different blocks' });
  const statusText = h('span', { class: 'ellip' }, 'Starting…');
  const status = h('span', { class: 'status busy' }, h('span', { class: 'dot' }), statusText);
  const undoBtn = button('', { kind: 'ghost', cls: 'icon', ic: 'undo', tip: `Undo (${MOD}Z)`, onclick: () => undo() });
  const redoBtn = button('', { kind: 'ghost', cls: 'icon', ic: 'redo', tip: `Redo (Shift+${MOD}Z)`, onclick: () => redo() });
  const saveBtn = button('Save', { ic: 'save', tip: `Save this project so it is on the home screen next time (${MOD}S)`, onclick: () => save() });
  const exportBtn = button('Export', { kind: 'primary', ic: 'export', tip: `Write the schematic, previews and materials list (${MOD}E)`, onclick: () => exportDialog() });
  const moreBtn = button('', { kind: 'ghost', cls: 'icon', ic: 'more', tip: 'More', onclick: () => moreMenu() });
  document.body.append(h('header', { class: 'topbar' },
    h('a', { class: 'brand', href: '/', tip: 'Home: your projects and open studios. This studio stays open.' }, h('span', { class: 'logo' }), 'Schem Gen'),
    h('span', { class: 'sep' }), docname, docsub, h('span', { class: 'grow' }), stats, status, h('span', { class: 'sep' }),
    undoBtn, redoBtn, saveBtn, exportBtn, moreBtn));

  // ---- stage: 3D view + side panel --------------------------------------------------------------
  const viewEl = h('div', { class: 'viewport' });
  const progress = h('div', { class: 'progressline' });
  const vpmsg = h('div', { class: 'vpmsg' });
  const snapBar = h('div', { class: 'glass vgroup' });
  const toolBar = h('div', { class: 'vp br' });
  const beforeBadge = h('div', { class: 'glass', hidden: true, style: { position: 'absolute', top: '12px', left: '50%', transform: 'translateX(-50%)',
    padding: '6px 14px', borderRadius: '999px', fontWeight: '600', pointerEvents: 'none', zIndex: 5 } }, 'Before your last change');
  viewEl.append(progress, vpmsg, h('div', { class: 'vp bl' }, snapBar), toolBar, beforeBadge);
  const resizer = h('div', { class: 'resizer', tip: 'Drag to resize the panel (double-click to reset)' });
  const nav = h('nav', { class: 'tabs', role: 'tablist' });
  const panel = h('aside', { class: 'panel' }, nav);
  const veil = h('div', { class: 'dropveil' }, opts.dropLabel || 'Drop to open');
  document.body.append(h('main', { class: 'stage' }, viewEl, resizer, panel), veil);

  const view = studio.view = new Viewport(viewEl, { sheet: 'api/sheet.png', prefs: store.get('view', {}) });
  const savePrefs = () => store.set('view', view.prefs);
  panelResizer(resizer, () => view.resize());

  for (const [id, label, tip] of opts.snaps) snapBar.append(h('button', { type: 'button', tip, onclick: () => view.snap(typeof id === 'function' ? id() : id) }, label));
  snapBar.append(h('button', { type: 'button', tip: 'Fit the whole build in view (F)', onclick: () => view.fit() }, icon('fit')));

  const layer = h('input', { type: 'range', min: 1, max: 1, step: 1, value: 1 });
  const layerVal = h('span', { class: 'val' }, 'all');
  const setLayer = y => {
    const top = (view.blockDims || view.dims)[1] || 1; y = clamp(Math.round(y), 1, top);
    layer.max = top; layer.value = y; layerAtTop = y >= top;
    layer.style.setProperty('--fill', (100 * (y - 1) / Math.max(1, top - 1)).toFixed(1) + '%');
    layerVal.textContent = layerAtTop ? 'all' : `${y} / ${top}`; view.setLayer(layerAtTop ? null : y);
  };
  layer.addEventListener('input', () => setLayer(+layer.value));
  const gridBtn = h('button', { type: 'button', tip: 'Ground grid at the bottom layer (G). View only, never exported.', onclick: () => { view.setGrid(!view.prefs.grid); drawToggles(); savePrefs(); } }, icon('grid'), 'Grid');
  const cellSel = h('select', { tip: 'Bold grid line every N blocks (16 = one chunk)', onchange: () => { view.setCell(+cellSel.value); savePrefs(); } },
    [1, 8, 16, 32, 64, 128].map(n => h('option', { value: n }, `${n}×${n}`)));
  const texBtn = h('button', { type: 'button', tip: 'Real Minecraft textures (T). Off shows flat average colours: handy for judging the colour match, not what you will get.',
    onclick: () => { view.setTextured(!view.prefs.textured); drawToggles(); savePrefs(); } }, icon('cube'), 'Textures');
  const drawToggles = () => { gridBtn.classList.toggle('on', !!view.prefs.grid); texBtn.classList.toggle('on', !!view.prefs.textured); cellSel.value = String(view.prefs.cell); cellSel.hidden = !view.prefs.grid; };
  const extras = h('div', { class: 'glass vgroup' }); extras.hidden = true;
  toolBar.append(extras,
    h('div', { class: 'glass vgroup', tip: 'Cut the build open: show only the layers up to this height ([ and ])' }, h('span', { class: 'lab' }, 'Layers'), layer, layerVal),
    h('div', { class: 'glass vgroup' }, gridBtn, cellSel, texBtn));
  drawToggles();
  studio.viewExtras = extras;

  // ---- server: settings out ---------------------------------------------------------------------
  const history = new History(() => { undoBtn.disabled = !history.canUndo; redoBtn.disabled = !history.canRedo; });
  const unsent = () => Object.keys(queue).length > 0 || inflight > 0;
  async function flush() {
    clearTimeout(sendTimer);
    if (!Object.keys(queue).length) return;
    const body = queue; queue = {}; inflight++;
    try { await api('api/settings', body); } catch (e) { fail(e); } finally { inflight--; }
    pollSoon(60);
  }
  /** A local edit: update the settings, tell the server, remember it for undo. */
  studio.change = (patch, { live = false, undoable = true } = {}) => {
    if (opts.beforeChange) patch = opts.beforeChange(patch, studio) || patch;
    markBefore();
    studio.S = { ...studio.S, ...clone(patch) };
    lastEditAt = performance.now();
    Object.assign(queue, clone(patch));
    clearTimeout(sendTimer); sendTimer = setTimeout(flush, live ? 110 : 20);
    if (undoable) { clearTimeout(commitTimer); commitTimer = setTimeout(() => history.push(studio.S), live ? 500 : 250); }
    drawDirty();
    if (brush) brush.onSettings();
    opts.onChange && opts.onChange(patch, studio);
  };
  function applyAll(snapshot) {   // undo / redo / reset everything: replace every setting
    clearTimeout(commitTimer); markBefore();
    studio.S = snapshot; lastEditAt = performance.now(); queue = clone(snapshot);
    clearTimeout(sendTimer); sendTimer = setTimeout(flush, 20);
    studio.form.sync(); opts.onAdopt && opts.onAdopt(studio.S, studio); drawDirty();
  }
  function undo() { clearTimeout(commitTimer); history.push(studio.S); const s = history.undo(); if (s) applyAll(s); }
  function redo() { const s = history.redo(); if (s) applyAll(s); }
  studio.resetAll = () => { if (!studio.D) return; history.push(studio.S); applyAll(clone(studio.D)); history.push(studio.S); toast('Everything is back to how this studio started', { action: { label: 'Undo', run: undo } }); };
  const drawDirty = () => { const dirty = savedSnap !== JSON.stringify(studio.S); saveBtn.classList.toggle('on', dirty && !!studio.state.project);
    saveBtn.dataset.tip = (dirty ? 'Unsaved changes. ' : '') + `Save this project so it is on the home screen next time (${MOD}S)`; };

  // ---- server: state in -------------------------------------------------------------------------
  const pollSoon = ms => { clearTimeout(pollTimer); pollTimer = setTimeout(poll, ms); };
  async function poll() {
    const started = performance.now();
    let st;
    try { st = await api('api/state?v=' + version); }
    catch (e) {
      if (e.status === 404) { location.href = '/?closed=1'; return; }
      offline = true; drawStatus(); pollSoon(2000); return;
    }
    offline = false;
    const fresh = st.version !== version;
    studio.state = { ...studio.state, ...st };
    if (fresh) {
      version = st.version;
      if (st.defaults) studio.D = st.defaults;
      // the server's settings win only when it has seen every local edit and is not mid-change
      if (st.settings && (studio.S == null || (!st.busy && !unsent() && started >= lastEditAt))) adopt(st.settings);
    }
    drawStatus();
    if (ready && opts.onState) opts.onState(studio.state, fresh, studio);
    if (fresh) { drawMaterials(); await loadBlocks(); }
    pollSoon(st.busy || unsent() ? 180 : 900);
  }
  function adopt(settings) {
    const first = studio.S == null;
    if (!first && same(studio.S, settings)) return;
    studio.S = clone(settings);
    if (first || !history.items.length) history.reset(studio.S); else { history.items[history.at] = JSON.stringify(studio.S); }
    if (first || lastEditAt === 0) savedSnap = JSON.stringify(studio.S);   // nothing edited here yet: this is the saved look
    if (studio.form) { studio.form.sync(); opts.onAdopt && opts.onAdopt(studio.S, studio); }
    if (brush) brush.onSettings();
    drawDirty();
  }
  async function loadBlocks() {
    let d;
    try { d = await api(opts.blocksUrl ? opts.blocksUrl(studio) : 'api/blocks'); } catch (e) { return fail(e); }
    const key = (opts.viewKey ? opts.viewKey(studio) : '') + '|' + (studio.state.model_path || '');
    const refit = firstBlocks || key !== studio._viewKey; studio._viewKey = key;
    curBlocks = d;
    if (brush) brush.onBlocks(d);
    if (showingBefore) return;   // B is held: the new build shows when it is let go
    view.setBlocks(d, { refit, view: typeof opts.firstView === 'function' ? opts.firstView(studio) : (opts.firstView || 'iso') });
    if (d.count) firstBlocks = false;
    setLayer(layerAtTop ? d.dims[1] : +layer.value);
  }
  studio.reloadBlocks = loadBlocks;

  // ---- before / after: hold B (or the Before button) to see the build as it was before the last change
  let curBlocks = null, beforeBlocks = null, showingBefore = false, brush = null;
  function markBefore() {   // the first edit after a pause starts a new change: remember the build it started from
    if (curBlocks && performance.now() - lastEditAt > 1500) beforeBlocks = curBlocks;
  }
  function showBefore(on) {
    if (on === showingBefore) return;
    if (on && (!beforeBlocks || beforeBlocks === curBlocks)) { toast('Nothing to compare yet: change something, then hold B.'); return; }
    showingBefore = studio.showingBefore = on; beforeBadge.hidden = !on; beforeBtn.classList.toggle('on', on);
    const d = on ? beforeBlocks : curBlocks;
    if (d) { view.setBlocks(d, { refit: false }); setLayer(layerAtTop ? d.dims[1] : +layer.value); }
  }
  studio.showBefore = showBefore;
  const beforeBtn = h('button', { type: 'button', tip: 'Hold to see the build before your last change (or hold B)' }, icon('eye'), 'Before');
  beforeBtn.addEventListener('pointerdown', e => { beforeBtn.setPointerCapture(e.pointerId); showBefore(true); });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) beforeBtn.addEventListener(ev, () => showBefore(false));
  snapBar.append(beforeBtn);
  const typingIn = e => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox';
  addEventListener('keydown', e => { if ((e.key === 'b' || e.key === 'B') && !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey && !typingIn(e)) showBefore(true); });
  addEventListener('keyup', e => { if (e.key === 'b' || e.key === 'B') showBefore(false); });
  addEventListener('blur', () => showBefore(false));
  studio.flush = flush;   // send queued edits now (before asking the server something that depends on them)

  let toldError = null;
  function drawStatus() {
    if (studio.state.error !== toldError) { toldError = studio.state.error; if (toldError && studio.state.dims) toast(toldError, { kind: 'err' }); }   // a failed change: say why, once
    const st = studio.state, err = offline ? 'Not connected. Is Schem Gen still running? Start it again, then reload this page.' : (st.error || view.error);
    const busy = !err && st.busy;
    status.className = 'status' + (err ? ' err' : busy ? ' busy' : '');
    statusText.textContent = err ? err : busy ? (BUSY_WORDS[st.message] || 'Working') + '…' : 'Ready';
    const t = st.timings || {};
    status.dataset.tip = err ? err : busy ? 'The view updates as soon as this is done.' : Object.entries(t).map(([k, v]) => `${k} ${(+v).toFixed(2)}s`).join(' · ') || 'Up to date';
    progress.classList.toggle('on', !!busy);
    stats.replaceChildren(...(st.dims ? [h('b', null, st.dims.join(' × ')), ` · ${fmtInt(st.total)} blocks · ${st.types} type${st.types === 1 ? '' : 's'}`] : []));
    const title = opts.title ? opts.title(st) : (st.project || 'Schem Gen');
    document.title = `${title} · Schem Gen`;
    const nameKey = (st.project || '') + '|' + (opts.nameKey ? opts.nameKey(st) : '');
    if (studio._nameFor !== nameKey) { studio._nameFor = nameKey; nameTouched = false; }   // new project or model: suggest its name
    if (!nameTouched && document.activeElement !== docname) docname.value = st.project || (opts.defaultName ? opts.defaultName(st) : '');
    docsub.textContent = opts.subtitle ? opts.subtitle(st) : '';
    const msg = opts.viewMessage ? opts.viewMessage(st, studio) : null;
    vpmsg.classList.toggle('on', !!msg); if (msg !== vpmsg._last) { vpmsg._last = msg; clear(vpmsg); if (msg) vpmsg.append(h('div', { class: 'glass' }, msg)); }
    exportBtn.disabled = !st.dims; saveBtn.disabled = !st.dims;
  }

  // ---- materials (the "what to gather" list) ----------------------------------------------------
  const mat = { query: '', pane: null, list: null, sum: null, notes: null };
  function buildMaterials(pane) {
    pane.classList.add('flexcol');
    mat.sum = h('div', { class: 'matsum' }); mat.notes = h('div'); mat.list = h('div', { class: 'mats' });
    const search = h('input', { type: 'search', class: 'grow', placeholder: 'Find a block…', oninput: () => { mat.query = search.value.trim().toLowerCase(); drawMaterials(); } });
    pane.append(mat.sum, mat.notes, h('div', { class: 'row', style: { margin: '2px 0 8px' } }, search,
      button('Copy list', { ic: 'copy', cls: 'sm', tip: 'Copy the whole list as text', onclick: () => copyText(materialsText(), 'Materials list copied') })), mat.list);
    mat.pane = pane; drawMaterials();
  }
  const materialsText = () => {
    const st = studio.state, rows = st.report || [];
    return [`${docname.value || 'build'}: ${(st.dims || []).join(' x ')}, ${fmtInt(st.total || 0)} blocks`, '',
      ...rows.map(r => `${r.name.padEnd(30)} ${r.text.padEnd(34)} = ${fmtInt(r.count)}`)].join('\n');
  };
  function drawMaterials() {
    if (!mat.pane) return;
    const st = studio.state, rows = st.report || [];
    builtTabs && builtTabs.badge('materials', (st.warnings || []).length ? h('span', { class: 'dotwarn', tip: 'There are notes about this build' }) : h('span', { class: 'count' }, rows.length ? String(rows.length) : ''));
    clear(mat.sum).append(h('span', { class: 'big' }, fmtInt(st.total || 0)), h('span', { class: 'muted' }, `blocks · ${rows.length} type${rows.length === 1 ? '' : 's'}`),
      h('span', { class: 'faint', style: { flexBasis: '100%' } }, st.total ? countWords(st.total) : ''));
    clear(mat.notes);
    for (const w of st.warnings || []) mat.notes.append(h('div', { class: 'callout warn' }, icon('warn'), h('span', null, plainWarning(w))));
    clear(mat.list);
    const max = rows.length ? rows[0].count : 1;
    let shown = 0;
    for (const r of rows) {
      if (mat.query && !r.name.includes(mat.query.replace(/ /g, '_')) && !niceName(r.id).toLowerCase().includes(mat.query)) continue;
      shown++;
      const tight = r.owned != null && r.count >= r.owned;
      const row = h('div', { class: 'mat' }, studio.blocks.swatch(r.id, 24, 's24'),
        h('div', { class: 'nm' }, h('b', { tip: r.id }, niceName(r.id), opts.materialBadge ? opts.materialBadge(r, studio) : null), h('small', null, r.text)),
        h('div', { class: 'ct' }, h('b', null, fmtInt(r.count)), r.owned != null ? h('small', null, `of ${fmtInt(r.owned)}`) : null),
        opts.materialActions ? h('div', { class: 'acts' }, opts.materialActions(r, studio)) : null,
        h('div', { class: 'bar' + (tight ? ' tight' : ''), tip: r.owned != null ? `Uses ${fmtInt(r.count)} of the ${fmtInt(r.owned)} you own` : null },
          h('i', { style: { width: (r.owned != null ? clamp(100 * r.count / Math.max(1, r.owned), 1, 100) : clamp(100 * r.count / max, 1, 100)) + '%' } })));
      if (opts.materialClass) row.className += ' ' + (opts.materialClass(r, studio) || '');
      mat.list.append(row);
    }
    if (!shown) mat.list.append(h('p', { class: 'note', style: { padding: '14px 8px' } }, rows.length ? 'No block matches that search.' : 'Nothing built yet.'));
  }
  studio.drawMaterials = drawMaterials;
  studio.drawStatus = drawStatus;
  studio.undo = () => undo();

  // ---- save and export --------------------------------------------------------------------------
  async function save(as) {
    let name = (as || docname.value).trim();
    if (!name) { name = await askText({ title: 'Save project', label: 'Give this project a name. It will be on the home screen from now on.', ok: 'Save' }); if (!name) return; }
    try {
      await flush();
      const r = await api('api/project/save', { name, thumb: view.snapshot() });
      studio.state.project = r.name; nameTouched = false;
      savedSnap = JSON.stringify(studio.S); drawDirty(); drawStatus();
      toast(`Saved “${r.name}”`, { kind: 'ok', ms: 2600 });
    } catch (e) { fail(e); }
  }
  studio.save = save;

  function exportDialog() {
    const st = studio.state;
    if (!st.dims) return;
    const picked = new Set(store.get('formats', ['litematic']));
    const name = h('input', { type: 'text', value: docname.value.trim() || 'build', style: { width: '100%' }, spellcheck: 'false' });
    const install = h('input', { type: 'checkbox', checked: store.get('install', !!st.install_default) });
    const subs = st.install_subdirs || [], listId = 'sg-subdirs';
    const sub = h('input', { type: 'text', value: store.get('installSub', ''), list: listId, spellcheck: 'false', placeholder: 'the schematics folder itself',
      style: { flex: '1 1 auto', minWidth: 0 }, tip: 'A folder inside your schematics folder, such as gooner. Pick one from the list or type a new name: it is made if it is not there yet.' });
    const subPick = h('select', { tip: 'Folders already in your schematics folder', onchange: () => { sub.value = subPick.value; subPick.value = ''; drawSub(); } },
      h('option', { value: '' }, subs.length ? 'Pick a folder…' : 'No folders yet'), h('option', { value: '' }, '(the schematics folder itself)'), subs.map(d => h('option', { value: d }, d)));
    const where = h('small', { class: 'faint ellip', style: { display: 'block', marginTop: '4px' } });
    const drawSub = () => {
      const v = sub.value.trim().replace(/^\/+|\/+$/g, ''), sep = st.install_dir.includes('\\') ? '\\' : '/';
      where.textContent = 'Goes to: ' + st.install_dir + (v ? sep + v.split('/').join(sep) : '') + (v && !subs.includes(v) ? '  (new folder)' : '');
      const off = !install.checked; sub.disabled = subPick.disabled = off;
    };
    sub.addEventListener('input', drawSub); install.addEventListener('change', drawSub);
    const list = h('div', { class: 'optlist two' });
    for (const [ext, label, about] of FORMATS) {
      const box = h('input', { type: 'checkbox', checked: picked.has(ext) });
      const row = h('label', { class: 'opt' + (picked.has(ext) ? ' on' : '') }, box, h('span', null, h('b', null, label), h('small', null, about)));
      box.addEventListener('change', () => { box.checked ? picked.add(ext) : picked.delete(ext); row.classList.toggle('on', box.checked); });
      list.append(row);
    }
    const dlg = modal({ title: 'Export', size: 'wide', body: [
      h('p', { class: 'note' }, 'Name'), name,
      h('p', { class: 'note', style: { marginTop: '12px' } }, 'What to write'), list,
      h('label', { class: 'switch', style: { margin: '14px 0 4px' } }, install, h('span', { class: 'track' }), h('span', null, 'Also copy the schematic into Minecraft')),
      h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'muted', style: { flex: 'none' } }, 'Folder'), sub, subPick),
      h('datalist', { id: listId }, subs.map(d => h('option', { value: d }))), where,
      h('p', { class: 'note' }, 'Every export also writes preview pictures, a 3D viewer page, the materials list and a project file, into ', h('code', null, 'out/NAME/'), ', and saves the project.'),
    ], actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Export', kind: 'primary', ic: 'export', run: go }] });
    drawSub();
    async function go(ctx) {
      const formats = FORMATS.map(f => f[0]).filter(f => picked.has(f));
      if (!formats.length) { toast('Pick at least one thing to write', { kind: 'err' }); return true; }
      const nm = name.value.trim(); if (!nm) { name.focus(); return true; }
      store.set('formats', formats); store.set('install', install.checked); store.set('installSub', sub.value.trim());
      clear(ctx.body).append(h('div', { class: 'row', style: { padding: '26px 4px' } }, h('span', { class: 'spinner' }),
        h('span', null, 'Writing the schematic, previews and materials list. Big builds take a little while…')));
      ctx.setActions([]);
      let r;
      try { await flush(); r = await api('api/export', { name: nm, formats, install: install.checked, install_sub: sub.value.trim(), thumb: view.snapshot() }); }
      catch (e) { ctx.close(); fail(e); return true; }
      studio.state.project = r.saved; nameTouched = false;
      savedSnap = JSON.stringify(studio.S); drawDirty(); drawStatus();
      showExported(ctx, r);
      return true;
    }
    return dlg;
  }
  function showExported(ctx, r) {
    const act = (what, path) => api('api/' + what, { path }).catch(fail);
    const kb = n => (n > 1048576 ? (n / 1048576).toFixed(1) + ' MB' : Math.max(1, Math.round(n / 1024)) + ' KB');
    put(ctx.body,
      h('div', { class: 'callout', style: { borderColor: 'var(--accent)', color: 'var(--text)' } }, icon('check'), h('span', null, `Done: ${fmtInt(r.total)} blocks written to `, h('code', null, r.folder))),
      h('div', { class: 'optlist', style: { margin: '10px 0' } }, r.files.map(f => h('div', { class: 'row', style: { padding: '2px 2px' } }, icon('cube'), h('span', { class: 'grow ellip' }, f.name), h('span', { class: 'faint tnum' }, kb(f.size))))),
      r.installed.length ? h('div', { class: 'callout' }, icon('check'), h('span', null, 'Copied into Minecraft: ', r.installed.map(p => p.split(/[\\/]/).pop()).join(', '))) : null,
      r.install_warnings.map(w => h('div', { class: 'callout warn' }, icon('warn'), h('span', null, 'Not copied into Minecraft. ' + w.replace(/^install:\s*/, '').replace('add --force to replace it', 'set export.install_force: true in your settings to replace it')))),
      r.warnings.map(w => h('div', { class: 'callout warn' }, icon('warn'), h('span', null, w))),
      h('div', { class: 'row wrap', style: { margin: '12px 0 4px' } },
        button('Show in folder', { ic: 'folder', onclick: () => act('reveal', r.files[0] ? r.files[0].path : r.folder_abs) }),
        r.viewer && button('Open 3D viewer', { ic: 'open', onclick: () => act('launch', r.viewer) }),
        r.preview && button('Open preview picture', { ic: 'image', onclick: () => act('launch', r.preview) }),
        r.report && button('Open materials list', { ic: 'layers', onclick: () => act('launch', r.report) })),
      h('p', { class: 'note' }, 'To make this exact build again later from the command line:'),
      h('div', { class: 'pathbox' }, h('span', null, `schemgen ${studio.kind === 'art' ? 'art' : 'convert'} --config ${r.project}`),
        button('', { kind: 'ghost', cls: 'icon sm', ic: 'copy', tip: 'Copy', onclick: () => copyText(`schemgen ${studio.kind === 'art' ? 'art' : 'convert'} --config ${r.project}`) })));
    ctx.setActions([{ label: 'Done', kind: 'primary' }]);
  }

  function moreMenu() {
    menu(moreBtn, [
      ...(opts.menuItems ? opts.menuItems(studio) : []),
      { label: 'Save a copy as…', ic: 'dup', run: async () => { const n = await askText({ title: 'Save a copy', label: 'Name for the copy', value: (docname.value || 'build') + ' 2', ok: 'Save' }); if (n) save(n); } },
      { label: 'Open another studio', ic: 'open', hint: 'new tab', run: () => window.open('/', '_blank') },
      '-',
      { label: 'Reset everything', ic: 'reset', run: studio.resetAll, disabled: !studio.form || !studio.form.anyChanged() },
      { label: 'Show settings as YAML', ic: 'code', run: showYaml },
      { label: 'Keyboard shortcuts', ic: 'keyboard', hint: '?', run: showKeys },
      '-',
      { label: 'Close this studio', ic: 'x', danger: true, run: async () => { await api('api/close', {}).catch(() => {}); location.href = '/'; } },
    ]);
  }
  async function showYaml() {
    await flush();
    const text = await api('api/yaml').catch(e => String(e.message));
    modal({ title: 'Settings as a project file', size: 'wide', body: [h('p', { class: 'note' }, 'Save this as a .yaml file and run it with ', h('code', null, `schemgen ${studio.kind === 'art' ? 'art' : 'convert'} --config FILE`), '. Export writes it for you as project.yaml.'), h('pre', { class: 'code' }, text)],
      actions: [{ label: 'Copy', ic: 'copy', keep: true, run: () => { copyText(text); return true; } }, { label: 'Close', kind: 'primary' }] });
  }
  function showKeys() {
    const rows = [[`${MOD}Z`, 'Undo'], [`Shift+${MOD}Z`, 'Redo'], [`${MOD}S`, 'Save the project'], [`${MOD}E`, 'Export'], ['1 – 9', 'Switch tab'],
      ['F', 'Fit the build in view'], ['G', 'Ground grid on/off'], ['T', 'Textures on/off'], ['B (hold)', 'See the build before your last change'], ['P', 'Touch-up brush on/off (Alt-click picks a block)'], ['[  ]', 'Cut layers down / up'], ['Drag', 'Orbit'], ['Right-drag', 'Pan'], ['Wheel', 'Zoom toward the pointer'],
      ['Drag a number', 'Change it (Shift = ×10)']];
    modal({ title: 'Keyboard and mouse', body: h('dl', { class: 'kv' }, rows.map(([k, v]) => [h('dt', null, h('kbd', null, k)), h('dd', null, v)])), actions: [{ label: 'Close', kind: 'primary' }] });
  }
  const keymap = { 'mod+z': undo, 'shift+mod+z': redo, 'mod+y': redo, 'mod+s': () => save(), 'mod+e': () => exportDialog(), f: () => view.fit(), g: () => gridBtn.click(), t: () => texBtn.click(),
    '[': () => setLayer((layerAtTop ? (view.blockDims || view.dims)[1] : +layer.value) - 1), ']': () => setLayer(+layer.value + 1), '?': showKeys, 'shift+?': showKeys };
  opts.tabs.forEach((t, i) => { keymap[String(i + 1)] = () => builtTabs && builtTabs.show(t.id); });
  shortcuts(keymap);
  docname.addEventListener('input', () => { nameTouched = true; });
  docname.addEventListener('keydown', e => { if (e.key === 'Enter') { docname.blur(); save(); } });
  if (opts.onFiles) pageDrop(veil, files => opts.onFiles(files, studio));

  // ---- start ------------------------------------------------------------------------------------
  drawStatus();
  try { studio.cat = await api('api/catalogue'); }
  catch (e) { if (e.status === 404) { location.href = '/?closed=1'; return studio; } fail(e); return studio; }
  studio.blocks = new Blocks(studio.cat.atlas, studio.cat.atlas_size, 'api/sheet.png');
  brush = createBrush(studio, view, viewEl, { sizeOf: opts.touchSize || (S => (S && !S.unlink && +S.size) || 0) });
  toolBar.insertBefore(h('div', { class: 'glass vgroup' }, brush.button), extras);
  await poll();   // first state: settings and starting values
  studio.form = new Form({ get: () => studio.S, defaults: () => studio.D, change: (patch, o) => studio.change(patch, o) });
  const list = [];
  for (const t of opts.tabs) {
    const pane = h('div', { class: 'pane', id: 'pane-' + t.id }); panel.append(pane);
    if (t.id === 'materials') buildMaterials(pane); else t.build(pane, studio);
    list.push({ id: t.id, label: t.label, ic: t.ic, tip: t.tip, pane });
  }
  nav.classList.toggle('many', list.length > 4);
  builtTabs = studio.tabs = tabs(nav, list, { storeKey: 'sg:tab:' + location.pathname, onShow: id => opts.onTab && opts.onTab(id, studio) });
  ready = true;
  studio.form.sync(); opts.onAdopt && opts.onAdopt(studio.S, studio);
  drawMaterials(); drawStatus();
  opts.onState && opts.onState(studio.state, true, studio);
  return studio;
}
