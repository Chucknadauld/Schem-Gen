// The home screen: start from a 3D model or a text/picture design, reopen saved projects,
// get back to studios that are still open.
import { h, clear, fmtInt, icon, button, api, toast, fail, ask, askText, menu, modal, pageDrop, pickFiles, filesFromDrop, uploadModels, uploadParts, store } from './ui.js';

let home = null, filter = store.get('homeFilter', 'all'), query = '', busyNote = null;
const openBox = h('div'), projBox = h('div'), foot = h('div', { class: 'foot' });
const veil = h('div', { class: 'dropveil' }, 'Drop to open (several models open in their own tabs)');

const drop = h('button', { class: 'card start drop', type: 'button', onclick: async () => openModel(await pickFiles()) },
  h('h2', null, icon('cube'), 'Turn a 3D model into blocks'),
  h('p', null, 'Drop a model anywhere on this page, or click to choose one (pick or drop several and each opens in its own tab). You get a live 3D preview to size, recolour and pick blocks for, then a schematic.'),
  h('div', { class: 'cta' }, h('span', { class: 'btn primary lg' }, 'Choose a model…'), h('span', { class: 'faint' }, '.glb · .gltf · .vrm · .fbx · .obj · .dae · .3mf · .stl · .ply · .3ds · .pmx · .vox · .blend · pictures · folder or .zip')));
const art = h('button', { class: 'card start', type: 'button', onclick: () => go(api('/api/new', { kind: 'art' })) },
  h('h2', null, icon('text'), 'Text or a picture on a wall'),
  h('p', null, 'Words in any of the bundled fonts, or a picture, as a flat wall, floor or ceiling piece.'),
  h('div', { class: 'cta' }, h('span', { class: 'btn lg' }, 'New design')));
const batchCard = h('button', { class: 'card start', type: 'button', onclick: () => batchDialog() },
  h('h2', null, icon('layers'), 'Batch: many models, one look'),
  h('p', null, 'Pick several models and build them all like one of your saved projects (or your usual settings), straight to schematics. Each is saved as a project you can open and touch up.'),
  h('div', { class: 'cta' }, h('span', { class: 'btn lg' }, 'Start a batch…')));
const batchBox = h('div');
const sampleBox = h('div', { class: 'samples' });
const search = h('input', { type: 'search', placeholder: 'Find a project…', style: { width: '200px' }, oninput: () => { query = search.value.trim().toLowerCase(); drawProjects(); } });
const chips = h('div', { class: 'row' });
const chipBtns = [['all', 'All'], ['model', 'Models'], ['art', 'Text & pictures']].map(([v, l]) => {
  const b = h('button', { class: 'chip', type: 'button', onclick: () => { filter = v; store.set('homeFilter', v); drawProjects(); } }, l); b.dataset.v = v; chips.append(b); return b; });
const projCount = h('span', { class: 'count' });

document.body.append(
  h('header', { class: 'topbar' }, h('a', { class: 'brand', href: '/' }, h('span', { class: 'logo' }), 'Schem Gen'), h('span', { class: 'grow' }),
    button('', { kind: 'ghost', cls: 'icon', ic: 'more', tip: 'Folders and help', onclick: e => menu(e.currentTarget, [
      { label: 'Show the exports folder', ic: 'folder', run: () => api('/api/reveal', { what: 'out' }).catch(fail) },
      { label: 'Show the saved projects folder', ic: 'folder', run: () => api('/api/reveal', { what: 'projects' }).catch(fail) },
      home && home.can_quit ? '-' : null,
      home && home.can_quit ? { label: 'Quit Schem Gen', ic: 'x', danger: true, run: quit } : null,
    ]) })),
  h('div', { class: 'home' },
    h('div', { class: 'hero' }, drop, art, batchCard),
    sampleBox,
    batchBox,
    openBox,
    h('div', { class: 'sectionh' }, h('h2', null, 'Your projects'), projCount, h('span', { class: 'grow' }), chips, search),
    projBox, foot),
  veil);
window.__sgReady = true;

async function go(promise) {
  try { const r = await promise; location.href = r.url; } catch (e) { fail(e); }
}
async function openModel(files) {
  if (!files || !files.length) return;
  const label = drop.querySelector('p'), before = label.textContent;
  try {
    const r = await uploadModels(files, text => { label.textContent = text || before; });
    if (r.url) location.href = r.url; else { label.textContent = before; refresh(); }   // several: each in its own tab
  } catch (e) { label.textContent = before; fail(e); }
}
pageDrop(veil, openModel);

async function quit() {
  const unsaved = home.studios.filter(s => !s.project).length;
  if (!(await ask({ title: 'Quit Schem Gen?', message: unsaved ? `${unsaved} open studio${unsaved === 1 ? ' has' : 's have'} not been saved. Their settings will be lost.` : 'Saved projects and exports stay where they are.', ok: 'Quit', danger: !!unsaved }))) return;
  try { await api('/api/quit', {}); } catch (e) { return fail(e); }
  clearInterval(timer);
  document.body.replaceChildren(h('div', { class: 'home' }, h('div', { class: 'emptybox', style: { marginTop: '18vh' } },
    h('h2', null, 'Schem Gen has quit'), h('p', { class: 'muted' }, 'You can close this tab. Start Schem Gen again whenever you like: your projects are kept.'))));
}
function drawSamples() {
  clear(sampleBox);
  if (!home.samples.length || home.projects.length > 2) return;   // for a first visit
  sampleBox.append(h('span', { class: 'muted' }, 'No model at hand? Try a sample:'),
    ...home.samples.map(s => h('button', { class: 'btn sm', type: 'button', tip: s.about, onclick: () => go(api('/api/sample', { name: s.name })) }, s.label)));
}
function drawOpen() {
  clear(openBox);
  const list = home.studios;
  if (!list.length) return;
  const card = h('div', { class: 'card' });
  for (const s of list) {
    card.append(h('div', { class: 'openrow' }, icon(s.kind === 'art' ? 'text' : 'cube'),
      h('div', { class: 'grow', style: { minWidth: 0 } }, h('b', { class: 'ellip', style: { display: 'block' } }, s.title),
        h('small', { class: 'muted ellip', style: { display: 'block' } }, [s.subtitle, s.dims ? `${s.dims.join(' × ')} · ${fmtInt(s.total)} blocks` : null, s.project ? null : 'not saved yet'].filter(Boolean).join(' · '))),
      s.busy ? h('span', { class: 'spinner' }) : null,
      h('a', { class: 'btn', href: s.url }, 'Continue'),
      button('', { kind: 'ghost', cls: 'icon', ic: 'x', tip: 'Close this studio (frees its memory; unsaved changes are lost)', onclick: async () => {
        if (!s.project && !(await ask({ title: `Close “${s.title}”?`, message: 'It has not been saved. Its settings will be lost.', ok: 'Close it', danger: true }))) return;
        await api('/api/studio/close', { id: s.id }).catch(fail); refresh();
      } })));
  }
  openBox.append(h('div', { class: 'sectionh' }, h('h2', null, 'Open now'), h('span', { class: 'count' }, list.length)), card);
}

function drawProjects() {
  clear(projBox);
  for (const b of chipBtns) b.classList.toggle('on', b.dataset.v === filter);
  const all = home.projects;
  const list = all.filter(p => (filter === 'all' || p.kind === filter) && (!query || p.name.toLowerCase().includes(query) || String(p.model).toLowerCase().includes(query)));
  projCount.textContent = all.length ? String(all.length) : '';
  search.hidden = all.length < 7; chips.hidden = !(all.some(p => p.kind === 'art') && all.some(p => p.kind === 'model'));
  if (!all.length) { projBox.append(h('div', { class: 'emptybox' }, h('p', null, 'Nothing saved yet.'), h('p', { class: 'faint' }, 'Projects you save or export in a studio show up here, ready to reopen.'))); return; }
  if (!list.length) { projBox.append(h('div', { class: 'emptybox' }, 'No project matches.')); return; }
  const grid = h('div', { class: 'cards' });
  for (const p of list) {
    const what = p.kind === 'art' ? `“${String(p.model).replace(/\s+/g, ' ').slice(0, 40)}”` : String(p.model).split(/[\\/]/).pop();
    const thumb = h('div', { class: 'thumb' + (p.thumb ? '' : ' none') }, p.thumb ? null : icon(p.kind === 'art' ? 'text' : 'cube'));
    if (p.thumb) thumb.style.backgroundImage = `url("/api/thumb?name=${encodeURIComponent(p.name)}&t=${p.thumb}")`;
    const more = button('', { cls: 'icon sm more', ic: 'more', tip: 'Rename, duplicate, delete', onclick: e => { e.preventDefault(); e.stopPropagation(); projectMenu(e.currentTarget, p); } });
    const card = h('a', { class: 'card proj', href: p.open || '#', tip: p.kind === 'art' ? null : String(p.model) }, thumb,
      p.open ? h('span', { class: 'badge accent tag' }, 'open') : null, more,
      h('div', { class: 'meta' }, h('b', null, p.name), h('small', null, what + (p.size ? ` · ${p.size} blocks` : '')), h('small', { class: 'faint' }, 'Saved ' + p.modified)));
    card.addEventListener('click', e => { if (p.open) return; e.preventDefault(); openProject(card, p); });
    grid.append(card);
  }
  projBox.append(grid);
}
function openProject(card, p) {
  card.style.opacity = 0.6;
  busyNote = toast(`Opening “${p.name}”…`, { ms: 60000 });
  go(api('/api/project/open', { name: p.name })).finally(() => { card.style.opacity = 1; busyNote && busyNote(); });
}
function projectMenu(anchor, p) {
  menu(anchor, [
    { label: 'Open', ic: 'open', run: () => (p.open ? (location.href = p.open) : openProject(anchor.closest('.proj'), p)) },
    { label: 'Rename…', ic: 'pencil', run: async () => {
      const to = await askText({ title: 'Rename project', value: p.name, ok: 'Rename' }); if (!to || to === p.name) return;
      await api('/api/project/rename', { name: p.name, to }).catch(fail); refresh();
    } },
    { label: 'Duplicate', ic: 'dup', run: async () => { await api('/api/project/duplicate', { name: p.name }).catch(fail); refresh(); } },
    '-',
    { label: 'Delete…', ic: 'trash', danger: true, run: async () => {
      if (!(await ask({ title: `Delete “${p.name}”?`, message: 'The saved project is removed. The model file and anything you exported from it stay where they are.', ok: 'Delete', danger: true }))) return;
      await api('/api/project/delete', { name: p.name }).catch(fail); refresh();
    } },
  ]);
}

// ---- batch: many models, one look --------------------------------------------------------------
async function batchDialog() {
  let files = [];
  const listEl = h('div', { class: 'faint', style: { minHeight: '20px' } }, 'No models picked yet.');
  const setFiles = f => { files = f; const tops = [...new Set(f.map(([n]) => n.split('/')[0]))];
    listEl.textContent = f.length ? `${tops.length} item${tops.length === 1 ? '' : 's'}: ${tops.slice(0, 12).join(', ')}${tops.length > 12 ? '…' : ''}` : 'No models picked yet.'; };
  const dropZone = h('div', { class: 'callout', style: { display: 'block', textAlign: 'center', padding: '18px', borderStyle: 'dashed' } },
    h('p', null, 'Drop models, folders or zips here, or ', button('choose them…', { cls: 'sm', onclick: async () => { const f = await pickFiles(); if (f && f.length) setFiles([...files, ...f]); } })), listEl);
  dropZone.addEventListener('dragover', e => { e.preventDefault(); e.stopPropagation(); });
  dropZone.addEventListener('drop', async e => { e.preventDefault(); e.stopPropagation(); setFiles([...files, ...(await filesFromDrop(e.dataTransfer))]); });
  const looks = home.projects.filter(p => p.kind === 'model');
  const look = h('select', { style: { width: '100%' } }, h('option', { value: '' }, 'Your usual settings (what a new model starts with)'),
    looks.length ? h('optgroup', { label: 'Like a saved project' }, looks.map(p => h('option', { value: p.name }, p.name + (p.size ? ` (${p.size} blocks)` : '')))) : null);
  look.value = store.get('batchLook', '');
  const size = h('input', { type: 'number', min: 3, max: 2000, placeholder: 'the look’s own size', style: { width: '160px' } });
  const fmts = [['litematic', 'Litematica'], ['schem', 'WorldEdit .schem']].map(([v, l]) => {
    const b = h('input', { type: 'checkbox', checked: store.get('batchFormats', ['litematic']).includes(v) }); b.value = v; return [b, h('label', { class: 'row', style: { gap: '6px' } }, b, l)]; });
  const install = h('input', { type: 'checkbox', checked: store.get('install', !!home.install_default) });
  const sub = h('input', { type: 'text', list: 'sg-batch-subdirs', value: store.get('installSub', ''), placeholder: 'the schematics folder itself', spellcheck: 'false', style: { flex: '1 1 auto' } });
  modal({ title: 'Batch: many models, one look', size: 'wide', body: [
    dropZone,
    h('p', { class: 'note', style: { marginTop: '12px' } }, 'Build them like'), look,
    h('p', { class: 'faint', style: { margin: '4px 0 0' } }, 'Colours, light, blocks, size, hollow… all come from that project. Its rotation, pose and touch-ups are left out: they belong to its own model.'),
    h('div', { class: 'row wrap', style: { gap: '16px', marginTop: '12px' } }, h('label', { class: 'row', style: { gap: '6px' } }, 'Size', size, 'blocks'), ...fmts.map(f => f[1])),
    h('label', { class: 'switch', style: { margin: '14px 0 4px' } }, install, h('span', { class: 'track' }), h('span', null, 'Also copy each schematic into Minecraft')),
    h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'muted' }, 'Folder'), sub),
    h('datalist', { id: 'sg-batch-subdirs' }, (home.install_subdirs || []).map(d => h('option', { value: d }))),
    h('small', { class: 'faint' }, 'Inside ', h('code', null, home.install_dir)),
  ], actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Build them all', kind: 'primary', ic: 'export', run: async ctx => {
    if (!files.length) { toast('Pick some models first', { kind: 'err' }); return true; }
    const formats = fmts.filter(f => f[0].checked).map(f => f[0].value);
    if (!formats.length) { toast('Pick at least one format', { kind: 'err' }); return true; }
    store.set('batchLook', look.value); store.set('batchFormats', formats); store.set('install', install.checked); store.set('installSub', sub.value.trim());
    ctx.setActions([]);
    clear(ctx.body).append(h('div', { class: 'row', style: { padding: '20px 4px' } }, h('span', { class: 'spinner' }), h('span', { class: 'bstatus' }, 'Uploading…')));
    try {
      const parts = await uploadParts(files, t => { const el = ctx.body.querySelector('.bstatus'); if (el && t) el.textContent = t; });
      await api('/api/batch/start', { parts, look: look.value, size: +size.value || null, formats, install: install.checked, install_sub: sub.value.trim() });
      ctx.close(); toast(`Building ${parts.length} model${parts.length === 1 ? '' : 's'}…`, { kind: 'ok' }); drawBatch(await api('/api/batch')); pollBatch();
    } catch (e) { ctx.close(); fail(e); }
    return true;
  } }] });
}
let batchTimer = 0, lastBatch = '';
function pollBatch() { clearTimeout(batchTimer); batchTimer = setTimeout(async () => { try { const b = await api('/api/batch'); drawBatch(b); if (b.running) pollBatch(); else refresh(); } catch (e) { pollBatch(); } }, 1200); }
function drawBatch(b) {
  const key = JSON.stringify(b); if (key === lastBatch) return; lastBatch = key;
  clear(batchBox);
  if (!b || !b.items.length) return;
  const done = b.items.filter(i => i.status === 'done' || i.status === 'failed').length;
  const card = h('div', { class: 'card' });
  b.items.forEach((it, i) => {
    const pic = it.ok && it.preview ? h('img', { src: `/api/batch/thumb/${i}.png?j=${b.job}`, style: { width: '64px', height: '64px', objectFit: 'contain', background: '#222428', borderRadius: '6px' } })
      : h('div', { style: { width: '64px', height: '64px', display: 'grid', placeItems: 'center', background: '#222428', borderRadius: '6px' } }, it.status === 'running' ? h('span', { class: 'spinner' }) : icon(it.status === 'failed' ? 'warn' : 'cube'));
    const facts = it.ok ? `${fmtInt(it.total)} blocks · ${it.shulkers} shulkers · ${it.seconds}s` + (it.installed && it.installed.length ? ' · copied to Minecraft' : '')
      : it.status === 'failed' ? it.error : it.status === 'running' ? 'Building…' : 'Waiting';
    card.append(h('div', { class: 'openrow' }, pic, h('div', { class: 'grow', style: { minWidth: 0 } }, h('b', { class: 'ellip', style: { display: 'block' } }, it.name),
      h('small', { class: (it.status === 'failed' ? 'warn' : 'muted') + ' ellip', style: { display: 'block' } }, facts)),
      it.ok ? button('Open', { cls: 'sm', tip: 'Open it in the studio to touch it up', onclick: () => go(api('/api/project/open', { name: it.name })) }) : null));
  });
  batchBox.append(h('div', { class: 'sectionh' }, h('h2', null, `Batch like ${b.look}`), h('span', { class: 'count' }, `${done} / ${b.items.length}`),
    b.error ? h('span', { class: 'warn' }, b.error) : null), card);
}

let lastKey = '';
async function refresh() {
  let data;
  try { data = await api('/api/home'); } catch (e) { if (!home) fail(e); return; }
  const key = JSON.stringify(data); if (key === lastKey) return; lastKey = key;
  home = data;
  drawSamples(); drawOpen(); drawProjects();
  clear(foot).append(h('span', null, 'Exports go to ', h('code', null, home.out_dir)), h('span', null, 'Schematics are copied to ', h('code', null, home.install_dir)),
    h('span', null, home.has_config ? ['Your settings: ', h('code', null, home.config_path)] : ['No settings file yet: run ', h('code', null, 'schemgen config init')]),
    h('span', null, `Schem Gen ${home.version}`));
}
await refresh();
api('/api/batch').then(b => { drawBatch(b); if (b.running) pollBatch(); }).catch(() => {});
if (new URLSearchParams(location.search).get('closed')) { toast('That studio is closed. Saved projects are below.'); history.replaceState(null, '', '/'); }
const timer = setInterval(() => { if (!document.hidden) refresh(); }, 2500);
addEventListener('focus', refresh);
