// Shared widgets for the Schem Gen pages. Plain ES module, no dependencies.

// ---- DOM ------------------------------------------------------------------------------------------
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const PROPS = new Set(['value', 'checked', 'disabled', 'selected', 'hidden', 'open', 'tabIndex', 'htmlFor']);

/** h('div', {class: 'x', onclick: fn}, child, 'text', [more]) → element */
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k === 'tip') el.dataset.tip = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (PROPS.has(k)) el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  add(el, kids);
  return el;
}
function add(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
}
export const clear = el => { el.replaceChildren(); return el; };
/** Replace an element's children; like h(), null/false are skipped and arrays are flattened. */
export const put = (el, ...kids) => { el.replaceChildren(); add(el, kids); return el; };
export const clone = o => JSON.parse(JSON.stringify(o));
export const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const fmtInt = n => Math.round(n).toLocaleString('en-US');
const decimals = step => { const s = String(step); return s.includes('.') ? s.split('.')[1].length : 0; };
export const store = {
  get(key, fallback = null) { try { const v = localStorage.getItem('sg:' + key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem('sg:' + key, JSON.stringify(value)); } catch { /* private mode */ } },
};

// ---- icons ----------------------------------------------------------------------------------------
const ICONS = {
  home: '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>',
  undo: '<path d="M9 14L4 9l5-5"/><path d="M4 9h10a6 6 0 010 12h-3"/>',
  redo: '<path d="M15 14l5-5-5-5"/><path d="M20 9H10a6 6 0 000 12h3"/>',
  save: '<path d="M5 3h11l4 4v14H5z"/><path d="M8 3v6h8V3"/><path d="M8 21v-7h8v7"/>',
  export: '<path d="M12 15V3"/><path d="M7 8l5-5 5 5"/><path d="M4 14v6h16v-6"/>',
  more: '<circle cx="5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/><circle cx="19" cy="12" r="1.3"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2.5"/><path d="M12 1v3M12 20v3M1 12h3M20 12h3"/>',
  check: '<path d="M4 12l5 5L20 6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.5-4.5"/>',
  reset: '<path d="M4 4v6h6"/><path d="M4 10a8 8 0 111.8 6.5"/>',
  trash: '<path d="M4 7h16"/><path d="M9 7V4h6v3"/><path d="M6 7l1 13h10l1-13"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 00-1-1H5a1 1 0 00-1 1v10a1 1 0 001 1h3"/>',
  folder: '<path d="M3 6h7l2 2h9v11H3z"/>',
  cube: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5"/><path d="M12 12v9"/>',
  text: '<path d="M5 6V4h14v2"/><path d="M12 4v16"/><path d="M9 20h6"/>',
  grid: '<path d="M4 4h16v16H4z"/><path d="M4 12h16M12 4v16"/>',
  fit: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  layers: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  warn: '<path d="M12 3l10 18H2z"/><path d="M12 10v5"/><circle cx="12" cy="18" r="0.6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.5" r="0.6"/>',
  up: '<path d="M6 15l6-6 6 6"/>',
  down: '<path d="M6 9l6 6 6-6"/>',
  open: '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M18 14v6H4V6h6"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="M21 16l-5-5-9 9"/>',
  keyboard: '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10"/>',
  pencil: '<path d="M4 20l4-1L19 8l-3-3L5 16z"/>',
  dup: '<rect x="4" y="4" width="12" height="12" rx="2"/><rect x="8" y="8" width="12" height="12" rx="2"/>',
  code: '<path d="M8 6l-6 6 6 6M16 6l6 6-6 6"/>',
  person: '<circle cx="12" cy="5" r="2.2"/><path d="M5 9.5l7 1.5 7-1.5"/><path d="M12 11v5"/><path d="M8.5 21l3.5-5 3.5 5"/>',
  paste: '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V2h6v2"/><path d="M9 11h6M9 15h6"/>',
};
export function icon(name, cls = '') {
  const span = document.createElement('span');
  span.innerHTML = `<svg class="ic ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ''}</svg>`;
  return span.firstChild;
}
export function button(label, { kind = '', ic, tip, onclick, cls = '', disabled } = {}) {
  return h('button', { class: `btn ${kind} ${cls}`.trim(), type: 'button', tip, onclick, disabled }, ic && icon(ic), label);
}
export const helpDot = text => (text ? h('span', { class: 'help', tip: text }, '?') : null);

// ---- server ---------------------------------------------------------------------------------------
/** GET (no body) or POST (object → JSON, Blob/File → raw). Throws Error(message) on any failure. */
export async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', body: body instanceof Blob ? body : JSON.stringify(body) };
  let r;
  try { r = await fetch(path, opt); } catch { throw new Error('Schem Gen is not running any more. Start it again, then reload this page.'); }
  const isJson = (r.headers.get('content-type') || '').includes('json');
  const data = isJson ? await r.json() : await r.text();
  if (!r.ok || (isJson && data && data.error)) {
    const err = new Error((isJson && data && data.error) || `Request failed (${r.status})`);
    err.status = r.status;
    throw err;
  }
  return data;
}

// ---- toasts, tooltips -----------------------------------------------------------------------------
let toastBox = null;
export function toast(message, { kind = 'info', ms, action } = {}) {
  if (!toastBox) { toastBox = h('div', { class: 'toasts' }); document.body.append(toastBox); }
  const el = h('div', { class: `toast ${kind}`, role: 'status' }, icon(kind === 'err' ? 'warn' : kind === 'ok' ? 'check' : 'info'), h('span', { class: 'grow' }, message));
  const close = () => el.remove();
  if (action) el.append(h('button', { class: 'link', onclick: () => { close(); action.run(); } }, action.label));
  el.append(h('button', { class: 'x', onclick: close, 'aria-label': 'Dismiss' }, '×'));
  toastBox.append(el);
  while (toastBox.children.length > 4) toastBox.firstChild.remove();
  setTimeout(close, ms ?? (kind === 'err' ? 9000 : 4200));
  return close;
}
export const fail = e => toast(String((e && e.message) || e), { kind: 'err' });

{ // one floating tooltip for every element with data-tip
  let tip = null, timer = 0, owner = null;
  const hide = () => { clearTimeout(timer); owner = null; if (tip) { tip.remove(); tip = null; } };
  const show = el => {
    hide(); owner = el;
    timer = setTimeout(() => {
      if (!el.isConnected || !el.dataset.tip) return;
      tip = h('div', { class: 'tip' }, el.dataset.tip); document.body.append(tip);
      const r = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
      let x = clamp(r.left + r.width / 2 - t.width / 2, 6, innerWidth - t.width - 6);
      let y = r.bottom + 8; if (y + t.height > innerHeight - 6) y = r.top - t.height - 8;
      tip.style.left = x + 'px'; tip.style.top = Math.max(6, y) + 'px';
    }, 380);
  };
  addEventListener('pointerover', e => { const el = e.target.closest && e.target.closest('[data-tip]'); if (el && el !== owner) show(el); else if (!el) hide(); });
  addEventListener('pointerdown', hide, true);
  addEventListener('keydown', hide, true);
  addEventListener('scroll', hide, true);
}

// ---- dialogs, popovers, menus ---------------------------------------------------------------------
const layers = [];   // open dialogs/popovers, innermost last: Escape closes the top one
addEventListener('keydown', e => { if (e.key === 'Escape' && layers.length) { e.preventDefault(); layers[layers.length - 1](); } });

/** modal({title, body: Node|fn(el), actions: [{label, kind, run(ctx), keep}], size}) → {el, close, setBusy} */
export function modal({ title, body, actions = [], size = '', onClose }) {
  const bodyEl = h('div', { class: 'body' });
  if (typeof body === 'function') body(bodyEl); else if (body) add(bodyEl, [body]);
  const footer = h('footer');
  const dlg = h('div', { class: `dialog ${size}`, role: 'dialog', 'aria-modal': 'true' },
    h('header', null, h('h2', null, title), h('button', { class: 'btn ghost icon sm', onclick: () => close(), 'aria-label': 'Close' }, icon('x'))), bodyEl, footer);
  const scrim = h('div', { class: 'scrim' }, dlg);
  let closed = false;
  const close = () => { if (closed) return; closed = true; scrim.remove(); layers.splice(layers.indexOf(close), 1); onClose && onClose(); };
  const ctx = { el: dlg, body: bodyEl, footer, close,
    setActions(list) {
      clear(footer);
      for (const a of list) {
        if (a.note) { footer.append(h('span', { class: 'left' }, a.note)); continue; }
        const b = button(a.label, { kind: a.kind || '', ic: a.ic, onclick: async () => {
          if (!a.run) return close();
          b.disabled = true;
          try { const keep = await a.run(ctx); if (!keep && !a.keep) close(); } catch (e) { fail(e); } finally { b.disabled = false; }
        } });
        if (a.kind === 'primary') b.dataset.primary = '1';
        footer.append(b);
      }
      footer.hidden = !list.length;
    } };
  ctx.setActions(actions);
  scrim.addEventListener('pointerdown', e => { if (e.target === scrim) close(); });
  dlg.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && e.target.tagName !== 'TEXTAREA' && e.target.tagName !== 'BUTTON') {
      const p = $('[data-primary]', footer); if (p && !p.disabled) { e.preventDefault(); p.click(); }
    }
  });
  document.body.append(scrim); layers.push(close);
  const first = $('input:not([type=checkbox]),textarea,select', bodyEl) || $('[data-primary]', footer);
  if (first) { first.focus(); if (first.select) first.select(); }
  return ctx;
}
/** Promise<boolean> */
export function ask({ title, message, ok = 'OK', danger = false }) {
  return new Promise(resolve => {
    let answer = false;
    modal({ title, body: h('p', { class: 'muted' }, message), onClose: () => resolve(answer),
      actions: [{ label: 'Cancel', kind: 'ghost' }, { label: ok, kind: danger ? 'danger' : 'primary', run: () => { answer = true; } }] });
  });
}
/** Promise<string|null> */
export function askText({ title, label, value = '', ok = 'OK', placeholder = '', note }) {
  return new Promise(resolve => {
    let answer = null;
    const input = h('input', { type: 'text', value, placeholder, style: { width: '100%' } });
    modal({ title, onClose: () => resolve(answer),
      body: [label && h('p', { class: 'note' }, label), input, note && h('p', { class: 'note' }, note)],
      actions: [{ label: 'Cancel', kind: 'ghost' }, { label: ok, kind: 'primary', run: () => { const v = input.value.trim(); if (!v) { input.focus(); return true; } answer = v; } }] });
  });
}

/** popover(anchor, el => {...}, {width, align: 'left'|'right'}) → close() */
export function popover(anchor, build, { width, align = 'left', cls = '' } = {}) {
  const pop = h('div', { class: `pop ${cls}` });
  if (width) pop.style.width = width + 'px';
  let closed = false;
  const close = () => { if (closed) return; closed = true; pop.remove(); layers.splice(layers.indexOf(close), 1); removeEventListener('pointerdown', outside, true); removeEventListener('resize', close); };
  const depth = layers.length;
  pop.dataset.depth = depth;
  const outside = e => {   // a picker opened from inside this popover is part of it
    const other = e.target.closest && e.target.closest('.pop');
    if (other && other !== pop && +other.dataset.depth > depth) return;
    if (!pop.contains(e.target) && !anchor.contains(e.target)) close();
  };
  document.body.append(pop);   // in the page first, so the builder can focus a field
  build(pop, close);
  const place = () => {
    const a = anchor.getBoundingClientRect(), p = pop.getBoundingClientRect();
    let x = align === 'right' ? a.right - p.width : a.left;
    x = clamp(x, 8, Math.max(8, innerWidth - p.width - 8));
    let y = a.bottom + 6;
    if (y + p.height > innerHeight - 8) y = a.top - p.height - 6 >= 8 ? a.top - p.height - 6 : Math.max(8, innerHeight - p.height - 8);
    pop.style.left = x + 'px'; pop.style.top = y + 'px';
  };
  place(); pop.reposition = place;
  setTimeout(() => addEventListener('pointerdown', outside, true), 0);
  addEventListener('resize', close);
  layers.push(close);
  return close;
}
/** menu(anchor, [{label, ic, run, danger, hint, disabled} | '-' | {heading}]) */
export function menu(anchor, items, opts = {}) {
  return popover(anchor, (pop, close) => {
    pop.classList.add('menu');
    for (const it of items) {
      if (!it) continue;
      if (it === '-') { pop.append(h('hr')); continue; }
      if (it.heading) { pop.append(h('div', { class: 'mlabel' }, it.heading)); continue; }
      pop.append(h('button', { type: 'button', class: it.danger ? 'danger' : '', disabled: it.disabled, onclick: () => { close(); it.run && it.run(); } },
        it.ic ? icon(it.ic) : null, h('span', null, it.label), it.hint && h('span', { class: 'hint' }, it.hint)));
    }
  }, { align: 'right', ...opts });
}

// ---- keyboard shortcuts ---------------------------------------------------------------------------
/** shortcuts({'mod+z': fn, 'shift+mod+z': fn, 'g': fn}) — plain keys are ignored while typing in a field. */
export function shortcuts(map) {
  addEventListener('keydown', e => {
    if (layers.length) return;   // a dialog or menu is open: keys belong to it
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox';
    const mod = e.metaKey || e.ctrlKey;
    const key = (e.shiftKey ? 'shift+' : '') + (mod ? 'mod+' : '') + (e.key.length === 1 ? e.key.toLowerCase() : e.key);
    const fn = map[key];
    if (!fn || (typing && !mod) || e.altKey) return;
    if (typing && mod && (key === 'mod+z' || key === 'shift+mod+z')) return;   // let fields undo their own typing
    e.preventDefault(); fn(e);
  });
}
export const MOD = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+';

// ---- undo history ---------------------------------------------------------------------------------
export class History {
  constructor(onChange) { this.items = []; this.at = -1; this.onChange = onChange || (() => {}); }
  reset(snapshot) { this.items = [JSON.stringify(snapshot)]; this.at = 0; this.onChange(); }
  push(snapshot) {
    const s = JSON.stringify(snapshot);
    if (this.items[this.at] === s) return;
    this.items = this.items.slice(0, this.at + 1); this.items.push(s);
    if (this.items.length > 120) this.items.shift();
    this.at = this.items.length - 1; this.onChange();
  }
  get canUndo() { return this.at > 0; }
  get canRedo() { return this.at < this.items.length - 1; }
  undo() { if (!this.canUndo) return null; this.at--; this.onChange(); return JSON.parse(this.items[this.at]); }
  redo() { if (!this.canRedo) return null; this.at++; this.onChange(); return JSON.parse(this.items[this.at]); }
}

// ---- number box: type, drag up/down, arrow buttons ------------------------------------------------
/** numberBox({min, max, step, value, unit, boxed, oninput(v), onchange(v)}) → {el, input, get, set} */
export function numberBox({ min, max, step = 1, unit, boxed = false, width, oninput, onchange, tip }) {
  const dp = decimals(step);
  const input = h('input', { type: 'number', min, max, step, tip: tip || 'Type a number, drag up or down, or use ↑ ↓ (Shift = bigger steps)' });
  if (width) input.style.width = width + 'px';
  const el = h('span', { class: 'num' + (boxed ? ' boxed' : '') }, input, unit && h('span', { class: 'unit' }, unit));
  const lo = min == null ? -Infinity : +min, hi = max == null ? Infinity : +max;
  const fmt = v => (dp ? (+v).toFixed(dp) : String(Math.round(v)));
  const get = () => { const v = parseFloat(input.value); return Number.isFinite(v) ? clamp(v, lo, hi) : null; };
  const set = v => { shown = v; if (document.activeElement !== input || dragging) input.value = v == null || v === '' ? '' : fmt(v); };
  let dragging = false, last = null, shown = null;
  const emit = final => { const v = get(); if (v == null) return; if (oninput && v !== last) oninput(v); last = v; if (final && onchange) onchange(v); };
  const nudge = (dir, mult = 1) => { const v = get() ?? 0; input.value = fmt(clamp(v + dir * step * mult, lo, hi)); emit(true); };
  input.addEventListener('input', () => emit(false));
  input.addEventListener('change', () => { const v = get(); if (v != null) input.value = fmt(v); emit(true); });
  input.addEventListener('blur', () => { if (get() == null && shown != null && shown !== '') input.value = fmt(shown); });   // left empty: put the value back
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter') input.blur();
    else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); nudge(e.key === 'ArrowUp' ? 1 : -1, e.shiftKey ? 10 : 1); }
  });
  input.addEventListener('pointerdown', e => {   // press and drag = scrub; a plain click types
    if (e.button !== 0 || document.activeElement === input || input.disabled) return;
    const y0 = e.clientY, v0 = get() ?? 0;
    const move = ev => {
      if (!dragging) { if (Math.abs(ev.clientY - y0) < 4) return; dragging = true; input.blur(); document.body.style.cursor = 'ns-resize'; document.body.style.userSelect = 'none'; }
      input.value = fmt(clamp(v0 + Math.round((y0 - ev.clientY) / 4) * step * (ev.shiftKey ? 10 : 1), lo, hi)); emit(false);
    };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up);
      if (dragging) { dragging = false; document.body.style.cursor = ''; document.body.style.userSelect = ''; emit(true); } };
    addEventListener('pointermove', move); addEventListener('pointerup', up);
  });
  const steps = h('span', { class: 'steps' });
  for (const dir of [1, -1]) {
    const b = h('button', { type: 'button', tabIndex: -1, 'aria-label': dir > 0 ? 'Up' : 'Down' }, dir > 0 ? '▲' : '▼');
    b.addEventListener('pointerdown', e => {   // one step per press, repeating while held
      if (e.button !== 0 || input.disabled) return; e.preventDefault(); nudge(dir);
      let rep = 0; const first = setTimeout(() => { rep = setInterval(() => nudge(dir), 70); }, 400);
      const stop = () => { clearTimeout(first); clearInterval(rep); removeEventListener('pointerup', stop); removeEventListener('pointercancel', stop); };
      addEventListener('pointerup', stop); addEventListener('pointercancel', stop);
    });
    steps.append(b);
  }
  el.append(steps);
  return { el, input, get, set, setDisabled(d) { input.disabled = d; } };
}
const fillTrack = r => r.style.setProperty('--fill', (100 * (r.value - r.min) / ((r.max - r.min) || 1)).toFixed(1) + '%');

// ---- forms: the settings object is the model, fields are views of it --------------------------------
/**
 * const form = new Form({ get: () => settings, defaults: () => defaults, change(patch, {live}) {...} });
 * `change` is called with {key: value}; `live: true` while a slider is still being dragged.
 * Field options: key, index (for [x, y, z] values), label, help, sub (line under the field),
 * live (false = only report when released), enabled: s => bool, visible: s => bool.
 */
export class Form {
  constructor({ get, defaults, change }) { this.get = get; this.defaults = defaults; this.change = change; this.fields = []; this.groups = []; }

  _read(o, f) { if (!o) return undefined; const v = o[f.key]; return f.index == null ? v : (v || [])[f.index]; }
  _patch(f, v) { if (f.index == null) return { [f.key]: v }; const arr = [...(this.get()[f.key] || [])]; arr[f.index] = v; return { [f.key]: arr }; }
  _changed(f) {
    const d = this.defaults(); if (!d) return false;
    const a = this._read(this.get(), f), b = this._read(d, f);
    return typeof a === 'number' || typeof b === 'number' ? Math.abs((+a || 0) - (+b || 0)) > 1e-9 : !same(a ?? '', b ?? '');
  }
  _emit(f, v, live = false) { this.change(this._patch(f, v), { live }); this.sync(); }
  _row(f, ctl, end = []) {
    const reset = h('button', { class: 'reset', type: 'button', tip: 'Back to the starting value', onclick: () => this._emit(f, clone(this._read(this.defaults(), f))) }, icon('reset'));
    f.resetEl = reset;
    f.row = h('div', { class: 'field' + (f.cls ? ' ' + f.cls : '') },
      h('label', null, h('span', null, f.label), helpDot(f.help)), h('div', { class: 'ctl' }, ctl), h('div', { class: 'end' }, end, reset),
      f.sub && h('div', { class: 'sub' }, f.sub));
    this.fields.push(f);
    return f.row;
  }

  slider(f) {
    const toView = f.view || (v => v), toModel = f.model || (v => v);   // e.g. show "boldness" for a stored threshold
    const range = h('input', { type: 'range', min: f.min, max: f.max, step: f.step });
    const box = numberBox({ min: f.nmin ?? f.min, max: f.nmax ?? f.max, step: f.step, unit: f.unit,
      oninput: v => { range.value = v; fillTrack(range); if (f.live !== false) this._emit(f, toModel(v), true); },
      onchange: v => this._emit(f, toModel(v)) });
    range.addEventListener('input', () => { box.set(+range.value); fillTrack(range); if (f.live !== false) this._emit(f, toModel(+range.value), true); });
    range.addEventListener('change', () => this._emit(f, toModel(+range.value)));
    f.show = v => { const x = toView(v ?? 0); range.value = x; fillTrack(range); box.set(x); box.el.classList.toggle('off', f.off != null && +v === f.off); };
    f.disable = d => { range.disabled = d; box.setDisabled(d); };
    return this._row(f, [f.before, range, f.after], box.el);
  }
  number(f) {
    const box = numberBox({ min: f.min, max: f.max, step: f.step || 1, unit: f.unit, boxed: true, width: f.width,
      oninput: v => { if (f.live) this._emit(f, v, true); }, onchange: v => this._emit(f, v) });
    f.show = v => box.set(v); f.disable = d => box.setDisabled(d); f.box = box;
    return this._row(f, [box.el, f.after]);
  }
  select(f) {
    const sel = h('select', { onchange: () => this._emit(f, sel.value) });
    f.setOptions = opts => { clear(sel); for (const o of opts) {
      if (o.group) { const g = h('optgroup', { label: o.group }); for (const [v, l] of o.options) g.append(h('option', { value: v }, l ?? v)); sel.append(g); }
      else sel.append(h('option', { value: o[0] }, o[1] ?? o[0])); } };
    f.setOptions(f.options || []);
    f.show = v => { sel.value = v ?? ''; }; f.disable = d => { sel.disabled = d; }; f.sel = sel;
    return this._row(f, [sel, f.after]);
  }
  seg(f) {
    const box = h('div', { class: 'seg' + (f.fill ? ' fill' : '') });
    const btns = f.options.map(([v, l, tip]) => { const b = h('button', { type: 'button', tip, onclick: () => this._emit(f, v) }, l ?? v); b.dataset.v = String(v); box.append(b); return b; });
    f.show = v => btns.forEach(b => b.classList.toggle('on', b.dataset.v === String(v ?? '')));
    f.disable = d => btns.forEach(b => { b.disabled = d; });
    return this._row(f, box);
  }
  toggle(f) {
    const input = h('input', { type: 'checkbox', onchange: () => this._emit(f, input.checked) });
    f.show = v => { input.checked = !!v; }; f.disable = d => { input.disabled = d; };
    f.cls = (f.cls || '') + ' wide';
    const reset = h('button', { class: 'reset', type: 'button', tip: 'Back to the starting value', onclick: () => this._emit(f, clone(this._read(this.defaults(), f))) }, icon('reset'));
    f.resetEl = reset;
    f.row = h('div', { class: 'field wide' }, h('label', { class: 'switch' }, input, h('span', { class: 'track' }), h('span', null, f.label), helpDot(f.help)),
      h('div', { class: 'end' }, f.after, reset), f.sub && h('div', { class: 'sub' }, f.sub));
    this.fields.push(f);
    return f.row;
  }
  text(f) {
    const input = h(f.rows ? 'textarea' : 'input', { type: f.rows ? null : 'text', rows: f.rows, placeholder: f.placeholder, spellcheck: 'false' });
    const parse = f.parse || (x => x), format = f.format || (v => v ?? '');   // e.g. "a | b" ↔ ['a', 'b']
    let t = 0;
    input.addEventListener('input', () => { clearTimeout(t); t = setTimeout(() => this._emit(f, parse(input.value), true), f.wait ?? 250); });
    input.addEventListener('change', () => { clearTimeout(t); this._emit(f, parse(input.value)); });
    f.show = v => { if (document.activeElement !== input) input.value = format(v); }; f.disable = d => { input.disabled = d; }; f.input = input;
    if (f.bare) { f.row = input; this.fields.push(f); return input; }
    return this._row(f, [input, f.after]);
  }
  /** A field drawn by the caller: custom({key, label, help, show(v, settings), el}) */
  custom(f) { return this._row(f, f.el, f.end || []); }

  group(title, kids, { id, collapsed, note, auto } = {}) {
    const g = { fields: [] };
    const before = this.fields.length;
    const built = typeof kids === 'function' ? kids() : kids;
    g.fields = this.fields.slice(before);
    const reset = h('button', { class: 'greset', type: 'button', tip: `Put every "${title}" setting back to its starting value`,
      onclick: e => { e.preventDefault(); const patch = {}; const d = this.defaults(); for (const f of g.fields) patch[f.key] = clone(d[f.key]); this.change(patch, { live: false }); this.sync(); } }, 'reset');
    g.resetEl = reset; this.groups.push(g);
    // "Auto": works out good settings for this group (auto() does the asking and applying)
    const autoBtn = auto && h('button', { class: 'gauto', type: 'button', tip: `Pick good "${title}" settings for this model`,
      onclick: async e => { e.preventDefault(); e.stopPropagation(); autoBtn.disabled = true; try { await auto(); } finally { autoBtn.disabled = false; } } }, icon('check'), 'Auto');
    if (collapsed != null) {
      const open = store.get('grp:' + id, !collapsed);
      const d = h('details', { class: 'group', open }, h('summary', null, title, autoBtn, reset), note && h('p', { class: 'note' }, note), built);
      d.addEventListener('toggle', () => store.set('grp:' + id, d.open));
      return d;
    }
    return h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, title), autoBtn, reset), note && h('p', { class: 'note' }, note), built);
  }

  /** Redraw every field from the settings; also updates reset buttons and enabled/visible state. */
  sync() {
    const s = this.get(); if (!s) return;
    for (const f of this.fields) {
      f.show && f.show(this._read(s, f), s);
      const on = f.enabled ? !!f.enabled(s) : true;
      if (f.disable) f.disable(!on);
      if (f.row && f.row.classList) { f.row.classList.toggle('disabled', !on); if (f.visible) f.row.hidden = !f.visible(s); }
      if (f.resetEl) f.resetEl.classList.toggle('on', this._changed(f));
    }
    for (const g of this.groups) g.resetEl.classList.toggle('on', g.fields.some(f => this._changed(f)));
  }
  anyChanged() { return this.fields.some(f => this._changed(f)); }
}

// ---- tabs -----------------------------------------------------------------------------------------
/** tabs(navEl, [{id, label, pane}], {storeKey}) → {show(id), current, badge(id, node)} */
export function tabs(nav, list, { storeKey, onShow } = {}) {
  const api_ = { current: null };
  const btns = {};
  for (const t of list) {
    const extra = h('span', { class: 'row' });
    btns[t.id] = h('button', { class: 'tab', type: 'button', role: 'tab', tip: t.tip, onclick: () => api_.show(t.id) }, t.ic && icon(t.ic), t.label, extra);
    btns[t.id].extra = extra;
    nav.append(btns[t.id]);
  }
  api_.show = id => {
    if (!btns[id]) id = list[0].id;
    api_.current = id;
    for (const t of list) { btns[t.id].classList.toggle('on', t.id === id); t.pane.hidden = t.id !== id; }
    if (storeKey) { try { sessionStorage.setItem(storeKey, id); } catch { /* private mode */ } }
    onShow && onShow(id);
  };
  api_.badge = (id, node) => { clear(btns[id].extra); if (node) btns[id].extra.append(node); };
  let start = list[0].id;   // a reload comes back to the same tab; a new studio starts on the first
  if (storeKey) { try { start = sessionStorage.getItem(storeKey) || start; } catch { /* private mode */ } }
  api_.show(start);
  return api_;
}

/** Drag the bar between the 3D view and the side panel. */
export function panelResizer(bar, onResize) {
  const root = document.documentElement;
  const setW = w => { w = clamp(w, 320, Math.max(320, Math.min(900, innerWidth - 280))); root.style.setProperty('--pw', w + 'px'); onResize && onResize(); return w; };
  const saved = store.get('panelW'); if (saved) setW(saved);
  bar.addEventListener('pointerdown', e => {
    e.preventDefault(); bar.classList.add('drag'); let w = 0;
    document.body.style.userSelect = 'none'; document.body.style.cursor = 'col-resize';
    const move = ev => { w = setW(innerWidth - ev.clientX); };
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); bar.classList.remove('drag');
      document.body.style.userSelect = ''; document.body.style.cursor = ''; if (w) store.set('panelW', w); };
    addEventListener('pointermove', move); addEventListener('pointerup', up);
  });
  bar.addEventListener('dblclick', () => { store.set('panelW', setW(400)); });
}

// ---- blocks ---------------------------------------------------------------------------------------
export const shortName = id => String(id || '').replace(/^minecraft:/, '');
export const fullName = n => (String(n).includes(':') ? String(n) : 'minecraft:' + n);
export const niceName = id => shortName(id).replace(/_/g, ' ').replace(/\b[a-z]/g, c => c.toUpperCase());
export const FAMILIES = [
  ['wool', 'Wool', /_wool$/],
  ['concrete', 'Concrete', /_concrete$/],
  ['powder', 'Concrete powder', /_concrete_powder$/],
  ['glazed', 'Glazed', /glazed_terracotta$/],
  ['terracotta', 'Terracotta', /terracotta$/],
  ['wood', 'Wood', /(planks|_log|_wood|_stem|hyphae|bamboo_block|bamboo_mosaic|bookshelf|crafting_table|barrel|note_block|jukebox|loom|smithing_table|fletching_table|cartography_table|composter|beehive|bee_nest|lectern)/],
  ['glass', 'Glass & ice', /(glass|ice$|_ice)/],
  ['ore', 'Ores & minerals', /(_ore$|^raw_|(^|_)(iron|gold|diamond|emerald|lapis|redstone|coal|copper|netherite|amethyst|quartz)_block$|ancient_debris|^(exposed|weathered|oxidized|waxed)_|cut_copper|chiseled_copper|copper_grate|copper_bulb)/],
  ['stone', 'Stone & bricks', /(stone|brick|deepslate|tuff|andesite|diorite|granite|basalt|blackstone|calcite|dripstone|obsidian|prismarine|purpur|quartz|cobble|end_stone|bedrock|smooth_|chiseled_|polished_|tiles|pillar)/],
  ['nature', 'Nature', /(leaves|dirt|grass|moss|sand|gravel|clay|snow|mycelium|podzol|nylium|wart|mushroom|sponge|coral|melon|pumpkin|hay|honey|slime|cactus|soul|netherrack|magma|shroomlight|froglight|sculk|mud|root|bone|dried_kelp|target|tnt|glowstone|sea_lantern|lantern|farmland|path)/],
];
export function familyOf(id) { const n = shortName(id); for (const [key, , re] of FAMILIES) if (re.test(n)) return key; return 'other'; }
/** Sort key that walks greys dark→light, then the colour wheel. */
export function colourKey(hex) {
  const n = parseInt(hex.slice(1), 16), r = (n >> 16) / 255, g = ((n >> 8) & 255) / 255, b = (n & 255) / 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, d = mx - mn;
  if (d < 0.09) return l;                                       // greys first: 0..1
  let hue = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  hue = (hue * 60 + 360) % 360;
  return 2 + Math.floor(hue / 20) + (1 - l) * 0.99;             // 18 hue bands, light→dark inside each
}

/** Atlas helper: new Blocks(catalogue.atlas, catalogue.atlas_size, sheetUrl) */
export class Blocks {
  constructor(list, atlasSize, sheetUrl) {
    this.list = list; this.atlasSize = atlasSize; this.sheetUrl = sheetUrl;
    this.by = new Map(list.map(b => [b.name, b]));
    for (const b of list) { b.family = familyOf(b.name); b.nice = niceName(b.name); b.ckey = colourKey(b.hex); }
    this.byColour = [...list].sort((a, b) => a.ckey - b.ckey);
  }
  has(name) { return this.by.has(fullName(name)); }
  /** <span class="sw"> showing the block's texture; `px` is the drawn size. */
  swatch(name, px = 32, cls = '') {
    const b = this.by.get(fullName(name || ''));
    const el = h('span', { class: `sw ${cls}` });
    if (!b) { el.classList.add('none'); return el; }
    const cells = this.atlasSize * 3;   // every texture sits in the middle of a 3×3 tile
    el.style.backgroundImage = `url(${this.sheetUrl})`;
    el.style.backgroundSize = `${cells * 100}% ${cells * 100}%`;
    el.style.backgroundPosition = `${(3 * b.col + 1) / (cells - 1) * 100}% ${(3 * b.row + 1) / (cells - 1) * 100}%`;
    return el;
  }
}
/** "stone*3, cobblestone" → [{name:'minecraft:stone', weight:3}, …] */
export function parseMix(text) {
  return String(text || '').split(',').map(s => s.trim()).filter(Boolean).map(part => {
    const [n, w] = part.split('*').map(x => x.trim());
    return { name: fullName(n), weight: Math.max(1, parseInt(w || '1', 10) || 1) };
  });
}
export const formatMix = mix => mix.map(m => shortName(m.name) + (m.weight > 1 ? '*' + m.weight : '')).join(', ');

/**
 * A searchable grid of blocks. mode 'toggle' (palette editor: many on/off) or 'pick' (choose one).
 * opts: blocks (Blocks), isOn(name), onClick(name, event), onHover(name|null), marks(name) → {text, cls}|null
 */
export function blockGrid(opts) {
  const { blocks, mode = 'pick' } = opts;
  let query = '', fam = 'all', show = 'all', order = store.get('blockOrder', 'colour');
  const search = h('input', { type: 'search', placeholder: 'Search blocks…', class: 'grow', oninput: () => { query = search.value.trim().toLowerCase(); draw(); } });
  const orderBtn = h('button', { class: 'btn sm ghost', type: 'button', tip: 'Switch between colour order and A–Z', onclick: () => { order = order === 'colour' ? 'name' : 'colour'; store.set('blockOrder', order); build(); } });
  const chips = h('div', { class: 'row wrap', style: { gap: '4px', margin: '6px 0' } });
  const famChips = {};
  const present = new Set(blocks.list.map(b => b.family));
  for (const [key, label] of [['all', 'All'], ...FAMILIES.map(f => [f[0], f[1]]), ['other', 'Other']]) {
    if (key !== 'all' && !present.has(key)) continue;
    famChips[key] = h('button', { class: 'chip', type: 'button', onclick: () => { fam = key; draw(); } }, label);
    chips.append(famChips[key]);
  }
  const grid = h('div', { class: 'swgrid ' + mode });
  const cells = new Map();
  const empty = h('div', { class: 'empty' }, 'No blocks match.');
  function build() {
    clear(grid); cells.clear();
    orderBtn.textContent = order === 'colour' ? 'By colour' : 'A–Z';
    for (const b of (order === 'colour' ? blocks.byColour : blocks.list)) {
      const cell = h('button', { class: 'cell', type: 'button', 'aria-label': b.nice }, blocks.swatch(b.name));
      cell.addEventListener('click', e => opts.onClick && opts.onClick(b.name, e));
      cell.addEventListener('contextmenu', e => { if (opts.onContext) { e.preventDefault(); opts.onContext(b.name, e); } });
      cell.addEventListener('pointerenter', () => opts.onHover && opts.onHover(b.name));
      cells.set(b.name, cell); grid.append(cell);
    }
    grid.append(empty);
    draw();
  }
  grid.addEventListener('pointerleave', () => opts.onHover && opts.onHover(null));
  function draw() {
    let shown = 0;
    for (const [key, chip] of Object.entries(famChips)) chip.classList.toggle('on', key === fam);
    for (const b of blocks.list) {
      const cell = cells.get(b.name), on = opts.isOn ? !!opts.isOn(b.name) : false;
      const vis = (!query || b.name.includes(query.replace(/ /g, '_')) || b.nice.toLowerCase().includes(query)) && (fam === 'all' || b.family === fam)
        && (show === 'all' || (show === 'on') === on);
      cell.hidden = !vis; if (vis) shown++;
      cell.classList.toggle('on', on);
      cell.classList.toggle('sel', !!(opts.isSelected && opts.isSelected(b.name)));
      const mark = opts.marks ? opts.marks(b.name) : null;
      let m = cell.querySelector('.mark');
      if (mark) { if (!m) { m = h('span', { class: 'mark' }); cell.append(m); } m.textContent = mark.text; m.className = 'mark ' + (mark.cls || ''); }
      else if (m) m.remove();
      if (!opts.onHover) cell.dataset.tip = b.nice;
    }
    empty.hidden = shown > 0;
    return shown;
  }
  build();
  return { search, orderBtn, chips, grid, draw,
    visible: () => blocks.list.filter(b => !cells.get(b.name).hidden).map(b => b.name),
    setShow(v) { show = v; draw(); }, focusSearch() { search.focus(); } };
}

/**
 * A button showing a block (or a weighted mix) that opens a picker.
 * blockField({blocks, value, placeholder, allowNone, onChange(text)}) → {el, set(text)}
 */
export function blockField({ blocks, placeholder = 'None', allowNone = true, onChange, tip }) {
  let value = '';
  const sws = h('span', { class: 'sws' }), name = h('span', { class: 'name' });
  const el = h('button', { class: 'blockfield', type: 'button', tip }, sws, name);
  const draw = () => {
    const mix = parseMix(value); clear(sws);
    if (!mix.length) { sws.append(blocks.swatch('', 18, 's18')); name.textContent = placeholder; name.classList.add('none'); return; }
    name.classList.remove('none');
    for (const m of mix.slice(0, 4)) sws.append(blocks.swatch(m.name, 18, 's18'));
    name.textContent = mix.length === 1 ? niceName(mix[0].name) : mix.map(m => niceName(m.name) + (m.weight > 1 ? ' ×' + m.weight : '')).join(' + ');
  };
  el.addEventListener('click', () => pickBlock(el, { blocks, value, allowNone, onChange: v => { value = v; draw(); onChange && onChange(v); } }));
  draw();
  return { el, set(v) { value = v || ''; draw(); }, get: () => value };
}

/** The picker popover behind blockField: click = use that block; "Mix" lets several share the spot. */
export function pickBlock(anchor, { blocks, value = '', allowNone = true, onChange }) {
  return popover(anchor, (pop, close) => {
    let mix = parseMix(value), mixing = mix.length > 1;
    const mixBox = h('div');
    const text = h('input', { type: 'text', class: 'grow', placeholder: 'or type: stone*3, cobblestone', spellcheck: 'false',
      onchange: () => { mix = parseMix(text.value).filter(m => blocks.has(m.name)); commit(false); } });
    const commit = shut => { onChange(formatMix(mix)); drawMix(); g.draw(); if (shut) close(); };
    const drawMix = () => {
      clear(mixBox); text.value = formatMix(mix);
      if (!mixing) return;
      mixBox.append(h('p', { class: 'note' }, mix.length ? 'Blocks sharing this spot (bigger number = more of it):' : 'Click blocks to add them to the mix.'));
      for (const m of mix) {
        const nb = numberBox({ min: 1, max: 99, step: 1, boxed: true, width: 34, onchange: v => { m.weight = v; commit(false); } }); nb.set(m.weight);
        mixBox.append(h('div', { class: 'row', style: { margin: '3px 0' } }, blocks.swatch(m.name, 24, 's24'), h('span', { class: 'grow ellip' }, niceName(m.name)), nb.el,
          h('button', { class: 'btn ghost icon sm', tip: 'Remove from the mix', onclick: () => { mix = mix.filter(x => x !== m); commit(false); } }, icon('x'))));
      }
    };
    const g = blockGrid({ blocks, mode: 'pick', isSelected: n => mix.some(m => m.name === n),
      onClick: n => {
        if (!mixing) { mix = [{ name: n, weight: 1 }]; return commit(true); }
        const hit = mix.find(m => m.name === n); if (hit) mix = mix.filter(m => m !== hit); else mix.push({ name: n, weight: 1 });
        commit(false);
      } });
    g.grid.style.height = '216px';   // fixed, so the popover does not jump while you search
    const mixBtn = h('button', { class: 'chip' + (mixing ? ' on' : ''), type: 'button', tip: 'Scatter several blocks randomly over this part of the design',
      onclick: () => { mixing = !mixing; mixBtn.classList.toggle('on', mixing); drawMix(); } }, 'Mix several');
    pop.append(h('div', { class: 'row' }, g.search, g.orderBtn), g.chips, g.grid, h('div', { class: 'row', style: { marginTop: '8px' } }, mixBtn, text,
      allowNone && h('button', { class: 'btn sm', type: 'button', onclick: () => { mix = []; commit(true); } }, 'None'),
      h('button', { class: 'btn sm primary', type: 'button', onclick: close }, 'Done')), mixBox);
    drawMix();
    g.focusSearch();
  }, { width: 380 });
}

// ---- dropped files --------------------------------------------------------------------------------
/** Everything in a drop, folders walked: [[relativePath, File], …] */
export async function filesFromDrop(dt) {
  const out = [];
  const walk = async (entry, prefix) => {
    if (entry.isFile) { out.push([prefix + entry.name, await new Promise((ok, bad) => entry.file(ok, bad))]); return; }
    const reader = entry.createReader(); let batch;
    do { batch = await new Promise((ok, bad) => reader.readEntries(ok, bad)); for (const e of batch) await walk(e, prefix + entry.name + '/'); } while (batch.length);
  };
  const entries = [...dt.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) { for (const e of entries) await walk(e, ''); } else for (const f of dt.files) out.push([f.name, f]);
  return out;
}
/** Send files to `${base}upload` → the upload's token. onProgress(text). */
async function sendFiles(files, base, onProgress) {
  const token = Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const total = files.reduce((n, [, f]) => n + f.size, 0) || 1; let sent = 0;
  for (const [name, f] of files) {
    onProgress(`Uploading ${name} (${Math.round(100 * sent / total)}%)…`);
    await api(`${base}upload?token=${token}&name=${encodeURIComponent(name)}`, f);
    sent += f.size;
  }
  return token;
}
/** Send files to `${base}upload`, then `${base}upload/done` → its JSON (a studio's answer has
 * `parts` when the drop held several models: pass them to openParts). onProgress(text). */
export async function uploadFiles(files, base, onProgress = () => {}) {
  const token = await sendFiles(files, base, onProgress);
  onProgress('Opening…');
  return api(`${base}upload/done`, { token });
}
/** Send dropped or picked files and split them into one part per model → [{token, name}]. */
export async function uploadParts(files, onProgress = () => {}) {
  const token = await sendFiles(files, '/api/', onProgress);
  return (await api('/api/upload/split', { token })).parts;
}
/** A drop on the home screen: one model → {url} to open here; several → each opens in a new tab
 * (see openParts) → {opened, failed}. */
export async function uploadModels(files, onProgress = () => {}) {
  const token = await sendFiles(files, '/api/', onProgress);
  const { parts } = await api('/api/upload/split', { token });
  if (parts.length === 1) { onProgress('Opening…'); return api('/api/upload/done', { token: parts[0].token }); }
  return openParts(parts, onProgress);
}
/** Open each part of a split drop in a studio of its own, then in a new tab. Browsers only let a
 * page open tabs by itself when pop-ups are allowed for it; otherwise the models are listed with a
 * link each. → {opened: [{name, url}], failed: [{name, error}]} */
export async function openParts(parts, onProgress = () => {}) {
  const opened = [], failed = [];
  for (const [i, p] of parts.entries()) {
    onProgress(`Opening ${i + 1} of ${parts.length}: ${p.name}…`);
    try { opened.push({ name: p.name, url: (await api('/api/upload/done', { token: p.token })).url }); }
    catch (e) { failed.push({ name: p.name, error: String((e && e.message) || e) }); }
  }
  onProgress('');
  const blocked = opened.filter(o => !window.open(o.url, '_blank'));
  const inTabs = opened.length - blocked.length;
  if (inTabs) toast(`Opened ${inTabs} model${inTabs === 1 ? '' : 's'} in new tabs.`, { kind: 'ok' });
  if (blocked.length || failed.length) {
    const rows = h('div', { class: 'openlist' });
    for (const o of blocked) {
      const link = h('a', { class: 'btn sm primary', href: o.url, target: '_blank', onclick: () => { link.textContent = 'Opened'; link.classList.remove('primary'); } }, 'Open');
      rows.append(h('div', { class: 'openrow' }, icon('cube'), h('b', { class: 'grow ellip' }, o.name), link));
    }
    for (const f of failed) rows.append(h('div', { class: 'openrow' }, icon('warn'), h('div', { class: 'grow', style: { minWidth: 0 } },
      h('b', { class: 'ellip', style: { display: 'block' } }, f.name), h('small', { class: 'muted' }, f.error))));
    modal({ title: blocked.length ? `${opened.length} model${opened.length === 1 ? ' is' : 's are'} ready` : 'Some models could not be opened',
      body: [blocked.length ? h('p', { class: 'note' }, inTabs
        ? 'Your browser stopped the rest opening in tabs by themselves. Open each one here.'
        : 'Your browser stopped them opening in tabs by themselves. Open each one here, or allow pop-ups for this page (the icon at the right of the address bar) and next time they open by themselves.') : null, rows],
      actions: [{ label: 'Done', kind: blocked.length ? '' : 'primary' }] });
  }
  return { opened, failed };
}
/** Whole-page drop target: shows a veil while files hover, calls onFiles([[path, File]]). */
export function pageDrop(veil, onFiles) {
  let depth = 0;
  const has = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  addEventListener('dragenter', e => { if (!has(e)) return; e.preventDefault(); depth++; veil.classList.add('on'); });
  addEventListener('dragover', e => { if (has(e)) e.preventDefault(); });
  addEventListener('dragleave', e => { if (!has(e)) return; if (--depth <= 0) { depth = 0; veil.classList.remove('on'); } });
  addEventListener('drop', async e => { if (!has(e)) return; e.preventDefault(); depth = 0; veil.classList.remove('on'); onFiles(await filesFromDrop(e.dataTransfer)); });
}
export function pickFiles({ multiple = true, accept } = {}) {
  return new Promise(resolve => {
    const input = h('input', { type: 'file', multiple, accept, hidden: true });
    input.addEventListener('change', () => { resolve([...input.files].map(f => [f.name, f])); input.remove(); });
    document.body.append(input); input.click();
  });
}
export async function copyText(text, what = 'Copied') {
  try { await navigator.clipboard.writeText(text); toast(what, { kind: 'ok', ms: 1800 }); }
  catch { modal({ title: 'Copy this', size: 'wide', body: h('pre', { class: 'code' }, text), actions: [{ label: 'Close' }] }); }
}

// ---- what every export can write ------------------------------------------------------------------
export const FORMATS = [
  ['litematic', 'Litematica', '.litematic · the Litematica mod (FAWE loads it too)'],
  ['schem', 'WorldEdit / FAWE', '.schem · //schem load, then //paste'],
  ['nbt', 'Structure blocks', '.nbt · vanilla, cut into 48³ pieces'],
  ['mcfunction', 'Commands', '.mcfunction · fill commands for a datapack'],
  ['zip', 'Command blocks', '.zip · the commands in command-block chunks'],
  ['schematic', 'Legacy MCEdit', '.schematic · old ids, newer blocks become stone'],
  ['glb', '3D model', '.glb · textured mesh for Blender'],
  ['json', 'JSON', '.json · block list for your own scripts'],
];
