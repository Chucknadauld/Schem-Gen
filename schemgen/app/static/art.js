// The art studio: words in any font and/or a picture → a flat wall, floor or ceiling design.
// Shared parts (top bar, 3D view, undo, save, export, materials) are in shell.js; this file is
// the Text, Picture, Blocks and Placement tabs.
import { createStudio } from './shell.js';
import { h, clear, api, toast, fail, button, icon, blockField, blockGrid, popover, modal, niceName, parseMix, pickFiles, numberBox, fullName } from './ui.js';

const DIRS = { north: [0, 0, -1], south: [0, 0, 1], east: [1, 0, 0], west: [-1, 0, 0], northeast: [1, 0, -1], southeast: [1, 0, 1], southwest: [-1, 0, 1], northwest: [-1, 0, -1] };
const COMPASS = [['northwest', 'NW'], ['north', 'N'], ['northeast', 'NE'], ['west', 'W'], [null, ''], ['east', 'E'], ['southwest', 'SW'], ['south', 'S'], ['southeast', 'SE']];
const PLACES = [['below', 'Below the rest'], ['above', 'Above the rest'], ['left', 'Left of the rest'], ['right', 'Right of the rest'], ['over', 'On top, centred']];
const BLOCK_KEYS = ['fill', 'outline', 'shadow', 'background', 'back', 'temp', 'floor', 'image_fill', 'image_outline'];
let studio = null, showHelpers = false, helpersBtn = null;
let fontList = null, fontRows = new Map(), fontQuery = '', fontCat = 'all', fontText = null, fontTimer = 0, fontNow = null;
let textsBox = null, textCards = [], picGrid = null, picNote = null;
let sizeNote = null, heightF = null, widthF = null, lettersBox = null, lettersKey = '', picBox = null, compass = null, facingLabel = null, splitF = null;
const fields = {};   // key → blockField

function faceDir() {   // the side the design is read from
  const s = studio && studio.S; if (!s) return 'iso';
  if (s.orientation === 'flat') return s.view_from === 'below' ? 'bottom' : 'top';
  if (s.corner) return { nw: [1, 0, 1], ne: [-1, 0, 1], se: [-1, 0, -1], sw: [1, 0, -1] }[s.corner] || 'iso';
  return DIRS[s.facing] || 'iso';
}

await createStudio({
  init: s => { studio = s; },
  kind: 'art',
  snaps: [[faceDir, 'Face on', 'Straight at the design from the side it is read from'], ['iso', '3D', 'Three-quarter view'], ['top', 'Top', 'Straight down'], ['bottom', 'Bottom', 'Straight up from below'],
    ['north', 'N', 'From the north, looking south'], ['south', 'S', 'From the south'], ['east', 'E', 'From the east'], ['west', 'W', 'From the west']],
  firstView: faceDir,
  viewKey: s => { const x = s.S || {}; return [x.orientation, x.facing, x.corner, x.view_from, s.state.project].join('|'); },
  blocksUrl: () => 'api/blocks?design=' + (showHelpers ? '0' : '1'),
  tabs: [
    { id: 'text', label: 'Text', ic: 'text', tip: 'The words, their font and size', build: buildText },
    { id: 'picture', label: 'Picture', ic: 'image', tip: 'A picture, on its own or behind the text', build: buildPicture },
    { id: 'blocks', label: 'Blocks', ic: 'grid', tip: 'What the letters, outline, shadow and background are made of', build: buildBlocks },
    { id: 'place', label: 'Placement', ic: 'cube', tip: 'Wall or floor, which way it faces, world-border helpers', build: buildPlace },
    { id: 'materials', label: 'Materials', ic: 'layers', tip: 'What you need to gather' },
  ],
  title: st => st.project || st.name || 'New design',
  nameKey: () => '',
  defaultName: st => st.name || 'design',
  subtitle: st => { const i = st.info || {}; return i.size ? `design ${i.size[0]} × ${i.size[1]}` + (i.font ? ` · ${i.font.replace(/\.[^.]+$/, '')}` : '') : ''; },
  viewMessage: st => (st.error && !st.dims ? errorNode(st.error) : null),
  beforeChange(patch, s) {   // switching what is locked keeps the size the design has now
    const sz = (s.state.info || {}).size;
    if (('size_by' in patch || 'stretch' in patch) && sz) return { width: sz[0], height: sz[1], ...patch };
    return patch;
  },
  onChange(patch) {
    if ('text' in patch) { refreshFonts(); drawLetters(); }
    if ('letter_blocks' in patch || 'letter_outlines' in patch) drawLetters(true);
    if (BLOCK_KEYS.some(k => k in patch)) drawFields();
    if ('font' in patch) drawFontSel();
    if ('orientation' in patch || 'facing' in patch || 'corner' in patch) drawPlace();
    if ('image' in patch) drawPicture();
    if ('texts' in patch) drawTexts();
    if ('image_blocks' in patch) drawPicBlocks();
  },
  onAdopt() { drawFields(); drawLetters(true); drawFontSel(); refreshFonts(); drawPlace(); drawPicture(); drawTexts(true); drawPicBlocks(); },
  onState,
  onFiles: files => { const img = files.find(([n]) => /\.(png|jpe?g|gif|webp|bmp)$/i.test(n)); if (img) sendPicture(img[1]); else toast('Drop a picture (PNG or JPG) here. 3D models open from the home screen.', { kind: 'err' }); },
  dropLabel: 'Drop a picture to use it',
});
window.__sgReady = true;

let errKey = null, errEl = null;
function errorNode(text) { if (text !== errKey) { errKey = text; errEl = h('div', null, h('h2', null, 'This design cannot be built yet'), h('p', { class: 'muted' }, text)); } return errEl; }

function onState(st, fresh) {
  const i = st.info || {};
  if (sizeNote) sizeNote.textContent = i.size ? `The design comes out ${i.size[0]} wide × ${i.size[1]} tall` + (i.text_size ? ` (the text alone is ${i.text_size[0]} × ${i.text_size[1]})` : '') : '';
  if (splitF && i.size) splitF.setMax(i.size[0]);
  if (fresh && studio.form) studio.form.sync();   // the locked size box shows the size that came out
  if (helpersBtn) { studio.viewExtras.hidden = !st.has_helpers; helpersBtn.classList.toggle('on', showHelpers); }
}

// ---- Text -------------------------------------------------------------------------------------
function buildText(pane, s) {
  const f = s.form;
  sizeNote = h('div', { class: 'sub' });
  const locked = (key, idx) => {   // the size that follows shows what came out; the one you set shows your number
    const def = { key, label: key === 'height' ? 'Height' : 'Width', min: 1, max: key === 'height' ? 4000 : 10000, unit: 'blocks',
      enabled: x => !!x.stretch || x.size_by === key, help: 'The whole design, outline included.' };
    const row = f.number(def), base = def.show;
    def.show = (v, x) => { const sz = (studio.state.info || {}).size; base(def.enabled(x) || !sz ? v : sz[idx]); };
    return [def, row];
  };
  let hRow, wRow; [heightF, hRow] = locked('height', 1); [widthF, wRow] = locked('width', 0);
  const fontSearch = h('input', { type: 'search', class: 'grow', placeholder: 'Find a font…', oninput: () => { fontQuery = fontSearch.value.trim().toLowerCase(); filterFonts(); } });
  const cats = h('div', { class: 'row wrap', style: { gap: '4px', margin: '6px 0' } });
  const catNames = ['all', ...new Set(s.cat.fonts.map(x => x.category))];
  const catBtns = catNames.map(c => { const b = h('button', { class: 'chip' + (c === 'all' ? ' on' : ''), type: 'button', onclick: () => { fontCat = c; catBtns.forEach(x => x.classList.toggle('on', x === b)); filterFonts(); } }, c === 'all' ? 'All' : c); cats.append(b); return b; });
  fontList = h('div', { class: 'fontlist', style: { height: '300px' } });
  fontNow = h('b');
  for (const font of s.cat.fonts) {
    const img = h('img', { loading: 'lazy', alt: font.name });
    const row = h('button', { class: 'fontrow', type: 'button', onclick: () => { s.change({ font: font.name }); drawFontSel(); } }, h('small', null, h('span', null, font.name), h('span', null, '· ' + font.category)), img);
    fontRows.set(font.name, { row, img, font }); fontList.append(row);
  }
  pane.append(
    h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'Words')),
      f.text({ key: 'text', bare: true, rows: 2, placeholder: 'Type your words (press Enter for another line)', wait: 200 })),
    f.group('Size', () => [
      f.seg({ key: 'size_by', label: 'Set the', options: [['height', 'Height'], ['width', 'Width']], enabled: x => !x.stretch, help: 'Choose one; the other follows the shape of the text so nothing is squashed.' }),
      hRow, wRow, sizeNote,
      f.toggle({ key: 'stretch', label: 'Stretch to exactly this width and height', help: 'Uses both numbers and stretches the design to fit them.' }),
    ], { auto: artAuto('size') }),
    h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'Font'), h('span', { class: 'muted' }, fontNow)),
      h('div', { class: 'row' }, fontSearch), cats, fontList,
      h('p', { class: 'note' }, 'Each row is your own text in that font. To add fonts, put .ttf files in ', h('code', null, s.cat.fonts_dir), ' or run ', h('code', null, 'schemgen fonts install NAME'), '.')),
    f.group('Letter shape', () => [
      f.slider({ key: 'weight', label: 'Boldness', min: 0.05, max: 0.95, step: 0.01, view: v => +(1 - v).toFixed(2), model: v => +(1 - v).toFixed(2),
        help: 'How much of each letter’s edge counts as ink. Higher gives thicker, bolder letters.' }),
      f.slider({ key: 'letter_spacing', label: 'Letter gap', min: -10, max: 30, step: 1, unit: 'blocks', help: 'Extra blocks between letters. Negative pulls them together.' }),
      f.slider({ key: 'line_spacing', label: 'Line gap', min: 0.5, max: 2.5, step: 0.05, help: 'Distance between lines of text (1 = the font’s normal spacing).' }),
      f.seg({ key: 'align', label: 'Line up', options: [['left', 'Left'], ['center', 'Centre'], ['right', 'Right']], help: 'For text with several lines.' }),
    ], { auto: artAuto('letter_shape') }),
    buildTexts(s));
  refreshFonts(); drawFontSel();
}

// ---- More text: extra words, each with its own font, size, blocks and place ---------------------
function buildTexts(s) {
  textsBox = h('div', { style: { display: 'grid', gap: '10px' } });
  const add = button('Add text', { ic: 'plus', cls: 'sm', onclick: () => {
    const list = [...(studio.S.texts || [])];
    list.push({ text: 'More words', height: Math.max(5, Math.round((+studio.S.height || 30) / 3)), place: 'below', gap: 2, offset: [0, 0] });
    studio.change({ texts: list }); drawTexts(true);
  } });
  drawTexts(true);
  return h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'More text')),
    h('p', { class: 'note' }, 'Extra words in the same build, each with its own font, size, blocks and place. Each one goes next to everything above it in this list; then you can move it.'),
    textsBox, h('div', { class: 'row', style: { marginTop: '8px' } }, add));
}
function setText(i, patch) {   // change one extra text
  const list = (studio.S.texts || []).map(t => ({ ...t }));
  if (!list[i]) return;
  Object.assign(list[i], patch);
  studio.change({ texts: list });
}
function textRow(label, ctl, help) {
  return h('div', { class: 'field' }, h('label', null, h('span', null, label)), h('div', { class: 'ctl' }, ctl), h('div', { class: 'end' }), help && h('div', { class: 'sub' }, help));
}
function textCard(i) {
  const words = h('textarea', { rows: 2, placeholder: 'Words (Enter for another line)', spellcheck: 'false', style: { width: '100%' } });
  let t = 0;
  const commit = () => { clearTimeout(t); t = 0; setText(i, { text: words.value }); };
  words.addEventListener('input', () => { clearTimeout(t); t = setTimeout(commit, 250); });
  words.addEventListener('change', commit);
  const font = h('select', { class: 'grow', onchange: () => setText(i, { font: font.value }) },
    h('option', { value: '' }, 'Same as the main text'), ...studio.cat.fonts.map(x => h('option', { value: x.name }, x.name)));
  const num = (key, opts, idx) => {
    const box = numberBox({ boxed: true, step: 1, ...opts, onchange: v => {
      if (idx == null) return setText(i, { [key]: v });
      const cur = [...((studio.S.texts[i] || {})[key] || [0, 0])]; cur[idx] = v; setText(i, { [key]: cur });
    } });
    return box;
  };
  const height = num('height', { min: 1, max: 4000, unit: 'blocks' }), gap = num('gap', { min: -500, max: 500, unit: 'blocks' });
  const dx = num('offset', { min: -4000, max: 4000, unit: 'blocks' }, 0), dy = num('offset', { min: -4000, max: 4000, unit: 'blocks' }, 1);
  const ow = num('outline_width', { min: -1, max: 50, unit: 'blocks' });
  const place = h('select', { class: 'grow', onchange: () => { setText(i, { place: place.value }); drawTexts(); } }, ...PLACES.map(([v, l]) => h('option', { value: v }, l)));
  const fill = blockField({ blocks: studio.blocks, placeholder: 'Same as the main letters', onChange: v => setText(i, { fill: v }) });
  const outline = blockField({ blocks: studio.blocks, placeholder: 'Same as the main outline', onChange: v => setText(i, { outline: v }) });
  const remove = button('', { cls: 'icon sm', ic: 'trash', tip: 'Remove this text', onclick: () => {
    const list = [...(studio.S.texts || [])]; list.splice(i, 1); studio.change({ texts: list }); drawTexts(true);
  } });
  const up = button('', { cls: 'icon sm', ic: 'up', tip: 'Move up the list (it is placed earlier)', onclick: () => {
    const list = [...(studio.S.texts || [])]; if (i < 1) return; [list[i - 1], list[i]] = [list[i], list[i - 1]]; studio.change({ texts: list }); drawTexts(true);
  } });
  const el = h('div', { class: 'callout', style: { display: 'block', margin: 0 } },
    h('div', { class: 'row', style: { marginBottom: '6px' } }, h('b', { class: 'grow' }, `Text ${i + 2}`), i > 0 ? up : null, remove),
    words,
    textRow('Font', font),
    textRow('Height', height.el, null),
    textRow('Goes', place),
    textRow('Gap', gap.el),
    textRow('Move right', dx.el),
    textRow('Move down', dy.el),
    textRow('Made of', fill.el),
    textRow('Outline', outline.el),
    textRow('Outline width', ow.el, '−1 = the same width as the main text.'));
  const show = item => {
    if (document.activeElement !== words && !t) words.value = item.text || '';
    font.value = item.font || '';
    height.set(item.height || Math.max(3, Math.round((+studio.S.height || 30) / 3)));
    gap.set(item.gap ?? 2);
    const off = item.offset || [0, 0]; dx.set(off[0] || 0); dy.set(off[1] || 0);
    ow.set(item.outline_width ?? -1);
    place.value = item.place || 'below';
    gap.setDisabled((item.place || 'below') === 'over');
    fill.set(item.fill || ''); outline.set(item.outline || '');
  };
  return { el, show };
}
function drawTexts(force) {
  if (!textsBox || !studio.S) return;
  const list = studio.S.texts || [];
  if (force || list.length !== textCards.length) {
    clear(textsBox);
    textCards = list.map((_, i) => textCard(i));
    for (const c of textCards) textsBox.append(c.el);
  }
  list.forEach((item, i) => textCards[i].show(typeof item === 'string' ? { text: item } : item));
}
const sampleText = () => (((studio.S && studio.S.text) || 'Schem Gen').split('\n')[0].trim() || 'Schem Gen').slice(0, 40);
function refreshFonts() {   // every row redraws with the words being typed (only the rows in view are fetched)
  clearTimeout(fontTimer);
  fontTimer = setTimeout(() => {
    const t = sampleText(); if (t === fontText || !fontRows.size) return; fontText = t;
    for (const { img, font } of fontRows.values()) img.src = `api/font.png?name=${encodeURIComponent(font.name)}&text=${encodeURIComponent(t)}`;
  }, 350);
}
function filterFonts() { for (const { row, font } of fontRows.values()) row.hidden = !((fontCat === 'all' || font.category === fontCat) && (!fontQuery || font.name.toLowerCase().includes(fontQuery))); }
function drawFontSel() {
  if (!fontNow || !studio.S) return;
  fontNow.textContent = studio.S.font;
  for (const [name, { row }] of fontRows) row.classList.toggle('on', name.toLowerCase() === String(studio.S.font).toLowerCase());
}

// ---- Picture ----------------------------------------------------------------------------------
function buildPicture(pane, s) {
  const f = s.form;
  picBox = h('div');
  const colour = x => !!x.image && x.image_mode === 'colour';
  const both = x => !!x.image && !!(x.text || '').trim();
  pane.append(
    h('section', { class: 'group' }, h('div', { class: 'gh' }, h('h3', null, 'Picture')), picBox,
      f.text({ key: 'image', label: 'Or a file path', placeholder: '/path/to/picture.png', wait: 600, help: 'Type the path of a picture on this computer instead of dropping it.' })),
    f.group('How it is used', () => [
      f.seg({ key: 'image_mode', label: 'Turn it into', options: [['colour', 'Colours', 'Each pixel becomes the closest block from the palette'], ['stencil', 'Stencil', 'Dark pixels become the letters block, like a stamp']], enabled: x => !!x.image }),
      f.slider({ key: 'image_threshold', label: 'Ink cut-off', min: 0.02, max: 0.98, step: 0.01, visible: x => x.image_mode === 'stencil', enabled: x => !!x.image, help: 'Pixels darker than this become blocks.' }),
      f.toggle({ key: 'image_invert', label: 'Use the light parts instead', visible: x => x.image_mode === 'stencil', enabled: x => !!x.image }),
      f.number({ key: 'image_size', label: 'Picture size', min: 0, max: 2000, unit: 'blocks', enabled: x => !!x.image, help: 'Size of the picture along the side you set on the Text tab. 0 = the same as the design.' }),
    ], { auto: artAuto('stencil') }),
    f.group('Where the picture and text go', () => [
      f.select({ key: 'image_place', label: 'Picture goes', options: [['behind', 'Behind the text'], ['left', 'Left of the text'], ['right', 'Right of the text'], ['above', 'Above the text'], ['below', 'Below the text']], enabled: both,
        help: 'Where the picture sits next to the main text: behind it, or beside it on one side.' }),
      f.number({ key: 'image_gap', label: 'Gap', min: -500, max: 500, unit: 'blocks', enabled: x => both(x) && x.image_place !== 'behind', help: 'Blocks between the picture and the text.' }),
      f.number({ key: 'image_offset', index: 0, label: 'Move picture right', min: -4000, max: 4000, unit: 'blocks', enabled: x => !!x.image }),
      f.number({ key: 'image_offset', index: 1, label: 'Move picture down', min: -4000, max: 4000, unit: 'blocks', enabled: x => !!x.image }),
      f.number({ key: 'text_offset', index: 0, label: 'Move text right', min: -4000, max: 4000, unit: 'blocks', enabled: x => !!(x.text || '').trim() }),
      f.number({ key: 'text_offset', index: 1, label: 'Move text down', min: -4000, max: 4000, unit: 'blocks', enabled: x => !!(x.text || '').trim() }),
    ], { note: 'Negative numbers move left or up. Extra texts (Text tab, “More text”) have their own places.' }),
    f.group('Stencil blocks', () => [
      blockRow(s, 'image_fill', 'Made of', 'The block the stencil picture is built from.', 'Same as the letters', true, { enabled: x => !!x.image && x.image_mode === 'stencil' }),
      blockRow(s, 'image_outline', 'Outline', 'A border around the picture.', 'Same as the letters', true, { enabled: x => !!x.image }),
      f.number({ key: 'image_outline_width', label: 'Outline width', min: -1, max: 50, unit: 'blocks', enabled: x => !!x.image, help: '−1 = the same width as the letters’ outline. 0 = no outline on the picture.' }),
    ], { note: 'The outline also applies to a coloured picture.' }),
    f.group('Picture colours', () => [
      f.select({ key: 'palette', label: 'Palette', enabled: x => colour(x) && !(x.image_blocks || []).length, help: 'The blocks a coloured picture may use, unless you choose your own below.',
        options: [{ group: 'Your palettes', options: s.cat.palettes.filter(p => p.yours).map(p => [p.name, p.name]) }, { group: 'Built in', options: s.cat.palettes.filter(p => !p.yours).map(p => [p.name, p.name]) }].filter(g => g.options.length) }),
      buildPicBlocks(s),
      f.slider({ key: 'auto_tone', label: 'Auto tone', min: 0, max: 100, step: 5, off: 0, unit: '%', view: v => Math.round(100 * v), model: v => v / 100, enabled: colour,
        help: 'Brightens a dull or dark picture and spreads its shadows and highlights, without washing skin out or changing any colour. 0 = off.' }),
      f.slider({ key: 'quantise', label: 'Colour steps', min: 0, max: 64, step: 1, off: 0, enabled: colour, help: 'Rounds each colour before matching. Lower is flatter; 0 turns rounding off.' }),
      f.seg({ key: 'dither_mode', label: 'Dithering', options: [['off', 'Off'], ['ordered', 'Pattern'], ['random', 'Random']], enabled: colour, help: 'Mixes neighbouring blocks so in-between colours look right from a distance.' }),
      f.slider({ key: 'dither_magnitude', label: 'Dither strength', min: 0, max: 64, step: 1, enabled: x => colour(x) && x.dither_mode !== 'off' }),
      f.slider({ key: 'smoothness', label: 'Calm textures', min: 0, max: 2, step: 0.01, enabled: colour, help: 'Higher prefers even-looking blocks over busy ones.' }),
    ], { note: 'Only for a picture turned into coloured blocks.', auto: artAuto('colours') }));
  drawPicture();
}
function drawPicture() {
  if (!picBox || !studio.S) return;
  clear(picBox);
  const img = studio.S.image;
  if (img) picBox.append(h('div', { class: 'picthumb' }, h('img', { src: 'api/image?t=' + encodeURIComponent(img), alt: '' }),
    h('span', { class: 'grow ellip', tip: img }, String(img).split(/[\\/]/).pop()),
    button('Change', { cls: 'sm', onclick: choosePicture }), button('Remove', { cls: 'sm danger', onclick: () => { studio.change({ image: '' }); studio.form.sync(); } })));
  else picBox.append(h('div', { class: 'dropbox', onclick: choosePicture }, icon('image'), h('div', null, h('b', null, 'Drop a picture anywhere on this page'), h('div', null, 'or click to choose a PNG or JPG'))));
}
// The blocks a coloured picture may use: a palette, or blocks picked one by one
function picSet() { return new Set((studio.S.image_blocks || []).map(fullName)); }
function setPicBlocks(set) { studio.change({ image_blocks: [...set] }); studio.form.sync(); drawPicBlocks(); }
function buildPicBlocks(s) {
  picNote = h('div', { class: 'note' });
  picGrid = blockGrid({ blocks: s.blocks, mode: 'toggle', isOn: n => picSet().has(n),
    onClick: n => { const set = picSet(); if (set.has(n)) set.delete(n); else set.add(n); setPicBlocks(set); } });
  picGrid.grid.style.height = '220px';
  const paste = () => {
    const box = h('textarea', { rows: 8, placeholder: 'stone\noak_planks, white_wool\nminecraft:obsidian', spellcheck: 'false' });
    const use = replace => () => {
      const names = box.value.split(/[\s,]+/).filter(Boolean).map(fullName), known = names.filter(n => studio.blocks.has(n));
      if (!known.length) { toast('None of those are blocks this atlas knows', { kind: 'err' }); return true; }
      const set = replace ? new Set() : picSet(); for (const n of known) set.add(n);
      setPicBlocks(set);
      toast(`${known.length} block${known.length === 1 ? '' : 's'} for the picture` + (names.length > known.length ? `; ${names.length - known.length} not recognised` : ''), { kind: 'ok' });
    };
    modal({ title: 'Blocks for the picture', body: [h('p', { class: 'note' }, 'Block names separated by spaces, commas or new lines. “minecraft:” is optional.'), box],
      actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Add these', run: use(false) }, { label: 'Use only these', kind: 'primary', run: use(true) }] });
  };
  const usedNow = () => {   // the blocks the picture uses right now (palette matches), as a starting point
    const text = new Set(BLOCK_KEYS.flatMap(k => parseMix(studio.S[k]).map(m => m.name)));
    const used = (studio.state.report || []).map(r => r.id).filter(n => !text.has(n) && studio.blocks.has(n));
    if (!used.length) { toast('The picture does not use any blocks yet', { kind: 'err' }); return; }
    setPicBlocks(new Set(used));
  };
  const el = h('div', { style: { display: 'grid', gap: '6px' } },
    h('b', null, 'Or choose the blocks yourself'),
    h('div', { class: 'row wrap', style: { gap: '4px' } },
      button('Start from what it uses', { cls: 'sm', tip: 'Pick the blocks the picture is made of now, then switch some off', onclick: usedNow }),
      button('Paste…', { cls: 'sm', ic: 'paste', onclick: paste }),
      button('Use the palette', { cls: 'sm', tip: 'Forget the blocks picked here', onclick: () => setPicBlocks(new Set()) })),
    picNote, h('div', { class: 'row' }, picGrid.search, picGrid.orderBtn), picGrid.chips, picGrid.grid);
  drawPicBlocks();
  return el;
}
function drawPicBlocks() {
  if (!picGrid || !studio.S) return;
  const n = (studio.S.image_blocks || []).length;
  picNote.textContent = n ? `The picture uses only the ${n} block${n === 1 ? '' : 's'} switched on below (the palette is ignored).`
    : `Nothing picked: the picture uses the “${studio.S.palette}” palette. Click blocks below to use only those instead.`;
  picGrid.draw();
}

async function choosePicture() { const files = await pickFiles({ multiple: false, accept: 'image/*' }); if (files.length) sendPicture(files[0][1]); }
function sendPicture(file) {
  const r = new FileReader();
  r.onload = async () => {
    try { const res = await api('api/image', { name: file.name, data: r.result }); studio.S = { ...studio.S, image: res.path }; studio.form.sync(); drawPicture(); studio.tabs.show('picture'); toast('Picture added', { kind: 'ok', ms: 1800 }); }
    catch (e) { fail(e); }
  };
  r.readAsDataURL(file);
}

// ---- Blocks -----------------------------------------------------------------------------------
function blockRow(s, key, label, help, placeholder = 'None', allowNone = true, extra = {}) {
  const bf = blockField({ blocks: s.blocks, placeholder, allowNone, onChange: v => s.change({ [key]: v }) });
  fields[key] = bf;
  return s.form.custom({ key, label, help, el: bf.el, show: v => bf.set(v), ...extra });
}
function drawFields() { if (!studio.S) return; for (const [k, bf] of Object.entries(fields)) bf.set(studio.S[k]); }
function buildBlocks(pane, s) {
  const f = s.form;
  lettersBox = h('div', { class: 'letters' });
  const pattern = (key, label, ph) => f.text({ key, label, placeholder: ph, wait: 500,
    help: 'Blocks separated by |, repeating along the text. Leave an entry empty to use the normal block for that letter.',
    parse: t => { const list = t.split('|').map(x => x.trim()); return list.some(Boolean) ? list : []; }, format: v => (v || []).join(' | ') });
  pane.append(
    f.group('Letters', () => [
      blockRow(s, 'fill', 'Made of', 'The block the letters are built from. “Mix several” scatters more than one block.', 'Pick a block', false),
      blockRow(s, 'outline', 'Outline', 'A border around every letter. Needs a width.'),
      f.number({ key: 'outline_width', label: 'Outline width', min: 0, max: 50, unit: 'blocks', enabled: x => !!x.outline }),
      f.seg({ key: 'outline_mode', label: 'Outline goes', options: [['outside', 'Outside', 'The letters grow by the outline'], ['inside', 'Inside', 'The outline eats into the letters']], enabled: x => !!x.outline && x.outline_width > 0 }),
    ], { auto: artAuto('letters') }),
    f.group('A different block per letter', () => [
      h('p', { class: 'note' }, 'Click a letter to give it its own block or outline.'), lettersBox,
      pattern('letter_blocks', 'Repeat blocks', 'obsidian | gold_block'), pattern('letter_outlines', 'Repeat outlines', 'red_wool | blue_wool'),
    ], { id: 'art-letters', collapsed: false }),
    f.group('Shadow and background', () => [
      blockRow(s, 'shadow', 'Drop shadow', 'A copy of the letters behind them, shifted over.'),
      f.number({ key: 'shadow_offset', index: 0, label: 'Shadow right', min: -200, max: 200, unit: 'blocks', enabled: x => !!x.shadow }),
      f.number({ key: 'shadow_offset', index: 1, label: 'Shadow down', min: -200, max: 200, unit: 'blocks', enabled: x => !!x.shadow }),
      blockRow(s, 'background', 'Background', 'A solid rectangle behind everything.'),
      f.number({ key: 'padding', label: 'Margin', min: 0, max: 500, unit: 'blocks', enabled: x => !!x.background, help: 'Extra background around the design.' }),
    ], { auto: artAuto('shadow') }),
    f.group('Thickness', () => [
      f.number({ key: 'depth', label: 'Layers thick', min: 1, max: 64, help: '1 is a single sheet of blocks.' }),
      blockRow(s, 'back', 'Layers behind', 'What the layers behind the front one are made of.', 'Same as the front', true, { enabled: x => x.depth > 1 }),
      f.number({ key: 'seed', label: 'Mix pattern', min: 0, max: 99999, help: 'Changes how mixed blocks are scattered.',
        after: button('Shuffle', { cls: 'sm', onclick: () => { s.change({ seed: Math.floor(Math.random() * 99999) }); f.sync(); } }) }),
    ]));
  drawFields(); drawLetters(true);
}
function drawLetters(force) {
  if (!lettersBox || !studio.S) return;
  const S = studio.S, chars = [...(S.text || '')].filter(c => !/\s/.test(c)), lb = S.letter_blocks || [], lo = S.letter_outlines || [];
  const key = JSON.stringify([chars, lb, lo]); if (key === lettersKey && !force) return; lettersKey = key;
  clear(lettersBox);
  if (!chars.length) { lettersBox.append(h('span', { class: 'muted' }, 'Type some text first.')); return; }
  const at = (list, i) => (list.length ? (list[i % list.length] || '') : '');
  chars.forEach((ch, i) => {
    const fillB = at(lb, i), outB = at(lo, i);
    const tile = h('button', { class: 'letter' + (fillB || outB ? ' set' : ''), type: 'button', tip: `Letter ${i + 1}: ` + (fillB ? niceName(parseMix(fillB)[0].name) : 'normal block') + (outB ? `, outline ${niceName(parseMix(outB)[0].name)}` : '') },
      h('b', null, ch), h('span', { class: 'pair' }, studio.blocks.swatch(fillB ? parseMix(fillB)[0].name : '', 18, 's18'), studio.blocks.swatch(outB ? parseMix(outB)[0].name : '', 18, 's18')));
    tile.addEventListener('click', () => letterPopover(tile, i, chars.length));
    lettersBox.append(tile);
  });
}
function letterPopover(anchor, i, count) {   // one entry per letter; trailing blanks are dropped
  const setAt = (key, value) => {
    const cur = studio.S[key] || [], list = Array.from({ length: Math.max(count, cur.length ? count : 0) }, (_, j) => (cur.length ? (cur[j % cur.length] || '') : ''));
    list[i] = value; while (list.length && !list[list.length - 1]) list.pop();
    studio.change({ [key]: list }); studio.form.sync(); drawLetters(true);
  };
  const at = key => { const cur = studio.S[key] || []; return cur.length ? (cur[i % cur.length] || '') : ''; };
  popover(anchor, pop => {
    const a = blockField({ blocks: studio.blocks, placeholder: 'Normal block', onChange: v => setAt('letter_blocks', v) }); a.set(at('letter_blocks'));
    const b = blockField({ blocks: studio.blocks, placeholder: 'Normal outline', onChange: v => setAt('letter_outlines', v) }); b.set(at('letter_outlines'));
    pop.append(h('div', { style: { padding: '6px', display: 'grid', gap: '8px' } }, h('b', null, `Letter ${i + 1}`),
      h('div', { class: 'row' }, h('span', { class: 'muted', style: { width: '54px' } }, 'Block'), a.el), h('div', { class: 'row' }, h('span', { class: 'muted', style: { width: '54px' } }, 'Outline'), b.el)));
  }, { width: 300 });
}

// ---- Placement --------------------------------------------------------------------------------
function buildPlace(pane, s) {
  const f = s.form;
  compass = h('div', { class: 'compass' });
  for (const [dir, lab] of COMPASS) {
    if (!dir) { compass.append(h('span', { class: 'mid' }, '●')); continue; }
    const b = h('button', { type: 'button', tip: dir.replace(/(north|south)(east|west)/, '$1-$2'), onclick: () => { s.change({ facing: dir }); drawPlace(); } }, lab); b.dataset.dir = dir; compass.append(b);
  }
  facingLabel = h('span');
  const wall = x => x.orientation !== 'flat';
  const splitDef = { key: 'split', label: 'Turn the corner at', min: -1, max: 200, step: 1, unit: 'col', off: -1, visible: x => wall(x) && !!x.corner,
    help: 'The column where the second wall starts. −1 puts the corner in the middle.' };
  const splitRow = f.slider(splitDef);
  splitF = { setMax(n) { const r = splitRow.querySelector('input[type=range]'); if (r && +r.max !== n) { r.max = n; f.sync(); } } };
  helpersBtn = h('button', { type: 'button', tip: 'The temp layer and floor strip hide the design from the front, exactly as they will in the game. Turn this off to look at the design itself.',
    onclick: () => { showHelpers = !showHelpers; helpersBtn.classList.toggle('on', showHelpers); studio.reloadBlocks(); } }, icon('layers'), 'Temp layer + floor');
  s.viewExtras.append(helpersBtn);
  pane.append(
    f.group('Where it goes', () => [
      f.seg({ key: 'orientation', label: 'Build it as a', options: [['wall', 'Wall'], ['flat', 'Floor or ceiling']] }),
      f.custom({ key: 'facing', label: 'Faces', el: h('div', { class: 'row' }, compass, h('div', { class: 'muted', style: { fontSize: '12px', lineHeight: '1.35' } }, facingLabel)), cls: 'stack',
        help: 'For a wall: the way its front points, toward whoever reads it (a wall on the west world border faces east). For a floor or ceiling: where the top of the text points.' }),
      f.seg({ key: 'view_from', label: 'Read from', options: [['above', 'Above (floor)'], ['below', 'Below (ceiling)']], visible: x => !wall(x), help: 'A ceiling piece is mirrored so it reads the right way round from underneath.' }),
      f.toggle({ key: 'diagonal_compensate', label: 'Squash to look right on a diagonal', visible: x => wall(x) && !x.corner && /east|west/.test(x.facing) && /north|south/.test(x.facing),
        help: 'A diagonal wall is a staircase, so each column looks 1.41 blocks wide head-on. This narrows the design to make up for it.' }),
    ]),
    f.group('Around a world-border corner', () => [
      f.seg({ key: 'corner', label: 'Wrap around', options: [['', 'No'], ['nw', 'NW'], ['ne', 'NE'], ['se', 'SE'], ['sw', 'SW']], enabled: wall, help: 'Bends the design around that corner: the first part goes on the wall you read first.' }),
      splitRow,
    ]),
    f.group('Printing behind the world border', () => [
      blockRow(s, 'temp', 'Temp layer', 'One of these directly in front of every design block, so the design can be printed from behind the border. Netherrack is the usual choice.', 'None', true, { enabled: wall }),
      blockRow(s, 'floor', 'Floor strip', 'A strip under the temp layer to stand on.', 'None', true, { enabled: wall }),
      f.number({ key: 'floor_depth', label: 'Floor reaches', min: 1, max: 64, unit: 'blocks', enabled: x => wall(x) && !!x.floor, help: 'How far the floor strip comes toward you.' }),
    ], { note: 'Only for walls. Use “Temp layer + floor” under the 3D view to show or hide them.' }));
  drawPlace();
}
function drawPlace() {
  if (!compass || !studio.S) return;
  const S = studio.S, wall = S.orientation !== 'flat', corner = wall && !!S.corner;
  for (const b of compass.querySelectorAll('button')) { b.classList.toggle('on', b.dataset.dir === S.facing); b.disabled = corner; }
  compass.style.opacity = corner ? 0.45 : 1;
  facingLabel.textContent = corner ? 'Set by the corner you picked below.' : wall ? `The front points ${S.facing}. Stand to the ${S.facing} of it to read it.` : `The top of the text points ${S.facing}.`;
}

// ---- Auto buttons ------------------------------------------------------------------------------
function artAuto(group) {
  return async () => {
    try {
      await studio.flush();
      const r = await api('api/auto', { group });
      if (Object.keys(r.patch).length) { studio.change(r.patch); studio.form.sync(); }
      toast(r.note, { kind: 'ok', action: Object.keys(r.patch).length ? { label: 'Undo', run: () => studio.undo() } : null });
    } catch (e) { fail(e); }
  };
}
