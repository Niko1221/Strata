// 0.2.35 NemoChonk-Nano-95B-A7B in the REAL catalog of Control (terminal/tools/strata_mcp.py): the row of every size, and `offered: false` + `offered_note` on a computer whose backend this release ships
// no engine for (nemochonk_family.SHIPPED_BACKENDS). Fixture rows below are shaped exactly as nemochonk_fit_row writes them (tests compare the key list with the Python source).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { engineRefusal, markEngine } from '../server/engine-version.mjs';
import { markPictures } from '../server/native-vision.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-nemochonk-cat-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');
const mcp = readFileSync(join(root, '..', '..', 'terminal', 'tools', 'strata_mcp.py'), 'utf8');

const NOTE = 'NemoChonk-Nano-95B-A7B has no engine for an AMD card on windows-x86_64 in this release yet: it runs on an NVIDIA card on Windows or Linux.';
/** one row as nemochonk_fit_row writes it */
const row = (over = {}) => ({ tier: 'B', tier_word: 'hybrid', placement: { vram_gb: 7.4, ram_gb: 40.1, ssd_gb: 0 }, mode: 'ram_vram_zero_ssd', words: 'hot experts on the card, the rest in RAM', recommended: true, unified: false, context: 131072,
  warnings: [], feasible: true, need_more_gb: 0, vision: true, dmtp5: true, kv: 'bf16', elastic: false, resident_pct: 38, backend: 'cuda', mac: false, no_card: false, cards: 1, shipped: true, backend_words: null,
  vision_words: 'Pictures: read on the processor (needs ~1.6 GiB RAM)', vision_device: 'cpu', vision_ram_gib: 1.62, drafting_words: null, ...over });
const size = (model, over = {}, nemo = {}) => ({ id: `nemochonk-${model.toLowerCase()}`, model, about: '', download_gb: model === 'Ultra' ? 50.7 : 38.2, ram_needed_gb: 16, experts_gb: 40, memory_gb: 50, fit_gb: 50, on_this_pc: null, installed: false, images: true, nemochonk: row(nemo), ...over });
const family = sizes => ({ family: 'nemochonk', title: 'NemoChonk-Nano-95B-A7B', about: '', experimental: false, images: true, sizes });
const offered = family([size('Ultra'), size('Compact', {}, { recommended: false, tier: 'C', mode: 'cross_tier_ssd' })]);
const blocked = family([size('Ultra', { offered: false, offered_note: NOTE }, { shipped: false, backend_words: NOTE, backend: 'hip' }), size('Compact', { offered: false, offered_note: NOTE }, { shipped: false, backend_words: NOTE, backend: 'hip' })]);

test('the row keys of the app are the keys strata_mcp.py writes, and the size carries offered / offered_note beside it', async () => {
  const { NEMOCHONK_ROW_KEYS } = await bundle('./src/lib/nemochonk-catalog');
  const block = mcp.slice(mcp.indexOf('def nemochonk_fit_row'), mcp.indexOf('def nemochonk_size')).split('return {')[1];
  const flat = block.replace(/"placement": \{[^}]*\}/, '"placement": 1');
  const keys = [...flat.matchAll(/"([a-z0-9_]+)":/g)].map(m => m[1]);
  assert.deepEqual([...keys].sort(), [...NEMOCHONK_ROW_KEYS].sort());
  assert.deepEqual(Object.keys(row()).sort(), [...NEMOCHONK_ROW_KEYS].sort(), 'the fixture row has exactly those');
  assert.match(mcp, /"offered": False, "offered_note": nemo\["backend_words"\]/, 'a size that is not shipped here says offered false with the note');
  assert.match(mcp, /"mode": "cross_tier_ssd" if p\["tier_mode"\] == "C" else "ram_vram_zero_ssd"/, 'mode words');
  assert.match(mcp, /may run slower" if nemo\["mode"\] == "cross_tier_ssd" or not nemo\["feasible"\]/, 'the verdict rule the app mirrors');
});

test('an offered row: listed, fit verdict from mode and feasible, nothing blocks Load', async () => {
  const { nemochonkNotOffered, nemochonkNotOfferedNote } = await bundle('./src/lib/nemochonk-catalog');
  const { versionFit } = await bundle('./src/lib/native-fit');
  const { nativeCatalogModels } = await bundle('./src/lib/native-catalog');
  const [ultra, compact] = offered.sizes;
  assert.equal(nemochonkNotOffered(ultra), false);
  assert.equal(nemochonkNotOfferedNote(ultra), null);
  const hw = { ram_gb: 64, vram_gb: 12 };
  assert.equal(versionFit(ultra, hw), 'fits');
  assert.equal(versionFit(compact, hw), 'ssd', 'tier C: part is read from the SSD');
  assert.equal(versionFit(size('Ultra', {}, { feasible: false }), hw), 'ssd', 'it does not fit: may run slower, as the table says');
  const groups = nativeCatalogModels([offered]);
  const group = groups.find(g => g.family === 'nemochonk');
  assert.deepEqual(group.sizes.map(s => s.id), ['nemochonk-ultra', 'nemochonk-compact']);
  assert.equal(group.sizes[0].nemochonk.tier, 'B');
  assert.equal(group.sizes[0].offered, undefined);
  assert.equal(engineRefusal({ families: [offered] }, 'nemochonk-ultra', null), null, 'the host starts an install or a load of it');
});

test('a row that is not offered: greyed with the note on the Models page, left out of the setup screen, refused by the host', async () => {
  const lib = await bundle('./src/lib/nemochonk-catalog');
  const { nativeCatalogModels } = await bundle('./src/lib/native-catalog');
  const [ultra] = blocked.sizes;
  assert.equal(lib.nemochonkNotOffered(ultra), true);
  assert.equal(lib.nemochonkNotOfferedNote(ultra), NOTE);
  assert.equal(lib.nemochonkNotOfferedNote({ nemochonk: { shipped: false, backend_words: 'only the row says it' } }), 'only the row says it', 'the row alone is enough');
  assert.equal(lib.nemochonkNotOffered({ nemochonk: { shipped: false } }), true);
  assert.match(lib.nemochonkNotOfferedNote({ offered: false }), /no engine for this computer/);
  // the Models page keeps the group (greyed, with the note); the setup screen does not offer it
  const groups = nativeCatalogModels([offered, blocked].slice(1));
  const group = groups.find(g => g.family === 'nemochonk');
  assert.equal(group.sizes.length, 2);
  assert.equal(group.sizes[0].offered, false);
  assert.equal(group.sizes[0].offered_note, NOTE);
  assert.deepEqual(lib.withoutUnofferedNemochonk(groups).map(g => g.family), groups.map(g => g.family).filter(f => f !== 'nemochonk'));
  // a mixed group keeps what is offered and what is already on the disk
  const mixed = [{ family: 'nemochonk', sizes: [{ id: 'a', offered: false }, { id: 'b', offered: true }, { id: 'c', offered: false, installed: true }] }, { family: 'qwen', sizes: [{ id: 'q', offered: false }] }];
  assert.deepEqual(lib.withoutUnofferedNemochonk(mixed).map(g => g.sizes.map(s => s.id)), [['b', 'c'], ['q']], 'other families are never touched');
  // the host: an install or a load is refused with the note, whatever else is true of the engine
  const catalog = { families: [blocked, offered].slice(0, 1) };
  assert.equal(engineRefusal(catalog, 'nemochonk-ultra', null), NOTE);
  assert.equal(engineRefusal(catalog, 'nemochonk-compact', { version: '9.9.9' }), NOTE);
  const byRow = { families: [family([size('Ultra', {}, { shipped: false, backend_words: 'words of the row' })])] };
  assert.equal(engineRefusal(byRow, 'nemochonk-ultra', null), 'words of the row');
  const marked = markEngine(catalog, { version: '0.2.35', source: 'feed' });
  assert.equal(marked.families[0].sizes[0].offered, false, 'the engine marking keeps the flag');
  assert.equal(engineRefusal(marked, 'nemochonk-ultra', { version: '0.2.35' }), NOTE);
  assert.equal(markPictures(marked, false).families[0].sizes[0].offered_note, NOTE, 'the pictures marking keeps the note');
  // another family's blocked size is not this rule's business
  assert.equal(engineRefusal({ families: [{ family: 'ling-3.2-air', sizes: [{ id: 'ling-3.2-air-sq-96', model: 'SQ-96', offered: false, offered_note: 'x' }] }] }, 'ling-3.2-air-sq-96', null), null);
});

test('the Models page, the version list and the setup screen are wired to it', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /notOffered = isNemoSelected \? nemochonkNotOfferedNote\(selectedSize\) : isGlimmerSelected \? glimmerNotOfferedNote\(selectedSize\)\s*: isDsv41Selected \? dsv41NotOfferedNote\(selectedSize\) : null/);
  assert.match(models, /\|\| !!notOffered \|\| lingNoEngine \|\| q4NoEngine\} onClick=\{\(\) => void load\(\)\}/, 'the Load button is off');
  assert.match(models, /notOffered \? <p className="small muted native-vision-note" role="status">/, 'the note is on the page');
  assert.match(src('src/components/VersionPicker.tsx'), /v\.sourceFamily === 'nemochonk' \? <span className="version-tag" title=\{v\.offered_note \? tr\(v\.offered_note\) : undefined\}>\{tr\("Not available here yet"\)\}/);
  assert.match(src('server/engine-version.mjs'), /size\?\.nemochonk && \(size\.offered === false \|\| size\.nemochonk\.shipped === false\)/);
  const dir = join(root, 'src', 'locales');
  for (const l of ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he']) {
    const c = JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'));
    assert.ok(c.nc05, `${l} nc05`);
    if (l !== 'en') assert.notEqual(c.nc05, 'Not available here yet', `${l} nc05 is translated`);
  }
});

test('drafting is on by default (0.2.36 Fast Partial-MTP): Auto is on, the fit counts 0.35 GiB when drafting is on', async () => {
  const lib = await bundle('./src/lib/nemochonk-catalog');
  const host = await import('../server/nemochonk.mjs');
  assert.equal(lib.NEMOCHONK_DEFAULT_DMTP5, host.NEMOCHONK_DEFAULT_DMTP5, 'one default, in the host and in the app');
  assert.equal(lib.NEMOCHONK_DEFAULT_DMTP5, true);
  assert.equal(lib.NEMOCHONK_DMTP5_GIB, host.NEMOCHONK_DMTP5_GIB);
  assert.equal(lib.NEMOCHONK_DMTP5_GIB, 0.35);
  assert.equal(lib.nemochonkDraftingWanted('auto'), false);
  assert.equal(lib.nemochonkDraftingWanted(undefined), false);
  assert.equal(lib.nemochonkDraftingWanted('auto', false), false);
  assert.equal(lib.nemochonkDraftingWanted('auto', true), true);
  assert.equal(lib.nemochonkDraftingWanted('off', true), false);
  assert.equal(lib.nemochonkDraftingWanted('on', false), true);
  const hw = { ram_gb: 32, vram_gb: 12 };
  assert.equal(lib.nemochonkDraftFitHardware(hw, false), hw, 'drafting off: the figures are untouched');
  assert.deepEqual(lib.nemochonkDraftFitHardware(hw, lib.nemochonkDraftingWanted('auto', true)), { ram_gb: 32, vram_gb: 11.65 }, 'Auto on verified hardware counts 0.35 GiB');
  assert.deepEqual(lib.nemochonkDraftFitHardware(hw, lib.nemochonkDraftingWanted('auto', false)), hw, 'Auto on unsupported hardware counts 0 GiB');
  assert.deepEqual(lib.nemochonkDraftFitHardware(hw, lib.nemochonkDraftingWanted('on')), { ram_gb: 32, vram_gb: 11.65 }, 'On: the drafter sits on the card');
  assert.deepEqual(lib.nemochonkDraftFitHardware({ ram_gb: 32, vram_gb: 0 }, true), { ram_gb: 31.65, vram_gb: 0 }, 'no card: in RAM');
  assert.deepEqual(lib.nemochonkDraftFitHardware({ ram_gb: 32, vram_gb: 0.2 }, true), { ram_gb: 32, vram_gb: 0 }, 'never below zero');
  // the Models page counts it by the menu word; a Load asks setup for the shard only when the person chose On (Auto sends nothing: the family default)
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /nemochonkDraftFitHardware\(nemoPictures \? nemochonkFitHardware\(labelHardwareKept, nemoPictures\) : labelHardwareKept, nemochonkDraftingWanted\(lingMtp, selectedSize\?\.nemochonk\?\.dmtp5\)\)/);
  assert.match(models, /lingMtp !== 'auto' \? \(isQ4Selected && q4Dflash2Ready && lingMtp === 'dflash2' \? \{ drafting: 'dflash2' \} : \{ mtp: lingMtp \}\) : \{\}/, 'Auto sends no mtp word to setup');
  const control = src('server/native-control.mjs');
  assert.match(control, /mtp:word==='off'\?'off':word\?'on':undefined/, 'setup is told --mtp on only when the person said on');
  assert.match(src('server/nemochonk.mjs'), /^export const NEMOCHONK_DEFAULT_DMTP5 = true;/m);
});

test('sycl: the row alone (shipped false, backend_words) and the size (offered false, offered_note) give no Load and the note', async () => {
  const lib = await bundle('./src/lib/nemochonk-catalog');
  const { nativeCatalogModels } = await bundle('./src/lib/native-catalog');
  const WORDS = 'NemoChonk-Nano-95B-A7B: coming in a later version for Intel Arc cards.';
  const sycl = { shipped: false, backend: 'sycl', backend_words: WORDS };
  // the size with both words, as the launch fork writes it
  const full = family([size('Ultra', { offered: false, offered_note: WORDS }, sycl), size('Compact', { offered: false, offered_note: WORDS }, sycl)]);
  // the row alone: no offered word on the size at all
  const rowOnly = family([size('Ultra', {}, sycl), size('Compact', {}, sycl)]);
  for (const fam of [full, rowOnly]) {
    for (const sz of fam.sizes) {
      assert.equal(lib.nemochonkNotOffered(sz), true, sz.id);
      assert.equal(lib.nemochonkNotOfferedNote(sz), WORDS, sz.id);
      assert.equal(engineRefusal({ families: [fam] }, sz.id, { version: '0.2.35' }), WORDS, 'the host starts neither a download nor a load');
      assert.equal(engineRefusal(markEngine({ families: [fam] }, { version: '0.2.35', source: 'feed' }), sz.id, { version: '0.2.35' }), WORDS);
    }
    const group = nativeCatalogModels([fam]).find(g => g.family === 'nemochonk');
    assert.equal(group.sizes.length, 2, 'the Models page lists them (greyed), the setup screen does not');
    assert.deepEqual(lib.withoutUnofferedNemochonk(nativeCatalogModels([fam])).map(g => g.family).filter(f => f === 'nemochonk'), []);
  }
  // the Load button of the page is off by the note, whatever the fit says
  assert.match(src('src/components/NativeModels.tsx'), /\|\| !!notOffered \|\| lingNoEngine/);
});

test('Models keeps the catalog’s automatic reader and drafting notes, with a fallback for explicit choices', async () => {
  const { nativeCatalogModels } = await bundle('./src/lib/native-catalog');
  const { nemochonkPicturesDevice, nemochonkPicturesNote } = await bundle('./src/lib/nemochonk-pictures');
  const notes = { vision_device: 'cpu', vision_words: nemochonkPicturesNote('cpu'), drafting_words: 'Drafting unavailable' };
  const catalog = nativeCatalogModels([family([size('Ultra', {}, notes)])]);
  const version = catalog.find(g => g.family === 'nemochonk').sizes[0];
  const info = version.nemochonk;
  assert.equal(info.drafting_words, notes.drafting_words);
  assert.equal(info.vision_words, notes.vision_words);
  const automatic = nemochonkPicturesDevice({ vram_gb: 48 }, 'yes', false, info.vision_device);
  assert.equal(nemochonkPicturesNote(automatic), info.vision_words);
  const explicit = nemochonkPicturesDevice({ vram_gb: 48 }, 'gpu', false, info.vision_device);
  assert.equal(nemochonkPicturesNote(explicit), nemochonkPicturesNote('gpu'));
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /vision === 'yes' && !selectionExplicit && selectedSize\?\.nemochonk\?\.vision_words/);
  assert.match(models, /selectedSize\.nemochonk\.vision_words : nemochonkPicturesNote\(nemoPictures\)/);
  assert.match(models, /tr\(selectedSize\.nemochonk\.drafting_words\)/);
  const type = src('src/lib/native.ts');
  for (const key of ['vision_words?:string', "vision_device?:'cpu'|'gpu'|null", 'vision_ram_gib?:number', 'drafting_words?:string|null']) assert.ok(type.includes(key), key);
});

test('nothing in the app still reads a field the row does not have', () => {
  const type = src('src/lib/native.ts').match(/nemochonk\?:\{tier:[^}]*(\{[^}]*\}[^}]*)*\}\|null;/)[0];
  for (const gone of ['mac_advice', 'mtp_default', 'notes?:']) assert.ok(!type.includes(gone), `${gone} is not a field of the row`);
  for (const real of ['warnings?:', 'shipped?:', 'backend_words?:', 'dmtp5?:', 'kv?:', 'elastic?:', 'resident_pct?:', 'cards?:', 'tier_word?:', 'need_more_gb?:']) assert.ok(type.includes(real), `${real} is`);
});

test('#10744: Desktop UI surfaces NemoChonk single-GPU peer fallback warning when 2 GPUs are active', async () => {
  const lib = await bundle('./src/lib/nemochonk-catalog');
  const msg = 'Multi-GPU peer mode requires both cards to hold all experts in video memory; using the lead card with RAM offload instead.';
  assert.equal(lib.nemochonkPeerFallbackNotice({ warnings: [msg], cards: 1 }, 2), msg);
  assert.equal(lib.nemochonkPeerFallbackNotice({ warnings: [], cards: 1 }, 2), msg);
  assert.equal(lib.nemochonkPeerFallbackNotice({ warnings: [], cards: 2 }, 2), null);
  assert.equal(lib.nemochonkPeerFallbackNotice({ warnings: [msg], cards: 1 }, 1), null);
  assert.match(src('src/components/NativeModels.tsx'), /nemochonkPeerFallbackNotice\(selectedSize\?\.nemochonk/);
});
