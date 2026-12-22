/**
 * A local Inkling-2-Mini the person keeps in their own folder must start, from that folder.
 *
 * Regression: `POST /api/models/<id>/load` for a local variant knew only the Qwen engine and the explicitly chosen
 * llama-server adapters. A `.strata` file reports the architecture "strata", so a local Inkling was refused with
 * "choose a verified llama-server adapter explicitly for this imported model", and a local Inkling `.gguf` was switched
 * to PrismML. The same file started fine from the folder Strata manages, so a person whose weights are anywhere else
 * could not start the model at all.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { localShapeInstall, shapeEngineFamily, SHAPE_ENGINE_FAMILIES } from '../server/local-shape.mjs';

const INKLING_GGUF = {
  file_set_status: 'plausible',
  candidate_selection: { family: 'inkling-2-mini', model: 'Unbound-v3.1-IQ3_S', custom: false, base_family: 'inkling-2-mini', base_model: 'Unbound-v3.1-IQ3_S' },
  reads_pictures: true,
  folder_holds: [],
  issues: [],
};
const INKLING_CUSTOM = {
  ...INKLING_GGUF,
  candidate_selection: { family: 'inkling-2-mini', model: 'GSQ-RCO-IQ3_S', custom: true, base_family: 'inkling-2-mini', base_model: 'GSQ-RCO-IQ3_S', suggested_label: 'Inkling 2 Mini GSQ-RCO' },
  reads_pictures: false,
};
const QWEN = {
  file_set_status: 'plausible',
  candidate_selection: { family: 'qwen', model: 'IQ3_S' },
  reads_pictures: true,
};

test('a plausible local Inkling-2-Mini is one of Strata own engines, in either file form', () => {
  assert.equal(shapeEngineFamily(INKLING_GGUF), 'inkling-2-mini');
  assert.equal(shapeEngineFamily(INKLING_CUSTOM), 'inkling-2-mini');
  assert.ok(SHAPE_ENGINE_FAMILIES.includes('inkling-2-mini'));
  const glimmer = { file_set_status: 'plausible', candidate_selection: { family: 'glimmer', model: 'INT4-Q4_K', custom: true, suggested_label: 'Muse Uncensored' }, reads_pictures: false };
  assert.equal(shapeEngineFamily(glimmer), 'glimmer');
  const glimmerArgs = localShapeInstall(glimmer, { path: 'C:\\Strata\\models\\Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf' });
  assert.equal(glimmerArgs.family, 'glimmer');
  assert.equal(glimmerArgs.context, 131072);
  assert.equal(glimmerArgs.custom_label, 'Muse Uncensored');
});

test('a family Strata does not run itself, or a set it could not check, is not routed to its engine', () => {
  assert.equal(shapeEngineFamily(QWEN), null);
  assert.equal(shapeEngineFamily({ ...INKLING_GGUF, file_set_status: 'invalid_or_incomplete' }), null);
  assert.equal(shapeEngineFamily({ ...INKLING_GGUF, candidate_selection: null }), null);
  assert.equal(shapeEngineFamily(null), null);
  assert.equal(shapeEngineFamily({}), null);
});

test('the install for a local Inkling starts the file where it is, with pictures as the preview found them', () => {
  const args = localShapeInstall(INKLING_GGUF, { path: 'C:\\Strata\\models\\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf' });
  assert.equal(args.family, 'inkling-2-mini');
  assert.equal(args.model, 'Unbound-v3.1-IQ3_S');
  assert.equal(args.gguf_dir, 'C:\\Strata\\models\\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf');
  assert.equal(args.vision, 'yes');
  assert.equal(args.custom_label, undefined, 'a published build keeps its own name');
  assert.equal(args.drafting, undefined);
});

test('a custom build carries the name the person gave the file, never a path', () => {
  const args = localShapeInstall(INKLING_CUSTOM, { path: 'D:\\weights\\Inkling-2-Mini-GSQ-RCO-IQ3_S-OpenUncensored.gguf', displayName: 'My abliterated inkling' });
  assert.equal(args.model, 'GSQ-RCO-IQ3_S');
  assert.equal(args.custom_label, 'My abliterated inkling');
  assert.equal(args.drafting, 'auto');
  assert.equal(args.vision, 'no');
  // a name that cleans to nothing falls back to Control's own suggestion
  assert.equal(localShapeInstall(INKLING_CUSTOM, { path: 'D:\\w\\a.gguf', displayName: '  ///  ' }).custom_label, 'Inkling 2 Mini GSQ-RCO');
});

test('nothing is handed to an installer for a file that is not one of Strata own engines', () => {
  assert.equal(localShapeInstall(QWEN, { path: 'D:\\weights\\a.gguf' }), null);
  assert.equal(localShapeInstall(INKLING_GGUF, { path: '' }), null);
  assert.equal(localShapeInstall(INKLING_GGUF, {}), null);
});

test('the load route asks Control for the preview and routes a shape engine there instead of refusing it', () => {
  const src = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8');
  assert.match(src, /localShapeInstall\(ownPreview/, 'the Inkling family of a local preview starts an install');
  assert.match(src, /shapeEngineFamily\(ownPreview\)/, 'the route reads the family from the shared decision');
  assert.match(src, /native\.operation\('install',\{\.\.\.localShapeInstall/, 'the install is started through native Control with loadAfter');
  assert.match(src, /loadAfter:true/, 'the model is loaded once the install finished');
});

test('a saved llama-server adapter does not decide which engine runs an Inkling-2-Mini', () => {
  // The adapter is a choice about the Qwen/llama path. On a PC with PrismML saved, the shape-engine branch sat
  // inside `if (!isLocalBackend(...))` and never ran: the local Inkling went to PrismML, where that PC's own
  // runtime integrity check refused it ("Local runtime payload changed: llama-common.dll").
  const src = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8');
  const shapeAt = src.indexOf('if(shapeEngineFamily(ownPreview)){');
  const adapterAt = src.indexOf('if (!isLocalBackend(localBackendChoice(loadConfig.expert)))');
  assert.ok(shapeAt > 0, 'the shape-engine branch exists');
  assert.ok(adapterAt > 0, 'the adapter branch exists');
  assert.ok(shapeAt < adapterAt, 'the shape-engine branch is reached first, adapter or no adapter');
  // The same install must not be inside the adapter guard any more.
  const guarded = src.slice(adapterAt, adapterAt + 2000);
  assert.doesNotMatch(guarded, /localShapeInstall/, 'no second copy of the install inside the adapter branch');
});

test('an Inkling GGUF is no longer pushed onto the llama-server adapters', () => {
  const src = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8');
  assert.doesNotMatch(src, /architecture==='inkling2_loop' \|\| prismFormats/, 'Inkling-2-Mini runs on strata-inkling, not PrismML');
  assert.match(src, /const needsPrism=candidate\.local && prismFormats\.has\(candidate\.quant\)/, 'only the PrismML tensor encodings choose the llama-server route');
});