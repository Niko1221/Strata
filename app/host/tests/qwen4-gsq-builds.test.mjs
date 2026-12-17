// FIX-MTP's finding on 462ba3e815: qwen4BuildOfConfig's name regex listed gsq-rco-iq2_s and gsq-rco-iq3_xxs but not gsq-rco-iq3_s, so an installed IQ3_S config was not a Qwen4 build.
// Every build the host and the page list must be found again from a saved run config, by its model name and by its trunk file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { QWEN4_GGUF_BUILDS, QWEN4_GGUF_BUILD, QWEN4_GGUF_TITLES, qwen4BuildOfConfig, isQwen4GgufBuild, qwen4GgufBuildOf } from '../server/qwen4.mjs';

const GSQ = ['GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS-abliterated', 'GSQ-RCO-IQ2_S-abliterated', 'UkisAI-GSQ-RCO-IQ2_S', 'UkisAI-GSQ-RCO-Q2_K_XL', 'UkisAI-GSQ-RCO-IQ3_XXS', 'UkisAI-GSQ-RCO-IQ3_S', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K', 'GSQ-RCO-Q3_K_XL', 'GSQ-RCO-Q4_K_S'];          // ISTA-DASLab's, then SC117's abliterated two

test('all three GSQ-RCO builds are Qwen4 GGUF builds with a title', () => {
  for (const build of GSQ) {
    assert.ok(QWEN4_GGUF_BUILDS.includes(build), build);
    assert.equal(isQwen4GgufBuild(build), true, build);
    assert.ok(QWEN4_GGUF_TITLES[build], `title of ${build}`);
    assert.equal(qwen4GgufBuildOf(`qwen4-35b-a3b-${build.toLowerCase()}`), build);
  }
});

test('a saved run config maps to its GSQ-RCO build by model name (any case) and by its trunk file', () => {
  for (const build of GSQ) {
    assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build, `name ${build}`);
    assert.equal(qwen4BuildOfConfig({ model_name: `Qwen4-35B-A3B-${build}` }), build, `name ${build} (case)`);
    assert.equal(qwen4BuildOfConfig({ model_name: 'x', args: ['--native', `C:/m/Qwen4-35B-A3B-trunk40-${build}.gguf`, '--ple-gguf', 'C:/m/shard2.gguf'] }), build, `trunk ${build}`);
  }
  // every GGUF build the host lists is found again from its model name
  for (const build of QWEN4_GGUF_BUILDS) assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build, build);
  // the old answers are unchanged
  assert.equal(qwen4BuildOfConfig({ model_name: 'qwen4-35b-a3b-compact' }), 'Compact');
  assert.equal(qwen4BuildOfConfig({ model_name: 'something-else', args: ['--native', 'C:/m/trunk40.gguf'] }), 'UD-Q4_K_XL');
});

test('the page and the host name the same GSQ-RCO builds, and no other list in app/host leaves one out', () => {
  const ts = readFileSync(new URL('../src/lib/qwen4.ts', import.meta.url), 'utf8');
  const listed = /export const QWEN4_GGUF_BUILDS = \[([^\]]*)\]/.exec(ts)[1].match(/'[^']+'/g).map(s => s.slice(1, -1));
  assert.deepEqual(listed, [...QWEN4_GGUF_BUILDS], 'src/lib/qwen4.ts and server/qwen4.mjs list the same builds in the same order');
  const server = readFileSync(new URL('../server/qwen4.mjs', import.meta.url), 'utf8');
  for (const re of [/\^qwen4-35b-a3b-\(([^)]*)\)\$/, /trunk40-\(([^)]*)\)\\\.gguf\$/]) {
    const names = re.exec(server)[1].toLowerCase().split('|');
    for (const build of GSQ) assert.ok(names.includes(build.toLowerCase()), `${re} lists ${build}`);
  }
});

test("Huihui's abliterated UD-Q4_K_XL is a Qwen4 GGUF build of its own: titled, and found again apart from Unsloth's UD-Q4_K_XL", () => {
  const build = 'UD-Q4_K_XL-abliterated';
  assert.equal(QWEN4_GGUF_BUILDS.at(-1), build, 'appended after every other build');
  assert.equal(QWEN4_GGUF_BUILD, 'UD-Q4_K_XL', 'the default pick is still Unsloth\'s');
  assert.equal(QWEN4_GGUF_TITLES[build], 'UD-Q4_K_XL uncensored (Huihui GGUF)');
  assert.equal(qwen4GgufBuildOf(`qwen4-35b-a3b-${build.toLowerCase()}`), build);
  assert.equal(qwen4BuildOfConfig({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl-abliterated' }), build);
  assert.equal(qwen4BuildOfConfig({ model_name: 'x', args: ['--native', '/m/trunk40-UD-Q4_K_XL-abliterated.gguf'] }), build, 'by its trunk file');
  // Unsloth's own UD-Q4_K_XL is still Unsloth's, by name and by its trunk file (trunk40.gguf, the default build's)
  assert.equal(qwen4BuildOfConfig({ model_name: 'qwen4-35b-a3b-ud-q4_k_xl' }), 'UD-Q4_K_XL');
  assert.equal(qwen4BuildOfConfig({ model_name: 'x', args: ['--native', '/m/trunk40.gguf'] }), 'UD-Q4_K_XL');
});
