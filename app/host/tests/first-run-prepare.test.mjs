import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
const src = name => readFileSync(new URL('../src/' + name, import.meta.url), 'utf8');
const out = await build({entryPoints:[fileURLToPath(new URL('../src/lib/discover-actions.ts',import.meta.url))],platform:'node',bundle:true,format:'esm',write:false});
const { transferGb, plannedGb, planMatches, planFolder } = await import('data:text/javascript;base64,' + Buffer.from(out.outputFiles[0].text).toString('base64'));
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv'];

test('Chat distinguishes existing files from a partial transfer and unknown sizes', () => {
  assert.equal(plannedGb({plan:{files_complete:true,download_gb:111.3}},null),0);
  assert.equal(plannedGb({plan:{files_complete:false,download_left_gb:61.2,download_gb:111.3}},null),61.2);
  assert.equal(plannedGb({plan:{files_complete:false}},null),null);
  assert.equal(plannedGb({plan:{download_left_gb:-1}},null),null);
});

test('the draft layer counts toward consent, including with a complete main file', () => {
  assert.equal(plannedGb({plan:{files_complete:true}, drafting:{needed:true,gb:3}},null),3);
  assert.equal(plannedGb({plan:{download_left_gb:4}, drafting:{needed:true,gb:3}},null),7);
  assert.equal(plannedGb({plan:{files_complete:true}, drafting:{needed:true}},null),null);
});

test('the review uses the actual destination and rejects malformed paths', () => {
  assert.equal(planFolder({model_folder:'/models',data_folder:'/data'},'/fallback'),'/models');
  assert.equal(planFolder({data_folder:'/data'},'/fallback'),'/data');
  assert.equal(planFolder({model_folder:' '},'/fallback'),undefined);
  assert.equal(planFolder({},'/fallback'),'/fallback');
});

test('a different ID, family or build invalidates prior consent', () => {
  const v={id:'swift-iq3_s',sourceFamily:'swift',model:'IQ3_S'};
  const plan={run_id:v.id, family:v.sourceFamily,model:v.model};
  assert.equal(planMatches(plan,v),true);
  for(const field of Object.keys(plan))assert.equal(planMatches({...plan,[field]:'other'},v),false);
  assert.equal(planMatches(undefined,v),false);
});

test('the first transfer shows the remainder and withholds unknown values', () => {
  assert.equal(transferGb({download_gb:66.4,remaining_download_gb:2.5}),2.5);
  assert.equal(transferGb({download_gb:66.4,remaining_download_gb:0}),null);
  assert.equal(transferGb({download_gb:66.4}),66.4);
  for (const n of [undefined,NaN,Infinity,-1])assert.equal(transferGb({download_gb:n}),null);
});

test('reviewing existing files offers Prepare and reports their real state', () => {
  const review = src('components/ChatDownloadReview.tsx');
  assert.match(review, /plannedGb\(result, null\)/);
  assert.match(review, /Already on this computer/);
  assert.match(review, /tr\('Prepare'\)/);
});

test('the new words and the Usage periods are in the catalog in all supported languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/guic-${l}.json`, import.meta.url), 'utf8'))]));
  for (const text of ['Preparing the model...', 'Checking the model files...', 'Already on this computer', 'Part of the model is already here', 'Strata checks the files first.', '30d', '7d']) {
    const key = Object.keys(cat.en).find(k => cat.en[k] === text);
    assert.ok(key, `${text} is in guic-en.json`);
    for (const l of LANGS) assert.ok(cat[l][key] && cat[l][key].trim(), `${l}: ${text}`);
    assert.equal(/[^  ][;:?!]| [;:?!]/.test(cat.fr[key]), false, `French: ${text}`);
  }
  const key = t => Object.keys(cat.en).find(k => cat.en[k] === t);
  assert.notEqual(cat.ja[key('30d')], '30d'); assert.notEqual(cat.he[key('7d')], '7d');
  assert.match(cat.de[key('Strata checks the files first.')], /^Strata prüft/);
  assert.equal(cat.fr[key('30d')], '30 j');
  // the Usage dashboard passes these two words through tr()
  assert.ok(src('components/UsageDashboard.tsx').includes("tr(v === 'all' ? 'All' : v)"));
});
