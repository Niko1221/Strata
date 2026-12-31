// Review can recover from offline, missing and incompatible engine packages without starting a transfer.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {build} from 'esbuild';
import {fileURLToPath} from 'node:url';

test('engine review keeps offline install, retry and API connection accessible', () => {
  const card = readFileSync(new URL('../src/components/EngineFirstRun.tsx', import.meta.url), 'utf8');
  assert.match(card,/info.status === 'offline'.*Strata could not reach github.com/);
  assert.match(card,/info.status === 'error'.*Strata couldn’t read its download list/);
  assert.match(card,/onClick=\{retry\}.*Try again/);
  assert.match(card,/Choose a downloaded file…/);
  assert.match(card,/onClick=\{choose\}.*Connect an API/);
  assert.doesNotMatch(card,/guided-onboarding|completeSetup/);
});

test('engine consent checks changed packages and disk space independently of Control offers', async () => {
  const {outputFiles} = await build({entryPoints:[fileURLToPath(new URL('../src/components/EngineFirstRun.tsx',import.meta.url))],platform:'node',jsx:'automatic',bundle:true,format:'esm',write:false,
    plugins:[{name:'engine-review',setup(b){
      b.onResolve({filter:/.*/}, args => args.kind === 'entry-point' || args.path.endsWith('/first-run-card') ? null : {path:args.path,namespace:'stub'});
      b.onLoad({filter:/.*/,namespace:'stub'},()=>({contents:'module.exports={};',loader:'js'}));
    }}]});
  const {sameEngineOffer, engineCompatibility} = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].text).toString('base64'));
  const original = {status:'offer',offer:{version:'1',bytes:1000,variant:'cuda',backend:'cuda'},gpus:[{name:'NVIDIA RTX',vramGb:24}]};
  const installed = {status:'installed',gpus:original.gpus};
  assert.equal(engineCompatibility(installed,{usable:true}).status,'installed');
  assert.equal(engineCompatibility(installed,{usable:false,wrongMake:true}).status,'wrong-make');
  assert.equal(engineCompatibility(installed,{usable:false,notice:'Update drivers.'}).message,'Update drivers.');
  assert.equal(engineCompatibility(original,{usable:false}).status,'offer');
  assert.equal(sameEngineOffer(original, {...original,freeBytes:3000}),true);
  const expanded = {...original,control:{version:'2',bytes:1000}};
  const unknown = {...expanded,control:{version:'2',bytes:0}};
  assert.equal(sameEngineOffer(unknown, unknown),true);
  assert.equal(sameEngineOffer(expanded, {...expanded,freeBytes:3000}),true);
  assert.equal(sameEngineOffer(original, expanded),true);
  assert.equal(sameEngineOffer(expanded, {...expanded,freeBytes:5000}),true);
  for(const patch of [{status:'offline'}, {freeBytes:500}, {gpus:[{name:'AMD Radeon'}]},
    ...Object.entries({version:'2',variant:'metal',bytes:1050,backend:'vulkan',identity:'new-package'}).map(([field,value])=>({offer:{...original.offer,[field]:value}}))])
    assert.equal(sameEngineOffer(original,{...original,...patch}),false,JSON.stringify(patch));
});

test('the new line exists in all supported languages', () => {
  const LINE = 'Strata couldn’t read its download list, so it can’t pick an engine yet. Press Try again, or choose another way below.';
  const en = JSON.parse(readFileSync(new URL('../src/locales/guic-en.json', import.meta.url), 'utf8'));
  const key = Object.keys(en).find(k => en[k] === LINE);
  assert.ok(key, 'the English key');
  for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv']) {
    const text = JSON.parse(readFileSync(new URL(`../src/locales/guic-${l}.json`, import.meta.url), 'utf8'))[key];
    assert.ok(text && text !== LINE, l);
  }
});
