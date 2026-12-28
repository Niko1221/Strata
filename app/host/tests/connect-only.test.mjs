import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = new URL('..', import.meta.url);
const src = rel => readFileSync(fileURLToPath(new URL(rel, here)), 'utf8').replace(/\r\n/g, '\n');
const built = await build({ entryPoints: [fileURLToPath(new URL('src/lib/connect-only.ts', here))], bundle: true, write: false, platform: 'node', format: 'esm' });
const M = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

test('a request for the custom connection is taken once', () => {
  assert.equal(M.takeConnectionRequest(), null);
  M.requestConnection('custom');
  assert.equal(M.takeConnectionRequest(), 'custom');
  M.requestConnection();
  assert.equal(M.takeConnectionRequest(), 'choose');
  assert.equal(M.takeConnectionRequest(), null, 'the next opening of Models settings starts nothing');
});

test('API connections in Chat and engine review are independent of wizard writes', () => {
  for (const name of ['ModelHelp','EngineFirstRun','ChatModelPicker']) {
    const source=src('src/components/'+name+'.tsx');
    assert.match(source,/requestConnection\(\);\s+setSettingsSection\('Models'\);\s+go\('settings'\)/);
    assert.doesNotMatch(source,/completeSetup|openSetup|setup\/step/);
  }
  assert.doesNotMatch(src('src/lib/connect-only.ts'),/download|update-engine|native\/operations/);
});

test('the generic entry opens the chooser before credentials while explicit computer targets stay direct', () => {
  const s = src('src/components/SettingsModels.tsx');
  assert.match(s, /intent === 'custom'\) setDraft\(newConnection\(\)\)/);
  assert.match(s, /intent === 'choose'\) setChoosing\(true\)/);
  assert.match(s, /data-add-provider[^>]*[\s\S]*?setChoosing\(true\)/);
  assert.doesNotMatch(s, /setDraft\(newConnection\(providers.catalog\[0\]/);
  assert.match(s, /matches.length !== 1/);
});

test('Connect an API: the only model of a server is chosen at once, and a list of several comes into sight', () => {
  const s = src('src/components/SettingsModels.tsx'), found = /setAvailable\(data\.models\);\s*if \(data\.models\.length === 1 && !draft\.models\.length\) update\(\{ models: data\.models \}\);[^\n]*\s*else setNotice\(/;
  assert.match(s, found, 'one model, none chosen before: chosen'); assert.match(s, /if \(available\.length\) found\.current\?\.scrollIntoView/); assert.match(s, /className="provider-models" ref=\{found\}/);
  assert.match(s, /const canSave = [^;]*!!draft\.models\.length/, 'without a chosen model nothing can be saved');
});

test('Models can request the engine in place without wizard routing', () => {
  assert.match(src('src/components/EngineWarning.tsx'), /onClick=\{onReview\}[^<]*Review engine/);
  assert.match(src('src/components/NativeModels.tsx'), /onReview=\{\(\) => openEngineReview\(true\)\}/);
  assert.doesNotMatch(src('src/screens/Settings.tsx'), /Run setup|Guided setup/);
  assert.match(src('src/lib/commands.ts'), /slash: \['model-help', 'setup'\], run: \(\) => openModelHelp\(true\)/);
});

test('legacy help links route to chat without using a step as a session ID', async () => {
  const out=await build({entryPoints:[fileURLToPath(new URL('src/lib/router.ts',here))],bundle:true,format:'esm',platform:'node',write:false});
  const {parseLocation,ROUTES}=await import('data:text/javascript;base64,'+Buffer.from(out.outputFiles[0].text).toString('base64'));
  assert.ok(!ROUTES.includes('setup'));
  for(const [hash,value] of [['#/setup','model'],['#/setup/3','model'],['#/setup/engine','engine']]){
    const loc=parseLocation(hash);
    assert.equal(loc.route,'chat');
    assert.equal(loc.param,null);
    assert.equal(loc.query.get('modelHelp'),value);
  }
});

test('retired wizard actions are absent from the source catalog', () => {
  const values=Object.values({ ...JSON.parse(src('src/locales/en.json')), ...JSON.parse(src('src/locales/gtui-en.json')) });
  for (const retired of ['Guided setup','Run guided setup','Run setup','Dismiss welcome','Go straight to the app'])
    assert.equal(values.includes(retired), false, retired);
});

test('the two sentences are in the gtui catalog in all ten languages', () => {
  const dir = new URL('src/locales/', here);
  const langs = readdirSync(fileURLToPath(dir)).filter(f => /^gtui-[a-z]{2}\.json$/.test(f));
  assert.equal(langs.length, 10);
  const en = JSON.parse(readFileSync(fileURLToPath(new URL('gtui-en.json', dir)), 'utf8'));
  const values = Object.values(en);
  for (const text of ['Connect an API','Review engine']) {
    const key = Object.keys(en).find(k => en[k] === text);
    assert.ok(key, text);
    for (const f of langs) assert.ok(JSON.parse(readFileSync(fileURLToPath(new URL(f, dir)), 'utf8'))[key], `${f} has ${key}`);
  }
  assert.ok(values.length >= 24);
});
