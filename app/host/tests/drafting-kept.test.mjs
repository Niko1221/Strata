// A Drafting choice made on the Models screen is kept for the next start (0.2.15 release test T6-app, p1004, C2 app): the Load saved
// "drafting": "off" into the model's run config (prepareDrafter / rememberSetting), and the write at ready then put back the copy of the
// run config the Load had read before that, so the key was gone: after an app restart the page showed Auto and the next Load ran DFlash2.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const source = readFileSync(fileURLToPath(new URL('../server/native-control.mjs', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');

test('the Load saves the Drafting choice before the engine starts', () => {
  const load = source.slice(source.indexOf('async function loadEngine'), source.indexOf('const fingerprint=createHash'));
  assert.match(load, /const preparing=prepareDrafter\(job,args,cfg,configFile,drafts,\{noSplit\}\);[\s\S]*?await preparing;/);
  const prepare = source.slice(source.indexOf('function rememberDrafting'), source.indexOf('function rememberSetting'));
  assert.match(prepare, /async function prepareDrafter\([^\n]*\n\s*if\(args\.onceWithout==='drafting'\)return;\n\s*try\{rememberDrafting\(args,cfg,configFile\);\}/, 'the first thing, before anything is awaited');
  assert.match(prepare, /rememberSetting\(configFile,'drafting',asked===null\|\|asked==='auto'\?null:asked\)/);
});

test('the run-config write at ready starts from the file as it is now, so the saved choice is kept', () => {
  const at = source.indexOf("instance.status='ready';instance.phase='idle';await noteDrafting(job,instance,key);");
  assert.ok(at > 0, 'the ready branch of loadEngine');
  assert.match(source.slice(at, at + 400), /await noteContext\(job,instance,key\);const unsaved=keepChoices\(instance\);emit\(\);ensurePoll\(\);/);
  const ready = source.slice(source.indexOf('const keepChoices='), source.indexOf("if(matching?.status==='ready'"));
  assert.match(ready, /writeModelConfig\(configFile,\{\.\.\.savedNow\(configFile,config\),/,
    'the write at ready reads the run config again (it holds the Drafting choice the Load saved)');
  assert.doesNotMatch(ready, /writeModelConfig\(configFile,\{\.\.\.config,/, 'not the copy read before the choice was saved');
  const helper = source.slice(source.indexOf('function savedNow('), source.indexOf('function writeModelConfig('));
  assert.match(helper, /const text=savedText\(path\);try\{return checkedSettingsConfig\(text\);\}/); assert.match(source, /savedText=path=>\{try\{return retryLocked\(\(\)=>readFileSync\(path,'utf8'\)\)/);
  assert.match(helper, /catch\{return fallback;\}/);
});

test('after an app restart the Models screen shows the saved Drafting choice: the page follows the saved value when it arrives', () => {
  const screen = readFileSync(fileURLToPath(new URL('../src/components/NativeModels.tsx', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');
  const at = screen.indexOf("setDrafting(installed.drafting ?? 'auto');");
  assert.ok(at > 0, 'the page opens a model with its saved choice');
  const deps = screen.slice(screen.indexOf('}, [', at), screen.indexOf(']);', at));
  assert.match(deps, /installed\?\.drafting/, 'a saved choice that arrives after the page opened is shown (otherwise the next Load sends Auto)');
});

test('both Drafting controls outlive the Models page, like the applied settings signature', () => {
  const screen = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(screen, /\[drafting, setDrafting\] = useKept\('models\.drafting', 'auto'\)/);
  assert.match(screen, /\[preferredLayer, setLingMtp\] = useKept\('models\.lingMtp', 'auto'\)/, 'Qwen4 and Ling use the MTP control');
});

test('#8350 Loop (Qwen4) and the Ling expert skip outlive the Models page too', () => {
  const screen = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(screen, /\[q4Loop, setQ4Loop\] = useKept\('models\.q4Loop', 'off'\)/, 'Loop was plain useState and went back to Off after leaving Models');
  assert.match(screen, /\[lingSkip, setLingSkip\] = useKept\('models\.lingSkip', 'off'\)/);
});
