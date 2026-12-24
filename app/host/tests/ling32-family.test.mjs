// 0.2.25: inclusionAI Ling-3.2-Air in the app, the third native `.strata` family (arch `ling32`, engine program strata-ling32): the shared predicate, the host's Load/install rules, the Models rows,
// the fit verdict, the thinking default and the strings of the panel.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build, transformSync } from 'esbuild';
import { runInNewContext } from 'node:vm';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { ling32MtpChoice, ling32MtpPatch } from '../server/ling32.mjs';
import { isLing32, isLing32Family, isLing32Instance, ling32VisionShard, withoutLing32Vision, ling32EffortWord, LING32_READY_S, LING32_DRAIN_S, LING32_MODELS } from '../server/ling32.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { runtimeVision, markPictures } from '../server/native-vision.mjs';
import { resourceSettings } from '../server/native-resources.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-ling32-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');

// what terminal/setup.py install_ling32_air writes (arch ling32, the model by --model, the picture reader by --vision FILE [--vision-device D], the sidecar by ling32_mtp, thinking off)
const lingCfg = { exe: 'component:strata-ling32', arch: 'ling32', tokenizer: 'tok', model_name: 'Ling-3.2-Air-SQ-96', port: 8080, drafting: 'off', thinking: 'off', ling32_mtp: '/m/Ling-3.2-Air-MTP.strata',
  args: ['--model', '/m/Ling-3.2-Air-SQ-96.strata', '--ctx', '131072', '--tc', '16', '--vision', '/m/Ling-3.2-Air-Vision.strata', '--vision-device', 'gpu', '--graph'] };

// Use the real host with an unavailable generic Qwen engine and only scratch model files.
async function installedLing(t) {
  const f = nativeFixture({packaged: true, genericEngineUsable: false});
  t.after(() => f.cleanup());
  const model = 'iq2_xs'; // Opaque fixture id: routing must use the declared family, not the filename.
  const path = join(f.repo, `strata-${model}.json`);
  const cfg = {...lingCfg, args: ['--model', join(f.repo, 'Ling-3.2-Air-SQ-96.strata'), '--ctx', '32768', '--graph'],
    ling32_mtp: join(f.repo, 'Ling-3.2-Air-MTP.strata')};
  writeFileSync(cfg.args[1], 'fixture');
  writeFileSync(cfg.ling32_mtp, 'fixture');
  writeFileSync(path, JSON.stringify(cfg));
  f.catalog.families[0].family = 'ling-3.2-air';
  await f.control.refresh(true);
  return {...f, model, path, cfg};
}

test('packaged Ling loads its dedicated program with one slot and no Qwen fallback', async t => {
  const {control,model,launchConfigs,cfg} = await installedLing(t);
  const result = await finishJob(control,control.operation('load',{model}).id);
  assert.equal(result.state,'done',result.error);
  assert.equal(launchConfigs.length,1);
  const run = JSON.parse(readFileSync(launchConfigs[0],'utf8'));
  assert.equal(run.exe,'component:strata-ling32');
  assert.equal(run.arch,'ling32');
  assert.deepEqual(run.args,cfg.args);
  assert.equal(run.parallel ?? 1,1);
  assert.equal(run.ling32_mtp,cfg.ling32_mtp);
});

test('checked Ling saves round-trip MTP and refresh Expert skip without rewriting the sidecar', async t => {
  const {control,model,path,cfg} = await installedLing(t);
  const read = () => JSON.parse(readFileSync(path,'utf8'));
  const row = () => control.state().installed.models.find(m => m.model === model);
  assert.equal(row().lingSkip,'off');
  const medium = await control.saveChecked(model,{values:{ling_skip:'medium'}});
  assert.equal(medium.values.ling_skip,'medium');
  assert.equal(row().lingSkip,'medium');
  assert.equal(row().lingMtp,'auto');
  const on = await control.saveChecked(model,{values:{ling_mtp:'on'}});
  assert.equal(on.values.ling_mtp,'on');
  assert.equal(read().mtp,true);
  assert.equal(read().ling32_mtp_mode,'on');
  assert.equal(row().lingSkip,'medium');
  assert.equal(row().lingMtp,'on');
  const stable = readFileSync(path,'utf8');
  await assert.rejects(control.saveChecked(model,{values:{ling_mtp:'invalid',ling_skip:'off'}}), /Draft layer|ling_mtp/i);
  assert.equal(readFileSync(path,'utf8'),stable);
  assert.equal(row().lingSkip,'medium');
  await control.saveChecked(model,{values:{ling_mtp:'off',ling_skip:'off'}});
  assert.equal(read().mtp,false);
  assert.equal(row().lingSkip,'off');
  assert.equal(row().lingMtp,'off');
  await control.saveChecked(model,{values:{ling_mtp:'auto'}});
  assert.equal(row().lingMtp,'auto');
  assert.equal(Object.hasOwn(read(),'mtp'),false);
  assert.equal(Object.hasOwn(read(),'ling32_mtp_mode'),false);
  assert.equal(read().ling32_mtp,cfg.ling32_mtp);
});

test('Ling is a native strata program next to Hy4-Flash and Inkling-2-Mini, and nothing else is', () => {
  assert.equal(isLing32(lingCfg), true);
  assert.equal(isLing32({ exe: 'C:\\x\\engine\\strata-ling32.exe' }), true);
  assert.equal(isLing32({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isLing32Family('ling-3.2-air'), true);
  assert.equal(isLing32Family('hy4-flash'), false);
  for (const cfg of [lingCfg, { arch: 'hy4flash' }, { arch: 'hy4-flash' }, { arch: 'inkling2_loop' }]) assert.equal(isNativeStrata(cfg), true);
  for (const cfg of [{ arch: 'qwen4exp' }, {}, null, undefined, { arch: 'qwen3_6' }]) assert.equal(isNativeStrata(cfg), false);
  for (const family of ['hy4-flash', 'inkling-2-mini', 'ling-3.2-air']) assert.equal(isNativeStrataFamily(family), true);
  for (const family of ['qwen', 'gyro', 'qwen3.6', undefined]) assert.equal(isNativeStrataFamily(family), false);
  assert.deepEqual(LING32_MODELS, ['SQ-96']);
  assert.equal(isLing32Instance({ arch: 'ling32' }), true);
  assert.equal(isLing32Instance({ model: 'ling-3.2-air-sq-96' }), true);
  assert.equal(isLing32Instance({ apiModelId: 'ling-3.2-air-sq-96--2' }), true);
  assert.equal(isLing32Instance({ model: 'hy4-flash-sq-64', arch: 'hy4flash' }), false);
});

test('the picture reader of a Ling start is --vision FILE and goes with its device choice', () => {
  assert.equal(ling32VisionShard(lingCfg), '/m/Ling-3.2-Air-Vision.strata');
  assert.equal(ling32VisionShard({ ...lingCfg, args: ['--model', 'm.strata'] }), null);
  assert.equal(ling32VisionShard({ arch: 'qwen4exp', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutLing32Vision(lingCfg.args), ['--model', '/m/Ling-3.2-Air-SQ-96.strata', '--ctx', '131072', '--tc', '16', '--graph']);
  assert.deepEqual(withoutLing32Vision(['--vision', '--graph']), ['--graph']);
  assert.deepEqual(withoutLing32Vision(['--ctx', '131072', '--vision', '/m/V.strata', '--vision-device', 'cpu', '--vision-max-pixels', '1000000', '--graph']), ['--ctx', '131072', '--graph']);
  assert.equal(nativeStrataVisionShard(lingCfg), '/m/Ling-3.2-Air-Vision.strata');
  assert.equal(nativeStrataVisionShard({ arch: 'inkling2_loop', args: ['--vision', 'i.strata'] }), 'i.strata');
  assert.equal(nativeStrataVisionShard({ arch: 'hy4flash', args: ['--vision', 'h.strata'] }), 'h.strata');
  assert.deepEqual(withoutNativeStrataVision(lingCfg, lingCfg.args), withoutLing32Vision(lingCfg.args));
  assert.deepEqual(withoutNativeStrataVision({ arch: 'inkling2_loop' }, ['--vision', 'i', '--x']), ['--x']);
  // the run's vision section stays empty for every native program, and a start with pictures on needs the shard
  assert.equal(runtimeVision(lingCfg, 'yes'), undefined);
  assert.throws(() => runtimeVision({ ...lingCfg, args: ['--model', 'm'] }, 'yes'), /Prepare this model/);
  assert.equal(runtimeVision({ ...lingCfg, args: ['--model', 'm'] }, 'no'), undefined);
});

test('the catalog marks Ling\'s pictures as built in (no separate reader program)', () => {
  const marked = markPictures({ families: [{ family: 'ling-3.2-air', images: true, sizes: [{ id: 'ling-3.2-air-sq-96', images: true }] }, { family: 'qwen', images: true, sizes: [{ id: 'x', images: true }] }] }, false);
  assert.equal(marked.families[0].sizes[0].images, true);
  assert.equal(marked.families[1].sizes[0].images, false);
});

test('Ling thinks only when asked: Off is none, every other word is high', () => {
  assert.equal(ling32EffortWord('Off'), 'none');
  assert.equal(ling32EffortWord('off'), 'none');
  assert.equal(ling32EffortWord(undefined), 'none');
  assert.equal(ling32EffortWord('undefined'), 'none');
  for (const level of ['Low', 'medium', 'High', 'Max', 'xhigh']) assert.equal(ling32EffortWord(level), 'high');
  const store = src('src/lib/store.ts');
  // Run the actual TS initializer, including the caller's explicit choice and the remote fallback.
  const expression = store.match(/^\s*thinking:\s*(turnPrefs\.thinking\s*\?\?.*),\s*$/m)?.[1];
  assert.ok(expression, 'chat request thinking initializer');
  const js = transformSync(`const answer = ${expression};`, {loader:'ts'}).code;
  const level = (instance,thinking,remoteModel=null) => runInNewContext(`${js}\nanswer`, {
    turnPrefs:{thinking},state:{remoteModel},nativeState:()=>({defaultId:'selected',instances:[{id:'other',arch:'qwen4exp'},{id:'selected',...instance}]})
  });
  assert.equal(level({arch:'ling32',model:'opaque'}),'Off');
  assert.equal(level({model:'ling-3.2-air-sq-96'}),'Off');
  assert.equal(level({arch:'ling32'},'High'),'High');
  assert.equal(level({arch:'ling32'},undefined,'remote'),'Medium');
  const composer = src('src/components/ComposerControls.tsx');
  assert.match(composer, /const lingEfforts = \['Off', 'High'\]/);
  assert.match(composer, /isLingActive \? 'Off' : 'Medium'/);
  const bridge = src('server/agent/agent-bridge.mjs');
  assert.match(bridge, /isLingRoute \? 'Off' : 'Medium'/);
  const index = src('server/index.mjs');
  assert.equal(index.split('ling32EffortWord(thinkKey)').length, 3, 'the chat and the endpoint turn the menu level into the request the same way');
});

test('the run-config checker knows what setup writes for Ling and nothing in it is a warning', () => {
  const text = JSON.stringify({ ...lingCfg, engine_ready_s: 1800, backend: 'hip', reasoning_effort: 'none', ling32_mtp_mode: 'on' });
  const res = checkRunConfig(text);
  assert.deepEqual(res.issues.filter(i => i.level === 'error' || i.level === 'warning'), [], JSON.stringify(res.issues));
  for (const mode of ['auto','on']) assert.deepEqual(checkRunConfig(JSON.stringify({...lingCfg, ling32_mtp_mode:mode})).issues, []);
  for (const mode of ['off','maybe',1,true]) assert.equal(checkRunConfig(JSON.stringify({...lingCfg,ling32_mtp_mode:mode})).ok,false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, ling32_mtp_mode: 'maybe' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, thinking: 'maybe' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, ling32_spec_block: 99 })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...lingCfg, reasoning_effort: 'max' })).ok, true);
  assert.equal(checkRunConfig(JSON.stringify({ arch: 'qwen4exp', reasoning_effort: 'max' })).ok, false, 'the other models keep their own list');
});

test('the Models page lists Ling as a group of its own with the one build, no K/V choice and the native-program rules', async () => {
  const { nativeCatalogModels, catalogVersionLabel, hasKvChoice, isNativeStrataFamily: groupIsNative, LING_FAMILY, PICTURE_FETCH_FAMILIES } = await bundle('./src/lib/native-catalog');
  assert.equal(LING_FAMILY, 'ling-3.2-air');
  const size = { id: 'ling-3.2-air-sq-96', model: 'SQ-96', about: '', download_gb: 88.7, ram_needed_gb: 16, experts_gb: 80, on_this_pc: null, installed: false, images: true };
  const families = [{ family: 'qwen', title: 'Qwen3.8-Flash-Next', about: '', experimental: false, images: true, sizes: [] }, { family: 'ling-3.2-air', title: 'inclusionAI Ling-3.2-Air', about: '', experimental: false, images: true, sizes: [size] }];
  const groups = nativeCatalogModels(families);
  const group = groups.find(g => g.family === 'ling-3.2-air');
  assert.deepEqual(group.sizes.map(s => s.id), ['ling-3.2-air-sq-96']);
  assert.equal(group.sizes[0].sourceFamily, 'ling-3.2-air');
  assert.equal(group.sizes[0].images, true);
  assert.equal(catalogVersionLabel(group.sizes[0]), 'High quality');
  assert.deepEqual(groups.slice(0, 2).map(g => g.family), ['qwen3.8', 'qwen3.6'], 'the existing groups keep their places');
  assert.equal(hasKvChoice('ling-3.2-air'), false);
  assert.equal(hasKvChoice('qwen3.8'), true);
  assert.equal(groupIsNative('ling-3.2-air') && groupIsNative('hy4-flash') && groupIsNative('inkling-2-mini'), true);
  assert.ok(PICTURE_FETCH_FAMILIES.includes('ling-3.2-air'), 'Load fetches a missing picture reader by itself');
});

test('the fit verdict follows the memory tier: C reads part of the experts from the SSD, A and B do not', async () => {
  const { versionFit } = await bundle('./src/lib/native-fit');
  const hw = { ram_gb: 64, vram_gb: 24, gpus: [{ index: 0, name: 'x', vram_gb: 24, usable: true, vendor: 'nvidia' }] };
  const v = mode => ({ ram_needed_gb: 16, memory_gb: 88, fit_gb: 88, experts_gb: 80, ling32: { mode } });
  assert.equal(versionFit(v('cross_tier_ssd'), hw), 'ssd');
  assert.equal(versionFit(v('ram_vram_zero_ssd'), hw), 'fits');
});

test('the host installs and loads Ling like the other native programs, with a 30 minute start window and the MTP sidecar switch', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /&&!isLing32Family\(args\.family\)&&(!isQwen4Family\(args\.family\)&&)?packaged/, 'the install job runs no Qwen engine step: setup fetches the shape engine itself');
  assert.match(control, /packaged&&\(denseConfig\(config\)\|\|!isNativeStrata\(config\)\)\)\{const engine=await control\.engine\(/, 'Ling bypasses the generic engine check; the packaged load test also runs without a usable Qwen engine');
  assert.match(control, /isLing32\(config\)\?LING32_READY_S:(isQwen4\(config\)\?QWEN4_READY_S:)?300/, 'a tiered start waits up to the serve window');
  assert.equal(LING32_READY_S, 1800);
  assert.ok(LING32_DRAIN_S >= 60, 'stopping gives back about 77 GB of pinned memory: more than the 23 s the other models get');
  assert.equal(control.split('drainSeconds:LING32_DRAIN_S').length, 3, 'a start and a restart of a Ling instance pass the longer drain');
  assert.match(control, /if\(cfg\.mtp===false\)delete cfg\[LING32_MTP_KEY\]/, 'Draft layer off leaves the sidecar out of the start, the file keeps it');
  assert.match(control, /const allowed=\[[^\]]*'mtp','tier'\]/, 'setup is told --mtp and --tier');
  assert.match(control, /isLing32\(cfg\)\?LING32_ARCH:(isQwen4\(cfg\)\?QWEN4_ARCH:)?\(cfg\.arch\?\?null\)/, 'the instance says arch ling32');
  assert.match(control, /const pictureFamily=isLing32\(config\)\?'ling-3\.2-air'/, 'a missing picture reader is fetched for Ling');
  assert.match(control, /!isNativeStrata\(cfg\)&&cfg\.vram_reserve_mib/, 'no Flash-Next memory flag reaches it');
  assert.match(control, /parallelChoice=packaged&&!deepSeek&&!isQ36&&!isNemochonk\(cfg\)&&!isHy4\(cfg\)&&!isLing32\(cfg\)&&!isQwen4\(cfg\)\?chooseParallel/, 'one slot');
  assert.match(control, /isLing32Family\(args\.family\)\|\|(isQwen4Family\(args\.family\)\|\|)?\(args\.family==='hy4-flash'/, 'no Qwen draft pack is planned for it');
  assert.match(src('server/native-resources.mjs'), /isNativeStrata\(config\)\)return \{args/, 'no resource profile rewrites its arguments');
  assert.match(src('server/native-settings.mjs'), /arch==='ling32'(\|\|arch==='qwen4exp_q4_lite')?\)return false/, 'the Qwen environment switches do not apply');
  assert.match(src('server/agent/llm-shape.mjs'), /!isLing && out\.strata_prefix === undefined/);
  assert.match(src('server/agent/profile.mjs'), /LING32_LOCAL_EFFORTS : (isQwen4Model \? QWEN4_LOCAL_EFFORTS : )?LOCAL_EFFORTS/);
  assert.equal(looksLikeStrataModelId('ling-3.2-air-sq-96'), true);
  assert.equal(sameModelName('ling-3.2-air-sq-96', 'sq-96'), true);
});

test('Ling\'s settings: a thinking default of its own, the draft layer switch, none of the Flash-Next fields', () => {
  const settings = src('src/components/NativeSettings.tsx');
  assert.match(settings, /const LING_HIDDEN_FIELDS = new Set\(\[[^\]]*'drafting'[^\]]*'parallel'/);
  assert.match(settings, /ownField\(f\.id\)/, 'only Ling shows the thinking default (src/lib/qwen4.ts nativeFieldShown, pinned by qwen4-family.test.mjs)');
  assert.match(settings, /const LING_HIDDEN_FIELDS = new Set\(\['mtp'/, 'the boolean switch is replaced by the Auto / On / Off choice');
  assert.match(src('src/lib/qwen4.ts'), /id === 'ling_mtp'/, 'only Ling shows the choice');
  assert.match(src('server/native-settings.mjs'), /id:'ling_mtp',label:'Draft layer \(MTP\)',group:'Serving',type:'enum',choices:\['auto','on','off'\]/);
  assert.match(src('server/native-control.mjs'), /else if\(key==='ling_mtp'\)\{for\(const \[k,v\] of Object\.entries\(isGlimmer\(next\)\?glimmerMtpPatch\(value\):isNemochonk\(next\)\?nemochonkMtpPatch\(value\):ling32MtpPatch\(value\)\)\)/, 'the shared field dispatches NemoChonk and Ling to their own MTP config words');
  assert.match(src('server/native-control.mjs'), /values\.ling_mtp=ling32MtpChoice\(config\)/);
  assert.match(src('server/native-settings.mjs'), /id:'thinking',label:'Thinking by default'/);
  assert.match(src('server/native-control.mjs'), /values\.thinking=config\.thinking\?\?'off'/);
});

test('the Ling panel writes its own sentences (no speed figure) for every make of card, and Intel lights up through engine_exists', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /lingNoEngine = !!ling && ling\.engine_exists === false/);
  assert.match(models, /\|\| lingNoEngine( \|\| q4NoEngine)?\} onClick=\{\(\) => void load\(\)\}/, 'the Load button is off without an engine');
  assert.ok(!models.includes('function LingPlan') && !models.includes('native-ling-plan'), '0.2.26.1: nothing is written under a Ling model (no memory plan, platform or card paragraph)');
  assert.ok(!/On a Mac the whole model stays in memory|Ling runs best on a Mac with 128 GB/.test(models), 'the Mac paragraphs are gone');
  const python = readFileSync(join(root, '..', '..', 'terminal', 'tools', 'strata_mcp.py'), 'utf8');
  for (const code of ['mac_memory', 'intel_no_engine', 'amd_', 'old_nvidia', 'no_card', 'mtp_off_small_card']) assert.ok(python.includes(`"${code}`), code);
});

test('the strings of the Ling panel are in all ten languages with the same placeholders and no speed figure', () => {
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  const keys = ['lg14', 'lg15', 'lg16', 'lg22', 'lg23', 'lg24'];      // 0.2.26.1 removed the strings of the Models-page paragraphs (lg01-lg13, lg17-lg21)
  for (const l of langs) for (const k of keys) assert.ok(typeof catalogs[l][k] === 'string' && catalogs[l][k].length > 0, `${l} ${k}`);
  const slots = s => (s.match(/\{\d+\}/g) ?? []).sort().join();
  for (const l of langs) for (const k of keys) assert.equal(slots(catalogs[l][k]), slots(catalogs.en[k]), `${l} ${k} placeholders`);
  for (const k of keys) assert.ok(!/tok\/s|tokens? per second/i.test(catalogs.en[k]), `${k} has no speed figure`);
  // 0.2.26.1: the panel's sentences are no longer printed on the Models page; the strings stay in the catalogs (the Terminal and the settings may use them)
  for (const l of langs) for (const k of ['lg01', 'lg03', 'lg13', 'lg17', 'lg21']) assert.ok(!(k in catalogs[l]), `${l} ${k} is gone`);
});

test('the Draft layer choice: off is the switch false, on forces the sidecar, auto leaves it to the engine', () => {
  assert.equal(ling32MtpChoice({ mtp: false }), 'off');
  assert.equal(ling32MtpChoice({ mtp: false, ling32_mtp_mode: 'on' }), 'off');
  assert.equal(ling32MtpChoice({ mtp: true }), 'on');
  assert.equal(ling32MtpChoice({ ling32_mtp_mode: 'on' }), 'on');
  assert.equal(ling32MtpChoice({ ling32_mtp_mode: 'auto' }), 'auto');
  assert.equal(ling32MtpChoice({}), 'auto');
  assert.deepEqual(ling32MtpPatch('off'), { mtp: false });
  assert.deepEqual(ling32MtpPatch('on'), { mtp: true, ling32_mtp_mode: 'on' });
  assert.deepEqual(ling32MtpPatch('auto'), { mtp: null, ling32_mtp_mode: null });
  for (const word of ['auto', 'on', 'off']) assert.equal(ling32MtpChoice({ ...Object.fromEntries(Object.entries(ling32MtpPatch(word)).filter(([, v]) => v !== null)) }), word);
  const panel = src('src/components/NativeModels.tsx');
  assert.match(panel, /auto: 'Auto \(recommended\)', on: 'MTP', off: 'Off'/, 'the draft layer is the Drafting dropdown, with the words of every other model');
  assert.match(panel, /ling_mtp: lingMtp/, 'a Load carries the choice only when it changed');
  assert.match(src('server/native-control.mjs'), /cfg\.ling_mtp!==undefined/, 'the host turns the choice of a Load into the run config words');
});
