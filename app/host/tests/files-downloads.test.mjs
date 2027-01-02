import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createControl } from '../server/control-runtime.mjs';
import { cleanPath, createDownloads } from '../server/downloads.mjs';

/* "Use model files I have" and the Downloads panel: the host asks Control (`strata scan`, `strata downloads`) and checks what it is asked. */

const CONTROL = { dir: '/x/control', python: '/x/python', cli: '/x/strata.py', bundle: null };
function control(answer) {
  const calls = [];
  const run = async (args, options) => { calls.push({ args, options }); return answer(args, options); };
  return { calls, control: createControl({ control: CONTROL, run, env: {} }) };
}
const SCAN = { event: 'result', schema_version: 1, ok: true, writes_nothing: true, builds: [{ family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', missing: [] }] };

test('a path must be absolute and plain', () => {
  assert.throws(() => cleanPath('models/q4'), /full path/);
  assert.throws(() => cleanPath(''), /Choose a folder/);
  assert.throws(() => cleanPath('/a\nb'), /Choose a folder/);
  assert.equal(cleanPath('  /models/q4  '), '/models/q4');
  assert.throws(() => cleanPath(undefined, 'folder or file'), /Choose a folder or file/);
});

test('scan asks Control for the folder as given, read only, and returns its answer', async () => {
  const { calls, control: c } = control(async (args, options) => { options.onLine(SCAN); return { code: 0, json: SCAN, stderr: '' }; });
  const files = createDownloads({ control: c });
  const result = await files.scan('/models/q4', { dest: '/more' });
  assert.deepEqual(calls[0].args, ['scan', '/models/q4', '--verify', 'size', '--dest', '/more', '--output', 'jsonl']);
  assert.equal(result.writes_nothing, true);
  assert.equal(result.builds[0].model, 'UD-Q4_K_XL');
});

test('an unknown verify word is taken as size, and the options reach Control', async () => {
  const { calls, control: c } = control(async (args, options) => { options.onLine(SCAN); return { code: 0, json: SCAN, stderr: '' }; });
  await createDownloads({ control: c }).scan('/m', { verify: 'everything', pictures: false, draft: false, loop: true });
  assert.deepEqual(calls[0].args, ['scan', '/m', '--verify', 'size', '--no-pictures', '--no-draft', '--loop', '--output', 'jsonl']);
});

test('a scan that finds nothing to use is still an answer, a scan that could not run is an error', async () => {
  const problem = { event: 'result', ok: false, problems: ['No model files (.gguf or .strata) in /e.'], files: [], builds: [] };
  const { control: c } = control(async (args, options) => { options.onLine(problem); return { code: 5, json: problem, stderr: '' }; });
  assert.equal((await createDownloads({ control: c }).scan('/e')).ok, false);
  const { control: broken } = control(async () => ({ code: 1, json: null, stderr: 'boom\n' }));
  await assert.rejects(() => createDownloads({ control: broken }).scan('/e'), /boom/);
});

test('the Verifying progress of a SHA-256 check is kept for the page to ask for', async () => {
  let finish;
  const { control: c } = control((args, options) => new Promise(resolve => {
    options.onLine({ event: 'verify', name: 'a.gguf', done_bytes: 40, total_bytes: 100 });
    finish = () => { options.onLine(SCAN); resolve({ code: 0, json: SCAN, stderr: '' }); };
  }));
  const files = createDownloads({ control: c, newId: () => 'v1' });
  const { id } = files.startVerify('/models/q4');
  assert.equal(id, 'v1');
  await new Promise(r => setImmediate(r));
  const mid = files.verifyStatus('v1');
  assert.equal(mid.state, 'running');
  assert.equal(mid.name, 'a.gguf');
  assert.equal(mid.percent, 40);
  finish();
  await new Promise(r => setTimeout(r, 20));
  const end = files.verifyStatus('v1');
  assert.equal(end.state, 'done');
  assert.equal(end.percent, 100);
  assert.equal(end.result.builds[0].model, 'UD-Q4_K_XL');
  assert.throws(() => files.verifyStatus('nope'), /no longer known/);
});

test('downloads: the list, adding what a scan says is missing, pause, resume, cancel and clear go to Control', async () => {
  const item = { id: 'd1', title: 'Qwen4 UD-Q4_K_XL', state: 'running', percent: 62, speed_bps: 18_000_000, eta_s: 180, files: [] };
  const { calls, control: c } = control(async args => {
    if (args[1] === 'list') return { code: 0, json: { ok: true, items: [item], active: 1, worker: true }, stderr: '' };
    if (args[1] === 'clear') return { code: 0, json: { ok: true, cleared: 2 }, stderr: '' };
    return { code: 0, json: { ok: true, item }, stderr: '' };
  });
  const files = createDownloads({ control: c });
  assert.equal((await files.list()).items[0].percent, 62);
  await files.add({ path: '/models/q4', dest: '/models/q4', optional: true, build: 0 });
  await files.pause('d1');
  await files.resume('d1');
  await files.cancel('d1', true);
  assert.equal((await files.clear()).cleared, 2);
  const words = calls.map(x => x.args.slice(0, 3).join(' '));
  assert.deepEqual(words, ['downloads list --output', 'downloads add /models/q4', 'downloads pause d1', 'downloads resume d1', 'downloads cancel d1', 'downloads clear --output']);
  const add = calls[1].args;
  assert.ok(add.includes('--optional') && add.includes('--dest') && add.includes('--owner-pid'), 'the worker is tied to this host');
  assert.ok(calls[1].options.acquire && calls[3].options.acquire, 'adding and resuming may download');
  assert.ok(!calls[0].options.acquire && !calls[2].options.acquire, 'a list or a pause never needs to');
  assert.ok(calls[4].args.includes('--discard'));
});

test('locate reviews one pinned queue slot, never accepts a renderer destination, and cannot acquire over the network', async () => {
  const key = 'b'.repeat(64), confirm = 'a'.repeat(64);
  const { calls, control: c } = control(async args => ({ code:0, json:{ok:true,
    ...(args.includes('--confirm') ? {item:{id:'d1'}} : {review:{key:confirm}})} }));
  const files = createDownloads({control:c});
  const request = {path:'/models/my own.gguf',index:1,key,to:'/unexpected'};
  assert.throws(() => files.locate('d1',{...request,index:-1}), /Review/);
  assert.throws(() => files.locate('d1',{...request,key:''}), /Review/);
  assert.throws(() => files.locate('d1',{...request,path:'relative'}), /full path/);
  assert.equal((await files.locate('d1',request)).review.key,confirm);
  assert.equal((await files.locate('d1',{...request,confirm})).item.id,'d1');
  const args = ['downloads','locate','d1','1',request.path,'--key',key];
  assert.deepEqual(calls.map(c=>c.args),[[...args,'--output','json'],[...args,'--confirm',confirm,'--output','json']]);
  assert.ok(calls.every(c=>!c.options.acquire));
});

test('a download id that is not a plain word never reaches Control', async () => {
  const { calls, control: c } = control(async () => ({ code: 0, json: { ok: true, item: {} }, stderr: '' }));
  await assert.rejects(() => createDownloads({ control: c }).pause('d1; rm -rf'), /not known/);
  assert.equal(calls.length, 0);
});

test('without Control (a source checkout) the files screens say they are part of the app', async () => {
  const files = createDownloads({ control: null });
  await assert.rejects(async () => files.scan('/models'), /part of the Strata app/);
  await assert.rejects(() => files.list(), /part of the Strata app/);
});

test('a model set up from the own folder of the person remembers that folder and its files, so a later load or setting change uses them again', () => {
  const source = readFileSync(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(source, /cfg\.own_gguf_dir/);                                  // read from the run config (the model view is in Strata's folder, not beside the files)
  assert.match(source, /cfg\.own_gguf_files/);
  assert.match(source, /gguf_files:existing\.ownGgufFiles/);                   // handed to setup again
  assert.match(source, /'gguf_dir','gguf_files','prepared_beside'/);           // and allowed through installArgs
});
