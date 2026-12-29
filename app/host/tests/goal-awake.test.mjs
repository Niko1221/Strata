// Goals while nobody is there: the computer stays awake for them, and the two switches in Settings.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { copyFileSync, linkSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAwake } from '../server/agent/awake.mjs';
import { createGoalChain, NO_MODEL } from '../server/agent/goal-chain.mjs';
import { profile } from './helpers/two-windows-rig.mjs';
import { mount, problems } from './helpers/small-react.mjs';
import { CHECK, HANG, READ, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';

test('held while goals work, let go behind them, once each; on battery it lets go and on mains it holds again', () => {
  const calls = []; let mains = true; const keep = createAwake({ api: { set: v => calls.push(v.toString(16)), onMains: () => mains } });
  assert.equal(keep(false), false); assert.equal(keep(true), true); keep(true); mains = false; assert.equal(keep(true), false); mains = true; assert.equal(keep(true), true); assert.equal(keep(false), false); keep(false);
  assert.deepEqual(calls, ['80000001', '80000000', '1', '80000001', '80000000', '1']);
});
test('without the library nothing is thrown, and the log says it once; without a goal it is not even loaded', () => {
  const log = [], keep = createAwake({ harnessDir: () => null, log: l => log.push(l) }); keep(false); assert.equal(log.length, 0); keep(true); keep(false); keep(true); assert.equal(log.length, 1); assert.match(log[0], /may go to sleep/);
});
test('Windows lists the request of the app, and drops it when the app is killed', { skip: skip || process.platform !== 'win32' }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'awake-')), name = `awake-${process.pid}.exe`, exe = join(dir, name); try { linkSync(process.execPath, exe); } catch { copyFileSync(process.execPath, exe); }      // Windows names only the program, and other apps on this computer are node.exe too
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })); const listed = () => { const r = spawnSync('powercfg.exe', ['/requests'], { encoding: 'utf8', windowsHide: true }); return r.status ? null : r.stdout.split(/\r?\n/).filter(l => l.includes(name)).length; };
  if (listed() === null) return t.skip('powercfg needs an administrator');
  const code = `const { createAwake } = await import(${JSON.stringify(new URL('../server/agent/awake.mjs', import.meta.url).href)}); console.log('held ' + createAwake({ harnessDir: () => ${JSON.stringify(process.env.STRATA_HARNESS_DIR)}, log: console.log })(true)); setInterval(() => {}, 1000);`;
  const power = spawnSync('powershell.exe', ['-NoProfile', '-Command', 'Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus'], { encoding: 'utf8', windowsHide: true }).stdout.trim(); assert.match(power, /^(?:Online|Offline|Unknown)$/);      // what Windows itself says of the plug
  const child = spawn(exe, ['--input-type=module', '-e', code], { stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true }), gone = new Promise(r => child.once('exit', r)); let out = ''; child.stdout.on('data', d => { out += d; }); t.after(() => child.kill('SIGKILL'));
  await until(() => /held \w+/.test(out), () => 'the child: ' + out, 30_000); assert.equal(/held true/.test(out), power !== 'Offline', `${power}: ${out}`); if (power === 'Offline') return t.skip('this computer runs on battery');
  assert.equal(listed(), 1, 'listed'); child.kill('SIGKILL'); await gone; await until(() => listed() === 0, 'dropped', 10_000);
});
test('what keeps the computer awake: work, and one wait of up to 12 hours whatever its reason is now; no paused or finished list', async t => {
  const H = 3_600_000, root = mkdtempSync(join(tmpdir(), 'awake-')); let clock = 1e9, wait = null, first = null, n = 0; const chain = createGoalChain({ root: join(root, 'data'), now: () => clock, ready: () => wait, ahead: () => first, runGoal: () => new Promise(() => {}) });
  /** Every five minutes the reason is another one, as with a model that dies at each request. -> hours of it in which the computer stays awake */
  const waits = async (hours, reasons) => { let on = 0; for (const end = clock + hours * H; clock < end; clock += 300_000) { [wait, first] = reasons[n++ % reasons.length]; await chain.tick(); assert.equal(chain.view('c').run.state, 'waiting'); on += chain.awake(); } return Math.round(on * 300_000 / H); };
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); assert.equal(chain.awake(), false); wait = 'Waiting for the model'; chain.command('c', 'a', { dir: root, opts: { mode: 'bypass' } }); await chain.tick(); const from = chain.view('c').since;
  assert.equal(await waits(5, [['The amount is used up', null]]), 5, 'an amount that comes back after five hours'); assert.equal(await waits(5, [[null, 'wait']]), 5, 'the chat of the person goes first');
  assert.equal(await waits(20, [['Waiting for the model', null], ['fetch failed', null]]), 2, 'not for ever'); assert.equal(chain.view('c').since, from, 'one wait has one beginning');
  wait = first = null; clock += 60_000; void chain.tick(); assert.equal(chain.awake(), true); void chain.pause('c'); assert.equal(chain.awake(), false);
});
test('the 12 hours: a restart of the app begins the wait anew, a sleep of the computer and a clock that is set count nothing, and a wait that only the person can end holds nothing awake', async t => {
  const H = 3_600_000, root = mkdtempSync(join(tmpdir(), 'awake-')); let clock = 1e9, wait = 'Waiting for the model', chain; const open = () => { chain = createGoalChain({ root: join(root, 'data'), now: () => clock, ready: () => wait, runGoal: () => new Promise(() => {}) }); };
  const waits = async hours => { let on = 0; for (const end = clock + hours * H; clock < end; clock += 60_000) { await chain.tick(); on += chain.awake(); } return Math.round(on * 60_000 / H); };
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); open(); chain.command('c', 'a', { dir: root, opts: { mode: 'bypass' } }); assert.equal(await waits(13), 12);
  chain.close(); clock += 72 * H; open(); chain.start(60_000); assert.equal(chain.view('c').since, clock, 'not since Friday'); assert.equal(await waits(2), 2, 'after a restart'); assert.equal(chain.view('c').why, wait);
  clock += 48 * H; assert.equal(await waits(5), 5, 'after a sleep'); clock -= 24 * H; assert.equal(await waits(13), 5, 'the clock was set back: the rest of the 12 hours, not more');
  await chain.pause('c'); chain.command('c', 'resume', { dir: root, opts: { mode: 'bypass' } }); assert.equal(await waits(1), 1, 'the person began it anew'); wait = NO_MODEL; assert.equal(await waits(1), 0); assert.equal(chain.view('c').why, NO_MODEL); wait = 'Waiting for the model'; assert.equal(await waits(1), 1, 'he loads one');
});
test('several chats: a wait that began later counts for itself, and beside a goal that works no wait lets the computer sleep', async t => {
  const H = 3_600_000, root = mkdtempSync(join(tmpdir(), 'awake-')); let clock = 1e9; const chain = createGoalChain({ root: join(root, 'data'), now: () => clock, ready: r => (r.chat === 'works' ? null : 'Waiting for the model'), runGoal: () => new Promise(() => {}) });
  const waits = async hours => { let on = 0; for (const end = clock + hours * H; clock < end; clock += 300_000) { void chain.tick(); await new Promise(r => setImmediate(r)); on += chain.awake(); } return Math.round(on * 300_000 / H); }, begin = chat => { const dir = join(root, chat); mkdirSync(dir); chain.command(chat, 'a', { dir, opts: { mode: 'bypass' } }); };
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); begin('a'); assert.equal(await waits(14), 12); begin('b'); assert.equal(await waits(14), 12, 'the later one'); begin('works'); assert.equal(await waits(14), 14, 'one works'); assert.equal(chain.working(), 'works');
});
/** In this app the minute of the clean-up and the look of each 15 seconds take one second. */
const FAST = "const t=setTimeout,i=setInterval,n=ms=>ms===60000||ms===15000?1000:ms,c=(f,g)=>Object.defineProperties(f,Object.getOwnPropertyDescriptors(g));globalThis.setTimeout=c((f,ms,...a)=>t(f,n(ms),...a),t);globalThis.setInterval=c((f,ms,...a)=>i(f,n(ms),...a),i)";
test('the real app keeps the computer awake while a goal works and lets go when the switch goes off; what an ended goal leaves on the disk goes when the Harness is off', { skip, timeout: 300_000 }, async t => {
  const L = await lab({ env: { NODE_OPTIONS: '--import data:text/javascript,' + encodeURIComponent(FAST), STRATA_AGENT_IDLE_MS: '1500' } }), said = x => L.logs.at(-1).split(x).length - 1; let hold = true;
  const logs = () => { try { return readdirSync(join(L.root, 'data/agent/home/sessions'), { recursive: true }).filter(f => /session-goal-/.test(f)).length; } catch { return 0; } };
  try {
    await L.start(); const P = await L.open('awake', { files: { 'a.txt': '0', 't.mjs': CHECK } }); L.play(/^awake:/, k => [READ, hold ? HANG : write('a.txt', 1), finish()][Math.min(k, 2)]); await sleep(2500); void P.send('/goal awake: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung, 'it works');
    if (process.platform === 'win32' && createAwake({ harnessDir: () => process.env.STRATA_HARNESS_DIR })(true)) { await until(() => said('the computer stays awake') === 1, () => L.logs.at(-1).slice(-1500), 20_000); await L.post('/api/agent/goals-night', { awake: false }); await until(() => said('the computer may sleep again') === 1, 'let go', 20_000); } else t.diagnostic('the computer was not asked: no Windows, or on battery');
    assert.ok(logs() > 0, 'its session is on the disk'); hold = false; await L.post('/api/goal/pause', { chatId: 'awake' }); await L.rests('awake'); await P.send('/goal resume'); assert.equal((await L.rests('awake')).rows[0].state, 'reached'); await until(() => logs() === 0, () => logs() + ' files of the ended goal are still there', 40_000);
  } finally { await L.close(); }
});
test('Settings draws the two switches as the host has them, a click saves one of them; without the goal engine there is no row', async t => {
  let night = { goOn: true, awake: true }; const posts = [], { open } = await profile(t, { get: async path => (path === '/api/agent/goals-night' ? night : null), post: async (path, body) => { posts.push([path, body]); return night = { ...night, ...body }; } }), w = await open(); w.setSettingsSection('General');
  const drawn = () => { const page = mount(w.SettingsScreen); t.after(() => page.close()); return { rows: () => page.find('button').filter(b => /goals/.test(b.props['aria-label'] ?? '')).map(b => [b.props['aria-label'], b.props['aria-checked']]), click: name => page.find('button').find(b => b.props['aria-label'] === name).props.onClick() }; };
  const p = drawn(), all = (a, b) => [['Go on with goals after a restart', a], ['Keep the computer awake for goals', b]]; await until(() => p.rows().length, () => 'the rows: ' + problems.join()); assert.deepEqual(p.rows(), all(true, true));
  p.click('Keep the computer awake for goals'); await until(() => !p.rows()[1][1], 'the switch'); assert.deepEqual(posts, [['/api/agent/goals-night', { awake: false }]]); assert.deepEqual(p.rows(), all(true, false));
  night = { goOn: true }; const linux = drawn(); await until(() => linux.rows().length, 'one row'); assert.equal(linux.rows().length, 1); night = {}; const off = drawn(); await sleep(100); assert.deepEqual(off.rows(), []);
});
test('Settings draws the switch of the goal engine, says that it waits for the next start, and has no row when the host decides', async t => {
  let engine = { on: false, running: false, fixed: false }; const posts = [], { open } = await profile(t, { get: async path => (path === '/api/agent/goal-engine' ? engine : null), post: async (path, body) => { posts.push([path, body]); return engine = { ...engine, on: body.on }; } }), w = await open(); w.setSettingsSection('General');
  const drawn = () => { const page = mount(w.SettingsScreen); t.after(() => page.close()); return { at: () => page.find('button').find(b => b.props['aria-label'] === 'Continuous goals'), waits: () => page.find('span').some(s => s.props.children === 'Saved for next launch') }; };
  const p = drawn(); await until(() => p.at(), () => 'the row: ' + problems.join()); assert.deepEqual([p.at().props['aria-checked'], p.waits()], [false, false]); p.at().props.onClick(); await until(() => p.at().props['aria-checked'], 'the switch'); assert.deepEqual([posts, p.waits()], [[['/api/agent/goal-engine', { on: true }]], true]);
  engine = { on: true, running: true, fixed: true }; const fixed = drawn(); await sleep(100); assert.equal(fixed.at(), undefined);
});
test('Settings: with "Go on" switched off a restart leaves the goals paused and says why; switched on they go on', { skip, timeout: 400_000 }, async () => {
  const L = await lab(), night = x => L.post('/api/agent/goals-night', x); let hold = true;
  try {
    await L.start(); assert.deepEqual(await L.get('/api/agent/goals-night'), { goOn: true, ...(process.platform === 'win32' && { awake: true }) }); assert.equal((await night({ goOn: 'no' })).status, 400); await night({ awake: false }); assert.equal((await night({ goOn: false })).body.goOn, false);
    const P = await L.open('on', { files: { 'a.txt': '0', 't.mjs': CHECK } }); L.play(/^on:/, k => [READ, hold ? HANG : write('a.txt', 1), finish()][Math.min(k, 2)]); await P.send('/goal on: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung, 'it works');
    const again = async () => { await L.killHost(); for (const p of L.pages.splice(0)) p.close(); await L.start(); }; await again(); let g = await L.goal('on'); assert.deepEqual([g.run.state, g.why, g.can.resume], ['paused', 'The app was closed', true]); await sleep(1500); assert.equal((await L.goal('on')).run.state, 'paused');
    await night({ goOn: true }); const Q = await L.open('on', { again: true, folder: P.folder }); hold = false; await Q.send('/goal resume'); assert.equal((await L.rests('on')).rows[0].state, 'reached');
    hold = true; const hung = L.hung; await Q.send('/goal on: once more, a.txt holds 2\ncheck: node t.mjs 1'); await until(() => L.hung > hung, 'it works again'); hold = false; await again(); assert.equal((await L.rests('on')).rows.length, 2, 'it went on by itself');
  } finally { await L.close(); }
});
