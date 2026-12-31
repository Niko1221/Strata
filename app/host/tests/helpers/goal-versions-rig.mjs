// The real loop, rows, acts and saves (in their worker) and the real wire between host and Harness, in one process. Only the session is played: play(S, o)
// gets S with the file tools of a goal and answers with S.done() or S.fail(code). What needs the real host stands in goal-points.test.mjs.
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createGoalChain } from '../../server/agent/goal-chain.mjs';
import { linkFor, serveGoals } from '../../server/agent/goal-link.mjs';
import { createPoints } from '../../server/agent/goal-points.mjs';

export const opts = { mode: 'bypass' }, sleep = ms => new Promise(r => setTimeout(r, ms));
/** Another program holds a file. Only Windows knows that. It tries until it has it: the app may be closing the file at this moment. */
export async function hold(file) {
  const p = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=$null; while (-not $f) { try { $f=[IO.File]::Open('${file.replace(/'/g, "''")}','Open','Read','Read') } catch { if (++$n -gt 200) { exit 1 }; Start-Sleep -Milliseconds 50 } }; [Console]::Out.WriteLine('held'); [Console]::In.ReadLine() | Out-Null; $f.Close()`], { stdio: ['pipe', 'pipe', 'ignore'], windowsHide: true });
  await new Promise((ok, no) => { p.stdout.once('data', ok); p.once('exit', () => no(new Error('the holder ended'))); }); return () => new Promise(ok => { p.once('exit', ok); p.stdin.end('\n'); });
}
/** The app removes and writes these files at the same moment: one that is just being removed is waited for (Windows). */
const steady = work => { for (let n = 0; ; n++) try { return work(); } catch (e) { if (n > 80 || !['EPERM', 'EBUSY', 'EACCES'].includes(e.code)) throw e; Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25); } };
const textOf = file => steady(() => { try { return readFileSync(file, 'utf8'); } catch (e) { if (e.code === 'ENOENT') return null; throw e; } });
export function world(t, play, { files = {}, base = realpathSync.native(mkdtempSync(join(tmpdir(), 'versions-'))), saves = {}, idle, again = false, without = [], ...more } = {}) {      // again: with the second look at each goal that was reached. A test that counts sessions leaves it out
  const dir = join(base, 'Projekt ü'), root = join(base, 'data/continuous-goals'); mkdirSync(dir, { recursive: true });
  const L = { base, dir, root, clock: 1e9, saves, sessions: [], logs: [], ends: [], chain: null, put: (f, x) => { mkdirSync(dirname(join(dir, f)), { recursive: true }); steady(() => writeFileSync(join(dir, f), x)); }, get: f => textOf(join(dir, f)), del: f => steady(() => unlinkSync(join(dir, f))) };
  for (const [f, x] of Object.entries(files)) L.put(f, x);
  /** The Harness side: linkFor() over a port that ends in the host side of this life. */
  const port = () => { const heard = new Map(), host = serveGoals({ find: id => L.chain.wire(id, dir), log: x => L.logs.push(x) }); return { host, on: (e, f) => heard.set(e, f), send: (m, cb) => { cb?.(null); void host.onMessage(structuredClone(m), a => heard.get('message')?.(structuredClone(a))); } }; };
  const session = o => {
    const p = port(), chat = `goal:${o.goal.id}:${o.goal.tries.length}.${o.goal.part}${o.goal.used ? `r${o.goal.used}` : ''}`, link = linkFor(chat, { port: p }); let n = 0;
    const S = { ...o, L, chat, link, host: p.host, nth: L.sessions.push([o.goal.seq, o.goal.tries.length, o.goal.part]),
      step: () => o.onStep({ steps: o.goal.steps + 1, partSteps: (o.goal.partSteps ?? 0) + 1 }),
      async write(f, x) { S.step(); await link.touch(f, false); L.put(f, x); await link.touch(f, true); },
      async sh(work) { S.step(); const id = 'c' + ++n; await link.before(id); await work(); return link.after(id); },
      changed: async () => { await link.save(-2); return (await link.compare(o.versions.base, -2)).filter(d => d.who !== 'person').map(d => d.path); },
      async done(x = {}) { const r = { phase: 'complete', label: 'proved', why: 'seen', files: o.versions ? await S.changed() : ['a.txt'], level: { state: 'passed' }, ...x }; o.onCall('end', r); return { end: 'ended', ...r }; },
      async fail(code, x = {}) { const r = { phase: 'blocked', code, note: 'x is 1', files: o.versions ? await S.changed() : ['a.txt'], ...x }; o.onCall('end', { ...r, label: null }); return { end: 'ended', ...r }; } };
    return S;
  };
  L.open = () => { L.chain = createGoalChain({ root, now: () => L.clock, log: x => L.logs.push(x), announce: (chat, id) => L.ends.push(id), points: o => (L.points = createPoints({ ...o, idle, options: { reserve: 0, patience: 100, home: base, ...L.saves } })), runGoal: async o => { const S = session(o); return (o.goal.result && { end: 'ended', phase: o.goal.result.phase, ...o.goal.result }) || play(S, o); }, without: new Set([...without, ...(again ? [] : ['again'])]), ...more });
    const { page } = L.chain; L.chain.page = async (what, b) => page(what, what === 'back' && !('at' in b) ? { ...b, at: (await page('versions', { chatId: b.chatId, dir: b.dir })).at } : b); return L; };      // as the page does: the number that it saw goes with the click
  L.say = text => L.chain.command('c', text, { dir, opts }); L.run = () => L.chain.get('c'); L.rows = () => L.chain.view('c').run.rows; L.list = () => L.chain.page('versions', { chatId: 'c' });
  /** Passes until the run rests. A wait is jumped over. */
  L.go = async (ms = 60_000) => { for (const end = Date.now() + ms; Date.now() < end && L.run() && (['working', 'waiting'].includes(L.run().state) || L.run().op || L.chain.working());) { await L.chain.tick(); if (L.run()?.waitUntil > L.clock) L.clock = L.run().waitUntil; await sleep(1); } return L.chain.view('c')?.run; };
  /** A normal end of the app; the saves write their last word before the folder is opened again. An act that was under way opens them once more: in the app its process is gone. */
  L.close = async () => { L.chain.close(); await sleep(150); await L.points?.close(); await sleep(20); }; L.numbers = () => L.rows().map(r => [r.seq, r.state, r.n]);
  t.after(async () => { await L.close(); rmSync(base, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }); }); return L.open();
}
