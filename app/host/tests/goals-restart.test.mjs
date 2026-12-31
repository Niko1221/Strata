// Goals and plans across an app that was closed or killed. A real second host process is killed; a new bridge opens the same data folder.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openBridge, skip, startScriptedWorker, states, until, wait, words } from './helpers/goals-rig.mjs';
const opt = { skip, timeout: 110_000 };
const show = (t, k, v) => t.diagnostic(k + ': ' + (typeof v === 'string' ? v : JSON.stringify(v)));

async function killed(t, kind) {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'goals-'));
  const child = spawn(process.execPath, [fileURLToPath(new URL('./helpers/goals-child.mjs', import.meta.url)), dir, worker.url, kind], { stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true });
  let said = ''; child.stdout.on('data', d => { said += d; });
  await until(() => said.includes('READY'), 'the first host', 60_000);
  const gone = new Promise(r => child.once('exit', r)); child.kill('SIGKILL'); await gone;
  const boxes = [];
  t.after(async () => { for (const b of boxes) try { await b.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  const open = () => { const r = openBridge(worker, dir); boxes.push(r); return r; };
  return { worker, dir, open };
}

test('C3 a plan whose app was killed can be resumed', opt, async t => {
  const k = await killed(t, 'plan'), id = 'k';
  show(t, 'plans.json after the kill', states(JSON.parse(readFileSync(join(k.dir, 'agent', 'plans.json'), 'utf8'))[0]));
  const r = k.open(), plan = r.bridge.planState(id); show(t, 'GET /api/plan after the restart', states(plan));
  show(t, 'chat running (Check status)', r.bridge.isRunning(id));
  const click = r.say(id, { plan: plan.id }); await click.done; show(t, 'start-goal answers', words(click.out).slice(0, 160)); show(t, 'plan', states(r.bridge.planState(id)));
  if (r.bridge.planState(id).state !== 'done') { const g = r.say(id, '/goal resume'); await g.done; show(t, '/goal resume', words(g.out).slice(-120)); show(t, 'plan after /goal resume', states(r.bridge.planState(id))); show(t, 'goal', await r.bridge.goalState(id)); }
  assert.equal(states(plan), 'paused [done, pending, pending]', 'the dock offers Resume');
  assert.equal(states(r.bridge.planState(id)), 'done [done, done, done]');
});

test('a list that was paused in 0.2.1 goes on after the update, by the button and typed', opt, async t => {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'goals-')), file = join(dir, 'agent', 'plans.json'); let r = openBridge(worker, dir);
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  for (const id of ['button', 'typed']) {
    const a = r.say(id, `/goal Build the tower:\n1. First SCRIPT:goalstep a\n2. Second SCRIPT:firstslow ${id}\n3. Third SCRIPT:goalstep c`);
    await until(() => words(a.out).includes('w3 '), 'step 2 of ' + id); await r.stop(id); await a.done;
    // What 0.2.1 leaves: its own words for the step, and a plan that names neither the words nor the goal.
    const plan = r.bridge.planState(id), goal = await r.view(id), objective = `Overall aim: ${plan.title}. You are on step 2 of 3: ${plan.steps[1].text}. Already done: 1. ${plan.steps[0].text}. Do only this step, check that it worked, and then finish the goal. The next steps are handled separately: do not start them.`;
    await r.bridge._debug().rt.gw.rpc('goals/edit', { agentId: r.bridge.sessionOf(id), ref: { id: goal.id, revision: goal.revision }, request: { objective } });
  }
  await r.bridge.close(); rmSync(join(dir, 'agent', 'goals.json'));
  const plans = JSON.parse(readFileSync(file, 'utf8')); for (const p of plans) for (const s of p.steps) { delete s.objective; delete s.goalId; } writeFileSync(file, JSON.stringify(plans));
  r = openBridge(worker, dir);
  for (const id of ['button', 'typed']) {
    assert.equal(states(r.bridge.planState(id)), 'paused [done, pending, pending]');
    const go = r.say(id, id === 'typed' ? '/goal resume' : { plan: r.bridge.planState(id).id }); await go.done;
    assert.equal(states(r.bridge.planState(id)), 'done [done, done, done]', id + ': ' + words(go.out).slice(-200));
  }
});

test('a list goes on although the session of the chat lost its newest part and still holds the goal of an earlier point, by the button and typed', opt, async t => {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'goals-')), file = join(dir, 'agent', 'plans.json'); let r = openBridge(worker, dir);
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  for (const id of ['button', 'typed']) { const a = r.say(id, `/goal Build the tower:\n1. First SCRIPT:firstslow ${id}\n2. Second SCRIPT:goalstep b\n3. Third SCRIPT:goalstep c`); await until(() => words(a.out).includes('w3 '), 'point 1 of ' + id); await r.stop(id); await a.done; }
  await r.bridge.close(); const plans = JSON.parse(readFileSync(file, 'utf8')); for (const p of plans) { p.steps[0].state = 'done'; if (p.chatId === 'typed') p.steps[1].goalId = 'its try is lost'; } writeFileSync(file, JSON.stringify(plans));   // the list is one point further than the log
  r = openBridge(worker, dir);
  for (const id of ['button', 'typed']) {
    const seen = worker.requests.length, go = r.say(id, id === 'typed' ? '/goal resume' : { plan: r.bridge.planState(id).id }); await go.done;
    assert.ok(worker.requests.slice(seen).some(q => /step 2 of 3: Second/.test(q.raw)), id + ': point 2 was given to the model');
    assert.equal(states(r.bridge.planState(id)), 'done [done, done, done]', id + ': ' + JSON.stringify(go.out.at(-1)).slice(0, 300));
  }
});

test('C7a after a kill the unfinished goal is shown as paused at once', opt, async t => {
  const k = await killed(t, 'goal'), id = 'k', r = k.open();
  const g = await r.bridge.goalState(id); show(t, 'goal bar after the restart', g);
  await r.say(id, 'SCRIPT:echo hi').done; const later = await r.bridge.goalState(id); show(t, 'after one message', later); const v = await r.view(id); show(t, 'harness', { phase: v?.phase, activation: v?.activation });
  const n = k.worker.requests.length; await wait(2000); show(t, 'running', r.bridge.isRunning(id)); show(t, 'model requests in the next 2 s', k.worker.requests.length - n);
  assert.equal(g?.phase, 'paused'); assert.equal(later?.phase, 'paused');
});

test('C7b a goal the person paused is still shown after an orderly restart', opt, async t => {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'goals-')), id = 'o';
  let r = openBridge(worker, dir);
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  const a = r.say(id, '/goal Long work SCRIPT:firstslow p'); await until(() => words(a.out).includes('w3 '), 'round'); await r.stop(id); await a.done;
  show(t, 'before', await r.bridge.goalState(id)); await r.bridge.close(); r = openBridge(worker, dir);
  const g = await r.bridge.goalState(id); show(t, 'goal bar after the restart', g);
  const s = r.say(id, '/goal'); await s.done; show(t, 'typed /goal', words(s.out));
  const c = r.say(id, '/goal clear'); await c.done; show(t, 'typed /goal clear', words(c.out));
  const b = r.say(id, '/goal resume'); await b.done; show(t, 'typed /goal resume', words(b.out).slice(-80));
  assert.equal(g?.phase, 'paused'); assert.doesNotMatch(words(s.out), /No goal is set/);
});

test('C7c a goal survives the idle stop of the Harness', opt, async t => {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'goals-')), id = 'i';
  const r = openBridge(worker, dir, { idleMs: 1500 });
  t.after(async () => { try { await r.bridge.close(); } catch { /* closed */ } await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  const a = r.say(id, '/goal Long work SCRIPT:firstslow p'); await until(() => words(a.out).includes('w3 '), 'round'); await r.stop(id); await a.done;
  show(t, 'before', (await r.bridge.goalState(id))?.phase ?? null); await until(() => !r.bridge._debug().rt, 'idle stop');
  const g = await r.bridge.goalState(id); show(t, 'goal bar after the idle stop (15 minutes in the app)', g);
  let edit; try { edit = await r.bridge.goalControl({ chatId: id, action: 'clear' }); } catch (e) { edit = e.message; } show(t, 'Remove', edit);
  assert.equal(g?.phase, 'paused');
});
