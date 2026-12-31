// The page's side of goals and plans: real page modules, real host, real Harness, scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { askedFor, skip, until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost, sources } from './helpers/goals-page.mjs';
const opt = { skip, timeout: 110_000 };
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open
const show = (t, k, v) => t.diagnostic(k + ': ' + (typeof v === 'string' ? v : JSON.stringify(v)));
const rows = chat => (chat?.messages ?? []).map(m => `${m.role}: ${(m.content || '').replace(/\s+/g, ' ').slice(-50)}${m.error ? ' ERROR ' + m.error.slice(0, 60) : ''}${m.streaming ? ' (streaming)' : ''}`);

/** A chat whose goal was stopped, open in this window. */
async function pausedGoal(h, w, line) {
  w.S.selectRemoteModel(h.model);
  const id = w.S.newSession().id; w.S.setChatPreferences(id, { mode: 'bypass' });
  const run = w.S.sendMessage('/goal ' + line); await until(() => askedFor(h.worker, line.slice(0, 10)), 'the goal runs', 60_000); await wait(700);
  w.S.stopSession(id); await run; await until(() => w.G.goalOf(id)?.phase === 'paused', 'paused'); await w.S.flushSessions();
  return id;
}

for (const [n, name, act] of [['a', 'Resume', w => w.S.resumeGoal()], ['b', 'a typed message', w => w.S.sendMessage('How is it going? SCRIPT:echo x')]])
  test(`C9${n} ${name} in a second window during a run keeps the first window's answer in the chat`, opt, async t => {
    const h = await realHost(t), a = await openWindow('a', h.base);
    const id = await pausedGoal(h, a, 'Long work SCRIPT:slowboth two');
    const b = await openWindow('b', h.base); b.S.selectSession(id); b.S.selectRemoteModel(h.model); await until(() => b.chat(id)?.messages?.length && !b.chat(id).summary, 'chat open in B'); await b.G.loadGoal(id);
    show(t, 'B before', b.sees(id));
    const t0 = Date.now(), runA = a.S.resumeGoal(); let shown = null;
    if (n === 'a') { shown = b.sees(id); await wait(60); show(t, 'B 60 ms after A pressed Resume', b.sees(id)); }
    else { await until(() => b.G.goalOf(id)?.phase === 'active', 'B sees it work'); await wait(300); show(t, 'B while A runs', b.sees(id) + ' | B busy: ' + b.S.getState().streaming); }
    const runB = act(b); let turned = null;
    void (async () => { while (turned === null && Date.now() - t0 < 20_000) { if (b.G.goalOf(id)?.phase === 'active') turned = Date.now() - t0; await wait(10); } })();
    await runB; show(t, 'rows in B', rows(b.chat(id))); await wait(400); if (n === 'a') show(t, 'ms until B stopped offering Resume', turned);
    await runA; await a.S.flushSessions(); await wait(300);
    show(t, 'rows in A', rows(a.chat(id))); show(t, 'A sessionSave', a.S.getState().sessionSave);
    const file = await h.api('/api/chats/' + id); show(t, 'main chat file', rows(file.session)); show(t, 'conflict copies', (await h.api(`/api/chats/${id}/conflicts`)).versions?.length ?? 0);
    assert.ok(file.session.messages.some(m => m.role === 'assistant' && m.content.includes('w99')),'the chat file holds the answer'); assert.equal(a.S.getState().sessionSave, null);
  });

test('C11 after a lost event stream the page shows the goal, plan and queue as they are now', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base), b = await openWindow('b', h.base);
  const id = await pausedGoal(h, a, 'Long work SCRIPT:firstslow z');
  await b.S.applyChatChange(id, null, false); b.S.selectSession(id); b.S.selectRemoteModel(h.model); await b.G.loadGoal(id); show(t, 'B before the PC sleeps', b.sees(id));
  const calls = []; const real = globalThis.fetch; globalThis.fetch = (u, i) => { calls.push(String(u).replace(h.base, '')); return real(u, i); };
  const src = b.source; src.sleep(); show(t, 'B connection', b.S.getState().connection);
  await a.S.resumeGoal(); show(t, 'A after the goal ended', a.sees(id)); show(t, 'host now', (await h.api('/api/goal?chatId=' + id)).goal);
  calls.length = 0; b.source.wake(); await until(() => calls.some(c => c.startsWith('/api/chat/active')), 'B connected again'); await wait(1500);
  show(t, 'B asked for', [...new Set(calls)].filter(c => /goal|plan|queue|chats|active/.test(c))); show(t, 'B after the PC woke', b.sees(id)); show(t, 'B chat rows', rows(b.chat(id)).length); show(t, 'A chat rows', rows(a.chat(id)).length);
  assert.equal(b.G.goalOf(id)?.phase, 'complete');
  // The same with a list that works on and a message that waits behind it.
  b.source.sleep(); const list = a.S.sendMessage('/goal Work: 1. First thing SCRIPT:goalstep 2. Second thing SCRIPT:firstslow y 3. Third thing SCRIPT:goalstep').catch(() => {});
  await until(() => a.P.planOf(id)?.steps[1]?.state === 'running', 'step 2', 60_000); await a.P.queueMessage(id, 'Say it in German.');
  assert.deepEqual([b.P.planOf(id), b.P.queueOf(id).length], [null, 0], 'B knows nothing of them yet');
  calls.length = 0; b.source.forget(); b.source.wake(); await until(() => b.P.planOf(id) && b.P.queueOf(id).length, 'the plan and the waiting message in B');
  globalThis.fetch = real;
  assert.deepEqual(b.P.planOf(id).steps.map(s => s.state), ['done', 'running', 'pending']); assert.deepEqual(b.P.queueOf(id).map(m => m.text), ['Say it in German.']);
  a.S.stopSession(id); await list;
});

test('C7d after an app restart the open chat shows its paused goal', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base);
  const id = await pausedGoal(h, a, 'Long work SCRIPT:firstslow z'); show(t, 'before', a.sees(id));
  await h.stop(); await h.start();
  const b = await openWindow('b', h.base); b.S.selectSession(id); await b.G.loadGoal(id); await b.P.loadPlan(id); show(t, 'goal chat after the restart', b.sees(id));
  assert.match(b.sees(id), /Resume the goal/);
});

test('C3b the dock of a plan whose app was killed offers Resume', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base);
  a.S.selectRemoteModel(h.model); const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  const run = a.S.sendMessage('/goal Work: 1. First thing SCRIPT:goalstep 2. Second thing SCRIPT:firstslow m 3. Third thing SCRIPT:goalstep').catch(() => {});
  await until(() => a.P.planOf(id)?.steps[1]?.state === 'running', 'step 2', 60_000); await wait(800); show(t, 'before', a.sees(id));
  await a.S.flushSessions(); await h.stop(); await run; await h.start();
  const b = await openWindow('b', h.base); b.S.selectSession(id); await b.G.loadGoal(id); await b.P.loadPlan(id); show(t, 'after the restart', b.sees(id)); show(t, 'plan', b.P.planOf(id)?.state ?? null);
  show(t, 'Check status answers active', await b.P.planStillRunning(id));
  assert.match(b.sees(id), /\[Resume/);
});
