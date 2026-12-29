// Claims about goals and plans, one test each. Every test states the right behaviour: red on 0.2.1.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rig, skip, wait, words, until, asked, askedFor, states, lastPrompt } from './helpers/goals-rig.mjs';
const opt = { skip, timeout: 110_000 };
const show = (t, k, v) => t.diagnostic(k + ': ' + (typeof v === 'string' ? v : JSON.stringify(v)));

test('C1 resume after a cleared plan runs only the new goal', opt, async t => {
  const r = await rig(t), id = 'c1';
  const plan = await r.plan(id, 'Old plan', ['Old one SCRIPT:goalstep', 'Old two SCRIPT:firstslow old', 'Old three SCRIPT:goalstep']);
  const a = r.say(id, { plan: plan.id }); await r.stepRunning(id, 1); await wait(500); await r.stop(id); await a.done;
  show(t, 'after stop', states(r.bridge.planState(id)));
  const c = r.say(id, '/goal clear'); await c.done; show(t, 'typed clear', words(c.out)); show(t, 'after clear', states(r.bridge.planState(id)));
  const b = r.say(id, '/goal Brand new aim SCRIPT:firstslow new'); await until(() => askedFor(r.worker, 'Brand new aim'), 'new goal'); await wait(300);
  const bar = await r.bridge.goalState(id); show(t, 'bar during the new goal', bar);
  await r.stop(id); await b.done;
  const before = r.worker.requests.length;
  const g = r.say(id, '/goal resume'); await g.done;
  show(t, 'after resume', states(r.bridge.planState(id)));
  show(t, 'summary of step 2', r.bridge.planState(id).steps[1].summary ?? 'none');
  const sent = r.worker.requests.slice(before);
  const old3 = sent.filter(q => lastPrompt(q).includes('You are on step 3 of 3')).length; show(t, 'requests that carry out old step 3', old3);
  show(t, 'requests that ask for old step 2 after resume', sent.filter(q => lastPrompt(q).includes('You are on step 2 of 3')).length);
  assert.equal(bar.step, undefined, 'the bar shows the new goal, not the old plan');
  assert.match(bar.objective, /Brand new aim/);
  assert.equal(old3, 0, 'the abandoned step 3 is not carried out');
  assert.notEqual(r.bridge.planState(id).steps[1].state, 'done');
});

test('C1b the same after the model of the plan went silent', opt, async t => {
  const r = await rig(t, { stallMs: 6000 }), id = 'c1b';
  const plan = await r.plan(id, 'Old plan', ['Old one SCRIPT:goalstep', 'Old two SCRIPT:hangonce old', 'Old three SCRIPT:goalstep']);
  const a = r.say(id, { plan: plan.id }); await a.done; show(t, 'stalled run', words(a.out).slice(-160)); show(t, 'plan', states(r.bridge.planState(id)));
  // The silent run keeps its goal, so a new one is refused until the old one is removed.
  const no = r.say(id, '/goal Brand new aim SCRIPT:firstslow new'); await no.done; show(t, 'new goal over the kept one', words(no.out));
  assert.equal(askedFor(r.worker, 'Brand new aim'), 0, 'the kept goal is not replaced unasked');
  await r.say(id, '/goal clear').done;
  const b = r.say(id, '/goal Brand new aim SCRIPT:firstslow new'); await until(() => askedFor(r.worker, 'Brand new aim'), 'new goal'); await wait(300); await r.stop(id); await b.done;
  const before = r.worker.requests.length;
  const g = r.say(id, '/goal resume'); await g.done; show(t, 'after resume', states(r.bridge.planState(id)));
  assert.equal(r.worker.requests.slice(before).filter(q => lastPrompt(q).includes('You are on step 3 of 3')).length, 0, 'the abandoned step 3 is not carried out');
});

test('C2 a plan refused because of an older goal never claims steps', opt, async t => {
  const r = await rig(t), id = 'c2';
  const o = r.say(id, '/goal Translate the manual SCRIPT:firstslow old'); await until(() => askedFor(r.worker, 'Translate the manual'), 'old goal'); await wait(300); await r.stop(id); await o.done;
  const plan = await r.plan(id, 'Tests', ['Write the tests SCRIPT:goalstep', 'Run the tests SCRIPT:goalstep']);
  const s = r.say(id, { plan: plan.id }); await s.done; show(t, 'start', words(s.out));
  const p = r.bridge.planState(id); show(t, 'after the refused start', states(p) + ' goalStarted ' + p.goalStarted);
  const before = r.worker.requests.length;
  const g = r.say(id, { plan: plan.id }); await g.done;
  const after = r.bridge.planState(id); show(t, 'second press', states(after)); show(t, 'text', words(g.out));
  const sent = r.worker.requests.slice(before), old = sent.filter(q => lastPrompt(q).includes('Translate the manual')).length;
  show(t, 'requests for the old goal', old);
  show(t, 'requests for step 1 / step 2', [1, 2].map(n => sent.filter(q => lastPrompt(q).includes(`You are on step ${n} of 2`)).length));
  assert.equal(after.steps[0].state === 'done' && !asked(r.worker, 1), false, 'step 1 is not done when it was never sent');
  assert.equal(old, 0, 'the old goal does not run from the plan button');
  assert.equal(after.state, 'proposed', 'the card offers Start again');
  const c = r.say(id, '/goal clear'); await c.done;
  await r.say(id, { plan: plan.id }).done; show(t, 'after /goal clear and Start', states(r.bridge.planState(id)));
  assert.equal(r.bridge.planState(id).state, 'done');
});

test('C2b a numbered /goal refused because of a paused plan keeps that plan and claims nothing', opt, async t => {
  const r = await rig(t), id = 'c2b';
  const plan = await r.plan(id, 'Old plan', ['Old one SCRIPT:goalstep', 'Old two SCRIPT:firstslow old', 'Old three SCRIPT:goalstep']);
  const a = r.say(id, { plan: plan.id }); await r.stepRunning(id, 1); await wait(300); await r.stop(id); await a.done; show(t, 'before', r.bridge.planState(id).title + ' ' + states(r.bridge.planState(id)));
  const s = r.say(id, '/goal New work: 1. New one SCRIPT:goalstep 2. New two SCRIPT:goalstep'); await s.done; show(t, 'answer', words(s.out));
  const p = r.bridge.planState(id); show(t, 'plan after the refusal', p.title + ' ' + states(p));
  const before = r.worker.requests.length; await r.say(id, '/goal resume').done; const q = r.bridge.planState(id); show(t, 'after /goal resume', q.title + ' ' + states(q));
  const sent = r.worker.requests.slice(before); show(t, 'requests for New one', sent.filter(x => lastPrompt(x).includes('on step 1 of 2')).length); show(t, 'requests for Old three', sent.filter(x => lastPrompt(x).includes('step 3 of 3')).length);
  assert.equal(p.title, 'Old plan'); assert.equal(q.title + ' ' + states(q), 'Old plan done [done, done, done]');
});

for (const [n, name, script, extra] of [['a', 'a reply cut by the length limit', 'badseq length x.txt', {}], ['b', 'a refused model request', 'refuse', {}], ['c', 'a silent model', 'hangonce x', { stallMs: 5000 }]])
  test(`C4${n} ${name} leaves the goal paused and visible`, opt, async t => {
    const r = await rig(t, extra), id = 'c4' + n;
    const a = r.say(id, '/goal Long work SCRIPT:' + script); await a.done;
    const last = a.out.at(-1);
    show(t, 'still running', r.bridge.isRunning(id)); show(t, 'end', `${last.type} ${last.finishReason ?? last.message}`); show(t, 'last goal event', r.events.goal.at(-1) ?? null);
    const g = await r.bridge.goalState(id); show(t, 'goalState (reload)', g);
    if (r.bridge.sessionOf(id)) { const v = await r.view(id); show(t, 'harness', { phase: v?.phase, activation: v?.activation }); }
    const n0 = r.worker.requests.length; await wait(2000); show(t, 'model requests in the next 2 s', r.worker.requests.length - n0);
    const told = r.events.goal.at(-1)?.phase;
    if (n === 'c') { const again = r.say(id, '/goal resume'); await again.done; show(t, 'resume', words(again.out).slice(0, 200)); }
    assert.equal(told, 'paused', 'the bar is told: paused'); assert.equal(g?.phase, 'paused', 'a reload shows paused');
  });

for (const [n, name, first, extra] of [['a', 'went silent', 'One SCRIPT:hangonce z', { stallMs: 6000 }], ['b', 'was stopped during its closing words', 'One SCRIPT:slowclose z', {}]])
  test(`C5${n} a plan whose step ${name} can be resumed`, opt, async t => {
    const r = await rig(t, extra), id = 'c5' + n;
    const plan = await r.plan(id, 'P', [first, 'Two SCRIPT:goalstep', 'Three SCRIPT:goalstep']);
    const a = r.say(id, { plan: plan.id });
    if (n === 'b') { await until(() => words(a.out).includes('w5 '), 'closing words'); show(t, 'harness goal', (await r.view(id)).phase); await r.stop(id); }
    await a.done; show(t, 'first run ends', words(a.out).slice(-150)); show(t, 'plan', states(r.bridge.planState(id)));
    for (let i = 0; i < 2 && r.bridge.planState(id).state !== 'done'; i++) { const b = r.say(id, { plan: plan.id }); await b.done; show(t, 'Resume click ' + (i + 1), words(b.out).slice(-160)); show(t, 'plan', states(r.bridge.planState(id))); }
    assert.equal(states(r.bridge.planState(id)), 'done [done, done, done]');
  });

test('C6 editing the title in the bar keeps the running step', opt, async t => {
  const r = await rig(t), id = 'c6';
  const plan = await r.plan(id, 'Paint the house', ['One SCRIPT:goalstep', 'Two SCRIPT:firstslow q', 'Three SCRIPT:goalstep']);
  const a = r.say(id, { plan: plan.id }); await r.stepRunning(id, 1); await wait(300); await r.stop(id); await a.done;
  const bar = await r.bridge.goalState(id); show(t, 'text in the edit box', bar.objective);
  const e = await r.bridge.goalControl({ chatId: id, action: 'edit', text: bar.objective + ' in blue SCRIPT:goalstep' }); show(t, 'bar after the edit', e.goal);
  const view = await r.view(id); show(t, 'objective the model gets', view.objective);
  const before = r.worker.requests.length;
  const b = r.say(id, { plan: plan.id }); await b.done; show(t, 'plan', states(r.bridge.planState(id)));
  const sent = r.worker.requests.slice(before);
  show(t, 'newest prompt after resume', lastPrompt(sent[0]).replace(/\s+/g, ' ').slice(0, 500));
  show(t, 'aim named in step 3', /Overall aim: [^.]*\./.exec(sent.map(q => lastPrompt(q)).find(x => x.includes('step 3 of 3')) ?? '')?.[0] ?? 'none');
  assert.match(e.goal.objective, /in blue/, 'the bar shows the new words');
  assert.match(view.objective, /step 2 of 3/, 'the step is still what the model is asked to do');
});

test('C8 Remove ends the running round', opt, async t => {
  const r = await rig(t), id = 'c8';
  const a = r.say(id, '/goal Wrong path SCRIPT:slow 200'); await until(() => words(a.out).includes('w10 '), 'text');
  const t0 = Date.now(); const res = await r.bridge.goalControl({ chatId: id, action: 'clear' }); show(t, 'answer after ms', Date.now() - t0); show(t, 'goal', res);
  await wait(2500); const still = r.bridge.isRunning(id); show(t, 'still running 2.5 s later', still);
  await a.done; const m = [...words(a.out).matchAll(/w(\d+) /g)].at(-1)[1]; show(t, 'last word', 'w' + m + ', run over after ms ' + (Date.now() - t0));
  show(t, 'goal now', await r.bridge.goalState(id));
  assert.equal(still, false, 'nothing runs after Remove');
  assert.equal(await r.bridge.goalState(id), null);
});

test('C10 typed /goal edit, complete and clear tell the goal bar', opt, async t => {
  const r = await rig(t), id = 'c10', miss = [];
  const paused = async (name, key) => { const a = r.say(id, `/goal ${name} SCRIPT:firstslow ${key}`); await until(() => askedFor(r.worker, name), 'goal'); await wait(300); await r.stop(id); await a.done; };
  const typed = async line => {
    const n = r.events.goal.length, s = r.say(id, line); await s.done; await wait(200);
    const told = r.events.goal.length - n + s.out.filter(f => f.type === 'goal').length;
    show(t, line, `${words(s.out)} | told the page ${told} times, bar still holds ${JSON.stringify(r.events.goal.at(-1))}`); if (!told) miss.push(line);
  };
  await paused('First aim', 'k'); await typed('/goal edit Second aim'); await typed('/goal clear');
  await paused('Third aim', 'm'); await typed('/goal complete');
  assert.deepEqual(miss, []);
});

test('C12 a queued message reaches the assistant between steps when the page is closed', opt, async t => {
  const r = await rig(t), id = 'c12';
  const plan = await r.plan(id, 'P', ['One SCRIPT:goalstep', 'Two SCRIPT:goalstep', 'Three SCRIPT:goalstep']);
  const page = new AbortController(); let q;
  const a = r.say(id, { plan: plan.id }, { signal: page.signal, onFrame: f => { if (!q && f.type === 'plan-step' && f.state === 'running') { q = r.bridge.queueMessage({ chatId: id, text: 'Use the colour green SCRIPT:echo noted' }); setTimeout(() => page.abort(), 0); } } });
  await a.done; const requestId = a.out.find(f => f.requestId)?.requestId; await until(() => !r.bridge.isRunning(id), 'run ends');
  const got = r.worker.requests.filter(x => x.raw.includes('Use the colour green')).length;
  show(t, 'plan', states(r.bridge.planState(id))); show(t, 'requests that carry the message', got); show(t, 'queue left', r.bridge.takeQueue(id));
  const back = []; await r.bridge.attach({ chatId: id, requestId, onFrame: f => back.push(f) })?.ended;
  show(t, 'reload replay', back.map(f => f.type + (f.followUps ? ' ' + JSON.stringify(f.followUps) : '')).join(', '));
  assert.ok(got > 0, 'the assistant saw the message');
  assert.equal(back.flatMap(f => f.followUps ?? []).length, 1, 'the page that comes back shows it once');
});
