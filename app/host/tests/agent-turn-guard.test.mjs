// The turn guard: a search-heavy /plan that keeps failing searches and rewriting its plan is stopped by the app and ends with a plain message;
// a turn with no answer never ends silently. The pure counting always runs; the end-to-end ones need a built Harness (STRATA_HARNESS_DIR) and
// run the real search code on a pretend web that refuses (no network).
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { TurnGuard, GUARD_LIMITS, GUARD_NOTES, guardNote, BACKGROUND_JOB_NOTE, CONTINUATION_PROMPTS, BackgroundJobTracker, endsWithAnnouncementColon, formatTurnGuardLog } from '../server/agent/turn-guard.mjs';
import { ProgressGuard } from '../server/agent/progress-guard.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const HARNESS = process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

const search = (id, state, result = '') => ({ id, name: 'web_search', state, result });
const LIMITED = 'Web search is limited right now. Try again in a minute, or add a search key (Exa, Perplexity or DeepSeek) in Settings → Tools → Web search. Do not retry this search';

test('three failed searches in a row stop the turn; a search that worked starts the count again', () => {
  const g = new TurnGuard({ plan: true });
  assert.equal(g.card(search('a', 'running')), null, 'a running search is not counted yet');
  assert.equal(g.card(search('a', 'error', LIMITED)), null);
  assert.equal(g.card(search('a', 'error', LIMITED)), null, 'the same card twice is one search');
  assert.equal(g.card(search('b', 'done', 'three results')), null);
  assert.equal(g.card(search('c', 'error', LIMITED)), null);
  assert.equal(g.card(search('d', 'done', LIMITED)), null, 'a refusal that arrives as a normal result still counts');
  assert.equal(g.card(search('e', 'error', LIMITED)), 'searches-failed');
  assert.equal(g.card(search('f', 'error', LIMITED)), 'searches-failed', 'once stopped it stays stopped');
  assert.equal(g.searches, 5);
});

test('other tools are not searches; too many searches in one turn stop it even when they work', () => {
  const g = new TurnGuard({ plan: true });
  for (let i = 0; i < 50; i++) assert.equal(g.card({ id: `r${i}`, name: 'read', state: 'done' }), null);
  for (let i = 0; i < GUARD_LIMITS.searchesPlan - 1; i++) assert.equal(g.card(search(`s${i}`, 'done', 'ok')), null);
  assert.equal(g.card(search('last', 'done', 'ok')), 'searches');
  const t = new TurnGuard({ plan: false });
  for (let i = 0; i < GUARD_LIMITS.searchesTurn - 1; i++) assert.equal(t.card(search(`s${i}`, 'done', 'ok')), null);
  assert.equal(t.card(search('last', 'done', 'ok')), 'searches');
});

test('a plan turn that writes its numbered plan from 1. again and again is stopped; a single plan is not', () => {
  const g = new TurnGuard({ plan: true });
  const plan = '## Plan\n\n1. First\n2. Second\n3. Third\n\n';
  let reason = null;
  for (let i = 0; i < GUARD_LIMITS.planRewrites - 1; i++) reason ??= g.text(plan);
  assert.equal(reason, null, `${GUARD_LIMITS.planRewrites - 1} versions are fine`);
  assert.equal(g.text(plan), 'rewrites');
  const one = new TurnGuard({ plan: true });
  for (const piece of ['Some looking around.\n\n## Plan\n\n', '1. First\n', '2. Second\n', '   1. a sub point\n', '3. Third\n']) assert.equal(one.text(piece), null, piece);
  const ordinary = new TurnGuard({ plan: false });
  for (let i = 0; i < 10; i++) assert.equal(ordinary.text(plan), null, 'only a plan turn counts rewrites');
});

test('a turn that ends with no words reports whether any tool work was done', () => {
  const g = new TurnGuard();
  const done = { kind: 'completed' };
  assert.equal(g.silent({ ended: done, wrote: false }), 'empty');
  assert.equal(g.silent({ ended: done, wrote: false, acted: true }), 'work-only', 'tool cards alone do not finish the answer');
  assert.equal(g.silent({ ended: done, wrote: true }), null, 'there are words: nothing to add');
  assert.equal(g.silent({ ended: { kind: 'error', error: { message: 'x' } }, wrote: false }), null, 'an error says why by itself');
  assert.equal(g.silent({ ended: done, wrote: false, stoppedByPerson: true }), null, 'Stop is the person\'s own');
});

test('every message is a plain sentence with a next step, carries its interface key, and is in the catalog in all supported languages', () => {
  const langs = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  const idOf = text => Object.entries(catalogs.en).find(([, v]) => v === text)?.[0];
  for (const [reason, text] of Object.entries(GUARD_NOTES)) {
    const frame = guardNote(reason);
    assert.equal(frame.type, 'delta'); assert.equal(frame.key, text); assert.equal(frame.own, true);
    assert.ok(text.length < 220, reason);
    assert.match(text, /(Try again|Tell me|Say|Send|approve|resume)/i, `${reason} gives a next step`);
    const id = idOf(text);
    assert.ok(id, `${reason} is in the English catalog`);
    for (const l of langs) assert.ok(catalogs[l][id]?.trim(), `${reason} in ${l}`);
  }
});

// ------------------------------------------------------------------------------------------------ with the real Harness

async function rig(t, options = {}) {
  const worker = await startScriptedWorker({ chunkDelayMs: 5 });
  const dir = mkdtempSync(join(tmpdir(), 'strata-guard-'));
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  const logs = [];
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: options.context ?? 32768, slots: 2 }], connections: () => [],
    // these chats are in Manual and search without a person at the card: the Settings switch that skips the web question is on
    tools: () => ({ off: new Set(), search: { provider: 'builtin', key: '' }, servers: {}, webWithoutAsking: true }),
    env: process.env, startTimeoutMs: 90_000, searchMock: 'limited', log: l => logs.push(l) });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return { worker, bridge, ws, logs, base: (chatId, onFrame) => ({ chatId, workspacePath: ws, mode: 'manual', onFrame }) };
}
const words = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');

test('progress follows changed results and recognizes reordered arguments and repeated outcomes', () => {
  const guard = new ProgressGuard();
  const step = (id, args, result, isError) => {
    guard.observe({ type: 'tool/call', data: { callId: id, name: 'read', arguments: args } });
    guard.observe({ type: 'tool/result', data: { message: { toolCallId: id, content: [{ type: 'text', text: result }], isError } } });
    return guard.observe({ type: 'step/end' });
  };
  for (let i = 0; i < 30; i++) assert.equal(step(i + 1, { path: 'x' }, String(i)), null);
  assert.equal(step(31, '{"path":"x","offset":0}', 'same'), null);
  for (let i = 32; i < 34; i++) assert.equal(step(i, '{"offset":0,"path":"x"}', 'same'), null);
  assert.equal(step(34, { path: 'x', offset: 0 }, 'same'), 'repeated-work');
});

test('#9401: a status check repeated between distinct work is not a loop; a cycle with nothing new still is', () => {
  const guard = new ProgressGuard();
  let id = 0;
  const step = (name, args, result) => {
    id += 1;
    guard.observe({ type: 'tool/call', data: { callId: id, name, arguments: args } });
    guard.observe({ type: 'tool/result', data: { message: { toolCallId: id, content: [{ type: 'text', text: result }], isError: false } } });
    return guard.observe({ type: 'step/end' });
  };
  // the Unity-MCP run of the report: the same refresh answer at steps far apart, with distinct reads and edits between them
  for (let i = 0; i < 8; i++) {
    assert.equal(step('refresh_unity', { compile: 'request', wait_for_ready: true }, '{"success":true,"message":"Refresh requested."}'), null, 'refresh ' + i);
    assert.equal(step('read', { path: 'Assets/Script' + i + '.cs' }, 'class S' + i + ' {}'), null);
  }
  // A, B, A, B with no new result in between: stopped on the fourth repeat since the last new result
  const loop = new ProgressGuard();
  const cycle = (key) => {
    id += 1;
    loop.observe({ type: 'tool/call', data: { callId: id, name: 'read', arguments: { path: key } } });
    loop.observe({ type: 'tool/result', data: { message: { toolCallId: id, content: [{ type: 'text', text: 'same ' + key }], isError: false } } });
    return loop.observe({ type: 'step/end' });
  };
  const seen = [];
  for (let i = 0; i < 12 && !seen.includes('repeated-work'); i++) seen.push(cycle(i % 2 ? 'b' : 'a'));
  assert.equal(seen.at(-1), 'repeated-work');
  assert.ok(seen.length <= 8, 'a two-call loop is still stopped quickly: ' + seen.length);
});

test('changing errors do not let a run retry indefinitely', () => {
  const guard = new ProgressGuard();
  for (let id = 1; id <= 12; id++) {
    guard.observe({ type: 'tool/call', data: { callId: id, name: 'read', arguments: { path: String(id) } } });
    guard.observe({ type: 'tool/result', data: { message: { toolCallId: id, content: [{ type: 'text', text: 'missing' }], isError: true } } });
    assert.equal(guard.observe({ type: 'step/end' }), id === 12 ? 'no-progress' : null);
  }
});

const resultStep = (guard, name, args, text) => {
  guard.observe({ type: 'tool/call', data: { callId: 'call', name, arguments: args } });
  guard.observe({ type: 'tool/result', data: { message: { toolCallId: 'call', isError: false, content: [{ type: 'text', text }] } } });
  return guard.observe({ type: 'step/end' });
};

test('one quick call 40 times is a loop, also when every answer is new; a slow one is not', t => {
  t.mock.timers.enable({ apis: ['Date'], now: 1e12 });
  const quick = new ProgressGuard(); for (let i = 1; i <= 40; i++) assert.equal(resultStep(quick, 'read', { path: 'x' }, 'line ' + i), i === 40 ? 'no-progress' : null, String(i));
  const slow = new ProgressGuard(); for (let i = 1; i <= 50; i++) {
    slow.observe({ type: 'tool/call', data: { callId: 'c', name: 'read', arguments: { path: 'x' } } }); t.mock.timers.tick(11_000);
    slow.observe({ type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text: 'line ' + i }] } } }); assert.equal(slow.observe({ type: 'step/end' }), null);
  }
});

test('an answer that says one passage again and again is stopped, unless the person asked for exactly that', () => {
  const passage = 'The quick brown fox jumps over the lazy dog. ', says = asked => {
    const guard = new ProgressGuard(); guard.asked = asked; let out = null;
    for (let i = 0; i < 100; i++) out ??= guard.observeStream({ type: 'chunk', attemptId: 1, chunk: { type: 'text-delta', text: passage.repeat(10) } });
    return out;
  };
  assert.equal(says('Write a story.'), 'repeated-answer'); assert.equal(says('Write this 1000 times: ' + passage), 'repeated-answer'); assert.equal(says('Go on with this text: ' + passage.repeat(4)), null);
});

test('goal rounds that wait for a long command are no loop; the same rounds without a wait still are', t => {
  t.mock.timers.enable({ apis: ['Date'], now: 1e12 });
  const run = (look, wait) => {
    const guard = new ProgressGuard(); let out = null;
    const see = (type, data = {}) => { out ??= guard.observe({ type, data }); };
    for (let i = 0; i < 14; i++) {
      if (look) { see('tool/call', { callId: `j${i}`, name: 'job_output', arguments: '{"job_id":"pwsh-1"}' }); see('tool/result', { message: { toolCallId: `j${i}`, content: [{ type: 'text', text: '(no new output)\n[status: running]' }] } }); }
      see('step/end'); t.mock.timers.tick(wait); see('turn/end');
    }
    return out;
  };
  assert.equal(run(true, 60_000), null); assert.equal(run(false, 60_000), null);
  assert.equal(run(true, 100), 'repeated-work'); assert.equal(run(false, 100), 'no-progress');
});

test('repeated test reports do not make progress by changing only runner durations', () => {
  const reports = [
    ['node --test fixture.mjs', n => '✔ check settings (' + n + '.123ms)\nℹ pass 1\nℹ duration_ms ' + n + '.4'],
    ['python -m pytest -q', n => '......... [100%]\n9 passed in ' + n + '.4s'],
    ['ctest --test-dir build', n => '1/1 Test #1: Settings .... Passed    ' + n + '.1 sec\nTotal Test time (real) = ' + n + '.1 sec'],
  ];
  for (const [command, report] of reports) {
    const guard = new ProgressGuard();
    for (let run = 1; run <= 4; run++) {
      const result = resultStep(guard, 'pwsh', { command, description: 'Run ' + run }, report(run));
      assert.equal(result, run === 4 ? 'repeated-work' : null, command);
    }
  }
});

test('test outcome changes, successful edits and non-test shell output still count as progress', () => {
  const guard = new ProgressGuard();
  const command = 'node --test fixture.mjs';
  for (let i = 1; i <= 5; i++) {
    if (i > 1) assert.equal(resultStep(guard, 'edit', { file_path: 'fixture.mjs', new_string: String(i) }, 'Changed the file.'), null);
    assert.equal(resultStep(guard, 'pwsh', { command }, '✔ check settings (1.123ms)\nℹ pass 1'), null);
  }
  for (let i = 1; i <= 5; i++) {
    assert.equal(resultStep(guard, 'bash', { command }, '✖ check settings (1.123ms)\nfound ' + i + ' unexpected values'), null);
    assert.equal(resultStep(guard, 'bash', { command: 'node --test fixture.mjs; node monitor.mjs' }, 'ℹ duration_ms ' + i), null);
  }
});

test('the real Harness stops repeated reads, while 14 distinct reads finish and report', { skip }, async t => {
  const r = await rig(t);
  for (let i = 0; i < 14; i++) writeFileSync(join(r.ws, `fixture-${i}.txt`), `fixture ${i}\n`);
  const repeat = [];
  const run = { ...r.base('repeat', f => repeat.push(f)), mode: 'plan', requestId: 'repeat-case', message: 'SCRIPT:repeatread' };
  await r.bridge.runTurn(run);
  assert.equal(repeat.at(-1).noteReason, 'repeated-work');
  const requests = directive => r.worker.requests.filter(q => q.directive === directive && q.toolNames.length);
  assert.ok(requests('repeatread').length >= 4 && requests('repeatread').length <= 5);
  const attached = [];
  const replay = r.bridge.attach({ chatId: 'repeat', requestId: 'repeat-case', onFrame: f => attached.push(f) });
  assert.equal(replay.live, false);
  const shown = list => list.reduce((s, f) => f.type === 'resync' ? f.content : f.type === 'delta' ? s + f.text : s, '');
  assert.equal(shown(attached), shown(repeat), 'the page that comes back has the text of the page that stayed');
  assert.equal(shown(attached).split(GUARD_NOTES['repeated-work']).length, 2, 'the closing sentence stands there once');
  assert.ok(attached.find(f => f.type === 'resync').said.some(l => l.key === GUARD_NOTES['repeated-work']), 'with its key, so the person reads it in the own language');
  assert.equal(attached.at(-1).noteReason, 'repeated-work');

  const work = [];
  await r.bridge.runTurn({ ...r.base('work', f => work.push(f)), mode: 'plan', message: 'SCRIPT:distinctreads' });
  assert.equal(requests('distinctreads').length, 15);
  assert.match(words(work), /Checked all fixtures/);
  assert.equal(work.at(-1).noteReason, undefined);
});

test('an empty completion after a real tool result is reported without repeating the empty request', { skip }, async t => {
  const r = await rig(t);
  writeFileSync(join(r.ws, 'fixture-0.txt'), 'completed step\n');
  const out = [];
  await r.bridge.runTurn({ ...r.base('empty-after-read', f => out.push(f)), mode: 'plan', message: 'SCRIPT:emptyafterread' });
  assert.equal(r.worker.requests.filter(q => q.directive === 'emptyafterread' && q.toolNames.length).length, 2);
  assert.ok(out.some(f => f.type === 'agent-tool' && f.tool.state === 'done'));
  assert.equal(out.at(-1).key, GUARD_NOTES['work-only']);
  assert.equal(out.at(-1).code, 'EMPTY_RESPONSE');
});

test('periodic reasoning stops during the stream; distinct reasoning and new attempts do not trip the guard', () => {
  const guard = new ProgressGuard();
  const frame = (text, attemptId) => ({ type: 'chunk', attemptId, chunk: { type: 'reasoning-delta', text } });
  for (let i = 0; i < 20; i++) assert.equal(guard.observeStream(frame(`${i}.`.repeat(30), i)), null);
  const distinct = Array.from({ length: 800 }, (_, i) => String(i)).join(' ');
  assert.equal(guard.observeStream(frame(distinct, 21)), null);
  const repeated = 'I will look again at the same option and retrace the same checks before deciding what to do. ';
  assert.equal(guard.observeStream(frame(repeated.repeat(24), 22)), 'repeated-thinking');
  // #9197: long (~900-char) repeated reasoning passages are also caught within the widened 8192-char / 2048-char window
  const wide = new ProgressGuard();
  const longBlock = Array.from({ length: 18 }, (_, i) => `Step ${i + 1}: re-checking the exact same fallback branch for this case. `).join('');
  assert.ok(longBlock.length > 600 && longBlock.length <= 2048);
  assert.equal(wide.observeStream(frame(longBlock.repeat(4), 30)), 'repeated-thinking');
});

test('an answer that repeats one passage stops with a sentence about that, not about steps', () => {
  const guard = new ProgressGuard(), said = text => guard.observeStream({ type: 'chunk', attemptId: 1, chunk: { type: 'text-delta', text } });
  assert.equal(said(Array.from({ length: 4000 }, (_, i) => String(i)).join(' ')), null);
  assert.equal(said('The same sentence comes again and again. '.repeat(500)), 'repeated-answer');
  assert.match(guardNote('repeated-answer').key, /repeating the same passage/);
});

test('the real Harness aborts a repeated reasoning stream and reports why', { skip }, async t => {
  const r = await rig(t);
  const out = [];
  await r.bridge.runTurn({ ...r.base('repeat-thinking', f => out.push(f)), mode: 'plan', message: 'SCRIPT:repeatthinking' });
  assert.equal(out.at(-1).noteReason, 'repeated-thinking');
  assert.ok(r.worker.aborted > 0, 'the model stream was interrupted');
});

test('a looping helper stops while an independent helper finishes its work', { skip }, async t => {
  const r = await rig(t);
  for (let i = 0; i < 14; i++) writeFileSync(join(r.ws, `fixture-${i}.txt`), `fixture ${i}\n`);
  const frames = [];
  await r.bridge.runTurn({ ...r.base('two-helpers', f => frames.push(f)), mode: 'bypass', message: 'SCRIPT:spawn 2 mixedguard' });
  const rows = new Map(frames.filter(f => f.type === 'agent').map(f => [f.agent.name, f.agent]));
  assert.equal(rows.get('Helper 1')?.status, 'cancelled');
  assert.equal(rows.get('Helper 1')?.description, GUARD_NOTES['repeated-work']);
  assert.equal(rows.get('Helper 2')?.status, 'completed');
  assert.match(rows.get('Helper 2')?.description ?? '', /Checked all fixtures/);
  assert.equal(frames.at(-1).type, 'done');
});

test('a search-heavy /plan on a web that keeps refusing stops after 3 failed searches, proposes the plan it has, and says why', { skip }, async (t) => {
  const r = await rig(t);
  const out = [];
  await r.bridge.planCommand({ ...r.base('p1', f => out.push(f)), line: 'SCRIPT:searchloop' });
  const cards = out.filter(f => f.type === 'agent-tool' && f.tool.name === 'web_search' && ['done', 'error'].includes(f.tool.state));
  assert.ok(cards.length >= 3 && cards.length <= 4, `searches stopped at the limit (${cards.length})`);
  assert.ok(cards.some(f => /Web search is limited right now/.test(f.tool.result ?? '')), 'the tool said web search is limited');
  assert.equal(out.filter(f => f.type === 'error').length, 0, 'not an error: a normal end');
  const done = out.find(f => f.type === 'done');
  assert.ok(done && !done.cancelled, 'the turn ended normally');
  const plan = out.find(f => f.type === 'plan');
  assert.equal(plan?.event, 'proposed', 'the plan it had is offered');
  assert.equal(plan.plan.steps.length, 3);
  assert.equal(plan.plan.caution, GUARD_NOTES['searches-failed'], 'and the card says why it stopped early');
  const requests = r.worker.requests.filter(q => q.directive === 'searchloop');
  assert.ok(requests.length <= 5, `the model was not asked again and again (${requests.length} requests)`);
  assert.ok(r.logs.some(l => /turn guard: searches-failed/.test(l)));
});

test('an ordinary turn whose searches keep failing ends with the plain sentence as its last words', { skip }, async (t) => {
  const r = await rig(t);
  const out = [];
  await r.bridge.runTurn({ ...r.base('c1', f => out.push(f)), message: 'SCRIPT:searchloop' });
  assert.equal(out.filter(f => f.type === 'error').length, 0);
  assert.ok(out.find(f => f.type === 'done'));
  const note = out.filter(f => f.type === 'delta' && f.key).at(-1);
  assert.equal(note?.key, GUARD_NOTES['searches-failed']);
  assert.match(words(out), /Settings → Tools → Web search/);
  assert.ok(out.findIndex(f => f.key) < out.findIndex(f => f.type === 'done'), 'the sentence comes before the end of the turn');
});

test('large reported usage preserves a completed reply and does not start post-turn compaction', { skip }, async (t) => {
  const r = await rig(t, { context: 32768 });
  const out = [];
  await r.bridge.runTurn({ ...r.base('f1', f => out.push(f)), message: 'SCRIPT:bloat 32000 Verified final answer.' });
  assert.equal(words(out), 'Verified final answer.');
  assert.equal(out.find(f => f.type === 'done')?.finishReason, 'stop');
  assert.equal(out.some(f => f.noteReason), false);
  const out2 = [];
  await r.bridge.runTurn({ ...r.base('f2', f => out2.push(f)), message: 'SCRIPT:bloat 32000' });
  assert.equal(out2.filter(f => f.type === 'delta' && f.key).at(-1)?.key, GUARD_NOTES.empty);
  assert.equal(r.worker.requests.length, 3, '1 reply for f1 + 1 empty reply + 1 premature-stop continuation nudge for f2');
  assert.ok(r.logs.every(line => !line.includes('compact after a stopped turn')));
});

// ------------------------------------------------------------------------------------------------ ALL-15 + ALL-61 unit & fake-harness E2E tests

test('ALL-15: endsWithAnnouncementColon detects unfinished colon announcements without false positives on fenced code', () => {
  assert.equal(endsWithAnnouncementColon('Let me inspect the configuration file:'), true);
  assert.equal(endsWithAnnouncementColon('Here is my plan:\n  '), true);
  assert.equal(endsWithAnnouncementColon('Done. Everything passed.'), false);
  assert.equal(endsWithAnnouncementColon(''), false);
  assert.equal(endsWithAnnouncementColon('```yaml\nkey:\n```'), false);
  assert.equal(endsWithAnnouncementColon('```js\nconst x = a ? b :'), false, 'unclosed code fence is not an announcement');
});

test('ALL-15: BackgroundJobTracker tracks job/registered and job/settled across live events and snapshot records', () => {
  const tracker = new BackgroundJobTracker();
  assert.equal(tracker.hasOpen, false);
  assert.equal(tracker.count, 0);
  tracker.observe({ type: 'job/registered', data: { jobId: 'job-1' } });
  tracker.observe({ type: 'job/registered', data: { id: 'job-2' } });
  assert.equal(tracker.hasOpen, true);
  assert.equal(tracker.count, 2);
  tracker.observe({ type: 'job/settled', data: { jobId: 'job-1' } });
  assert.equal(tracker.count, 1);
  tracker.observe({ type: 'job/settled', data: { job: { id: 'job-2' } } });
  assert.equal(tracker.hasOpen, false);
  assert.equal(tracker.count, 0);

  tracker.reconcileFromRecords([
    { type: 'event', event: { type: 'job/registered', data: { jobId: 'snap-1' } } },
    { type: 'event', event: { type: 'job/registered', data: { jobId: 'snap-2' } } },
    { type: 'event', event: { type: 'job/settled', data: { jobId: 'snap-1' } } },
  ]);
  assert.equal(tracker.count, 1);
  assert.equal(tracker.hasOpen, true);
  tracker.clear();
  assert.equal(tracker.count, 0);
});

test('ALL-15: formatTurnGuardLog emits structured diagnostic fields and ProgressGuard.resetThinking clears stream loop state', () => {
  const line = formatTurnGuardLog({
    reason: 'continue-announcement-colon',
    model: 'Qwen4-35B-A3B',
    drafter: 'dflash2',
    lastBlocks: ['thinking', 'text'],
    openCommands: 1,
    extra: 'ended=completed',
  });
  assert.match(line, /^agent · turn guard: continue-announcement-colon /);
  assert.match(line, /model=Qwen4-35B-A3B/);
  assert.match(line, /drafter=dflash2/);
  assert.match(line, /lastBlocks=thinking,text/);
  assert.match(line, /openCommands=1/);
  assert.match(line, /ended=completed/);

  const pg = new ProgressGuard();
  const repeated = 'Checking the exact same fallback path over and over again before taking any action. ';
  assert.equal(pg.observeStream({ type: 'chunk', attemptId: 'a1', chunk: { type: 'reasoning-delta', text: repeated.repeat(24) } }), 'repeated-thinking');
  pg.resetThinking();
  assert.equal(pg.observeStream({ type: 'chunk', attemptId: 'a1', chunk: { type: 'reasoning-delta', text: 'Fresh short step.' } }), null);
});

/**
 * Self-contained fake Harness server speaking the exact HTTP RPC + RFC6455 `/api/remote.mux` protocol
 * so ALL-15 and ALL-61 bridge logic is exercised end-to-end without needing a real Harness install.
 */
function writeScriptedGuardHarness(root) {
  const dir = join(root, 'harness');
  mkdirSync(join(dir, 'lib'), { recursive: true });
  mkdirSync(join(dir, 'node_modules'), { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'fake-guard-harness', version: '0.0.0-test', type: 'module' }));
  writeFileSync(join(dir, 'lib', 'bin.js'), `
import { createServer } from 'node:http';
import { createHash, randomUUID } from 'node:crypto';
const token = randomUUID().replace(/-/g, '');
const sessions = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const append = (s, type, data) => {
  const event = { seq: s.events.length + 1, type, data, time: Date.now() };
  s.events.push(event);
  for (const f of s.followers) f({ type: 'event', event });
  return event;
};
const stream = (s, frame) => { for (const f of s.followers) f({ type: 'assistant-stream', frame }); };
const snapshot = s => ({ type: 'snapshot', cursor: s.events.length, hasMore: false, header: {}, projections: {}, records: s.events.map(event => ({ type: 'event', event })), assistantStream: { revision: 1 } });

async function play(s, requestId, text) {
  s.prompts.push({ requestId, text });
  s.turn += 1;
  s.cancelled = false;
  const turnNum = s.turn;
  const firstPrompt = s.prompts[0]?.text ?? text;
  append(s, 'turn/start', { turn: turnNum });
  append(s, 'user/message', { source: { kind: 'user', rpcId: requestId }, content: [{ type: 'text', text }] });
  append(s, 'step/start', { turn: turnNum, step: 1 });

  if (firstPrompt === 'CASE:empty-then-answer') {
    if (s.prompts.length === 1) {
      append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'thinking', text: 'pondering' }] } });
    } else {
      const ans = 'Recovered final answer.';
      stream(s, { type: 'chunk', attemptId: 'att-' + turnNum, index: 0, chunk: { type: 'text-delta', index: 0, text: ans } });
      append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
    }
  } else if (firstPrompt === 'CASE:colon-then-answer') {
    if (s.prompts.length === 1) {
      const announce = 'Let me check the configuration file:';
      stream(s, { type: 'chunk', attemptId: 'att-' + turnNum, index: 0, chunk: { type: 'text-delta', index: 0, text: announce } });
      append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: announce }] } });
    } else {
      const ans = 'Config check complete and valid.';
      stream(s, { type: 'chunk', attemptId: 'att-' + turnNum, index: 0, chunk: { type: 'text-delta', index: 0, text: ans } });
      append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
    }
  } else if (firstPrompt === 'CASE:open-bg-job') {
    append(s, 'job/registered', { jobId: 'bg-cmd-1', command: 'npm run build' });
    append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'thinking', text: 'started build' }] } });
  } else if (firstPrompt === 'CASE:loop-then-recover' || firstPrompt === 'CASE:loop-twice' || firstPrompt === 'CASE:loop-server-defer') {
    const loopChunk = 'I need to re-verify this exact same branch before deciding what to do next in this step. '.repeat(24);
    const attemptId = 'att-loop-' + turnNum;
    if (firstPrompt === 'CASE:loop-server-defer' && s.prompts.length === 1) {
      // 1st loop chunk: server reasoning_loop_recovery defers it once without cancelling
      stream(s, { type: 'chunk', attemptId, index: 0, chunk: { type: 'reasoning-delta', text: loopChunk } });
      await sleep(80);
      if (!s.cancelled) {
        // Server recovers cleanly on its own and produces final text
        const ans = 'Server-side loop recovery succeeded.';
        stream(s, { type: 'chunk', attemptId, index: 1, chunk: { type: 'text-delta', index: 0, text: ans } });
        append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
      }
    } else if (s.prompts.length === 1 || firstPrompt === 'CASE:loop-twice') {
      stream(s, { type: 'chunk', attemptId, index: 0, chunk: { type: 'reasoning-delta', text: loopChunk } });
      for (let i = 0; i < 40 && !s.cancelled; i++) await sleep(25);
      append(s, 'step/end', { turn: turnNum, step: 1 });
      append(s, 'turn/end', { turn: turnNum, reason: { kind: s.cancelled ? 'aborted' : 'completed' } });
      return;
    } else {
      const ans = 'Moved to the next step cleanly.';
      stream(s, { type: 'chunk', attemptId, index: 0, chunk: { type: 'text-delta', index: 0, text: ans } });
      append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
    }
  } else if (firstPrompt === 'CASE:user-stop') {
    for (let i = 0; i < 80 && !s.cancelled; i++) await sleep(25);
    append(s, 'step/end', { turn: turnNum, step: 1 });
    append(s, 'turn/end', { turn: turnNum, reason: { kind: 'aborted', reason: { kind: 'user' } } });
    return;
  }

  append(s, 'step/end', { turn: turnNum, step: 1 });
  append(s, 'turn/end', { turn: turnNum, reason: { kind: 'completed' } });
}

function rpc(method, args) {
  const r = args.request ?? {};
  switch (method) {
    case 'session/create': {
      const sessionId = randomUUID();
      sessions.set(sessionId, { events: [], followers: new Set(), permission: null, turn: 0, prompts: [], cancelled: false });
      return { sessionId };
    }
    case 'session/projections': return { values: { permissions: { currentValue: sessions.get(r.sessionId)?.permission ?? null } } };
    case 'commands/execute': {
      const m = /^\\/permission\\s+(\\S+)/.exec(args.line ?? '');
      if (m && sessions.get(args.agentId)) sessions.get(args.agentId).permission = m[1];
      return { result: { kind: 'success', text: /strata-gate/.test(args.line ?? '') ? 'strata-gate active' : '' } };
    }
    case 'session/prompt': {
      const s = sessions.get(r.sessionId);
      if (!s) throw Object.assign(new Error('no such session'), { code: 'session/not-found' });
      void play(s, r.requestId, (r.content ?? []).map(p => p.text ?? '').join(''));
      return {};
    }
    case 'session/cancel': {
      const s = sessions.get(r.sessionId);
      if (s) s.cancelled = true;
      return { cancelled: true };
    }
    default: return null;
  }
}

function sendText(socket, text) {
  const data = Buffer.from(text);
  const head = data.length < 126 ? Buffer.from([0x81, data.length])
    : data.length < 65536 ? Buffer.from([0x81, 126, data.length >> 8, data.length & 255])
    : Buffer.concat([Buffer.from([0x81, 127]), (() => { const b = Buffer.alloc(8); b.writeBigUInt64BE(BigInt(data.length)); return b; })()]);
  if (!socket.destroyed) socket.write(Buffer.concat([head, data]));
}
function frames(socket, onText) {
  let buf = Buffer.alloc(0);
  socket.on('data', chunk => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const op = buf[0] & 15; let len = buf[1] & 127; let at = 2;
      if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); at = 4; }
      else if (len === 127) { if (buf.length < 10) return; len = Number(buf.readBigUInt64BE(2)); at = 10; }
      const masked = (buf[1] & 128) !== 0;
      if (buf.length < at + (masked ? 4 : 0) + len) return;
      const mask = masked ? buf.subarray(at, at + 4) : null; at += masked ? 4 : 0;
      const payload = Buffer.from(buf.subarray(at, at + len));
      if (mask) for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      buf = buf.subarray(at + len);
      if (op === 1) onText(payload.toString());
      else if (op === 8) { socket.end(Buffer.from([0x88, 0])); return; }
      else if (op === 9) socket.write(Buffer.concat([Buffer.from([0x8a, payload.length]), payload]));
    }
  });
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (req.method === 'GET' && url.pathname === '/') {
    if (url.searchParams.get('token') !== token) { res.writeHead(403).end(); return; }
    res.writeHead(302, { 'set-cookie': 'dsh-auth-fake=1; Path=/', location: '/' }).end();
    return;
  }
  if (req.method === 'POST' && url.pathname.startsWith('/api/')) {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      const method = url.pathname.slice(5);
      let result;
      try { result = { ok: true, value: rpc(method, JSON.parse(body).payload?.args ?? {}) }; }
      catch (e) { result = { ok: false, error: { code: e.code ?? 'fake/error', message: e.message } }; }
      res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ result }));
    });
    return;
  }
  res.writeHead(404).end();
});

server.on('upgrade', (req, socket) => {
  if (!String(req.headers.cookie ?? '').includes('dsh-auth-fake=1')) { socket.destroy(); return; }
  const accept = createHash('sha1').update(\`\${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11\`).digest('base64');
  socket.write(\`HTTP/1.1 101 Switching Protocols\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\nSec-WebSocket-Accept: \${accept}\\r\\n\\r\\n\`);
  const open = new Map();
  socket.on('close', () => { for (const stop of open.values()) stop(); open.clear(); });
  socket.on('error', () => {});
  frames(socket, text => {
    let m; try { m = JSON.parse(text); } catch { return; }
    if (m.type === 'cancel') { open.get(m.streamId)?.(); open.delete(m.streamId); return; }
    if (m.type !== 'open') return;
    const send = value => sendText(socket, JSON.stringify({ type: 'item', streamId: m.streamId, value }));
    if (m.endpoint !== 'session/follow') { open.set(m.streamId, () => {}); return; }
    const s = sessions.get(m.payload?.args?.request?.address?.sessionId);
    if (!s) { sendText(socket, JSON.stringify({ type: 'error', streamId: m.streamId, error: { code: 'session/not-found', message: 'no such session' } })); return; }
    send(snapshot(s));
    s.followers.add(send);
    open.set(m.streamId, () => s.followers.delete(send));
  });
});

server.listen(0, '127.0.0.1', () => { process.stdout.write(\`http://127.0.0.1:\${server.address().port}/?token=\${token}\\n\`); });
`, 'utf8');
  return dir;
}

async function guardRig(t, { reasoningLoopRecovery = false } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-all15-'));
  const ws = join(root, 'ws'); mkdirSync(ws, { recursive: true });
  const logs = [];
  const bridge = createAgentBridge({
    dataDir: join(root, 'data'),
    localInstances: () => [{
      id: 'inst', label: 'Qwen4-Test', baseUrl: 'http://127.0.0.1:9', modelId: 'qwen4-test',
      context: 32768, drafter: 'dflash2', reasoningLoopRecovery,
    }],
    connections: () => [],
    env: { ...process.env, STRATA_HARNESS_DIR: writeScriptedGuardHarness(root) },
    startTimeoutMs: 20_000,
    log: line => logs.push(line),
  });
  t.after(async () => { await bridge.close(); try { rmSync(root, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return { bridge, ws, logs };
}

test('ALL-15 + ALL-61 E2E: premature empty stop, colon announcement, open background job, thinking-loop recovery, and user Stop', { timeout: 60_000 }, async t => {
  const r = await guardRig(t, { reasoningLoopRecovery: false });

  // 1. Premature empty stop -> auto-continues once and succeeds with structured turn-guard log
  const f1 = [];
  await r.bridge.runTurn({ chatId: 'c-empty', message: 'CASE:empty-then-answer', workspacePath: r.ws, mode: 'bypass', onFrame: f => f1.push(f) });
  assert.match(words(f1), /Recovered final answer\./);
  assert.equal(f1.at(-1).type, 'done');
  assert.equal(f1.at(-1).noteReason, undefined, 'recovered turn finishes cleanly without silent-end guard note');
  assert.ok(r.logs.some(l => /turn guard: continue-empty .*model=Qwen4-Test.*drafter=dflash2.*openCommands=0/.test(l)), `logs: ${r.logs.join('\n')}`);

  // 2. Trailing colon announcement with no tool call -> auto-continues once and finishes
  const f2 = [];
  await r.bridge.runTurn({ chatId: 'c-colon', message: 'CASE:colon-then-answer', workspacePath: r.ws, mode: 'bypass', onFrame: f => f2.push(f) });
  assert.match(words(f2), /Config check complete and valid\./);
  assert.equal(f2.at(-1).type, 'done');
  assert.ok(r.logs.some(l => /turn guard: continue-announcement-colon/.test(l)));

  // 3. Open background command -> suppresses nudge and reports BACKGROUND_JOB_NOTE instead of "stopped without a final answer"
  const f3 = [];
  await r.bridge.runTurn({ chatId: 'c-bg', message: 'CASE:open-bg-job', workspacePath: r.ws, mode: 'bypass', onFrame: f => f3.push(f) });
  assert.match(words(f3), new RegExp(BACKGROUND_JOB_NOTE.replace('.', '\\.')));
  assert.equal(f3.some(f => f.noteReason === 'continue'), false, 'never nudges while background command is open');
  assert.equal(f3.at(-1).noteReason, 'background-job');
  assert.ok(r.logs.some(l => /turn guard: background-job .*openCommands=1/.test(l)));

  // 4. Thinking-loop recovery: 1st loop cancels & nudges once -> succeeds when recovery turn answers
  const f4 = [];
  await r.bridge.runTurn({ chatId: 'c-loop-ok', message: 'CASE:loop-then-recover', workspacePath: r.ws, mode: 'bypass', onFrame: f => f4.push(f) });
  assert.match(words(f4), /Moved to the next step cleanly\./);
  assert.equal(f4.at(-1).type, 'done');
  assert.equal(f4.at(-1).noteReason, undefined);
  assert.ok(r.logs.some(l => /turn guard: repeated-thinking-recover/.test(l)));

  // 5. Thinking-loop twice in same turn -> ends on 2nd loop with GUARD_NOTES['repeated-thinking']
  const f5 = [];
  await r.bridge.runTurn({ chatId: 'c-loop-2', message: 'CASE:loop-twice', workspacePath: r.ws, mode: 'bypass', onFrame: f => f5.push(f) });
  assert.equal(f5.at(-1).noteReason, 'repeated-thinking');
  assert.ok(f5.some(f => f.type === 'delta' && f.key === GUARD_NOTES['repeated-thinking']));

  // 6. Explicit user Stop -> 0 continuation nudges
  const f6 = [];
  const p6 = r.bridge.runTurn({ chatId: 'c-stop', message: 'CASE:user-stop', workspacePath: r.ws, mode: 'bypass', onFrame: f => f6.push(f) });
  await new Promise(res => setTimeout(res, 250));
  await r.bridge.stop('c-stop');
  await p6;
  assert.equal(f6.some(f => f.noteReason === 'continue'), false, 'explicit Stop never triggers continuation');
  assert.equal(f6.at(-1).cancelled, true);

  // 7. Server-side reasoning_loop_recovery enabled -> defers 1st loop once so server can recover cleanly
  const rServer = await guardRig(t, { reasoningLoopRecovery: true });
  const f7 = [];
  await rServer.bridge.runTurn({ chatId: 'c-server-defer', message: 'CASE:loop-server-defer', workspacePath: rServer.ws, mode: 'bypass', onFrame: f => f7.push(f) });
  assert.match(words(f7), /Server-side loop recovery succeeded\./);
  assert.equal(f7.some(f => f.noteReason === 'repeated-thinking-recover'), false, 'did not cancel stream while server recovery handled first loop');
  assert.ok(rServer.logs.some(l => /turn guard: repeated-thinking-deferred .*serverRecovery=on/.test(l)));
  assert.equal(typeof CONTINUATION_PROMPTS['job-settled'], 'string');
});
