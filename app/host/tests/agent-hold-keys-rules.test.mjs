// What a turn waits for (strata-hold), which saved values stay hidden (strata-results), long own rules (strata-rules), log lines (strata-log), the list of results (deliverables).
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import * as hold from '../server/agent/plugins/strata-hold.mjs';
import { secretParts } from '../server/agent/plugins/strata-results.mjs';
import { fitRules } from '../server/agent/plugins/strata-rules.mjs';
import * as log from '../server/agent/plugins/strata-log.mjs';
import { ActivityGroups, DeliverableTracker } from '../server/agent/deliverables.mjs';
const wait = ms => new Promise(r => setTimeout(r, ms));

function rig({ id = 'session-a', origin, parentSession, agents = {}, goal = true, jobs = [] } = {}) {
  const on = {}, pre = [], session = { id, header: { origin, parentSession }, log: [] }; let settle;
  const ctx = { on: (k, f) => { on[k] = f; if (k === 'agent/pre-step') pre.push(f); }, get: service => service === 'subagents' ? undefined : service === 'agents' ? { get: id => agents[id] } : ({ get: () => goal ? { phase: 'active', activation: 'armed' } : null }), jobs: { list: () => jobs, events: { subscribe: (_, f) => { settle = f; } } } };
  hold.apply(ctx);
  const told = [], inserted = (...a) => on['agent/inbox/inserted'](...a); let agent = { id, session, inbox: { nextStep: [], nextTurn: [] }, steer: m => told.push(m.content[0].text) };
  const step = async (who = agent, messages = []) => (await pre[0]({ agent: who, step: 1, messages }, async () => ({ kind: 'enter', messages }))).messages;
  // The minutes the turn stays open. `meanwhile` runs after half a minute, or `at`.
  const stop = async (t, events, { signal = { aborted: false }, meanwhile, at = 30_000 } = {}) => {
    await step(); session.log.push({ type: 'turn/start', time: Date.now(), data: {} }, ...events);
    const from = Date.now(); let over = false;
    const done = on['agent/turn-stopping']({ agent, signal }).then(() => { over = true; });
    for (await new Promise(setImmediate); !over; await new Promise(setImmediate)) { t.mock.timers.tick(200); if (Date.now() - from === at) meanwhile?.(); }
    await done; return Math.round((Date.now() - from) / 6000) / 10;
  };
  const round = async () => (await on['agent/pre-step']({ agent, step: 1, signal: { aborted: false } }, async () => ({ kind: 'enter', messages: [{ source: { kind: 'goal' }, content: [] }] }))).messages;
  // The chat of a helper. A message that waits there can be replaced, and is then announced again, as the Harness does it (dsh-agent-loop index.js:134 and 206).
  const waiting = [], chat = { id: 'chat', session: { header: {}, log: [] }, inbox: { replace: (id, m) => { const at = waiting.findIndex(x => x.id === id); if (at < 0) return false; waiting[at] = m; inserted({ agent: chat, message: m }); return true; } } };
  const send = (text, kind = 'subagent-settled') => { const at = waiting.push({ id: 'm' + waiting.length, source: { kind, senderSessionId: id }, content: [{ type: 'text', text }] }) - 1; inserted({ agent: chat, message: waiting[at] }); return () => waiting[at].content.map(c => c.text).join(''); };
  // The turn of the helper goes on, it writes this last message, and its chat reads the notice.
  const notice = async text => { await step(); session.log.push(said(text)); return send(text)(); };
  const reopen = () => { agent = { ...agent }; };   // the Harness makes a new agent for each task of a helper
  return { get agent() { return agent; }, jobs, told, stop, round, step, send, notice, reopen, settle: event => settle(event) };
}
const job = (over = {}) => ({ id: 'pwsh-1', owner: 'session-a', status: 'running', label: 'npm run dev', startedAt: Date.now(), ...over });
const call = (name, time = Date.now() - 50) => ({ type: 'tool/call', time, data: { name, callId: 'c' } });
const said = (text, stream = []) => ({ type: 'assistant/message', time: Date.now(), data: { message: { content: text ? [{ type: 'text', text }] : [] }, stream } });

test('hold: after Stop a turn with nothing but notices ends before its first request, until the person writes, a goal goes on or the host says that it is over', async () => {
  const pre = [], commands = {}, agent = { id: 'session-a', session: { id: 'session-a', header: {}, log: [] }, inbox: {} };
  hold.apply({ on: (k, f, o) => { if (k === 'agent/pre-step') pre[o?.prepend ? 'unshift' : 'push'](f); }, get: () => null, jobs: { list: () => [], events: { subscribe() {} } }, inject: ([name], f) => name === 'commands' && f({ commands: { register: c => { commands[c.name] = c.handler; } } }) });
  const rest = may => commands['strata-rest']({ agent, rawInput: JSON.stringify(may) }).kind, notice = (id, kind = 'tool-jobs') => ({ source: { kind }, content: [{ type: 'text', text: `background job ${id} (pwsh: npm run build) finished` }] });
  const turn = async (...messages) => (await pre[0]({ agent, messages, step: 1 }, async () => ({ kind: 'enter', messages }))).kind;
  assert.equal(await turn(notice('pwsh-1')), 'enter');
  for (const end of [() => turn({ source: { kind: 'user' }, content: [] }), () => turn(notice('pwsh-1'), { source: { kind: 'goal' }, content: [] }), () => rest(null)]) {
    assert.equal(rest({ may: [], over: 'r1' }), 'success'); assert.deepEqual([await turn(notice('pwsh-1')), await turn(notice('x', 'subagent-settled')), await turn({ source: { kind: 'user', rpcId: 'r1' }, content: [] }), await turn(notice('pwsh-1'), notice('pwsh-2'))], ['reject', 'reject', 'reject', 'reject'], 'notices, and the message that was stopped before the Harness began it');
    assert.match(await end(), /enter|success/); assert.equal(await turn(notice('pwsh-1')), 'enter');
  }
  rest({ may: ['pwsh-2'] }); assert.deepEqual([await turn(notice('pwsh-1')), await turn(notice('pwsh-2'))], ['reject', 'enter'], 'a command that the person started since may wake the chat');
});

test('hold: a goal that started a server waits once, then works on without a wait', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const r = rig({ jobs: [job()] });
  assert.equal(await r.stop(t, [call('pwsh'), said('The server is up.')]), 1);
  const first = await r.round(); assert.equal(first.length, 2); assert.match(first[0].content[0].text, /^Still running in the background: .*npm run dev.*pwsh-1.*\. Do not start it again\. Do other work now, or look at it with job_output\. You are told when it ends\. If it is meant to go on running, such as a server, and the work is done, mark the goal complete\.$/); assert.ok(!first[0].content[0].text.includes('\n'));
  assert.equal(await r.stop(t, [call('write', Date.now() + 5), said('Page 1')]), 0); assert.equal((await r.round()).length, 1);
  assert.equal(await r.stop(t, [call('pwsh', Date.now() + 5), said('Page 2')]), 0);
});
test('hold: a session of the goal engine is not held, strata-goal waits there itself', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const r = rig({ id: 'session-goal-1', jobs: [job({ owner: 'session-goal-1' })] }); assert.equal(await r.stop(t, [call('pwsh'), said('It runs.')]), 0); assert.equal(await r.stop(t, [said('I wait.')]), 0);
});
test('hold: rounds that only wait or look wait 1, 2, 4, 8, 10 minutes; work sets it back', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const r = rig({ jobs: [job({ startedAt: Date.now() - 1000 })] }), waits = [];
  for (const e of [[said('x')], [call('job_output'), said('x')], [said('x')], [call('update_goal')], [said('x')]]) waits.push(await r.stop(t, e));
  assert.deepEqual(waits, [1, 2, 4, 8, 10]);
  assert.equal(await r.stop(t, [call('write'), said('x')]), 0); assert.equal(await r.stop(t, [said('x')]), 1);
});
test('hold: a cut reply, a waiting message, Stop and the end of the command do not wait', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const jobs = [job()], r = rig({ jobs });
  assert.equal(await r.stop(t, [call('pwsh'), said('cut', [{ type: 'chunk', chunk: { type: 'finish', reason: { kind: 'max-tokens' } } }])]), 0);
  r.agent.inbox.nextStep.push({}); assert.equal(await r.stop(t, [said('x')]), 0); r.agent.inbox.nextStep.length = 0;
  assert.equal(await r.stop(t, [said('x')], { signal: { aborted: true } }), 0);
  assert.equal(await r.stop(t, [said('x')], { meanwhile: () => { jobs[0] = { ...jobs[0], status: 'completed' }; } }), 0.5);
});
test('hold: a helper or a task waits a minute, is then told once for each command, and may end; an ordinary chat never waits', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  for (const text of ['The server is up.', '']) {
    const helper = rig({ origin: 'subagent', goal: false, jobs: [job()] });
    assert.equal(await helper.stop(t, [call('pwsh'), said(text)]), 1);
    assert.equal(helper.told.length, 1); assert.match(helper.told[0], /"npm run dev" \(job pwsh-1\).*stopped as soon as you finish.*job_id "pwsh-1", wait true, timeout_ms 600000/);
    assert.equal(await helper.stop(t, [said(text)]), 0); assert.equal(helper.told.length, 1);
    helper.jobs.push(job({ id: 'pwsh-2', label: 'npm test' })); assert.equal(await helper.stop(t, [said(text)]), 1);
    assert.equal(helper.told.length, 2); assert.match(helper.told[1], /npm test/); assert.doesNotMatch(helper.told[1], /npm run dev/);
  }
  const signal = { aborted: false }, stopped = rig({ origin: 'subagent', goal: false, jobs: [job()] });
  await stopped.stop(t, [said('x')], { signal, meanwhile: () => { signal.aborted = true; } }); assert.deepEqual(stopped.told, []);
  // Stop, or the end of the command, in the very last moment of the minute
  const late = { aborted: false }, last = rig({ origin: 'subagent', goal: false, jobs: [job()] });
  await last.stop(t, [said('x')], { signal: late, at: 60_000, meanwhile: () => { late.aborted = true; } }); assert.deepEqual(last.told, []);
  await last.stop(t, [said('x')], { at: 60_000, meanwhile: () => { last.jobs.length = 0; } }); assert.deepEqual(last.told, []);
  assert.equal(await rig({ goal: false, jobs: [job()] }).stop(t, [call('pwsh'), said('x')]), 0);
  const task = rig({ id: 'session-task-1', goal: false, jobs: [job({ owner: 'session-task-1' })] });
  assert.equal(await task.stop(t, [call('pwsh'), said('Report')]), 1); assert.equal(task.told.length, 1);
});
test('hold: two commands are both named with the way to wait for them', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const r = rig({ origin: 'subagent', goal: false, jobs: [job(), job({ id: 'pwsh-2', label: 'npm test' })] });
  await r.stop(t, [call('pwsh'), said('Both run.')]);
  assert.equal(r.told.length, 1); assert.match(r.told[0], /job_output with job_id "pwsh-1", wait true, timeout_ms 600000, then the same with job_id "pwsh-2"\./);
});
test('hold: a task keeps what it wrote and is offered only a wait that fits into its time limit', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const task = (n = 1) => rig({ id: 'session-task-1', goal: false, jobs: Array.from({ length: n }, (_, i) => job({ id: 'pwsh-' + i, owner: 'session-task-1' })) });
  const after = async (minutes, n) => { const r = task(n); r.agent.session.log.push({ type: 'turn/start', time: Date.now() - minutes * 60_000 }); const waited = await r.stop(t, [call('pwsh'), said('Report')]); return { waited, ms: Number(/timeout_ms (\d+)/.exec(r.told[0] ?? '')?.[1] ?? 0), text: r.told[0] }; };
  const first = await after(0); assert.equal(first.ms, 600_000); assert.match(first.text, /what you have written stays in the report: add only what is missing/); assert.doesNotMatch(first.text, /whole report again/);
  // The run has 15 minutes in all: the time used, the minute of waiting, the offered waits and two minutes for the report.
  for (const [used, n] of [[8, 1], [5, 2]]) { const r = await after(used, n); assert.ok(r.ms >= 60_000 && used * 60_000 + 60_000 + n * r.ms + 120_000 <= 900_000, `${used}: ${r.ms}`); }
  assert.deepEqual(await after(12), { waited: 1, ms: 0, text: undefined }); assert.equal((await after(12.5)).waited, 0.5); assert.equal((await after(14)).waited, 0);
  const silent = task(); await silent.stop(t, [call('pwsh'), said('')]); assert.match(silent.told[0], /write your whole report/);
});
test('hold: a helper of a task is offered only a wait that fits into the time limit of the task', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const after = async (minutes, root) => { const at = Date.now() - minutes * 60_000, task = { id: root, session: { header: {}, log: [{ type: 'turn/start', time: at }, { type: 'turn/start', time: Date.now() }] } };
    const r = rig({ id: 'h1', origin: 'subagent', parentSession: root, agents: { [root]: task }, goal: false, jobs: [job({ owner: 'h1' })] }); const waited = await r.stop(t, [call('pwsh'), said('Report')]); return [waited, Number(/timeout_ms (\d+)/.exec(r.told[0] ?? '')?.[1] ?? 0)]; };
  assert.deepEqual(await after(9, 'session-task-1'), [1, 180_000], '9 minutes used, one waited, two for the report');
  assert.deepEqual(await after(12, 'session-task-1'), [1, 0]);
  assert.deepEqual(await after(60, 'session-a'), [1, 600_000], 'a chat has no limit');
});
test('hold: the chat reads all that a helper wrote before its last message, whatever made its turn go on', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const helper = () => rig({ id: 'helper-1', origin: 'subagent', goal: false, jobs: [job({ owner: 'helper-1' })] }), early = helper();
  assert.equal(await early.stop(t, [call('pwsh'), said('FULL REPORT')], { meanwhile: () => { early.jobs.length = 0; } }), 0.5); assert.deepEqual(early.told, []);
  assert.equal(await early.notice('The tests ended well.'), 'The tests ended well.\nEarlier it had written:\nFULL REPORT');
  const asked = helper(); await asked.stop(t, [call('pwsh'), said('The tests run.')], { meanwhile: () => { asked.agent.inbox.nextStep.push({}); } }); assert.deepEqual(asked.told, []);
  assert.equal(await asked.notice('Port 5173.'), 'Port 5173.\nEarlier it had written:\nThe tests run.', 'a message of the chat ended the wait');
  // The command ended, or the chat wrote, while the report was being written: the Harness asks nobody whether the turn may end then (no agent/turn-stopping).
  const writing = helper(); await writing.step(); writing.agent.session.log.push(call('pwsh'), said('FULL REPORT'));
  assert.equal(await writing.notice('The tests ended well.'), 'The tests ended well.\nEarlier it had written:\nFULL REPORT');
  const two = helper(); await two.stop(t, [call('pwsh'), said('FIRST half')]); two.jobs.push(job({ id: 'pwsh-2', owner: 'helper-1' })); await two.stop(t, [call('pwsh'), said('SECOND half')]);
  assert.equal(await two.notice('Done.'), 'Done.\nEarlier it had written:\nFIRST half\nEarlier it had written:\nSECOND half');
  // Words beside a call are no report, and a call written as text is none either.
  const calling = helper(); await calling.step(); calling.agent.session.requestHeader = () => ({ tools: [{ name: 'read' }] });
  calling.agent.session.log.push({ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'I look.' }, { type: 'tool-call' }] } } }); await calling.step();
  calling.agent.session.log.push(said('<tool_call>{"name":"read","arguments":{}}</tool_call>')); assert.equal(await calling.notice('Done.'), 'Done.');
});
test('hold: a report that is written again stands once, one with other words, marks or letters is kept', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const read = async (...texts) => { const r = rig({ id: 'helper-1', origin: 'subagent', goal: false }), last = texts.pop(); await r.step(); for (const text of texts) { r.agent.session.log.push(said(text)); await r.step(); } return (await r.notice(last)).split('\nEarlier it had written:\n'); };
  const kept = async (...texts) => assert.deepEqual(await read(...texts), [texts.at(-1), ...texts.slice(0, -1)]), once = async (...texts) => assert.deepEqual(await read(...texts), [texts.at(-1)]);
  await once('Port 5173 is open. /login gives 500.', '- **Port 5173** is open\n- /login still gives 500');
  await kept('Port 5173 is open. /login gives 500.', '/login gives 500.');
  assert.deepEqual(await read('Port 5173 is open.', '**Port 5173** is open now.', 'Done.'), ['Done.', '**Port 5173** is open now.'], 'written twice, then a short word');
  // Ticks and crosses are the result.
  await kept('- login ✅\n- cart ❌', 'The test run for login and cart has ended.'); await kept('✓ ✗', 'Done.'); await kept('login √ cart ×', 'login and cart'); await once('login ✅ cart ❌', '| login | ✅ |\n| cart | ❌ |');
  await kept('Größe fehlt', 'Gr e fehlt'); await kept('Вход сломан', 'Done.'); await once('ВХОД сломан.', 'Вход сломан');
});
test('hold: the notice names the stopped command, only the notice takes the words, and a new task for the helper starts clean', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  const r = rig({ id: 'helper-1', origin: 'subagent', goal: false, jobs: [job({ owner: 'helper-1' })] }), end = () => r.settle({ type: 'settled', cause: 'teardown', job: { owner: 'helper-1', label: 'npm run dev' } });
  await r.stop(t, [call('pwsh'), said('FULL REPORT')]); await r.step();
  assert.equal(r.send('Question of the helper', 'subagent-message')(), 'Question of the helper', 'a message that the helper sends to its chat is no notice'); end();
  const first = await r.notice('Nothing to add.'); assert.match(first, /^Nothing to add\.\nEarlier it had written:\nFULL REPORT\nIts background command "npm run dev" still ran/); assert.equal(first.split('FULL REPORT').length, 2, 'once');
  r.reopen(); r.jobs.push(job({ id: 'pwsh-2', owner: 'helper-1' })); await r.stop(t, [said('OLD WORDS')]); await r.step(); end();
  // The next task of the helper begins before the chat reads the notice: it keeps its lines, and the next notice has none of them.
  const late = r.send('Nothing to add.'); r.reopen(); await r.step(); await r.step();
  assert.equal(await r.notice('HELLO second'), 'HELLO second'); assert.match(late(), /OLD WORDS[\s\S]*"npm run dev" still ran/);
  r.reopen(); await r.stop(t, [said('LOST WORDS')]); await r.step(); end();   // no notice came, the helper is opened again
  r.reopen(); assert.equal(await r.notice('HELLO third'), 'HELLO third');
});
test('hold: a chat that is opened again hears once of a helper that never told it its end', async () => {
  const id = n => String(n).repeat(8) + '-1111-4111-8111-111111111111', result = text => ({ type: 'tool/result', data: { message: { content: [{ type: 'text', text }] } } });
  const inbox = (n, kind = 'subagent-settled') => ({ type: 'agent/inbox/spliced', data: { inserted: [{ source: { kind, senderSessionId: id(n) } }] } }), user = m => ({ type: 'user/message', data: m }), mine = { source: { kind: 'user' }, content: [] };
  const open = async (log, agents = {}, over = {}, inheritedEventCount) => { const r = rig({ goal: false, agents, ...over }); r.agent.session.inheritedEventCount = inheritedEventCount; r.agent.session.log.push(...log); const first = await r.step(undefined, [mine]); assert.deepEqual(await r.step(undefined, [mine]), [mine], 'only when it is opened'); return first; };
  const log = [result('started subagent ' + id(1)), result('started subagent ' + id(2)), inbox(2), result('started subagent ' + id(3)), inbox(3), result('message delivered to agent ' + id(3)), inbox(1, 'subagent-message'), result('A file: started subagent ' + id(4))];
  const [line, last] = await open(log); assert.equal(last, mine); assert.ok(line.content[0].text.startsWith(`The assistant was closed or restarted before helper ${id(1)}, ${id(3)} finished: no report will come`), line.content[0].text);
  assert.deepEqual(await open([...log, user(line)]), [mine], 'told once');
  assert.equal((await open([...log, user(line), result('message delivered to agent ' + id(3))]))[0].source.helpers.join(), id(3), 'it went on and was cut off again');
  assert.deepEqual(await open(log, { [id(1)]: {}, [id(3)]: {} }), [mine], 'they still work');
  assert.deepEqual(await open(log, {}, { origin: 'subagent' }), [mine], 'a helper has no helpers');
  assert.equal((await open(log, {}, {}, 1))[0].source.helpers.join(), id(3), 'a branch does not take over the helpers of the chat it comes from');
});

test('keys: what is hidden and what the model may read', () => {
  const hidden = { GITLAB_TOKEN: 'glpat-1234567890abcdef', AZURE_KEY: 'the-secret-value', DB_PASSWORD: 'hunter22', DB_PASS: 'correcthorse', SSH_PASSPHRASE: 'openup-now', LETTERS_TOKEN: 'abcdefgh', KEY: 'lm-studio-key', OAUTH_AUTHORIZATION: 'letters-only', KEYCLOAK_CLIENT_SECRET: 'realm-secret', TOKEN_FILE: 'sk1234567890abcdefghij', ANYTHING: 'sk1234567890abcdefghij', STRATA_MCP_SECRET_0_E_0: 'customer-portal',
    // Who and where say nothing about a password; a number or a place may follow PASS and PWD.
    APP_PASSWORD_GMAIL: 'abcd efgh ijkl mnop', POSTGRES_PASSWORD_SUPERUSER: 'correcthorse', ACCESS_TOKEN_USER: 'letters-only', ROOT_PASSWORD_DB_HOST: 'correcthorse', CLIENT_SECRET_PROVIDER: 'correcthorse', API_KEY_EMAIL: 'letters-only', AUTH_GMAIL: 'letters-only', CREDENTIAL_PROD: 'correcthorse', HTTP_AUTH: 'letters-only',
    DB_PASS_PROD: 'correcthorse', SMTP_PASS_2: 'correcthorse', DB_PASS1: 'correcthorse', 'X-Pass-Prod': 'correcthorse', PASSCODE: 'correcthorse', ADMIN_PWD: 'correcthorse', ADMIN_PWD_PROD: 'correcthorse', ADMIN_PWD2: 'correcthorse', 'X-Pwd-Prod': 'correcthorse', RESORT_KEY: 'letters-only', PERSONAL_TOKENS_PERSON: 'letters-only', TOKEN_LIMITED: 'letters-only', VAULT_KEY: 'letters-only', PROJECTS_KEY: 'letters-only', PROJECT_API_KEY: 'letters-only', AUTH_WHATSAPP: 'letters-only', PROJECT_KEY: 'phc_1234567890abcdefghij' };
  // The decided list of everyday words holds for the whole value only: inside a longer secret they are hidden with it.
  Object.assign(hidden, { WORD_PASSWORD: 'password1', SECOND_PASSWORD: 'my-postgres', THIRD_PASSWORD: 'administrators', API_KEY_ENV_PROD: 'letters-only', MCP_HEADER: 'Bearer' + 'x'.repeat(9) + '1'.repeat(9) });
  for (const [k, v] of Object.entries(hidden)) assert.deepEqual(secretParts(k, v), [v], k);
  const plain = { GITLAB_API_URL: 'https://gitlab.example.com/api/v4', PROJECT: 'customer-portal', DEPLOYMENT: 'gpt-4o-mini-2024-07-18', AUTH_URL: 'https://login.example.com', REGION: 'eu-central-1', VERSION: '2.14.0-beta.3', FOLDER: 'C:\\work\\a1b2c3d4e5f6g7h8i9', PIN_KEY: '1234', SEVEN_KEY: 'abcdefg', K: 'strata-local', KEY: 'not-needed',
    GIT_AUTHOR_NAME: 'Jane Portal Doe', GIT_AUTHOR_EMAIL: 'jane.doe@example.com', KEYCLOAK_REALM: 'customer-portal', CASSANDRA_KEYSPACE: 'shop_orders_v2', AUTH_TYPE: 'personal_access', AUTH_METHOD: 'password', 'X-Auth-User': 'jane-portal', AUTHORITY: 'login.example.com', KEY_FILE: '~/.ssh/id_ed25519', TOKENIZER: 'cl100k_base',
    GITLAB_KEYWORD: 'customer-portal', KEYBOARD_LAYOUT: 'de-latin1', KEYCLOAK_CLIENT: 'customer-portal', AZURE_KEYVAULT: 'customer-portal', SORT_KEY: 'created_at', 'X-Sort-Key': 'created_at', DYNAMO_PARTITION_KEY: 'customer_id', MAX_TOKENS_PER_DAY: '10000000', TOKEN_LIMIT: '20000000', PROXY_BYPASS: 'localhost', BYPASS_LIST: 'localhost', COMPASS: 'northwest', AUTHORIZED_DOMAINS: 'example.com',
    API_KEY_NAME: 'customer-portal', KEY_TYPE: 'ecdsa-sha2', TOKEN_SCOPE: 'read_repository', TOKEN_SCOPES: 'read_repository', REDIS_KEY_PREFIX: 'customer-portal', SSH_KEY_ALGORITHM: 'ecdsa-sha2', CREDENTIAL_HELPER: 'manager-core', SECRET_PATH: 'kv/customer-portal', KEY_DIR: 'keys/customer-portal',
    AUTH_EMAIL: 'jane.doe@example.com', AUTH_MODE: 'personal_access', AUTH_LEVEL: 'function', AUTH_REALM: 'customer-portal', AUTH0_DOMAIN: 'portal.eu.auth0.com', AUTH_HOST: 'login.example.com', AUTH_PROVIDER: 'customer-portal', AUTHENTICATION_BACKEND: 'django-ldap', MYSQL_AUTH_PLUGIN: 'mysql_native_password', AUTH_AUDIENCE: 'customer-portal', AUTH_TENANT: 'customer-portal', OAUTH_CLIENT_ID: 'customer-portal', 'X-Auth-Client-Id': 'customer-portal', AUTH_ENVIRONMENT: 'production',
    SONARQUBE_PROJECT_KEY: 'customer-portal', 'sonar.projectKey': 'customer-portal', DBT_UNIQUE_KEY: 'customer_id', FOREIGN_KEY: 'customer_id', KEY_VAULT: 'customer-portal', 'azure-key-vault': 'customer-portal', AUTH_SERVER: 'login.example.com', AUTH_DATABASE: 'customer-portal', AUTH_PROJECT: 'customer-portal', FIREBASE_AUTH_PROJECT_ID: 'customer-portal', AUTH_APP_ID: 'customer-portal', OAUTH_CLIENT: 'customer-portal',
    ENV_PASS_THROUGH: 'localhost', 'Pass-Through': 'localhost', SIGNING_KEY: import.meta.filename };
  for (const [path, key] of [['v2/AbC123dEf456GhI789jKl012MnO345pQ', 'AbC123dEf456GhI789jKl012MnO345pQ'], ['v3/0123456789abcdef0123456789abcdef/', '0123456789abcdef0123456789abcdef'], ['bot123456789:AAHdqTcvCH1vGWJxf-eofSAs0K5PALDsaw/sendMessage?x=1', 'AAHdqTcvCH1vGWJxf-eofSAs0K5PALDsaw'], ['s/sk-0123456789abcdef/mcp', 'sk-0123456789abcdef'], ['mcp/k3jf8hqw2zptm7vbk3jf8hqw2zptm7vb/', 'k3jf8hqw2zptm7vbk3jf8hqw2zptm7vb'], ['s/ghp_abcdefghijkl/mcp', 'ghp_abcdefghijkl']]) assert.deepEqual(secretParts('RPC_URL', 'https://rpc.example.com/' + path), [key], path);
  for (const at of ['0123456789abcdef0123456789abcdef', 'sk-0123456789abcdef']) assert.deepEqual(secretParts('DSN', `https://${at}@errors.example.com/42`), [at], 'in front of the @');
  for (const url of ['https://login.example.com/0b5f3c1a-1234-4abc-9def-1a2b3c4d5e6f/v2.0', 'https://login.example.com/0b5f3c1a-1234-4abc-9def-0123456789ab/v2.0', 'https://x.example.com/d/12345678901234567890123456789012345', 'https://x.example.com/shop-db-2026-eu-west-1-prod-cluster-7-a', 'https://x.example.com/kundenprojektshopdatenbank2026entwicklung', 'https://x.example.com/Kunden-Projekt-Shop-Datenbank2026-Entwicklung', 'postgres://localhost:5432/shopdatabase2026dev', 'sqlite:///data/kundenprojekt2026/shop.db', 'https://gitlab.example.com/kunden/projekt2026alpha01/shop', 'mongodb://localhost/KundenProjektShopDatenbank2026', 'https://x.example.com/Kunden-Datenbank2026-Test/a']) assert.deepEqual(secretParts('DATABASE_URL', url), [], 'a name with a number is no key: ' + url);
  for (const gap of [',', ', ', ' ', '; ', '\n']) assert.deepEqual(secretParts('RPC_URLS', ['https://u:correcthorse@a.example.com/v2/AbC123dEf456GhI789jKl012MnO345pQ', 'wss://v:batterystaple@b.example.com/v2/ZyX987wVu654TsR321qPo098NmL765kJ?api_key=abcd1234efgh', 'https://c.example.com/v2/plain'].join(gap)), ['correcthorse', 'AbC123dEf456GhI789jKl012MnO345pQ', 'batterystaple', 'ZyX987wVu654TsR321qPo098NmL765kJ', 'abcd1234efgh'], JSON.stringify(gap));
  Object.assign(plain, { DEPLOYED: 'https://x.example.com/openai/deployments/gpt-4o-mini-2024-07-18/chat', DOCS: 'https://x.example.com/customer-portal/DeepSeek-V4-Flash-2026/index.html#AbC123dEf456GhI789', DATED: 'https://x.example.com/20261226123456789012/' });
  Object.assign(plain, { api_key_env: 'OPENAI_API_KEY', apiKeyEnvVar: 'OPENAI_API_KEY', SECRET_ENV_VAR: 'OPENAI_API_KEY', token_endpoint_auth_method: 'client_secret_basic', TOKEN_METHOD: 'client_secret_basic' });
  for (const [k, v] of Object.entries(plain)) assert.deepEqual(secretParts(k, v), [], k);
  // Usual defaults are ordinary words of every project: hiding them would close the lines that hold them.
  for (const word of ['password', 'Passwort', 'changeme', 'change-me', 'postgres', 'postgresql', 'Administrator', 'lm-studio', 'not-needed', 'localhost', 'development', 'anonymous']) {
    assert.deepEqual(secretParts('POSTGRES_PASSWORD', word), [], word);
    assert.deepEqual(secretParts('DATABASE_URL', `postgres://app:${word}@db.example.com/x`), [], word); assert.deepEqual(secretParts('CONNECTION', `Server=db;Password=${word};`), [], word);
  }
  assert.deepEqual(secretParts('DATABASE_URL', 'postgres://app:s3cret-pass@db.example.com/x'), ['s3cret-pass']);
  assert.deepEqual(secretParts('URL', 'https://x.example.com/mcp?project=portal&api_key=abcd1234efgh'), ['abcd1234efgh']);
  assert.deepEqual(secretParts('URL', 'https://x.example.com/mcp?api_key=abcd1234efgh#top'), ['abcd1234efgh']);
  assert.deepEqual(secretParts('DATABASE_URL', 'postgres://app:short@db.example.com/x'), [], 'under 8 characters');
  assert.deepEqual(secretParts('Authorization', 'Bearer abcdefgh12345678'), ['Bearer abcdefgh12345678', 'abcdefgh12345678']);
  for (const kind of ['Basic', 'Token']) assert.deepEqual(secretParts('Authorization', kind + ' abcdefgh12345678'), [kind + ' abcdefgh12345678', 'abcdefgh12345678']);
  assert.deepEqual(secretParts('CONNECTION', 'Server=db.example.com;User Id=portal;Password=correcthorse;Pwd=short;'), ['correcthorse']);
  assert.deepEqual(secretParts('CONNECTION', 'Password=correcthorse; Pwd=batterystaple'), ['correcthorse', 'batterystaple']);
  for (const quote of ['"', "'"]) assert.deepEqual(secretParts('CONNECTION', `Server=db;Password=${quote}correct horse; battery${quote};User Id=portal`), ['correct horse; battery']);
  // Spaces around the sign, and the form with spaces between the settings. An empty password takes nothing from the setting behind it.
  for (const text of ['Server=db;User Id=app;Password = correcthorse;', 'Server=db;Pwd =correcthorse', 'Password= correcthorse;X=1', 'host=localhost port=5432 user=app-portal password=correcthorse dbname=customer-portal', 'serve --password=correcthorse --name=customer-portal']) assert.deepEqual(secretParts('CONNECTION', text), ['correcthorse'], text);
  assert.deepEqual(secretParts('CONNECTION', 'host=localhost password= dbname=customer-portal'), []); assert.deepEqual(secretParts('CONNECTION', 'Password = correcthorse=='), ['correcthorse==']);
  assert.deepEqual(secretParts('CONNECTION', 'Server=db;Password=abcdefgh1234567890;'), ['Server=db;Password=abcdefgh1234567890;', 'abcdefgh1234567890'], 'a strong password alone, too');
  // Headers saved as a text, under a neutral name too. Two ordinary words are no header.
  assert.deepEqual(secretParts('MCP_HEADER', 'Authorization: Bearer letters-only'), ['Bearer letters-only', 'letters-only']); assert.deepEqual(secretParts('MCP_HEADER', 'Bearer letters-only'), ['Bearer letters-only', 'letters-only']);
  assert.deepEqual(secretParts('CUSTOM_HEADERS', 'Accept: application/json\n X-Api-Key:other-letters \r\nX-Region: customer-portal'), ['other-letters']);
  assert.deepEqual(secretParts('AUTH_HEADER', 'Authorization: Bearer letters-only'), ['Authorization: Bearer letters-only', 'Bearer letters-only', 'letters-only']);
  assert.deepEqual(secretParts('TITLE', 'Basic functionality'), []); assert.deepEqual(secretParts('SETTINGS', 'auth_url: https://login.example.com'), []);
  // Odd values must not hold up the start or end it: a deep search in them would.
  const start = performance.now(); for (const odd of ['KEY:', 'a: ', 'word ', 'word=', ' ', 'token= ']) secretParts('KEY', odd.repeat(8000)); assert.ok(performance.now() - start < 3000);
  // A key of several lines: each long line for itself, for read numbers the lines. The first and the last line are no secret.
  const lines = ['MIIEvQIBADANBgkqhkiG9w0BAQEFAASC', 'BKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj', 'c2hvcnQ='];
  for (const [name, end] of [['APP_PRIVATE_KEY', '\n'], ['APP_PRIVATE_KEY', '\r\n'], ['APP_PRIVATE_KEY', '\\n'], ['APP_PEM', '\n']]) {
    const pem = ['-----BEGIN RSA PRIVATE KEY-----', ...lines, '-----END RSA PRIVATE KEY-----'].join(end);
    assert.deepEqual(secretParts(name, pem), [pem, lines[0], lines[1]], name + JSON.stringify(end));
  }
  const bundle = '-----BEGIN CERTIFICATE-----\nc2hvcnQ=\n-----END CERTIFICATE-----\n-----BEGIN PRIVATE KEY-----\n' + lines[0];
  assert.deepEqual(secretParts('TLS_BUNDLE', bundle), [bundle, lines[0]], 'a certificate may stand before the key');
  // JSON: every value by its own name. An address or a project in it is no key, whatever the whole is called.
  const pem = `-----BEGIN PRIVATE KEY-----\n${lines[0]}\n-----END PRIVATE KEY-----\n`;
  const account = JSON.stringify({ type: 'service_account', project_id: 'customer-portal', private_key: pem, auth_uri: 'https://accounts.google.com/o/oauth2/auth' }, null, 2);
  assert.deepEqual(secretParts('GOOGLE_SERVICE_ACCOUNT_JSON', account), [pem, lines[0]]); assert.deepEqual(secretParts('GOOGLE_CREDENTIALS', account), [account, pem, lines[0]]);
  assert.deepEqual(secretParts('MCP_HEADERS', ' {"Authorization": "Bearer letters-only", "Notion-Version": "2022-06-28", "retry": null}'), ['Bearer letters-only', 'letters-only']);
  assert.deepEqual(secretParts('SERVERS', '[{"name": "customer-portal", "login": {"password": "correcthorse", "pin": 1}}]'), ['correcthorse']);
  assert.deepEqual(secretParts('API_KEYS', '["letters-only"]'), ['["letters-only"]', 'letters-only']); assert.deepEqual(secretParts('DB_PASSWORD', '{correcthorse'), ['{correcthorse'], 'no JSON');
  assert.deepEqual(secretParts('SETTINGS', '{"password": 12345678, "port": 87654321}'), ['12345678'], 'a number may be the password');
  // A map of keys: the names in it are those of the person (prod, test) and say nothing. A list with name and value is read like a list of settings.
  for (const name of ['API_KEYS', 'ACCESS_TOKENS', 'secrets', 'USERS_PASSWORDS']) assert.deepEqual(secretParts('SETTINGS', JSON.stringify({ [name]: { prod: 'correct-horse', test: ['battery-staple'] } })).slice(1), ['correct-horse', ...secretParts(name, '["battery-staple"]')], name);
  assert.deepEqual(secretParts('KEYS', '{"prod": {"user": "customer-portal", "password": "correcthorse"}}').slice(2), ['correcthorse'], 'below that the names count again');
  assert.deepEqual(secretParts('HEADERS', '[{"name": "Authorization", "value": "Token letters-only"}, {"name": "Region", "value": "customer-portal"}, {"value": "customer-portal"}]'), ['Token letters-only', 'letters-only']);
  assert.deepEqual(secretParts('HEADERS', '["Authorization: Bearer letters-only", "Accept: application/json"]'), ['Bearer letters-only', 'letters-only']);
});

test('rules: an eighth of the window, never under 6,000 characters, cut at a line end', () => {
  const rules = Array.from({ length: 2000 }, (_, i) => `- Rule ${i}: keep part ${i} simple.`).join('\n');
  assert.equal(fitRules(rules, undefined).cut, false); assert.equal(fitRules(rules, 262144).cut, false); assert.equal(fitRules('short', 4096).cut, false);
  const at32 = fitRules(rules, 32768); assert.ok(at32.cut && at32.text.length <= 16384 && at32.text.length > 16000 && at32.text.endsWith('simple.'));
  const at8 = fitRules(rules, 8192).text.length; assert.ok(at8 > 5900 && at8 <= 6000, String(at8));
  const hebrew = fitRules('כלל אחד\n'.repeat(4000), 32768); assert.ok(Buffer.byteLength(hebrew.text) <= 16384); assert.ok(!hebrew.text.includes('\uFFFD'));
  assert.ok(fitRules('# Rules\n' + 'x'.repeat(40000), 32768).text.length > 16000);
});

test('log: one line for each change of a tool server', () => {
  const lines = [], write = process.stderr.write; let show;
  log.apply({ logger: { buffer: [], exporter: e => { show = e.export; } } });
  const say = (type, text) => show({ ts: 0, name: 'mcp', type, args: [text] });
  process.stderr.write = s => { lines.push(s); return true; };
  try {
    for (let i = 1; i <= 50; i++) { say('warn', 'mcp-client(gone): connection attempt failed: Error: x'); say('warn', `mcp-client(gone): connection failed; retrying in 60000ms (attempt ${i}/1000000000)`); }
    say('info', 'mcp-client(gone): reconnected and re-synced tools (attempt 50/1000000000)'); say('info', 'mcp-client(gone): tool list changed, re-syncing');
    say('warn', 'mcp-client(gone): connection lost; reconnecting in 1000ms (attempt 1/1000000000)'); say('warn', 'mcp-client(gone): connection attempt failed: Error: y');
    say('error', 'mcp-client(gone): tool re-sync failed: z'); say('warn', 'something else'); say('warn', 'something else');
  } finally { process.stderr.write = write; }
  assert.deepEqual(lines.map(l => /connection attempt failed|reconnected|connection lost|re-sync failed|something else/.exec(l)?.[0]), ['connection attempt failed', 'reconnected', 'connection lost', 'connection attempt failed', 're-sync failed', 'something else', 'something else']);
});

test('results: files are counted, a presented file stays, the person\'s save is not listed', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rc-'));
  try {
    const any = f => (['win32', 'darwin'].includes(process.platform) ? f.toUpperCase() : f);   // elsewhere another case is another file
    const p = n => join(dir, n), out = [], g = new ActivityGroups({ emit: f => out.push(f) });
    writeFileSync(p('a.md'), 'one\n'); writeFileSync(p('notes.txt'), 'mine\n'); await wait(20);
    const tr = new DeliverableTracker(dir); tr.snapshot();
    for (const [i, text] of ['two\n', 'one\n'].entries()) { writeFileSync(p('a.md'), text); g.card({ id: 'e' + i, name: 'edit', state: 'done', args: { file_path: i ? p('a.md') : any(p('a.md')) } }, tr.check('a.md', { explicit: true })); }
    g.card({ id: 'r', name: 'read', state: 'done', args: { file_path: p('a.md') } }); g.card({ id: 'r2', name: 'read', state: 'done', args: { file_path: p('a.md') } }); g.end();
    assert.deepEqual(out.at(-1).counts, { edit: 1, read: 1 }); assert.equal(out.at(-1).tools, 4);
    assert.equal(tr.shown('a.md').path, 'a.md'); assert.deepEqual(tr.withdrawn(), []); assert.deepEqual([...tr.outputs.keys()], ['a.md']);
    const t0 = Date.now(); writeFileSync(p('out.txt'), 'x\n'); tr.ran(t0); await wait(2200);
    writeFileSync(p('notes.txt'), 'mine, saved by hand\n'); assert.deepEqual(tr.sweep().map(d => d.path), ['out.txt']);
    const t1 = Date.now() + 2100; await wait(2200); writeFileSync(p('late.txt'), 'y\n');   // by a command after the end of the turn
    const next = new DeliverableTracker(dir); next.snapshot(tr); next.ran(t1); assert.deepEqual(next.sweep().map(d => [d.path, d.status]), [['late.txt', 'created']]);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
