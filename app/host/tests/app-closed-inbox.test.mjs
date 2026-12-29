// What waits for a chat when the app is closed: a message of the person, the notice of a helper. After the next start the model reads it, once. Windows ends the Harness from
// outside; Linux and macOS send it a signal, and it then cancels its inbox. What Stop took away does not come back.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { apply } from '../server/agent/plugins/strata-hold.mjs';
import { openBridge, skip, wait } from './helpers/goals-rig.mjs';

const win = process.platform === 'win32', SHELL = win ? 'pwsh' : 'bash', sleep = seconds => win ? `Start-Sleep -Seconds ${seconds}` : `sleep ${seconds}`;
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join('\n');
/** CHAT-READ and CHAT-SLOW give work to a helper that has more to tell than its last message. CHAT-READ answers slowly after the notice, CHAT-SLOW before it. CHAT-STEER runs a long command, CHAT-HELP lets a helper do that. */
async function model(t) {
  const requests = [], state = { slow: true, held: 0 };
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method !== 'POST') { res.writeHead(200, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ ok: true, data: [{ id: 'scripted-model' }] })); }
    const messages = JSON.parse(raw).messages, users = messages.filter(m => m.role === 'user').map(textOf), tools = messages.filter(m => m.role === 'tool').map(textOf), all = users.join('\n');
    requests.push({ users, tools });
    let say = 'ok', call = null;
    if (/CHAT-(?:READ|SLOW)/.test(all)) {
      if (!tools.length) call = ['subagent', { description: 'Builder', prompt: 'HELPER please' }];
      else if (state.slow && (/CHAT-SLOW/.test(all) || /^Background subagent/m.test(all))) { state.held++; await wait(12_000); }
    } else if (/CHAT-HELP/.test(all)) {
      if (!tools.length) call = ['subagent', { description: 'Builder', prompt: 'HELPER-LONG please' }];
      else if (/And now\?/.test(all) && tools.length === 1) call = ['send_message', { agent_id: /started subagent ([0-9a-f-]{36})/.exec(tools[0])[1], message: 'GO-ON please' }];
    } else if (/HELPER-LONG/.test(all)) { if (!tools.length && !/GO-ON/.test(all)) call = [SHELL, { description: 'Build', command: sleep(40) }];
    } else if (/HELPER/.test(all)) {
      if (!tools.length) call = [SHELL, { description: 'Build', command: sleep(60), run_in_background: true }];
      else say = all.includes('Still running in the background') ? 'Nothing to add.' : 'FULL-REPORT: port 5173.';
    } else if (/CHAT-STEER/.test(all) && !tools.length) call = [SHELL, { description: 'Build', command: sleep(40) }];
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'scripted-model', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    send({ role: 'assistant', content: say });
    if (call) send({ tool_calls: [{ index: 0, id: `call_${requests.length}`, type: 'function', function: { name: call[0], arguments: JSON.stringify(call[1]) } }] });
    send({}, call ? 'tool_calls' : 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'closed-')), open = () => openBridge({ url: `http://127.0.0.1:${server.address().port}/v1` }, dir, { holdMs: 1500 }), r = open();
  let last = r;
  t.after(async () => { try { await last.bridge.close(); } catch { /* closed */ } server.closeAllConnections(); server.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const until = async (check, what) => { for (const end = Date.now() + 60_000; !check() && Date.now() < end;) await wait(100); assert.ok(check(), what); };
  /** The app is closed and opened again, and the person writes. What the model then reads from the user side. */
  const after = async first => { await last.bridge.close(); state.slow = false; last = open(); await first.done; await last.say('c', 'And now?').done; return requests.filter(q => q.users.some(u => u.includes('And now?'))).at(-1)?.users ?? []; };
  return Object.assign(r, { requests, state, after, until });
}
const notices = users => users.filter(u => /^Background subagent/m.test(u));
const whole = /Nothing to add\.[\s\S]*it had written:\nFULL-REPORT: port 5173/;

test('the notice of a helper was read, then the app is closed in the same turn: it is not read a second time', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-READ go');
  await r.until(() => r.state.held, 'the chat reads the notice'); await wait(1000);
  const seen = notices(await r.after(first)); assert.equal(seen.length, 1, JSON.stringify(seen)); assert.match(seen[0], whole);
});

test('the notice of a helper waits when the app is closed: it is read once, with all of its words', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-SLOW go');
  await r.until(() => r.requests.some(q => !q.users.some(u => /CHAT/.test(u)) && q.users.some(u => /Still running in/.test(u))), 'the helper is told'); await wait(2500);
  const seen = notices(await r.after(first)); assert.equal(seen.length, 1, JSON.stringify(seen)); assert.match(seen[0], whole);
});

test('a message of the person waits when the app is closed: the model reads it afterwards, once', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-STEER go'); await r.until(() => r.requests.length, 'asked'); await wait(2500);
  assert.equal((await r.bridge.steerMessage({ chatId: 'c', text: 'USE-PORT-8080 instead' })).ok, true); await wait(500);
  const users = await r.after(first); assert.equal(users.filter(u => u.includes('USE-PORT-8080')).length, 1, JSON.stringify(users.slice(-4)).slice(0, 1500));
});

test('a waiting message that Stop took away does not come back after the app was closed', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-STEER go'); await r.until(() => r.requests.length, 'asked'); await wait(2500);
  await r.bridge.steerMessage({ chatId: 'c', text: 'USE-PORT-8080 instead' }); assert.equal((await r.stop('c')).stopped, true);
  assert.ok(!(await r.after(first)).some(u => u.includes('USE-PORT-8080')));
});

test('Stop is pressed and the app is closed at the same moment: the waiting message does not come back', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-STEER go'); await r.until(() => r.requests.length, 'asked'); await wait(2500);
  await r.bridge.steerMessage({ chatId: 'c', text: 'USE-PORT-8080 instead' }); void r.bridge.stop('c').catch(() => {});
  assert.ok(!(await r.after(first)).some(u => u.includes('USE-PORT-8080')));
});

test('a message of the person to a helper waits when the app is closed: the helper reads it when it goes on, once', { skip, timeout: 170_000 }, async t => {
  const r = await model(t), first = r.say('c', 'CHAT-HELP go'); await r.until(() => r.requests.some(q => q.users.some(u => /^HELPER-LONG/m.test(u))), 'the helper works'); await wait(3000);
  const helperId = [...r.bridge._debug().chats.get('c').turn.children.keys()][0];
  assert.equal((await r.bridge.messageHelper({ chatId: 'c', helperId, text: 'USE-TABS please', delivery: 'steer' })).ok, true); await wait(500);
  await r.after(first); const on = () => r.requests.filter(q => q.users.some(u => u.includes('GO-ON')) && !q.users.some(u => u.includes('CHAT-HELP')));
  await r.until(() => on().length, 'the helper goes on'); assert.equal(on().at(-1).users.filter(u => u.includes('USE-TABS')).length, 1, JSON.stringify(on().at(-1).users).slice(0, 1500));
});

/** A message for a helper that works, then `stop`, then the helper is continued. How often it reads the message. */
async function toHelper(t, stop) {
  const r = await model(t), first = r.say('c', 'CHAT-HELP go'); await r.until(() => r.requests.some(q => q.users.some(u => /^HELPER-LONG/m.test(u))), 'the helper works'); await wait(3000);
  const helperId = [...r.bridge._debug().chats.get('c').turn.children.keys()][0];
  assert.equal((await r.bridge.messageHelper({ chatId: 'c', helperId, text: 'USE-TABS please', delivery: 'steer' })).ok, true); await wait(500);
  await stop(r, first, helperId); const on = () => r.requests.filter(q => q.users.some(u => u.includes('GO-ON')) && !q.users.some(u => u.includes('CHAT-HELP')));
  await r.until(() => on().length, 'the helper goes on'); return on().at(-1).users.filter(u => u.includes('USE-TABS')).length;
}
test('a message to a helper that waits when Stop is pressed is gone: the helper does not read it when it goes on', { skip, timeout: 170_000 }, async t =>
  assert.equal(await toHelper(t, async (r, first) => { assert.equal((await r.stop('c')).stopped, true); await first.done; await r.say('c', 'And now?').done; }), 0));

test('the same when only the helper is stopped', { skip, timeout: 170_000 }, async t =>
  assert.equal(await toHelper(t, async (r, first, helperId) => { assert.equal((await r.bridge.stopHelper({ chatId: 'c', helperId })).ok, true); await first.done; await r.say('c', 'And now?').done; }), 0));

test('the same when Stop is pressed and the app is closed at the same moment', { skip, timeout: 170_000 }, async t =>
  assert.equal(await toHelper(t, async (r, first) => { void r.bridge.stop('c').catch(() => {}); await r.after(first); }), 0));

test('the end of the app leaves what waits in the inbox, in every state of the chat, and in that of a helper; any other end clears it as before', () => {
  const on = {}; apply({ on: (name, f) => { (on[name] ??= []).push(f); }, get: () => null, jobs: { list: () => [], events: { subscribe() {} } } });
  // cancel as dsh-agent-loop has it (agent.js:124): the same for a turn, for a summary and for a chat at rest
  class Inbox { list = ['message', 'notice']; clear() { this.list = []; } remove(m) { this.list = this.list.filter(x => x !== m); } }
  class Agent {
    inbox = new Inbox(); wake = true; causes = [];
    constructor(header = {}) { this.session = { header, log: [] }; for (const f of on['agent/created'] ?? []) assert.equal(f({ agent: this }), undefined); }
    cancel(cause, options = {}) { if (!options.keepInbox) { this.inbox.clear(); this.wake = false; } this.causes.push(cause.kind); }
  }
  const closed = new Agent(); closed.cancel({ kind: 'disposed' }); assert.deepEqual([closed.inbox.list, closed.wake, closed.causes], [['message', 'notice'], false, ['disposed']]);
  const stopped = new Agent(); stopped.inbox.remove('message'); stopped.cancel({ kind: 'user' }, { keepInbox: true }); stopped.cancel({ kind: 'disposed' }); assert.deepEqual([stopped.inbox.list, stopped.causes], [['notice'], ['user', 'disposed']], 'what Stop took out stays out');
  const archived = new Agent(); archived.cancel({ kind: 'user' }); assert.deepEqual(archived.inbox.list, []);
  const helper = new Agent({ origin: 'subagent' }); helper.cancel({ kind: 'disposed' }); assert.deepEqual(helper.inbox.list, ['message', 'notice']);
  const ended = new Agent({ origin: 'subagent' }); ended.cancel({ kind: 'parent' }); assert.deepEqual(ended.inbox.list, [], 'its chat goes away, the app does not');
});
