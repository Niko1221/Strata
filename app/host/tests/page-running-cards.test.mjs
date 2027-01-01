/**
 * What a person sees of a command in the background: the real chat screen over the real store, fed with the frames that the host's own projector and
 * activity lines make (helpers/two-windows-rig.mjs). The host's side: command-cards.test.mjs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mount, problems } from './helpers/small-react.mjs';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';
import { JOB_LOST, TurnProjector, jobEnd } from '../server/agent/events.mjs';
import { ActivityGroups } from '../server/agent/deliverables.mjs';

const RED = jobEnd({ status: 'completed', detail: 'exit code: 7' });
const ev = (type, data) => ({ type: 'event', event: { type, data, time: 1, seq: 1 } });
let calls = 0;
/** The frames of a reply with these commands: [command, the text of its result]. */
async function reply(commands, frame, working) {
  const p = new TurnProjector(), groups = new ActivityGroups({ emit: frame }), eat = item => { for (const f of p.consume(item)) { frame(f); if (f.type === 'agent-tool') groups.card(f.tool); } };
  for (const [command, text] of commands) {
    const callId = 'c' + ++calls;
    eat(ev('tool/call', { callId, name: 'pwsh', arguments: JSON.stringify({ command }) })); eat(ev('tool/result', { message: { toolCallId: callId, content: [{ type: 'text', text }] } }));
  }
  await working?.(); groups.text(); frame({ type: 'delta', text: 'I did it.' }); frame(done);
}
const BUILD = ['npm run build', 'started background job pwsh-1'];

test('opening a tool card translates its output without translating hidden output on chat open', async t => {
  location.hash = '';
  const p = await profile(t);
  const id = 'tool-history';
  const now = new Date().toISOString();
  await p.store.save(id, JSON.stringify({ id, title: 'Tool history', createdAt: now, updatedAt: now,
    messages: [{ id: 'reply', role: 'assistant', content: 'Finished.', at: now,
      tools: [{ id: 'tool', name: 'pwsh', state: 'done', args: {}, preview: 'command', effect: 'Output',
        scope: 'shell', result: 'First &amp; last row' },
        { id: 'task', name: 'mcp', state: 'done', args: {}, preview: 'task', effect: 'Output',
          scope: 'shell', result: 'Live &amp; visible', progress: { pct: 42 },
          mcpTask: { taskId: 'active', status: 'working', cancellable: true } }] }],
  }));
  const page = await p.open();
  page.selectSession(id);
  await until(() => page.getState().activeSession === id, 'the tool history is shown');
  const screen = mount(page.ChatScreen);
  t.after(() => screen.close());
  const card = (index = 0) => screen.find('details').filter(node => node.props.className === 'disclosure tool-summary')[index];
  const output = index => card(index).kids.find(node => node.tag === 'div').kids.find(node => node.tag === 'p').props.children;
  assert.equal(output(), 'First &amp; last row');
  assert.equal(card(1).props.open, true);
  assert.equal(card(1).props['data-running'], true);
  assert.equal(output(1), 'Live & visible');
  assert.ok(screen.find('span').some(node => node.props.className === 'tool-summary__run' && node.props.children === '42%'));
  card().props.onToggle({ currentTarget: { open: true } });
  assert.equal(output(), 'First & last row');
  card().props.onToggle({ currentTarget: { open: false } });
  assert.equal(output(), 'First &amp; last row');
});

/** `say(message)`: the commands of the reply. `jobs` is what the host knows of the background commands. */
async function rig(t, say) {
  const host = { jobs: { 'pwsh-1': null }, asked: [], get: path => path.startsWith('/api/agent/pending?') ? { pending: [], jobs: host.jobs, lost: JOB_LOST } : null,
    stream: async (_, body, frame) => { host.asked.push(body.message); frame({ ...start, requestId: body.requestId }); host.during?.(body); await reply(say(body.message), frame, host.working); } };
  location.hash = '';   // a branch of the test before left its own there
  const p = await profile(t, host), page = await p.open(), { id } = page.newSession(), screen = mount(page.ChatScreen); t.after(() => screen.close());
  const text = n => [n?.props?.children].flat(9).map(c => typeof c === 'string' ? c : '').join('') + (n?.kids ?? []).map(text).join('');
  return { ...p, host, page, id, words: tag => { screen.settle(); return screen.find(tag).map(text); }, tools: (w = page) => w.chat(id).messages.flatMap(m => m.tools ?? []) };
}

test('a reply shows that its command still runs, also under its activity line; then how it ended', async t => {
  const r = await rig(t, message => message === 'build' ? [BUILD] : []);
  await r.page.sendMessage('build');
  assert.ok(r.page.chat(r.id).messages.at(-1).blocks.some(b => b.kind === 'group'), 'the reply has an activity line');
  assert.deepEqual(r.words('ToolCard').map(w => /Running in the background.*npm run build.*Running…/.test(w)), [true], r.words('ToolCard').join() + problems.slice(0, 3).join(' | '));
  // The end was told while this page did not listen: it asks at the end of the next turn.
  r.host.jobs = { 'pwsh-1': RED };
  await r.page.sendMessage('go on'); await until(() => r.tools()[0].exit === 7, 'the page asks');
  assert.match(r.words('ToolCard')[0], /The command failed.*npm run build.*Failed/);
});

test('in the list of a reply with three steps a running command is in progress, one that nobody knows about is unconfirmed', async t => {
  const r = await rig(t, () => [['dir', 'a.txt'], BUILD, ['git status', 'clean']]);
  let live; r.host.working = () => { live ??= r.words('ToolCard'); };
  await r.page.sendMessage('build');
  assert.equal(live.length, 1, 'while the reply goes on: the card of the running one only'); assert.match(live[0], /npm run build.*Running…/);
  const steps = () => r.words('li').filter(w => /npm run build/.test(w)), head = () => r.words('summary').find(w => /2 done/.test(w));
  assert.match(steps()[0], /Running in the background · npm run build.*In progress/); assert.match(head(), /Running in the background · npm run build/);
  assert.doesNotMatch(head(), /Unconfirmed/);
  r.host.jobs = {};   // the host was started again
  await r.page.sendMessage('go on'); await until(() => r.tools()[1].unsure, 'the page asks');
  assert.match(steps()[0], /Ran a command · npm run build.*Unconfirmed/); assert.match(head(), /Unconfirmed/);
  assert.match(r.words('ToolCard')[0], /Ran a command.*npm run build.*Unconfirmed/);
});

test('a chat that is opened later asks how its commands ended; a branch does not go on with a command of the first chat', async t => {
  const r = await rig(t, () => [BUILD]);
  await r.page.sendMessage('build'); await r.page.flushSessions();
  const other = r.page.branchFrom(r.page.chat(r.id).messages.at(-1).id), copied = r.page.chat(other).messages.at(-1).tools[0];
  assert.deepEqual([copied.background, copied.unsure, copied.verb], [undefined, true, 'Ran a command']);
  assert.equal(r.tools()[0].background, 'pwsh-1', 'the first chat keeps it'); await r.page.flushSessions();
  r.host.jobs = { 'pwsh-1': RED };
  const b = await r.open(); assert.ok(b.chat(r.id).summary, 'not read yet');
  b.selectSession(r.id); await until(() => r.tools(b)[0]?.exit === 7, 'the window asks');
});

test('an answer that was given before a command began does not call this command lost', async t => {
  const r = await rig(t, message => [message === 'build' ? BUILD : ['npm run dev', 'started background job pwsh-2']]), get = r.host.get;
  let give; const late = new Promise(ok => { give = ok; });
  r.host.get = path => path.startsWith('/api/agent/pending?') ? late : get(path);
  await r.page.sendMessage('build');   // its end asks, and the answer takes its time
  r.host.working = async () => {
    r.host.get = get; r.host.jobs = { 'pwsh-1': RED, 'pwsh-2': null }; give({ pending: [], jobs: { 'pwsh-1': RED }, lost: JOB_LOST });
    await until(() => r.tools()[0].exit === 7, 'the late answer');
  };
  await r.page.sendMessage('serve');
  assert.deepEqual([r.tools()[1].background, r.tools()[1].unsure], ['pwsh-2', undefined]);
});

test('a message that waits is sent after a reply in which a command ended red or ran out of time', async t => {
  for (const [what, text] of [['red', '3 failed\n[exit code: 1]'], ['cut', 'x\n[timed out after 5000ms]']]) await t.test(what, async t => {
    const r = await rig(t, message => message === 'test' ? [['npm test', text]] : []);
    r.host.during = body => { r.host.during = null; r.page.parkMessage(r.id, 'and then', body.requestId); };
    await r.page.sendMessage('test');
    for (let i = 0; i < 100 && r.host.asked.length < 2; i++) await wait(20);
    assert.deepEqual(r.host.asked, ['test', 'and then']);
  });
});
