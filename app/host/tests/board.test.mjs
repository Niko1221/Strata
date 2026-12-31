// The task board: what lands in which column, which button a card gets, what a dismissal hides, and what the host keeps so that it
// stays true (a new run clears the last problem; the loop and chat records the board reads).
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { createTaskService } from '../server/tasks.mjs';
import { lastLine } from '../server/task-report.mjs';

const compiled = await build({ stdin: { contents: "export * from './src/lib/board'; export * from './src/lib/loop-runner'; export * from './src/lib/task-handover'; export * from './src/lib/i18n';", resolveDir: process.cwd(), loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
const { boardCards, boardNeedCount, isInside, canApproveOnBoard, sameRequest, plainLine, folderName, LoopScheduler, chatHandoverMessage } = await import(`data:text/javascript;base64,${Buffer.from(compiled.outputFiles[0].text).toString('base64')}`);

const NOW = Date.parse('2026-10-19T12:00:00Z');
const ago = ms => new Date(NOW - ms).toISOString();
const MIN = 60_000, HOUR = 3_600_000, DAY = 86_400_000;
const task = (over = {}) => ({ id: 't1', title: 'Backup check', prompt: 'p', frequency: 'daily', at: '02:00', weekday: 1, timeZone: 'UTC', enabled: true, nextRunAt: new Date(NOW + HOUR).toISOString(), status: 'done', lastRunAt: ago(2 * HOUR), finishedAt: ago(2 * HOUR - MIN), ...over });
const msg = (role, content, over = {}) => ({ id: `m${Math.random()}`, role, content, at: ago(HOUR), ...over });
const chat = (over = {}) => ({ id: 'c1', title: 'Fix rounding', workspace: 'C:\\work\\billing-api', createdAt: ago(DAY), updatedAt: ago(HOUR), messages: [msg('user', 'fix it'), msg('assistant', 'Fixed. Totals now round to the cent.')], tokensIn: 0, tokensOut: 0, ...over });
const input = (over = {}) => ({ tasks: [], sessions: [], liveChats: [], loopChats: [], pending: null, activeSession: null, now: NOW, ...over });
const ask = (over = {}) => ({ id: 'tool1', name: 'write_file', approvalKey: 'live-review', args: {}, preview: 'logs/a.txt', effect: 'Change a file', scope: 'write', target: 'C:\\work\\billing-api\\logs\\a.txt', state: 'proposed', live: true, ...over });
const waitingChat = (tool, over = {}) => chat({ messages: [msg('user', 'go'), msg('assistant', '', { tools: [tool] })], ...over });
const ids = list => list.map(c => c.id);

test('a scheduled task lands where its state puts it', () => {
  const b = boardCards(input({ tasks: [
    task({ id: 'run', status: 'running', lastRunAt: ago(2 * MIN), finishedAt: null }),
    task({ id: 'err', status: 'error', error: 'no model loaded' }),
    task({ id: 'stop', status: 'cancelled', error: 'Run stopped.' }),
    task({ id: 'gone', status: 'interrupted' }),
    task({ id: 'yes', status: 'done', attention: 'It wanted a yes.', lastLine: 'All 4 folders read.' }),
    task({ id: 'ok', status: 'done', lastLine: 'Twelve changes this week.' }),
    task({ id: 'new', status: 'idle', lastRunAt: undefined, finishedAt: undefined }),
    task({ id: 'old', status: 'done', finishedAt: ago(8 * DAY), lastRunAt: ago(8 * DAY) }),
    task({ id: 'arch', status: 'error', archived: true, error: 'x' }),
  ] }));
  assert.deepEqual(ids(b.columns.running), ['run']);
  assert.deepEqual(ids(b.columns.attention).sort(), ['err', 'gone', 'stop', 'yes']);
  assert.deepEqual(ids(b.columns.done), ['ok'], 'older than 7 days, archived and never-run tasks are not on the board');
  assert.deepEqual(b.columns.waiting, []);
  assert.equal(b.need, 4);
  assert.deepEqual(b.problemTasks.sort(), ['err', 'gone', 'stop', 'yes']);
});

test('a task card has one next step and a menu, by what happened', () => {
  const b = boardCards(input({ tasks: [task({ id: 'run', status: 'running', finishedAt: null }), task({ id: 'err', status: 'error', error: 'boom' }), task({ id: 'yes', attention: 'a' }), task({ id: 'ok' })] }));
  const by = id => Object.values(b.columns).flat().find(c => c.id === id);
  assert.deepEqual([by('run').primary, by('run').menu], ['stop-task', ['open-task']]);
  assert.deepEqual([by('err').primary, by('err').menu], ['run-again', ['open-task', 'continue', 'dismiss']]);
  assert.deepEqual([by('yes').primary, by('yes').menu], ['view-result', ['open-task', 'continue', 'dismiss']], 'an unattended denial opens the partial result first');
  assert.deepEqual([by('ok').primary, by('ok').menu], ['view-result', ['dismiss']], 'a Done card can be dismissed too');
  assert.equal(by('err').reason.tone, 'bad');
  assert.equal(by('yes').reason.tone, 'warn');
});

test('the card of a task whose command was stopped says so, not the promise of its answer', () => {
  const card = over => boardCards(input({ tasks: [task({ lastLine: 'The build still runs.', output: 'The build still runs.', ...over })] })).columns.done[0].line;
  assert.equal(card({ stoppedCommands: ['npm run build', 'npm run dev'] }), 'Still running at the end of the task, so it was stopped: npm run build, npm run dev');
  assert.equal(card({ stoppedCommands: [] }), 'The build still runs.');
});

test('dismissing a task hides that run only; a newer run brings its problem back', () => {
  const failed = task({ status: 'error', error: 'boom', finishedAt: ago(3 * HOUR) });
  assert.equal(boardCards(input({ tasks: [{ ...failed, ackedAt: ago(HOUR) }] })).need, 0);
  assert.equal(boardCards(input({ tasks: [{ ...failed, ackedAt: ago(4 * HOUR) }] })).need, 1, 'dismissed before this run ended');
  const done = task({ ackedAt: ago(MIN) });
  assert.equal(boardCards(input({ tasks: [done] })).columns.done.length, 0);
});

test('the next scheduled runs are listed soonest first, paused tasks left out', () => {
  const b = boardCards(input({ tasks: [task({ id: 'b', title: 'B', nextRunAt: new Date(NOW + 2 * HOUR).toISOString() }), task({ id: 'a', title: 'A', nextRunAt: new Date(NOW + HOUR).toISOString() }), task({ id: 'p', enabled: false })] }));
  assert.deepEqual(b.upcoming.map(u => u.id), ['a', 'b']);
});

test('a chat waits only while the host still holds the approval', () => {
  const s = waitingChat(ask());
  assert.deepEqual(ids(boardCards(input({ sessions: [s], liveChats: ['c1'], pending: [{ chatId: 'c1', callIds: ['tool1'], at: NOW - 4 * MIN }] })).columns.waiting), ['c1']);
  const gone = boardCards(input({ sessions: [s], pending: [] }));
  assert.equal(gone.columns.waiting.length, 0, 'the host no longer holds it: a stale card is not a question');
  assert.equal(boardCards(input({ sessions: [s], pending: null })).columns.waiting.length, 1, 'unknown: keep the question visible');
  const card = boardCards(input({ sessions: [s], liveChats: ['c1'], pending: [{ chatId: 'c1', callIds: ['tool1'], at: NOW - 4 * MIN }] })).columns.waiting[0];
  assert.equal(card.at, NOW - 4 * MIN);
  assert.equal(boardCards(input({ sessions: [s], liveChats: ['c1'], pending: [{ chatId: 'c1', callIds: ['tool1'] }] })).columns.running.length, 0, 'a waiting chat is not also running');
});

const folder = 'C:\\work\\billing-api';
const file = 'logs/a.txt';
const read = ask({ name: 'read', scope: 'read', target: file, args: { file_path: file } });
const write = ask({ name: 'write', target: file, args: { file_path: file, content: 'Full replacement.\nLine 2\n' } });
const held = (tool, over = {}) => ({ chatId: 'c1', folder, callIds: [tool.id],
  calls: [{ callId: tool.id, tool: tool.name, at: NOW - 4 * MIN, approvalKey: tool.approvalKey }], ...over });
const proposed = (tool, pending = [held(tool)], chatOver = {}) =>
  boardCards(input({ sessions: [waitingChat(tool, chatOver)], pending })).columns.waiting[0];

test('verified reads offer Allow once, whole writes require review, incomplete changes and commands go to chat', () => {
  const ok = proposed(read);
  assert.equal(ok.primary, 'approve');
  assert.deepEqual(ok.menu, ['deny', 'open-chat']);
  assert.equal(ok.approve.toolId, 'tool1');
  assert.equal(ok.request.relative, file);
  const review = proposed(write);
  assert.equal(review.primary, 'review');
  assert.equal(review.approve.content, write.args.content);
  for (const tool of [
    ask(), ask({ scope: 'shell', name: 'bash', target: 'git status' }),
    ask({ scope: 'connected', target: 'github' }),
    { ...write, args: { file_path: file }, preview: 'A preview is not the replacement' },
    { ...write, args: { ...write.args, file_path: 'other.txt' } },
    { ...write, args: { ...write.args, path: file } },
    { ...write, args: { ...write.args, content: 'partial…' } },
    { ...write, args: { ...write.args, content: '' } },
    { ...write, args: { ...write.args, truncated: true } },
    { ...write, name: 'edit' }, { ...read, name: 'grep' }, { ...read, name: 'bash' },
    { ...read, target: undefined }, { ...read, args: {} },
  ]) {
    const card = proposed(tool);
    assert.equal(card.primary, 'open-chat', JSON.stringify(tool));
    assert.equal(card.approve, undefined);
    assert.deepEqual(card.menu, []);
  }
});

test('unknown, foreign and ambiguous host questions are never answerable', () => {
  for (const tool of [read, write]) {
    const bad = [
      null,
      [held(tool, { folder: null })],
      [held(tool, { folder: 'C:\\other' })],
      [held(tool, { calls: [] })],
      [held(tool, { calls: [{ callId: tool.id, tool: tool.name, at: NOW, approvalKey: 'previous-mode' }] })],
      [held(tool, { calls: [{ callId: tool.id, tool: tool.name, at: NOW }] })],
      [held(tool, { calls: [{ callId: tool.id, tool: 'bash', at: NOW }] })],
    ];
    for (const pending of bad) assert.equal(proposed(tool, pending).approve, undefined);
    assert.equal(proposed(tool, [held(tool, { chatId: 'foreign' })]), undefined);
    assert.equal(proposed(tool, [held(tool, { callIds: ['foreign'] })]), undefined);
    const duplicate = [msg('assistant', '', { tools: [tool, tool] })];
    assert.equal(proposed(tool, [held(tool)], { messages: duplicate }).approve, undefined);
  }
  assert.equal(canApproveOnBoard(read, folder), true);
  assert.equal(isInside('c:\\WORK\\Billing-API\\a.ts', folder), true, 'Windows paths ignore case');
  assert.equal(isInside('/home/me/proj/a.ts', '/home/me/proj'), true);
  assert.equal(isInside('/home/me/project2/a.ts', '/home/me/proj'), false);
  assert.equal(isInside('/home/me/Proj/a.ts', '/home/me/proj'), false, 'Linux paths do not ignore case');
  for (const path of ['C:etc', 'C:\\work\\other\\a.txt', '../secret', 'C:\\work\\billing-api\\..\\secret.txt',
    '~\\escape', 'logs\\.. \\escape', 'a:stream', 'http://example.org/a', 'NUL', 'foo…', 'a\u202eb', 'UNC?', '/outside']) {
    assert.equal(isInside(path, folder), false, path);
  }
});

test('compare the displayed request to the current tool, content, workspace and call time', () => {
  const session = waitingChat(write);
  const original = proposed(write, [held(write)], session);
  assert.equal(sameRequest(original, structuredClone(original)), true);
  const { calls } = held(write);
  assert.equal(sameRequest(original, proposed(write, [held(write, { calls: [{ ...calls[0], at: NOW }] })], session)), false);
  const edited = structuredClone(session);
  edited.messages[1].tools[0].args.content = 'New content';
  assert.equal(sameRequest(original, proposed(write, [held(write)], edited)), false);
  assert.equal(sameRequest(original, proposed(write, null, session)), false);
  assert.equal(sameRequest(original, proposed(write)), false, 'new message with the same tool id');
});

test('simultaneous requests in one chat stay distinct and badge counts match', () => {
  const other = { ...read, id: 'tool2' };
  const pending = [{ ...held(write), callIds: [write.id, other.id], calls: [...held(write).calls, ...held(other).calls] }];
  const sessions = [chat({ messages: [msg('assistant', '', { tools: [write, other] })] })];
  const sample = input({ pending, sessions, liveChats: ['c1'] });
  const result = boardCards(sample);
  assert.equal(result.columns.running.length, 0);
  assert.equal(new Set(result.columns.waiting.map(c => c.key)).size, 2);
  assert.equal(result.need, 2);
  assert.equal(boardNeedCount(sample), result.need);
});

test('a later attempt cannot inherit a summary or invent the next run from a stale date', () => {
  const tasks = [
    task({ id: 'old', resultRunAt: ago(5 * HOUR), lastLine: 'prior result', output: 'old answer', nextRunAt: ago(HOUR) }),
    task({ id: 'stopped', status: 'cancelled', lastLine: 'prior result', nextRunAt: 'bad-date' }),
    task({ id: 'failed', status: 'error', lastLine: 'prior result', output: 'old answer', enabled: false }),
    task({ id: 'running', status: 'running', lastLine: 'prior result' }),
    task({ id: 'blocked', status: 'done', attention: 'Write denied. Nothing was changed.', output: 'Partial report.' }),
  ];
  const sample = input({ tasks });
  const result = boardCards(sample);
  assert.deepEqual(ids(result.upcoming), ['blocked']);
  const cards = Object.values(result.columns).flat();
  assert.equal(cards.some(c => c.line === 'prior result'), false);
  assert.equal(cards.find(c => c.id === 'blocked').line, 'Partial report.');
  assert.equal(cards.find(c => c.id === 'blocked').reason.detail, 'Write denied.');
  assert.equal(cards.find(c => c.id === 'stopped').reason.tone, 'plain');
  assert.equal(boardNeedCount(sample), result.need);
});

test('a running chat and a running loop are one card each, never two for the same chat', () => {
  const loop = { prompt: 'check the build', everyMs: 10 * MIN, startedAt: NOW - 20 * MIN, state: 'running', answers: 2, maxRuns: 6, nextAt: NOW + 4 * MIN, lastText: 'Build is still red.' };
  const b = boardCards(input({ sessions: [chat({ loop }), chat({ id: 'c2', title: 'Refactor', agents: [{ id: 'a', name: 'h', description: '', status: 'working', durationMs: 0, tokens: 0 }] })], liveChats: ['c2'], loopChats: ['c1'] }));
  assert.deepEqual(b.columns.running.map(c => [c.key, c.primary, c.menu]), [['chat:c2', 'open-chat', ['stop-chat']], ['loop:c1', 'stop-loop', ['open-chat']]].sort((x, y) => b.columns.running.findIndex(c => c.key === x[0]) - b.columns.running.findIndex(c => c.key === y[0])));
  const l = b.columns.running.find(c => c.source === 'loop');
  assert.deepEqual(l.meta, { text: 'answer {0} of {1}', params: [3, 6] });
  assert.equal(l.nextAt, NOW + 4 * MIN);
  assert.equal(b.columns.running.find(c => c.id === 'c2').meta.params[0], 1);
});

test('a loop that ended is Done, unless 3 runs in a row failed; then it needs attention', () => {
  const ended = why => chat({ loop: { prompt: 'watch', everyMs: 5 * MIN, startedAt: NOW - HOUR, state: 'ended', endedWhy: why, endedAt: NOW - 10 * MIN, answers: 3 } });
  for (const why of ['count', 'said-done', 'time', 'cap', 'stopped', 'closed']) {
    const b = boardCards(input({ sessions: [ended(why)] }));
    assert.equal(b.columns.done.length, 1, why);
    assert.equal(b.columns.attention.length, 0, why);
  }
  const bad = boardCards(input({ sessions: [ended('failures')] })).columns.attention[0];
  assert.equal(bad.reason.kind, 'loop-failed');
  assert.deepEqual([bad.primary, bad.menu], ['open-chat', ['continue', 'dismiss']]);
  const running = chat({ loop: { prompt: 'x', everyMs: MIN, startedAt: NOW - HOUR, state: 'running', answers: 1 } });
  assert.equal(boardCards(input({ sessions: [running] })).columns.done[0].chip.text, 'Stopped when Strata closed', 'a record that says running with no loop behind it is a loop the window closed on');
});

test('an answer that failed after a loop had ended is on the board, also when the card of the loop was dismissed', () => {
  const at = ms => [msg('user', 'go', { at: ago(ms) }), msg('assistant', '', { at: ago(ms), error: 'The model stopped answering.' })];
  const board = (endedAgo, answeredAgo, over = {}) => { const x = input({ sessions: [chat({ messages: at(answeredAgo), updatedAt: ago(answeredAgo), lastReadAt: ago(DAY), loop: { prompt: 'watch', everyMs: MIN, startedAt: NOW - 10 * DAY, state: 'ended', endedWhy: 'count', endedAt: NOW - endedAgo, answers: 3 }, ...over })] }), b = boardCards(x); return [boardNeedCount(x), b.columns.attention.map(c => c.reason.kind), b.columns.done.map(c => c.source)]; };
  assert.deepEqual(board(HOUR, 10 * MIN), [1, ['chat-failed'], []]);
  assert.deepEqual(board(HOUR, 10 * MIN, { ackedAt: ago(30 * MIN) }), [1, ['chat-failed'], []]);
  assert.deepEqual(board(9 * DAY, 10 * MIN), [1, ['chat-failed'], []], 'the loop ended long ago');
  assert.deepEqual(board(10 * MIN, HOUR), [0, [], ['loop']], 'nothing was asked after the loop: its card stays');
});

test('chats show up only with something to do, from the last 7 days', () => {
  const b = boardCards(input({ sessions: [
    chat({ id: 'unread', lastReadAt: ago(2 * HOUR) }),
    chat({ id: 'seen', lastReadAt: ago(30 * MIN) }),
    chat({ id: 'open' }),
    chat({ id: 'old', updatedAt: ago(8 * DAY), lastReadAt: ago(9 * DAY) }),
    chat({ id: 'bad', messages: [msg('user', 'go'), msg('assistant', '', { error: 'The model stopped while starting.' })] }),
    chat({ id: 'typing', messages: [msg('user', 'hello')] }),
    chat({ id: 'stream', lastReadAt: ago(DAY), messages: [msg('user', 'go'), msg('assistant', 'part', { streaming: true })] }),
    chat({ id: 'arch', archived: true, lastReadAt: ago(DAY) }),
  ], activeSession: 'open' }));
  assert.deepEqual(ids(b.columns.done), ['unread']);
  assert.deepEqual(ids(b.columns.attention), ['bad']);
  assert.deepEqual([b.columns.attention[0].primary, b.columns.attention[0].menu], ['open-chat', ['continue', 'dismiss']]);
  assert.equal(b.columns.done[0].folder, 'billing-api');
});

test('dismissing a chat card hides it until something newer happens in that chat', () => {
  const bad = chat({ messages: [msg('user', 'go'), msg('assistant', '', { error: 'boom' })], updatedAt: ago(HOUR) });
  assert.equal(boardCards(input({ sessions: [{ ...bad, ackedAt: ago(30 * MIN) }] })).need, 0);
  assert.equal(boardCards(input({ sessions: [{ ...bad, ackedAt: ago(2 * HOUR) }] })).need, 1);
  const endedLoop = chat({ loop: { prompt: 'x', everyMs: MIN, startedAt: NOW - HOUR, state: 'ended', endedWhy: 'failures', endedAt: NOW - 20 * MIN, answers: 0 } });
  assert.equal(boardCards(input({ sessions: [{ ...endedLoop, ackedAt: ago(10 * MIN) }] })).need, 0);
});

test('every column is newest first', () => {
  const b = boardCards(input({ tasks: [task({ id: 'a', finishedAt: ago(3 * HOUR) }), task({ id: 'b', finishedAt: ago(HOUR) })] }));
  assert.deepEqual(ids(b.columns.done), ['b', 'a']);
});

test('small helpers: one plain line, a folder name', () => {
  assert.equal(plainLine('**Fixed.** Totals now round to the cent and the tests pass. More text.'), 'Fixed. Totals now round to the cent and the tests pass.');
  assert.equal(plainLine('# Report\n\n- first thing\n- second'), 'Report first thing second');
  assert.equal(folderName('C:\\work\\billing-api\\'), 'billing-api');
  assert.equal(folderName(''), undefined);
});

/* ---- what the host and the loop keep for the board ---- */

test('the host line for a card is the first plain sentence, without the list of steps or the note', () => {
  assert.equal(lastLine('Two things need your attention. Disk space is low.\n\n---\n\n**What it did**\n\n- Read the log\n\n> needed a yes'), 'Two things need your attention.');
  assert.equal(lastLine('**All 4** backup folders were found and read.\n\n> note'), 'All 4 backup folders were found and read.');
  assert.equal(lastLine(''), '');
  assert.ok(lastLine('x'.repeat(500)).length <= 160);
});

function service(run, seed = []) {
  let db = seed, t = Date.parse('2026-10-19T12:00:00Z');
  const svc = createTaskService({ read: () => db, write: r => { db = JSON.parse(JSON.stringify(r)); }, run, now: () => t });
  return { svc, advance: ms => { t += ms; }, db: () => db };
}
const draft = { title: 'T', prompt: 'p', frequency: 'daily', at: '08:00', weekday: 1, timeZone: 'UTC', mode: 'plan' };

test('a run records when it ended and its one plain line; a failure keeps only the newest problem', async () => {
  let n = 0;
  const { svc, advance } = service(async () => {
    n += 1;
    if (n === 1) return { text: 'All 4 folders read.\n\n> It wanted a yes.', attention: 'It wanted a yes.' };
    if (n === 2) throw new Error('first problem');
    if (n === 3) throw new Error('second problem');
    return { text: 'Fine now.' };
  });
  const id = svc.put(draft).id;
  await svc.execute(id);
  let t = svc.list()[0];
  assert.equal(t.status, 'done'); assert.equal(t.attention, 'It wanted a yes.'); assert.equal(t.lastLine, 'All 4 folders read.'); assert.ok(t.finishedAt);
  advance(MIN);
  await svc.execute(id);
  t = svc.list()[0];
  assert.equal(t.status, 'error'); assert.equal(t.error, 'first problem'); assert.equal(t.attention, null, 'a stale "needed a yes" does not survive a later run');
  advance(MIN);
  await svc.execute(id);
  assert.equal(svc.list()[0].error, 'second problem', 'only the newest problem is kept');
  await svc.execute(id);
  t = svc.list()[0];
  assert.equal(t.error, null); assert.equal(t.status, 'done');
});

test('Dismiss is a mark on the task (ackedAt) that a new run clears', async () => {
  const { svc } = service(async () => { throw new Error('boom'); });
  const id = svc.put(draft).id;
  await svc.execute(id);
  const mark = new Date().toISOString();
  svc.put({ ackedAt: mark }, id);
  assert.equal(svc.list()[0].ackedAt, mark);
  assert.equal(svc.list()[0].error, 'boom', 'dismissing keeps the result');
  await svc.execute(id);
  assert.equal(svc.list()[0].ackedAt, null);
  svc.put({ title: 'Renamed' }, id);
  assert.equal(svc.list()[0].ackedAt, null, 'an edit that does not mention it leaves it alone');
});

test('a loop leaves a record on its chat: running with the next time, then how it ended', async () => {
  const records = [];
  let clock = 1_000, timer = null;
  const sched = new LoopScheduler({
    send: async () => ({ answered: true, text: 'Build is still red: 2 tests fail.', failed: false }),
    note: () => {}, exists: () => true, ready: () => true, now: () => clock,
    setTimer: (fn, ms) => { timer = { fn, ms }; return timer; }, clearTimer: () => { timer = null; },
    track: (id, record) => records.push({ id, ...record }),
  });
  await sched.start('c1', { everyMs: 10 * MIN, prompt: 'check the build', maxRuns: 2 });
  assert.deepEqual(sched.ids(), ['c1']);
  const waiting = records.at(-1);
  assert.equal(waiting.state, 'running'); assert.equal(waiting.answers, 1); assert.equal(waiting.nextAt, 1_000 + 10 * MIN); assert.equal(waiting.lastText, 'Build is still red: 2 tests fail.'); assert.equal(waiting.maxRuns, 2);
  clock += 10 * MIN;
  await timer.fn();
  await new Promise(r => setImmediate(r));
  const ended = records.at(-1);
  assert.equal(ended.state, 'ended'); assert.equal(ended.endedWhy, 'count'); assert.equal(ended.answers, 2);
  assert.deepEqual(sched.ids(), []);

  await sched.start('c2', { everyMs: MIN, prompt: 'x' });
  assert.equal(sched.stop('c2'), true);
  assert.equal(records.at(-1).endedWhy, 'stopped');
});

test('"Continue in a new chat" on a chat starts from what was asked, what went wrong and the last answer', () => {
  const s = chat({ messages: [msg('user', 'Update the dependencies'), msg('assistant', 'Working on it.', { error: 'The model stopped while starting.' }), msg('assistant', 'note', { local: true })] });
  const text = chatHandoverMessage(s);
  assert.match(text, /Continuing from the chat “Fix rounding”/);
  assert.match(text, /Update the dependencies/);
  assert.match(text, /The model stopped while starting\./);
  assert.match(text, /Working on it\./);
  assert.doesNotMatch(text, /note/);
  assert.match(text, /Please help me take it from here\.$/);
  const loopText = chatHandoverMessage(chat({ loop: { prompt: 'watch the deploy', everyMs: MIN, startedAt: 0, state: 'ended', endedWhy: 'failures', endedAt: 1, answers: 0 } }));
  assert.match(loopText, /watch the deploy/);
  assert.match(loopText, /3 runs in a row did not work/);
});

test('createTaskService.remove deletes a saved task cleanly unless it is currently running', () => {
  const { svc, db } = service(async () => ({ text: 'ok' }));
  const created = svc.put(draft);
  assert.equal(svc.list().length, 1);
  assert.deepEqual(svc.remove(created.id), { removed: created.id });
  assert.equal(svc.list().length, 0);
  assert.equal(db().length, 0);
});

test('a goal that was not reached: the board says what the goal bar says, whatever the last reply was, until the person dismisses it', () => {
  const goals = [{ chatId: 'c1', at: NOW - HOUR, said: [{ text: 'log in: It needs a person: the key', key: '{0}: {1}', values: ['log in', 'It needs a person: the key'] }] }], good = chat({ updatedAt: ago(MIN) }), missed = chat({ messages: [msg('user', '/goal x'), msg('assistant', 'Goal 1 not reached: x', { goalEnd: 'missed' })] });
  const see = (session, more) => { const x = input({ sessions: [session], pending: [], ...more }), b = boardCards(x); assert.equal(boardNeedCount(x), b.need); return [b.columns.attention.map(c => [c.reason.kind, c.line]), b.columns.done.length]; };
  assert.deepEqual(see(good, { goals }), [[['goal-missed', 'log in: It needs a person: the key']], 0], 'a later goal was reached, or later words were answered'); assert.deepEqual(see(good, { goals: [] }), [[], 1]);
  assert.deepEqual(see({ ...good, ackedAt: ago(0) }, { goals }), [[], 0], 'dismissed'); assert.equal(see({ ...good, ackedAt: ago(2 * HOUR) }, { goals })[0].length, 1, 'dismissed before that goal'); assert.deepEqual(see(good, { goals: [{ ...goals[0], at: NOW - 8 * DAY }] }), [[], 1], 'too old');
  assert.equal(see(missed, { goals: null })[0].length, 1, 'the host has not said it yet: the reply counts'); assert.deepEqual(see(missed, { goals: [] })[0], [], 'the goals were removed: the reply decides nothing');
  assert.deepEqual(boardCards(input({ sessions: [missed], pending: [], goals: [] })).columns.done.map(c => c.chip), [{ text: 'Not reached', tone: 'plain' }], 'and it is no good end');
  assert.deepEqual(see(chat({ messages: [msg('user', 'go'), msg('assistant', '', { error: 'The model is gone' })] }), { goals }), [[['chat-failed', undefined]], 0], 'an answer that failed speaks first');
  assert.deepEqual(boardCards(input({ sessions: [good], goals, liveChats: ['c1'] })).columns.attention, [], 'while it works it is running');
});
