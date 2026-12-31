// The tools of a tool server come into a chat together: every change of the tool list makes a model server read the whole chat again.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { manyServerTools, openedTools, toolList } from '../server/agent/small-window.mjs';
import { discovery, projectRequest, search } from '../../desktop/strata-harness/efficiency.mjs';
import { syntheticProjection } from '../scripts/benchmark-projection.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const tool = (name, length = 100) => ({ name, description: 'd'.repeat(length), parameters: {} });
const server = (name, count, length) => Array.from({ length: count }, (_, i) => tool(`mcp__${name}__t${i}`, length));
const own = ['read', 'find_tools', 'workflow', 'subagent'].map(name => tool(name));
const used = name => ({ names: [name], used: true }), hits = (...names) => ({ names, used: false });
const servers = (all, opened, window = 65536, small = false) => toolList(all, all, { window, opened, small }).map(t => t.name).filter(n => n.startsWith('mcp__'));
const names = list => list.map(t => t.name);

test('the first use of a tool, or the first search that finds it, brings all tools of its server; what is there keeps its place', () => {
  const [a, b] = [server('a', 15), server('b', 15)], all = [...own, ...a, ...b];
  assert.deepEqual(servers(all, []), []);
  assert.deepEqual(servers(all, [used('mcp__a__t7')]), names(a));
  assert.deepEqual(servers(all, [hits('mcp__b__t3')]), names(b));
  const steps = [used('mcp__b__t7'), used('mcp__b__t2'), hits('mcp__a__t9', 'mcp__a__t1'), used('mcp__a__t4'), used('mcp__b__t0')], lists = steps.map((_, i) => servers(all, steps.slice(0, i + 1)));
  assert.deepEqual(lists, [names(b), names(b), [...names(b), ...names(a)], [...names(b), ...names(a)], [...names(b), ...names(a)]], 'one change for each server');
  assert.deepEqual(servers(all, [used('mcp__a__gone')]), [], 'a tool that is no longer there brings nothing');
  assert.match(toolList(all, all, { window: 65536, small: false }).find(t => t.name === 'find_tools').description, / Search to enable: mcp__a, mcp__b\.$/);
  assert.match(toolList(all, all, { window: 65536, small: false, opened: [used('mcp__a__t1')] }).find(t => t.name === 'find_tools').description, / Search to enable: mcp__b\.$/);
});

test('a server that takes more than 8 % of the window gives what was found, together; all servers stay below 20 %', () => {
  // 65,536 tokens are 262,144 characters: 20,971 for one server, 52,428 for all.
  const big = server('big', 30, 2000), found = names(big).slice(4, 12), all = [...own, ...big];
  assert.deepEqual(servers(all, [hits(...found)]), found);
  assert.deepEqual(servers(all, [hits(...found), used(found[5])]), found, 'the use of a found one changes nothing');
  const next = servers(all, [hits(...found), used(found[5]), hits(...names(big).slice(20, 28))]);
  assert.ok(next.includes(found[5]) && !next.includes(found[0]) && next.includes('mcp__big__t20') && next.length < 11, 'the new ones take the place of the oldest that nobody used: ' + next);
  const many = 'abcd'.split('').map(n => server(n, 15, 1200)), list = servers([...own, ...many.flat()], many.map(s => used(s[2].name)));
  assert.deepEqual(list, [...names(many[0]), ...names(many[1]), 'mcp__c__t2', 'mcp__d__t2'], 'two servers of 7 % come in whole, of the others only what is used');
  const huge = [...own, ...server('huge', 2, 90_000)];
  assert.deepEqual(servers(huge, [hits('mcp__huge__t1', 'mcp__huge__t0')]), ['mcp__huge__t1'], 'the best hit can be called, however long it is');
  assert.deepEqual(servers(huge, [hits('mcp__huge__t1'), used('workflow')], 65536, true), ['mcp__huge__t1'], 'and it stays when a tool of the app comes in');
});

test('no list is longer than the 128 tools that most providers take, also when a whole server is there and tools of the app come in', () => {
  const all = [...own, ...server('a', 127, 20)], sent = toolList(all, all, { window: 200_000, opened: [hits('mcp__a__t1', 'mcp__a__t2')] });
  assert.deepEqual(names(sent), ['read', 'find_tools', 'mcp__a__t1', 'mcp__a__t2']);
  const helpers = ['subagent', 'send_message', 'list_agents', 'interrupt_agent', 'list_subagent_models'], app = ['read', 'find_tools', 'get_goal', 'update_goal', 'workflow', 'job_list', ...helpers].map(name => tool(name)), paid = [...app, ...server('a', 126, 20)];
  const steps = [used('mcp__a__t0'), used('list_agents'), used('get_goal'), used('update_goal'), used('workflow'), hits('job_list')], lists = steps.map((_, i) => names(toolList(paid, paid, { window: 200_000, opened: steps.slice(0, i + 1) })));
  assert.deepEqual(lists.map(l => l.length), [128, 128, 128, 128, 128, 128]);
  for (const name of ['mcp__a__t0', ...helpers, 'get_goal', 'update_goal', 'workflow', 'job_list']) assert.ok(lists.at(-1).includes(name), name);
  assert.ok(!lists[1].includes('mcp__a__t1') && lists[1].includes('mcp__a__t6'), 'the oldest ones that nobody used make place');
  // More used tools than a request can hold: the oldest goes, or the chat could not go on.
  const every = names(paid).filter(n => n.startsWith('mcp__')).map(used), last = names(toolList(paid, paid, { window: 200_000, opened: [...every, used('list_agents')] }));
  assert.equal(last.length, 128); assert.ok(last.includes('list_agents') && last.includes('mcp__a__t125') && !last.includes('mcp__a__t0'));
});

test('a hit that is too long to come in takes no place from the tools that an earlier search found', () => {
  const customers = ['get', 'list', 'new', 'note'].map(n => tool('mcp__shop__customer_' + n, 900)), all = [...own, ...customers, tool('mcp__shop__invoice_get', 900), tool('mcp__shop__invoice_import', 14_000)];
  assert.deepEqual(servers(all, [hits(...names(customers)), hits('mcp__shop__invoice_get', 'mcp__shop__invoice_import')], 32768), [...names(customers), 'mcp__shop__invoice_get']);
});

test('a larger local window leaves out more than 12 tools of servers, and a few that are very long', () => {
  assert.equal(manyServerTools([...own, ...server('a', 12)], 65536), false); assert.equal(manyServerTools(server('a', 13), 65536), true);
  assert.equal(manyServerTools(server('a', 3, 9000), 65536), false, '27,000 bytes, 0.42 of the window are 27,525'); assert.equal(manyServerTools(server('a', 3, 9300), 65536), true);
  assert.equal(manyServerTools(own.map(t => ({ ...t, description: 'd'.repeat(30_000) })), 65536), false, 'the tools of the app do not count');
});

test('a search in everyday words names only what it is about, so it brings no other server', () => {
  const said = (name, text = '') => ({ name, description: `${name.split('__').at(-1).replaceAll('_', ' ')}. ${text}`, parameters: {} });
  const shop = ['job_output', 'job_kill', 'send_message'].map(n => said(n, 'Works in the background.')).concat(
    ['create_issue', 'list_issues', 'show_file', 'fork', 'getUser'].map(n => said('mcp__custom-github__' + n, 'How to work with the site.')),
    ['post_message', 'list_channels', 'pin'].map(n => said('mcp__custom-chat__' + n, 'For each user.')), ['query', 'list_tables', 'stop_all'].map(n => said('mcp__custom-db__' + n)));
  const of = query => search(query, shop, 8).map(t => t.name.replace('mcp__custom-', ''));
  assert.deepEqual(of('how to kill a job'), ['job_kill'], '"how" is no part of show_file, "to" none of custom');
  assert.deepEqual(of('list issues'), ['github__list_issues'], 'other lists have only a word that the best one has too');
  assert.deepEqual(of('search for an issue'), ['github__create_issue', 'github__list_issues'], '"for" is no part of fork');
  assert.deepEqual(of('post a message to a channel'), ['chat__post_message', 'chat__list_channels'], 'a weaker one stays for a word of its own');
  assert.deepEqual(of('db'), ['db__list_tables', 'db__query', 'db__stop_all']); assert.deepEqual(of('user'), ['github__getUser']); assert.deepEqual(of('issues'), ['github__create_issue', 'github__list_issues']);
  assert.deepEqual(of('custom'), [], 'the word that the app puts before each server says nothing');
  assert.equal(of('work site').length, 8, 'words of a description count when no name fits');
});

test('a tool that only its description fits is named beside tools with a word of the search in their names', () => {
  const said = (name, description) => ({ name, description, parameters: {} });
  const all = [said('send_message', 'Send a follow-up to an existing helper by agent_id.'), said('read', 'Read a file.'), said('prune_logs', 'Prune old logs.'), said('mcp__custom-letters__compose', 'Create a new email for one or more recipients.'),
    said('mcp__custom-notion__API-create-a-comment', 'Create comment.'), said('mcp__custom-cells__chart', 'Draw a diagram from cells.'), said('mcp__custom-cells__get_range', 'Read cells of a spreadsheet.'), said('mcp__custom-cells__append', 'Add to a spreadsheet.'),
    said('mcp__custom-github__run_workflow', 'Start a run.'), said('mcp__custom-pg__query', 'A read-only SQL query.'), ...'abcdefgh'.split('').map(n => said('mcp__custom-bank__card_' + n, 'Bank card.')), said('mcp__custom-todo__note_task', 'New note.')];
  const of = query => search(query, all, 8).map(t => t.name.replace('mcp__custom-', ''));
  assert.deepEqual(of('send email'), ['send_message', 'letters__compose']); assert.deepEqual(of('send mails'), ['send_message', 'letters__compose']);
  assert.deepEqual(of('draw a diagram'), ['cells__chart'], '"a" says nothing'); assert.deepEqual(of('run sql'), ['github__run_workflow', 'pg__query'], '"run" is no part of prune');
  assert.deepEqual(of('read a spreadsheet'), ['read', 'cells__get_range'], '"read" is no part of spreadsheet, or cells__append would be as good');
  assert.deepEqual(search('add', [said('get_address', 'The address of a customer.')], 8), [], 'three letters are a word only alone');
  assert.deepEqual(names(search('会议', [said('mcp__a__x', '安排会议和日程'), said('mcp__a__y', '日程')], 8)), ['mcp__a__x'], 'no gaps between words');
  assert.deepEqual(names(search('mail', [said('mcp__custom-gmail__compose', 'Write.')], 8)), ['mcp__custom-gmail__compose']);
  assert.deepEqual(names(search('light', [said('mcp__custom-home__HassLightSet', 'Sets a color.')], 8)), ['mcp__custom-home__HassLightSet'], 'capitals part the words of a name');
  assert.deepEqual(of('card for a task').slice(0, 2), ['bank__card_a', 'todo__note_task'], 'a word of its own goes before the repeats, so eight others do not push it out');
});

test('a server is found by the name that find_tools itself gives', () => {
  const all = ['mcp__custom-crm__customer_get', 'mcp__custom-crm__customer_list', 'mcp__custom-github__list_issues', 'list_mcp_resources'].map(n => tool(n));
  for (const query of ['mcp__custom-github', 'custom-github', 'enable mcp__custom-github', 'mcp__custom-github__issues']) assert.deepEqual(names(search(query, all, 8)), ['mcp__custom-github__list_issues'], query);
  assert.deepEqual(names(search('customers', all, 8)), names(all.slice(0, 2)));
});

test('find_tools says that only the best matches come in, and they do', async () => {
  const all = [...own, ...server('shop', 20)], found = discovery({ tools: { schemas: () => all, get: () => undefined } }, false);
  assert.match(found.description, /The best matches join your tool list on the next step\.$/);
  const { tools } = JSON.parse(await found.execute({ query: 'shop' }, { agent: {}, signal: new AbortController().signal }));
  assert.equal(tools.length, 8, 'eight of the twenty'); assert.ok(tools.every(n => servers(all, [hits(...tools)]).includes(n)));
});

test('a small server that is there from the start never makes place for what a search found', () => {
  const mini = server('mini', 3, 1000), all = [...own, ...mini, ...server('b', 9, 2500), ...server('c', 9, 2500), ...server('d', 9, 2500)], found = s => hits(...[0, 1, 2, 3].map(i => `mcp__${s}__t${i}`));
  const list = servers(all, [found('b'), found('c'), found('d')], 16384, true);
  assert.deepEqual(list.slice(0, 3), names(mini)); assert.ok(list.includes('mcp__d__t0') && !list.includes('mcp__b__t0'), 'the oldest found ones did: ' + list);
});

test('the tool table of the benchmark script holds for the short list', () => {
  const rows = syntheticProjection(projectRequest);
  assert.deepEqual(rows.map(r => r.window), [8192, 16384, 32768, 65536, 131072]); assert.ok(rows.every(r => r.available === 172 && r.inline < 60));
});

test('any order of searches and uses: used tools stay, the list only grows at its end, and the bounds hold', () => {
  let seed = 7; const random = n => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let round = 0; round < 60; round++) {
    const all = [...own, ...Array.from({ length: 2 + random(5) }, (_, i) => server('s' + i, 1 + random(25), 50 + random(3000))).flat()], mcp = names(all).filter(n => n.startsWith('mcp__')), window = [8192, 32768, 65536, 131072][random(4)];
    const size = list => list.reduce((n, name) => n + JSON.stringify(all.find(t => t.name === name)).length, 0) / 4, longest = Math.max(...mcp.map(n => size([n]))), steps = []; let before = [];
    for (let i = 0; i < 12; i++) {
      const from = random(mcp.length); steps.push(random(2) ? used(mcp[from]) : hits(...mcp.slice(from, from + 1 + random(8))));
      const now = servers(all, steps, window), done = new Set(steps.filter(s => s.used).flatMap(s => s.names)), idle = now.filter(n => !done.has(n));
      assert.ok([...done].every(n => now.includes(n)), 'what was used is there'); assert.ok(steps.at(-1).names.some(n => now.includes(n)), 'something that was found can be called');
      assert.equal(new Set(now).size, now.length); assert.ok(size(idle) <= window * 0.2 + longest);
      for (const s of new Set(idle.map(n => n.split('__')[1]))) assert.ok(size(idle.filter(n => n.split('__')[1] === s)) <= window * 0.08 + longest);
      assert.deepEqual(now.slice(0, before.filter(n => now.includes(n)).length), before.filter(n => now.includes(n)), 'the order stays');
      if (steps.at(-1).names.every(n => before.includes(n))) assert.deepEqual(now, before, 'nothing new was asked for: the list is the same');
      before = now;
    }
  }
});

test('a summary keeps the servers that were used and lets go what was only found; a restart changes nothing', () => {
  const all = [...own, ...server('a', 15), ...server('b', 15)], log = [], call = name => log.push({ type: 'tool/call', data: { name } }) - 1;
  const search = tools => { const at = call('find_tools'); log.push({ type: 'tool/result', sourceEventSeqs: [at], data: { message: { content: [{ type: 'text', text: JSON.stringify({ tools }) }] } } }); };
  const chat = { log }, now = () => servers(all, openedTools(chat)), again = () => servers(all, openedTools({ log: structuredClone(log) }));
  search(['mcp__a__t1']); call('mcp__b__t2'); assert.equal(now().length, 30); assert.deepEqual(again(), now());
  log.push({ type: 'user/message', data: { source: { kind: 'compact-checkpoint' } } });
  assert.deepEqual(now(), names(server('b', 15))); assert.deepEqual(again(), now());
  call('mcp__a__t3'); assert.deepEqual(now(), [...names(server('b', 15)), ...names(server('a', 15))]); assert.deepEqual(again(), now());
});

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
test('the real Harness at 64K: two servers change the tool list twice, also over a restart of the app', { skip, timeout: 150_000 }, async t => {
  const worker = await startScriptedWorker({ chunkDelayMs: 1 }), dir = mkdtempSync(join(tmpdir(), 'together-')), ws = join(dir, 'ws'), dataDir = join(dir, 'profile'); mkdirSync(ws); mkdirSync(dataDir);
  let saved = {}; const settings = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir });
  for (const [name, length] of [['Alpha', 200], ['Beta', 2000]]) settings.addCustom({ name, about: name, kind: 'server', address: process.execPath, args: [join(import.meta.dirname, 'helpers/mini-mcp.mjs'), '14', String(length)], timeoutSec: 20 });
  const start = () => createAgentBridge({ dataDir, connections: () => [], tools: () => settings.profileView(), localInstances: () => [{ id: 'm', label: 'M', modelId: 'scripted-model', context: 65536, baseUrl: worker.url }], env: process.env, startTimeoutMs: 90_000 });
  let bridge = start(); t.after(async () => { await bridge.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const send = async message => { const frames = []; await bridge.runTurn({ chatId: 'c', message, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) }); assert.equal(frames.at(-1).type, 'done', JSON.stringify(frames.at(-1))); return worker.requests.at(-1); };
  const call = async (name, args = { text: 'word' }) => { const r = await send(`SCRIPT:call ${name} ${JSON.stringify(args)}`); return JSON.parse(r.raw).messages.findLast(m => m.role === 'tool'); };
  const mcp = r => r.toolNames.filter(n => /^mcp__custom-/.test(n));
  assert.deepEqual(mcp(await send('SCRIPT:echo hi')), []);
  assert.match(JSON.stringify(await call('mcp__custom-alpha__tool_3')), /WORD/);
  assert.equal(mcp(worker.requests.at(-1)).length, 15, 'the whole server');
  await call('mcp__custom-alpha__tool_9'); await call('mcp__custom-alpha__shout');
  await bridge.close(); bridge = start();
  await call('mcp__custom-alpha__tool_5');
  const found = JSON.parse([(await call('find_tools', { query: 'beta' })).content].flat().map(p => p.text ?? p).join('')).tools;
  assert.equal(found.length, 8); assert.deepEqual(mcp(worker.requests.at(-1)).slice(15), found, 'a big server: what the search found, together');
  assert.match(JSON.stringify(await call(found[4])), /WORD/); await call(found[7]);
  const lists = worker.requests.filter(r => r.toolNames.length > 5).map(r => JSON.stringify(JSON.parse(r.raw).tools));
  assert.equal(lists.filter((l, i) => i && l !== lists[i - 1]).length, 2, 'the model server reads the chat anew once for each server');
});
