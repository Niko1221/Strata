// A chat in a window of 32K: what a summary leaves behind, what it costs, and which tools travel with every request.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { estimateMessage, estimateTools, keptThinking, shortenThinking, withSummaryLanguage } from '../server/agent/context-budget.mjs';
import { apply } from '../server/agent/plugins/strata-context.mjs';
import { apply as layer } from '../../desktop/strata-harness/efficiency.mjs';
import { buildProfile, compactionThreshold, compactionView, defaultHeadroom, headroomFraction, localOutputBudget } from '../server/agent/profile.mjs';
import { alwaysSummarize, guardPressureCompaction, guardPruner } from '../server/agent/plugins/strata-compaction.mjs';
import { openedTools, toolList } from '../server/agent/small-window.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

const thought = (id, text, thinkingSignature = 'reasoning_content') => ({ id, role: 'assistant', content: [{ type: 'reasoning', text }, { type: 'text', text: 'ok' }],
  source: { kind: 'model', replayState: { blocks: [{ type: 'thinking', thinkingSignature }, { type: 'text' }] } } });
const session = (...events) => ({ surface: { nodes: events.map(e => e.seq) }, eventAt: seq => events.find(e => e.seq === seq) });
const said = (seq, message) => ({ seq, type: 'assistant/message', data: { message } });

test('only answers from before the summary lose thinking, the newest of them keeps more, and signed thinking stays whole', () => {
  const long = 'T'.repeat(5000), checkpoint = { seq: 9, type: 'user/message', data: { source: { kind: 'compact-checkpoint' } } };
  const kept = keptThinking(session(checkpoint, said(5, thought('a', long)), said(7, thought('b', long)), said(12, thought('new', long))));
  assert.deepEqual([...kept], [['a', 300], ['b', 2000]]);
  assert.equal(keptThinking(session(said(5, thought('a', long)))).size, 0, 'no summary, nothing is touched');
  const short = shortenThinking(thought('a', long), 300);
  assert.equal(short.content[0].text, 'T'.repeat(300) + ' …');
  assert.equal(short.content[1].text, 'ok');
  assert.equal(shortenThinking(short, 300), short, 'a second time changes nothing');
  assert.equal(shortenThinking(thought('a', 'x'.repeat(299) + '\u{1F600}' + long), 300).content[0].text, 'x'.repeat(299) + ' …', 'no half letter');
  for (const signature of ['EqQBCkYIBxgCKkDsigned', '{"id":"rs_1","encrypted_content":"x"}', undefined]) {
    const signed = thought('a', long, signature); if (!signature) delete signed.source.replayState.blocks[0].thinkingSignature;
    assert.equal(shortenThinking(signed, 300), signed);
  }
});

test('the count of the chat knows that only the beginning of kept thinking travels', () => {
  const checkpoint = { seq: 9, type: 'user/message', data: { source: { kind: 'compact-checkpoint' }, message: { role: 'user', content: [{ type: 'text', text: 'summary' }] } } };
  const chat = session(checkpoint, said(5, thought('a', 'T'.repeat(8000))), said(7, thought('b', 'T'.repeat(8000)))), price = seq => estimateMessage(chat.eventAt(seq).data.message);
  const nodes = [9, 5, 7].map(seq => ({ seq, tokens: price(seq), heuristicTokens: price(seq) })), whole = nodes.reduce((n, x) => n + x.tokens, 0);
  const tokenMeter = { measure: () => ({ nodes, surfaceTokens: whole, totalTokens: whole }) };
  apply({ llm: { stream() {} }, tokenMeter, inject() {}, on() {} });
  const now = tokenMeter.measure(chat, {});
  assert.ok(whole > 4000 && now.totalTokens < 800, `${whole} tokens before, ${now.totalTokens} now`);
  assert.ok(now.nodes[1].tokens < 120 && now.nodes[2].tokens < 600 && now.nodes[0].tokens === nodes[0].tokens);
  // The server counted the last answer, from before the summary, when all thinking still travelled: what was cut since then goes off that count too.
  const counted = { measure: () => ({ nodes, surfaceTokens: whole, totalTokens: whole + 5000, baseline: { kind: 'usage' } }) };
  apply({ llm: { stream() {} }, tokenMeter: counted, inject() {}, on() {} });
  assert.equal(counted.measure(chat, {}).totalTokens, now.totalTokens + 5000);
});

test('a total that the server counted before the summary held all the thinking; one that it counted after it never did', () => {
  const checkpoint = { seq: 9, type: 'user/message', data: { source: { kind: 'compact-checkpoint' }, message: { role: 'user', content: [{ type: 'text', text: 'summary' }] } } };
  const total = (...later) => {
    const events = [checkpoint, said(5, thought('a', 'T'.repeat(8000))), said(7, thought('b', 'T'.repeat(8000))), ...later], chat = session(...events);
    const nodes = events.map(e => ({ seq: e.seq, tokens: estimateMessage(e.data.message), heuristicTokens: 1 })), whole = nodes.reduce((n, x) => n + x.tokens, 0);
    const tokenMeter = { measure: () => ({ nodes, surfaceTokens: whole, totalTokens: whole, baseline: { kind: 'usage' } }) }; apply({ llm: { stream() {} }, tokenMeter, inject() {}, on() {} });
    return [whole, tokenMeter.measure(chat, {}).totalTokens];
  };
  const [whole, now] = total(); assert.ok(whole > 4000 && now < 800, `${whole} before, ${now} now`);
  const [counted, after] = total(said(12, thought('new', 'ok'))); assert.equal(after, counted, 'the server read the short ones already');
});

test('a tool that the view of the chat holds back costs nothing', () => {
  const tools = ['read', 'web_fetch'].map(name => ({ name, description: name + ' help '.repeat(200), parameters: { type: 'object', properties: {} } })), header = { tools, config: {} };
  const tokenMeter = { measure: () => ({ nodes: [], surfaceTokens: 100, totalTokens: 100 + estimateTools(header) }) };
  apply({ llm: { stream() {}, [Symbol.for('strata.requestView')]: options => ({ ...options, tools: options.tools.slice(0, 1) }) }, tokenMeter, inject() {}, on() {} });
  assert.equal(tokenMeter.measure({ id: 'held', ...session() }, header).totalTokens, 100 + estimateTools({ tools: tools.slice(0, 1) }));
});

test('a tool held back costs nothing either once an answer was measured by the server', () => {
  const tools = ['read', 'web_fetch'].map(name => ({ name, description: name + ' help '.repeat(200), parameters: { type: 'object', properties: {} } })), header = { tools, config: {} }, on = {};
  const answer = said(2, thought('a', 'ok')), chat = { id: 'measured', requestHeader: () => header, ...session(said(1, thought('q', 'ok')), answer) };
  const tokenMeter = { measure: () => ({ nodes: [{ seq: 1, tokens: 100, heuristicTokens: 100 }], surfaceTokens: 100, totalTokens: 100 + estimateTools(header) }) };
  apply({ llm: { stream() {}, [Symbol.for('strata.requestView')]: options => ({ ...options, tools: options.tools.slice(0, 1) }) }, tokenMeter, inject() {}, on: (name, f) => { on[name] = f; } });
  const real = 2 * (100 + estimateTools({ tools: tools.slice(0, 1) }));   // the server counts twice what the Harness prices
  on['session/event'](chat, { ...answer, data: { ...answer.data, usage: { inputTokens: real } } });
  assert.equal(tokenMeter.measure(chat, header).totalTokens, real, 'the same conversation costs what the server said, and nothing for the tool');
});

test('the summary is asked for a length that fits the window, without copies of files or requests, under the same headings', () => {
  const template = "## Primary Request and Intent\n- [the user's original and evolving goals; quote verbatim where the exact wording matters]\n## Files and Code\n- [exact path: why it matters, key changes or snippets]\n## Next Step\n- [the single next action, directly in line with the most recent request, or \"(none)\"]";
  const asked = window => withSummaryLanguage([{ role: 'user', content: template }], window)[0].content;
  assert.match(asked(32768), /At most four bullets under each heading.*Never copy lines of a file/);
  assert.match(asked(65536), /Write at most 1200 words.*Never copy more than three lines of a file/);
  assert.match(asked(131072), /Write at most 1500 words/);
  assert.match(asked(32768), /the first thing that is not done yet, with place and content.*never as "to be identified"/);
  assert.doesNotMatch(asked(32768), /Omit private reasoning/, 'findings that stand only in the thinking belong into the summary');
  for (const window of [32768, 65536]) assert.match(asked(window), /of a long request only its beginning and its end\. Rules and numbers from the middle of a long request, or from another one, are lost unless you write them down here: list each of them, briefly[.;]/), assert.match(asked(window), /the newest three and the answers on question cards/);
  assert.match(asked(32768), /the limit of four bullets does not hold for them\. Keep/); assert.doesNotMatch(asked(65536), /four bullets/);
  assert.doesNotMatch(asked(32768), /quote verbatim|key changes or snippets/);
  assert.deepEqual(asked(32768).match(/^## .*/gm), template.match(/^## .*/gm));
  assert.match(asked(65536), /"to be identified"\]\n\nWrite in the language/, 'the rule does not run into the last line of the form');
  assert.doesNotMatch(asked(65536), /Goal & Constraints|Dead Ends/, 'no headings that the form does not have');
});

test('when a chat gets long no result loses its middle, whatever tool gave it: the summary reads them whole; only after a request that was refused for its size are they cut, a loaded skill when it is longer than its room', async () => {
  const long = 'x'.repeat(9000), skill = n => `<skill_content name="a">\n${'r'.repeat(n)}`;
  const texts = [`<path>/a.py</path>\n<type>file</type>\n${long}`, JSON.stringify([{ range: 1, text: long }]), '# minutes shown by cat\n' + long, 'a web page ' + long, skill(9000), skill(21_000), 'short'];
  for (const [trigger, limit, wanted] of [['pressure', 20_071, 'in in in in in in in'], ['pressure', 86_016, 'in in in in in in in'], ['pressure', undefined, 'in in in in in in in'], ['context-overflow', 20_071, 'cut cut cut cut in cut in'], ['context-overflow', 86_016, 'cut cut cut cut in in in']]) {
    const log = texts.flatMap(text => [{ type: 'assistant/message', data: { message: {} } }, { type: 'tool/result', data: { message: { content: [{ type: 'text', text }] } } }]).map((e, seq) => ({ ...e, seq }));
    const session = { surface: { nodes: log.map(e => e.seq) }, eventAt: seq => log[seq], deriveEventMessage: e => e.data.message, requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) }, seen = new Map();
    const pruner = { pruneContent: ([b]) => (b.text.length > 8192 ? [] : null), pruneSession(s) { for (const seq of s.surface.nodes) { const e = s.eventAt(seq); if (e.type === 'tool/result') seen.set(seq, this.pruneContent(s.deriveEventMessage(e).content)); } return {}; } };
    guardPruner(pruner, { p: { m: limit } }); let gave; const engine = { compactIfNeeded: async agent => { gave = pruner.pruneSession(agent.session); }, compactRegion: async () => null }; guardPressureCompaction(engine, {}, () => {}, null);
    await engine.compactIfNeeded({ session }, trigger); assert.equal(log.filter(e => e.type === 'tool/result').map(e => (seen.get(e.seq) ? 'cut' : 'in')).join(' '), wanted, `${trigger} at ${limit}`);
    assert.ok(gave, 'the Harness gets an answer in both cases');
  }
});

test('a result that is cut after a refused request says how much is missing and where it came from, and names no command to be run again blindly', async () => {
  const rows = Array.from({ length: 300 }, (_, i) => `row ${i} of the minutes in plain words`), whole = rows.join('\n'), cut = rows.slice(0, 50).join('\n') + '\n\n[... tool result middle pruned ...]\n\n' + rows.slice(-20).join('\n');
  const calls = [['read', { file_path: 'C:/m/03.txt' }], ['bash', { command: 'cat 03.txt' }], ['web_fetch', { url: 'https://example.org/a' }], ['mcp__shop__orders', { day: 3 }], ['bash', { command: 'x'.repeat(900) }]];
  const log = calls.flatMap(([name, args], i) => [{ type: 'tool/call', data: { name, arguments: JSON.stringify(args) } }, { type: 'tool/result', sourceEventSeqs: [i * 2], data: { message: { content: [{ type: 'text', text: whole }] } } }]).map((e, seq) => ({ ...e, seq }));
  const session = { surface: { nodes: log.map(e => e.seq) }, eventAt: seq => log[seq], deriveEventMessage: e => e.data.message }, said = [];
  const pruner = { pruneContent: () => [{ type: 'text', text: cut }], pruneSession(s) { for (const seq of s.surface.nodes) { const e = s.eventAt(seq); if (e.type === 'tool/result') said.push(this.pruneContent(s.deriveEventMessage(e).content)[0].text); } } };
  guardPruner(pruner); pruner.pruneSession(session); const marks = said.map(text => /\n\n(\[The middle[^\n]*\])\n\n/.exec(text)?.[1]);
  assert.equal(marks[0], '[The middle of this result was taken out to save room: 230 lines. Read them again before you use them: C:/m/03.txt]');
  assert.match(marks[1], /230 lines\. Get them again before you use them, with this command only if it changes nothing: cat 03\.txt\]$/); assert.match(marks[2], /them: https:\/\/example\.org\/a\]$/); assert.match(marks[3], /them: mcp__shop__orders \{"day":3\}\]$/); assert.ok(marks[4].length < 500 && marks[4].endsWith('…]'));
  assert.ok(said.every(text => text.startsWith(rows[0]) && text.endsWith(rows.at(-1)) && !text.includes('pruned')));
});

test('a result that the model sees as a short preview is not cut after a refused request: that would make it longer, and its lines could not be read again', () => {
  const rows = Array.from({ length: 400 }, (_, i) => (i === 200 ? 'not ok 200 - order 77 was lost' : `ok ${i} - this order is kept`)).join('\n'), log = [];
  for (const [id, text] of [['a', rows], ['b', 'plain words '.repeat(900)]]) log.push({ seq: log.length, type: 'tool/call', data: { name: 'bash', callId: id, arguments: '{"command":"node --test"}' } }, { seq: log.length + 1, type: 'tool/result', sourceEventSeqs: [log.length], data: { message: { id, role: 'tool', toolCallId: id, content: [{ type: 'text', text }] } } });
  const session = { id: 's', log, surface: { nodes: log.map(e => e.seq) }, eventAt: seq => log[seq], deriveEventMessage: e => e.data.message, requestHeader: () => ({ tools: [{ name: 'result_range' }] }) }, asked = [];
  const pruner = { pruneContent: () => null, pruneSession(s) { asked.push(...s.surface.nodes); } }; guardPruner(pruner); pruner.pruneSession(session);
  assert.deepEqual(asked, [0, 2, 3]);
});

test('a window up to 48K keeps less room free for the reply; the settings page says the same number', () => {
  const at = w => compactionThreshold(w, localOutputBudget(w), {});
  assert.deepEqual([32_768, 49_152, 65_536, 131_072].map(at), [23_593, 35_390, 40_142, 86_016], 'at 32K it was 20,071; 64K and 128K are as before');
  const shown = model => compactionView({}, model).defaults.headroomFraction;
  assert.deepEqual([shown({ context: 32_768 }), shown({ context: 65_536 }), shown(null)], [0.04, 0.125, null], 'without a loaded model nobody knows which one is in force');
  assert.equal(compactionView({}, { context: 32_768 }).effective.headroomFraction, 0.04);
  assert.equal(headroomFraction({}, 32_768), defaultHeadroom(32_768)); assert.equal(headroomFraction({ STRATA_COMPACTION_HEADROOM_FRACTION: '0.2' }, 32_768), 0.2, 'a choice counts more');
  const { patch } = buildProfile({ local: [{ id: 'a', modelId: 'm', baseUrl: 'http://127.0.0.1:1/v1', context: 32_768 }], connections: [], proxyBase: 'http://127.0.0.1:2' });
  assert.deepEqual([...patch.matchAll(/"x-strata-[a-z]+": "(\d+)"/g)].map(m => m[1]), ['2048', '8192', '32768'], 'thinking is cut only where the person chose it');
});

test('one word or the empty form is no summary: it is asked for again, then excerpts take its place', async () => {
  const run = async answers => {
    const engine = { summarize: async () => ({ summary: [{ type: 'text', text: answers.shift() }] }) };
    alwaysSummarize(engine, () => {});
    const text = (role, text) => ({ role, source: { kind: role === 'user' ? 'user' : 'model' }, content: [{ type: 'text', text }] });
    Object.assign(engine, { compactRegion() {}, compactIfNeeded(agent) { return this.summarize({ messages: [text('user', 'RULE never touch config.json.'), text('assistant', 'row of work ok\n'.repeat(300))], tools: [] }, agent); } });
    guardPressureCompaction(engine, { measure() {} }, () => {});
    return (await engine.compactIfNeeded({ session: { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } }, 'pressure')).summary[0].text;
  };
  const good = '## Primary Request and Intent\n- Build the stock program; config.json is never changed.';
  assert.equal(await run(['Checkpoint', good]), good);
  assert.match(await run(['Checkpoint', 'Checkpoint']), /RULE never touch config\.json/);
  const form = ['Primary Request and Intent', 'Files and Code', 'Next Step'].map(h => `## ${h}\n- [the first thing that is not done yet, with place and content, or "(none)"]`).join('\n\n');
  assert.equal(await run([form, good]), good);
  assert.match(await run([form, form]), /RULE never touch config\.json/);
  assert.equal(await run([form + '\n- Go on.', good]), good, 'one row was filled, the others were copied');
  const heads = ['Primary Request and Intent', 'Key Technical Concepts', 'Files and Code', 'Errors and Fixes', 'Pending Jobs', 'Current Work', 'Next Step', 'Critical Context'], filled = (...rows) => heads.map((h, i) => `## ${h}\n${rows[i] ?? '- (none)'}`).join('\n\n');
  for (const nothing of [filled(), filled('(none)', '- None.', '* (None)'), heads.map(h => '## ' + h).join('\n\n'), heads.map((h, i) => '## ' + h + (i ? '' : '\n- (none)')).join('\n\n')]) { assert.equal(await run([nothing, good]), good); assert.match(await run([nothing, nothing]), /RULE never touch config\.json/); }
  for (const word of ['- (none yet)', '- (keine)', '- Keine.', '- N/A', '- 无', '- nothing', '**(none)**', '- (none) (none)', '- nothing in this span']) { const nothing = heads.map(h => `## ${h}\n${word}`).join('\n\n'); assert.equal(await run([nothing, good]), good, word); assert.match(await run([nothing, nothing]), /RULE never touch config\.json/, word); }
  assert.equal(await run([filled('- (keine)', '- (keine)'), good]), good, 'nothing said in two languages');
  assert.equal(await run([filled('- Build it.')]), filled('- Build it.'), 'one filled row is a summary of a short chat');
  const german = heads.map((h, i) => `## ${h}\n${i === 2 ? '- lager.py' : '- (keine)'}`).join('\n\n'); assert.equal(await run([german]), german, 'also in another language');
  const same = heads.map(h => `## ${h}\n- Repair abgang in bestand.py: refuse a count below 1.`).join('\n\n'); assert.equal(await run([same]), same, 'a whole sentence says something, also under every heading');
  const brackets = `${good}\n- [cart.js:45, remove()] takes a count below 1\n\n## Next Step\n- [(none)]`;
  assert.equal(await run([brackets]), brackets, 'brackets in a filled one are no form');
});

test('the short list keeps small tool servers of the person, names what it leaves out, and a tool that was searched for or used comes in and stays', () => {
  const tool = (name, size = 100) => ({ name, description: 'd'.repeat(size), parameters: {} });
  const all = [tool('read'), tool('subagent'), tool('find_tools'), tool('workflow'), tool('mcp__shop__orders'), tool('mcp__huge__a', 6000), tool('mcp__strata-memory__memory_recall'), tool('bash'), tool('send_message')];
  const names = (opened = [], helper = false) => toolList(all, all, { window: 32768, opened: opened.map(name => ({ names: [name], used: true })), helper }).map(t => t.name);
  assert.deepEqual(names(), ['read', 'find_tools', 'bash', 'mcp__shop__orders']);
  const words = toolList(all, all, { window: 32768 }).find(t => t.name === 'find_tools').description;
  for (const name of ['subagent', 'workflow', 'huge (a)', 'strata-memory (memory_recall)']) assert.ok(words.includes(name), name);
  assert.deepEqual(names(['workflow', 'subagent']), ['read', 'find_tools', 'bash', 'mcp__shop__orders', 'workflow', 'subagent', 'send_message']);
  const forked = [...all, tool('subagent_fork')]; assert.ok(toolList(forked, forked, { window: 32768, opened: [{ names: ['subagent_fork'], used: true }] }).some(t => t.name === 'send_message'), 'the copy of a chat is a helper too');
  assert.ok(names([], true).includes('send_message'), 'a helper can answer the one that started it');
  const two = [tool('read'), tool('find_tools'), tool('mcp__one__a', 3000), tool('mcp__two__b', 3000)]; assert.deepEqual(toolList(two, two, { window: 32768 }).map(t => t.name), ['read', 'find_tools', 'mcp__one__a'], 'together they are too long');
  const plain = [tool('read'), tool('workflow')];
  assert.equal(toolList(plain, plain), plain, 'without find_tools nothing could be brought back, so nothing is left out');
  const log = [{ type: 'tool/call', data: { name: 'find_tools' } }, { type: 'tool/result', sourceEventSeqs: [0], data: { message: { content: [{ type: 'text', text: '{"tools":["workflow"]}' }] } } }], chat = { log };
  assert.deepEqual(openedTools(chat), [{ names: ['find_tools'], used: true }, { names: ['workflow'], used: false }]);
  log.push({ type: 'tool/call', data: { name: 'job_list' } });
  assert.deepEqual(openedTools(chat).map(s => s.names[0]), ['find_tools', 'workflow', 'job_list']);
});

/** What the plugin sends for a request of this session, with the real view of the Strata layer. */
async function sentWith(window, session, messages, tools) {
  const adapter = { modelOf: () => ({ contextWindow: window, maxTokens: 4096 }), streamWithSnapshot: options => options };
  const llm = { adapters: new Map([['strata-local', { adapter }]]), prepareCall: async () => {}, stream() {} };
  layer({ tools: { register() {} }, llm, agents: { get: () => null }, on() {} }, { routes: [{ route: 'strata-local', slots: 1, window }] });
  apply({ llm, inject() {}, on() {}, get: () => ({ get: () => ({ session }) }) }); await llm.prepareCall({ provider: 'strata-local' });
  return adapter.streamWithSnapshot({ provider: 'strata-local', model: 'm', sessionId: 's', messages, tools }).tools;
}
const called = (name, i = 0) => ({ type: 'tool/call', data: { name, callId: 'c' + i } }), asks = text => ({ role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text }] });
test('a summary takes no connector tool away in a large window, and the words of a tool do not change with its use in a small one', async () => {
  const tool = name => ({ name, description: name + ' long words '.repeat(40), parameters: { type: 'object', properties: {} } });
  const many = ['read', 'find_tools', ...Array.from({ length: 20 }, (_, i) => 'mcp__shop__tool_' + i)].map(tool), names = tools => tools.map(t => t.name).filter(n => n.startsWith('mcp__'));
  const log = [], session = { header: {}, log, surface: { nodes: [] }, eventAt: seq => log[seq] };
  assert.deepEqual(names(await sentWith(65536, session, [asks('go')], many)), []);
  log.push(called('mcp__shop__tool_3'));
  assert.deepEqual(names(await sentWith(65536, session, [asks('behind the summary')], many)), names(many), 'the whole server of the used tool');
  const small = ['read', 'read_image', 'find_tools', 'job_kill'].map(tool), fresh = { header: {}, log: [], surface: { nodes: [] } }, used = { role: 'assistant', source: { kind: 'model' }, content: [{ type: 'tool-call', id: 'i', name: 'read_image', arguments: '{}' }] };
  assert.deepEqual(await sentWith(16384, fresh, [asks('look'), used, { role: 'tool', toolCallId: 'i', content: [{ type: 'text', text: 'ok' }] }], small), await sentWith(16384, fresh, [asks('look')], small));
});
test('in a goal the list names its two tools as there from the start, so reporting the goal changes nothing', async () => {
  const tools = ['read', 'find_tools', 'get_goal', 'update_goal', 'workflow'].map(name => ({ name, description: name, parameters: { type: 'object', properties: {} } }));
  const round = { ...asks('<goal_round>\nGo on.\n</goal_round>'), source: { kind: 'goal', goalId: 'g', revision: 1 } }, log = [], session = { header: {}, log, surface: { nodes: [] } };
  const before = await sentWith(32768, session, [round], tools);
  assert.deepEqual(before.map(t => t.name), ['read', 'find_tools', 'get_goal', 'update_goal']);
  assert.doesNotMatch(before[1].description, /_goal/); assert.match(before[1].description, /workflow/);
  log.push(called('update_goal'));
  assert.deepEqual(await sentWith(32768, session, [round], tools), before);
});

test('more than 128 tools, which most providers refuse: a larger window gets the short list too', async () => {
  const tools = count => ['read', 'find_tools', 'workflow', ...Array.from({ length: count - 3 }, (_, i) => `mcp__shop__tool_${i}`)].map(name => ({ name, description: 'd'.repeat(200), parameters: {} }));
  const adapter = { modelOf: () => ({ contextWindow: 200_000, maxTokens: 8192 }), streamWithSnapshot: options => options }, llm = { adapters: new Map([['p', { adapter }]]), prepareCall: async () => ({ stream: options => adapter.streamWithSnapshot(options) }) };
  apply({ llm, inject() {} }); const { stream } = await llm.prepareCall({ provider: 'p' }), sent = count => stream({ provider: 'p', model: 'm', messages: [], tools: tools(count) }).tools;
  assert.equal(sent(128).length, 128); assert.deepEqual(sent(129).map(t => t.name), ['read', 'find_tools']); assert.match(sent(129)[1].description, /search by name before use: workflow, shop \(tool_0, .* and 120 more\)/);
});

/** What a server gets when a summary is asked for through the plugin, and what the Harness reads. play(row) -> the chunks of its answer, or nothing for a good summary. */
function server({ window = 131_072, ownServers = ['own'], play = () => null, session: chat } = {}) {
  const sent = [], good = [{ type: 'text-delta', index: 0, text: 'A summary.' }, { type: 'finish', reason: { kind: 'stop' } }];
  const adapter = { modelOf: () => ({ contextWindow: window, maxTokens: 32_768, compat: { requiresReasoningContentOnAssistantMessages: true } }),
    async *streamWithSnapshot(options) { const { compat } = this.modelOf(), row = { off: compat.chatTemplateKwargs?.enable_thinking === false, most: options.maxTokens, compat, model: options.model }; sent.push(row); yield* play(row, sent.length) ?? good; } };
  const llm = { adapters: new Map([['own', { adapter }]]), prepareCall: async () => {}, resolveModelInfo: async () => ({ context: { contextWindow: window } }), stream: options => adapter.streamWithSnapshot(options) };
  apply({ llm, inject() {}, on() {}, get: () => ({ get: () => ({ session: chat }) }) }, { ownServers });
  return { ask: async (messages = [asks('Read it.')], model = 'm') => { const chunks = []; for await (const c of llm.stream({ provider: 'own', model, sessionId: 's', purpose: 'compaction', maxTokens: 12_288, messages: [...messages, asks('summarize')] })) chunks.push(c); return [sent.splice(0), chunks.at(-1).reason.kind]; } };
}
const ended = (kind, message) => ({ type: 'finish', reason: { kind, ...(message ? { failure: { code: 'SERVER', message } } : {}) } }), THOUGHT = { type: 'reasoning-delta', index: 0, text: 'hm' };
const rowsOf = ([rows]) => rows.map(r => [r.off, r.most]);
test('a summary may take what the prompt leaves free, a model that thinks on it keeps the larger share, and kept thinking is not priced', async () => {
  assert.deepEqual(rowsOf(await server({ window: 32_768 }).ask()), [[true, 8192]]);
  const [[[, most]]] = [rowsOf(await server({ window: 32_768 }).ask([asks('x'.repeat(100_000))]))]; assert.ok(most > 6000 && most < 7000, `${most} tokens beside a long prompt`);
  assert.deepEqual(rowsOf(await server({ ownServers: [] }).ask()), [[false, 12_288]], 'nobody can switch its thinking off');
  const answers = [3, 4, 5, 6].map(i => thought('t' + i, 'T'.repeat(40_000))), chat = { header: {}, log: [], ...session({ seq: 9, type: 'user/message', data: { source: { kind: 'compact-checkpoint' } } }, ...answers.map((m, i) => said(3 + i, m))) };
  assert.equal((await server({ window: 32_768, session: chat }).ask([asks('Read it.'), ...answers]))[0].length, 1, 'it fits as it travels, so it is not asked for in pieces');
});
test('an own server that takes the switch and thinks all the same gets the larger share at once, and from the start the next time', async () => {
  const own = server({ play: ({ most }) => (most < 9000 ? [THOUGHT, ended('max-tokens')] : [THOUGHT, ended('stop')]) }), first = await own.ask();
  assert.deepEqual(rowsOf(first), [[true, 8192], [true, 12_288]]); assert.equal(first[1], 'stop');
  assert.deepEqual(rowsOf(await own.ask()), [[true, 12_288]]);
  for (const first of [[], [{ type: 'reasoning-delta', index: 0, text: '\n' }]]) assert.deepEqual(rowsOf(await server({ play: () => [...first, ended('max-tokens')] }).ask()), [[true, 8192]], 'cut without a thought: more room was not what it lacked');
  const beside = async chars => rowsOf(await server({ window: 32_768, play: () => [THOUGHT, ended('max-tokens')] }).ask([asks('x'.repeat(chars))])).map(([, most]) => most);
  const [one, two] = await beside(85_000); assert.ok(one === 8192 && two > 8192 && two < 12_000, `${one}, then ${two}: no more than the prompt leaves free`); assert.equal((await beside(100_000)).length, 1, 'nothing more is free');
});
test('an own server that refuses the switch, with whatever number, is asked without it; a prompt that is too long or a busy server refuses no switch', async () => {
  for (const words of ['400 Unrecognized request argument supplied: chat_template_kwargs', '500 Internal error: unexpected keyword enable_thinking', '500 chat template error']) {
    const own = server({ play: ({ off }) => (off ? [ended('error', words)] : null) }), first = await own.ask();
    assert.deepEqual([first[0].map(r => r.off), first[1]], [[true, false], 'stop'], words);
    assert.deepEqual((await own.ask())[0].map(r => r.off), [false], 'and not asked again');
  }
  const two = server({ play: ({ off, model }) => (off && model === 'old' ? [ended('error', '500 chat template error')] : model === 'thinker' ? [THOUGHT, ended('max-tokens')] : null) }), offOf = async model => (await two.ask(undefined, model))[0].map(r => [r.off, r.most]);
  await offOf('old'); await offOf('thinker'); assert.deepEqual(await offOf('new'), [[true, 8192]], 'another model of the same server is asked as before'); assert.deepEqual([await offOf('old'), await offOf('thinker')], [[[false, 12_288]], [[true, 12_288]]]);
  for (const words of ['400 request exceeds the context window: prompt (99 tokens)', '503 loading the model']) {
    const own = server({ play: (row, n) => (n === 1 ? [ended('error', words)] : null) }); await own.ask();
    assert.ok((await own.ask())[0].every(r => r.off), words);
  }
  const [[{ compat }]] = await server().ask();
  assert.deepEqual([compat.supportsDeveloperRole, compat.requiresReasoningContentOnAssistantMessages], [false, false], 'the messages stay letter for letter as the chat sent them: the server still holds that prompt');
});

/** A chat of the real Harness with a model on an own server that says nothing about thinking, but thinks. */
async function rig(t, { window = 32768, ...worker } = {}) {
  const model = await startScriptedWorker({ window, charsPerToken: 3, chunkDelayMs: 1, thinking: 'THOUGHT '.repeat(700), ...worker });
  const dir = mkdtempSync(join(tmpdir(), 'strata-small-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [{ id: 'own', name: 'Own', protocol: 'openai-chat', baseUrl: model.url, models: [{ id: 'scripted-model', contextMax: window }] }],
    env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await model.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return { requests: model.requests, send: async message => {
    const frames = [];
    await bridge.runTurn({ chatId: 'c', message, workspacePath: ws, mode: 'bypass', choice: { connectionId: 'own', modelId: 'scripted-model' }, onFrame: f => frames.push(f) });
    assert.equal(frames.at(-1).type, 'done', JSON.stringify(frames.at(-1)));
  } };
}
const limitOf = r => r.params.max_completion_tokens ?? r.params.max_tokens;
const messagesOf = r => JSON.parse(r.raw).messages;
const thinkingOf = r => messagesOf(r).filter(m => m.role === 'assistant').map(m => (m.reasoning_content ?? '').length);

test('the real Harness at 32K: summaries do not think, have room, and leave little thinking, so the next one comes later', { skip, timeout: 150_000 }, async t => {
  const { requests, send } = await rig(t);
  for (let i = 0; i < 14; i++) await send(`SCRIPT:echo round${i} ${'q=0x1f ok;'.repeat(150)}`);
  const summaries = requests.filter(r => r.summary), chat = requests.filter(r => !r.summary && r.toolNames.length);
  t.diagnostic(JSON.stringify({ summaries: summaries.map(r => requests.indexOf(r)), after: chat.map(r => Math.round(r.promptChars / 3)) }));
  assert.ok(summaries.length >= 1, 'setup: the chat was summarized');
  for (const r of summaries) {
    assert.deepEqual(r.params.chat_template_kwargs, { enable_thinking: false });
    assert.ok(limitOf(r) > 4096 && limitOf(r) <= 8192, `room for ${limitOf(r)} tokens: the least is 4,096, here more is free`);
    assert.deepEqual(r.toolNames, chat[0].toolNames);
    const before = messagesOf(requests.slice(0, requests.indexOf(r)).findLast(q => q.toolNames.length)), mine = messagesOf(r).slice(0, -1), both = Math.min(before.length, mine.length);
    assert.ok(both > 10);
    assert.deepEqual(mine.slice(0, both), before.slice(0, both), 'the prompt before it is the one that the server already holds');
  }
  assert.ok(chat.every(r => r.params.chat_template_kwargs === undefined), 'the chat itself thinks as before');
  const after = requests.slice(requests.indexOf(summaries[0]) + 1).find(r => !r.summary && r.toolNames.length), sizes = thinkingOf(after);
  assert.ok(sizes.length >= 2 && sizes.at(-1) > 1900 && sizes.at(-1) <= 2002 && sizes.slice(0, -1).every(n => n > 200 && n <= 302), sizes.join(' '));
  assert.ok(summaries.length <= 2, `${summaries.length} summaries for 14 messages`);
});

test('the real Harness: a server that refuses the switch for thinking is asked without it, once and for all', { skip, timeout: 150_000 }, async t => {
  const { requests, send } = await rig(t, { refuses: 'chat_template_kwargs' });
  for (let i = 0; i < 24 && requests.filter(r => r.summary && !r.refusedField).length < 2; i++) await send(`SCRIPT:echo round${i} ${'q=0x1f ok;'.repeat(400)}`);
  assert.equal(requests.filter(r => r.refusedField).length, 1);
  assert.ok(requests.filter(r => r.summary).length >= 2, 'the summaries were written');
});

test('the real Harness: 32K carries the short tool list, 64K the whole one', { skip, timeout: 150_000 }, async t => {
  const small = await rig(t), large = await rig(t, { window: 65536 });
  await small.send('SCRIPT:echo hi');
  await large.send('SCRIPT:echo hi');
  const of = r => r.requests.find(q => q.toolNames.length), size = r => { const b = JSON.parse(of(r).raw); return JSON.stringify(b.tools).length + b.messages.filter(m => ['system', 'developer'].includes(m.role)).reduce((n, m) => n + JSON.stringify(m).length, 0); };
  t.diagnostic(`${size(small)} and ${size(large)} characters`);
  assert.ok(of(large).toolNames.includes('workflow') && of(large).toolNames.includes('subagent'));
  assert.ok(!of(small).toolNames.includes('workflow'));
  assert.ok(size(small) <= 18_000, `${size(small)} characters are more than 4,500 tokens`);
  await small.send('SCRIPT:call find_tools {"query":"workflow"}');
  assert.ok(small.requests.at(-1).toolNames.includes('workflow'));
  const before = small.requests.at(-1).toolNames;
  await small.send('SCRIPT:echo again');
  assert.deepEqual(small.requests.at(-1).toolNames, before, 'it stays for the next message');
});
