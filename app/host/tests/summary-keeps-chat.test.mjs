// A summary never ends a chat: when the model's summaries fail, excerpts make the room, whatever the chat holds. And what a summary must keep and cost.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';
import { alwaysSummarize, apply as compaction, carriedFacts, carryFacts, guardPressureCompaction } from '../server/agent/plugins/strata-compaction.mjs';
import { compactionThreshold, localOutputBudget } from '../server/agent/profile.mjs';
import { KEPT } from '../server/agent/context-optimizer.mjs';
import { FIT_TEXT } from '../server/agent/context-fit.mjs';
import { apply } from '../server/agent/plugins/strata-context.mjs';
import { countTokens, withSummaryLanguage } from '../server/agent/context-budget.mjs';
import { createAgentBridge, withEarlierConversation } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const user = (text, kind = 'user') => ({ role: 'user', source: { kind }, content: [{ type: 'text', text }] });
const answer = text => ({ role: 'assistant', source: { kind: 'model' }, content: [{ type: 'text', text }] });
const system = { role: 'system', content: [{ type: 'text', text: 'You are the agent.' }] };
const step = (i, result, args = { file_path: `src/mod${i}.js` }) => [
  { role: 'assistant', source: { kind: 'model' }, content: [{ type: 'tool-call', id: `c${i}`, name: 'read', arguments: JSON.stringify(args) }] },
  { role: 'tool', toolCallId: `c${i}`, source: { kind: 'tool', callId: `c${i}` }, content: typeof result === 'string' ? [{ type: 'text', text: result }] : result }];

/** An engine whose summary is due by itself, as the Harness asks for it: engine.compactIfNeeded(agent, 'pressure', messages). */
const due = (summarize, log = () => {}) => {
  const engine = { summarize, compactRegion() {}, compactIfNeeded(agent, trigger, messages) { return this.summarize({ messages, tools: [] }, agent); } };
  alwaysSummarize(engine, log); guardPressureCompaction(engine, { measure() {} }, () => {});
  return engine;
};
/** The text that stands in for a summary when each summary of the model is cut. */
async function standIn(messages) {
  const log = [], engine = due(async () => { throw Object.assign(new Error('truncated'), { code: 'MAX_TOKENS' }); }, (level, text) => log.push(text));
  const agent = { session: { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } };
  try { return (await engine.compactIfNeeded(agent, 'pressure', [system, ...messages])).summary[0].text; }
  catch (error) { assert.fail(`the chat got no room: ${error.message}; ${log.join(' ')}`); }
}

test('a picture and a file are named in the excerpts, not a reason to have none', async () => {
  const text = await standIn([user('Look at the page.'), ...step(1, [{ type: 'image', attachment: { id: 'a', width: 1000, height: 700 } }, { type: 'file', attachment: { id: 'b' } }]),
    answer('The button is red.\n'.repeat(120)), user('Make it blue.')]);
  assert.match(text, /\[picture\]/);
  assert.match(text, /\[file\]/);
  assert.match(text, /Look at the page/);
});

test('a history that is longer than any selection by a model still gives excerpts, from more than one result', async () => {
  const big = Array.from({ length: 60 }, (_, i) => step(i, `RESULT-${i} error at line ${i}\n` + `row ${i}\n`.repeat(3000))).flat();
  const text = await standIn([user('Go through the modules.'), ...big]);
  assert.ok(new Set(text.match(/RESULT-\d+ /g)).size >= 3 && /RESULT-5\d /.test(text), 'several results, new ones among them');
  // Long calls are not clipped: they may be as many as they like.
  assert.match(await standIn([user('Write the files.'), ...Array.from({ length: 60 }, (_, i) => step(i, 'ok', { file_path: `out/f${i}.js`, content: 'x = 1;\n'.repeat(1500) })).flat()]), /out\/f59\.js/);
});

test('what the model itself found stands in the excerpts, not only file contents', async () => {
  const say = i => answer(`Module ${i} is read. DECISION-${i}: module ${i} keeps its old interface because file b${i}.js uses it.`), kept = text => new Set(text.match(/DECISION-\d+:/g)).size;
  const reads = await standIn([user('Go through the modules.'), ...Array.from({ length: 24 }, (_, i) => [say(i), ...step(i, `export function load${i}(row) { return row.total; } // error ${i}\n`.repeat(40))]).flat()]);
  assert.ok(kept(reads) >= 20, `${kept(reads)} of 24`); assert.match(reads, /"tool result/, 'and there is room for the results');
  assert.ok(20 <= kept(await standIn([user('Write the modules.'), ...Array.from({ length: 24 }, (_, i) => [say(i), ...step(i, 'Created file.', { file_path: `out${i}.txt`, content: `line of module ${i}\n`.repeat(150) })]).flat()])));
  const long = await standIn([user('Go.'), ...Array.from({ length: 40 }, (_, i) => [answer(`THOUGHT-${i} ` + 'plain words about the shop '.repeat(30)), ...step(i, `RESULT-${i} error at line ${i}\n`.repeat(20))]).flat()]);
  assert.match(long, /THOUGHT-39 /); assert.ok(new Set(long.match(/RESULT-\d+ /g)).size >= 3, 'long words leave room for the results');
});

test('long messages in letters of three bytes leave the newest one, and a chat of messages only gives excerpts too', async () => {
  const chinese = i => `第${i}条：` + '修复登录页面的错误并检查'.repeat(125);
  const text = await standIn(Array.from({ length: 14 }, (_, i) => [user(chinese(i)), answer(`round${i}`)]).flat());
  assert.match(text, /第13条/);
  assert.match(await standIn([user('q=0x1f ok;'.repeat(3000))]), /q=0x1f ok;/);
});

test('a request that leaves no room for one excerpt is shortened, so the work stands there too', async () => {
  const text = await standIn([user('REQUEST ' + 'look at it '.repeat(670) + 'END-OF-IT'), answer('row four ok '.repeat(75).repeat(20))]);
  assert.match(text, /REQUEST[^\n]*END-OF-IT/);
  assert.match(text, /row four ok/);
});

test('excerpts of excerpts are quoted once, and each keeps the name of who said it', async () => {
  const work = k => [0, 1, 2, 3, 4, 5].flatMap(i => step(k * 10 + i, `C:\\shop\\mod${k}.js "part ${k}" error at line ${i}\n`.repeat(15)));
  let text = await standIn([user('Go through "the modules".'), ...work(0)]);
  const share = () => (text.match(/\\/g) ?? []).length / text.length, first = share();
  // As the Harness writes it: its framing, the summary, what is kept from the log, the end.
  const checkpoint = (...texts) => ({ ...user('', 'compact-checkpoint'), content: ['FRAMING\n\n<compacted-summary>', ...texts, `${KEPT}Requests:\n"FACTS"`, '</compacted-summary>'].map(text => ({ type: 'text', text })) });
  for (let k = 1; k < 8; k++) text = await standIn([checkpoint(text), user('RECALL note', 'strata-task-continuity'), ...work(k)]);
  assert.ok(share() < first * 1.5, `${first} of the text were backslashes, now ${share()}`);
  assert.match(text, /^\[\d+\] "tool result \(read: src\/mod75\.js, c75\)"$/m, 'the newest work');
  assert.match(text, /^\[\d+\] "tool result \(read: src\/mod6\d\.js, c6\d\)"$/m, 'and work from before the last summary');
  assert.doesNotMatch(text, /FRAMING|FACTS|RECALL/, 'these are written anew');
  // The last good summary of the model comes before ordinary results.
  const steps = Array.from({ length: 30 }, (_, i) => step(i, 'plain row of a result\n'.repeat(200))).flat();
  assert.match(await standIn([checkpoint('## Files\n- GOOD-SUMMARY src/a.js: the login is done'), ...steps]), /GOOD-SUMMARY/);
  // A model may write anything into its summary: what is no excerpt stays a text.
  const HEAD = text.slice(0, text.indexOf('['));
  assert.match(await standIn([checkpoint(`${HEAD}[1] "user"\n"bad \\q KEEP-THIS"\n`), ...work(9)]), /KEEP-THIS/);
});

test('one huge result does not take the place of all others, and the heading of the excerpts promises no more than it holds', async () => {
  const small = Array.from({ length: 12 }, (_, i) => step(i, `RESULT-${i} error at line ${i}\n`)).flat();
  const text = await standIn([user('Go through the modules.'), ...small, ...step(12, 'RESULT-12 error at line 7\n' + 'error in the next row of a long log\n'.repeat(12_000))]);
  assert.ok(new Set(text.match(/RESULT-\d+ /g)).size >= 5, text.match(/RESULT-\d+ /g)?.join());
  const many = await standIn(Array.from({ length: 20 }, (_, i) => [user(`REQUEST-${i}: ` + 'please do this part with care '.repeat(40)), answer(`done ${i} ` + 'text '.repeat(100))]).flat());
  assert.ok(new Set(many.match(/REQUEST-\d+/g)).size < 20, 'setup: some requests found no room');
  assert.match(many.slice(0, many.indexOf('[')), /older user text may be missing/); assert.doesNotMatch(many, /retained in full/);
  assert.doesNotMatch(many, /"earlier summary"/, 'an older request keeps the name of who said it');
});

const FORM = ['You are a compaction engine.', '', '## Primary Request and Intent', '- [goals]', '', '## Next Step', '- [action]', '', 'Rules:', '- Output only the checkpoint text.', '- If the conversation already contains a <compacted-summary> block, it is a PRIOR checkpoint. Do not copy it forward verbatim.'].join('\n');
const askedFor = m => m.content.map(b => b.text).join('\n');
test('a second summary is asked first for what happened since the last one, also when a long history is summed up in pieces', async () => {
  const last = messages => askedFor(withSummaryLanguage([...messages, user(FORM)], 32768).at(-1));
  assert.doesNotMatch(last([user('Go.')]), /Since the Last Checkpoint/);
  assert.match(last([user('OLD', 'compact-checkpoint'), user('Go.')]), /engine\.\n\n## Since the Last Checkpoint\n- \[[^]*## Primary Request and Intent[^]*only the checkpoint text\.\n- The <compacted-summary> block above is the checkpoint BEFORE this one\./);
  const sent = [], llm = { resolveModelInfo: async () => ({ context: { contextWindow: 4500 } }), async *stream({ messages }) { sent.push(messages); yield { type: 'text-delta', index: 0, text: 'PART' }; yield { type: 'finish', reason: { kind: 'stop' } }; } };
  apply({ llm, inject() {} });
  for await (const _ of llm.stream({ purpose: 'compaction', maxTokens: 256, messages: [...['a', 'b', 'c'].map(x => user(x.repeat(5000))), user(FORM)] })) { /* drain */ }
  assert.ok(sent.length >= 2, 'setup: in pieces');
  assert.deepEqual(sent.map(m => m.some(x => /^<compacted-summary>/.test(askedFor(x)))), sent.map((_, i) => i > 0));
  assert.deepEqual(sent.map(m => askedFor(m.at(-1)).split('## Since the Last Checkpoint').length - 1), sent.map((_, i) => Number(i > 0)));
  sent.length = 0;
  for await (const _ of llm.stream({ purpose: 'compaction', maxTokens: 256, messages: [user('OLD', 'compact-checkpoint'), ...['a', 'b', 'c'].map(x => user(x.repeat(5000))), user(FORM)] })) { /* drain */ }
  assert.ok(sent.length >= 2, 'setup: in pieces');
  assert.deepEqual(sent.map(m => askedFor(m.at(-1)).split('## Since the Last Checkpoint').length - 1), sent.map(() => 1), 'a history that begins with a checkpoint asks for the news once, too');
});

test('a copy of the last summary is no summary: it is asked for again, and behind a second one the last summary stays whole', async () => {
  const OLD = '## Primary Request and Intent\n- Review the stock program.\n\n## Current Work\n- wert --brutto is done, 24 tests are green.', news = OLD + '\n- Found: laden() loses the history.';
  const run = async (answers, before = 'compact-checkpoint') => {
    const engine = due(async () => ({ summary: [{ type: 'text', text: answers.shift() }] }));
    return (await engine.compactIfNeeded({ session: { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } }, 'pressure', [{ ...user('', before), content: ['FRAMING', OLD, '</compacted-summary>'].map(text => ({ type: 'text', text })) }, ...step(1, 'laden() loses the history\n'.repeat(200))])).summary.map(b => b.text).join('');
  };
  assert.equal(await run([OLD, news]), news);
  assert.equal(await run([news]), news, 'one new line is enough');
  assert.match(await run([OLD, OLD.replace('\n\n', '\n')]), /wert --brutto is done[^]*laden\(\) loses the history/, 'twice a copy: excerpts of both');
  assert.equal(await run([OLD], 'user'), OLD, 'the first summary has nothing to repeat');
  // The Harness writes this framing itself. A second end in the middle put the lines behind it outside, and the whole text was taken for the framing when the next summary failed.
  for (const framed of [`${news}\n</compacted-summary>`, `<compacted-summary>\n${news}\n</compacted-summary>\n`]) assert.equal(await run([framed]), news, 'the framing that a model writes goes');
});

test('when no summary can be had, the last one stays whole beside the excerpts, and it does not grow', async () => {
  const OLD = '## Files\n' + Array.from({ length: 24 }, (_, i) => `- src/part${i}.js: FINDING-${i} the function part${i}() loses the last row when the list has ${i + 3} entries, line ${i * 7 + 12}.`).join('\n');
  const session = { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }), eventAt: () => ({ type: 'user/message', data: {} }) }, agent = { session }, engine = { summarize: async () => { throw Object.assign(new Error('truncated'), { code: 'MAX_TOKENS' }); },
    compactIfNeeded(a, trigger, messages) { this.messages = messages; return this.compactRegion(1, 2, a); }, async compactRegion(from, to, a) { return this.summarize({ messages: this.messages }, a); } };
  alwaysSummarize(engine, () => {}); guardPressureCompaction(engine, { measure: () => ({ nodes: [{ seq: 1, tokens: 900 }, { seq: 2, tokens: 900 }], totalTokens: 9000 }) }, () => {});
  const checkpoint = (...texts) => ({ ...user('', 'compact-checkpoint'), content: ['FRAMING\n\n<compacted-summary>', ...texts, `${KEPT}Requests:\n"FACTS"`, '</compacted-summary>'].map(text => ({ type: 'text', text })) });
  const work = k => Array.from({ length: 14 }, (_, i) => step(k * 20 + i, `const a${i} = 1; // error\n`.repeat(200))).flat(), all = text => new Set(text.match(/FINDING-\d+ /g)).size;
  let blocks = [OLD]; const sizes = [];
  for (let k = 0; k < 4; k++) { blocks = (await engine.compactIfNeeded(agent, 'pressure', [checkpoint(...blocks), ...work(k)])).summary.map(b => b.text); sizes.push(blocks.join('').length); assert.equal(all(blocks.join('')), 24); assert.match(blocks.join(''), /const a13 = 1/); assert.doesNotMatch(blocks.join(''), /FRAMING|FACTS/); }
  assert.ok(sizes[3] < sizes[0] * 1.2, sizes.join());
  assert.equal(await engine.compactIfNeeded(agent, 'pressure', [checkpoint(OLD), user('Thanks.'), answer('You are welcome.')]), null, 'nothing to add yet: the chat stays as it is');
  const room = (await engine.compactIfNeeded(agent, 'context-overflow', [checkpoint(OLD), ...work(5)])).summary.map(b => b.text).join('');
  assert.ok(room.length < 8800, `a refused request needs the room: ${room.length}`);
});

/** An engine as the Harness has it, whose summaries fail with these codes, one after the other. */
function failing(codes) {
  const engine = { asked: 0, compactIfNeeded(agent) { return this.compactRegion(1, 2, agent); }, async compactRegion(from, to, agent) { return this.compactNow(agent); },
    async compactNow(agent) { return this.summarize({ messages: [user('Build the shop.'), answer('row of work ok\n'.repeat(300))], tools: [] }, agent); },
    async summarize() { this.asked++; const code = codes.shift(); if (code) throw Object.assign(new Error('played ' + code), { code }); return { summary: [{ type: 'text', text: '## Primary Request and Intent\n- Build the shop, the cart comes first.' }] }; } };
  alwaysSummarize(engine, () => {});
  guardPressureCompaction(engine, { measure: () => ({ nodes: [{ seq: 1, tokens: 900 }, { seq: 2, tokens: 900 }], totalTokens: 9000 }) }, () => {});
  const nodes = [1, 2], agent = { session: { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }), eventAt: () => ({ type: 'assistant/message', data: {} }), surface: { nodes } } };
  /** `answered`: the model has written something in the chat since the last time. */
  return { engine, ask(trigger = 'pressure', answered = true) { if (answered) nodes.push(nodes.length + 1); return (trigger ? engine.compactIfNeeded(agent, trigger) : engine.compactNow(agent)).then(r => (/Selected excerpts/.test(r.summary[0].text) ? 'excerpts' : 'summary'), e => e.code); } };
}
test('a model server that is away for a moment costs no history: the next step asks again, excerpts come after three failures in a row', async () => {
  const away = failing(['SERVER', 'TRANSPORT', null, 'RATE_LIMIT', 'TIMEOUT', 'SERVER', 'SERVER', 'SERVER', 'SERVER', null]), got = [];
  for (let i = 0; i < 9; i++) got.push(await away.ask());
  assert.deepEqual(got, ['SERVER', 'TRANSPORT', 'summary', 'RATE_LIMIT', 'TIMEOUT', 'SERVER', 'excerpts', 'SERVER', 'summary'], 'after excerpts the next outage begins at one');
  assert.deepEqual([await failing(['MAX_TOKENS']).ask(), await failing(['SERVER', 'SERVER']).ask('context-overflow')], ['excerpts', 'excerpts'], 'a cut summary, and a chat that has no room for one more step');
  const pictures = failing(['IMAGE_OFFLOAD_REQUIRED']); assert.equal(await pictures.ask('context-overflow'), 'IMAGE_OFFLOAD_REQUIRED'); assert.equal(pictures.engine.asked, 1, 'the Harness itself takes the pictures out and asks again');
});

test('/compact, and the summary the host asks for in front of a long message: when none can be had the chat stays as it is', async () => {
  for (const code of ['SERVER', 'MAX_TOKENS', 'CONTENT_FILTER']) {
    const played = failing([code, ...(code === 'MAX_TOKENS' ? [] : [code]), null]);
    assert.deepEqual([await played.ask(null), await played.ask(null)], [code, 'summary']);
  }
  const cut = failing(['MAX_TOKENS', 'MAX_TOKENS']);
  assert.deepEqual([await cut.ask(null), await cut.ask()], ['MAX_TOKENS', 'excerpts'], 'the room is made when it is needed');
});

test('while the whole model server is away, no number of messages of the person turns the chat into excerpts', async () => {
  const away = failing([...Array(7).fill('SERVER'), null]), got = [await away.ask()];
  for (let i = 0; i < 7; i++) got.push(await away.ask('pressure', false));   // each time the request of the chat fails too
  assert.deepEqual(got, [...Array(7).fill('SERVER'), 'summary']);
});

test('an earlier summary is not clipped as if the person had written it', async () => {
  const earlier = user(`## Files\n${'- src/a.js: read\n'.repeat(60)}KEEP-THIS error in src/login.js:44\n${'- src/b.js: read\n'.repeat(60)}`, 'compact-checkpoint');
  const text = await standIn([earlier, user('q=0x1f ok;'.repeat(1500)), ...step(1, 'plain row\n'.repeat(700))]);
  assert.match(text, /KEEP-THIS/);
});

function chat(...messages) {
  const events = messages.map((m, seq) => ({ seq, type: m.role + '/message', data: m }));
  return { seq: events.length, surface: { nodes: events.map(e => e.seq) }, eventAt: seq => events[seq] };
}
test('the first request of the chat stays beside the newest three, shortened, and stands there once', () => {
  const rule = 'Work through part 0. ' + 'More about part 0. '.repeat(600) + 'RULE never touch package.json.';
  const long = carriedFacts(chat(user(rule), ...[1, 2, 3, 4].map(i => user(`Work through part ${i}.`))));
  assert.match(long, /Work through part 0\..*RULE never touch package\.json\./);
  assert.doesNotMatch(long, /part 1/);
  assert.match(long, /part 2[^]*part 3[^]*part 4/);
  const opening = JSON.parse(long.split('\n').find(line => line.startsWith('"Work through part 0')));
  assert.ok(countTokens(opening) > 2850 && countTokens(opening) < 3000, `${countTokens(opening)} tokens`);
  // Among the newest three it is not told twice, and its end is still there.
  const short = carriedFacts(chat(user(rule), user('Work through part 1.')));
  assert.equal(short.match(/RULE never touch package\.json\./g).length, 1);
  assert.doesNotMatch(short, /From earlier in the chat/);
  // An edited first message is gone, a note of the app is no request.
  const edited = chat(user('OLD wording'), user('a note', 'strata-note'), user('NEW wording'), ...[1, 2, 3].map(i => user(`part ${i}`)));
  edited.surface.nodes = edited.surface.nodes.slice(1);
  assert.match(carriedFacts(edited), /From earlier in the chat[^\n]*\n"NEW wording"/);
  // A small window gets a small share.
  const small = carriedFacts(chat(user(rule), ...[1, 2, 3, 4].map(i => user(`Work through part ${i}.`))), 300);
  assert.match(small, /RULE never touch package\.json\./);
  assert.ok(countTokens(small.split('\n')[1]) <= 320);
});

test('a list of 30 points stays whole, also when newer messages stand behind it; the values of a short code block stay too', () => {
  const list = `Build the shop.\n${Array.from({ length: 30 }, (_, i) => `${i + 1}. POINT-${i + 1}: the part ${i + 1} must accept at most ${(i * 37) % 90 + 3} entries, show "FULL-${i * 7 + 11}" and write one line to logs/part${i + 1}.txt.`).join('\n')}\nWhen all is done run the tests.`;
  const go = [user('Go on.'), user('Go on, please.'), user('And the next one.'), user('Now the rest.')];
  for (const room of [2949, 3000]) for (const chatOf of [[user(list)], [user('Read the project in this folder and say in a few words what it does.'), user(list), user('Go on.')], [user(list), ...go]]) {
    const text = carriedFacts(chat(...chatOf), room);
    assert.deepEqual(Array.from({ length: 30 }, (_, i) => i + 1).filter(i => !text.includes(`POINT-${i}:`)), []);
  }
  assert.match(carriedFacts(chat(user('Put this into limits.json:\n```json\n{ "most": 17 }\n```\nThen go through the modules.'))), /most.*17.*go through the modules/);
  const many = carriedFacts(chat(...[1, 2, 3, 4, 5].map(i => user(`Log ${i}: ` + 'q=0x1f ok; '.repeat(3000)))));
  assert.ok(countTokens(many) < 3500, 'and many long ones share one room');
});

const points = n => Array.from({ length: n }, (_, i) => `${i + 1}. POINT-${i + 1}: the part ${i + 1} must accept at most ${(i * 37) % 90 + 3} entries, show "FULL-${i * 7 + 11}" when it is full and write one line to logs/part${i + 1}.txt with the time in UTC.`).join('\n');
const found = (text, n) => Array.from({ length: n }, (_, i) => i + 1).filter(i => text.includes(`POINT-${i}:`)).length;
test('a long request or an attached file stays whole in a window that has the room; what is cut says how much is missing', async () => {
  const summaryOf = async (window, text) => {
    const session = Object.assign(chat(user(text), answer('ok')), { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }), deriveEventMessage: event => event.data });
    const engine = { summarize: async () => ({ summary: [{ type: 'text', text: 'SUMMARY' }] }) }, limit = compactionThreshold(window, localOutputBudget(window));
    carryFacts(engine, { measure: () => ({ nodes: [{ seq: 0, tokens: countTokens(text) }, { seq: 1, tokens: 5 }], totalTokens: countTokens(text) + 3500 }) }, { p: { m: limit } });
    return (await engine.summarize({ messages: [session.eventAt(0).data, session.eventAt(1).data] }, { session })).summary.at(-1).text;
  };
  for (const [window, n] of [[16384, 30], [32768, 45], [131072, 60]]) assert.equal(found(await summaryOf(window, `Build the shop.\n${points(n)}\nRun the tests.`), n), n, `${n} points at ${window}`);
  assert.equal(found(await summaryOf(131072, `Build all that this file asks for.\n\nFile: requirements.md\n\n${points(200)}`), 200), 200, 'an attached text file stands nowhere else');
  const list = points(60), both = carriedFacts(chat(user('RULE never touch package.json. Build the shop.'), user(list)), Math.round(countTokens(list) * 1.1));
  assert.deepEqual([found(both, 60), /RULE never touch/.test(both)], [60, true], 'whole while they fit together');
  const cut = await summaryOf(16384, `Build the shop.\n${points(90)}\nRULE run the tests.`);
  assert.match(cut, /Build the shop\..*\s\\n\[[\d,]+ characters are left out here to save room\..*RULE run the tests\./);
  assert.match(await summaryOf(16384, `Build all that this file asks for.\n\nFile: requirements.md\n\n${points(200)}`), /this file asks for\.\\n\[[\d,]+ characters of code or of an attached file are left out here/);
});

test('a picture of the person and the answers on question cards stand beside the summary, until they are replaced', () => {
  const shown = (text, id) => { const m = user(text); m.content.push({ type: 'image', attachment: { attachmentId: id } }); return m; }, placeOf = ref => `C:\\copies\\${ref.attachmentId}.png`;
  const card = (seq, id, question, answer) => [{ seq, type: 'tool/call', data: { name: 'ask_user_question', callId: 'q' + seq, arguments: JSON.stringify({ questions: [{ id, question }] }) } },
    { seq: seq + 1, type: 'tool/result', sourceEventSeqs: [seq], data: { message: { content: [{ type: 'text', text: answer }] } } }];
  const said = (seq, message) => ({ seq, type: 'user/message', data: message });
  const events = [said(0, shown('Build the page exactly like in this picture.', 'mockup')), ...card(1, 'colour', 'Which colour?', '{"answers":[{"id":"colour","selected":["Dark blue"]}]}'), ...card(3, 'name', 'Which name?', '{"answers":[{"id":"name","selected":[],"custom":"Veloheim"}]}'),
    ...card(5, 'x', 'Never seen?', 'Error: nobody answered'), ...[7, 8, 9, 10].map(seq => said(seq, user('part ' + seq)))];
  const session = { seq: events.length, surface: { nodes: events.filter(e => e.type !== 'tool/call').map(e => e.seq) }, eventAt: seq => events[seq] };
  const text = carriedFacts(session, 3000, [], placeOf);
  assert.match(text, /read_image with the path[^\n]*\n"C:\\\\copies\\\\mockup\.png", sent with: "Build the page exactly/);
  assert.match(text, /The answers still hold:\nWhich colour\? Answer: Dark blue\nWhich name\? Answer: Veloheim\n?/);
  assert.doesNotMatch(text, /Never seen/);
  const many = carriedFacts(chat(...Array.from({ length: 12 }, (_, i) => shown(`Picture ${i}.`, `p${i}`))), 3000, [], placeOf);
  assert.deepEqual(many.match(/p\d+(?=\.png)/g), ['p0', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11'], 'the first one and the newest seven');
  assert.doesNotMatch(carriedFacts(session, 3000, events.slice(0, 5), placeOf), /mockup|Dark blue/, 'what stands behind the summary is not told again');
  events[7] = said(7, { ...user('New task: write a poem.'), source: { kind: 'user', rpcId: 'r' } });
  assert.doesNotMatch(carriedFacts(session, 3000, [], placeOf), /mockup|Dark blue/, 'a new task needs neither');
  const own = text => ({ ...user(text), source: { kind: 'user', rpcId: 'r' } }); events[0] = said(0, { ...shown('Goal: the page of the picture.', 'mockup'), source: own('').source }); events[7] = said(7, own('Goal: the page of the picture, in Danish.'));
  assert.match(carriedFacts(session, 3000, [], placeOf), /mockup[^]*Dark blue/, 'a field that is set anew takes neither away');
});

test('of a message with earlier talk, news of commands and saved notes around it only the first wish and the words of the person are quoted', () => {
  const list = `Build the shop.\n${Array.from({ length: 30 }, (_, i) => `${i + 1}. POINT-${i + 1}: the part ${i + 1} accepts at most ${(i * 37) % 90 + 3} entries, shows "FULL-${i * 7 + 11}" and writes one line to logs/part${i + 1}.txt.`).join('\n')}\n\nWhen all is done run the tests.`;
  const talk = [{ role: 'user', content: 'WISH a shop for bicycles.\nRULE all texts in Danish.' }, ...Array.from({ length: 11 }, (_, i) => ({ role: i % 2 ? 'user' : 'assistant', content: 'OLD TALK ' + 'words of the talk before '.repeat(50) }))];
  const lost = '[A restart of the assistant cut off these background commands. No notice of their end will come: node serve.mjs [x]]\n\n', notes = '\n\n[Saved workspace & user memory — historical context; verify against current files if marked modified]\n- SAVED NOTE ' + 'keep names short '.repeat(200);
  for (const message of [withEarlierConversation(talk, list), withEarlierConversation(talk, list) + notes, lost + withEarlierConversation(talk, list) + notes, lost + list, list + notes]) {
    const text = carriedFacts(chat(user(message), answer('ok')), 2949);
    assert.deepEqual(JSON.parse(text.split('\n').at(-1)), list);
    assert.doesNotMatch(text, /OLD TALK|Earlier in this|restart of the assistant/);
    assert.equal(text.includes('\n"WISH a shop for bicycles.\\nRULE all texts in Danish."\n'), message.includes('OLD TALK'));
    assert.equal(text.split('SAVED NOTE').length - 1, Number(message.endsWith(notes)), 'the notes stand beside them, by themselves');
    assert.doesNotMatch(carriedFacts(chat(user(message), answer('ok')), 1200), /SAVED NOTE/, 'and take no room from them');
  }
  const wish = 'Fix this log:\nuser: anna logged in\n[3 messages are left out here to save room]\nassistant: refused\n\nCurrent message:\nRULE never touch package.json.', quoted = carriedFacts(chat(user(withEarlierConversation([{ role: 'user', content: wish }, { role: 'assistant', content: 'ok' }], 'Go on.'))));
  assert.match(quoted, /"Fix this log:.*anna logged in.*3 messages are left out.*refused.*RULE never touch package\.json\."\n"Go on\."$/, 'a pasted log does not end the wish');
  // Notes and answers share one room.
  const asking = Array.from({ length: 40 }, (_, i) => [{ type: 'tool/call', data: { name: 'ask_user_question', arguments: JSON.stringify({ questions: [{ id: 'q', question: `Question ${i} ` + 'about the shop '.repeat(20) }] }) } }, { type: 'tool/result', sourceEventSeqs: [1 + 2 * i], data: { message: { content: [{ type: 'text', text: '{"answers":[{"id":"q","selected":["Yes"]}]}' }] } } }]).flat();
  const answered = first => { const events = [{ type: 'user/message', data: user(first) }, ...asking].map((e, seq) => ({ ...e, seq })); return carriedFacts({ seq: events.length, surface: { nodes: events.filter(e => e.type !== 'tool/call').map(e => e.seq) }, eventAt: seq => events[seq] }, 1500); };
  assert.ok(countTokens(answered('Go.' + notes)) < countTokens(answered('Go.')) + 200, 'what the notes take, the answers do not have');
  assert.match(answered('Go.' + notes), /SAVED NOTE[^]*Question 39 /);
  assert.match(carriedFacts(chat(user('[x] stands for done.\n\nWrite: "Current message:"'))), /\[x\] stands for done\..*Current message/);
});

test('a request that still stands behind the summary is not quoted in it', () => {
  const all = chat(user('Build the shop. RULE never touch package.json.'), answer('ok'), user('Read this log and say what is wrong with the login.'));
  const text = carriedFacts(all, 3000, [all.eventAt(2)]);
  assert.match(text, /RULE never touch/);
  assert.doesNotMatch(text, /Read this log/);
  const branch = user(withEarlierConversation([{ role: 'user', content: 'WISH a shop for bicycles.' }, { role: 'assistant', content: 'ok' }], 'Go on.')), two = chat(user('Hello.'), answer('ok'), branch);
  assert.match(carriedFacts(two), /WISH a shop/); assert.doesNotMatch(carriedFacts(two, 3000, [two.eventAt(2)]), /WISH a shop/, 'nor the first wish of the talk in it');
});

const LONG = 'Work through the shop. ' + 'More about the shop. '.repeat(120) + 'RULE never touch package.json.', parts = [1, 2, 3, 4].map(i => user(`Work through part ${i}.`));
const times = (text, what) => text.split(what).length - 1;
test('the end of a long request stays when it is the only one, and a request that is sent again stands there once', () => {
  assert.match(carriedFacts(chat(user(LONG), answer('ok'))), /Work through the shop\..*RULE never touch/);
  for (const list of [[user('An older question.'), user(LONG), user(LONG)], [user(LONG), user('go on'), user(LONG)], [user(LONG), ...parts.slice(0, 2), user(LONG)]]) {
    const text = carriedFacts(chat(...list));
    assert.equal(times(text, 'Work through the shop.'), 1);
    assert.equal(times(text, 'RULE never touch'), 1);
    assert.ok(text.split('\n').find(line => line.startsWith('"Work through the shop')).length > 1400, 'as long as the newest may be');
    assert.match(text, /older question|go on|part 1/, 'and pushes no other out');
  }
});

test('a rule behind a code block, or in the message after a greeting, stays', () => {
  const block = '```js\n' + 'open({ colour: "red" });\n'.repeat(400) + '```';
  for (const fenced of [block, `\`\`\`\`markdown\n${block}\n\`\`\`\``, `~~~\r\n${'open({ colour: "red" });\r\n'.repeat(400)}~~~`]) {
    const text = carriedFacts(chat(user(`Make this work:\n${fenced}\nRULE never touch package.json.`), ...parts));
    assert.match(text, /Make this work:.*RULE never touch package\.json\./);
    assert.doesNotMatch(text, /colour|~~~|```/);
  }
  assert.doesNotMatch(carriedFacts(chat(user('Make this work:\n```js\n' + 'open({ colour: "red" });\n'.repeat(400)), ...parts)), /colour/, 'a block that is not closed');
  assert.doesNotMatch(carriedFacts(chat(user('Read it.\nFile: a.md\n\n' + 'RULE from the file\n'.repeat(800)), ...parts)), /from the file/);
  const greeted = carriedFacts(chat(user('Hello, are you there?'), user('Build the shop with five pages and a cart. RULE never touch package.json.'), ...parts));
  assert.match(greeted, /"Hello, are you there\?"\n"Build the shop.*RULE never touch package\.json\."/);
  assert.doesNotMatch(greeted, /part 1/);
});

test('what a later message replaced does not come back with the first request', () => {
  const said = text => { const m = user(text); m.source.rpcId = 'r'; return m; };
  const start = said('Build the page.\nRequirement [colour]: red\nNever touch package.json.'), more = [1, 2, 3].map(i => said(`part ${i}`));
  const corrected = carriedFacts(chat(start, said('Correction [colour]: blue'), ...more));
  assert.match(corrected, /Build the page\.\\nNever touch package\.json\./);
  assert.doesNotMatch(corrected, /red"|: red/);
  assert.match(carriedFacts(chat(start, said('Also the footer.'), ...more)), /\[colour\]: red/);
  const anew = carriedFacts(chat(start, said('Also the footer.'), said('New task: write a poem. RULE no rhymes.'), ...more));
  assert.doesNotMatch(anew, /Build the page|footer/);
  assert.match(anew, /RULE no rhymes/, 'the new task takes the place of the first request');
  // Only the field itself is replaced, not the rule in the same line.
  const line = carriedFacts(chat(said('Goal: build v1.2 in red. Never touch package.json.'), said('Goal: build it in blue.'), ...more));
  assert.match(line, /"Never touch package\.json\."/);
  assert.doesNotMatch(line, /in red/);
});

test('the open tasks stand beside a summary as they were last written, without the finished ones', () => {
  const said = chat(user('Build the shop. RULE never touch package.json.'), answer('ok')), write = (...todos) => ({ type: 'todo/write', data: { todos: todos.map(([content, status]) => ({ content, status })) } });
  const lists = [write(['an older list', 'pending']), write(['the header', 'completed'], ['the cart', 'in_progress'], ['the footer', 'pending'])];
  const text = carriedFacts({ ...said, seq: said.seq + lists.length, eventAt: seq => said.eventAt(seq) ?? lists[seq - said.seq] });
  assert.match(text, /RULE never touch package\.json\.[^]*Open tasks:\n- \[in_progress\] the cart\n- \[pending\] the footer$/);
  assert.doesNotMatch(text, /older list|header/);
  const listOf = (n, room) => carriedFacts({ ...said, seq: said.seq + 1, eventAt: seq => said.eventAt(seq) ?? write(...Array.from({ length: n }, (_, i) => [`TASK-${i + 1} build part ${i + 1} with its limit and its test in tests/part${i + 1}.test.js`, 'pending'])) }, room);
  for (const [n, room] of [[26, 5800], [56, 10_000]]) assert.equal(listOf(n, room).match(/TASK-\d+/g).length, n, `${n} open tasks with ${room} tokens`);
  assert.match(listOf(200, 3000), /TASK-1 [^]*\n\[[\d,]+ characters are left out here to save room\.[^]*TASK-200 build part 200 with its limit and its test in tests\/part200\.test\.js$/, 'a longer list says that some are missing');
  // A list from before a "New task:" belongs to work that was given up. One behind it, or beside a chat that only goes on, stays.
  const named = text => { const m = user(text); m.source.rpcId = 'r'; return { type: 'user/message', data: m }; }, told = (...log) => { const all = log.map((e, seq) => ({ ...e, seq })); return carriedFacts({ seq: all.length, surface: { nodes: all.filter(e => e.type !== 'todo/write').map(e => e.seq) }, eventAt: seq => all[seq] }); };
  assert.doesNotMatch(told(named('Build the shop.'), lists[1], named('New task: write a poem.'), named('Make it longer.')), /Open tasks/);
  assert.match(told(named('Build the shop.'), named('New task: write a poem.'), lists[1], named('Make it longer.')), /Open tasks:\n- \[in_progress\] the cart/);
  assert.match(told(named('Build the shop.'), lists[1], named('Make the cart blue.')), /Open tasks:\n- \[in_progress\] the cart/);
  // Only a field was set anew: nothing was given up.
  for (const [first, then] of [['Goal: a shop with a cart', 'Goal: a shop with a cart, all texts in Danish'], ['Platform: Windows 11, build the shop there', 'Platform: Linux']]) assert.match(told(named(first), lists[1], named(then)), /Open tasks:\n- \[in_progress\] the cart/);
});

test('a command that still runs in the background stands beside a summary with its id', async () => {
  const session = Object.assign(chat(user('Start the server, then go through the modules.'), answer('ok')), { id: 'me', requestHeader: () => ({}) });
  assert.match(carriedFacts(session, 3000, [], undefined, id => [{ id: 'bash-1', label: `the server of ${id}` }]), /Commands of yours that still ran in the background[^\n]*\nbash-1: "the server of me"$/);
  assert.doesNotMatch(carriedFacts(session), /Commands of yours/);
  // The plugin itself gives only what this chat started and what still runs.
  const engine = { summarize: async () => ({ summary: [{ type: 'text', text: '## Primary Request and Intent\n- Build the shop, the cart comes first of all parts.' }] }) }, job = (id, owner, status) => ({ id, owner, status, label: id });
  const list = [job('own', 'me', 'running'), job('ending', 'me', 'stopping'), job('foreign', 'other', 'running'), job('over', 'me', 'done')];
  compaction({ compaction: engine, tokenMeter: { measure: () => ({ nodes: [], totalTokens: 0 }) }, get: name => (name === 'jobs' ? { list: () => list } : undefined) });
  assert.deepEqual((await engine.summarize({ messages: [], tools: [] }, { session })).summary.at(-1).text.match(/^\w+(?=: ")/gm), ['own', 'ending']);
});

test('a summary that was just made is not summarized again alone', async () => {
  const nodes = [{ seq: 1, tokens: 900 }, { seq: 2, tokens: 700 }], asked = [];
  const kinds = { 1: 'compact-checkpoint', 2: 'user' };
  const session = { requestHeader: () => ({ config: { provider: 'p', model: 'm' } }), eventAt: seq => ({ type: 'user/message', data: { source: { kind: kinds[seq] } } }) };
  let end = 1;
  const compaction = { compactIfNeeded(agent) { return this.compactRegion(1, end, agent); }, async compactRegion(...range) { asked.push(range.slice(0, 2)); return 'checkpoint'; } };
  guardPressureCompaction(compaction, { measure: () => ({ nodes, totalTokens: 9000 }) }, () => {});
  assert.equal(await compaction.compactIfNeeded({ session }, 'pressure'), null);
  assert.deepEqual(asked, []);
  end = 2;
  assert.equal(await compaction.compactIfNeeded({ session }, 'pressure'), 'checkpoint', 'with newer messages behind it it is');
  end = 1;
  assert.equal(await compaction.compactIfNeeded({ session }, 'context-overflow'), 'checkpoint', 'and a refused request keeps its recovery');
});

test('a summary request carries the tool list of the last chat request', async () => {
  const sent = [], tool = name => ({ name, description: name, parameters: {} }), tools = ['read', 'get_goal', 'update_goal', 'read_image', 'find_tools'].map(tool);
  const adapter = { modelOf: () => ({ contextWindow: 16384, maxTokens: 4096 }), async *streamWithSnapshot(options) { sent.push(options); yield { type: 'finish', reason: { kind: 'stop' } }; } };
  const llm = { adapters: new Map([['strata-local', { adapter }]]), prepareCall: async () => {}, resolveModelInfo: async () => ({ context: { contextWindow: 16384 } }),
    stream: options => adapter.streamWithSnapshot(options) };
  const listeners = {};
  apply({ llm, inject() {}, on: (name, fn) => { listeners[name] = fn; } });
  await llm.prepareCall({ provider: 'strata-local' });
  const base = { provider: 'strata-local', model: 'm', sessionId: 's', tools }, old = [system, user('start'), answer('ok')];
  const goal = { ...user('<goal_round>\nGo on.\n</goal_round>'), source: { kind: 'goal', goalId: 'g', revision: 1 } };
  const run = async stream => { for await (const _ of stream) { /* drain */ } return sent.at(-1).tools?.map(t => t.name); };
  const chatTools = await run(adapter.streamWithSnapshot({ ...base, messages: [...old, goal] }));
  assert.deepEqual(chatTools, ['read', 'read_image', 'find_tools', 'get_goal', 'update_goal']);
  const summary = { ...base, purpose: 'compaction', maxTokens: 1000, messages: [...old, user('Write a checkpoint.')] };
  assert.deepEqual(await run(llm.stream(summary)), chatTools);
  assert.deepEqual(await run(llm.stream({ ...summary, tools: undefined })), undefined, 'the second try without tools stays without tools');
  assert.deepEqual(await run(llm.stream({ ...summary, sessionId: 'other' })), chatTools.slice(0, 3), 'another chat does not get them');
  listeners['session/disposed']({ id: 's' });
  assert.deepEqual(await run(llm.stream(summary)), chatTools.slice(0, 3), 'nothing is kept of a closed chat');
  // The kept list also counts in the price: when only it does not fit beside the history, the summary goes without tools and not in pieces.
  const heavy = { ...base, sessionId: 'heavy', tools: [tool('read'), { ...tool('get_goal'), description: 'd'.repeat(20_000) }] }, long = [system, user('start'), answer('word '.repeat(8000))];
  assert.deepEqual(await run(adapter.streamWithSnapshot({ ...heavy, messages: [...long, goal] })), ['read', 'get_goal']);
  const before = sent.length;
  assert.equal(await run(llm.stream({ ...heavy, purpose: 'compaction', maxTokens: 1000, messages: [...long, user('Write a checkpoint.')] })), undefined);
  assert.equal(sent.length, before + 1);
});

function png(w, h) {
  const chunk = (type, data) => { const b = Buffer.alloc(12 + data.length); b.writeUInt32BE(data.length, 0); b.write(type, 4); data.copy(b, 8); b.writeUInt32BE(crc32(b.subarray(4, 8 + data.length)), 8 + data.length); return b; };
  const head = Buffer.alloc(13); head.writeUInt32BE(w, 0); head.writeUInt32BE(h, 4); head[8] = 8;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(Buffer.alloc((w + 1) * h))), chunk('IEND', Buffer.alloc(0))]);
}
const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
test('the real Harness: a chat with a picture goes on although every summary is cut, and the rule of its first message stays', { skip, timeout: 150_000 }, async t => {
  const window = 32768, worker = await startScriptedWorker({ window, charsPerToken: 3, chunkDelayMs: 1, cutSummaries: true });
  const dir = mkdtempSync(join(tmpdir(), 'strata-keeps-')), ws = join(dir, 'ws'); mkdirSync(ws);
  writeFileSync(join(ws, 'shot.png'), png(200, 100));
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: window, slots: 1, vision: true }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const send = async message => {
    const frames = [];
    await bridge.runTurn({ chatId: 'c', message, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) });
    assert.equal(frames.at(-1).type, 'done', `${message.slice(0, 40)}: ${JSON.stringify(frames.at(-1))}`);
  };
  await send('SCRIPT:call read_image {"file_path":"shot.png"}\nRULE never touch package.json.');
  assert.match(worker.requests.at(-1).raw, /image_url/, 'setup: the model got the picture');
  for (let i = 0; i < 10; i++) {
    await send(`SCRIPT:echo round${i} ${'q=0x1f ok;'.repeat(700)}`);
    if (i !== 2) continue;
    const frames = [], before = worker.requests.length;
    await bridge.compactCommand({ chatId: 'c', message: '/compact', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) });
    assert.ok(worker.requests.slice(before).some(r => r.summary), 'setup: /compact asked for a summary');
    assert.equal(frames.find(f => f.type === 'delta')?.key, FIT_TEXT.compactFailed);
    await send('SCRIPT:echo still here');
    assert.match(worker.requests.at(-1).raw, new RegExp(`round0 (?:q=0x1f ok;){700}`), 'a /compact that failed leaves the chat as it was');
  }
  const all = worker.requests, summaries = all.filter(r => r.summary);
  assert.ok(summaries.length >= 2, 'setup: summaries were asked for');
  for (const r of summaries.filter(r => r.toolNames.length)) assert.deepEqual(r.toolNames, all.slice(0, all.indexOf(r)).findLast(q => !q.summary && q.toolNames.length).toolNames);
  assert.match(all.at(-1).raw, /RULE never touch package\.json/);
  for (const r of summaries) assert.equal(/## Since the Last Checkpoint/.test(r.raw) && /is the checkpoint BEFORE this one/.test(r.raw) && !/it is a PRIOR checkpoint/.test(r.raw), /automatically generated checkpoint/.test(r.raw), 'the words of the Harness are the ones that are replaced');
  assert.ok(summaries.some(r => /## Since the Last Checkpoint/.test(r.raw)));
});
