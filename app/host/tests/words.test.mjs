// Every sentence the app writes is shown in the person's language: the work log, buttons, the app's own sentences in a reply (kept in English
// with their keys, so an old chat reads right in every language), the summaries of plan steps, the end of a goal, refusals and errors.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge, goalEnding } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { createChatStore } from '../server/chat-store.mjs';
import { createChatRecovery } from '../server/chat-recovery.mjs';
import { stepSummary } from '../server/agent/plan.mjs';
import { rig, until, words as shown } from './helpers/goals-rig.mjs';
import { line, says } from '../server/agent/say.mjs';
import { plainEngineError, plainUpdateError } from '../server/update-messages.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), LANGS = ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const built = await build({ stdin: { contents: "export * from './src/lib/i18n'; export * from './src/lib/app-lines'; export { stepWords, summarizeWorkLog } from './src/lib/work-log';", resolveDir: root }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
const { tr, setTranslationLanguage, loadCatalog, inWords, sayLines, readLines, stepWords, summarizeWorkLog } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
for (const l of LANGS) await loadCatalog(l);
const inEvery = async run => { try { for (const l of LANGS) { await setTranslationLanguage(l); await run(l); } } finally { await setTranslationLanguage('en'); } };
// These hold a text that went through tr() or plainFailureText() when it was set.
const translatedBefore = new Set(['Chat.tsx: problem', 'ChatVersions.tsx: problem', 'ContextOptimizerSetting.tsx: error', 'GoalPage.tsx: problem', 'QuestionCard.tsx: problem', 'SettingsStorage.tsx: reason', 'SettingsUpdates.tsx: reason', 'SubagentRow.tsx: problem']);
const locales = join(root, 'src/locales'), entries = new Set(readdirSync(locales).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(join(locales, f), 'utf8')))));

test('the work log shows each step in the person\'s language, without the dots', async () => {
  const said = ['Working on the goal…', 'Writing the answer…', 'Working out the next step…', 'Saving to memory…', 'Checking saved memory…'];
  await inEvery(l => {
    const { steps } = summarizeWorkLog([...said, 'Thinking…'].map((text, i) => ({ text, at: i * 1000 })), false);
    steps.slice(0, said.length).forEach((step, i) => {
      assert.equal(stepWords(step), tr(said[i]).replace(/(?:\.{2,}|…)+$/, ''), l);
      assert.notEqual(tr(said[i]), said[i], `${l}: ${said[i]}`); assert.doesNotMatch(stepWords(step), /goal|answer|step|memory|…$/, l);
    });
    assert.equal(stepWords(steps.at(-1)), tr('Thought'));
  });
});

test('"Wrap lines" is a whole sentence of its own, not "{0} lines"', async () => {
  await inEvery(l => { assert.notEqual(tr('Wrap lines'), 'Wrap lines', l); assert.doesNotMatch(tr('Wrap lines'), /Wrap/, l); });
});

test('sentences the host joins are each translated; a text of somebody else stays whole', async () => {
  const errors = ['x', 'another update is already running', 'is serving', 'did not start correctly', 'offline', 'timed out', 'disk is full', 'could not be unpacked', 'no package', 'trusts no update key', 'signature'];
  const engine = ['x', 'another update is already running', 'is serving', 'engine in use', 'something is using it', 'not installed', 'cannot run'];
  const joined = [...errors.flatMap(raw => ['engine', 'Strata'].map(s => plainUpdateError(new Error(raw), s).message)), ...['switch', 'delete'].flatMap(a => engine.map(raw => plainEngineError(new Error(raw), a).message))];
  await inEvery(l => {
    for (const text of joined) { assert.notEqual(tr(text), text, `${l}: ${text}`); assert.doesNotMatch(tr(text).replace(/Update (?:engine|Strata)/g, ''), /\b(the|your|again|Settings|later|and|was)\b/, `${l}: ${text}`); }
    for (const own of ['The engine did not stop. My cat did.', 'v1.2 is out. See notes.']) assert.equal(tr(own), own, l);
  });
});

test('a turn that ended because the model went silent says why in the person\'s language', async () => {
  const code = readFileSync(join(root, 'server/agent/agent-bridge.mjs'), 'utf8').replaceAll('\r\n', '\n'), said = [...code.matchAll(/turn\.stallNote = ([^\n]+);\n/g)].map(m => new Function('mins', 'turn', `return ${m[1]}`));
  assert.equal(said.length, 2);
  await inEvery(l => {
    for (const note of said) for (const mins of [1, 3]) for (const turn of [{}, { goalRun: true }, { goalRun: true, goalCall: {} }]) { const text = note(mins, turn), words = tr(text); assert.notEqual(words, text, `${l}: ${text}`); assert.doesNotMatch(words, /\b(?:the|ended|kept|goes|again|could|paused)\b/, `${l}: ${words}`); if (/3/.test(text)) assert.match(words, /3/); }
  });
});

test('a pattern with a few letters does not take another sentence apart', async () => {
  await inEvery(l => { for (const s of ['The rest of the file is gone.', 'Some line of nobody knows what', 'That old thing was not found.', 'The file a/b.txt was not found.', 'Some old part of it is not installed.']) assert.equal(tr(s), s, l); for (const s of ['pytest is not installed.', 'my tools/run.exe was not found.', 'C:/Program Files/a.exe was not found.']) assert.notEqual(tr(s), s, l); assert.notEqual(tr('3 of 4'), '3 of 4', l); if (l !== 'zh' && l !== 'ja') assert.notEqual(tr('1.2 GB of 4 GB'), '1.2 GB of 4 GB', l); });
});

test('a sentence that sends the person to a page or a button calls it by the name that stands there', async () => {
  const names = { word443: ['Serving'], word626: ['Settings', 'About'], fx10: ['Read pictures', 'About'], et98: ['Details'], word483: ['Models', 'Engines'], word484: ['Models', 'Engines'], word655: ['Details'], word079: ['Resume agents'], word185: ['Read pictures', 'Read pictures with this model'], word299: ['Read pictures'], s1686: ['Models'], word495: ['Models'], s9036: ['Models'], modes05: ['Stop'], et02: ['About'], et05: ['About'], et22: ['About'], et31: ['Settings', 'About'], et32: ['Settings', 'About'], et33: ['Settings', 'About'], et45: ['Settings', 'About'], et47: ['Settings', 'About'] };
  const english = Object.assign({}, ...readdirSync(locales).filter(f => /(^|-)en\.json$/.test(f)).map(f => JSON.parse(readFileSync(join(locales, f), 'utf8'))));
  await inEvery(l => { for (const [key, all] of Object.entries(names)) for (const name of all) { assert.ok(english[key].includes(name), key); if (name === 'Settings' && l === 'ru') continue; assert.ok(tr(english[key], ['{0}']).toLowerCase().includes(tr(name).toLowerCase()), `${l} ${key}: ${tr(name)}: ${tr(english[key])}`); } });
  for (const key of ['s1686', 'word495', 's9036']) assert.doesNotMatch(english[key], /& load/, 'files are missing: the button is called Repair & load, Resume & load or something else then, so no name of it is right');
});

test('a whole sentence inside tr() on the page has its own entry', () => {
  const known = new Set([...entries].map(e => e.replace(/&(?:apos|#39);/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&'))), left = [];
  for (const f of readdirSync(join(root, 'src'), { recursive: true }).filter(f => /\.tsx?$/.test(f))) for (const m of readFileSync(join(root, 'src', f), 'utf8').matchAll(/\btr\(\s*(?:'((?:[^'\\]|\\['"])*)'|"((?:[^"\\]|\\['"])*)")/g)) { const said = (m[1] ?? m[2]).replace(/\\(.)/g, '$1').trim(); if (/[a-z] [a-z]/.test(said) && !known.has(said)) left.push(`${f}: ${said}`); }
  assert.deepEqual(left, []);
});

test('a goal has one word in each language, the one on its bar and in Settings', () => {
  const read = l => Object.assign({}, ...readdirSync(locales).filter(f => new RegExp(`(^|-)${l}\\.json$`).test(f)).map(f => JSON.parse(readFileSync(join(locales, f), 'utf8')))), en = read('en');
  for (const [l, other] of [['pt', /objetivo/i], ['he', /(?<![א-ת])[ולהבכמש]{0,3}יעד(?:ים|י)?(?![א-ת])/], ['de', /\bZielvorgabe|Programmierassistent/]]) assert.deepEqual(Object.entries(read(l)).filter(([key, v]) => /\bgoals?\b|coding assistant/i.test(en[key]) && other.test(v)).map(x => `${l} ${x.join(': ')}`), []);
});

test('the sentences about goals and damaged files speak to the person in one way, and have one word for a chat and a check', () => {
  const other = { es: /\b(?:usted|suyos?|puede volver|Elija|Escriba|Ciérrelo|Inténtelo|inténtelo|Espere|vuelva a|sus? (?:reglas|claves|texto)|Abra|abra|cárguelo|compártalos|pida)\b|\b[Ss]i guardó/, zh: /您/, he: /(?<![א-ת])(?:נסה|(?:סגור|בחר|כתוב) (?:את|אותה)|שינית|שלך)(?![א-ת])/, fr: /\bdiscussion/i, ja: /^確認(?:は|:)/ };
  for (const [l, re] of Object.entries(other)) assert.deepEqual(['', 'words-', 'dmg-', 'tools-'].flatMap(f => Object.entries(JSON.parse(readFileSync(join(locales, `${f}${l}.json`), 'utf8')))).filter(([key, v]) => /^(?:goal|dmg|modes|s9036)/.test(key) && re.test(v)).map(x => x.join(': ')), [], l);
});

test('every sentence word001 to word711 is said by a source: one that goes takes its ten entries along', () => {
  const plain = s => s.replace(/\\u([0-9a-f]{4})/gi, (_, h) => String.fromCharCode(parseInt(h, 16))).replace(/\\(['"`])/g, '$1').replace(/\u00a0/g, ' ').replace(/[’‘]/g, "'").replace(/\s+/g, ' '), text = [];
  const walk = dir => { for (const e of readdirSync(dir, { withFileTypes: true })) if (e.isDirectory()) { if (!['node_modules', 'locales'].includes(e.name)) walk(join(dir, e.name)); } else if (/\.(?:mjs|tsx?)$/.test(e.name)) text.push(plain(readFileSync(join(dir, e.name), 'utf8'))); };
  for (const dir of ['src', 'server']) walk(join(root, dir)); const all = text.join('\n');
  const joined = new Set(['word294', 'word658', 'word659', 'word701', 'word705']);   // from pieces in the source, or in older chats
  const dead = Object.entries(JSON.parse(readFileSync(join(locales, 'words-en.json'), 'utf8'))).filter(([key, s]) => /^word\d/.test(key) && !joined.has(key) && !all.includes(plain(s).split(/\{\d+\}/).map(x => x.trim()).sort((a, b) => b.length - a.length)[0]));
  assert.deepEqual(dead.map(([key, s]) => `${key}: ${s}`), []);
});

test('a message of the server is drawn in the person\'s language: no component shows such a field as it came', () => {
  const raw = [];
  for (const dir of ['components', 'screens']) for (const f of readdirSync(join(root, 'src', dir)).filter(f => f.endsWith('.tsx'))) for (const m of readFileSync(join(root, 'src', dir, f), 'utf8').matchAll(/<(?:p|span|small|strong)\b[^<>]*>\s?\{([^{}<>]*\.(?:error|notice|summary)|error|problem|reason)\}<\//g)) if (!/\btr\(/.test(m[1])) raw.push(`${f}: ${m[1]}`);
  assert.deepEqual(raw.filter(x => !translatedBefore.has(x)), []);
});

test('a reply keeps the app\'s sentences in English with their keys and shows them in any language; the same words of the model stay', async () => {
  const why = line('its replies kept reaching the length limit while writing {0}, so that write did not happen', 'pagoda.html');
  const end = goalEnding({ phase: 'paused' }, why), frame = says(end, { mark: '*' });
  assert.equal(frame.text, '\n\n*The goal is paused: its replies kept reaching the length limit while writing pagoda.html, so that write did not happen. Type /goal resume to go on.*');
  const model = 'I would say: The goal is complete. ', done = says(goalEnding({ phase: 'complete' }), { mark: '*' });
  const old = JSON.parse(JSON.stringify({ role: 'assistant', content: model + done.text + frame.text, appLines: [...readLines(done), ...readLines(frame)], blocks: [{ kind: 'text', text: model + done.text }, { kind: 'group', id: 'g' }, { kind: 'text', text: frame.text }] }));
  assert.equal(inWords(old), old, 'English needs nothing');
  await inEvery(l => {
    const m = inWords(old);
    assert.ok(m.content.startsWith(model), l); assert.doesNotMatch(m.content.slice(model.length), /goal is|replies|write/, l); assert.match(m.content, /pagoda\.html/);
    assert.equal(m.blocks.filter(b => b.kind === 'text').map(b => b.text).join(''), m.content, l);
    assert.equal(old.content, model + done.text + frame.text, 'the chat itself is not changed');
  });
});

test('the summary of a step names what was written in the person\'s language', async () => {
  const said = [], summary = stepSummary([{ verb: 'Wrote a file', target: 'a.html' }, { verb: 'Changed a file', target: 'site/b.css' }], '', said);
  assert.ok(said.length, summary);
  await inEvery(l => { const words = sayLines(summary, said); assert.match(words, /a\.html/); assert.match(words, /b\.css/); assert.doesNotMatch(words, /Wrote|Changed/, l); });
});

test('a step that wrote several files with long names: every part of its summary is translated', async () => {
  for (const verb of ['Wrote', 'Created', 'Renamed']) {
    const said = [], summary = stepSummary([1, 2, 3, 4].map(n => ({ verb: verb + ' a file', target: `site/${n}-a-very-long-name-of-a-file-with-many-words-in-it-${n}.html` })), '', said);
    await inEvery(l => { const words = sayLines(summary, said); assert.match(words, /1-a-very/); assert.match(words, /3-a-very/); assert.doesNotMatch(words, /Wrote|Created|Renamed|and more/, `${l}: ${words}`); });
  }
});

test('the model said the same words before: the last part of a reply keeps its first letters, and what the model wrote stays', async () => {
  const done = says(goalEnding({ phase: 'complete' }), { mark: '*' }), first = `Checked. ${done.said[0].text}\n\n`, last = 'Here is the result: all green.';
  const m = { role: 'assistant', content: first + last + done.text, finalTextAt: first.length, appLines: done.said, blocks: [{ kind: 'text', text: first }, { kind: 'group', id: 'g' }, { kind: 'text', text: last + done.text }] };
  // a line of the app in the first part moves the border
  const early = says([line('Trying once more.')]), n = { role: 'assistant', content: early.text + '\n\n' + last + done.text, finalTextAt: early.text.length + 2, appLines: [...early.said, ...done.said] };
  await inEvery(l => {
    const w = inWords(m);
    assert.equal(w.content.slice(0, w.finalTextAt), first, l); assert.ok(w.content.slice(w.finalTextAt).startsWith(last), l);
    assert.equal(w.blocks[0].text, first, l); assert.equal(w.blocks[0].text + w.blocks[2].text, w.content, l);
    const v = inWords(n); assert.ok(v.content.slice(v.finalTextAt).startsWith(last), l); assert.doesNotMatch(v.content, /Trying/, l);
  });
});

test('a chat read back after a closed page has the keys, and a lost attempt takes its own away', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'words-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  const store = createChatStore({ dir, onSaved: (...a) => recovery.saved(...a) }), recovery = createChatRecovery(store.root), kept = says([line('The assistant says the goal is done.')], { mark: '*' });
  await store.save('c1', JSON.stringify({ id: 'c1', title: 'T', messages: [{ id: 'u', role: 'user', content: 'x' }, { id: 'a', role: 'assistant', content: '', requestId: 'r1', streaming: true }] }));
  const journal = recovery.begin('c1', 'r1');
  journal.frame({ type: 'delta', text: 'Lost half.' }); journal.frame({ type: 'delta', ...says([line('The plan stopped.')]) });
  journal.frame({ type: 'resync', replace: true, content: 'Work.', reasoning: '', said: [] });
  journal.frame({ type: 'delta', ...kept }); journal.frame({ type: 'done' });
  await recovery.drain();
  const frames = await createChatRecovery(store.root).replay('c1', 'r1', async id => JSON.parse(await store.read(id))?.session);
  const sync = frames.find(f => f.type === 'resync');
  assert.equal(sync.content, 'Work.' + kept.text); assert.deepEqual(sync.said, kept.said);
});

/** Sentences of the agent's server files that reach the person: refusals, errors and lines with a key. */
function spoken(dir) {
  const out = [], text = '(?:\'((?:[^\'\\\\\\n]|\\\\.)+)\'|"((?:[^"\\\\\\n]|\\\\.)+)")';
  const marks = [`\\b(?:line|keyed|sentence)\\(${text}`, `\\bkey: ${text}`, `new AgentUnavailable\\(${text}`, `\\beffect: ${text}`];
  for (const f of readdirSync(dir, { recursive: true }).filter(f => /\.mjs$/.test(f) && !/^goal-|^check-runner|^project-saves|^plugins/.test(f))) {
    const code = readFileSync(join(dir, f), 'utf8');
    for (const mark of /^(?:children|events)\.mjs$/.test(f) ? [...marks, `(?:return|\\?|:) ${text}(?=;| :)`] : marks) for (const m of code.matchAll(new RegExp(mark, 'g'))) { const s = (m[1] ?? m[2]).replace(/\\(.)/g, '$1').trim(); if (/[a-z]{2}/.test(s) && (/ /.test(s) || /[.…]$/.test(s))) out.push([f, s]); }
  }
  return out;
}
test('every sentence of the coding assistant\'s host has its own entry in the word list', () => {
  const all = spoken(join(root, 'server/agent'));
  assert.ok(all.length > 60, String(all.length));
  assert.deepEqual(all.filter(([, s]) => !entries.has(s)).map(x => x.join(': ')), []);
});

test('the words of tool cards and of the work log have entries of their own, so no pattern takes them apart', async () => {
  const text = '(?:\'((?:[^\'\\\\\\n]|\\\\.)*)\'|"((?:[^"\\\\\\n]|\\\\.)*)")', words = new Set(), take = (code, re) => { for (const m of code.matchAll(new RegExp(re, 'g'))) for (let i = 1; i < m.length; i += 2) words.add((m[i] ?? m[i + 1]).replace(/\\(.)/g, '$1')); };
  const events = readFileSync(join(root, 'server/agent/events.mjs'), 'utf8'), log = readFileSync(join(root, 'src/lib/work-log.ts'), 'utf8');
  take(events, `\\[${text}, ${text}, ${text}\\]`);   // while it runs, when it worked, when it failed
  assert.ok(words.size > 125, String(words.size));
  take(events, `=> \\[${text}`); take(log, `isLiveLast \\? ${text} : ${text}`); take(readFileSync(join(root, 'server/inference.mjs'), 'utf8'), `\\beffect: ${text}`);
  for (const old of ['Read your message', 'Wrote answer', '{0} — started']) words.add(old);   // the first two stand in older chats
  assert.deepEqual([...words].filter(w => w && !entries.has(w)), []);
  await inEvery(l => { for (const w of ['Removed from memory', 'Saved to memory', 'Wrote answer', 'Thought']) assert.doesNotMatch(tr(w), /memory|answer|Thought/, `${l}: ${tr(w)}`); });
});

const HARNESS = process.env.STRATA_HARNESS_DIR, skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
test('a plan as a goal: summaries of steps, lines and the closing sentence all carry keys', { skip, timeout: 120_000 }, async t => {
  const worker = await startScriptedWorker({}), dir = mkdtempSync(join(tmpdir(), 'words-run-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const local = [{ id: 'inst-1', label: 'Scripted', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 2 }];
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => local, connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const frames = [], base = { chatId: 'w1', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) };
  await bridge.planCommand({ ...base, line: 'SCRIPT:planreply' }); const plan = bridge.planState('w1');
  bridge.planControl({ chatId: 'w1', planId: plan.id, action: 'edit', steps: ['Paint the gate SCRIPT:goalstep'] });
  frames.length = 0; await bridge.planGoal({ ...base, planId: plan.id, requestId: 'req-words-1' });
  const step = bridge.planState('w1').steps[0];
  assert.equal(step.summary, 'Reported done. No tool ran, so nothing was checked.'); assert.equal(step.said[0].text, step.summary);
  const own = frames.filter(f => f.type === 'delta' && /every step is done|— done/.test(f.text));
  assert.equal(own.length, 2, JSON.stringify(own));
  await inEvery(l => {
    assert.doesNotMatch(sayLines(step.summary, readLines(step)), /Reported|nothing/, l);
    for (const f of own) assert.doesNotMatch(sayLines(f.text, readLines(f)), /— done|every step/, l);
  });
  // a page that connects again gets the text with the same keys
  const again = []; bridge.attach({ chatId: 'w1', requestId: 'req-words-1', onFrame: f => again.push(f) });
  const back = again.find(f => f.type === 'resync');
  const watched = list => list.reduce((s, f) => f.type === 'resync' ? f.content : f.type === 'delta' ? s + (f.completedStepFor ? '\n\n' : f.text) : s, '');
  assert.equal(watched(again), watched(frames), 'and the whole text that a page which stayed has, the lines of the app once');
  assert.ok(back.said.some(s => s.key === 'The assistant says every step is done. {0} of {1} were not checked.'), JSON.stringify(back));
});

test('a connection that breaks in the second step: the page gets the keys of what the app said before', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t), plan = await r.plan('w2', 'P', ['Paint the gate SCRIPT:goalstep', 'Paint the door SCRIPT:droponce d']), run = r.say('w2', { plan: plan.id }); await run.done;
  const back = run.out.find(f => f.type === 'resync' && f.replace);
  assert.ok(back, 'the attempt was replaced'); assert.ok(back.said?.some(s => s.key === '{0} — done'), JSON.stringify(back.said));
});

test('a Stop during the closing words of a step whose goal is complete: the step is done and its summary has its key', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t), plan = await r.plan('w3', 'P', ['Paint the gate SCRIPT:slowend g', 'Paint the door SCRIPT:goalstep']), run = r.say('w3', { plan: plan.id });
  await until(() => shown(run.out).includes('w5 '), 'the closing words', 60_000); await r.stop('w3'); await run.done;
  const [step] = r.bridge.planState('w3').steps;
  assert.equal(step.state, 'done'); assert.deepEqual(step.said?.map(s => s.key), ['Reported done. No tool ran, so nothing was checked.']);
});
