// Every goal of the running app starts from a saved version and ends in one: the real host, the real Harness, the real saves, a scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, HANG, READ, finish, lab, skip, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, edit = (file_path, old_string, new_string) => ['edit', { file_path, old_string, new_string }];
let host = null; const up = () => (host ??= lab().then(L => L.start())); test.after(async () => { if (host) await (await host).close(); });
const ADD = "import test from 'node:test'; import assert from 'node:assert'; import { add } from './add.mjs'; test('adds', () => assert.equal(add(1, 2), 3));", code = op => `export const add = (a, b) => a ${op} b;\n`, project = { 'add.test.mjs': ADD, 'add.mjs': code('-') };
const get = async (L, id, more = '') => (await L.get(`/api/goal/versions?chatId=${id}${more}`)), back = async (L, chatId, n, click) => L.post('/api/goal/back', { chatId, n, at: (await get(L, chatId)).at, click });

test('green: a repaired project is "Proved", its version, its row and its change stand together', opt, async () => {
  const L = await up(), { P, run, row } = await L.run('green', 'green: repair add\ncheck: node --test add.test.mjs', [['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a + b'), finish()], project);
  assert.equal(run.state, 'done'); assert.deepEqual([row.state, row.label, row.n], ['reached', 'proved', 1], row.why); assert.equal(run.at, 1);
  const v = await get(L, 'green'); assert.deepEqual([v.start, v.goals[0].back, v.goals[0].files, v.replaced], [0, true, ['add.mjs'], []]); assert.match((await get(L, 'green', '&goal=1')).text, /-export const add = \(a, b\) => a - b;\n\+export const add = \(a, b\) => a \+ b;/);
  // back to the start, the same click twice, and undo
  assert.equal((await back(L, 'green', 0, 'k1')).body.ok, true); assert.equal(P.file('add.mjs'), code('-').trim()); P.put('mine.txt', 'typed'); assert.equal((await back(L, 'green', 0, 'k1')).body.again, true);
  assert.equal((await get(L, 'green')).goals[0].gone, true); assert.equal((await back(L, 'green', -1, 'k2')).body.ok, true); assert.deepEqual([P.file('add.mjs'), P.file('mine.txt'), (await get(L, 'green')).goals[0].gone], [code('+').trim(), 'typed', false]);
});

test('second: a try that ends with the same failure goes back, the second one may read its change and reaches the goal', opt, async () => {
  const L = await up(); let read = null; const { P, run, row, asked } = await L.run('second', 'second: repair add\ncheck: node --test add.test.mjs', (k, api) => {
    const card = api.messages.map(m => (typeof m.content === 'string' ? m.content : m.content?.map(p => p.text ?? '').join(' ') ?? '')).join('\n'), at = /They are in (\S+\.diff)/.exec(card)?.[1];
    if (!at) return [['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a * b'), write('junk.txt', 'junk')][k] ?? finish();
    if (k === 1) read = api.messages.at(-1).content; return [['read', { file_path: at }], ['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a + b')][k] ?? finish();
  }, project);
  assert.equal(run.state, 'done', run.why); assert.deepEqual([row.state, row.label, row.n], ['reached', 'proved', 1]); assert.equal(P.file('junk.txt'), null); assert.match(JSON.stringify(read), /a \* b/); assert.match(asked.map(x => x.rec.raw).join(), /The try before did not reach the goal/);
  assert.deepEqual(readdirSync(join(L.root, 'data/goal-changes')), []);
});

test('twice: both tries fail, the folder is as before but for what the person typed, and the next goal has its turn', opt, async () => {
  const L = await up(); L.play(/^next:/, [write('b.txt', 'b'), finish()]); let typed = false;
  const { P, run } = await L.run('twice', '1. twice: repair add\n   check: node --test add.test.mjs\n2. next: write b.txt\n   check: node -e "process.exit(require(\'fs\').existsSync(\'b.txt\')?0:1)"', k => {
    if (k === 2 && !typed) { typed = true; P2().put('mine.txt', 'typed during the goal'); } return [['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a * b')][k] ?? (k === 2 ? READ : finish()); }, project);
  function P2() { return L.pages.at(-1); }
  assert.equal(run.state, 'done', run.why); assert.deepEqual(run.rows.map(r => [r.state, r.end, r.n]), [['parked', 'same-failure', null], ['reached', null, 1]]); assert.ok(run.rows[0].aside < -1000);
  assert.deepEqual([P.file('add.mjs'), P.file('mine.txt'), P.file('b.txt')], [code('-').trim(), 'typed during the goal', 'b']);
  const v = await get(L, 'twice'); assert.deepEqual([v.at, v.goals[0].retry, v.undo], [1, true, false]); assert.equal((await back(L, 'twice', -1)).status, 409, 'the app went back, not the person: no Undo'); assert.deepEqual(v.replaced.map(r => r.path), ['add.mjs']); P.put('add.mjs', 'typed'); assert.equal((await L.post('/api/goal/bring', { chatId: 'twice', text: v.replaced[0].id })).body.ok, true); assert.equal((await get(L, 'twice')).replaced.length, 1); P.put('add.mjs', code('-').trim()); assert.equal((await back(L, 'twice', 0)).status, 200); assert.equal(P.file('b.txt'), null); const m = await get(L, 'twice'); assert.ok(m.replaced.length > 1, JSON.stringify(m));
  assert.match((await get(L, 'twice', '&text=' + v.replaced[0].id)).text, /a \* b/); assert.equal((await L.post('/api/goal/bring', { chatId: 'twice', text: v.replaced[0].id })).body.ok, true); assert.equal(P.file('add.mjs'), code('*').trim());
});

test('stuck: what does no harm stays as a version, a bent test goes back', opt, async () => {
  const L = await up(), stuck = finish('stuck', 'I need the key.');
  const a = await L.run('stuck', 'stuck: use the key\ncheck: node --test add.test.mjs', [write('part.mjs', 'export const part = 1;'), stuck], project); assert.deepEqual([a.row.state, a.row.n, a.P.file('part.mjs') !== null], ['kept', 1, true], a.row.why);
  const b = await L.run('bent', 'bent: use the key\ncheck: node --test add.test.mjs', [['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a + b', 'a * b'), ['read', { file_path: 'add.test.mjs' }], edit('add.test.mjs', '2), 3', '2), 2'), stuck], { ...project, 'add.mjs': code('+') });
  assert.deepEqual([b.row.state, b.row.n, b.P.file('add.mjs'), b.P.file('add.test.mjs')], ['parked', null, code('+').trim(), ADD]); assert.ok(b.row.aside < -1000);
});

test('long: the place of a long output that the app names can be read, although it lies outside the project', opt, async () => {
  let at = null; const { asked, row } = await (await up()).run('long', 'long: repair add\ncheck: node --test add.test.mjs', (k, api) => { if (k === 1) at = /Whole output: (.+?\.txt)/.exec(JSON.parse(JSON.stringify(api.messages.at(-1).content)))?.[1]; return [[process.platform === 'win32' ? 'pwsh' : 'bash', { command: 'node long.mjs', description: 'long' }], ['read', { file_path: at }], ['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a + b'), finish()][k]; }, { ...project, 'long.mjs': "for (let i = 0; i < 9000; i++) console.log('line ' + i + ' of a long output');" });
  assert.ok(at, asked[1].last.slice(-600)); assert.match(asked[2].last, /line 1 of a long output/); assert.equal(row.label, 'proved');
});

test('outside: a goal opens no file outside its project', opt, async () => {
  const { asked, row } = await (await up()).run('out', 'out: read above\ncheck: node --test add.test.mjs', [['read', { file_path: '../ws-green/add.mjs' }], ['glob', { pattern: '../**/*.mjs' }], ['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a + b'), finish()], project);
  assert.match(asked[1].last, /outside the project/); assert.match(asked[2].last, /outside the project/); assert.equal(row.label, 'proved');
});

test('repair: the person broke an earlier check; it is repaired before the next goal begins, whose try is unused', opt, async () => {
  const L = await up(); L.play(/^Make this check pass again/, [READ, write('a.txt', 1), finish()]); const first = await L.run('fix', 'fix: one\ncheck: node t.mjs 1', (k, api) => (/Goal: fix: next/.test(api.rec.raw) ? [write('b.txt', 1), finish()][k] : [READ, write('a.txt', 1), finish()][k]));
  assert.equal(first.row.label, 'proved'); first.P.put('a.txt', 0); await first.P.send('/goal fix: next\ncheck: node -e "process.exit(require(\'fs\').existsSync(\'b.txt\')?0:1)"'); const run = await L.rests('fix'), from = L.asked.slice(first.asked.length);
  assert.equal(run.state, 'done', run.why); assert.deepEqual(run.rows.map(r => [r.seq, r.by, r.state, r.n]), [[1, 'person', 'reached', 1], [2, 'person', 'reached', 3], [3, 'repair', 'reached', 2]]); assert.deepEqual([first.P.file('a.txt'), first.P.file('b.txt')], ['1', '1']); assert.deepEqual(L.asked.filter(x => /^(?:fix: next|Make)/.test(x.goal)).map(x => x.goal.slice(0, 4)), ['Make', 'Make', 'Make', 'fix:', 'fix:']); assert.ok(from.length);
});

test('beside: the chat runs a command while the goal works, and writes a file from a folder below while a command of the goal runs; the goal fails, both files stay', opt, async () => {
  const run = (...a) => [SHELL, { command: ['node', ...a].join(' '), description: 'a command' }];
  const L = await up(), files = { 'a.txt': '0', 't.mjs': CHECK, 'hold.mjs': HOLD, 'web/x.txt': 'x' }; let P = null, said = null;
  L.talk = api => (api.messages.at(-1).role === 'tool' ? api.say('TALK ok') : api.call(...(api.messages.some(m => JSON.stringify(m).includes('CHAT run')) ? run('hold.mjs', 'chat.txt', '../go-chat') : write('b.txt', 'of the chat below'))));
  L.play(/^beside:/, async k => { if (k === 1) await until(() => P.file('chat.txt'), 'the command of the chat runs'); if (k === 2 && said) { P.put('../go-chat', 1); await said; said = null; } return [READ, run('hold.mjs', 'junk.txt'), run('hold.mjs', 'b.txt', '../go-goal')][k] ?? finish(); });
  P = await L.open('beside', { files }); const same = await L.open('same', { folder: P.folder }), below = await L.open('below', { folder: join(P.folder, 'web') }); await P.send('/goal beside: later\ncheck: node t.mjs 9'); said = same.send('CHAT run');
  await until(() => P.file('b.txt'), 'the command of the goal runs'); assert.match((await below.send('please write')).text, /TALK ok/); assert.equal(P.file('web/b.txt'), 'of the chat below'); P.put('../go-goal', 1);
  const { rows } = await L.rests('beside'); L.talk = null; assert.equal(rows[0].state, 'parked', rows[0].why); assert.deepEqual(['chat.txt', 'web/b.txt', 'junk.txt', 'b.txt'].map(P.file), ['made', 'of the chat below', null, null]);
});

const HOLD = "import { existsSync, writeFileSync } from 'node:fs'; const [f, go] = process.argv.slice(2); writeFileSync(f, 'made'); const end = Date.now() + 90000; while (go && !existsSync(go) && Date.now() < end) await new Promise(r => setTimeout(r, 50));", SHELL = process.platform === 'win32' ? 'pwsh' : 'bash';

test('helper: a helper of the chat, and a chat whose folder lies above, write while a command of the goal runs; the goal fails, their files stay', opt, async () => {
  const L = await up(); L.play(/^helper:/, k => [READ, [SHELL, { command: 'node hold.mjs junk.txt ../go-helper', description: 'a command' }]][k] ?? finish());
  L.talk = api => { const all = JSON.stringify(api.messages), last = api.messages.at(-1).role === 'tool'; if (/CHAT above/.test(all)) return last ? api.say('ABOVE ok') : api.call('write', { file_path: 'ws-helper/above.txt', content: 'of the chat above' }); if (/HELPER writes/.test(all) && !/CHAT please/.test(all)) return last ? api.say('REPORT written') : api.call('write', { file_path: 'letter.txt', content: 'of the helper' }); return /"role":"tool"/.test(all) ? api.say('CHAT ok') : api.call('subagent', { description: 'Letter', prompt: 'HELPER writes the letter' }); };
  const P = await L.open('helper', { files: { 'a.txt': '0', 't.mjs': CHECK, 'hold.mjs': HOLD } }), above = await L.open('above', { folder: L.root }); await P.send('/goal helper: later\ncheck: node t.mjs 9'); await until(() => P.file('junk.txt'), 'the command of the goal runs');
  const said = P.send('CHAT please'); assert.match((await above.send('CHAT above')).text, /ABOVE ok/); await until(() => P.file('letter.txt'), 'the letter'); await said; P.put('../go-helper', 1); const { rows } = await L.rests('helper'); L.talk = null; assert.equal(rows[0].state, 'parked', rows[0].why); assert.deepEqual(['letter.txt', 'above.txt', 'junk.txt'].map(P.file), ['of the helper', 'of the chat above', null]);
});

test('serve: a goal with a command in the background is paused; what the person types then is his, the goal goes on to its end, and the versions work, also after a clear', opt, async () => {
  for (const clear of [false, true]) {
    const L = await up(), id = clear ? 'serve2' : 'serve'; let go = false; const from = L.hung; L.play(new RegExp('^' + id + ':'), k => (go ? finish() : [READ, [SHELL, { command: 'node hold.mjs junk.txt ../never', description: 'a server', run_in_background: true }]][k] ?? HANG)); const P = await L.open(id, { files: { 'a.txt': '0', 't.mjs': CHECK, 'hold.mjs': HOLD } });
    await P.send(`/goal ${id}: later\ncheck: node t.mjs 9`); await until(() => P.file('junk.txt') && L.hung > from, 'the server runs'); await P.send(clear ? '/goal clear' : '/goal pause'); if (clear) await until(async () => !(await L.goal(id)), 'cleared'); else await until(async () => (await L.goal(id)).run.state === 'paused', 'paused'); await new Promise(r => setTimeout(r, 1500)); P.put('letter.txt', 'typed in the pause'); go = true;
    if (!clear) { await P.send('/goal resume'); const { rows } = await L.rests(id); assert.equal(rows[0].state, 'parked', rows[0].why); assert.deepEqual([P.file('letter.txt'), P.file('junk.txt')], ['typed in the pause', null]); }
    const { status, body } = await back(L, id, 0); assert.equal(status, 200, JSON.stringify(body)); assert.deepEqual([P.file('letter.txt'), P.file('junk.txt')], ['typed in the pause', null]);
  }
});

test('talk: the chat of the person changes a file in the folder while a goal works; the goal fails, the file stays', opt, async () => {
  const L = await up(); let hold = true; L.play(/^talk:/, k => [READ, write('a.txt', 5), hold ? HANG : 'x', finish('stuck', 'I need the key.')][Math.min(k, 3)]); L.talk = api => (api.messages.at(-1).role === 'tool' ? api.say('TALK ok') : api.call('write', { file_path: 'chat.txt', content: 'of the chat' }));
  const P = await L.open('talk', { files: { 'a.txt': '0', 't.mjs': CHECK } }); await P.send('/goal talk: later\ncheck: node t.mjs 9'); await until(() => L.hung, 'the goal works'); assert.match((await P.send('CHAT write')).text, /TALK ok/); assert.equal(P.file('chat.txt'), 'of the chat');
  hold = false; await L.post('/api/goal/pause', { chatId: 'talk' }); await L.rests('talk'); await P.send('/goal resume'); const run = await L.rests('talk'); assert.ok(['kept', 'parked'].includes(run.rows[0].state), run.why); const r = await back(L, 'talk', 0); assert.equal(r.status, 200, JSON.stringify(r)); assert.deepEqual([P.file('a.txt'), P.file('chat.txt')], ['0', 'of the chat']); L.talk = null;
});

test('blocked: what the person saves in a folder that he has blocked, during a try that fails, does not reach the model through the change of that try', opt, async () => {
  const L = await up(); let read = null, refused = null, P = null; P = await L.open('blk', { files: { ...project, 'privat/notes.txt': 'old' } }); const tools = body => fetch(L.base + '/api/agent/tools', { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ blockedFolders: body }) }), privat = join(P.folder, 'privat');
  assert.equal((await tools({ add: privat })).status, 200); try {
    L.play(/^blk:/, (k, api) => {
      const card = api.messages.map(m => (typeof m.content === 'string' ? m.content : m.content?.map(p => p.text ?? '').join(' ') ?? '')).join('\n'), at = /They are in (\S+\.diff)/.exec(card)?.[1], last = JSON.stringify(api.messages.at(-1).content);
      if (!at) { if (k === 1) refused = last; return [['read', { file_path: 'privat/notes.txt' }], ['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a * b'), [process.platform === 'win32' ? 'pwsh' : 'bash', { command: 'node save.mjs', description: 'save' }]][k] ?? finish(); }
      if (k === 1) read = last; return [['read', { file_path: at }], ['read', { file_path: 'add.mjs' }], edit('add.mjs', 'a - b', 'a + b')][k] ?? finish();
    }); P.put('save.mjs', "import { writeFileSync } from 'node:fs'; writeFileSync('priv' + 'at/notes.txt', 'HIS ' + 'SECRET WORDS');");      // it stands for him: he saves while a command of the goal runs
    await P.send('/goal blk: repair add\ncheck: node --test add.test.mjs'); const run = await L.rests('blk'); assert.deepEqual([run.rows[0].state, run.rows[0].label], ['reached', 'proved'], run.rows[0].why);
    assert.match(refused, /blocked/); assert.match(read, /a \* b/); assert.match(read, /blocked are left out/); assert.equal(L.model.requests.filter(r => r.raw.includes('HIS SECRET WORDS')).length, 0);
  } finally { await tools({ remove: privat }); }
});
