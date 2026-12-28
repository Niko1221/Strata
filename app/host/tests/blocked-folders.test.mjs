/**
 * #5737: blocked folders (Settings -> Tools). Every tool call that names a file or folder inside one is refused by the approval gate, in
 * every mode, before anything runs; the reply says which folder; the person adds and removes folders in Settings.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { blockedForms, checkFolder, shortName } from '../server/agent/blocked-folders.mjs';
import { BLOCKED_REASON, blockedFolderIn, pathForm } from '../server/agent/closed-places.mjs';
import { apply } from '../server/agent/plugins/strata-gate.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { TurnProjector } from '../server/agent/events.mjs';

const win = folders => blockedForms(folders, { platform: 'win32', home: 'C:\\Users\\ana', realpath: p => p, short: p => (p === 'D:\\Private Files' ? 'D:\\PRIVAT~1' : null) });
const call = (name, args) => ({ name, arguments: args });

test('what the person enters: a drive, a folder on one, a share; anything else is refused in words', () => {
  assert.deepEqual(checkFolder('d:', 'win32'), { folder: 'D:\\' });
  assert.deepEqual(checkFolder(' "d:/Private Files/" ', 'win32'), { folder: 'D:\\Private Files' });
  assert.deepEqual(checkFolder('\\\\nas\\share\\x', 'win32'), { folder: '\\\\nas\\share\\x' });
  for (const bad of ['', 'Private', '..\\x', 'C', 'C:x']) assert.ok(checkFolder(bad, 'win32').error, bad);
  assert.deepEqual(checkFolder('/home/ana/secret/', 'linux'), { folder: '/home/ana/secret' });
  assert.ok(checkFolder('secret', 'linux').error);
});

test('the spellings that reach the same folder', () => {
  const [p] = win(['D:\\Private Files']);
  assert.deepEqual(p.shown, 'D:\\Private Files');
  for (const f of ['d:/private files', 'd:/privat~1', '/mnt/d/private files', '/d/private files']) assert.ok(p.forms.includes(f), f);
  const [h] = win(['C:\\Users\\ana\\Secret']);
  for (const f of ['c:/users/ana/secret', '~/secret', '%userprofile%/secret', '$env:userprofile/secret', '$home/secret']) assert.ok(h.forms.includes(f), f);
  const [d] = win(['E:\\']);
  assert.deepEqual(d.forms.sort(), ['/mnt/e', 'e:']);
  assert.equal(pathForm('C:\\Work\\..\\Private\\.\\a.txt'), 'c:/private/a.txt');
});

test('the short name is asked from Windows once for a file or folder, and again when another one stands there', t => {
  const dir = mkdtempSync(join(tmpdir(), 'short-')), f = join(dir, 'saved keys.json'); t.after(() => rmSync(dir, { recursive: true, force: true })); let n = 0, answer = 'C:\\A\\SAVEDK~1.JSO';
  const ask = () => shortName(f, () => (n++, { stdout: answer + '\r\n' }));
  ask(); assert.equal(ask(), answer); assert.equal(n, 1, 'not there yet: asked once');
  writeFileSync(f, '1'); ask(); assert.equal(ask(), answer); assert.equal(n, 2, 'made in between: asked again, once');
  mkdirSync(join(dir, 'x')); renameSync(f, join(dir, 'x', 'old')); writeFileSync(f, '2'); answer = 'C:\\A\\SAVEDK~2.JSO'; assert.equal(ask(), answer, 'another file under the name'); assert.equal(n, 3);
  answer = ''; const g = join(dir, 'x'); assert.equal(shortName(g, () => (n++, { stdout: '' })), null); shortName(g, () => (n++, { stdout: '' })); assert.equal(n, 5, 'no answer is not kept');
});

test('a folder on a share has no short name to ask for: no program is started for it', () => {
  let n = 0; assert.equal(shortName('\\\\127.0.0.1\\files\\private', () => (n++, { stdout: '' })), null); assert.equal(n, 0);
});

test('Windows path checks and 8.3 short-name lookup block illegal characters and cmd.exe injection', t => {
  for (const bad of ['D:\\Private") & echo PWNED', 'D:\\Private"&calc', '""D:\\Private""', 'D:\\Private*', 'D:\\Private<x>', 'D:\\Private|x', 'D:\\Private?', 'D:\\Private\n&calc', 'D:\\Private\r&calc', 'D:\\Private\0']) {
    assert.ok(checkFolder(bad, 'win32').error, bad);
    let n = 0;
    assert.equal(shortName(bad, () => (n++, { stdout: 'D:\\PWNED\r\n' })), null, bad);
    assert.equal(n, 0, 'cmd.exe must not be started for: ' + bad);
  }
  const seen = [];
  assert.equal(shortName('D:\\Private%TEMP%', (cmd, argv, opts) => { seen.push({ cmd, argv, opts }); return { stdout: 'D:\\PRIVAT~1\r\n' }; }), 'D:\\PRIVAT~1');
  assert.equal(seen.length, 1);
  assert.equal(seen[0].cmd, 'cmd.exe');
  assert.deepEqual(seen[0].argv, ['/d', '/c', 'for %I in ("%STRATA_SHORT_PATH%") do @echo %~sI']);
  assert.equal(seen[0].opts.env.STRATA_SHORT_PATH, 'D:\\Private%TEMP%');
  if (process.platform === 'win32') {
    const dir = mkdtempSync(join(tmpdir(), 'strata-short-sec-'));
    t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
    const spaces = join(dir, 'Private Files'); mkdirSync(spaces);
    const resolvedSpaces = shortName(spaces);
    assert.ok(resolvedSpaces && /^[A-Za-z]:\\/.test(resolvedSpaces), `expected drive path, got ${resolvedSpaces}`);
    const marker = join(dir, 'pwned.txt');
    for (const payload of [`D:\\Private") & echo X > "${marker}"`, `D:\\Private"&echo X > "${marker}"`]) {
      assert.equal(shortName(payload), null, payload);
    }
    assert.equal(existsSync(marker), false, 'injection payload must never create a file');
    for (const tricky of ['100%', 'Private%TEMP%', 'a & echo PWNED', 'a)&echo PWNED']) {
      const sub = join(dir, tricky);
      mkdirSync(sub);
      const out = shortName(sub);
      assert.ok(out && /^[A-Za-z]:\\/.test(out), `expected drive path for ${tricky}, got ${out}`);
      assert.notEqual(out, process.env.TEMP, `${tricky} must not expand %TEMP%`);
      assert.notEqual(out.trim(), 'PWNED', `${tricky} must not execute echo`);
    }
  }
});

test('a call that names a blocked folder in any argument is found; near misses are not', () => {
  const b = win(['D:\\Private Files', 'C:\\Users\\ana\\Secret', 'E:\\']);
  const hit = [
    call('read', { file_path: 'D:\\Private Files\\notes.txt' }),
    call('read', { file_path: 'd:/private files' }),
    call('pwsh', { command: 'Get-Content "D:\\PRIVAT~1\\a.txt"' }),
    call('bash', { command: 'cat /mnt/d/Private\\ Files/a.txt; cat "/mnt/d/private files/b"' }),
    call('pwsh', { command: 'dir $env:USERPROFILE\\Secret' }),
    call('bash', { command: 'ls ~/Secret' }),
    call('write', { path: 'C:\\Work\\..\\Users\\ana\\Secret\\x.md', content: 'x' }),
    call('mcp__custom-x__tool', { nested: { deep: ['E:\\movies'] } }),
    call('pwsh', { command: 'Set-Location E:' }),
  ];
  for (const c of hit) assert.ok(blockedFolderIn(c, b), JSON.stringify(c.arguments));
  const miss = [
    call('read', { file_path: 'D:\\Private Filesystem\\a' }),
    call('read', { file_path: 'D:\\Public\\a' }),
    call('pwsh', { command: 'Write-Output "he said: hello"' }),
    call('read', { file_path: 'C:\\Users\\ana\\Secrets.txt' }),
    call('pwsh', { command: 'Get-Date' }),
  ];
  for (const c of miss) assert.equal(blockedFolderIn(c, b), null, JSON.stringify(c.arguments));
  assert.equal(blockedFolderIn(hit[0], []), null, 'nothing blocked: nothing found');
});

test('the gate refuses it in every mode, helpers and run_code included, before the mode decides', async () => {
  const blocked = win(['D:\\Private Files']);
  for (const preset of ['strata-manual', 'strata-plan', 'strata-bypass']) {
    let handler = null;
    apply({ on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null },
            permissionPresets: { current: () => preset }, approval: { overrideOf: () => null } }, { blocked });
    let ran = false;
    const next = async () => { ran = true; return { kind: 'allow' }; };
    const session = { header: {}, append: () => {} };
    for (const name of ['read', 'run_code']) {
      const d = await handler({ name, arguments: { file_path: 'D:\\Private Files\\a.txt', code: 'open("D:/Private Files/a")' }, agent: { session } }, next);
      assert.equal(d.kind, 'deny', `${preset} ${name}`);
      assert.equal(d.reason, `${BLOCKED_REASON} (D:\\Private Files)`);
    }
    assert.equal(ran, false, `${preset}: nothing further decided or ran`);
    const ok = await handler({ name: 'read', arguments: { file_path: 'D:\\Public\\a.txt' }, agent: { session } }, next);
    assert.notEqual(ok.kind, 'deny', `${preset}: other folders as before`);
  }
});

test('Settings: add, refuse a non-path, keep no doubles, remove; the gate gets the spellings', () => {
  let saved = {};
  const tools = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: mkdtempSync(join(tmpdir(), 'strata-blocked-')), platform: 'win32' });
  assert.deepEqual(tools.view().blockedFolders, [], 'none by default');
  assert.deepEqual(tools.update({ blockedFolders: { add: 'd:/Private Files' } }).blockedFolders, ['D:\\Private Files']);
  assert.deepEqual(tools.update({ blockedFolders: { add: 'D:\\private files\\' } }).blockedFolders, ['D:\\Private Files'], 'the same folder once');
  assert.throws(() => tools.update({ blockedFolders: { add: 'Private' } }), /full path/);
  const forms = tools.profileView().blockedFolders;
  assert.equal(forms[0].shown, 'D:\\Private Files'); assert.ok(forms[0].forms.includes('d:/private files'));
  const gate = JSON.parse(buildProfile({ local: [], connections: [], tools: { ...tools.profileView(), off: new Set() } }).patch.split('\n').slice(1).join('\n'));
  assert.ok(JSON.stringify(gate).includes('"blocked":[{"shown":"D:\\\\Private Files"'), 'the gate is told');
  assert.deepEqual(tools.update({ blockedFolders: { remove: 'D:\\Private Files' } }).blockedFolders, []);
});

test('the reply says which folder was blocked, once, in the person\'s language', () => {
  const p = new TurnProjector({ startedAt: 0 });
  const ev = (type, data, seq) => ({ type: 'event', event: { type, seq, time: 1000, data } });
  p.consume(ev('tool/call', { callId: 'c1', name: 'read', arguments: JSON.stringify({ file_path: 'D:\\Private Files\\a' }) }, 1));
  const out = p.consume(ev('tool/result', { message: { toolCallId: 'c1', isError: true, content: [{ type: 'text', text: `Error: ${BLOCKED_REASON} (D:\\Private Files)` }] } }, 2));
  const line = out.filter(f => f.type === 'delta');
  assert.equal(line.length, 1);
  assert.deepEqual({ key: line[0].key, values: line[0].values, text: line[0].text },
    { key: 'Blocked: {0} is in your blocked folders (Settings → Tools).', values: ['D:\\Private Files'], text: '\n\nBlocked: D:\\Private Files is in your blocked folders (Settings → Tools).\n\n' });
});

test('a folder blocked while a session runs is closed from its next call on, and stays closed while the settings file cannot be read', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-blocknow-')), folder = join(dir, 'private'), settings = join(dir, 'custom-tools.json'); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 })); mkdirSync(folder);
  let handler = null; apply({ on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null }, permissionPresets: { current: () => 'strata-bypass' }, approval: { overrideOf: () => null } }, { blocked: [], settings });
  const read = async () => (await handler({ name: 'read', arguments: { file_path: join(folder, 'a.txt') }, agent: { session: { header: {}, append: () => {} } } }, async () => ({ kind: 'allow' }))).kind;
  assert.equal(await read(), 'allow'); writeFileSync(settings, JSON.stringify({ blocked: blockedForms([folder]) })); assert.equal(await read(), 'deny');
  writeFileSync(settings, '{"blocked": ['); assert.equal(await read(), 'deny', 'half written'); rmSync(settings); assert.equal(await read(), 'deny', 'gone for a moment');
});
