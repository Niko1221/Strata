/** Item 2: an approval card asks in plain words; the exact command stays in the card's Details. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { askFor } from '../server/agent/ask.mjs';
import { TurnProjector } from '../server/agent/events.mjs';

const sh = command => askFor('pwsh', { command });
const ev = (type, data, seq = 1, time = 1000) => ({ type: 'event', event: { type, seq, time, data } });

test('opening a folder is asked as opening that folder, with the common ones by name', () => {
  assert.deepEqual(sh('Start-Process explorer.exe -ArgumentList "C:\\Users\\Ana\\Documents"').id, 'open-known-folder');
  assert.deepEqual(sh('Start-Process explorer.exe -ArgumentList "C:\\Users\\Ana\\Documents"').params, ['Documents']);
  assert.deepEqual(sh('explorer.exe C:\\Users\\Ana\\Downloads').params, ['Downloads']);
  assert.deepEqual(sh('Start-Process explorer.exe C:\\work\\Reports'), { id: 'open-folder', params: ['Reports'], why: 'opens-window', detail: 'C:\\work\\Reports' });
  assert.equal(sh('Invoke-Item C:\\work\\plan.pdf').id, 'open-file');
  assert.equal(sh('explorer.exe').id, 'open-explorer');
});

test('running a program, deleting, creating and copying are named for what they are', () => {
  assert.deepEqual(sh('Start-Process "C:\\Users\\Ana\\Downloads\\setup.exe" -ArgumentList /S').params, ['setup.exe']);
  assert.equal(sh('Start-Process "C:\\Users\\Ana\\Downloads\\setup.exe" -ArgumentList /S').id, 'run-program');
  assert.deepEqual(sh('Remove-Item C:\\tmp\\old.txt -Force'), { id: 'delete', params: ['old.txt'], why: 'delete-why', detail: 'C:\\tmp\\old.txt' });
  assert.equal(sh('rm -rf build').id, 'delete');
  assert.equal(sh('New-Item -ItemType File -Path C:\\Users\\Ana\\Desktop\\notes.txt').id, 'create-file');
  assert.equal(sh('mkdir C:\\work\\out').id, 'create-folder');
  for (const [command, id] of [['Copy-Item -Destination D:\\backup -Path a.txt', 'copy'], ['Move-Item -Dest D:\\backup -LiteralPath a.txt -Force', 'move'], ['mv -t D:\\backup a.txt', 'move'], ['Move-Item a.txt D:\\backup', 'move'], ['Rename-Item -NewName D:\\backup -Path a.txt', 'rename']]) { const x = sh(command); assert.deepEqual([x.id, x.params, x.detail], [id, ['a.txt'], 'a.txt → D:\\backup'], command); }
  assert.equal(sh('Copy-Item a.txt b.txt').id, 'copy');
  assert.equal(sh('Get-Date | Out-File C:\\x\\a.txt').id, 'write-file');
  assert.equal(sh('echo hi > notes.txt').params[0], 'notes.txt');
  assert.deepEqual(sh('git push origin main'), { id: 'git', params: ['push'], why: 'changes-repo' });
  assert.equal(sh('npm install left-pad').id, 'install');
  assert.equal(sh('python build.py').id, 'run-script');
});

test('files the agent writes or edits, and the tools that are not commands', () => {
  assert.deepEqual(askFor('write', { file_path: 'C:/Users/Ana/Desktop/notes.txt' }), { id: 'create-file', params: ['notes.txt'], why: 'replaces-if-exists', detail: 'C:/Users/Ana/Desktop/notes.txt' });
  assert.equal(askFor('edit', { file_path: 'C:/a/b.md' }).id, 'change-file');
  assert.equal(askFor('job_kill', {}).id, 'stop-task');
  assert.deepEqual(askFor('web_fetch', { url: 'https://example.com/a?b=1' }).params, ['example.com']);
  assert.deepEqual(askFor('mcp__github__create_issue', {}).params, ['github / create_issue']);
});

test('what it cannot read it does not pretend to: a generic question, with the model\'s own description when there is one', () => {
  assert.deepEqual(sh('foo --bar'), { id: 'run-command', params: [], why: 'run-command-why' });
  assert.equal(askFor('pwsh', { command: 'foo --bar' }, 'Rebuild the index').detail, 'Rebuild the index');
  assert.equal(sh('Get-Date; Remove-Item x.txt').id, 'run-steps', 'two different steps are said to be steps');
});

test('the card carries the question, and the exact command stays in its arguments for Details', () => {
  const p = new TurnProjector({ startedAt: 0 });
  const card = p.consume(ev('tool/call', { callId: 'a1', name: 'pwsh', arguments: JSON.stringify({ command: 'Start-Process explorer.exe -ArgumentList "C:\\Users\\Ana\\Documents"', description: 'Open Documents' }) }))[0].tool;
  assert.equal(card.ask.id, 'open-known-folder'); assert.deepEqual(card.ask.params, ['Documents']);
  assert.match(card.preview, /Start-Process explorer\.exe/, 'the command is still sent for the Details disclosure');
});

test('a command that appends does not say that it replaces the file', () => {
  for (const command of ['Add-Content -Path one.txt -Value hello', "Add-Content one.txt 'a > b'", 'Get-Date | Add-Content one.txt', 'echo hi >> one.txt', 'Get-Date | Out-File one.txt -Append', 'Get-Date | Tee-Object one.txt -Append', 'echo hi >> one.txt 2>$null', 'Add-Content one.txt hi 2>$null', 'Get-Date | Out-File one.txt -Append 2>$null', 'Add-Content one.txt hi > $null', 'Out-File one.txt -Append:$true -InputObject x', 'echo hi >> one.txt 2>/dev/null'])
    assert.deepEqual([sh(command).id, sh(command).params[0], sh(command).why], ['write-file', 'one.txt', 'adds-to-file'], command);
  for (const command of ['Set-Content one.txt hello', 'Set-Content one.txt "x >> y"', 'Set-Content one.txt x -AsByteStream', 'echo hi > one.txt', 'Get-Date | Out-File one.txt', 'cat a.txt > one.txt 2>> log.txt',
    'Set-Content one.txt hi 2>$null', 'Out-File one.txt -Append:$false -InputObject x', 'Set-Content one.txt Add-Content', 'Set-Content -Path one.txt -Value -append'])
    assert.deepEqual([sh(command).params[0], sh(command).why], ['one.txt', 'replaces-if-exists'], command);
  assert.equal(sh('echo hi > "my notes.txt"').params[0], 'my notes.txt');
  assert.equal(sh('node -p "2 > 1"').id, 'run-command', 'a > inside quotes writes no file');
  assert.equal(sh('mytool --all 2>$null').id, 'run-command', 'output that is thrown away writes no file');
  assert.equal(sh("Set-Content one.txt 'x 2>$null'").params[0], 'one.txt');
  assert.equal(sh('echo hi > $nullable').params[0], '$nullable', 'another variable is a file');
});

test('what a command does with its errors changes nothing about the question', () => {
  for (const [plain, id] of [['npm test', 'run-command'], ['npm install left-pad', 'install'], ['git commit -m x', 'git'], ['node build.mjs', 'run-script'], ['Remove-Item a.txt', 'delete'], ['Remove-Item -Recurse dist', 'delete'], ['mkdir out', 'create-folder'], ['Copy-Item a.txt b.txt', 'copy'], ['echo hi > one.txt', 'write-file'], ['echo hi >> one.txt', 'write-file']]) {
    assert.equal(sh(plain).id, id, plain);
    for (const end of [' 2>&1', ' 2>$null', ' *>$null', ' > /dev/null 2>&1', ' 2> $null', ' -ErrorAction SilentlyContinue', ' -Force -ea 0', ' -ErrorAction:Ignore']) if (!end.includes('> /') || id !== 'write-file') assert.deepEqual(sh(plain + end), sh(plain), plain + end);
  }
  assert.deepEqual(sh('Set-Content -ErrorAction Stop one.txt hi').params, ['one.txt']);
  // What is really a second step, a second thing to delete, a file or a text stays that.
  assert.equal(sh('npm test 2>&1; Remove-Item a.txt').params[0], 2);
  assert.equal(sh('npm test 2>&1 & del a.txt').params[0], 2);
  assert.equal(sh('Remove-Item a.txt b.txt 2>$null').id, 'run-command');
  assert.equal(sh('npm test > /dev/null.txt').params[0], 'null.txt');
  assert.equal(sh('npm test 2>&1 > log.txt').params[0], 'log.txt');
  assert.deepEqual(sh("Remove-Item 'a 2>&1.txt'").params, ['a 2>&1.txt']);
  assert.deepEqual(sh('Remove-Item report2>$null').params, ['report2'], 'a digit that ends a name belongs to the name');
});

test('the page has a sentence for every reason and every question the host names', async () => {
  const { outputFiles: [{ text }] } = await build({ entryPoints: ['src/lib/ask.ts'], bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
  const page = await import(`data:text/javascript;base64,${Buffer.from(text).toString('base64')}`), host = readFileSync(new URL('../server/agent/ask.mjs', import.meta.url), 'utf8');
  const named = key => [...new Set([...host.matchAll(new RegExp(`\\b${key}: ([^,}]+)`, 'g'))].flatMap(m => [...m[1].matchAll(/'([a-z]+(?:-[a-z]+)*)'/g)].map(q => q[1])))];
  assert.ok(named('why').includes('adds-to-file') && named('why').includes('replaces-if-exists'));
  for (const why of named('why')) assert.ok(page.askSub({ id: 'x', why }), why);
  for (const id of named('id')) if (id !== 'use-other') assert.notEqual(page.askQuestion({ id, params: ['a'] }), page.askQuestion({ id: 'use-other', params: ['a'] }), id);
});
