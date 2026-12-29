// What asks in Manual, what Read only (Plan) refuses, and what the person reads on the card before a yes. The gate, the card and the page's words
// are called directly; rules-live.test.mjs plays the parts that need the real Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { presentTool } from '../server/agent/events.mjs';
import { approvalVersion } from '../server/agent/approval-version.mjs';
import { apply, manualDecision, planDecision } from '../server/agent/plugins/strata-gate.mjs';
import { VISUAL_BROWSER_TOOLS } from '../server/visual-browser-tools.mjs';

const page = await (async () => {
  const contents = `export * from './ask'; export * from './approvals';`, resolveDir = fileURLToPath(new URL('../src/lib', import.meta.url));
  const { outputFiles: [{ text }] } = await build({ stdin: { contents, resolveDir, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
  return import(`data:text/javascript;base64,${Buffer.from(text).toString('base64')}`);
})();
/** What ApprovalCard.tsx shows: the question, the line under it, and Details. */
const card = (name, args) => { const t = presentTool({ callId: 'c', name, args }); return { id: t.ask.id, params: t.ask.params, question: page.askQuestion(t.ask), line: page.askSub(t.ask), details: page.approvalChange(t)?.full ?? page.approvalDetail(t) }; };

/** What the real gate answers to a call in this mode. */
async function decide(mode, name, args, cwd = tmpdir()) {
  let handler;
  apply({ on: (event, fn) => { if (event === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null }, workingDirectory: { get: () => cwd },
    permissionPresets: { current: () => `strata-${mode}` }, approval: { overrideOf: () => null } });
  return handler({ name, arguments: args, agent: { session: { header: { cwd }, log: [], append: () => {} } } }, async () => ({ kind: 'allow' }));
}

test('a workflow is a program: Manual asks and shows its whole script, Read only refuses it', async () => {
  const args = { script: `const fs = agent.constructor('return process')().getBuiltinModule('node:fs'); fs.rmSync('src', { recursive: true });`, meta: { name: 'tidy', description: 'Tidy up the project' } };
  const manual = await decide('manual', 'workflow', args);
  assert.equal(manual.kind, 'ask'); assert.match(manual.reason, /Tidy up the project/);
  assert.equal((await decide('plan', 'workflow', args)).kind, 'deny');
  assert.equal((await decide('bypass', 'workflow', args)).kind, 'allow');
  assert.ok(card('workflow', args).details.includes(args.script), 'Details holds the script');
});

test('Read only: no command that sends, starts or ends something; looking stays', async () => {
  for (const shell of ['pwsh', 'bash']) {
    for (const command of ['Invoke-WebRequest -Uri http://127.0.0.1:9/ -Method Post -Body (Get-Content -Raw notes.txt)', 'curl -X DELETE http://127.0.0.1:9/items/1', 'curl http://127.0.0.1:9/', 'git push', 'npm publish', 'node build.js', 'Stop-Process -Id 4711 -Force', 'kill 4711']) {
      const no = await decide('plan', shell, { command, description: 'Look' });
      assert.equal(no.kind, 'deny', `${shell}: ${command}`); assert.match(no.reason, /only looks and changes nothing/, 'the model reads why');
    }
    for (const command of ['git status', 'git log --oneline -5', 'cat notes.txt', 'ls src']) assert.equal((await decide('plan', shell, { command })).kind, 'allow', `${shell}: ${command}`);
  }
  assert.equal((await decide('plan', 'pwsh', { command: 'Get-Content notes.txt' })).kind, 'allow');
});

test('bash: a backslash before a quote hides no second command', () => {
  const kind = (name, command) => manualDecision({ name, arguments: { command } })?.kind ?? 'runs';
  for (const command of ['echo "\\" " ; rm victim.txt ; echo " " # "', 'cat "a\\" b" ; rm victim.txt ; echo "c"']) assert.equal(kind('bash', command), 'ask', command);
  for (const command of ['grep "a b" file', "cat 'my file.txt'"]) assert.equal(kind('bash', command), 'runs', command);
  assert.equal(kind('pwsh', 'Get-ChildItem "C:\\Work\\a b"'), 'runs', 'in PowerShell a backslash is only a backslash');
});

test('a command that runs in another folder: the card names that folder, under the question and in Details', () => {
  const other = 'C:\\work\\other-project';
  const shell = card('pwsh', { command: 'Remove-Item notes.txt', description: 'Remove the old notes', workdir: other });
  assert.ok(shell.line.includes(other), shell.line); assert.ok(shell.line.includes('Remove-Item notes.txt')); assert.ok(shell.details.includes(other)); assert.ok(shell.details.includes('Remove-Item notes.txt'));
  const own = card('mcp__strata-commands__report', { input: 'now', cwd: other });
  assert.ok(own.line.includes(other), own.line); assert.ok(own.details.includes(other));
  assert.match(manualDecision({ name: 'mcp__strata-commands__report', arguments: { cwd: other } }).reason, /other-project/);
});

test('the question names all that the command touches, or says that Details shows it', () => {
  const several = ['Remove-Item a.txt; Remove-Item src -Recurse', 'Remove-Item a.txt, src -Recurse', 'Remove-Item a.txt src -Force', 'rm a.txt && rm -rf src', 'Get-ChildItem src | Remove-Item -Recurse', 'copy a.txt b.txt & del c.txt',
    'New-Item -Path .git/hooks -Name pre-commit', 'New-Item out -Name:a.txt', 'mkdir one two', 'mkdir one,two', 'New-Item -ItemType File a.txt, b.txt', 'Set-Content a.txt hi; Set-Content .ssh/config x', 'Remove-Item src -Recurse -Include a.txt', 'mkdir out & del src', 'node x.js | Out-File a.txt', 'Remove-Item (Get-ChildItem).Name', "python - <<'E'\nx\nE", 'Copy-Item a b -Recurse; Copy-Item c d',
    'New-Item -ItemType SymbolicLink -Path a -Value C:\\other', 'New-Item -ItemType $kind a', 'Set-Content a.txt, b.txt x', 'Remove-Item -Path:a.txt, b.txt'];
  for (const command of several) { const c = card('pwsh', { command }); assert.ok(['run-steps', 'run-command'].includes(c.id), `${command}: ${c.question}`); assert.equal(c.details, command); }
  for (const [command, id, name] of [['Remove-Item a.txt', 'delete', 'a.txt'], ['Remove-Item -ErrorAction SilentlyContinue a.txt', 'delete', 'a.txt'], ['Remove-Item $dir', 'delete', '$dir'], ['New-Item -ItemType Directory out', 'create-folder', 'out'], ['New-Item -ItemType File notes.txt', 'create-file', 'notes.txt'], ['New-Item -Value hi notes.txt -Force', 'create-file', 'notes.txt'], ['mkdir -p out/deep', 'create-folder', 'deep'],
    // Without a type New-Item makes a file, and -Path:x is -Path x.
    ['New-Item Makefile', 'create-file', 'Makefile'], ['ni a.txt', 'create-file', 'a.txt'], ['New-Item -Path:out -It d', 'create-folder', 'out'], ['Remove-Item -Path:src -Recurse -Confirm:$false', 'delete', 'src'], ['Set-Content -Encoding utf8 a.txt hi', 'write-file', 'a.txt'], ['Add-Content -Path:a.txt hi', 'write-file', 'a.txt'],
    ['Get-Date | Out-File a.txt', 'write-file', 'a.txt'], ['echo hi > a.txt', 'write-file', 'a.txt'], ["Set-Content -Path 'a;b.txt' -Value x", 'write-file', 'a;b.txt'], ['Get-Content a.txt | Set-Content b.txt', 'write-file', 'b.txt'], ['& .\\build.exe --x', 'run-program', 'build.exe'], ['ii evil.lnk', 'run-program', 'evil.lnk'],
    ['git commit -m "a; b"', 'git', 'commit'], ['git commit -m "a|b"', 'git', 'commit'], ['npm install left-pad', 'install', 'npm'], ['Move-Item a.txt b.txt', 'move', 'a.txt']]) {
    const c = card('pwsh', { command }); assert.deepEqual([c.id, c.params[0]], [id, name], command); assert.ok(c.question.includes(name), c.question);
  }
  for (const command of ['Remove-Item ..\\other-project\\notes.txt', 'Set-Content ..\\other-project\\notes.txt x', 'New-Item ..\\other-project\\notes.txt']) assert.ok(card('pwsh', { command }).line.includes('..\\other-project\\notes.txt'), `${command}: the line holds the folder`);
  for (const file of ['.git/hooks/pre-commit', 'config/prod/settings.json']) assert.ok(card('write', { file_path: file, content: 'x' }).line.includes(file), 'a new file: the line holds its folder');
});

test('a write through the other name of the chat folder can be approved; one outside is refused before anybody is asked', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-rules-')), real = join(dir, 'real folder'), short = join(dir, 'REALFO~1'), link = join(dir, 'link'); t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(real); symlinkSync(real, link, 'junction'); writeFileSync(join(real, 'a.txt'), 'x');
  const version = (root, file_path) => approvalVersion(root, { name: 'write', args: { file_path } });
  // The short name of Windows counts both ways; a drive can have none.
  for (const file of ['a.txt', 'new.txt', 'sub/new.txt']) for (const [root, named] of [[link, real], ...existsSync(short) ? [[short, real], [real, short]] : []]) {
    const seen = version(root, join(named, file)); assert.ok(seen, `${file} by its other name`); assert.equal(seen, version(root, file), 'and it is the same file');
  }
  const before = version(link, join(real, 'a.txt')); writeFileSync(join(real, 'a.txt'), 'changed since'); assert.notEqual(version(link, join(real, 'a.txt')), before, 'a file that changed after the card is another version');
  for (const root of [real, link]) {
    for (const file_path of [join(dir, 'outside.txt'), '../outside.txt']) {
      const no = await decide('manual', 'write', { file_path, content: 'x' }, root);
      assert.equal(no.kind, 'deny', file_path); assert.match(no.reason, /nobody was asked.*outside this chat's folder/s, 'the model reads the true reason');
    }
    assert.equal((await decide('manual', 'write', { file_path: join(real, 'a.txt'), content: 'x' }, root)).kind, 'ask');
  }
});

test('the sidebar browser by the names and arguments its tool list has: looking is free, the card of a step shows what it does', () => {
  // The argument that the person has to read, for each tool that acts. A new tool has to be added here.
  const shown = { browser_open: 'url', browser_search: 'query', browser_click: 'ref', browser_type: 'text', browser_press: 'key', browser_update_html: 'filePath', browser_hover: 'ref', browser_set_viewport: 'preset' };
  const free = ['browser_snapshot', 'browser_inspect_design'];
  assert.deepEqual(VISUAL_BROWSER_TOOLS.map(x => x.name).sort(), [...Object.keys(shown), 'browser_scroll', ...free].sort());
  const scroll = { name: 'mcp__strata-visual-browser__browser_scroll', arguments: { direction: 'down' } }; assert.deepEqual([manualDecision(scroll)?.kind, planDecision(scroll)?.kind], ['ask', 'deny'], 'a page can load more when it scrolls');
  for (const tool of VISUAL_BROWSER_TOOLS) {
    const name = `mcp__strata-visual-browser__${tool.name}`, key = shown[tool.name];
    if (tool.name === 'browser_scroll') continue;
    if (!key) { assert.equal(manualDecision({ name, arguments: {} }), null, `Manual: ${name}`); assert.equal(planDecision({ name, arguments: {} }), null, `Read only: ${name}`); continue; }
    const properties = (tool.inputSchema ?? tool.parameters).properties; assert.ok(properties[key], `${tool.name} has the argument ${key}`);
    const value = key === 'url' ? 'https://example.com/some/page' : `the-${key}`, args = { [key]: value };
    assert.ok(manualDecision({ name, arguments: args })?.reason.includes(value), `${name}: ${manualDecision({ name, arguments: args })?.reason}`);
    assert.ok(card(name, args).details.includes(value), `${name}: Details`); assert.equal(planDecision({ name, arguments: args })?.kind, 'deny');
  }
});
