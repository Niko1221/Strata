// Pure-JS [ ] wildcard collision guard and AV-clean execution in strata-pwsh-command-v13 (#12270).
// Verifies colliding folder/file brackets are refused in JS BEFORE spawning any PowerShell process,
// and verifies host-side consoleText decoding handles OEM/ANSI bytes with zero PowerShell spawns.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { POWERSHELL, Patched, argv, shell, skip } from './helpers/shell-patch.mjs';
import { consoleText, decodeCodePage, readBytes } from '../server/agent/console-text.mjs';
import { PassThrough } from 'node:stream';

function rig(t, files = {}) {
  const s = shell(t, Patched), at = f => join(s.top, f), put = (f, bytes) => { mkdirSync(dirname(at(f)), { recursive: true }); writeFileSync(at(f), bytes); };
  for (const [f, bytes] of Object.entries(files)) put(f, bytes);
  return { ...s, at, put, bytes: f => readFileSync(at(f)), text: f => readFileSync(at(f), 'utf8').replace('\ufeff', '') };
}
const allFiles = s => Object.fromEntries(readdirSync(s.top, { recursive: true, withFileTypes: true }).filter(e => e.isFile()).map(e => [join(e.parentPath, e.name), readFileSync(join(e.parentPath, e.name), 'latin1')]));

test('pure-JS bracket guard blocks colliding workdir BEFORE spawning PowerShell and passes without a sibling', { skip }, async t => {
  const FOLDER = 'PowerShell takes the signs [ ] in the name of this folder for a pattern, and "shop 1" beside it fits that pattern, so a command could change the wrong folder. Nothing was run. The file tools work. Rename one of the two folders to run commands here.';
  const s = rig(t, { 'shop [1]/list.txt': 'own\r\n', 'shop [1]/only/x.txt': 'own\r\n', 'shop [1]/in [2]/x.txt': 'own\r\n', 'shop 1/list.txt': 'near\r\n', "it's `[3]/x.txt": 'own\r\n', 'y[1/x.txt': 'own\r\n', 'z]/x.txt': 'own\r\n' });
  const before = allFiles(s);
  let spawned = 0;
  const fakeCtx = { subprocess: { spawn: () => { spawned++; throw new Error('must not spawn'); } } };
  const exec = new Patched(fakeCtx, { pwshPath: { get: () => POWERSHELL } });
  for (const dir of ['shop [1]', 'shop [1]/only', 'shop [1]/in [2]']) {
    const handle = await exec.executeArgv({ command: 'Write-Output ran', workdir: join(s.top, dir), timeoutMs: 5000 }, []);
    const res = await handle.result();
    assert.equal(res.exitCode, 1);
    assert.equal(res.stdout.text, FOLDER);
  }
  assert.equal(spawned, 0, 'zero processes spawned when workdir collides');
  assert.deepEqual(allFiles(s), before);

  renameSync(join(s.top, 'shop 1'), join(s.top, 'other'));
  mkdirSync(join(s.top, 'shop [1]', 'in 2'));
  assert.equal(s.run("'ran'", join(s.top, 'shop [1]/in [2]')).out, FOLDER.replace('shop 1', 'in 2'));
  for (const dir of ['shop [1]', 'shop [1]/only', "it's `[3]", 'y[1', 'z]', 'shop [1]/in 2']) {
    const r = s.run('(Get-Location).ProviderPath', join(s.top, dir));
    assert.deepEqual([r.code, r.out, r.err], [0, join(s.top, dir), ''], dir);
  }
});

test('pure-JS bracket guard blocks colliding file arguments BEFORE spawning PowerShell while allowing -LiteralPath and non-colliding globs', { skip }, async t => {
  const s = rig(t, { 'app/[id]/page.tsx': 'own\r\n', 'app/i/page.tsx': 'near\r\n', 'app/i/only.tsx': 'near\r\n', 'c[1].txt': 'own\r\n', 'c1.txt': 'near\r\n', 'd1.txt': 'x\r\n', 'shop [1]/a.txt': 'own\r\n', 'shop 1/a.txt': 'near\r\n', 'lone/[slug]/p.txt': 'x\r\n' });
  const before = allFiles(s);
  const other = f => `PowerShell takes [ ] in a name for a pattern, and a name in this command also fits "${join(s.top, f)}". Nothing was run. Use -LiteralPath, or the file tools.`;
  let spawned = 0;
  const exec = new Patched({ subprocess: { spawn: () => { spawned++; throw new Error('must not spawn'); } } }, { pwshPath: { get: () => POWERSHELL } });
  for (const [c, f] of [
    ["Remove-Item 'app/[id]/page.tsx'", 'app/i/page.tsx'],
    ['Remove-Item "$PWD\\app\\[id]\\page.tsx"', 'app/i/page.tsx'],
    [`ri "${join(s.top, 'app/[id]/page.tsx')}"`, 'app/i/page.tsx'],
    ["Remove-Item `\n'app/[id]/only.tsx'", 'app/i/only.tsx'],
    ["'x' > c[1].txt", 'c1.txt'],
    ["$p = 'c[1].txt'; Remove-Item $p", 'c1.txt'],
    ["Get-Content 'c[1].txt'", 'c1.txt'],
    ["cd app; Remove-Item '[id]/page.tsx'", 'app/i/page.tsx'],
    ["cd 'shop [1]'; Remove-Item a.txt", 'shop 1'],
    ["Copy-Item -Destination d.txt -Path 'c[1].txt'", 'c1.txt'],
    ["Get-Item -LiteralPath d1.txt; Remove-Item 'c[1].txt'", 'c1.txt'],
  ]) {
    const handle = await exec.executeArgv({ command: "'ran'; " + c, workdir: s.top, timeoutMs: 5000 }, []);
    const res = await handle.result();
    assert.deepEqual([res.exitCode, res.stdout.text], [1, other(f)], c);
  }
  assert.equal(spawned, 0, 'zero processes spawned on colliding file arguments');
  assert.deepEqual(allFiles(s), before);

  // Non-colliding bracket path, real glob (d[0-9].txt), -LiteralPath, and here-string text still pass.
  const r = s.run("Get-Content 'd[0-9].txt'; Get-Content -LiteralPath 'c[1].txt'; @'\nRemove-Item 'shop [1]'\n'@ | Out-Null; [int]$n = @(1, 2)[1]; $n");
  assert.deepEqual([r.code, r.out, r.err], [0, 'x\nown\n2', '']);
});

test('host-side OEM/ANSI console decoding handles CP437, CP850, CP866, CP1252, and UTF-8 with zero PowerShell spawns', async () => {
  assert.equal(decodeCodePage(Buffer.from([0x47, 0x72, 0x94, 0xe1, 0x65]), 437), 'Gr\u00f6\u00dfe');
  assert.equal(decodeCodePage(Buffer.from([0x47, 0x72, 0x94, 0xe1, 0x65]), 850), 'Gr\u00f6\u00dfe');
  assert.equal(decodeCodePage(Buffer.from([0x66, 0xfc, 0x72]), 1252), 'f\u00fcr');
  assert.equal(decodeCodePage(Buffer.from([0x84, 0xae, 0xaa]), 866), '\u0414\u043e\u043a');
  const stream = new PassThrough();
  let captured = '';
  readBytes(stream, t => { captured += t; });
  const done = new Promise(r => stream.on('end', r));
  stream.end(Buffer.from([0x47, 0x72, 0x94, 0xe1, 0x65]));
  await done;
  assert.equal(consoleText(captured, { platform: 'win32', env: { STRATA_WIN32_OEMCP: '850', STRATA_WIN32_ACP: '1252' } }), 'Gr\u00f6\u00dfe');
});

test('command argv construction is fast even on pathological inputs', () => {
  const fill = c => c.repeat(32000 / c.length);
  for (const [name, c, dir] of [
    ['select', fill('select '), tmpdir()],
    ['here-strings', fill("@'\n"), 'C:\\shop [1]'],
    ['brackets', '('.repeat(16000) + ')'.repeat(16000), 'C:\\shop [1]'],
  ]) {
    let ms = Infinity;
    for (let i = 0; i < 5 && ms > 20; i++) {
      const t0 = performance.now();
      argv(Patched, c, dir, 'C:\\powershell.exe');
      ms = Math.min(ms, performance.now() - t0);
    }
    assert.ok(ms < 60, `${name} took ${Math.round(ms)} ms`);
  }
});
