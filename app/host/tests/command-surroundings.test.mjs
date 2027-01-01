// What a command of the assistant or of the person finds around it: the folder of the chat, a Python that can print every sign, and npm.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import { runCommand } from '../server/agent/custom-command-run.mjs';
import { agentEnvironment } from '../server/agent/harness-runtime.mjs';
import { Patched, argv as patchedArgv } from './helpers/shell-patch.mjs';

const POWERSHELL = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'), skip = !existsSync(POWERSHELL) && 'Windows PowerShell 5.1 is only on Windows';
const folder = t => { const dir = mkdtempSync(join(tmpdir(), 'strata-around-')); t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5 })); return dir; };
const python = ['python', 'python3'].find(p => spawnSync(p, ['--version'], { windowsHide: true }).status === 0);

test('an own command of the person in "shop [1]" works there, not in the neighbour "shop 1"', { skip }, async t => {
  const top = folder(t); for (const name of ['shop [1]', 'shop 1']) { mkdirSync(join(top, name)); writeFileSync(join(top, name, 'who.txt'), name); }
  assert.deepEqual(await runCommand({ command: 'Get-Content who.txt', cwd: join(top, 'shop [1]'), shell: 'powershell' }), { ok: true, text: 'shop [1]' });
});

test('Python prints a check mark, also from a Python that Python started; what the person has set is kept', { skip: !python && 'no Python here' }, t => {
  const dir = folder(t); writeFileSync(join(dir, 'in.py'), "print('\\u2713 inner')\n");
  writeFileSync(join(dir, 'out.py'), "import subprocess, sys\nprint('\\u2713 outer')\nprint(subprocess.run([sys.executable, '-B', 'in.py'], capture_output=True, text=True, check=True).stdout.strip())\n");
  const r = spawnSync(python, ['-B', 'out.py'], { cwd: dir, env: agentEnvironment(process.env), encoding: 'utf8', windowsHide: true });
  assert.deepEqual([r.status, r.stdout.replaceAll('\r', '').trim()], [0, '\u2713 outer\n\u2713 inner'], r.stderr);
  const mine = agentEnvironment({ PYTHONUTF8: '0', PYTHONIOENCODING: 'latin-1' }); assert.deepEqual([mine.PYTHONUTF8, mine.PYTHONIOENCODING], ['0', 'latin-1']);
});

// A fresh Windows refuses scripts (`Restricted`), and we never inject global `PSExecutionPolicyPreference: 'Bypass'` (#12270).
// Instead, Harness v13 routes `npm` through cmd.exe so `npm.cmd` runs cleanly without spawning PowerShell or touching ExecutionPolicy.
test('npm runs on a Windows that refuses scripts without injecting ExecutionPolicy Bypass', { skip }, t => {
  const bin = folder(t); writeFileSync(join(bin, 'npm.cmd'), '@echo 11.6.2\r\n'); writeFileSync(join(bin, 'npm.ps1'), 'Write-Output "ps1-blocked"\r\n');
  const env = { PSExecutionPolicyPreference: 'Restricted', ...agentEnvironment({ ...process.env, PATH: bin + delimiter + process.env.PATH }) };
  assert.equal(env.PSExecutionPolicyPreference, 'Restricted', 'agentEnvironment never overrides ExecutionPolicy to Bypass');
  const cmdLine = patchedArgv(Patched, 'npm --version', bin, POWERSHELL, { env });
  assert.match(cmdLine[0], /cmd\.exe$/i, 'npm fast-path runs via cmd.exe instead of powershell.exe');
  const r = spawnSync(cmdLine[0], cmdLine.slice(1), { cwd: bin, env, encoding: 'utf8', windowsHide: true });
  assert.deepEqual([r.status, r.stdout.trim()], [0, '11.6.2'], r.stderr);
});
