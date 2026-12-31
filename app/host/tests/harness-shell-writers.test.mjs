// Regression tests for strata-pwsh-command-v13 (#12270): verifies zero fileless cmdlet shadowing
// and verifies Direct-Exec / cmd.exe / Git Bash routing decisions.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tmpdir } from 'node:os';
import { POWERSHELL, Patched, argv, environment } from './helpers/shell-patch.mjs';

test('v13 removes the STRATA_SHELL fileless stager and cmdlet shadowing completely', () => {
  const env = environment(Patched, POWERSHELL);
  assert.equal('STRATA_SHELL' in env, false, 'STRATA_SHELL env stager is deleted');
  assert.equal('PSExecutionPolicyPreference' in env, false, 'no ExecutionPolicy Bypass in env');
  assert.equal(env.PYTHONUTF8, '1');
});

test('v13 routes standard developer CLI commands away from powershell.exe on Windows', { skip: process.platform !== 'win32' && 'Windows fast-path routing' }, () => {
  const wd = tmpdir();
  for (const cmd of ['git status', 'node -v', 'python --version']) {
    const line = argv(Patched, cmd, wd, POWERSHELL);
    assert.doesNotMatch(line[0], /powershell\.exe$/i, `${cmd} must not spawn powershell.exe`);
  }
  for (const cmd of ['npm run build', 'npx vite --version', 'dir /b', 'git status && git diff --stat']) {
    const line = argv(Patched, cmd, wd, POWERSHELL);
    assert.match(line[0], /cmd\.exe$/i, `${cmd} routes via cmd.exe`);
  }
  for (const cmd of ['Get-ChildItem | Where-Object { $_.Length -gt 0 }', '$x = 1; Write-Output $x', 'Set-Content a.txt hi']) {
    const line = argv(Patched, cmd, wd, POWERSHELL);
    assert.equal(line[0], POWERSHELL, `${cmd} still routes to PowerShell`);
  }
});
