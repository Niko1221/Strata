import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_PROTECTED_NAMES, isSelfTerminationCommand } from '../server/agent/self-guard.mjs';
import { selfTerminationDecision } from '../server/agent/plugins/strata-gate.mjs';

const OPTS = { hostPid: 4321, parentPid: 1234, enginePids: [9876, 555] };

test('blocks direct Windows and POSIX image-name kills against Strata processes', () => {
  for (const cmd of [
    'taskkill /F /IM strata.exe',
    'taskkill /im "strata-desktop.exe" /t /f',
    'Stop-Process -Name strata-glimmer -Force',
    'Stop-Process -Name "strata*"',
    'spps strata-vision',
    'tskill strata-q4-lite',
    'pkill -f strata-hy4-gguf',
    'killall -9 strata-nemochonk',
    'wmic process where "name=\'strata.exe\'" delete',
    'Get-CimInstance Win32_Process | Where-Object {$_.Name -eq "strata-desktop.exe"} | Invoke-CimMethod -MethodName Terminate',
  ]) {
    const res = isSelfTerminationCommand(cmd, OPTS);
    assert.equal(res.blocked, true, `expected blocked: ${cmd}`);
    assert.ok(res.reason && res.reason.includes('Nothing ran.'), `missing clear refusal: ${cmd}`);
    assert.ok(res.matched, `missing matched token: ${cmd}`);
  }
  assert.ok(DEFAULT_PROTECTED_NAMES.includes('strata-desktop'));
  assert.ok(DEFAULT_PROTECTED_NAMES.includes('strata-glimmer'));
});

test('blocks exact protected PIDs without false-positiving prefix-overlapping PIDs', () => {
  for (const cmd of [
    'taskkill /F /PID 4321',
    'Stop-Process -Id 1234 -Force',
    'kill -9 9876',
    'kill -s TERM 555',
    'echo done && taskkill /PID:9876',
  ]) {
    const res = isSelfTerminationCommand(cmd, OPTS);
    assert.equal(res.blocked, true, `expected blocked PID: ${cmd}`);
  }

  for (const cmd of [
    'taskkill /F /PID 43210',
    'Stop-Process -Id 12345',
    'kill -9 5550',
    'kill 999999',
  ]) {
    const res = isSelfTerminationCommand(cmd, OPTS);
    assert.equal(res.blocked, false, `unexpected block for non-matching PID: ${cmd}`);
  }
});

test('blocks kill pipelines targeting Strata processes', () => {
  for (const cmd of [
    'Get-Process strata* | Stop-Process -Force',
    'gps -Name strata-glimmer | kill',
    'ps aux | grep strata | awk "{print $2}" | xargs kill -9',
  ]) {
    const res = isSelfTerminationCommand(cmd, OPTS);
    assert.equal(res.blocked, true, `expected blocked pipeline: ${cmd}`);
  }
});

test('allows read-only inspection, quoted strings, and unrelated process kills', () => {
  for (const cmd of [
    '',
    'Get-Process strata*',
    'tasklist /FI "IMAGENAME eq strata.exe"',
    'ps aux | grep strata',
    'echo "Stop-Process -Name strata-desktop -Force"',
    "Write-Output 'taskkill /IM strata.exe'",
    'taskkill /F /IM notepad.exe',
    'Stop-Process -Name chrome -Force',
    'pkill -f my-custom-worker',
    'kill -9 777777',
  ]) {
    const res = isSelfTerminationCommand(cmd, OPTS);
    assert.equal(res.blocked, false, `unexpected block: ${cmd}`);
    assert.equal(res.reason, null);
  }
});

test('strata-gate selfTerminationDecision returns deny only for shell tools targeting Strata', () => {
  const denied = selfTerminationDecision({ name: 'pwsh', arguments: { command: 'Stop-Process -Name strata-desktop' } }, OPTS);
  assert.equal(denied?.kind, 'deny');
  assert.match(denied.reason, /strata-desktop/i);

  const okShell = selfTerminationDecision({ name: 'bash', arguments: { command: 'kill 88888' } }, OPTS);
  assert.equal(okShell, null);

  const okFile = selfTerminationDecision({ name: 'write', arguments: { command: 'taskkill /IM strata.exe' } }, OPTS);
  assert.equal(okFile, null);
});
