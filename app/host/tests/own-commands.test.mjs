// The person's own command tools: how long they may run, a program that a command leaves behind, and what is said when a tool server is away.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MAX_TIMEOUT_SEC, runCommand } from '../server/agent/custom-command-run.mjs';
import { TurnProjector } from '../server/agent/events.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

// How long the chat itself waits for a silent one: agent-route-race.test.mjs.
test('the Harness waits for an own command as long as the person may allow it, not 60 seconds', () => {
  const tools = { off: new Set(), search: { provider: 'builtin', key: '' }, servers: {}, hasInstructionTools: false, hasCommandTools: true, toolFile: 'C:/t.json', browserEnabled: false, runAsAdminEnabled: true };
  const { patch } = buildProfile({ local: [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 32768 }], tools });
  const rows = JSON.parse(patch.split('\n').slice(1).join('\n')).flatMap(e => e.insert ?? []), wait = name => rows.find(r => r.config?.serverName === name).config.toolCallTimeoutMs;
  assert.ok(wait('strata-commands') > MAX_TIMEOUT_SEC * 1000, 'the limit of the command itself ends it first: ' + wait('strata-commands'));
  assert.ok(wait('strata-admin') > 120_000, 'run as administrator: ' + wait('strata-admin'));
});

test('a command that leaves a program running answers at once and says so', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-own-')); let pid;
  t.after(async () => { try { process.kill(pid); } catch { /* it has ended */ } await removeFolder(dir); });
  writeFileSync(join(dir, 'start.cjs'), "const p = require('child_process').spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'], { stdio: 'inherit', detached: true, windowsHide: true }); require('fs').writeFileSync('pid', String(p.pid)); p.unref(); console.log('started')");
  const answer = runCommand({ command: `${JSON.stringify(process.execPath)} start.cjs`, cwd: dir, timeoutSec: 30 });
  let late; const result = await Promise.race([answer, new Promise(done => { late = setTimeout(done, 8000, 'no answer'); })]); clearTimeout(late);
  pid = Number(readFileSync(join(dir, 'pid'), 'utf8')); assert.doesNotThrow(() => process.kill(pid, 0), 'the program still runs');
  assert.deepEqual(result, { ok: true, text: 'started\n\n(A program this command started may still be running.)' });
});

test('a command that ends well just before its limit and leaves a program running did not run out of time', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-own-')); let pid;
  t.after(async () => { try { process.kill(pid); } catch { /* it has ended */ } await removeFolder(dir); });
  writeFileSync(join(dir, 'start.cjs'), "const p = require('child_process').spawn(process.execPath, ['-e', 'setTimeout(() => {}, 20000)'], { stdio: 'inherit', detached: true, windowsHide: true }); require('fs').writeFileSync('pid', String(p.pid)); p.unref(); setTimeout(() => console.log('done'), process.argv[2] - Date.now())");
  const result = await runCommand({ command: `${JSON.stringify(process.execPath)} start.cjs ${Date.now() + 3300}`, cwd: dir, timeoutSec: 4 });
  pid = Number(readFileSync(join(dir, 'pid'), 'utf8'));
  assert.deepEqual(result, { ok: true, text: 'done\n\n(A program this command started may still be running.)' });
});

test('a tool server that is away is called a tool server, a web page a web page', () => {
  const said = (name, text) => {
    const p = new TurnProjector({ startedAt: 0 }), send = (type, data) => p.consume({ type: 'event', event: { type, seq: 1, time: 1000, data } });
    send('tool/call', { callId: 'a', name, arguments: '{}' });
    return send('tool/result', { message: { toolCallId: 'a', isError: true, content: [{ type: 'text', text }] } }).filter(f => f.type === 'agent-tool').at(-1).tool.result;
  };
  for (const text of ['Error: fetch failed', 'Error: connect ECONNREFUSED 127.0.0.1:8123', 'Error: MCP error -32000: Connection closed']) {
    const words = said('mcp__custom-editor__ping', text);
    assert.match(words, /^The tool server did not answer\. Check that it is running\./, text); assert.doesNotMatch(words, /web page|internet/);
  }
  assert.match(said('web_fetch', 'Error: fetch failed'), /^That web page could not be opened\./);
});
