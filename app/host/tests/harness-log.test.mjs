// harness.log stays short and true: one entry for each reason why a tool server cannot be reached, one place for what a program prints at every try.
// The Harness is a small script here. It writes to stderr through the real plugin (strata-log) and like a tool program.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { HarnessProcess } from '../server/agent/harness-runtime.mjs';
import * as plugin from '../server/agent/plugins/strata-log.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

/** The lines of harness.log after `body` ran. In `body`: say(level, text) is a message of the Harness, failed(server, why) the one about a tool server that cannot
 * be reached, print(text) is a line of a tool program and raw(text) a part of one. */
async function logOf(t, body, faults = null) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-log-')), logFile = join(dir, 'harness.log'), bin = join(dir, 'lib', 'bin.mjs'); mkdirSync(join(dir, 'lib'));
  writeFileSync(bin, `import { apply } from ${JSON.stringify(new URL('../server/agent/plugins/strata-log.mjs', import.meta.url).href)};
    import { randomBytes } from 'node:crypto';
    let show; apply({ logger: { buffer: [], exporter: e => { show = e.export; } } });
    const raw = async text => { process.stderr.write(text); await new Promise(r => setTimeout(r, 2)); }, print = text => raw(text + '\\n');
    const say = async (type, text) => { show({ ts: Date.now(), name: 'mcp-client', type, args: [text] }); await new Promise(r => setTimeout(r, 2)); };
    const failed = (server, why) => say('warn', 'mcp-client(' + server + '): connection attempt failed: ' + why);
    const letters = i => [...String(i)].map(d => 'qwertyuiop'[d]).join('');   // a name without a digit, another one for each i
    console.log('dsh web: http://127.0.0.1:9/?token=abc');
    ${body}
    await print('THE END'); setInterval(() => {}, 1000);`);
  const hp = new HarnessProcess({ harness: { bin }, home: join(dir, 'home'), patchFile: 'none', cwd: join(dir, 'run'), logFile });
  t.after(async () => { await hp.stop(); await removeFolder(dir); });
  await hp.start({ timeoutMs: 30_000 });
  let text = '';
  for (let i = 0; i < 300 && !text.includes('THE END'); i++) { await new Promise(r => setTimeout(r, 100)); try { text = readFileSync(logFile, 'utf8'); } catch { /* not written yet */ } }
  assert.match(text, /THE END\n$/);
  faults?.push(...hp.toolServerFaults());
  return text.split('\n').filter(Boolean);
}
const START = l => l.startsWith('dsh web:'), SAVED = l => l.includes('the chat could not be saved');

test('the last line about a tool server names the reason that is true now, also when an old reason comes back', async t => {
  const lines = await logOf(t, `
    for (let i = 0; i < 5; i++) { await failed('late-1', 'fetch failed'); await failed('late-2', 'fetch failed'); }
    for (let i = 0; i < 40; i++) await failed('late-1', 'the server requires authorization (HTTP 401), request ' + (7000 + i) + ' 8f3a' + (10 + i) + 'bc');
    for (let i = 0; i < 5; i++) await failed('late-1', 'bad gateway (HTTP 502)');
    for (let i = 0; i < 5; i++) await failed('late-1', 'bad gateway (HTTP 503)');
    for (let i = 0; i < 105; i++) { await failed('late-1', 'bad gateway (HTTP 502)'); await failed('late-1', 'fetch failed'); }`);
  const about = name => lines.filter(l => l.includes(`(${name})`)).map(l => /HTTP \d+|fetch failed/.exec(l)[0]);
  assert.deepEqual(about('late-1'), ['HTTP 401', 'HTTP 503', 'HTTP 502', 'fetch failed'], 'each reason once, the present one last');
  assert.deepEqual(about('late-2'), ['fetch failed'], 'a server whose name differs only in a number keeps its line');
  assert.ok(lines.some(START), 'the start of the log is still there');
});

test('a tool server whose answer holds a new id at each try takes one entry, and never more than five', async t => {
  const lines = await logOf(t, `await say('error', 'the chat could not be saved');
    for (let i = 0; i < 230; i++) {
      await failed('cloud', 'Error POSTing to endpoint: <H1>404 ERROR</H1>\\nRequest ID: ' + randomBytes(41).toString('base64url') + '==\\n</HTML>');
      await failed('limited', 'Error POSTing to endpoint: {"error":"rate limited","ref":"' + letters(1000 + i) + '"}');
    }`);
  assert.ok(lines.some(START) && lines.some(SAVED), 'the rest of the log is still there');
  assert.equal(lines.filter(l => l.includes('(cloud)')).length, 1); assert.equal(lines.filter(l => /^Request ID: /.test(l)).length, 1, 'the answer keeps its line ends');
  const limited = lines.filter(l => l.includes('(limited)')).map(l => /ref":"(\w+)/.exec(l)[1]);
  assert.deepEqual(limited, ['weey', 'weeu', 'weei', 'weeo', 'weep'], 'the latest five');
});

test('Settings can say which tool server cannot be reached now, and why', async t => {
  const faults = [];
  await logOf(t, `
    await failed('custom-missing', 'Error: spawn no-such-program ENOENT'); await failed('custom-page', 'Error POSTing to endpoint: <html>\\n502</html>');
    await failed('custom-back', 'fetch failed'); await say('info', 'mcp-client(custom-back): reconnected and re-synced tools (attempt 1/9)');`, faults);
  assert.deepEqual(faults, [['custom-missing', 'Error: spawn no-such-program ENOENT'], ['custom-page', 'Error POSTing to endpoint: <html>']]);
});

test('each outage of a tool server keeps its reason, also when it is the same one', async t => {
  const lines = await logOf(t, `
    await failed('db', 'fetch failed'); await failed('db', 'fetch failed'); await say('info', 'mcp-client(db): reconnected and re-synced tools (attempt 3/9)');
    await say('warn', 'mcp-client(db): connection lost; reconnecting in 500ms (attempt 1/9)');
    await failed('db', 'fetch failed'); await say('info', 'mcp-client(db): reconnected and re-synced tools (attempt 2/9)');`);
  assert.deepEqual(lines.filter(l => l.includes('(db)')).map(l => /attempt failed|reconnected|connection lost/.exec(l)[0]), ['attempt failed', 'reconnected', 'connection lost', 'attempt failed', 'reconnected']);
});

test('a program that prints its own error with a time or process number at each try does not push the rest out', async t => {
  const lines = await logOf(t, `
    await say('error', 'the chat could not be saved, try 1'); await say('error', 'the chat could not be saved, try 2');
    for (let i = 0; i < 110; i++) {
      await print(new Date(1.7e12 + i * 61e3).toISOString().replace('T', ' ') + ' ERROR db not reachable, pid ' + (400 + i));
      await print('[' + (540 + i) + '] db not reachable');
      await print('File "C:\\\\Temp\\\\_MEI' + (10000 + i) + '2\\\\server.py": db not reachable');
    }`);
  assert.ok(lines.some(START));
  assert.equal(lines.filter(SAVED).length, 2, 'lines of the Harness itself all stay');
  const printed = lines.filter(l => /db not reachable/.test(l));
  assert.equal(printed.length, 3, printed.join('\n'));
  assert.ok(printed[0].endsWith('pid 509') && printed[1].startsWith('[649]') && printed[2].includes('_MEI101092'), 'the latest one stands there');
});

test('an error of several lines stands there once and in order, whatever pieces it arrives in', async t => {
  const trace = ['Traceback (most recent call last):', '  File "srv.py", line 12, in <module>', '    main()', '  File "db.py", line 41, in connect', '    raise ConnectionError(höst)', 'ConnectionError: db not reachable'];
  const lines = await logOf(t, `const bytes = Buffer.from(${JSON.stringify(trace.join('\n') + '\n')});
    for (let i = 0; i < 40; i++) for (let at = 0; at < bytes.length; at += 37 + i) await raw(bytes.subarray(at, at + 37 + i));`);
  assert.deepEqual(lines.filter(l => !START(l)), [...trace, 'THE END']);
});

test('programs together hold half of the log, the Harness itself never more than 200 entries; its message of several lines stays whole', async t => {
  const noise = await logOf(t, `await say('error', 'the chat could not be saved'); for (let i = 0; i < 230; i++) await print('cannot open ' + letters(1000 + i));`);
  assert.ok(noise.some(START) && noise.some(SAVED));
  assert.equal(noise.length, 102, '100 lines of programs, the start and the message');
  const own = await logOf(t, `for (let i = 0; i < 230; i++) await say('error', 'fault ' + i + '\\n    at one\\n    at two'); await print('    at one');`);
  assert.deepEqual(own.filter(l => /fault/.test(l)).map(l => Number(/fault (\d+)/.exec(l)[1])), Array.from({ length: 198 }, (_, i) => 32 + i), 'the latest ones; two places went to the program');
  assert.deepEqual(own.slice(1, 3), ['    at one', '    at two']); assert.equal(own.length, 198 * 3 + 2);
});

test('what counts as the same line', () => {
  const same = (a, b) => plugin.sameLine(a) === plugin.sameLine(b);
  for (const [a, b] of [['2026-12-25 09:13:57,473 ERROR x', '2026-12-26 10:00:01,512 ERROR x'], ['[548] x', '[21416] x'], ['after 412 ms', 'after 9 ms'], ['id 8f3a12bc-1234-4abc-8def-abcd12345678', 'id 11111111-2222-4bbb-9aaa-0123456789ab'], ['req_01HXABCDEFGH', 'req_02HYABCDEFGQ'], ['/tmp/tmpab3x9k2q/a', '/tmp/tmpz_81kfwq/a']]) assert.ok(same(a, b), a);
  for (const [a, b] of [['(HTTP 401)', '(HTTP 403)'], ['{"status":502}', '{"status":401}'], ['exit code 1', 'exit code 7'], ['db1 is off', 'db2 is off'], ['fetch failed', 'Connection closed'], ['at connect (/home/user1/project/db.js)', 'at connect (/home/user1/project/key.js)']]) assert.ok(!same(a, b), a);
});
