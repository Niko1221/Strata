// Saved keys are hidden in what the model reads, and nothing else is. The text that stands for a key never takes the place of the key in a file.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { apply, redraw } from '../server/agent/plugins/strata-results.mjs';

const MARK = '[saved key removed]', SHELL = process.platform === 'win32' ? 'pwsh' : 'bash';

test('settings of a tool server stay readable and editable; the mark never overwrites a key', { timeout: 120000, skip: !process.env.STRATA_HARNESS_DIR }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-saved-keys-')), workspacePath = join(dir, 'ws'), file = n => join(workspacePath, n);
  mkdirSync(workspacePath);
  const env = { GIT_AUTHOR_NAME: 'Jane Portal Doe', GIT_AUTHOR_EMAIL: 'jane.doe@example.com', KEYCLOAK_REALM: 'customer-portal', GITLAB_TOKEN: 'glpat-1234567890abcdef', DB_PASSWORD: 'correcthorse', APP_PASSWORD_GMAIL: 'abcd efgh ijkl mnop', PROXY_BYPASS: 'localhost', APP_PRIVATE_KEY: '-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----',
    SONARQUBE_PROJECT_KEY: 'customer-portal', ENV_PASS_THROUGH: 'localhost', DB_CONNECTION: 'Server=db;Password="correct horse battery";', MCP_HEADERS: '{"Authorization": "Bearer ntn_1234567890abcdef"}',
    GOOGLE_CREDENTIALS: JSON.stringify({ private_key: '-----BEGIN PRIVATE KEY-----\nMIIEwAIBADANBgkqhkiG9w0BAQEFAASC\n', auth_uri: 'https://accounts.example.com/oauth2/auth' }, null, 2),
    API_KEYS: JSON.stringify({ prod: 'maple-river-stone' }, null, 2), MAIL_CREDENTIALS: '{\n  "password": "gel\\u00e4nder\\"cloudy-meadow"\n}', LLM_CONFIG: '{"api_key_env": "OPENAI_API_KEY"}', POSTGRES_PASSWORD: 'postgres' };
  const worker = await startScriptedWorker({ chunkDelayMs: 1 });
  const mcpServers = { git: { command: process.execPath, args: ['-e', 'process.stdin.resume()'], env } };
  const agent = createAgentBridge({ dataDir: dir, connections: () => [], localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 65536, mcpServers }] });
  t.after(async () => { await agent.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); });
  const call = async (name, args, mode = 'bypass') => {
    const frames = [];
    await agent.runTurn({ chatId: mode, message: `SCRIPT:call ${name} ${JSON.stringify(args)}`, workspacePath, mode, onFrame: f => {
      frames.push(f);
      if (f.type === 'agent-tool' && f.tool.state === 'proposed' && f.tool.approvalKey) void agent.approve({ chatId: mode, callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'deny' }).catch(() => {});
    } });
    return { asked: frames.some(f => f.type === 'agent-tool' && f.tool.state === 'proposed'), text: JSON.parse(worker.requests.at(-1).raw).messages.filter(m => m.role === 'tool').at(-1).content };
  };
  writeFileSync(file('settings.txt'), Object.entries(env).map(([k, v]) => `${k}=${v}`).join('\n') + '\nPORT=1\n');
  const { text } = await call('read', { file_path: file('settings.txt') });
  for (const plain of ['Jane Portal Doe', 'jane.doe@example.com', 'customer-portal', 'PROXY_BYPASS=localhost', '"auth_uri": "https://accounts.example.com/oauth2/auth"', '-----BEGIN PRIVATE KEY-----', '"api_key_env": "OPENAI_API_KEY"', 'POSTGRES_PASSWORD=postgres']) assert.ok(text.includes(plain), text);
  assert.ok(text.includes('GITLAB_TOKEN=' + MARK) && text.includes('DB_PASSWORD=' + MARK) && !text.includes('glpat-') && !text.includes('correcthorse') && !text.includes('abcd efgh') && !text.includes('MIIE') && !text.includes('ntn_') && !text.includes('horse battery') && !text.includes('maple-river') && !text.includes('cloudy-meadow'), text);
  // The window that grep shows of a long line: a key on its right edge and on its left edge.
  writeFileSync(file('right.min.js'), 'x'.repeat(5000) + 'NEEDLE' + 'y'.repeat(1476) + env.GITLAB_TOKEN + 'z'.repeat(3000) + '\n');
  writeFileSync(file('left.min.js'), 'x'.repeat(4000) + env.GITLAB_TOKEN + 'y'.repeat(490) + 'NEEDLE' + 'z'.repeat(300) + '\n');
  for (const [name, seen] of [['right.min.js', /y\[saved key removed\]/], ['left.min.js', /\.\.\. \[saved key removed\]y/]]) { const found = (await call('grep', { pattern: 'NEEDLE', path: file(name) })).text; assert.match(found, seen); assert.doesNotMatch(found, /glpat|90abcdef/); }
  const before = readFileSync(file('settings.txt'), 'utf8');
  assert.match((await call('edit', { file_path: file('settings.txt'), old_string: 'GITLAB_TOKEN=' + MARK, new_string: 'GITLAB_TOKEN=x' })).text, /in old_string stands for a saved secret.*Use edit on the other lines/);
  assert.equal(readFileSync(file('settings.txt'), 'utf8'), before);
  await call('edit', { file_path: file('settings.txt'), old_string: 'KEYCLOAK_REALM=customer-portal', new_string: 'KEYCLOAK_REALM=customer-portal-2' });
  const now = readFileSync(file('settings.txt'), 'utf8'); assert.match(now, /customer-portal-2/);
  // The refusal of a write shows the lines that would be lost: a key in them is hidden too.
  writeFileSync(file('b.txt'), 'PORT=1\n'); await call('read', { file_path: file('b.txt') });
  writeFileSync(file('b.txt'), 'PORT=1\nGITLAB_TOKEN=' + env.GITLAB_TOKEN + '\n');
  const lost = (await call('write', { file_path: file('b.txt'), content: 'PORT=2\n' })).text;
  assert.ok(lost.includes('\n2\tGITLAB_TOKEN=' + MARK) && !lost.includes('glpat-'), lost);
  // A file read as a whole: the line with the key was shown as the mark, so it was not seen, and a write without it would take the key away.
  writeFileSync(file('c.txt'), 'PORT=1\nGITLAB_TOKEN=' + env.GITLAB_TOKEN + '\n'); await call('read', { file_path: file('c.txt') });
  const taken = (await call('write', { file_path: file('c.txt'), content: 'PORT=2\n' })).text;
  assert.ok(taken.includes('\n2\tGITLAB_TOKEN=' + MARK) && !taken.includes('glpat-') && readFileSync(file('c.txt'), 'utf8').includes(env.GITLAB_TOKEN), taken);
  const command = SHELL === 'pwsh' ? `Set-Content -LiteralPath settings.txt -Value 'GITLAB_TOKEN=${MARK}'` : `echo 'GITLAB_TOKEN=${MARK}' > settings.txt`;
  for (const mode of ['bypass', 'manual']) {
    const refused = await call(SHELL, { command, description: 'Change the port' }, mode);
    assert.match(refused.text, /Nothing was run or written.*Use edit on the other lines/, mode); assert.equal(refused.asked, false, mode);
    assert.equal(readFileSync(file('settings.txt'), 'utf8'), now, mode);
  }
  assert.equal((await call(SHELL, { command: command.replace(MARK, 'x'), description: 'Change the port' }, 'manual')).asked, true, 'without the mark the person is asked');
  // The chat keeps the mark when the tool server is switched off or removed: then no key is known any more, and the refusal must still stand.
  for (const without of ['off', 'removed']) {
    if (without === 'off') mcpServers.git.disabled = true; else delete mcpServers.git;
    assert.match((await call(SHELL, { command, description: 'Change the port' })).text, /Nothing was run or written/, without);
    assert.equal(readFileSync(file('settings.txt'), 'utf8'), now, without);
  }
});

for (const saved of [{ STRATA_API_KEY_MY_NAME: 'letters-only', STRATA_API_KEY_KEYCLOAK_TYPE: 'other-letters', STRATA_SEARCH_KEY: 'letters-only-for-search', STRATA_API_KEY_SIGNS: 'gel\u00e4nder/"battery' }, {}]) test(`which calls with the mark are refused, ${saved.STRATA_API_KEY_MY_NAME ? 'and how a connection may be named' : 'also when no key is saved any more'}`, async () => {
  Object.assign(process.env, saved);
  const on = {}, kept = [], spillStore = { saveText: async o => { kept.push(o.content); return { locator: 'whole.txt', retrievalHint: 'Read it.' }; } };
  try { apply({ on: (k, f, o) => { (on[k] ??= [])[o?.prepend ? 'unshift' : 'push'](f); }, get: k => (k === 'spillStore' ? spillStore : undefined), tools: { register() {}, get() {} } }); } finally { for (const k of Object.keys(saved)) delete process.env[k]; }
  const runs = async (name, args) => { for (const f of on['tools/pre-execute']) { const d = await f({ name, arguments: args }, () => ({ kind: 'allow' })); if (d.kind !== 'allow') return false; } return true; };
  const line = `TOKEN=${MARK}\nPORT=2`;
  for (const [name, args] of [['write', { file_path: 'a', content: line }], ['edit', { file_path: 'a', old_string: 'x', new_string: line }], ['pwsh', { command: `Set-Content a "${line}"` }],
    ['bash', { command: `cat > a <<E\n${line}\nE` }], ['mcp__files__write_file', { path: 'a', edits: [{ newText: line }] }],
    // A shell and a regular expression take the escape signs out again.
    ['pwsh', { command: 'Set-Content a "TOKEN=`[saved key removed`]"' }], ['pwsh', { command: String.raw`(gc a) -replace 'TOKEN=.*','TOKEN=\[saved key removed\]' | sc a` }], ['bash', { command: String.raw`echo TOKEN=[saved\ key\ removed] > a` }], ['write', { content: String.raw`TOKEN=\[saved key removed\]` }]]) assert.equal(await runs(name, args), false, name);
  // A file that already holds the mark can be repaired, and looking for it is no harm.
  for (const [name, args] of [['edit', { file_path: 'a', old_string: MARK, new_string: 'from-the-person' }], ['grep', { pattern: MARK }], ['read', { file_path: MARK }], ['pwsh', { command: 'npm test' }], ['write', {}], ['write', { content: 5 }],
    ['mcp__files__list', undefined]]) assert.equal(await runs(name, args), true, name);
  if (!Object.keys(saved).length) return;
  const [first, second] = on['tools/post-execute'];
  const shown = async (text, name = 'read') => { const exec = { name, agent: { session: { header: { id: 's' } } } }, result = { content: [{ type: 'text', text }] }; return ((await first(exec, result, () => second(exec, result, () => ({ kind: 'accept' })))).content ?? result.content)[0].text; };
  assert.equal(await shown('a letters-only b other-letters c letters-only-for-search d'), `a ${MARK} b ${MARK} c ${MARK} d`);
  // The same key as a JSON file holds it, also when its program writes umlauts and slashes in signs.
  for (const written of ['gel\u00e4nder/"battery', 'gel\u00e4nder/\\"battery', 'gel\\u00e4nder/\\"battery', 'gel\u00e4nder\\/\\"battery', 'gel\\u00e4nder\\/\\"battery']) assert.equal(await shown(`"password": "${written}"`), `"password": "${MARK}"`, written);
  // Where a long line is cut, the beginning of a key is hidden too. In other places a beginning is an ordinary text.
  for (const cut of ['... (line truncated to 2000 chars)', ' (line truncated)', ' ... (line truncated)', ' [cut here, the line goes on]']) assert.equal(await shown(`x other-lett${cut}\nother-lett y\nletters${cut}`), `x ${MARK}${cut}\nother-lett y\nletters${cut}`);
  // All but the last character, and all but the first: grep shows a line from the middle on. An ordinary line may begin like that.
  assert.equal(await shown('x other-letter (line truncated)'), `x ${MARK} (line truncated)`);
  assert.equal(await shown('Line 7: ... ther-letters b ... (line truncated)\nLine 8: ... -letters b (line truncated)\nLine 9: ... letters b (line truncated)'), `Line 7: ... ${MARK} b ... (line truncated)\nLine 8: ... ${MARK} b (line truncated)\nLine 9: ... letters b (line truncated)`);
  assert.equal(await shown('Line 7: ther-letters b\n... ther-letters'), 'Line 7: ther-letters b\n... ther-letters');
  // The Harness takes a value or a content, not both; a result without a key goes on as it is.
  const add = decision => second({ name: 'x' }, { content: [] }, () => decision), result = async decision => first({ name: 'x' }, { content: [] }, () => add(decision));
  assert.deepEqual(await result({ kind: 'accept', value: 1, content: [{ type: 'text', text: 'letters-only' }] }), { kind: 'accept', content: [{ type: 'text', text: MARK }] });
  const plain = { kind: 'accept', value: 1, content: [{ type: 'text', text: 'x' }] }; assert.equal(await result(plain), plain);
  assert.equal(await shown('a other-lett'), 'a other-lett');
  // One long line of a command is cut in two places. The file on disk keeps the real text: a command may read it from there.
  const long = 'begin ' + 'letters-only '.repeat(5000), text = await shown(long, 'pwsh');
  assert.match(text, /characters omitted.*\n[^]*whole\.txt/); assert.doesNotMatch(text.split(MARK).join(''), /lett|only/); assert.deepEqual(kept, [long]);
});

test('a line redrawn with carriage returns keeps its last state, and one long line takes no time', () => {
  for (const [text, last] of [['10%\r50%\r100%\nnext', '100%\nnext'], ['a\r\nb\r\r\nc\r', 'a\r\nb\r\r\nc\r'], ['old\rnew\r\nold\r\rnew', 'new\r\nnew'], ['x\n1\r2\n3', 'x\n2\n3'], ['plain', 'plain']]) assert.equal(redraw(text), last, JSON.stringify(text));
  // A minified file or an answer of a web service. While this runs every chat and Stop wait. 128 KB took 12 seconds once.
  const line = 'var a=1;'.repeat(16384), start = performance.now();
  assert.equal(redraw(line), line); assert.equal(redraw(line + '\r' + line), line); assert.ok(performance.now() - start < 3000, performance.now() - start + ' ms');
});
