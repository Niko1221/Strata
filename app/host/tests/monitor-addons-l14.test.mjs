import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { classifyClient, maskApiKeyLabel } from '../server/caller-name.mjs';
import * as serving from '../server/serving.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const built = await build({
  stdin: { contents: "export { nativeMonitorData, parseApiKeyMetrics, sanitizeCaller } from './src/lib/native-monitor';", resolveDir: join(HERE, '..') },
  bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' },
});
const { nativeMonitorData, parseApiKeyMetrics, sanitizeCaller } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

test('G-33 (#10258, #11627, #11634): header-only client classification strips OS process fields by default', () => {
  assert.equal(classifyClient({ 'x-strata-client': 'My IDE' }), 'My IDE');
  assert.equal(classifyClient({ 'user-agent': 'Claude-Code/1.2.3' }), 'Claude Code');
  assert.equal(classifyClient({ 'user-agent': 'Cursor/0.48' }), 'Cursor');
  assert.equal(classifyClient({ 'user-agent': 'curl/8.7.1' }), 'curl');
  assert.equal(classifyClient({}), 'API client');

  // OS process fields (pid, proc, parent, script, cmdline) MUST be stripped by sanitizeCaller!
  const safe = sanitizeCaller({
    label: 'Claude Code',
    kind: 'agent',
    transport: 'http',
    pid: 4242,
    proc: 'node.exe',
    parent: 'pwsh.exe',
    script: '/home/alice/secret.py',
    cmdline: 'python secret.py --token xyz',
  });
  assert.deepEqual(safe, { label: 'Claude Code', kind: 'agent', transport: 'http' });
  assert.equal('pid' in safe, false);
  assert.equal('proc' in safe, false);
  assert.equal('script' in safe, false);
});

test('G-33 & G-34 (#10258, #7067): nativeMonitorData projects live.caller, ordered live.queue, requests[].caller, and metrics.api_keys', () => {
  const native = {
    available: true,
    repo: '/tmp',
    summary: '',
    error: null,
    catalog: null,
    installed: null,
    hardware: null,
    fields: [],
    defaultId: 'inst-1',
    jobs: [],
    capabilities: { updates: false, rollback: false, calibration: false },
    instances: [{
      id: 'inst-1',
      apiModelId: 'qwen4-compact',
      model: 'qwen4-compact',
      label: 'Qwen4 Compact',
      port: 18501,
      gpus: [0],
      status: 'ready',
      phase: 'generating',
      loadedAt: new Date().toISOString(),
      error: null,
      metrics: {
        time: Date.now() / 1000,
        engine: { max_context: 32768 },
        live: {
          state: 'generating',
          active: 1,
          queued: 2,
          caller: { label: 'Cursor', kind: 'ide', pid: 9999, proc: 'cursor.exe' },
          queue: [
            { id: 'q1', caller: { label: 'Claude Code', pid: 1001 }, wait_s: 3.4, model: 'Qwen4 Compact' },
            { id: 'q2', caller: { label: 'Aider' }, wait_s: 1.2, model: 'Qwen4 Compact' },
          ],
          queue_omitted: 3,
        },
        requests: [
          {
            id: 'r1',
            time: Date.now() / 1000,
            prompt_tokens: 400,
            output_tokens: 120,
            reused: 200,
            decode_tok_s: 62.5,
            duration_s: 2.0,
            caller: { label: 'Continue', proc: 'code.exe' },
          },
        ],
        api_keys: {
          slots: 4,
          entries: [
            { name: 'CI Bot', active: 1, limit: 2, reserved: 1, requests: 14, tokens_in: 5000, tokens_out: 1800 },
            { name: 'Team IDE', active: 0, limit: 3, reserved: 0, requests: 8, tokens_in: 2200, tokens_out: 900 },
          ],
          unlisted: { active: 1, limit: 1 },
        },
        totals: { prompt_tokens: 400, output_tokens: 120, requests: 1, reused: 200 },
      },
    }],
  };

  const mon = nativeMonitorData(native, null, 'inst-1');
  assert.deepEqual(mon.activeCaller, { label: 'Cursor', kind: 'ide' });
  assert.equal(mon.queueEntries?.length, 2);
  assert.equal(mon.queueEntries?.[0].client, 'Claude Code');
  assert.equal(mon.queueEntries?.[0].waitMs, 3400);
  assert.equal(mon.queueEntries?.[1].client, 'Aider');
  assert.equal(mon.queueOmitted, 3);
  assert.equal(mon.requests?.[0].client, 'Continue');
  assert.equal(mon.apiKeys?.slots, 4);
  assert.equal(mon.apiKeys?.entries.length, 2);
  assert.equal(mon.apiKeys?.entries[0].name, 'CI Bot');
  assert.equal(mon.apiKeys?.entries[0].reserved, 1);
  assert.equal(mon.apiKeys?.unlisted?.active, 1);

  assert.equal(parseApiKeyMetrics({}), null);
});

test('G-34 (#7067 / V-10): maskApiKeyLabel and serving.apiKeyUsage NEVER expose raw secret API keys', () => {
  const secret = 'sk-strata-topsecret-abcdef9876';
  const label = maskApiKeyLabel({ authorization: `Bearer ${secret}` });
  assert.equal(label, 'Key …9876');
  assert.equal(label.includes('topsecret'), false);
  assert.equal(maskApiKeyLabel({}), 'No key');
  assert.equal(maskApiKeyLabel({ 'x-api-key': 'short' }), 'API key');

  const req = serving.open({
    client: 'Cursor',
    apiKeyLabel: label,
    endpoint: '/chat/completions',
    model: 'qwen4-compact',
  });
  serving.mark(req.id, { state: 'generating', tokensIn: 150, tokensOut: 40 });
  serving.finish(req.id, { tokensOut: 65, durationMs: 850 });

  const st = serving.state();
  assert.equal(JSON.stringify(st).includes(secret), false, 'raw secret key must NEVER appear in serving.state()');
  const row = st.apiKeyUsage.find(u => u.name === label);
  assert.ok(row);
  assert.ok(row.requests >= 1);
  assert.ok(row.tokensIn >= 150);
  assert.ok(row.tokensOut >= 65);
  assert.equal(row.active, 0);
});

test('G-32 (#11910): Monitor wide layout CSS rule is opt-in via data-wide="true" and preserves default 1370px cap', () => {
  const css = readFileSync(join(HERE, '../src/styles/monitor.css'), 'utf8');
  assert.match(css, /--screen-width:\s*1370px/);
  assert.match(css, /data-wide='true'[\s\S]*--screen-width:\s*100%/);
});
