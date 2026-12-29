// What the packaged Harness and its child processes get from this host: the platform rule of the prune step, the repaired rmSync, and the proxy switch.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { isOtherOsBinaryFolder } from '../../desktop/scripts/harness-prune.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { agentEnvironment } from '../server/agent/harness-runtime.mjs';

test('the arm64-only Mac app carries no Intel build of a native package, and keeps its own', () => {
  const img = name => isOtherOsBinaryFolder('darwin', name, join('node_modules', '@img', name));
  const pty = name => isOtherOsBinaryFolder('darwin', name, join('node_modules', 'node-pty', 'prebuilds', name));
  assert.equal(img('sharp-darwin-x64'), true);
  assert.equal(img('sharp-darwin-arm64'), false);
  assert.equal(pty('darwin-x64'), true);
  assert.equal(pty('darwin-arm64'), false);
});

test('the browser tool server starts with the repaired rmSync', () => {
  const tools = { off: new Set(), search: { provider: 'builtin', key: '' }, browserEnabled: true, browserPath: 'C:/x/chrome.exe', browserCli: 'C:/x/cli.js', servers: {} };
  const { patch } = buildProfile({ local: [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 32768 }], tools });
  const rows = JSON.parse(patch.split('\n').slice(1).join('\n')).flatMap(e => e.insert ?? []);
  const args = rows.find(r => r.config?.serverName === 'browser').config.args;
  assert.equal(args[0], '--import');
  assert.match(args[1], /^file:.*\/server\/safe-rm\.mjs$/);
  assert.equal(args[2], 'C:/x/cli.js');
});

test('a proxy without credentials still switches Node to it, and the person\'s own choice stays', () => {
  assert.equal(agentEnvironment({ HTTPS_PROXY: 'http://127.0.0.1:7890' }).NODE_USE_ENV_PROXY, '1');
  assert.equal(agentEnvironment({ HTTP_PROXY: 'http://127.0.0.1:7890', NODE_USE_ENV_PROXY: '0' }).NODE_USE_ENV_PROXY, '0');
  assert.equal(agentEnvironment({ PATH: '/bin' }).NODE_USE_ENV_PROXY, undefined);
  assert.equal(agentEnvironment({ HTTPS_PROXY: 'http://user:pass@127.0.0.1:7890' }).HTTPS_PROXY, undefined);
});
