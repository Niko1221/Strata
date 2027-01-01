import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { mcpRows } from '../server/agent/profile.mjs';

test('G-20 (#8933 / F-14): custom MCP servers validate env vars & HTTP headers, hide secrets in view(), preserve on edit, and pass via mcpRows()', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-g20-'));
  try {
    let saved = {};
    const tools = createAgentTools({
      read: () => saved,
      write: v => { saved = structuredClone(v); },
      dataDir: dir,
    });

    // Invalid env variable names must be rejected.
    assert.throws(() => tools.addCustom({
      name: 'BadEnv',
      about: 'Test invalid env name',
      kind: 'server',
      address: 'node',
      args: ['server.js'],
      env: [{ name: '123_INVALID', value: 'secret' }],
    }), /letter or underscore/i);

    assert.throws(() => tools.addCustom({
      name: 'BadEnvDash',
      about: 'Test dash in env name',
      kind: 'server',
      address: 'node',
      env: [{ name: 'API-KEY', value: 'secret' }],
    }), /letter or underscore/i);

    // Invalid HTTP header name or multiline value must be rejected.
    assert.throws(() => tools.addCustom({
      name: 'BadHeader',
      about: 'Test invalid header',
      kind: 'server',
      address: 'https://mcp.example.com/rpc',
      headers: [{ name: 'Bad Header!', value: 'Bearer xyz' }],
    }), /HTTP header/i);

    assert.throws(() => tools.addCustom({
      name: 'BadNewline',
      about: 'Test newline in secret',
      kind: 'server',
      address: 'node',
      env: [{ name: 'MY_TOKEN', value: 'abc\ndef' }],
    }), /one line/i);

    // Add stdio MCP server with env vars.
    const view1 = tools.addCustom({
      name: 'LocalMCP',
      about: 'Runs local stdio MCP server',
      kind: 'server',
      address: 'node',
      args: ['tool.mjs'],
      env: [{ name: 'API_KEY', value: 'sk-super-secret-123' }, { name: 'DATA_DIR', value: '/srv/data' }],
    });
    const stdioItem = view1.custom.find(t => t.name === 'LocalMCP');
    assert.ok(stdioItem);
    assert.deepEqual(stdioItem.envNames, ['API_KEY', 'DATA_DIR']);
    // Secret values must NEVER appear anywhere in view()!
    assert.equal(JSON.stringify(view1).includes('sk-super-secret-123'), false, 'view() must never expose secret env values');

    // Add HTTP MCP server with custom headers.
    const view2 = tools.addCustom({
      name: 'RemoteMCP',
      about: 'Connects to remote MCP server',
      kind: 'server',
      address: 'https://mcp.example.com/v1',
      headers: [{ name: 'Authorization', value: 'Bearer tok-secret-999' }, { name: 'X-Workspace', value: 'eng' }],
    });
    const httpItem = view2.custom.find(t => t.name === 'RemoteMCP');
    assert.ok(httpItem);
    assert.deepEqual(httpItem.headerNames, ['Authorization', 'X-Workspace']);
    assert.equal(JSON.stringify(view2).includes('tok-secret-999'), false, 'view() must never expose secret header values');

    // Editing while keeping saved secret with blank value + keep: true preserves the stored secret!
    tools.editCustom(stdioItem.id, {
      name: 'LocalMCP',
      about: 'Updated description',
      kind: 'server',
      address: 'node',
      args: ['tool.mjs'],
      env: [{ name: 'API_KEY', value: '', keep: true }, { name: 'EXTRA_FLAG', value: '1' }],
    });

    // profileView() carries real env & headers into mcpRows(), which moves secrets into env[STRATA_MCP_SECRET_*].
    const pv = tools.profileView();
    assert.equal(pv.servers['custom-localmcp'].env.API_KEY, 'sk-super-secret-123');
    assert.equal(pv.servers['custom-localmcp'].env.EXTRA_FLAG, '1');
    assert.equal(pv.servers['custom-localmcp'].env.DATA_DIR, undefined);
    assert.equal(pv.servers['custom-remotemcp'].headers.Authorization, 'Bearer tok-secret-999');

    const procEnv = {};
    const rows = mcpRows(pv.servers, procEnv);
    assert.equal(rows.length, 2);
    const stdioRow = rows.find(r => r.config.transport === 'stdio');
    const httpRow = rows.find(r => r.config.transport === 'streamable-http');
    assert.ok(stdioRow?.config?.env?.API_KEY);
    assert.ok(httpRow?.config?.headers?.Authorization);
    // Plaintext secrets must live in procEnv (STRATA_MCP_SECRET_*), NEVER literally inside the patch rows!
    assert.equal(JSON.stringify(rows).includes('sk-super-secret-123'), false);
    assert.equal(JSON.stringify(rows).includes('tok-secret-999'), false);
    assert.equal(Object.values(procEnv).includes('sk-super-secret-123'), true);
    assert.equal(Object.values(procEnv).includes('Bearer tok-secret-999'), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
