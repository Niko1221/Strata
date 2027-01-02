import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  createChatMcpTogglesStore,
  estimateMcpServerTokens,
  filterToolsForSession,
  readDisabledServersForSession,
  serverNameFromTool,
  summarizeChatMcpServers,
} from '../server/agent/mcp-chat-toggles.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';

test('G-19 (#7935, #8924, #11206): perChatMcpToggles defaults to OFF and server/tool helpers preserve default prompt when OFF', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-g19-'));
  try {
    let saved = {};
    const tools = createAgentTools({ read: () => saved, write: v => { saved = structuredClone(v); }, dataDir: dir });
    assert.equal(tools.view().perChatMcpToggles, false, 'perChatMcpToggles must be OFF by default');
    assert.equal(tools.update({ perChatMcpToggles: true }).perChatMcpToggles, true);

    assert.equal(serverNameFromTool('mcp__filesystem__read_file'), 'filesystem');
    assert.equal(serverNameFromTool('mcp__custom-github__create_pr'), 'custom-github');
    assert.equal(serverNameFromTool('read'), null);

    const sampleTools = [
      { name: 'read', parameters: { type: 'object', properties: { file_path: { type: 'string' } } } },
      { name: 'mcp__filesystem__list_dir', parameters: { type: 'object', properties: { path: { type: 'string' } } } },
      { name: 'mcp__playwright__click', parameters: { type: 'object', properties: { selector: { type: 'string' } } } },
      { name: 'mcp__custom-jira__search', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ];

    // Empty disabled set returns the exact same array reference (zero prompt drift!).
    assert.strictEqual(filterToolsForSession(sampleTools, []), sampleTools);

    // Disabling playwright + jira removes ONLY their tools, preserving built-in tools and filesystem!
    const filtered = filterToolsForSession(sampleTools, ['playwright', 'jira']);
    assert.deepEqual(filtered.map(t => t.name), ['read', 'mcp__filesystem__list_dir']);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('G-19 (#7935, #11206): per-chat MCP toggle store isolates chats, computes token costs & >25% warning, and respects feature gate', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-g19-store-'));
  try {
    const file = join(dir, 'chat-mcp-toggles.json');
    const store = createChatMcpTogglesStore({ filePath: file });

    // Feature OFF: readDisabledServersForSession returns null even if a chat had entries.
    store.toggleServer('chat-a', 'playwright', false, 'sess-a');
    assert.equal(readDisabledServersForSession(file, 'sess-a'), null, 'must not filter when feature switch is OFF');

    // Feature ON: chat-a disables playwright; chat-b stays untouched!
    store.setFeatureEnabled(true);
    const offA = readDisabledServersForSession(file, 'sess-a');
    assert.ok(offA && offA.has('playwright'));
    assert.equal(readDisabledServersForSession(file, 'sess-b'), null);

    // Re-enabling playwright removes it cleanly.
    store.toggleServer('chat-a', 'playwright', true, 'sess-a');
    assert.equal(readDisabledServersForSession(file, 'sess-a'), null);

    // Token cost calculation & quarter-context warning.
    const bigTools = Array.from({ length: 40 }, (_, i) => ({
      name: `tool_${i}`,
      description: 'Performs a detailed operation against a remote workspace with structured arguments and validation.',
      inputSchema: { type: 'object', properties: { query: { type: 'string', description: 'Search expression' }, limit: { type: 'number' } } },
    }));
    const smallTools = [{ name: 'ping', description: 'Health check' }];
    assert.ok(estimateMcpServerTokens(bigTools) > 1500);

    const summaryAll = summarizeChatMcpServers(
      [{ name: 'big', tools: bigTools }, { name: 'small', tools: smallTools }],
      [],
      8192,
    );
    assert.equal(summaryAll.totalTools, 41);
    assert.equal(summaryAll.activeTools, 41);
    assert.equal(summaryAll.savedTokens, 0);
    assert.equal(summaryAll.overQuarterContext, true, 'active MCP tools > 25% of 8K window must flag warning');

    const summaryTrimmed = summarizeChatMcpServers(
      [{ name: 'big', tools: bigTools }, { name: 'small', tools: smallTools }],
      ['big'],
      8192,
    );
    assert.equal(summaryTrimmed.activeTools, 1);
    assert.ok(summaryTrimmed.savedTokens > 1500);
    assert.equal(summaryTrimmed.overQuarterContext, false);
    assert.deepEqual(summaryTrimmed.activeServers, ['small']);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
