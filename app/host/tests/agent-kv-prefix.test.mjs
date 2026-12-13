import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { standardPreset } from '../server/agent/preset.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { apply as applyCompaction } from '../server/agent/plugins/strata-context.mjs';

const parseProfile = (opts) =>
  JSON.parse(buildProfile(opts).patch.split('\n').slice(1).join('\n'));

describe('KV prefix stability & Chat-only fast path (Step 5)', () => {
  it('standardPreset produces identical serialized config across repeated calls', () => {
    const a = JSON.stringify(standardPreset({ off: new Set(['search']), search: false, skillsDir: '/tmp/s', modelNames: false }));
    const b = JSON.stringify(standardPreset({ off: new Set(['search']), search: false, skillsDir: '/tmp/s', modelNames: false }));
    assert.equal(a, b);
  });

  it('omits tool-skill when materialized skillsDir has zero enabled skills, unless overridden (#H-4)', () => {
    const dir = mkdtempSync(join(tmpdir(), 'strata-skills-off-'));
    try {
      mkdirSync(join(dir, 'disabled-one'), { recursive: true });
      writeFileSync(
        join(dir, 'disabled-one', 'SKILL.md'),
        '---\nname: disabled-one\ndescription: "Off"\ndisable-model-invocation: true\n---\n\nBody.\n',
      );
      const entriesOff = parseProfile({ local: [], connections: [], skillsDir: dir });
      const pluginsOff = entriesOff.find(e => e.id === 'preset-standard').config.plugins;
      assert.equal(pluginsOff.some(p => p.id === 'tool-skill'), false);

      const prev = process.env.STRATA_AGENT_ALL_TOOLS;
      process.env.STRATA_AGENT_ALL_TOOLS = '1';
      try {
        const entriesOverride = parseProfile({ local: [], connections: [], skillsDir: dir });
        const pluginsOverride = entriesOverride.find(e => e.id === 'preset-standard').config.plugins;
        assert.equal(pluginsOverride.some(p => p.id === 'tool-skill'), true);
      } finally {
        if (prev === undefined) delete process.env.STRATA_AGENT_ALL_TOOLS;
        else process.env.STRATA_AGENT_ALL_TOOLS = prev;
      }

      mkdirSync(join(dir, 'enabled-one'), { recursive: true });
      writeFileSync(
        join(dir, 'enabled-one', 'SKILL.md'),
        '---\nname: enabled-one\ndescription: "On"\n---\n\nBody.\n',
      );
      const entriesOn = parseProfile({ local: [], connections: [], skillsDir: dir });
      const pluginsOn = entriesOn.find(e => e.id === 'preset-standard').config.plugins;
      assert.equal(pluginsOn.some(p => p.id === 'tool-skill'), true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('server routes mode === "chat" past the Harness without a warning notice', () => {
    const src = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
    assert.match(src, /const chatOnlyMode = body\.mode === 'chat';/);
    assert.match(src, /plainChat: body\.agent === false \|\| body\.tools === false \|\| chatOnlyMode,/);
    assert.match(src, /agentSkip && chatId && body\.agent !== false && body\.tools !== false && !chatOnlyMode/);
  });

  it('compaction disables thinking by default (#7385) and honors opt-in flag/env', async () => {
    const calls = [];
    const fakeLlm = {
      async resolveModelInfo() {
        return { context: { contextWindow: 32768 }, reasoning: { efforts: [{ id: 'off' }] } };
      },
      async *stream(opts) {
        calls.push(opts);
        yield { type: 'text-delta', index: 0, text: 'Summary' };
        yield { type: 'finish', reason: { kind: 'stop' } };
      },
    };
    const fakeCtx = {
      llm: fakeLlm,
      tokenMeter: null,
      inject: () => {},
      on: () => {},
    };
    const orig = process.env.STRATA_COMPACTION_REASONING;
    delete process.env.STRATA_COMPACTION_REASONING;
    try {
      applyCompaction(fakeCtx, {});
      for await (const _ of fakeLlm.stream({
        purpose: 'compaction',
        provider: 'strata-local',
        model: 'qwen',
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'hi' }] },
          { role: 'user', content: [{ type: 'text', text: 'summarise' }] },
        ],
      })) { /* drain */ }
      assert.equal(calls.at(-1)?.reasoningEffort, 'off');

      process.env.STRATA_COMPACTION_REASONING = 'on';
      for await (const _ of fakeLlm.stream({
        purpose: 'compaction',
        provider: 'strata-local',
        model: 'qwen',
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'hi' }] },
          { role: 'user', content: [{ type: 'text', text: 'summarise' }] },
        ],
      })) { /* drain */ }
      assert.equal(calls.at(-1)?.reasoningEffort, undefined);
    } finally {
      if (orig === undefined) delete process.env.STRATA_COMPACTION_REASONING;
      else process.env.STRATA_COMPACTION_REASONING = orig;
    }
  });
});
