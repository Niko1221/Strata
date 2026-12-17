import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { ActivityGroups } from '../server/agent/deliverables.mjs';
import { AGENT_PROMPT } from '../server/agent/preset.mjs';

async function loadTs(relPath) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(`../src/${relPath}`, import.meta.url))],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

globalThis.window ??= globalThis;
globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
// Node has its own navigator (the computer's locale): the first-start language comes from it, so pin English here.
Object.defineProperty(globalThis, 'navigator', { value: { language: 'en', languages: ['en'] }, configurable: true });

test('AGENT_PROMPT discourages single-tool filler narration and promotes todo_write stages within length cap', () => {
  assert.ok(AGENT_PROMPT.length < 1600, `AGENT_PROMPT must stay <1600 chars, got ${AGENT_PROMPT.length}`);
  assert.match(AGENT_PROMPT, /Do not narrate each single tool call/);
  assert.match(AGENT_PROMPT, /todo_write/);
});

// #8170 / #8141 / #8109: since 0.2.27 the prompt said "Never narrate single tool calls" and "share only short bullet findings"; after a chain of tool calls the
// model then often ended the turn with nothing ("assistant stopped without a final reply"). The prompt must ask for a written answer at the end, and must not
// tell the model to stay silent.
test('AGENT_PROMPT asks for a final written answer after tool work and never tells the model to say nothing', () => {
  assert.match(AGENT_PROMPT, /always end with a short written answer/);
  assert.match(AGENT_PROMPT, /Never end a turn right after a tool result/);
  assert.doesNotMatch(AGENT_PROMPT, /Never narrate single tool calls/);
  assert.doesNotMatch(AGENT_PROMPT, /share only short bullet findings/);
});

test('ActivityGroups maps strata-visual-browser & workspace_search properly and skips todo_write noise', () => {
  const frames = [];
  const groups = new ActivityGroups({ emit: f => frames.push(f) });
  groups.card({ id: 'c1', name: 'todo_write', state: 'done' });
  assert.equal(frames.length, 0, 'todo_write does not create "Used 1 tool" clutter');

  groups.card({ id: 'c2', name: 'mcp__strata-visual-browser__open', state: 'done' });
  groups.card({ id: 'c3', name: 'mcp__strata-visual-browser__inspect_design', state: 'done' });
  groups.card({ id: 'c4', name: 'mcp__strata-memory__workspace_search', state: 'done' });
  groups.end();

  const last = frames.at(-1);
  assert.equal(last.counts.browser, 2);
  assert.equal(last.counts.search, 1);
  assert.equal(last.counts.other ?? 0, 0);
});

test('deriveStages extracts explicit todo_write stages and falls back cleanly on >=3 tool sequences', async () => {
  const S = await loadTs('components/StageChecklist.tsx');

  // Below 3 tools without todo_write: stays minimal (null)
  assert.equal(S.deriveStages([
    { id: '1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done' },
  ], true), null);

  // Explicit todo_write stages
  const fromTodos = S.deriveStages([
    {
      id: 't1',
      name: 'todo_write',
      args: {
        todos: [
          { content: 'Plan voxel renderer', status: 'completed' },
          { content: 'Build sparrow.html', status: 'in_progress' },
          { content: 'Verify in browser', status: 'pending' },
        ],
      },
      preview: '',
      effect: '',
      scope: 'read',
      state: 'done',
    },
  ], true);
  assert.equal(fromTodos.items.length, 3);
  assert.equal(fromTodos.doneCount, 1);
  assert.equal(fromTodos.activeIndex, 1);
  assert.equal(fromTodos.activeTitle, 'Build sparrow.html');

  // Auto-derived stages when model executes >= 3 non-todo tools
  const auto = S.deriveStages([
    { id: 'a1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done', durationMs: 1200 },
    { id: 'a2', name: 'write', args: {}, preview: '', effect: '', scope: 'write', state: 'done', durationMs: 8400 },
    { id: 'a3', name: 'mcp__strata-visual-browser__open', args: {}, preview: '', effect: '', scope: 'connected', state: 'running' },
  ], true);
  assert.equal(auto.items.length, 3);
  assert.equal(auto.activeIndex, 2);
  assert.match(auto.activeTitle, /Verify in browser/);
  assert.equal(S.formatStageDuration(4167_000), '1h 09m');
});

test('live-status replaces passive Waiting for the model with active stage/engine feedback and formats hours', async () => {
  const L = await loadTs('lib/live-status.ts');
  const waitingFrame = { seq: 1, phase: 'waiting', code: 'model-working', text: 'Working out the next step…', elapsedMs: 0, receivedAt: 0 };

  assert.equal(L.statusWords(waitingFrame), 'Waiting for the model…', 'legacy unit contract preserved');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'prompt' }), 'Reading context…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stageTitle: 'Verify in browser & preview' }), 'Verify in browser & preview…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'generating' }), 'Generating next step…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stalledSec: 52 }), 'No activity for 52s');
  assert.equal(L.formatTurnElapsed(0, 4167_000), '1h 09m');
  assert.equal(L.formatTurnElapsed(0, 64_000), '1m 04s');
});
