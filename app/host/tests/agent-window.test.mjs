// The agent is not started on a window that leaves it no room (0.2.25, reproc proposal 2). An app chat began with about 10.5K tokens of system prompt
// and tools then; at a 16K window the Harness started compaction at 10,036 tokens, below that, and every step was a full re-read. It is about 5K now.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { AGENT_FIXED_TOKENS, AGENT_MIN_WORK_TOKENS, agentMinWindow, agentWindowNote, agentWindowVerdict } from '../server/agent/agent-window.mjs';

test('the floor leaves room for the fixed part and two or three tool results: 16K', () => {
  const min = agentMinWindow({});
  assert.ok(min > 12288 && min <= 16384, `floor ${min}`);
  const at = agentWindowVerdict(min, {});
  assert.ok(at.room >= AGENT_MIN_WORK_TOKENS, `room at the floor ${at.room}`);
  assert.ok(agentWindowVerdict(min - 1024, {}).room < AGENT_MIN_WORK_TOKENS);
});

test('windows by the table of the reproc measurement', () => {
  const ok = w => agentWindowVerdict(w, {}).ok;
  for (const w of [8192, 12288]) assert.equal(ok(w), false, `${w} leaves no room`);
  for (const w of [16384, 20480, 24576, 32768, 65536, 131072, 262144]) assert.equal(ok(w), true, `${w} works`);
  assert.equal(agentWindowVerdict(16384, {}).threshold, 11776);
  assert.ok(agentWindowVerdict(8192, {}).room < 0, 'at 8K the fixed part alone is over the compaction limit');
  assert.equal(agentWindowVerdict(32768, {}).room, 23593 - AGENT_FIXED_TOKENS);
});

test('an unknown window is not refused', () => {
  for (const w of [0, null, undefined, NaN]) assert.equal(agentWindowVerdict(w, {}).ok, true);
});

test('STRATA_AGENT_MIN_WINDOW moves or removes the floor', () => {
  assert.equal(agentWindowVerdict(16384, { STRATA_AGENT_MIN_WINDOW: 'off' }).ok, true);
  assert.equal(agentWindowVerdict(16384, { STRATA_AGENT_MIN_WINDOW: '0' }).ok, true);
  assert.equal(agentMinWindow({ STRATA_AGENT_MIN_WINDOW: '40000' }), 40000);
  assert.equal(agentWindowVerdict(32768, { STRATA_AGENT_MIN_WINDOW: '40000' }).ok, false);
  assert.equal(agentWindowVerdict(65536, { STRATA_AGENT_MIN_WINDOW: '40000' }).ok, true);
  assert.equal(agentMinWindow({ STRATA_AGENT_MIN_WINDOW: 'junk' }), agentMinWindow({}), 'a value that is no number is ignored');
});

test('the sentence names the window, the fixed part and a window to load', () => {
  const note = agentWindowNote(agentWindowVerdict(12288, {}));
  assert.match(note, /context of 12,288 tokens/);
  assert.match(note, /5,500 tokens of instructions and tools/);
  assert.match(note, /runs without the agent/);
  assert.match(note, /16,384 tokens or more/);
});

test('the chat turn asks the check before it starts the agent', () => {
  const source = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');
  assert.match(source, /import \{ agentWindowVerdict, agentWindowNote \} from '\.\/agent\/agent-window\.mjs';/);
  assert.match(source, /: !\(body\.remoteModel \|\| native\.hasLive\(\)\) \? 'The agent needs a loaded Strata model or an API model\.'\n\s+: agentWindowNoteFor\(body\);/);
  const fn = source.slice(source.indexOf('function agentWindowNoteFor(body)'), source.indexOf('async function runTurn('));
  assert.match(fn, /if \(body\?\.remoteModel \|\| !\(native\.hasLive\(\) \|\| body\?\.nativeModelId\)\) return null;/, 'an API model is never refused for its window');
  assert.match(fn, /native\.resolveInstance\(body\.nativeModelId \?\? native\.state\(\)\.defaultId\)\?\.context/);
});
