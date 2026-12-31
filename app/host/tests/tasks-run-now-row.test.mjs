// Visual walkthrough (GUI-VIS-1117, finding 7a): "Run now" was disabled on the task list row while a model was ready, and enabled inside the task:
// the row asked only the older runtime (library.loaded), the task page asked the native app's instances too (#5383).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const tasks = readFileSync(new URL('../src/screens/Tasks.tsx', import.meta.url), 'utf8').replace(/\r\n/g, '\n');

test('the list row and the task page decide "Run now" by the same canRun, and a running task can always be stopped', () => {
  assert.match(tasks, /<TaskEditor[^>]*canRun=\{canRun\}/, 'drafting and running use the same local model');
  assert.match(tasks, /<RunAction task=\{task\} operation=\{operation\} canRun=\{canRun\}/);
  assert.match(tasks, /<RunAction\s+primary\s+task=\{currentTask\}\s+operation=\{operations.get\(currentTask.id!\)\}\s+canRun=\{canRun\}/);
  assert.match(tasks, /const load = !running && !canRun/);
  assert.match(tasks, /disabled=\{!!operation \|\| \(!!task.archived && !running\)\}/);
  assert.match(tasks, /inflight.current.has\(id\)/, 'in-flight actions lock only one task');
});
