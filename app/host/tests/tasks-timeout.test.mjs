import assert from 'node:assert/strict';
import test from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { createTaskService } from '../server/tasks.mjs';

const taskInput = { title: 'Run report', prompt: 'Prepare the report.', frequency: 'daily', at: '09:00', timeZone: 'UTC' };

function serviceWithPendingRun() {
  let stored = [];
  const notifications = [];
  const service = createTaskService({
    read: () => stored,
    write: rows => { stored = structuredClone(rows); },
    notify: task => notifications.push({ status: task.status, error: task.error }),
    timeoutMs: 20,
    run: async (_task, signal) => {
      await delay(1000, null, { signal });
      return { text: 'Finished.' };
    },
  });
  return { service, notifications, saved: () => stored[0] };
}

test('a scheduled run that reaches its deadline records a timeout', async t => {
  const { service, notifications, saved } = serviceWithPendingRun();
  t.after(() => service.close());
  const task = service.put(taskInput);
  await service.execute(task.id);
  assert.equal(saved().status, 'cancelled');
  assert.equal(saved().error, 'Run timed out.');
  assert.deepEqual(notifications, [{ status: 'cancelled', error: 'Run timed out.' }]);
});

test('a manual stop keeps the stop message', async t => {
  const { service, notifications, saved } = serviceWithPendingRun();
  t.after(() => service.close());
  const task = service.put(taskInput);
  const execution = service.execute(task.id);
  service.stop(task.id);
  await execution;
  assert.equal(saved().status, 'cancelled');
  assert.equal(saved().error, 'Run stopped.');
  assert.deepEqual(notifications, [{ status: 'cancelled', error: 'Run stopped.' }]);
});
