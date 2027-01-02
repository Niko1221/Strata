import test from 'node:test';
import assert from 'node:assert/strict';
import { nativeModelEntries } from '../server/native-models.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const metrics = (id, state='idle') => ({ instance_id:id, live:{state}, engine:{model:'same',max_context:32768}, requests:[] });
async function load(t, readMetrics) {
  const f = nativeFixture({readMetrics});
  t.after(f.cleanup);
  const c = f.control;
  await c.refresh(true);
  const job = await finishJob(c,c.operation('load',{model:'iq2_xs'}).id);
  return [c,job.result.instanceId];
}

test('/v1/models keeps a lazy model and its alias listed across load and idle unload (#12761)', async t => {
  let state = 'unloaded';
  const [c] = await load(t, () => metrics('first', state));
  for (const [live, expected] of [['unloaded', 'unloaded'], ['generating', 'loaded'], ['idle', 'loaded'], ['unloaded', 'unloaded']]) {
    state = live;
    await c.poll();
    const rows = nativeModelEntries(c.readyInstances());
    assert.deepEqual(rows.map(r => r.id), ['iq2_xs', 'chat']);
    assert.equal(rows[1].alias_of, rows[0].id);
    for (const row of rows) assert.deepEqual(row.status, { value: expected });
  }
});

test('resume preserves an idle-unloaded worker and blocks a replacement even on the same model and port', async t => {
  let payload = metrics('first');
  const [c,id] = await load(t,()=>payload);
  payload = metrics('first','unloaded');
  const state = await c.resumeAfterSleep();
  assert.equal(state.instances[0].phase,'unloaded');
  assert.equal(c.resolveInstance(id).id,id);
  const listed = () => nativeModelEntries(c.readyInstances());
  assert.equal(listed()[0].context_length, 32768);
  for (const identity of ['second', undefined]) {
    payload = metrics(identity);
    const latest = await c.resumeAfterSleep();
    assert.equal(latest.instances[0].phase,'unavailable');
    assert.equal(latest.instances[0].metrics,null);
    assert.deepEqual(listed(), [], 'a replaced worker must disappear from /v1/models');
    assert.throws(()=>c.resolveInstance(id), /not ready/);
  }
  payload = metrics('first');
  await c.poll();
  assert.equal(c.resolveInstance(id).phase,'idle');
  assert.equal(listed()[0].meta.instanceId, id);
});

test('a late poll cannot restore a previous server after wake', async t => {
  let resolve;
  let delay = false, current = 'one';
  const [c,id] = await load(t,()=>delay ? new Promise(r=>resolve=r) : metrics(current));
  delay = true;
  const before = c.poll();
  await new Promise(r=>setImmediate(r));
  assert.equal(typeof resolve,'function');
  delay = false; current = 'two';
  assert.equal((await c.resumeAfterSleep()).instances[0].phase,'unavailable');
  resolve(metrics('one'));
  await before;
  await new Promise(r=>setImmediate(r));
  assert.throws(()=>c.resolveInstance(id), /not ready/);
});

test('legacy workers without process telemetry retain authenticated polling', async t => {
  const [c,id] = await load(t,()=>metrics(undefined));
  await c.resumeAfterSleep();
  assert.equal(c.resolveInstance(id).phase,'idle');
});

test('a stale route stays reserved for browser exclusion but cannot receive Harness calls', async t => {
  let id = 'a';
  const [c,worker] = await load(t,()=>metrics(id,'unloaded'));
  await c.poll();
  const {port} = c.resolveInstance(worker);
  id = 'b';
  await c.resumeAfterSleep();
  assert.equal(c.readyInstances().length,0);
  assert.throws(()=>c.resolveInstance(worker), /not ready/);
  assert.deepEqual(c.reservedPorts(),[port]);
});
