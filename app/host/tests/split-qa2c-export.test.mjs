import test from 'node:test';
import assert from 'node:assert/strict';
import { captureSnapshot, fixture, snapshotCard, diagnosticsText } from './helpers/monitor-snapshot.mjs';

test('the selected model and source freeze at capture, with matching public name controls', () => {
  const input = fixture();
  const shot = captureSnapshot(input);
  const summary = snapshotCard(shot, { model: true }).summary;
  assert.match(summary, /Qwen3\.8-Flash-Next · Q2_0 · 32K/);
  assert.match(summary, /Sample data/);
  assert.match(summary, /24\.8 tok\/s/);
  assert.doesNotMatch(summary, /RTX|secret|998|999/);
  input.model.family = 'different';
  input.data.outputTps = 0;
  input.data.history[0].outputTps = -1;
  input.data.requests[1].tps = 0;
  assert.equal(snapshotCard(shot, { model: true }).summary, summary);
  assert.deepEqual(shot.history, [20, null, 24.8]);
  const last = snapshotCard(shot, { gpu: true, last: true });
  assert.match(last.summary, /21\.0 tok\/s/);
  assert.match(last.summary, /NVIDIA RTX 4090/);
  assert.doesNotMatch(JSON.stringify(last), /secret|Qwen|24\.8 tok/);
  assert.deepEqual(shot.requests, []);
});

test('aggregate and custom models never silently expose another model, alias or path', () => {
  const input = fixture();
  const all = snapshotCard(captureSnapshot({ ...input, model: undefined }), { model: true });
  assert.match(all.summary, /All models \(2\)/);
  assert.doesNotMatch(all.summary, /Qwen|secret|24\.8/);
  assert.deepEqual(all.history, []);
  input.catalog[0].sizes[0].custom = true;
  input.gpuName = '/Users/secret-path';
  input.data.outputTps = NaN;
  input.data.history = [];
  const local = snapshotCard(captureSnapshot({ ...input, stale: true }), { model: true, gpu: true });
  assert.match(local.summary, /Local model/);
  assert.match(local.summary, /Updates paused/);
  assert.doesNotMatch(local.summary, /Qwen|secret|NaN|undefined|Q2_0/);
});

test('diagnostic request facts are bounded, scoped and opt-in', () => {
  const input = fixture();
  input.data.requests.push(...Array(50).fill(input.data.requests[1]));
  const shot = captureSnapshot({ ...input, diagnostics: true });
  assert.equal(shot.requests.length, 12);
  const { summary } = snapshotCard(shot, {});
  assert.equal(diagnosticsText(shot, {}, summary), summary);
  const report = diagnosticsText(shot, { requests: true, system: true }, summary);
  assert.match(report, /Recent requests/);
  assert.match(report, /57\.0%/);
  assert.doesNotMatch(report, /998|999|secret|RTX|Qwen/);
});

test('Last reply keeps a separate, clearly identified recent history window across image and summary', () => {
  const input = fixture();
  const shot = captureSnapshot(input);
  const now = snapshotCard(shot, { last: false });
  const reply = snapshotCard(shot, { last: true });
  assert.equal(reply.plotLabel, 'Recent history at capture · 3 samples · tok/s');
  assert.equal(reply.plotLabel, now.plotLabel);
  assert.notEqual(reply.value, now.value);
  assert.ok(reply.summary.includes(reply.plotLabel));
  input.data.history.length = 1;
  assert.match(snapshotCard(captureSnapshot(input), {}).plotLabel, /1 sample ·/);
});
