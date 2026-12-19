import test from 'node:test';
import assert from 'node:assert/strict';
import { createEngineStep } from '../server/engine-step.mjs';

const GB = 1e9;
function control({ usable = false, check, update, checkError = null } = {}) {
  const calls = [];
  return {
    calls,
    async engine() { calls.push('engine'); return { usable }; },
    async updateCheck() { calls.push('updateCheck'); if (checkError) throw new Error(checkError); return check; },
    async update(options) { calls.push(['update', options.engine, options.control]); return update(options); },
  };
}
const offer = (status = 'install', extra = {}) => ({ engine: { status, installed: null, offered: { version: '0.1.46' }, download_bytes: 0.5 * GB, ...extra } });
const updated = { ok: true, results: [{ component: 'engine', status: 'updated', installed_after: { version: '0.1.46' } }] };

test('no engine installed: the step downloads it with the model and reports the stages in order', async () => {
  const seen = [];
  const c = control({
    check: offer(),
    update: async ({ onEvent }) => {
      onEvent({ event: 'progress', percent: 50, done: 0.25 * GB, total: 0.5 * GB });
      onEvent({ event: 'phase', phase: 'verify', message: 'Checking' });
      onEvent({ event: 'phase', phase: 'test', message: 'Test-starting' });
      onEvent({ event: 'phase', phase: 'switch', message: 'Switching' });
      return updated;
    },
  });
  const step = createEngineStep({ control: c, onChange: p => seen.push(p.state) });
  const part = await step.run();
  assert.deepEqual(c.calls, ['engine', 'updateCheck', ['update', true, false]], 'the engine only: Control and the app are not part of a model install');
  assert.deepEqual([...new Set(seen)], ['checking', 'downloading', 'verifying', 'testing', 'switching', 'done']);
  assert.equal(part.state, 'done');
  assert.equal(part.version, '0.1.46');
  assert.equal(step.summaryNote(), null);
});

test('one combined total: model and engine bytes add up, the model-only numbers stay in the parts list', async () => {
  const c = control({ check: offer(), update: async ({ onEvent }) => { onEvent({ event: 'progress', percent: 40, done: 0.2 * GB, total: 0.5 * GB }); return new Promise(() => {}); } });
  const step = createEngineStep({ control: c });
  void step.run();
  await new Promise(r => setTimeout(r, 5));
  const install = { running: true, step: 'Downloading', download: { file: 'model-00001.gguf', percent: 10, done_gb: 6, remaining_gb: 60 } };
  const merged = step.merge(install);
  assert.equal(merged.download.done_gb, 6.2);
  assert.equal(merged.download.remaining_gb, 60.3);
  assert.equal(merged.download.percent, Math.round(100 * 6.2 / 66.5));
  assert.equal(merged.download.file, 'model-00001.gguf', 'the model is still the part that is moving');
  assert.deepEqual(merged.parts.map(p => p.kind), ['model', 'engine']);
  assert.deepEqual([merged.parts[0].done_gb, merged.parts[0].total_gb], [6, 66]);
  assert.equal(merged.engine.state, 'downloading');
  assert.equal(install.download.done_gb, 6, 'merge does not change its input');
});

test('a failed engine download keeps the model and says how to retry', async () => {
  const c = control({ check: offer(), update: async () => { throw new Error('the connection dropped'); } });
  const step = createEngineStep({ control: c });
  const part = await step.run();
  assert.equal(part.state, 'failed');
  assert.equal(part.retry, 'Update engine');
  assert.match(part.message, /^Your model is ready\. The engine for this PC couldn't be downloaded\. .*Update engine in Settings/);
  assert.doesNotMatch(part.message, /dropped|HTTP|exit|sha/i);
  assert.match(part.details, /connection dropped/, 'the reason is kept for the Details disclosure');
  assert.equal(step.summaryNote(), part.message);
  const merged = step.merge({ running: false, download: { file: 'm', percent: 100, done_gb: 10, remaining_gb: 0 } });
  assert.equal(merged.download.remaining_gb, 0, 'a failed engine does not leave the progress bar short');
});

test('a feed that cannot be reached is reported as a failed check, with or without an engine on disk', async () => {
  const none = await createEngineStep({ control: control({ usable: false, checkError: 'could not be read' }) }).run();
  assert.equal(none.state, 'failed');
  const step = createEngineStep({ control: control({ usable: true, checkError: 'could not be read' }) });
  const have = await step.run();
  assert.equal(have.state, 'failed', 'a failed update check is never reported as "installed"');
  assert.match(have.message, /^Your model is ready\. Strata could not check for a newer engine, so the engine you have stays in use\./);
  assert.equal(have.retry, 'Update engine');
  assert.equal(step.summaryNote(), have.message);
});

test('an engine that is already current downloads nothing; one with no package for this PC is a failure', async () => {
  const c = control({ usable: true, check: { engine: { status: 'current', installed: { version: '0.1.46' } } } });
  const part = await createEngineStep({ control: c }).run();
  assert.equal(part.state, 'current');
  assert.deepEqual(c.calls, ['engine', 'updateCheck']);
  const none = await createEngineStep({ control: control({ usable: false, check: { engine: { status: 'none-for-this-pc', reasons: ['0.1.46 is for linux-x86_64, this PC is windows-x86_64'] } } }) }).run();
  assert.equal(none.state, 'failed');
  assert.doesNotMatch(none.message, /windows-x86_64/);
  assert.match(none.details, /windows-x86_64/);
});

test('without a component updater the step is skipped and never throws', async () => {
  const part = await createEngineStep({ control: {} }).run();
  assert.equal(part.state, 'skipped');
  assert.equal(createEngineStep({ control: {} }).merge(null), null);
});

test('#4823: an engine that already works is not replaced without saying from which version to which, and that the old one is kept', async () => {
  const messages = [];
  const c = control({
    usable: true,
    check: offer('available', { installed: { version: '0.1.54' }, offered: { version: '0.1.55' } }),
    update: async ({ onEvent }) => { onEvent({ event: 'progress', percent: 30, done: 0.15 * GB, total: 0.5 * GB }); return { ok: true, results: [{ component: 'engine', status: 'updated', installed_after: { version: '0.1.55' } }] }; },
  });
  const step = createEngineStep({ control: c, onChange: p => messages.push(p.message) });
  const part = await step.run();
  assert.match(messages.find(m => /Updating/.test(m)), /^Updating the engine from 0\.1\.54 to 0\.1\.55\. The engine you have now is kept, and Settings can go back to it\.$/);
  assert.ok(messages.includes('Updating the engine from 0.1.54 to 0.1.55: 30%'));
  assert.equal(part.message, 'The engine was updated from 0.1.54 to 0.1.55. Settings can go back to the one you had.');
});

test('#6830: a pinned engine (rolled back to, or chosen in Settings) is never replaced by a model install or a settings change', async () => {
  const c = control({
    usable: true,
    check: offer('available', { installed: { version: '0.1.64' }, offered: { version: '0.1.66' }, pinned: '0.1.64-windows-x86_64-cuda-cuda13' }),
    update: async () => { throw new Error('the updater must not run'); },
  });
  const messages = [];
  const part = await createEngineStep({ control: c, onChange: p => messages.push(p.message) }).run();
  assert.deepEqual(c.calls, ['engine', 'updateCheck'], 'no update call');
  assert.equal(part.state, 'current');
  assert.equal(part.version, '0.1.64');
  assert.equal(part.message, 'The engine you chose (0.1.64) stays in use. A newer one (0.1.66) is offered: Settings > Engine switches to it.');
  // not pinned: the behaviour of #4823 is unchanged
  const free = control({ usable: true, check: offer('available', { installed: { version: '0.1.54' }, offered: { version: '0.1.55' }, pinned: null }), update: async () => ({ ok: true, results: [{ component: 'engine', status: 'updated', installed_after: { version: '0.1.55' } }] }) });
  assert.equal((await createEngineStep({ control: free }).run()).state, 'done');
  // pinned but no engine usable at all: it is still fetched
  const none = control({ usable: false, check: offer('install', { pinned: '0.1.64-x' }), update: async () => updated });
  assert.equal((await createEngineStep({ control: none }).run()).state, 'done');
});

test('a model install keeps a usable engine the user pinned even when a newer version is offered', async () => {
  const pinned = '0.1.64-linux-x86_64-cuda-cuda12';
  const c = control({
    usable: true,
    check: offer('available', { installed: { version: '0.1.64', folder: pinned }, offered: { version: '0.1.66' },
      pinned, download_bytes: 0 }),
    update: async () => updated,
  });
  const part = await createEngineStep({ control: c }).run();
  assert.equal(part.state, 'current');
  assert.equal(part.version, '0.1.64');
  assert.deepEqual(c.calls, ['engine', 'updateCheck']);
});

test('a stale pin does not block acquiring a usable engine for the model', async () => {
  const c = control({
    usable: true,
    check: offer('available', { installed: { version: '0.1.45', folder: '0.1.45-linux-x86_64-cuda-cuda12' },
      pinned: '0.1.44-linux-x86_64-cuda-cuda12' }),
    update: async () => updated,
  });
  const part = await createEngineStep({ control: c }).run();
  assert.equal(part.state, 'done');
  assert.deepEqual(c.calls, ['engine', 'updateCheck', ['update', true, false]]);
});

test('#6830 (the word of the Control side): person_chose after a rollback keeps the engine in use and its pin; a settings save never calls the updater', async () => {
  const c = control({
    usable: true,
    check: offer('available', { installed: { version: '0.1.64' }, offered: { version: '0.1.66' }, person_chose: true, installed_locally: '0.1.66', note: 'you went back to 0.1.64' }),
    update: async () => { throw new Error('the updater must not run: it would drop the pin and the skip'); },
  });
  const part = await createEngineStep({ control: c }).run();
  assert.deepEqual(c.calls, ['engine', 'updateCheck']);
  assert.equal(part.state, 'current');
  assert.equal(part.version, '0.1.64');
  // the same check without it (nobody went back): the update with the model goes on as before
  const free = control({ usable: true, check: offer('available', { installed: { version: '0.1.64' }, offered: { version: '0.1.66' } }), update: async () => ({ ok: true, results: [{ component: 'engine', status: 'updated', installed_after: { version: '0.1.66' } }] }) });
  assert.equal((await createEngineStep({ control: free }).run()).state, 'done');
});

test('a first engine keeps the plain download words', async () => {
  const messages = [];
  const c = control({ check: offer(), update: async () => updated });
  const step = createEngineStep({ control: c, onChange: p => messages.push(p.message) });
  await step.run();
  assert.ok(messages.includes('Downloading the engine for this PC…'));
  assert.ok(!messages.some(m => /Updating the engine from/.test(m)));
});

test('rc1 fix #8: the step runs for a Qwen model, so it asks for the Strata engine in the check and in the update (an Inkling-only PC would otherwise answer not-used)', async () => {
  const asked = [];
  const c = {
    async engine() { return { usable: false }; },
    async updateCheck(options = {}) { asked.push(['check', options.wantEngine === true]); return offer(); },
    async update(options) { asked.push(['update', options.wantEngine === true]); return updated; },
  };
  const part = await createEngineStep({ control: c }).run();
  assert.equal(part.state, 'done');
  assert.deepEqual(asked, [['check', true], ['update', true]]);
});
