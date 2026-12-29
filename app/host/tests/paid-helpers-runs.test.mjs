/**
 * The reason why a workflow could not use an online model stands at that run, in the foreground and in the background, and nowhere else
 * (plugins/strata-models.mjs, events.mjs). Real Harness, scripted servers; skips loudly without STRATA_HARNESS_DIR.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { PRIVATE, REASON, notes, rig, skip, until } from './helpers/paid-rig.mjs';

const win = process.platform === 'win32', SHELL = win ? 'pwsh' : 'bash';
const cloud = `await agent('SCRIPT:echo ${PRIVATE}', { provider: 'api-paid', model: 'cloud-model' })`;
const flow = (name, script, more) => ({ script, meta: { name, description: 'second opinion' }, ...more });
test('the reason stands at the run it belongs to: in the background, beside another job, and never at a later workflow', { skip }, async t => {
  const r = await rig(t), later = n => flow('mixed', `const cloud = ${cloud}; const own = await agent('SCRIPT:slow ${n}'); return { cloud, own: own.length }`, { run_in_background: true });
  const jobOf = (kind, at = -1) => r.heard(/as job workflow-|background job (?:pwsh|bash)-\S+ started|started background job/).flatMap(s => s.match(new RegExp(`${kind}-\\w+`, 'g')) ?? []).at(at);
  const innocent = async chat => {
    const { frames } = await r.turn(chat, 'workflow', flow('innocent', "return await agent('SCRIPT:echo FINE')"));
    assert.match(r.read(), /innocent[^]*FINE/);
    assert.doesNotMatch(r.read(), REASON, `${chat}: a workflow that asked for no online model`);
    assert.deepEqual(notes(frames), [], chat);
  };
  // Beside a command that ends first. No page is open at the end of either.
  writeFileSync(join(r.ws, win ? 'build.ps1' : 'build.sh'), win ? 'while (-not (Test-Path go.txt)) { Start-Sleep -Milliseconds 100 }; Write-Output BUILD-OK' : 'while [ ! -e go.txt ]; do sleep 0.1; done; echo BUILD-OK\n');
  await r.turn('beside', SHELL, { command: win ? './build.ps1' : 'bash ./build.sh', description: 'Build', run_in_background: true });
  await r.turn('beside', 'workflow', later(400));
  assert.ok(await until(() => r.local.requests.some(q => q.directive === 'slow')), 'the online helper was refused, the own one works');
  writeFileSync(join(r.ws, 'go.txt'), '');
  const notice = kind => r.heard(new RegExp(`^background job ${kind}-`))[0];
  assert.ok(await until(() => notice(SHELL) && notice('workflow') && !r.bridge.isRunning('beside')), 'both have ended');
  assert.doesNotMatch(notice(SHELL), REASON, 'the build has nothing to do with it');
  assert.match(notice('workflow'), /Nothing was sent to the online model Cloud Large\. .*without naming a model/);
  const page = [];
  for (const w of r.woken) r.bridge.attach({ ...w, onFrame: f => page.push(f) });
  const shown = page.filter(f => f.type === 'resync');
  assert.equal(shown.map(f => f.content).join('').split('The online model Cloud Large was not used for this').length, 2, 'a page that comes later has the line, once');
  assert.ok(shown.some(f => f.said.some(s => s.values?.[0] === 'Cloud Large')), 'with its key, for the language of the person');
  await r.turn('beside', 'job_output', { job_id: jobOf('workflow') });
  assert.match(r.read(), /cloud[^]*null[^]*own/);
  assert.doesNotMatch(r.read(), REASON, 'said once');
  // The model waits for the run, so no notice comes.
  await r.turn('waits', 'workflow', later(150));
  const { frames } = await r.turn('waits', 'job_output', { job_id: jobOf('workflow'), wait: true, timeout_ms: 60_000 });
  assert.match(r.read(), /cloud[^]*null[^]*Nothing was sent to the online model Cloud Large/);
  assert.deepEqual(notes(frames), ['Cloud Large']);
  await innocent('waits');
  // Ended by the model, so no notice comes either.
  const slow = r.local.requests.filter(q => q.directive === 'slow').length;
  await r.turn('ended', 'workflow', later(4000));
  assert.ok(await until(() => r.local.requests.filter(q => q.directive === 'slow').length > slow));
  await r.turn('ended', 'job_kill', { job_id: jobOf('workflow') });
  await innocent('ended');
  assert.equal(r.online.requests.length, 0, 'the online model got nothing');
});

test('the reason of a workflow with two online models and a long result, and of one that breaks on the null', { skip }, async t => {
  const r = await rig(t);
  const long = await r.turn('long', 'workflow', flow('long', `const none = [${cloud}, await agent('SCRIPT:echo x', { provider: 'api-paid', model: 'cloud-two' })]; const a = await agent('SCRIPT:fill 1000'); return { none, a: [a, a, a, a, a] }`));
  assert.match(r.read().slice(-900), /online model Cloud Large, Cloud Two\.[^]*Full formatted result stored at:/);
  assert.deepEqual(notes(long.frames), ['Cloud Large, Cloud Two']);
  const broken = await r.turn('broken', 'workflow', flow('broken', `return (${cloud}).length`));
  assert.match(r.read(), /workflow run failed[^]*Nothing was sent to the online model Cloud Large/);
  assert.deepEqual(notes(broken.frames), ['Cloud Large']);
  // One that never began, beside a run that still works: that run keeps its reason until it is asked for or ended.
  await r.turn('beside', 'workflow', flow('works', `const none = ${cloud}; return await agent('SCRIPT:slow 4000')`, { run_in_background: true }));
  assert.ok(await until(() => r.local.requests.some(q => q.directive === 'slow')));
  const job = /as job (workflow-\w+)/.exec(r.read())[1], wrong = await r.turn('beside', 'workflow', flow('wrong', 'return ('));
  assert.match(r.read(), /Error/);
  assert.doesNotMatch(r.read(), REASON);
  assert.deepEqual(notes(wrong.frames), []);
  const ended = await r.turn('beside', 'job_kill', { job_id: job });
  assert.match(r.read(), /cancellation[^]*Nothing was sent to the online model Cloud Large/);
  assert.deepEqual(notes(ended.frames), ['Cloud Large']);
  assert.equal(r.online.requests.length, 0, 'the online models got nothing');
});
