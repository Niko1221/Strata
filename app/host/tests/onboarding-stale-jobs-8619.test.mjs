import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';

const bundle = async entry => { const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node' }); return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`); };

test('#8619: saved job ids the host does not know are dropped; known ones stay', async () => {
  const { staleJobIds } = await bundle('./src/lib/onboarding-jobs');
  const jobs = [{ id: 'job-a' }, { id: 'job-b' }];
  assert.deepEqual(staleJobIds({ installJobId: 'gone', tuneJobId: 'job-b' }, jobs, true), { installJobId: '' });
  assert.deepEqual(staleJobIds({ installJobId: 'job-a', tuneJobId: 'old' }, jobs, true), { tuneJobId: '' });
  assert.deepEqual(staleJobIds({ installJobId: 'x', tuneJobId: 'y' }, [], true), { installJobId: '', tuneJobId: '' });
  assert.deepEqual(staleJobIds({ installJobId: 'job-a', tuneJobId: 'job-b' }, jobs, true), {});
  assert.deepEqual(staleJobIds({ installJobId: '', tuneJobId: '' }, jobs, true), {});
  assert.deepEqual(staleJobIds({ installJobId: 'x' }, jobs, false), {}, 'nothing is judged before the host has answered');
  assert.deepEqual(staleJobIds({ installJobId: 'x' }, undefined, true), {});
});

test('#7742: the progress panel shows no 0% / 0.0 of N GB figure while nothing has moved', async () => {
  const source = await readFile(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(source, /const noFigure = !download \|\| !\(Number\(download\.done_gb\) > 0 \|\| Number\(download\.percent\) > 0\);/);
  assert.match(source, /const numbers = noFigure \? '' :/);
  assert.match(source, /data-indeterminate=\{percent === null \|\| undefined\}/);
});

test('#8619: the wizard applies it once, when the host first answers', async () => {
  const source = await readFile(new URL('../src/components/GuidedSetup.tsx', import.meta.url), 'utf8');
  assert.match(source, /staleJobIds\(\{ installJobId, tuneJobId \}, native\.jobs, true\)/);
  assert.match(source, /jobsChecked\.current/);
  assert.match(source, /setInstallJobId\(''\)/);
});
