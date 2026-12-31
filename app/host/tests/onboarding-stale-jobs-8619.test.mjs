import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';

const bundle = async entry => { const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node' }); return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`); };

test('#8619: resumed operations require matching IDs and owners and do not follow reused IDs', async () => {
  const { rememberChatJob, chatModelWork } = await bundle('./src/lib/chat-model-work');
  const job = {id:'old', state:'running', kind:'install', model:'q2_0', startedAt:'2026-01-01T00:00:00Z'};
  rememberChatJob('A',job,{id:'q2_0'});
  assert.equal(chatModelWork('A',{jobs:[job]},[]).job,job);
  assert.equal(chatModelWork('B',{jobs:[job]},[]).job,undefined);
  assert.equal(chatModelWork('A',{jobs:[]},[]).job,undefined);
  assert.equal(chatModelWork('A',{jobs:[{...job,startedAt:'2026-01-02T00:00:00Z'}]},[]).job,undefined);
});

test('#7742: the progress panel shows no 0% / 0.0 of N GB figure while nothing has moved', async () => {
  const source = await readFile(new URL('../src/components/NativeProgress.tsx', import.meta.url), 'utf8');
  assert.match(source, /const noFigure = !download \|\| !\(Number\(download\.done_gb\) > 0 \|\| Number\(download\.percent\) > 0\);/);
  assert.match(source, /const numbers = noFigure \? \(elapsed \? tr\('\{0\} s elapsed', \[elapsed\]\) : ''\) :/);
  assert.match(source, /data-indeterminate=\{percent === null \|\| undefined\}/);
});

test('#8619: abandoned wizard jobs do not revive on boot', async () => {
  const source = await readFile(new URL('../src/components/ChatWelcome.tsx', import.meta.url), 'utf8');
  assert.doesNotMatch(source, /setup\?.choices|tuneJobId/);
  assert.match(source, /chatModelWork\(/);
});
