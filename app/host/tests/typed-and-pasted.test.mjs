import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';
import { mount, problems } from './helpers/small-react.mjs';
import { done, profile, start, until } from './helpers/two-windows-rig.mjs';

const load = async name => import(`data:text/javascript;base64,${Buffer.from((await transform(await readFile(new URL(`../src/lib/${name}.ts`, import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' })).code).toString('base64')}`);
const { parseDecimal, partialDecimal } = await load('decimal');
const { pastedFiles } = await load('pasted-files');

test('a decimal point can be typed step by step (#3736)', () => {
  for (const step of ['', '.', '0', '0.', '0.9', '0.95']) assert.equal(partialDecimal(step), true, step);
  assert.equal(parseDecimal('.'), null); assert.equal(parseDecimal('0.'), null);
  assert.equal(parseDecimal('0.95'), 0.95); assert.equal(parseDecimal('.95'), 0.95); assert.equal(parseDecimal('0,95'), 0.95); assert.equal(parseDecimal('20'), 20);
  assert.equal(partialDecimal('0.9x'), false); assert.equal(parseDecimal('1e3'), null);
});

test('a screenshot that is only in clipboard items is attached (#3748)', () => {
  const png = new File(['x'], 'image.png', { type: 'image/png' });
  const data = { files: [], items: [{ kind: 'file', type: 'image/png', getAsFile: () => png }, { kind: 'string', type: 'text/plain', getAsFile: () => null }] };
  const out = pastedFiles(data);
  assert.equal(out.length, 1); assert.equal(out[0].type, 'image/png'); assert.match(out[0].name, /^Pasted picture .*\.png$/);
  assert.equal(pastedFiles({ files: [png], items: [{ kind: 'file', type: 'image/png', getAsFile: () => png }] }).length, 1, 'never twice');
  assert.deepEqual(pastedFiles({ files: [], items: [{ kind: 'string', type: 'text/plain', getAsFile: () => null }] }), []);
});

test('/goal typed beside a file goes out as a command, with the file behind it; a message still has the file in front', async t => {
  const sent = [], ends = []; location.hash = '';
  const page = await (await profile(t, { get: path => path === '/api/model-providers' ? { catalog: [], connections: [{ id: 'c1', name: 'S', baseUrl: 'http://127.0.0.1:9', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } : null,
    stream: async (_, { message, requestId, words }, frame) => { sent.push(message); ends.push(words); frame({ ...start, requestId }); frame({ ...done, requestId }); } })).open();
  await page.refreshModelProviders(); page.newSession(); page.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); const screen = mount(page.ChatScreen); t.after(() => screen.close());
  const original = 'The page must be GREEN.', content = 'File: spec.txt\n\n' + original, file = { id: 'f1', name: 'spec.txt', size: original.length, kind: 'text', content, original };
  for (const [words, whole] of [['/goal implement the attached spec', `/goal implement the attached spec\n\n${content}`], ['Read this.', `${content}\n\nRead this.`]]) {
    await until(() => screen.find('Composer')[0]?.props.streaming === false, 'the message box is free: ' + problems.join(' | '));
    const { props } = screen.find('Composer')[0], n = sent.length; props.onSubmit(words, props.composerRef.current, [file]);
    await until(() => sent.length > n, 'it is sent: ' + page.said().join()); assert.equal(sent[n], whole);
  }
  assert.deepEqual(ends, ['/goal implement the attached spec'.length, undefined], 'the host is told where the words of the command end');
});
