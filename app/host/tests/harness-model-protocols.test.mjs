// The Anthropic and the Responses protocol of the staged pi-ai (app/desktop/scripts/harness-model-protocols.mjs): a stated zero of cached tokens
// is kept, and a call whose arguments came without a delta is handed on as text too. The fixtures are the exact MIT-licensed files of
// @earendil-works/pi-ai 1.1.0 (fixtures/pi-ai-LICENSE). With STRATA_HARNESS_DIR they run with their real imports, else only the text is checked.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { HARNESS_PROTOCOL_PATCHES as patches, patchStagedHarnessProtocols, patchedProtocolSource } from '../../desktop/scripts/harness-model-protocols.mjs';
import { patchedUsageSource } from '../../desktop/scripts/harness-usage.mjs';

const fixture = name => readFileSync(new URL(`./fixtures/pi-ai-1.1.0-${name}.js.fixture`, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const originals = [fixture('anthropic-messages'), fixture('openai-responses-shared')];
const sha256 = data => createHash('sha256').update(data).digest('hex'), FLAG = Symbol.for('strata.explicitCacheZeros');
const root = process.env.STRATA_HARNESS_DIR, live = { skip: root ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.' };

test('the pinned sources and the patch: one exact place for every edit, and a second run or a changed text refuses', () => {
  originals.forEach((source, i) => {
    assert.equal(sha256(source), patches[i].beforeSha256, 'the fixture is the pinned file');
    const patched = patchedProtocolSource(source, i);
    assert.notEqual(patched, source);
    assert.throws(() => patchedProtocolSource(patched, i), /already patched/);
    assert.throws(() => patchedProtocolSource('another text', i), /expected exactly one/);
    assert.throws(() => patchedProtocolSource(source + source, i), /expected exactly one/);
  });
});

function staged(t, { sources = originals, version = '1.1.0' } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-protocols-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const files = patches.map(p => join(dir, p.file));
  mkdirSync(join(files[0], '..'), { recursive: true });
  files.forEach((f, i) => writeFileSync(f, sources[i]));
  writeFileSync(join(dir, 'node_modules', '@earendil-works', 'pi-ai', 'package.json'), JSON.stringify({ name: '@earendil-works/pi-ai', version }));
  return { dir, files };
}

test('staging: both files are patched once and recorded; another version, other bytes, a link or a second run change nothing', t => {
  const f = staged(t);
  assert.deepEqual(patchStagedHarnessProtocols(f.dir), patches.map((p, i) => ({ ...p, afterSha256: sha256(readFileSync(f.files[i])) })));
  const once = f.files.map(x => readFileSync(x, 'utf8'));
  assert.throws(() => patchStagedHarnessProtocols(f.dir), /Unexpected input SHA-256/);
  assert.deepEqual(f.files.map(x => readFileSync(x, 'utf8')), once);
  assert.throws(() => patchStagedHarnessProtocols(staged(t, { version: '1.1.1' }).dir), /Unexpected package/);
  const other = staged(t, { sources: [originals[0], originals[1] + ' '] });
  assert.throws(() => patchStagedHarnessProtocols(other.dir), /Unexpected input SHA-256/);
  assert.equal(readFileSync(other.files[0], 'utf8'), originals[0], 'the first file is untouched when the second does not fit');
  const l = staged(t); linkSync(l.files[1], l.files[1] + '.other');
  assert.throws(() => patchStagedHarnessProtocols(l.dir), /unlinked staged copy/);
});

test('the installer applies the patches in the order of the pin, and the pin names exactly these bytes', () => {
  const stage = readFileSync(new URL('../../desktop/scripts/stage-harness.mjs', import.meta.url), 'utf8'), pin = JSON.parse(readFileSync(new URL('../../desktop/harness-pin.json', import.meta.url), 'utf8'));
  assert.match(stage, /import \{ patchStagedHarnessProtocols \} from '\.\/harness-model-protocols\.mjs';/);
  assert.match(stage, /const patches = \[[^\]]*\.\.\.patchStagedHarnessProtocols\(out\), \.\.\.patchStagedHarnessUsage\(out, pin\)\];/);
  const at = pin.patches.findIndex(p => p.id === patches[0].id);
  assert.deepEqual(pin.patches.slice(at, at + 2), patches.map((p, i) => ({ id: p.id, package: p.package, file: p.file, afterSha256: sha256(patchedProtocolSource(originals[i], i)) })));
  assert.equal(pin.patches[at + 2].id, 'strata-pi-ai-cache-zero-v1');
});

/** One of the two files, shipped or patched, loaded beside links to the staged package. */
async function load(t, index, patched) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-protocols-')), link = join(dir, 'node_modules');
  symlinkSync(join(root, 'node_modules'), link, 'junction');
  t.after(() => { unlinkSync(link); rmSync(dir, { recursive: true, force: true }); });   // the link first, never what it points to
  const dist = join(root, 'node_modules/@earendil-works/pi-ai/dist'), url = path => pathToFileURL(join(dist, 'api', path)).href;
  const source = patched ? patchedProtocolSource(originals[index], index) : originals[index], file = join(dir, 'm.mjs');
  writeFileSync(file, source.replace(/((?:from|import\()\s*")(\.\.?\/[^"]+)"/g, (_, head, path) => `${head}${url(path)}"`));
  return import(pathToFileURL(file).href);
}
const MODEL = { id: 'm', provider: 'p', api: 'x', cost: { input: 1, output: 1, cacheRead: 1, cacheWrite: 1 }, contextWindow: 9999, maxTokens: 99, reasoning: false, input: ['text'], baseUrl: 'http://127.0.0.1:9' };

async function responses(mod, events) {
  const output = { role: 'assistant', content: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: {} }, stopReason: 'pending' }, seen = [];
  await mod.processResponsesStream((async function* () { yield* structuredClone(events); })(), output, { push: e => seen.push(structuredClone({ ...e, partial: undefined })) }, MODEL, {});
  return { seen, output, raw: seen.filter(e => e.type === 'toolcall_delta').map(e => e.delta).join('') };
}
const call = (args, { added = '', deltas = [], done = null, usage } = {}) => {
  const item = { type: 'function_call', id: 'fc', call_id: 'c', name: 'write', arguments: args };
  return [{ type: 'response.output_item.added', output_index: 0, item: { ...item, arguments: added } }, ...deltas.map(delta => ({ type: 'response.function_call_arguments.delta', output_index: 0, delta })),
    ...(done === null ? [] : [{ type: 'response.function_call_arguments.done', output_index: 0, arguments: done }]), { type: 'response.output_item.done', output_index: 0, item },
    { type: 'response.completed', response: { id: 'r', status: 'completed', output: [item], usage } }];
};

test('Responses: a call without deltas: its raw text is lost (shipped), or handed on (patched); with deltas nothing changes', live, async t => {
  const [shipped, patched] = [await load(t, 1, false), await load(t, 1, true)], half = '{"file_path":"a","content":"hal', whole = half + 'f"}';
  for (const events of [call(half), call(half, { added: half }), call('', { added: half })]) {
    const a = await responses(shipped, events), b = await responses(patched, events);
    assert.equal(a.raw, ''); assert.equal(a.output.content[0].arguments.content, 'hal', 'closed by guesswork');
    assert.equal(b.raw, half, 'the text shows that it is not whole');
  }
  for (const events of [call(whole, { deltas: [half, 'f"}'], done: whole }), call(whole, { deltas: [half, 'f"}'] }), call(whole, { added: whole, deltas: [whole] }), call(whole, { done: whole }), call('')]) {
    const a = await responses(shipped, events), b = await responses(patched, events);
    assert.deepEqual(b.seen, a.seen); assert.deepEqual(b.output, a.output);
  }
  assert.equal((await responses(patched, call(whole, { deltas: [half] }))).raw, whole, 'the end that no delta carried');
});

test('Responses: a stated zero is marked, a missing count is not, and nothing else changes', live, async t => {
  const [shipped, patched] = [await load(t, 1, false), await load(t, 1, true)];
  const usage = input_tokens_details => ({ input_tokens: 10, output_tokens: 2, total_tokens: 12, input_tokens_details });
  for (const [details, flag] of [[{ cached_tokens: 0 }, 1], [{ cached_tokens: 0, cache_write_tokens: 0 }, 3], [{ cached_tokens: 4, cache_write_tokens: 0 }, 2], [{}, undefined], [{ cached_tokens: null }, undefined], [undefined, undefined]]) {
    const a = await responses(shipped, call('{}', { usage: usage(details) })), b = await responses(patched, call('{}', { usage: usage(details) }));
    assert.equal(a.output.usage[FLAG], undefined); assert.equal(b.output.usage[FLAG], flag, JSON.stringify(details));
    assert.equal(JSON.stringify(b.output), JSON.stringify(a.output));
  }
});

test('Anthropic: a stated zero is marked, a missing count is not, and nothing else changes', live, async t => {
  const mods = [await load(t, 0, false), await load(t, 0, true)];
  const run = async (mod, start, delta = {}) => {
    const events = [{ type: 'message_start', message: { id: 'm', model: 'm', usage: { input_tokens: 10, output_tokens: 1, ...start } } }, { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'hi' } }, { type: 'content_block_stop', index: 0 }, { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2, ...delta } }, { type: 'message_stop' }];
    const body = events.map(e => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
    const client = { beta: { messages: { create: () => ({ asResponse: async () => new Response(body, { headers: { 'content-type': 'text/event-stream' } }) }) } } };
    const s = mod.stream(MODEL, { messages: [{ role: 'user', content: 'x', timestamp: 0 }] }, { client }); let last; for await (const e of s) last = e;
    assert.equal(last.type, 'done', JSON.stringify(last).slice(0, 300));
    return last.message;
  };
  for (const [start, flag, delta] of [[{ cache_read_input_tokens: 0, cache_creation_input_tokens: 0 }, 3], [{ cache_read_input_tokens: 0, cache_creation_input_tokens: 7 }, 1], [{}, undefined], [{ cache_read_input_tokens: null }, undefined],
    [{ cache_read_input_tokens: 0 }, 1, { cache_read_input_tokens: 5 }], [{}, 3, { cache_read_input_tokens: 0, cache_creation_input_tokens: 0 }], [{ cache_read_input_tokens: null }, 1, { cache_read_input_tokens: 0 }], [{ cache_read_input_tokens: 0 }, 1, {}]]) {
    const [a, b] = [await run(mods[0], start, delta), await run(mods[1], start, delta)];
    assert.equal(a.usage[FLAG], undefined); assert.equal(b.usage[FLAG], flag, JSON.stringify(start)); assert.deepEqual({ ...b.usage }, { ...a.usage });
    if (delta?.cache_read_input_tokens) assert.equal(b.usage.cacheRead, 5);
  }
});

test('the marker is the one that the usage mapping of harness-usage.mjs reads', () => {
  const mapper = '\t\t...usage.cacheRead > 0 ? { cacheReadTokens: usage.cacheRead } : {},\n\t\t...usage.cacheWrite > 0 ? { cacheWriteTokens: usage.cacheWrite } : {}';
  const map = new Function('usage', `return {\n${patchedUsageSource(mapper, 1)}\n};`), usage = { cacheRead: 0, cacheWrite: 0 };
  assert.deepEqual(map(usage), {});
  assert.deepEqual(map(Object.defineProperty(usage, FLAG, { value: 1 })), { cacheReadTokens: 0 });
});
