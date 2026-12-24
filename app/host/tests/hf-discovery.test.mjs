/** Hugging Face Hub discovery: the architecture filter, the cache, the offline path and the screen's action handler. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  CACHE_FILE, SUPPORTED_ARCHITECTURES, catalogEntry, createHfDiscovery, createHfDiscoveryApi,
  ggufFiles, hfArchitecture, quantFromFile, quantsOf,
} from '../server/hf-discovery.mjs';

const reply = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });

/** A stand-in Hub: the search list, then one info answer per repository (or an HTTP failure). */
function fakeHub({ search = [], details = {}, fail = {} } = {}) {
  const calls = [];
  const fetchImpl = async (url, options = {}) => {
    calls.push({ url: String(url), options });
    if (String(url).includes('/api/models?')) return reply(search);
    const repo = decodeURIComponent(String(url).match(/\/api\/models\/(.+?)\?blobs=true$/)[1]);
    if (fail[repo]) return reply({ error: 'no' }, fail[repo]);
    if (!(repo in details)) return reply({ error: 'not found' }, 404);
    return reply(details[repo]);
  };
  return { fetchImpl, calls };
}

function scratch(t) {
  const directory = mkdtempSync(join(tmpdir(), 'strata-hf-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  return directory;
}

const goodRepo = {
  id: 'acme/Good-GGUF',
  cardData: { model_name: 'Good Model' },
  gguf: { architecture: 'qwen35moe' },
  downloads: 12,
  siblings: [
    { rfilename: 'Good-Q4_K_M.gguf', lfs: { size: 1000 } },
    { rfilename: 'Good-Q4_K_M-00002-of-00002.gguf', size: 500 },
    { rfilename: 'Good-Q8_0.gguf', size: 2000 },
    { rfilename: 'mmproj-F16.gguf', size: 10 },
    { rfilename: 'README.md' },
  ],
};

test('the architecture filter lists supported architectures and skips the rest', async t => {
  const directory = scratch(t);
  const { fetchImpl, calls } = fakeHub({
    search: [{ id: 'acme/Good-GGUF', downloads: 12 }, { id: 'acme/Bad-GGUF' }, { id: 'acme/Private-GGUF', private: true }],
    details: {
      'acme/Good-GGUF': goodRepo,
      'acme/Bad-GGUF': { id: 'acme/Bad-GGUF', gguf: { architecture: 'unknown-arch' }, siblings: [{ rfilename: 'Bad-Q4_K_M.gguf', size: 5 }] },
    },
  });
  const service = createHfDiscovery({ directory, fetchImpl });
  const payload = await service.refresh({ search: 'good' });
  assert.equal(payload.schema, 1);
  assert.equal(payload.models.length, 1);
  const [entry] = payload.models;
  assert.equal(entry.family, 'qwen36');
  assert.equal(entry.architecture, 'qwen35moe');
  assert.equal(entry.repo, 'acme/Good-GGUF');
  assert.equal(entry.name, 'Good Model');
  assert.deepEqual(entry.quants.map(row => row.quant), ['Q4_K_M', 'Q8_0']);
  assert.equal(entry.quants[0].bytes, 1500);                    // both shards added up
  assert.equal(entry.quants[0].files.length, 2);
  assert.equal(entry.bytes, 3500);
  assert.equal(calls[0].url.includes('filter=gguf'), true);
  assert.equal(calls.some(call => call.url.includes('Private-GGUF')), false);
});

test('architecture metadata is read from the GGUF, the config, or the HF class name', () => {
  assert.equal(hfArchitecture({ gguf: { architecture: 'hy_v4_flash' } }), 'hy_v4_flash');
  assert.equal(hfArchitecture({ config: { model_type: 'deepseek_v2' } }), 'deepseek2');
  assert.equal(hfArchitecture({ config: { architectures: ['Qwen35MoeForCausalLM'] } }), 'qwen35moe');
  assert.equal(hfArchitecture({ config: { model_type: 'qwen3_moe' } }), 'qwen3moe');
  assert.equal(SUPPORTED_ARCHITECTURES.llama, 'universal');
  assert.equal(hfArchitecture({ gguf: { architecture: 'unknown-arch' }, config: { model_type: 'qwen' } }), null);
  assert.equal(hfArchitecture({}), null);
  assert.ok(Object.keys(SUPPORTED_ARCHITECTURES).includes('inkling2_loop'));
  assert.equal(quantFromFile('Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf'), 'UD-Q4_K_XL');
  assert.equal(quantFromFile('model-q4_k_m.gguf'), 'Q4_K_M');
  assert.equal(quantFromFile('mmplens.gguf'), null);
  assert.deepEqual(ggufFiles([{ rfilename: 'a-Q4_K_M.gguf', size: 3 }, { rfilename: 'mmproj-F16.gguf', size: 2 }]).map(f => f.name), ['a-Q4_K_M.gguf']);
  assert.equal(quantsOf([{ name: 'a-Q4_K_M.gguf', bytes: null }])[0].sized, false);
});

test('an entry needs a supported architecture and at least one named GGUF file', () => {
  assert.equal(catalogEntry({ id: 'acme/X-GGUF', siblings: [{ rfilename: 'X-Q4_K_M.gguf', size: 9 }] }, 'unknown-arch'), null);
  assert.equal(catalogEntry({ id: 'acme/X-GGUF', siblings: [{ rfilename: 'X.gguf', size: 9 }] }, 'qwen'), null);
  assert.equal(catalogEntry({ id: 'not a repo', siblings: [{ rfilename: 'X-Q4_K_M.gguf', size: 9 }] }, 'qwen'), null);
  const entry = catalogEntry({ id: 'acme/X-GGUF', siblings: [{ rfilename: 'X-Q4_K_M.gguf', size: 9 }] }, 'qwen');
  assert.equal(entry.id, 'hf-acme-x-gguf');
  assert.equal(entry.name, 'X');
});

test('the cache is written atomically, read back, and never replaced by a failed refresh', async t => {
  const directory = scratch(t);
  const hub = fakeHub({ search: [{ id: 'acme/Good-GGUF' }], details: { 'acme/Good-GGUF': goodRepo } });
  const service = createHfDiscovery({ directory, fetchImpl: hub.fetchImpl, now: () => new Date('2026-12-19T00:00:00Z') });
  assert.equal(service.cached(), null);
  const payload = await service.refresh({});
  assert.equal(payload.fetchedAt, '2026-12-19T00:00:00.000Z');
  assert.deepEqual(service.cached(), payload);
  const file = join(directory, CACHE_FILE);
  const saved = readFileSync(file, 'utf8');
  const offline = createHfDiscovery({ directory, fetchImpl: async () => { throw new Error('no network'); } });
  assert.equal(offline.cached().models.length, 1);
  await assert.rejects(offline.refresh({}), /Could not reach the Hugging Face Hub/);
  assert.equal(readFileSync(file, 'utf8'), saved);             // a failed refresh leaves the old answer alone
  writeFileSync(file, '{ not json');
  assert.equal(offline.cached(), null);
});

test('no network happens before an explicit refresh; a timeout is reported in plain words', async t => {
  const directory = scratch(t);
  let calls = 0;
  const service = createHfDiscovery({ directory, fetchImpl: async () => { calls += 1; throw new Error('offline'); } });
  assert.equal(service.cached(), null);
  assert.equal(calls, 0);                                       // construction and cache reads are silent
  await assert.rejects(service.refresh({}), /Could not reach the Hugging Face Hub/);
  const hanging = (url, init) => new Promise((resolve, reject) => {
    init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
  });
  const slow = createHfDiscovery({ directory, fetchImpl: hanging, timeoutMs: 20 });
  await assert.rejects(slow.refresh({}), err => err.name === 'TimeoutError' && /did not answer in time/.test(err.message));
});

test('unreadable and private repositories are skipped, not fatal', async t => {
  const directory = scratch(t);
  const { fetchImpl } = fakeHub({
    search: [{ id: 'acme/Good-GGUF' }, { id: 'acme/Gone-GGUF' }, { id: 'acme/Broken-GGUF' }, { id: 'acme/Hidden-GGUF' }],
    details: {
      'acme/Good-GGUF': goodRepo,
      'acme/Broken-GGUF': { id: 'acme/Broken-GGUF', gguf: { architecture: 'qwen35moe' }, siblings: [] },
      'acme/Hidden-GGUF': { id: 'acme/Hidden-GGUF', private: true, gguf: { architecture: 'qwen35moe' }, siblings: [{ rfilename: 'H-Q4_K_M.gguf', size: 1 }] },
    },
    fail: { 'acme/Gone-GGUF': 404 },
  });
  const payload = await createHfDiscovery({ directory, fetchImpl }).refresh({});
  assert.deepEqual(payload.models.map(entry => entry.repo), ['acme/Good-GGUF']);
});

test('the screen action handler serves the cache, refreshes, and reports failures', async t => {
  const directory = scratch(t);
  const hub = fakeHub({ search: [{ id: 'acme/Good-GGUF' }], details: { 'acme/Good-GGUF': goodRepo } });
  const api = createHfDiscoveryApi(createHfDiscovery({ directory, fetchImpl: hub.fetchImpl }));
  assert.equal(await api.handle({ method: 'GET', path: '/api/other' }), null);
  const before = await api.handle({ method: 'GET', path: '/api/hf-discovery' });
  assert.equal(before.status, 200);
  assert.equal(before.body.cached, null);
  const refreshed = await api.handle({ method: 'POST', path: '/api/hf-discovery/refresh', body: { search: 'good', limit: 5 } });
  assert.equal(refreshed.status, 200);
  assert.equal(refreshed.body.models.length, 1);
  const after = await api.handle({ method: 'GET', path: '/api/hf-discovery' });
  assert.equal(after.body.cached.models[0].repo, 'acme/Good-GGUF');
  const bad = await api.handle({ method: 'POST', path: '/api/hf-discovery/refresh', body: { limit: 999 } });
  assert.equal(bad.status, 400);
  assert.match(bad.body.error, /1 to 50/);
  const offline = createHfDiscoveryApi(createHfDiscovery({ directory, fetchImpl: async () => { throw new Error('offline'); } }));
  const failed = await offline.handle({ method: 'POST', path: '/api/hf-discovery/refresh', body: {} });
  assert.equal(failed.status, 400);
  assert.match(failed.body.error, /Could not reach/);
});

test('Hub pagination ranks across families and queues only complete pinned sets', async t => {
  const revision = 'a'.repeat(40);
  const file = n => ({ rfilename: 'model-IQ2_XXS-0000' + n + '-of-00002.gguf', lfs: { size: 20, sha256: 'b'.repeat(64) } });
  const glm = { id: 'acme/GLM-5.4-Uncensored', downloads: 100, gguf: { architecture: 'glm-loop' },
    siblings: [file(2), file(1)], sha: revision };
  const muse = { ...glm, id: 'acme/Muse-Abliterated', gguf: { architecture: 'muse-glimmer' }, downloads: 10, siblings: [file(1)] };
  let tagRequests = 0;
  const fetchImpl = async url => {
    if (!url.includes('models?')) return reply(url.includes('Muse') ? muse : glm);
    const parsed = new URL(url);
    if (parsed.searchParams.getAll('filter').includes('uncensored')) {
      tagRequests++;
      assert.equal(parsed.searchParams.has('search'), false);
      return reply([muse, glm]);
    }
    assert.equal(parsed.searchParams.get('search'), 'Uncensored');
    assert.equal(parsed.searchParams.get('sort'), 'downloads');
    if (parsed.searchParams.get('cursor') === 'more') return reply([glm]);
    return new Response(JSON.stringify([glm]), { headers: { link: '<https://huggingface.co/api/models?cursor=more>; rel="next"' } });
  };
  const hub = createHfDiscovery({ directory: scratch(t), fetchImpl });
  const page = await hub.refresh({ search: 'Uncensored' });
  assert.equal(page.nextCursor, 'more');
  assert.deepEqual(page.models.map(row => row.repo), [glm.id, muse.id]);
  const next = await hub.refresh({ search: 'Uncensored', cursor: page.nextCursor });
  assert.equal(tagRequests, 1);
  assert.equal(next.nextCursor, null);
  assert.deepEqual(next.models.map(row => row.family), ['glm54', 'glimmer']);
  assert.equal(next.models[0].choices[0].bytes, 40);
  assert.deepEqual(next.models[1].choices, []);
  const selected = { revision, repo: glm.id, file: file(1).rfilename };
  assert.equal(hub.selection(selected).name, selected.file);
  assert.throws(() => hub.selection({ ...selected, repo: muse.id }));
  assert.throws(() => hub.selection({ ...selected, file: file(2).rfilename }));
  assert.throws(() => hub.selection({ ...selected, revision: 'main' }));
});

test('a closed screen aborts the Hub request', async t => {
  const directory = scratch(t);
  let seenSignal = null;
  const hanging = (url, init) => new Promise((resolve, reject) => {
    seenSignal = init.signal;
    init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
  });
  const api = createHfDiscoveryApi(createHfDiscovery({ directory, fetchImpl: hanging }));
  const controller = new AbortController();
  const pending = api.handle({ method: 'POST', path: '/api/hf-discovery/refresh', body: {}, signal: controller.signal });
  controller.abort();
  const answer = await pending;
  assert.equal(seenSignal.aborted, true);
  assert.equal(answer.status, 504);
});
