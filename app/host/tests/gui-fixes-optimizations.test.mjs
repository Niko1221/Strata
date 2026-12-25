import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { brotliDecompressSync, gunzipSync } from 'node:zlib';
import { createDownloads } from '../server/downloads.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import { createRequestGuard } from '../server/request-guard.mjs';
import { createStaticHandler, isHashedAsset, selectEncoding, weakEtag } from '../server/static-assets.mjs';

test('downloads.list returns available:false instead of throwing when Control is absent', async () => {
  const downloads = createDownloads({ control: null });
  const list = await downloads.list();
  assert.deepEqual(list, { items: [], active: 0, worker: false, available: false });
  assert.throws(() => downloads.clear(), /This is part of the Strata app\./);
  assert.throws(() => downloads.add({ path: '/tmp/models' }), /This is part of the Strata app\./);
});

test('downloads.list returns available:true when Control is present', async () => {
  const downloads = createDownloads({
    control: {
      downloadsList: async () => ({ items: [{ id: 'd1', state: 'done' }], active: 0, worker: false }),
    },
  });
  const list = await downloads.list();
  assert.equal(list.available, true);
  assert.equal(list.items.length, 1);
});

test('native-control surfaces plain-language message instead of raw ENOENT lstat when repo path is missing', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-native-test-'));
  try {
    const missingRepo = join(dir, 'does-not-exist', 'Strata');
    const native = createNativeControl({ directory: dir, defaultRepo: missingRepo });
    const snapshot = await native.refresh(true);
    assert.equal(snapshot.available, false);
    assert.match(String(snapshot.error), /Choose the Strata repository folder containing setup\.py and tools\/strata_mcp\.py\./);
    assert.doesNotMatch(String(snapshot.error), /ENOENT|lstat/);
    await native.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('request-guard stays strict by default on 0.0.0.0 and requires explicit STRATA_ALLOW_IFRAME=1 for iframe previews', () => {
  const strictHosted = createRequestGuard({ port: 3000, bind: '0.0.0.0', env: {}, token: 'tok-strict' });
  assert.equal(strictHosted.mayHaveToken({ headers: { host: 'ais-dev.run.app', 'sec-fetch-site': 'cross-site' } }), false);
  assert.equal(strictHosted.refusal({ headers: { host: 'ais-dev.run.app', 'sec-fetch-site': 'cross-site' } }, '/api/bootstrap', 'GET')?.code, 'bad-site');

  const iframeHosted = createRequestGuard({ port: 3000, bind: '0.0.0.0', env: { STRATA_ALLOW_IFRAME: '1' }, token: 'tok-iframe' });
  assert.equal(iframeHosted.mayHaveToken({ headers: { host: 'ais-dev.run.app', 'sec-fetch-site': 'cross-site' } }), true);
  assert.equal(iframeHosted.refusal({ headers: { host: 'ais-dev.run.app', 'sec-fetch-site': 'cross-site' } }, '/api/bootstrap', 'GET'), null);
  assert.equal(
    iframeHosted.refusal(
      { headers: { host: 'localhost:3000', 'x-forwarded-host': 'ais-dev.run.app', origin: 'https://ais-dev.run.app', 'sec-fetch-site': 'cross-site', 'x-strata-token': 'tok-iframe' } },
      '/api/setup/dismiss',
      'POST',
    ),
    null,
  );
  assert.equal(
    iframeHosted.refusal(
      { headers: { host: 'ais-dev.run.app', origin: 'https://evil.example', 'sec-fetch-site': 'cross-site', 'x-strata-token': 'tok-iframe' } },
      '/api/setup/dismiss',
      'POST',
    )?.code,
    'bad-origin',
  );
  assert.equal(
    iframeHosted.refusal(
      { headers: { host: 'ais-dev.run.app', origin: 'https://ais-dev.run.app', 'sec-fetch-site': 'cross-site' } },
      '/api/setup/dismiss',
      'POST',
    )?.code,
    'bad-token',
  );
});

test('static-assets helpers classify encodings, hashed assets, and weak ETags', () => {
  assert.equal(selectEncoding('gzip, deflate, br'), 'br');
  assert.equal(selectEncoding('gzip, deflate'), 'gzip');
  assert.equal(selectEncoding('identity'), null);
  assert.equal(isHashedAsset('/assets/index-DC8JouHO.js'), true);
  assert.equal(isHashedAsset('/favicon.svg'), false);
  assert.match(weakEtag(4096, 1700000000000), /^W\/"[0-9a-f]+-[0-9a-f]+"$/);
});

test('static-assets serves Brotli/Gzip, immutable hashed assets, ETag 304, Range 206, and iframe headers', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-static-test-'));
  const dist = join(dir, 'dist');
  mkdirSync(join(dist, 'assets'), { recursive: true });
  const bigJs = 'export const msg = "' + 'strata-payload-'.repeat(200) + '";\n';
  const html = '<!doctype html><html><head><title>Strata</title></head><body>ok</body></html>';
  writeFileSync(join(dist, 'index.html'), html);
  writeFileSync(join(dist, 'assets', 'index-AbCdEf12.js'), bigJs);
  writeFileSync(join(dist, 'icon.svg'), '<svg>' + '<path d="M0 0"/>'.repeat(120) + '</svg>');

  const guard = createRequestGuard({ port: 0, bind: '127.0.0.1', env: {}, token: 'static-tok' });
  const handler = createStaticHandler({
    dist,
    guard,
    allowIframe: false,
    fallbackHtml: () => 'fallback',
    sendError: (res, status, message) => { res.writeHead(status); res.end(message); },
  });

  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    void handler(req, res, u.pathname);
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;

  const rawGet = (urlPath, headers = {}) => new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, path: urlPath, method: 'GET', headers }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) }));
    });
    req.on('error', reject);
    req.end();
  });

  try {
    // 1. Brotli compressed hashed asset + immutable cache header + ETag
    const brRes = await rawGet('/assets/index-AbCdEf12.js', { 'accept-encoding': 'gzip, br' });
    assert.equal(brRes.status, 200);
    assert.equal(brRes.headers['content-encoding'], 'br');
    assert.equal(brRes.headers['cache-control'], 'public, max-age=31536000, immutable');
    assert.equal(brRes.headers['vary'], 'Accept-Encoding');
    const etag = brRes.headers['etag'];
    assert.ok(etag);
    assert.ok(brRes.body.length < Buffer.byteLength(bigJs), 'Brotli response should be smaller than uncompressed JS');
    assert.equal(brotliDecompressSync(brRes.body).toString('utf8'), bigJs);

    // 2. Gzip compressed unhashed asset + standard max-age=3600
    const gzRes = await rawGet('/icon.svg', { 'accept-encoding': 'gzip' });
    assert.equal(gzRes.status, 200);
    assert.equal(gzRes.headers['content-encoding'], 'gzip');
    assert.equal(gzRes.headers['cache-control'], 'public, max-age=3600');
    assert.equal(gunzipSync(gzRes.body).toString('utf8').startsWith('<svg>'), true);

    // 3. ETag 304 Not Modified
    const notModRes = await rawGet('/assets/index-AbCdEf12.js', { 'if-none-match': etag });
    assert.equal(notModRes.status, 304);

    // 4. Range 206 Partial Content skips compression
    const rangeRes = await rawGet('/assets/index-AbCdEf12.js', { range: 'bytes=0-15', 'accept-encoding': 'br, gzip' });
    assert.equal(rangeRes.status, 206);
    assert.equal(rangeRes.headers['content-encoding'], undefined);
    assert.equal(rangeRes.body.toString('utf8'), bigJs.slice(0, 16));

    // 5. index.html injects token and keeps X-Frame-Options when allowIframe is false
    const idxRes = await rawGet('/', { 'accept-encoding': 'identity' });
    assert.equal(idxRes.status, 200);
    assert.equal(idxRes.headers['cache-control'], 'no-store');
    assert.equal(idxRes.headers['x-frame-options'], 'SAMEORIGIN');
    assert.ok(idxRes.body.toString('utf8').includes('<meta name="strata-token" content="static-tok">'));
  } finally {
    await new Promise(resolve => server.close(resolve));
    rmSync(dir, { recursive: true, force: true });
  }
});
