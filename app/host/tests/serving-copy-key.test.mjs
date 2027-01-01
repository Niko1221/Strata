import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as serving from '../server/serving.mjs';

test('G-26 (#12197): serving.state() never leaks plaintext API key while readApiKey() returns it on demand', () => {
  const prev = serving.readApiKey();
  try {
    const secret = 'sk-strata-unit-test-12197-abcd';
    const next = serving.patch({ apiKey: secret });
    assert.equal(next.access.apiKeySet, true);
    assert.equal(next.access.apiKeyHint, 'Ends in abcd');
    assert.ok(!JSON.stringify(next).includes(secret), 'GET /api/serving state must never expose plaintext key');
    assert.equal(serving.readApiKey(), secret);

    const cleared = serving.patch({ apiKey: null });
    assert.equal(cleared.access.apiKeySet, false);
    assert.equal(serving.readApiKey(), null);
  } finally {
    serving.patch({ apiKey: prev });
  }
});

test('G-26 (#12197): isLoopbackAddress and index.mjs guard POST /api/serving/key to loopback same-origin only', () => {
  assert.equal(serving.isLoopbackAddress('127.0.0.1'), true);
  assert.equal(serving.isLoopbackAddress('::1'), true);
  assert.equal(serving.isLoopbackAddress('::ffff:127.0.0.1'), true);
  assert.equal(serving.isLoopbackAddress('192.168.1.42'), false);
  assert.equal(serving.isLoopbackAddress(''), false);

  const indexSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const servingSrc = readFileSync(new URL('../src/screens/Serving.tsx', import.meta.url), 'utf8');
  assert.match(indexSrc, /if \(is\('POST', '\/api\/serving\/key'\)\)/);
  assert.match(indexSrc, /isLoopbackAddress\(req\.socket\?\.remoteAddress\)/);
  assert.match(servingSrc, /\/api\/serving\/key/);
  assert.match(servingSrc, /buttonLabel="Copy API key"/);
});
