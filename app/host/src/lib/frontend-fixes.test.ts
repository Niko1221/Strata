import test from 'node:test';
import assert from 'node:assert/strict';
import { installHostToken, TOKEN_HEADER, withHostToken } from './host-token';
import { setTranslationLanguage, tr } from './i18n';

test('installHostToken handles non-configurable and configurable getter-only window.fetch without throwing', async () => {
  const prevWin = (globalThis as Record<string, unknown>).window;
  const prevDoc = (globalThis as Record<string, unknown>).document;
  try {
    const calls: Array<{ input: RequestInfo | URL; init?: RequestInit }> = [];
    const fakeFetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ input, init });
      return new Response('ok');
    };
    const fakeDoc = { querySelector: () => ({ getAttribute: () => 'tok-test' }) };
    (globalThis as Record<string, unknown>).document = fakeDoc;

    // Non-configurable getter-only window.fetch (strict sandbox)
    const strictWin: Record<string, unknown> = { location: { href: 'https://ais-dev.run.app/' } };
    Object.defineProperty(strictWin, 'fetch', { get: () => fakeFetch, configurable: false });
    (globalThis as Record<string, unknown>).window = strictWin;
    assert.doesNotThrow(() => installHostToken());

    // withHostToken still attaches token for mutating same-origin /api/ requests only
    const postInit = withHostToken('/api/setup/dismiss', { method: 'POST' });
    assert.equal(new Headers(postInit?.headers).get(TOKEN_HEADER), 'tok-test');
    const getInit = withHostToken('/api/bootstrap', { method: 'GET' });
    assert.equal(new Headers(getInit?.headers).get(TOKEN_HEADER), null);
    const foreignInit = withHostToken('https://other.example/api/x', { method: 'POST' });
    assert.equal(new Headers(foreignInit?.headers).get(TOKEN_HEADER), null);

    // Configurable getter-only window.fetch gets wrapped cleanly
    const cfgWin: Record<string, unknown> = { location: { href: 'https://ais-dev.run.app/' } };
    Object.defineProperty(cfgWin, 'fetch', { get: () => fakeFetch, configurable: true });
    (globalThis as Record<string, unknown>).window = cfgWin;
    assert.doesNotThrow(() => installHostToken());
    await (cfgWin.fetch as typeof fetch)('/api/setup/dismiss', { method: 'POST' });
    assert.equal(new Headers(calls[0].init?.headers).get(TOKEN_HEADER), 'tok-test');
  } finally {
    if (prevWin === undefined) delete (globalThis as Record<string, unknown>).window;
    else (globalThis as Record<string, unknown>).window = prevWin;
    if (prevDoc === undefined) delete (globalThis as Record<string, unknown>).document;
    else (globalThis as Record<string, unknown>).document = prevDoc;
  }
});

test('i18n loads unified English catalog, caches non-English lookups, and clears cache on language switch', async () => {
  await setTranslationLanguage('fr');
  const first = tr('New chat');
  const second = tr('New chat');
  assert.equal(first, second);
  assert.notEqual(first, 'New chat');

  // Dynamic unknown string hits cache on second call without altering output
  assert.equal(tr('custom-model-path/foo.gguf'), 'custom-model-path/foo.gguf');
  assert.equal(tr('custom-model-path/foo.gguf'), 'custom-model-path/foo.gguf');

  // Switching to Spanish invalidates French cache
  await setTranslationLanguage('es');
  const esLabel = tr('New chat');
  assert.notEqual(esLabel, first);

  // Restore English
  await setTranslationLanguage('en');
  assert.equal(tr('New chat'), 'New chat');
});
