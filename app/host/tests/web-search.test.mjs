// The agent's keyless web search against a MOCKED, rate-limited DuckDuckGo: spaced requests, a session cache, a cooldown that doubles,
// Bing as the second source, and one plain sentence (with the place to add a key) when every source refuses.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createDuckDuckGoSearch, blockedMessage, UNREACHABLE_MESSAGE } from '../server/web-search-ddg.mjs';
import { bingTarget, parseBingResults, bingLooksBlocked } from '../server/web-search-bing.mjs';
import { apply as applySearch } from '../server/agent/plugins/strata-search.mjs';

const BING = readFileSync(new URL('./fixtures/bing-results.html', import.meta.url), 'utf8');
const DDG = `<div class="result"><h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fddg.example%2Fa">DDG one</a></h2>
<a class="result__snippet" href="x">First snippet</a></div>
<div class="result"><h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fddg.example%2Fb">DDG two</a></h2></div>`;
const ANOMALY = '<html><body><div class="anomaly-modal">Unfortunately, bots use DuckDuckGo too.</div></body></html>';

/** A fake clock whose sleep moves time, and a fake web: `script(url, n)` decides each answer. */
function world(script, { random = () => 0.5 } = {}) {
  let t = 5_000_000;
  const calls = [];
  const fetch = async (url, init) => {
    const at = t;
    const call = { url: String(url), method: init?.method ?? 'GET', at, headers: init?.headers ?? {} };
    calls.push(call);
    const out = await script(call, calls.length);
    if (out instanceof Error) throw out;
    return out;
  };
  const search = createDuckDuckGoSearch({ fetch, now: () => t, sleep: async ms => { t += ms; }, random });
  return { search, calls, advance: ms => { t += ms; }, clock: () => t, hostCalls: host => calls.filter(c => c.url.includes(host)) };
}
const page = (body, status = 200, headers = {}) => new Response(body, { status, headers });
const duck = url => /duckduckgo\.com/.test(url);

/** The person's own service answers with `own`, the pages of the free search with `free`. A minute lasts a second here. */
const real = globalThis.fetch, clock = AbortSignal.timeout;
async function keyed(t, own, free, signal) {
  t.after(() => { globalThis.fetch = real; AbortSignal.timeout = clock; delete process.env.STRATA_TEST_KEY; });
  AbortSignal.timeout = ms => clock.call(AbortSignal, ms / 60); globalThis.fetch = async (url, init) => (/exa\.ai/.test(url) ? own(init) : free());
  let provider; process.env.STRATA_TEST_KEY = 'k'; applySearch({ web: { registerSearchProvider: p => { provider = p; } } }, { provider: 'exa', keyEnv: 'STRATA_TEST_KEY' });
  return Promise.race([provider.search({ query: 'heat' }, signal ?? new AbortController().signal).catch(e => e), new Promise(r => setTimeout(r, 4000, 'still open'))]);
}
const silent = () => new Response(new ReadableStream({ start: c => c.enqueue(new TextEncoder().encode('{"results":[')) }));

test('an own search service that says nothing, or stops after its headers, gives way to the free search; Stop ends it at once', async t => {
  for (const own of [init => new Promise((_, no) => init.signal?.addEventListener('abort', () => no(init.signal.reason))), silent]) {
    const found = await keyed(t, own, () => page(DDG));
    assert.equal(found.sources?.length, 2, String(found)); assert.match(found.content, /Exa could not be used: Exa did not answer within 30 seconds\. These results come from the free search/);
  }
  const stop = new AbortController(); setTimeout(() => stop.abort(), 50); assert.equal((await keyed(t, silent, () => page(DDG), stop.signal)).code, 'WEB_ABORTED');
  const later = new AbortController(), e = await keyed(t, () => page('{}', 402), () => { later.abort(); throw later.signal.reason; }, later.signal);
  assert.deepEqual([e.code, e.message], ['WEB_ABORTED', 'The search was cancelled.'], 'Stop during the free search is a stop, not a refusal of both');
});

test('the service of the person\'s own key refuses: the free search answers and says so, and the service is left alone for a while', async t => {
  const before = globalThis.fetch; t.after(() => { globalThis.fetch = before; delete process.env.STRATA_TEST_SEARCH_KEY; });
  process.env.STRATA_TEST_SEARCH_KEY = 'k';
  for (const [service, name, status] of [['exa', 'Exa', 402], ['exa', 'Exa', 401], ['perplexity', 'Perplexity', 429]]) {
    const asked = []; let provider;
    globalThis.fetch = async url => { asked.push(new URL(String(url)).host); return duck(String(url)) ? page(DDG) : page('{"error":"no credit"}', status); };
    applySearch({ web: { registerSearchProvider: p => { provider = p; } } }, { provider: service, keyEnv: 'STRATA_TEST_SEARCH_KEY' });
    const found = await provider.search({ query: 'strata' });
    assert.deepEqual(found.sources.map(s => s.url), ['https://ddg.example/a', 'https://ddg.example/b'], `${service} ${status}`);
    assert.match(found.content, new RegExp(`^\\(${name} could not be used: .*These results come from the free search\\.\\)$`));
    await provider.search({ query: 'strata' });
    assert.equal(asked.filter(h => !duck(h)).length, 1, `${name} is not asked again at once: ${asked}`);
  }
});

for (const refusal of [400, 413, 422]) test(`the service refuses one question (${refusal}) and the free search is limited: the model reads both reasons, and the next question goes to the service again`, async t => {
  const before = globalThis.fetch; t.after(() => { globalThis.fetch = before; delete process.env.STRATA_TEST_SEARCH_KEY; });
  process.env.STRATA_TEST_SEARCH_KEY = 'k';
  let provider, status = refusal; const asked = [];
  globalThis.fetch = async url => { asked.push(new URL(String(url)).host); return String(url).includes('exa.ai') ? page(status === 200 ? '{"results":[{"url":"https://e.example"}]}' : '{"error":"the query is too long"}', status) : page(ANOMALY, 202); };
  applySearch({ web: { registerSearchProvider: p => { provider = p; } } }, { provider: 'exa', keyEnv: 'STRATA_TEST_SEARCH_KEY' });
  const e = await provider.search({ query: 'one' }).then(() => assert.fail('no refusal'), x => x);
  assert.equal(e.code, 'WEB_RATE_LIMITED'); assert.match(e.message, /^Exa could not be used: .*the query is too long.* Web search is limited right now, for about \d+ min\./);
  assert.match(e.message, /tell the person, .* that web search was limited and why Exa could not be used\.$/); assert.doesNotMatch(e.message, /a search key/, 'there is one');
  status = 200; asked.length = 0;
  assert.deepEqual([(await provider.search({ query: 'two' })).sources, asked], [[{ url: 'https://e.example' }], ['api.exa.ai']]);
});

test('requests to one source are spaced 2.5 s or more apart, never in a burst', async () => {
  const w = world(() => page(DDG));
  for (const q of ['one', 'two', 'three', 'four']) await w.search.search({ query: q });
  const at = w.calls.map(c => c.at);
  assert.equal(at.length, 4);
  for (let i = 1; i < at.length; i++) assert.ok(at[i] - at[i - 1] >= 2500, `gap ${i}: ${at[i] - at[i - 1]} ms`);
});

test('the request looks like the page\'s own form post: browser headers, Referer, Origin, no hidden tricks', async () => {
  const w = world(() => page(DDG));
  await w.search.search({ query: 'strata' });
  const [c] = w.calls;
  assert.equal(c.method, 'POST');
  assert.match(c.headers['user-agent'], /Mozilla\/5\.0 .*Chrome\/\d+/);
  assert.equal(c.headers.referer, 'https://html.duckduckgo.com/');
  assert.equal(c.headers.origin, 'https://html.duckduckgo.com');
  assert.equal(c.headers['sec-fetch-mode'], 'navigate');
  assert.match(c.headers['accept-language'], /en/);
});

test('the same question is answered from the session cache, even while DuckDuckGo is refusing', async () => {
  let refuse = false;
  const w = world(call => (duck(call.url) ? (refuse ? page(ANOMALY, 202) : page(DDG)) : page(BING)));
  const a = await w.search.search({ query: 'Strata  Engine' });
  assert.equal(a.sources.length, 2);
  refuse = true;
  const b = await w.search.search({ query: 'strata engine' });
  assert.deepEqual(b.sources, a.sources);
  assert.equal(w.calls.length, 1, 'no second request');
  w.advance(20 * 60_000);
  assert.equal((await w.search.search({ query: 'STRATA ENGINE' })).sources.length, 2, 'still cached after 20 minutes');
  assert.equal(w.calls.length, 1);
  w.advance(11 * 60_000);
  await w.search.search({ query: 'strata engine' });
  assert.ok(w.calls.length > 1, 'asked again after the cache is 30 minutes old');
});

test('DuckDuckGo refuses (HTTP 202): Bing answers, DuckDuckGo is left alone for a minute, and its lite page is not tried', async () => {
  const w = world(call => (duck(call.url) ? page(ANOMALY, 202) : page(BING)));
  const first = await w.search.search({ query: 'node release notes', maxResults: 3 });
  assert.equal(first.sources.length, 3);
  assert.equal(first.sources[0].url, 'https://github.com/Niko1221/Strata');
  assert.equal(w.hostCalls('html.duckduckgo.com').length, 1);
  assert.equal(w.hostCalls('lite.duckduckgo.com').length, 0, 'a refusal is not followed by the lite page');
  assert.equal(w.hostCalls('bing.com').length, 1);
  // The next question goes straight to Bing: DuckDuckGo is cooling down.
  await w.search.search({ query: 'another question' });
  assert.equal(w.hostCalls('duckduckgo.com').length, 1, 'no request to DuckDuckGo during the cooldown');
  assert.equal(w.hostCalls('bing.com').length, 2);
  assert.ok(w.search.status().duckduckgo.blockedForMs > 0);
  // After the cooldown one probe goes out again.
  w.advance(61_000);
  await w.search.search({ query: 'a third question' });
  assert.equal(w.hostCalls('html.duckduckgo.com').length, 2);
});

test('every source refuses: one plain sentence with the place to add a key; later searches make no request while the block lasts', async () => {
  const w = world(call => page(duck(call.url) ? ANOMALY : '<html>captcha</html>', duck(call.url) ? 202 : 429));
  const error = await w.search.search({ query: 'hello world' }).catch(e => e);
  assert.equal(error.code, 'WEB_RATE_LIMITED');
  assert.equal(error.message, blockedMessage(Number(/about (\d+) min/.exec(error.message)[1])));
  assert.match(error.message, /^Web search is limited right now, for about \d+ min\. Nothing was searched\. Do other work first and search again after that time\./, 'one order, with a time');
  assert.match(error.message, /a search key \(Settings → Tools → Web search\)/);
  assert.doesNotMatch(error.message, /Try again in a minute|Do not retry/);
  const used = w.calls.length;
  assert.equal(used, 2, 'one request per source, nothing more');
  for (const q of ['again', 'and again', 'once more']) {
    const e = await w.search.search({ query: q }).catch(x => x);
    assert.equal(e.code, 'WEB_RATE_LIMITED', q);
  }
  for (const host of ['duckduckgo', 'bing']) {
    const at = w.hostCalls(host).map(c => c.at);
    assert.ok(at.slice(1).every((x, i) => x - at[i] >= 60_000 * 2 ** i), 'a model that keeps asking does not extend the block: ' + at.map(x => x - at[0]).join(' '));
  }
});

test('the cooldown doubles each time a source refuses again, and a Retry-After header is honoured', async () => {
  const w = world(call => (duck(call.url) ? page(ANOMALY, 202) : page('<html>captcha</html>', 429)));
  await w.search.search({ query: 'q1' }).catch(() => {});
  const first = w.search.status().duckduckgo.blockedForMs;
  assert.ok(first > 55_000 && first <= 60_000, `first cooldown ${first}`);
  w.advance(61_000);
  await w.search.search({ query: 'q2' }).catch(() => {});
  const second = w.search.status().duckduckgo.blockedForMs;
  assert.ok(second > 115_000 && second <= 120_000, `second cooldown ${second}`);
  w.advance(121_000);
  await w.search.search({ query: 'q3' }).catch(() => {});
  assert.ok(w.search.status().duckduckgo.blockedForMs > 235_000);
  const r = world(call => (duck(call.url) ? page(ANOMALY, 429, { 'retry-after': '300' }) : page('<html>captcha</html>', 429)));
  await r.search.search({ query: 'x' }).catch(() => {});
  assert.ok(r.search.status().duckduckgo.blockedForMs > 295_000, 'Retry-After: 300');
});

test('a recovered source resets the cooldown', async () => {
  let refuse = true;
  const w = world(call => (duck(call.url) ? (refuse ? page(ANOMALY, 202) : page(DDG)) : page('<html>captcha</html>', 429)));
  await w.search.search({ query: 'a' }).catch(() => {});
  w.advance(61_000);
  refuse = false;
  assert.equal((await w.search.search({ query: 'b' })).sources[0].url, 'https://ddg.example/a');
  assert.equal(w.search.status().duckduckgo.strikes, 0);
  assert.equal(w.search.status().duckduckgo.blockedForMs, 0);
});

test('slow search pages end inside the time of the tool: a timeout is not asked again', async () => {
  const slow = () => new DOMException('The operation was aborted due to timeout', 'TimeoutError');
  const one = world(call => (duck(call.url) ? slow() : page(BING)));
  assert.equal((await one.search.search({ query: 'q' })).sources.length, 5);
  assert.equal(one.hostCalls('duckduckgo.com').length, 1);
  const both = world(slow);
  assert.equal((await both.search.search({ query: 'q' }).catch(x => x)).message, UNREACHABLE_MESSAGE);
  assert.equal(both.calls.length, 2, 'two waits of 15 s, not four');
});

test('a network or server error gets one retry; two in a row moves on to the next source; nothing reachable says so', async () => {
  let n = 0;
  const flaky = world(call => (duck(call.url) ? (++n === 1 ? page('oops', 503) : page(DDG)) : page(BING)));
  assert.equal((await flaky.search.search({ query: 'q' })).sources[0].url, 'https://ddg.example/a');
  assert.equal(flaky.hostCalls('duckduckgo.com').length, 2);
  const down = world(call => (duck(call.url) ? new TypeError('fetch failed') : page(BING)));
  const viaBing = await down.search.search({ query: 'q' });
  assert.equal(viaBing.sources.length, 5, 'DuckDuckGo unreachable twice: Bing answers');
  const none = world(() => new TypeError('fetch failed'));
  const e = await none.search.search({ query: 'q' }).catch(x => x);
  assert.equal(e.message, UNREACHABLE_MESSAGE);
  assert.notEqual(e.code, 'WEB_RATE_LIMITED');
});

test('DuckDuckGo is out of reach and Bing answers: the next searches do not wait for DuckDuckGo, after a while it is tried again', async () => {
  for (const [name, failure, tries] of [['no connection', () => new TypeError('fetch failed'), 2], ['no answer in time', () => new DOMException('The operation was aborted due to timeout', 'TimeoutError'), 1]]) {
    let down = true; const w = world(call => (duck(call.url) ? (down ? failure() : page(DDG)) : page(BING)));
    for (const query of ['one', 'two', 'three']) assert.equal((await w.search.search({ query })).sources.length, 5, name);
    assert.equal(w.hostCalls('duckduckgo.com').length, tries, `${name}: only the first search asked it`);
    down = false; w.advance(16 * 60_000);
    assert.equal((await w.search.search({ query: 'four' })).sources[0].url, 'https://ddg.example/a', name);
  }
  // Without a connection nothing is remembered: the search works as soon as the connection is back.
  let off = true; const w = world(() => (off ? new TypeError('fetch failed') : page(DDG)));
  await assert.rejects(w.search.search({ query: 'q' })); off = false;
  assert.equal((await w.search.search({ query: 'q' })).sources[0].url, 'https://ddg.example/a');
});

test('a search with no hits is an answer; a cancelled search is cancelled', async () => {
  const w = world(() => page('<html><body>No results found.</body></html>'));
  assert.deepEqual(await w.search.search({ query: 'zzzz qqqq' }), { sources: [], truncated: false });
  const ctrl = new AbortController(); ctrl.abort();
  const e = await w.search.search({ query: 'later' }, ctrl.signal).catch(x => x);
  assert.equal(e.code, 'WEB_ABORTED');
});

test('Stop ends every wait of a search at once: for its turn, before a second try, and while both services rest', async () => {
  const waits = {
    'for its turn': { fetch: () => page(DDG), before: 'the first search' },
    'before a second try': { fetch: () => { throw new TypeError('fetch failed'); } },
    'while both rest': { fetch: url => (duck(url) ? page(ANOMALY, 202) : page('', 429)), before: 'both refuse' },
  };
  for (const [name, { fetch, before }] of Object.entries(waits)) {
    let t = 5_000_000, waiting = 0, real = false; const ctrl = new AbortController();
    const search = createDuckDuckGoSearch({ fetch: async url => fetch(String(url)), now: () => t, random: () => 0.5, sleep: async ms => { if (real) { waiting++; await new Promise(() => {}); } t += ms; } });
    if (before) await search.search({ query: before }).catch(() => {});
    real = true; const answer = search.search({ query: 'next' }, ctrl.signal).then(() => 'found', e => e.code); await new Promise(r => setTimeout(r, 20)); assert.equal(waiting, 1, name);
    ctrl.abort(); assert.equal(await Promise.race([answer, new Promise(r => setTimeout(r, 500, 'still waits'))]), 'WEB_ABORTED', name);
  }
});

test('a page that cannot be read is not "no results": the second source is asked, and when that one is not read either it is an error', async () => {
  const odd = [['a new layout', 200, '<html><article class="r2"><a href="https://real.example/x">Real</a></article></html>'], ['HTTP 400', 400, 'Bad request'], ['HTTP 404', 404, 'gone']];
  for (const [name, status, body] of odd) {
    const w = world(c => (duck(c.url) ? page(body, status) : page(BING)));
    assert.ok((await w.search.search({ query: 'does option --foo exist' })).sources.length > 0, name);
  }
  const none = world(() => page(odd[0][2]));
  const e = await none.search.search({ query: 'q' }).then(r => r, x => x);
  assert.match(String(e.message), /could not be read\. This does not mean that there are no results/);
  const empty = world(c => page(duck(c.url) ? '<div class="no-results">No results.</div>' : BING));
  assert.deepEqual((await empty.search.search({ query: 'zzqx' })).sources, [], 'a page that says so is an answer');
  assert.equal(empty.hostCalls('bing').length, 0);
});

test('while both sources refuse, a search waits inside the tool, at most 45 s', async () => {
  const w = world(call => page(duck(call.url) ? ANOMALY : '<html>captcha</html>', duck(call.url) ? 202 : 429));
  const asks = async query => { const at = w.clock(), e = await w.search.search({ query }).catch(x => x); assert.equal(e.code, 'WEB_RATE_LIMITED'); return w.clock() - at; };
  await asks('one'); assert.equal(await asks('two'), 45_000, 'a model that asks again at once is held'); assert.equal(w.calls.length, 2, 'and nobody is asked');
});

test('too many searches in a minute are held back by the app, not sent to the sources', async () => {
  const w = world(() => page(DDG));
  let held = null;
  for (let i = 0; i < 12 && !held; i++) held = await w.search.search({ query: `question ${i}` }).then(() => null, e => e);
  assert.ok(held, 'the ninth search in a minute is held back');
  assert.equal(held.code, 'WEB_RATE_LIMITED');
  assert.ok(w.hostCalls('duckduckgo.com').length <= 8);
});

test('Bing: the real result page is read (redirect links decoded, snippets kept); a challenge page is a refusal; ordinary pages are not', () => {
  const rows = parseBingResults(BING);
  assert.equal(rows.length, 5);
  assert.ok(rows.every(r => /^https:\/\//.test(r.url) && !r.url.includes('bing.com')), 'real addresses, not Bing redirects');
  assert.equal(rows[1].url, 'https://github.com/Niko1221/Strata/releases');
  assert.ok(rows[0].snippet.length > 20);
  assert.equal(bingTarget('https://www.bing.com/ck/a?!&&p=1&u=a1aHR0cHM6Ly9leGFtcGxlLmNvbS9hP3g9MQ&ntb=1'), 'https://example.com/a?x=1');
  assert.equal(bingTarget('https://www.bing.com/images/search?q=x'), null);
  assert.equal(bingTarget('https://example.org/direct'), 'https://example.org/direct');
  assert.equal(bingLooksBlocked(429, ''), true);
  assert.equal(bingLooksBlocked(200, '<html><form>captcha</form></html>'), true);
  assert.equal(bingLooksBlocked(200, BING), false);
  assert.deepEqual(parseBingResults('<html>nothing here</html>'), []);
});
