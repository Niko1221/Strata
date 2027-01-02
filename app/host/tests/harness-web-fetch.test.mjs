// Reading one web page in the agent: older pages arrived with wrong letters, long styles pushed the article out, a redirect to another site hid its
// address, and a network without the name ipv4only.arpa could read no site with an IPv6 address. The staged Harness's page reader is patched at
// staging (app/desktop/scripts/harness-web-fetch.mjs). The fixture is the exact MIT-licensed @deepseek-ai/dsh-web-fetch-http 0.2.1-alpha.3
// lib/index.js (licence: fixtures/dsh-tool-fs-search-LICENSE, the same project), run here with its imports stubbed: names, addresses and answers come from the test.
import test from 'node:test';
import assert from 'node:assert/strict';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { BlockList, isIP } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runInNewContext } from 'node:vm';
import { HARNESS_WEB_FETCH_PATCH, patchStagedHarnessWebFetch, patchedWebFetchSource } from '../../desktop/scripts/harness-web-fetch.mjs';

const original = readFileSync(new URL('./fixtures/dsh-web-fetch-http-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
class WebError extends Error { constructor(message, code, options) { super(message, options); this.code = code; } }

/** The few calls of ipaddr.js the module makes (the real library: harness-web-live.test.mjs). */
const closed = new BlockList(), closed6 = new BlockList();
for (const [a, n] of [['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8], ['169.254.0.0', 16], ['172.16.0.0', 12], ['192.0.0.0', 24], ['192.168.0.0', 16], ['224.0.0.0', 3]]) closed.addSubnet(a, n);
for (const [a, n] of [['::', 32], ['64:ff9b::', 96], ['fc00::', 7], ['fe80::', 10], ['ff00::', 8]]) closed6.addSubnet(a, n, 'ipv6');
class IPv4 { constructor(a) { this.a = a; } range() { return closed.check(this.a) ? 'private' : 'unicast'; } }
class IPv6 {
  constructor(a) { this.a = new URL(`http://[${a}]`).hostname.slice(1, -1); }
  range() { return closed6.check(this.a, 'ipv6') ? 'private' : 'unicast'; }
  toByteArray() { const [l, r = ''] = this.a.split('::'), g = s => s.split(':').filter(Boolean), left = g(l), right = g(r); return [...left, ...Array(8 - left.length - right.length).fill('0'), ...right].flatMap(x => [parseInt(x, 16) >> 8, parseInt(x, 16) & 255]); }
  isIPv4MappedAddress() { return this.a.startsWith('::ffff:'); }
  toIPv4Address() { return new IPv4(this.toByteArray().slice(12).join('.')); }
}
const ipaddr = { IPv4, IPv6, parse: a => { const f = isIP(a); if (!f) throw Error('not an address'); return f === 4 ? new IPv4(a) : new IPv6(a); } };

/** A reader of the module: names -> answer sets (or an error code), pages -> answers. `asked` holds each address that was really requested. */
function reader(source, { names = {}, pages = {}, arpa = 'ok', limits = {} } = {}) {
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain }), asked = [];
  const lookup = async host => {
    const found = host === 'ipv4only.arpa' ? (arpa === 'ok' ? ['192.0.0.170'] : arpa) : names[host] ?? ['93.184.216.34'];
    const list = typeof found === 'function' ? found() : found;
    if (typeof list === 'string') throw Object.assign(Error('getaddrinfo ' + list + ' ' + host), { code: list });
    return list.map(address => ({ address, family: isIP(address) }));
  };
  const undici = {
    Agent: class { constructor(o) { this.lookup = o.connect.lookup; } async close() {} },
    async fetch(url, { dispatcher }) {
      const to = await new Promise(done => dispatcher.lookup(url.hostname, { all: true }, (_, list) => done(list.map(x => x.address))));
      asked.push({ url: url.href, to });
      const [status, headers, body] = pages[url.pathname] ?? [404, { 'content-type': 'text/html' }, 'not found'];
      return new Response(body, { status, headers });
    },
  };
  const code = source.replace(/^import .*;\n/gm, '').replaceAll('await import("undici")', 'undici').replace(/^export \{[^}]*\};?\s*$/m, '') + '\nHttpFetchProvider;';
  const Provider = runInNewContext(code, { process, z: chain, WebError, lookup, isIP, ipaddr, undici, TextDecoder, URL, Uint8Array, proxyRouteFor: () => ({ proxied: false }), timeoutOf: () => undefined, deadline: signal => ({ signal: signal ?? new AbortController().signal, [Symbol.dispose]() {} }) });
  const provider = new Provider({ maxResponseBytes: 5e6, maxBodyChars: 1e5, timeoutMs: 3e4, maxRedirects: 5, userAgent: 'test', ...limits });
  return { asked, read: async (path, host = 'site.example') => { const r = await provider.fetch({ url: `http://${host}${path}` }); return { ...JSON.parse(JSON.stringify(r)), text: r.body.content }; } };
}
const patched = () => patchedWebFetchSource(original);
const html = (text, type = 'text/html') => [200, { 'content-type': type }, text];
const bytes = text => Buffer.from(text, 'latin1');

test('the pinned source and the patch: one exact place for every edit, and a mismatch refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_WEB_FETCH_PATCH.beforeSha256, 'the fixture is the pinned file');
  assert.notEqual(patched(), original);
  assert.throws(() => patchedWebFetchSource(patched()), /expected exactly one/, 'a second application refuses');
  assert.throws(() => patchedWebFetchSource(original.replace('decoder.decode(bytes)', 'decoder.decode( bytes)')), /expected exactly one "const decoded/, 'the text is missing');
});

const CHARSETS = {
  '/meta1252': html(bytes('<html><head><meta charset="windows-1252"></head><body>M\xfcller kostet 5 \x80, \x93gut\x94</body></html>')),
  '/header1252': html(bytes('<html><body>5 \x80, \x93gut\x94, 1990\x961999</body></html>'), 'text/html; charset=ISO-8859-1'),
  '/sjis': html(Buffer.concat([bytes('<html><head><meta http-equiv="Content-Type" content="text/html; charset=Shift_JIS"></head><body>'), Buffer.from([0x93, 0xfa, 0x96, 0x7b]), bytes('</body></html>')])),
  '/late': html(bytes('<html><head>' + '<link rel="x" href="/some/file">\n'.repeat(60) + '<meta charset=iso-8859-15></head><body>5 \xa4</body></html>')),
};
test('character sets: wrong letters before, right letters after', async () => {
  const old = reader(original, { pages: CHARSETS }), now = reader(patched(), { pages: CHARSETS });
  // the old reader already honours a charset in the header where Node decodes "iso-8859-1" as windows-1252 (Node 26); a name inside the page it never read
  for (const path of Object.keys(CHARSETS).filter(p => p !== '/header1252')) assert.doesNotMatch((await old.read(path)).text, /\u20ac|\u65e5\u672c/, 'the bug: ' + path);
  assert.match((await now.read('/meta1252')).text, /M\u00fcller kostet 5 \u20ac, \u201cgut\u201d/);
  assert.match((await now.read('/header1252')).text, /5 \u20ac, \u201cgut\u201d, 1990\u20131999/);
  assert.match((await now.read('/sjis')).text, /\u65e5\u672c/);
  assert.match((await now.read('/late')).text, /5 \u20ac/);
});

test('character sets: a page without a name, with a UTF-8 mark, a wrong name, a name in a comment or in a description is read as before', async () => {
  const u = '<body>M\u00fcller \u65e5\u672c</body>', pages = {
    '/none': html(u), '/header': html('<meta charset="shift_jis">' + u, 'text/html; charset=utf-8'), '/bom': html('\ufeff<meta charset="latin1">' + u), '/unknown': html('<meta charset="klingon">' + u),
    '/utf16': html('<meta charset="utf-16">' + u), '/comment': html('<!-- <meta charset="latin1"> --><meta charset="utf-8">' + u), '/words': html('<meta name="description" content="How to write charset=latin1">' + u),
    '/wrong1252': html('<meta charset="windows-1252">' + u), '/wrongjis': html('<meta charset=shift_jis>' + 'a'.repeat(5000) + u), '/half': html('<meta charset=" >' + u),
    '/json': html('{"a":"<meta charset=latin1> \u00fc"}', 'application/json'), '/text': html('<meta charset="latin1"> \u00fc', 'text/plain'), '/cut': [200, { 'content-type': 'text/html' }, bytes('<p>\xc3')],
  };
  const old = reader(original, { pages }), now = reader(patched(), { pages });
  for (const path of Object.keys(pages)) assert.deepEqual(await now.read(path), await old.read(path), path);
  assert.match((await now.read('/none')).text, /M\u00fcller \u65e5\u672c/);
});

test('long styles, scripts and comments do not push the article out; a page that fits is not touched', async () => {
  const article = '<main>THE ARTICLE</main>', style = '<STYLE type="text/css">' + '.a{color:red}\n'.repeat(9000) + '</STYLE >';
  const pages = {
    '/style': html('<head>' + style + '</head>' + article), '/script': html('<script>window.D="' + 'x'.repeat(120000) + '"</script>' + article), '/comment': html('<!-->a<!--' + 'y'.repeat(120000) + '-->' + article),
    '/svg': html('<svg><path d="' + 'M0 0'.repeat(30000) + '"/></svg><svg>open' + article), '/turkish': html('<p>' + '\u0130'.repeat(500) + '</p>' + style + article),
    '/short': html('<style>.a{}</style><!-- c --><script>1</script><svg><text>Label</text></svg>' + article), '/long': html('<p>' + 'word '.repeat(30000) + '</p>' + article), '/text': html('<script>' + 'z'.repeat(120000), 'text/plain'),
  };
  const old = reader(original, { pages }), now = reader(patched(), { pages });
  for (const path of ['/style', '/script', '/comment', '/svg', '/turkish']) {
    const before = await old.read(path), after = await now.read(path);
    assert.doesNotMatch(before.text, /THE ARTICLE/, 'the bug: ' + path); assert.ok(before.truncated);
    assert.match(after.text, /<main>THE ARTICLE<\/main>$/, path); assert.equal(after.truncated, false, path);
  }
  assert.equal((await now.read('/script')).text, '<script></script>' + article, 'the empty tags stay for the note about script pages');
  assert.equal((await now.read('/comment')).text, 'a' + article);
  for (const path of ['/short', '/long', '/text']) assert.deepEqual(await now.read(path), await old.read(path), path);
  assert.equal((await now.read('/long')).truncated, true);
});

test('words that only look like a script, a comment or a drawing stay, with all that follows', async () => {
  const article = '<main>THE ARTICLE</main>', style = '<style>' + '.a{color:red}\n'.repeat(9000) + '</style>', keep = ['<a title="<!-- draft">x</a>', "<a title='<script>'>x</a>", '<a title=">" href="<style>">x</a>', '<textarea><script></textarea>', '<title>How to use <!-- and <style></title>', '<p>1 < 2 <b title=a"b>x</b></p>', '<iframe><!--</iframe>'];
  const pages = Object.fromEntries(keep.map((x, i) => ['/' + i, html(style + x + article)]));
  pages['/odd'] = html('<!-- c --!>' + style + article); pages['/closed'] = html(style + '<p>' + 'w'.repeat(1e5) + '</p><svg/><p>TEXT</p><svg><g/></svg>'.repeat(3));
  const now = reader(patched(), { pages });
  for (const [i, x] of keep.entries()) assert.equal((await now.read('/' + i)).text, '<style></style>' + x + article, x);
  assert.equal((await now.read('/odd')).text, '<style></style>' + article);
  const small = reader(patched(), { pages: { '/': html('<svg/><p>TEXT</p><svg><g/></svg>' + '<svg width="1">x</svg>'.repeat(50) + '<a title="<svg>">y</a>' + article) }, limits: { maxBodyChars: 200 } });
  assert.equal((await small.read('/')).text, '<svg/><p>TEXT</p><svg><g/></svg><a title="<svg>">y</a>' + article, 'an empty drawing <svg/> is no beginning: the text behind it stays');
});

test('hostile pages of 5 MB take linear time', async () => {
  const fill = s => s.repeat(Math.ceil(4.9e6 / s.length)), shapes = ['<!--', '<!-->', '<script>', '<script ', '<style></', '</script', '<svg>', '<svg ', '<meta ', '<meta charset', '<', '<a "', "<a b='", '<a b="', '<textarea>', '<title><', '<a =', '<a = = '];
  const pages = Object.fromEntries(shapes.map((s, i) => ['/' + i, html(fill(s))])), now = reader(patched(), { pages });
  for (const i of shapes.keys()) { const t = performance.now(); await now.read('/' + i); assert.ok(performance.now() - t < 5000, shapes[i]); }
});

test('the own computer is still refused, and the refusal names the shell; another computer and a site whose name points here are refused without advice', async () => {
  const names = { localhost: ['::1', '127.0.0.1'], 'router.example': ['192.168.0.1'], 'free-prizes.example': ['127.0.0.1'], 'localhost.example': ['::1'] }, old = reader(original, { names }), now = reader(patched(), { names });
  for (const host of ['127.0.0.1:5173', 'localhost:3000', '0.0.0.0:8000', '[::1]:8080', '[::]:8000', '127.1']) {
    await assert.rejects(old.read('/', host), e => e.code === 'WEB_BLOCKED_URL' && /non-public IP address$/.test(e.message), 'the bug');
    await assert.rejects(now.read('/', host), e => e.code === 'WEB_BLOCKED_URL' && /resolves to a non-public IP address\. For a server on this computer use the shell: (?:Invoke-WebRequest -UseBasicParsing|curl) and the address$/.test(e.message));
  }
  for (const host of ['router.example', '192.168.0.1', 'free-prizes.example', 'localhost.example']) await assert.rejects(now.read('/', host), /non-public IP address$/, host); assert.equal(now.asked.length, 0);
});

test('a file that is no text is refused as before, and the refusal names the way to download it', async () => {
  const pages = { '/tool.zip': html(bytes('PK\x03\x04'), 'application/zip') };
  await assert.rejects(reader(original, { pages }).read('/tool.zip'), { code: 'WEB_UNSUPPORTED_CONTENT_TYPE', message: 'unsupported content type "application/zip"' }, 'the bug');
  await assert.rejects(reader(patched(), { pages }).read('/tool.zip'), e => e.code === 'WEB_UNSUPPORTED_CONTENT_TYPE' && /"application\/zip"\. To download the file use the shell: (?:Invoke-WebRequest -UseBasicParsing -OutFile|curl -L -o) with a file name and the address$/.test(e.message));
});

test('a redirect to another site names the full address and is not followed; one with a password is refused without it', async () => {
  const pages = { '/doi': [302, { location: 'https://journal.example/article/10.1000/182?view=full' }, null], '/tls': [301, { location: 'https://site.example/docs/page' }, null], '/inside': [302, { location: 'http://127.0.0.1/admin' }, null],
    '/secret': [302, { location: 'https://anna:geheim@other.example/x' }, null], '/file': [302, { location: 'file:///etc/passwd' }, null], '/same': [302, { location: '/goal' }, null], '/goal': html('GOAL') };
  await assert.rejects(reader(original, { pages }).read('/doi'), e => e.code === 'WEB_REDIRECT_BLOCKED' && !e.message.includes('/article'), 'the bug');
  const now = reader(patched(), { pages });
  await assert.rejects(now.read('/doi'), { code: 'WEB_REDIRECT_BLOCKED', message: 'cross-origin redirect to https://journal.example/article/10.1000/182?view=full is not followed automatically; retry against that URL directly' });
  await assert.rejects(now.read('/tls'), /https:\/\/site\.example\/docs\/page/);
  await assert.rejects(now.read('/inside'), { code: 'WEB_REDIRECT_BLOCKED' });
  await assert.rejects(now.read('/secret'), e => e.code === 'WEB_BLOCKED_URL' && !/anna|geheim/.test(e.message));
  await assert.rejects(now.read('/file'), { code: 'WEB_INVALID_URL' });
  assert.deepEqual(now.asked.map(a => a.url), ['/doi', '/tls', '/inside', '/secret', '/file'].map(p => 'http://site.example' + p), 'no target was asked');
  assert.equal((await now.read('/same')).text, 'GOAL');
});

const V6 = '2606:2800:220:1:248:1893:25c8:1946', V4 = '93.184.216.34', HIDDEN = '2606:2800:220:1::a00:1';   // the last 32 bits of HIDDEN are 10.0.0.1
const names = { 'v6.example': [V6, V4], 'only6.example': [V6], 'hidden.example': [HIDDEN, V4], 'onlyhidden.example': [HIDDEN], 'lan6.example': ['fd00::1', V4], 'lan4.example': [V6, '192.168.1.1'], 'mapped.example': ['::ffff:10.0.0.1'], 'nat64.example': ['64:ff9b::a00:1'] };
const pages = { '/': html('PAGE') };
test('no answer for ipv4only.arpa: sites with an IPv6 address can be read, but no address that could stand for one of the own network', async () => {
  for (const arpa of ['ENOTFOUND', 'ENODATA']) {
    await assert.rejects(reader(original, { names, pages, arpa }).read('/', 'v6.example'), /ipv4only\.arpa/, 'the bug');
    const now = reader(patched(), { names, pages, arpa });
    for (const [host, to] of [['v6.example', [V6, V4]], ['only6.example', [V6]], ['hidden.example', [V4]]]) { assert.equal((await now.read('/', host)).text, 'PAGE'); assert.deepEqual([...now.asked.at(-1).to], to, host); }
    const before = now.asked.length;
    await assert.rejects(now.read('/', 'onlyhidden.example'), { code: 'WEB_PROVIDER_ERROR', message: /cannot be checked in this network/ });
    for (const host of ['lan6.example', 'lan4.example', 'mapped.example', 'nat64.example', '[::1]', '[fd00::1]', '127.0.0.1']) await assert.rejects(now.read('/', host), { code: 'WEB_BLOCKED_URL' }, host);
    assert.equal(now.asked.length, before, 'nothing was asked');
  }
});

test('a network that answers for ipv4only.arpa, a resolver that fails, and a name that changes after a redirect are judged as before', async () => {
  for (const source of [original, patched()]) {
    const nat = reader(source, { names, pages, arpa: ['2606:2800:220:1::c000:aa'] });   // this network's NAT64 prefix is 2606:2800:220:1::/96
    await assert.rejects(nat.read('/', 'hidden.example'), { code: 'WEB_BLOCKED_URL', message: /through NAT64/ });
    assert.equal((await nat.read('/', 'v6.example')).text, 'PAGE');
    const plain = reader(source, { names, pages });
    assert.equal((await plain.read('/', 'hidden.example')).text, 'PAGE'); assert.deepEqual([...plain.asked.at(-1).to], [HIDDEN, V4], 'the network has no NAT64');
    for (const arpa of ['EAI_AGAIN', 'ESERVFAIL']) await assert.rejects(reader(source, { names, pages, arpa }).read('/', 'v6.example'));
    let n = 0; const turns = reader(source, { arpa: source === original ? 'ok' : 'ENOTFOUND', names: { 'turn.example': () => n++ ? ['fd00::1'] : [V6] }, pages: { '/a': [302, { location: '/b' }, null], '/b': html('INSIDE') } });
    await assert.rejects(turns.read('/a', 'turn.example'), { code: 'WEB_BLOCKED_URL' }); assert.deepEqual(turns.asked.map(a => a.url), ['http://turn.example/a']);
  }
});

test('the limits of size stay', async () => {
  const pages = { '/declared': [200, { 'content-type': 'text/html', 'content-length': '2000' }, 'x'], '/grows': html('<!-- ' + 'x'.repeat(2000)), '/binary': html('x', 'application/pdf'), '/odd': html('x', 'text/html; charset=klingon') };
  for (const source of [original, patched()]) {
    const r = reader(source, { pages, limits: { maxResponseBytes: 1000, maxBodyChars: 1000 } });
    await assert.rejects(r.read('/declared'), { code: 'WEB_FETCH_TOO_LARGE' });
    const cut = await r.read('/grows'); assert.equal(cut.text.length, 1000); assert.equal(cut.truncated, true);
    for (const p of ['/binary', '/odd']) await assert.rejects(r.read(p), { code: 'WEB_UNSUPPORTED_CONTENT_TYPE' });
  }
});

function staged(t, { source = original, manifest = { name: '@deepseek-ai/dsh-web-fetch-http', version: '0.2.1-alpha.3' } } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-harness-web-fetch-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, HARNESS_WEB_FETCH_PATCH.file);
  mkdirSync(join(file, '..'), { recursive: true });
  writeFileSync(file, source); writeFileSync(join(root, 'node_modules', '@deepseek-ai', 'dsh-web-fetch-http', 'package.json'), JSON.stringify(manifest));
  return { root, file };
}

test('staging patches the copy once and records it; another version, other bytes, a link or a second run refuse', t => {
  const f = staged(t), provenance = patchStagedHarnessWebFetch(f.root);
  assert.deepEqual(provenance, { ...HARNESS_WEB_FETCH_PATCH, afterSha256: sha256(readFileSync(f.file)) });
  assert.equal(readFileSync(f.file, 'utf8'), patched());
  assert.throws(() => patchStagedHarnessWebFetch(f.root), /unexpected lib\/index\.js SHA-256/, 'a second run');
  assert.equal(readFileSync(f.file, 'utf8'), patched(), 'the second run changed nothing');
  assert.throws(() => patchStagedHarnessWebFetch(staged(t, { manifest: { name: '@deepseek-ai/dsh-web-fetch-http', version: '0.2.2-rc.3' } }).root), /expected @deepseek-ai\/dsh-web-fetch-http 0\.2\.1-alpha\.3/);
  const other = staged(t, { source: original + '\n' });
  assert.throws(() => patchStagedHarnessWebFetch(other.root), /unexpected lib\/index\.js SHA-256/); assert.equal(readFileSync(other.file, 'utf8'), original + '\n');
  const l = staged(t);
  linkSync(l.file, l.file + '.other');
  assert.throws(() => patchStagedHarnessWebFetch(l.root), /expected an unlinked staged module/);
  assert.equal(readFileSync(l.file, 'utf8'), original, 'nothing written when it refuses');
});
