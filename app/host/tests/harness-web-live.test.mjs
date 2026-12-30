// Reading web pages with the staged Harness's own packages (STRATA_HARNESS_DIR), its real address checks, HTTP client and HTML converter. A local server
// plays the web: names resolve to public addresses here, connections are led to the server, nothing leaves the computer.
// Patches: app/desktop/scripts/harness-web-fetch.mjs and harness-web-page.mjs. On the packages as shipped, the tests marked (bug) fail.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import dns from 'node:dns/promises';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const skip = !process.env.STRATA_HARNESS_DIR && 'STRATA_HARNESS_DIR is not set to a built Harness';
const V6 = '2606:2800:220:1:248:1893:25c8:1946', V4 = '93.184.216.34', HIDDEN = '2606:2800:220:1::a00:1';   // HIDDEN ends in 10.0.0.1
const names = { 'v6.example': [V6, V4], 'hidden.example': [HIDDEN, V4], 'onlyhidden.example': [HIDDEN], 'lan.example': ['192.168.1.1'], 'lan6.example': ['fd00::1', V4], 'mapped.example': ['::ffff:10.0.0.1'], 'nat64.example': ['64:ff9b::a00:1'] };
const env = { port: 0, arpa: 'ENOTFOUND', turns: 0, seen: [], to: [] };
const article = '<main><h1>Install guide</h1><p>THE ARTICLE TEXT: run setup --fast.</p></main>', data = '<script>window.__D={"k":"v"};</script>'.repeat(40);
const PAGES = {
  '/styled': ['text/html; charset=utf-8', '<html><head><style>' + '.a{color:#123456;margin:0 auto}\n'.repeat(20000) + '</style></head><body>' + article + '</body></html>'],
  '/data-app': ['text/html; charset=utf-8', '<html><body><div id="root"></div><script>window.__D="' + 'x'.repeat(620000) + '"</script></body></html>'],
  '/long.txt': ['text/plain', 'line of text here\n'.repeat(8000) + 'LAST LINE'],
  '/meta1252': ['text/html', Buffer.from('<html><head><meta charset="windows-1252"></head><body><p>M\xfcller kostet 5 \x80</p></body></html>', 'latin1')],
  '/sjis': ['text/html', Buffer.concat([Buffer.from('<html><head><meta http-equiv="Content-Type" content="text/html; charset=Shift_JIS"></head><body><p>'), Buffer.from([0x93, 0xfa, 0x96, 0x7b]), Buffer.from('</p></body></html>')])],
  '/header1252': ['text/html; charset=windows-1252', Buffer.from('<html><body><p>5 \x80, \x93quoted\x94, 1990\x961999, it\x92s</p></body></html>', 'latin1')],
  '/utf8': ['text/html', '<html><body><p>M\u00fcller \u65e5\u672c</p></body></html>'],
  '/spa': ['text/html; charset=utf-8', '<html><head><title>App</title><script src="/a.js"></script></head><body><noscript>You need to enable JavaScript.</noscript><div id="root"></div>' + data + '</body></html>'],
  '/short': ['text/html; charset=utf-8', '<html><body><p>Version 4.2 is current.</p><script src="/count.js"></script></body></html>'],
  '/turkish': ['text/html; charset=utf-8', '<html><head><title>\u0130stanbul</title></head><body><ul>' + '<li>sat\u0131r</li>'.repeat(600) + '</ul></body></html>'],
};
const server = http.createServer((q, s) => {
  env.seen.push(q.headers.host + q.url);
  const to = { '/doi': 'https://journal.example/article/10.1000/182?view=full', '/inside': 'http://192.168.1.1/admin', '/hop': '/short', '/loop': '/loop' }[q.url];
  if (to) { s.writeHead(302, { location: to }); return s.end(); }
  if (q.url === '/slow') { s.writeHead(200, { 'content-type': 'text/html' }); return s.write('<p>begin'); }
  if (q.url === '/huge') { s.writeHead(200, { 'content-type': 'text/html', 'content-length': '6000000' }); return s.write('x'); }
  const p = PAGES[q.url]; s.writeHead(p ? 200 : 404, { 'content-type': p?.[0] ?? 'text/html' }); s.end(p?.[1] ?? '<p>not found</p>' + data);
});
let Provider, Config, format;
test.before(async () => {
  if (skip) return;
  dns.lookup = async host => {
    const found = host === 'ipv4only.arpa' ? (env.arpa === 'ok' ? ['192.0.0.170'] : env.arpa) : host === 'turn.example' ? (env.turns++ ? ['fd00::1'] : [V6]) : names[host] ?? [V4];
    if (typeof found === 'string') throw Object.assign(Error(`getaddrinfo ${found} ${host}`), { code: found });
    return found.map(address => ({ address, family: net.isIP(address) }));
  };
  syncBuiltinESMExports();
  const connect = net.connect;   // undici asks the pinned lookup itself: the address it would connect to is kept, the connection goes to the local server
  net.connect = net.createConnection = (o, ...r) => {
    if (typeof o !== 'object' || !o.host || o.host === '127.0.0.1') return connect.call(net, o, ...r);
    if (net.isIP(o.host)) env.to.push(o.host); else o.lookup?.(o.host, { all: true }, (e, list) => env.to.push(...(list ?? []).map(x => x.address)));
    return connect.call(net, { host: '127.0.0.1', port: env.port }, ...r);
  };
  const DSH = join(process.env.STRATA_HARNESS_DIR, 'node_modules/@deepseek-ai');
  ({ HttpFetchProvider: Provider, Config } = await import(pathToFileURL(join(DSH, 'dsh-web-fetch-http/lib/index.js'))));
  ({ formatFetchOutput: format } = await import(pathToFileURL(join(DSH, 'dsh-tool-web/lib/index.js'))));
  await new Promise(ok => server.listen(0, '127.0.0.1', () => { env.port = server.address().port; ok(); }));
});
test.after(() => { server.closeAllConnections(); server.close(); });
/** As the host sets it up: 500,000 characters (profile.mjs, preset.mjs). */
async function read(path, host = 'site.example', limits = {}) {
  const r = await new Provider(new Config({ maxBodyChars: 500000, ...limits })).fetch({ url: `http://${host}${path}` }, AbortSignal.timeout(20000));
  const text = format(r, 500000); return { ...r, text, body: text.split('\n\n').slice(2).join('\n\n') };
}

test('(bug) the article behind 640 kB of styles, and the end of a long text file, reach the model', { skip }, async () => {
  const a = await read('/styled'); assert.equal(a.body, '# Install guide\n\nTHE ARTICLE TEXT: run setup --fast.'); assert.equal(a.truncated, false);
  assert.match((await read('/long.txt')).body, /LAST LINE$/);
});
test('(bug) character sets named in the page or in the header', { skip }, async () => {
  assert.equal((await read('/meta1252')).body, 'M\u00fcller kostet 5 \u20ac');
  assert.equal((await read('/sjis')).body, '\u65e5\u672c');
  assert.equal((await read('/header1252')).body, '5 \u20ac, \u201cquoted\u201d, 1990\u20131999, it\u2019s');
  assert.equal((await read('/utf8')).body, 'M\u00fcller \u65e5\u672c');
});
test('(bug) a redirect to another site names the address; the own network stays closed', { skip }, async () => {
  await assert.rejects(read('/doi'), { code: 'WEB_REDIRECT_BLOCKED', message: /to https:\/\/journal\.example\/article\/10\.1000\/182\?view=full is not followed/ });
  await assert.rejects(read('/inside'), { code: 'WEB_REDIRECT_BLOCKED' });
  assert.match((await read('/hop')).body, /^Version 4\.2/); await assert.rejects(read('/loop'), /maximum of 5 redirects/);
});
test('(bug) a script page says why it has no text, also when its data was longer than the limit; other pages do not', { skip }, async () => {
  for (const path of ['/spa', '/data-app']) assert.match((await read(path)).body, /\(This page shows almost no text without JavaScript\. /, path);
  assert.equal((await read('/short')).body, 'Version 4.2 is current.'); assert.equal((await read('/nothing')).body, 'not found');
});
test('(bug) a Turkish page with 600 elements is converted', { skip }, async () => { const { body } = await read('/turkish'); assert.match(body, /^\u0130stanbul/); assert.equal(body.match(/sat\u0131r/g).length, 600); });
test('(bug) no answer for ipv4only.arpa: a site with an IPv6 address can be read', { skip }, async () => {
  for (env.arpa of ['ENOTFOUND', 'ENODATA', 'ok']) assert.match((await read('/short', 'v6.example')).body, /^Version 4\.2/);
  env.arpa = 'ENOTFOUND'; env.to.length = 0; assert.match((await read('/short', 'hidden.example')).body, /^Version 4\.2/);
  assert.ok(env.to.includes(V4) && !env.to.includes(HIDDEN), 'the address that could stand for 10.0.0.1 is not used: ' + env.to);
});
test('the own network is refused before anything is asked, also by IPv6, NAT64 and after a redirect', { skip }, async () => {
  for (env.arpa of ['ENOTFOUND', 'ok']) {
    env.seen.length = 0; env.turns = 0;
    const code = env.arpa === 'ok' ? /^WEB_BLOCKED_URL$/ : /^WEB_(?:BLOCKED_URL|PROVIDER_ERROR)$/;   // as shipped, the missing name already ends the call
    for (const host of ['lan.example', 'lan6.example', 'mapped.example', 'nat64.example', '127.0.0.1', '[::1]', '[fd00::1]', '[::ffff:127.0.0.1]', '169.254.169.254']) await assert.rejects(read('/short', host), { code }, host);
    assert.deepEqual(env.seen, []);
    await assert.rejects(read('/hop', 'turn.example'), { code }); assert.ok(!env.seen.includes('turn.example/short'), 'the name led into the own network after the redirect');
  }
  env.arpa = 'ENOTFOUND'; await assert.rejects(read('/short', 'onlyhidden.example'), { code: 'WEB_PROVIDER_ERROR' });
  env.arpa = ['2606:2800:220:1::c000:aa']; await assert.rejects(read('/short', 'hidden.example'), { code: 'WEB_BLOCKED_URL', message: /NAT64/ });
  env.arpa = 'EAI_AGAIN'; await assert.rejects(read('/short', 'v6.example')); env.arpa = 'ENOTFOUND';
});
test('the limits of time and size stay', { skip }, async () => {
  await assert.rejects(read('/slow', 'site.example', { timeoutMs: 400 }), { code: 'WEB_FETCH_TIMEOUT' });
  await assert.rejects(read('/huge'), { code: 'WEB_FETCH_TOO_LARGE' });
});
