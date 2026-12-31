// The sidebar browser and the pages of the project: what an address opens, what is saved, and which page comes back.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { syncBuiltinESMExports } from 'node:module';
import { userInfo } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { browser, linkFile, listen, project, refOf, shut, skip } from './helpers/browser-project.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

test('a page opened by file address or name keeps its # and ?, its encoding, and is loaded again when it changed', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const app = version => `<!doctype html><title>App</title><h1 id=h></h1><script>h.textContent="${version} ROUTE "+(location.hash||"none")+" QUERY "+(new URLSearchParams(location.search).get("tab")||"none")</script>`;
  mkdirSync(join(ws, '.preview')); mkdirSync(join(ws, 'C# notes')); for (const at of ['app.html', '.preview/app.html', 'C# notes/index.html']) writeFileSync(join(ws, at), app('ONE'));
  const file = pathToFileURL(join(ws, 'app.html')).href;
  for (const [url, want] of [[file + '#/about', 'ONE ROUTE #/about QUERY none'], [file + '?tab=2', 'ONE ROUTE none QUERY 2'], ['app.html#/about', 'ONE ROUTE #/about QUERY none'], ['./app.html?tab=2#/x', 'ONE ROUTE #/x QUERY 2'],
    ['C# notes#/deep', 'ONE ROUTE #/deep QUERY none'], ['.preview/app.html?tab=3#/dot', 'ONE ROUTE #/dot QUERY 3']]) assert.ok((await call('browser_open', { url })).includes(want), url);
  await call('browser_open', { url: 'app.html#/about' }); writeFileSync(join(ws, 'app.html'), app('TWO'));
  assert.match(await call('browser_open', { url: 'app.html#/about' }), /TWO ROUTE #\/about/, 'the changed file is loaded, not only the place in the old page');
  assert.match(await call('browser_update_html', { html: '<title>N</title><h1>NEW DOT</h1>', filePath: '.preview/new.html' }), /-> \.preview\/new\.html[^]*NEW DOT/, 'a page saved in a dot folder is shown');
  const old = text => Buffer.from(text, 'latin1');
  writeFileSync(join(ws, 'old.txt'), old('Müller')); writeFileSync(join(ws, 'new.txt'), 'Müller'); writeFileSync(join(ws, '.preview/old.html'), old('<h1>Müller</h1>')); writeFileSync(join(ws, 'old.html'), old('<!doctype html><meta charset="windows-1252"><h1>Müller</h1>'));
  for (const url of ['old.txt', 'new.txt', 'old.html', '.preview/old.html']) assert.match(await call('browser_open', { url }), /Müller/, url);
  // A far name is refused by its text: looking for the file would sign in to that computer. (This share does not exist, on this computer.)
  assert.match(await call('browser_open', { url: 'file://127.0.0.1/no-such-share/x.html' }), /^ERROR Browser access outside/); assert.match(await call('browser_open', { url: '\\\\127.0.0.1\\no-such-share\\x.html' }), /^ERROR Browser access outside/);
  assert.equal(await call('browser_open', { url: 'file:///app.html' }), 'ERROR That local file does not exist.');
});

test('a page is read in its own encoding everywhere: over its address, in the panel, in a dot folder and as current_html', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const page = '\ufeff<!doctype html><title>P</title><h1>Müller</h1>', le = Buffer.from(page, 'utf16le');   // what ">" of Windows PowerShell 5.1 writes
  mkdirSync(join(ws, '.preview')); for (const at of ['le.html', '.preview/le.html']) writeFileSync(join(ws, at), le); writeFileSync(join(ws, 'be.html'), Buffer.from(le).swap16());
  writeFileSync(join(ws, 'named.html'), Buffer.concat([Buffer.from('<!doctype html><meta charset="windows-1251"><h1>'), Buffer.from([0xcf, 0xf0, 0xe8, 0xe2, 0xe5, 0xf2]), Buffer.from('</h1>')]));
  writeFileSync(join(ws, 'odd.html'), Buffer.from('<!doctype html><meta charset="no-such-name"><h1>Müller</h1>', 'latin1'));
  for (const [url, want] of [['le.html', /Müller/], ['.preview/le.html', /Müller/], ['be.html', /Müller/], ['named.html', /Привет/], ['odd.html', /Müller/]]) {
    assert.match(await call('browser_open', { url }), want, url); assert.match(call.state().stageHtml, want, 'the panel: ' + url); assert.match(await call('browser_open', { url: 'current_html' }), want, 'current_html after ' + url);
  }
});

test('the same address with a # is loaded again: a page of a server and a text file', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  let version = 'ONE'; const s = createServer((q, r) => { r.writeHead(200, { 'content-type': 'text/html', 'cache-control': 'no-store' }); r.end(`<!doctype html><title>App</title><h1 id=h></h1><script>const f=()=>h.textContent="${version} "+location.hash;onhashchange=f;f()</script>`); });
  const app = `http://127.0.0.1:${await listen(s)}/#/about`; t.after(() => shut(s));
  assert.match(await call('browser_open', { url: app }), /ONE #\/about/); version = 'TWO';
  assert.match(await call('browser_open', { url: app }), /TWO #\/about/); version = 'THREE'; assert.match(await call('browser_open', { url: app + '2' }), /THREE #\/about2/, 'another place in the same page');
  await call('browser_open', { url: 'notes.md#usage' }); writeFileSync(join(ws, 'notes.md'), '# CHANGED'); assert.match(await call('browser_open', { url: 'notes.md#usage' }), /# CHANGED/);
});

test('an address that opens nothing says so, and the page from before stays the open one', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const zip = `strata-test-${process.pid}-${Date.now()}.zip`, home = join(userInfo().homedir, 'Downloads'), landed = () => existsSync(home) ? readdirSync(home).filter(n => n.startsWith(zip.slice(0, -4))) : []; t.after(() => landed().forEach(n => rmSync(join(home, n), { force: true })));
  writeFileSync(join(ws, zip), Buffer.concat([Buffer.from('PK\x03\x04', 'latin1'), Buffer.alloc(3000, 1)])); const GIVEN = `${zip} is a file to download, which this browser neither shows nor saves (http://127.0.0.1:`;
  const first = await call('browser_open', { url: zip }); assert.ok(first.startsWith('ERROR Nothing was opened: ' + GIVEN), first); assert.doesNotMatch(first, /still open/, 'there was no page before');
  assert.match(await call('browser_open', { url: 'site' }), /SITE/);
  writeFileSync(join(ws, 'broken.html'), '<title>Broken</title><h1>BROKEN PAGE</h1><script>console.error("BOOM")</script>'); await call('browser_open', { url: 'broken.html' });
  const view = () => { const { isLocalStage, stageHtml, url, displayUrl, title, consoleErrors } = call.state(); return { isLocalStage, stageHtml, url, displayUrl, title, consoleErrors }; }, before = view(); assert.deepEqual([before.isLocalStage, before.title, before.consoleErrors], [true, 'broken.html', ['BOOM']]);
  assert.match(await call('browser_open', { url: zip }), /^ERROR Nothing was opened: .*\. The page from before is still open\.$/); assert.deepEqual(view(), before, 'the panel, the rules for own pages and the errors of the page stay with it');
  assert.match(await call('browser_inspect_design'), /BOOM/, 'the design check still knows them'); assert.match(await call('browser_snapshot'), /BROKEN PAGE/);
  const none = createServer((q, r) => { r.writeHead(204); r.end(); }), port = await listen(none); t.after(() => shut(none));
  assert.equal(await call('browser_open', { url: `http://127.0.0.1:${port}/` }), 'ERROR Nothing was opened: the address gave an empty answer. The page from before is still open.');
  // A page that loads itself again is no answer to the address that was asked for.
  writeFileSync(join(ws, 'live.html'), '<title>Live</title><h1>LIVE</h1><script>setTimeout(()=>location.reload(),150)</script>'); await call('browser_open', { url: 'live.html' }); assert.match(await call('browser_open', { url: zip }), /^ERROR Nothing was opened/);
  writeFileSync(join(ws, 'link.html'), `<title>L</title><h1>LINKS</h1><a href="${zip}">get</a>`); const links = await call('browser_open', { url: 'link.html' }); assert.doesNotMatch(links, /to download/);
  const clicked = await call('browser_click', { ref: refOf(links, /"get"/) }); assert.ok(clicked.startsWith(GIVEN), clicked); assert.doesNotMatch(await call('browser_snapshot'), /to download/, 'said once');
  await new Promise(r => setTimeout(r, 1500)); assert.deepEqual(landed(), [],"nothing lands in the person's own Downloads folder");
  await call('browser_open', { url: 'site' });
  assert.match(await call('browser_open', { url: 'empty' }), /^ERROR empty is a folder/);
  for (const other of ['two', 'three']) await call('browser_open', { html: '<h1>other</h1>' }, other);   // two pages at most: the first is closed
  assert.match(await call('browser_snapshot'), /^The page was closed because[^]*SITE/, 'the page that was really open comes back');
});

test('a page made with browser_update_html and the results of a search come back after they were closed', { skip, timeout: 120_000 }, async t => {
  let asked = 0; const searcher = { search: async () => { asked++; return { sources: [{ title: 'FOUND IT', url: 'https://example.com/a', snippet: 's' }] }; } };
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed, searcher }); t.after(() => removeFolder(dir));
  const back = async () => { for (const other of ['two', 'three']) await call('browser_open', { html: '<h1>other</h1>' }, other); return call('browser_snapshot'); };
  await call('browser_open', { url: 'site' }); await call('browser_update_html', { html: '<title>Shop</title><h1>SHOP PAGE</h1>', filePath: 'shop.html' });
  assert.match(await back(), /^The page was closed because[^]*It was opened again[^]*URL: \S+\/shop\.html\n[^]*SHOP PAGE/, 'the saved file, not a copy');
  await call('browser_update_html', { html: '<title>Loose</title><h1>NOT IN A FILE</h1>' }); assert.match(await back(), /^The page was closed because[^]*NOT IN A FILE/);
  await call('browser_search', { query: 'thing' }); assert.match(await back(), /^The page was closed because[^]*FOUND IT/); assert.equal(asked, 1, 'the web is not asked again'); assert.equal(call.state().isLocalStage, false, 'the rules for other pages stay');
});

test('browser_update_html takes the names that browser_open takes, and does not look at another computer', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const page = word => `<!doctype html><title>App</title><h1 id=h></h1><script>h.textContent="${word} "+location.search+location.hash</script>`, text = name => readFileSync(join(ws, name), 'utf8');
  writeFileSync(join(ws, 'app.html'), page('OLD')); mkdirSync(join(ws, 'C# notes')); writeFileSync(join(ws, 'a.html#b.html'), 'x'); const save = (filePath, word) => call('browser_update_html', { html: page(word), filePath });
  assert.match(await save('app.html#/about', 'NEW'), /-> app\.html\)[^]*NEW #\/about/); assert.match(text('app.html'), /NEW/);
  assert.match(await save('app.html?tab=2', 'NEWER'), /-> app\.html\)[^]*NEWER \?tab=2/); assert.match(text('app.html'), /NEWER/);
  assert.match(await save('fresh.html#/x', 'FRESH'), /-> fresh\.html\)/); assert.match(text('fresh.html'), /FRESH/);
  assert.match(await save('C# notes/n.html', 'NOTES'), /-> C# notes\/n\.html\)/); assert.match(await save('a.html#b.html', 'WHOLE'), /-> a\.html#b\.html\)/); assert.match(text('a.html#b.html'), /WHOLE/, 'a name with a # that is there');
  assert.deepEqual(readdirSync(ws).filter(n => /#|\?/.test(n)).sort(), ['C# notes', 'a.html#b.html'], 'no new folder');
  // Looking for the file would sign in to that computer. (This share does not exist, on this computer.)
  const looked = [], was = { lstatSync: fs.lstatSync, existsSync: fs.existsSync, realpathSync: fs.realpathSync, statSync: fs.statSync }, FAR = '\\\\127.0.0.1\\no-such-share\\x.html';
  const restore = () => { Object.assign(fs, was); syncBuiltinESMExports(); }; t.after(restore);
  for (const [name, fn] of Object.entries(was)) fs[name] = Object.assign((path, ...more) => { if (/no-such-share/.test(String(path))) looked.push(name); return fn(path, ...more); }, fn);
  syncBuiltinESMExports(); const far = await save(FAR, 'FAR'); restore();
  assert.match(far, /NOT saved to \S+: the path is outside the folder of this chat/); assert.deepEqual(looked, []);
});

test('a page is saved into a folder that did not exist; one that could not be saved says so', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const save = filePath => call('browser_update_html', { html: '<h1>NEW PAGE</h1>', filePath });
  assert.match(await save('fresh/deep/page.html'), /-> fresh\/deep\/page\.html/); assert.match(readFileSync(join(ws, 'fresh/deep/page.html'), 'utf8'), /NEW PAGE/);
  assert.match(await save('fresh/deep/page.html/x.html'), /NOT saved to fresh\/deep\/page\.html\/x\.html: it could not be written \(/);
  assert.match(await save('../beside.html'), /NOT saved to \.\.\/beside\.html: /); assert.equal(existsSync(join(dir, 'beside.html')), false);
});

test('a page is not saved through a link that leads out of the project', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  if (!linkFile(join(dir, 'outside.txt'), join(ws, 'lnk.html'))) return t.skip('no right to make links');
  linkFile(join(dir, 'not-there.html'), join(ws, 'nothing.html')); linkFile(join(ws, 'site/index.html'), join(ws, 'inside.html'));
  const save = filePath => call('browser_update_html', { html: '<h1>OVERWRITTEN</h1>', filePath });
  assert.match(await save('lnk.html'), /NOT saved to lnk\.html: the path is outside/); assert.equal(readFileSync(join(dir, 'outside.txt'), 'utf8'), 'ZEBRA');
  assert.match(await save('nothing.html'), /NOT saved to nothing\.html/); assert.equal(existsSync(join(dir, 'not-there.html')), false);
  assert.match(await save('inside.html'), /-> inside\.html/); assert.match(readFileSync(join(ws, 'site/index.html'), 'utf8'), /OVERWRITTEN/, 'a link inside the project works as before');
  assert.match(await save('fresh/deep/page.html'), /-> fresh\/deep\/page\.html/); assert.ok(existsSync(join(ws, 'fresh/deep/page.html')));
});

test('a page with its own style and scripts is shown with them, by name and by file address', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const put = (name, text) => writeFileSync(join(ws, 'site', name), text);
  put('index.html', '<!doctype html><title>Site</title><link rel=stylesheet href=style.css><h1>Site</h1><p id=a>no script</p><p id=b>no module</p><p id=c>no data</p><p id=d></p><script src=app.js></script><script type=module src=mod.js></script>');
  put('style.css', 'body{background:rgb(1,2,3);color:#fff}'); put('data.json', '{"x":"DATA READ"}'); put('part.js', 'export const word = "MODULE RAN"');
  put('app.js', 'a.textContent="SCRIPT RAN";localStorage.x="STORAGE WORKS";d.textContent=localStorage.x;fetch("data.json").then(r=>r.json()).then(j=>c.textContent=j.x)');
  put('mod.js', 'import { word } from "./part.js"; b.textContent=word+" "+getComputedStyle(document.body).backgroundColor');
  for (const url of ['site/index.html', pathToFileURL(join(ws, 'site/index.html')).href]) {
    await call('browser_open', { url }); const seen = await call('browser_snapshot');
    for (const word of ['SCRIPT RAN', 'MODULE RAN rgb(1, 2, 3)', 'DATA READ', 'STORAGE WORKS']) assert.ok(seen.includes(word), `${url}: ${word} is not in ${seen}`);
  }
});
