// What a page does beside its content reaches the assistant at once: a question it asks, a tab it opens, a file it misses.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { browser, listen, project, refOf, shut, skip } from './helpers/browser-project.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

test('a page asks a question, opens a tab and misses its files: every step answers quickly and says so', { skip, timeout: 60_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const pages = {
    '/': `<title>Shop</title><h1>Shop</h1><button onclick="alert('Saved')">Save</button><button onclick="o.textContent='answer '+confirm('Delete it?')">Delete</button><div id=o>idle</div><a href=/report target=_blank>Report</a>`,
    '/report': '<title>Report</title><h1>The report</h1>', '/edit': '<title>Edit</title><h1>Edit</h1><input aria-label=Text><script>addEventListener("beforeunload",e=>{e.preventDefault();e.returnValue="x"})</script>',
    '/app': '<title>App</title><link rel=stylesheet href=/style.css><h1>App</h1><script src=/app.js></script>',
  };
  const s = createServer((q, r) => { r.writeHead(pages[q.url] ? 200 : 404, { 'content-type': 'text/html' }); r.end(pages[q.url] && '<!doctype html>' + pages[q.url]); }), base = `http://127.0.0.1:${await listen(s)}`; t.after(() => shut(s));
  const quick = async (...x) => { const at = Date.now(), said = await call(...x), ms = Date.now() - at; assert.ok(ms < 8000, `${x[0]} took ${ms} ms`); assert.doesNotMatch(said, /^ERROR/); return said; };
  const press = async name => quick('browser_click', { ref: refOf(await call('browser_snapshot'), name) });

  await call('browser_open', { url: base + '/' });
  assert.match(await press(/Save/), /Page dialog \(alert\).*Saved/);
  assert.match(await press(/Delete/), /answered with Cancel.*Delete it\?/); assert.match(await quick('browser_snapshot'), /answer false/);
  assert.match(await press(/Report/), new RegExp(`new tab.*${base}/report`)); assert.match(await quick('browser_snapshot'), /Shop/, 'the old page stays the open one');

  await call('browser_type', { ref: refOf(await call('browser_open', { url: base + '/edit' }), /"Text"/), text: 'hello' });
  assert.match(await quick('browser_open', { url: base + '/app' }), /"App"|App/, 'the page is left without a wait');
  const look = await quick('browser_snapshot') + await quick('browser_inspect_design');
  for (const file of ['/style.css', '/app.js']) assert.match(look, new RegExp(`${file}[^]{0,200}404|404[^]{0,200}${file}`), file);
});
