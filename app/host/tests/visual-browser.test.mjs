import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { createVisualBrowserManager, validateBrowserTarget, readDevToolsPortFile } from '../server/visual-browser.mjs';
import {
  extractLatestHtmlFromHistory,
  shouldUseVisualBrowser,
  executeVisualBrowserTool,
} from '../server/visual-browser-tools.mjs';
import { findBrowser } from '../server/agent/browser-probe.mjs';
import { toolVerb } from '../server/agent/events.mjs';
import { runVisualBrowserTurn } from '../server/visual-agent-loop.mjs';

test('a browser that hands its start to a new process (pending update) is found through DevToolsActivePort', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-port-'));
  try {
    assert.equal(readDevToolsPortFile(dir), null, 'no file yet');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d', 'utf8');
    assert.equal(readDevToolsPortFile(dir), 'ws://127.0.0.1:60517/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n', 'utf8');                       // half written: not an address yet
    assert.equal(readDevToolsPortFile(dir), null);
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/somewhere/else', 'utf8');        // only the browser endpoint is taken
    assert.equal(readDevToolsPortFile(dir), null);
    const src = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8');
    assert.match(src, /if \(code === 0\) return;/, 'an exit with code 0 is a hand-over, not a failure');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a system browser inherits the environment recorded before AppImage hooks', { skip: process.platform !== 'linux' }, async (t) => {
  const browser = findBrowser();
  if (!browser.found) return t.skip('No system browser is installed');

  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-env-'));
  const page = join(dir, 'index.html');
  writeFileSync(page, '<h1>External environment probe</h1>');
  const wrapper = join(dir, 'browser');
  writeFileSync(wrapper, `#!/bin/sh
[ -z "$APPDIR" ] && [ "$STRATA_TEST_BROWSER_ENV" = original ] || exit 127
exec "$STRATA_TEST_BROWSER" "$@"
`, { mode: 0o700 });

  const original = { PATH: process.env.PATH, HOME: process.env.HOME, STRATA_TEST_BROWSER: browser.path, STRATA_TEST_BROWSER_ENV: 'original' };
  const changed = {
    APPDIR: dir,
    STRATA_TEST_BROWSER_ENV: 'appimage',
    STRATA_ORIGINAL_ENV: Buffer.from(Object.entries(original).map(([k, v]) => `${k}=${v}\0`).join('')).toString('base64'),
  };
  const saved = Object.fromEntries(Object.keys(changed).map(key => [key, process.env[key]]));
  Object.assign(process.env, changed);
  const manager = createVisualBrowserManager({ findBrowserImpl: () => ({ ...browser, path: wrapper }) });
  try {
    const result = await manager.open('appimage-env', { url: pathToFileURL(page).href, workspacePath: dir });
    assert.match(result.text, /External environment probe/);
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await manager.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('validateBrowserTarget blocks cloud metadata, internal Strata ports, and outside-workspace file:// URLs', () => {
  const ws = mkdtempSync(join(tmpdir(), 'strata-vb-ws-'));
  const insideHtml = join(ws, 'index.html');
  writeFileSync(insideHtml, '<!doctype html><html><body>ok</body></html>', 'utf8');
  try {
    assert.throws(() => validateBrowserTarget('http://169.254.169.254/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18791/api/chats', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18500/v1/models', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('javascript:alert(1)'), /Unsupported browser protocol/);
    assert.throws(() => validateBrowserTarget('file:///C:/Windows/win.ini', { workspacePath: ws }), /outside|not exist/i);

    const allowedStage = validateBrowserTarget('http://127.0.0.1:18791/api/visual-browser/stage/abcdef1234567890', { hostPort: 18791 });
    assert.match(allowedStage.url, /\/api\/visual-browser\/stage\//);

    const allowedLocal = validateBrowserTarget('index.html', { workspacePath: ws });
    assert.equal(allowedLocal.displayUrl, 'index.html');
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test('shouldUseVisualBrowser detects search, URL browsing, and visual HTML design prompts while ignoring plain chat', () => {
  assert.equal(shouldUseVisualBrowser({ message: 'What is your name?' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Explain binary search in Python' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Search for WebGPU browser support and check the top page' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Visually improve the HTML design in the sidebar' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Open https://example.com and check the heading' }), true);

  const history = [
    { role: 'assistant', content: 'Here is the page:\n```html\n<!doctype html><html><body><h1>Hi</h1></body></html>\n```' },
  ];
  assert.equal(extractLatestHtmlFromHistory(history)?.includes('<h1>Hi</h1>'), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Check mobile responsive view and contrast in the browser', history }), true);

  const clientSrc = readFileSync(new URL('../src/lib/client.ts', import.meta.url), 'utf8');
  assert.match(clientSrc, /'browser-view'/, 'EventSource registers browser-view SSE listener');
});

test('every step of the browser panel is a sentence that the page has in every language; what it is about stands apart', () => {
  const source = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8'), dir = new URL('../src/locales/', import.meta.url);
  const english = new Set(readdirSync(dir).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(new URL(f, dir), 'utf8')))));
  const steps = [...source.matchAll(/addStep\(sess, '(\w+)', ([^;]+)\);|\bstep(?::| =) '(\w+)'/g)].map(m => [m[1] ?? m[3], m[2] ?? '']);
  assert.ok(steps.length >= 10, 'found ' + steps);
  for (const [tool, detail] of steps) {
    const label = toolVerb('mcp__strata-visual-browser__browser_' + tool, 'running');
    assert.ok(english.has(label) && label !== 'Using the browser', tool + ': ' + label);
    assert.doesNotMatch(detail, /[A-Z][a-z]+ing\b/, 'no words of ours: ' + detail);
  }
});

test('headless CDP visual browser opens staged HTML, snapshots @eN refs, glides cursor, clicks, and audits contrast/overflow', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  const events = [];
  let manager;
  const server = http.createServer((req, res) => {
    const m = /^\/api\/visual-browser\/stage\/([a-f0-9]+)$/.exec(req.url.split('?')[0]);
    if (m && manager) {
      const page = manager.getStagePage(m[1]);
      if (page) {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(page.html);
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  manager = createVisualBrowserManager({
    hostPort: () => port,
    publish: ev => events.push(ev),
    animationDelayMs: 10,
  });

  try {
    const sampleHtml = `<!doctype html>
<html>
<head><title>Studio Test</title></head>
<body style="margin:0;padding:24px;background:#ffffff;color:#111827;font-family:sans-serif">
  <h1>Interactive Counter</h1>
  <p style="color:#e5e7eb">Very faint text</p>
  <button id="inc" onclick="document.getElementById('out').textContent='Clicked!'">Run Action</button>
  <div id="out">Idle</div>
</body>
</html>`;

    const opened = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_open',
      args: { html: sampleHtml, title: 'Counter Page' },
    });
    assert.match(opened.text, /@e1 button "Run Action"/);
    assert.ok(events.some(e => e.active === true && e.frame?.startsWith('data:image/jpeg;base64,')));
    assert.ok(!events.some(e => e.frame && e.url === 'about:blank'), 'browser startup never publishes the blank tab');
    assert.ok(events.every(e => e.openedAt > 0 && e.openedAt === events[0].openedAt && e.openedAt <= e.updatedAt));
    assert.equal(events[0].frame, undefined, 'show the themed startup state before the first navigation');

    const audited = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_inspect_design',
      args: {},
    });
    assert.match(audited.text, /Low text contrast/i, 'flags #e5e7eb on #ffffff');

    const clicked = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_click',
      args: { ref: 'e1' },
    });
    assert.match(clicked.text, /Clicked!/, 'DOM updated after CDP mouse click on @e1');
    assert.ok(events.some(e => e.cursor?.visible === true && e.cursor?.label?.includes('@e1')));
    const view = manager.getState('s_test_vb');
    assert.equal(view.cursor.label, 'Clicked "Run Action"');
    // The page shows these in its own language: the sentence is one it has, and what comes from the page of the person stands beside it.
    await manager.scroll('s_test_vb', { direction: 'up' });
    assert.deepEqual(events.at(-1).steps.map(s => [s.label, s.detail]), [['Opening a page in the browser', 'Counter Page.html'], ['Inspecting page design', '1280×800'], ['Clicking on the page', '"Run Action"'], ['Scrolling the page', '↑']]);
    assert.deepEqual([...new Set(events.map(e => e.cursor?.label).filter(Boolean))], ['Studio Test', '"Run Action" · @e1', 'Clicked "Run Action"']);
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});

test('without the Harness a turn that used all browser steps ends with an answer, or says that it stopped', async () => {
  const play = async words => {
    const asked = [], frames = [];
    const fetcher = async (url, { body }) => {
      const q = JSON.parse(body); asked.push(q);
      const delta = q.tools ? { tool_calls: [{ index: 0, id: 'c' + asked.length, function: { name: 'browser_snapshot', arguments: '{}' } }] } : { content: words };
      return new Response(`data: ${JSON.stringify({ choices: [{ delta, finish_reason: q.tools ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } });
    };
    const visualBrowser = { getState: () => null, snapshot: async () => { throw new Error('no page'); } };
    await runVisualBrowserTurn({ visualBrowser, sessionId: 'c', message: 'Look at the page', endpoint: { baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', label: 'M' }, fetcher, onFrame: f => frames.push(f) });
    return { asked, frames, text: frames.filter(f => f.type === 'delta').map(f => f.text).join('') };
  };
  const good = await play('The page is empty.');
  assert.equal(good.text, 'The page is empty.');
  assert.deepEqual([good.asked.length, good.asked.at(-1).tools], [11, undefined], 'ten steps, then a request without tools');
  assert.equal(good.asked.at(-1).messages.filter(m => m.role === 'tool').length, 10, 'with all that was seen');
  assert.match((await play('')).frames.find(f => f.type === 'notice')?.message ?? '', /Stopped after 10 browser steps/);
});
