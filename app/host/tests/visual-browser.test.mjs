import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createVisualBrowserManager, validateBrowserTarget } from '../server/visual-browser.mjs';
import {
  extractLatestHtmlFromHistory,
  shouldUseVisualBrowser,
  executeVisualBrowserTool,
} from '../server/visual-browser-tools.mjs';
import { findBrowser } from '../server/agent/browser-probe.mjs';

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
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});
