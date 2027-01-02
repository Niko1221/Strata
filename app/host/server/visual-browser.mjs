/** The browser in the side bar: starts an installed Chrome, Edge or Chromium headless, talks to it over the DevTools protocol, sends its picture, the pointer and
 *  the marks to the page (`event: browser-view`), and shows pages of the project from a server of their own. */

import { isUtf8 } from 'node:buffer';
import { spawn, spawnSync } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import { createReadStream, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, resolve, sep } from 'node:path';
import { pipeline } from 'node:stream';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { findBrowser } from './agent/browser-probe.mjs';
import { toolVerb } from './agent/events.mjs';
import { farPath } from './agent/closed-places.mjs';
import { externalEnvironment } from './external-env.mjs';
import { createDuckDuckGoSearch } from './web-search-ddg.mjs';
import {
  DESIGN_AUDIT_EXPRESSION,
  SNAPSHOT_EXPRESSION,
  formatDesignAuditForModel,
  actionObservation,
  fieldStart,
  renderSearchResultsHtml,
  resolveRefExpression,
  setValueExpression,
  VALUE_FIELDS,
} from './visual-browser-snapshot.mjs';

const VIEWPORT_PRESETS = Object.freeze({
  desktop: { width: 1280, height: 800, mobile: false, preset: 'desktop' },
  tablet: { width: 820, height: 1080, mobile: true, preset: 'tablet' },
  mobile: { width: 390, height: 844, mobile: true, preset: 'mobile' },
});

const MAX_SESSIONS = 2;
const SCREENCAST_IDLE_MS = 10_000;
const TEMP_DIR_MAX_AGE_MS = 2 * 3600_000;
const IDLE_TTL_MS = 5 * 60 * 1000;
/** A browser that was just started starts its renderer too. A new Chrome that the system has not checked yet takes far longer than the 20 s of an ordinary command. */
const FIRST_NAVIGATE_TIMEOUT_MS = 75_000;

/** The DevTools address from the file in the browser's profile folder (line 1 the port, line 2 the path), or null while it is not there. */
export function readDevToolsPortFile(profileDir) {
  try {
    const [port, path] = readFileSync(join(profileDir, 'DevToolsActivePort'), 'utf8').split(/\r?\n/);
    return /^\d{2,5}$/.test(port ?? '') && /^\/devtools\/browser\/[\w-]+$/.test(path ?? '') ? `ws://127.0.0.1:${port}${path}` : null;
  } catch { return null; }
}

export function sweepTempDirs({ baseDir = tmpdir(), maxAgeMs = TEMP_DIR_MAX_AGE_MS, now = Date.now } = {}) {
  let swept = 0;
  let entries = [];
  try { entries = readdirSync(baseDir, { withFileTypes: true }); } catch { return 0; }
  const cutoff = now() - maxAgeMs;
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('strata-vbrowser-')) continue;
    const full = join(baseDir, entry.name);
    try {
      if (statSync(full).mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        swept++;
      }
    } catch { /* in use or already gone */ }
  }
  return swept;
}
const BLOCKED_HOSTS = new Set([
  '169.254.169.254',
  '100.100.100.200',
  'metadata.google.internal',
  'metadata.internal',
  '[fd00:ec2::254]',
]);

const sleep = ms => new Promise(r => setTimeout(r, ms));
const FILE_TYPES = { '.html': 'text/html; charset=utf-8', '.htm': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.woff': 'font/woff', '.wasm': 'application/wasm', '.xml': 'text/xml; charset=utf-8', '.pdf': 'application/pdf', '.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime', '.m4v': 'video/mp4', '.ogv': 'video/ogg', '.mp3': 'audio/mpeg', '.m4a': 'audio/mp4', '.wav': 'audio/wav', '.ogg': 'audio/ogg', '.flac': 'audio/flac' };
const NOT_SHOWN = 'Not shown. There is no such file here, or it is closed to pages: a name that starts with a dot, a place outside the project folder, a folder blocked in Settings, or a file with saved keys.';
/** UTF-8 is said only when it is true: a file in an old code page, or one that names its own encoding, is left to the browser. */
const typeOf = (file, body) => { const type = FILE_TYPES[extname(file).toLowerCase()] ?? 'text/plain; charset=UTF-8'; return isUtf8(body) ? type : type.replace(/; charset.*/, ''); };
/** A page read as the browser reads it: UTF-16 by its mark (Windows PowerShell 5.1 writes it with ">"), UTF-8, the encoding the page names, or the old one of Windows. */
const htmlOf = file => {
  const body = readFileSync(file), named = /charset\s*=\s*["']?(?!utf-?8)([\w-]+)/i.exec(body.toString('latin1', 0, 1024))?.[1];
  const as = name => new TextDecoder(name).decode(body);
  if (body[0] === 0xff && body[1] === 0xfe) return as('utf-16le');
  if (body[0] === 0xfe && body[1] === 0xff) return as('utf-16be');
  try { return as(isUtf8(body) ? 'utf-8' : named ?? 'windows-1252'); } catch { return as('windows-1252'); }   // a name nobody knows
};
/** How many names below `root` start with a dot on the drive: ENV~1 is .env. Where the drive does not tell its names (some RAM disks) every short name counts. */
function dotNames(root, full) {
  let path = full.slice(root.length), hidden = /^\.|~\d/;
  try { path = realpathSync.native(full).replace(realpathSync.native(root), ''); hidden = /^\./; } catch { /* the names as they came */ }
  return path.split(sep).filter(name => hidden.test(name)).length;
}
/** One folder, read only, on a port of its own: another origin than the host, so request-guard.mjs refuses its pages. Names with a dot in front are not served,
 *  nor what `closed` names: a page can send away what it reads. */
export async function serveFolder(root, closed = () => false) {
  let port = 0;
  const server = createServer((req, res) => {
    const no = code => { res.writeHead(code, { 'content-type': 'text/plain' }); res.end(code === 404 ? NOT_SHOWN : undefined); };
    if (req.headers.host !== `127.0.0.1:${port}` || !['GET', 'HEAD'].includes(req.method)) return no(403);
    try {
      const rel = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      if (/(^|[\\/])\./.test(rel) || rel.includes(':')) return no(404);
      let full = realpathSync(join(root, rel));
      if (statSync(full).isDirectory()) full = realpathSync(join(full, 'index.html'));
      if (!full.startsWith(root + sep) || closed(full)) return no(404);
      if (dotNames(root, full) > full.slice(root.length).split(`${sep}.`).length - 1) return no(404);   // A link into a dot folder (pnpm) is served
      const kept = { 'cache-control': 'no-store', 'referrer-policy': 'no-referrer' }, type = FILE_TYPES[extname(full).toLowerCase()], size = statSync(full).size;
      if (/^(?:video|audio)/.test(type) && size) {   // sent as it is read, from the place the player asks for: a video can be bigger than the memory
        const [, a, b] = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '') ?? [], part = !!(a || b);
        const start = a ? Number(a) : b ? Math.max(0, size - Number(b)) : 0, end = a && b ? Math.min(Number(b), size - 1) : size - 1;
        if (start > end) { res.writeHead(416, { 'content-range': `bytes */${size}` }); return res.end(); }
        res.writeHead(part ? 206 : 200, { ...kept, 'content-type': type, 'accept-ranges': 'bytes', 'content-length': end - start + 1, ...(part && { 'content-range': `bytes ${start}-${end}/${size}` }) });
        return req.method === 'HEAD' ? res.end() : pipeline(createReadStream(full, { start, end }), res, () => {});
      }
      const body = readFileSync(full);
      res.writeHead(200, { ...kept, 'content-type': typeOf(full, body) }); res.end(req.method === 'HEAD' ? undefined : body);
    } catch { no(404); }
  });
  await new Promise((ok, bad) => { server.once('error', bad); server.listen(0, '127.0.0.1', ok); });
  server.unref(); port = server.address().port;
  return { url: file => `http://127.0.0.1:${port}/${file.slice(root.length + 1).split(sep).map(encodeURIComponent).join('/')}`, close: () => { server.closeAllConnections?.(); server.close(); } };
}

function connectWebSocket(wsUrl) {
  return new Promise((resolvePromise, rejectPromise) => {
    const ws = new globalThis.WebSocket(wsUrl);
    const onErr = err => rejectPromise(err?.error ?? new Error(`WebSocket connection failed: ${wsUrl}`));
    ws.addEventListener('open', () => { ws.removeEventListener('error', onErr); resolvePromise(ws); }, { once: true });
    ws.addEventListener('error', onErr, { once: true });
  });
}

/** A target may not be a port of Strata, a cloud's metadata or a file outside the chat's folder. */
export function validateBrowserTarget(rawUrl, { hostPort, forbiddenPorts = [], workspacePath = null } = {}) {
  const input = String(rawUrl ?? '').trim();
  if (!input) throw new Error('Provide a URL or HTML file path to open.');
  // Already a look whether a file is there signs in to the other computer, so a far name is refused by its text.
  const near = (path, root) => { if (farPath({ arguments: { path } }, root)) throw new Error('Browser access outside the current workspace folder is blocked.'); };

  if (workspacePath && !/^[a-zA-Z][a-zA-Z0-9+.-]+:/.test(input) && !input.startsWith('//')) {
    const root = realpathSync(workspacePath);
    near(input, root);
    // index.html#/about: the longest part that is a file, so a name with # in it is found too.
    const cut = [input.length, ...[...input.matchAll(/[?#]/g)].map(m => m.index).reverse()].find(n => n && existsSync(resolve(root, input.slice(0, n))));
    if (cut) {
      const full = resolve(root, input.slice(0, cut));
      const real = realpathSync(full);
      const inside = real === root || real.startsWith(root + sep);
      if (!inside) throw new Error('Browser access outside the current workspace folder is blocked.');
      return { url: pathToFileURL(real).href, displayUrl: input, localFile: real, tail: input.slice(cut) };
    }
  }

  let parsed;
  try {
    parsed = new URL(/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(input) ? input : `https://${input}`);
  } catch {
    throw new Error(`Invalid browser URL: ${input}`);
  }

  if (parsed.protocol === 'file:') {
    if (!workspacePath) throw new Error('Local file:// URLs require an active workspace folder.');
    const root = realpathSync(workspacePath);
    let targetPath;
    const orMissing = look => { try { return look(); } catch { throw new Error('That local file does not exist.'); } };   // file:///app.html is no full path here
    // file://computer/share: Windows reads it as a share (near() judges it); elsewhere fileURLToPath cannot, and it was answered as a missing file.
    if (parsed.host && process.platform !== 'win32') throw new Error('Browser access outside the current workspace folder is blocked.');
    near(targetPath = orMissing(() => fileURLToPath(parsed)), root);
    targetPath = orMissing(() => realpathSync(targetPath));
    if (targetPath !== root && !targetPath.startsWith(root + sep)) {
      throw new Error('Browser file:// access outside the chat workspace folder is blocked.');
    }
    return { url: parsed.href, displayUrl: targetPath.slice(root.length + 1).replace(/\\/g, '/') || parsed.pathname, localFile: targetPath, tail: parsed.search + parsed.hash };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported browser protocol "${parsed.protocol}" (use https://, http://, or a workspace HTML file).`);
  }

  const host = parsed.hostname.toLowerCase();
  if (BLOCKED_HOSTS.has(host) || /^169\.254\./.test(host)) {
    throw new Error('Access to cloud metadata addresses is blocked.');
  }

  const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '[::1]' || host === '::1';
  if (isLoopback) {
    const port = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80));
    if (forbiddenPorts.includes(port)) {
      throw new Error('Access to internal Strata engine or bridge ports is blocked.');
    }
    if (hostPort && port === Number(hostPort) && !parsed.pathname.startsWith('/api/visual-browser/stage/')) {
      throw new Error('Access to Strata internal API routes from the visual browser is blocked.');
    }
  }

  return { url: parsed.href, displayUrl: parsed.href, localFile: null };
}

class CdpConnection {
  constructor(ws) {
    Object.assign(this, { ws, seq: 0, pending: new Map(), events: new Map(), closed: false });

    ws.addEventListener('message', ({ data }) => {
      let msg;
      try { msg = JSON.parse(typeof data === 'string' ? data : Buffer.from(data).toString('utf8')); } catch { return; }
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(msg.error.message || 'CDP command failed'));
        else entry.resolve(msg.result ?? {});
        return;
      }
      if (msg.method) {
        const list = this.events.get(msg.method);
        if (list) for (const fn of list) { try { fn(msg.params ?? {}); } catch {} }
      }
    });

    ws.addEventListener('close', () => {
      this.closed = true;
      for (const p of this.pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error('Browser connection closed.'));
      }
      this.pending.clear();
    });
  }

  send(method, params = {}, timeoutMs = 20_000, sessionId = null) {
    if (this.closed) return Promise.reject(new Error('Browser connection closed.'));
    const id = ++this.seq;
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Browser action timed out (${method}).`));
      }, timeoutMs);
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
  }

  on(method, fn) {
    const list = this.events.get(method) ?? [];
    list.push(fn);
    this.events.set(method, list);
  }

  close() {
    this.closed = true;
    try { this.ws.close(); } catch { /* it is closed */ }
  }
}

const KEYS = { Enter: 13, Tab: 9, Escape: 27, Backspace: 8, Delete: 46, ArrowDown: 40, ArrowUp: 38, ArrowLeft: 37, ArrowRight: 39, PageDown: 34, PageUp: 33, Home: 36, End: 35 };
function keySpec(key) {
  const said = String(key), name = Object.keys(KEYS).find(k => k.toLowerCase() === said.toLowerCase());
  if (name) return { key: name, code: name, windowsVirtualKeyCode: KEYS[name], ...(name === 'Enter' && { text: '\r' }) };
  if (said === ' ' || /^space$/i.test(said)) return { key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ' };
  if ([...said].length !== 1) throw new Error(`There is no key "${said.slice(0, 40)}" here. Keys: ${Object.keys(KEYS).join(', ')}, Space, or one character.`);
  // Only letters and digits have the number of their character: 46 is "." and also the key Delete.
  const plain = /^[a-z0-9]$/i.test(said), big = said.toUpperCase();
  return { key: said, text: said, ...(plain && { code: (/\d/.test(said) ? 'Digit' : 'Key') + big, windowsVirtualKeyCode: big.charCodeAt(0) }) };
}

const NO_PASSWORDS = 'Typing into password fields is blocked for safety.';
export function createVisualBrowserManager({
  hostPort = () => 8787,
  forbiddenPorts = () => [],
  publish = () => {},
  isSessionActive = () => false,
  findBrowserImpl = findBrowser,
  searcher = createDuckDuckGoSearch(),
  animationDelayMs = 560,
  /** What the assistant may not see: a blocked folder, a file with saved keys (tools-settings.mjs). */
  closed = () => false,
} = {}) {
  try { sweepTempDirs(); } catch { /* best effort */ }
  const sessions = new Map();
  const stagePages = new Map();
  const folders = new Map(), closedPages = new Map(), queues = new Map(), owners = new Map();
  const folderUrl = async (root, file) => { if (!folders.has(root)) folders.set(root, serveFolder(root, closed)); return (await folders.get(root)).url(file); };

  function publicView(sess, includeFrame = true) {
    const { sessionId, active, status, url, displayUrl, title, isLocalStage, viewport, cursor, highlight, updatedAt } = sess;
    return {
      sessionId, openedAt: sess.openedAt, active, status, url, displayUrl, title, isLocalStage, stageHtml: isLocalStage ? sess.stageHtml : null, viewport, cursor, highlight,
      steps: sess.steps.slice(-12), consoleErrors: sess.consoleErrors.slice(-6), updatedAt, ...(includeFrame && sess.frame ? { frame: sess.frame } : {}),
    };
  }

  function emit(sess, includeFrame = true) {
    // An old process can finish closing after the same chat opens a new browser.
    if (sessions.get(sess.sessionId) !== sess && (sess.active || sessions.has(sess.sessionId))) return;
    sess.updatedAt = Date.now();
    publish(publicView(sess, includeFrame));
  }

  function touchIdle(sess) {
    if (sess.idleTimer) clearTimeout(sess.idleTimer);
    sess.idleTimer = setTimeout(() => {
      if (isSessionActive(sess.sessionId)) { touchIdle(sess); return; }
      void closeSession(sess.sessionId, 'it was not used for 5 minutes');
    }, IDLE_TTL_MS);
    sess.idleTimer.unref?.();
  }

  function armScreencastIdle(sess) {
    clearTimeout(sess.screencastTimer);
    sess.screencastTimer = setTimeout(() => {
      sess.screencastTimer = null;
      if (!sess.active || !sess.cdp || sess.cdp.closed || !sess.screencastActive) return;
      sess.screencastActive = false;
      sess.cdp.send('Page.stopScreencast', {}, 2000).catch(() => {});
    }, SCREENCAST_IDLE_MS);
    sess.screencastTimer.unref();
  }

  async function ensureScreencast(sess) {
    if (!sess.cdp || sess.cdp.closed) return;
    if (!sess.screencastActive) {
      sess.screencastActive = true;
      await sess.cdp.send('Page.startScreencast', {
        format: 'jpeg',
        quality: 74,
        maxWidth: 1280,
        maxHeight: 900,
        everyNthFrame: 1,
      }, 4000).catch(() => { sess.screencastActive = false; });
    }
    armScreencastIdle(sess);
  }

  /** The sentence is that of the tool's card, which the page has in every language. */
  function addStep(sess, tool, detail) {
    sess.steps.push({ id: randomUUID().slice(0, 8), at: Date.now(), label: toolVerb(`mcp__strata-visual-browser__browser_${tool}`, 'running'), detail });
    if (sess.steps.length > 24) sess.steps.shift();
  }

  async function spawnCdpSession(sess) {
    const found = findBrowserImpl();
    if (!found.found || !found.path) {
      throw new Error('No Chrome, Microsoft Edge, or Chromium browser was found on this computer.');
    }
    const profileDir = mkdtempSync(join(tmpdir(), 'strata-vbrowser-'));
    sess.profileDir = profileDir;
    const args = [
      '--headless=new',
      '--remote-debugging-port=0',
      '--remote-allow-origins=*',
      `--user-data-dir=${profileDir}`,
      `--window-size=${sess.viewport.width},${sess.viewport.height}`,
      '--no-first-run',
      '--no-default-browser-check',
      // macOS: the first navigation asks the login Keychain to encrypt cookies. Without an unlocked one that wait never ends, and a person gets a password prompt for a
      // throw-away profile. Other systems ignore the switch.
      '--use-mock-keychain',
      '--disable-background-networking',
      '--disable-sync',
      '--disable-extensions',
      '--disable-default-apps',
      '--disable-popup-blocking',
      '--mute-audio',
      '--hide-scrollbars',
      '--disable-gpu-sandbox',
      'about:blank',
    ];
    const proc = spawn(found.path, args, { env: externalEnvironment(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });   // without what an AppImage puts into the environment: its LD_LIBRARY_PATH breaks the system browser
    sess.proc = proc;
    sess.browserLog = '';                                  // the end of what it printed: said with a navigation that timed out
    // Chrome's updater prints on the same stream; its lines would fill the whole 2000 characters.
    proc.stderr.on('data', chunk => {
      const lines = chunk.toString('utf8').split(/\r?\n/).filter(l => !/chrome\/updater\//.test(l));
      sess.browserLog = (sess.browserLog + lines.join('\n') + '\n').slice(-2000);
    });

    const browserWsUrl = await new Promise((resolvePromise, rejectPromise) => {
      let stderr = '', settled = false;
      const finish = (fn, value) => { if (settled) return; settled = true; clearTimeout(timer); clearInterval(poll); proc.stderr.off('data', onData); fn(value); };
      const timer = setTimeout(() => finish(rejectPromise, new Error(`${found.name} did not open its DevTools port in time.`)), 15_000);
      const onData = chunk => {
        stderr += chunk.toString('utf8');
        const m = stderr.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/[^\r\n]+)/i);
        if (m) finish(resolvePromise, m[1].trim());
      };
      /* A browser that was updated while it ran hands the start over to a new process and ends with code 0, without "DevTools listening". The file in the profile is always written. */
      const poll = setInterval(() => { const url = readDevToolsPortFile(profileDir); if (url) finish(resolvePromise, url); }, 100);
      proc.stderr.on('data', onData);
      proc.once('error', err => finish(rejectPromise, err));
      proc.once('exit', code => {
        if (code === 0) return;                          /* a hand-over, not a failure: the port file or the timeout decides */
        finish(rejectPromise, new Error(`${found.name} exited early (code ${code}).`));
      });
    });

    const cdpOrigin = new URL(browserWsUrl).origin.replace(/^ws:/i, 'http:');
    let pageWsUrl = null;
    for (let attempt = 0; attempt < 20; attempt++) {
      try {
        const res = await fetch(`${cdpOrigin}/json/list`, { signal: AbortSignal.timeout(2500) });
        if (res.ok) {
          const targets = await res.json();
          const page = Array.isArray(targets) ? targets.find(t => t.type === 'page' && t.webSocketDebuggerUrl) : null;
          if (page) { pageWsUrl = page.webSocketDebuggerUrl; break; }
        }
      } catch { /* wait for target */ }
      await sleep(120);
    }
    if (!pageWsUrl) {
      const res = await fetch(`${cdpOrigin}/json/new?about:blank`, { method: 'PUT', signal: AbortSignal.timeout(3000) });
      const created = await res.json();
      pageWsUrl = created.webSocketDebuggerUrl;
    }

    const ws = await connectWebSocket(pageWsUrl);
    const cdp = new CdpConnection(ws);
    sess.cdp = cdp;

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('DOM.enable');
    await cdp.send('Log.enable');
    const note = text => { sess.consoleErrors.push(text); if (sess.consoleErrors.length > 20) sess.consoleErrors.shift(); };
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: sess.viewport.width,
      height: sess.viewport.height,
      deviceScaleFactor: 1,
      mobile: sess.viewport.preset !== 'desktop',
    });

    // Else a page puts files into the person's own Downloads folder and nobody hears of it.
    await cdp.send('Browser.setDownloadBehavior', { behavior: 'deny' });
    cdp.on('Page.downloadWillBegin', ({ url, suggestedFilename }) => { sess.download = `${suggestedFilename} is a file to download, which this browser neither shows nor saves (${url.slice(0, 200)})`; });
    cdp.on('Page.frameNavigated', ({ frame }) => {
      if (!frame?.parentId) sess.observation = null;
    });
    cdp.on('Runtime.consoleAPICalled', params => {
      if (params.type === 'error') {
        const text = (params.args ?? []).map(a => a.value ?? a.description ?? '').filter(Boolean).join(' ').slice(0, 220);
        if (text) note(text);
      }
    });
    cdp.on('Log.entryAdded', ({ entry }) => { if (entry?.source === 'network' && entry.level === 'error' && !/favicon\.ico/.test(entry.url ?? '')) note(`${entry.text} ${entry.url ?? ''}`.slice(0, 220)); });
    cdp.on('Page.javascriptDialogOpening', ({ type, message }) => {
      const accept = type === 'alert' || type === 'beforeunload';
      note(`Page dialog (${type}), ${accept ? 'accepted' : 'answered with Cancel'} by Strata: ${String(message || 'leave the page?').slice(0, 160)}`);
      cdp.send('Page.handleJavaScriptDialog', { accept }, 4000).catch(() => {});
    });
    cdp.on('Page.windowOpen', ({ url }) => { note(`The page opened a new tab, which is not shown here. Open this address to see it: ${String(url).slice(0, 300)}`); cdp.send('Page.bringToFront', {}, 4000).catch(() => {}); });
    cdp.on('Runtime.exceptionThrown', params => {
      const desc = params.exceptionDetails?.exception?.description || params.exceptionDetails?.text || '';
      if (desc) note(String(desc).split('\n')[0].slice(0, 220));
    });
    cdp.on('Page.screencastFrame', params => {
      if (params.sessionId !== undefined) {
        cdp.send('Page.screencastFrameAck', { sessionId: params.sessionId }).catch(() => {});
      }
      if (params.data) {
        const now = Date.now();
        sess.frame = `data:image/jpeg;base64,${params.data}`;
        if (now - (sess.lastFrameEmitAt ?? 0) >= 90) {
          sess.lastFrameEmitAt = now;
          emit(sess, true);
        }
      }
    });

    // Chromium starts on about:blank. Do not publish it as a page frame.
    // The first real navigation starts the screencast after the document loads.
    sess.navigated = false;
    sess.screencastActive = false;
    sess.frame = null;
  }

  async function ensureSession(sessionId) {
    const id = String(sessionId || 'default');
    let sess = sessions.get(id);
    if (!sess) {
      while (sessions.size >= MAX_SESSIONS) {
        const evictable = [...sessions.values()]
          .filter(s => s.sessionId !== id && !isSessionActive(s.sessionId))
          .sort((a, b) => a.updatedAt - b.updatedAt);
        if (!evictable.length) break;
        await closeSession(evictable[0].sessionId, 'another chat needed the browser');
      }
      const stageToken = randomBytes(16).toString('hex');
      sess = {
        sessionId: id,
        openedAt: Date.now(),
        stageToken,
        active: true,
        status: 'browsing',
        url: 'about:blank',
        displayUrl: '',
        title: 'Live Browser',
        isLocalStage: false, stageHtml: null, viewport: { ...VIEWPORT_PRESETS.desktop },
        cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
        highlight: null, frame: null, steps: [], consoleErrors: [], updatedAt: Date.now(), lastFrameEmitAt: 0,
        cdp: null, proc: null, profileDir: null, idleTimer: null, screencastTimer: null, screencastActive: false, starting: null,
      };
      sessions.set(id, sess);
    }
    sess.active = true;
    touchIdle(sess);
    if (!sess.cdp || sess.cdp.closed) {
      if (!sess.starting) {
        sess.starting = spawnCdpSession(sess).finally(() => { sess.starting = null; });
      }
      await sess.starting;
    } else if (sess.navigated) {
      await ensureScreencast(sess);
    }
    return sess;
  }

  async function captureFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return null;
    try {
      const shot = await sess.cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 78 }, 8000);
      if (shot?.data) {
        sess.frame = `data:image/jpeg;base64,${shot.data}`;
        sess.lastFrameEmitAt = Date.now();
        return sess.frame;
      }
    } catch { /* ignore transient navigation frame miss */ }
    return sess.frame;
  }

  async function captureLlmFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return sess.frame;
    try {
      const vw = Math.max(320, sess.viewport?.width || 1280);
      const vh = Math.max(320, sess.viewport?.height || 800);
      const scale = vw > 800 ? Math.round((800 / vw) * 100) / 100 : 1;
      const shot = await sess.cdp.send('Page.captureScreenshot', {
        format: 'jpeg',
        quality: 62,
        clip: { x: 0, y: 0, width: vw, height: vh, scale },
      }, 6000);
      if (shot?.data) return `data:image/jpeg;base64,${shot.data}`;
    } catch { /* fall back to standard frame */ }
    return sess.frame;
  }

  async function evaluate(sess, expression) {
    const res = await sess.cdp.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (res?.exceptionDetails) throw new Error(res.exceptionDetails.text || 'Script evaluation error in browser.');
    return res?.result?.value;
  }

  /** Whether a character would go into a password field. The browser is asked, not the page: it also sees into closed parts and frames with a sandbox.
   *  'hidden': a frame of another site has the focus, and nobody can look into it from here. */
  async function focusedField(sess, sessionId = null, depth = 0) {
    const send = (method, params) => sess.cdp.send(method, params, 20_000, sessionId), objectGroup = 'focus';
    try {
      let { result: at } = await send('Runtime.evaluate', { expression: 'document.activeElement', objectGroup });
      while (at?.objectId) {
        const { node } = await send('DOM.describeNode', { objectId: at.objectId, pierce: true }), within = node.shadowRoots?.find(r => r.shadowRootType !== 'user-agent') ?? node.contentDocument;
        if (!within) {
          if (/^(I?FRAME|OBJECT|EMBED|FENCEDFRAME)$/.test(node.nodeName)) {
            // Chrome isolates sandboxed srcdoc iframes into their own OOPIF target (no contentDocument on the parent node).
            // Only about:srcdoc targets are inspected; cross-origin frames stay 'hidden'.
            if (depth < 4 && node.frameId) {
              const { targetInfos } = await sess.cdp.send('Target.getTargets').catch(() => ({ targetInfos: [] }));
              if (targetInfos?.some(t => t.targetId === node.frameId && t.type === 'iframe' && t.url === 'about:srcdoc')) {
                const { sessionId: childSession } = await sess.cdp.send('Target.attachToTarget', { targetId: node.frameId, flatten: true });
                try { return await focusedField(sess, childSession, depth + 1); }
                finally { await sess.cdp.send('Target.detachFromTarget', { sessionId: childSession }).catch(() => {}); }
              }
            }
            return 'hidden';
          }
          return node.nodeName === 'INPUT' && node.attributes.some((a, i, all) => i % 2 && all[i - 1] === 'type' && /^password$/i.test(a)) && 'password';
        }
        const { object } = await send('DOM.resolveNode', { backendNodeId: within.backendNodeId, objectGroup });
        at = (await send('Runtime.callFunctionOn', { objectId: object.objectId, functionDeclaration: 'function () { return this.activeElement }', objectGroup })).result;
      }
    } finally { await send('Runtime.releaseObjectGroup', { objectGroup }).catch(() => {}); }
  }

  /** What a step is about: the words on the element, or its ref. */
  const named = (target, max = 32) => target.label ? `"${target.label.slice(0, max)}"` : `@${target.ref}`;
  const withRef = target => named(target) + (target.ref ? ` · @${target.ref}` : '');
  const mouse = (sess, type, x, y) => sess.cdp.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });

  const pressKey = async (sess, key) => { for (const type of ['keyDown', 'keyUp']) await sess.cdp.send('Input.dispatchKeyEvent', { type, ...key }); };

  async function takeSnapshot(sess) {
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    if (snap) {
      sess.title = snap.title || sess.title;
      if (!sess.isLocalStage) {
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
    }
    await captureFrame(sess);
    emit(sess, true);
    return snap;
  }

  /** What an action answers: the page as it is now. */
  async function after(sess, note = '') {
    const snap = await takeSnapshot(sess);
    return { snapshot: snap, text: note + actionObservation(sess, snap, true) };
  }

  async function navigate(sess, url) {
    const go = to => sess.cdp.send('Page.navigate', { url: to }, sess.navigated ? 20_000 : FIRST_NAVIGATE_TIMEOUT_MS);
    try {
      // Right after an address that failed Chrome shows its error page and does not know the history for a moment.
      const { entries, currentIndex } = await sess.cdp.send('Page.getNavigationHistory').catch(() => ({ entries: [] })), before = entries[currentIndex]?.url ?? 'about:blank';
      // The same address with a # only jumps inside the old page and does not load what changed.
      const again = url.includes('#') && before.split('#')[0] === url.split('#')[0];
      sess.loads = (sess.loads ?? 0) + 1;   // from here on the page of before may be gone
      if (again) await go('about:blank');
      const went = await go(url);
      sess.navigated = true;
      if (went?.errorText === 'net::ERR_ABORTED') {
        for (let i = 0; i < 8 && !sess.download; i++) await sleep(50);   // the word that it is a file comes a little later
        if (!again) sess.loads--;
        throw Object.assign(new Error(`Nothing was opened: ${sess.download ?? 'the address gave an empty answer'}.${again || before === 'about:blank' ? '' : ' The page from before is still open.'}`), { kept: true });
      }
      if (went?.errorText) throw new Error(`The page could not be opened: ${went.errorText}`);
    } catch (err) {
      const said = String(sess.browserLog || '').split(/\r?\n/).map(x => x.trim()).filter(x => x && !/DevTools listening/i.test(x)).slice(-4).join(' | ').slice(-400);
      if (said && /timed out/i.test(String(err?.message))) err.message += ` The browser said: ${said}`;
      throw err;
    }
  }

  async function waitForLoad(sess, timeoutMs = 8000) {
    const start = Date.now();
    await sleep(180);
    while (Date.now() - start < timeoutMs) {
      try {
        const state = await evaluate(sess, 'document.readyState');
        if (state === 'complete' || state === 'interactive') break;
      } catch { /* navigation in flight */ }
      await sleep(140);
    }
    await sleep(220);
    if (sess.active && !sess.screencastActive) await ensureScreencast(sess);
  }

  function refGone(sess, ref) {
    sess.observation = null;
    return new Error(`Element @${String(ref).replace(/^@/, '')} is no longer on the page. Call browser_snapshot to refresh refs.`);
  }

  async function resolveTarget(sess, { ref, x, y }) {
    if (ref) {
      const info = await evaluate(sess, resolveRefExpression(ref));
      if (!info) throw refGone(sess, ref);
      return info;
    }
    if (typeof x === 'number' && typeof y === 'number') {
      return {
        ref: null,
        tag: 'point',
        type: '',
        label: `(${Math.round(x)}, ${Math.round(y)})`,
        rect: { x: Math.round(x - 14), y: Math.round(y - 14), width: 28, height: 28 },
        center: { x: Math.round(x), y: Math.round(y) },
      };
    }
    throw new Error('Provide either an element `ref` (e.g. "e2") from browser_snapshot or `x` and `y` coordinates.');
  }

  /** `label`: what the pointer is at, no words of ours: the page could not translate them. */
  async function glideCursor(sess, target, label, tone = 'inspect') {
    const cx = Math.max(4, Math.min(sess.viewport.width - 4, target.center.x));
    const cy = Math.max(4, Math.min(sess.viewport.height - 4, target.center.y));
    const dist = sess.cursor.visible ? Math.hypot(cx - sess.cursor.x, cy - sess.cursor.y) : 0;
    if (!sess.cursor.visible || dist < 56) {
      const startX = Math.max(24, Math.min(sess.viewport.width - 24, cx > sess.viewport.width * 0.5 ? cx - 140 : cx + 140));
      const startY = Math.max(24, Math.min(sess.viewport.height - 24, cy > sess.viewport.height * 0.35 ? cy - 95 : cy + 95));
      sess.cursor = { ...sess.cursor, x: startX, y: startY, visible: true, label: null, clicking: false };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 130));
    }
    sess.cursor = { ...sess.cursor, x: cx, y: cy, visible: true, label, clicking: false };
    sess.highlight = target.rect ? { ...target.rect, tone } : null;
    emit(sess, false);
    await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx, y: cy, button: 'none' }).catch(() => {});
    if (animationDelayMs > 0) await sleep(animationDelayMs);
    return { cx, cy };
  }

  function stageUrlFor(sess, title = 'Design Preview', tail = '') {
    return `http://127.0.0.1:${hostPort()}/api/visual-browser/stage/${sess.stageToken}?t=${Date.now()}${tail ? tail.replace(/^\?/, '&') : `#${encodeURIComponent(title)}`}`;
  }

  /** serveFolder gives out nothing from a dot folder: such a page is shown alone. */
  const pageUrlFor = async (sess, root, file, title, tail) => dotNames(root, file) ? stageUrlFor(sess, title, tail) : await folderUrl(root, file) + tail;

  async function scanLoadedPage(sess, snap, label = (snap?.title || sess.displayUrl).slice(0, 48)) {
    const vw = sess.viewport.width || 1280;
    const vh = sess.viewport.height || 800;
    await captureFrame(sess);
    sess.cursor = { ...sess.cursor, x: Math.round(vw * 0.16), y: Math.round(vh * 0.14), visible: true, label, clicking: false };
    emit(sess, true);
    if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 140));

    const visible = Array.isArray(snap?.elements) ? snap.elements.filter(e => e.inViewport && e.rect?.width > 8 && e.rect?.height > 8) : [];
    const places = [{ x: Math.round(vw * 0.42), y: Math.round(vh * 0.25) }];
    if (visible.length >= 2) {
      const { x, y, width, height } = visible[1].rect;
      places.push({ x: Math.round(x + Math.min(width, 160) / 2), y: Math.round(y + Math.min(height, 44) / 2) });
    }
    for (const { x, y } of places) {
      sess.cursor = { ...sess.cursor, x: Math.max(16, Math.min(vw - 16, x)), y: Math.max(16, Math.min(vh - 16, y)), visible: true, label, clicking: false };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 340));
    }
  }

  async function openStageHtml(sess, { html, title = 'HTML Preview', filePath = null, pageUrl = null, step = 'open' }) {
    stagePages.set(sess.stageToken, { html });
    sess.isLocalStage = true;
    sess.stageHtml = html;
    sess.displayUrl = filePath ? String(filePath) : `${title}.html`;
    sess.title = title;
    sess.status = 'browsing';
    sess.consoleErrors = [];
    sess.highlight = null;
    const url = pageUrl ?? stageUrlFor(sess, title);
    sess.url = url;
    addStep(sess, step, sess.displayUrl);
    emit(sess, false);
    await navigate(sess, url);
    await waitForLoad(sess, 6000);
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    await scanLoadedPage(sess, snap);
    return snap;
  }

  async function showResults(sess, { q, sources }) {
    const html = renderSearchResultsHtml(q, sources);
    stagePages.set(sess.stageToken, { html });
    sess.isLocalStage = false;
    sess.stageHtml = null;
    sess.displayUrl = `search://${q}`;
    sess.title = `${q} — Web Search`;
    sess.consoleErrors = [];
    await navigate(sess, stageUrlFor(sess, q));
    await waitForLoad(sess, 4000);
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    sess.opened = { results: { q, sources } };
    await scanLoadedPage(sess, snap, `"${q.slice(0, 28)}"`);
    return { query: q, sources, snapshot: snap, text: actionObservation(sess, snap) };
  }

  async function closeSession(sessionId, reason = null) {
    const sess = sessions.get(String(sessionId));
    if (!sess) return;
    sessions.delete(String(sessionId));
    if (reason && sess.opened) { closedPages.set(String(sessionId), { reason, opened: sess.opened }); if (closedPages.size > 50) closedPages.delete(closedPages.keys().next().value); }
    stagePages.delete(sess.stageToken);
    clearTimeout(sess.idleTimer);
    clearTimeout(sess.screencastTimer);
    sess.screencastActive = false;
    sess.active = false;
    sess.status = 'idle';
    sess.highlight = null;
    sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
    if (sess.cdp && !sess.cdp.closed) {
      try { await sess.cdp.send('Browser.close', {}, 400); } catch {}
    }
    sess.cdp?.close();
    if (sess.proc) {
      const pid = sess.proc.pid;
      try { sess.proc.kill(); } catch {}
      if (process.platform === 'win32' && Number.isInteger(pid) && pid > 0 && sess.proc.exitCode === null) {
        let alive = true;
        try { process.kill(pid, 0); } catch { alive = false; }
        if (alive) try { spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 5000 }); } catch {}
      }
    }
    if (sess.profileDir) {
      const folder = sess.profileDir;
      for (const ms of [800, 3000]) setTimeout(() => { try { rmSync(folder, { recursive: true, force: true }); } catch {} }, ms).unref();
    }
    emit(sess, false);
  }

  const api = {
    available() {
      return findBrowserImpl();
    },

    getStagePage(stageToken) {
      return stagePages.get(String(stageToken)) ?? null;
    },

    getState(sessionId) {
      const sess = sessions.get(String(sessionId));
      return sess ? publicView(sess, true) : null;
    },

    async close(sessionId) {
      if (sessionId) return closeSession(sessionId);
      for (const f of folders.values()) void f.then(x => x.close(), () => {}); folders.clear();
      await Promise.allSettled([...sessions.keys()].map(id => closeSession(id)));
    },

    async search(sessionId, { query, maxResults = 8 }, signal) {
      const q = String(query ?? '').trim();
      if (!q) throw new Error('Provide a search query.');
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      addStep(sess, 'search', `"${q.slice(0, 48)}"`);
      emit(sess, false);
      const found = await searcher.search({ query: q, maxResults }, signal);
      return showResults(sess, { q, sources: found.sources ?? [] });
    },

    async open(sessionId, { url, html, title, workspacePath = null, results = null }) {
      const sess = await ensureSession(sessionId);
      if (results) return showResults(sess, results);
      const remember = () => { sess.opened = { url, html, title, workspacePath }; };   // what is opened again after the page was closed: never a refused address
      if (typeof html === 'string' && html.trim()) {
        remember();
        const snap = await openStageHtml(sess, { html, title: title || 'HTML Design' });
        return { snapshot: snap, text: actionObservation(sess, snap) };
      }
      const check = target => validateBrowserTarget(target, {
        hostPort: hostPort(),
        forbiddenPorts: forbiddenPorts(),
        workspacePath,
      });
      let checked = check(url);
      // Through serveFolder: a file:// page could lead to any other file of this computer.
      if (checked.localFile) {
        const name = checked.displayUrl;
        if (statSync(checked.localFile).isDirectory() && !closed(checked.localFile)) {
          const index = join(checked.localFile, 'index.html');
          if (!existsSync(index)) throw new Error(`${name} is a folder without an index.html. Open one of its files by name.`);
          checked = { ...check(index), displayUrl: name, tail: checked.tail };
        }
        const file = checked.localFile;
        if (closed(file)) throw new Error(`${name} is closed to you: it is in a folder that is blocked in Settings, or it holds saved keys. Do not try to reach it another way; tell the person it is blocked.`);
        const root = realpathSync(workspacePath);
        checked.url = await folderUrl(root, file) + checked.tail;
        if (/\.html?$/i.test(file)) {
          remember();
          const pageUrl = await pageUrlFor(sess, root, file, name, checked.tail);
          const snap = await openStageHtml(sess, { html: htmlOf(file), title: title || name, filePath: name, pageUrl });
          return { snapshot: snap, text: actionObservation(sess, snap) };
        }
      }
      const was = Object.fromEntries(['isLocalStage', 'stageHtml', 'url', 'displayUrl', 'consoleErrors'].map(k => [k, sess[k]]));
      sess.isLocalStage = false;
      sess.stageHtml = null;
      sess.url = checked.url;
      sess.displayUrl = checked.displayUrl;
      sess.status = 'browsing';
      sess.consoleErrors = [];
      sess.highlight = null;
      addStep(sess, 'open', checked.displayUrl.slice(0, 60));
      emit(sess, false);
      try { await navigate(sess, checked.url); }
      catch (err) { if (err.kept) { Object.assign(sess, was); emit(sess, false); } throw err; }
      remember();
      await waitForLoad(sess, 9000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      if (snap) {
        sess.title = snap.title || sess.title;
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
      await scanLoadedPage(sess, snap);
      return { snapshot: snap, text: actionObservation(sess, snap) };
    },

    async snapshot(sessionId) {
      const sess = await ensureSession(sessionId);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: actionObservation(sess, snap), frame: sess.frame };
    },

    async hover(sessionId, { ref, x, y }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      const target = await resolveTarget(sess, { ref, x, y });
      addStep(sess, 'hover', named(target));
      await glideCursor(sess, target, withRef(target));
      return after(sess);
    },

    async click(sessionId, { ref, x, y, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref, x, y });
      if (mode === 'plan' && (target.tag === 'button' || target.type === 'submit') && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks submitting external buttons or forms.');
      }
      const prevUrl = sess.url;
      addStep(sess, 'click', named(target));
      const { cx, cy } = await glideCursor(sess, target, withRef(target));
      sess.cursor = { ...sess.cursor, clicking: true, clickSeq: (sess.cursor.clickSeq ?? 0) + 1 };
      emit(sess, false);
      await mouse(sess, 'mousePressed', cx, cy);
      await sleep(90);
      await mouse(sess, 'mouseReleased', cx, cy);
      if (animationDelayMs > 50) await sleep(Math.min(animationDelayMs, 260));
      sess.cursor = { ...sess.cursor, clicking: false, label: target.label ? `Clicked ${named(target)}` : 'Clicked' };
      await waitForLoad(sess, 4500);
      const snap = await takeSnapshot(sess);
      if (snap?.url && snap.url !== prevUrl && !sess.isLocalStage) {
        sess.highlight = null;
        await scanLoadedPage(sess, snap, null);
      }
      return { snapshot: snap, text: actionObservation(sess, snap, true) };
    },

    async type(sessionId, { ref, text, submit = false, clear = true, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      if (mode === 'plan' && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks typing into external web forms.');
      }
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref });
      if (target.type === 'password') {
        throw new Error(NO_PASSWORDS);
      }
      const desc = named(target, 28);
      addStep(sess, 'type', desc);
      const { cx, cy } = await glideCursor(sess, target, desc);
      const inField = async script => {
        const got = await evaluate(sess, script);
        if (got.gone) throw refGone(sess, target.ref);
        if (got.locked) throw new Error(`The ${target.type || target.tag} field @${target.ref} is locked on this page. Its value is still "${got.value}".`);
        return got;
      };
      if (target.tag === 'select') {
        const got = await inField(`(() => { ${fieldStart(target.ref)} const want = ${JSON.stringify(String(text ?? '').trim().toLowerCase())}, all = [...el.options];
          const hit = all.find(o => o.text.trim().toLowerCase() === want) ?? all.find(o => o.value.toLowerCase() === want);
          if (!hit) return { options: all.slice(0, 40).map(o => o.text.trim()) };
          el.value = hit.value; for (const n of ['input', 'change']) el.dispatchEvent(new Event(n, { bubbles: true })); return { done: true }; })()`);
        if (!got.done) throw new Error(`The list @${target.ref} has no option "${text}". Options: ${got.options.join(', ')}`);
        return after(sess);
      }
      let note = '';
      const kind = target.tag === 'input' ? target.type : '';
      if (!VALUE_FIELDS[kind] || kind === 'number') {   // others would open their picker, or a slider would jump
        await mouse(sess, 'mousePressed', cx, cy);
        await mouse(sess, 'mouseReleased', cx, cy);
      }
      if (VALUE_FIELDS[kind]) {
        const got = await inField(setValueExpression(target.ref, String(text ?? '').trim()));
        if (!got.done) throw new Error(`The ${kind} field @${target.ref} does not take "${text}". Its value is still "${got.value}". Write it like this: ${got.like || VALUE_FIELDS[kind]}${got.limits}.`);
        if (got.complaint) note = `The field took the value, but the page does not accept it: ${got.complaint}\n`;
      } else {
        // A field the page drew again has lost its ref. It is taken for the same one only at the same place and with the focus from the click.
        const again = `[document.activeElement].find(a => a?.contains(document.elementFromPoint(${cx}, ${cy})) && (a.isContentEditable || a.matches('textarea, input:not([type=password])')))`;
        await inField(`(() => { ${fieldStart(target.ref, again)}
          if (${Boolean(clear)} && 'value' in el) { el.value = ''; el.dispatchEvent(new Event('input', { bubbles: true })); }
          return { gone: !el.isConnected && !${again} }; })()`);
        await sess.cdp.send('Input.insertText', { text: String(text ?? '') });
      }
      if (submit) {
        await pressKey(sess, keySpec('Enter'));
        await waitForLoad(sess, 5000);
      } else {
        await sleep(160);
      }
      return after(sess, note);
    },

    async press(sessionId, { key, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      const spec = keySpec(key);
      // What writes, sends or presses a button: what type() and click() refuse is refused here too.
      if (mode === 'plan' && !sess.isLocalStage && (spec.text || /^(Backspace|Delete)$/.test(spec.key))) throw new Error('Plan (read-only) mode blocks typing into external web forms.');
      if (spec.text && spec.key !== 'Enter') {
        const field = await focusedField(sess);
        if (field === 'password') throw new Error(NO_PASSWORDS);
        if (field === 'hidden') throw new Error('Strata cannot see which field of this page has the focus. It may be a password field, so nothing was typed.');
      }
      if (/^(PageDown|PageUp|ArrowDown|ArrowUp|Home|End| )$/i.test(spec.key)) {
        sess.highlight = null;
      }
      addStep(sess, 'press', spec.key);
      await pressKey(sess, spec);
      await sleep(220);
      return after(sess);
    },

    async scroll(sessionId, { direction = 'down', amount = 520, ref = null }) {
      const sess = await ensureSession(sessionId);
      if (ref) {
        const target = await resolveTarget(sess, { ref });
        addStep(sess, 'scroll', `@${target.ref}`);
        await glideCursor(sess, target, `@${target.ref}`);
      } else {
        sess.highlight = null;
        const dy = direction === 'up' ? -Math.abs(amount) : direction === 'top' ? -999999 : direction === 'bottom' ? 999999 : Math.abs(amount);
        addStep(sess, 'scroll', dy < 0 ? '↑' : '↓');
        await evaluate(sess, `window.scrollBy({ top: ${Number(dy)}, behavior: 'instant' })`);
        await sleep(200);
      }
      return after(sess);
    },

    async setViewport(sessionId, { preset = 'desktop' }) {
      const sess = await ensureSession(sessionId);
      const { width, height, mobile } = VIEWPORT_PRESETS[preset] ?? VIEWPORT_PRESETS.desktop;
      await sess.cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile });
      sess.viewport = { width, height, preset: VIEWPORT_PRESETS[preset] ? preset : 'custom' };
      addStep(sess, 'set_viewport', `${width}×${height}`);
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: actionObservation(sess, snap) };
    },

    async inspectDesign(sessionId) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      addStep(sess, 'inspect_design', `${sess.viewport.width}×${sess.viewport.height}`);
      emit(sess, false);
      await evaluate(sess, SNAPSHOT_EXPRESSION);
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      const sweepTargets = [
        ...(audit?.issues ?? []).slice(0, 3).map(i => ({ tone: 'warn', rect: i.rect })),
        ...(audit?.regions ?? []).slice(0, 3).map(r => ({ tone: 'inspect', rect: r.rect })),
      ].slice(0, 4);

      for (const item of sweepTargets) {
        if (!item.rect) continue;
        const { x, y, width, height } = item.rect, center = { x: Math.round(x + width / 2), y: Math.round(y + Math.min(height, 140) / 2) };
        await glideCursor(sess, { rect: item.rect, center }, null, item.tone);
      }

      sess.highlight = audit?.issues?.[0]?.rect
        ? { ...audit.issues[0].rect, tone: 'warn' }
        : { x: 16, y: 16, width: sess.viewport.width - 32, height: Math.min(80, sess.viewport.height - 32), tone: 'ok' };

      await captureFrame(sess);
      const llmFrame = await captureLlmFrame(sess);
      emit(sess, true);
      return { audit, frame: sess.frame, llmFrame, text: formatDesignAuditForModel(audit, sess.consoleErrors) };
    },

    async updateHtml(sessionId, { html, title = 'Improved Design', filePath = null, workspacePath = null, mode = 'manual' }) {
      const content = String(html ?? '');
      if (!content.trim()) throw new Error('Provide the updated HTML content.');
      const sess = await ensureSession(sessionId);
      sess.status = 'updating';
      const outside = 'the path is outside the folder of this chat', root = filePath && workspacePath && mode !== 'plan' ? realpathSync(workspacePath) : null;
      let savedRelative = null, notSaved = filePath ? (mode === 'plan' ? 'Read only mode changes no files' : 'this chat has no folder') : null, pageUrl = null, opened = { html: content, title, workspacePath };
      if (root && farPath({ arguments: { path: String(filePath) } }, root)) notSaved = outside;   // looking there would sign in to the other computer
      else if (root) {
        // app.html#/about is the file app.html; a name with a # in it that is there stays whole.
        const given = String(filePath), [, name, tail] = (!existsSync(resolve(root, given)) && /^(.*?\.html?)([?#].*)$/i.exec(given)) || [given, given, ''];
        const full = resolve(root, name);
        const parent = resolve(full, '..');
        // The nearest name that is there, the file itself first: nothing is written through a link that leads out, or to nothing.
        let there = full, real = ''; const seen = path => { try { return lstatSync(path, { throwIfNoEntry: false }); } catch (e) { if (e.code === 'ENOTDIR') return undefined; throw e; } };   // a file where a folder is asked for: Linux and macOS throw
        while (!seen(there) && resolve(there, '..') !== there) there = resolve(there, '..');
        try { real = realpathSync(there); } catch { /* a link to nothing */ }
        if (closed(full)) notSaved = 'this place is closed to you (blocked in Settings, or a file with saved keys)';
        else if (full.startsWith(root + sep) && (real === root || real.startsWith(root + sep))) {
          try { mkdirSync(parent, { recursive: true }); writeFileSync(full, content, 'utf8'); savedRelative = name; notSaved = null; } catch (e) { notSaved = `it could not be written (${e.message})`; }
          if (savedRelative && /\.html?$/i.test(full)) { pageUrl = await pageUrlFor(sess, root, realpathSync(full), title, tail); opened = { url: name + tail, title, workspacePath }; }
        } else notSaved = outside;
      }
      const snap = await openStageHtml(sess, { html: content, title, filePath: savedRelative, pageUrl, step: 'update_html' });
      sess.opened = opened;
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      await captureFrame(sess);
      emit(sess, true);
      return {
        snapshot: snap,
        audit,
        savedFile: savedRelative,
        frame: sess.frame,
        text: [
          `Live HTML updated in sidebar (${title}${savedRelative ? ` -> ${savedRelative}` : ''}).${notSaved ? ` NOT saved to ${filePath}: ${notSaved}.` : ''}`,
          formatDesignAuditForModel(audit, sess.consoleErrors),
          '',
          actionObservation(sess, snap),
        ].join('\n'),
      };
    },
  };
  const openNow = api.open;
  const OPENS = new Set(['open', 'search', 'updateHtml']), LOOKS = new Set(['snapshot', 'inspectDesign', 'setViewport']);
  for (const name of [...OPENS, ...LOOKS, 'hover', 'click', 'type', 'press', 'scroll']) {
    const run = api[name];
    api[name] = (sessionId, args = {}, ...more) => {
      const id = String(sessionId || 'default');
      const go = async () => {
        if (args.signal?.aborted) throw new Error('Stopped. This step was not done.');   // the person pressed Stop while it waited here
        const gone = !sessions.has(id) && closedPages.get(id); closedPages.delete(id);
        const owner = args.owner ?? null, holder = owners.get(id), before = sessions.get(id)?.loads;
        // The chat itself may take the page, but it looks first: it does not know what a helper did there.
        if (OPENS.has(name) || (args.main && LOOKS.has(name))) owners.set(id, owner);
        else if (owner && holder && holder !== owner && sessions.has(id)) throw new Error(`This page (${sessions.get(id).displayUrl}) was opened by ${args.main ? 'a helper of this chat. Call browser_snapshot first, then act on it.' : 'another helper of this chat. Open your own page again first.'}`);
        if (!gone || OPENS.has(name)) {
          const sess = sessions.get(id); if (sess) sess.download = null;
          // A step that failed before it loaded anything leaves the page to the one who had it.
          const out = await run.call(api, sessionId, args, ...more).catch(e => { if (holder && sessions.get(id)?.loads === before) owners.set(id, holder); throw e; }), file = sessions.get(id)?.download;   // the step made the page hand out a file
          return file ? { ...out, text: `${file}.\n${out.text}` } : out;
        }
        const back = await openNow.call(api, sessionId, gone.opened);
        const words = `The page was closed because ${gone.reason}. It was opened again; typed text and sign-ins are gone.`;
        if (!LOOKS.has(name)) throw new Error(`${words} Look at the page before you act on it.\n${back.text}`);
        const out = await run.call(api, sessionId, args, ...more);
        return { ...out, text: `${words}\n${out.text}` };
      };
      const next = (queues.get(id) ?? Promise.resolve()).then(go, go);
      queues.set(id, next.catch(() => {}));
      return next;
    };
  }
  return api;
}
