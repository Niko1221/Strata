/**
 * Finds a browser already installed on this computer (Chrome, then Edge, then Chromium) for the assistant's browser tool, so nothing
 * big has to be downloaded. Returns the program's path and the name the screen shows.
 */
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';

/** @returns {Array<{name: string, path: string}>} candidate programs for a platform, best first */
export function browserCandidates(platform = process.platform, env = process.env) {
  const own = env.STRATA_BROWSER_PATH ? [{ name: 'STRATA_BROWSER_PATH', path: env.STRATA_BROWSER_PATH }] : [];   // an explicit ask wins (CI, tests)
  if (platform === 'win32') {
    const roots = [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.LOCALAPPDATA].filter(Boolean);
    const at = rel => roots.map(r => join(r, rel));
    return [
      ...own,
      ...at('Google\\Chrome\\Application\\chrome.exe').map(path => ({ name: 'Google Chrome', path })),
      ...at('Microsoft\\Edge\\Application\\msedge.exe').map(path => ({ name: 'Microsoft Edge', path })),
      ...at('Chromium\\Application\\chrome.exe').map(path => ({ name: 'Chromium', path })),
    ];
  }
  if (platform === 'darwin') {
    return [
      ...own,
      // Chrome for Testing first where it exists: the automation build is meant for exactly this driver use.
      { name: 'Google Chrome for Testing', path: '/Applications/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing' },
      { name: 'Google Chrome', path: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' },
      { name: 'Microsoft Edge', path: '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge' },
      { name: 'Chromium', path: '/Applications/Chromium.app/Contents/MacOS/Chromium' },
    ];
  }
  return [
    ...own,
    ...['/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/opt/google/chrome/chrome'].map(path => ({ name: 'Google Chrome', path })),
    ...['/usr/bin/microsoft-edge', '/usr/bin/microsoft-edge-stable', '/opt/microsoft/msedge/msedge'].map(path => ({ name: 'Microsoft Edge', path })),
    ...['/usr/bin/chromium', '/usr/bin/chromium-browser', '/snap/bin/chromium'].map(path => ({ name: 'Chromium', path })),
  ];
}

const BROWSER_CACHE_TTL_MS = 60_000;
const browserCache = new Map();

export function clearBrowserCache() {
  browserCache.clear();
}

/** @returns {{found: boolean, name: string|null, path: string|null}} */
export function findBrowser({ platform = process.platform, env = process.env, exists = existsSync, whichImpl = spawnSync, cache = exists === existsSync, now = Date.now } = {}) {
  const cacheKey = cache
    ? `${platform}|${env?.STRATA_BROWSER_PATH ?? ''}|${env?.PROGRAMFILES ?? ''}|${env?.['PROGRAMFILES(X86)'] ?? ''}|${env?.LOCALAPPDATA ?? ''}|${env?.PATH ?? ''}`
    : null;
  if (cacheKey) {
    const cached = browserCache.get(cacheKey);
    if (cached && now() - cached.at < BROWSER_CACHE_TTL_MS) return { ...cached.value };
  }
  const hit = browserCandidates(platform, env).find(c => exists(c.path));
  let result = hit ? { found: true, name: hit.name, path: hit.path } : null;
  if (!result && platform === 'linux') {
    for (const [name, bin] of [['Google Chrome', 'google-chrome'], ['Microsoft Edge', 'microsoft-edge'], ['Chromium', 'chromium']]) {
      const r = whichImpl('which', [bin], { encoding: 'utf8' });
      if (r.status === 0 && r.stdout.trim()) {
        result = { found: true, name, path: r.stdout.trim() };
        break;
      }
    }
  }
  result ??= { found: false, name: null, path: null };
  if (cacheKey) {
    browserCache.set(cacheKey, { at: now(), value: result });
    if (browserCache.size > 8) browserCache.delete(browserCache.keys().next().value);
  }
  return { ...result };
}

/**
 * The browser tool server (Playwright's MCP, MIT/Apache) inside the agent component. The installer ships it next to the Harness; a source
 * checkout of the Harness keeps it under node_modules/.pnpm. Returns the file to run with Node, or null.
 */
export function findPlaywrightMcp(harnessDir, { exists = existsSync, list = readdirSync } = {}) {
  if (!harnessDir) return null;
  const direct = join(harnessDir, 'node_modules', '@playwright', 'mcp', 'cli.js');
  if (exists(direct)) return direct;
  try {
    const store = join(harnessDir, 'node_modules', '.pnpm');
    const hit = list(store).filter(n => /^@playwright\+mcp@/.test(n)).sort().at(-1);
    const nested = hit ? join(store, hit, 'node_modules', '@playwright', 'mcp', 'cli.js') : null;
    return nested && exists(nested) ? nested : null;
  } catch { return null; }
}
