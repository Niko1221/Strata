import { chromium } from 'playwright-core';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ROOMY_HOST } from '../../host/tests/helpers/hardware.mjs';

const chrome = process.env.CHROME || `${process.env.HOME}/Library/Caches/ms-playwright/chromium-1255/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing`;
const base = process.env.BASE || 'http://127.0.0.1:5288';
const out = new URL('../docs/shots/', import.meta.url).pathname;
const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const HOST_DIR = resolve(ROOT, '..', 'host');
const DIST = join(ROOT, 'dist');

async function freePort() {
  const socket = createServer(); await new Promise((r) => socket.listen(0, '127.0.0.1', r));
  const port = socket.address().port; await new Promise((r) => socket.close(r));
  return port;
}

/**
 * First-run import choice, against a scratch host only: temp STRATA_HOME, temp
 * Terminal settings carrying a data_dir, temp OLD shared settings under a
 * scratch XDG_DATA_HOME, temp OUR app file, free port, serving the thestats
 * build. Importing must copy into OUR file only: hashed old files (Terminal +
 * old shared) must be byte-identical after boot, GETs, and the import. The
 * scratch host is killed and removed after; real config is never touched.
 */
async function setupLinkPhase(browser) {
  const dir = mkdtempSync(join(tmpdir(), 'thestats-smoke-setup-link-'));
  const home = join(dir, 'home');
  const appFile = join(dir, 'app-settings.json');
  const terminalFile = join(dir, 'terminal-settings.json');
  const xdg = join(dir, 'xdg');
  const oldSharedFile = join(xdg, 'strata', 'app-settings.json');
  const oldStateFile = join(dir, 'old-state.json');
  const dataFolder = join(dir, 'terminal-data');
  mkdirSync(dataFolder, { recursive: true });
  writeFileSync(join(dataFolder, 'keep.txt'), 'keep');
  writeFileSync(terminalFile, JSON.stringify({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-smoke', port: 8080, updated_at: 1700000000, writer: 'cli' } }));
  mkdirSync(join(xdg, 'strata'), { recursive: true });
  writeFileSync(oldSharedFile, JSON.stringify({ serving: { port: 9999, updated_at: 1600000000, writer: 'gui' } }));
  const hash = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
  const oldHashes = { terminal: hash(terminalFile), oldShared: hash(oldSharedFile) };
  const assertOldUnchanged = (when) => {
    if (hash(terminalFile) !== oldHashes.terminal) throw new Error(`old Terminal settings changed ${when}`);
    if (hash(oldSharedFile) !== oldHashes.oldShared) throw new Error(`old shared settings changed ${when}`);
  };
  const port = await freePort();
  const scratchBase = `http://127.0.0.1:${port}`;
  const host = spawn(process.execPath, ['server/index.mjs', '--dist', DIST], {
    cwd: HOST_DIR,
    env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_SETTINGS_FILE: appFile, STRATA_TERMINAL_SETTINGS_FILE: terminalFile, STRATA_OLD_STATE_FILE: oldStateFile, XDG_DATA_HOME: xdg, STRATA_WORKSPACE: join(home, 'workspace'), STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_PORT: String(port), STRATA_DIST: DIST, STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let logs = '';
  host.stdout.on('data', (d) => { logs += d; });
  host.stderr.on('data', (d) => { logs += d; });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  page.on('pageerror', (error) => errors.push(String(error)));
  try {
    let link = null;
    for (let i = 0; i < 150 && host.exitCode === null; i++) {
      try {
        const response = await fetch(`${scratchBase}/api/setup/link-state`);
        if (response.status === 200) { link = await response.json(); break; }
      } catch { /* not up yet */ }
      await new Promise((r) => setTimeout(r, 100));
    }
    if (!link) throw new Error(`scratch host did not answer link-state\n${logs}`);
    assertOldUnchanged('at startup');
    console.log('setup-link-scratch-state', JSON.stringify({ state: link.state, hasExisting: link.hasExisting, hasTerminalConfig: link.hasTerminalConfig, hasStrataConfig: link.hasStrataConfig, dataFolder: link.dataFolder }));
    if (link.hasStrataConfig !== true || link.state === 'imported' || link.state === 'linked' || link.state === 'separate') {
      throw new Error(`scratch link-state is not choosable for import: ${JSON.stringify(link)}`);
    }
    await page.goto(scratchBase, { waitUntil: 'networkidle' });
    const importButton = page.getByRole('button', { name: 'Import from Strata' });
    await importButton.waitFor({ state: 'visible', timeout: 8000 });
    await page.waitForTimeout(250);
    const focused = await page.evaluate(() => document.activeElement?.textContent?.trim() ?? '');
    if (!focused.includes('Start fresh')) throw new Error(`setup-link fresh button is not focused (focused: ${JSON.stringify(focused)})`);
    if (!await page.getByText(dataFolder, { exact: false }).count()) throw new Error(`detected data folder ${dataFolder} is not shown in the dialog`);
    await page.screenshot({ path: `${out}00-setup-link.png`, fullPage: true });
    await importButton.click();
    await importButton.waitFor({ state: 'hidden', timeout: 8000 });
    const after = await (await fetch(`${scratchBase}/api/setup/link-state`)).json();
    if (after.state !== 'imported') throw new Error(`choosing import did not record imported on the scratch host: ${JSON.stringify(after)}`);
    assertOldUnchanged('after import');
    const ours = JSON.parse(readFileSync(appFile, 'utf8'));
    if (ours.install_sync?.link_mode !== 'imported' || ours.serving?.port !== 8080 || ours.data_dir !== dataFolder) {
      throw new Error(`import did not copy terminal serving/data_dir into our file: ${JSON.stringify({ sync: ours.install_sync, serving: ours.serving, data_dir: ours.data_dir })}`);
    }
    console.log('setup-link', JSON.stringify({ focused, state: after.state, oldFilesUnchanged: true, consoleErrors: errors }));
    if (errors.length) throw new Error(`setup-link console errors: ${JSON.stringify(errors)}`);
  } finally {
    await page.close().catch(() => {});
    if (host.exitCode === null) { host.kill('SIGTERM'); await new Promise((r) => host.once('exit', r)); }
    rmSync(dir, { recursive: true, force: true });
  }
}

const browser = await chromium.launch({ executablePath: chrome, headless: true });
await setupLinkPhase(browser);
const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 2 });
const errors = [];
const failed = [];
page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
page.on('pageerror', (error) => errors.push(String(error)));
page.on('response', (response) => { if (response.status() >= 400) failed.push(`${response.status()} ${response.url()}`); });

const layout = async (label) => {
  const metrics = await page.evaluate(() => {
    const content = document.querySelector('.content');
    const shell = document.querySelector('.app-shell');
    const bad = [...document.querySelectorAll('*')].filter((node) => {
      if (node.closest('.sidebar') || node.closest('.tablewrap')) return false;
      const rect = node.getBoundingClientRect();
      return rect.width > 0 && (rect.right > window.innerWidth + 1 || rect.left < -1);
    }).slice(0, 6).map((node) => `${node.tagName}.${String(node.className).split(' ')[0]}`);
    const tablewrap = document.querySelector('.tablewrap');
    return {
      viewport: window.innerWidth,
      docWidth: document.documentElement.scrollWidth,
      contentWidth: content?.scrollWidth ?? 0,
      contentClient: content?.clientWidth ?? 0,
      shellHeight: shell?.clientHeight ?? 0,
      bodyOverflow: getComputedStyle(document.body).overflow,
      tableScroll: tablewrap ? `${tablewrap.scrollWidth}/${tablewrap.clientWidth}` : null,
      bad,
    };
  });
  console.log(label, JSON.stringify(metrics));
};

await page.goto(base, { waitUntil: 'networkidle' });
await page.waitForTimeout(500);
await layout('desktop-initial');
await page.screenshot({ path: `${out}01-stats.png`, fullPage: true });

// The dev host may legitimately show the first-setup choice (existing Terminal
// config, no choice recorded). Smoke must never record a choice against real
// config, so dismiss that dialog by deferral only: Escape records nothing and
// the next launch asks again. Then the consent prompt below is expected.
for (let i = 0; i < 30; i++) {
  if (await page.locator('.setup-link__fresh').isVisible().catch(() => false)) break;
  await page.waitForTimeout(100);
}
if (await page.locator('.setup-link__fresh').isVisible().catch(() => false)) {
  console.log('setup-link-dev-host', 'deferred without recording (Escape)');
  await page.keyboard.press('Escape');
  await page.locator('.setup-link__fresh').waitFor({ state: 'hidden', timeout: 4000 });
}

// The consent prompt is the point: it must appear on its own, once.
await page.waitForSelector('.modal__surface', { timeout: 4000 });
await page.screenshot({ path: `${out}02-permission.png`, fullPage: true });
const modalTitle = await page.locator('.modal__head h2').innerText();
console.log('permission-modal', JSON.stringify(modalTitle));

await page.getByRole('button', { name: 'Not now' }).click();
await page.waitForTimeout(300);
await layout('desktop-after-modal');
await page.screenshot({ path: `${out}03-stats-clean.png`, fullPage: true });

const stats = await page.evaluate(() => ({
  kpis: document.querySelectorAll('.kpi').length,
  cards: document.querySelectorAll('.card').length,
  nav: [...document.querySelectorAll('.navitem')].map((node) => node.textContent?.trim()),
  decode: document.querySelector('.kpi__value')?.textContent,
  pressure: document.querySelector('.sidebar__pressure')?.textContent,
}));
console.log('stats', JSON.stringify(stats));

await page.locator('.navitem').filter({ hasText: 'Chat' }).click();
await page.waitForTimeout(300);
await layout('chat');
await page.screenshot({ path: `${out}04-chat.png`, fullPage: true });
await page.locator('.composer textarea').fill('Explain the expert arena');
await page.getByRole('button', { name: 'Send' }).click();
await page.waitForTimeout(900);
await page.screenshot({ path: `${out}05-chat-reply.png`, fullPage: true });
console.log('chat-messages', await page.locator('.message').count());

await page.locator('.navitem').filter({ hasText: 'Models' }).click();
await page.waitForTimeout(300);
const modelTitles = await page.locator('.model-card__title h2').allInnerTexts();
console.log('model-titles', JSON.stringify(modelTitles));
if (modelTitles.some((title) => title.trim().startsWith('strata-'))) throw new Error(`model name still carries the strata- config-stem prefix: ${JSON.stringify(modelTitles)}`);
await layout('models');
await page.screenshot({ path: `${out}06-models.png`, fullPage: true });

await page.locator('.navitem').filter({ hasText: 'Settings' }).click();
await page.waitForTimeout(300);
await layout('settings');
await page.screenshot({ path: `${out}07-settings.png`, fullPage: true });

// Machine modes: Sport+ must open its warning modal with a disabled
// countdown confirm and Cancel focused; cancelling leaves Normal selected.
await page.getByRole('button', { name: 'Sport+' }).click();
await page.waitForTimeout(300);
const sportConfirm = page.getByRole('button', { name: /Wait \ds/ });
if (!await sportConfirm.isVisible().catch(() => false)) throw new Error('Sport+ modal confirm with countdown is not visible');
if (!await sportConfirm.isDisabled()) throw new Error('Sport+ confirm is enabled during the countdown');
const sportFocused = await page.evaluate(() => document.activeElement?.textContent?.trim() ?? '');
if (!sportFocused.includes('Cancel')) throw new Error(`Sport+ Cancel is not focused (focused: ${JSON.stringify(sportFocused)})`);
await page.screenshot({ path: `${out}12-task5r-sport-modal.png`, fullPage: true });
console.log('sport-modal', JSON.stringify({ focused: sportFocused, confirmDisabled: true }));
await page.getByRole('button', { name: 'Cancel' }).click();
await page.waitForTimeout(300);
const normalPressed = await page.evaluate(() => [...document.querySelectorAll('button')].find((b) => b.textContent?.trim() === 'Normal mode')?.getAttribute('aria-pressed'));
console.log('sport-cancel-mode', JSON.stringify({ normalPressed }));
if (normalPressed !== 'true') throw new Error(`cancelling Sport+ changed the mode (Normal pressed=${normalPressed})`);

await page.setViewportSize({ width: 390, height: 844 });
await page.locator('.topbar__menu').click();
await page.waitForTimeout(300);
await page.locator('.navitem').filter({ hasText: 'Stats' }).click();
await page.waitForTimeout(400);
await layout('mobile-stats');
await page.screenshot({ path: `${out}08-mobile-stats.png`, fullPage: true });
await page.locator('.topbar__menu').click();
await page.waitForTimeout(300);
await layout('mobile-nav');
await page.screenshot({ path: `${out}09-mobile-nav.png`, fullPage: true });

console.log('console-errors', JSON.stringify(errors));
console.log('failed-responses', JSON.stringify([...new Set(failed)]));
await browser.close();
if (errors.length) process.exitCode = 2;
