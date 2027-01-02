#!/usr/bin/env node
/**
 * Screenshots of "Use model files I have" and the Downloads panel in one interface language, from the hermetic preview host (scratch profile, no engine, no
 * weights) with Control's answers (`strata scan`, `strata downloads`) simulated in the browser: what is drawn is the real screens with plausible data.
 *
 *   node scripts/files-shots.mjs <lang> <outDir>          (needs `npm run build` first)
 *
 * Env: CHROME (path to Chrome/Edge), WIDTH (default 1280), HEIGHT (default 800).
 */
import { spawn } from 'node:child_process';
import { chromium } from 'playwright-core';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const [, , language = 'en', outDir = 'files-shots'] = process.argv;
if (!existsSync(join(root, 'dist/index.html'))) { console.error('Run npm run build first.'); process.exit(1); }
const chrome = process.env.CHROME ?? ['C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome'].find(existsSync);
if (!chrome) { console.error('No Chrome or Edge found; set CHROME.'); process.exit(1); }

const home = mkdtempSync(join(tmpdir(), 'strata-files-shots-'));
const hostPort = 8830 + Math.floor(Math.random() * 40), webPort = hostPort + 100;
const scratch = { STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_WORKSPACE: home, STRATA_REAL_ENGINE: '0', STRATA_NATIVE_REPO: join(home, 'no-native-installation'),
  STRATA_SETTINGS_FILE: join(home, 'app-settings.json'), STRATA_COMPONENTS_DIR: join(home, 'components'), LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'),
  XDG_DATA_HOME: join(home, 'xdg-data'), XDG_STATE_HOME: join(home, 'xdg-state'), XDG_CONFIG_HOME: join(home, 'xdg-config'), STRATA_PORT: String(hostPort) };
const children = [];
const run = (args, extra = {}) => { const child = spawn(process.execPath, args, { cwd: root, env: { ...process.env, ...scratch, ...extra }, stdio: 'ignore' }); children.push(child); return child; };
const stop = () => { for (const child of children) { try { child.kill(); } catch {} } try { rmSync(home, { recursive: true, force: true }); } catch {} };
process.on('exit', stop);
const wait = async url => { for (let attempt = 0; ; attempt++) { try { if ((await fetch(url)).ok) return; } catch {} if (attempt > 200) { console.error(`${url} did not start.`); process.exit(1); } await new Promise(done => setTimeout(done, 150)); } };
run(['server/index.mjs']);
await wait(`http://127.0.0.1:${hostPort}/api/health`);
run(['tests/fixtures/onboarding-ui-host.mjs'], { STRATA_UI_PREVIEW: '1', STRATA_ONBOARDING_UPSTREAM: `http://127.0.0.1:${hostPort}`, STRATA_ONBOARDING_PORT: String(webPort), STRATA_ONBOARDING_START: 'ready', STRATA_ONBOARDING_SCENARIO: 'telemetry', STRATA_ONBOARDING_PREVIEW: '1' });
await wait(`http://127.0.0.1:${webPort}/`);

/* ---- what Control would answer */
const FOLDER = 'D:\\LLM\\qwen4-ud';
const GB = 1e9;
const scan = (complete) => ({ ok: true, path: FOLDER, kind: 'folder', folder: FOLDER, write_to: FOLDER, writes_nothing: true, verify: 'size', problems: [], choices: [], other: [],
  files: [], use: { family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', gguf_dir: FOLDER, files: { shard1: `${FOLDER}\\q4-first-part.gguf`, shard2: `${FOLDER}\\q4-second-part.gguf` } },
  builds: [{ family: 'qwen4-35b-a3b', model: 'UD-Q4_K_XL', title: 'Qwen4-35B-A3B UD-Q4_K_XL', state: complete ? 'complete' : 'partial', can_start: true, download_gb: complete ? 0 : 0.9,
    files: [{ role: 'shard1', name: 'q4-first-part.gguf', path: `${FOLDER}\\q4-first-part.gguf`, bytes: 24.7 * GB, verified: 'size' }, { role: 'shard2', name: 'q4-second-part.gguf', path: `${FOLDER}\\q4-second-part.gguf`, bytes: 11.5 * GB, verified: complete ? 'yes' : 'size' },
      ...(complete ? [{ role: 'mmproj', name: 'mmproj-BF16.gguf', path: `${FOLDER}\\mmproj-BF16.gguf`, bytes: 0.9 * GB, verified: 'yes' }] : [])],
    missing: complete ? [] : [{ name: 'mmproj-BF16.gguf', bytes: 0.9 * GB, role: 'mmproj', optional: true, source: 'Hugging Face unsloth/Qwen4-35B-A3B-GGUF', to: `${FOLDER}\\mmproj-BF16.gguf` }],
    optional_missing: [], prepared: [{ what: 'model view for the engine', name: 'trunk40.gguf', bytes: 24.1 * GB, to: "Strata's folder for prepared files" }] }] });
let scanComplete = false;
const items = [];
const item = (over) => ({ id: 'd1', title: 'Qwen4-35B-A3B UD-Q4_K_XL', state: 'running', percent: 62, done_bytes: 0.56 * GB, total_bytes: 0.9 * GB, speed_bps: 21e6, eta_s: 16, phase: 'downloading', current: 'mmproj-BF16.gguf', error: null,
  files: [{ name: 'mmproj-BF16.gguf', to: `${FOLDER}\\mmproj-BF16.gguf`, state: 'downloading', done_bytes: 0.56 * GB, total_bytes: 0.9 * GB }], ...over });

const browser = await chromium.launch({ executablePath: chrome, headless: true, args: ['--no-sandbox', '--disable-gpu', '--force-device-scale-factor=1'] });
const page = await browser.newPage({ viewport: { width: Number(process.env.WIDTH ?? 1280), height: Number(process.env.HEIGHT ?? 800) }, deviceScaleFactor: 1 });
await page.addInitScript(code => { try { localStorage.setItem('strata.prefs.v2', JSON.stringify({ language: code, onboardingSeen: true })); } catch {} }, language);
const json = (route, body, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
await page.route('**/api/native/files/scan', route => json(route, { path: FOLDER, scan: scan(scanComplete) }));
await page.route('**/api/native/downloads', route => route.request().method() === 'POST' ? json(route, { item: items[0] ?? item({}) }, 202) : json(route, { items, active: items.filter(i => ['running', 'queued', 'verifying'].includes(i.state)).length, worker: true }));
const problems = [];
page.on('pageerror', error => problems.push(`pageerror: ${error.message}`));
mkdirSync(resolve(outDir), { recursive: true });
const shot = async name => { const file = join(resolve(outDir), `${language}-${name}.png`); await page.screenshot({ path: file }); console.log(`${name}: ${file}`); };

await page.goto(`http://127.0.0.1:${webPort}/#/models/local-import`, { waitUntil: 'load' });
await page.reload({ waitUntil: 'load' });
await page.waitForTimeout(2500);
await shot('1-pick');
const field = page.locator('input.st-input').first();
await field.fill(FOLDER);
await field.press('Enter');
await page.waitForTimeout(1200);
await shot('2-found');
items.push(item({}));
await page.locator('.native-model-actions button:has(svg use[href*="i-download"])').first().click();
await page.waitForTimeout(2500);
await shot('3-downloading');
items[0] = item({ state: 'verifying', phase: 'verifying', percent: 99, done_bytes: 0.9 * GB, verify_percent: 41, speed_bps: 0, eta_s: null, files: [{ name: 'mmproj-BF16.gguf', to: `${FOLDER}\\mmproj-BF16.gguf`, state: 'verifying', done_bytes: 0.9 * GB, total_bytes: 0.9 * GB, verify_done: 0.37 * GB }] });
items.push(item({ id: 'd2', title: 'Ling-3.2-Air', state: 'queued', percent: 0, done_bytes: 0, total_bytes: 86.8 * GB, speed_bps: 0, eta_s: null, current: null, files: [] }));
items.push(item({ id: 'd3', title: 'Qwen4-35B-A3B Balanced', state: 'paused', percent: 28, done_bytes: 6.3 * GB, total_bytes: 22.6 * GB, speed_bps: 0, eta_s: null, current: 'Qwen4-35B-A3B-PLE-Q4.gguf', error: null }));
await page.goto(`http://127.0.0.1:${webPort}/#/chat`, { waitUntil: 'load' });
await page.waitForTimeout(2000);
await page.locator('.navitem:has(svg use[href*="i-download"])').first().click();
await page.waitForTimeout(1500);
await shot('4-downloads-panel');
await page.keyboard.press('Escape');
scanComplete = true;
items.length = 0;
items.push(item({ state: 'done', percent: 100, done_bytes: 0.9 * GB, total_bytes: 0.9 * GB, speed_bps: 0, eta_s: null }));
await page.goto(`http://127.0.0.1:${webPort}/#/models/local-import`, { waitUntil: 'load' });
await page.waitForTimeout(1500);
const again = page.locator('input.st-input').first();
await again.fill(FOLDER);
await again.press('Enter');
await page.waitForTimeout(1200);
await shot('5-ready');
await browser.close();
if (problems.length) console.log(problems.join('\n'));
stop();
process.exit(0);
