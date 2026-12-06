import { ROOMY_HOST } from './helpers/hardware.mjs';
/** Host regressions use a disposable demo home. No browser automation or model downloads. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawn } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'node:net';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');

async function freePort() {
  const socket = createServer(); await new Promise(r => socket.listen(0, '127.0.0.1', r));
  const port = socket.address().port; await new Promise(r => socket.close(r));
  return port;
}

/** A demo host pointed at one scratch shared file and one scratch Terminal settings file (first-setup link scenarios). */
async function startLinkHost({ home, appFile, terminalFile }) {
  const port = await freePort();
  // Old Strata sources live in scratch too: XDG_DATA_HOME/.../strata/app-settings.json
  // is the old shared file, STRATA_OLD_STATE_FILE the old legacy state.
  const scenarioDir = join(home, '..');
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_SETTINGS_FILE: appFile, STRATA_TERMINAL_SETTINGS_FILE: terminalFile, XDG_DATA_HOME: join(scenarioDir, 'xdg'), STRATA_OLD_STATE_FILE: join(scenarioDir, 'old-state.json'), STRATA_WORKSPACE: join(home, 'workspace'), STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_PORT: String(port), STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST }, stdio: ['ignore', 'pipe', 'pipe'] });
  let logs = ''; host.stdout.on('data', d => logs += d); host.stderr.on('data', d => logs += d);
  const base = `http://127.0.0.1:${port}`;
  const call = async (path, method = 'GET', body) => {
    const response = await fetch(base + path, { method, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
    return { status: response.status, data: await response.json() };
  };
  let ready = false;
  for (let i = 0; i < 150 && host.exitCode === null; i++) { try { if ((await call('/api/models')).status === 200) { ready = true; break; } } catch {} await new Promise(r => setTimeout(r, 100)); }
  assert.ok(ready, logs);
  const stop = async () => { if (host.exitCode === null) { host.kill('SIGTERM'); await new Promise(r => host.once('exit', r)); } };
  return { call, stop };
}

function linkScenario(terminal) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-link-host-'));
  const home = join(dir, 'home'), appFile = join(dir, 'app-settings.json'), terminalFile = join(dir, 'terminal-settings.json');
  const dataFolder = join(dir, 'terminal-data'); mkdirSync(dataFolder, { recursive: true });
  writeFileSync(join(dataFolder, 'keep.txt'), 'keep');
  const resolved = typeof terminal === 'function' ? terminal(dataFolder) : terminal;
  const terminalText = resolved === null ? null : JSON.stringify(resolved);
  if (terminalText !== null) writeFileSync(terminalFile, terminalText);
  const xdg = join(dir, 'xdg'), oldSharedFile = join(xdg, 'strata', 'app-settings.json'), oldStateFile = join(dir, 'old-state.json');
  return { dir, home, appFile, terminalFile, terminalText, dataFolder, xdg, oldSharedFile, oldStateFile };
}

test('Markdown renders every incomplete stream prefix without looping', { timeout: 15000 }, async () => {
  const bundle = await build({
    stdin: { contents: `import React from 'react'; import { renderToStaticMarkup } from 'react-dom/server'; import { Markdown } from './src/components/Markdown.tsx'; export {setTranslationLanguage as setLanguage, loadCatalog} from './src/lib/i18n.ts'; export const render = text => renderToStaticMarkup(React.createElement(Markdown, { text }));`, resolveDir: root },
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', external: ['katex', 'katex/dist/katex.min.css'],   // math loads on demand in the browser
    plugins: [{ name: 'copy-control-stub', setup(b) {
      b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'test-stub' }));
      b.onLoad({ filter: /.*/, namespace: 'test-stub' }, () => ({ contents: 'export const IconBtn = () => null; export const Btn = () => null; export const Icon = () => null;' }));
    } }],
  });
  // SSR is a parser regression, not a substitute for browser appearance checks.
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', bundle.outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
  const { render, setLanguage, loadCatalog } = mod.exports;
  for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) await loadCatalog(l);  // the non-English catalogs load on first use (src/lib/i18n.ts loadCatalog); load them before the first tr()
  for(const language of ['zh','ja','de','es','ru','pt','ko','fr','he']) { setLanguage(language); const markup=render('Ready\n\n**Settings**\n\n*Download*\n\n[Cancel](https://example.com)\n\n| Name | Value |\n| --- | --- |\n| Close | Language |'); for(const word of ['Ready','Settings','Download','Cancel','Name','Value','Close','Language'])assert(markup.includes(word),language+': user text changed: '+word); }
  setLanguage('en');
  for (const marker of ['- ', '* ', '+ ', '1. ', '2) ', '  - ', '  12. ']) assert.ok(render(marker).includes(marker));
  const text = '# Answer\n\n- First item\n- Second item\n\n1. First step\n2. Second step\n\n```js\nconsole.log("hello");\n```\n\n| Name | Value |\n| --- | --- |\n| One | Two |';
  for (let i = 0; i <= text.length; i++) assert.equal(typeof render(text.slice(0, i)), 'string');
  assert.match(render(text), /<ul>/); assert.match(render(text), /<ol>/); assert.match(render(text), /<table/);
  assert.ok(!render('<script>alert(1)</script>').includes('<script>'));
  // #3268: math is found in a paragraph and as a block; until KaTeX is loaded it shows as source, and money is plain text
  assert.match(render('Radius $r = 2$ here'), /md-math md-math--source/);
  assert.match(render('$$\nx = 1\n$$'), /md-math-block/);
  assert.ok(!render('costs $5 and $10').includes('md-math'));
  for (let i = 0; i <= 40; i++) assert.equal(typeof render('A $$x^2 + y$$ and $q$ b'.slice(0, i)), 'string');
});

test('setup, config and lifecycle preserve truthful outcomes in the demo host', { timeout: 30000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-reliability-'));
  const socket = createServer(); await new Promise(r => socket.listen(0, '127.0.0.1', r));
  const port = socket.address().port; await new Promise(r => socket.close(r));
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, STRATA_HOME:home,STRATA_MODELS_DIR:join(home,'models'), STRATA_PORT: String(port), STRATA_REAL_ENGINE: '0', STRATA_TEST_HARDWARE: ROOMY_HOST }, stdio: ['ignore', 'pipe', 'pipe'] });
  let logs = ''; host.stdout.on('data', d => logs += d); host.stderr.on('data', d => logs += d);
  const base = `http://127.0.0.1:${port}`;
  async function call(path, method = 'GET', body) {
    const response = await fetch(base + path, { method, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
    return { status: response.status, data: await response.json() };
  }
  try {
    for (let i = 0; i < 80; i++) { try { if ((await call('/api/models')).status === 200) break; } catch {} await new Promise(r => setTimeout(r, 100)); }
    assert.equal((await call('/api/setup/complete', 'POST')).status, 409);
    await call('/api/setup/step', 'POST', { step: 3, dismissed: true, choices: { variantId: 'qwen38-q4_k_m', contextLength: '8k', profile: 'performance', batch: 1024, batchAuto: false } });
    let setup = (await call('/api/setup')).data;
    assert.equal(setup.complete, false); assert.equal(setup.step, 2); assert.equal(setup.dismissed, true); assert.equal(setup.choices.contextLength, '8k'); assert.equal(setup.choices.profile, 'performance'); assert.equal(setup.choices.batch, 1024); assert.equal(setup.choices.batchAuto, false);
    const before = (await call('/api/engine')).data;
    const expert = before.expert.map(p => ({ id: p.id, value: p.id === 'perf.batch' ? 1024 : p.id === 'sample.temp' ? 0.9 : p.value }));
    expert.push({ id: 'custom.future-option', value: 77 });
    assert.equal((await call('/api/engine', 'PATCH', { beginner: before.beginner, expert, replaceExpert: true, extra: { futureAdapter: 'preserved' } })).status, 200);
    const invalid = await call('/api/engine', 'PATCH', { expert: [{ id: 'sample.temp', value: 99 }] });
    assert.equal(invalid.status, 400);
    assert.equal((await call('/api/engine')).data.expert.find(p => p.id === 'sample.temp').value, 0.9);
    await call('/api/engine', 'PATCH', { expert: before.expert.filter(p => p.id.startsWith('sample.')).map(p => ({ id: p.id, value: p.recommended })) });
    const after = (await call('/api/engine')).data;
    assert.equal(after.expert.find(p => p.id === 'sample.temp').value, 0.6);
    assert.equal(after.expert.find(p => p.id === 'perf.batch').value, 1024);
    assert.equal(after.expert.find(p => p.id === 'custom.future-option').value, 77);
    assert.equal(after.extra.futureAdapter, 'preserved');
    assert.equal((await call('/api/engine/restart', 'POST')).status, 500);
    const installing = await call('/api/models/qwen38-q4_k_m/install', 'POST');
    assert.equal(installing.data.mode, 'simulated'); assert.ok(Array.isArray(installing.data.variants));
    assert.equal(installing.data.loaded, null);
    assert.equal((await call('/api/setup/complete', 'POST')).status, 409);
    await call('/api/models/qwen38-q4_k_m/cancel', 'POST');
    assert.equal((await call('/api/models')).data.variants.find(v => v.id === 'qwen38-q4_k_m').state, 'available');
    await call('/api/models/qwen38-q4_k_m/install', 'POST');
    let installed = false;
    for (let i = 0; i < 120; i++) { const lib = (await call('/api/models')).data; if (lib.variants.find(v => v.id === 'qwen38-q4_k_m').state === 'installed') { installed = true; break; } await new Promise(r => setTimeout(r, 100)); }
    assert.ok(installed, logs);
    const loadingPromise = call('/api/models/qwen38-q4_k_m/load', 'POST');
    await new Promise(r => setTimeout(r, 100));
    // Simulated runtime placement can complete synchronously; native loads expose loading until healthy.
    assert.ok(['loading','loaded'].includes((await call('/api/models')).data.variants.find(v => v.id === 'qwen38-q4_k_m').state));
    assert.equal((await loadingPromise).data.loaded, 'qwen38-q4_k_m');
    assert.equal((await call('/api/setup/complete', 'POST')).data.complete, true);
    await call('/api/setup/step', 'POST', { step: 3, dismissed: true, choices: { contextLength: '16k' } });
    const resumed = (await call('/api/setup')).data;
    assert.equal(resumed.complete, false);
    assert.equal(resumed.step, 2);
    assert.equal(resumed.choices.contextLength, '16k'); assert.equal(resumed.choices.profile, 'performance'); assert.equal(resumed.choices.batch, 1024);
    const monitor = (await call('/api/monitor')).data;
    assert.equal(monitor.telemetry.memory, 'demo'); assert.equal(monitor.telemetry.thermals, 'demo');
    const skills = (await call('/api/skills')).data;
    await call('/api/skills/' + skills[0].id, 'PATCH', { enabled: false, onlyIn: 'root' });
    const fs = await import('node:fs/promises');
    const persisted = JSON.parse(await fs.readFile(join(home, 'data/state.json'), 'utf8'));
    assert.equal(persisted.skillPreferences[skills[0].id].enabled, false);
    assert.equal(persisted.skillPreferences[skills[0].id].onlyIn, 'root');
    const changedSkill = { name: 'Review helper', description: 'Checks the draft.', body: 'Find missing evidence. Explain each finding.', triggers: ['check draft', 'review text'] };
    assert.equal((await call('/api/skills/' + skills[0].id, 'PATCH', changedSkill)).status, 200);
    const rescannedSkill = (await call('/api/skills')).data.find(s => s.id === skills[0].id);
    assert.equal(rescannedSkill.body, changedSkill.body); assert.equal(rescannedSkill.name, changedSkill.name);
    assert.equal(rescannedSkill.enabled, false); assert.equal(rescannedSkill.onlyIn, 'root');
    assert.equal((await call('/api/skills/' + skills[0].id, 'PATCH', { body: '' })).status, 400);
    assert.equal((await call('/api/skills/not-found', 'PATCH', changedSkill)).status, 404);
    assert.equal((await call('/api/skills')).data.find(s => s.id === skills[0].id).body, changedSkill.body);
    const savedEdits = JSON.parse(await fs.readFile(join(home, 'data/state.json'), 'utf8'));
    assert.deepEqual(savedEdits.skillEdits[skills[0].id], changedSkill);
    await call('/api/models/unload', 'POST');
    assert.equal((await call('/api/models')).data.loaded, null);
    assert.equal((await call('/api/setup/complete', 'POST')).status, 409);
  } finally {
    host.kill('SIGTERM'); await new Promise(r => host.once('exit', r)); await rm(home, { recursive: true, force: true });
  }
});

test('first-setup link: startup defers the import, link-state is read-only, and separate records only', { timeout: 90000 }, async () => {
  const s = linkScenario(dataFolder => ({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' }, profiles: [{ name: 'cli-profile' }] }));
  let running;
  try {
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false, 'host startup must not create or merge app-settings.json before a choice');
    const modelsDir = realpathSync(join(s.home, 'models'));
    const link = await running.call('/api/setup/link-state');
    assert.equal(link.status, 200);
    assert.equal(link.data.hasExisting, true);
    assert.equal(link.data.hasTerminalConfig, true);
    assert.equal(link.data.dataFolder, s.dataFolder);
    assert.equal(link.data.modelsDir, modelsDir);
    assert.equal(link.data.state, 'existing');
    assert.equal(link.data.clean, true);
    assert.equal(link.data.hasStrataConfig, true);
    assert.equal((await running.call('/api/setup/link-state')).status, 200);
    assert.equal(existsSync(s.appFile), false, 'GET link-state must be read-only');
    assert.equal(readFileSync(s.terminalFile, 'utf8'), s.terminalText);
    const bogus = await running.call('/api/setup/link-choice', 'POST', { mode: 'bogus' });
    assert.equal(bogus.status, 400);
    assert.equal(existsSync(s.appFile), false);
    const chosen = await running.call('/api/setup/link-choice', 'POST', { mode: 'separate' });
    assert.equal(chosen.status, 200);
    assert.ok('step' in chosen.data && chosen.data.app?.modelsDir === modelsDir, JSON.stringify(chosen.data));
    const app = JSON.parse(readFileSync(s.appFile, 'utf8'));
    assert.equal(app.install_sync.link_mode, 'separate');
    assert.equal(app.install_sync.imported_at, undefined);
    assert.equal(app.serving, undefined);
    assert.equal(app.data_dir, undefined);
    assert.equal(app.profiles, undefined);
    assert.equal(readFileSync(s.terminalFile, 'utf8'), s.terminalText);
    assert.equal(readFileSync(join(s.dataFolder, 'keep.txt'), 'utf8'), 'keep');
    assert.equal(readdirSync(s.dir).filter(name => name.startsWith('app-settings.json.backup')).length, 0);
    await running.stop(); running = null;
    // A restart must never auto-import once separate is recorded.
    running = await startLinkHost(s);
    const afterRestart = JSON.parse(readFileSync(s.appFile, 'utf8'));
    assert.equal(afterRestart.install_sync.link_mode, 'separate');
    assert.equal(afterRestart.install_sync.imported_at, undefined);
    assert.equal(afterRestart.serving, undefined);
    assert.equal((await running.call('/api/setup/link-state')).data.state, 'separate');
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: import copies settings into our file only, old files unchanged', { timeout: 60000 }, async () => {
  const s = linkScenario(dataFolder => ({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' }, profiles: [{ name: 'cli-profile' }] }));
  let running;
  try {
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false, 'host startup must defer the import until the choice');
    const chosen = await running.call('/api/setup/link-choice', 'POST', { mode: 'import' });
    assert.equal(chosen.status, 200);
    assert.ok('step' in chosen.data && 'app' in chosen.data, JSON.stringify(chosen.data));
    const app = JSON.parse(readFileSync(s.appFile, 'utf8'));
    assert.equal(app.install_sync.link_mode, 'imported');
    assert.equal(typeof app.install_sync.imported_at, 'number');
    assert.equal(app.serving.api_key, 'sk-cli');
    assert.equal(app.serving.port, 8080);
    assert.deepEqual(app.profiles, [{ name: 'cli-profile' }]);
    assert.equal(app.data_dir, s.dataFolder);
    assert.equal(readFileSync(s.terminalFile, 'utf8'), s.terminalText);
    assert.equal(readFileSync(join(s.dataFolder, 'keep.txt'), 'utf8'), 'keep');
    const link = await running.call('/api/setup/link-state');
    assert.equal(link.data.state, 'imported');
    assert.equal(link.data.clean, false);
    assert.equal(link.data.hasExisting, true);
    assert.equal(link.data.dataFolder, s.dataFolder);
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: import arbitration uses the old legacy state, old files unchanged', { timeout: 60000 }, async () => {
  const s = linkScenario(dataFolder => ({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' } }));
  // The OLD legacy state (its own file, never our STRATA_HOME state): with a
  // newer mtime than the Terminal section, its allow-listed serving wins.
  const oldStateText = JSON.stringify({ serving: { apiKey: 'sk-legacy' }, setup: { complete: true, step: 4 } });
  writeFileSync(s.oldStateFile, oldStateText);
  utimesSync(s.oldStateFile, 1800000000, 1800000000);
  const oldSharedText = JSON.stringify({ serving: { port: 9999, updated_at: 1600000000, writer: 'gui' } });
  mkdirSync(join(s.xdg, 'strata'), { recursive: true });
  writeFileSync(s.oldSharedFile, oldSharedText);
  let running;
  try {
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false, 'host startup must defer the import until the choice');
    const before = await running.call('/api/setup/link-state');
    assert.equal(before.data.state, 'existing');
    assert.equal(before.data.clean, true);
    assert.equal(before.data.hasStrataConfig, true);
    assert.equal(readFileSync(s.oldStateFile, 'utf8'), oldStateText, 'boot+GET must not touch the old legacy state');
    assert.equal(readFileSync(s.oldSharedFile, 'utf8'), oldSharedText, 'boot+GET must not touch the old shared file');
    assert.equal((await running.call('/api/setup/link-choice', 'POST', { mode: 'import' })).status, 200);
    const app = JSON.parse(readFileSync(s.appFile, 'utf8'));
    assert.equal(app.serving.api_key, 'sk-legacy');
    assert.equal(app.install_sync.link_mode, 'imported');
    assert.equal(readFileSync(s.oldStateFile, 'utf8'), oldStateText, 'import must not modify the old legacy state');
    assert.equal(readFileSync(s.oldSharedFile, 'utf8'), oldSharedText, 'import must not modify the old shared file');
    assert.equal(readFileSync(s.terminalFile, 'utf8'), s.terminalText, 'import must not modify the Terminal file');
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: a profiles-only Terminal counts as existing and is not imported at startup', { timeout: 60000 }, async () => {
  const s = linkScenario({ profiles: [{ name: 'only-profile' }] });
  let running;
  try {
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false, 'host startup must defer when the Terminal only has profiles');
    const link = await running.call('/api/setup/link-state');
    assert.equal(link.status, 200);
    assert.equal(link.data.state, 'none');
    assert.equal(link.data.clean, true);
    assert.equal(link.data.hasExisting, true);
    assert.equal(link.data.hasTerminalConfig, true);
    assert.equal(link.data.dataFolder, undefined);
    assert.ok(link.data.modelsDir, JSON.stringify(link.data));
    assert.equal(existsSync(s.appFile), false, 'GET link-state must be read-only');
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: a brand-new install creates no shared file at startup and reads none over HTTP', { timeout: 60000 }, async () => {
  const s = linkScenario(null);
  let running;
  try {
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false, 'startup must create no app-settings.json when nothing exists');
    const link = await running.call('/api/setup/link-state');
    assert.equal(link.status, 200);
    assert.deepEqual(
      { state: link.data.state, clean: link.data.clean, hasExisting: link.data.hasExisting, hasTerminalConfig: link.data.hasTerminalConfig, dataFolder: link.data.dataFolder },
      { state: 'none', clean: true, hasExisting: false, hasTerminalConfig: false, dataFolder: undefined },
    );
    assert.equal(link.data.hasStrataConfig, false, JSON.stringify(link.data));
    assert.deepEqual(
      { state: link.data.state }, { state: 'none' },
    );
    assert.ok(link.data.modelsDir, JSON.stringify(link.data));
    assert.equal(existsSync(s.appFile), false, 'GET link-state must be read-only');
    assert.equal(existsSync(s.terminalFile), false);
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: a failed import returns an error and does not record imported', { timeout: 60000, skip: process.platform === 'win32' && 'POSIX directory permissions: skipped on Windows' }, async () => {
  const s = linkScenario(dataFolder => ({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' } }));
  mkdirSync(join(s.home, 'models'), { recursive: true });
  mkdirSync(join(s.home, 'data'), { recursive: true });
  let running;
  try {
    chmodSync(s.dir, 0o500);
    running = await startLinkHost(s);
    assert.equal(existsSync(s.appFile), false);
    const failed = await running.call('/api/setup/link-choice', 'POST', { mode: 'import' });
    assert.ok(failed.status >= 400, JSON.stringify(failed));
    assert.equal(existsSync(s.appFile), false, 'a failed import must not record imported');
    assert.notEqual((await running.call('/api/setup/link-state')).data.state, 'imported');
    assert.equal(readFileSync(s.terminalFile, 'utf8'), s.terminalText);
  } finally {
    if (running) await running.stop();
    chmodSync(s.dir, 0o700);
    rmSync(s.dir, { recursive: true, force: true });
  }
});

test('first-setup link: import after a recorded separate is refused and keeps the old choice', { timeout: 60000 }, async () => {
  const s = linkScenario(dataFolder => ({ data_dir: dataFolder, data_dir_at: 1700000000, serving: { api_key: 'sk-cli', port: 8080, updated_at: 1700000000, writer: 'cli' } }));
  writeFileSync(s.appFile, JSON.stringify({ schema_version: 1, install_sync: { link_mode: 'separate', link_source: 'gui', link_recorded_at: 9999999999, updated_at: 9999999999, writer: 'gui' } }));
  let running;
  try {
    running = await startLinkHost(s);
    const before = readFileSync(s.appFile, 'utf8');
    const failed = await running.call('/api/setup/link-choice', 'POST', { mode: 'import' });
    assert.ok(failed.status >= 400, JSON.stringify(failed));
    assert.equal(readFileSync(s.appFile, 'utf8'), before, 'a refused import must not rewrite our file');
    const app = JSON.parse(readFileSync(s.appFile, 'utf8'));
    assert.equal(app.install_sync.link_mode, 'separate');
    assert.equal((await running.call('/api/setup/link-state')).data.state, 'separate');
  } finally {
    if (running) await running.stop();
    rmSync(s.dir, { recursive: true, force: true });
  }
});
