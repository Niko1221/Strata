#!/usr/bin/env node
/**
 * Stage the DeepSeek Harness (pinned, MIT) as the installer's `harness/` folder: a pruned PRODUCTION install, built at
 * build time, so nothing is fetched or compiled on the person's PC.
 *
 *   node app/desktop/scripts/stage-harness.mjs --src <built Harness checkout> [--out app/desktop/src-tauri/resources/harness] [--legacy-harness] [--allow-other-commit]
 *   node app/desktop/scripts/stage-strata-harness.mjs --smoke <staged folder> [--legacy-harness]
 *
 * The checkout must be at the commit in app/desktop/harness-pin.json (the same on every operating system); the patch set is checked against the pin too.
 *
 * <built Harness checkout> is a clone of the pinned commit after `pnpm install --frozen-lockfile` and `pnpm run build:artifacts`
 * (see phaseA-tests/notes-split-s4a.md, step 1). The script never touches it: it runs `pnpm deploy --legacy --prod` into
 * the output folder, removes what a running Harness does not read (sources, tests, maps, docs, other operating systems'
 * prebuilt binaries, the LibreOffice document converter and the speech engine, which the app does not use), keeps the
 * MIT licence and third-party notices, writes BUNDLE.json, and finally boots the staged copy once as proof.
 *
 * The host finds the result at `<install>/harness` (server/agent/harness-runtime.mjs), or in the component folder.
 */
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, lstatSync, mkdtempSync, renameSync, mkdirSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { createHash } from 'node:crypto';
import { flattenPnpm } from './flatten-pnpm.mjs';
import { lostPackages, missingHarnessImports, pruneStaged, stagedPackages } from './harness-prune.mjs';
import { UNUSED_PACKAGES } from './harness-unused-packages.mjs';
import { patchStagedHarnessStart } from './harness-start.mjs';
import { patchStagedHarnessBudget } from './harness-budget.mjs';
import { patchStagedHarnessSearch } from './harness-search-partial.mjs';
import { patchStagedHarnessUsage } from './harness-usage.mjs';
import { patchStagedHarnessMcpSession } from './harness-mcp-session.mjs';
import { patchStagedHarnessShell } from './harness-shell-command.mjs';
import { patchStagedHarnessSessionLink } from './harness-session-link.mjs';
import { patchStagedHarnessLineEnds } from './harness-line-ends.mjs';
import { patchStagedHarnessWebFetch } from './harness-web-fetch.mjs';
import { patchStagedHarnessWebPage } from './harness-web-page.mjs';
import { patchStagedHarnessProtocols } from './harness-model-protocols.mjs';
import { stageStrata, smokeStage } from './stage-strata-harness.mjs';

const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const src = resolve(opt('src', process.env.STRATA_HARNESS_SRC ?? ''));
const destination = resolve(opt('out', join(import.meta.dirname, '..', 'src-tauri', 'resources', 'harness')));
if (!opt('src', process.env.STRATA_HARNESS_SRC) || !existsSync(join(src, 'apps', 'cli', 'lib', 'bin.js'))) {
  console.error('Give --src <a built Harness checkout> (apps/cli/lib/bin.js must exist).');
  process.exit(2);
}
const platform = process.platform;

// --- the pin ---------------------------------------------------------------------------------------------------------------
// Every installer (Windows, Linux AppImage, macOS DMG) ships the same Harness: the commit and the patch set in harness-pin.json.
// 0.2.23 and 0.2.24 did not: the Windows installer carried a 2026-10-16 staging with commit null and one of three patches (#5964 and #6014,
// both filed by Windows users, were fixed in the repo but never reached the Windows installer). The commit is decided here, before anything is
// built: the checkout's own HEAD, which must agree with STRATA_HARNESS_COMMIT when that is set, and which must be the pinned commit unless
// --allow-other-commit is given (a try-out of a newer Harness; its BUNDLE.json then fails tools/packaging/check_harness_bundle.py on purpose).
const pin = JSON.parse(readFileSync(join(import.meta.dirname, '..', 'harness-pin.json'), 'utf8'));
const legacy = args.includes('--legacy-harness');
let commit = null;
{
  const r = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: src, encoding: 'utf8' });
  const head = r.status === 0 ? r.stdout.trim() : null;
  const given = process.env.STRATA_HARNESS_COMMIT || null;
  if (head && given && head !== given) { console.error(`STRATA_HARNESS_COMMIT ${given} is not the checkout's HEAD ${head}.`); process.exit(3); }
  commit = head ?? given;
  if (head) {
    const dirty = spawnSync('git', ['status', '--porcelain', '--untracked-files=no'], { cwd: src, encoding: 'utf8' });
    if (!legacy && (dirty.status !== 0 || dirty.stdout.trim())) {
      console.error('Cannot verify a clean pinned Harness checkout. Build from the unmodified upstream revision.');
      process.exit(3);
    }
  }
  if (!/^[0-9a-f]{40}$/.test(commit ?? '')) { console.error('The Harness commit is unknown: give a git checkout or STRATA_HARNESS_COMMIT with a full commit ID.'); process.exit(3); }
  if (commit !== pin.commit && !args.includes('--allow-other-commit')) {
    console.error(`Harness ${commit} is not the pinned ${pin.commit} (app/desktop/harness-pin.json). Check out the pinned commit, or pass --allow-other-commit --legacy-harness for a try-out.`);
    process.exit(3);
  }
  if (!legacy && (commit !== pin.commit || !pin.strata?.outputs)) {
    console.error('The Strata layer requires the pinned commit and output hashes. Use --legacy-harness only for an upstream-only build.');
    process.exit(3);
  }
}
const run =(cmd, argv, cwd, extra = {}) => {
  const r = spawnSync(cmd, argv, { cwd, stdio: 'inherit', shell: false, ...extra });
  if (r.status !== 0) { console.error(`${cmd} ${argv.join(' ')} failed (${r.status ?? r.error})`); process.exit(1); }
};

// Deploy beside the previous component. Failed builds leave the old copy usable.
function checkDestination() {
  if (!existsSync(destination)) return;
  if (!lstatSync(destination).isDirectory()) throw Error('Expected a Harness staging directory.');
  if (!readdirSync(destination).some(name => name !== '.gitignore')) return;
  const manifest = join(destination, 'BUNDLE.json');
  if (!existsSync(manifest) || JSON.parse(readFileSync(manifest)).component !== pin.component)
    throw Error('Refusing to replace an unrelated directory. Choose an empty --out folder.');
}
checkDestination();
const keepIgnore = existsSync(join(destination, '.gitignore')) ? readFileSync(join(destination, '.gitignore')) : null;
mkdirSync(dirname(destination), { recursive: true });
// flattenPnpm compares real package paths to the staging store, including under macOS /tmp.
const out = realpathSync(mkdtempSync(destination + '.building-'));
process.once('exit', () => { if (existsSync(out)) rmSync(out, { recursive: true, force: true }); });
const pnpm = platform === 'win32' ? ['corepack.cmd', ['pnpm']] : ['corepack', ['pnpm']];
run(pnpm[0], [...pnpm[1], 'deploy', '--legacy', '--prod', '--filter', '@deepseek-ai/dsh', out], src, { shell: platform === 'win32' });

// --- peers -------------------------------------------------------------------------------------------------------------
// `pnpm deploy --prod` leaves out peer dependencies, but the Harness loads some of them by name at run time (for example the
// plugin-group helper that app-boot imports). Walk the installed packages; every dependency or peer that cannot be
// resolved from the output is copied from the source checkout's own node_modules, and its own requirements after it.
function packageJsonsUnder(dir, out2 = []) {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isSymbolicLink()) continue;
    if (e.isDirectory()) packageJsonsUnder(p, out2);
    else if (e.name === 'package.json' && p.includes(`${sep}node_modules${sep}`)) out2.push(p);
  }
  return out2;
}
function requirementsOf(file) {
  try { const j = JSON.parse(readFileSync(file, 'utf8')); return [...Object.keys(j.dependencies ?? {}), ...Object.keys(j.peerDependencies ?? {}), ...Object.keys(j.optionalDependencies ?? {})]; } catch { return []; }
}
/** The checkout's own workspace packages (packages/**, vendor/*, apps/*) by name: where a peer that is one of ours comes from. */
const workspace = new Map();
function indexWorkspace(dir, depth = 0) {
  if (depth > 4) return;
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    if (!e.isDirectory() || e.isSymbolicLink() || e.name === 'node_modules' || e.name.startsWith('.')) continue;
    const p = join(dir, e.name);
    const manifest = join(p, 'package.json');
    if (existsSync(manifest)) { try { workspace.set(JSON.parse(readFileSync(manifest, 'utf8')).name, p); } catch { /* not a package */ } }
    indexWorkspace(p, depth + 1);
  }
}
for (const top of ['packages', 'vendor', 'apps']) if (existsSync(join(src, top))) indexWorkspace(join(src, top));
const resolvable = name => existsSync(join(out, 'node_modules', ...name.split('/')));
const queue = [...new Set(packageJsonsUnder(join(out, 'node_modules')).flatMap(requirementsOf))].filter(n => !resolvable(n));
const added = [];
while (queue.length) {
  const name = queue.shift();
  if (resolvable(name)) continue;
  const from = workspace.get(name) ?? join(src, 'node_modules', ...name.split('/'));
  if (!existsSync(from)) continue; // an optional package for another platform, or not installed in the source: nothing to copy
  const to = join(out, 'node_modules', ...name.split('/'));
  mkdirSync(join(to, '..'), { recursive: true });
  const realFrom = realpathSync(from);
  cpSync(realFrom, to, { recursive: true, dereference: true, filter: f => !relative(realFrom, f).split(sep).includes('node_modules') });
  added.push(name);
  queue.push(...requirementsOf(join(to, 'package.json')).filter(n => !resolvable(n)));
}
if (added.length) console.log(`peer packages added: ${added.join(', ')}`);

// --- the browser tool server ---------------------------------------------------------------------------------------------
// Settings -> Tools can switch on a browser the assistant drives (Playwright's MCP server, Apache-2.0) on the person's own Chrome or Edge,
// so no browser is downloaded. The server and the two Playwright libraries it needs are not part of the Harness's production closure;
// they are copied from the source checkout's package store (~20 MB) and the host starts it with Node (server/agent/browser-probe.mjs).
const pnpmStore = join(src, 'node_modules', '.pnpm');
function storePackage(name, version) {
  if (!existsSync(pnpmStore)) return null;
  const prefix = `${name.replace('/', '+')}@`;
  const hit = readdirSync(pnpmStore).filter(n => n.startsWith(prefix) && (!version || n === `${prefix}${version}` || n.startsWith(`${prefix}${version}_`))).sort().at(-1);
  const dir = hit ? join(pnpmStore, hit, 'node_modules', ...name.split('/')) : null;
  return dir && existsSync(dir) ? dir : null;
}
const browserDir = storePackage('@playwright/mcp', pin.browser?.['@playwright/mcp']);
if (browserDir) {
  const wanted = JSON.parse(readFileSync(join(browserDir, 'package.json'), 'utf8')).dependencies ?? {};
  for (const dep of ['playwright', 'playwright-core']) {
    if (pin.browser && wanted[dep] !== pin.browser[dep]) throw Error('Browser dependency request differs from pin: ' + dep);
  }
  const parts = [['@playwright/mcp', browserDir], ...['playwright', 'playwright-core'].map(n => [n, storePackage(n, wanted[n])])];
  if (parts.every(([, dir]) => dir)) {
    for (const [name, dir] of parts) {
      const to = join(out, 'node_modules', ...name.split('/'));
      mkdirSync(join(to, '..'), { recursive: true });
      cpSync(realpathSync(dir), to, { recursive: true, dereference: true, filter: f => !relative(dir, f).split(sep).includes('node_modules') });
    }
    console.log(`browser tool server added: ${parts.map(([n]) => n).join(', ')}`);
  } else if (pin.browser) throw Error('Pinned Playwright libraries missing from the package store.');
} else if (pin.browser) throw Error('Pinned @playwright/mcp is missing from the source checkout.');

// --- one real folder per package, no links -------------------------------------------------------------------------------
// The installer copies files; pnpm's layout is links. See flatten-pnpm.mjs. The two packages the app does not use are never copied.
const flat = flattenPnpm(out, { skip: /libreoffice-kit|sherpa-onnx/i });
console.log(`flattened: ${flat.packages} placed (${flat.nested} nested for a second version)`);

// --- prune ------------------------------------------------------------------------------------------------------------
const shipped = stagedPackages(out);
const removed = pruneStaged(out, { platform, unused: UNUSED_PACKAGES });

// Strata's provenance-recorded corrections apply only to this copy: the output budget, search results kept when one folder cannot be
// read (#5964), MCP reconnection (#6014), true ends and UTF-8 in PowerShell, line ends kept, the reading of web pages, the faster start and
// explicit provider cache counts. One patch for each file, so the order does not change the bytes; it is the order of the pin.
const patches = [patchStagedHarnessBudget(out), patchStagedHarnessSearch(out), patchStagedHarnessMcpSession(out),
  patchStagedHarnessShell(out), patchStagedHarnessSessionLink(out), patchStagedHarnessLineEnds(out), patchStagedHarnessWebFetch(out), patchStagedHarnessWebPage(out),
  ...patchStagedHarnessStart(out), ...patchStagedHarnessProtocols(out), ...patchStagedHarnessUsage(out, pin)];

// --- licence: the MIT text and the third-party notices travel with the files ---------------------------------------------
for (const name of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
  if (existsSync(join(src, name))) cpSync(join(src, name), join(out, name));
}
const cli = JSON.parse(readFileSync(join(out, 'package.json'), 'utf8'));
const patchIds = patches.map(p => p.id).join(' '), pinnedIds = pin.patches.map(p => p.id).join(' ');
if (patchIds !== pinnedIds && !args.includes('--allow-other-commit')) { console.error(`staged patches [${patchIds}] differ from the pin [${pinnedIds}] (app/desktop/harness-pin.json)`); process.exit(3); }
function size(dir) { let t = 0, n = 0; for (const e of readdirSync(dir, { withFileTypes: true })) { const p = join(dir, e.name); if (e.isDirectory()) { const s = size(p); t += s.bytes; n += s.files; } else if (e.isFile()) { t += statSync(p).size; n++; } } return { bytes: t, files: n }; }
const strata = legacy ? undefined : stageStrata({ src, out, commit, pin });
const total = size(out);
writeFileSync(join(out, 'BUNDLE.json'), JSON.stringify({
  component: 'deepseek-harness', version: cli.version, commit, license: 'MIT', platform, node: process.version,
  bytes: total.bytes, files: total.files, entry: existsSync(join(out, 'lib/bin.js')) ? 'lib/bin.js' : 'apps/cli/lib/bin.js', builtAt: new Date().toISOString(),
  strata,
  patches,
  note: 'Pruned production install (pnpm deploy --prod). No package manager runs on the user\'s PC.',
}, null, 2));

if (keepIgnore) writeFileSync(join(out, '.gitignore'), keepIgnore);

// --- proof 1: nothing the Harness imports by name was pruned ------------------------------------------------------------
// (2026-10-17: the other-OS rule once removed @deepseek-ai/dsh-win32-process, which every platform imports; Linux/Mac agent chats died.)
const lost = [...missingHarnessImports(out), ...lostPackages(out, shipped, UNUSED_PACKAGES)];
if (lost.length) { console.error(['staged Harness is missing imported packages:', ...lost.map(l => `  ${l.from} -> ${l.missing}`)].join(String.fromCharCode(10))); process.exit(1); }
console.log('import check: every package the Harness imports or asks for is staged');

// --- proof 2: the staged copy answers --version and boots the web profile once ----------------------------------------
smokeStage(out, pin, { legacy, trial: commit !== pin.commit });
checkDestination();
const previous = out + '.previous';
if (existsSync(destination)) renameSync(destination, previous);
try { renameSync(out, destination); }
catch (error) {
  if (existsSync(previous)) renameSync(previous, destination);
  throw error;
}
if (existsSync(previous)) rmSync(previous, { recursive: true, force: true });
console.log(`staged ${cli.version} (${commit.slice(0, 8)}) in ${destination}: ${(total.bytes / 1048576).toFixed(0)} MiB, ${total.files} files, ${removed} pruned items`);
console.log(`sha256(BUNDLE.json)=${createHash('sha256').update(readFileSync(join(destination, 'BUNDLE.json'))).digest('hex')}`);
