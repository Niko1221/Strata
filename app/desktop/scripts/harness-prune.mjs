/**
 * Which files and folders of the staged Harness are dropped, and the check that nothing the Harness imports is gone.
 *
 * The 2026-10-17 tester report: on Linux and Mac every agent chat failed ("session/create ... waiting for workflowEngine").
 * Cause: the old rule "drop any folder named after another operating system" also removed the Harness's own JavaScript package
 * `@deepseek-ai/dsh-win32-process`. It is plain JS (no binary), and `dsh-subprocess-local` and `dsh-sandbox-local` import it by
 * name on every platform, so those two plugins failed to load, and everything waiting on them (shell, subprocess, ptcRuntime,
 * workflowEngine) never started. Windows kept it (the rule differs there), so the Windows tests passed.
 */
import { existsSync, readFileSync, readdirSync, rmSync, rmdirSync } from 'node:fs';
import { join, relative, sep } from 'node:path';

export const OTHER_OS = {
  // The Windows app is x64 only, so the ARM builds go too.
  win32: /(^|[\\/._-])(darwin|linux|android|freebsd|musl|arm64)([\\/._-]|$)/i,
  // The Mac app is arm64 only: an Intel build would be shipped, signed and notarized without ever being loaded or tested.
  darwin: /(^|[\\/._-])(win32|linux|android|freebsd|musl|x64|x86_64)([\\/._-]|$)/i,
  // Linux: the AppImage bundler (linuxdeploy) resolves the libraries of every ELF file under resources and stops on one it
  // cannot satisfy (koffi's musl build wants libc.musl). The app is glibc x86_64, so musl and other-CPU builds are dropped.
  linux: /(^|[\\/._-])(win32|darwin|android|freebsd|musl|arm64|aarch64|armv7|arm|ia32|riscv64|ppc64|s390x|loong64)([\\/._-]|$)/i,
};
const NATIVE_FOLDER = /prebuild|bin|native|platform|-(win32|darwin|linux)/i;

/** The Harness's own JavaScript packages (`@deepseek-ai/dsh-*`) are code every platform imports by name; never drop one. */
export function isHarnessCodePackage(path) {
  const parts = path.split(sep);
  const i = parts.lastIndexOf('@deepseek-ai');
  return i >= 0 && i === parts.length - 2 && parts[i + 1].startsWith('dsh-');
}

/** `path` is the path INSIDE the staged folder: a build folder called `native-build` or a user called Robin must not decide what is shipped.
 * True when the folder `path` (a directory named `name`) is another operating system's prebuilt binary and can go. */
export function isOtherOsBinaryFolder(platform, name, path) {
  const rule = OTHER_OS[platform] ?? OTHER_OS.linux;
  if (isHarnessCodePackage(path)) return false;
  return rule.test(name) && NATIVE_FOLDER.test(path);
}

/** Whole packages the app never loads: office-document conversion (hundreds of MB) and speech input. */
const DROP_PACKAGES = [/libreoffice-kit/i, /sherpa-onnx/i];
/** Only when sitting directly in a package's root (a library may have a runtime folder called `doc`, e.g. yaml/dist/doc). */
const DROP_DIRS = new Set(['test', 'tests', '__tests__', 'docs', 'website', 'benchmarks', 'examples', '.github']);
/** Maps, documents, and sources: TypeScript (half of all files) and C, which a running Harness never reads. */
const DROP_FILES = /\.(map|md|markdown|pdb|tsbuildinfo|tsx?|[mc]ts|c|cc|cpp|h|hpp)$/i;
/** Licences and notices travel with the files they cover. A program file may have such a name too (notice.ts). */
const KEEP_FILES = /^(LICENSE|LICENCE|NOTICE|THIRD_PARTY).*\.(md|markdown)$/i;
/** Second copies inside node-pty: the sources of the Windows console, and on Windows a build folder without the module itself (it is loaded from prebuilds). */
const dropPaths = platform => ['node_modules/node-pty/third_party', ...(platform === 'win32' ? ['node_modules/node-pty/build'] : [])];

/** rmSync of Node 24.12 on Windows returns without an error and deletes nothing when the path has letters outside ASCII. */
function drop(path) {
  rmSync(path, { recursive: true, force: true });
  if (existsSync(path)) throw Error('This Node could not delete ' + path + '. Stage the Harness in a folder whose whole path has only plain letters (A to Z).');
}

/** Remove what a running Harness does not read, and the folders that are empty then, from the staged folder `out`. `unused`: names of whole packages to drop. Returns the number of removed items. */
export function pruneStaged(out, { platform = process.platform, unused = [] } = {}) {
  let removed = 0;
  const gone = new Set([...dropPaths(platform), ...unused.map(n => 'node_modules/' + n)]);
  const prune = dir => {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      const p = join(dir, e.name), inside = relative(out, p);
      if (e.isSymbolicLink()) continue;
      if (e.isDirectory()) {
        const inLib = inside.split(sep).includes('lib');
        if (gone.has(inside.split(sep).join('/')) || (DROP_DIRS.has(e.name) && !inLib && existsSync(join(dir, 'package.json'))) || DROP_PACKAGES.some(r => r.test(e.name)) || isOtherOsBinaryFolder(platform, e.name, inside)) {
          drop(p); removed++; continue;
        }
        prune(p);
        if (!readdirSync(p).length) rmdirSync(p);
      } else if (DROP_FILES.test(e.name) && !KEEP_FILES.test(e.name)) {
        drop(p); removed++;
      }
    }
  };
  prune(out);
  return removed;
}

/** Imports the Windows copy (which works) is also without: browser-side or dev-only bundles, and the document converter the app drops on purpose. */
const KNOWN_ABSENT = new Set([
  '@deepseek-ai/libreoffice-kit', '@deepseek-ai/dsh-client-ui-dockkit', '@deepseek-ai/dsh-client-web',
  '@deepseek-ai/dsh-experimental-webworker-runtime', '@deepseek-ai/dsh-remote-mock', '@deepseek-ai/dsh-client-test-runtime',
]);

function jsFiles(dir, out = []) {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isSymbolicLink()) continue;
    if (e.isDirectory()) jsFiles(p, out);
    else if (/\.(m?js|cjs)$/.test(e.name)) out.push(p);
  }
  return out;
}

/**
 * Every bare `@deepseek-ai/<package>` the staged Harness's own packages import (static `from "x"` and `import("x")`) must exist
 * in the staged node_modules. Returns the list of `{from, missing}` problems (empty = good). Plugins that are only loaded on
 * another platform still count: Node resolves a static import whether or not the code runs.
 */
export function missingHarnessImports(harnessDir) {
  const scope = join(harnessDir, 'node_modules', '@deepseek-ai');
  if (!existsSync(scope)) return [{ from: scope, missing: '@deepseek-ai (no installed packages)' }];
  const problems = [];
  const seen = new Set();
  const re = /(?:from|import)\s*\(?\s*["'](@deepseek-ai\/[^"'/]+)(?:\/[^"']*)?["']/g;
  for (const pkg of readdirSync(scope)) {
    const lib = join(scope, pkg, 'lib');
    if (!existsSync(lib)) continue;
    for (const file of jsFiles(lib)) {
      const text = readFileSync(file, 'utf8');
      for (const m of text.matchAll(re)) {
        const name = m[1];
        const key = `${pkg}>${name}`;
        if (seen.has(key) || KNOWN_ABSENT.has(name)) continue;
        seen.add(key);
        if (!existsSync(join(harnessDir, 'node_modules', ...name.split('/')))
          && !existsSync(join(scope, pkg, 'node_modules', ...name.split('/')))) problems.push({ from: `${pkg}`, missing: name });
      }
    }
  }
  return problems;
}

/** The packages in the staged node_modules, by name: their folders. */
export function stagedPackages(harnessDir) {
  const root = join(harnessDir, 'node_modules'), all = new Map();
  for (const e of readdirSync(root)) {
    if (e.startsWith('.')) continue;
    if (e.startsWith('@')) for (const s of readdirSync(join(root, e))) all.set(`${e}/${s}`, join(root, e, s));
    else all.set(e, join(root, e));
  }
  return all;
}

/**
 * missingHarnessImports sees only @deepseek-ai names. This one compares all packages with `before` (stagedPackages taken before pruning):
 *  - a kept package's package.json asks for a package a RULE removed (this also names native packages, whose full names stand in no .js file), and
 *  - a kept package's code names a package of the deliberate list `unused` (client files are the browser half and are not loaded).
 */
export function lostPackages(harnessDir, before, unused = [], platform = process.platform) {
  const now = stagedPackages(harnessDir), dropped = new Set(unused), problems = [];
  const otherOs = n => (OTHER_OS[platform] ?? OTHER_OS.linux).test(n);   // an OPTIONAL native package for another system (sharp-linuxmusl-x64) goes on purpose
  const quoted = /(?:\bfrom|\bimport|\brequire(?:\.resolve)?|\bresolve)\s*\(?\s*["']((?:@[a-z0-9~_.-]+\/)?[a-z0-9~_][a-z0-9~_.-]*)(?:\/[^"']*)?["']/gi;
  for (const [name, dir] of now) {
    const own = n => existsSync(join(dir, 'node_modules', ...n.split('/')));
    let manifest = {};
    try { manifest = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')); } catch { /* not a package */ }
    for (const n of Object.keys({ ...manifest.dependencies, ...manifest.optionalDependencies, ...manifest.peerDependencies }))
      if (before.has(n) && !now.has(n) && !dropped.has(n) && !own(n) && !(manifest.optionalDependencies?.[n] && otherOs(n))) problems.push({ from: name, missing: n });
    if (!dropped.size) continue;
    const seen = new Set();
    for (const file of jsFiles(dir)) {
      if (/^(client.*|.*remote-client)\.js$/.test(file.split(sep).at(-1))) continue;
      for (const m of readFileSync(file, 'utf8').matchAll(quoted)) if (dropped.has(m[1]) && !seen.has(m[1]) && !own(m[1])) { seen.add(m[1]); problems.push({ from: name, missing: m[1] }); }
    }
  }
  return problems;
}
