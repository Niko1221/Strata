// Build the small Strata distribution layer from a pinned, vendored release.
// TypeScript is already in the upstream build. Nothing is installed at launch.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { isDeepStrictEqual } from 'node:util';

export const digest = data => createHash('sha256').update(data).digest('hex');
export function stageStrata({ src, out, commit, pin }) {
  const vendor = join(import.meta.dirname, '..', 'strata-harness');
  const spec = JSON.parse(readFileSync(join(vendor, 'package.json')));
  if (spec.upstream !== commit || spec.version !== pin.strata.version) throw Error('Strata Harness and upstream pin disagree.');
  const ts = createRequire(join(src, 'package.json'))('typescript');
  const folder = join(out, 'strata');
  mkdirSync(folder, { recursive: true });
  const sha256 = {};
  for (const [file, hash] of Object.entries(pin.strata.inputs)) {
    const build = file.endsWith('.ts');
    const base = build ? join(src, 'packages/session/session-persistence-jsonl/src') : vendor;
    const source = readFileSync(join(base, file), 'utf8').replaceAll('\r\n', '\n');
    if (digest(source) !== hash) throw Error('Unreviewed Strata Harness input: ' + file);
    const target = file.replace(/\.ts$/, '.mjs');
    const body = build ? ts.transpileModule(source.replaceAll("'./win32.ts'", "'./win32.mjs'"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2023, removeComments: true, newLine: ts.NewLineKind.LineFeed },
    }).outputText : source;
    sha256[target] = digest(body);
    if (sha256[target] !== pin.strata.outputs[target]) throw Error('Unreviewed Strata Harness output: ' + target);
    writeFileSync(join(folder, target), body);
  }
  if (!isDeepStrictEqual(sha256, pin.strata.outputs)) throw Error('Incomplete Strata Harness output set.');
  return { ...spec, sha256 };
}

// Read the actual staged files before executing the CLI. A manifest can describe
// the right package even if a copy or prune step changed the installed bytes.
export function verifyStage(out, pin, { legacy = false, trial = false } = {}) {
  const read = rel => readFileSync(join(out, rel));
  const bundle = JSON.parse(read('BUNDLE.json'));
  if (bundle.platform !== process.platform || bundle.component !== pin.component ||
      (!trial && (bundle.version !== pin.version || bundle.commit !== pin.commit)))
    throw Error('Staged Harness does not match the platform, version or commit pin.');
  if (!trial) {
    if (bundle.patches?.length !== pin.patches.length) throw Error('Unexpected Harness patch count.');
    pin.patches.forEach((want, i) => {
      if (Object.keys(want).some(k => bundle.patches[i]?.[k] !== want[k]) || digest(read(want.file)) !== want.afterSha256)
        throw Error('Staged Harness patch differs from pin: ' + want.id);
    });
  }
  if (legacy) {
    if ('strata' in bundle || existsSync(join(out, 'strata'))) throw Error('Legacy staging must not include the Strata layer.');
  } else {
    const want = pin.strata;
    if (!want?.outputs || !isDeepStrictEqual(bundle.strata?.sha256, want.outputs)) throw Error('Missing or mismatched Strata Harness hashes.');
    for (const [file, hash] of Object.entries(want.outputs)) {
      if (digest(read('strata/' + file)) !== hash) throw Error('Strata Harness file differs from pin: ' + file);
    }
    const spec = JSON.parse(read('strata/package.json'));
    if (spec.name !== 'strata-harness' || spec.version !== want.version || spec.protocol !== want.protocol ||
        spec.sessionFormat !== want.sessionFormat || spec.upstream !== pin.commit ||
        !isDeepStrictEqual(bundle.strata, { ...spec, sha256: want.outputs })) throw Error('Strata Harness metadata differs from pin.');
  }
  for (const [name, version] of Object.entries(pin.browser ?? {})) {
    const pkg = JSON.parse(read('node_modules/' + name + '/package.json'));
    if (pkg.name !== name || pkg.version !== version) throw Error('Browser dependency differs from pin: ' + name);
  }
  if (pin.browser && !existsSync(join(out, 'node_modules/@playwright/mcp/cli.js'))) throw Error('Missing browser tool server entry.');
  return bundle;
}

// Exercise the exact gateway used by the desktop host against its loopback
// scripted worker. Only system paths and the throwaway profile reach the child.
export function smokeStage(out, pin, options) {
  const bundle = verifyStage(out, pin, options);
  const home = mkdtempSync(join(tmpdir(), 'strata-boot-'));
  const env = {
    HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home, TEMP: home, TMP: home, TMPDIR: home,
    STRATA_HARNESS_DIR: out, STRATA_REAL_ENGINE: '0', STRATA_NO_ACQUIRE: '1', DSH_TELEMETRY_DISABLED: '1',
  };
  for (const key of ['PATH', 'PATHEXT', 'SystemRoot', 'WINDIR', 'COMSPEC', 'LANG']) {
    if (process.env[key]) env[key] = process.env[key];
  }
  const run = argv => {
    const result = spawnSync(process.execPath, argv, { cwd: home, env, timeout: 120_000, encoding: 'utf8' });
    if (result.status !== 0) throw Error('Staged Harness smoke failed: ' + (result.error ?? result.stderr + result.stdout));
    return result.stdout.trim();
  };
  try {
    const entry = existsSync(join(out, 'apps/cli/lib/bin.js')) ? 'apps/cli/lib/bin.js' : 'lib/bin.js';
    if (bundle.entry !== entry || run([join(out, entry), '--version']) !== bundle.version) throw Error('Staged Harness CLI version mismatch.');
    // Rows of the profile are no imports: a package that only a row names is missed by the import check of stage-harness.mjs.
    const rows = run(['--test', '--test-reporter=tap', '--test-timeout=90000', '--test-name-pattern=^every row that is on ', join(import.meta.dirname, '../../host/tests/weight-start.test.mjs')]);
    if (!/^# pass 1\r?$/m.test(rows) || !/^ok \d+ - every row that is on /m.test(rows)) throw Error('The rows of the staged Harness were not checked.\n' + rows);
    const test = join(import.meta.dirname, '../../host/tests/agent-bridge.test.mjs');
    const tap = run(['--test', '--test-reporter=tap', '--test-timeout=90000', '--test-name-pattern=^(A01/A02|A03) ', test]);
    if (!/^# pass 2\r?$/m.test(tap) || !/^ok \d+ - A01\/A02 /m.test(tap) || !/^ok \d+ - A03 /m.test(tap))
      throw Error('Staged Harness did not complete both scripted turns.\n' + tap);
    console.log('Boot check passed for ' + bundle.version + ' with a streamed local reply and a Manual approval executed once.');
  } finally {
    rmSync(home, { recursive: true, force: true, maxRetries: 5 });
  }
}

// Recheck a finished folder without staging again.
if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) {
  if (process.argv[2] !== '--smoke' || !process.argv[3]) throw Error('Usage: stage-strata-harness.mjs --smoke <folder> [--legacy-harness]');
  const pin = JSON.parse(readFileSync(join(import.meta.dirname, '../harness-pin.json')));
  smokeStage(resolve(process.argv[3]), pin, { legacy: process.argv.includes('--legacy-harness') });
}
