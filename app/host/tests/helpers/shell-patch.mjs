// The staged Harness's PowerShell executor, shipped and patched, for the tests harness-shell-*.test.mjs. Its own argv() builds the command line
// here; Windows PowerShell 5.1 runs it. The fixture is the exact MIT-licensed @deepseek-ai/dsh-pwsh-local 0.2.1-alpha.3 lib/index.js.
import { spawnSync } from 'node:child_process';
import { closeSync, existsSync, lstatSync, mkdtempSync, openSync, readFileSync, readSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { patchedShellSource } from '../../../desktop/scripts/harness-shell-command.mjs';

export const original = readFileSync(new URL('../fixtures/dsh-pwsh-local-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
export const POWERSHELL = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
export const skip = !(process.platform === 'win32' && existsSync(POWERSHELL)) && 'Windows PowerShell 5.1 is only on Windows';

/** The module's executor class, its imports given as arguments. `ran` gets the programs that the module itself starts. */
export function load(source, ran = []) {
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain });
  const given = { z: chain, ShellExecutor: class {}, MAX_TIMER_DELAY_MS: 2 ** 31 - 1, clampTimeout: n => n, deadline: () => {}, timeoutOf: () => {}, existsSync, lstatSync, openSync, readSync, closeSync, join, resolve, spawnSync: (...a) => { ran.push(a); return {}; } };
  const code = '"use strict";\n' + source.replace(/^import .*;\n/gm, '').replace(/^export \{[^}]*\};?\s*$/m, '') + '\nreturn PwshLocalExecutor;';
  return new Function(...Object.keys(given), code)(...Object.values(given));
}
export const Shipped = load(original), Patched = load(patchedShellSource(original));
/** What the executor itself adds to the environment of the process. */
export const environment = (Class, pwshPath = POWERSHELL) => { const config = new Proxy({}, { get: () => ({ get: () => 1 }) }); return Class.prototype.spawnSpec.call({ pwshPath, config }, { command: '', workdir: tmpdir() }, 1, undefined, []).env; };
export const argv = (Class, command, workdir = tmpdir(), pwshPath = POWERSHELL, more = {}) => Class.prototype.argv.call({ pwshPath }, { command, workdir, ...more });

export function shell(t, Class) {
  const top = mkdtempSync(join(realpathSync.native(tmpdir()), 'strata-shell-command-'));   // PowerShell says the long name, tmpdir() may give ADMINI~1
  t.after(() => rmSync(top, { recursive: true, force: true, maxRetries: 3 }));
  const put = (name, text) => writeFileSync(join(top, name), text);
  put('seven.cjs', "console.log('out');process.exitCode=7;"); put('warn.cjs', "console.log('built');console.error('a warning');"); put('many.cjs', "for(let i=0;i<20000;i++)console.log('row '+i);");
  put('manyred.cjs', "for(let i=0;i<20000;i++)console.log('row '+i);process.exitCode=1;");
  put('u.txt', 'Gr\u00fc\u00dfe \u2713\r\n');
  const env = { ...process.env, PSExecutionPolicyPreference: 'Bypass', ...environment(Class), PATH: dirname(process.execPath) + ';' + process.env.PATH };
  return { top, run(command, workdir = top, plan = false) {
    const line = argv(Class, command, workdir, POWERSHELL, plan ? { sandboxPolicy: { mode: 'read-only' } } : {});
    if (plan) line[line.length - 1] = "$ExecutionContext.SessionState.LanguageMode='ConstrainedLanguage';" + line.at(-1);
    const r = spawnSync(line[0], line.slice(1), { cwd: workdir, env, encoding: 'utf8', windowsHide: true, timeout: 60000 });
    return { code: r.status, out: r.stdout.replaceAll('\r\n', '\n').trim(), err: r.stderr.replaceAll('\r\n', '\n').trim() };
  } };
}
