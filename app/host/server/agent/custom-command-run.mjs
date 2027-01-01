/**
 * Runs the command of a command tool the person wrote (Settings -> Tools). The output goes on whole: plugins/strata-results.mjs shows its start, its end and
 * its errors, and saves it.
 *
 *   shell      'auto' (default): PowerShell for a Windows command that reads as PowerShell, else cmd.exe or /bin/sh.
 *   cwd        the folder to run in: the one the assistant names in the call (it knows the chat's folder), else the tool's own, else the person's home.
 *   timeoutSec a command that runs over is ended together with the programs it started.
 */
import { spawn, spawnSync } from 'node:child_process';
import { endTree, ownGroup } from '../process-tree.mjs';
import { existsSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { consoleText, readBytes } from './console-text.mjs';
import { enter } from './plugins/strata-shell.mjs';

export const DEFAULT_TIMEOUT_SEC = 120;
export const MAX_TIMEOUT_SEC = 3600;
/** The start and the end of an output that are kept in memory, each. */
const OUT_HALF = 500_000;
export const SHELLS = ['auto', 'cmd', 'powershell', 'bash', 'sh'];

/** A Windows command that is PowerShell and would fail in cmd.exe. */
export const looksLikePowerShell = command => /(^|[\s;|(&])[A-Z][A-Za-z]+-[A-Z][A-Za-z]+\b|\$\w|\$\(|\$env:|@\(|\|\s*(?:%|\?)\s*\{/.test(String(command ?? ''));

let powershellFound;
/** pwsh when it is installed (PowerShell 7, native UTF-8), else Windows PowerShell 5.1 (decoded host-side without encoding preambles, #12270). */
function powershellExe(platform) {
  if (powershellFound) return powershellFound;
  if (platform !== 'win32') return (powershellFound = 'pwsh');
  return (powershellFound = spawnSync('where', ['pwsh'], { windowsHide: true, timeout: 5000 }).status === 0 ? 'pwsh' : 'powershell.exe');
}

/** -> { file, args, shell, name } for spawn: which program runs `command`. */
export function planShell(command, { shell = 'auto', platform = process.platform } = {}) {
  const windows = platform === 'win32';
  let choice = SHELLS.includes(shell) ? shell : 'auto';
  if (choice === 'auto') choice = windows ? (looksLikePowerShell(command) ? 'powershell' : 'cmd') : 'sh';
  if (choice === 'powershell') return { file: powershellExe(platform), args: ['-NoProfile', '-NonInteractive', '-Command', command], shell: false, name: 'PowerShell' };
  if (choice === 'bash' || (choice === 'sh' && windows)) return { file: choice, args: ['-c', command], shell: false, name: choice };
  return { file: command, args: [], shell: true, name: windows ? 'cmd.exe' : 'sh' };       // spawn's shell:true is cmd.exe or /bin/sh
}

/** The folder a command runs in: -> { cwd } or { error } with a plain sentence. */
export function resolveCwd(...candidates) {
  for (const candidate of candidates) {
    const text = typeof candidate === 'string' ? candidate.trim() : '';
    if (!text) continue;
    const expanded = text.replace(/^~(?=$|[\\/])/, homedir());
    try {
      return existsSync(expanded) && statSync(expanded).isDirectory() ? { cwd: expanded } : { error: `The folder “${text}” does not exist, so the command was not run.` };
    } catch { return { error: `The folder “${text}” could not be opened, so the command was not run.` }; }
  }
  return { cwd: homedir() };
}

export const clampTimeoutSec = value => {
  const n = Number(value);
  return Number.isFinite(n) && n >= 1 ? Math.min(Math.floor(n), MAX_TIMEOUT_SEC) : DEFAULT_TIMEOUT_SEC;
};

/**
 * @param {{command: string, input?: string, cwd?: string, callCwd?: string, shell?: string, timeoutSec?: number, signal?: AbortSignal}} job
 * @returns {Promise<{ok: boolean, text: string}>}
 */
export function runCommand({ command, input = '', cwd, callCwd, shell, timeoutSec, signal }) {
  return new Promise(resolve => {
    const where = resolveCwd(callCwd, cwd);
    if (where.error) return resolve({ ok: false, text: where.error });
    const plan = planShell(command, { shell });
    const limit = clampTimeoutSec(timeoutSec);
    let child;
    try {
      if (plan.name === 'PowerShell') plan.args[plan.args.length - 1] = enter(where.cwd) + plan.args.at(-1);
      const winEnv = process.platform === 'win32' ? { PYTHONUTF8: '1' } : {};
      child = spawn(plan.file, plan.args, { shell: plan.shell, windowsHide: true, detached: ownGroup(), cwd: where.cwd, env: { ...winEnv, ...process.env, STRATA_INPUT: String(input ?? '') }, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (e) { return resolve({ ok: false, text: `The command could not start in ${plan.name}: ${e.message}` }); }
    let head = '', tail = '', cut = 0, timedOut = false;
    const take = text => {
      if (head.length < OUT_HALF) head += text; else tail += text;
      if (tail.length > 2 * OUT_HALF) { cut += tail.length - OUT_HALF; tail = tail.slice(-OUT_HALF); }
    };
    const decodeOem = plan.name === 'cmd.exe' || (process.platform === 'win32' && plan.file === 'powershell.exe');
    for (const stream of [child.stdout, child.stderr]) if (decodeOem) readBytes(stream, take); else stream.setEncoding('utf8').on('data', take);
    // 'close' comes only when every program that holds the output has ended. A program the command left in the background holds it for good.
    let lateTimer = null, open = false, exitCode = null;
    const giveUp = () => { lateTimer ??= setTimeout(() => { open = true; child.stdout.destroy(); child.stderr.destroy(); child.unref(); finish(exitCode); }, 1000); };
    const stop = () => endTree(child, 'SIGKILL');
    const timer = setTimeout(() => { timedOut = true; stop(); giveUp(); }, limit * 1000);
    child.on('exit', code => { exitCode = code; clearTimeout(timer); giveUp(); });   // it ended in time, whatever still holds its output
    signal?.addEventListener('abort', stop, { once: true });
    child.on('error', e => { clearTimeout(timer); resolve({ ok: false, text: `The command could not start in ${plan.name}: ${e.message}` }); });
    const finish = code => {
      clearTimeout(timer); clearTimeout(lateTimer);
      const all = head + (cut ? `\n[${cut} characters left out]\n` : '') + tail, text = (decodeOem ? consoleText(all) : all).trim();
      const out = text + (text && code ? `\n[exit code: ${code}]` : '') + (open ? '\n\n(A program this command started may still be running.)' : '');
      if (timedOut) return resolve({ ok: false, text: `The command was stopped after ${limit} seconds.${out ? '\n' + out : ''}` });
      resolve({ ok: code === 0, text: out || (code === 0 ? 'The command finished without any error. It printed nothing.' : `The command failed (exit code ${code}) and printed nothing.`) });
    };
    child.on('close', finish);
  });
}
