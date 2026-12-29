// Real folders and real programs for the tests of check-runner.mjs.
import { after } from 'node:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { planCommand, runCheck } from '../../server/agent/check-runner.mjs';
import { nodeExec } from './node-exec.mjs';

export const WIN = process.platform === 'win32', PY = planCommand('python -V', { root: tmpdir() }).argv?.[0];
export const base = mkdtempSync(join(tmpdir(), 'cr ')); after(async () => { for (let i = 0; ; i++) try { return rmSync(base, { recursive: true, force: true }); } catch (e) { if (i > 25) throw e; await new Promise(ok => setTimeout(ok, 200)); } });      // an ended program holds its folder for a moment, and maxRetries does not wait for EPERM (Node 24.12)
// npm is not on every PC: a small stand-in that does what npm test does
const bin = join(base, 'bin'); mkdirSync(bin); writeFileSync(join(bin, 'npm.cjs'), 'const s = JSON.parse(require("fs").readFileSync("package.json")).scripts?.[process.argv[2] === "run" ? process.argv[3] : process.argv[2]]; if (!s) { console.error("npm error Missing script: \\"" + process.argv[2] + "\\""); process.exit(1); } process.exit(require("child_process").spawnSync(s, { shell: true, stdio: "inherit" }).status)');
WIN ? writeFileSync(join(bin, 'npm.cmd'), '@node "%~dp0npm.cjs" %*\r\n') : writeFileSync(join(bin, 'npm'), `#!/bin/sh\nexec node "${join(bin, 'npm.cjs')}" "$@"\n`, { mode: 0o755 });
export const env = { ...process.env, PATH: [bin, dirname(process.execPath), PY && dirname(PY), process.env.PATH].filter(Boolean).join(delimiter) };
let count = 0;
export const project = files => { const root = join(base, 'p' + count++); mkdirSync(root); for (const [f, t] of Object.entries(files)) put(root, f, t); return root; };
export const put = (root, f, t) => { mkdirSync(dirname(join(root, f)), { recursive: true }); writeFileSync(join(root, f), t); };
export const run = (root, command, more = {}) => runCheck({ command, root, env, exec: nodeExec, limitMs: 20_000, ...more });
/** On Linux an ended program whose parent has not asked for its end (a zombie, usual in a container) still has its number. It runs no more. */
const ended = pid => { try { return /\) Z /.test(readFileSync(`/proc/${pid}/stat`, 'latin1')); } catch { return false; } };
export const alive = pid => { try { process.kill(pid, 0); return !ended(pid); } catch { return false; } };
export const T = 'import test from "node:test"; import assert from "node:assert";\n';
