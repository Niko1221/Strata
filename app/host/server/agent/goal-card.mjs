/**
 * What the start card of a goal needs from the host.
 */
import { spawn } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { endTree, ownGroup } from '../process-tree.mjs';
import { KEEP, checkEnv, planCommand, runCheck } from './check-runner.mjs';
import { line } from './say.mjs';

export const OPEN = 'A goal is still open in this chat or folder. Finish it or clear it first: /goal clear.';

/** '' = nobody knows one, or its program is not there. */
export function testCommand(root) {
  const has = (...files) => files.some(f => existsSync(join(root, f))); let test = null; try { test = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).scripts?.test; } catch { /* none */ }
  const c = test && !/no test specified/.test(test) ? 'npm test' : has('pytest.ini', 'conftest.py', 'tests/conftest.py') ? 'python -m pytest' : has('Cargo.toml') ? 'cargo test' : has('go.mod') ? 'go test ./...' : '';
  return c && !planCommand(c, { root }).error ? c : '';
}

/** Starts a check from the host itself. The same answer as harnessExec of check-runner.mjs. */
const exec = ({ argv, cwd, env, timeoutMs }) => new Promise(done => {
  const r = { exit: null, out: '', err: '' }, child = spawn(argv[0], argv.slice(1), { cwd, env: checkEnv(env), windowsHide: true, detached: ownGroup(), stdio: ['ignore', 'pipe', 'pipe'] });
  const late = setTimeout(() => { r.timedOut = true; endTree(child, 'SIGKILL'); }, timeoutMs), end = () => { clearTimeout(late); done(r); };
  for (const k of ['out', 'err']) child[`std${k}`].setEncoding('utf8').on('data', s => { r[k] = (r[k] + s).slice(-KEEP); });
  child.on('error', e => { r.error = e.message; end(); }); child.on('close', end); child.on('exit', code => { r.exit = code; setTimeout(() => { endTree(child, 'SIGKILL'); child.stdout.destroy(); child.stderr.destroy(); end(); }, 1000).unref(); });      // what the check left running goes with it
});

export function createGoalCard(goals, limitMs = 120_000) {
  let runs = false;
  return {
    card: async ({ chatId, dir, mode }, fit = goals.fit(dir)) => ({ folder: dir, check: testCommand(dir), left: (await fit)?.left ?? null, no: goals.refusal(mode), open: goals.isOpen(chatId), versions: goals.versions(chatId, dir), unsaved: (await fit)?.why, looks: goals.looks && mode === 'bypass' }),
    /** One run of a check, after a click on exactly these words. Only in Auto: in the other modes a program that the assistant started could ask for it and leave its closed box. */
    async try({ dir, mode, check }) {
      const no = goals.refusal(mode, true) ?? (mode !== 'bypass' ? 'This works only in Auto.' : goals.holds(dir) ? OPEN : runs ? 'The check still runs.' : null); if (no) throw new Error(no);
      runs = true;
      try {
        const r = await runCheck({ command: String(check ?? '').trim(), root: dir, exec, limitMs, repeat: false });
        return r.state === 'unknown' ? line('The check {0} cannot run now: {1}', check, line(r.first)) : r.tests?.ran ? line('Tests: {0}. Failing now: {1}.', r.tests.ran, r.tests.fail) : r.state === 'passed' ? line('It passes now.') : line('It fails now: {0}', r.first);
      } finally { runs = false; }
    },
  };
}
