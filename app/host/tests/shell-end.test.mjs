// The line that says how a command ended is the last line of its result. The goal gate, the proof of a goal, the steps of a plan, the cards and the guard
// against repeated work all read it there. A note about an argument, the place of the whole output and the preview of a long log stand before it.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import fs, { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { delimiter, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { apply, projectResults, splitEnd } from '../server/agent/plugins/strata-results.mjs';
import { failedCheck } from '../server/agent/plugins/strata-gate.mjs';
import { hidesEnd } from '../server/agent/goal-proof.mjs';
import { Proof as GoalProof } from './helpers/goal-rounds.mjs';
import { ProgressGuard } from '../server/agent/progress-guard.mjs';
import { shellEnd } from '../server/agent/events.mjs';

const RED = '[a program in this command ended with exit code 1]', CUT = '[a program in this command was stopped before its end; its exit code is not known]';
const PARAMS = { pwsh: ['description', 'command', 'timeoutMs', 'workdir'], job_output: ['job_id', 'wait', 'timeout_ms'], write: ['file_path', 'content'], glob: ['pattern', 'path'] };

/** What the plugin makes of a result, as the Harness calls it. `ran: false`: the call was refused before it began. */
async function shown(name, text, { args = {}, ran = true, window = 32768, value, jobs, after, full = false } = {}) {
  const on = {}, saved = [];
  const services = { llm: { resolveModelInfo: async () => ({ context: { contextWindow: window } }) }, spillStore: { saveText: async x => { if (full) throw new Error('ENOSPC'); saved.push(x.content); return { locator: 'C:\\t\\whole.txt', retrievalHint: 'Read it.' }; } }, jobs };
  apply({ on: (event, fn) => (on[event] ??= []).push(fn), get: key => services[key], tools: { register() {}, get: n => ({ parameters: { properties: Object.fromEntries(PARAMS[n].map(k => [k, {}])) } }) } });
  const exec = { name, arguments: args, callId: 'c', agent: { id: 'a', session: { header: { id: 's' }, requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } } };
  if (ran) for (const fn of on['tools/execute'] ?? []) await fn(exec, async () => null);
  const result = { content: [{ type: 'text', text }], value };
  let decision = { kind: 'accept' };
  for (const fn of on['tools/post-execute']) { const before = decision; decision = await fn(exec, result, async () => before); }
  if (after) decision = await after(exec, result, decision);
  return { text: (decision.content ?? result.content)[0].text, saved };
}
const events = (name, text, args) => [{ type: 'tool/call', data: { callId: 'c', name, arguments: args } }, { type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text }] } } }];
const last = text => text.split('\n').at(-1);
const goLog = n => Array.from({ length: n }, (_, i) => i === 900 ? '    a_test.go:8: total = 41, want 42\n--- FAIL: TestCase900 (0.00s)' : `--- PASS: TestCase${i} (0.00s)`).join('\n') + '\n';

test('the closing line is last after a note, a preview, a cut, a saved output and stderr, and every reader sees a red test', async () => {
  const red = { command: 'node --test a.test.mjs', cwd: '.' }, words = 'word '.repeat(40);
  const bodies = { short: 'out\n', 'test log': goLog(2000), 'other text': Array.from({ length: 900 }, (_, i) => `${words}${i}`).join('\n') + '\n' };
  for (const [kind, body] of Object.entries(bodies)) for (const [mark, tail = ''] of [['[exit code: 1]'], ['[timed out after 100ms]'], ['[killed by signal: SIGTERM]'], [RED], [RED + '\r\n'], [CUT], [CUT + '\r\n' + RED], [RED, '\r\n[stderr]\n1 failed\n'], [RED, '\r\n\n[output truncated; full output: (unavailable)]']]) {
    const { text } = await shown('pwsh', body + mark + tail, { args: red }), label = `${kind}, ${mark}${tail}: ${text.slice(-300)}`;
    assert.ok(text.endsWith('\n' + mark.trim().replace('\r', '')), label);
    assert.equal(text.split(last(text)).length, 2, 'said once: ' + label);
    assert.match(text, /\[Ignored, not an argument of pwsh: cwd\./, label);
    if (body.length > 20000) assert.match(text, /\n(?:Whole output|The end of the output): C:\\t\\whole\.txt/, label);
    if (tail.includes('stderr') && kind === 'short') assert.match(text, /^out\n\[stderr\]\n1 failed\n\[Ignored/, label);
    const log = events('pwsh', text, red), proof = new GoalProof(); log.forEach(e => proof.observe(e));
    assert.ok(failedCheck(log), 'the gate: ' + label); assert.equal(proof.checked, false, 'the proof: ' + label);
    if (!mark.startsWith('[a program')) assert.ok(shellEnd('pwsh', log[1].data.message), 'the card: ' + label);
  }
  // Nothing is said about a good end, and a line in the middle of an output is no end.
  for (const text of ['fine\n', 'fine', '', `${RED}\nfine`, '[exit code: 1] was the old one']) assert.equal((await shown('pwsh', text, { args: { command: 'x' } })).text, text);
});

test('a red test that prints no line end at its end is red too, in the foreground, beside stderr and in the background', async () => {
  const command = 'node a.test.cjs; $x = 1';
  for (const tail of ['', '\r\n', '\r\n[stderr]\nwarn\n', '\r\n[status: completed, exit code: 0]', '\r\n[stderr]\nwarn\n[status: completed, exit code: 0]']) {
    const job = tail.includes('status'), { text } = await shown(job ? 'job_output' : 'pwsh', '1 failed' + RED + tail, { args: job ? { job_id: 'pwsh-1' } : { command } }), proof = new GoalProof();
    assert.equal(text, '1 failed\n' + (tail.includes('stderr') ? '[stderr]\nwarn\n' : '') + RED + (job ? '\n[status: completed, exit code: 0]' : ''));
    const log = job ? [...events('pwsh', 'started background job pwsh-1', { command }), ...events('job_output', text, { job_id: 'pwsh-1' })] : events('pwsh', text, { command });
    for (const e of log) proof.observe(e);
    assert.equal(proof.checked, false); assert.equal(proof.failed, true); assert.match(failedCheck(log), /ended with exit code 1/);
  }
});

const MOVED = '[still running after 6000ms; moved to background job pwsh-1]\nThe command keeps running in the background. You will be notified when it finishes; read newer output with job_output, stop it with job_kill.';
test('a red test that was read while something it left behind still ran stays red, whatever is read or stopped later', async () => {
  const command = 'Start-Process -NoNewWindow node server.cjs; node a.test.cjs; $x = 1', id = { job_id: 'pwsh-1' }, over = '(no new output)\n[status: completed, exit code: 0]';
  const told = end => [{ type: 'user/message', data: { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: `background job pwsh-1 (pwsh: x) finished [status: ${end}]. Read its output with job_output.` }] } }];
  const verdict = log => { const proof = new GoalProof(); for (const e of log) proof.observe(e); return [failedCheck(log), proof.checked, proof.failed]; };
  const started = events('pwsh', 'started background job pwsh-1', { command }), red = 'a program in this command ended with exit code 1, background job pwsh-1';
  const go = '--- PASS: TestCase (0.00s)\n'.repeat(2000);
  for (const body of ['1 failed', '1 failed\r\n', go]) for (const more of ['', '[stderr]\nwarn\n']) {
    const read = (await shown('job_output', body + RED + '\r\n' + more + '[status: running]', { args: { ...id, timeoutMs: 5 } })).text, moved = (await shown('pwsh', body + RED + '\r\n' + more + MOVED, { args: { command, cwd: '.' } })).text;
    assert.ok(read.endsWith(`\n${RED}\n[status: running]`), read.slice(-300)); assert.ok(moved.endsWith(`\n${RED}\n${MOVED}`), moved.slice(-500));
    for (const first of [[...started, ...events('job_output', read, id)], events('pwsh', moved, { command })]) {
      for (const later of [[], events('job_output', over, id), told('completed, exit code: 0'), [...told('completed, exit code: 0'), ...events('job_output', over, id)], told('killed, signal: SIGTERM')]) assert.deepEqual(verdict([...first, ...later]), [red, false, true]);
      assert.deepEqual(verdict([...first, ...events('pwsh', '# pass 3', { command: 'node --test' }), ...events('job_output', over, id)]), [null, false, true], 'a newer run of all tests goes on, and the red one is named still'); assert.deepEqual(verdict([...first, ...events('pwsh', '# pass 1', { command: 'node a.test.cjs' }), ...events('job_output', over, id)]).slice(0, 1).concat(verdict([...first, ...events('pwsh', '# pass 1', { command: 'node a.test.cjs' })])[2]), [null, false], 'the same test');
      assert.equal(verdict([...first, ...events('write', 'ok', { file_path: 'a.js', content: 'x' }), ...events('job_output', over, id)])[0], null, 'it ran on the old files');
    }
  }
  // What says nothing yet: a command that is still at work, also when a program in it printed such a line.
  for (const body of ['1 of 3 done', '[exit code: 1]', RED + '\nstill at work']) for (const log of [[...started, ...events('job_output', body + '\n[status: running]', id)], events('pwsh', body + '\n' + MOVED, { command })])
    assert.deepEqual(verdict(log), [null, false, false], body);
  assert.deepEqual(verdict([...events('pwsh', 'started background job pwsh-1', { command: 'node server.mjs; $x = 1' }), ...events('job_output', RED + '\n[status: running]', id)]), [null, false, false], 'no check: the claim is not refused, and it is no fact about one');
  assert.equal((await shown('pwsh', 'out\n' + MOVED, { args: { command } })).text, 'out\n' + MOVED);
});

test('a red test stays red when a program that it left behind prints after the line of the shell, before its line end too', async () => {
  const command = 'Start-Process -NoNewWindow node server.cjs; node a.test.cjs; $x = 1', id = { job_id: 'pwsh-1' }, get = 'GET /health 200\n', NL = '\r\n';
  for (const front of ['1 failed\n', '1 failed', get, '']) for (const [after, rows] of [[NL + get, get], [NL + get.repeat(400), get.repeat(400)], [NL + 'GET /', 'GET /'], [NL + 'step 1\rstep 2', 'step 2'], [get + NL + get, get + get], [get.repeat(5) + NL, get.repeat(5)], ['GET\r\n' + NL, 'GET\r\n']]) for (const err of ['', '[stderr]\nwarn\n'])
    for (const end of ['', '[status: running]', '[status: completed, exit code: 0]', MOVED]) {
      const job = end.startsWith('[status'), raw = front + RED + after + (after.endsWith('\n') || !(err + end) ? '' : '\n') + err + end, label = JSON.stringify(raw.slice(0, 200) + end);
      const { text } = await shown(job ? 'job_output' : 'pwsh', raw, { args: job ? id : { command } }), proof = new GoalProof();
      const log = job ? [...events('pwsh', 'started background job pwsh-1', { command }), ...events('job_output', text, id)] : events('pwsh', text, { command }); for (const e of log) proof.observe(e);
      assert.match(failedCheck(log) ?? '', /ended with exit code 1/, label); assert.deepEqual([proof.checked, proof.failed], [false, true], label);
      assert.ok(text.endsWith(RED + (end && '\n' + end)), label); assert.equal(text.split(RED).length, 2, label);
      if (rows.length < 100 && front.endsWith('\n')) assert.ok(text.startsWith(front + rows.trimEnd()) || text.startsWith(front.trimEnd() + '\n' + rows.trimEnd()), label + ' gives ' + text);
    }
});

test('the end of a background command says the red program also when something it left behind printed after it', () => {
  const jobs = { settle: (job, outcome) => outcome }, GET = 'GET /health 200\n'; apply({ get() {}, tools: { register() {} }, inject: (_, start) => start({ jobs, on() {} }) });
  const detail = (...chunks) => jobs.settle({ ring: { readFrom: () => ({ chunks: chunks.map(([text, channel]) => ({ text, channel })) }) } }, { status: 'completed', detail: 'exit code: 0' }).detail, red = 'exit code: 0; ' + RED.slice(1, -1);
  for (const more of [[], [[GET]], [[GET.repeat(500)]], Array(40).fill([GET]), [['warn\n', 'stderr'], [GET]]]) assert.equal(detail(['1 failed\n'], [RED], ['\r\n'], ...more), red);
  for (const chunks of [[[GET]], [[RED + '\n' + GET]], [['ok\n'], [RED + '\r\n', 'stderr']]]) assert.equal(detail(...chunks), 'exit code: 0');
});

test('the list of the background commands says how each one ended', async () => {
  const value = [{ id: 'pwsh-1', kind: 'pwsh', label: 'npm run build', status: 'completed', detail: 'exit code: 7' }, { id: 'pwsh-2', kind: 'pwsh', label: 'npm run dev', status: 'running' }];
  const text = value.map(j => `${j.id} [pwsh] ${j.status} \u2014 ${j.label}`).join('\n');
  assert.equal((await shown('job_list', text, { value })).text, text.replace('completed', 'completed, exit code: 7'));
  assert.equal((await shown('job_list', '(no background jobs)', { value: [] })).text, '(no background jobs)');
});

test('of several lines of the shell the last one is the end, and one that stands before it stays where it is', () => {
  const old = RED.replace('code 1', 'code 7');
  for (const line of [old, CUT]) for (const [tail, rest] of [['\r\n' + 'GET /\n', '\nGET /'], ['', '']]) assert.deepEqual(splitEnd('a\n' + line + '\r\nb\n' + RED + tail), { body: 'a\n' + line + '\r\nb' + rest, end: '\n' + RED });
  assert.deepEqual(splitEnd('a\n' + CUT + '\r\n' + RED + '\r\nGET /\n'), { body: 'a\nGET /', end: '\n' + CUT + '\n' + RED });
});

test('a line of the shell that a program only printed before [stderr] is no end of a command', async () => {
  const command = 'node --test a.test.mjs', stderr = { text: '' };
  for (const [out, gate] of [['see ' + RED + '\n[stderr]\nnote', null], ['see ' + RED + '\n[stderr]\n' + goLog(2000).replace('--- FAIL', '--- PASS') + 'all good\n', null], ['see ' + RED + '\n[stderr]\nnote\n1 failed' + RED + '\r\n', RED.slice(1, -1)]]) {
    const { text } = await shown('pwsh', out, { args: { command }, value: { kind: 'foreground', stdout: { text: out }, stderr } });
    assert.equal(failedCheck(events('pwsh', text, { command })), gate);
    const read = (await shown('job_output', out + '\n[status: completed, exit code: 0]', { args: { job_id: 'j' } })).text;
    assert.equal(failedCheck([...events('pwsh', 'started background job j', { command }), ...events('job_output', read, { job_id: 'j' })]), gate && gate + ', background job j'); if (!gate) assert.match(text, /^(?:Test log preview[^]*\n1 \| )?see \[a program in this command ended with exit code 1\]\n/);
  }
});

/** What models write in bash. PLAIN: its end is known, and a red npm test ends it badly. SEEN: that ends badly too, but the app does not count on it. LOST: the command ends well all the same. */
const PLAIN = ['npm test \\\n  --silent', 'npm test \\\r\n  --silent', 'npm test\n# all tests; then more', 'npm test # don\'t; stop', 'npm test && git status', 'npm test -- "a|b;c&d"', "npm test -- 'a|b'", 'npm test -- a\\;b', 'cd . && npm test 2>&1', 'CI=1 npm test'];
const SEEN = ['npm test; exit $?', 'npm test; exit "$?"', 'npm test 2>&1 | tail -20; exit ${PIPESTATUS[0]}', "cat > run.sh <<'EOF'\nnpm test\nls\nEOF\nnpm test", '(npm test)', '{ npm test; }', 'if [ -d . ]; then npm test; fi',
  'npm test && git status | head -5', 'npm test || exit 1', 'npm test 2>&1 || exit $?; ls', 'npm test &> out.txt', 'npm test >&2', 'set -ue; npm test; ls', 'set -e\nset -o pipefail\nnpm test | tail\nls', 'bash -c "npm test"', "bash -lc 'cd . && npm test'", 'x=$(npm test)', 'npm test -- $(ls)',
  'set -o errexit; npm test; ls', "cat > run.sh <<-'EOF'\n\tnpm test\n\tls\n\tEOF\nnpm test", 'ls | npm test | tail; exit ${PIPESTATUS[1]}', '{ npm test; } | tail; exit ${PIPESTATUS[0]}', '{ npm test || exit 1; }; ls', 'set -e\nfor f in 1 2; do npm test; done 2>&1\nls', 'npm test && (ls; pwd)', 'if [ -d . ]; then npm test && ls; else ls; fi', 'npm test; exit 1',
  'x="$(npm test)"', 'x=`npm test`', 'eval "npm test"', 'bash --login -c "npm test"', 'find . -maxdepth 0 -exec npm test {} +', 'set -e\n(\n  npm test\n  ls\n)\nls', "git commit -m 'npm test; ok'; npm test",
  'cd . && set -e && npm test; ls', 'set -e; cd . && set -e; npm test; ls', 'set -e; (npm test && ls); pwd', 'bash -c "npm test -- \\"a;b\\""', 'npm test -- $((1+1))', 'x=$((1+1)); npm test', 'set -e; (set +e); npm test; ls', 'until false; do npm test || exit 1; done'];
const LOST = ['npm test & echo started', 'npm test &', 'npm test &\nsleep 0', 'npm test |& tail -5', 'bash -c "npm test; ls"', "sh -c 'npm test | tail -5'", 'npm test; set -e; ls', 'set -e; set +e; npm test; ls', 'set -e; npm test && ls; pwd', 'set -e; if npm test; then ls; fi; pwd', 'set -eo pipefail; npm test || echo red', 'pipefail=1; npm test | tail', '! npm test', 'echo "$(npm test)"', 'npm test && echo OK || echo FAIL', 'npm test \\\n  --silent; ls', "cat > run.sh <<'EOF'\nnpm test\nEOF", '(npm test; ls)', 'npm test | tail; exit $?', 'ls && npm test | tail',
  // a group, an if, a loop: what stands behind its closing sign takes its end
  '{ npm test; } | tail -5', '(\n  npm test\n) | tail -5', 'if [ -d . ]; then npm test; fi | tail -5', '{ npm test; } &', 'set -e; { npm test; } || ls', 'set -e\nfor f in 1 2; do npm test; done 2>&1 | tail', 'npm test || exit 1 &', 'if false; then set -e; fi; npm test; ls', 'case a in a) npm test ;; esac | tail',
  // only the group ends
  '(\n  npm test || exit 1\n)\nls', '(\n  npm test\n  exit $?\n)\nls', '(\n  set -e\n  npm test\n)\nls', 'set -e\nrun() {\n  npm test\n}\nrun || ls', 'set -e; { npm test && ls; }; pwd',
  // a shell or a program that gets the check
  'bash --login -c "npm test; ls"', 'bash -o pipefail -c "npm test; ls"', 'bash -c "cd \\".\\"; npm test; ls"', "bash -c $'npm test\\nls'", 'eval "npm test; ls"', 'bash <<EOF\nset -e\nnpm test\nEOF\nls', 'find . -maxdepth 0 -exec npm test \\;', 'echo "npm test; ls" | bash',
  'echo `npm test`', 'echo "`npm test`"', 'echo "$(cd .; npm test)"', 'cat <(npm test)', 'export X=$(npm test)', 'npm test | tail || exit ${PIPESTATUS[0]}', 'npm test | tail; exit ${PIPESTATUS[1]}', 'npm test | tail; ls; exit ${PIPESTATUS[0]}', "trap 'exit 0' EXIT; npm test", 'set -- -e; npm test; ls',
  'npm test; exit 1 || ls &', 'bash <<EOF\nnpm test\nls\nEOF\nnode --check ok.mjs', 'if false; then set -e; else npm test; ls; fi', 'set -e | ls; npm test; ls',
  // set -e and pipefail that do not hold for certain, or no longer
  '[ -n "" ] && set -e\nnpm test\nls', '[ -n "" ] && set -o pipefail; npm test 2>&1 | tail', 'false && set -e && pwd; npm test; ls', 'set -e; cd . && set +e; npm test; ls', 'set -e; { set +e; }; npm test; ls', 'set -e; false || set +e; npm test; ls', 'set -o pipefail | ls; npm test | tail', 'set -eo pipefail; false || set +o pipefail; npm test | tail; ls',
  'set -e; if { npm test; ls; }; then pwd; fi; pwd', 'set -e; ! { npm test; ls; }; pwd', 'npm test || exit 1 | tee x', 'true || set -e; npm test; ls', 'run() { npm test; }\nrun; echo done', 'coproc npm test', 'echo y | find . -maxdepth 0 -ok npm test \\;'];

test('the real bash says the same: a red test in such a command ends badly, or the command counts as one that hides it', { skip: process.platform === 'win32' && 'no bash on Windows' }, t => {
  const dir = mkdtempSync(join(tmpdir(), 'bash-end-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, 'npm'), '#!/bin/sh\necho "1 failed"; exit 1\n', { mode: 0o755 }); writeFileSync(join(dir, 'ok.mjs'), ''); const env = { ...process.env, PATH: dir + delimiter + process.env.PATH };
  // Stock macOS ships GNU bash 3.2, where Bash 4+ syntax (`|&`, `coproc`) is a syntax error rather than running; hidesEnd() still tests them below.
  const bashMajor = Number(spawnSync('bash', ['-c', 'echo "${BASH_VERSINFO[0]}"'], { encoding: 'utf8' }).stdout.trim()) || 0;
  const bash4Only = /(?:^|\s)coproc\b|\|&/;
  for (const [list, good] of [[PLAIN, false], [SEEN, false], [LOST, true]]) for (const c of list) {
    if (bashMajor < 4 && bash4Only.test(c)) continue;
    assert.equal(spawnSync('bash', ['-c', c], { cwd: dir, env, timeout: 20_000 }).status === 0, good, c);
  }
});

test('bash hides the exit code of a check in front of another command: nobody calls it green, and what was red before stays red', () => {
  const plain = ['npm test', 'cd app && npm test && git status', 'ls; pwd', 'cat in.txt | grep x', ...PLAIN];
  const hidden = [...LOST, ...SEEN, 'cd app; npm test', 'npm test; ls', 'npm test\nls', 'npm test 2>&1 | tail -20', 'npm test; echo "ended with $?"', 'npm test || exit 0', 'cat in.txt | node a.test.cjs'];
  for (const c of plain) assert.equal(hidesEnd('bash', c), false, c);
  for (const c of hidden) {
    assert.equal(hidesEnd('bash', c), true, c);
    const id = { job_id: 'bash-1' }, front = events('bash', '1 failed', { command: c }), back = [...events('bash', 'started background job bash-1', { command: c }), ...events('job_output', '1 failed\n[status: completed, exit code: 0]', id)], before = events('bash', '1 failed\n[exit code: 1]', { command: 'npm test' });
    for (const log of [front, back]) {
      const proof = new GoalProof(); for (const e of log) proof.observe(e); assert.equal(proof.checked, false, c);
      assert.equal(failedCheck(log), null, c); assert.equal(failedCheck([...before, ...log]), 'exit code: 1', c);
      const later = new GoalProof(); for (const e of [...before, ...log]) later.observe(e); assert.equal(later.checked, false, 'red before: ' + c);
      assert.equal(failedCheck([...before, ...log, ...events('bash', '# pass 3', { command: 'npm test' })]), null, 'a plain run counts');
    }
  }
});

test('PowerShell forgets a red program when another one ends well behind it: the goal is not complete, and what was red before stays red', () => {
  const kept = ['npm test', 'node --test `\n  a.test.mjs `\r\n  b.test.mjs', 'npm test\n# run (npm) again; git', 'npm test # git; status', 'npm test -- "a;git b"', 'npm test 2>&1', "& 'C:\\my app\\node.exe' --test", 'git status; ls'];
  const lost = ['cd app; npm test', 'npm test; ls', 'npm test 2>&1 | Select-Object -Last 20', 'npm run build; if ($?) { npm test }', 'foreach ($t in dir) { npm test }', 'Start-Job { npm test } | Wait-Job', '$r = npm test', 'node b.test.cjs; node -p 1', 'node b.test.cjs > log.txt; node -p 1', 'npm test\ngit status', '$r = node b.test.cjs; node -p 1', 'npm test 2>&1 | findstr fail', 'npm test; & "C:\\Program Files\\x.exe" -v', 'npm test; $v = git log -1', 'npm test; if ($true) { git add . }', 'npm test; .\\next.ps1', 'npm test 2>&1 | tail -20', 'node --test `\n  a.test.mjs; git status', 'bash -c "npm test; ls"', "Set-Content run.ps1 @'\nnpm test\n'@"];
  const before = events('pwsh', '1 failed\n[exit code: 1]', { command: 'npm test' });
  for (const c of kept) assert.equal(hidesEnd('pwsh', c), false, c);
  for (const command of lost) for (const log of [events('pwsh', '1 failed\n1', { command }), [...events('pwsh', 'started background job j', { command }), ...events('job_output', '1 failed\n1\n[status: completed, exit code: 0]', { job_id: 'j' })]]) {
    const proof = new GoalProof(); for (const e of log) proof.observe(e); assert.equal(proof.checked, false, command);
    assert.equal(failedCheck([...before, ...log]), 'exit code: 1', command); assert.equal(failedCheck([...before, ...log, ...events('pwsh', '# pass 3', { command: 'npm test' })]), null, 'a plain run counts');
  }
});

test('a text with many names in backticks, quotes or options behind git, echo or cat is read at once: the host waits for it', () => {
  // In a process of its own: a reading that tries every way would never end.
  const line = 'After git add the hook runs one of ' + Array.from({ length: 40 }, (_, i) => '`name' + i + '`').join(', ') + '.', commands = [`patch -p1 <<'EOF'\n--- a/README.md\n+++ b/README.md\n@@ -1 +1,2 @@\n # Shop\n+${line}\nEOF`, `cat > README.md <<\\EOF\n${line}\nEOF`, `cat > README.md <<'EOF'\n${line}\n`, `python3 - <<'PY'\nPath('a.md').write_text('''Don't edit.\n${line}\n''')\nPY`];
  for (const front of ['npm test; echo ', 'cat ', 'git add ', 'git ', 'git -c ', '"a\\git" ', 'git commit -m ']) for (const c of ['`a` ', '\\` ', '\\', '`', '"a" ', '"', "'", '-c ', '--a ', '--a="b" ', '-c a="b" ', '# ', '< ', '<<A ', '$(', '/', '"a/', 'git ']) commands.push(front + c.repeat(1000));
  const code = `import { readFileSync } from 'node:fs'; const { GoalProof, hidesEnd } = await import(${JSON.stringify(new URL('../server/agent/goal-proof.mjs', import.meta.url).href)});
    for (const command of JSON.parse(readFileSync(0, 'utf8'))) for (const name of ['bash', 'pwsh']) { const start = process.cpuUsage(), proof = new GoalProof(); hidesEnd(name, command); for (const e of [{ type: 'tool/call', data: { callId: 'c', name, arguments: { command } } }, { type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text: 'ok' }] } } }]) proof.observe(e); proof.said; const ms = process.cpuUsage(start).user / 1000; if (ms > 1000) { console.log(name, Math.round(ms) + ' ms', command.slice(0, 60)); process.exit(1); } }`;
  const r = spawnSync(process.execPath, ['--input-type=module', '-e', code], { input: JSON.stringify(commands), encoding: 'utf8', timeout: 60_000 }); assert.equal(r.status, 0, r.error?.code + ' ' + r.stdout + r.stderr);
});

test('a commit, a pull request or a line that speaks of a check is no check: red stays red, and green is only as old as what ran after it', () => {
  const said = (name, ...log) => { const proof = new GoalProof(); for (const [command, text] of log) for (const e of events(name, text, { command })) proof.observe(e); return proof.closing.replace('The assistant says the goal is done. ', ''); }, green = ['npm test', '# pass 3'], red = ['npm test', '1 failed\n[exit code: 1]'];
  const here = "<<'EOF'\nFix the 5\" table (total)\n\nnpm test is green; it's done\nEOF", PASSED = '“npm test” ended without an error. The assistant changed nothing after it.', CHANGED = '“npm test” ended without an error. “X” ran after it.', RED_ONE = '“npm test” failed and was not run again.';
  for (const [name, c, look] of [['bash', 'git add -A && git commit -m "$(cat ' + here + '\n)"'], ['bash', 'gh pr create --title x --body "Checked with npm test; all green"'], ['bash', 'git commit -m "Say that \\`npm test\\` is green"'], ['bash', 'gh pr create --title x --body "Run \\`npm test\\` first"'], ['bash', 'cd app && git commit -m "npm test; ok" && git push'], ['bash', 'git log --oneline | head -3 # npm test', true], ['bash', 'echo "now: npm test; then more"', true], ['bash', 'grep -rn "npm test" . | head', true],
    ['pwsh', "git commit -m @'\nFix\n\nnpm test is green; ok\n'@"], ['pwsh', 'git commit -m "npm test; ok"; git push'], ['pwsh', 'git log -1 # npm test', true], ['pwsh', 'Write-Host "npm test; ok"', true]]) {
    assert.equal(said(name, green, [c, 'ok']).replace(/“(?!npm test” ended)[^]*” ran/, '“X” ran'), look ? PASSED : CHANGED, 'green before: ' + c); assert.equal(said(name, red, [c, 'ok']), RED_ONE, 'red before: ' + c); assert.equal(said(name, [c, 'ok']), 'Nothing checked it.', 'alone: ' + c);
  }
  // Another way to call git, or another program that gets the words: they never take the red test back.
  for (const [name, c] of [['bash', 'git -C "my app" commit -m "npm test; ok"'], ['bash', 'git --no-pager -c user.name="A B" commit -m "npm test; ok"'], ['bash', '/usr/bin/git commit -m "npm test; ok"'], ['bash', 'glab mr create --description "npm test; ok"'], ['bash', 'curl -d "npm test; ok" http://127.0.0.1:1/'], ['pwsh', 'git -C "C:\\my app" commit -m "npm test; ok"'], ['pwsh', 'git.exe commit -m "npm test; ok"'], ['pwsh', '& "C:\\Program Files\\Git\\bin\\git.exe" commit -m "npm test; ok"'], ['bash', "python3 -c \"import os; os.system('npm test')\""], ['bash', 'git commit -m "\\\\`npm test`"']])
    for (const text of ['ok', '1 failed']) { assert.doesNotMatch(said(name, red, [c, text]), /complete/, c); assert.doesNotMatch(said(name, [c, text]), /complete/, c); }
  // What runs inside of such a text, or gets it as a command, is no text.
  for (const c of ['echo "$(npm test)"', 'echo "`npm test`"', 'cat <<EOF | bash\nnpm test\nls\nEOF', 'git commit -m "$(npm test)"', 'echo "npm test; ls" | bash', 'bash <<EOF\nnpm test\nls\nEOF', "python3 - <<'EOF'\nimport os; os.system('npm test')\nEOF", 'git commit -m "npm test; ok"; npm test; ls']) { assert.match(said('bash', green, [c, 'ok']), /^How “.*” ended is not known\.$/, c); assert.match(said('bash', green, [c, '1 failed']), /^“.*” ended without an error, but its output speaks of a failure\.$/, c); }
  // A test program that another one starts: nobody knows its end, whatever it prints.
  for (const [name, c] of [['pwsh', 'foreach ($t in "b","ok") { node "$t.test.cjs" }'], ['pwsh', 'Get-ChildItem *.test.cjs | ForEach-Object { node --test $_.FullName }'], ['pwsh', 'Start-Process node -ArgumentList "b.test.cjs" -Wait -NoNewWindow'], ['pwsh', 'Start-Job { node b.test.cjs } | Wait-Job | Receive-Job'], ['bash', "find . -name '*.test.cjs' -exec node --test {} \\;"], ['bash', 'cat <(node b.test.cjs)'], ['bash', 'x=$(npm test)']])
    for (const text of ['1 failed\n1 passed', '1 passed']) assert.doesNotMatch(said(name, [c, text]), /complete/, c);
});

test('a green check over several lines counts, one with a "|" in a quoted name too, and grep that finds nothing is no red test', () => {
  for (const [name, to] of [['bash', '\\'], ['pwsh', '`']]) {
    const command = `node --test ${to}\n  a.test.mjs ${to}\n  b.test.mjs`, red = events(name, '1 failed\n[exit code: 1]', { command }), run = events(name, '# pass 3', { command: 'node --test a.test.mjs b.test.mjs' });
    const said = (...log) => { const proof = new GoalProof(tmpdir()); for (const e of log) proof.observe(e); return [proof.checked, proof.failed]; };
    assert.deepEqual(said(...run, ...red), [false, true], name); assert.deepEqual(said(...red, ...run), [true, false], name); assert.equal(failedCheck([...red, ...run]), null);
    assert.deepEqual(said(...events(name, '# pass 3', { command: 'node --test --test-name-pattern "a|b"' })), [true, false], name);
    assert.deepEqual(said(...events(name, '1 failed\n[exit code: 1]', { command: 'node --test --test-name-pattern "a|b"' })), [false, true], name);
  }
  const proof = new GoalProof(); for (const e of events('bash', '[exit code: 1]', { command: 'npm test | grep fail' })) proof.observe(e); assert.deepEqual([proof.checked, proof.failed], [false, false], 'grep found nothing');
});

test('reading the end takes no long time, whatever a program prints', () => {
  for (const [kind, text] of [['lines', (RED + '\n').repeat(10000)], ['one row', '[a program in this command '.repeat(15000)], ['empty lines', RED + '\n'.repeat(200000) + 'x'], ['lines of PowerShell', (RED + '\r\n').repeat(38000)], ['words behind it', (RED + 'x').repeat(38000)], ['rows behind it', (RED + 'x\n').repeat(38000)]]) {
    const start = process.cpuUsage(); splitEnd(text); const { user } = process.cpuUsage(start);
    assert.ok(user < 2e6, kind + ': ' + Math.round(user / 1000) + ' ms');
  }
});

// The Harness shortens what is above 12,500 tokens and puts its own line behind it. A result that this plugin made must stay below that.
test('a red test stays red when its output fills the largest budget', { skip: !process.env.STRATA_HARNESS_DIR }, async () => {
  const policy = await import(pathToFileURL(join(process.env.STRATA_HARNESS_DIR, 'node_modules/@deepseek-ai/dsh-spill-policy/lib/index.js')));
  let spill; policy.apply({ on: (event, fn) => { if (event === 'tools/post-execute') spill = fn; }, get: () => ({ saveText: async () => ({ locator: 'C:\\t\\w.txt', retrievalHint: 'Read it.' }) }), logger: { warn: m => assert.fail(m) } }, { maxInlineTokens: 12500 });
  const odd = Object.fromEntries(Array.from({ length: 40 }, (_, i) => ['argument' + i, 1]));
  for (const args of [{}, { cwd: '.' }, odd]) for (let size = 48000; size <= 51000; size += 100) for (const mark of ['[exit code: 1]', RED + '\r\n[stderr]\nwarn']) {
    const { text } = await shown('pwsh', 'some words in a row of the output\n'.repeat(1600).slice(0, size) + '\n' + mark, { args: { command: 'npm test', ...args }, window: 131072, after: (exec, result, decision) => spill(exec, result, async () => decision) });
    assert.match(last(text), /^\[(?:exit code: 1|a program in this command ended with exit code 1)\]$/, size + ' ' + Object.keys(args).length);
  }
});

test('the preview at the request keeps the closing line last and without a number', () => {
  const call = { id: 'c', type: 'tool-call', name: 'pwsh', arguments: '{}' }, text = goLog(1000) + '[exit code: 1]';
  const out = projectResults({ sessionId: 's', tools: [{ name: 'pwsh' }, { name: 'result_range' }], messages: [{ role: 'assistant', content: [call] }, { id: 'm', role: 'tool', toolCallId: 'c', content: [{ type: 'text', text }] }] }).messages.at(-1).content[0].text;
  assert.match(out, /^Test log preview/); assert.match(out, /result_range with ref="[0-9a-f]{20}"[^\n]*\n\[exit code: 1\]$/);
});

test('waiting for a silent build stays waiting when the call also has the time limit of the other tool', async () => {
  const guard = new ProgressGuard(), args = { job_id: 'j', wait: true, timeout_ms: 1500, timeoutMs: 1500 };
  const { text } = await shown('job_output', '(no new output)\n[status: running]', { args });
  assert.match(text, /^\(no new output\)\n\[Ignored, not an argument of job_output: timeoutMs\.[^\n]*\]\n\[status: running\]$/);
  for (let i = 0; i < 12; i++) { for (const e of events('job_output', text, args)) guard.observe(e); assert.equal(guard.observe({ type: 'step/end' }), null, 'wait ' + (i + 1)); }
});

test('a background test in front of another command proves nothing, and is red when the shell says so', async () => {
  const command = 'node --test a.test.mjs; Get-Date';
  for (const [body, failed] of [['ok\n', false], [`out\n${RED}\r\n`, true], [`out\n${RED}\r\n[stderr]\n1 failed\n`, true]]) {
    const { text } = await shown('job_output', body + '[status: completed, exit code: 0]', { args: { job_id: 'pwsh-1' } }), proof = new GoalProof();
    for (const e of [...events('pwsh', 'started background job pwsh-1', { command }), ...events('job_output', text, { job_id: 'pwsh-1' })]) proof.observe(e);
    assert.equal(last(text), '[status: completed, exit code: 0]'); assert.deepEqual([proof.checked, proof.failed], [false, failed], text);
  }
});

test('a background test that Select-Object stopped has no known end, as in the foreground', () => {
  const command = 'node --test | Select-Object -First 1', id = { job_id: 'pwsh-1' }, said = (...log) => { const proof = new GoalProof(); for (const e of log) proof.observe(e); return proof.closing; };
  const front = said(...events('pwsh', '1\n' + CUT, { command })); assert.match(front, /How “node --test \| Select-Object -First 1” ended is not known\.$/);
  for (const status of ['running', 'completed, exit code: 0']) {
    const log = [...events('pwsh', 'started background job pwsh-1', { command }), ...events('job_output', '1\n' + CUT + '\n[status: ' + status + ']', id)];
    assert.equal(said(...log), front); assert.match(failedCheck(log), /is not known/, 'the gate refuses the claim');
    const told = { type: 'user/message', data: { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: 'background job pwsh-1 (pwsh: x) finished [status: completed, exit code: 0; ' + CUT.slice(1) + '. Read its output with job_output.' }] } };
    assert.equal(said(...log.slice(0, 2), told), front, 'the notice alone');
  }
});

test('no note about arguments when nothing ran or when the arguments are a list', async () => {
  const refused = 'Error: Nothing was run. pwsh has no argument timeout_ms.';
  assert.equal((await shown('pwsh', refused, { args: { command: 'x', timeout_ms: 5 }, ran: false })).text, refused);
  for (const name of ['write', 'glob', 'job_output', 'pwsh']) for (const args of [['a', 'b'], null, 'x', 5]) assert.equal((await shown(name, 'Error: wrong', { args })).text, 'Error: wrong');
});

const HINT = '. Use read with offset/limit, or grep this path to search within it.', NUMBERS = ' Above is only the end of the output: its line numbers are not those of the file, and an earlier failure stands only in the file.';
const OUT = 'C:\\t\\dsh-subprocess-1-1-ab-stdout.log', ERR = 'C:\\t\\dsh-subprocess-1-2-cd-stderr.log', TXT = 'C:\\t\\whole.txt. Read it.';
const placeOf = async (name, text, more) => { const r = await shown(name, text, more); return [r.text.split('\n').findLast(l => /^(?:Whole|The (?:end|whole)) /.test(l)), ...r.saved]; };

test('above 1 MB the file of the shell is named, and a stream that has no file is saved', async () => {
  const row = 'one row\n'.repeat(4000), long = Array.from({ length: 4000 }, (_, i) => i === 2000 ? 'cart.rs:88: mismatched NEEDLE' : 'warning ' + i).join('\n') + '\n';
  // Text and value as the shell tools of the Harness make them.
  const run = (stdout, stderr = { text: '' }) => {
    const part = s => s.text + (s.truncated ? `\n[output truncated; full output: ${s.spillPath ?? '(unavailable)'}]` : ''), out = part(stdout), err = part(stderr);
    return placeOf('pwsh', out + (err && (out.endsWith('\n') || !out ? '' : '\n') + '[stderr]\n' + err) + '\n[exit code: 1]', { value: { kind: 'foreground', stdout, stderr } });
  };
  const cut = (text, spillPath) => ({ text, truncated: true, spillPath });
  assert.deepEqual(await run(cut(row, OUT)), ['Whole output: ' + OUT + HINT]);
  assert.deepEqual(await run(cut(row, OUT), cut(row, ERR)), [`Whole output: ${OUT} and ${ERR}${HINT}`]);
  assert.deepEqual(await run(cut(row, OUT), { text: 'one line\n' }), ['Whole stdout: ' + OUT + HINT], 'a short stderr stands in the result');
  assert.deepEqual(await run(cut(row, OUT), { text: long }), [`Whole stdout: ${OUT}. Whole stderr: ${TXT}`, long]);
  assert.deepEqual(await run({ text: long }, cut(row, ERR)), [`Whole stderr: ${ERR}. Whole stdout: ${TXT}`, long]);
  assert.deepEqual(await run(cut(row, OUT), { text: 'step 1\rstep 2\rstep 3\n' + long }), [`Whole stdout: ${OUT}. Whole stderr: ${TXT}`, 'step 3\n' + long], 'a line that was drawn again is saved once');
  assert.match((await placeOf('pwsh', row + '[stderr]\n' + long, { full: true, value: { stdout: cut(row, OUT), stderr: { text: long } } }))[0], /^Whole stdout: C:\\t\\dsh-subprocess-1-1-ab-stdout\.log\. The whole stderr could not be saved\. Use read /, 'a full disk');
  assert.deepEqual(await run({ text: RED + '\r\n' }, cut(row, ERR)), ['Whole stderr: ' + ERR + HINT], 'the line of the shell is no output');
  assert.deepEqual(await run(cut(long), cut(row, ERR)), [`Whole stderr: ${ERR}. The end of the stdout: ${TXT}`, long], 'the shell could not keep a file of stdout');
  assert.equal((await run(cut(row)))[0], 'The end of the output: ' + TXT);
  assert.deepEqual(await run({ text: row }), ['Whole output: ' + TXT, row]);
  assert.equal((await run(cut(goLog(2000), OUT)))[0], 'Whole output: ' + OUT + HINT + NUMBERS, 'the numbers of a preview are not those of the file');
  assert.equal((await run({ text: goLog(2000) }))[0], 'Whole output: ' + TXT);
  // A job tells its files itself.
  const asked = [], jobs = spillPaths => ({ get: (...a) => { asked.push(a); return { output: { spillPaths } }; } }), dropped = '[some output was dropped from memory; full output: x]\n[status: completed]';
  const job = (text, spillPaths) => placeOf('job_output', text + dropped, { value: { text, job: { id: 'pwsh-1' } }, jobs: jobs(spillPaths) });
  assert.deepEqual(await job(row, [OUT]), ['Whole output: ' + OUT + HINT]);
  assert.deepEqual(await job(`${row}[stderr]\n${row}`, [OUT, ERR]), [`Whole output: ${OUT} and ${ERR}${HINT}`]);
  assert.equal((await job(`${row}[stderr]\n${long}`, [OUT]))[0], `Whole stdout: ${OUT}. The end of the stderr: ${TXT}`);
  assert.match((await job(`${row}[stderr]\nfirst\n[stderr]\n${long}`, [OUT]))[1], /^first\n/, 'a stream that prints such a mark itself loses nothing');
  assert.match((await job(`${long}[stderr]\nold\n[stderr]\n${row}`, [ERR]))[1], /NEEDLE[^]*\[stderr\]\nold$/);
  assert.equal((await job(row))[0], 'The end of the output: ' + TXT);
  // A job that is read twice: the second text is only what is new, also when nothing was dropped.
  const more = (total, spillPaths) => ({ get: () => ({ output: { total, spillPaths } }) }), again = (total, spillPaths) => placeOf('job_output', row + '[status: completed]', { value: { text: row, job: { id: 'pwsh-1' } }, jobs: more(total, spillPaths) });
  assert.deepEqual(await again(row.length + 50, [OUT]), ['Whole output: ' + OUT + HINT]);
  assert.deepEqual(await again(row.length + 50), ['The end of the output: ' + TXT, row.trimEnd()]);
  assert.deepEqual(await again(row.length, [OUT]), ['Whole output: ' + TXT, row.trimEnd()], 'all of it in one read');
  assert.equal((await placeOf('pwsh', row + MOVED, { value: { kind: 'promoted', jobId: 'pwsh-2', output: row }, jobs: more(row.length + 50) }))[0], 'Whole output: ' + TXT, 'the first read; the command prints on');
  // A command that its time limit moved to the background has no field job, only the id.
  assert.deepEqual(await placeOf('pwsh', row + dropped.split('\n')[0] + '\n' + MOVED, { value: { kind: 'promoted', jobId: 'pwsh-2', output: row }, jobs: jobs([OUT]) }), ['Whole output: ' + OUT + HINT]);
  assert.deepEqual(asked[0], ['pwsh-1', 'a'], 'the job of this chat'); assert.deepEqual(asked.at(-1), ['pwsh-2', 'a']);
});

test('a line that a program prints names no file: it is neither looked for nor called the whole output', async () => {
  const asked = [], real = fs.existsSync; fs.existsSync = p => { asked.push(String(p)); return true; }; syncBuiltinESMExports();
  try {
    for (const file of ['\\\\far.example\\share\\x-stdout.log', OUT]) for (const say of ['output truncated', 'some output was dropped from memory']) {
      const line = `[${say}; full output: ${file}]`, row = 'one row\n'.repeat(3000);
      for (const text of [line + '\n' + row + row, row + line + '\n' + row + 'NEEDLE\n' + row, row + row + line]) {
        assert.deepEqual(await placeOf('pwsh', text + '\n[exit code: 1]', { value: { kind: 'foreground', stdout: { text, truncated: false }, stderr: { text: '', truncated: false } } }), ['Whole output: ' + TXT, text]);
        assert.equal((await placeOf('job_output', text + '\n[status: completed]', { value: { text, job: { id: 'pwsh-1' } }, jobs: { get: () => ({ output: {} }) } }))[1], text);
      }
    }
  } finally { fs.existsSync = real; syncBuiltinESMExports(); }
  assert.deepEqual(asked, []);
});

test('no part of a saved key is left where a long output is cut', async t => {
  const key = 'q7Rt9ZxW2mKp4LsV8nBd'; process.env.STRATA_API_KEY_CUT = key; t.after(() => delete process.env.STRATA_API_KEY_CUT);
  for (let shift = 0; shift < key.length; shift++) {
    const { text } = await shown('pwsh', 'x'.repeat(shift) + key.repeat(3000));
    assert.match(text, /characters omitted/); assert.ok(!text.includes(key.slice(0, 6)) && !text.includes(key.slice(-6)), shift + ': ' + /.{0,30}(?:q7Rt9Z|sV8nBd).{0,30}/.exec(text)?.[0]);
  }
});

test('a diff that does not fit names every file, also when its lines speak of errors, and takes no more room than any other preview', async () => {
  const plain = i => `newPrice(${i}, currency)`, errors = i => i % 2 ? plain(i) : `read(${i}) ?? fail(new Error('no price'))`;
  const short = f => `src/m${f}.ts`, usual = f => `app/host/server/agent/plugins/strata-results-part${f}.mjs`, deep = f => `packages/checkout/src/main/java/com/example/shop/checkout/pricing/PriceCalculator${f}Service.java`;
  const diff = (files, hunks, made, path = short) => Array.from({ length: files }, (_, f) => `diff --git a/${path(f)} b/${path(f)}\nindex 1a2b3c4..5d6e7f8 100644\n--- a/${path(f)}\n+++ b/${path(f)}\n` + Array.from({ length: hunks }, (_, h) =>
    `@@ -${h * 40 + 1},14 +${h * 40 + 1},14 @@ function f${h}()\n` + Array.from({ length: 4 }, (_, i) => `   const context${i} = readValue(${i});\n-  const price${i} = oldPrice(${i});\n+  const price${i} = ${made(i)};`).join('\n')).join('\n')).join('\n') + '\n';
  // The row of a file holds its name once or twice. Behind it comes a change of that file.
  const changed = (text, path, files, label) => { const parts = text.split(/^\d+ \| (?:diff --git a\/\S+ b\/)?(?=(?:src|app|packages)\/\S+$)/m).slice(1);
    assert.deepEqual(parts.map(p => p.split('\n')[0]), Array.from({ length: files }, (_, f) => path(f)), label); if (files * (path(10).length + 60) < 4700) assert.deepEqual(parts.filter(p => !/^\d+ \| [+-]  const /m.test(p)), [], label); };
  for (const made of [plain, errors]) for (const [window, files, hunks] of [[16384, 5, 3], [16384, 9, 4], [16384, 25, 2], [32768, 9, 4], [32768, 12, 5], [131072, 40, 8]]) {
    const { text } = await shown('pwsh', diff(files, hunks, made), { window }), label = `${made.name}, ${files} files at ${window}, ${text.length} characters`;
    changed(text, short, files, label); assert.match(text, /\nWhole output: /);
    assert.ok(text.includes(files + ' files, +' + files * hunks * 4), label); assert.ok(text.length < 5700, label); assert.doesNotMatch(text, /diagnostic lines/);
  }
  for (const [path, window, files, hunks] of [[usual, 32768, 40, 4], [usual, 131072, 40, 4], [usual, 131072, 50, 4], [deep, 32768, 25, 2], [deep, 131072, 25, 4], [deep, 131072, 60, 3]]) {
    const { text } = await shown('pwsh', diff(files, hunks, plain, path), { window }), label = `${path(1)}, ${files} files at ${window}, ${text.length} characters`;
    changed(text, path, files, label); assert.ok(text.length < 700 + Math.max(5400, files * (2 * path(10).length + 30)), label);
  }
  // Too many names for two paths in a row: each file has a row with one path. When the names alone fill the room, some 3,000 characters of changes come on top of them, as far as the window allows.
  for (const [path, window, files] of [[deep, 16384, 30], [usual, 16384, 60], [deep, 32768, 60], [deep, 131072, 250]]) {
    const { text } = await shown('pwsh', diff(files, 2, plain, path), { window }), label = `${path(1)}, ${files} files at ${window}, ${text.length} characters`, named = new Set(text.split('\n').map(l => l.replace(/^\d+ \| /, '')));
    for (let f = 0; f < files; f++) assert.ok(named.has(path(f)), label); assert.ok(text.includes(files + ' files, +' + files * 8), label); assert.ok(text.length < 700 + Math.max(5400, 3000 + files * (path(10).length + 15)), label);
    if (window > 16384) assert.ok((text.match(/^\d+ \| -  const /gm) ?? []).length >= 9, label);
  }
  // Only the names of files may take more room than 5,400 characters.
  const failures = Array.from({ length: 3000 }, (_, i) => i % 40 ? '--- PASS: TestCase' + i : '--- FAIL: TestCase' + i + ' ' + 'word '.repeat(10)).join('\n') + '\n[exit code: 1]', log = (await shown('pwsh', failures, { window: 131072 })).text;
  assert.doesNotMatch(log, /^Test log preview/); assert.match((await shown('pwsh', goLog(3000), { window: 131072 })).text, /^Test log preview[^]{300,5400}$/);
  const whole = diff(5, 3, plain); assert.equal((await shown('pwsh', whole, { window: 32768 })).text, whole);
});

const win = process.platform === 'win32', SHELL = win ? 'pwsh' : 'bash';
const shell = (command, more) => [SHELL, { description: 'Run it', command, ...more }];
const claim = text => ['update_goal', { goal_id: /goal-[0-9a-f-]{36}/.exec(text)?.[0], revision: Number(/"?revision"?\s*[:=]\s*(\d+)/.exec(text)?.[1]), action: 'complete' }];
/** A goal in the real Harness. The model takes one step after the other: a call, or what makes one from the last result. */
async function play(t, files, steps) {
  const dir = mkdtempSync(join(tmpdir(), 'shell-end-')), ws = join(dir, 'ws'), results = []; mkdirSync(ws);
  for (const [name, text] of Object.entries(files)) writeFileSync(join(ws, name), text);
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return res.end(JSON.stringify({ object: 'list', data: [{ id: 'm', object: 'model' }] }));
    const body = JSON.parse(raw), fresh = body.messages.slice(body.messages.findLastIndex(m => m.role === 'assistant') + 1).filter(m => m.role === 'tool').map(m => typeof m.content === 'string' ? m.content : m.content.map(p => p.text ?? '').join(''));
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'x' + results.length, object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    let step = null; if (body.tools?.length) { results.push(...fresh); step = steps.shift(); if (typeof step === 'function') step = await step(fresh.join('\n'), ws); }
    if (step) send({ role: 'assistant', tool_calls: [{ index: 0, id: 'call_' + results.length, type: 'function', function: { name: step[0], arguments: JSON.stringify(step[1]) } }] }); else send({ role: 'assistant', content: 'Finished.' });
    send({}, step ? 'tool_calls' : 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  const agent = createAgentBridge({ dataDir: join(dir, 'profile'), connections: () => [], localInstances: () => [{ id: 'm', label: 'M', modelId: 'm', context: 131072, slots: 1, baseUrl: `http://127.0.0.1:${server.address().port}/v1` }] });
  t.after(async () => { await agent.close(); server.closeAllConnections(); server.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); });
  const frames = [];
  await agent.runTurn({ chatId: 'c', goal: { action: 'create', objective: 'Make the sum right.', maxRounds: 1 }, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) });
  const said = frames.filter(f => f.type === 'delta').map(f => f.text).join('');
  return { results, said };
}

test('the real Harness: a goal with a red test is not complete when the call had an unknown argument or the test printed no line end, and an early failure is found in a long output', { timeout: 90000, skip: !process.env.STRATA_HARNESS_DIR }, async t => {
  const files = {
    'a.test.mjs': "import test from 'node:test';test('sum',()=>{throw new Error('41 is not 42')});",
    'b.test.cjs': "process.stdout.write('1 failed');process.exitCode=1",
    'long.cjs': "const e=[];for(let i=0;i<6000;i++)e.push(i===3000?'src/cart.rs:88: mismatched types':'warning: unused thing number '+i);process.stderr.write(e.join('\\n')+'\\n');const o=[];for(let i=0;i<40000;i++)o.push(i===10000?'--- FAIL: TestCase10000 want 42':'--- PASS: TestCase'+i+' (0.00s) and some words');process.stdout.write(o.join('\\n'));process.exitCode=1",
  };
  const place = (text, name) => new RegExp(`Whole ${name}: (.+?\\.(?:log|txt))\\. `).exec(text)?.[1] ?? 'none'; let long;
  const steps = [['write', { file_path: 'sum.mjs', content: 'export const sum = 41;\n' }], shell('node --test a.test.mjs', { cwd: '.' }), ['get_goal', {}],
    claim, shell(win ? 'node b.test.cjs; $x = 1' : 'node b.test.cjs; x=1'), ['get_goal', {}], claim,
    shell('node long.cjs'), text => ['grep', { pattern: 'want 42', path: place(long = text, 'stdout') }], () => ['grep', { pattern: 'mismatched', path: place(long, 'stderr') }], shell('exit 3', { timeout_ms: 1500 }), ['glob', ['*.mjs']]];
  const { results, said } = await play(t, files, steps);
  assert.equal(last(results[1]), '[exit code: 1]'); assert.ok(results[1].includes(`\n[Ignored, not an argument of ${SHELL}: cwd.`), results[1].slice(-300));
  assert.match(results[3], /^Error: The goal is not complete/); assert.match(results[6], /^Error: The goal is not complete/); assert.doesNotMatch(said, /The goal is complete/);
  // bash does not name the red program. The goal stays open all the same, because of the red test before it.
  assert.equal(results[4].trimEnd(), win ? '1 failed\n' + RED : '1 failed');
  assert.equal(last(results[7]), '[exit code: 1]'); assert.doesNotMatch(results[7], /want 42|mismatched/); assert.match(results[8], /TestCase10000 want 42/); assert.match(results[9], /mismatched types/);
  assert.match(results[10], /^Error: Nothing was run/); assert.doesNotMatch(results[10], /Ignored/);
  assert.match(results[11], /^Error/); assert.doesNotMatch(results[11], /Ignored/);
});

test('the real Harness: a red test beside a program that still runs or prints is no complete goal, and the first line of a long background output is found, in one read and in two', { timeout: 150000, skip: !process.env.STRATA_HARNESS_DIR }, async t => {
  const files = { 'a.test.cjs': "process.stdout.write('1 failed');process.exitCode=1;require('fs').writeFileSync('ran','')", 'server.cjs': 'setTimeout(()=>{},14000)', 'loud.cjs': "setInterval(()=>console.log('GET /health 200'),200);setTimeout(()=>process.exit(),4000)",
    // 850 KB on each stream: neither has a file of the shell, and the job must keep both
    'b.cjs': "const o=['--- FAIL: TestCart NEEDLE'];for(let i=0;i<28000;i++)o.push('--- PASS: TestCase'+i+' (0.00s)');const all=o.join('\\n')+'\\n';process.stdout.write(all);process.stderr.write(all);process.exitCode=1",
    'two.cjs': "const fs=require('fs'),o=['--- FAIL: TestCart NEEDLE'];for(let i=0;i<20000;i++)o.push('--- PASS: TestCase'+i+' (0.00s)');const all=o.join('\\n')+'\\n';process.stdout.write(all,()=>{fs.writeFileSync('half','');const t=setInterval(()=>{if(!fs.existsSync('go'))return;clearInterval(t);process.exitCode=1;process.stdout.write(all.replace('NEEDLE','')+all.replace('NEEDLE',''))},100)})" };
  const job = text => /background job ([\w-]+)/.exec(text)?.[1], wait = id => ['job_output', { job_id: id, wait: true, timeout_ms: 40000 }], find = text => ['grep', { pattern: 'NEEDLE', path: /Whole output: (.+?\.(?:log|txt))\. /.exec(text)?.[1] ?? 'none' }]; let id;
  // The Harness waits 5 seconds for the program that is left. The read falls into that time.
  const look = file => async (text, ws) => { id = job(text); for (let i = 0; i < 300 && !fs.existsSync(join(ws, file)); i++) await new Promise(done => setTimeout(done, 100)); await new Promise(done => setTimeout(done, 1500)); return ['job_output', { job_id: id }]; };
  // Only PowerShell names a red program while something that it left behind still runs: that half is for Windows.
  const beside = win ? [shell('Start-Process -NoNewWindow node server.cjs; node a.test.cjs; $x = 1', { run_in_background: true }), look('ran'), () => wait(id), ['get_goal', {}], claim] : [];
  const steps = [['write', { file_path: 'sum.mjs', content: 'export const sum = 41;\n' }], ...beside,
    shell('node b.cjs', { run_in_background: true }), text => wait(job(text)), find,
    shell('node two.cjs', { run_in_background: true }), look('half'), (_, ws) => { writeFileSync(join(ws, 'go'), ''); return wait(id); }, find,
    ...(win ? [shell('Start-Process -NoNewWindow node loud.cjs; node a.test.cjs; $x = 1'), ['get_goal', {}], claim] : [])];
  const { results, said } = await play(t, files, steps), [long, found, , , second, early, loud, , again] = results.slice(win ? -9 : -6);
  assert.equal(last(long), '[status: completed, exit code: 1]'); assert.match(found, /Found 2 matches[^]*TestCart NEEDLE/);
  assert.equal(last(second), '[status: completed, exit code: 1]'); assert.match(early, /Found 1 match[^]*TestCart NEEDLE/, 'the second read names a file with the first part');
  if (!win) return;
  const [over, , claimed] = results.slice(results.findIndex(r => r.includes(RED)) + 1);
  assert.ok(results.some(r => r.endsWith('1 failed\n' + RED + '\n[status: running]')), 'the red line was read while the command still ran: ' + JSON.stringify(results).slice(0, 1500)); assert.equal(over, '(no new output)\n[status: completed, exit code: 0; a program in this command ended with exit code 1]');
  assert.match(claimed, /^Error: The goal is not complete/); assert.doesNotMatch(said, /The goal is complete/);
  assert.match(loud, /GET \/health 200/); assert.equal(last(loud), RED); assert.match(again, /^Error: The goal is not complete/);
});
