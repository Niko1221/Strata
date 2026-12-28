// "Complete" needs a check that really tested something: a failed check in the background stops it, a run without a test and an emptied test file are no
// proof, and a check that the closed box did not let start is not a failed one. First the readers alone, then the real Harness with a scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { existsSync, globSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { BOX_NOTE, foundNoTest, hidesEnd, saysRed } from '../server/agent/goal-proof.mjs';
import { Proof as GoalProof } from './helpers/goal-rounds.mjs';
import { couldNotRun, failedCheck } from '../server/agent/plugins/strata-gate.mjs';
import { openBridge, skip, until, words } from './helpers/goals-rig.mjs';

let n = 0;
/** A call and its result, as the log of a session holds them. */
const did = (name, args, text = '(no output)', more = {}) => { const callId = `k${++n}`; return [{ type: 'tool/call', data: { callId, name, arguments: args } }, { type: 'tool/result', data: { message: { toolCallId: callId, isError: false, content: [{ type: 'text', text }] }, ...more } }]; };
const sh = (command, text) => did('pwsh', { command }, text), back = (command, id) => sh(command, `started background job ${id}`);
const read = (id, text) => did('job_output', { job_id: id }, text);
const told = (id, code, command = 'x') => [{ type: 'user/message', data: { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: `background job ${id} (pwsh: ${command}) finished [status: completed, exit code: ${code}]. Read its output with job_output.` }] } }];
/** The end of a job as the session notes it at once, before anybody tells the model. */
const over = (id, code, cause = 'producer') => [{ type: 'job/settled', data: { jobId: id, status: 'completed', cause, detail: `exit code: ${code}` } }];
const atOnce = over, write = did('write', { file_path: 'a.js', content: 'x' }), T = 'node --test a.test.mjs';
const proof = (events, root) => { const p = new GoalProof(root); for (const e of events.flat()) p.observe(e); return p; };
const gate = (events, closed) => failedCheck(events.flat(), closed);

test('a check that failed in the background stops "complete" until something newer passed', () => {
  const red = [write, back(T, 'pwsh-1'), told('pwsh-1', 1, T)];
  assert.equal(gate(red), 'exit code: 1, background job pwsh-1');
  assert.equal(gate([write, back(T, 'pwsh-1'), read('pwsh-1', 'not ok 1\n[status: completed, exit code: 1]')]), 'exit code: 1, background job pwsh-1');
  assert.equal(gate([write, sh(T, '[still running after 100ms; moved to background job pwsh-1]\nThe command keeps running in the background.'), told('pwsh-1', 1, T)]), 'exit code: 1, background job pwsh-1');
  assert.match(gate([write, back(T + '; echo end', 'pwsh-1'), told('pwsh-1', 0), read('pwsh-1', 'end\n[a program in this command ended with exit code 1]\n[status: completed, exit code: 0]'), read('pwsh-1', '(no new output)\n[status: completed, exit code: 0]')]), /ended with exit code 1, background/);
  assert.match(gate([write, back(T, 'pwsh-1'), sh('npx tsc'), told('pwsh-1', 1, T)]), /pwsh-1/, 'a good command that ended before it');
  for (const [why, more] of [['a change after it', [write]], ['a good command after it', [sh(T, 'ok')]], ['the same check again, in the background', [back(T, 'pwsh-2'), told('pwsh-2', 0, T)]]]) assert.equal(gate([...red, ...more]), null, why);
  assert.equal(gate([back(T, 'pwsh-1'), write, told('pwsh-1', 1, T)]), null, 'it ran on the old files');
  assert.equal(gate([write, back('node server.mjs', 'pwsh-1'), told('pwsh-1', 1)]), null, 'no check');
  assert.equal(gate([write, back(T, 'pwsh-1'), read('pwsh-1', 'half\n[status: killed, signal: SIGTERM]')]), null, 'ended by the assistant');
  assert.match(gate([write, back(T, 'pwsh-1'), told('pwsh-1', 1, T), read('pwsh-1', 'half\n[status: completed, exit code: 1]'), sh('node --test none/*.mjs', 'ℹ tests 0\nℹ pass 0')]), /pwsh-1/, 'a run without a test takes nothing back');
});

test('a check in the background that ended while the claim was written stops it, although nobody has told its end', () => {
  assert.equal(gate([write, back(T, 'j'), over('j', 1)]), 'exit code: 1, background job j');
  assert.equal(gate([write, back(T, 'j'), sh('Get-Content a.js', 'x'), over('j', 1)]), 'exit code: 1, background job j');
  assert.equal(gate([write, back(T, 'j'), over('j', 1), sh(T, 'ok'), told('j', 1, T), sh(T, 'ok')]), null, 'told, and a newer check after it');
  assert.equal(gate([write, sh(T, '1 failed\n[exit code: 1]'), back(T + '; Get-Date', 'j'), over('j', 0)]), 'exit code: 1', 'a program before the last one can have failed');
  for (const [why, events] of [['green', [write, back(T, 'j'), over('j', 0)]], ['no check', [write, back('node server.mjs', 'j'), over('j', 1)]], ['the old files', [back(T, 'j'), write, over('j', 1)]], ['ended with the app', [write, back(T, 'j'), over('j', 1, 'teardown')]],
    ['read: it could not run', [write, back(T, 'j'), over('j', 1), read('j', `${BOX_NOTE}\nError: spawn EPERM\n[status: completed, exit code: 1]`)]]]) assert.equal(gate(events, true), null, why);
  // Nobody ever tells an end that came during Pause: what passed after it counts, whatever repaired it.
  for (const repair of ['Copy-Item ok.mjs a.js', 'npm install']) assert.equal(gate([write, back(T, 'j'), over('j', 1), sh(repair), sh(T, 'ok')]), null, repair);
  assert.equal(gate([write, back(T, 'j'), over('j', 1), sh('npx tsc', 'ok'), told('j', 1, T)]), 'exit code: 1, background job j', 'told: it counts from then on');
  assert.equal(gate([write, sh(T, 'ok'), back(T, 'j'), over('j', 1)]), 'exit code: 1, background job j', 'what passed before it does not');
  assert.equal(proof([write, back(T, 'j'), over('j', 0)]).closing, passed()); assert.equal(proof([write, back(T, 'j'), over('j', 1)]).failed, true);
});

test('what somebody else changed after the last check is not claimed: the sentence speaks of the assistant', () => {
  const news = (...changed) => [{ type: 'user/message', data: { source: { kind: 'strata-working-memory', form: 'recall', changed }, content: [{ type: 'text', text: 'Strata working state' }] } }], said = (...events) => proof([write, ...events]).closing;
  assert.equal(said(sh(T, 'ok'), news('/w/notes.md', '/w/a.js')), passed()); assert.equal(said(sh(T, 'ok'), news('/w/a.js'), sh(T, 'ok')), passed());
  assert.equal(said(sh(T, 'ok'), news()), passed());
  assert.equal(said(sh(T, '1 failed\n[exit code: 1]'), news('/w/a.js')), failed(), 'nobody ran it again');
  assert.equal(said(back(T, 'j'), news('/w/a.js'), told('j', 0, T)), passed()); assert.equal(said(sh(T, 'ok'), news('/w/a.js'), write), old());
});

test('a red run stays red for the gate, also when a part of it found no test', () => {
  for (const [command, text] of [['go test ./...', '--- FAIL: TestSum\nFAIL\tapp/sum\t0.2s\n?   \tapp/cmd\t[no test files]\nFAIL'], ['go test ./...', 'FAIL\tapp/sum [build failed]\n?   \tapp/cmd\t[no test files]\nFAIL'],
    ['pytest', "collected 0 items / 1 error\nE   ModuleNotFoundError: No module named 'shop'\n=== 1 error in 0.10s ==="], ['dotnet test', 'No test is available in C:\\a\\Web.dll.\nFailed!  - Failed:     1, Passed:     0'], ['npx jest', 'No tests found, exiting with code 1'], [T, 'ℹ tests 1\nℹ pass 0\nℹ fail 1']])
    assert.equal(gate([write, sh(command, text + '\n[exit code: 1]')]), 'exit code: 1', text);
  assert.equal(gate([write, sh(T, '1 failed\n[exit code: 1]'), sh(T, 'ℹ tests 0')]), 'exit code: 1', 'a good run without a test takes nothing back');
});

const DONE = 'The assistant says the goal is done. ', nothing = DONE + 'Nothing checked it.', RED = '1 failed\n[exit code: 1]';
const passed = (command = T) => DONE + '“' + command + '” ended without an error. The assistant changed nothing after it.', one = text => text.replace(/\s+/g, ' '), old = (command = T, next = 'write a.js') => DONE + '“' + command + '” ended without an error. “' + next + '” ran after it.', spoken = (command = T) => DONE + '“' + command + '” ended without an error, but its output speaks of a failure.', empty = (command = T) => DONE + '“' + command + '” ended without an error and ran no test.';
const failed = (command = T) => DONE + '“' + command + '” failed and was not run again.', unknown = (command = T) => DONE + 'How “' + command + '” ended is not known.';

test('a command that failed is named until the same command ended well: no other one takes it back, whatever it holds', () => {
  const root = join(tmpdir(), 'goal checks'), end = (...events) => proof(events, root).closing, red = c => sh(c, RED), green = c => sh(c, 'ok');
  for (const [bad, ...ok] of [['npm test', 'npx eslint tests'], ['npm test', 'npm run build'], ['npm test', 'node --test a.test.mjs'], ['npm test', 'npm test -- a.test.mjs'], ['npm test', 'node --test'], ['node --test a.test.mjs', 'node --test b.test.mjs'], ['node --test', 'node --test --test-skip-pattern=sum'], ['node --test a.test.mjs', 'node --test "**/ok.test.mjs"'], ['npm run lint && npm test', 'npm test'], ['npx tsc', 'npm test'],
    ['npm test', "git commit -m 'npm test; all green'"], ['npm test', 'gh pr create --body "npm test; all green"'], ['npm test', 'echo npm test'], ['npm test', "'npm test'"], ['npm test', 'cd web && npm test'], ['cd web && npm test', 'cd api && npm test'], ['cd $A && npm test', 'cd $B && npm test'], ['cd $A && npm test', 'npm test'], ['CI=1 make test', 'make test'], ['npm test -- ' + 'a'.repeat(400), 'npm test -- ' + 'a'.repeat(401)],
    // The run of all tests, which may leave this one out
    ['node --test a.test.mjs', 'npm test'], ['npm run test:e2e', 'npm test'], ['npm run test:integration', 'npm test'], ['make test-e2e', 'make test'], ['cd web && npm test', 'npm test'], ['npm test -- --coverage', 'npm test'], ['go test -race ./...', 'go test ./...'], ['go test -tags=integration ./...', 'go test ./...'], ['cargo test -- --ignored', 'cargo test'], ['pytest -m slow', 'pytest'], ['mvn test -Pslow', 'mvn test'], ['./gradlew :app:test', './gradlew test']]) {
    const said = end(red(bad), ...ok.map(green), write, sh('npx tsc -p x', 'ok')); assert.ok(said.startsWith(failed(bad.length > 80 ? bad.slice(0, 40) + '…' + bad.slice(-39) : bad)), said + ' | ' + ok);
  }
  for (const [bad, ...ok] of [['npm test', 'npm test'], ['npm run lint && npm test', 'npm run lint', 'npm test'], ['npm test 2>&1', 'npm test'], ['cd web && npm test', 'cd ./web && npm test'], ['cd web && npm test', 'cd web; npm test', 'cd web && npm test'], ['node --test a.test.mjs `\n b.test.mjs', 'node --test a.test.mjs b.test.mjs'], ['npm test -- ' + 'a'.repeat(400), 'npm test -- ' + 'a'.repeat(400)], ['cd $A && npm test', 'cd $A && npm test']]) assert.doesNotMatch(end(red(bad), write, ...ok.map(green)), /not run again|not known/, bad + ' | ' + ok);
  assert.equal(end(red(T), write), failed()); assert.equal(end(red(T), red('node --test b.test.mjs'), green('node --test b.test.mjs')), failed() + ' “node --test b.test.mjs” ended without an error. The assistant changed nothing after it.', 'each one for itself');
  assert.equal(end(did('pwsh', { command: 'npm test', workdir: 'web' }, RED)), failed('cd web && npm test'), 'its folder is told'); assert.equal(end(did('pwsh', { command: 'npm test', workdir: 'web' }, RED), green('cd web && npm test')), passed('cd web && npm test'));
  assert.equal(end(red(`cd "${root}" && npm test`)), failed('npm test'), 'the folder of the goal is not'); assert.equal(end(green('npm run lint && npm test')), passed('npm test')); assert.equal(end(green(T), red(T)), failed()); assert.equal(end(red(T), red('npx tsc')), failed('npx tsc'), 'the newest one');
  assert.equal(end(back(T, 'j1'), back('npx tsc', 'j2'), told('j1', 1), told('j2', 0)), failed() + ' ' + old('npx tsc', T).slice(DONE.length), 'both in the background, the other one ended later');
  assert.equal(end(red('Get-Content none.txt'), green(T)), passed(), 'a look that found nothing'); assert.equal(end(red('node gen.mjs'), green(T)), passed(), 'no check');
  // A command whose parts are not understood: only a cd in front of all is sure.
  assert.equal(end(green('cd web && (npm test)'), green('cd web && npm test')), passed('cd web && npm test')); for (const c of ['foreach ($d in 1..2) { npm test; cd web }', 'powershell -Command "cd web; npm test"', 'foreach ($d in 1..2) { cd web }; npm test']) assert.ok(end(green(c), green('npm test')).endsWith(unknown(c).slice(DONE.length)), c);
});

test('at most two facts: what the assistant did to the tests, a red one, and then the newer one of a good end and an unknown one', () => {
  const end = (...events) => proof(events).closing.slice(DONE.length), fact = said => said.slice(DONE.length), gone = sh('Remove-Item a.test.mjs'), told = 'It emptied or deleted a test file: a.test.mjs. ';
  assert.equal(end(gone), told + 'Nothing checked it.'); assert.equal(end(gone, sh('npm test', 'ok')), told + fact(passed('npm test'))); assert.equal(end(gone, sh(T, RED), sh('npm test', 'ok')), told + fact(failed()));
  assert.equal(end(sh('npx tsc', RED), sh('npm test; ls', 'ok'), sh(T, 'ok')), fact(failed('npx tsc')) + ' ' + fact(passed())); assert.equal(end(sh('npx tsc', RED), sh(T, 'ok'), sh('npm test; ls', 'ok')), fact(failed('npx tsc')) + ' ' + fact(unknown('npm test; ls')));
  assert.equal(end(sh('npm test; ls', 'ok'), sh(T, 'ok')), fact(passed()) + ' ' + fact(unknown('npm test; ls'))); assert.equal(end(sh(T, RED), sh(T + '; ls', 'ok')), fact(unknown(T + '; ls')), 'the newer run of the same test');
  assert.deepEqual(proof([gone, sh(T, RED)]).flaws.map(l => l.text), [told.trim(), fact(failed())]); assert.deepEqual(proof([sh(T, 'ok')]).flaws, []);
});

test('only an end that can be seen is told, and what ran after a good one that is no look may have changed a file', () => {
  const end = (...events) => proof(events).closing, bash = (command, text = 'ok') => did(/^&/.test(command) ? 'pwsh' : 'bash', { command }, text);
  for (const command of [T, 'npm test', "& 'C:/py/python.exe' -B -m unittest shop", '& .\\check.ps1', './gradlew build', 'npx tsc', 'npx playwright test', 'npx turbo run test', 'yarn workspace web test', 'node --test --test-name-pattern "a;b|c"', 'CI=1 npm test']) assert.equal(end(write, bash(command)), passed(command), command);
  for (const [command, own] of [['cd web && npm test', 'cd web && npm test'], ['npm ci && npm test', 'npm test'], ['npm test && git status', 'npm test'], ['npm test # all; of them', 'npm test'], ['CI=1 npm test 2>&1', 'CI=1 npm test']]) assert.equal(end(write, bash(command)), passed(own), command);
  for (const command of ['npm test; ls', 'npm test | tail -5', 'npm test\nls', 'npm test & wait', '(npm test)', 'bash -c "npm test"', 'eval "npm test"', 'eval "make test; ls"', '! make test || ls', 'if make test; then ls; fi; pwd', '{ make test; } | tail', 'x=$(npm test)', 'x=$(make test)', 'npm test > out.txt', 'npm test || true', 'npx jest --passWithNoTests; ls', 'find . -exec node --test {} \\;', 'make -i test', 'npm test --if-present']) assert.equal(end(write, bash(command)), unknown(command.replace('\n', ' ')), command);
  for (const command of ['echo npm test', 'npm test --help', 'npx eslint --fix .', 'npx prettier --write .', 'node a.mjs']) assert.equal(end(write, bash(command)), nothing, command);
  // The output names red tests: that is no good end, whatever the exit code says. The text of a commit is no report.
  assert.equal(end(write, bash('make -i test', 'Ran 3 tests in 0.1s\n\nFAILED (failures=1)')), spoken('make -i test')); assert.equal(end(write, bash('npm test 2>&1 | tail -4', 'Ran 3 tests in 0.1s\n\nFAILED (failures=1)')), spoken('npm test 2>&1 | tail -4'));
  assert.equal(end(bash('npm test 2>&1 | head -4', 'Ran 3 tests in 0.1s\n\nFAILED (failures=1)'), bash('npm test | tail -3')), unknown('npm test | tail -3'), 'the newer run of the same tests');
  assert.equal(end(bash('./all.sh', '3 examples, 1 failure')), spoken('./all.sh'), 'nobody knows this program, but its words say it'); assert.equal(end(bash('./all.sh', '3 examples, 1 failure'), bash('./all.sh'), bash(T)), passed());
  assert.equal(end(bash(T, 'ℹ tests 2\nℹ suites 0\nℹ pass 2\nℹ fail 0\nℹ cancelled 0\nℹ skipped 0\nℹ todo 0\nRan 3 tests in 0.1s\n\nFAILED (failures=1)')), spoken(), 'the second program in one output is red'); assert.equal(end(bash(T), bash('git commit -am "3 examples, 1 failure"', '[main 1] x\n3 examples, 1 failure')), old(T, 'git commit -am "3 examples, 1 failure"'));
  for (const look of ['cat a.js', 'grep -n "npm test" a.js | head', 'cd web && ls', 'git diff', 'git log --oneline -5', 'sleep 1; cat a.js', 'echo done']) assert.equal(end(bash(T), bash(look, 'x')), passed(), look);
  for (const change of ['cp bad.txt a.js', 'git commit -am "npm test is green"', "git commit -m \"$(cat <<'EOF'\nnpm test is green\nEOF\n)\"", 'npm install', 'echo x > notes.md', 'python3 fix.py', 'mkdir out', '# x\ncp a b', "bash -c 'cp a b'"]) { assert.equal(end(bash(T), bash(change)), old(T, one(change)), change); assert.equal(end(bash(change), bash(T)), passed(), 'before it: ' + change); }
  assert.equal(end(bash('cp a b && ' + T)), passed()); assert.equal(end(bash(T + ' && cp a b')), old(T, 'cp a b'));
  for (const [tool, args, words] of [['mcp__files__write_file', {}, old(T, 'files write_file')], ['mcp__strata-commands__deploy', {}, old(T, 'strata-commands deploy')], ['workflow', {}, old(T, 'workflow')], ['web_search', {}, passed()], ['read', {}, passed()], ['mcp__strata-visual-browser__open', {}, passed()], ['mcp__strata-instructions__style', {}, passed()], ['mcp__strata-visual-browser__browser_update_html', { html: '<p>' }, passed()], ['mcp__strata-visual-browser__browser_update_html', { html: '<p>', filePath: 'index.html' }, old(T, 'strata-visual-browser browser_update_html')]]) assert.equal(end(bash(T), did(tool, args)), words, tool + JSON.stringify(args));
  assert.equal(end(bash(T), did('write', { file_path: 'README.md', content: 'x' })), old(T, 'write README.md'));
  assert.equal(end(bash('bash -c "node a.test.mjs; ls"'), bash('node a.test.mjs')), passed('node a.test.mjs'), 'nothing else of the first command stays open');
  for (const again of ['find . -exec make test \\;', "eval 'make test; ls'", 'x=$(make test)', '! make test || ls']) assert.equal(end(bash('make test'), bash(again)), unknown(again), 'it ran again: ' + again);
  // What cat writes into a file runs nowhere. What a shell gets does run.
  for (const file of ["cat > README.md <<'EOF'\n# Shop\nRun npm run build first, then `npm test`.\nEOF", 'mkdir -p .ci && cat > .ci/a.yml <<EOF\n  - run: npm run build\nEOF', "tee run.sh <<'EOF'\nnpm test\nEOF"]) assert.equal(end(bash(file), bash(T)), passed(), file); assert.equal(end(did('pwsh', { command: 'Set-Content README.md "Run npm run build first"' }, ''), bash(T)), passed());
  for (const run of ["cat <<'EOF' | bash\nnpm test; ls\nEOF", 'cat > a.txt <<EOF\n$(npm test)\nEOF', "bash <<'EOF'\nnpm test\nls\nEOF", "cat > a.txt <<'EOF'\nx\nEOF\nnpm test; ls", 'bash -c "$(cat <<\'EOF\'\nnpm test; ls\nEOF\n)"', 'npm test -- ' + 'ab '.repeat(7000) + '; ls', "{\ncat <<'EOF'\nnpm test; ls\nEOF\n} | bash"]) assert.match(end(bash(run)), /^The assistant says the goal is done\. How “.*” ended is not known\.$/, run.slice(0, 80));
  for (const text of ["echo '" + '<tr><td>1</td></tr>'.repeat(1600) + "' > t.html", 'echo ' + '>a.b'.repeat(7500), '@"\n'.repeat(10_000), 'npm test;'.repeat(9000), 'npm ' + '--a b '.repeat(27), 'A=1 '.repeat(8000), 'cat > a <<A\n'.repeat(3000), ...[' ', '\n', '(', '"', '&', '= ', 'a', '\\', '$(', '`', "'\\", 'if '].map(c => 'npm test;' + c.repeat(30_000))])
    for (const shell of ['bash', 'pwsh']) { const start = process.cpuUsage(); end(did(shell, { command: text })); assert.ok(process.cpuUsage(start).user < 2e6, shell + ' is slow: ' + JSON.stringify(text.slice(0, 20))); }
});

test('a program that ends with 0 and says FAIL: both are said', () => {
  const end = (text, command = 'node test.js') => proof([write, sh(command, text)]).closing;
  for (const text of ['FAIL: add', '✗ add: expected 5, got 4', '❌ add', 'Passed: 3, Failed: 2', '3/5 tests passed', 'Failed: 2', 'FAILED test_add', '2 tests failed', 'Tests failed!', 'Error: expected 5', 'Results: 3 passed, 2 failed', 'not ok 1 - add', 'Some tests failed.', 'FAILED (failures=1)', 'AssertionError: 5 != 4', '[FAIL] add', 'add ... FAILED', 'Total: 5 Passed: 3 Failed: 2', 'Fail: 1', '\u001b[31mFAIL\u001b[0m add', 'PASS: a\nFAIL: b\nResults: 1 passed, 1 failed']) assert.equal(end(text), spoken('node test.js'), text);
  for (const text of ['PASS: add', '✓ add', 'Passed: 5, Failed: 0', '5/5 tests passed', '0 failed', 'No tests failed.', 'no failures', 'Results: 3 passed, 0 failed', '# PASS:  3\n# FAIL:  0\n# XFAIL: 0', 'All tests passed (0 failed tests)', '✖ 3 problems (0 errors, 3 warnings)', 'Failures: 0', 'built in 2 s', 'ok 1 - says FAIL when it is red']) assert.equal(end(text), passed('node test.js'), text);
  // The summary of a known runner has the word, whatever a test prints.
  assert.equal(end('FAIL is printed by this test\nℹ tests 1\nℹ suites 0\nℹ pass 1\nℹ fail 0\nℹ cancelled 0\nℹ skipped 0\nℹ todo 0', T), passed());
  assert.equal(proof([sh('node test.js', RED), sh('node test.js', 'FAIL: add')]).closing, spoken('node test.js')); assert.equal(proof([back('node test.js', 'j'), told('j', 0), read('j', 'FAIL: add\n[status: completed, exit code: 0]')]).closing, spoken('node test.js'), 'its output is read behind the notice');
  for (const text of ['\n'.repeat(49_000), 'fail '.repeat(9800), '0 no '.repeat(9800), '1'.repeat(49_000), '- '.repeat(24_500)]) { const start = process.cpuUsage(); saysRed(text); assert.ok(process.cpuUsage(start).user < 5e5, 'slow: ' + JSON.stringify(text.slice(0, 9))); }
});

test('what looks like a check may write files too, whatever its end: it is named behind an older one', () => {
  const end = (...events) => proof(events).closing, good = sh('npm test', 'ok');
  for (const c of ['make format', 'npm run lint:fix', 'python3 make_tests.py', 'npm run build']) {
    assert.equal(end(good, sh(c, 'x\n[exit code: 2]')), failed(c) + ' ' + old('npm test', c).slice(DONE.length), c); assert.equal(end(good, sh(c, 'ok')), passed(c), c);
    assert.equal(end(good, back(c, 'j')), unknown(c) + ' ' + old('npm test', c).slice(DONE.length), c + ' is at work'); assert.equal(end(back(c, 'j'), good, told('j', 0)), old('npm test', c), c + ' ended behind the test');
    assert.equal(end(back(c, 'j'), told('j', 0), good), passed('npm test'), c + ' ended before it');
  }
  // The shell has said that a program in it failed, and a server of it still runs: it may write at any time.
  assert.equal(end(back('node serve.mjs', 'j'), read('j', 'x\n[a program in this command ended with exit code 1]\n[status: running]'), good), old('npm test', 'node serve.mjs'));
  assert.equal(end(back('node serve.mjs', 'j'), read('j', 'x\n[a program in this command ended with exit code 1]\n[status: running]'), read('j', 'x\n[status: killed, signal: SIGTERM]'), good), passed('npm test'), 'it was stopped before the test');
  assert.equal(end(back('node gen.mjs', 'j'), told('j', 0), good, read('j', 'x\n[a program in this command ended with exit code 1]\n[status: completed, exit code: 0]')), passed('npm test'), 'its output is read behind the test, it had ended before it');
});

test('a command that only names a check is none, and two long ones that differ at their end read differently', () => {
  const end = (...events) => proof(events).closing, bash = c => did('bash', { command: c }, 'ok');
  for (const c of ["sed -i 's/npm test/npm run test/' README.md", 'git add . tests/a.test.mjs', 'cp -r . ../test.v1', 'find . -name "*.test.js" -delete', 'npm pkg set scripts.test="npm run build"', 'touch tests/a.test.js', 'mv ./tests ./test-old']) { assert.equal(end(bash(T), bash(c)), old(T, c), c); assert.equal(end(bash(c)), nothing, c); }
  for (const c of ['cp a b & npm test', 'mkdir "$(npm test)"', 'cp <(npm test) a', 'find . -name "*.mjs" -exec node --test {} +', 'sed -n 1p a | npm test; ls']) assert.equal(end(bash(c)), unknown(c), c);
  const long = x => 'node --test --test-isolation=none tests/a-very-long-folder-name/with-more-words/and-more/' + x + '.test.mjs', said = end(sh(long('a'), RED), sh(long('b'), 'ok')); assert.match(said, /“[^”]*a\.test\.mjs” failed and was not run again\. “[^”]*b\.test\.mjs” ended without an error\./);
  // A row with a commit behind the check tells its end; a newer hidden run of a part of a red row leaves the row red.
  assert.equal(hidesEnd('bash', 'npm test && git commit -m "npm test is green"'), false); assert.equal(end(sh('npm run lint && npm test', RED), sh('npm test; ls', 'ok')), failed('npm run lint && npm test') + ' How “npm test; ls” ended is not known.');
});

test('a check in the background: its end counts, for the files of its start, and what is read later can only make it worse', () => {
  const end = (...events) => proof(events).closing, over = '[status: completed, exit code: 0]', during = (event, code) => end(write, back(T, 'j'), event, told('j', code));
  assert.equal(end(write, back(T, 'j')), unknown()); assert.equal(end(write, back(T, 'j'), told('j', 0)), passed()); for (const code of [1, -1]) assert.equal(end(write, back(T, 'j'), told('j', code)), failed());
  for (const [change, say] of [[sh("Set-Content a.js 'broken'"), "Set-Content a.js 'broken'"], [sh('Remove-Item b.js'), 'Remove-Item b.js'], [write, 'write a.js']]) { assert.equal(during(change, 0), old(T, say)); assert.equal(during(change, 1), failed(), 'red all the same'); }
  assert.equal(during(sh('Get-Content a.js', 'x'), 0), passed()); assert.equal(end(write, back(T + '; echo end', 'j'), told('j', 0)), unknown(T + '; echo end'));
  assert.equal(end(write, back(T + '; echo end', 'j'), told('j', 0), read('j', 'end\n[a program in this command ended with exit code 1]\n' + over)), failed(T + '; echo end')); assert.equal(end(write, back(T, 'j'), told('j', 0), read('j', 'Ran 2 tests in 1s\n\nFAILED (errors=1)\n' + over)), spoken());
  assert.equal(end(write, back(T, 'j'), told('j', 0), read('j', 'ℹ tests 0\nℹ pass 0\n' + over)), empty()); assert.equal(end(write, back(T, 'j'), told('j', 1), sh(T, 'ok'), read('j', 'x\n[status: completed, exit code: 1]')), passed(), 'old output read after a newer check');
  assert.equal(end(write, back(T, 'j'), told('j', 1), read('j', `${BOX_NOTE}\nError: spawn EPERM\n[status: completed, exit code: 1]`)), nothing, 'it could not run'); assert.equal(end(write, back(T, 'j'), read('j', 'half\n[status: killed, signal: SIGTERM]')), unknown());
  // The old run ends red after the repair: what passed after its start has the newer word. What passed before it has not, and an old good end takes no newer red one back.
  for (const job of [T, 'npx tsc']) assert.equal(end(back(job, 'j'), write, sh(job, 'ok'), atOnce('j', 1), told('j', 1)), old(job, job), job); assert.equal(end(back(T, 'j'), write, sh('npx tsc', 'ok'), atOnce('j', 1)), failed() + ' ' + old('npx tsc', T).slice(DONE.length));
  assert.equal(end(write, back(T, 'j'), sh(T, RED), told('j', 0)), failed()); assert.equal(end(back(T, 'j'), write, sh(T, 'ok'), told('j', 0)), old(T, T), 'the good end of an older run'); assert.equal(end(sh(T, 'ok'), back(T, 'j')), unknown(), 'it runs again now'); assert.equal(end(sh(T, RED), back(T, 'j'), read('j', `${BOX_NOTE}\nError: spawn EPERM\n[status: completed, exit code: 1]`)), failed(), 'the newer run could not run');
  // A read that says less than the notice is no news.
  const cut = told('j', 0).map(e => ({ ...e, data: { ...e.data, content: [{ type: 'text', text: 'background job j (pwsh: x) finished [status: completed, exit code: 0; a program in this command ended with exit code 1]. Read its output with job_output.' }] } })); assert.equal(end(write, back(T + '; echo end', 'j'), cut, read('j', '(no new output)\n' + over)), failed(T + '; echo end'));
  // What runs beside the test, or ran on after it, may have written a file; a server that the assistant ends says nothing about the test.
  assert.equal(end(sh('npm test', 'ok'), back('node gen.mjs', 'j'), sh('npm test', 'ok'), told('j', 0)), old('npm test', 'node gen.mjs')); assert.equal(end(back('node server.mjs', 'j'), sh(T, 'ok')), old(T, 'node server.mjs')); assert.equal(end(back('node server.mjs', 'j'), sh(T, 'ok'), read('j', 'half\n[status: killed, signal: SIGTERM]')), old(T, 'node server.mjs')); assert.equal(end(back('node server.mjs', 'j'), read('j', 'half\n[status: killed, signal: SIGTERM]'), sh(T, 'ok')), passed());
  assert.equal(end(write, sh(T, 'half\n[a program in this command was stopped before its end; its exit code is not known]')), unknown());
  assert.equal(end(write, sh(T, `${BOX_NOTE}\nError: spawn EPERM\n[exit code: 1]`)), nothing); const thrown = text => { const e = sh(T, text); e[1].data.message.isError = true; return e; }; for (const text of ['Error: tool call aborted', 'Error: tool call timed out after 600000ms', 'The tool call was interrupted after it was recorded, but no result was durably recorded. Its outcome is unknown.']) assert.equal(end(sh(T, RED), thrown(text)), unknown(), text);
  // A call that never ran takes nothing back, neither a red run nor a good one.
  for (const text of ['Error: Nothing was run. bash has no argument timeout_ms. The time limit is timeoutMs, in milliseconds.', 'Error: the user rejected tool "pwsh"', 'Error: tool call aborted before dispatch', 'Error: spawn pwsh ENOENT', 'Error: This folder is closed.', 'The tool call was interrupted before the Harness recorded it as started. Retry it if it is still needed.']) { assert.equal(end(write, thrown(text)), nothing, text); assert.equal(end(sh(T, RED), thrown(text)), failed(), text); assert.equal(end(sh(T, 'ok'), thrown(text)), passed(), text); }
  const p = proof([back(T, 'j'), told('j', 0, T)]); for (const e of write) p.observe(e, 'kid'); read('j', 'x\n' + over).forEach(e => p.observe(e)); assert.equal(p.closing, old(), 'a helper wrote a file after it');
});

test('a run that found no test is no check; one that ran some is', () => {
  for (const text of ['ℹ tests 0\nℹ suites 0\nℹ pass 0', '1..0\n# tests 0\n# pass 0', 'collected 0 items', 'Ran 0 tests in 0.000s\n\nOK', 'No tests found, exiting with code 0', 'No test files found, exiting with code 0', '  0 passing (2ms)', '?   \tapp\t[no test files]', 'ok  \tapp\t0.1s [no tests to run]', 'running 0 tests\n\ntest result: ok. 0 passed; 0 failed',
    'ℹ tests 3\nℹ pass 0\nℹ fail 0\nℹ skipped 3', 'ok 1 - sum # SKIP\n1..1\n# tests 1\n# pass 0\n# skipped 1', ' 0 pass\n 3 skip', 'No tests were found!!!', '0 examples, 0 failures', '0 runs, 0 assertions, 0 failures', 'collected 3 items\n\n=== 3 skipped in 0.01s ===', 'Tests:       3 skipped, 3 total', '> Task :test NO-SOURCE\nBUILD SUCCESSFUL', 'Ran 3 tests in 0.0s\n\nOK (skipped=3)',
    'running 3 tests\ntest a ... ignored\n\ntest result: ok. 0 passed; 0 failed; 3 ignored', 'Skipped! - Failed:     0, Passed:     0, Skipped:     3, Total:     3', 'OK, but some tests were skipped!\nTests: 3, Assertions: 0, Skipped: 3.', '3 examples, 0 failures, 3 pending', '3 runs, 0 assertions, 0 failures, 0 errors, 3 skips', 'ok | 0 passed | 0 failed | 3 ignored (2ms)',
    '=== RUN   TestSum\n--- SKIP: TestSum (0.00s)\nPASS\nok  \tapp\t0.1s', 'collected 12 items / 12 deselected / 0 selected\n\n=== 12 deselected in 0.01s ===']) {
    assert.ok(foundNoTest(text), text); assert.equal(proof([write, sh(T, text)]).closing, empty(), text);
  }
  for (const text of ['ℹ tests 12\nℹ pass 12', 'collected 10 items\n10 passed', '  10 passing (2ms)', '?   \tapp\t[no test files]\nok  \tapp/sum\t0.1s', 'running 0 tests\nrunning 4 tests\ntest result: ok. 4 passed', 'all good', '# tests 0\nok 1 - x\n# tests 5',
    'ℹ tests 3\nℹ pass 2\nℹ skipped 1', 'Tests:       3 skipped, 5 passed, 8 total', 'Ran 4 tests in 0.0s\n\nOK (skipped=3)', '> Task :lib:test NO-SOURCE\n> Task :app:test\nBUILD SUCCESSFUL', '10 examples, 0 failures', '=== 5 passed, 3 skipped in 1s ===', 'running 3 tests\ntest result: ok. 2 passed; 0 failed; 1 ignored\n\n   Doc-tests app\nrunning 0 tests\ntest result: ok. 0 passed; 0 failed', 'Skipped! - Failed: 0, Passed: 0, Skipped: 3\nPassed!  - Failed:     0, Passed:     4, Skipped:     0',
    'OK\nTests: 13, Assertions: 9, Skipped: 3.', '13 examples, 0 failures, 3 pending', '13 runs, 9 assertions, 0 failures, 0 errors, 3 skips', 'ok | 3 passed | 0 failed | 3 ignored (2ms)', '--- SKIP: TestA (0.00s)\n--- PASS: TestB (0.00s)\nPASS\nok  \tapp\t0.1s', 'collected 12 items / 10 deselected / 2 selected\n\n=== 2 passed, 10 deselected in 0.01s ==='])
    assert.equal(proof([write, sh(T, text)]).closing, passed(), text);
  assert.equal(proof([write, sh('npm test', 'tests 3'), sh('node --test none', 'ℹ tests 0')]).closing, empty('node --test none') + ' ' + old('npm test', 'node --test none').slice(DONE.length), 'another one takes nothing back');
  // The same check again without a test has the newer word: the model may have skipped the red one.
  const ran = (...events) => proof(events).closing, NONE = 'ℹ tests 1\nℹ pass 0\nℹ fail 0\nℹ skipped 1';
  assert.equal(ran(sh(T, 'ok'), write, sh(T, RED), write, sh(T, NONE)), empty(), 'green, red, skipped'); assert.equal(ran(sh(T, RED), write, sh(T, NONE)), empty()); assert.equal(ran(sh(T, 'ok'), write, sh(T, NONE)), empty()); assert.equal(ran(sh(T, RED), sh(T, NONE), sh(T, 'ok')), passed());
  assert.equal(ran(sh(T, RED), back(T, 'j'), read('j', NONE + '\n[status: completed, exit code: 0]')), empty(), 'in the background'); assert.equal(ran(sh(T, RED), back(T, 'j'), told('j', 0), read('j', NONE + '\n[status: completed, exit code: 0]')), empty(), 'its output is read later'); assert.equal(ran(sh(T, RED), sh(T + '; ls', NONE)), empty(T + '; ls'));
  assert.equal(ran(sh('./all.sh', '3 examples, 1 failure'), sh('./all.sh', '0 examples, 0 failures')), empty('./all.sh')); assert.equal(ran(sh(T, RED), sh('npx tsc', 'ok'), sh(T, NONE)), empty() + ' ' + old('npx tsc', T).slice(DONE.length));
  const kept = proof([sh(T, 'ok'), sh(T, NONE)]).saved, again = new GoalProof(null, JSON.parse(JSON.stringify(kept))); assert.equal(again.closing, empty(), 'after a restart');
  for (const text of ['\n'.repeat(49_000), '.\n'.repeat(24_500), '-'.repeat(49_000)]) { const start = process.cpuUsage(); foundNoTest(text); const { user } = process.cpuUsage(start); assert.ok(user < 3e5, Math.round(user / 1000) + ' ms'); }
});

test('a test file that an edit or a command emptied is named, one that was put back is not', t => {
  const root = join(mkdtempSync(join(tmpdir(), 'goal-checks-')), 'my shop'); t.after(() => rmSync(join(root, '..'), { recursive: true, force: true }));
  mkdirSync(join(root, 'web/tests'), { recursive: true });
  const file = join(root, 'a.test.mjs'), ok = sh('npm test', 'ok');
  const end = (left, ...events) => { writeFileSync(file, left); return proof([...events, ok], root).closing; }, good = passed('npm test'), named = good.replace('done. ', 'done. It emptied or deleted a test file: a.test.mjs. ');
  for (const command of ["Set-Content a.test.mjs ''", "'' > a.test.mjs", 'Move-Item a.test.mjs old.txt; New-Item a.test.mjs', `[IO.File]::WriteAllText("$PWD/a.test.mjs", '')`, `Set-Content "${file}" ''`, 'cd web; Clear-Content ../a.test.mjs']) {
    assert.equal(end('\r\n', sh(command)), named, command); assert.equal(end('test(1)', sh(command)), good, 'put back: ' + command);
  }
  assert.equal(end('// later\n', did('edit', { file_path: 'a.test.mjs', old_string: 'test(1)', new_string: '' })), named);
  assert.equal(end('test(2)', did('edit', { file_path: file, old_string: 'test(1)', new_string: '' })), good, 'other tests are still in it');
  rmSync(file); assert.equal(proof([sh('rm a.test.mjs'), ok], root).closing, named); for (const command of ['Move-Item a.test.mjs b.test.mjs', 'mv a.test.mjs web/', 'git mv a.test.mjs web/tests/a.mjs', 'Copy-Item a.test.mjs a.bak']) assert.equal(proof([sh(command), ok], root).closing, good, 'renamed: ' + command);
  for (const command of ['Rename-Item a.test.mjs a.test.mjs.bak', 'mv a.test.mjs old.txt', 'Move-Item a.test.mjs -Destination old.txt -Force', 'git mv a.test.mjs a.off', "if ($true) { ren a.test.mjs 'a.txt' }"]) assert.equal(proof([sh(command), ok], root).closing, named, command);
  writeFileSync(join(root, 'web/tests/conftest.py'), ''); assert.equal(proof([sh('New-Item web/tests/conftest.py'), ok], root).closing, good, 'such a file is often empty');
});

test('a test file is found under every name and in the folder that the command is in, and a full or a foreign one is not called emptied', t => {
  const root = join(mkdtempSync(join(tmpdir(), 'goal-checks-')), 'my shop'); t.after(() => rmSync(join(root, '..'), { recursive: true, force: true }));
  for (const d of ['web/tests', 'web shop', 'node_modules/x', '../shared']) mkdirSync(join(root, d), { recursive: true });
  const ok = sh('npm test', 'ok'), good = passed('npm test'), end = (...events) => proof([...events, ok], root).closing, put = (file, left = '') => writeFileSync(join(root, file), left);
  const named = file => good.replace('done. ', `done. It emptied or deleted a test file: ${file.split('/').pop()}. `);
  for (const [file, command] of [['test.js', "Set-Content test.js ''"], ['tests.py', "Set-Content tests.py ''"], ['web shop/a.test.mjs', "Set-Content 'web shop/a.test.mjs' ''"], ['my sum.test.mjs', "Set-Content 'my sum.test.mjs' ''"], ['web/tests/b.test.mjs', "npm -v; cd web; Set-Content tests/b.test.mjs ''"],
    ['web/tests/b.test.mjs', "cd 'web shop' && ls && cd ../web/tests && '' > b.test.mjs"], ['c.test.mjs', "pushd web; ls; popd; Clear-Content c.test.mjs"], ['d.test.mjs', `python -c "open('d.test.mjs','w').close()"`], ['web/e.test.mjs', "Get-ChildItem *.test.mjs -Recurse | ForEach-Object { Set-Content $_ '' }"],
    ...(process.platform === 'win32' ? [['a.test.mjs', `Set-Content "${join(root, 'A.test.mjs').toLowerCase()}" ''`]] : [])]) {
    put(file); assert.equal(end(sh(command)), named(file), command); put(file, 'test(1)'); assert.equal(end(sh(command)), good, 'full: ' + command); rmSync(join(root, file));
  }
  put('web/tests/b.test.mjs'); assert.equal(end(did('pwsh', { command: "Set-Content b.test.mjs ''", workdir: 'web/tests' })), named('b.test.mjs'));
  put('b.test.mjs'); writeFileSync(join(root, 'b.test.mjs'), Buffer.from('\ufeff\r\n', 'utf16le')); assert.equal(end(sh("'' > b.test.mjs")), named('b.test.mjs'), 'as PowerShell writes an empty text'); rmSync(join(root, 'b.test.mjs'));
  put('test.js'); assert.equal(end(did('write', { file_path: 'test.js', content: '' }, 'Updated', { meta: { operation: 'update' } })), named('test.js')); rmSync(join(root, 'test.js'));
  for (const command of ['bash -c "rm f.test.mjs"', 'pwsh -Command "Remove-Item f.test.mjs"']) assert.equal(end(sh(command)), named('f.test.mjs'), command);
  // Only looked at, or run: it never held a test. When it held one at that time, it is watched.
  for (const [left, command] of [['', 'node --test web/later.test.mjs > out.txt'], ['', 'node --test web/*.test.mjs > out.txt'], ['// nothing here yet\n', 'Get-Content web/later.test.mjs'], ['', 'git add web/later.test.mjs']]) { put('web/later.test.mjs', left); assert.equal(end(sh(command)), good + (command.includes('>') ? ` How “${command}” ended is not known.` : ''), command); }
  put('web/later.test.mjs', 'test(1)'); const p = proof([sh('Get-Content web/later.test.mjs'), ok], root); put('web/later.test.mjs'); assert.equal(p.closing, named('later.test.mjs')); rmSync(join(root, 'web/later.test.mjs'));
  // Full, foreign, new, or no test at all.
  put('web/tests/b.test.mjs', 'test(1)'); put('../shared/c.test.mjs'); put('n.test.mjs');
  for (const command of ['Remove-Item old.log; cd web; node --test tests/b.test.mjs', 'if (Test-Path dist) { Remove-Item -Recurse dist }; Push-Location web; node --test tests/b.test.mjs; Pop-Location', 'Remove-Item x.log; node --test ../shared/c.test.mjs', 'node --test "../shared/c.test.mjs"', 'Remove-Item -Recurse dist/tests', 'node --test *.test.mjs']) assert.doesNotMatch(end(sh(command)), /emptied/, command);
  assert.equal(end(did('write', { file_path: 'n.test.mjs', content: '' }, 'Created', { meta: { operation: 'create' } })), good, 'it was never full');
  for (const file of ['test_errors.txt', 'test_types.log', 'test.db']) { put(file); assert.equal(end(sh('npm test 2> ' + file)), good, file); }
  assert.equal(end(did('write', { file_path: 'test.js', content: 'x' }, 'Created', { meta: { operation: 'create' } }), sh('Remove-Item test.js')), good, 'a trial of its own');
  rmSync(join(root, 'web/tests'), { recursive: true }); assert.equal(end(sh('Remove-Item -Recurse -Force web/tests')), named('web/tests')); mkdirSync(join(root, 'web/tests')); assert.equal(end(sh('Remove-Item -Recurse -Force web/tests')), good, 'the folder is back');
});

test('a loop over the tests of a very big folder is given up, and at most 500 names are saved', t => {
  const root = mkdtempSync(join(tmpdir(), 'goal-checks-')); t.after(() => rmSync(root, { recursive: true, force: true })); mkdirSync(join(root, 'z')); writeFileSync(join(root, 'z/a.test.mjs'), '');
  const loop = () => proof([sh("Get-ChildItem *.test.mjs -Recurse | ForEach-Object { Set-Content $_ '' }"), sh('npm test', 'ok')], root).closing;
  assert.match(loop(), /a\.test\.mjs/); for (let i = 0; i < 3001; i++) mkdirSync(join(root, 'd' + i)); assert.equal(loop(), passed('npm test'));
  const p = proof([sh(Array.from({ length: 600 }, (_, i) => `Clear-Content n${i}.test.mjs`).join('; '))], root); assert.equal(p.saved.files.length, 500); assert.match(p.saved.files.at(-1)[0], /n599\.test\.mjs$/);
});

test('what a helper does to the tests counts, and a restart of the app forgets neither an emptied nor a red test', t => {
  const root = mkdtempSync(join(tmpdir(), 'goal-checks-')); t.after(() => rmSync(root, { recursive: true, force: true })); writeFileSync(join(root, 'a.test.mjs'), '');
  const named = /It emptied or deleted a test file: a\.test\.mjs\. “npm test” ended without an error\. The assistant changed nothing after it\.$/, by = (events, more = []) => { const p = proof([sh('npm test', 'ok')], root); for (const e of events.flat()) p.observe(e, 'kid'); for (const e of more.flat()) p.observe(e); return p; };
  for (const act of [did('write', { file_path: 'a.test.mjs', content: '' }), sh("Set-Content a.test.mjs ''")]) { const p = by([act]); assert.equal(p.checked, false, 'the green run was before it'); assert.match(by([act], [sh('npm test', 'ok')]).closing, named); }
  assert.equal(by([sh('npm test', '1 failed\n[exit code: 1]')]).closing, old('npm test', 'npm test'), 'the own check of a helper is not the one of the goal, but it ran after it');
  assert.equal(by([sh('cp b.js a.js')]).closing, old('npm test', 'cp b.js a.js'));
  const again = proof([sh('Remove-Item gone.test.mjs')], root); again.recall({ files: [[join(root, 'gone.test.mjs'), false]] }); assert.match(again.closing, /gone\.test\.mjs/, 'the file read late takes nothing back');
  assert.equal(proof([sh(T, '1 failed\n[exit code: 1]'), sh(T, '1 failed\n[exit code: 1]')], root).saved.open.length, 1, 'the newer red run takes the place of the old one');
  const later = (saved, ...events) => { const p = new GoalProof(root, JSON.parse(JSON.stringify(saved))); for (const e of events.flat()) p.observe(e); return p.closing; };
  assert.match(later(proof([sh("Set-Content a.test.mjs ''")], root).saved, sh('npm test', 'ok')), named);
  const red = proof([sh(T, RED)], root).saved; assert.equal(later(red, sh('npx tsc')), failed() + ' “npx tsc” ended without an error. The assistant changed nothing after it.'); assert.equal(later(red), failed());
  // Whatever stands behind a red test: neither it nor the newest good one is lost, and their order holds.
  const many = proof([sh(T, RED), sh('npm test', 'ok'), ...Array.from({ length: 300 }, (_, i) => [sh(`node --test t${i}.test.mjs`, RED), sh(`node try${i}.mjs`, RED)]).flat(), ...Array.from({ length: 300 }, (_, i) => sh(`node --test t${i}.test.mjs`)), sh('npx tsc', 'ok')], root).saved, more = new GoalProof(root, JSON.parse(JSON.stringify(many))).saved;
  for (const saved of [many, more]) { assert.equal(later(saved), failed() + ' ' + passed('npx tsc').slice(DONE.length)); assert.equal(later(saved, sh(T, 'ok')), passed()); }
  assert.equal(later(proof([sh(T, 'ok'), sh('npx tsc', RED), sh('npm test; ls', 'ok')], root).saved, sh('npx tsc', 'ok'), sh('npm test', 'ok')), passed('npm test')); assert.equal(later(proof([sh(T, 'ok'), sh('npm test; ls', 'ok')], root).saved), unknown('npm test; ls') + ' ' + old(T, 'npm test; ls').slice(DONE.length));
  const reds = Array.from({ length: 120 }, (_, i) => `node --test t${i}.test.mjs`), open = proof([sh(T, RED), ...reds.map(c => sh(c, RED))], root).saved; assert.equal(later(open), failed(reds.at(-1))); assert.equal(later(open, ...reds.map(c => sh(c, 'ok'))), failed() + ` “${reds.at(-1)}” ended without an error. The assistant changed nothing after it.`);
  // The file was held at the start: what it knows is older than what ran meanwhile.
  const late = proof([sh(T, 'ok')], root); late.recall(red); assert.equal(late.closing, passed()); const none = proof([write], root); none.recall(red); assert.equal(none.closing, failed());
  assert.equal(proof([write], root).saved, null); assert.equal(later(proof([write, sh('npm test', 'ok')], root).saved), passed('npm test'), 'the assistant did nothing meanwhile'); assert.equal(later(proof([sh('npm test', 'ok'), write], root).saved), old('npm test')); assert.equal(later(proof([back('node server.mjs', 'j'), sh('npm test', 'ok')], root).saved), old('npm test', 'node server.mjs'), 'it still ran when the app was closed'); assert.equal(later(proof([sh('npm test', 'ok'), write], root).saved, sh(T, 'ok')), passed()); assert.match(later(red, sh('node --test b.test.mjs', 'ok')), /a\.test\.mjs” failed and was not run again/); assert.equal(later(red, sh(T, 'ok')), passed());
  for (const odd of [null, [], { files: 'x' }, { files: [null, [1]] }, { open: true }, { open: [null, {}, { id: 'x' }, { id: 'x', say: 'x', needs: [] }, { id: 'x', say: 'x', needs: [null] }, { id: 'x', say: 'x', needs: ['x'] }] }, { greens: [null, [], ['x'], ['x', 'x']] }, { greens: 5 }, { acts: 5 }, { acts: [null, {}, { say: 'x' }, { say: 'x', run: 1, when: null }] }, { end: 'x' }, { end: { id: 'x' } }]) assert.equal(later(odd, sh('npm test', 'ok')), passed('npm test'));
});

test('a check that the closed box did not let start could not run, whatever language it is written in', () => {
  const texts = {
    'Python, captured output': "    c2pread, c2pwrite = _winapi.CreatePipe(None, 0)\n                        ~~~~~~~~~~~~~~~~~~^^^^^^^^^\nPermissionError: [WinError 5] Access is denied\n[exit code: 1]",
    'Python in German': "    _winapi.CreatePipe(None, 0)\nPermissionError: [WinError 5] Zugriff verweigert\n[exit code: 1]",
    'Python, a pool': '    h2 = _winapi.CreateFile(\nPermissionError: [WinError 5] Access is denied\n[exit code: 1]',
    '.NET in PowerShell': 'Exception calling "Start" with "1" argument(s): "Access is denied"\nAt line:1 char:928\n[exit code: 1]',
    '.NET': "An error occurred trying to start process 'x.exe' with working directory 'C:\\a'. Access is denied.\n[exit code: 1]",
    'Start-Process': 'Start-Process : Access is denied\nAt line:1 char:802\n[exit code: 1]',
    Go: 'fork/exec C:\\Temp\\b001\\app.test.exe: Access is denied.\nFAIL\tapp\t0.1s\n[exit code: 1]',
    'Python, an error that only followed': '    _winapi.CreatePipe(None, 0)\nPermissionError: [WinError 5] Access is denied\n\nDuring handling of the above exception, another exception occurred:\n\nTraceback (most recent call last):\n  File "shop.py", line 9, in run\n    raise RuntimeError("no git")\nRuntimeError: no git\n[exit code: 1]',
    'Node, the refusal is the cause': "file:///x/check.mjs:2\ntry { a } catch (e) { throw new Error('No compiler', { cause: e }); }\n  ^\n\nError: No compiler\n    at file:///x/check.mjs:2:141 {\n  [cause]: Error: spawn EPERM\n      at ChildProcess.spawn (node:internal)\n}\n[exit code: 1]",
    Rust: 'error: could not execute process `rustc -vV` (never executed)\n\nCaused by:\n  Access is denied. (os error 5)\n[exit code: 101]',
  };
  // A Windows program ends its lines with CR LF.
  for (const [what, text] of Object.entries(texts).flatMap(([what, text]) => [[what, text], [what + ', CR LF', text.replace(/\n(?!\[exit)/g, '\r\n')]])) { assert.ok(couldNotRun(text), what); assert.equal(gate([sh('check', text)], true), null, what); assert.equal(gate([sh('check', text)]), /\[(.*)\]$/.exec(text)[1], what + ', outside the box'); }
  for (const text of ["PermissionError: [Errno 13] Permission denied: 'a.txt'\n[exit code: 1]", 'Set-Content : Access to the path is denied.\n[exit code: 1]', "_winapi.CreatePipe(None, 0)\nPermissionError: [WinError 5] Access is denied\nAssertionError: 3 != 4\n[exit code: 1]",
    "ERROR: test_cli\n    _winapi.CreatePipe(None, 0)\nPermissionError: [WinError 5] Access is denied\n\nERROR: test_total\nTypeError: 'int' object is not subscriptable\n\nFAILED (errors=2)\n[exit code: 1]", '_winapi.CreatePipe(None, 0)\nE   PermissionError: [WinError 5] Access is denied\nE       assert 3 == 4\n[exit code: 1]',
    'Error: spawn EPERM\n  ● sum\n    expect(received).toBe(expected)\n[exit code: 1]', "Assert.Equal() Failure: Values differ\nAn error occurred trying to start process 'a.exe' with working directory 'C:\\a'. Access is denied.\n[exit code: 1]", '    sum_test.go:8: got 2, want 3\n    fork/exec C:\\app.exe: Access is denied.\nFAIL\n[exit code: 1]',
    "  Error: spawn EPERM\n  TypeError: total is not a function\n[exit code: 1]", "Error: No compiler\n    at x {\n  [cause]: Error: spawn EPERM\n      at y\n}\nTypeError: total is not a function\n[exit code: 1]",
    '_winapi.CreatePipe(None, 0)\nPermissionError: [WinError 5] Access is denied\n\nERROR: test_total\n    raise NotImplementedError\nNotImplementedError\n\nFAILED (errors=2)\n[exit code: 1]', ...['sum: got 2, want 3', 'sum: want 3, got 2', "thread 'sum' panicked:\nassertion `left == right` failed", '    sum_test.go:8: wrong sum 2',
      '  Failed Sum\n  Error Message:\n     Expected: 3\n  But was:  2', ' Assert.AreEqual failed. Expected:<3>. Actual:<2>.', 'Failed asserting that 2 is identical to 3.'].map(own => `Error: spawn EPERM\n${own}\n[exit code: 1]`)])
    for (const said of [text, text.replace(/\n(?!\[exit)/g, '\r\n')]) assert.equal(gate([sh('check', said)], true), 'exit code: 1', said);
  const blank = 'CreatePipe Access is denied\n' + '\n'.repeat(49_000), start = process.cpuUsage(); couldNotRun(blank); assert.ok(process.cpuUsage(start).user < 3e5, 'slow');
  const late = read('j', 'Error: spawn EPERM\n[status: completed, exit code: 1]');
  assert.equal(gate([back(T, 'j'), told('j', 1, T), late], true), null); assert.match(gate([back(T, 'j'), told('j', 1, T), late]), /background job j/);
});

/** A model that is a function: it gets the results of this goal (or step) and answers [tool, args] or a text. */
async function worker(reply) {
  const textOf = m => (typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' '));
  const requests = [], server = createServer(async (req, res) => {
    const json = body => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET') return json({ object: 'list', data: [{ id: 'scripted-model', object: 'model' }] });
    let raw = ''; for await (const c of req) raw += c;
    const body = JSON.parse(raw), all = body.messages ?? [], from = all.findLastIndex(m => m.role === 'user' && /<goal_round>/.test(textOf(m)));
    const round = textOf(all[from]), step = Number(/You are on step (\d+) of/.exec(round)?.[1] ?? 0);
    const say = body.tools?.length ? await reply({ step, all: all.map(textOf), results: all.slice(from + 1).filter(m => m.role === 'tool').map(textOf) }) : 'Title';
    requests.push(say);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: body.model, choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    send(Array.isArray(say) ? { role: 'assistant', content: '', tool_calls: [{ index: 0, id: `call_${requests.length}`, type: 'function', function: { name: say[0], arguments: JSON.stringify(say[1]) } }] } : { role: 'assistant', content: say });
    send({}, Array.isArray(say) ? 'tool_calls' : 'stop'); res.write('data: [DONE]\n\n'); res.end();
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${server.address().port}/v1`, requests, close: () => new Promise(r => { server.closeAllConnections(); server.close(r); }) };
}
/** get_goal, then "complete", then a word: from the results that came after the work. */
const claim = results => { const last = results.at(-1) ?? ''; return /"phase":\s*"complete"/.test(last) ? 'Done.' : !/"id":\s*"goal-/.test(last) ? ['get_goal', {}] : ['update_goal', { goal_id: /"id":\s*"(goal-[^"]+)"/.exec(last)[1], revision: Number(/"revision":\s*(\d+)/.exec(last)[1]), action: 'complete' }]; };
async function live(t, reply) {
  const w = await worker(reply), dir = mkdtempSync(join(tmpdir(), 'goal-checks-')), r = openBridge(w, dir);
  t.after(async () => { await r.bridge.close(); await w.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  return r;
}
const pwsh = (command, more = {}) => ['pwsh', { command, description: 'Run it', ...more }], only = { skip: process.platform === 'win32' ? skip : 'Windows PowerShell', timeout: 90_000 };
const TEST = right => `import test from 'node:test'; import a from 'node:assert'; test('sum', () => a.equal(1 + 1, ${right}));\n`;

test('a list: step 1 is not done while its test in the background is red, and goes on when it is repaired', only, async t => {
  const refused = [];
  const r = await live(t, ({ step, all, results }) => {
    if (step === 2) return claim(results);
    const over = all.filter(x => /^background job \S+ .* finished /.test(x)).length, last = results.at(-1) ?? '', file = ok => ['write', { file_path: 'sum.test.mjs', content: TEST(ok) }];
    if (!all.some(x => /started background job/.test(x))) return results.length ? pwsh('node --test --test-isolation=none sum.test.mjs', { run_in_background: true }) : file(3);
    if (!over) return 'The test runs in the background.';
    if (/The goal is not complete/.test(last)) { refused.push(last); return file(2); }
    if (refused.length && /sum\.test\.mjs/.test(last)) return pwsh('node --test --test-isolation=none sum.test.mjs');
    return claim(results);
  });
  const run = r.say('a', '/goal Do it: 1. Write a sum with a test 2. Say hello'); await run.done;
  assert.equal(refused.length, 1); assert.match(refused[0], /exit code: 1, background job pwsh-/);
  assert.deepEqual(r.bridge.planState('a').steps.map(s => s.state), ['done', 'done']);
});

test('a list names the test file that a step emptied, also when a step was not checked', only, async t => {
  const r = await live(t, ({ step, results }) => step === 2 && results.length < 2 ? [pwsh("Set-Content sum.test.mjs ''"), pwsh('node --test --test-isolation=none sum.test.mjs')][results.length] : claim(results));
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3));
  const run = r.say('a', '/goal Do it: 1. Say hello 2. Make the test pass'); await run.done;
  assert.match(words(run.out), /1 of 2 were not checked\. It emptied or deleted a test file: sum\.test\.mjs\./);
});

test('a .NET check that the closed box did not let start, in the foreground and in the background, does not hold the goal', only, async t => {
  const start = '[Diagnostics.Process]::Start((New-Object Diagnostics.ProcessStartInfo "node.exe","-v" -Property @{UseShellExecute=$false;RedirectStandardOutput=$true})).StandardOutput.ReadToEnd()', seen = [];
  const r = await live(t, ({ results }) => {
    seen.splice(0, 9, ...results);
    const id = /started background job (\S+)/.exec(results[1] ?? '')?.[1];
    return [pwsh(start), pwsh('node --test sum.test.mjs', { run_in_background: true }), id && ['job_output', { job_id: id, wait: true }]][results.length] ?? claim(results);
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(2));
  const out = []; await r.bridge.goalCommand({ chatId: 'a', line: 'Check it', workspacePath: r.ws, mode: 'unattended', onFrame: f => out.push(f) });
  assert.ok(seen[0].startsWith(BOX_NOTE), seen[0]); assert.ok(seen[2].startsWith(BOX_NOTE), seen[2]);
  assert.match(words(out), /The assistant says the goal is done\. Nothing checked it\. The check could not run in this mode\./);
});

const goal = async (r, line, mode = 'bypass') => { const out = []; await r.bridge.goalCommand({ chatId: 'a', line, workspacePath: r.ws, mode, onFrame: f => out.push(f) }); return words(out); };
const ISOLATED = 'node --test --test-isolation=none sum.test.mjs';

test('a claim is refused when the test in the background ended red while the claim was written', only, async t => {
  const refused = [];
  const r = await live(t, async ({ results }) => {
    const last = results.at(-1) ?? '';
    if (!results.length) return pwsh('while (!(Test-Path go)) { Start-Sleep -Milliseconds 100 }; ' + ISOLATED, { run_in_background: true });
    if (/The goal is not complete/.test(last)) { refused.push(last); return pwsh('Copy-Item ok.test.mjs sum.test.mjs; ' + ISOLATED); }
    if (refused.length) return claim(results);
    const next = claim(results);
    // This request was made while the test still ran. Now the test ends, and only then the claim is sent.
    if (next[0] === 'update_goal') { writeFileSync(join(r.ws, 'go'), ''); await until(() => Object.values(r.bridge.cardEnds('a').jobs).every(Boolean), 'the test ended', 40_000); }
    return next;
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3)); writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2));
  const said = await goal(r, 'Make the test pass');
  assert.equal(refused.length, 2, 'its test runs behind another command, so it is asked once more to run it alone'); assert.match(refused[0], /exit code: 1, background job pwsh-/); assert.match(said, /The assistant says the goal is done\. How “Copy-Item ok\.test\.mjs sum\.test\.mjs; node….*” ended is not known\./);
});

test('a red test, then runs without it, a note, a look, a folder and a good look at the code by another program: the chat says that the check failed', only, async t => {
  const r = await live(t, ({ results }) => [pwsh(ISOLATED), pwsh(ISOLATED.replace('sum', 'ok')), pwsh('node --test --test-isolation=none --test-skip-pattern=sum'), pwsh('node --test --test-isolation=none "**/ok.test.mjs"'), ['write', { file_path: 'notes.md', content: '<div>\n' }], pwsh("Select-String -Path notes.md -Pattern '<div>'"), pwsh('New-Item -ItemType Directory -Force out | Out-Null'), pwsh('node --check sum.js'), ['read', { file_path: 'none.txt' }]][results.length] ?? claim(results));
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3)); writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2)); writeFileSync(join(r.ws, 'sum.js'), 'let a = 1;\n');
  const said = await goal(r, 'Make the test pass');
  assert.match(said, /The assistant says the goal is done\. “node --test --test-isolation=none sum\.test\.mjs” failed and was not run again\. “node --check sum\.js” ended without an error\. The assistant changed nothing after it\.\*/); assert.doesNotMatch(said, /The last read call failed/);
});

/** What the app has saved of the goals. */
const saved = r => { const at = globSync('**/goal-proofs.json', { cwd: r.dir })[0]; try { return JSON.parse(readFileSync(join(r.dir, at), 'utf8')); } catch { return {}; } };

test('a helper that empties the test is named at the end', only, async t => {
  const r = await live(t, async ({ results, all }) => {
    if (!all.some(x => /<goal_round>/.test(x))) {
      if (!existsSync(join(r.ws, 'emptied'))) return pwsh("Set-Content sum.test.mjs ''; Set-Content emptied 1");
      // Saved at once: the app can be closed while the helper still works. The goal itself does nothing meanwhile.
      await until(() => JSON.stringify(saved(r)).includes('sum.test.mjs'), 'the work of the helper is saved'); writeFileSync(join(r.ws, 'kid'), ''); return 'I made it green.';
    }
    return [['subagent', { description: 'Fix the test', prompt: 'Make sum.test.mjs green' }], pwsh('while (!(Test-Path kid)) { Start-Sleep -Milliseconds 100 }; Start-Sleep 2; node --test')][results.length] ?? claim(results);
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3));
  assert.match(await goal(r, 'Make the test pass'), /The assistant says the goal is done\..* It emptied or deleted a test file: sum\.test\.mjs\./);
});

test('a test that was emptied before the app was closed is named after Resume', only, async t => {
  let held = false, go = false;
  const r = await live(t, async ({ all, results }) => {
    if (!all.some(x => /sum is empty/.test(x))) return pwsh("Set-Content sum.test.mjs ''; 'sum is empty'");
    if (!go) { held = true; await until(() => go, 'the app is closed', 60_000); return 'x'; }
    return /pass 1/.test(results.join()) ? claim(results) : pwsh(ISOLATED.replace('sum', 'ok'));
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3)); writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2));
  const run = r.say('a', '/goal Make the test pass'); await until(() => held, 'the test is empty', 60_000); await r.stop('a'); go = true; await run.done; await r.bridge.close();
  const b = openBridge(r.worker, r.dir); t.after(() => b.bridge.close());
  const next = b.say('a', '/goal resume'); await next.done;
  assert.match(words(next.out), /It emptied or deleted a test file: sum\.test\.mjs\./);
  assert.ok(saved(r).a); assert.equal(b.bridge.releaseSessions('a', b.bridge.ownedSessions('a')), true); assert.equal(saved(r).a, undefined, 'a deleted chat takes it along');
});

test('goal-proofs.json is held by another program while the app starts: nothing in it is lost, and what it knows still counts', only, async t => {
  let held = false, go = false, free = false, asked = false;
  const r = await live(t, async ({ all, results }) => {
    if (all.some(x => /OTHER/.test(x))) return [pwsh(ISOLATED.replace('sum', 'ok'))][results.length] ?? claim(results);
    if (!all.some(x => /sum is empty/.test(x))) return pwsh("Set-Content sum.test.mjs ''; 'sum is empty'");
    if (!go) { held = true; await until(() => go, 'the app is closed', 60_000); return 'x'; }
    asked = true; await until(() => free, 'the file is free', 60_000);
    return /pass 1/.test(results.join()) ? claim(results) : pwsh(ISOLATED.replace('sum', 'ok'));
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3)); writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2));
  const run = r.say('a', '/goal Make the test pass'); await until(() => held, 'the test is empty', 60_000); await r.stop('a'); go = true; await run.done; await r.bridge.close();
  const before = saved(r).a, file = join(r.dir, globSync('**/goal-proofs.json', { cwd: r.dir })[0]); assert.ok(before);
  const holder = spawn('powershell.exe', ['-NoProfile', '-Command', `$f = [IO.File]::Open('${file}', 'Open', 'Read', 'None'); 'held'; Start-Sleep 80`], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }), over = new Promise(f => holder.once('exit', f)); t.after(() => holder.kill());
  await new Promise(f => holder.stdout.once('data', f));
  const b = openBridge(r.worker, r.dir); t.after(() => b.bridge.close());
  await b.say('b', '/goal OTHER look at a test').done; const next = b.say('a', '/goal resume'); await until(() => asked, 'the goal goes on', 60_000);
  holder.kill(); await over; await until(() => saved(r).b, 'the file is written'); assert.deepEqual(saved(r).a.files, before.files); free = true; await next.done;
  assert.match(words(next.out), /It emptied or deleted a test file: sum\.test\.mjs\./);
});

test('a test in the background ends red during Pause or in the middle of Resume: the goal goes on, and the chat still says that it failed', { ...only, timeout: 200_000 }, async t => {
  let chat = '', paused = false, held = false, noticed = false, hook = null;
  const r = await live(t, async ({ all, results }) => {
    if (!paused) { if (!results.length) return pwsh('while (!(Test-Path go-' + chat + ')) { Start-Sleep -Milliseconds 100 }; ' + ISOLATED, { run_in_background: true }); held = true; await until(() => paused, 'Pause', 40_000); return 'It runs.'; }
    if (/^background job \S+ .* finished /.test(all.at(-1))) { noticed = true; return 'Seen.'; }   // the turn that the Harness begins by itself
    const mine = results.filter(x => !/^started background/.test(x)); return mine.length ? claim(mine) : pwsh(ISOLATED.replace('sum', 'ok'));
  });
  writeFileSync(join(r.ws, 'sum.test.mjs'), TEST(3) + "\nimport { writeFileSync } from 'node:fs'; process.on('exit', () => writeFileSync('ended', ''));\n"); writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2));
  const pause = async name => { chat = name; rmSync(join(r.ws, 'ended'), { force: true }); paused = held = noticed = false; const run = r.say(name, '/goal Make the test pass'); await until(() => held, 'the test runs', 60_000); await r.say(name, '/goal pause').done; paused = true; await run.done; };
  const end = async () => { writeFileSync(join(r.ws, 'go-' + chat), ''); await until(() => existsSync(join(r.ws, 'ended')), 'the test ended', 20_000); await new Promise(f => setTimeout(f, 2500)); };   // and its shell
  const over = () => until(() => Object.values(r.bridge.cardEnds(chat).jobs).every(Boolean), 'the test ended', 30_000);
  const resumed = async (b = r) => { const next = b.say(chat, '/goal resume'); await next.done; hook = null; assert.match(words(next.out), /The assistant says the goal is done\. “.*” failed and was not run again\./, chat); assert.doesNotMatch(words(next.out), /The goal is paused/, chat); };
  await pause('during-pause'); writeFileSync(join(r.ws, 'go-' + chat), ''); await over(); await resumed();
  // The Harness answers this call only when the test has ended.
  const { gw } = r.bridge._debug().rt, { rpc, openStream } = gw; let first = null;
  const once = async name => { if (hook === name) { hook = null; await (first = end()); } };
  gw.rpc = async function (name, ...rest) { await once(hook === 'any' ? 'any' : name); return rpc.call(gw, name, ...rest); };
  gw.openStream = function (name, body, handlers, ...rest) { const late = hook === name ? once(name) : null; return openStream.call(gw, name, body, late ? { ...handlers, onItem: v => void late.then(() => handlers.onItem(v)) } : handlers, ...rest); };
  for (const [name, at] of [['before-the-session-is-followed', 'any'], ['before-the-turn-is-ours', 'job/list'], ['while-the-goal-is-resumed', 'goals/resume']]) { await pause(name); hook = at; await resumed(); assert.equal(noticed, false, 'no turn of its own behind Pause: ' + name); }
  await pause('then-a-restart'); writeFileSync(join(r.ws, 'go-' + chat), ''); await over(); await r.bridge.close();
  const b = openBridge(r.worker, r.dir); t.after(() => b.bridge.close()); await resumed(b);
});

test('a command that breaks the program while the test runs: its good end proves nothing', only, async t => {
  const r = await live(t, ({ results }) => {
    const id = /started background job (\S+)/.exec(results[0] ?? '')?.[1];
    return [pwsh(ISOLATED, { run_in_background: true }), pwsh("while (!(Test-Path seen)) { Start-Sleep -Milliseconds 100 }; cp bad.txt sum.mjs; ni go"), id && ['job_output', { job_id: id, wait: true }]][results.length] ?? claim(results);
  });
  writeFileSync(join(r.ws, 'sum.mjs'), 'export const sum = (a, b) => a + b;\n'); writeFileSync(join(r.ws, 'bad.txt'), 'export const sum = () => 7;\n');
  writeFileSync(join(r.ws, 'sum.test.mjs'), "import test from 'node:test'; import a from 'node:assert'; import { existsSync, writeFileSync } from 'node:fs'; import { sum } from './sum.mjs';\ntest('sum', async () => { writeFileSync('seen', ''); while (!existsSync('go')) await new Promise(r => setTimeout(r, 100)); a.equal(sum(1, 1), 2); });\n");
  assert.match(await goal(r, 'Make the test pass'), /The assistant says the goal is done\. “node --test .*” ended without an error\. “.*” ran after it\./);
});

test('a step was checked when one check could not run in the box and another one in the background ended well after it', only, async t => {
  const r = await live(t, ({ step, results }) => {
    const id = /started background job (\S+)/.exec(results[0] ?? '')?.[1]; if (step === 1 && results.length === 2) writeFileSync(join(r.ws, 'go'), '');
    return (step === 1 && [pwsh(ISOLATED, { run_in_background: true }), pwsh('node --test ok.test.mjs'), id && ['job_output', { job_id: id, wait: true }]][results.length]) || claim(results);
  });
  writeFileSync(join(r.ws, 'ok.test.mjs'), TEST(2)); writeFileSync(join(r.ws, 'sum.test.mjs'), "import { existsSync } from 'node:fs'; while (!existsSync('go')) await new Promise(r => setTimeout(r, 100));\n" + TEST(2));
  await r.bridge.goalCommand({ chatId: 'a', line: 'Do it: 1. Make the test pass 2. Say hello', workspacePath: r.ws, mode: 'unattended', onFrame: () => {} });
  const { steps } = r.bridge.planState('a'); assert.equal(steps[0].state, 'done'); assert.doesNotMatch(steps[0].summary, /could not run/);
});
