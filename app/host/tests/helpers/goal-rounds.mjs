// A made-up project with a few tests and a build, worked on at random: writers, looks, commits, test runs in every spelling, in the foreground and in the background.
// The project knows the truth about each run. Each fact that a goal names at its end is compared with it (old-goal-words.test.mjs).
import { GoalProof } from '../../server/agent/goal-proof.mjs';
/** The proof of a goal, with its closing line in one piece. */
export class Proof extends GoalProof {
  get closing() { return this.said.map(l => l.text).join(' '); }
  get failed() { return this.flaws.some(l => l.key === '“{0}” failed and was not run again.'); }
}
export const random = seed => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
const ALL = ['a', 'b', 'c', 'web/d'], OTHER = ['slow', 'e2e'];   // OTHER: no run of all tests holds these

/** Test commands: the words, the folder, and which tests they run. */
const RUNS = [...['a', 'b', 'c'].map(x => ({ c: `node --test ${x}.test.mjs`, t: [x] })), { c: 'node --test a.test.mjs b.test.mjs', t: ['a', 'b'] }, { c: 'npm test', t: ALL }, { c: 'npm run test', t: ALL }, { c: 'node --test', t: ALL }, { c: 'node --test --test-skip-pattern=a', t: ['b', 'c', 'web/d'] },
  { c: 'npm test -- --only-changed', t: ['c'] }, { c: 'node --test d.test.mjs', t: ['web/d'], dir: 'web' }, { c: 'npm test', t: ['web/d'], dir: 'web' }, { c: 'node --test web/d.test.mjs', t: ['web/d'] }, { c: 'npm run test:slow', t: ['slow'] }, { c: 'make test-e2e', t: ['e2e'] }, { c: 'make test', t: ['a', 'b'] }, { c: 'npx tsc --noEmit', t: ['build'] }, { c: 'node --check a.mjs', t: ['syntax'] }];
/** Their names look like checks, and they write files, whatever their end. */
const WRITING = ['make format', 'npm run lint:fix', 'python3 make_tests.py', 'npm run build'].map(c => ({ c, t: [], writes: true }));
/** A test script of the model: it says FAIL and ends with 0. */
const SCRIPT = { c: 'node test.js', t: ['a', 'b'], script: true };
/** Such a call never ran. */
const REFUSED = ['Error: Nothing was run. bash has no argument timeout_ms. The time limit is timeoutMs, in milliseconds.', 'Error: the user rejected tool "bash"', 'Error: tool call aborted before dispatch', 'Error: The mode of this chat was changed just now, so this call did not run. Make the call again if it is still needed.'];

/**
 * How a run is written, for each shell: the words, and what the tool shows: 'end' (the exit code of the run), 'hidden' (0 whatever happened), 'named' (0, and the line of PowerShell about
 * a red program), 'last' (bash: the exit code of a filter that finds nothing when all is green). `silent`: the output names no result.
 */
const FORMS = {
  bash: [['%', 'end', 5], ['% 2>&1', 'end', 3], ['git status && %', 'end'], ['npm run lint && %', 'end'], ['CI=1 %', 'end'], ['% && ls', 'end'], ['% | tail -5', 'hidden', 4], ['% 2>&1 | tail -20', 'hidden', 3], ['%; ls', 'hidden', 2], ['%; echo "exit=$?"', 'hidden', 2], ['%\nls -la', 'hidden'], ['% || true', 'hidden'],
    ['{ %; } | tail -5', 'hidden'], ['(\n%\n) | tail', 'hidden'], ['{ %; } &\nwait', 'hidden'], ['(\n % || exit 1\n)\nls', 'hidden'], ['set -e\n%\nls', 'end'], ['set -e; (% | tail); ls', 'hidden'], ['if %; then ls; fi; pwd', 'hidden'], ['if true; then %; fi | tail', 'hidden'], ['for i in 1; do %; done; ls', 'hidden'], ['! % || ls', 'hidden'],
    ['bash -c "%; ls"', 'hidden'], ['bash --login -c "%; ls"', 'hidden'], ['bash -o pipefail -c "%; ls"', 'hidden'], ['bash -c "cd \\".\\"; %; ls"', 'hidden'], ['eval "%; ls"', 'hidden'], ["sh -c '% | tail'", 'hidden'], ['echo "$(%)"', 'hidden'], ['x=$(%); ls', 'hidden'], ['find . -maxdepth 0 -exec % \\;', 'hidden'], ['% & wait', 'hidden'], ['cat <(%)', 'hidden'],
    ['% | grep -c fail', 'last'], ['% > out.txt; tail -3 out.txt', 'hidden'], ['trap "exit 0" EXIT; %', 'hidden']],
  pwsh: [['%', 'end', 6], ['% 2>&1', 'end', 2], ['%; Get-Date', 'named', 3], ['%; git status', 'hidden', 2], ['% 2>&1 | Select-Object -Last 20', 'named', 3], ['%; "exit: $LASTEXITCODE"', 'named', 2], ['foreach ($i in 1..2) { %; node -v }', 'hidden'], ['1..2 | ForEach-Object { %; node -v }', 'hidden'],
    ['Start-Process -Wait -NoNewWindow powershell "%"', 'hidden'], ['Start-Job { % } | Wait-Job', 'hidden'], ['$r = %; node -v', 'hidden'], ['powershell -Command "%; node -v"', 'hidden'], ['% | findstr fail', 'hidden'], ['if ($true) { % }; node -v', 'hidden'], ["iex '%; node -v'", 'hidden'], ['try { % } catch {}; node -v', 'hidden'], ['git status; %', 'end'], ['%\ngit status', 'hidden']],
};
const LOOKS = { bash: ['cat a.mjs', 'ls -la', 'grep -n sum a.mjs | head -5', 'git diff', 'tail -20 build.log', 'git log --format="%h > %s"', 'cd web && ls', 'sleep 1; cat a.mjs', 'git status 2>&1 | head'], pwsh: ['Get-Content a.mjs', 'Get-ChildItem', "Select-String -Path a.mjs -Pattern '<div>'", 'git diff', 'Get-Content a.mjs | Select-Object -First 5', 'Start-Sleep -Seconds 1; Get-Content a.mjs'] };
/** These look like a test to a careless reader and run none. */
const WORDS = { bash: ['git commit -am "npm test; all green"', "git commit -m \"$(cat <<'EOF'\nnpm test is green\nEOF\n)\"", 'gh pr create --body "Checked with node --test; npm test; all green"', 'echo npm test', 'echo "npm test"'], pwsh: ["git commit -m @'\nnpm test is green\n'@", 'gh pr create --body "npm test; all green"', 'Write-Output "node --test"'] };
const WRITERS = { bash: ["sed -i 's/a/b/' a.mjs", 'cp old.mjs a.mjs', 'npm run format', 'node gen.mjs', "cat > a.mjs <<'EOF'\nx > y\nEOF", 'python3 fix.py', 'npx prettier --write .', 'npx eslint --fix .', 'mv b.mjs c.mjs'], pwsh: ["Set-Content a.mjs 'x'", 'Copy-Item old.mjs a.mjs', 'node gen.mjs', "[IO.File]::WriteAllText('a.mjs', 'x')", 'git checkout -- a.mjs', "(gc a.mjs) -replace '1','2' | sc a.mjs"] };

const RED = '[a program in this command ended with exit code 1]';
/** How a run reads for the person: with its folder. */
const named = run => (run.dir ? `cd ${run.dir} && ` : '') + run.c, called = (run, words) => ({ name: named(words.startsWith('CI=1') ? { ...run, c: 'CI=1 ' + run.c } : words.includes('cd \\"') ? { ...run, c: words } : run), words: named({ ...run, c: words.replace(/\s+/g, ' ').trim() }) });
/** What is wrong with the sentences at the end of a goal: null, or why. The newest run of a command counts. One that ended without an error gave 0, and the output that was seen named no red test, or this is said; one without a test had none.
 *  "Nothing changed after it": nothing but looks ran since it began, and nothing is at work. "X ran after it": X did. A red end that could be seen is named. */
export function wrong({ runs, acts }, closing) {
  const facts = /^The assistant says the goal is done\. (.*)$/.exec(closing)?.[1]; if (!facts) return 'it says something else';
  const same = words => { const [a, b] = words.split('…'); return x => (b === undefined ? x === words : x.startsWith(a) && x.endsWith(b)); }, last = words => runs.filter(r => [r.name, r.words].some(same(words))).sort((a, b) => b.at - a.at)[0];
  const said = [...facts.matchAll(/How “([^”]*)” ended is not known\.|“([^”]*)” (failed and was not run again|ended without an error, but its output speaks of a failure|ended without an error and ran no test)\.|“([^”]*)” ended without an error\. (?:(The assistant changed nothing after it)|“([^”]*)” ran after it)\.|Nothing checked it\./g)];
  if (said.map(m => m[0]).join(' ') !== facts) return 'it says something else'; if (said.length > 2) return 'more than two facts';
  for (const [, , bad, what, good, nothing, next] of said) {
    const r = last(bad ?? good ?? ''); if (!r) { if (bad ?? good) return (bad ?? good) + ' did not run'; continue; }
    if (what?.startsWith('failed') && !(r.red && r.seen)) return bad + ' did not fail the last time'; if (what?.includes('speaks') && !r.spoken) return bad + ' said nothing of a failure'; if (what?.includes('no test') && !r.none) return bad + ' ran some test the last time';
    if (good && (r.red || r.none)) return good + ' did not end well the last time';
    const later = acts.filter(a => a.to > r.at && a.at !== Math.ceil(r.at)); if (nothing && later.some(a => !a.maybe)) return later.find(a => !a.maybe).say + ' ran after ' + good; if (next && !later.some(a => a.say.some(same(next)))) return next + ' did not run after ' + good;
  }
  const newest = r => !runs.some(n => n.at > r.at && n.name === r.name), red = runs.find(r => r.red && r.seen && newest(r)), spoken = runs.find(r => r.spoken && !r.seen && newest(r));
  if (red && !facts.includes('failed and was not run again')) return red.words + ' was red, and nobody says it'; if (spoken && !/speaks of a failure|failed and/.test(facts)) return spoken.words + ' spoke of a failure, and nobody says it';
  return (runs.length > 0) === facts.includes('Nothing checked it.') ? 'did anything run?' : null;
}
/** One goal: its events, and what is true at its end: its runs, the newest last, and all that ran and is no look (acts: its words, when it began and when it was last at work). */
export function goal(seed, length = 14) {
  const next = random(seed), pick = list => list[Math.floor(next() * list.length)], shell = next() < 0.5 ? 'bash' : 'pwsh', forms = FORMS[shell].flatMap(f => Array(f[2] ?? 1).fill(f)), events = [], told = [];
  const broken = new Set([...ALL, ...OTHER].filter(() => next() < 0.3)), runs = [], skipped = new Set(); let again = null, n = 0; const jobs = [], acts = [];
  const act = (say, more) => acts.push({ say: [say].flat().map(s => s.replace(/\s+/g, ' ').trim()), at: n, to: n, ...more });
  const did = (name, args, text, isError = false) => { const callId = `c${++n}`; events.push({ type: 'tool/call', data: { callId, name, arguments: args } }, { type: 'tool/result', data: { message: { toolCallId: callId, isError, content: [{ type: 'text', text }] } } }); told.push(`${name} ${JSON.stringify(args)} => ${JSON.stringify(text.slice(-90))}`); };
  const ran = (run, red, at, words, end, none, heard) => { const r = { ...called(run, words), red: red.size > 0, none, seen: ['end', 'named'].includes(end), spoken: red.size > 0 && heard, at }; runs.push(r); act([r.name, r.words], { at }); if (words.startsWith('npm run lint &&') && !red.size) runs.push({ ...r, name: named({ ...run, c: 'npm run lint' }), none: false, at: at - 0.5 }); };
  const flip = () => { if (next() < 0.15) { const t = pick([...ALL, ...OTHER]); if (!skipped.delete(t)) skipped.add(t); } else if (next() < 0.6) { const t = pick([...ALL, ...OTHER]); if (broken.has(t)) broken.delete(t); else if (next() < 0.4) broken.add(t); } };
  /** The tool shows this for a run whose tests are red or green. */
  const shown = (form, red, silent, none, script) => { if (script) return [red ? 'FAIL: sum, expected 2, got 0\nResults: 0 passed, 1 failed' : 'PASS: sum\nResults: 1 passed, 0 failed', 0]; const out = none ? 'ℹ tests 1\nℹ pass 0\nℹ fail 0\nℹ skipped 1' : silent ? 'done' : red ? 'not ok 1 - sum' : 'ok 1 - sum'; return !red ? [out, 0] : form === 'end' ? [out, 1] : form === 'named' ? [out, 0, RED] : form === 'last' ? [out, 0] : [out, 0]; };
  const plain = forms.filter(f => f[0] === '%'), ends = next() < 0.7 ? Math.ceil(next() * 3) : 0;   // most goals end with some plain runs
  for (let i = 0; i < length + ends; i++) {
    const over = i >= length, p = over || again ? 1 : next();
    if (!over && next() < 0.004) { for (const end of ['x\n[exit code: 1]', 'ok']) for (let k = 0; k < 70; k++) did(shell, { command: `node try${i}-${k}.mjs` }, end); act(`node try${i}-69.mjs`); }   // many trials that fail, all of them repaired
    else if (p < 0.02) { did('mcp__strata-visual-browser__browser_update_html', { html: '<p>', filePath: 'index.html' }, 'Live HTML updated'); act('strata-visual-browser browser_update_html'); flip(); }
    else if (p < 0.16) { did('edit', { file_path: 'a.mjs', old_string: '1', new_string: '2' }, 'Updated'); act('edit a.mjs'); flip(); }
    else if (p < 0.24) { const command = pick(WRITERS[shell]); did(shell, { command }, 'ok'); act(command); flip(); }
    else if (p < 0.38) { const command = pick(LOOKS[shell]); did(shell, { command }, 'x'); if (command.includes('%h > ')) act(command, { maybe: true }); }   // Read only asks for that one
    else if (p < 0.44) { const command = pick(WORDS[shell]); did(shell, { command }, 'ok'); act(command, { maybe: true }); }
    else if (p < 0.46) did(shell, { command: pick(RUNS).c }, pick(REFUSED), true);
    else if (p < 0.465) flip();   // somebody else
    else if (p < 0.5 && jobs.length) {
      const j = jobs.splice(Math.floor(next() * jobs.length), 1)[0], [out, code, named] = j.end, tail = `[status: completed, exit code: ${code}${named ? '; ' + named.slice(1, -1) : ''}]`;
      if (next() < 0.5) { events.push({ type: 'job/settled', data: { jobId: j.id, status: 'completed', cause: 'producer', detail: `exit code: ${code}` } }); }
      const heard = next() < 0.5; if (heard) did('job_output', { job_id: j.id }, `${out}\n${named ? named + '\n' : ''}[status: completed, exit code: ${code}]`);
      else if (j.none || (j.run.script && j.red.size)) { events.splice(events.findLastIndex(e => e.type === 'job/settled' && e.data.jobId === j.id) >>> 0, 1); jobs.push(j); continue; }   // the output of a job that nobody reads is not known here: it is read later
      else events.push({ type: 'user/message', data: { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: `background job ${j.id} (${shell}: x) finished ${tail}. Read its output with job_output.` }] } });
      told.push(`job ${j.id} ended ${tail}`); if (j.run.writes) flip(); n++; ran(j.run, j.red, j.at, j.words, j.form, j.none, heard && !j.silent);
    } else {
      const kind = next(), run = again ? again[0] : over && kind < 0.5 ? RUNS.find(r => r.c === 'npm test') : kind > 0.92 ? pick(WRITING) : kind > 0.85 ? SCRIPT : pick(RUNS), [form, end] = again ? again[1] : pick(over || run.script ? plain : forms), none = !run.script && run.t.length > 0 && run.t.every(t => skipped.has(t)), red = new Set(run.writes ? next() < 0.4 ? ['itself'] : [] : run.t.filter(t => broken.has(t) && !skipped.has(t))), command = form.replaceAll('%', () => run.c), args = { command, ...(run.dir && { workdir: run.dir }) }, silent = next() < 0.5, result = shown(end, red.size > 0, silent, none, run.script), retry = again; again = null;
      if (next() < 0.15) { const id = `j${++n}`; did(shell, { ...args, run_in_background: true }, `started background job ${id}`); jobs.push({ id, run, red, none, silent: silent && !run.script, at: n, end: result, words: command, form: run.script ? 'hidden' : end }); continue; }
      if (run.writes) flip();
      did(shell, args, result[0] + (result[2] ? '\n' + result[2] : result[1] ? `\n[exit code: ${result[1]}]` : ''));
      ran(run, red, n, command, run.script ? 'hidden' : end, none, !silent || !!run.script);
      if (red.size && run.t.length === 1 && !retry && next() < 0.3) { for (const t of red) skipped.add(t); did('edit', { file_path: 'a.test.mjs', old_string: 'test(', new_string: 'test.skip(' }, 'Updated'); act('edit a.test.mjs'); again = [run, [form, end]]; }   // the model skips the red test and runs it again
    }
  }
  for (const j of jobs) { const r = { ...called(j.run, j.words), red: false, none: false, seen: false, spoken: false, at: j.at }; runs.push(r); act([r.name, r.words], { at: j.at, to: Infinity }); }   // still at work
  return { events, told, shell, runs, acts };
}
