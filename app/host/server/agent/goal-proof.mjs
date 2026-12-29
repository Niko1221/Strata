/** What the app saw of a goal: which checks ran, how they ended, whether a file may have changed since then, and what is said of it when the goal ends. */
import { createHash } from 'node:crypto';
import { existsSync, globSync, readFileSync } from 'node:fs';
import { isAbsolute, relative, resolve } from 'node:path';
import { testTotals, tidy } from './check-runner.mjs';
import { manualDecision } from './plugins/strata-gate.mjs';
import { onlyLooks, partsOf } from './progress-guard.mjs';
import { line } from './say.mjs';

const isShell = name => name === 'pwsh' || name === 'bash';
const squeeze = text => text.replace(/\s+/g, ' ').trim();
/** A long command without its middle: two of them often differ at their end only. */
const short = text => (text.length > 80 ? text.slice(0, 40).toWellFormed() + '…' + text.slice(-39).toWellFormed() : text);
/** A command that tests or builds. */
const CHECKS = [
  /\b(?:npm|pnpm|yarn|bun)(?:\.cmd)?\s+(?:-[\w-]+(?:=\S+|\s+[^-\s]\S*)?\s+|workspace\s+\S+\s+)*(?:run\s+)?(?:t|test|tests|build|check|lint|typecheck|type-check|compile|verify|ci:test|e2e)\b/i,
  /(?:^|[;&|({"'\n]\s*|\b(?:npx|exec|run|dlx|uvx)\s+(?:-\S+\s+)*)(?:\S*[\\/])?(?:pytest|tox|nox|jest|vitest|mocha|ava|ctest|tsc|eslint|ruff|mypy|pyright|flake8|phpunit|rspec|make|ninja|msbuild|gcc|g\+\+|clang(?:\+\+)?|javac|rustc)(?:\.exe|\.cmd)?(?=$|\s)/i,
  /\bpy(?:thon[\d.]*)?(?:\.exe)?["']?\s+(?:-\w\s+)*(?:-m\s+(?:pytest|unittest|doctest|py_compile|compileall|mypy|build)|\S*manage\.py["']?\s+test)\b/i,
  /\b(?:node|tsx)(?:\.exe)?\s+(?:\S+\s+)*--(?:test|check)\b/i,
  /(?:^|[;&|({"'\n]\s*|\b(?:npx|bunx|pnpm|yarn|exec|run|dlx)\s+(?:-\S+\s+)*)(?:[^\s;|&]*[\\/])?(?:(?:playwright|just|bazel|nx|turbo)(?:\.exe|\.cmd)?\s+(?:[^\s;|&]+\s+)*?(?:[\w-]+:)?(?:test|e2e|build|check|verify|lint)|cypress(?:\.cmd)?\s+run)\b/i,
  /\b(?:cargo|go|dotnet|swift|mix|gradlew?|mvnw?|deno|zig|flutter|dart|cmake)(?:\.bat|\.cmd|\.exe)?\s+(?:\S+\s+)*?(?:-{0,2}|[\w:-]*:)(?:test|build|check|vet|verify|package|clippy|analyze|compile)\b/i,
  /(?:^|[\s;&|(])(?:node|tsx|python[\d.]*|py|deno run|bun|ruby|php|perl|bash|sh|pwsh|powershell|Rscript|&|\.)(?:\.exe)?\s+(?:-\S+\s+)*(?:["'][^"'\n]*?|\S*?)(?:test|spec|check|verif)\S*\.\w+/i,
  /(?:^|[\s;&|(])\.[\\/]\S*(?:test|check|build|verif)\S*/i,
];
/** The exit code says nothing about the check, or nothing was checked. */
const NO_CHECK = /--(?:version|help|list-?tests|collect-only|co|dry-run|fix|write|if-present|exit-zero|ignore-errors|fail-never)\b|\bmake\s(?:\S+\s+)*-\w*i\b|\|\|\s*(?:true|echo|:|exit 0)|;\s*(?:exit 0|true|echo\b)/i;
/** Without long rows of the same signs, which cost the expressions seconds, and without "CI=1", time and sudo in front of a program. */
const dense = text => String(text ?? '').replace(/([^]{1,9}?)\1{20,}/g, '$1').replace(/(^|[;&|({"'\n]\s*)(?:(?:[A-Za-z_]\w*=[^\s$`("']*|time|sudo)\s+)+/g, '$1');
/** The same without the words of a loop or an if, and without "$r =": what stands behind them is a command of its own, but its end is not that of the whole. */
const within = text => dense(text).replace(/(^|[;&|({"'\n]\s*)(?:(?:!|if|then|else|do|while|until)\s+|\$\w+\s*=\s*)+/g, '$1');
export const isCheck = (command, failed = false) => { const text = within(command); return (failed || !NO_CHECK.test(text)) && CHECKS.some(re => re.test(text)); };   // a bad end always says something
/** What may stand in front of a check so that its end is still the end of the command, and a program that gets its command in quotes: that one can hide everything. */
const FRONT = /^(?:(?:[\w.]+=\S*|&|time|sudo|npx|npm|pnpm|yarn|bun|uv\s+run|poetry\s+run)\s+)*(?:"[^"]*[\\/]|'[^']*[\\/]|[^\s"']*[\\/])?$/i, INNER = /^\S*?(?:node|tsx|py|python[\d.]*|sh|pwsh|powershell|cmd|perl|ruby|php)(?:\.exe)?["']?\s+(?:-\S+\s+)*(?:-\w*c|-p?e|-p|--eval|--print|-command|\/c)(?=\s)/i;
/** Is this part of a command nothing but a check? "echo npm test" is none. */
const onlyCheck = text => { const part = dense(text); return !NO_CHECK.test(part) && !INNER.test(part) && CHECKS.some(re => { const m = re.exec(part); return m && FRONT.test(part.slice(0, m.index + m[0].search(/\S/))); }); };
/** Can a red check in this command end like a good one? Only a check that stands alone, or at the end behind &&, tells its end. Everything else is not known, in every shell. */
const standsAlone = (name, command) => { const { list, odd } = partsOf(name, command); return !odd && list.length > 0 && list.every((p, i) => (!i || p.sign === '&&') && p.head === undefined); };
/** A command that only names a check: a commit, a pull request, a line of text, a file that is moved. The text of a commit may come from "$(cat <<EOF", and \` in it is only a sign. */
export const speaks = part => /^(?:git\s+(?:commit|tag|notes|stash|add|mv|rm)|gh\s+(?:pr|issue|release)|echo|printf|write-(?:host|output)|npm\s+pkg|sed|cp|mv|rm|touch|mkdir|find(?!.*\s-(?:exec|ok)))\s|^(?:set|add)-content\s[^()]*$/i.test(part) && !/\s&(?:\s|$)/.test(part.replace(/'[^']*'|"[^"]*"/g, '')) && !/[$<>]\(|`\w/.test(part.replace(/\$\(\s*cat\s*<<|(?<!\\)\\`/g, ''));
/** The checks that a command holds, wherever they stand: in a loop, in brackets, in the quotes behind bash -c. One that only names or mends something is none. */
function checksIn(text) {
  const found = []; text = within(text).replace(/\b(?:(?:(?:ba|da|z)?sh|pwsh|powershell|cmd)(?:\.exe)?["']?\s+(?:-\S+\s+(?:pipefail\s+)?)*(?:-\w*c|-command|\/c)|powershell(?:\.exe)?|eval|iex|invoke-expression|(?:node|tsx|py|python[\d.]*|perl|ruby|php)(?:\.exe)?["']?\s+(?:-\S+\s+)*(?:-c|-p?e|-p|--eval|--print))\s+["']/gi, '; ');
  while (found.length < 20) {
    const at = Math.min(...CHECKS.map(re => { const m = re.exec(text); return m ? m.index + m[0].search(/[^\s;&|({]/) : Infinity; })); if (at === Infinity) break;
    const end = /[;|&(){}"'\n`]|$/.exec(text.slice(at + 1)).index + at + 1, one = squeeze(text.slice(at, end).replace(/^(?:["']|exec\s+)|\s\d?>.*$|\s\\$/g, ''));
    if (!/--(?:version|help|list-?tests|collect-only|co|dry-run|fix|write)\b/.test(one)) found.push(one);
    text = text.slice(end);
  }
  return found;
}
export const hidesEnd = (name, command) => { const { list } = partsOf(name, command); return isCheck(command, true) && !(standsAlone(name, command) && list.some(p => onlyCheck(p.text)) && list.every(p => onlyCheck(p.text) || speaks(p.text) || !checksIn(p.text).length)); };
/** Only code: test_errors.txt is what a run printed. A folder with such a name counts when it is deleted. What a build made is no test of the project. */
const CODE = '\\.(?:[cm]?[jt]sx?|vue|svelte|py|ipynb|rb|go|rs|java|kts?|scala|groovy|cs|fs|vb|php|phpt|cpp|cc|cxx|c|mm?|swift|dart|exs?|erl|cljs?|hs|lua|jl|pl|t|[rR]|sh|bats|ps1|feature|sql)$';
const TEST_FILE = new RegExp('(?:^|[\\\\/])(?:test_[^\\\\/]+|[^\\\\/]+(?:[._-](?:test|spec)s?|Tests?)|tests?)' + CODE + '|(?:^|[\\\\/])(?:tests?|__tests__|spec)[\\\\/](?!(?:.*[\\\\/])?__init__\\.py$)(?:.*[\\\\/])?[^\\\\/]+' + CODE);
const TEST_FOLDER = /(?:^|[\\/])(?:tests?|__tests__|specs?)[\\/]?$/, MADE = /(?:^|[\\/])(?:node_modules|dist|build|out|coverage|target|__pycache__)[\\/]/;
const REMOVES = /(?:^|[\s;&|({"'])(?:rm|del|erase|ri|unlink|remove-item|clear-content|git\s+rm)(?=\s|$)/i;
const MOVES = /(?:^|[\s;&|({"'])(?:move-item|rename-item|mv|move|mi|ren|rni)(?=\s)/i;
/** A test that gets a name under which no test runs is put aside: the same as deleted. To a folder it takes its name along. */
const putAside = part => { const to = part.replace(/[)}\s]+$/, '').split(/[\s"']+/).filter(w => w && !w.startsWith('-')).at(-1) ?? ''; return MOVES.test(part) && /\.\w+$/.test(nameOf(to)) && !TEST_FILE.test(to); };
/** Only a look, a run of tests or a commit: a file that is empty behind it was empty before. */
const looksAt = (name, part) => { const to = /\d?>{1,2}\s*([^\s&]\S*)/.exec(part), rest = to ? part.replace(to[0], '') : part; return !TEST_FILE.test(to?.[1] ?? '') && (onlyLooks({ name, args: { command: rest } }) || onlyCheck(rest) || /^git\s+(?:add|commit)\b/.test(rest)); };
const bare = text => String(text ?? '').replace(/\/\*[\s\S]*?\*\/|<!--[\s\S]*?-->/g, '').replace(/^\s*(?:\/\/|#|--).*$/gm, '').trim();
/** The marker lines the shell tools put last when a command did not end well. */
export const FAILED = /(?:^|\n)\[(?:exit code: -?\d+|killed by signal: [^\]\n]+|timed out after \d+ms|stopped: [^\]\n]+|a program in this command (?:ended with exit code -?\d+|was stopped before its end[^\]\n]*))\]$/;
const ENDED = /.*\[status: (?!running|stopping)(\w+)(?:, exit code: (-?\d+))?(?:; (a program in this command [^;\]]+))?[^\]]*\]/;   // the program: strata-results.mjs, tellEnds
const nameOf = path => String(path).split(/[\\/]/).pop();
/** A test run that found no test, or skipped them all, ends well and proves nothing, unless another part of it did run some. */
const NO_TESTS = /^[^\w\n]*(?:tests 0|pass 0|0 pass)[^\w\n]*$|\bcollected 0 items\b|\bno tests? (?:were )?(?:files?|ran|found|executed|is available|matches|to run)\b|\b(?:ran|running) 0 tests\b|\b0 passing\b|^[^\w\n]*0 (?:examples|runs),|^[^\w\n]*(?:Tests:? +)?\d+ skipped\b|^> Task :\S*test NO-SOURCE|\btest result: ok\. 0 passed|^[ \t]*Skipped! +- |^ok \| 0 passed|\b0 selected\b|^=+ \d+ deselected\b|^(\d+) examples?, 0 failures, \1 pending|^(\d+) runs, .*\b\2 skips|\bTests: (\d+), Assertions: 0, (?:Skipped|Incomplete): \3\b/im;
const SOME_TESTS = /\b(?:pass|ran|passed:) +[1-9]|\b[1-9]\d* (?:pass|passed|passing|failed)\b|^ok\s+(?=[\w.])(?!.*(?:\[no tests to run\]|# SKIP))|^> Task :\S*\btest(?: UP-TO-DATE| FROM-CACHE)?\s*$/im;
export const foundNoTest = text => { const said = text.replace(/\bRan (\d+) tests?\b(?=[^\n]*\s+OK \(skipped=\1\))/g, 'Ran 0 tests'); return (NO_TESTS.test(said) && !SOME_TESTS.test(said)) || (/^[ \t]*--- SKIP: /m.test(said) && !/^[ \t]*--- (?:PASS|FAIL): /m.test(said)); };   // go says "ok" also when each test was skipped

/** The output of a program that no reader knows says that something failed, whatever its exit code says: a small test script of the model often ends with 0. */
const SAYS_RED = /^[^\w\n]{0,9}(?:FAIL(?:ED|URE)?|not ok|Error)\b|\bFAILED\b|[✗✘✖❌]/m, COUNTS_RED = /\b[1-9]\d* (?:\w+ )?fail(?:ed|ures?|ing)\b|\bfail(?:ed|ures?)?\s*[:=]\s*[1-9]|\b(?:tests?|checks?) (?:\w+ )?failed\b|\b(\d+)\/(?!\1\b)\d+ (?:\w+ )?pass|\bAssertionError\b/i;
const NONE_RED = /\b(?:0|no|zero) (?:\w+ ){0,2}fail\w*|\bfail\w*\s*[:=]\s*0\b|✖ \d+ problems? \(0 errors/gi;
export const saysRed = text => { if (testTotals(text)) return false; const said = tidy(text).replace(NONE_RED, ''); return SAYS_RED.test(said) || COUNTS_RED.test(said); };
/** A shell call that never ran: a wrong argument, a card that the person denied, a mode that does not allow it, a program that could not start. The shell tools give a bad end in the text and no
 *  error, so an error is one of these, but for a call that was cancelled or ran too long, and one whose end the Harness did not see (dsh-tools, toolAbortedResult; dsh-session, CLOSER_TEXT). */
export const neverRan = message => message?.isError === true && !/^Error: tool call (?:aborted$|timed out)|^The (?:tool call was interrupted after|history inherited)/.test(textOf(message));

/** What the model reads before the output of a check that the closed box did not let start (strata-gate.mjs, couldNotRun). The box itself does not open any further. */
export const BOX_NOTE = '[This mode does not let a program start another program and read its output, so this check could not run. That is not a failed check. Tests of Node run with: node --test --test-isolation=none. If there is no such way, say in your answer that this was not checked.]';

export const argsOf = data => { const args = data?.arguments; try { return (typeof args === 'string' ? JSON.parse(args) : args) ?? {}; } catch { return {}; } };
export const textOf = message => (message?.content ?? []).map(p => p?.text ?? '').join('\n').trimEnd();
/** The background job that a shell call became. The shell tool says so with its whole answer or with its last words; anywhere else a program printed it. */
export const jobStarted = message => { const m = /^started background job ([\w-]+)\s*(?:\n\[Ignored, [^\n]*)?$|(?:^|\n)\[still running after \d+ms; moved to background job ([\w-]+)\](?:\nThe command keeps running[^\n]*)?\s*$/.exec(message?.content?.[0]?.text ?? ''); return m?.[1] ?? m?.[2]; };
/** The background job whose end a message of the Harness tells. */
export const jobNoticed = data => (data?.source?.kind === 'tool-jobs' ? /^background job (\S+) /.exec(textOf(data))?.[1] : undefined);
/** The same end as the log of the session holds it (job/settled), at once: the notice waits for the next step. '' when the assistant or the app ended it. */
export const jobSettled = data => (data?.cause === 'producer' ? `[status: ${data.status}${data.detail ? ', ' + data.detail : ''}]` : '');
/**
 * How a background job ended, from its notice or from job_output, whose last line is the status: null while it runs, else its bad end (mark), or
 * unknown: true when it was ended from outside, could not run, or found no test.
 * early: true when it still runs, but the shell has said that a program in it failed. The shell says so behind the last command: only something the
 * command left behind, such as a server, still runs. No later read holds that line again, so nothing that is read later changes this end.
 */
export function jobEnd(text) {
  const last = text.lastIndexOf('\n') + 1, end = ENDED.exec(text.slice(last));
  const at = end ? last : Math.max(text.lastIndexOf('\n[status: '), text.lastIndexOf('\n[still running after '), 0);
  const said = FAILED.exec(text.slice(0, at).trimEnd())?.[0].trim().slice(1, -1) ?? null, early = !end && !!said?.startsWith('a program in this command');
  if (!end && !early) return null;
  const mark = Number(end?.[2] ?? 0) ? 'exit code: ' + end[2] : end?.[1] === 'failed' ? 'status: failed' : said ?? end?.[3] ?? null;
  const killed = end?.[1] === 'killed'; return { mark, early, killed, unknown: killed || text.startsWith(BOX_NOTE) || (!mark && foundNoTest(text)) };
}
const newest = acts => acts.sort((a, b) => b.when - a.when || b.run - a.run).slice(0, 2);
/** Tools of other programs, which can write files as well. A page in the browser is none, unless it is saved. */
const OTHERS = /^(?:mcp__(?!browser__|strata-visual-browser__|strata-memory__)|(?:workflow|run_code)$)/;
/**
 * What the app saw while a goal was worked on. It judges nothing: a command that looks like a check failed and did not end well since then, one ended without an error, or nobody saw how it
 * ended; and what the assistant did after it. A command that is taken for a check by mistake does no harm: that it ended so is true. Fed with the events of a goal run; one for a goal, or
 * for a whole list. `saved` is what a restart of the app must not forget, `said` what the goal says at its end (agent-bridge.mjs keeps and prints them).
 */
export class GoalProof {
  calls = new Map();
  jobs = new Map();     // background job -> its command, what was read of its end (over), and whether it is at an end (done)
  open = [];            // checks that did not end well for certain: { id, say, how: 'failed', 'but' (0, and its output speaks of a failure), 'none' (no test) or null (nobody saw it), when, needs: the checks in it that have to end well, job }
  greens = new Map();   // check -> how it reads, when it began (its run is the whole number of that), and the job in which it ended well
  acts = [];            // the two newest things that are no look, of the assistant and its helpers: { say, run: its number, when: it was last at work }
  now = 0;              // each command has a higher number than the one before it
  end = null;           // { id, said }: the goal that is over, and the sentences at its end (agent-bridge.mjs)
  touched = new Map();  // test file that an edit or a command named -> this run emptied or deleted it
  own = new Set();      // test.js and the like that this run made itself: often only a trial, which may go again
  constructor(root = null, saved = null) { this.root = root; this.top = resolve(root ?? '/'); this.recall(saved); }
  get saved() {
    const open = this.open.map(({ job, ...e }) => e), greens = [...this.greens].map(([key, { say, when }]) => [key, say, when]);
    return this.touched.size || open.length || greens.length || this.end ? { files: [...this.touched].slice(-500), open, greens, acts: this.#newest, end: this.end } : null;
  }
  /** What was saved; also later, when another program held the file at the start. All of it is older than what this run saw. */
  recall(saved) {
    const list = x => (Array.isArray(x) ? x : []), num = Number.isFinite, open = list(saved?.open).filter(e => typeof e?.id === 'string' && typeof e.say === 'string' && list(e.needs).length && e.needs.every(k => typeof k === 'string') && num(e.when)), greens = list(saved?.greens).filter(g => typeof g?.[0] === 'string' && typeof g[1] === 'string' && num(g[2])), acts = list(saved?.acts).filter(a => typeof a?.say === 'string' && num(a.run) && num(a.when));
    const before = 1 + Math.ceil(Math.max(0, ...open.map(e => e.when), ...greens.map(g => g[2]), ...acts.map(a => a.when)));
    for (const f of list(saved?.files)) if (typeof f?.[0] === 'string') this.touched.set(f[0], f[1] === true || !!this.touched.get(f[0]));
    this.open.unshift(...open.map(e => ({ ...e, when: e.when - before })));
    this.open = this.open.map(e => ({ ...e, needs: e.needs.filter(k => !(this.greens.get(k)?.when > e.when)) })).filter(e => e.needs.length);
    for (const [key, say, when] of greens) if (!this.greens.has(key)) this.greens.set(key, { say, when: when - before });
    this.acts = newest([...this.acts, ...acts.map(a => ({ ...a, run: a.run - before, when: a.when - before }))]);
    if (typeof saved?.end?.id === 'string' && Array.isArray(saved.end.said)) this.end ??= saved.end;
  }

  /** `helper`: the event is one of this helper. What it changes counts, its own checks do not. */
  observe({ type, data } = {}, helper = '') {
    if (type === 'tool/call') { this.calls.set(helper + data?.callId, { name: data?.name, args: argsOf(data) }); return; }
    if (helper && type !== 'tool/result') return;
    if (type === 'job/settled') { this.#ended(data?.jobId, jobSettled(data)); return; }
    if (type === 'user/message') { this.#ended(jobNoticed(data), textOf(data)); return; }
    if (type !== 'tool/result') return;
    const m = data?.message, id = helper + m?.toolCallId, call = this.calls.get(id); this.calls.delete(id);
    if (!call) return;
    const { name, args } = call, text = textOf(m);
    if (name === 'write' || name === 'edit') {
      if (m.isError) return;
      const file = this.#path(String(args.file_path ?? '')), empty = !bare(name === 'edit' ? args.new_string : args.content);
      const made = data.meta?.operation === 'create'; if (made && /^tests?\./.test(nameOf(file)) && !this.touched.get(file)) this.own.add(file);
      if (this.#isTestFile(file) && !(empty && made)) this.touched.set(file, empty && (name === 'write' || !!this.touched.get(file)));
      const at = this.root ? relative(this.root, file) : file; this.#did(short(`${name} ${/^\.\.|^$/.test(at) ? file : at}`.replaceAll('\\', '/')));
    } else if (isShell(name)) {
      if (neverRan(m)) return;
      const bad = FAILED.exec(text)?.[0].trim(), job = jobStarted(m); this.#names(name, args.command, args.workdir, !m.isError && !bad);
      if (onlyLooks({ name, args })) return;
      const run = this.#read(name, args.command, args.workdir), box = text.startsWith(BOX_NOTE);
      if (box && !job) return;   // it did not run
      if (!job || helper) this.#didAll(run);
      if (helper) return;
      if (!job) { this.#ran(run, text, bad, m.isError); return; }
      this.jobs.set(job, run); if (run.checks.length) this.#leave(run, null, job); this.#ended(job, text);
    } else if (name === 'job_output' && !helper) this.#ended(args.job_id, text);
    else if (!m.isError && (OTHERS.test(name) ? manualDecision({ name, arguments: args }) : /update_html$/.test(name) && args.filePath)) this.#did(name.replace(/^mcp__/, '').replaceAll('__', ' '));
  }

  /** Something ran that is no look, here or in a helper. */
  #did(say, run = ++this.now, when = run) { this.acts = newest([...this.acts, { say, run, when }]); }
  /** A command is at its end. What stands behind its last check in a row of && ran after that check. */
  #didAll(run, when = run.when) { this.#did(run.say, run.when, when); const i = run.parts.findLastIndex(p => !p.look), check = run.plain ? run.parts.findLastIndex(p => p.check) : -1; if (check >= 0 && i > check) this.#did(run.parts[i].say, run.when + i / 1000, when + i / 1000); }
  /** The same with what still runs in the background: it may do something at any time. */
  get #newest() { return newest([...[...this.jobs.values()].filter(r => !r.done).map(r => ({ say: r.say, run: r.when, when: this.now + 1 })), ...this.acts]); }

  /** The words of a command for the person: with its folder when that is not the one of the goal. */
  #say(words, at) {
    return short(at !== null && at !== this.top ? `cd ${relative(this.top, at)} && ${words}` : words);
  }

  /** The checks in a command: { key: its words and its folder, say }. `plain`: only checks and other programs in a row of &&, so its end is theirs. */
  #read(name, command, workdir) {
    const { list, odd } = partsOf(name, command), words = squeeze(String(command ?? '')), top = resolve(this.top, String(workdir ?? '')), goes = /(?:^|[\s({"'`;])(?:cd|chdir|sl|pushd|popd|(?:set|push|pop)-location)(?=\s|$)/i;
    // A folder that is not known is named by the whole command. In a command that is not understood only a cd in front of all is sure.
    const key = (text, at) => { const k = (at === null ? words : process.platform === 'win32' ? at.toLowerCase() : at) + '\n' + text; return k.length > 300 ? createHash('sha1').update(k).digest('hex') : k; };
    let at = odd && list.some((p, i) => i && goes.test(p.text)) ? null : top, first = words;
    const parts = list.map((p, i) => {
      const text = squeeze(p.head && onlyLooks({ name, args: { command: p.tail } }) ? p.head : p.text), says = speaks(text) && (!p.head || text === squeeze(p.head)), look = /^(?:cd|chdir|sl|pushd|popd|(?:set|push|pop)-location)(?=\s|$)/i.test(text) || onlyLooks({ name, args: { command: text } }) || (name === 'pwsh' && /^(?:"[^"]*"|'[^']*')$/.test(text));
      if (goes.test(text) && !says) {
        const to = /^(?:cd|chdir|sl|set-location)\s+(?:"([^"$`]+)"|'([^']+)'|([^\s"'$`~-][^\s"'$`]*))$/i.exec(text)?.slice(1).find(Boolean); at = at !== null && to ? resolve(at, to) : null;
        if (!i && at === this.top) first = words.replace(/^\S+ (?:"[^"]*"|'[^']*'|\S+) ?(?:&&|;) (?=\S)/, '');   // into the folder of the goal: the person need not read it
      }
      return { look, says, say: this.#say(text, at), check: onlyCheck(text) ? { key: key(text, at), say: this.#say(at === null ? words : text, at) } : null, hidden: look || says ? [] : checksIn(p.text).map(text => key(text, at)) };
    }), plain = standsAlone(name, command) && parts.every(p => p.check || !p.hidden.length);
    return { name, id: key(words, top), say: first === words ? this.#say(words, top) : this.#say(first, this.top), when: ++this.now, plain, parts, checks: plain ? parts.flatMap(p => p.check?.key ?? []) : parts.flatMap(p => p.hidden), piped: list.some(p => p.head) };
  }

  /** The end of a command: `bad` is the mark of a bad one, `unknown`: nobody can say how it ended. */
  #ran(run, text, bad, unknown = false, job) {
    const { checks, id } = run, totals = testTotals(text), red = ((totals?.fail > 0 || totals?.red === true) && !run.parts.every(p => p.look || p.says)) || (checks.length > 0 && saysRed(text));   // the text of a commit is no report
    if (unknown || /stopped/.test(bad)) { if (checks.length) this.#leave(run, null, job); }
    else if (bad) { if (checks.length || red) this.#leave(run, red || !(run.piped && run.name === 'bash') ? 'failed' : null, job); }   // in bash a pipe ends like its last program: "npm test | grep fail" says nothing about the test
    else if (red) this.#leave(run, 'but', job);
    else if (foundNoTest(text)) { if (checks.length || this.open.some(e => e.id === id)) this.#leave(run, 'none', job); }   // it has the newer word: the model may have skipped a red test
    else {
      this.open = this.open.filter(e => e.id !== run.id || e.when > run.when);
      if (!run.plain) { if (checks.length) this.#leave(run, null, job); }
      else for (const [i, { check }] of run.parts.entries()) if (check) {
        if (!(this.greens.get(check.key)?.when > run.when)) this.greens.set(check.key, { say: check.say, when: run.when + i / 1000, job });
        this.open = this.open.map(e => (e.when > run.when ? e : { ...e, needs: e.needs.filter(k => k !== check.key) })).filter(e => e.needs.length);
      }
    }
  }
  /** A check that did not end well for certain. One in the background may still turn out as one that could not run, so what was known before stays until then. */
  #leave(run, how, job) {
    const needs = (run.checks.length ? run.checks : [run.id]).filter(k => !(this.greens.get(k)?.when > run.when));
    if (!job) this.open = this.open.filter(e => e.id !== run.id || e.when > run.when);
    if (needs.length) this.open.push({ id: run.id, say: run.say, how, when: run.when, needs, job });
  }

  /** A command that ran in the background. Its output, read later, can correct what the notice said; what says no more than that is no news. */
  #ended(id, text) {
    const run = this.jobs.get(id), end = run && jobEnd(text), box = text.startsWith(BOX_NOTE); if (!end) return;
    if (!end.early && !run.done) { run.done = true; if (!box) this.#didAll(run, ++this.now); }
    if (run.early) return;
    const said = JSON.stringify([end.mark, end.unknown, testTotals(text)?.fail > 0, saysRed(text)]); if (run.over && (run.over === said || said === '[null,false,false,false]')) return;
    run.over = said; run.early = end.early; this.open = this.open.filter(e => e.job !== id); for (const [key, g] of this.greens) if (g.job === id) this.greens.delete(key);
    if (!box) this.#ran(run, text, end.mark, end.killed, id);
  }

  #path(file, base = this.root) { return this.root ? resolve(base, file) : nameOf(file); }
  #isTestFile(file, removed = false) { const name = this.root ? relative(this.root, file) : file; return !MADE.test(name) && (TEST_FILE.test(name) || (removed && TEST_FOLDER.test(name))); }
  /** Each part of a command, split without a look at quotes, and the full path of a word in the folder that this part runs in. */
  *#parts(command, workdir) {
    let base = resolve(this.root ?? '/', String(workdir ?? '')); const back = []; command = String(command ?? '');
    if (this.root) command = command.replace(new RegExp(this.root.split(/[\\/]+/).filter(Boolean).map(RegExp.escape).join('[\\\\/]+') + '(?![^\\\\/"\'\\s;|)])', process.platform === 'win32' ? 'gi' : 'g'), () => '$ROOT');   // a folder name can hold spaces
    const at = (word, base) => { word = word.replace(/^\$PWD(?:\.Path)?[\\/]/i, ''); const inside = /^[\\/]*\$ROOT(?=[\\/]|$)/.exec(word)?.[0]; return inside ? resolve(this.root, '.' + word.slice(inside.length)) : resolve(base, word); };
    for (const part of String(command ?? '').replace(/(?<!\w)@(["'])\r?\n[\s\S]*?(?:\n\1@|$)/g, "''").split(/;|\n|&&|\|\|/).map(p => p.trim())) {
      const go = /^[\s({]*(?:cd|chdir|sl|set-location|(push-location|pushd))\s+(?:-\w+\s+)?["']?([^"'|)}]+)/i.exec(part);
      if (go) { if (go[1]) back.push(base); base = at(go[2].trim(), base); }
      else if (/^[\s({]*(?:pop-location|popd)\b/i.test(part)) base = back.pop() ?? base;
      const here = base; yield [part, word => at(word, here)];
    }
  }
  /** The test files that a command names, part for part: only the part that removes something removes it. */
  #names(name, command, workdir, done) {
    for (const [part, at] of this.#parts(command, workdir)) {
      const removed = done && (REMOVES.test(part) || putAside(part)), look = looksAt(name, part), words = [];
      // A quoted name can hold spaces. Behind -c and the like the quotes hold a command, and its words count.
      const rest = part.replace(/(["'])(.*?)\1/g, (all, quote, inner, i) => { if (!/\s/.test(inner) || /["'()]/.test(inner) || /\s-(?:c|lc|e|m|am|command|message)\s+$/i.test(part.slice(0, i)) || !(TEST_FILE.test(inner) || TEST_FOLDER.test(inner))) return all; words.push(inner); return ' '; });
      for (const word of [...words, ...rest.split(/[\s"'`|&<>(){},=]+/)]) {
        if (!(TEST_FILE.test(word) || (removed && TEST_FOLDER.test(word))) || (word.includes('*') && look)) continue;
        const file = this.root ? at(word) : nameOf(word); if (this.#isTestFile(file, removed) && !(look && this.#empty(file))) this.touched.set(file, (removed && !this.own.has(file)) || !!this.touched.get(file));
      }
    }
  }

  /** A loop over *.test.mjs names no file: the files it means are looked for, in at most 3000 names. */
  #meant(pattern) {
    let seen = 0; const dir = pattern.slice(0, pattern.search(/[^\\/]*\*/));
    try { return globSync('**/' + pattern.slice(dir.length).replaceAll('\\', '/'), { cwd: dir, exclude: name => ++seen > 3000 || /^(?:node_modules|\.git|dist|build|out|coverage|target)$/.test(name) }).map(f => resolve(dir, f)); } catch { return []; }
  }
  /** The test files that hold no test any more. The disk says it: a file can be emptied in many ways, and be put back. */
  #empty(file) { const inside = this.root && relative(this.root, file); try { return !inside || inside.startsWith('..') || isAbsolute(inside) ? null : !bare(readFileSync(file, 'utf8').replace(/[\0\ufffd]/g, '')) && nameOf(file) !== 'conftest.py'; } catch { return existsSync(file) ? false : null; } }
  get spoiled() {
    const flat = [...this.touched].flatMap(([file, gone]) => { const meant = this.root && file.includes('*') ? this.#meant(file) : []; return meant.length ? meant.map(f => [f, false]) : [[file, gone]]; });
    return [...new Set(flat.filter(([file, gone]) => this.#empty(file) ?? gone).map(([file]) => nameOf(file)))];
  }

  #emptied() { const spoiled = this.spoiled; return spoiled.length ? [line('It emptied or deleted a test file: {0}.', spoiled.slice(0, 3).join(', '))] : []; }
  /** What is known of the checks now. One that ran again since then has the newer word, and nobody else. */
  get #seen() {
    const { open } = this, by = (a, b) => b.when - a.when, live = open.filter(e => !e.needs.every(k => open.some(n => n.when > e.when && n.needs.includes(k)))).sort(by), [green] = [...this.greens].filter(([key]) => !open.some(e => e.needs.includes(key))).map(g => g[1]).sort(by);
    return { failed: live.find(e => e.how === 'failed'), but: live.find(e => e.how === 'but'), other: live.find(e => !e.how || e.how === 'none'), green, after: green && this.#newest.find(a => a.when > green.when && a.run !== Math.floor(green.when)) };
  }
  /** The newest check ended well, and nothing came after it. */
  get checked() { const { failed, but, other, green, after } = this.#seen; return !!green && !(failed || but || other || after); }
  /** Did anything check it at all? */
  get tried() { return this.open.length + this.greens.size > 0; }
  /** What a list says as well when it ends, the worst first: sentences with their keys. */
  get flaws() { const { failed, but } = this.#seen; return [...this.#emptied(), ...(failed ? [line('“{0}” failed and was not run again.', failed.say)] : []), ...(but ? [line('“{0}” ended without an error, but its output speaks of a failure.', but.say)] : [])]; }
  /** At most two facts, each true by itself. */
  get said() {
    const { other, green, after } = this.#seen, ok = green && [line('“{0}” ended without an error.', green.say), after ? line('“{0}” ran after it.', after.say) : line('The assistant changed nothing after it.')];
    const two = [other && [line(other.how ? '“{0}” ended without an error and ran no test.' : 'How “{0}” ended is not known.', other.say)], ok].filter(Boolean);
    const facts = [...this.flaws.map(l => [l]), ...(green?.when > other?.when ? two.reverse() : two), ...(this.tried ? [] : [[line('Nothing checked it.')]])];   // the newer one first
    return [line('The assistant says the goal is done.'), ...facts.slice(0, 2).flat()];
  }
}
