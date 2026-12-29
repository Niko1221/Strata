/** Time-skip: a plan, a goal, and a fork at the step that matters most.
 *  1. The request becomes a plan with steps in a COPY of the project folder (A).
 *  2. One short question picks the lever: the step where a look at the results so far matters most (a fixed rule when the answer is unusable).
 *  3. A runs the plan step by step to its end.
 *  4. When A has finished the step before the lever, A is copied to B, and B gets an improvement plan made from the plan and A's results. With one model slot B waits for A.
 *  5. The person compares and keeps one (with a way back). Their own folder is not touched before that. */

import { createHash, randomUUID } from 'node:crypto';
import { chmodSync, closeSync, copyFileSync, existsSync, fstatSync, ftruncateSync, futimesSync, linkSync, lstatSync, mkdirSync, openSync, readFileSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync, writeSync } from 'node:fs';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import { diffRun, runImagePath, isNoisePath } from './timeskip.mjs';
import { copyTree } from './copy-tree.mjs';
import { isInside } from './chat-files.mjs';
import { awakeTimeout } from './util.mjs';
import { renameRetry, replaceFile, retryLocked, setAside } from './atomic-file.mjs';
import { isViewStep } from './agent/plan.mjs';

/** The note both agents carry on every step: the work is in a copy, unattended, on whatever machine this is. */
export const UNATTENDED = 'This work runs in a copy of the folder with nobody watching. Never open a visible window and never wait for a program to close. To check a web page use the headless browser tool if you have one; otherwise read the file and say plainly what you could not check. A check that cannot be done here is noted in one sentence and the step is finished.';

const SKIP = new Set(['.git', '.strata', '.timeskip', 'node_modules', '__pycache__']);
const TERMINAL = new Set(['completed', 'failed', 'cancelled', 'interrupted']);

/** The page has it in every language (src/lib/store.ts, plainTimeSkipError). */
const CUT_OFF = 'Strata was closed during this run.';
const INDEX = '.index.json', NEW = '-new', CHUNK = 65536, PAGE = 4096;

const hashOf = p => createHash('sha256').update(readFileSync(p)).digest('hex');
/** Deletes it; what another program holds goes another time. */
const drop = path => { try { rmSync(path, { recursive: true, force: true }); } catch { /* another time */ } };
const isFile = p => !!statSync(p, { throwIfNoEntry: false })?.isFile();
/** Readme.md and README.md are one file on Windows. */
const nameKey = rel => process.platform === 'win32' ? rel.toLowerCase() : rel;

/** Of .strata a copy has what was attached in the chat: a request can name it (Attached PDF: .strata/attachments/...). */
const leftBehind = src => { const [folder, name] = src.split(sep).slice(-2); return folder === '.strata' ? name !== 'attachments' : name !== '.strata' && SKIP.has(name); };
/** Copies a project for a trial, without dependencies and version control and without what is closed to the assistant: in a copy nothing would close it.
 *  No link in it leads out of it. Returns the links whose content is too big or cannot be read. */
export function copyProject(from, to, closedIn = () => () => false) {
  mkdirSync(to, { recursive: true });
  const rules = new Map(), closed = (src, folder) => { if (!rules.has(folder)) rules.set(folder, closedIn(folder)); return rules.get(folder)(src); };
  return copyTree(from, to, { apart: true, filter: (src, dest, behind = from) => src === from || (!leftBehind(src) && !closed(src, behind)) });      // not cpSync: see copy-tree.mjs
}

export function leverPrompt(request, steps) {
  return [
    'Below is a plan for a request. Find the ONE biggest lever in it: the single step where stopping, checking the results so far and improving or changing direction would matter most for the quality of the final result.',
    'Rules: never step 1 (nothing exists yet to check); prefer the step right after the first real result exists and before the expensive or hard-to-undo part; choose exactly one step.',
    '',
    `Request: ${request}`,
    'Plan:',
    ...steps.map((s, i) => `${i + 1}. ${s.text}${s.detail ? ` (${s.detail})` : ''}`),
    '',
    'Answer with only this JSON on one line, no other words: {"step": <number>, "why": "<one short plain sentence: why checking here matters most>"}',
  ].join('\n');
}

/** { step, why }, or null. The step counts from 1, lies inside the plan and is not the first. */
export function parseLever(text, total) {
  const m = /\{[^{}]*"step"[^{}]*\}/s.exec(String(text ?? ''));
  if (!m) return null;
  try {
    const j = JSON.parse(m[0]);
    const step = Number(j.step);
    if (!Number.isInteger(step) || step < 2 || step > total) return null;
    const why = String(j.why ?? '').replace(/\s+/g, ' ').trim().slice(0, 220);
    return { step, why: why || 'This is where the results so far are worth checking.' };
  } catch { return null; }
}

/** The step after the first one that makes something. */
export function defaultLever(steps) {
  const n = steps.length;
  const making = steps.findIndex((s, i) => i >= 1 && /\b(write|create|build|draw|implement|generate|make|design|code|add)\b/i.test(s.text));
  let step = making >= 0 ? Math.min(n, making + 2) : Math.ceil(n / 2) + 1;
  step = Math.max(2, Math.min(n, step));
  return { step, why: 'Chosen by a default rule (the answer from the model could not be used): the first results exist after the step before it.', defaulted: true };
}

export function improvementPrompt({ request, steps, lever, doneSummaries }) {
  return [
    'You are improving work that is already in progress in this folder. Read .timeskip/context.md and the files first (you may only look, not change anything).',
    `Original request: ${request}`,
    'Original plan:',
    ...steps.map((s, i) => `${i + 1}. ${s.text}`),
    `Steps 1 to ${lever.step - 1} are done in this folder${doneSummaries.length ? ': ' + doneSummaries.join(' ') : '.'}`,
    `Step ${lever.step} ("${steps[lever.step - 1]?.text}") is the checkpoint, chosen because: ${lever.why}`,
    '',
    'Write an IMPROVEMENT PLAN: the numbered steps that should now finish the work, improving or changing direction wherever the results so far show a better way. 2 to 8 short steps. Put a short heading line before the list.',
  ].join('\n');
}

const ROLLBACK_MAX_RUNS = 3;
const ROLLBACK_MAX_AGE_MS = 48 * 3600_000;

export function createForkTimeskip({ agent, dir, closed = () => false, closedIn = () => closed, notify = () => {}, now = Date.now, stepTimeoutMs = 15 * 60_000, log = console.warn }) {
  mkdirSync(dir, { recursive: true });
  const runs = new Map();     // id -> internal run

  const pub = r => ({
    id: r.id, kind: 'fork', phase: r.phase, workspace: r.workspace, prompt: r.prompt, startedAt: r.startedAt / 1000, finishedAt: r.finishedAt ? r.finishedAt / 1000 : null,
    attempts: [], checkpoints: [], selectedCheckpoint: null, decision: r.decision ?? null, needsUserReview: r.phase === 'completed' && !!r.b?.root && !r.decision,
    half: r.todo?.length ? { files: r.todo, folder: join(dir, r.id, 'rollback'), ...(r.lost?.length ? { lost: r.lost } : {}) } : null, error: r.error, plan: r.plan, lever: r.lever, a: r.a, b: r.b, labels: { original: 'A', updated: 'B' }, activity: r.activity,
  });
  const here = (r, rel, root = r.workspace) => { const at = join(root, rel); return isFile(at) ? hashOf(at) : null; };
  const saveFile = r => join(dir, r.id, 'run.json');
  const save = r => { mkdirSync(join(dir, r.id), { recursive: true }); replaceFile(saveFile(r), JSON.stringify({ ...pub(r), todo: r.todo })); };
  const persist = r => { try { save(r); } catch { /* memory only */ } };

  const hasCopies = runDir => ['A', 'B'].some(v => existsSync(join(runDir, v)));
  function pruneRollbacks() {
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    const cutoff = now() - ROLLBACK_MAX_AGE_MS, found = [];
    for (const entry of entries) {
      const id = entry.name, runDir = join(dir, id), back = join(runDir, 'rollback');
      // Half copied or unreadable: these files can be the only originals.
      if (!entry.isDirectory() || !existsSync(back) || !runs.has(id) || runs.get(id).todo?.length) continue;
      try { found.push({ id, runDir, back, mtimeMs: statSync(back).mtimeMs }); } catch { /* gone */ }
    }
    found.sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (const [i, { id, runDir, back, mtimeMs }] of found.entries()) {
      if (mtimeMs > cutoff && i < ROLLBACK_MAX_RUNS) continue;
      if (runs.get(id).decision) for (const v of ['A', 'B']) drop(join(runDir, v));
      drop(back);
      if (!hasCopies(runDir)) { drop(runDir); runs.delete(id); }
    }
  }

  /** Puts the originals back. `r.todo` (in run.json): the files that still have to go back. One that is back is the person's again and never touched twice.
   *  null: Keep was cut off, so any file can be one of them. []: all are back, only the folder is still there.
   *  Over a whole version: refused when the person saved one of the files since. Over a part of one (no decision): every file that is known goes back, the page names
   *  the others. Nothing of the person is overwritten, and their originals stay in the rollback folder.
   *  `r.lost`: the original is gone from that folder. The person hears it once; the next try ends without it. */
  function putBack(r) {
    const at = join(dir, r.id), back = join(at, 'rollback'), index = readIndex(back), saved = originals(back), created = new Set(index?.created ?? []), cut = !r.decision;
    // What the version made goes first: a folder of it can stand where a file was.
    const files = (cut && r.todo) || [...new Set([...created, ...saved.keys(), ...Object.keys(index?.applied ?? {})])], todo = [], lost = [], left = [];
    let why = null;
    const changed = () => new Error(`refusing to overwrite: ${left.slice(0, 5).join(', ')} changed after this version was kept.`);
    if (!existsSync(r.workspace)) { if (cut) { r.todo = files; persist(r); } throw away(r); }
    for (const rel of files) try {
      const is = here(r, rel), had = saved.has(rel), was = had ? hashOf(saved.get(rel)) : null, copies = ['A', 'B'].map(v => join(at, v, rel)).filter(isFile);
      const known = index?.applied && rel in index.applied ? [index.applied[rel]] : copies.map(hashOf);
      // The original is gone from the rollback folder: done, unless the file of the version is still there and nobody was told.
      if (!had && !created.has(rel)) { if (known.includes(is) && !r.lost?.includes(rel)) lost.push(rel); continue; }
      if (is === was) continue;
      const ours = known.includes(is) || (cut ? is === null || copies.some(p => cutShort(join(r.workspace, rel), saved.get(rel), p)) : !known.length);
      (ours ? todo : left).push(rel);
    } catch (e) { if (!cut) throw e; why ??= e; left.push(rel); }
    if (!cut) {
      if (left.length) throw changed();
      const kept = r.decision;
      r.decision = null; r.todo = [...todo, ...lost];
      try { save(r); } catch (e) { r.decision = kept; r.todo = null; throw e; }
    }
    r.lost = lost;
    const held = everyFile(todo, rel => {
      const from = saved.get(rel), to = join(r.workspace, rel);
      if (!from) rmSync(to, { force: true });
      else if (!index?.linked?.includes(rel) || !link(from, to)) placeFile(from, to);
    });
    left.push(...held.left);
    if (left.length || lost.length) {
      r.todo = [...left, ...lost]; persist(r);
      throw why ?? held.why ?? (left.length ? changed() : new Error(`The originals of these files are gone from ${back}: ${fewOf(lost)}`));
    }
    r.todo = [];
    // One rename ends it, to a name of its own: another program can hold a file in there. When it fails, the next start or Keep does it.
    const done = `${back}-done-${Date.now()}`;
    try { renameRetry(back, done, 3000); rmSync(done, { recursive: true, force: true }); }
    catch { try { save(r); } catch { throw inUse(back); } }   // on the disk these files would still have to go back
  }
  /** Rollback folders that were not finished, or are done with. */
  const dropOld = runDir => { for (const name of readdirSync(runDir)) if (name.startsWith('rollback-')) drop(join(runDir, name)); };

  function sweepAndReloadOnStartup() {
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
    const cutoff = now() - ROLLBACK_MAX_AGE_MS;
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const runDir = join(dir, entry.name), back = join(runDir, 'rollback'), hasBack = existsSync(back);
      const usable = p => !!p && typeof p === 'object' && p.id === entry.name && !!p.workspace;
      let parsed;
      try { parsed = JSON.parse(retryLocked(() => readFileSync(join(runDir, 'run.json'), 'utf8'))); }
      catch (e) { if (e.code && e.code !== 'ENOENT') continue; }   // held by another program: the next start reads it
      if (!usable(parsed) && hasBack) {
        // These can be the only originals: never deleted. The index of the rollback names the run too (not in older versions).
        parsed = readIndex(back)?.run;
        if (!usable(parsed)) {
          if (existsSync(join(runDir, 'run.json'))) try { setAside(join(runDir, 'run.json'), () => {}); } catch { /* it stays as it is */ }
          log(`[strata] The record of a Time-skip run could not be read. The original files are kept in ${back}`); continue;
        }
      }
      if (!usable(parsed) || parsed.phase === 'cancelled') { drop(runDir); continue; }
      const cutOff = !TERMINAL.has(parsed.phase), id = parsed.id;
      const r = {
        id, chatId: null, prompt: String(parsed.prompt ?? ''), workspace: resolve(parsed.workspace),
        phase: parsed.phase === 'completed' ? 'completed' : 'failed',
        startedAt: Number(parsed.startedAt ?? 0) * 1000,
        finishedAt: cutOff ? now() : Number(parsed.finishedAt ?? parsed.startedAt ?? 0) * 1000,
        decision: parsed.decision ?? null,
        todo: hasBack && Array.isArray(parsed.todo) ? parsed.todo : null,
        error: parsed.error ?? (cutOff ? CUT_OFF : null),
        plan: parsed.plan ?? null, lever: parsed.lever ?? null,
        a: { ...(parsed.a ?? { state: 'done' }), root: join(runDir, 'A') },
        b: parsed.b ? { ...parsed.b, ...(parsed.b.root ? { root: join(runDir, 'B') } : {}) } : null,
        activity: cutOff ? null : parsed.activity ?? null, stopping: false, chats: [],
      };
      if (!r.finishedAt) try { r.finishedAt = statSync(runDir).mtimeMs; } catch { /* gone */ }
      if (cutOff) { for (const v of [r.a, r.b]) if (v?.state && v.state !== 'done') v.state = 'stopped'; persist(r); }
      dropOld(runDir);
      if (hasBack && !r.decision) {
        // The app ended while Keep or "Put the original back" changed the folder.
        const open = r.todo?.length !== 0;
        try { putBack(r); if (open) log(`[strata] Strata was closed while Time-skip changed ${r.workspace}. The original files are back.`); }
        catch (e) { log(`[strata] Strata was closed while Time-skip changed ${r.workspace}. Not every original file is back (${e.message}) The folder for them is ${back}`); }
      }
      const hasA = existsSync(r.a.root), hasB = existsSync(join(runDir, 'B'));
      if (!hasBack && (r.finishedAt <= cutoff || (r.phase === 'completed' && !hasA && !hasB))) { drop(runDir); continue; }
      if (r.phase === 'failed' || (r.decision && !hasBack)) for (const v of ['A', 'B']) drop(join(runDir, v));
      runs.set(id, r);
    }
    pruneRollbacks();
  }
  sweepAndReloadOnStartup();
  const lastSent = new Map();
  const announce = r => {
    persist(r);
    const view = { id: r.id, phase: r.phase, activity: r.activity, plan: r.plan, lever: r.lever, a: r.a, b: r.b };
    const key = JSON.stringify(view);
    if (lastSent.get(r.id) !== key) { lastSent.set(r.id, key); notify('timeskip', JSON.parse(key)); }
  };
  const say = (r, code, text, args = {}) => { r.activity = { code, text, args }; announce(r); };
  // The page knows queued, checkpointing, generating, checking and completed; the other fields say the rest.
  const setPhase = (r, phase) => { r.phase = phase; announce(r); };

  async function ask(chatId, line, ws, choice) {
    let text = '';
    await agent.runTurn({ chatId, message: line, workspacePath: ws, choice, mode: 'plan', thinking: 'Low', onFrame: f => { if (f.type === 'delta') text += f.text; else if (f.type === 'resync' && f.replace) text = f.content ?? ''; } });
    return text;
  }

  /** Nothing more is begun: the person stopped the run, or A failed while B worked beside it. */
  const over = r => r.stopping || r.a.state === 'failed';
  const endOf = plan => plan?.steps.every(x => ['done', 'skipped'].includes(x.state)) ? 'done' : 'failed';
  const leftOut = plan => (plan.steps.some(x => x.state === 'skipped') ? 'A step that could not finish was left as it is.' : null);
  /** One step in its own session: twice when it ends early, at most `stepTimeoutMs`. One that cannot finish (too long, or a look in a browser where there is no screen)
   *  is left as it is with a note; any other that fails ends the version. Returns 'done' | 'skipped' | 'failed' | 'stopped'. */
  async function runOneStep(r, { tag, chat, plan, at, root, choice, thinking, history, onFrame }) {
    let finished = false, timedOut = false;
    for (let attempt = 0; attempt < 2 && !finished && !timedOut && !over(r); attempt++) {
      if (attempt) { agent.reopenPlan(chat); say(r, tag + '-retry', `${tag.toUpperCase()}, trying step ${at + 1} again…`, { step: at + 1 }); }
      agent.resetSession(chat);
      const turn = agent.planGoal({ chatId: chat, planId: plan.id, once: true, workspacePath: root, mode: 'unattended', choice, thinking, history, onFrame });
      let endTimeout;
      const raced = await Promise.race([turn.then(() => 'ended'), new Promise(res => { endTimeout = awakeTimeout(() => res('timeout'), stepTimeoutMs); })]);
      endTimeout();
      if (raced === 'timeout') { timedOut = true; try { await agent.stop(chat, { waitMs: 15_000 }); } catch { /* ending anyway */ } await turn.catch(() => {}); }
      if (over(r)) return 'stopped';
      finished = agent.planState(chat)?.steps[at]?.state === 'done';
    }
    if (finished) return 'done';
    if (timedOut || isViewStep(plan.steps[at].text)) {
      agent.skipStep(chat, at, timedOut ? 'This step took too long, so it was left as it is.' : 'Could not look at the page here; the files were checked instead.');
      say(r, tag + '-skip', timedOut ? `${tag.toUpperCase()}, step ${at + 1} took too long and was left as it is.` : `${tag.toUpperCase()}, step ${at + 1} (viewing the page) was skipped on this machine.`, { step: at + 1 });
      return 'skipped';
    }
    return 'failed';
  }

  async function runFlow(r, { choice, thinking, slots, history }) {
    const aChat = `ts:${r.id}:A`, bChat = `ts:${r.id}:B`, leverChat = `ts:${r.id}:lever`;
    r.chats = [aChat, bChat, leverChat];
    const stopped = () => over(r);
    let bDone = null;
    try {
      // 1. plan
      setPhase(r, 'checkpointing'); say(r, 'planning', 'Planning the work…');
      const missing = copyProject(r.workspace, r.a.root, closedIn);
      const note = UNATTENDED + (missing.length ? ` Not in this copy, because it lies outside the folder and is too big or cannot be read: ${fewOf(missing)}.` : '');
      writeFileSync(join(dir, r.id, 'base.json'), JSON.stringify(Object.fromEntries(walk(r.a.root).map(rel => [rel, hashOf(join(r.a.root, rel))]))));
      await agent.planCommand({ chatId: aChat, line: r.prompt, workspacePath: r.a.root, choice, thinking, history, mode: 'plan', onFrame: f => { if (f.type === 'status' && f.text) say(r, 'planning', f.text, f.args ?? {}); } });
      if (stopped()) return;
      const plan = agent.planState(aChat);
      if (!plan || plan.steps.length < 2) throw new Error('The assistant could not split this request into steps. Describe the steps you want, or use /goal instead.');
      agent.setPlanBriefing(aChat, note, r.prompt);
      agent.planControl({ chatId: aChat, planId: plan.id, action: 'approve' });
      r.plan = { id: plan.id, title: plan.title, steps: plan.steps.map(s => ({ id: s.id, text: s.text, detail: s.detail })) };
      announce(r);
      // 2. the lever
      say(r, 'choosing-lever', 'Choosing the step that matters most…');
      let lever = null;
      if (plan.steps.length >= 3) {
        try { lever = parseLever(await ask(leverChat, leverPrompt(r.prompt, plan.steps), r.a.root, choice), plan.steps.length); } catch { /* the default rule */ }
        if (stopped()) return;
        lever ??= defaultLever(plan.steps);
      }
      r.lever = lever ? { step: lever.step, total: plan.steps.length, text: plan.steps[lever.step - 1].text, why: lever.why, defaulted: !!lever.defaulted } : null;
      if (!r.lever) { r.b = { state: 'none', note: 'This plan is too short to be worth forking: only A runs.' }; }
      announce(r);

      // 3. A runs all the way; B forks when A has finished the step before the lever
      const doneSummaries = [];
      // Nobody waits for it yet: what goes wrong is noted here and never thrown.
      const startB = () => workB().catch(e => { r.b.state = 'failed'; r.b.note = 'B stopped: ' + String(e.message ?? e).slice(0, 160); announce(r); });
      const workB = async () => {
        r.b.state = 'planning'; r.b.waiting = false; say(r, 'b-planning', 'B: planning the improved path…');
        await agent.planCommand({ chatId: bChat, line: improvementPrompt({ request: r.prompt, steps: plan.steps, lever, doneSummaries }), workspacePath: r.b.root, choice, thinking, history, mode: 'plan', onFrame: () => {} });
        if (stopped()) return;
        const bp = agent.planState(bChat);
        if (!bp || bp.steps.length < 2) { r.b.state = 'failed'; r.b.note = 'The improvement plan could not be written, so only A is shown.'; announce(r); return; }
        agent.setPlanBriefing(bChat, note + ' This work continues from a first attempt that is already in this folder; its notes are in .timeskip/context.md (read them first). Improve on it where it is weak instead of starting over.', r.prompt);
        agent.planControl({ chatId: bChat, planId: bp.id, action: 'approve' });
        r.b.plan = bp.steps.map(s => ({ id: s.id, text: s.text }));
        r.b.state = 'running'; r.b.total = bp.steps.length; announce(r);
        for (let at = 0; at < bp.steps.length && !stopped(); at++) {
          const res = await runOneStep(r, { tag: 'b', chat: bChat, plan: bp, at, root: r.b.root, choice, thinking, history,
            onFrame: f => {
              if (f.type === 'error') r.b.note = String(f.message ?? '').slice(0, 240);
              if (f.type === 'goal' && f.goal?.blocked) r.b.note = String(f.goal.blocked).slice(0, 240);
              if (f.type === 'plan-step') { r.b.step = f.index; r.b.total = f.total; r.b.text = f.text; r.b.line = f.line; say(r, 'b-step', `B, ${f.line}`, { step: f.index, steps: f.total }); }
            } });
          if (res === 'stopped') return;
          if (res === 'failed') break;
        }
        const end = agent.planState(bChat);
        r.b.state = endOf(end);
        if (r.b.state === 'done') r.b.note = leftOut(end);
        if (r.b.state === 'failed') r.b.note = stopped() ? 'Stopped.' : 'B did not finish, so only A is shown.';
        announce(r);
      };
      const forkNow = () => {
        copyProject(r.a.root, r.b.root, closedIn);
        mkdirSync(join(r.b.root, '.timeskip'), { recursive: true });
        writeFileSync(join(r.b.root, '.timeskip', 'context.md'), [
          `# Work so far (copied from the first attempt, A)`, '', `Request: ${r.prompt}`, '', 'Plan:', ...plan.steps.map((s, i) => `${i + 1}. ${s.text}`), '',
          `Steps 1 to ${lever.step - 1} are done in this folder.`, ...r.a.summaries.map(s => `- ${s}`), '', `Checkpoint step ${lever.step}: ${plan.steps[lever.step - 1].text}`, `Why this step: ${lever.why}`, ''].join('\n'));
        r.b = { ...r.b, state: 'waiting', waiting: slots < 2, step: 0, total: 0 };
        doneSummaries.push(...r.a.summaries);
        announce(r);
        if (slots >= 2) bDone = startB();
      };
      if (r.lever) { r.b = { state: 'pending', root: join(dir, r.id, 'B'), waiting: slots < 2 }; }
      r.a.state = 'running'; r.a.total = plan.steps.length; setPhase(r, 'generating'); announce(r);
      // Each step has a session of its own, so a small window never fills up over a long plan. The fork happens between two steps: B gets the files of finished ones.
      for (let at = 0; at < plan.steps.length && !stopped(); at++) {
        const res = await runOneStep(r, { tag: 'a', chat: aChat, plan, at, root: r.a.root, choice, thinking, history,
          onFrame: f => {
            if (f.type === 'error') r.a.note = String(f.message ?? '').slice(0, 240);
            if (f.type === 'goal' && f.goal) r.a.goal = { phase: f.goal.phase, blocked: f.goal.blocked ?? null, round: f.goal.round };
            if (f.type === 'plan-step') {
              r.a.step = f.index; r.a.total = f.total; r.a.text = f.text; r.a.line = f.line;
              if (f.state === 'done') r.a.summaries.push(`${f.index}. ${f.text}${f.summary ? ': ' + f.summary : ''}`);
              say(r, 'a-step', `A, ${f.line}`, { step: f.index, steps: f.total });
            }
          } });
        if (res === 'stopped') return;
        if (res === 'failed') break;
        if (r.lever && at + 1 === r.lever.step - 1) { try { forkNow(); } catch (e) { r.b = { ...r.b, state: 'failed', note: 'B could not be prepared, so only A is shown.' }; } }
      }
      if (stopped()) return;
      const aEnd = agent.planState(aChat);
      r.a.state = endOf(aEnd);
      if (r.a.state === 'done') r.a.note = leftOut(aEnd);
      announce(r);
      if (r.a.state !== 'done') throw new Error('A did not finish the plan' + (r.a.note ? ' (' + r.a.note + ')' : r.a.goal?.blocked ? ' (' + r.a.goal.blocked + ')' : '') + ', so there is nothing to compare.');
      if (r.lever && slots < 2 && r.b.state === 'waiting') { say(r, 'b-waiting', 'A is done. B starts now (one model slot: B waited for A).'); bDone = startB(); }
      await bDone;
      if (stopped()) return;
      setPhase(r, 'checking'); say(r, 'comparing', 'Comparing A and B…');
      r.finishedAt = now();
      r.activity = r.b?.state === 'done' ? { code: 'ready', text: 'Both versions are ready. Compare A and B, then keep the one you like.', args: {} } : { code: 'ready', text: 'The result is ready.' + (r.b?.note ? ' ' + r.b.note : ''), args: {} };
      setPhase(r, 'completed');
    } catch (e) {
      if (r.stopping) return;
      r.a.state = 'failed';
      if (bDone) { await agent.stop(bChat, { waitMs: 8000 }).catch(() => {}); await bDone; if (r.b.state !== 'done') r.b.state = 'stopped'; }
      if (r.stopping) return;
      r.error = String(e.message ?? e).slice(0, 400); r.finishedAt = now(); r.activity = null; setPhase(r, 'failed');
    } finally {
      for (const c of r.chats) { try { agent.forget?.(c); } catch { } }
    }
  }

  return {
    /** `history`: what was said in the chat before; each step hears it. */
    start({ prompt, workspace, chatId = null, choice, thinking = 'Low', slots = 1, history = [] }) {
      const id = randomUUID().replaceAll('-', '');
      const r = { id, chatId, prompt: String(prompt ?? '').trim(), workspace: resolve(workspace), phase: 'queued', startedAt: now(), finishedAt: null, error: null, plan: null, lever: null, b: null, activity: { code: 'planning', text: 'Planning the work…', args: {} }, stopping: false,
        a: { state: 'pending', root: join(dir, id, 'A'), step: 0, total: 0, summaries: [] }, chats: [] };
      runs.set(id, r);
      announce(r);
      r.done = runFlow(r, { choice, thinking, slots, history });
      return pub(r);
    },
    has: id => runs.has(String(id)),
    status: id => { const r = runs.get(String(id)); return r ? pub(r) : null; },
    list: () => [...runs.values()].map(pub),
    byChat: chatId => [...runs.values()].find(r => r.chatId === chatId && !TERMINAL.has(r.phase))?.id ?? null,
    async stop(id) {
      const r = runs.get(String(id)); if (!r) return false;
      if (TERMINAL.has(r.phase)) return false;
      r.stopping = true;
      await Promise.allSettled(r.chats.map(c => agent.stop(c, { waitMs: 8000 })));
      r.finishedAt = now(); r.activity = null; r.phase = 'cancelled'; if (r.a.state !== 'done') r.a.state = 'stopped'; if (r.b?.state && r.b.state !== 'done') r.b.state = 'stopped';
      announce(r);
      try { await r.done; } catch { /* ended */ }
      drop(join(dir, r.id));
      return true;
    },
    /** A against B (or the original against A when there was no fork). */
    files(id) {
      const r = runs.get(String(id)); if (!r || !TERMINAL.has(r.phase) || r.phase === 'cancelled') return null;
      if (r.phase === 'failed' && !existsSync(r.a.root)) return { files: [], applyAttempt: null, more: 0 };
      const asked = new Map(), shut = rel => { if (!asked.has(rel)) asked.set(rel, closed(join(r.workspace, rel))); return asked.get(rel); };
      const base = baseOf(r), left = new Set(), two = r.b?.root && r.b.state === 'done';
      // One version is compared with the folder as it is now: a file that A has as it was at the start shows a change of the person.
      const noChange = rel => rel.startsWith('.timeskip/') || (!two && base && base[rel] === (here(r, rel, r.a.root) ?? undefined));
      for (const { root } of base ? [r.a, ...(two ? [r.b] : [])] : []) if (existsSync(root)) {
        for (const rel of new Set([...walk(root), ...Object.keys(base)])) { const at = join(root, rel); if (!isNoisePath(rel) && !(base[rel] && isFile(at) && hashOf(at) === base[rel]) && shut(rel)) left.add(rel); }   // changed, made or removed
      }
      return { ...diffRun(recordOf(r), rel => noChange(rel) || shut(rel)), ...(left.size ? { leftOut: [...left] } : {}) };
    },
    image(id, rel, version) { const r = runs.get(String(id)); return r ? runImagePath(recordOf(r), rel, version) : null; },
    /** Copies what differs into the person's folder and keeps the replaced files for "put the original back". */
    apply({ id, which = 'b', restore = false }) {
      const r = runs.get(String(id));
      if (!r) throw new Error('No such Time-skip run.');
      const back = join(dir, r.id, 'rollback');
      if (restore) {
        if (!existsSync(back)) throw new Error('There is nothing to put back.');
        putBack(r);
        if (!hasCopies(join(dir, r.id))) drop(join(dir, r.id));
        return { restored: true };
      }
      if (r.phase !== 'completed') throw new Error('This run has not finished.');
      if (!existsSync(r.workspace)) throw away(r);
      if (existsSync(back)) { if (r.decision) throw new Error('A result is already in your files. Put the original back first.'); putBack(r); if (existsSync(back)) throw inUse(back); }
      const from = which === 'a' ? r.a.root : (r.b?.root && r.b.state === 'done' ? r.b.root : null);
      if (!from) throw new Error('B is not available: only A can be kept.');
      if (!existsSync(from)) throw new Error('The trial copies for this run are no longer on disk.');
      const base = baseOf(r);   // none in a run of an older version: only a file saved since its start is the person's
      const start = base && new Map(Object.entries(base).map(([rel, h]) => [nameKey(rel), [h, rel]])), todo = [], own = [], gone = [], leftOut = [];
      for (const rel of walk(from)) {
        if (isNoisePath(rel)) continue;
        const next = hashOf(join(from, rel)), at = join(r.workspace, rel), now = here(r, rel), [was = null, name = rel] = start?.get(nameKey(rel)) ?? [];
        if (next === was || next === now) continue;        // the run did not change it, or it is there already
        if (closed(at)) { leftOut.push(rel); continue; }   // the assistant may not write there
        if (base ? now === was : now === null || statSync(at).mtimeMs <= r.startedAt) todo.push(name); else own.push(rel);   // one spelling in all lists, also when only the case of a folder's name changed
      }
      // A file that the kept version removed or renamed goes too, unless the person changed it.
      for (const [rel, h] of Object.entries(base ?? {})) if (!isNoisePath(rel) && !isFile(join(from, rel))) { const now = here(r, rel); if (now) (closed(join(r.workspace, rel)) ? leftOut : now === h ? gone : own).push(rel); }
      if (own.length) throw new Error(`refusing to overwrite: ${own.slice(0, 5).join(', ')} changed after this run started.`);
      const root = realPath(r.workspace), outside = [...todo, ...gone].filter(rel => !isInside(root, realPath(join(r.workspace, rel))));
      if (outside.length) throw new Error(`These files lie outside your folder, behind a link, so nothing was changed: ${outside.slice(0, 5).join(', ')}`);
      const created = todo.filter(rel => here(r, rel) === null), applied = {}, linked = [];
      for (const rel of todo) applied[rel] = hashOf(join(from, rel));
      for (const rel of gone) applied[rel] = null;
      dropOld(join(dir, r.id));   // a file in there can be a second name of one in the folder
      rmSync(back + NEW, { recursive: true, force: true });
      mkdirSync(back + NEW, { recursive: true });
      for (const rel of [...todo, ...gone]) if (!created.includes(rel)) {
        const from = join(r.workspace, rel), to = original(back + NEW, rel);
        // Kept itself, not as a copy: put back, it has its own access rights again.
        if (gone.includes(rel) && link(from, to)) linked.push(rel); else { mkdirSync(dirname(to), { recursive: true }); copyFileSync(from, to); }
      }
      writeFileSync(join(back + NEW, INDEX), JSON.stringify({ created, applied, linked, run: { ...pub(r), decision: which } }), { flush: true });
      r.todo = null; save(r);
      renameRetry(back + NEW, back, 3000);
      // From here on the start of the app can put everything back; until here nothing in the folder was touched.
      try {
        // The removed ones first: a file can stand where the version has a folder.
        const { why } = everyFile([...gone, ...todo], rel => applied[rel] === null ? rmSync(join(r.workspace, rel), { force: true }) : placeFile(join(from, rel), join(r.workspace, rel)));
        if (why) throw why;
        r.decision = which;
        save(r);
      } catch (e) {
        r.decision = null;
        try { putBack(r); } catch { /* r.todo says which files are not back */ }
        throw e;
      }
      pruneRollbacks();
      return { applied: which, files: todo.length, ...(gone.length ? { removed: gone.length } : {}), ...(leftOut.length ? { leftOut } : {}) };
    },
  };

  /** The files of the start folder with their hashes. A run from an older version has none. */
  function baseOf(r) { try { return JSON.parse(readFileSync(join(dir, r.id, 'base.json'), 'utf8')); } catch { return null; } }
  function recordOf(r) {
    if (r.b?.root && r.b.state === 'done') return { checkpoints: [{ id: 'cp-a', label: 'baseline', path: r.a.root }, { id: 'cp-b', label: 'b', path: r.b.root }], selected_checkpoint: 'cp-b', attempts: [] };
    return { checkpoints: [{ id: 'cp-orig', label: 'baseline', path: r.workspace }], selected_checkpoint: 'cp-orig', attempts: [{ index: 1, path: r.a.root }] };
  }
}

function* walkGen(root, base = root) {
  let entries; try { entries = readdirSync(root, { withFileTypes: true }); } catch { return; }
  for (const e of entries) {
    const full = join(root, e.name);
    if (e.isDirectory()) { if (!SKIP.has(e.name)) yield* walkGen(full, base); }
    else if (e.isFile()) yield relative(base, full).split(sep).join('/');
  }
}
const walk = root => [...walkGen(root)];
/** The list of a rollback folder, or null (0.2.1 wrote it after the copying). */
function readIndex(back) { try { return JSON.parse(readFileSync(join(back, INDEX), 'utf8')); } catch { return null; } }
/** Where the rollback keeps a file. A project can have a file with the name of the list; none comes from a .timeskip folder. */
const original = (back, rel) => join(back, ...(rel.toLowerCase() === INDEX ? ['.timeskip'] : []), rel);
const originals = back => new Map([...walk(back).filter(rel => rel !== INDEX), ...walk(join(back, '.timeskip'))].map(rel => [rel, original(back, rel)]));
const fewOf = names => names.slice(0, 5).join(', ') + (names.length > 5 ? ', …' : '');
const away = r => new Error(`The folder ${r.workspace} is not there.`);
const inUse = folder => new Error(`Another program is using the folder ${folder}. Close it there, then try again.`);
/** Does `work` for every file. Held ones are tried again, all together, for 3 seconds at most: the host stands still for so long.
 *  `left`: those it did not work for, `why`: the first reason. */
function everyFile(files, work) {
  let left = files, why = null;
  const round = () => { why = null; left = left.filter(rel => { try { work(rel); return false; } catch (e) { why ??= e; return true; } }); if (why) throw why; };
  try { retryLocked(round, 3000); } catch { /* why */ }
  return { left, why };
}
/** Where a path leads when all links are followed. What does not exist yet belongs to the folder above it. */
/** Is a path in this folder? Asked by both of its names: the app can be started by a short one (C:\PROGRA~1), or through a link. */
export function folderTest(root) { const roots = [...new Set([resolve(root), realPath(root)])]; return p => roots.some(r => isInside(r, resolve(p))); }
export function realPath(p) { for (;; p = dirname(p)) try { return realpathSync.native(p); } catch (e) { if (dirname(p) === p) throw e; } }
/** A folder where a file belongs goes when no file is in it. */
function clearFolder(at) {
  if (!lstatSync(at, { throwIfNoEntry: false })?.isDirectory()) return;
  if (readdirSync(at, { recursive: true, withFileTypes: true }).some(e => !e.isDirectory())) throw new Error(`refusing to overwrite: ${basename(at)} changed after this run started.`);
  rmSync(at, { recursive: true });
}
/** A second name for the same file. False: another drive, or no right to. */
function link(from, to) {
  try { mkdirSync(dirname(to), { recursive: true }); clearFolder(to); linkSync(from, to); return true; } catch { return false; }
}
/** Writes `from` over `to`, in place: the file keeps its access rights. The length is made first and cut last, so a full disk changes nothing, and what the end
 *  of the app leaves is one of the forms that cutShort knows. A file with more names (hard links, also outside the project) gets a new file: the others keep the old text. */
function placeFile(from, to) {
  clearFolder(to);
  const bytes = readFileSync(from), { mode, atime, mtime } = statSync(from), was = statSync(to, { throwIfNoEntry: false }), old = was?.nlink > 1 ? null : was, readOnly = old && !(old.mode & 0o200);
  mkdirSync(dirname(to), { recursive: true });
  if (was && !old) rmSync(to);
  let fd;
  if (readOnly) chmodSync(to, old.mode | 0o200);
  try { fd = openSync(to, old ? 'r+' : 'wx', (was ?? { mode }).mode); } finally { if (readOnly) chmodSync(to, old.mode); }
  try {
    const { size } = fstatSync(fd);
    if (size < bytes.length) ftruncateSync(fd, bytes.length);
    for (let at = 0; at < bytes.length;) at += writeSync(fd, bytes, at, Math.min(CHUNK, bytes.length - at), at);
    if (size > bytes.length) ftruncateSync(fd, bytes.length);
    futimesSync(fd, atime, mtime);
  } finally { closeSync(fd); }
}
/** Did the end of the app cut placeFile off here, once or more often, on the way from the original to the version or back? Then every page (Linux can end one
 *  write at each of them) is that of one of the two, or empty; where one ends inside a page the other can go on. In place the file has the longer length until the
 *  end, a new file has the length of its own text. */
function cutShort(file, from, version) {
  const is = readFileSync(file), none = Buffer.alloc(0), was = from ? readFileSync(from) : none, next = readFileSync(version);
  const own = [was, next].filter(b => b.length === is.length).map(b => [b, none]);
  const ways = is.length === Math.max(was.length, next.length) ? [[was, none], [next, none], [was, next], [next, was]] : own;
  const fits = at => [[none, none], ...ways].some(([over, under]) => {
    const piece = Buffer.alloc(Math.min(PAGE, is.length - at));
    for (const b of [under, over]) b.subarray(at, at + piece.length).copy(piece);
    return piece.equals(is.subarray(at, at + piece.length));
  });
  if (is.length && !ways.length) return false;
  for (let at = 0; at < is.length; at += PAGE) if (!fits(at)) return false;
  return true;
}
