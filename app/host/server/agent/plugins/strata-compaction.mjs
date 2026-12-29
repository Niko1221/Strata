import { AsyncLocalStorage } from 'node:async_hooks';
import { storedPreview } from './strata-results.mjs';
import { APP_PROMPT } from '../tool-fix.mjs';
import { shortGoal } from '../goal-guards.mjs';
import { argsOf } from '../goal-proof.mjs';
import { NOTES, personWords, stillAsked } from '../task-continuity.mjs';
import { clipMessage, countTokens, cutMiddle, estimateMessage, estimateTools, leftOut, tokenAt } from '../context-budget.mjs';
import { HEAD, KEPT, optimizeContext, optimizerDefaults } from '../context-optimizer.mjs';

export const name = 'strata-compaction';
export const inject = ['compaction', 'tokenMeter'];

const wrapped = new WeakSet();
const pressure = new AsyncLocalStorage(), overflow = new AsyncLocalStorage();

export function apply(ctx, config = {}) {
  // The original instance, not the Cordis wrapper: the wraps below must also be met by its own inner calls.
  const compaction = ctx.compaction;
  const log = (level, text) => { try { ctx.logger?.[level]?.(text); } catch { /* logging never blocks */ } };
  const engine = compaction[Symbol.for('cordis.original')] ?? compaction;
  alwaysSummarize(engine, log);
  carryFacts(engine, ctx.tokenMeter, config?.limits, ref => ctx.get('attachments')?.imageHostPath(ref), id => (ctx.get('jobs')?.list(id) ?? []).filter(j => j.owner === id && ['running', 'stopping'].includes(j.status)));
  guardPressureCompaction(engine, ctx.tokenMeter, log, config?.limits);
  ctx.inject?.(['toolResultPruner'], c => guardPruner(c.toolResultPruner[Symbol.for('cordis.original')] ?? c.toolResultPruner, config?.limits));
}

/** A result that is cut says what is missing and where it came from. */
const PRUNED = '[... tool result middle pruned ...]', linesIn = blocks => blocks.reduce((n, b) => n + (b.text ?? '').split('\n').length, 0);
function sayCut(cut, blocks, call) {
  const { command, file_path, url } = argsOf(call), from = command ?? file_path ?? url ?? `${call?.name} ${call?.arguments}`, lines = linesIn(blocks) - linesIn(cut) + 3;   // the mark stands between two empty lines
  const mark = `[The middle of this result was taken out to save room: ${lines > 0 ? lines + ' lines' : 'a part of one long line'}. ${command ? 'Get them again before you use them, with this command only if it changes nothing' : 'Read them again before you use them'}: ${from.length > 300 ? from.slice(0, 299) + '…' : from}]`;
  return cut.map(b => (b.text?.includes(PRUNED) ? { ...b, text: b.text.replace(PRUNED, () => mark) } : b));
}
/**
 * When a chat gets long the pruner does nothing: a summary comes, which has read every result whole. Of a result without its middle a model invented the names, dates and prices.
 * Only after a request that was refused for its size are results cut. Whole stays then what travels as a preview, and a loaded skill (instructions without their middle
 * are worse than none) up to a quarter of the model's limit, 4 characters a token.
 */
export function guardPruner(pruner, limits = null) {
  if (typeof pruner?.pruneSession !== 'function' || typeof pruner.pruneContent !== 'function' || wrapped.has(pruner)) return;
  wrapped.add(pruner);
  const { pruneSession, pruneContent } = pruner;
  let room, call;
  pruner.pruneSession = function (session) {
    if (pressure.getStore()?.session === session) return { pruned: [], charsRemoved: 0 };
    const at = session.requestHeader?.()?.config, limit = limits?.[at?.provider]?.[at?.model];
    room = limit > 0 ? limit : 32_000;
    const nodes = session.surface.nodes.filter(seq => !storedPreview(session, session.eventAt(seq)));
    return pruneSession.call(this, { surface: { nodes }, eventAt: seq => session.eventAt(seq), deriveEventMessage: e => { call = session.eventAt(e.sourceEventSeqs?.[0])?.data; return session.deriveEventMessage(e); }, append: (...args) => session.append(...args) });
  };
  pruner.pruneContent = function (blocks) {
    const first = blocks[0], cut = first?.type === 'text' && first.text.startsWith('<skill_content name="') && first.text.length <= room ? null : pruneContent.call(this, blocks);
    return cut && sayCut(cut, blocks, call);
  };
}

const carried = new WeakSet();
/** The words of a message in front of an attachment, without its code blocks. What stands behind a block is often a rule. */
const ownWords = text => text.split(/^[ \t]*(?:File:[ \t]|<(?:system-reminder|file|attachment|document)\b)/mu, 1)[0]
  .replace(/^[ \t]*(`{3,}|~{3,})(?![`~])[^`\n]*\n(?:[\s\S]*?^[ \t]*\1[`~]*[ \t]*$|[\s\S]*)/gmu, '').trim();
/** A request whole when it fits, else its own words, of these both ends: the task stands at the start, the rules often at the end. */
function shortened(text, tokens) {
  const words = ownWords(text);
  if (!words || words === text || tokenAt(text, tokens) === text.length) return cutMiddle(text, tokens);
  return `${cutMiddle(words, tokens - 40)}\n${leftOut(text.length - words.length, ' of code or of an attached file')}`;
}

/** The seqs on the surface or behind its checkpoints. An edited or discarded turn is in neither. */
function living(session) {
  const found = new Set(), open = [...session.surface.nodes];
  while (open.length) {
    const seq = open.pop();
    if (found.has(seq)) continue;
    found.add(seq);
    const event = session.eventAt(seq);
    if (event?.type === 'user/message' && event.data?.source?.kind === 'compact-checkpoint') open.push(...(session.eventAt(event.sourceEventSeqs?.[1])?.data?.shadowedSeqs ?? []));
  }
  return found;
}

/** The first wish in the talk that the host writes in front of a message (task-continuity.mjs, AROUND). */
const WISH = /(?:^|\]\n\n)Earlier in this conversation \(tool results are not shown\):\n(?:\[Partial history[^\n]*\n)?user: ([^]*?)(?=\n(?:user|assistant):|\n\[\d+ messages are left out|\n\nCurrent message:\n)/;
/** The person's own words, or in a helper's session those of its parent. The app's prompts and notes are neither. */
const asked = (session, source) => source?.kind === 'user' ? !APP_PROMPT.test(source.rpcId ?? '')
  : session.header?.origin === 'subagent' && !source?.form && !/^(?:compact-checkpoint|goal$|strata-)/.test(source?.kind ?? '');

/** The questions of a card with what the person chose or typed there. Empty for every other event. */
function cardOf(session, event) {
  const call = event?.type === 'tool/result' && event.sourceEventSeqs?.length ? session.eventAt(event.sourceEventSeqs[0])?.data : null;
  if (call?.name !== 'ask_user_question') return [];
  try {
    const { answers } = JSON.parse(event.data.message.content[0].text);
    return JSON.parse(call.arguments).questions.map(q => { const a = answers.find(x => x.id === q.id); return `${q.question} Answer: ${[...a.selected, a.custom].filter(Boolean).join(', ') || 'skipped'}`; });
  } catch { return []; }   // it came to no answer
}

/**
 * What the person asked, showed and chose, the goal and the open tasks, from the session's own log. `room`: tokens for the requests. `stays`: the events behind the summary,
 * which are not told again. `placeOf`: where the Harness keeps a picture. `jobsOf`: the commands that still run.
 */
export function carriedFacts(session, room = 3000, stays = [], placeOf = () => undefined, jobsOf = () => []) {
  const textOf = message => String(message.content?.find(block => block?.type === 'text')?.text ?? ''), wordsOf = message => personWords(textOf(message)).trim();
  /** The words of a message, in front of them the first wish of the talk that came along with it. */
  const wordsIn = message => [WISH.exec(textOf(message))?.[1].trim(), wordsOf(message)].filter(Boolean);
  const alive = [...living(session)].sort((a, b) => a - b).map(seq => session.eventAt(seq));
  const all = alive.filter(event => event?.type === 'user/message' && asked(session, event.data.source))
    .flatMap(event => wordsIn(event.data).map(text => ({ message: { ...event.data, content: [{ type: 'text', text }] }, seq: event.seq, text })));
  // The first request, of the chat or of its newest task, often holds the rules for all that follows: it stays beside the newest three. Behind one as short as a greeting the next stays too.
  const first = [], newest = new Map(), kept = new Map(stays.filter(event => event.type === 'user/message').flatMap(event => wordsIn(event.data).map(text => [text, ''])));
  let size = 0, left = room;
  const still = stillAsked(all), begins = still[0]?.anew ? still[0].seq : 0;   // where a "New task:" ended what came before it
  const gone = alive.filter(event => event && event.seq >= begins && !stays.some(e => e.seq === event.seq));
  for (const request of still) { first.push(request); if ((size += request.left.length) >= 60) break; }
  for (const request of all.toReversed()) if (newest.size < 3 && !newest.has(request.text)) newest.set(request.text, request);
  const earlier = first.filter(request => !newest.has(request.text)), [last, ...others] = newest.values();
  // All stay whole while they fit together. Else the newest takes up to two thirds, then the first one: a list of points without its middle was worked on with invented ones.
  const quotes = new Map([last, ...first, ...others].filter(request => request && !kept.has(request.text)).map(request => [request.text, earlier.includes(request) ? request.left : request.text]));
  let behind = [...quotes.values()].reduce((sum, words) => sum + countTokens(words), 0);
  for (const [text, words] of quotes) {
    behind -= countTokens(words);
    kept.set(text, shortened(words, Math.max(100, Math.min(left, Math.max(room * 2 / 3, left - behind)))));
    left -= countTokens(kept.get(text));
  }
  const quoted = requests => requests.map(request => kept.get(request.text)).filter(Boolean).map(text => JSON.stringify(text)).join('\n');
  const [before, now] = [earlier, [...newest.values()].reverse()].map(quoted);
  // A summary holds no picture. The first one is often the pattern for all that follows.
  const pictures = gone.flatMap(event => (event.type === 'user/message' && (asked(session, event.data.source) || event.data.source?.kind === 'strata-note') ? event.data.content ?? [] : [])
    .filter(b => b.type === 'image' && placeOf(b.attachment)).map(b => `${JSON.stringify(placeOf(b.attachment))}, sent with: ${JSON.stringify(wordsOf(event.data).slice(0, 80))}`));
  if (pictures.length > 8) pictures.splice(1, pictures.length - 8);
  // The saved notes stood in the first message only.
  const saved = gone.map(event => NOTES.exec(event.type === 'user/message' && asked(session, event.data.source) ? textOf(event.data) : '')?.[0].trim()).findLast(Boolean) ?? '';
  const notes = countTokens(saved) <= left ? saved : ''; left -= countTokens(notes);
  const answers = []; left = Math.max(left, room / 6);
  for (const line of gone.flatMap(event => cardOf(session, event)).reverse()) if (left > 0) { answers.unshift(cutMiddle(line, Math.max(100, left))); left -= countTokens(answers[0]); }
  let goal = null, todos = null, over = false;
  for (let seq = session.seq - 1; seq >= 0 && (!goal || !todos); seq--) {
    const event = session.eventAt(seq), data = event?.data;
    if (event?.type === 'todo/write') todos ??= seq < begins ? [] : data.todos ?? [];
    else if (event?.type === 'goal/change') goal ??= { ...data.goal, over };
    else if (event?.type === 'turn/end') over = true;
  }
  const open = (todos ?? []).filter(item => item.status !== 'completed').map(item => `- [${item.status}] ${item.content}`).join('\n'), jobs = jobsOf(session.id).slice(-8).map(j => `${j.id}: ${JSON.stringify(String(j.label ?? '').slice(0, 120))}`);
  return [before && `From earlier in the chat. These tasks may be done by now, but their rules still hold unless a newer request changes them:\n${before}`,
    notes,
    now && `Requests, oldest first, in their own words. The newest takes precedence:\n${now}`,
    pictures.length && `Pictures from the person. read_image with the path shows one again:\n${pictures.join('\n')}`,
    answers.length && `Asked on a card and answered by the person. The answers still hold:\n${answers.join('\n')}`,
    // Word for word, with what update_goal asks for: a long round goes on after the summary without its own prompt.
    (goal?.phase === 'active' || goal?.phase === 'complete' && !goal.over) && `Goal (${goal.phase === 'active' ? `goal_id ${goal.id}, revision ${goal.revision}` : 'reported complete'}): ${JSON.stringify(shortGoal(goal.objective, room * 2))}`, open && `Open tasks:\n${cutMiddle(open, Math.max(400, room / 3))}`,
    jobs.length && `Commands of yours that still ran in the background at this summary. job_output shows what one wrote:\n${jobs.join('\n')}`].filter(Boolean).join('\n\n').replaceAll('<', '\\u003c');
}

export function carryFacts(engine, meter, limits = null, placeOf = undefined, jobsOf = undefined) {
  if (typeof engine?.summarize !== 'function' || carried.has(engine)) return;
  carried.add(engine);
  const summarize = engine.summarize;
  engine.summarize = async function (input, agent, signal) {
    const result = await summarize.call(this, input, agent, signal);
    let text = '';
    try {
      const session = agent.session, { provider, model } = session.requestHeader()?.config ?? {}, limit = limits?.[provider]?.[model], { nodes, totalTokens } = meter.measure(session);
      const going = new Set(input.messages), goes = nodes.filter(node => going.has(session.deriveEventMessage(session.eventAt(node.seq))));
      // A quarter of the limit. What stays behind the summary may leave less: a huge last message was refused for these lines.
      const free = limit - totalTokens + goes.reduce((sum, node) => sum + node.tokens, 0);
      text = carriedFacts(session, limit > 0 ? Math.min(Math.round(limit / 4), Math.max(300, free)) : 3000, nodes.filter(node => !goes.includes(node)).map(node => session.eventAt(node.seq)), placeOf, jobsOf);
    } catch { /* the summary stands alone on an unknown log */ }
    return text ? { ...result, summary: [...result.summary, { type: 'text', text: KEPT + text }] } : result;
  };
}

const quotable = block => /^(?:text|reasoning|tool-.+)$/.test(block?.type);
/** A message with a word in place of each picture or file. */
const named = message => message.content.every(quotable) ? message
  : { ...message, content: message.content.map(b => quotable(b) ? b : { type: 'text', text: b?.type === 'image' ? '[picture]' : `[${b?.type}]` }) };

/** What says nothing: one word, the empty form, or "(none)" under every heading, in whatever language. So a short row that stands under several headings does not count. */
const MIN_SUMMARY_CHARS = 60;
function emptySummary(text) {
  const chars = text.trim().length, rows = text.split('\n').filter(row => row.trim() && !/^\s*#/.test(row)), form = rows.filter(row => /^\s*[-*]\s*\[[^\]]{20,}\]\s*$/.test(row));
  const said = rows.filter(row => !form.includes(row)).map(row => row.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim()).filter((row, i, all) => row && row !== 'none' && (row.length > 24 || all.indexOf(row) === all.lastIndexOf(row)));
  return chars < MIN_SUMMARY_CHARS ? `the summary has only ${chars} characters` : !said.length || form.length * 2 > rows.length ? 'the summary is the empty form' : '';
}
/** A text of a checkpoint that a model wrote: no framing, no excerpts, nothing from carriedFacts. */
const ofModel = b => b.text?.trim() && !b.text.startsWith(HEAD) && !b.text.startsWith(KEPT) && !/<\/?compacted-summary>$/.test(b.text);
/** Whether each line of a new summary stands in the one before it: what was done and found since then would be lost. */
function repeats(summary, messages) {
  const lines = blocks => blocks.flatMap(b => (b.text ?? '').split('\n')).map(line => line.trim()).filter(line => line && !line.startsWith('#'));
  const before = new Set(lines(messages.filter(m => m.source?.kind === 'compact-checkpoint').flatMap(m => m.content)));
  return before.size > 0 && lines(summary).every(line => before.has(line));
}
/** A model server that is away for a moment: with room left in the window the chat keeps its words and the next step asks again, three times in a row.
 * A failure counts only when the model has answered the chat since the last one: while the whole server is away, excerpts would help nobody. */
const AWAY = new Set(['SERVER', 'TRANSPORT', 'TIMEOUT', 'RATE_LIMIT']), away = new WeakMap();
/** A bad summary answer (an error, cut, nearly empty, a copy, a tool call) is asked for once more without tools, not after a cut. Then, when the room is needed,
 * excerpts take its place, chosen without a model call. What a model wrote into the last summary stays whole in front of them. */
export function alwaysSummarize(engine, log) {
  if (typeof engine?.summarize !== 'function') return;
  const summarize = engine.summarize;
  engine.summarize = async function (input, agent, signal) {
    let failure;
    for (const tools of [input.tools, undefined]) {
      try {
        const done = await summarize.call(this, { ...input, tools }, agent, signal);
        // The Harness writes the framing. A second end of it would put all that follows outside of the checkpoint.
        done.summary = done.summary.map(b => (b.text ? { ...b, text: b.text.replace(/^\s*<compacted-summary>\s*|\s*<\/compacted-summary>\s*$/g, '') } : b));
        const bad = emptySummary(done.summary.map(b => b.text ?? '').join('\n')) || repeats(done.summary, input.messages) && 'the summary repeats the one before it';
        if (bad) throw new Error(bad);
        away.delete(agent);
        return done;
      }
      catch (error) {
        signal?.throwIfAborted();
        if (error?.code === 'IMAGE_OFFLOAD_REQUIRED') throw error;
        const last = away.get(agent), answer = agent.session.surface?.nodes.findLast(seq => agent.session.eventAt(seq)?.type === 'assistant/message'), times = last ? last.times + (answer !== last.answer) : 1;
        if (pressure.getStore() === agent && times <= 3 && AWAY.has(error?.code)) { away.set(agent, { times, answer }); throw error; }
        failure ??= error;
        if (error?.code === 'MAX_TOKENS') break;
      }
    }
    // /compact, or the host in front of a long message: the chat stays as it is.
    if (!pressure.getStore() && !overflow.getStore()) throw failure;
    const { provider, model } = agent.session.requestHeader().config;
    const excerpt = messages => optimizeContext({ ...optimizerDefaults, model: 'builtin' }, { messages: [...messages, { role: 'user', content: [] }], signal });
    // Only text can be quoted. In a very long history no single result may take all the room.
    const long = input.messages.reduce((n, m) => n + estimateMessage(m), 0) > 64_000;
    const messages = input.messages.map(m => long && m.role === 'tool' ? clipMessage(named(m), 600) : named(m));
    const requests = messages.filter(m => m.role === 'user' && m.source?.kind !== 'compact-checkpoint');
    const choose = async messages => {
      let result = await excerpt(messages);
      // Long pasted requests alone can fill the checkpoint: keep their start and end. Many of middle size: only the newest three must stay, or the
      // newest one (letters of three bytes), or none, and the others are chosen like other text.
      for (const count of [requests.length, 3, 1, 0]) if (/budget$/.test(result.reason)) {
        const newest = new Set(count ? requests.slice(-count) : []);
        result = await excerpt(messages.map(m => !requests.includes(m) ? m : newest.has(m) ? clipMessage(m, 300) : { ...m, source: { ...m.source, kind: 'compact-checkpoint' } }));
      }
      return result;
    };
    // In the recovery from a refused request the room comes first.
    const old = overflow.getStore() === agent ? [] : messages.filter(m => m.source?.kind === 'compact-checkpoint').flatMap(m => m.content.filter(ofModel));
    let result = old.length ? await choose(messages.map(m => m.source?.kind === 'compact-checkpoint' ? { ...m, content: m.content.filter(b => !ofModel(b)) } : m)) : {};
    const before = result.text ? [{ type: 'text', text: old.map(b => b.text).join('\n').trim() + '\n\n' }] : [];
    if (!result.text) {
      // Too little happened since: while there is room the chat stays as it is (the code makes guardPressureCompaction remember this range).
      if (old.length && pressure.getStore() === agent) throw Object.assign(new Error('nothing to add to the last summary yet', { cause: failure }), { code: 'MAX_TOKENS' });
      result = await choose(messages);
    }
    log('warn', `no usable summary (${failure.message}); ${result.text ? 'kept excerpts instead' : `no excerpts: ${result.reason}`}`);
    if (!result.text) throw failure;
    away.delete(agent);
    return { summary: [...before, { type: 'text', text: result.text }], provider, model };
  };
}

/** A shorter range is cheaper left as it is: a checkpoint has framing and instructions too. */
const MIN_PRESSURE_SOURCE_TOKENS = 128;
/** The least that a summary leaves in place of its range. */
const MIN_SUMMARY_TOKENS = 256;
const SKIP_PRESSURE_COMPACTION = Symbol('skip pressure compaction');

/** The recovery from a refused request keeps the last message only. That can be a note behind the person's newest message (a change of model, the clock):
 * the range then ends before the message, so it is not summarized away unread. */
function beforeOpenRequest(session, start, end) {
  const nodes = session.surface?.nodes ?? [], first = nodes.indexOf(start), last = nodes.indexOf(end);
  for (let i = nodes.length - 1; i > first; i--) {
    const { type, data } = session.eventAt(nodes[i]);
    if (type === 'assistant/message') break;
    if (type === 'user/message' && ['user', 'goal'].includes(data.source?.kind)) return i <= last ? nodes[i - 1] : end;
  }
  return end;
}

/**
 * Leaves out a summary under pressure that cannot help. `limits`: route -> model -> the tokens where pressure starts (profile.mjs). The system prompt and the tool list stay whatever a
 * summary replaces: when they alone reach the limit, each step would start another one, and the engine reads the rewritten history from the start (seen with a 16K window).
 * A request that really overflows has its own recovery (`context-overflow`), which is left alone.
 */
export function guardPressureCompaction(compaction, meter, log, limits = null) {
  if (!compaction || !meter || typeof compaction.compactIfNeeded !== 'function'
      || typeof compaction.compactRegion !== 'function' || wrapped.has(compaction)) return;
  wrapped.add(compaction);
  const { compactIfNeeded, compactRegion } = compaction;
  const failed = new WeakMap();

  compaction.compactIfNeeded = async function (agent, trigger, signal) {
    if (trigger !== 'pressure') return overflow.run(agent, () => compactIfNeeded.call(this, agent, trigger, signal));
    try {
      return await pressure.run(agent, () => compactIfNeeded.call(this, agent, trigger, signal));
    } catch (error) {
      if (error === SKIP_PRESSURE_COMPACTION) return null;
      throw error;
    }
  };

  compaction.compactRegion = async function (start, end, agent, signal) {
    if (overflow.getStore() === agent) end = beforeOpenRequest(agent.session, start, end);
    if (pressure.getStore() !== agent) return compactRegion.call(this, start, end, agent, signal);
    signal?.throwIfAborted();
    const session = agent.session;
    const { nodes, totalTokens } = meter.measure(session);
    const first = nodes.findIndex(node => node.seq === start), last = nodes.findIndex(node => node.seq === end);
    // The Harness still validates stale or unbalanced ranges itself.
    if (first < 0 || last < first) return compactRegion.call(this, start, end, agent, signal);
    const range = nodes.slice(first, last + 1);
    const tokens = range.reduce((total, node) => total + node.tokens, 0);
    const config = session.requestHeader?.()?.config;
    const key = JSON.stringify([config?.provider, config?.model, range.map(node => node.seq)]);
    // A summary made a moment ago gains nothing from being summarized alone.
    if (range.length === 1 && session.eventAt?.(start)?.data?.source?.kind === 'compact-checkpoint') throw SKIP_PRESSURE_COMPACTION;
    if (tokens < MIN_PRESSURE_SOURCE_TOKENS || failed.get(session) === key) throw SKIP_PRESSURE_COMPACTION;
    const limit = limits?.[config?.provider]?.[config?.model];
    if (limit > 0 && Number.isFinite(totalTokens)) {
      // What the measured total holds beyond all messages is the fixed part. The tokens outside this range are not: a huge newest message is among them, and a small range beside it
      // still has to be summarised to make the room.
      const sum = key => nodes.reduce((total, node) => total + (Number(node[key]) || 0), 0);
      // Without a sample the total can be the engine's own count while the messages are priced by characters: never call more than the tool list, in the unit of the messages, fixed.
      const priced = sum('tokens'), plain = sum('heuristicTokens'), tools = estimateTools(session.requestHeader());
      const fixed = Math.min(totalTokens - priced, tools > 0 && plain > 0 ? tools * priced / plain : Infinity);
      if (fixed > 0 && fixed + MIN_SUMMARY_TOKENS >= limit) {
        log('info', `skipping pressure compaction: the ${Math.round(fixed)} tokens of instructions and tools already reach the ${limit}-token limit, a summary cannot bring the conversation under it`);
        throw SKIP_PRESSURE_COMPACTION;
      }
    }
    try {
      const result = await compactRegion.call(this, start, end, agent, signal);
      failed.delete(session);
      return result;
    } catch (error) {
      // Another failure may pass. Remember only a checkpoint that did not fit or shrink this exact range.
      if (signal?.aborted || !(error?.code === 'MAX_TOKENS'
          || /^summary is not smaller than the shadowed content \(/.test(error?.message ?? ''))) throw error;
      failed.set(session, key);
      log('info', 'skipping further pressure compaction of an unchanged source range');
      throw SKIP_PRESSURE_COMPACTION;
    }
  };
}
