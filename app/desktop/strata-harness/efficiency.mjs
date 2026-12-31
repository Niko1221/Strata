/** Request-only projections. Never change session events, tool definitions or permissions. */
export const name = 'strata-efficiency';
export const inject = ['tools', 'agents', 'llm', 'skills', 'workingDirectory'];
const textOutput = { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] };
const compact = new Map(
  Object.entries({
    subagent:
      'To ask a subagent, delegate independent work with fresh context. Include goal, constraints and checks in prompt. Inherits this model unless specified. Use list_subagent_models, do not look for the model yourself. For a follow-up use list_agents and send_message. End your turn without polling. Verify returned evidence.',
    subagent_fork:
      'Start a helper with a copy of this conversation for independent work needing its history. Prefer subagent for self-contained tasks. Review its report.',
    list_agents: 'List running and completed helpers with IDs, status and reports. Avoid polling.',
    list_subagent_models: 'List available helper models and providers. Omit the model to inherit.',
    interrupt_agent: 'Stop one running helper by agent_id. Check the workspace for partial work.',
    send_message: 'Send a follow-up to an existing helper by agent_id.',
    todo_write: 'Replace the task checklist. Keep it current and mark items complete only after verification.',
    present: 'Show finished files to the user in the preview. Verify each file exists before presenting it.',
    glob: 'Find paths by glob under path or the working directory. Use grep for text.',
    grep: 'Search file contents by pattern. Skips .env, key and locked files.',
    read_image: 'Inspect a local image when the model supports vision.',
    create_goal: 'Create a persistent goal with an objective and optional round limit when requested.',
    working_directory: 'Get the working directory or change it with cd. Does not change other sessions.',
  }),
);
const props = {
  sandbox_permissions: 'Request only for a denied operation. Use the narrowest sufficient retry permission.',
  justification: 'Required with sandbox_permissions. Explain why this exact retry needs it.',
  cwd: 'Child directory. Defaults to the current directory.',
  description: 'Short action label for the user.',
  prompt: 'Complete task, constraints and success criteria.',
  provider: 'Optional connection name.',
  model: 'Optional model name, ID or "local".',
};
function concise(tool) {
  const shell = ['bash', 'pwsh'].includes(tool.name);
  if (!compact.has(tool.name) && !shell && !['write', 'edit'].includes(tool.name)) return tool;
  // Keep the command tool's full platform-specific safety instructions.
  const description = compact.get(tool.name) ?? tool.description;
  const fields = tool.parameters?.properties;
  if (!fields) return { ...tool, description };
  const properties = { ...fields };
  for (const [k, v] of Object.entries(fields)) {
    if (typeof props[k] === 'string' && v?.description?.length > props[k].length)
      properties[k] = { ...v, description: props[k] };
  }
  return { ...tool, description, parameters: { ...tool.parameters, properties } };
}

const escape = (s) =>
  s
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replace(/[\r\n]+/g, ' ');
const length = (s) => Buffer.byteLength(s);
function catalogLines(entries, budget) {
  // Budget the escaped representation, including ellipses. Never split a UTF-8 character.
  const lines = [];
  let total = 0;
  for (const [name, description] of entries) {
    const line = escape(description);
    lines.push([name, line]);
    total += length(line);
  }
  const limit = total <= budget ? Infinity : Math.floor(budget / entries.size);
  return lines.map(([name, line]) => {
    if (length(line) > limit) {
      let prefix = '';
      let used = 3;
      for (const c of line) {
        used += length(c);
        if (used > limit) break;
        prefix += c;
      }
      prefix = prefix.replace(/&[a-z]*$/u, '').replace(/\s+\S*$/u, '');
      line = prefix ? prefix + '…' : '';
    }
    return '- ' + escape(name) + (line ? ' — ' + line : '');
  });
}
export function skillView(messages, window) {
  // Keep history intact. Build descriptions only for entries that will actually be sent.
  const budget = Math.min(16384, Math.max(768, Math.floor(window * 0.12)));
  let previous, result;
  for (const [i, m] of messages.entries()) {
    if (m.role !== 'user' || m.source?.kind !== 'skill-catalog') continue;
    const entries = m.source.entries;
    if (
      !Array.isArray(entries) ||
      !entries.every((e) => typeof e?.name === 'string' && e.name && typeof e.description === 'string')
    ) {
      previous = undefined;
      continue;
    }
    const current = new Map(entries.map((e) => [e.name, e.description]));
    let delta;
    if (previous && current.size) {
      const removed = [...previous.keys()].filter((n) => !current.has(n));
      const changes = new Map();
      for (const [name, d] of current) {
        if (previous.get(name) !== d) changes.set(name, d);
      }
      if (changes.size + removed.length <= current.size / 2) {
        delta = catalogLines(changes, budget);
        if (removed.length) delta.push('No longer available: ' + removed.map(escape).join(', '));
      }
    }
    previous = current;
    const text = [
      '<system-reminder>',
      !current.size
        ? 'No skills are currently available. Ignore all previous skill lists.'
        : delta
          ? 'Skill changes only. Other skills remain available. Reload changed instructions before using them.'
          : 'Available skills (replaces previous list). Summaries only. Load named or relevant skills before acting, unless already supplied by the user. Search via find_tools.',
      ...(delta ?? catalogLines(current, budget)),
      '</system-reminder>',
    ].join('\n');
    result ??= messages.slice();
    result[i] = { ...m, content: [{ type: 'text', text }] };
  }
  return result ?? messages;
}

const norm = (s) => s.normalize('NFKC').toLowerCase();
/** Lower case, without an s at the end. */
const wordsOf = (s) => (norm(s).match(/[\p{L}\p{N}]+/gu) ?? []).map((w) => w.replace(/(?<=.[^s])s$/, ''));
/** The app puts this before the name of a server, and find_tools names servers with it: it says nothing. Nor do the small words of a sentence. */
const PREFIX = /(?:mcp__)?custom-|mcp__/g;
const SMALL = new Set('a an the to of in on by for and or with from is are my how i me it all'.split(' '));
/** A tool that a search names brings its whole server, so a chance match must not count: "run" in "prune", "read" in "spreadsheet".
 * Up to three letters count only as a whole word ("db"), more also begin or end one ("email"). Chinese has no gaps between words. */
const says = (list, w) =>
  list.some((x) => /\p{Lo}/u.test(w) ? x.includes(w) : w.length < 4 ? x === w : x.startsWith(w) || x.endsWith(w));
export function search(query, candidates, most = 5) {
  const trimmed = query.trim();
  const q = norm(trimmed);
  const words = [...new Set(wordsOf(trimmed.replace(PREFIX, ' ')))].filter((w) => !SMALL.has(w)).slice(0, 12);
  const exact = candidates.filter((c) => c.name === trimmed);
  if (exact.length) return exact.slice(0, 1);
  const hits = candidates
    .map((c) => {
      const named = wordsOf(c.name.replace(PREFIX, '').replace(/(\p{Ll})(\p{Lu})/gu, '$1 $2'));
      const text = wordsOf([c.description, ...Object.keys(c.parameters?.properties ?? {})].join(' '));
      const inName = words.filter((w) => says(named, w));
      const got = words.filter((w) => says([...named, ...text], w));
      return { ...c, score: norm(c.name) === q ? 10000 : inName.length * 7 + got.length, got };
    })
    .filter((c) => c.score)
    .sort((a, b) => b.score - a.score || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  // First each hit with a word that no better one has, in its name or its description. Of the others only what is about as good as the best.
  const best = hits[0]?.score, had = new Set();
  const first = hits.filter(({ got }) => got.filter((w) => !had.has(w) && had.add(w)).length);
  return [...first, ...hits.filter((c) => !first.includes(c) && (best < 8 || c.score * 2 > best))].slice(0, most);
}

/** The request in short words. Which of the tools travel is chosen by the host (small-window.mjs). */
export function projectRequest(options, window) {
  if (options.purpose || !options.tools?.some((t) => t.name === 'find_tools')) return options;
  return { ...options, messages: skillView(options.messages, window), tools: options.tools.map(concise) };
}

export function discovery(ctx, skills) {
  return {
    name: 'find_tools',
    description:
      'Find tools or skills by exact name or words. The best matches join your tool list on the next step.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: { query: { type: 'string' } },
    },
    output: textOutput,
    isConcurrencySafe: () => true,
    async execute(args, { agent, signal }) {
      signal.throwIfAborted();
      if (!agent || typeof args?.query !== 'string' || !args.query.trim() || args.query.length > 256)
        throw Error('Use a name or short search query.');
      const tools = ctx.tools.schemas(agent).filter((t) => t.name !== 'find_tools');
      const hits = search(args.query, tools, 8);
      let found = [];
      let unavailable = false;
      if (skills && ctx.tools.get('skill', agent)) {
        try {
          const scope = { scope: agent, signal, cwd: await ctx.workingDirectory.ensure(agent, signal) };
          const summaries = (await ctx.skills.list(scope)).filter((s) => s.invocation?.modelInvocable === true);
          found = search(args.query, summaries).map((s) => ({
            name: s.name,
            description: String(s.description || '').slice(0, 320),
          }));
        } catch {
          // A broken skill provider must not hide an unrelated tool. Never expose a raw provider error.
          unavailable = true;
        }
      }
      signal.throwIfAborted();
      return JSON.stringify({
        tools: hits.map((t) => t.name),
        skills: found,
        ...(unavailable ? { warning: 'Skill lookup unavailable.' } : {}),
        ...(!hits.length && !found.length
          ? { hint: 'Try an exact name or a shorter keyword.', available: tools.slice(0, 32).map((t) => t.name) }
          : {}),
      });
    },
  };
}

/** Up to 4 ranges of at most 100 lines. What fits of a bigger request is read; `left` says what is missing: words, or the number of a range that was cut. */
function fitBatch(asked) {
  const ranges = [], left = [];
  const number = (value, usual) => {
    const n = value === undefined || value === null ? usual : /^\d+$/.test(value) ? Number(value) : NaN;
    return Number.isSafeInteger(n) ? n || usual : 0;
  };
  for (const r of Array.isArray(asked) ? asked : []) {
    const file_path = r?.file_path, offset = number(r?.offset, 1), limit = number(r?.limit, 40);
    if (typeof file_path !== 'string' || !file_path.trim() || file_path.length > 4096 || !offset || !limit) {
      left.push(`a range that could not be read: ${JSON.stringify(r)?.slice(0, 200)}`);
    } else if (ranges.length === 4) left.push(`${file_path} from line ${offset}`);
    else {
      const odd = Object.keys(r).filter((k) => !['file_path', 'offset', 'limit'].includes(k));
      if (odd.length) left.push(`what ${odd.join(' and ').slice(0, 200)} of ${file_path} asked for (a range has only offset and limit)`);
      if (limit > 100) left.push(ranges.length);
      ranges.push({ file_path, offset, limit: Math.min(limit, 100) });
    }
  }
  return { ranges, left };
}
export function batchReader(ctx) {
  return {
    name: 'read_batch',
    description:
      'Read 2–4 independent file ranges at once. One-based offsets, up to 100 lines per range. Use read for more.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['ranges'],
      properties: {
        ranges: {
          type: 'array',
          items: {
            type: 'object',
            required: ['file_path'],
            additionalProperties: false,
            properties: {
              file_path: { type: 'string' },
              offset: { type: 'integer' },
              limit: { type: 'integer' },
            },
          },
        },
      },
    },
    // The rows are one line of JSON. What is missing stands behind them, as a text of its own.
    output: { ...textOutput, render: (_, text) => text.split(/(?=\n)/).map((part) => ({ type: 'text', text: part })) },
    async execute(args, exec) {
      const { agent, signal, callId, rootCallId } = exec;
      if (!agent || !ctx.tools.get('read', agent)) throw Error('File reading is unavailable.');
      if (Object.hasOwn(args ?? {}, 'offset') || Object.hasOwn(args ?? {}, 'limit')) throw Error('Put offset and limit inside each range.');
      const { ranges, left } = fitBatch(args?.ranges);
      if (!ranges.length) throw Error('Expected two to four file ranges of at most 100 lines.');
      // No direct filesystem access. Each read gets its own current scope, cancellation and permission checks.
      const rows = [];
      for (let i = 0; i < ranges.length; i++) {
        signal.throwIfAborted();
        const { file_path, offset, limit } = ranges[i];
        const result = await ctx.tools.execute({
          agent,
          signal,
          name: 'read',
          arguments: { file_path, offset, limit },
          callId: callId + ':read:' + i,
          rootCallId: rootCallId || callId,
        });
        signal.throwIfAborted();
        const text = result.content
          .filter((b) => b.type === 'text')
          .map((b) => b.text)
          .join('\n');
        const row = { range: i + 1, ok: !result.isError, text };
        if (text.length > 3000) {
          const end = text.lastIndexOf('\n', 3000);
          row.text = text.slice(0, end > 0 ? end : 3000).replace(/[\uD800-\uDBFF]$/, '');
          row.truncated = true;
          // The read renderer includes a file header. Prefer its actual line labels.
          // Never derive a continuation from an error, a header, or an incomplete first line.
          const lines = row.text.match(/^(\d+): /gm);
          if (row.ok && end > 0 && lines?.length && lines.at(-1) === (offset + lines.length - 1) + ': ')
            row.nextOffset = offset + lines.length;
          else if (row.ok) row.hint = 'Use read for this range.';
        }
        rows.push(row);
        for (const context of result.additionalContexts ?? []) exec.deferContext(context);
      }
      // A range that was cut to 100 lines: a file that has no more lines is whole, one that could not be read says so itself, and a row may end before its 100 lines.
      const open = left.flatMap((x) => {
        if (typeof x === 'string') return x;
        const { ok, text, truncated, nextOffset } = rows[x], { file_path, offset } = ranges[x];
        return !ok || /\n\(End of file - /.test(text) ? [] : `${file_path} from line ${nextOffset ?? offset + (truncated ? 0 : 100)}`;
      });
      return JSON.stringify(rows) + (open.length ? `\nNot in this result (read_batch gives at most 4 ranges of 100 lines): ${open.join('; ')}. Use read with offset and limit for the rest.` : '');
    },
  };
}

// A local worker has few inference slots. Let foreground turns overtake queued
// helpers, with a bounded wait. Slots cover model streaming only, never tool waits.
export class LocalQueue {
  pending = [];
  active = 0;
  burst = 0;
  constructor(slots) {
    this.slots = Number.isSafeInteger(slots) && slots > 0 ? slots : 1;
  }
  enter(background, signal) {
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
      const ticket = {
        background,
        ready: () => {
          signal?.removeEventListener('abort', cancel);
          resolve();
        },
      };
      const cancel = () => {
        const i = this.pending.indexOf(ticket);
        if (i >= 0) this.pending.splice(i, 1);
        reject(signal.reason);
      };
      this.pending.push(ticket);
      signal?.addEventListener('abort', cancel, { once: true });
      this.drain();
    });
  }
  drain() {
    while (this.pending.length && this.active < this.slots) {
      const i = this.burst >= 3 ? 0 : this.pending.findIndex((t) => !t.background);
      const [ticket] = this.pending.splice(Math.max(i, 0), 1);
      this.burst = ticket.background || !this.pending.length ? 0 : this.burst + 1;
      this.active++;
      ticket.ready();
    }
  }
  async *run(background, signal, next) {
    await this.enter(background, signal);
    try {
      signal?.throwIfAborted();
      yield* next();
    } finally {
      this.active--;
      this.drain();
    }
  }
}

export function apply(ctx, config) {
  const routes = new Map(config.routes.map((r) => [r.route, { ...r, queue: new LocalQueue(r.slots) }]));
  ctx.tools.register(discovery(ctx, config.skills));
  if (config.batch) ctx.tools.register(batchReader(ctx));
  const viewKey = Symbol.for('strata.requestView');
  const view = (options) => {
    const route = routes.get(options.provider?.split('~')[0]);
    if (!route) return options;
    return projectRequest(options, route.window);
  };
  ctx.llm[viewKey] = view;
  ctx.on('dispose', () => {
    if (ctx.llm[viewKey] === view) delete ctx.llm[viewKey];
  });
  ctx.on('llm/stream', (options, next) => {
    const route = routes.get(options.provider?.split('~')[0]);
    if (!route || options.purpose || !options.sessionId) return next();
    // The host names the session of a goal. It waits behind the person's chat, like a helper; its request stays as it is.
    const background = options.sessionId.startsWith('session-goal-') ||
      ctx.agents.get(options.sessionId)?.session?.header?.origin === 'subagent';
    return route.queue.run(background, options.signal, next);
  });
}
