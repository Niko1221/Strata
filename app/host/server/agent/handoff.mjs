/** A fresh Harness session needs a bounded text history. Plain-chat interludes
 * use the same representation, but only after the last known agent reply. */
const positive = value => Number.isSafeInteger(value) && value > 0 ? value : 0;

export function agentHistory(body) {
  const history = Array.isArray(body.history) ? body.history : [];
  const hints = body.historyHints;
  if (!Array.isArray(hints?.rows) || hints.rows.length !== history.length) {
    return { history, historySinceAgent: Array.isArray(body.historySinceAgent) ? body.historySinceAgent.filter(Boolean) : [] };
  }
  // Keep the plain provider wire format clean. Bind offsets and photo counts
  // by position, never by matching identical message text.
  const rows = history.map((row, i) => {
    const { id, pictures, files, promptOffset } = hints.rows[i] ?? {};
    return { ...row, id, pictures, files, promptOffset };
  });
  const interlude = rows.slice(positive(hints.interlude));
  const anchor = hints.anchor?.role === 'user' && positive(hints.omitted) ? [hints.anchor] : [];
  return {
    history: [...anchor, ...rows], historySinceAgent: interlude,
    historyOmitted: Math.max(0, positive(hints.omitted) - anchor.length),
    interludeOmitted: positive(hints.interludeOmitted),
  };
}

function rowOf(row) {
  const parts = Array.isArray(row.content) ? row.content : [];
  const text = typeof row.content === 'string' ? row.content : parts
    .filter(p => (p?.type === 'text' || p?.type === 'input_text') && typeof p.text === 'string')
    .map(p => p.text).join('\n');
  const pictures = Math.max(positive(row.pictures), parts.filter(p => p?.type === 'image_url' || p?.type === 'image' || p?.type === 'input_image').length);
  const files = positive(row.files) || positive(row.filesOmitted);
  const offset = positive(row.promptOffset);
  // The page's word about a message that was stopped stands in front of its files (STOPPED_NOTE in store.ts): it is no part of them.
  const stopped = row.role === 'user' && offset ? /^\[The person stopped this message\.[^\n]*\]\n/.exec(text)?.[0] ?? '' : '';
  // An attachment prefix contains file data, not the user's instruction.
  // A line that looks like one of the marks of this text (a pasted log) is set in: the first request is found by them again (strata-compaction.mjs).
  const body = (row.files && !offset ? '' : stopped + text.slice(offset).trim()).replace(/\n(?=(?:user|assistant):|Current message:\n|\[\d+ messages are left out)/g, '\n ')
    + (row.interrupted ? ' [the app ended here, in the middle of this answer]' : '');
  const tools = row.role === 'assistant' && Array.isArray(row.agentTools) ? row.agentTools : [];
  if (!body && !pictures && !files && !tools.length) return null;
  const toolNote = tools.length ? ' [tools: ' + tools.slice(0, 8).map(t =>
    `${String(t?.name ?? '').slice(0, 64)}${t?.preview ? ' ' + String(t.preview).slice(0, 80) : ''} (${String(t?.state ?? 'done').slice(0, 20)})`).join(', ') + ']' : '';
  const label = row.role + ':' + (pictures ? ' [Earlier picture pixels omitted. Ask to reattach if needed.]' : '') +
    (files || offset ? ' [Earlier file contents omitted.]' : '');
  // The answer that was cut off with the app: the model goes on from its end.
  return { label, body: body + toolNote, pictures, files: files || Number(offset > 0),
    clipped: row.clipped || tools.length > 8, user: row.role === 'user', tail: !!row.interrupted };
}

/** `window`: the context of the model. The talk takes about a sixth of it; without it, what a window of 32K allows. */
export function conversationHandoff(history, message, omitted = 0, drop = false, window = 0) {
  const total = window > 0 ? Math.round(window * 0.55) : 18000;   // characters: a sixth of the window at 3.3 for a token
  const eligible = history.filter((m, i) => m && (m.role === 'user' || m.role === 'assistant') &&
    !m.local && !m.timeSkipId && !m.unsent && !history[i + 1]?.unsent);
  const firstUser = eligible.find(m => m.role === 'user');
  const recent = eligible.slice(-Math.max(4, Math.min(40, Math.floor(total / 300))));
  const apart = !!firstUser && !recent.includes(firstUser);
  if (apart) recent.unshift(firstUser);
  const rows = recent.map(rowOf).filter(Boolean);
  const limits = { omitted: positive(omitted) + eligible.length - recent.length, clipped: 0, pictures: 0, files: 0 };
  if (drop) {
    limits.omitted += rows.length;
    return { prompt: message, limits };
  }
  // Reserve space for every row, then spend the remaining budget first on
  // the newest instructions and corrections. Keep both ends of long turns.
  const sizes = rows.map(r => Math.min(r.body.length, 200));
  let room = total - rows.reduce((n, r, i) => n + r.label.length + sizes[i] + 2, 0);
  const most = Math.max(2400, Math.round(total * 0.13));
  // The first message often holds the wish and its rules: up to a third is kept for it.
  const first = rows.findIndex(r => r.user);
  if (first >= 0 && room > 0) {
    const add = Math.max(0, Math.min(room, rows[first].body.length - sizes[first], Math.round(total / 3) - sizes[first]));
    sizes[first] += add;
    room -= add;
  }
  // The newest answer often is what the message speaks of ("build it by this plan"): it may take half of the room.
  const newest = rows.findLastIndex(r => !r.user);
  for (const user of [true, false]) {
    for (let i = rows.length - 1; i >= 0 && room > 0; i--) {
      if (rows[i].user !== user) continue;
      const add = Math.min(room, rows[i].body.length - sizes[i], Math.max(0, (i === newest ? Math.max(most, Math.round(total / 2)) : most) - sizes[i]));
      sizes[i] += add;
      room -= add;
    }
  }
  const lines = rows.map((row, i) => {
    const n = sizes[i];
    let body = row.body;
    if (row.clipped || body.length > n) limits.clipped++;
    if (body.length > n && row.tail) body = '[… omitted …]\n' + body.slice(-Math.max(1, n - 16));
    else if (body.length > n) {
      const head = Math.floor(n / 3);
      body = body.slice(0, head) + '\n[… omitted …]\n' + body.slice(-(n - head - 16));
    }
    limits.pictures += row.pictures;
    limits.files += row.files;
    return row.label + ' ' + body;
  });
  if (apart && lines.length > 1 && limits.omitted) lines.splice(1, 0, `[${limits.omitted} messages are left out here to save room]`);
  const partial = Object.values(limits).some(Boolean);
  if (partial) lines.unshift('[Partial history. Ask about missing context if needed.]');
  const prompt = lines.length
    ? `Earlier in this conversation (tool results are not shown):\n${lines.join('\n')}\n\nCurrent message:\n${message}`
    : message;
  return { prompt, limits: partial ? limits : null };
}
