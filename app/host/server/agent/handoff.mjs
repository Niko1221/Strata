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
  // An attachment prefix contains file data, not the user's instruction.
  const body = row.files && !offset ? '' : text.slice(offset).trim();
  const tools = row.role === 'assistant' && Array.isArray(row.agentTools) ? row.agentTools : [];
  if (!body && !pictures && !files && !tools.length) return null;
  const toolNote = tools.length ? ' [tools: ' + tools.slice(0, 8).map(t =>
    `${String(t?.name ?? '').slice(0, 64)}${t?.preview ? ' ' + String(t.preview).slice(0, 80) : ''} (${String(t?.state ?? 'done').slice(0, 20)})`).join(', ') + ']' : '';
  const label = row.role + ':' + (pictures ? ' [Earlier picture pixels omitted. Ask to reattach if needed.]' : '') +
    (files || offset ? ' [Earlier file contents omitted.]' : '');
  return { label, body: body + toolNote, pictures, files: files || Number(offset > 0),
    clipped: row.clipped || tools.length > 8, user: row.role === 'user' };
}

export function conversationHandoff(history, message, omitted = 0, drop = false) {
  const eligible = history.filter((m, i) => m && (m.role === 'user' || m.role === 'assistant') &&
    !m.local && !m.timeSkipId && !m.unsent && !history[i + 1]?.unsent);
  const firstUser = eligible.find(m => m.role === 'user');
  const recent = eligible.slice(-40);
  if (firstUser && !recent.includes(firstUser)) recent.unshift(firstUser);
  const rows = recent.map(rowOf).filter(Boolean);
  const limits = { omitted: positive(omitted) + eligible.length - recent.length, clipped: 0, pictures: 0, files: 0 };
  if (drop) {
    limits.omitted += rows.length;
    return { prompt: message, limits };
  }
  // Reserve space for every row, then spend the remaining budget first on
  // the newest instructions and corrections. Keep both ends of long turns.
  const sizes = rows.map(r => Math.min(r.body.length, 200));
  let room = 18000 - rows.reduce((n, r, i) => n + r.label.length + sizes[i] + 2, 0);
  for (const user of [true, false]) {
    for (let i = rows.length - 1; i >= 0 && room > 0; i--) {
      if (rows[i].user !== user) continue;
      const add = Math.min(room, rows[i].body.length - sizes[i], 2400 - sizes[i]);
      sizes[i] += add;
      room -= add;
    }
  }
  const lines = rows.map((row, i) => {
    const n = sizes[i];
    let body = row.body;
    if (row.clipped || body.length > n) limits.clipped++;
    if (body.length > n) {
      const head = Math.floor(n / 3);
      body = body.slice(0, head) + '\n[… omitted …]\n' + body.slice(-(n - head - 16));
    }
    limits.pictures += row.pictures;
    limits.files += row.files;
    return row.label + ' ' + body;
  });
  const partial = Object.values(limits).some(Boolean);
  if (partial) lines.unshift('[Partial history. Ask about missing context if needed.]');
  const prompt = lines.length
    ? `Earlier in this conversation, before you were given tools:\n${lines.join('\n')}\n\nCurrent message:\n${message}`
    : message;
  return { prompt, limits: partial ? limits : null };
}
