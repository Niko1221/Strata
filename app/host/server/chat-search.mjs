/** Search the text shown in a conversation. File bodies and tool arguments are private context. */
import { crc32 } from 'node:zlib';
import { DatabaseSync } from 'node:sqlite';
import { setImmediate } from 'node:timers/promises';

const fileFields = [['attachments', 'name'], ['artifacts', 'title'], ['photos', 'name'], ['deliverables', 'name'], ['media', 'title']];
function* files(message) {
  for (const [field, key] of fileFields) {
    if (!Array.isArray(message?.[field])) continue;
    for (const file of message[field]) if (typeof file?.[key] === 'string') yield file[key];
  }
}

export function visible(message) {
  const text = typeof message?.content === 'string' ? message.content : '';
  return message?.promptOffset > 0 ? text.slice(message.promptOffset) : text;
}

// A small per-chat trigram filter can rule out a transcript without reading it.
// A collision or deleted text only adds candidates. Always verify against live
// messages. Missing or damaged filters force a full check and never hide hits.
const size = 2048;
function scan(text, bits, test) {
  let prev = 0;
  for (let i = 0; i < text.length; i++) {
    prev = ((prev << 8) | (text.charCodeAt(i) & 255)) & 0xffffff;
    if (i < 2) continue;
    const index = Math.imul(prev, 0x9e3779b1) >>> 18;
    const mask = 1 << (index & 7);
    if (test) {
      if (!(bits[index >> 3] & mask)) return false;
    } else bits[index >> 3] |= mask;
  }
  return true;
}

function valid(filter) {
  return filter?.bits?.length === size && crc32(filter.bits) === filter.checksum;
}

export function buildFilter(previous, title, messages) {
  if (previous !== null && !valid(previous)) return null;
  const bits = previous?.bits ?? new Uint8Array(size);
  scan(String(title ?? '').toLowerCase(), bits, false);
  for (const m of messages) {
    scan(visible(m).toLowerCase(), bits, false);
    for (const name of files(m)) scan(name.toLowerCase(), bits, false);
  }
  return { bits, checksum: crc32(bits) };
}

function excerpt(text, start, length) {
  const from = Math.max(0, start - 34);
  const to = Math.min(text.length, start + length + 72);
  return (from ? '…' : '') + text.slice(from, to).replace(/[\r\n\t]/g, ' ') + (to < text.length ? '…' : '');
}

// Keep in sync with historyMatches(session, term, true) in src/lib/chat-history.ts.
function matcher(title, query) {
  const phrase = query.includes(' ');
  let tail = phrase ? String(title ?? '').slice(-query.length) : '';
  return m => {
    const text = visible(m);
    const index = text.toLowerCase().indexOf(query);
    let sample = index >= 0 ? excerpt(text, index, query.length) : '';
    if (!sample) for (const file of files(m)) {
      if (file.toLowerCase().includes(query)) { sample = file; break; }
    }
    if (phrase) {
      const boundary = tail + ' ' + text.slice(0, query.length);
      const offset = boundary.toLowerCase().indexOf(query);
      if (!sample && offset >= 0 && offset < tail.length && offset + query.length > tail.length + 1) sample = boundary;
      tail = text.length >= query.length ? text.slice(-query.length) : (tail + ' ' + text).slice(-query.length);
    }
    if (sample) return { messageId: m.id, excerpt: sample };
  };
}

export function firstMatch(title, messages, query) {
  const match = matcher(title, query);
  for (const m of messages) {
    const hit = match(m);
    if (hit) return hit;
  }
}

// A short-lived, read-only snapshot yields to saves, cancellation and shutdown.
// WAL keeps the reader and writer independent, even when checking every turn.
export async function searchChats(path, term, signal) {
  const query = term.trim().toLowerCase();
  if (!query) return [];
  // Spaces can span the title and any number of turns. Some Unicode lower-case
  // rules also depend on context, so check such phrases directly.
  const parts = query.includes(' ') && /[^\x00-\x7f]/.test(query) ? [] : query.split(' ').filter(part => part.length >= 3);
  const db = new DatabaseSync(path, { readOnly: true });
  try {
    db.exec('BEGIN');
    const rows = db.prepare(`SELECT c.id,c.rev,c.title,f.bits,f.checksum
      FROM chats c LEFT JOIN filters f ON c.id=f.id AND c.rev=f.rev WHERE c.trashed=0`);
    const turns = db.prepare('SELECT body FROM messages WHERE id=? ORDER BY seq');
    const matches = [];
    let deadline = performance.now() + 8;
    async function yieldToWriter() {
      await setImmediate();
      signal.throwIfAborted();
      deadline = performance.now() + 8;
    }
    for (const row of rows.iterate()) {
      if (performance.now() > deadline) await yieldToWriter();
      if (parts.length && valid(row) && !parts.every(part => scan(part, row.bits, true))) continue;
      const match = matcher(row.title, query);
      for (const { body } of turns.iterate(row.id)) {
        if (performance.now() > deadline) await yieldToWriter();
        const hit = match(JSON.parse(body));
        if (hit) { matches.push({ id: row.id, rev: row.rev, ...hit }); break; }
      }
    }
    return matches;
  } finally { db.close(); }
}
