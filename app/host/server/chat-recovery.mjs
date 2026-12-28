/**
 * A reply can outlive its page. Between full chat saves keep just the newly
 * displayed text, follow-up boundaries and completion status. Only a client
 * asking for that exact interrupted turn can read it back. No tools, actions,
 * credentials, attachments or model requests are replayed from this file.
 */
import { replyOutcome } from './reply-outcome.mjs';
import { readdirSync } from 'node:fs';
import { open, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';
import { syncDirectory, validChatId } from './chat-store.mjs';
import { linesOf } from './agent/say.mjs';

const suffix = '.reply.jsonl';
const textOf = value => typeof value === 'string' ? value : '';
const isFollowUp = f => f.type === 'agent-follow-up' || (f.type === 'queued-message' && f.state === 'delivered');

export function createChatRecovery(root, { interval = 500, warn = id => console.warn('[strata] Could not checkpoint reply for', id) } = {}) {
  const owners = new Map(), active = new Map(), writes = new Map(), files = new Set();
  const path = id => join(root, id + suffix);
  try {
    for (const name of readdirSync(root)) if (name.endsWith(suffix)) files.add(name.slice(0, -suffix.length));
  } catch { /* an inaccessible directory is also reported by the normal chat save */ }

  // Serialise cleanup behind any pending append, including a new turn starting
  // immediately after a successful save of the previous turn.
  function enqueue(id, work, onError) {
    const next = (writes.get(id) ?? Promise.resolve()).then(work).catch(onError);
    writes.set(id, next);
    void next.then(() => { if (writes.get(id) === next) writes.delete(id); });
    return next;
  }

  // A crash between saving the complete chat and removing its temporary
  // recovery file must not leave a second copy indefinitely. Only the host
  // that acquired the port does this, never a competing startup process.
  async function prune(store) {
    for (const id of [...files]) {
      if (!validChatId(id) || active.has(id) || owners.has(id)) continue;
      const rev = store.rev(id);
      try {
        const file = await store.read(id);
        const last = file && JSON.parse(file).session?.messages?.at(-1);
        if (!file) {
          // A missing file might be damaged or from a newer release.
          // Only a deletion marker confirms that it should be forgotten.
          if (store.deleted) { if (!store.deleted(id)) continue; }
          else await readFile(join(root, '.deleted', id));
        } else if (!last || last.streaming || last.interrupted) continue;
        if (!active.has(id) && !owners.has(id) && rev === store.rev(id)) await discard(id);
      } catch { /* keep it for another startup */ }
    }
  }

  function discard(id) {
    if (!validChatId(id)) return;
    owners.delete(id);
    active.get(id)?.cancel();
    active.delete(id);
    if (!files.delete(id)) return;
    return enqueue(id, () => unlink(path(id)), e => { if (e.code !== 'ENOENT') warn(id); });
  }

  // Called only after a successful chat file commit. Remember the owner of the
  // placeholder, never the chat itself. A periodic full save is still in flight
  // from the point of view of the turn, so it must not clear the journal.
  function saved(id, session) {
    const last = session.messages?.at?.(-1);
    const writer = active.get(id);
    if (last?.role === 'assistant' && last.streaming && last.requestId && last.id) {
      if (!writer?.owns(last.requestId)) {
        owners.set(id, { requestId: last.requestId, messageId: last.id });
      }
      return;
    }
    if (last?.interrupted && !writer?.replayed) return;
    discard(id);
  }

  function begin(id, requestId, onFailure) {
    const owner = owners.get(id);
    if (!validChatId(id) || !requestId || owner?.requestId !== requestId) return;
    discard(id);
    let bound, model, agent, timer, closed = false, failed = false, warned = false, good = 0, first = true, answered = false, hasResult = false;
    const pendingTools = new Set();
    let pending = [], kept = [], current, size = 0;
    function flush() {
      clearTimeout(timer);
      timer = undefined;
      if (!pending.length || failed) return writes.get(id);
      const initial = first;
      const batch = pending;
      pending = []; current = undefined; size = 0; first = false;
      if (initial) {
        files.add(id);
        batch.unshift({ v: 1, chatId: id, ...owner, bound, model, agent });
      }
      return enqueue(id, async () => {
        if (failed) return; // never append after a potentially torn line
        // Batches kept from a refused write go first, in one line with this one.
        const all = [...kept, ...batch], line = Buffer.from(JSON.stringify(all) + '\n');
        kept = all;
        // It holds more than any refused write before it, so it covers what that left behind.
        const handle = await open(path(id), good ? 'r+' : 'w', 0o600);
        try {
          if ((await handle.write(line, 0, line.length, good)).bytesWritten < line.length) throw new Error('The disk took only a part of it.');
          await handle.sync();
        } finally { await handle.close(); }
        good += line.length; kept = [];
        if (initial) await syncDirectory(root);
      }, () => {
        if (kept.length > 20_000) failed = true;
        if (warned) return;
        warned = true;
        warn(id);
        try { onFailure?.(); } catch { /* an unavailable page cannot prevent the full save */ }
      });
    }
    function finish() {
      closed = true;
      const saved = flush();
      // A detached reply can stay on disk until the next launch. Release the
      // callback that references the original HTTP response once writes settle.
      void saved?.then(() => { onFailure = undefined; });
      if (!saved) onFailure = undefined;
      return saved;
    }
    function frame(f) {
      if (closed || failed || (f.chatId && f.chatId !== id)) return;
      if (f.type === 'start' || f.type === 'queued') {
        if (f.requestId) bound ??= f.requestId;
        if (f.model) model = textOf(f.model);
        if (f.agent) agent = true;
        return;
      }
      if (f.requestId && f.requestId !== (bound ?? requestId)) return;
      if (f.type === 'done' || f.type === 'error') {
        if (!pendingTools.size && replyOutcome(f, answered, hasResult) === 'complete') {
          pending.push({ done: true, verified: true, hasResult, tokensIn: f.tokensIn, tokensOut: f.tokensOut, usageSource: f.usageSource, durationMs: f.durationMs });
        }
        finish();
        return;
      }
      if (isFollowUp(f)) {
        const m = f.message;
        if (!m?.id || typeof m.text !== 'string') return;
        answered = hasResult = false;
        pending.push({ followUp: { id: m.id, text: m.text, at: m.at ?? new Date().toISOString() } });
        flush();
        return;
      }
      if (f.type === 'resync' && f.replace) {
        // An attempt broke off and the answer began anew: from here this text counts, not the lines before it.
        pending.push(current = { replace: true, content: textOf(f.content), reasoning: textOf(f.reasoning), followUps: f.followUps, said: f.said });
        answered = textOf(f.content).trim().length > 0;
        flush();
        return;
      }
      // Only remember IDs in memory. An outstanding action must not become
      // a successful reply when the checkpoint is replayed without its cards.
      if (f.type === 'agent-tool' && f.tool?.id) {
        if (f.tool.state === 'running' || f.tool.state === 'proposed') pendingTools.add(f.tool.id);
        else pendingTools.delete(f.tool.id);
      }
      if (f.type === 'native-tool' && f.event?.id) {
        if (f.event.event === 'result') pendingTools.delete(f.event.id);
        else pendingTools.add(f.event.id);
      }
      if ((f.type === 'agent-tool' && f.tool?.id && f.tool.state === 'done') ||
          (f.type === 'native-tool' && f.event?.id && f.event.event === 'result' && f.event.ok === true) ||
          (f.type === 'plan' && f.event === 'proposed' && f.plan?.id)) hasResult = true;
      if (f.type !== 'delta' && f.type !== 'reasoning') return;
      const text = f.completedStepFor ? '\n\n' : textOf(f.text);
      if (!text) return;
      if (!current) pending.push(current = { content: '', reasoning: '' });
      current[f.type === 'delta' ? 'content' : 'reasoning'] += text;
      if (linesOf(f).length) current.said = [...(current.said ?? []), ...linesOf(f)];
      size += text.length;
      // First visible output immediately. Thereafter one append per interval,
      // including a short burst followed by a quiet tool or model wait.
      const firstAnswer = !answered && f.type === 'delta' && text.trim().length > 0;
      if (firstAnswer) answered = true;
      if (first || firstAnswer || size >= 64 * 1024) flush();
      else if (!timer) { timer = setTimeout(flush, interval); timer.unref?.(); }
    }
    const writer = {
      frame, finish, flush, owns: req => req === requestId || req === bound,
      get live() { return !closed; },
      cancel() { closed = true; clearTimeout(timer); pending = []; onFailure = undefined; },
    };
    active.set(id, writer);
    return writer;
  }

  async function replay(id, requestId, readChat) {
    if (!validChatId(id) || !requestId || !files.has(id) || active.get(id)?.live) return null;
    await writes.get(id);
    try {
      const session = await readChat(id);
      const last = session?.messages?.at(-1);
      if (session?.id !== id || last?.role !== 'assistant' || last.requestId !== requestId ||
          last.stopped || (!last.streaming && !last.interrupted)) return null;
      const raw = await readFile(path(id), 'utf8');
      // Ignore an unterminated tail, even if its JSON happens to parse.
      const lines = raw.slice(0, raw.lastIndexOf('\n') + 1).split('\n');
      let header, content = '', reasoning = '', done, replace;
      const followUps = [], said = [];
      for (const line of lines) {
        if (!line || done) break;
        let batch;
        try { batch = JSON.parse(line); } catch { break; }
        if (!Array.isArray(batch)) break;
        if (!header) {
          header = batch.shift();
          if (header?.v !== 1 || header.chatId !== id || ![header.requestId, header.bound].includes(requestId)) return null;
          const original = session.messages.findIndex(m => m.id === header.messageId);
          if (original < 0 || !session.messages.slice(original).every((m,i) => i % 2
            ? m.role === 'user' : m.role === 'assistant' && m.requestId === requestId)) return null;
        }
        for (const piece of batch) {
          if (piece.replace) { replace = true; content = reasoning = ''; said.length = 0; if (piece.followUps) followUps.splice(0, Infinity, ...piece.followUps); }
          if (piece.followUp) followUps.push({ ...piece.followUp, offset: content.length, reasoningOffset: reasoning.length });
          if (Array.isArray(piece.said)) said.push(...piece.said);
          content += textOf(piece.content);
          reasoning += textOf(piece.reasoning);
          if (piece.done) { done = piece; break; }
        }
      }
      if (!header || (!content && !reasoning && !followUps.length && !done?.hasResult) || active.get(id)?.live || !files.has(id)) return null;
      const frames = [
        { type: 'start', requestId, resumed: true, model: header.model, agent: header.agent },
        { type: 'resync', requestId, checkpoint: true, replace, content, said, reasoning, followUps },   // replace: the saved chat may still hold the lost attempt
      ];
      // Older journals recorded even unverified EOF as done. Keep their text only.
      if (done?.verified && (done.hasResult || content.slice(followUps.at(-1)?.offset ?? 0).trim()))
        frames.push({ type: 'done', requestId, finishReason: 'stop', checkpointResult: done.hasResult, tokensIn: done.tokensIn, tokensOut: done.tokensOut,
        durationMs: done.durationMs, usageSource: done.usageSource });
      // Only a subsequent confirmed transcript save can retire the file.
      const writer = active.get(id);
      if (writer) writer.replayed = true;
      else active.set(id, { replayed: true, owns: req => req === requestId, cancel() {} });
      return frames;
    } catch { return null; }
  }

  async function drain() {
    for (const writer of active.values()) writer.flush?.();
    await Promise.allSettled([...writes.values()]);
  }
  return { saved, begin, replay, discard, drain, prune };
}
