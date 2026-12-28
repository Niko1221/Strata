import { cancelOnAbort } from './stream-abort.mjs';

export const interrupted = (message = 'The response ended early. Partial output is preserved.') =>
  Object.assign(new Error(message), { interrupted: true });

/** 'length': the reply is cut at its limit. That is an end, not a fault: status.mjs says it and how to go on. */
export function checkFinish(reason) {
  if (['stop', 'end_turn', 'stop_sequence'].includes(reason)) return 'stop';
  if (['length', 'max_tokens', 'model_length', 'model_context_window_exceeded'].includes(reason)) return 'length';
  if (['aborted', 'cancelled', 'canceled', 'stopped'].includes(reason))
    throw Object.assign(interrupted('Request cancelled. Partial output is preserved.'), { cancelled: true });
  throw interrupted('The response ended early. Partial output is preserved.');
}

const invalid = () => interrupted('The model sent an invalid stream event. Partial output is preserved.');
const record = value => value && typeof value === 'object' && !Array.isArray(value);

/** Consume SSE data until the protocol terminator, even when the HTTP connection
 * stays open. Answers how the reply ended: 'stop' or 'length'. Some local engines send one JSON event per line without blank lines. */
export async function readCompletion(body, signal, consume, { chat = true, lost = () => interrupted() } = {}) {
  const reader = body.getReader();
  const off = cancelOnAbort(reader, signal);
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let buffer = '', event = '', finished = false, terminal = false, trailerTimer, end_ = 'stop';
  function dispatch() {
    signal?.throwIfAborted();
    if (!event) return;
    const raw = event.trim();
    event = '';
    if (chat && raw === '[DONE]') { terminal = true; return; }
    let data;
    try { data = JSON.parse(raw); } catch { throw invalid(); }
    if (!record(data) || (finished && data.choices?.length)) throw invalid();
    const reason = consume(data);
    if (reason != null) {
      if (checkFinish(reason) === 'length') end_ = 'length';
      finished = true;
      // A verified stop can precede a separate usage trailer and [DONE].
      // Bound only this optional tail, never the wait for model output.
      if (!chat) terminal = true;
      else trailerTimer = setTimeout(() => { void reader.cancel().catch(() => {}); }, 1000);
    }
  }
  try {
    while (!terminal) {
      let chunk;
      try { chunk = await reader.read(); }
      catch (cause) { signal?.throwIfAborted(); throw lost(cause); }
      signal?.throwIfAborted();
      try { buffer += chunk.done ? decoder.decode() + '\n\n' : decoder.decode(chunk.value, { stream: true }); }
      catch { throw invalid(); }
      let end;
      while (!terminal && (end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end).trimEnd();
        buffer = buffer.slice(end + 1);
        if (!line) dispatch();
        else if (line.startsWith('data:')) {
          const value = line.slice(5).trimStart();
          if (chat && event.endsWith('}') && (value.startsWith('{') || value === '[DONE]')) dispatch();
          event += (event ? '\n' : '') + value;
          if (chat && event === '[DONE]') dispatch();
        } else if (!/^(?:event|id|retry)?:/.test(line)) throw invalid();
        if (event.length > 4 * 1024 * 1024) throw invalid();
      }
      if (buffer.length > 4 * 1024 * 1024) throw invalid();
      if (chunk.done) break;
    }
    signal?.throwIfAborted();
    if (!terminal && !finished) throw lost();
    return end_;
  } finally {
    clearTimeout(trailerTimer);
    off();
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

/** Structured reasoning wins. For engines using inline thinking, recognize
 * only the opening prefix. Tags inside answer text and code are literal. */
export function chatOutput(emit, inline) {
  const open = '<think>', close = '</think>';
  let mode = inline ? 'prefix' : 'answer', pending = '', answered = false;
  function output(type, value) {
    if (!value) return;
    if (type === 'delta' && value.trim()) answered = true;
    emit(type, value);
  }
  function content(value) {
    if (mode === 'answer') return output('delta', value);
    pending += value;
    if (mode === 'prefix') {
      const prefix = pending.trimStart();
      if (open.startsWith(prefix) && prefix !== open) return;
      if (!prefix.startsWith(open)) {
        mode = 'answer';
        output('delta', pending);
        pending = '';
        return;
      }
      pending = prefix.slice(open.length);
      mode = 'thinking';
    }
    const end = pending.indexOf(close);
    if (end >= 0) {
      output('reasoning', pending.slice(0, end));
      output('delta', pending.slice(end + close.length));
      pending = '';
      mode = 'answer';
    } else {
      let keep = Math.min(close.length - 1, pending.length);
      while (keep && !pending.endsWith(close.slice(0, keep))) keep--;
      output('reasoning', pending.slice(0, pending.length - keep));
      pending = pending.slice(pending.length - keep);
    }
  }
  return {
    accept(data) {
      if (data.choices != null && !Array.isArray(data.choices)) throw invalid();
      const choice = data.choices?.find(c => c?.index === 0) ?? data.choices?.[0];
      if (!choice && (data.usage || data.timings || data.strata_mcp)) return;
      if (!record(choice) || (choice.delta == null ? choice.finish_reason == null : !record(choice.delta))) throw invalid();
      const delta = choice.delta ?? {};
      const thought = delta.reasoning_content ?? delta.reasoning;
      const text = delta.content ?? delta.refusal;
      if ((thought != null && typeof thought !== 'string') || (text != null && typeof text !== 'string')) throw invalid();
      if (thought) {
        if (mode === 'prefix' && !pending) mode = 'answer';
        output('reasoning', thought);
      }
      if (text) content(text);
      return choice.finish_reason;
    },
    /** `cut`: the limit came first, perhaps while the model still thought. */
    finish(toolResult = false, cut = false) {
      if (pending) output(mode === 'thinking' ? 'reasoning' : 'delta', pending);
      if (cut) return;
      if (mode === 'thinking' || (!answered && !toolResult))
        throw interrupted('The model returned no final answer. Partial output is preserved.');
    },
  };
}
