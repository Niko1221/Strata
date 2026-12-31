import { baselineItems } from './events.mjs';

// Session/follow opens on the latest message page, even after socket replacement.
// Only fetch pages for a gap in an existing subscription. Pin the read to the
// snapshot cut so concurrent appends cannot displace or reorder missed records.
const MAX_GAP = 8192, MAX_PENDING = 4096, MAX_PAGES = 32;
const gapError = () => new Error('Unable to verify the missing session events.');

// Session pages are contiguous cuts of the log, including intermediate tool
// events. A last sequence alone cannot prove that the middle arrived.
function continuous(rows, end) {
  const start = end + 1 - rows.length;
  return start >= 0 && rows.every((r, i) => r?.type === 'event' && r.event?.seq === start + i);
}

async function backfill(gw, address, snapshot, cursor, signal) {
  const pages = [snapshot.records];
  if (snapshot.cursor - cursor > MAX_GAP) throw gapError();
  let beforeSeq = snapshot.records[0].event.seq;
  for (let count = 0; beforeSeq > cursor + 1; count++) {
    if (count === MAX_PAGES) throw gapError();
    const request = { address, throughSeq: snapshot.cursor, beforeSeq, maxMessages: 50 };
    const page = await gw.rpc('session/page', { request }, { signal });
    signal.throwIfAborted();
    const rows = page?.records;
    if (!Array.isArray(rows) || !rows.length || rows.length > MAX_GAP || !continuous(rows, beforeSeq - 1)) throw gapError();
    beforeSeq = rows[0].event.seq;
    pages.push(rows);
  }
  return { ...snapshot, records: pages.reverse().flat(), hasMore: beforeSeq > 0 };
}

export function followSession(gw, request, handlers, after) {
  const { address } = request;
  let stream, cursor = after, waiting, closed = false, attempt, next = 0, identified = false;
  function close() {
    if (closed) return;
    closed = true;
    waiting?.controller.abort();
    waiting = null;
    stream?.close();
  }
  function fail(error) {
    if (closed) return;
    close();
    handlers.onError?.(error);
  }
  function deliver(item) {
    if (closed) return;
    if (item.type === 'snapshot') {
      cursor = item.cursor;
      // A fork's opening page can include ancestor actions and even a completed
      // parent turn. The gateway validates this descriptor against the fork
      // boundary. Filter after gap recovery, preserving the original cursor.
      const start = address.kind === 'subagent' ? item.projections?.values?.subagent?.seq : undefined;
      handlers.onItem(Number.isSafeInteger(start) && start > 0 && item.records?.[0]?.event?.seq < start
        ? { ...item, records: item.records.filter(r => r.event?.seq >= start) }
        : item);
      // Reconstruct only the unseen part of the current attempt. Otherwise
      // "AB" + (socket drops during "CD") + "EF" becomes "ABEF" + "EF".
      const skip = item.assistantStream?.activeAttempt?.attemptId === attempt ? next : 0;
      for (const chunk of baselineItems(item.assistantStream, skip)) deliver(chunk);
      return;
    }
    if (item.type === 'event') {
      if (!Number.isSafeInteger(item.event?.seq)) return fail(gapError());
      if (item.event.seq <= cursor) return;
      if (identified && item.event.seq !== cursor + 1) return fail(gapError());
      cursor = item.event.seq;
    }
    const f = item.type === 'assistant-stream' ? item.frame : null;
    if (f?.type === 'chunk' && f.attemptId != null && Number.isSafeInteger(f.index)) {
      if (attempt !== f.attemptId) { attempt = f.attemptId; next = 0; }
      if (f.index < next) return;
      next = f.index + 1;
    }
    handlers.onItem(item);
  }
  function receive(item) {
    if (closed) return;
    if (item.type !== 'snapshot') {
      if (!waiting) return deliver(item);
      if (waiting.live.length >= MAX_PENDING) return fail(gapError());
      waiting.live.push(item);
      return;
    }
    // A second disconnect supersedes the incomplete read and its buffered tail.
    waiting?.controller.abort();
    waiting = null;
    const id = address.kind === 'session' ? address.sessionId : address.childSessionId;
    if (identified || item.header?.id !== undefined) {
      if (item.header?.id !== id || !Number.isSafeInteger(item.cursor) || item.cursor < -1 ||
          !Array.isArray(item.records) || !continuous(item.records, item.cursor) ||
          (item.cursor >= 0 && !item.records.length) ||
          (Number.isSafeInteger(cursor) && (item.cursor < cursor ||
            (!item.hasMore && item.records[0]?.event.seq > cursor + 1)))) return fail(gapError());
      identified = true;
    }
    if (Number.isSafeInteger(cursor) && item.cursor > cursor && item.hasMore) {
      const before = item.records?.[0]?.event?.seq;
      if (!Number.isSafeInteger(before) || before > item.cursor) return fail(gapError());
      if (before > cursor + 1) {
        const held = waiting = { live: [], controller: new AbortController() };
        const signal = AbortSignal.any([held.controller.signal, AbortSignal.timeout(15_000)]);
        // Given back: an event in it that cannot be read is caught where all others are (gateway-client.mjs).
        return backfill(gw, address, item, cursor, signal).then(restored => {
          if (waiting !== held) return;
          waiting = null;
          deliver(restored);
          for (const live of held.live) deliver(live);
        }, error => { if (waiting === held) fail(error); });
      }
    }
    deliver(item);
  }
  stream = gw.openStream('session/follow', { request }, {
    onItem: receive, onError: fail,
    onEnd() { if (!closed) { close(); handlers.onEnd?.(); } },
  });
  if (closed) stream.close();
  return { close };
}
