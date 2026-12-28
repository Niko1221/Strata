import type { NativeInstance, NativeState } from './native';
import type { Session } from './types';
import { chatInstance } from './no-model';
import { engineTime } from './monitor-activity';
import { lastChatReply } from './chat-metrics';

export interface LivePrefillInfo {
  kind: 'reading' | 'queued' | 'busy';
  done: number | null;
  total: number | null;
  pct: number | null;
  tokPerSec: number | null;
  reused: number | null;
  elapsedS: number | null;
  waitingCount: number;
  sampledAt?: number;
}

const finiteNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const posNum = (v: unknown): number | null => (finiteNum(v) && v > 0 ? v : null);
const nonNegNum = (v: unknown): number | null => (finiteNum(v) && v >= 0 ? v : null);

interface LiveSlot {
  state?: string;
  prompt_tokens?: number;
  prompt_read?: number;
  generated?: number;
}

export function extractInstancePrefill(instance: NativeInstance | undefined | null): Omit<LivePrefillInfo, 'kind'> & {
  state: 'reading' | 'queued' | 'busy' | 'idle';
  runningCount: number;
  outsideSlots: number;
} | null {
  if (!instance || instance.status !== 'ready') return null;
  const live = instance.metrics?.live as Record<string, unknown> | undefined;
  if (!live || typeof live !== 'object') return null;

  const sampledAt = engineTime(instance.metrics?.time);
  const slots = Array.isArray(live.slots) ? (live.slots as LiveSlot[]) : [];
  const readingSlot = slots.find(s => s && s.state === 'reading');
  const decodingSlot = slots.find(s => s && (s.state === 'decoding' || s.state === 'generating'));

  const waiting = (nonNegNum(live.waiting) ?? 0) + (nonNegNum(live.queued) ?? 0);
  const outsideSlots = nonNegNum(live.outside_slots) ?? 0;
  const runningCount = nonNegNum(live.running) ?? (live.state === 'reading' || live.state === 'generating' ? 1 : 0);
  const rawState = String(live.state ?? instance.phase ?? 'idle');

  const isReading = rawState === 'reading' || !!readingSlot;
  const isGenerating = rawState === 'generating' || rawState === 'thinking' || !!decodingSlot;
  const isQueued = rawState === 'queued' || (!isReading && !isGenerating && waiting > 0);

  if (!isReading && !isGenerating && !isQueued && runningCount <= 0) return null;

  const total = posNum(live.prompt_total) ?? posNum(readingSlot?.prompt_tokens) ?? (isReading ? posNum(live.prompt_tokens) : null);
  const done = nonNegNum(live.prompt_read) ?? nonNegNum(readingSlot?.prompt_read) ?? (isReading && total !== null ? 0 : null);
  const pct = done !== null && total !== null && total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : null;
  const reused = nonNegNum(live.reused);
  const elapsedS = posNum(live.elapsed_s);

  let tokPerSec = posNum(live.prefill_tok_s_mean);
  if (tokPerSec === null && isReading && done !== null && done > 0 && elapsedS !== null && elapsedS >= 0.3) {
    const fresh = reused !== null && reused < done ? done - reused : done;
    if (fresh > 0) tokPerSec = Math.round((fresh / elapsedS) * 10) / 10;
  }

  return {
    state: isReading ? 'reading' : isQueued ? 'queued' : 'busy',
    done,
    total,
    pct,
    tokPerSec,
    reused,
    elapsedS,
    waitingCount: waiting,
    runningCount,
    outsideSlots,
    sampledAt,
  };
}

/**
 * Extracts live prompt-processing (prefill) or queued state for the currently streaming local chat turn
 * directly from the active native Serve instance's polled `/metrics` snapshot.
 */
export function extractNativePrefill(
  native: NativeState | null,
  session: Session | null,
  allSessions?: readonly Session[] | null,
  now = Date.now(),
): LivePrefillInfo | null {
  if (!session || !native) return null;
  const reply = lastChatReply(session);
  if (!reply?.streaming || reply.remoteModel) return null;

  const instance = chatInstance(native);
  const info = extractInstancePrefill(instance);
  if (!info) return null;
  if (info.sampledAt && now - info.sampledAt >= 15_000) return null;

  const hasOutput = !!(
    reply.content?.trim() ||
    reply.reasoning?.trim() ||
    (reply.tokens ?? 0) > 0 ||
    reply.tools?.some(t => t.state === 'done' || t.state === 'running')
  );

  // Detect whether this chat is queued behind an earlier local chat currently occupying the model.
  const myStartedAt = Date.parse(reply.at) || now;
  let hasEarlierStreamingLocal = false;
  if (allSessions && allSessions.length > 1) {
    for (const other of allSessions) {
      if (other.id === session.id) continue;
      const otherReply = lastChatReply(other);
      if (!otherReply?.streaming || otherReply.remoteModel) continue;
      const otherStartedAt = Date.parse(otherReply.at) || 0;
      if (otherStartedAt > 0 && otherStartedAt < myStartedAt) {
        hasEarlierStreamingLocal = true;
        break;
      }
    }
  }

  const queuedBehindOther = !hasOutput && (
    info.state === 'queued' ||
    (hasEarlierStreamingLocal && (info.waitingCount > 0 || info.outsideSlots > 0 || info.runningCount > 1 || info.state === 'reading'))
  );

  if (queuedBehindOther) {
    return {
      kind: 'queued',
      done: null,
      total: null,
      pct: null,
      tokPerSec: null,
      reused: null,
      elapsedS: info.elapsedS,
      waitingCount: Math.max(1, info.waitingCount),
      sampledAt: info.sampledAt,
    };
  }

  if (info.state === 'reading' && !hasOutput) {
    return {
      kind: 'reading',
      done: info.done,
      total: info.total,
      pct: info.pct,
      tokPerSec: info.tokPerSec,
      reused: info.reused,
      elapsedS: info.elapsedS,
      waitingCount: info.waitingCount,
      sampledAt: info.sampledAt,
    };
  }

  if (info.state === 'reading' && hasOutput) {
    // Multi-step agent turn re-reading updated tool results into context before next generation step.
    return {
      kind: 'reading',
      done: info.done,
      total: info.total,
      pct: info.pct,
      tokPerSec: info.tokPerSec,
      reused: info.reused,
      elapsedS: info.elapsedS,
      waitingCount: info.waitingCount,
      sampledAt: info.sampledAt,
    };
  }

  return {
    kind: 'busy',
    done: null,
    total: null,
    pct: null,
    tokPerSec: info.tokPerSec,
    reused: null,
    elapsedS: info.elapsedS,
    waitingCount: info.waitingCount,
    sampledAt: info.sampledAt,
  };
}
