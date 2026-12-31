import type { IconName } from '../components/ui';
import { tr } from './i18n';

export interface RawActivityEntry {
  text: string;
  at: number;
}

export type WorkLogKind = 'start' | 'read' | 'think' | 'search' | 'write' | 'tool' | 'agent' | 'done' | 'error';

export interface WorkLogStep {
  key: string;
  kind: WorkLogKind;
  icon: IconName;
  title: string;
  /** The host's sentence when the title is that sentence without its dots: the word list knows it with them. */
  said?: string;
  badge?: string;
  durationMs?: number;
  live?: boolean;
}

export interface WorkLogSummary {
  steps: WorkLogStep[];
  totalDurationMs: number;
  rawCount: number;
}

const PROGRESSIVE_PREFIX_RE = /^(thinking|generating|writing answer|starting)(?:\b|[.…·:\s])/i;
const TRAILING_COUNTER_RE = /(?:[·—-]|\.{2,}|…|\s)+\s*(\d[\d,.]*\s*(?:tokens?|tok|bytes?|kb|mb|gb|lines?|%))\s*$/i;

function normalizePhaseStem(text: string): string {
  const trimmed = text.trim();
  const prefix = trimmed.match(PROGRESSIVE_PREFIX_RE);
  if (prefix) return prefix[1].toLowerCase();
  return trimmed
    .replace(TRAILING_COUNTER_RE, '')
    .replace(/[.…:\s]+$/, '')
    .trim()
    .toLowerCase();
}

/**
 * Returns true when `nextText` is an in-place progress update of the same phase as `prevText`
 * (for example, consecutive `"Thinking... 1 tokens"` -> `"Thinking... 49 tokens"` frames).
 */
export function isProgressiveActivityUpdate(prevText: string, nextText: string): boolean {
  const a = prevText.trim();
  const b = nextText.trim();
  if (!a || !b) return false;
  if (a === b) return true;
  if (PROGRESSIVE_PREFIX_RE.test(a) && PROGRESSIVE_PREFIX_RE.test(b)) {
    return normalizePhaseStem(a) === normalizePhaseStem(b);
  }
  if (TRAILING_COUNTER_RE.test(a) || TRAILING_COUNTER_RE.test(b)) {
    const stemA = normalizePhaseStem(a);
    const stemB = normalizePhaseStem(b);
    return stemA.length > 0 && stemA === stemB;
  }
  return false;
}

function normalizeCounterBadge(raw: string): string {
  const cleaned = raw.trim().replace(/\s+/g, ' ');
  return /^1 tokens$/i.test(cleaned) ? '1 token' : cleaned;
}

const withoutDots = (text: string) => text.replace(/(?:\.{2,}|…)+\s*$/, '').trim();

/** The step in the person's language. The host's whole sentence is looked up first: "Writing the answer" alone would be read as a file of that name. */
export function stepWords(step: Pick<WorkLogStep, 'title' | 'said'>): string {
  const words = step.said ? tr(step.said) : tr(step.title);
  return step.said && step.title === withoutDots(step.title) ? withoutDots(words) : words;
}

function classifyStep(
  rawText: string,
  isLiveLast: boolean,
): { kind: WorkLogKind; icon: IconName; title: string; badge?: string } {
  const trimmed = rawText.trim();
  let working = trimmed;
  let counterBadge: string | undefined;

  const counterMatch = working.match(TRAILING_COUNTER_RE);
  if (counterMatch) {
    counterBadge = normalizeCounterBadge(counterMatch[1]);
    working = working.slice(0, counterMatch.index).trim();
  }

  let detailBadge: string | undefined;
  const dotIdx = working.indexOf(' · ');
  if (dotIdx > 0) {
    detailBadge = working.slice(dotIdx + 3).trim() || undefined;
    working = working.slice(0, dotIdx).trim();
  }

  const cleanStem = withoutDots(working);
  const lower = cleanStem.toLowerCase();
  const badge = detailBadge && counterBadge ? `${detailBadge} · ${counterBadge}` : detailBadge ?? counterBadge;

  if (/^thinking\b/i.test(lower)) {
    return {
      kind: 'think',
      icon: 'thinking',
      title: isLiveLast ? 'Thinking…' : 'Thought',
      badge,
    };
  }
  if (/^starting\b/i.test(lower) || lower === 'started') {
    return {
      kind: 'start',
      icon: 'play',
      title: isLiveLast ? 'Starting…' : 'Started',
      badge,
    };
  }
  if (lower === 'read your message' || /^received\b/i.test(lower)) {
    return {
      kind: 'read',
      icon: 'chat',
      title: cleanStem || trimmed,
      badge,
    };
  }
  if (
    lower === 'wrote answer' ||
    lower === 'finished' ||
    lower === 'done' ||
    lower === 'completed'
  ) {
    return {
      kind: 'done',
      icon: 'check',
      title: cleanStem || trimmed,
      badge,
    };
  }
  if (/^(?:generating|writing answer)\b/i.test(lower)) {
    return {
      kind: 'write',
      icon: 'pencil',
      title: isLiveLast ? 'Writing answer…' : 'Wrote answer',
      badge,
    };
  }
  if (/^(?:failed|error|stopped|cancelled|canceled|denied)\b/i.test(lower)) {
    return {
      kind: 'error',
      icon: 'warning',
      title: cleanStem || trimmed,
      badge,
    };
  }
  if (/^(?:search|searched|searching|brows|fetch|fetched|lookup|web)\b/i.test(lower)) {
    return {
      kind: 'search',
      icon: 'search',
      title: isLiveLast && /(?:ing)$/i.test(cleanStem) ? `${cleanStem}…` : cleanStem || trimmed,
      badge,
    };
  }
  if (/^(?:read|reading|inspect|inspected|inspecting|open|opened|opening|scan|scanned|scanning)\b/i.test(lower)) {
    return {
      kind: 'read',
      icon: 'file',
      title: isLiveLast && /(?:ing)$/i.test(cleanStem) ? `${cleanStem}…` : cleanStem || trimmed,
      badge,
    };
  }
  if (/^(?:writ|wrote|edit|edited|creat|updat|patch|sav)/i.test(lower)) {
    return {
      kind: 'write',
      icon: 'pencil',
      title: isLiveLast && /(?:ing)$/i.test(cleanStem) ? `${cleanStem}…` : cleanStem || trimmed,
      badge,
    };
  }
  if (/^(?:delegat|helper|subagent|spawn|agent)\b/i.test(lower)) {
    return {
      kind: 'agent',
      icon: 'experts',
      title: cleanStem || trimmed,
      badge,
    };
  }
  return {
    kind: 'tool',
    icon: 'tool',
    title: isLiveLast && /\.\.\.|…$/.test(working) ? `${cleanStem}…` : cleanStem || trimmed,
    badge,
  };
}

/**
 * Coalesces noisy status frames into clean, human-readable timeline steps with per-step timing.
 */
export function summarizeWorkLog(
  entries: readonly RawActivityEntry[] | undefined | null,
  streaming = false,
): WorkLogSummary {
  if (!entries?.length) {
    return { steps: [], totalDurationMs: 0, rawCount: 0 };
  }

  interface Bucket {
    text: string;
    firstAt: number;
    lastAt: number;
  }

  const buckets: Bucket[] = [];
  for (const item of entries) {
    const text = typeof item?.text === 'string' ? item.text.trim() : '';
    if (!text) continue;
    const at = Number.isFinite(item.at) ? item.at : 0;
    const prev = buckets.at(-1);
    if (prev && isProgressiveActivityUpdate(prev.text, text)) {
      prev.text = text;
      if (at > prev.lastAt) prev.lastAt = at;
    } else {
      buckets.push({ text, firstAt: at, lastAt: at });
    }
  }

  if (!buckets.length) {
    return { steps: [], totalDurationMs: 0, rawCount: entries.length };
  }

  const steps: WorkLogStep[] = buckets.map((bucket, idx) => {
    const isLast = idx === buckets.length - 1;
    const isLiveLast = streaming && isLast;
    const next = buckets[idx + 1];
    const rawDelta = next
      ? next.firstAt - bucket.firstAt
      : bucket.lastAt - bucket.firstAt;
    const durationMs = Number.isFinite(rawDelta) && rawDelta >= 250 ? rawDelta : undefined;
    const meta = classifyStep(bucket.text, isLiveLast);
    return {
      key: `${bucket.firstAt}-${idx}`,
      kind: meta.kind,
      icon: meta.icon,
      title: meta.title,
      ...(withoutDots(bucket.text) !== bucket.text && withoutDots(bucket.text) === withoutDots(meta.title) ? { said: bucket.text } : {}),
      badge: meta.badge,
      durationMs,
      live: isLiveLast && meta.kind !== 'done' && meta.kind !== 'error',
    };
  });

  const firstAt = buckets[0].firstAt;
  const lastAt = buckets.at(-1)!.lastAt;
  const totalDurationMs = Number.isFinite(firstAt) && Number.isFinite(lastAt) && lastAt > firstAt
    ? lastAt - firstAt
    : 0;

  return {
    steps,
    totalDurationMs,
    rawCount: entries.length,
  };
}

const BOILERPLATE_WORK_RE = /^(?:(?:read|reading) your message|(?:wrote|writing)(?: the)? answer|waiting for the model|reading prompt|reading context|generating next step|working|queued(?:\s*·.*)?|starting|started|thinking|thought|finished|done|completed|no (?:new output|activity).*)$/i;

/** Returns only genuine tool, file, search, command, or subagent steps — never passive turn lifecycle heartbeats. */
export function meaningfulWorkSteps(steps: readonly WorkLogStep[] | undefined | null): WorkLogStep[] {
  if (!steps?.length) return [];
  return steps.filter((s) => {
    if (s.kind === 'start' || s.kind === 'done' || s.kind === 'think') return false;
    const title = withoutDots(s.title).trim();
    if (!title || BOILERPLATE_WORK_RE.test(title)) return false;
    return true;
  });
}

/**
 * True only when the work log contains real tool, file, search, or subagent work beyond boilerplate turn lifecycle lines.
 */
export function hasMeaningfulWorkSteps(steps: readonly WorkLogStep[] | undefined | null): boolean {
  return meaningfulWorkSteps(steps).length > 0;
}

/** Compact step duration formatter (`0.8s`, `23s`, `1m 12s`). */
export function formatStepDuration(ms: number | undefined): string {
  if (!ms || !Number.isFinite(ms) || ms < 250) return '';
  if (ms < 10_000) {
    const tenths = Math.round(ms / 100) / 10;
    return Number.isInteger(tenths) ? `${tenths}s` : `${tenths.toFixed(1)}s`;
  }
  const secs = Math.round(ms / 1000);
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return rem ? `${mins}m ${rem}s` : `${mins}m`;
}
