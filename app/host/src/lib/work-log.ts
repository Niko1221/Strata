import type { IconName } from '../components/ui';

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
  badge?: string;
  durationMs?: number;
  live?: boolean;
  /** When this step began (ms epoch), for the time-of-day reading. */
  at?: number;
  /** Above 1 when consecutive steps of the same kind were grouped into this row. */
  count?: number;
  /** True when durationMs is notably long, so slow steps stand out. */
  slow?: boolean;
}

/** A step whose duration reaches this is marked slow, so the reader sees which steps take longer. */
export const SLOW_STEP_MS = 10_000;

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

const PLURAL_UNIT_RE = /^(1)\s+(tokens|bytes|lines)\b/i;

/**
 * Clean a counter badge for reading: trim it, collapse repeated whitespace to one
 * space, and singularise "1 tokens / bytes / lines". A clean badge such as
 * "560 tokens" is left exactly as it is.
 */
export function formatCounterBadge(raw: string): string {
  const cleaned = raw.trim().replace(/\s+/g, ' ');
  return cleaned.replace(PLURAL_UNIT_RE, (_m, one, unit) => `${one} ${unit.slice(0, -1)}`);
}

function normalizeCounterBadge(raw: string): string {
  return formatCounterBadge(raw);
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

  const cleanStem = working.replace(/(?:\.{2,}|…)+\s*$/, '').trim();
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
      badge: meta.badge,
      durationMs,
      live: isLiveLast && meta.kind !== 'done' && meta.kind !== 'error',
      at: bucket.firstAt,
      slow: durationMs !== undefined && durationMs >= SLOW_STEP_MS,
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

/**
 * Merge runs of two or more consecutive steps of the same kind into one row, so a
 * long sequence of reads or writes reads as a single line carrying a count instead
 * of noise. The merged row keeps the first step's title, icon and time and records
 * the run length in `count`. Live steps are never folded, so a running tool stays
 * visible on its own.
 */
export function groupConsecutiveSteps(steps: readonly WorkLogStep[] | undefined | null): WorkLogStep[] {
  if (!steps?.length) return [];
  const out: WorkLogStep[] = [];
  for (const step of steps) {
    const prev = out.at(-1);
    if (prev && prev.kind === step.kind && !prev.live && !step.live) {
      prev.count = (prev.count ?? 1) + 1;
      if (step.at !== undefined && prev.at === undefined) prev.at = step.at;
    } else {
      out.push({ ...step });
    }
  }
  return out;
}

/**
 * True only when the work log contains real tool, file, search, or subagent work beyond boilerplate turn lifecycle lines.
 */
export function hasMeaningfulWorkSteps(steps: readonly WorkLogStep[] | undefined | null): boolean {
  if (!steps?.length) return false;
  return steps.some((s) => {
    if (s.kind === 'start' || s.kind === 'done' || s.kind === 'think') return false;
    if (s.kind === 'read' && /^(?:read|reading) your message$/i.test(s.title.trim())) return false;
    if (s.kind === 'write' && /^(?:wrote|writing)(?: the)? answer/i.test(s.title.trim())) return false;
    return true;
  });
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
