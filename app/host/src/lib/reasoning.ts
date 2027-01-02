/**
 * Reasoning text parsing & stepwise milestone extraction:
 * filters out raw code/GLSL/HTML/symbol-heavy lines so long thinks show clear, human-readable progress.
 */

export interface ReasoningProgress {
  /** Live current thought shown in the top `Thinking · ...` bar. */
  current: string | null;
  /** Clean human-readable steps extracted from the reasoning stream. */
  steps: string[];
  /** Genuine major structural milestones only (headings, bold section titles, explicit phases). */
  majorSteps: string[];
  /** Up to 3 distinct major milestones to preview below the top bar (never duplicating `current`). */
  previewSteps: string[];
  /** True when the last item in `previewSteps` represents the currently active major phase. */
  previewHasActive: boolean;
  totalSteps: number;
}

const CODE_PREFIX_RE = /^\s*(?:const|let|var|function|class|return|import|export|float|double|int|uint|bool|void|uniform|varying|attribute|struct|layout|precision|in|out|def|elif|async|await|try|catch|finally|for|while|switch|case|break|continue|if|else|typedef|template|namespace|#include|#define|#ifdef|#endif|SELECT|INSERT|UPDATE|DELETE|CREATE|FROM|WHERE)\b/;
const HTML_TAG_RE = /^\s*<\/?[a-z][\w:-]*(?:\s|>|\/|$)|<\/[a-z][\w:-]*>\s*$/i;
const CODE_OPS_RE = /(?:[+\-*/%&|^!]=|===|!==|=>|::|->|&&|\|\||<<|>>)/;
const CODE_CALL_RE = /\b(?:vec[234]|mat[234]|ivec[234]|sampler2D|smoothstep|clamp|mix|normalize|reflect|refract|fract|floor|ceil|pow|dot|cross|length|distance|sin|cos|tan|atan|exp|log|sqrt|abs|min|max|fbm|texture2D|gl_FragColor|gl_Position|Math|document|window|console|ctx|gl|THREE|requestAnimationFrame)\s*(?:\(|\.)/;
const CODE_ENDING_RE = /[;{}]\s*$|\)\s*\{?\s*$|,\s*\]\s*$/;
const CSS_DECL_RE = /^\s*(?:--)?[a-z][a-z0-9-]{1,28}\s*:\s*(?:[#\d.-]+(?:px|em|rem|vh|vw|%|s|ms|deg|fr)?|rgba?\(|hsla?\(|var\(|calc\(|color-mix\(|none|auto|flex|grid|block|inline|inline-flex|relative|absolute|fixed|hidden|pointer|solid|transparent)\b/i;
const CODE_SYMBOLS_RE = /[{}[\]()=+*\/<>|&;:\\~^`$@#]/g;
const PROSE_WORD_RE = /\p{L}{2,}/gu;
const CJK_RE = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/;

const MILESTONE_LEAD_RE = /^(?:(?:first|next|now|then|finally|lastly|second|third|step\s*\d+|phase\s*\d+|part\s*\d+)\b|let(?:'s| me| us)\b|i(?:'ll| will| need to| should| can| am going to)\b|(?:design|build|creat|implement|add|set\s*up|configur|plan|structur|writ|check|verif|test|refin|polish|optimi[sz]|handl|render|comput|calculat|integrat|connect|fix|debug|review|organiz)(?:e|es|ed|ing)\b)/i;
const EXPLICIT_PHASE_RE = /^(?:step|phase|part|stage)\s*\d+\s*[:.—–-]\s*\S/i;
const FILE_OR_CDN_FRAG_RE = /\b(?:cdn|npm|esm\.sh|unpkg|jsdelivr)\b|\.[a-z0-9]{2,4}\b/i;

function normalizeStepKey(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9\p{L}]+/gu, ' ').trim();
}

function sameMilestone(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return false;
  const na = normalizeStepKey(a);
  const nb = normalizeStepKey(b);
  if (!na || !nb) return false;
  return na === nb || na.startsWith(nb) || nb.startsWith(na);
}

/** Returns true when a raw reasoning line looks like code, GLSL/shader math, HTML/CSS, or noisy symbol soup. */
export function isCodeLikeReasoningLine(raw: string | undefined | null): boolean {
  const line = String(raw ?? '').trim();
  if (!line) return true;
  if (line.startsWith('```') || line.startsWith('~~~')) return true;
  if (HTML_TAG_RE.test(line)) return true;
  if (CODE_PREFIX_RE.test(line)) return true;
  if (CODE_OPS_RE.test(line)) return true;
  if (CODE_CALL_RE.test(line)) return true;
  if (CSS_DECL_RE.test(line)) return true;
  if (CODE_ENDING_RE.test(line) && /[=()[\]{}]/.test(line)) return true;
  // Strip harmless Markdown prose emphasis (**bold**, *italic*) and single-token inline code (`word`) before symbol checks.
  const proseCandidate = line
    .replace(/\*\*([^*\n]+)\*\*/g, '$1')
    .replace(/(^|\s)\*([^*\s][^*\n]*?)\*(?=\s|[.,!?;:]|$)/g, '$1$2')
    .replace(/`([a-zA-Z0-9_.\-/\s]{1,40})`/g, '$1');
  // Assignment like `x = 1.0` or `col = ...`
  if (/^[a-z_$][\w$.[\]]*\s*=\s*[^=]/i.test(proseCandidate)) return true;
  // Function signature or invocation fragment like `foo(a, b` or `bar.baz(`
  if (/\b[a-z_$][\w$]*\s*\([^)]*(?:,|\d\.|\)|$)/i.test(proseCandidate) && !/\b(?:e\.g\.|i\.e\.)/i.test(proseCandidate)) {
    const parenCount = (proseCandidate.match(/[()]/g) ?? []).length;
    if (parenCount >= 2 || /\(\s*[\d.'"]/.test(proseCandidate) || /\.[a-z_$][\w$]*\s*\(/i.test(proseCandidate)) return true;
  }

  const codeSymbols = (proseCandidate.match(CODE_SYMBOLS_RE) ?? []).length;
  if (codeSymbols >= 3) return true;
  if (proseCandidate.length > 0 && codeSymbols / proseCandidate.length > 0.12) return true;

  // Must carry real readable words (unless CJK/non-spaced script without code symbols).
  if (CJK_RE.test(proseCandidate)) return codeSymbols >= 2;
  const words = proseCandidate.match(PROSE_WORD_RE) ?? [];
  if (words.length < 2) {
    // Allow a single clean non-code alphabetic word only if it contains no code-like punctuation/digits.
    return /[\d_./\\()[\]{}=+*<>:;]/.test(proseCandidate);
  }
  return false;
}

function cleanLineText(raw: string): string {
  return raw
    .replace(/^[\s>*#\-•\u2022]+/, '')
    .replace(/^\d+[.)]\s+/, '')
    .replace(/[*_`]/g, '')
    .replace(/([a-z])\.([A-Z])/g, '$1. $2')
    .replace(/\s+/g, ' ')
    .trim();
}

function conciseMilestone(text: string, max = 82): string {
  let clean = text.replace(/:\s*$/, '').trim();
  // Prefer the first clear clause/sentence when a paragraph is long.
  if (clean.length > max) {
    const sentenceEnd = clean.search(/[.!?](?:\s|$)/);
    if (sentenceEnd >= 16 && sentenceEnd <= max) {
      clean = clean.slice(0, sentenceEnd).trim();
    }
  }
  if (clean.length > max) {
    const cut = clean.slice(0, max - 1);
    const lastSpace = cut.lastIndexOf(' ');
    clean = (lastSpace >= Math.floor(max * 0.55) ? cut.slice(0, lastSpace) : cut).trim() + '…';
  }
  return clean;
}

export const EMPTY_REASONING_PROGRESS: ReasoningProgress = {
  current: null,
  steps: [],
  majorSteps: [],
  previewSteps: [],
  previewHasActive: false,
  totalSteps: 0,
};

function createUniqueStepAppender(list: string[]) {
  const counts = new Map<string, number>();
  let lastNorm: string | null = null;

  return (value: string) => {
    const norm = normalizeStepKey(value);
    if (!norm || norm.length < 4) return;
    if (lastNorm !== null) {
      if (lastNorm === norm) return;
      // If the newer line extends the previous partial line in-place, replace rather than duplicate.
      if (norm.startsWith(lastNorm) || lastNorm.startsWith(norm)) {
        const prevCount = counts.get(lastNorm) ?? 0;
        if (prevCount <= 1) counts.delete(lastNorm);
        else counts.set(lastNorm, prevCount - 1);
        list[list.length - 1] = value;
        counts.set(norm, (counts.get(norm) ?? 0) + 1);
        lastNorm = norm;
        return;
      }
    }
    if (!counts.has(norm)) {
      list.push(value);
      counts.set(norm, 1);
      lastNorm = norm;
    }
  };
}

/**
 * Extracts live thought headline + calm, genuine major structural milestones from a model's thinking stream.
 * - `current`: newest clean human-readable thought (safe to update live in the top bar).
 * - `majorSteps`: genuine structural phases only (markdown headings, bold section titles, explicit
 *   `Step N:` / `Phase N:` headers, or substantial top-level numbered plan phases).
 * - `previewSteps`: at most 3 distinct major milestones that never duplicate `current`.
 */
export function extractReasoningSteps(text: string | undefined, maxSteps = 12): ReasoningProgress {
  const raw = String(text ?? '');
  if (!raw.trim()) {
    return { current: null, steps: [], majorSteps: [], previewSteps: [], previewHasActive: false, totalSteps: 0 };
  }

  const rawLines = raw.split(/\r?\n/);
  const majorSteps: string[] = [];
  const liveSteps: string[] = [];
  const pushMajor = createUniqueStepAppender(majorSteps);
  const pushLive = createUniqueStepAppender(liveSteps);
  let inFence = false;

  for (let i = 0; i < rawLines.length; i++) {
    const rawLine = rawLines[i];
    const line = rawLine.trim();
    if (!line) continue;
    if (/^(?:```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;

    const isLastLine = i === rawLines.length - 1;
    const isHeading = /^#{1,6}\s+\S/.test(line);
    const isIndented = /^\s{2,}/.test(rawLine);
    const isTopLevelNumbered = !isIndented && /^\s?\d+[.)]\s+\S/.test(rawLine);
    const isUnnumberedBullet = /^\s*[-*•]\s+\S/.test(rawLine);
    const boldMatch = !isHeading ? /^\s*(?:[-*•]\s+|\d+[.)]\s+)?\*\*([^*]{4,90})\*\*(?:\s*[:—–-]\s*(.*))?$/.exec(line) : null;

    if (isHeading) {
      const candidate = cleanLineText(line);
      const wordCount = (candidate.match(PROSE_WORD_RE) ?? []).length;
      const isCjk = CJK_RE.test(candidate);
      if (candidate.length >= 4 && !isCodeLikeReasoningLine(candidate)) {
        // Avoid flashing a 1-2 word incomplete heading mid-stream on the last line.
        if (!(isLastLine && !isCjk && wordCount < 2 && candidate.length < 10)) {
          const formatted = conciseMilestone(candidate);
          pushMajor(formatted);
          pushLive(formatted);
        }
      }
      continue;
    }

    if (boldMatch) {
      const headingPart = cleanLineText(boldMatch[1]);
      const trailing = (boldMatch[2] ?? '').trim();
      const wordCount = (headingPart.match(PROSE_WORD_RE) ?? []).length;
      const isCjk = CJK_RE.test(headingPart);
      if (headingPart.length >= 4 && !isCodeLikeReasoningLine(headingPart)) {
        const formatted = conciseMilestone(headingPart);
        pushLive(formatted);
        // Treat bold titles as major milestones unless it's a tiny single-word bulleted key-value (e.g. "- **CDN**: ...").
        const tinyBulletKey = isUnnumberedBullet && !!trailing && !isCjk && wordCount < 2 && headingPart.length < 12;
        if (!tinyBulletKey && (isCjk || wordCount >= 2 || (!trailing && headingPart.length >= 6))) {
          pushMajor(formatted);
        }
        continue;
      }
    }

    if (isCodeLikeReasoningLine(line)) continue;

    const cleaned = cleanLineText(line);
    if (!cleaned || isCodeLikeReasoningLine(cleaned)) continue;

    // Avoid flashing half-typed 1-2 word fragments on the very last streaming line.
    const wordCount = (cleaned.match(PROSE_WORD_RE) ?? []).length;
    const isCjk = CJK_RE.test(cleaned);
    if (isLastLine && !isCjk && wordCount < 3 && cleaned.length < 18) continue;
    if (!isCjk && wordCount < 2) continue;

    const formatted = conciseMilestone(cleaned);

    // Explicit phase-change headers ("Step 1: ...", "Phase 2 — ...") are always major milestones.
    if (EXPLICIT_PHASE_RE.test(cleaned) && (isCjk || wordCount >= 3)) {
      pushMajor(formatted);
      pushLive(formatted);
      continue;
    }

    // Top-level numbered plan phases ("1. Build the island geometry and coastal cliffs") qualify as major
    // milestones when substantial; short technical fragments like "1. OrbitControls from CDN." stay out.
    if (isTopLevelNumbered) {
      const colonIdx = cleaned.indexOf(':');
      const labelTitle = colonIdx >= 8 && colonIdx <= 56 ? cleaned.slice(0, colonIdx).trim() : null;
      const labelWords = labelTitle ? (labelTitle.match(PROSE_WORD_RE) ?? []).length : 0;
      const looksLikePhase =
        (!!labelTitle && (CJK_RE.test(labelTitle) || labelWords >= 2) && !FILE_OR_CDN_FRAG_RE.test(labelTitle)) ||
        ((isCjk ? cleaned.length >= 6 : wordCount >= 4 && cleaned.length >= 24) && !FILE_OR_CDN_FRAG_RE.test(cleaned));
      if (looksLikePhase) {
        const majorLabel = conciseMilestone(labelTitle ?? cleaned);
        pushMajor(majorLabel);
        pushLive(majorLabel);
        continue;
      }
    }

    if (isUnnumberedBullet || isTopLevelNumbered || MILESTONE_LEAD_RE.test(cleaned) || cleaned.length >= 16) {
      pushLive(formatted);
    }
  }

  const current = liveSteps.at(-1) ?? majorSteps.at(-1) ?? null;
  const trimmedMajor = majorSteps.length > maxSteps ? majorSteps.slice(-maxSteps) : majorSteps;
  const trimmedSteps = trimmedMajor.length > 0
    ? trimmedMajor
    : (liveSteps.length > maxSteps ? liveSteps.slice(-maxSteps) : liveSteps);

  // Preview below the top header shows ONLY distinct major milestones (at most 3) and NEVER repeats `current`.
  const distinctMajor = trimmedMajor.filter(step => !sameMilestone(step, current));
  const previewSteps = distinctMajor.slice(-3);
  const lastMajor = trimmedMajor.at(-1) ?? null;
  const previewHasActive = previewSteps.length > 0 && !!lastMajor && sameMilestone(previewSteps.at(-1), lastMajor);

  return {
    current,
    steps: trimmedSteps,
    majorSteps: trimmedMajor,
    previewSteps,
    previewHasActive,
    totalSteps: trimmedMajor.length > 0 ? majorSteps.length : liveSteps.length,
  };
}

const cleanLastReasoningLine = (trimmed: string): string => trimmed
  .replace(/^[\s>*#\-•\d.]+/, '')
  .replace(/[*_`]/g, '')
  .replace(/([a-z])\.([A-Z])/g, '$1. $2')
  .trim();

/** The newest human-readable line of the model's reasoning, trimmed for one compact row. */
export function lastReasoningLine(text: string | undefined, max = 110): string {
  const src = String(text ?? '');
  if (!src) return '';
  // Fast reverse scan when there are no code fences: avoids O(length) split/regex work on every streaming flush (#11893).
  if (!src.includes('```') && !src.includes('~~~')) {
    let end = src.length;
    while (end > 0) {
      const nl = src.lastIndexOf('\n', end - 1);
      let candidate = src.slice(nl + 1, end);
      if (candidate.endsWith('\r')) candidate = candidate.slice(0, -1);
      const trimmed = candidate.trim();
      if (trimmed) {
        const cleaned = cleanLastReasoningLine(trimmed);
        if (cleaned && !isCodeLikeReasoningLine(trimmed) && !isCodeLikeReasoningLine(cleaned)) {
          return cleaned.length > max ? `${cleaned.slice(0, max - 1)}…` : cleaned;
        }
      }
      if (nl < 0) break;
      end = nl;
    }
    return '';
  }
  const rawLines = src.split(/\r?\n/);
  let inFence = false;
  let lastClean = '';
  for (const raw of rawLines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    if (/^(?:```|~~~)/.test(trimmed)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const cleaned = cleanLastReasoningLine(trimmed);
    if (!cleaned) continue;
    if (!isCodeLikeReasoningLine(trimmed) && !isCodeLikeReasoningLine(cleaned)) {
      lastClean = cleaned;
    }
  }
  return lastClean.length > max ? `${lastClean.slice(0, max - 1)}…` : lastClean;
}

/** "38s", "1m 04s": how long the model reasoned. null when it is too short to be worth saying. */
export function thoughtDuration(ms: number | undefined): string | null {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 1000) return null;
  const total = Math.round(ms / 1000);
  return total < 60 ? `${total}s` : `${Math.floor(total / 60)}m ${String(total % 60).padStart(2, '0')}s`;
}

/** Is a scrolling box at its bottom (within a few pixels)? Reasoning sticks to the bottom only while the person has not scrolled up. */
export function atBottom(el: { scrollHeight: number; scrollTop: number; clientHeight: number }, slack = 24): boolean {
  return el.scrollHeight - el.scrollTop - el.clientHeight <= slack;
}
