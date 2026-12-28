/**
 * Reasoning text parsing & stepwise milestone extraction:
 * filters out raw code/GLSL/HTML/symbol-heavy lines so long thinks show clear, human-readable progress.
 */

export interface ReasoningProgress {
  current: string | null;
  steps: string[];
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

/**
 * Extracts ordered, human-readable reasoning milestones from a model's thinking stream,
 * skipping fenced code blocks, raw GLSL/HTML/JS lines, and tiny mid-token fragments.
 */
export function extractReasoningSteps(text: string | undefined, maxSteps = 12): ReasoningProgress {
  const raw = String(text ?? '');
  if (!raw.trim()) return { current: null, steps: [], totalSteps: 0 };

  const rawLines = raw.split(/\r?\n/);
  const milestones: string[] = [];
  const proseFallback: string[] = [];
  let inFence = false;

  const pushUnique = (list: string[], value: string) => {
    const norm = value.toLowerCase().replace(/[^a-z0-9\p{L}]+/gu, ' ').trim();
    if (!norm || norm.length < 4) return;
    const prev = list.at(-1);
    if (prev) {
      const prevNorm = prev.toLowerCase().replace(/[^a-z0-9\p{L}]+/gu, ' ').trim();
      if (prevNorm === norm) return;
      // If the newer line extends the previous partial line in-place, replace rather than duplicate.
      if (norm.startsWith(prevNorm) || prevNorm.startsWith(norm)) {
        list[list.length - 1] = value;
        return;
      }
    }
    if (!list.some(item => item.toLowerCase() === value.toLowerCase())) {
      list.push(value);
    }
  };

  for (let i = 0; i < rawLines.length; i++) {
    const line = rawLines[i].trim();
    if (!line) continue;
    if (/^(?:```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;

    const isLastLine = i === rawLines.length - 1;
    const isHeading = /^#{1,6}\s+\S/.test(line);
    const boldMatch = !isHeading ? /^\s*(?:[-*•]\s+|\d+[.)]\s+)?\*\*([^*]{4,90})\*\*(?:\s*[:—–-]\s*(.*))?$/.exec(line) : null;
    const isBullet = /^\s*(?:[-*•]\s+|\d+[.)]\s+)\S/.test(line);

    if (isHeading) {
      const candidate = cleanLineText(line);
      if (candidate.length >= 4 && !isCodeLikeReasoningLine(candidate)) {
        pushUnique(milestones, conciseMilestone(candidate));
      }
      continue;
    }

    if (boldMatch) {
      const headingPart = cleanLineText(boldMatch[1]);
      if (headingPart.length >= 4 && !isCodeLikeReasoningLine(headingPart)) {
        pushUnique(milestones, conciseMilestone(headingPart));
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
    if (isBullet || MILESTONE_LEAD_RE.test(cleaned)) {
      pushUnique(milestones, formatted);
    } else if (cleaned.length >= 16) {
      pushUnique(proseFallback, formatted);
    }
  }

  const chosen = milestones.length > 0 ? milestones : proseFallback;
  const trimmed = chosen.length > maxSteps ? chosen.slice(-maxSteps) : chosen;
  return {
    current: trimmed.at(-1) ?? null,
    steps: trimmed,
    totalSteps: chosen.length,
  };
}

/** The newest human-readable line of the model's reasoning, trimmed for one compact row. */
export function lastReasoningLine(text: string | undefined, max = 110): string {
  const rawLines = String(text ?? '').split(/\r?\n/);
  let inFence = false;
  const cleanNonCode: string[] = [];
  const allCleaned: string[] = [];

  for (const raw of rawLines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    if (/^(?:```|~~~)/.test(trimmed)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const cleaned = trimmed
      .replace(/^[\s>*#\-•\d.]+/, '')
      .replace(/[*_`]/g, '')
      .replace(/([a-z])\.([A-Z])/g, '$1. $2')
      .trim();
    if (!cleaned) continue;
    allCleaned.push(cleaned);
    if (!isCodeLikeReasoningLine(trimmed) && !isCodeLikeReasoningLine(cleaned)) {
      cleanNonCode.push(cleaned);
    }
  }

  const line = cleanNonCode.at(-1) ?? (cleanNonCode.length === 0 && allCleaned.length > 0 && !isCodeLikeReasoningLine(allCleaned.at(-1)) ? allCleaned.at(-1)! : '');
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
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
