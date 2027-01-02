/**
 * Pure, DOM-free helpers for lazy-loaded streaming-safe Mermaid diagrams (#12477 / G-25).
 * Kept DOM-free so they can be thoroughly unit-tested in Node alongside the host suite.
 */

export type MermaidTheme = 'dark' | 'default';

/** Recognizes fenced Mermaid diagram blocks (`mermaid`, `MERMAID`, `mmd`). */
export function isMermaidLanguage(language: string | null | undefined): boolean {
  const token = String(language ?? '').trim().split(/\s+/)[0]?.toLowerCase() ?? '';
  return token === 'mermaid' || token === 'mmd';
}

/**
 * Candidate Mermaid sources to attempt rendering.
 * - When `incomplete` is false (closed fence): strict — ONLY tries the exact full source so syntax errors are never hidden.
 * - When `incomplete` is true (actively streaming): tries full source first, then trims up to `maxTrim` trailing lines so
 *   half-typed edges or labels do not stall or blank out live diagram previews.
 */
export function streamingMermaidCandidates(source: string, incomplete: boolean, maxTrim = 8): string[] {
  const normalized = String(source ?? '').replace(/\r\n|\r/g, '\n').trim();
  if (!normalized) return [];
  if (!incomplete) return [normalized];
  const lines = normalized.split('\n');
  const out: string[] = [normalized];
  const seen = new Set<string>([normalized]);
  const limit = Math.min(maxTrim, Math.max(0, lines.length - 1));
  for (let cut = 1; cut <= limit; cut++) {
    const candidate = lines.slice(0, lines.length - cut).join('\n').trim();
    if (!candidate || seen.has(candidate)) continue;
    // Need at least a diagram header line plus one body line to form a useful preview.
    if (candidate.split('\n').length < 2 && cut > 1) break;
    seen.add(candidate);
    out.push(candidate);
  }
  return out;
}

/** Maps Strata's document theme attribute + OS media preference to a Mermaid built-in theme. */
export function mermaidThemeFor(themeAttr: string | null | undefined, prefersDark: boolean): MermaidTheme {
  const t = String(themeAttr ?? '').trim().toLowerCase();
  if (t === 'dark') return 'dark';
  if (t === 'light') return 'default';
  return prefersDark ? 'dark' : 'default';
}

/**
 * Defense-in-depth SVG sanitizer on top of Mermaid's `securityLevel: 'strict'`.
 * Strips active/external elements (`<script>`, `<iframe>`, `<object>`, `<embed>`, `<img>`, `<image>`),
 * inline event handlers (`on*=`), and dangerous URI schemes (`javascript:`, `vbscript:`, `data:text/html`).
 */
export function sanitizeMermaidSvg(raw: string): string {
  let svg = String(raw ?? '').trim();
  if (!svg || !/<svg\b/i.test(svg)) return '';
  // Drop active / external-loading container tags and their contents.
  svg = svg
    .replace(/<script\b[\s\S]*?<\/script>/gi, '')
    .replace(/<script\b[^>]*\/?>/gi, '')
    .replace(/<iframe\b[\s\S]*?<\/iframe>/gi, '')
    .replace(/<iframe\b[^>]*\/?>/gi, '')
    .replace(/<object\b[\s\S]*?<\/object>/gi, '')
    .replace(/<embed\b[^>]*\/?>/gi, '')
    .replace(/<img\b[^>]*\/?>/gi, '')
    .replace(/<image\b[\s\S]*?<\/image>/gi, '')
    .replace(/<image\b[^>]*\/?>/gi, '');
  // Strip inline event handler attributes (quoted or unquoted).
  svg = svg
    .replace(/\s+on[a-z]+\s*=\s*"[^"]*"/gi, '')
    .replace(/\s+on[a-z]+\s*=\s*'[^']*'/gi, '')
    .replace(/\s+on[a-z]+\s*=\s*[^\s>]+/gi, '');
  // Neutralize dangerous href / xlink:href / src URI schemes.
  svg = svg.replace(
    /\b((?:xlink:)?href|src)\s*=\s*(["'])\s*(?:javascript|vbscript|data\s*:\s*text\/html)[\s\S]*?\2/gi,
    '$1=$2#$2',
  );
  return svg;
}

/** Ensures an exported SVG string carries standalone XML/SVG namespaces so it opens cleanly in external viewers. */
export function ensureSvgStandalone(svg: string): string {
  const clean = sanitizeMermaidSvg(svg);
  if (!clean) return '';
  let out = clean;
  if (!/\bxmlns\s*=/i.test(out)) {
    out = out.replace(/<svg\b/i, '<svg xmlns="http://www.w3.org/2000/svg"');
  }
  if (/xlink:/i.test(out) && !/\bxmlns:xlink\s*=/i.test(out)) {
    out = out.replace(/<svg\b/i, '<svg xmlns:xlink="http://www.w3.org/1999/xlink"');
  }
  return out.startsWith('<?xml') ? out : `<?xml version="1.0" encoding="UTF-8"?>\n${out}`;
}
