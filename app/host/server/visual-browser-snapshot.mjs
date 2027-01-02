/**
 * Accessibility + layout snapshotter and visual design auditor for Strata's Live Sidebar Browser.
 *
 * Inspired by `vercel-labs/agent-desktop` / `agent-browser`: assigns compact deterministic `@e1..@eN`
 * element refs with exact viewport bounding boxes `(x, y, width, height)` for both LLM tool calls and
 * smooth virtual cursor / highlight overlays in the sidebar, plus real DOM computed-style diagnostics
 * (WCAG contrast, horizontal overflow, text clipping, tap targets, typography hierarchy, and console errors).
 */

/** Browser-evaluated script that tags interactive & landmark elements with `data-strata-ref="e1"..` and returns snapshot data. */
export const SNAPSHOT_EXPRESSION = `(() => {
  const clean = (s, max = 140) => String(s ?? '').replace(/\\s+/g, ' ').trim().slice(0, max);
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 800;

  for (const old of document.querySelectorAll('[data-strata-ref]')) {
    old.removeAttribute('data-strata-ref');
  }

  const interactiveSelector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'summary',
    '[role="button"]',
    '[role="link"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[role="checkbox"]',
    '[role="switch"]',
    '[role="combobox"]',
    '[role="searchbox"]',
    '[contenteditable="true"]',
    '[onclick]',
  ].join(',');

  const landmarkSelector = '[role="dialog"], [role="alert"], [role="status"], dialog, h1, h2, h3, nav, header, main, section, article, form, footer, canvas, svg, img[alt]';

  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') < 0.03) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 4 && r.height >= 4 && r.bottom > -vh * 2 && r.top < vh * 6;
  };

  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'input') return el.getAttribute('type') || 'textbox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (/^h[1-6]$/.test(tag)) return 'heading';
    return tag;
  };

  const labelOf = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria) return clean(aria);
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const refText = labelledBy.split(/\\s+/).map(id => document.getElementById(id)?.innerText || '').join(' ');
      if (clean(refText)) return clean(refText);
    }
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      if (el.labels?.length) {
        const l = clean(Array.from(el.labels).map(x => x.innerText).join(' '));
        if (l) return l;
      }
      if (el.placeholder) return clean(el.placeholder);
      if (el.value && el.type !== 'password') return clean(el.value);
    }
    if (el instanceof HTMLImageElement && el.alt) return clean(el.alt);
    const title = el.getAttribute('title');
    const txt = clean(el.innerText || el.textContent || '');
    return txt || clean(title) || el.tagName.toLowerCase();
  };

  const seen = new Set();
  const elements = [];
  let seq = 0;

  const pushCandidate = (el, interactive) => {
    if (seen.has(el) || elements.length >= 75 || !isVisible(el)) return;
    seen.add(el);
    const r = el.getBoundingClientRect();
    const ref = 'e' + (++seq);
    el.setAttribute('data-strata-ref', ref);
    const item = {
      ref,
      tag: el.tagName.toLowerCase(),
      role: roleOf(el),
      name: labelOf(el),
      interactive,
      inViewport: r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw,
      rect: {
        x: Math.round(r.left),
        y: Math.round(r.top),
        width: Math.round(r.width),
        height: Math.round(r.height),
      },
    };
    if (el instanceof HTMLAnchorElement && el.href) item.href = el.href.slice(0, 240);
    if ((el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) && el.type !== 'password') {
      if (el.value) item.value = clean(el.value, 100);
      if ('placeholder' in el && el.placeholder) item.placeholder = clean(el.placeholder, 80);
    }
    if (el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true') item.disabled = true;
    for (const attr of ['checked', 'expanded', 'selected', 'pressed']) {
      const value = el.getAttribute('aria-' + attr);
      if (value === 'true' || value === 'false') item[attr] = value === 'true';
    }
    if (el instanceof HTMLInputElement && (el.type === 'checkbox' || el.type === 'radio')) item.checked = el.checked;
    elements.push(item);
  };

  for (const el of document.querySelectorAll(interactiveSelector)) pushCandidate(el, true);
  for (const el of document.querySelectorAll(landmarkSelector)) {
    if (elements.length >= 75) break;
    pushCandidate(el, false);
  }

  const rawText = clean(document.body?.innerText || '', 3600);
  return {
    title: clean(document.title, 180) || 'Untitled',
    url: String(location.href),
    viewport: {
      width: vw,
      height: vh,
      scrollX: Math.round(window.scrollX || 0),
      scrollY: Math.round(window.scrollY || 0),
      docWidth: Math.round(document.documentElement?.scrollWidth || vw),
      docHeight: Math.round(document.documentElement?.scrollHeight || vh),
    },
    elements,
    excerpt: rawText,
  };
})()`;

/** Look up the fresh viewport rect + label for a previously assigned `@eN` element (even after scrolling). */
export function resolveRefExpression(ref) {
  const cleanRef = String(ref ?? '').replace(/^@/, '').replace(/[^a-zA-Z0-9_-]/g, '');
  return `(() => {
    const el = document.querySelector('[data-strata-ref="${cleanRef}"]');
    if (!el) return null;
    el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
    const r = el.getBoundingClientRect();
    const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.tagName || '').replace(/\\s+/g, ' ').trim().slice(0, 64);
    return {
      ref: '${cleanRef}',
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute('type') || '').toLowerCase(),
      label,
      rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      center: { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) },
    };
  })()`;
}

/** The start of a script that changes a field: `el` with the focus, or an answer when the page drew it again or holds it locked. A page may unlock a field when it gets the focus.
 *  `again`: script for the field that may stand in for one that was drawn again. */
export const fieldStart = (ref, again = 'null') => `const el = document.querySelector('[data-strata-ref="${ref}"]') ?? ${again};
    if (!el) return { gone: true };
    if ('value' in el) el.focus();
    if (el.matches(':disabled') || el.readOnly) return { locked: true, value: el.value.slice(0, 100) };`;
/** Fields that take no typed letters, each with an example of what they take. Their value is set as a whole. */
export const VALUE_FIELDS = Object.freeze({ date: '2026-12-31', time: '08:30', 'datetime-local': '2026-12-31T08:30', month: '2026-12', week: '2026-W05', color: '#00ff00', range: '40', number: '12.5' });
/** Set such a field and tell the page. A value the field refuses is not left there: the browser would keep an empty field, black, or the nearest number. */
export function setValueExpression(ref, value) {
  return `(() => {
    ${fieldStart(ref)}
    const want = ${JSON.stringify(value)}, old = el.value, set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    set.call(el, want);
    const now = el.value, done = el.type === 'range' ? want !== '' && Number(now) === Number(want)
      : el.type === 'color' ? now !== '#000000' || /^(#000(000)?|black)$/i.test(want) : now !== '' || want === '';
    if (!done) {
      const [min, max] = el.type === 'range' ? [el.min || '0', el.max || '100'] : [el.min, el.max];
      const like = [${JSON.stringify(VALUE_FIELDS)}[el.type], old, min, max, '0'].find(v => { set.call(el, v); return v && el.value === v && el.validity.valid; });   // an example this very field takes
      set.call(el, old);
      return { done, value: old, like, limits: (min ? ', not under ' + min : '') + (max ? ', not over ' + max : '') + (el.step && el.step !== 'any' ? ', in steps of ' + el.step : '') };
    }
    for (const name of ['input', 'change']) el.dispatchEvent(new Event(name, { bubbles: true }));
    return { done, complaint: el.validationMessage };
  })()`;
}

/** Browser-evaluated visual design & layout QA audit expression (`browser_inspect_design`). */
export const DESIGN_AUDIT_EXPRESSION = `(() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const docW = Math.round(document.documentElement?.scrollWidth || vw);
  const docH = Math.round(document.documentElement?.scrollHeight || vh);
  const clean = (s, max = 90) => String(s ?? '').replace(/\\s+/g, ' ').trim().slice(0, max);

  const parseRgba = (str) => {
    const m = String(str || '').match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/i);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] !== undefined ? Number(m[4]) : 1];
  };
  const blend = (fg, bg) => {
    const a = fg[3];
    if (a >= 0.999) return [fg[0], fg[1], fg[2], 1];
    return [
      Math.round(fg[0] * a + bg[0] * (1 - a)),
      Math.round(fg[1] * a + bg[1] * (1 - a)),
      Math.round(fg[2] * a + bg[2] * (1 - a)),
      1,
    ];
  };
  const lum = ([r, g, b]) => {
    const f = c => { const s = c / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const ratio = (c1, c2) => {
    const l1 = lum(c1), l2 = lum(c2);
    return Math.round(((Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05)) * 100) / 100;
  };
  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    while (cur && cur instanceof Element) {
      const c = parseRgba(window.getComputedStyle(cur).backgroundColor);
      if (c && c[3] > 0.01) layers.push(c);
      if (c && c[3] >= 0.99) break;
      cur = cur.parentElement;
    }
    let bg = [255, 255, 255, 1];
    for (let i = layers.length - 1; i >= 0; i--) bg = blend(layers[i], bg);
    return bg;
  };

  const issues = [];
  const regions = [];

  if (docW > vw + 2) {
    const culprits = [];
    for (const el of document.querySelectorAll('body *')) {
      const r = el.getBoundingClientRect();
      if (r.right > vw + 4 && r.width > 10) {
        culprits.push({
          tag: el.tagName.toLowerCase(),
          ref: el.getAttribute('data-strata-ref') || null,
          label: clean(el.className || el.id || el.tagName),
          overflowPx: Math.round(r.right - vw),
          rect: { x: Math.max(0, Math.round(r.left)), y: Math.max(0, Math.round(r.top)), width: Math.min(vw, Math.round(r.width)), height: Math.round(r.height) },
        });
        if (culprits.length >= 4) break;
      }
    }
    issues.push({
      kind: 'horizontal-overflow',
      severity: 'high',
      summary: 'Page overflows horizontally (' + docW + 'px wide in ' + vw + 'px viewport).',
      culprits,
      rect: culprits[0]?.rect || { x: 0, y: 0, width: vw, height: Math.min(120, vh) },
    });
  }

  let contrastChecked = 0;
  for (const el of document.querySelectorAll('h1, h2, h3, h4, p, a, button, label, span, li, td, th')) {
    if (contrastChecked >= 120 || issues.filter(i => i.kind === 'low-contrast').length >= 5) break;
    const directText = Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => n.textContent).join('').trim();
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 6 || r.height < 6 || r.bottom <= 0 || r.top >= vh * 3) continue;
    const cs = window.getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity || '1') < 0.2) continue;
    const fgRaw = parseRgba(cs.color);
    if (!fgRaw) continue;
    const bg = effectiveBg(el);
    const fg = blend(fgRaw, bg);
    const cr = ratio(fg, bg);
    const fs = parseFloat(cs.fontSize || '16');
    const bold = Number(cs.fontWeight) >= 700 || cs.fontWeight === 'bold';
    const minCr = (fs >= 24 || (fs >= 18.5 && bold)) ? 3.0 : 4.5;
    contrastChecked++;
    if (cr < minCr) {
      issues.push({
        kind: 'low-contrast',
        severity: cr < 2.5 ? 'high' : 'medium',
        ref: el.getAttribute('data-strata-ref') || null,
        summary: 'Low text contrast ' + cr + ':1 (needs ' + minCr + ':1) on "' + clean(directText, 44) + '"',
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      });
    }
  }

  for (const el of document.querySelectorAll('button, a[href], input, select, [role="button"]')) {
    if (issues.filter(i => i.kind === 'tiny-target').length >= 3) break;
    const r = el.getBoundingClientRect();
    if (r.width >= 4 && r.height >= 4 && (r.width < 24 || r.height < 22) && r.bottom > 0 && r.top < vh * 2) {
      issues.push({
        kind: 'tiny-target',
        severity: 'low',
        ref: el.getAttribute('data-strata-ref') || null,
        summary: 'Small interactive target (' + Math.round(r.width) + 'x' + Math.round(r.height) + 'px) on "' + clean(el.innerText || el.getAttribute('aria-label') || el.tagName, 36) + '"',
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      });
    }
  }

  for (const img of document.querySelectorAll('img')) {
    if (img.complete && img.naturalWidth === 0) {
      const r = img.getBoundingClientRect();
      issues.push({
        kind: 'broken-image',
        severity: 'high',
        summary: 'Broken image: ' + clean(img.alt || img.src, 60),
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.max(24, Math.round(r.width)), height: Math.max(24, Math.round(r.height)) },
      });
    }
  }

  for (const [label, sel] of [
    ['Navigation', 'header, nav'],
    ['Hero heading', 'h1, main h2'],
    ['Primary action', 'button, a[href], [role="button"]'],
    ['Main layout', 'main, section, article, canvas'],
  ]) {
    const el = document.querySelector(sel);
    if (!el) continue;
    const r = el.getBoundingClientRect();
    if (r.width >= 12 && r.height >= 12 && r.bottom > 0 && r.top < vh) {
      regions.push({
        label,
        ref: el.getAttribute('data-strata-ref') || null,
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(Math.min(r.width, vw - Math.max(0, r.left))), height: Math.round(Math.min(r.height, vh - Math.max(0, r.top))) },
      });
    }
  }

  const bodyStyle = document.body ? window.getComputedStyle(document.body) : null;
  const h1 = document.querySelector('h1');
  const h1Style = h1 ? window.getComputedStyle(h1) : null;

  return {
    viewport: { width: vw, height: vh, docWidth: docW, docHeight: docH },
    palette: {
      bodyBg: bodyStyle?.backgroundColor || '',
      bodyColor: bodyStyle?.color || '',
      fontFamily: clean(bodyStyle?.fontFamily || '', 80),
      h1Size: h1Style?.fontSize || null,
    },
    issueCount: issues.length,
    issues,
    regions,
  };
})()`;

/** Format snapshot data into compact `@eN` text lines for LLM consumption. */
export function formatSnapshotForModel(snap, consoleErrors = []) {
  if (!snap) return 'No page is open.';
  const lines = [
    `Page: ${snap.title}`,
    `URL: ${snap.url}`,
    `Viewport: ${snap.viewport.width}x${snap.viewport.height} (scroll ${snap.viewport.scrollY}/${snap.viewport.docHeight}px)`,
  ];
  if (consoleErrors.length) {
    lines.push(`Console errors (${consoleErrors.length}): ${consoleErrors.slice(-4).join(' | ')}`);
  }
  if (Array.isArray(snap.elements) && snap.elements.length) {
    lines.push('', 'Interactive & key elements (use ref like "e1" in click/hover/type/scroll):');
    for (const el of snap.elements) {
      const attrs = [
        el.role,
        el.name ? `"${el.name}"` : '',
        el.value !== undefined ? `value="${el.value}"` : '',
        el.placeholder && !el.value ? `placeholder="${el.placeholder}"` : '',
        el.href ? `-> ${el.href}` : '',
        el.disabled ? '[disabled]' : '',
        el.checked === true ? '[checked]' : el.checked === false ? '[unchecked]' : '',
        el.expanded === true ? '[expanded]' : el.expanded === false ? '[collapsed]' : '',
        el.selected === true ? '[selected]' : el.selected === false ? '[unselected]' : '',
        el.pressed === true ? '[pressed]' : el.pressed === false ? '[unpressed]' : '',
        `(${el.rect.x},${el.rect.y} ${el.rect.width}x${el.rect.height})`,
        !el.inViewport ? '[offscreen]' : '',
      ].filter(Boolean).join(' ');
      lines.push(`  @${el.ref} ${attrs}`);
    }
  }
  if (snap.excerpt) {
    lines.push('', 'Visible text excerpt:', snap.excerpt.slice(0, 2400));
  }
  return lines.join('\n');
}

/**
 * A model can keep using unchanged refs only while the same document, viewport and
 * element map survive. Navigation, renumbering and explicit snapshot requests
 * always return a full observation. No DOM state is shared between sessions.
 */
export function actionObservation(session, snap, incremental = false) {
  const prior = session.observation;
  const full = () => {
    session.observation = snap ? { snap, age: 0 } : null;
    return formatSnapshotForModel(snap, session.consoleErrors);
  };
  if (!incremental || !snap || !prior || prior.age >= 4) return full();
  const old = prior.snap;
  if (snap.url !== old.url || snap.title !== old.title || snap.viewport.width !== old.viewport.width
    || snap.viewport.height !== old.viewport.height || !Array.isArray(snap.elements) || !Array.isArray(old.elements)) return full();
  // Snapshot refs are positional. Never report a replacement as a simple state change.
  const changed = [];
  for (const [i, el] of snap.elements.entries()) {
    const before = old.elements[i];
    if (el.ref !== 'e' + (i + 1)) return full();
    if (before && ['ref', 'role', 'tag', 'name', 'href'].some(key => before[key] !== el[key])) return full();
    if (!before || JSON.stringify(before) !== JSON.stringify(el)) changed.push(el);
  }
  if (changed.length > 12) return full();
  const removed = old.elements.slice(snap.elements.length).map(el => '@' + el.ref);
  const delta = {
    ...snap,
    elements: changed,
    excerpt: snap.excerpt === old.excerpt ? '' : snap.excerpt,
  };
  const lines = [
    'Page changes only. Use browser_snapshot for all current refs and text.',
    ...(removed.length ? ['Removed refs: ' + removed.join(', ')] : []),
    ...(snap.excerpt !== old.excerpt && !snap.excerpt ? ['Visible text cleared.'] : []),
    formatSnapshotForModel(delta, session.consoleErrors),
  ];
  const text = lines.join('\n');
  // On small pages or large changes a full response is simpler.
  const complete = formatSnapshotForModel(snap, session.consoleErrors);
  if (text.length + 128 >= complete.length) {
    session.observation = { snap, age: 0 };
    return complete;
  }
  session.observation = { snap, age: prior.age + 1 };
  return text;
}

/** Format `DESIGN_AUDIT_EXPRESSION` output into actionable design feedback for the model. */
export function formatDesignAuditForModel(audit, consoleErrors = []) {
  if (!audit) return 'Could not audit page design.';
  const lines = [
    `Design & Layout Audit (${audit.viewport.width}x${audit.viewport.height}, document ${audit.viewport.docWidth}x${audit.viewport.docHeight}px)`,
    `Typography & Surface: font=${audit.palette.fontFamily || 'default'}, bg=${audit.palette.bodyBg}, text=${audit.palette.bodyColor}${audit.palette.h1Size ? `, h1=${audit.palette.h1Size}` : ''}`,
  ];
  if (consoleErrors.length) {
    lines.push(`Runtime/Console errors (${consoleErrors.length}):`);
    for (const err of consoleErrors.slice(-5)) lines.push(`  - ${err}`);
  }
  if (!audit.issues.length && !consoleErrors.length) {
    lines.push('Automated checks: 0 contrast, overflow, clipping, or broken-image issues detected.');
  } else if (audit.issues.length) {
    lines.push(`Detected ${audit.issues.length} layout/design issue(s):`);
    for (const issue of audit.issues) {
      lines.push(`  - [${issue.severity.toUpperCase()}] ${issue.ref ? `@${issue.ref} ` : ''}${issue.summary}`);
    }
  }
  return lines.join('\n');
}

function escHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** Render a clean, responsive HTML page for `browser_search` results so the user sees the search & clicks live in the sidebar. */
export function renderSearchResultsHtml(query, sources = []) {
  const cards = sources.length
    ? sources.map((s, idx) => {
        let host = '';
        try { host = new URL(s.url).hostname.replace(/^www\./, ''); } catch { host = s.url; }
        return `<article class="result">
          <div class="meta"><span class="rank">${idx + 1}</span><span class="host">${escHtml(host)}</span></div>
          <h2><a href="${escHtml(s.url)}">${escHtml(s.title || s.url)}</a></h2>
          ${s.snippet ? `<p>${escHtml(s.snippet)}</p>` : ''}
        </article>`;
      }).join('\n')
    : `<div class="empty">No search results matched "${escHtml(query)}". Try refining your search terms.</div>`;

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escHtml(query)} — Web Search</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 36px 56px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    background: #f8fafc; color: #0f172a; line-height: 1.55;
  }
  header {
    max-width: 780px; margin: 0 auto 22px; padding-bottom: 16px;
    border-bottom: 1px solid #e2e8f0;
    display: flex; align-items: center; gap: 12px;
  }
  .pill {
    flex: 1; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 999px;
    padding: 9px 18px; font-size: 14px; font-weight: 500; color: #0f172a;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .count { font-size: 12px; color: #64748b; font-weight: 500; }
  main { max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .result {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 15px 18px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }
  .meta { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #475569; margin-bottom: 4px; }
  .rank {
    display: inline-flex; align-items: center; justify-content: center;
    width: 18px; height: 18px; border-radius: 999px; background: #f1f5f9; color: #334155; font-weight: 600; font-size: 11px;
  }
  h2 { margin: 0 0 6px; font-size: 16px; line-height: 1.35; }
  h2 a { color: #0284c7; text-decoration: none; }
  h2 a:hover { text-decoration: underline; }
  p { margin: 0; font-size: 13.5px; color: #334155; }
  .empty { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px; color: #475569; }
</style>
</head>
<body>
  <header>
    <div class="pill">${escHtml(query)}</div>
    <span class="count">${sources.length} results</span>
  </header>
  <main>${cards}</main>
</body>
</html>`;
}
