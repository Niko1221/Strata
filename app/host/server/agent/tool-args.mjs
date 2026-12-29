/** Tool arguments as the model wrote them. A text that is not one whole JSON object stays text, so it is refused, never completed by guesswork. */
const isObject = v => !!v && typeof v === 'object' && !Array.isArray(v);
const parsed = text => { try { const v = JSON.parse(text); return isObject(v) ? v : null; } catch { return null; } };
/** Up to four closing braces too many are dropped: what stands before them is whole. */
const closed = text => { for (let n = 0; n < 5; n++, text = text.replace(/\}\s*$/, '')) { const v = parsed(text); if (v) return v; } return null; };
const CONTROL = { '\n': '\\n', '\r': '\\r', '\t': '\\t', '\b': '\\b', '\f': '\\f' };

/** Repairs that cannot change the meaning: a code fence, trailing commas, raw control characters, unknown backslash escapes, True/False/None, closing braces too many. */
export function wholeObject(raw) {
  const text = String(raw).trim().replace(/^```(?:json)?\s*([\s\S]*?)\s*```$/i, '$1');
  const direct = parsed(text);
  if (direct) return direct;
  let out = '', inString = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (!inString) {
      if (c === '"') { inString = true; out += c; continue; }
      if (c === ',' && /^\s*[}\]]/.test(text.slice(i + 1, i + 200))) continue;
      const word = /^(?:True|False|None)\b/.exec(text.slice(i, i + 6))?.[0];
      if (word && !/\w/.test(text[i - 1] ?? '')) { out += { True: 'true', False: 'false', None: 'null' }[word]; i += word.length - 1; continue; }
      out += c; continue;
    }
    if (c === '"') { inString = false; out += c; continue; }
    if (c === '\\') {
      const next = text[i + 1];
      if (next !== undefined && (/["\\/bfnrt]/.test(next) || (next === 'u' && /^[0-9a-f]{4}$/i.test(text.slice(i + 2, i + 6))))) { out += c + next; i++; }
      else out += '\\\\';
      continue;
    }
    out += c < ' ' ? CONTROL[c] ?? `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}` : c;
  }
  return closed(out);
}

export function argumentError(raw) {
  try { JSON.parse(raw); return 'it is not one JSON object'; } catch (e) { return String(e.message).slice(0, 160); }
}
