/** The change between two states as text, for the page ("Show") and for the second try. Not a patch for a program. */
const SECRET = /^(?:\.(?:env.*|npmrc|netrc|pypirc|git-credentials|htpasswd)|.+\.env|credentials|id_(?:rsa|dsa|ecdsa|ed25519).*|.*\.(?:pem|key|pfx|p12|p8|ppk|kdbx|jks|keystore|tfvars)|.+\.key\.json|kubeconfig|(?:.*[._-])?(?:passwords?|passwd|api[_-]?keys?)\.(?:txt|csv|ini|ya?ml|toml)|(?:.*[._-])?(?:secrets?|credentials?|tokens?|service-account|adminsdk)(?:[._-].*)?\.(?:json|ya?ml|toml|txt|ini)|appsettings\.production\.json|wp-config\.php)$/i;
const PRIVATE = /(?:^|\/)(?:\.(?:aws|ssh|gnupg|kube)\/|\.docker\/config\.json$)/i, EXAMPLE = /^\.env\.(?:example|sample|template)$/i;
/** May this file hold keys or passwords? By its name; its text is in no version. */
export const keyed = path => (SECRET.test(path.replace(/^.*\//, '')) || PRIVATE.test(path)) && !EXAMPLE.test(path.replace(/^.*\//, ''));
export function decode(bytes) {
  const as = (name, o) => new TextDecoder(name, o).decode(bytes);
  if (bytes[0] === 0xff && bytes[1] === 0xfe) return as('utf-16le');
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return as('utf-16be');
  if (bytes.subarray(0, 8000).includes(0)) return null;
  try { return as('utf-8', { fatal: true }); } catch { return as('windows-1252'); }
}
const CELLS = 4e6;     // above this the middle is shown as one block: old out, new in
/** The lines of both lists with ' ', '-' or '+' in front. */
function steps(a, b) {
  let s = 0, e = 0;
  while (s < a.length && a[s] === b[s]) s++;
  while (e < a.length - s && e < b.length - s && a.at(-1 - e) === b.at(-1 - e)) e++;
  const x = a.slice(s, a.length - e), y = b.slice(s, b.length - e), w = y.length + 1, as = sign => l => sign + l; let out = a.slice(0, s).map(as(' '));
  if (x.length * y.length > CELLS) out = out.concat(x.map(as('-')), y.map(as('+')));
  else {
    const t = new Uint32Array((x.length + 1) * w);
    for (let i = x.length; i--;) for (let j = y.length; j--;) t[i * w + j] = x[i] === y[j] ? t[(i + 1) * w + j + 1] + 1 : Math.max(t[(i + 1) * w + j], t[i * w + j + 1]);
    for (let i = 0, j = 0; i < x.length || j < y.length;)
      if (x[i] === y[j]) { out.push(' ' + x[i++]); j++; }
      else if (i < x.length && (j === y.length || t[(i + 1) * w + j] >= t[i * w + j + 1])) out.push('-' + x[i++]);
      else out.push('+' + y[j++]);
  }
  return out.concat(a.slice(a.length - e).map(as(' ')));   // never push(...list): 200,000 arguments are too many for the stack
}
const WIDE = 1001, BIG = 20e6;     // WIDE: characters of a line, with its sign
const lines = t => { const l = t.split(/\r?\n/); if (l.at(-1) === '') l.pop(); return l; };
/** One file. `before` or `after` null = it was not there. */
export function fileDiff(path, before, after) {
  const head = `=== ${path.replace(/[\r\n]/g, '?')}${before === null ? ' (new)' : after === null ? ' (deleted)' : ''}`, a = before && decode(before), b = after && decode(after);
  if ((before && a === null) || (after && b === null)) return `${head}\nnot text, ${before?.length ?? 0} -> ${after?.length ?? 0} bytes`;
  const list = steps(lines(a ?? ''), lines(b ?? '')), show = new Set(), out = [head]; let n = 0;
  list.forEach((l, i) => { if (l[0] !== ' ') for (let n = i - 3; n <= i + 3; n++) show.add(n); });
  if (!show.size) return `${head}\n${before && after ? 'only line ends or the encoding changed' : 'empty'}`;
  list.forEach((l, i) => {
    if (l[0] !== '-') n++; if (!show.has(i)) return;
    if (!i || !show.has(i - 1)) out.push(`@@ line ${Math.max(1, n)} @@`);      // 1: the first line went
    out.push(l.length > WIDE ? `${l.slice(0, WIDE)} ... ${l.length - WIDE} more` : l);
  });
  return out.join('\n');
}
/** The text of diffText() without the files that are `closed` to the model. In a file a sign or a word begins each line, so "=== " begins a file. */
export function openText(text, closed) {
  const TOO = 'too long to show here: ', all = text.replace(/^=== /, '').split('\n\n=== '), shut = p => closed(p) || closed(p.replace(/ \((?:new|deleted)\)$/, ''));
  const open = all.flatMap(x => {
    const head = x.split('\n', 1)[0]; if (!head.startsWith(TOO)) return shut(head) ? [] : [x];
    const names = head.slice(TOO.length).split(', ').filter(p => !shut(p)); return names.length ? [TOO + names.join(', ')] : [];
  });
  return open.join() === all.join() ? text : [...open, 'files in folders that the person has blocked are left out'].map(x => `=== ${x}`).join('\n\n');
}
/** changes: a list or a generator of { path, before, after } with bytes or null. At most `max` characters; what does not fit is named. */
export function diffText(changes, max = 200_000) {
  const out = [], left = []; let size = 0;
  for (const c of changes) {
    const t = size < max && (c.before?.length ?? 0) + (c.after?.length ?? 0) < BIG && fileDiff(c.path, c.before, c.after);
    if (t && size + t.length <= max) { out.push(t); size += t.length + 2; } else left.push(c.path);
  }
  if (left.length) out.push(`=== too long to show here: ${left.slice(0, 40).join(', ')}${left.length > 40 ? ` and ${left.length - 40} more` : ''}`);
  return out.join('\n\n');
}
