/**
 * Two things of Windows PowerShell and old Windows files.
 * 5.1 reads its start folder as a pattern: in "shop [1]" it starts in "shop 1", or in its own system folder when nothing matches. enter() goes to
 * the real one, for the person's own commands. For the model's commands the Harness does it (desktop/scripts/harness-shell-command.mjs).
 * read, edit and write take only UTF-8. For a text in UTF-16 or in the old code page they said "binary file" or "read the file, then retry", which
 * leads nowhere. Such a refusal now names the commands that read and change the file and keep its encoding.
 */
import { isUtf8 } from 'node:buffer';
import { readFileSync, statSync } from 'node:fs';

export const name = 'strata-shell';
export const inject = ['shell', 'tools'];
const quoted = text => `'${text.replace(/['\u2018-\u201b]/g, '$&$&')}'`;
export const enter = workdir => (/[\[\]]/.test(String(workdir ?? '')) ? `Set-Location -LiteralPath ${quoted(String(workdir))} -ErrorAction Stop; ` : '');

const REFUSED = /cannot (?:read|edit|modify|overwrite existing) "([^"\n]+)"(?:: (?:binary file|invalid UTF-8 text|file has not been read)| without reading)/;
/**
 * 'Unicode', 'BigEndianUnicode', 'Default' (the code page of this Windows) or 'UTF8' (with a few broken letters, such as a cut log) for a text that is
 * no valid UTF-8, else null. The shell patch judges by the same rule: more good letters than broken ones is UTF-8; as many of both is UTF-8 when a good
 * one is a letter that text in the old code page does not make by chance.
 */
export function oldEncoding(file) {
  try {
    if (statSync(file).size > 16e6) return null;
    const bytes = readFileSync(file), mark = bytes.toString('hex', 0, 2);
    if (mark === 'fffe' || mark === 'feff') return mark === 'fffe' ? 'Unicode' : 'BigEndianUnicode';
    if (isUtf8(bytes) || /[\x00-\x08\x0e-\x1a\x1c-\x1f]/.test(bytes.toString('latin1'))) return null;   // a control character: a picture or a program, no text
    const letters = bytes.toString('utf8').replace(/[\x00-\x7f]+/g, ''), good = letters.replaceAll('\ufffd', ''), more = letters.length - 2 * good.length;
    return more > 0 || (more === 0 && !/[\x80-\u017f\u0380-\u045f\u0800-\ufffc]/.test(good)) ? 'Default' : 'UTF8';
  } catch { return null; }
}
/** What to add to a refusal of the file tools, or ''. `own`: Windows PowerShell 5.1, where the code page is called Default. */
export function wayToOldFile(text, own = true) {
  const file = REFUSED.exec(text)?.[1], found = file && oldEncoding(file);
  if (!found) return '';
  // Our Set-Content for 5.1 keeps the code page by itself, and takes UTF-8 for a new letter that it lacks. With -Encoding Default the letter becomes a ?.
  const at = `-LiteralPath ${quoted(file)}`, as = ` -Encoding ${found === 'Default' && !own ? 'ansi' : found}`, set = found === 'Default' && own ? '' : as;
  const what = { Default: 'text in the old Windows code page', UTF8: 'UTF-8 with broken letters in it (a change writes each of them as \ufffd)' }[found] ?? 'text in UTF-16';
  return `This file is ${what}. The file tools take only ${found === 'UTF8' ? 'whole ' : ''}UTF-8, so use pwsh for it.\nRead: Get-Content ${at}${as}\nChange: $t = Get-Content ${at} -Raw${as}; Set-Content ${at} $t.Replace('old', 'new')${set} -NoNewline`;
}

export function apply(ctx) {
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next(), content = decision.content ?? result.content, text = content?.[0]?.text;
    if (decision.kind !== 'accept' || !result.isError || !['read', 'edit', 'write'].includes(exec.name) || typeof text !== 'string' || !ctx.tools.get('pwsh', exec.agent)) return decision;
    const way = wayToOldFile(text, /powershell(?:\.exe)?$/i.test(ctx.shell.pwshPath ?? 'powershell'));   // read_batch reads with read
    return way ? { ...decision, content: [...content, { type: 'text', text: '\n' + way }] } : decision;
  });
}
