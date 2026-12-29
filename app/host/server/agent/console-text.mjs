/**
 * The output of a command in cmd.exe. Node and git write UTF-8 there, `dir`, `echo` and most programs of Windows the code page of the console (850, 437, 866, 932),
 * `tree` and Python the one of Windows (1252, 1251). A UTF-8 console for the command would change more than its letters: a .bat file of the person in the old code
 * page would name other files.
 */
import { spawnSync } from 'node:child_process';

/** The start of a UTF-8 letter whose rest comes with the next piece. */
const BEGUN = /(?:[\xc2-\xf4]|[\xe0-\xf4][\x80-\xbf]|[\xf0-\xf4][\x80-\xbf]{2})$/;
const LETTER = /[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}|[\x80-\xff]/g;
/** A byte that is no UTF-8 waits as half of a surrogate pair, which no text has alone. */
const WAITING = /[\udc80-\udcff]/u, EACH_WAITING = /[\udc80-\udcff]/gu;

export function readBytes(stream, take) {
  let begun = '';
  const read = text => take(text.replace(LETTER, s => (s.length > 1 ? Buffer.from(s, 'latin1').toString() : String.fromCharCode(0xdc00 + s.charCodeAt(0)))));
  stream.setEncoding('latin1').on('data', piece => {
    const text = begun + piece;
    begun = BEGUN.exec(text)?.[0] ?? '';
    read(text.slice(0, text.length - begun.length));
  }).on('end', () => read(begun));
}

/** Node has no 850 and no 437, so Windows reads them: its PowerShell starts with the same console page. First that page, behind a NUL the one of Windows. */
const READ = "$m=[IO.MemoryStream]::new();[Console]::OpenStandardInput().CopyTo($m);$b=$m.ToArray();$t=[Console]::OutputEncoding.GetString($b)+[char]0+[Text.Encoding]::GetEncoding(0).GetString($b);"
  + "$b=[Text.UTF8Encoding]::new($false).GetBytes($t);[Console]::OpenStandardOutput().Write($b,0,$b.Length)";
/** What the wrong page makes of a word: "Gr÷▀e", "cafÚ", "h╔tel". Lines, blocks and the signs that `dir` and tables really use are none of it. */
const ODD = /[^\x00-\x7f\p{L}\p{Zs}\u2500-\u257f\u2588-\u25a0\xb0\xb2\xa7]|\p{Ll}(?![A-Z])\p{Lu}|\p{L}[\u2500-\u257f]/u;

/** Whole lines are read again: in 932 the second byte of a letter can be plain ASCII. */
export function consoleText(text) {
  if (!WAITING.test(text)) return text;
  const lines = text.split('\n'), old = lines.filter(line => WAITING.test(line)).map(line => line.replaceAll('\0', ' '));
  const input = Buffer.from(old.join('\n').replace(/[^\x00-\x7f]/gu, s => (WAITING.test(s) ? String.fromCharCode(s.charCodeAt(0) - 0xdc00) : Buffer.from(s).toString('latin1'))), 'latin1');
  const { stdout } = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', READ], { input, windowsHide: true, timeout: 10_000, maxBuffer: Infinity });
  const [ofConsole, ofWindows] = String(stdout ?? '').split('\0').map(page => page.split('\n'));
  if (ofConsole.length !== old.length || ofWindows?.length !== old.length) return text.replace(EACH_WAITING, '\ufffd');
  let at = -1;
  return lines.map(line => (!WAITING.test(line) ? line : ODD.test(ofConsole[++at]) && !ODD.test(ofWindows[at]) ? ofWindows[at] : ofConsole[at])).join('\n');
}
