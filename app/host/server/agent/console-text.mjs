/**
 * Host-side decoding of Windows console (cmd.exe / Windows PowerShell 5.1) output without spawning PowerShell (#12270).
 * Node and git write UTF-8; Windows built-ins (`dir`, `echo`, PowerShell 5.1) write the OEM console code page (437, 850, 858, 866, 932, ...),
 * while ANSI programs (`tree`, older tools) write the Windows ANSI code page (1252, 1251, ...).
 */
import { execFileSync } from 'node:child_process';
import { win32BridgeSync } from '../win32-bridge.mjs';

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

// Single-byte OEM code page lookup tables for 0x80..0xFF (Node's WHATWG TextDecoder already covers windows-1250..1258, ibm866, shift_jis, gbk, euc-kr, big5, windows-874).
const SBCS_TABLES = {
  437: 'ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■\u00a0',
  850: 'ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜø£Ø×ƒáíóúñÑªº¿®¬½¼¡«»░▒▓│┤ÁÂÀ©╣║╗╝¢¥┐└┴┬├─┼ãÃ╚╔╩╦╠═╬¤ðÐÊËÈıÍÎÏ┘┌█▄¦Ì▀ÓßÔÒõÕµþÞÚÛÙýÝ¯´\u00ad±‗¾¶§÷¸°¨·¹³²■\u00a0',
  858: 'ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜø£Ø×ƒáíóúñÑªº¿®¬½¼¡«»░▒▓│┤ÁÂÀ©╣║╗╝¢¥┐└┴┬├─┼ãÃ╚╔╩╦╠═╬¤ðÐÊËÈ€ÍÎÏ┘┌█▄¦Ì▀ÓßÔÒõÕµþÞÚÛÙýÝ¯´\u00ad±‗¾¶§÷¸°¨·¹³²■\u00a0',
  852: 'ÇüéâäůćçłëŐőîŹÄĆÉĹĺôöĽľŚśÖÜŤťŁ×čáíóúĄąŽžĘę¬źČş«»░▒▓│┤ÁÂĚŞ╣║╗╝Żż┐└┴┬├─┼Ăă╚╔╩╦╠═╬¤đĐĎËďŇÍÎě┘┌█▄ŢŮ▀ÓßÔŃńňŠšŔÚŕŰýÝţ´\u00ad˝˛ˇ˘§÷¸°¨˙űŘř■\u00a0',
};

const TEXT_DECODER_NAMES = {
  866: 'ibm866',
  874: 'windows-874',
  932: 'shift_jis',
  936: 'gbk',
  949: 'euc-kr',
  950: 'big5',
  1250: 'windows-1250',
  1251: 'windows-1251',
  1252: 'windows-1252',
  1253: 'windows-1253',
  1254: 'windows-1254',
  1255: 'windows-1255',
  1256: 'windows-1256',
  1257: 'windows-1257',
  1258: 'windows-1258',
  65001: 'utf-8',
};

const decoders = new Map();

export function decodeCodePage(bytes, cp) {
  const code = Number(cp) || 0;
  if (code === 65001) return Buffer.from(bytes).toString('utf8');
  const table = SBCS_TABLES[code];
  if (table) {
    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      out += b < 0x80 ? String.fromCharCode(b) : table[b - 0x80];
    }
    return out;
  }
  const encoding = TEXT_DECODER_NAMES[code];
  if (encoding) {
    let dec = decoders.get(encoding);
    if (!dec) {
      dec = new TextDecoder(encoding);
      decoders.set(encoding, dec);
    }
    return dec.decode(bytes);
  }
  return null;
}

let cachedPages = null;

/** Resolve Windows OEM and ANSI code pages once via Tauri startup env hints or `reg.exe` (zero PowerShell). */
export function windowsCodePages(env = process.env) {
  const envOem = Number.parseInt(String(env?.STRATA_WIN32_OEMCP ?? ''), 10);
  const envAcp = Number.parseInt(String(env?.STRATA_WIN32_ACP ?? ''), 10);
  if (envOem > 0 && envAcp > 0) return { oemCp: envOem, acp: envAcp };
  if (cachedPages) return cachedPages;
  let oemCp = envOem > 0 ? envOem : 0;
  let acp = envAcp > 0 ? envAcp : 0;
  if (process.platform === 'win32' && (!oemCp || !acp)) {
    try {
      const out = execFileSync('reg.exe', ['query', 'HKLM\\SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage'], {
        encoding: 'utf8', timeout: 3000, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'],
      });
      if (!oemCp) oemCp = Number.parseInt(/^\s*OEMCP\s+REG_SZ\s+(\d+)/m.exec(out)?.[1] ?? '', 10) || 0;
      if (!acp) acp = Number.parseInt(/^\s*ACP\s+REG_SZ\s+(\d+)/m.exec(out)?.[1] ?? '', 10) || 0;
    } catch { /* fallback below */ }
  }
  cachedPages = { oemCp: oemCp || 437, acp: acp || 1252 };
  return cachedPages;
}

/** What the wrong page makes of a word: "Gr÷▀e", "cafÚ", "h╔tel". Lines, blocks and the signs that `dir` and tables really use are none of it. */
const ODD = /[^\x00-\x7f\p{L}\p{Zs}\u2500-\u257f\u2588-\u25a0\xb0\xb2\xa7]|\p{Ll}(?![A-Z])\p{Lu}|\p{L}[\u2500-\u257f]/u;

/** Whole lines are read again: in 932 the second byte of a letter can be plain ASCII. */
export function consoleText(text, { platform = process.platform, env = process.env } = {}) {
  if (!WAITING.test(text)) return text;
  if (platform !== 'win32') return text.replace(EACH_WAITING, '\ufffd');
  const lines = text.split('\n'), old = lines.filter(line => WAITING.test(line)).map(line => line.replaceAll('\0', ' '));
  const input = Buffer.from(old.join('\n').replace(/[^\x00-\x7f]/gu, s => (WAITING.test(s) ? String.fromCharCode(s.charCodeAt(0) - 0xdc00) : Buffer.from(s).toString('latin1'))), 'latin1');
  const { oemCp, acp } = windowsCodePages(env);
  let oemText = decodeCodePage(input, oemCp);
  let acpText = decodeCodePage(input, acp);
  if (oemText === null || acpText === null) {
    const bridged = win32BridgeSync('/shell/win32/decode-cp', { method: 'POST', body: { base64: input.toString('base64') }, env });
    if (bridged?.ok) {
      oemText ??= String(bridged.oemText ?? '');
      acpText ??= String(bridged.acpText ?? '');
    }
  }
  if (oemText === null || acpText === null) return text.replace(EACH_WAITING, '\ufffd');
  const ofConsole = oemText.split('\n');
  const ofWindows = acpText.split('\n');
  if (ofConsole.length !== old.length || ofWindows.length !== old.length) return text.replace(EACH_WAITING, '\ufffd');
  let at = -1;
  return lines.map(line => (!WAITING.test(line) ? line : ODD.test(ofConsole[++at]) && !ODD.test(ofWindows[at]) ? ofWindows[at] : ofConsole[at])).join('\n');
}
