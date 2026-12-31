import { currentLanguage, tr } from './i18n';
import type { ChatMessage } from './types';

/** A sentence of the app inside a text of the assistant: the English words as they stand there, their key in the word list, and what fills its slots. */
export interface AppLine { text: string; key: string; values?: unknown[] }

/** The app's sentences of a frame: a list (`said`), or the whole text of a frame that carries `key`. */
export function readLines(frame: Record<string, unknown>): AppLine[] {
  if (Array.isArray(frame.said)) return frame.said.filter((l): l is AppLine => typeof l?.text === 'string' && !!l.text && typeof l.key === 'string');
  const text = typeof frame.key === 'string' ? String(frame.text ?? '').trim() : '';
  return text ? [{ text, key: frame.key as string, ...(Array.isArray(frame.values) ? { values: frame.values } : {}) }] : [];
}

/** One sentence in the person's language. A value may be a sentence too. */
const said = (line: AppLine): string => line.key ? tr(line.key, line.values?.map(v => v && typeof v === 'object' ? said(v as AppLine) : v)) : line.text;

/** Reads a part of the text with the app's own sentences in the person's language. They stand at the end, so the last ones are looked for first: the same words said by the model before them stay. */
function reader(text: string, lines: readonly AppLine[]) {
  const found: { at: number; to: number; words: string }[] = [];
  let end = text.length, left = text;
  for (const line of [...lines].reverse()) {
    if (!line?.text) continue;
    const before = left.slice(0, end).lastIndexOf(line.text), at = before < 0 ? left.lastIndexOf(line.text) : before, to = at + line.text.length;
    if (at < 0) continue;
    found.push({ at, to, words: said(line) });
    left = left.slice(0, at) + '\0'.repeat(to - at) + left.slice(to);
    end = Math.min(end, at);
  }
  found.sort((a, b) => a.at - b.at);
  return (from = 0, to = text.length) => {
    let out = '';
    for (const p of found) if (p.at >= from && p.to <= to) { out += text.slice(from, p.at) + p.words; from = p.to; }
    return out + text.slice(from, to);
  };
}
export const sayLines = (text: string, lines: readonly AppLine[] | undefined): string => !Array.isArray(lines) || !lines.length || currentLanguage() === 'en' ? text : reader(text, lines)();

/** A message as a model reads it: without the app's own sentences in the reply of a plain chat, which it would take for its own words. A reply that has nothing else keeps them. */
export function modelWords(m: ChatMessage): string {
  let text = m.content;
  for (const { text: line } of m.agentTurn ? [] : m.appLines ?? []) { const at = text.lastIndexOf(line); if (at >= 0) text = text.slice(0, at).trimEnd() + text.slice(at + line.length); }
  return text.trim() ? text : m.content;
}

/** A reply as the person reads it. The chat keeps the English words with their keys, so an old chat reads right in every language. */
export function inWords(m: ChatMessage): ChatMessage {
  if (!m.appLines?.length || currentLanguage() === 'en') return m;
  const part = reader(m.content, m.appLines), whole = m.blocks?.map(b => b.kind === 'text' ? b.text : '').join('') === m.content;
  let at = 0;   // the pieces are read as parts of the whole text, so each sentence is found once
  return {
    ...m, content: part(),
    ...(m.finalTextAt ? { finalTextAt: part(0, m.finalTextAt).length } : {}),
    ...(m.blocks ? { blocks: m.blocks.map(b => b.kind === 'text' ? { ...b, text: whole ? part(at, at += b.text.length) : sayLines(b.text, m.appLines) } : b) } : {}),
  };
}
