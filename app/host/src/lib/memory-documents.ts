export const MEMORY_DOCUMENT_NAMES = ['SOUL.md', 'MEMORY.md'] as const;
export type MemoryDocumentName = typeof MEMORY_DOCUMENT_NAMES[number];
export interface MemoryDocument { name: MemoryDocumentName; exists: boolean; revision: string | null; content: string }
export const MEMORY_DOCUMENT_BYTES = 64 * 1024;
export const memoryDocumentName = (name: string): MemoryDocumentName | null => MEMORY_DOCUMENT_NAMES.find(n => n.toLowerCase() === name.toLowerCase()) ?? null;
export const documentBytes = (content: string) => new TextEncoder().encode(content).length;

/** Decode before staging; importing never sends a write request. */
export async function readMemoryDocument(file: File): Promise<string> {
  if (file.size > MEMORY_DOCUMENT_BYTES) throw new Error('Each memory document must be 64 KiB or smaller.');
  let text: string;
  try { text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()); }
  catch { throw new Error('Choose a UTF-8 text file.'); }
  if (text.includes('\0')) throw new Error('Choose a UTF-8 text file.');
  return text;
}
