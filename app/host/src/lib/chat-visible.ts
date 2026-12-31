import type { AppLine } from './app-lines';
import type { MessageBlock } from './deliverables';
import type { ChatMessage } from './types';

/** Historical untagged continuation nudge emitted before v0.2.49 (#12507). */
const CONTINUATION_NUDGE = 'Asking the assistant to finish…';

/** Without a trusted boundary, prefer the existing file preview to exposing file contents. */
export function visiblePrompt(m: Pick<ChatMessage, 'content' | 'promptOffset' | 'attachments'>, reply?: string) {
  if (!m.attachments?.length) return reply ?? m.content;
  const start = m.promptOffset;
  if (start === undefined || !Number.isSafeInteger(start) || start <= 0 || start > m.content.length ||
      m.attachments.some(a => a.end !== undefined && a.end > start)) return '';
  return m.content.slice(start);
}

/** Remove app-generated lines (notices, nudges) from a text block to test whether the model wrote real answer text (#12507, #12511, #12726). */
function modelTextIn(text: string, appLines?: readonly AppLine[]): string {
  let out = text;
  if (Array.isArray(appLines)) {
    for (const line of appLines) {
      if (line?.text) out = out.split(line.text).join('');
    }
  }
  out = out.split(CONTINUATION_NUDGE).join('');
  return out.trim();
}

export interface IndexedBlock {
  block: MessageBlock;
  index: number;
}

/**
 * Partition a grouped assistant message's blocks between the collapsible StageChecklist (`stage`) and the
 * visible reply bubble outside it (`answer`) (#12726, #12511, #12507).
 *
 * - While streaming: only the trailing text block sits outside the checklist so intermediate updates
 *   never flash open and collapse on done.
 * - Once finished: the last text block containing real assistant text always renders outside the
 *   collapsed checklist (alongside any trailing app notice and deliverable file cards), even if a
 *   tool call, background file sweep (files-only activity group), or stopped notice arrived after it.
 */
export function partitionStageBlocks(
  m: Pick<ChatMessage, 'blocks' | 'streaming' | 'appLines'>,
  hasStage: boolean,
): { stage: IndexedBlock[]; answer: IndexedBlock[] } {
  const blocks = m.blocks ?? [];
  if (!hasStage || !blocks.length) return { stage: [], answer: [] };
  const indexed: IndexedBlock[] = blocks.map((block, index) => ({ block, index }));
  if (m.streaming) {
    const last = indexed.at(-1)!;
    if (last.block.kind === 'text') return { stage: indexed.slice(0, -1), answer: [last] };
    // Avoid even a single-frame disappearance if finishTurn() emits a closed files-only sweep group
    // right before the final `done` frame clears `streaming` (#12823).
    if (last.block.kind === 'group' && last.block.closed && !last.block.line && last.block.files.length > 0 && indexed.length >= 2) {
      const prev = indexed.at(-2)!;
      if (prev.block.kind === 'text' && modelTextIn(prev.block.text, m.appLines).length > 0) {
        return { stage: [...indexed.slice(0, -2), last], answer: [prev] };
      }
    }
    return { stage: indexed, answer: [] };
  }
  let realIdx = -1;
  for (let i = blocks.length - 1; i >= 0; i--) {
    const b = blocks[i];
    if (b.kind === 'text' && modelTextIn(b.text, m.appLines).length > 0) {
      realIdx = i;
      break;
    }
  }
  if (realIdx >= 0) {
    const stage: IndexedBlock[] = [];
    const answer: IndexedBlock[] = [];
    for (const item of indexed) {
      if (item.index === realIdx) answer.push(item);
      else if (item.index > realIdx && item.block.kind === 'text' && item.block.text.trim()) answer.push(item);
      else stage.push(item);
    }
    return { stage, answer };
  }
  const last = indexed.at(-1)!;
  if (last.block.kind === 'text' && last.block.text.trim()) {
    return { stage: indexed.slice(0, -1), answer: [last] };
  }
  return { stage: indexed, answer: [] };
}

export function visibleAnswer(m: Pick<ChatMessage, 'content' | 'blocks' | 'finalTextAt' | 'appLines'>) {
  if (m.finalTextAt && m.finalTextAt > 0 && m.content.slice(m.finalTextAt).trim()) return m.content.slice(m.finalTextAt);
  if (m.blocks?.some(b => b.kind === 'group')) {
    for (let i = m.blocks.length - 1; i >= 0; i--) {
      const b = m.blocks[i];
      if (b.kind === 'text' && modelTextIn(b.text, m.appLines).length > 0) return b.text;
    }
    const last = m.blocks.at(-1);
    if (last?.kind === 'text' && last.text.trim()) return last.text;
  }
  return m.content;
}
