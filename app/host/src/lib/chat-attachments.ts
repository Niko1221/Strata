import { useSyncExternalStore } from 'react';

export interface ComposerAttachment {
  id: string;
  name: string;
  kind: 'text' | 'pdf';
  content?: string;
}

/**
 * Per-chat pending file attachments and active upload counters (#11352).
 * Keyed by chatId (or 'new' before a conversation is created), matching chat-photos.ts,
 * so switching chats or navigating away never loses pending files or drops a late upload into the wrong chat.
 */
const queues = new Map<string, ComposerAttachment[]>();
const uploading = new Map<string, number>();
const listeners = new Set<() => void>();
const empty: ComposerAttachment[] = [];
const key = (id?: string | null) => id ?? 'new';
const notify = () => { listeners.forEach(fn => fn()); };

export function useChatAttachments(id?: string | null): ComposerAttachment[] {
  return useSyncExternalStore(
    fn => { listeners.add(fn); return () => { listeners.delete(fn); }; },
    () => queues.get(key(id)) ?? empty,
    () => queues.get(key(id)) ?? empty,
  );
}

export function useChatUploading(id?: string | null): boolean {
  return useSyncExternalStore(
    fn => { listeners.add(fn); return () => { listeners.delete(fn); }; },
    () => (uploading.get(key(id)) ?? 0) > 0,
    () => false,
  );
}

export function getChatAttachments(id?: string | null): ComposerAttachment[] {
  return queues.get(key(id)) ?? empty;
}

export function addChatAttachment(
  attachment: Omit<ComposerAttachment, 'id'> & { id?: string },
  id?: string | null,
): ComposerAttachment {
  const item: ComposerAttachment = {
    id: attachment.id ?? crypto.randomUUID(),
    name: attachment.name,
    kind: attachment.kind,
    ...(attachment.content !== undefined ? { content: attachment.content } : {}),
  };
  const k = key(id);
  queues.set(k, [...(queues.get(k) ?? []), item]);
  notify();
  return item;
}

export function removeChatAttachment(attachmentId: string, id?: string | null): void {
  const k = key(id);
  const current = queues.get(k);
  if (!current?.length) return;
  const next = current.filter(x => x.id !== attachmentId);
  if (next.length === current.length) return;
  if (next.length) queues.set(k, next);
  else queues.delete(k);
  notify();
}

export function clearChatAttachments(id?: string | null): void {
  const k = key(id);
  if (!queues.has(k)) return;
  queues.delete(k);
  notify();
}

export function dropChatAttachmentQueue(id: string): void {
  const k = key(id);
  const hadQueue = queues.delete(k);
  const hadUpload = uploading.delete(k);
  if (hadQueue || hadUpload) notify();
}

export function beginChatUpload(id?: string | null): () => void {
  const k = key(id);
  uploading.set(k, (uploading.get(k) ?? 0) + 1);
  notify();
  let ended = false;
  return () => {
    if (ended) return;
    ended = true;
    const next = (uploading.get(k) ?? 0) - 1;
    if (next > 0) uploading.set(k, next);
    else uploading.delete(k);
    notify();
  };
}
