import type { ChatMessage } from './types';
import { type PreviewArtifact, artifactFilename } from './artifacts';
import { allCodePreviews } from './code-preview';
import { type ChatPhoto, photoBlob } from './chat-photos';
import { numberedNames, textKind } from './draft-files';
import { previewOf } from './deliverables';

export const FILES_ID = 'chat:files';

export interface FileAttachment {
    id: string;
    name: string;
    kind: 'text' | 'pdf';
    size?: number;
    /** Local offsets into the sent message. No second stored copy of the file. */
    start?: number;
    end?: number;
}

export type FileOrigin = 'draft' | 'added' | 'created' | 'preview';
export interface ChatFile {
    id: string;
    name: string;
    kind: PreviewArtifact['kind'] | 'other';
    origin: FileOrigin;
    messageId?: string;
    at?: string;
    size?: number;
    path?: string;
    /** A host file read from its current path instead of a stored snapshot. */
    disk?: boolean;
    /** Resolve photos, PDFs and host files only on activation. */
    read: (sessionId: string) => PreviewArtifact | Promise<PreviewArtifact>;
}

/** Keep a per-message display label separate from the filename used for disk reads. */
export function sentFiles(message: ChatMessage) {
    const attachments = message.attachments ?? [];
    const names = numberedNames(attachments);
    return attachments.map(file => attachmentFile(file, message, names.get(file.id) ?? file.name));
}

function attachmentFile(file: FileAttachment, message: ChatMessage, label: string): ChatFile {
    const { id, name, size, start, end } = file;
    const kind = file.kind === 'pdf' ? 'pdf' : textKind(name);
    return {
        id, name: label, size, kind, messageId: message.id, at: message.at, origin: 'added',
        async read(sessionId) {
            if (kind === 'pdf') {
                // Use the sanitized, unique name returned by the upload endpoint.
                if (!sessionId || !name || /[\\/]/.test(name)) throw new Error('The saved PDF is unavailable.');
                const item = await previewOf(sessionId, { name, path: '.strata/attachments/' + name });
                if (item.kind !== 'pdf') throw new Error('The saved PDF is unavailable.');
                return { ...item, id, title: label };
            }
            if (start === undefined || end === undefined || !Number.isSafeInteger(start) || !Number.isSafeInteger(end) ||
                start < 0 || start > end || end > message.content.length) {
                throw new Error('The original attachment text is unavailable.');
            }
            return { id, kind, title: label, content: message.content.slice(start, end) };
        },
    };
}

export function photoFile(photo: ChatPhoto, message?: ChatMessage): ChatFile {
    const id = 'photo:' + photo.id;
    return {
        id, name: photo.name, kind: 'image', origin: message ? 'added' : 'draft',
        messageId: message?.id, at: message?.at,
        async read() {
            const blob = await photoBlob(photo);
            return { id, title: photo.name, kind: 'image', url: URL.createObjectURL(blob) };
        },
    };
}

export function mediaArtifact(item: NonNullable<ChatMessage['media']>[number]): PreviewArtifact {
    return { id: item.src, kind: item.kind === 'video' ? 'video' : 'image', title: item.title, url: item.src, poster: item.poster };
}

function previewFile(item: PreviewArtifact, message?: ChatMessage): ChatFile {
    return {
        id: item.id, name: artifactFilename(item), kind: item.kind, read: () => item,
        messageId: message?.id, at: message?.at, origin: message ? message.role === 'user' ? 'added' : 'created' : 'preview',
    };
}

// Keep IDs in sync with MessageView, including separate text runs around tool calls.
// Chat startup, the header update cue and Files share this result.
const codeCache = new WeakMap<ChatMessage, PreviewArtifact[]>();
const noCode: PreviewArtifact[] = [];
export function messageCodePreviews(message: ChatMessage) {
    if (message.role !== 'assistant' || message.streaming || message.planId || message.timeSkipId) return noCode;
    const cachedCode = codeCache.get(message);
    if (cachedCode) return cachedCode;
    const previews = message.blocks?.some(b => b.kind === 'group')
        ? message.blocks.flatMap((b, i) => b.kind === 'text' ? allCodePreviews(`${message.id}-b${i}`, b.text) : [])
        : message.content?.includes('```') ? allCodePreviews(message.id, message.content) : noCode;
    codeCache.set(message, previews);
    return previews;
}

// Immutable message objects stay shared between streaming updates. Parse a
// completed reply at most once without retaining chats after deletion.
const cached = new WeakMap<ChatMessage, ChatFile[]>();
function messageFiles(message: ChatMessage): ChatFile[] {
    const found = cached.get(message);
    if (found) return found;
    const files: ChatFile[] = [];
    if (message.attachments?.length) files.push(...sentFiles(message));
    for (const photo of message.photos ?? []) files.push(photoFile(photo, message));
    for (const item of message.media ?? []) files.push(previewFile(mediaArtifact(item), message));
    for (const item of message.artifacts ?? []) files.push(previewFile(item, message));
    if (!message.streaming && message.role === 'assistant') {
        for (const file of message.deliverables ?? []) {
            if (file.status === 'deleted') continue;
            const id = 'file:' + (file.abs || file.path);
            if (message.artifacts?.some(item => item.id === id)) continue;
            const kind = file.kind === 'html' ? 'website' : file.kind === 'text' ? 'markdown'
                : file.kind === 'csv' ? 'table' : file.kind;
            files.push({
                id, kind, name: file.name, size: file.size, path: file.path, disk: true,
                origin: 'created', messageId: message.id, at: message.at,
                read: sessionId => previewOf(sessionId, file),
            });
        }
        for (const item of messageCodePreviews(message)) files.push(previewFile(item, message));
    }
    cached.set(message, files);
    return files;
}

/** Never reconstruct a sent file from a coincidental filename in prose.
 * Session attachments, generated files and standalone previews are distinct. */
export function collectFiles(messages: ChatMessage[], previews: PreviewArtifact[], drafts: ChatFile[]): ChatFile[] {
    const files = [...drafts];
    const seen = new Set(drafts.map(f => f.id));
    for (let i = messages.length - 1; i >= 0; i--) {
        // An unsubmitted question has draft files, never sent attachments.
        if (messages[i + 1]?.unsent) continue;
        for (const file of messageFiles(messages[i])) {
            if (!seen.has(file.id)) {
                seen.add(file.id);
                files.push(file);
            } else if (file.origin === 'created' && !file.disk) {
                // A saved older version must not replace the latest tab.
                const id = 'snapshot:' + file.messageId + ':' + file.id;
                if (seen.has(id)) continue;
                seen.add(id);
                files.push({ ...file, id, read: async sid => ({ ...await file.read(sid), id }) });
            }
        }
    }
    for (const preview of previews) {
        if (!seen.has(preview.id)) {
            seen.add(preview.id);
            files.push(previewFile(preview));
        }
    }
    return files;
}
