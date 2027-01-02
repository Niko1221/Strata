import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { type PreviewArtifact } from './artifacts';
import { useChatPhotos } from './chat-photos';
import { useDraftFiles, draftPreview, textKind, numberedNames } from './draft-files';
import { type ChatFile, collectFiles, photoFile } from './file-index';
import type { Session } from './types';

export { FILES_ID, type ChatFile, type FileAttachment } from './file-index';

export function useChatFiles(session: Session | null, previews: PreviewArtifact[]) {
    const { files } = useDraftFiles(session?.id);
    const photos = useChatPhotos(session?.id);
    return useMemo(() => {
        const names = numberedNames(files), photoNames = numberedNames(photos);
        const drafts: ChatFile[] = photos.map(p => photoFile({ ...p, name: photoNames.get(p.id) ?? p.name }));
        for (const file of files) {
            if (file.state !== 'ready' || file.kind === 'photo') continue;
            const name = names.get(file.id) ?? file.name;
            drafts.push({
                id: file.id, name, size: file.size, origin: 'draft',
                kind: file.kind === 'pdf' ? 'pdf' : textKind(file.name),
                read: () => ({ ...draftPreview(file), title: name }),
            });
        }
        // Scope inline previews strictly to the active chat so another chat's files never bleed in.
        const sid = session?.id ?? 'chat';
        const scopedPreviews = previews.filter(p => !p.id.startsWith('inline:') || p.id.startsWith(`inline:${sid}:`));
        return collectFiles(session?.messages ?? [], scopedPreviews, drafts);
    }, [session?.id, session?.messages, previews, files, photos]);
}

/** A slow disk read can't select a different chat's preview, revive a closed
 * panel or replace the file clicked after it. */
export function useFileReader(sessionId: string | undefined, onPreview: (item: PreviewArtifact) => void) {
    const sequence = useRef(0);
    const [busy, setBusy] = useState('');
    const [failure, setFailure] = useState<{id: string; detail: string} | null>(null);
    useLayoutEffect(() => {
        setBusy('');
        setFailure(null);
        return () => { sequence.current++; };
    }, [sessionId]);
    const open = async (file: ChatFile) => {
        const request = ++sequence.current;
        setBusy(file.id);
        setFailure(null);
        try {
            const item = await file.read(sessionId ?? '');
            if (request === sequence.current) onPreview(item);
            else if ((file.origin === 'draft' || file.id.startsWith('photo:')) && item.url?.startsWith('blob:')) URL.revokeObjectURL(item.url);
        } catch (error) {
            if (request === sequence.current) setFailure({ id: file.id, detail: error instanceof Error ? error.message : String(error) });
        } finally {
            if (request === sequence.current) setBusy('');
        }
    };
    return { open, busy, failure };
}
