import { useMemo, useState } from 'react';
import { type PreviewArtifact } from '../lib/artifacts';
import { sentFiles } from '../lib/file-index';
import { useFileReader } from '../lib/chat-files';
import { fileSize } from '../lib/format';
import { tr } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { ArtifactCard } from './ArtifactCard';
import { ErrorNotice, Icon } from './ui';
import '../styles/chat-files.css';

type Open = (item: PreviewArtifact) => void;

export function ChatArtifacts({ items, onPreview, onFiles }: {
    items: PreviewArtifact[];
    onPreview: Open;
    onFiles: () => void;
}) {
    const [expanded, setExpanded] = useState(false);
    const grouped = items.length > 3;
    const shown = grouped && !expanded ? items.slice(0, 2) : items;
    return <div className="artifact-cards" data-grouped={grouped || undefined}>
        {grouped && <button className="file-summary" type="button" onClick={onFiles}>
            <Icon name="folder" size={17}/><strong>{tr('{0} files', [items.length])}</strong>
            <span>{tr('Open files')}</span>
        </button>}
        {shown.map(a => <ArtifactCard key={a.id} artifact={a} onPreview={onPreview}/>)}
        {grouped && <button className="file-summary__toggle" type="button" aria-expanded={expanded}
            onClick={() => setExpanded(v => !v)}>
            {expanded ? tr('Show fewer') : tr('Show {0} more', [items.length - 2])}<Icon name="chevron" size={14}/>
        </button>}
    </div>;
}

export function SentAttachments({ message, sessionId, onPreview }: {
    message: ChatMessage;
    sessionId?: string;
    onPreview: Open;
}) {
    const [expanded, setExpanded] = useState(false);
    const { busy, failure, open } = useFileReader(sessionId, onPreview);
    const items = useMemo(() => sentFiles(message), [message]);
    const failed = items.find(item => item.id === failure?.id);
    const openFile = (file: typeof items[number]) => void open(file);
    return <div className="sent-files">
        {(expanded ? items : items.slice(0, 3)).map(item =>
            <button type="button" key={item.id} title={item.name} aria-label={tr('Preview {0}', [item.name])}
                disabled={busy === item.id} aria-busy={busy === item.id} onClick={() => openFile(item)}>
                <Icon name={busy === item.id ? 'refresh' : 'file'} size={15}/><span dir="auto">{item.name}</span>
                {item.size != null && item.size > 0 && <small>{fileSize(item.size / 1024)}</small>}
            </button>
        )}
        {items.length > 3 && <button type="button" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>
            {expanded ? tr('Show fewer') : tr('Show {0} more', [items.length - 3])}
        </button>}
        {failed && <ErrorNotice message={tr('Could not open {0}.', [failed.name])} detail={failure?.detail}
            action="Retry" onRetry={() => openFile(failed)}/>}
    </div>;
}
