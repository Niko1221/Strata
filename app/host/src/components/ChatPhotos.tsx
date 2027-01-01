import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { photoBlob, type ChatPhoto } from '../lib/chat-photos';
import { Dialog, Icon, IconBtn } from './ui';

type Remove = (id: string) => void;

import { numberedNames } from '../lib/draft-files';

export function ChatPhotos({ photos, onRemove }: { photos: ChatPhoto[]; onRemove?: Remove }) {
    const names = numberedNames(photos);
    return <div className="chat-photos">
        {photos.map(photo => <Thumbnail key={photo.id} photo={names.has(photo.id) ? { ...photo, name: names.get(photo.id)! } : photo} onRemove={onRemove}/>)}
    </div>;
}

function Thumbnail({ photo, onRemove }: { photo: ChatPhoto; onRemove?: Remove }) {
    const source = useRef<HTMLDivElement>(null);
    const [url, setUrl] = useState('');
    const [error, setError] = useState(false);
    const [open, setOpen] = useState(false);
    const [retry, setRetry] = useState(0);
    useEffect(() => {
        let cancelled = false;
        let local = '';
        async function read() {
            try {
                const blob = await photoBlob(photo);
                if (cancelled) return;
                local = URL.createObjectURL(blob);
                setUrl(local);
            } catch {
                if (!cancelled) setError(true);
            }
        }
        let observer: IntersectionObserver | undefined;
        if (onRemove || !source.current || typeof IntersectionObserver === 'undefined') void read();
        else {
            // Old pictures above the viewport need no IndexedDB read at chat open.
            observer = new IntersectionObserver(rows => {
                if (!rows.some(row => row.isIntersecting)) return;
                observer?.disconnect();
                void read();
            }, { rootMargin: '320px' });
            observer.observe(source.current);
        }
        return () => {
            cancelled = true;
            observer?.disconnect();
            if (local) URL.revokeObjectURL(local);
        };
    }, [photo.id, retry]);
    const title = error ? tr('Could not load {0}. Retry', [photo.name]) : tr('Preview {0}', [photo.name]);
    return <div ref={source}>
        <button type="button" className="chat-photo__btn" aria-label={title} title={title} disabled={!url && !error}
            onClick={() => {
                if (error) {
                    setUrl('');
                    setError(false);
                    setRetry(v => v + 1);
                } else setOpen(true);
            }}>
            {url && !error ? <img src={url} alt={photo.name} decoding="async" onError={() => setError(true)}/> :
                <Icon name={error ? 'warning' : 'image'} size={18}/>}
            <span>{error ? tr('Retry {0}', [photo.name]) : photo.name}</span>
        </button>
        {onRemove && <IconBtn name="x" title={tr('Remove {0}', [photo.name])} onClick={() => onRemove(photo.id)}/>}
        {open && <Dialog open wide title={photo.name} onClose={() => setOpen(false)} className="photo-lightbox">
            <div className="photo-lightbox__frame"><img src={url} alt={photo.name}/></div>
        </Dialog>}
    </div>;
}
