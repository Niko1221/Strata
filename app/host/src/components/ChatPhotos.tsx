import { tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { photoData, type ChatPhoto } from '../lib/chat-photos';
import { Dialog, IconBtn } from './ui';
export function ChatPhotos({ photos, onRemove }: {
    photos: ChatPhoto[];
    onRemove?: (id: string) => void;
}) {
    const [images, setImages] = useState<{
        id: string;
        name: string;
        url: string;
    }[]>([]);
    const [preview, setPreview] = useState<{
        id: string;
        name: string;
        url: string;
    } | null>(null);
    useEffect(() => {
        let current = true;
        void Promise.all(photos.map(async (photo) => ({ ...await photoData(photo), id: photo.id }))).then(value => {
            if (current)
                setImages(value);
        }).catch(() => {
            if (current)
                setImages([]);
        });
        return () => { current = false; };
    }, [photos]);
    return (<>
      <div className="chat-photos">{tr(images.map(i => <div key={i.id}><button type="button" className="chat-photo__btn" aria-label={tr("Preview {0}", [i.name])} onClick={() => setPreview(i)}><img src={i.url} alt={i.name}/><span>{i.name}</span></button>{tr(onRemove ? <IconBtn name="x" title={tr("Remove {0}", [i.name])} onClick={() => onRemove(i.id)}/> : null)}</div>))}</div>
      <Dialog open={!!preview} wide title={preview?.name ?? ''} onClose={() => setPreview(null)} className="photo-lightbox">
        {preview ? <div className="photo-lightbox__frame"><img src={preview.url} alt={preview.name}/></div> : null}
      </Dialog>
    </>);
}
