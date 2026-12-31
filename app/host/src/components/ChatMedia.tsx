import { useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, Icon, IconBtn } from './ui';
import { safePreviewUrl, type PreviewArtifact } from '../lib/artifacts';
import { mediaArtifact } from '../lib/file-index';
import type { ChatMessage } from '../lib/types';

type MediaItem = NonNullable<ChatMessage['media']>[number];
type Preview = (artifact: PreviewArtifact) => void;

export function ChatMedia({ items, onPreview }: { items: MediaItem[]; onPreview: Preview }) {
    return <div className="chat-media chat-gallery">
        {items.map((item, index) => <Media key={item.src + index} item={item} onPreview={onPreview}/>)}
    </div>;
}

function Media({ item, onPreview }: { item: MediaItem; onPreview: Preview }) {
    const [playing, setPlaying] = useState(false);
    const [error, setError] = useState(false);
    const player = useRef<HTMLVideoElement>(null);
    const src = safePreviewUrl(item.src), poster = item.poster ? safePreviewUrl(item.poster) : null;
    const video = item.kind === 'video', gif = item.kind === 'gif';
    const preview = () => onPreview(mediaArtifact(item));
    const play = () => {
        setPlaying(true);
        if (!player.current || !src) return;
        // Set the source only after a click. A transcript with several videos
        // should fetch neither video bytes nor player metadata on mount.
        const el = player.current;
        el.src = src;
        void el.play().catch(() => { if (el.error) setError(true); });
        requestAnimationFrame(() => el.focus({ preventScroll: true }));
    };
    return <figure className="chat-media__item">
        {error || !src ? <div className="preview-state">
            <Icon name="warning" size={20}/><span role="alert">{tr('This media could not load.')}</span>
            {src && <Btn size="sm" onClick={() => { setError(false); setPlaying(false); }}>{tr('Retry')}</Btn>}
        </div> : <>
            {video && <video ref={player} hidden={!playing} controls playsInline preload="none"
                aria-label={item.title} onError={() => setError(true)}/>}
            {(video || gif) && !playing ? <button type="button" className="chat-media__image chat-gallery__poster"
                aria-label={tr('Play {0}', [item.title])} onClick={play}>
                {poster && <img src={poster} alt="" loading="lazy" decoding="async" onError={e => { e.currentTarget.hidden = true; }}/>}
                <span><Icon name="play" size={22}/></span>
            </button> : !video && <button type="button" className="chat-media__image"
                aria-label={tr('Open {0} in sidebar', [item.title])} onClick={preview}>
                <img src={src} alt={item.caption ?? item.title} loading="lazy" decoding="async" onError={() => setError(true)}/>
            </button>}
        </>}
        <figcaption>
            <Icon name={video ? 'play' : 'image'} size={16}/>
            <span><strong dir="auto">{item.title}</strong>{item.caption && <small>{item.caption}</small>}</span>
            {gif && playing && !error && <IconBtn name="pause" title={tr('Pause animation')} onClick={() => setPlaying(false)}/>}
            {src && <IconBtn name="expand" size={16} title={tr('View {0}', [item.title])} onClick={preview}/>}
        </figcaption>
    </figure>;
}
