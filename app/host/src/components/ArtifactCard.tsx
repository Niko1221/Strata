import { tr } from '../lib/i18n';
import { useMemo, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { useSelectedPreviewId } from '../lib/code-preview';
import { ErrorNotice, Icon } from './ui';
import { artifactIcon, artifactLabel, safePreviewUrl, type PreviewArtifact } from '../lib/artifacts';
import { api } from '../lib/client';
export function ArtifactCard({ artifact: a, onPreview }: {
    artifact: PreviewArtifact;
    onPreview: (a: PreviewArtifact) => void;
}) {
    const [menu, setMenu] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState('');
    const trigger = useRef<HTMLButtonElement>(null);
    const selected = useSelectedPreviewId() === a.id;
    const url = useMemo(() => a.url ? safePreviewUrl(a.url) : null, [a.url]);
    const source = useMemo(() => url ? new URL(url) : null, [url]);
    const localPath = source?.origin === location.origin && source.pathname.startsWith('/examples/') ? source.pathname : null;
    const canReveal = !!localPath || a.content !== undefined || !!url?.startsWith('blob:');
    async function open(action: 'open' | 'reveal') {
        setMenu(false);
        setError('');
        if (!canReveal && url && action === 'open') {
            // The app window has no handler for a new window, so window.open does nothing there: the host opens the address in the default browser (#4721).
            api.post('/api/artifacts/open', { action: 'open', url }).catch(() => { window.open(url, '_blank', 'noopener,noreferrer'); });
            return;
        }
        setBusy(true);
        try {
            const body: Record<string, string> = { action, name: a.title };
            if (localPath)
                body.path = localPath;
            else if (a.content !== undefined)
                body.content = a.content;
            else if (url?.startsWith('blob:')) {
                const blob = await (await fetch(url)).blob();
                body.base64 = await new Promise<string>((resolve, reject) => { const r = new FileReader(); r.onload = () => resolve(String(r.result).split(',')[1]); r.onerror = () => reject(new Error('Could not read this file.')); r.readAsDataURL(blob); });
            }
            else
                throw new Error('No local file is available.');
            await api.post('/api/artifacts/open', body);
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setBusy(false);
        }
    }
    const isLocalHtml = a.kind === 'website' && (a.content !== undefined || !!localPath);
    const kindBadge = isLocalHtml ? 'HTML' : tr(artifactLabel(a.kind));
    const lineCount = useMemo(() => a.content ? a.content.replace(/\n$/, '').split('\n').length : 0, [a.content]);
    const hostHint = source && source.origin !== location.origin && source.protocol !== 'blob:'
        ? source.hostname.replace(/^www\./, '') : '';
    const subDetail = lineCount > 1 ? tr("{0} lines", [lineCount]) : hostHint;
    return <div className="artifact-card-wrap">
        <div className="artifact-card" data-selected={selected || undefined}>
            <button type="button" className="artifact-card__open" aria-current={selected || undefined} title={a.title}
                onClick={() => onPreview(a)} aria-label={tr("Open {0} in sidebar", [a.title])}>
                <span className="artifact-card__icon"><Icon name={isLocalHtml ? 'computer' : artifactIcon(a)} size={16}/></span>
                <span className="artifact-card__body">
                    <strong dir="auto">{a.title}</strong>
                    <small>
                        <span className="artifact-card__badge">{kindBadge}</span>
                        {subDetail && <span className="artifact-card__sub">{subDetail}</span>}
                    </small>
                </span>
                <span className="artifact-card__cta" aria-hidden="true"><Icon name="panel" size={13}/><span>{tr("Open")}</span></span>
            </button>
            <button ref={trigger} type="button" className="st-btn st-btn--icon artifact-card__more" aria-label={tr("Options for {0}", [a.title])}
                title={tr("Options for {0}", [a.title])} aria-haspopup="menu" aria-expanded={menu} aria-busy={busy} disabled={busy}
                onClick={() => setMenu(v => !v)}><Icon name={busy ? "refresh" : "ellipsis"} size={15}/></button>
        </div>
        {error && <ErrorNotice message="The file was not opened" detail={error} onDismiss={() => setError('')}/>}
        {menu && <FloatingMenu anchor={trigger.current} title={tr("Open {0}", [a.title])} onClose={() => setMenu(false)}>
            <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); onPreview(a); }}>
                <Icon name="panel"/>{tr("Open in sidebar")}
            </button>
            <button role="menuitem" className="menu__item" disabled={!canReveal} title={tr(!canReveal ? 'This website has no local file' : undefined)} onClick={() => void open('reveal')}>
                <Icon name="folder"/>{tr("Show in file explorer")}
            </button>
            <button role="menuitem" className="menu__item" onClick={() => void open('open')}>
                <Icon name="computer"/>{tr("Open in default app")}
            </button>
            {!canReveal ? <p className="composer-menu-note xs muted">{tr("Websites open in your default browser.")}</p>
                : a.content !== undefined || a.url?.startsWith('blob:') ? <p className="composer-menu-note xs muted">{tr("Opens a local copy of this preview.")}</p> : null}
        </FloatingMenu>}
    </div>;
}
