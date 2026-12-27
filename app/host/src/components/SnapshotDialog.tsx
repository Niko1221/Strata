import '../styles/monitor-share.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { writeClipboardText } from '../lib/clipboard';
import { api } from '../lib/client';
import type { MonitorSnapshot } from '../lib/snapshot';
import { diagnosticsText, snapshotCard, type SnapshotOptions } from '../lib/snapshot-card';
import { asDataURL, saveSnapshot } from '../lib/snapshot-output';
import { Btn, Dialog, Icon, Seg } from './ui';

type Card = ReturnType<typeof snapshotCard>;
type Action = 'summary' | 'image' | 'save';

function usePreview(card: Card, enabled: boolean) {
    const [image, setImage] = useState<{ card: Card; url?: string; blob?: Blob }>();
    useEffect(() => {
        if (!enabled) return;
        const controller = new AbortController();
        const signal = controller.signal;
        let url: string | undefined;
        void import('../lib/snapshot-image').then(({ renderSnapshot }) => renderSnapshot(card, signal))
            .then(blob => {
                if (signal.aborted) return;
                url = URL.createObjectURL(blob);
                setImage({ card, url, blob });
            }).catch(() => { if (!signal.aborted) setImage({ card }); });
        return () => {
            controller.abort();
            if (url) URL.revokeObjectURL(url);
        };
    }, [card, enabled]);
    // Never leave an older image available while a privacy change is rendering.
    return image?.card === card ? image : undefined;
}

export function SnapshotDialog({ snapshot, onClose }: { snapshot: MonitorSnapshot | null; onClose: () => void }) {
    return snapshot && <SnapshotSheet snapshot={snapshot} onClose={onClose}/>;
}

function SnapshotSheet({ snapshot: s, onClose }: { snapshot: MonitorSnapshot; onClose: () => void }) {
    const [options, setOptions] = useState<SnapshotOptions>({
        model: !!s.family, gpu: false, last: !s.current, system: false, requests: false,
    });
    const [busy, setBusy] = useState<Action>();
    const [copied, setCopied] = useState<Action>();
    const [notice, setNotice] = useState('');
    const [manualCopy, setManualCopy] = useState(false);
    const [browserSave, setBrowserSave] = useState(false);
    const [closing, setClosing] = useState(false);
    const [zoom, setZoom] = useState(false);
    const [drafts, setDrafts] = useState(false);
    const active = useRef(true);
    useEffect(() => {
        active.current = true;
        return () => { active.current = false; };
    }, []);
    useEffect(() => {
        if (!copied) return;
        const timer = setTimeout(() => setCopied(undefined), 1800);
        return () => clearTimeout(timer);
    }, [copied]);

    const card = useMemo(() => snapshotCard(s, options), [s, options]);
    const image = usePreview(card, !s.diagnostics && !closing);
    const text = s.diagnostics ? diagnosticsText(s, options, card.summary) : card.summary;
    const update = (key: keyof SnapshotOptions, value: boolean) => {
        setOptions({ ...options, [key]: value });
        setNotice('');
        setCopied(undefined);
        setManualCopy(false);
        setZoom(false);
    };
    const close = () => { active.current = false; setClosing(true); };
    const toggle = (key: keyof SnapshotOptions, label: string) => (
        <label><input type="checkbox" checked={options[key]} disabled={!!busy}
            onChange={event => update(key, event.target.checked)}/>{label}</label>
    );

    async function perform(action: Action) {
        if (busy) return;
        setBusy(action);
        setNotice('');
        setCopied(undefined);
        setManualCopy(false);
        const desktop = !s.diagnostics && !browserSave && '__TAURI_INTERNALS__' in window;
        try {
            if (action === 'save') {
                const blob = s.diagnostics ? new Blob([text], { type: 'text/plain;charset=utf-8' }) : image?.blob;
                if (!blob) return;
                const date = new Date(s.capturedAt).toISOString().slice(0, 10);
                const result = await saveSnapshot(blob, 'Strata-Monitor-' + date + (s.diagnostics ? '.txt' : '.png'),
                    () => active.current, desktop ? async file => {
                        const data = await asDataURL(file);
                        if (!active.current) return { cancelled: true };
                        return api.post('/api/monitor/snapshot', { data });
                    } : undefined);
                if (result && active.current) setNotice('saved' in result ? tr('Saved {0}', [result.name]) : tr('Download started'));
                return;
            }
            if (action === 'summary') {
                if (!await writeClipboardText(text)) throw new Error('Clipboard unavailable');
            } else if (image?.blob) await navigator.clipboard.write([new ClipboardItem({ 'image/png': image.blob })]);
            else return;
            if (active.current) {
                setNotice(action === 'summary' ? tr('Text copied') : tr('Image copied'));
                setCopied(action);
            }
        } catch {
            if (!active.current) return;
            if (action === 'summary') {
                setManualCopy(true);
                setNotice(tr('Select the text and copy it manually.'));
            } else if (action === 'image') setNotice(tr('Image copy unavailable. Choose Save PNG instead.'));
            else {
                if (desktop) setBrowserSave(true);
                setNotice(desktop ? tr('Could not save the image. Try downloading it instead.') : tr('Download failed. Try again.'));
            }
        } finally {
            if (active.current) setBusy(undefined);
        }
    }

    return <Dialog open onClose={close} closing={closing} onClosed={onClose}
        title={s.diagnostics ? tr('Export diagnostics') : tr('Share snapshot')} className="monitor-share"
        headerActions={s.last && s.current && <Seg value={options.last ? 'last' : 'now'} ariaLabel={tr('Snapshot source')}
            onChange={value => update('last', value === 'last')}
            options={[{ value: 'now', label: tr('At capture'), disabled: !!busy }, { value: 'last', label: tr('Last reply'), disabled: !!busy }]}/>}
        actions={<>
            <Btn icon={copied === 'summary' ? 'check' : 'copy'} disabled={!!busy} onClick={() => perform('summary')}>
                {s.diagnostics ? tr('Copy text') : tr('Copy summary')}
            </Btn>
            {!s.diagnostics && <Btn icon={copied === 'image' ? 'check' : 'image'} disabled={!image?.blob || !!busy} onClick={() => perform('image')}>{tr('Copy image')}</Btn>}
            <Btn icon="download" variant="primary" disabled={(!s.diagnostics && !image?.blob) || !!busy} onClick={() => perform('save')}>
                {busy === 'save' ? tr('Saving…') : s.diagnostics ? tr('Save text') : browserSave ? tr('Download PNG') : tr('Save PNG')}
            </Btn>
        </>}>
        {!s.diagnostics && <div className="snapshot-preview" aria-busy={!image}>
            {image?.url ? <button className="monitor-share-image" aria-label={zoom ? tr('Fit image') : tr('View full size')}
                onClick={() => setZoom(!zoom)} aria-pressed={zoom} aria-description={text}>
                <img alt={text} src={image.url}/>
                <span><Icon name="expand" size={18}/></span>
            </button> : image ? <div role="alert">
                <p>{tr('The preview could not be prepared.')}</p>
                <Btn icon="refresh" onClick={() => update('model', options.model)}>{tr('Try again')}</Btn>
            </div> : <p role="status">{tr('Preparing image…')}</p>}
        </div>}
        <div className="monitor-share-options">
            {s.family && toggle('model', tr('Model name'))}
            {s.gpuName && toggle('gpu', tr('GPU name'))}
            {s.diagnostics && toggle('system', tr('System readings'))}
            {s.diagnostics && s.requests.length > 0 && toggle('requests', tr('Recent requests ({0})', [s.requests.length]))}
            {!s.diagnostics && <span className="small muted" dir="ltr">PNG · 1600 × 900</span>}
        </div>
        {(s.diagnostics || manualCopy) && <pre tabIndex={0} className="monitor-share-text">{text}</pre>}
        <div className="monitor-share-feedback small">
            <span className="muted" role="status">{notice || (s.diagnostics
                ? tr('Only the text shown above will be exported.')
                : tr('Only the details above are included. Nothing is posted.'))}</span>
            {!s.diagnostics && <Btn variant="ghost" size="sm" icon="link" active={drafts} aria-expanded={drafts}
                onClick={() => setDrafts(!drafts)}>{tr('Open draft')}</Btn>}
        </div>
        {drafts && <div className="monitor-share-drafts small">
            <span>{tr('This opens a draft with the summary. Attach the image manually.')}</span>
            <a href={'https://x.com/intent/post?text=' + encodeURIComponent(text)} target="_blank" rel="noreferrer">{tr('Open X draft')} <Icon name="link" size={14}/></a>
            <a href={'https://www.reddit.com/submit?selftext=true&title=' + encodeURIComponent('Strata · ' + card.title) + '&text=' + encodeURIComponent(text)}
                target="_blank" rel="noreferrer">{tr('Open Reddit draft')} <Icon name="link" size={14}/></a>
        </div>}
    </Dialog>;
}
